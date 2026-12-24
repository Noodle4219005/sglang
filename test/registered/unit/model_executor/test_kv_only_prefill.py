"""A prefill forward whose rows all stop short of their prompt's end only stores
the last layer's K/V; everything after that has no reader."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers import radix_attention
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor import kv_only_prefill
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.model_executor.runner_utils.forward_batch import set_forward_batch
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LAST_LAYER = 3


def make_batch(**changes):
    fields = dict(
        forward_mode=ForwardMode.EXTEND,
        extend_is_final_cpu=[False],
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        return_hidden_states_before_norm=False,
        return_pooled_hidden_states=False,
        spec_info=None,
    )
    return SimpleNamespace(**{**fields, **changes})


def resolve(batch=None, *, model=None, runner=None, parallel=None, **execution):
    model = SimpleNamespace(
        **{
            "supports_kv_only_prefill": True,
            "capture_aux_hidden_states": False,
            "end_layer": LAST_LAYER + 1,
            **(model or {}),
        }
    )
    backend = SimpleNamespace(supports_kv_only_extend=execution.get("backend_ok", True))
    runner = SimpleNamespace(
        **{
            "model": model,
            "is_generation": True,
            "is_draft_worker": False,
            "spec_algorithm": SpeculativeAlgorithm.NONE,
            "forward_observer": None,
            "canary_manager": None,
            "attn_backend": SimpleNamespace(resolve=lambda mode: backend),
            **(runner or {}),
        }
    )
    sizes = dict(tp_size=1, pp_size=1, dp_size=1, attn_cp_size=1)
    exec_config = SimpleNamespace(
        overlap=SimpleNamespace(enable_two_batch_overlap=execution.get("tbo", False)),
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(
                    backend=execution.get("graph", Backend.BREAKABLE)
                )
            )
        ),
    )
    with (
        patch.object(
            kv_only_prefill,
            "get_parallel",
            return_value=SimpleNamespace(**{**sizes, **(parallel or {})}),
        ),
        patch.object(kv_only_prefill, "get_exec", return_value=exec_config),
        patch.object(
            kv_only_prefill,
            "get_observability",
            return_value=SimpleNamespace(
                forward_hooks=execution.get("forward_hooks"),
                debug_tensor_dump_output_folder=execution.get("dump_folder"),
            ),
        ),
    ):
        return kv_only_prefill.resolve_kv_only_layer_id(batch or make_batch(), runner)


@pytest.mark.parametrize("graph", [Backend.BREAKABLE, Backend.DISABLED])
def test_middle_chunk_stops_at_the_last_layer(graph):
    assert resolve(graph=graph) == LAST_LAYER


@pytest.mark.parametrize(
    "changes",
    [
        # The last chunk samples a token, and so does a decode row that shares
        # the batch with a middle chunk.
        {"extend_is_final_cpu": [True]},
        {"extend_is_final_cpu": [False, True]},
        {"extend_is_final_cpu": None},
        {"extend_is_final_cpu": []},
        {"forward_mode": ForwardMode.DECODE},
        {"forward_mode": ForwardMode.MIXED},
        {"return_logprob": True},
        {"capture_hidden_mode": CaptureHiddenMode.LAST},
        {"return_hidden_states_before_norm": True},
        {"return_pooled_hidden_states": True},
        {"spec_info": object()},
    ],
)
def test_batch_with_a_reader_runs_in_full(changes):
    assert resolve(make_batch(**changes)) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"model": {"supports_kv_only_prefill": False}},
        {"model": {"capture_aux_hidden_states": True}},
        {"runner": {"is_generation": False}},
        {"runner": {"is_draft_worker": True}},
        {"runner": {"spec_algorithm": SpeculativeAlgorithm.EAGLE3}},
        {"runner": {"forward_observer": object()}},
        {"runner": {"canary_manager": object()}},
        {"forward_hooks": [{"name": "hook"}]},
        {"dump_folder": "/dump"},
        {"parallel": {"tp_size": 2}},
        {"parallel": {"pp_size": 2}},
        {"parallel": {"dp_size": 2}},
        {"parallel": {"attn_cp_size": 2}},
        {"tbo": True},
        {"graph": Backend.FULL},
        {"backend_ok": False},
    ],
)
def test_unsupported_configuration_runs_in_full(changes):
    assert resolve(**changes) is None


class RecordingBackend:
    def __init__(self):
        self.stored, self.attended = [], []

    def resolve(self, forward_mode):
        return self

    def store_extend_kv(self, k, v, layer, forward_batch):
        self.stored.append((layer.layer_id, k.clone(), v.clone()))

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache, **kwargs):
        self.attended.append(layer.layer_id)
        return q


def make_layer(layer_id):
    return RadixAttention(
        num_heads=2, head_dim=4, scaling=0.5, num_kv_heads=1, layer_id=layer_id
    )


def qkv(rows):
    return torch.rand(rows, 8), torch.rand(rows, 4), torch.rand(rows, 4)


@pytest.mark.parametrize("save_kv_cache", [True, False])
def test_eager_attention_stores_kv_only_at_that_layer(save_kv_cache):
    backend = RecordingBackend()
    batch = SimpleNamespace(
        kv_only_layer_id=LAST_LAYER,
        forward_mode=ForwardMode.EXTEND,
        global_num_token_non_padded_cpu=None,
    )
    q, k, v = qkv(3)
    with patch.object(radix_attention, "get_attn_backend", return_value=backend):
        earlier = make_layer(LAST_LAYER - 1)(q, k, v, batch)
        last = make_layer(LAST_LAYER)(q, k, v, batch, save_kv_cache=save_kv_cache)
    assert earlier is q and last is None
    assert backend.attended == [LAST_LAYER - 1]
    # save_kv_cache is False when the fused RoPE kernel already stored them.
    assert [layer_id for layer_id, *_ in backend.stored] == [LAST_LAYER] * save_kv_cache
    if save_kv_cache:
        torch.testing.assert_close(backend.stored[0][1].flatten(), k.flatten())
        torch.testing.assert_close(backend.stored[0][2].flatten(), v.flatten())


@pytest.mark.parametrize("kv_only", [False, True])
def test_graph_replay_ends_at_the_last_attention_break(kv_only, monkeypatch):
    """One captured graph serves both kinds of chunk."""
    backend, events, graph = RecordingBackend(), [], bcg.BreakableCUDAGraph()
    capture = SimpleNamespace(
        end_current_segment=lambda: None,
        begin_next_segment=lambda: None,
        register_eager_call=graph._break_fns.append,
        retain_for_replay=lambda value: value,
    )
    layers = [make_layer(i) for i in range(LAST_LAYER + 1)]
    inputs = [qkv(4) for _ in layers]
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.arange(4),
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([3]),
        out_cache_loc=torch.arange(4),
        seq_lens_sum=3,
        positions=torch.arange(4),
        # Three real tokens in a four-token bucket.
        global_num_token_non_padded_cpu=3,
    )
    with (
        set_forward_batch(batch),
        bcg.use_breakable_capture_recorder(capture),
    ):
        for layer, (q, k, v) in zip(layers, inputs):
            layer._eager_attention(q, k, v, torch.empty_like(q))
    graph._segments = [
        SimpleNamespace(replay=lambda i=i: events.append(i))
        for i in range(len(layers) + 1)
    ]
    monkeypatch.setattr(
        bcg, "get_device_module", lambda: SimpleNamespace(current_stream=lambda: None)
    )
    batch.kv_only_layer_id = LAST_LAYER if kv_only else None
    with (
        set_forward_batch(batch),
        patch.object(radix_attention, "get_attn_backend", return_value=backend),
        patch.object(radix_attention, "get_prefill_raw_num_tokens", lambda: 3),
    ):
        graph.replay(stop_at_last_break=kv_only)

    every_layer = list(range(len(layers)))
    if kv_only:
        # The segment after the last break holds o_proj, the FFN and the norm.
        assert events == every_layer
        assert backend.attended == every_layer[:-1]
        ((layer_id, k, v),) = backend.stored
        assert layer_id == LAST_LAYER
        torch.testing.assert_close(k, inputs[-1][1][:3])
        torch.testing.assert_close(v, inputs[-1][2][:3])
    else:
        assert events == [*every_layer, len(layers)]
        assert backend.attended == every_layer and not backend.stored


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
