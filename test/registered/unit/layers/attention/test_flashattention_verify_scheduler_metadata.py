"""Wiring of the FA3 scheduler_metadata precompute for target verify.

The bit-exactness of the precomputed plan is checked on SM90 in
test/registered/kernels/ops/attention/test_fa3_verify_scheduler_metadata.py.
These tests pin down what the backend plans on and where the plan goes.
"""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import flashattention_backend as flashattention_module
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend,
    FlashAttentionMetadata,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PLAN = torch.tensor([7, 7, 7], dtype=torch.int32)


def _runner(page_size):
    req_to_token = torch.zeros((4, 128), dtype=torch.int32)
    pool = SimpleNamespace(
        id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}
    )
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    allocator = SimpleNamespace(hands_out_virtual_ids=False)
    return SimpleNamespace(
        sliding_window_size=None,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            context_len=128,
            attention_arch=AttentionArch.MHA,
            is_local_attention_model=False,
            head_dim=64,
            hf_text_config=SimpleNamespace(
                num_attention_heads=8, attn_logit_softcapping=None
            ),
            get_num_kv_heads=lambda tp_size: 2,
        ),
        device="cpu",
        req_to_token_pool=SimpleNamespace(
            size=3, row_width=128, req_to_token=req_to_token
        ),
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=allocator,
        runner_ids=RunnerIds(
            req_to_token=req_to_token,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=pool,
            page_size=page_size,
            device="cpu",
        ),
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="auto",
        page_size=page_size,
        is_draft_worker=False,
        attention_chunk_size=None,
    )


def _backend(page_size=4, n_draft=4):
    sgl_fa3 = ModuleType("sgl_fa3")
    sgl_fa3.get_scheduler_metadata = None
    with (
        get_context().override_server_args(),
        patch.dict(sys.modules, {"sgl_fa3": sgl_fa3}),
        patch.object(
            flashattention_module, "get_device_capability", return_value=(9, 0)
        ),
    ):
        b = FlashAttentionBackend(_runner(page_size))
    # A topk=1 EAGLE target; record what the backend plans on.
    b.topk = 1
    b.speculative_num_draft_tokens = n_draft
    b.calls = []
    b._get_scheduler_metadata = lambda **kw: b.calls.append(kw) or _PLAN.clone()
    return b


def _forward_batch(mode, seq_lens):
    return SimpleNamespace(
        forward_mode=mode,
        ragged_verify_layout=None,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        batch_size=len(seq_lens),
        spec_info=SimpleNamespace() if mode.is_target_verify() else None,
        req_pool_indices=torch.arange(1, len(seq_lens) + 1, dtype=torch.int64),
        encoder_lens=None,
    )


def _assert_verify_plan_inputs(tc, b, metadata, bs):
    tc.assertEqual(len(b.calls), 1)
    kw = b.calls[0]
    tc.assertEqual(kw["batch_size"], bs)
    tc.assertEqual(kw["max_seqlen_q"], b.speculative_num_draft_tokens)
    # mha_fwd derives max_seqlen_k for a paged cache from the table width.
    tc.assertEqual(kw["max_seqlen_k"], metadata.page_table.shape[1] * b.page_size)
    tc.assertIs(kw["cache_seqlens"], metadata.cache_seqlens_int32)
    tc.assertIs(kw["cu_seqlens_q"], metadata.cu_seqlens_q)
    tc.assertEqual(kw["page_size"], b.page_size)
    # Verify appends no new KV inside the kernel call.
    tc.assertNotIn("cu_seqlens_k_new", kw)


class TestVerifySchedulerMetadata(CustomTestCase):
    def test_eager_verify_plans_on_the_final_page_table(self):
        for page_size in (1, 4):
            with self.subTest(page_size=page_size):
                b = _backend(page_size=page_size)
                b.init_forward_metadata(
                    _forward_batch(ForwardMode.TARGET_VERIFY, [30, 50])
                )
                m = b.forward_metadata
                _assert_verify_plan_inputs(self, b, m, 2)
                self.assertTrue(torch.equal(m.scheduler_metadata, _PLAN))

    def test_eager_decode_plan_is_unchanged(self):
        b = _backend()
        b.init_forward_metadata(_forward_batch(ForwardMode.DECODE, [30, 50]))
        self.assertEqual(len(b.calls), 1)
        self.assertEqual(b.calls[0]["max_seqlen_q"], 1)
        self.assertEqual(b.calls[0]["max_seqlen_k"], 50)

    def test_disabled_precompute_leaves_verify_unplanned(self):
        b = _backend()
        b._disable_scheduler_metadata_precompute = True
        b.init_forward_metadata(_forward_batch(ForwardMode.TARGET_VERIFY, [30, 50]))
        self.assertEqual(b.calls, [])
        self.assertIsNone(b.forward_metadata.scheduler_metadata)

    def test_only_layers_planned_like_the_backend_use_the_plan(self):
        b = _backend()
        layer = SimpleNamespace(
            num_splits=None,
            pack_gqa=None,
            tp_q_head_num=8,
            tp_k_head_num=2,
            head_dim=64,
            v_head_dim=64,
            logit_cap=0.0,
        )
        q = torch.zeros(1, dtype=torch.bfloat16)
        key_cache = torch.zeros(3, b.page_size, 2, 64, dtype=torch.bfloat16)
        self.assertTrue(b._layer_matches_scheduler_metadata(layer, q, key_cache))
        for name, value in (
            ("num_splits", 1),
            ("pack_gqa", True),
            ("tp_q_head_num", 16),
            ("tp_k_head_num", 4),
            ("head_dim", 128),
            ("v_head_dim", 128),
            ("logit_cap", 30.0),
        ):
            with self.subTest(name):
                other = SimpleNamespace(**{**vars(layer), name: value})
                self.assertFalse(
                    b._layer_matches_scheduler_metadata(other, q, key_cache)
                )
        with self.subTest("q dtype"):
            self.assertFalse(
                b._layer_matches_scheduler_metadata(
                    layer, q.to(torch.float16), key_cache
                )
            )
        with self.subTest("page size"):
            self.assertFalse(
                b._layer_matches_scheduler_metadata(layer, q, key_cache[:, :1])
            )


def _graph_metadata(b, bs):
    m = FlashAttentionMetadata()
    m.cache_seqlens_int32 = torch.zeros(bs, dtype=torch.int32)
    m.cu_seqlens_k = torch.zeros(bs + 1, dtype=torch.int32)
    m.cu_seqlens_q = torch.arange(0, (bs + 1) * 4, 4, dtype=torch.int32)
    m.max_seq_len_q = 4
    m.page_table = torch.zeros((bs, b.max_num_pages), dtype=torch.int32)
    return m


def _replay(b, bs):
    def fill(cache_seqlens, cu_seqlens_k, page_table, *args, **kwargs):
        cache_seqlens.copy_(args[3] + args[4])

    with patch.object(flashattention_module, "normal_decode_set_metadata", fill):
        b._apply_cuda_graph_metadata(
            plan=None,
            bs=bs,
            req_pool_indices=torch.arange(1, bs + 1),
            seq_lens=torch.arange(10, 10 + bs),
            encoder_lens=None,
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(),
            seq_lens_cpu=None,
        )


def _verify_batch(bs, ragged_verify_layout=None):
    return SimpleNamespace(
        batch_size=bs,
        forward_mode=ForwardMode.TARGET_VERIFY,
        ragged_verify_layout=ragged_verify_layout,
        encoder_lens=None,
    )


class TestVerifySchedulerMetadataGraphAndSubclasses(CustomTestCase):
    def test_graph_plans_from_the_replayed_lengths(self):
        """Replay writes the lengths; the graph's in-graph prep plans on them."""
        b = _backend()
        b.fa_impl_ver = 3
        bs = 2
        b._sched_meta_buf = torch.full((9,), -1, dtype=torch.int32)
        m = _graph_metadata(b, bs)
        b.target_verify_metadata = {bs: m}
        _replay(b, bs)
        self.assertEqual(m.cache_seqlens_int32.tolist(), [14, 15])
        self.assertEqual(b.calls, [])
        b.init_forward_metadata_in_graph(_verify_batch(bs))
        _assert_verify_plan_inputs(self, b, m, bs)
        self.assertTrue(torch.equal(m.scheduler_metadata, _PLAN))
        # Decode's shared buffer is not used by verify.
        self.assertEqual(b._sched_meta_buf.tolist(), [-1] * 9)

    def test_capture_leaves_the_plan_to_the_graph(self):
        b = _backend()
        b.fa_impl_ver = 3
        bs = 2
        b._sched_meta_buf = torch.full((9,), -1, dtype=torch.int32)
        m = _graph_metadata(b, bs)

        def bind(bs_, *args, **kwargs):
            b.target_verify_metadata = {bs_: m}

        def apply(**kwargs):
            b.forward_metadata = m

        b._bind_metadata_buffers = bind
        b._apply_cuda_graph_metadata = apply
        fb = SimpleNamespace(
            batch_size=bs,
            req_pool_indices=torch.arange(1, bs + 1),
            seq_lens=torch.arange(10, 10 + bs),
            encoder_lens=None,
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(),
            out_cache_loc=None,
            positions=torch.zeros(bs * 4, dtype=torch.int64),
            iteration_ids=None,
            ragged_verify_layout=None,
        )
        b._init_full_cg_decode_metadata(fb, in_capture=True)
        self.assertIsNone(m.scheduler_metadata)
        self.assertEqual(b.calls, [])
        self.assertEqual(b._sched_meta_buf.tolist(), [-1] * 9)

    def test_graph_leaves_a_subclass_plan_alone(self):
        """MUSA stores its own plan object here and has no sgl_fa3 planner."""
        b = _backend()
        b.fa_impl_ver = 3
        b._get_scheduler_metadata = None
        m = _graph_metadata(b, 2)
        foreign = object()
        m.scheduler_metadata = foreign
        b.target_verify_metadata = {2: m}
        b.init_forward_metadata_in_graph(_verify_batch(2))
        self.assertIs(m.scheduler_metadata, foreign)

    def test_ragged_verify_is_not_planned(self):
        """get_scheduler_metadata plans on total_q = batch x max_seqlen_q;
        mha_fwd on the real query rows."""
        b = _backend(page_size=1)
        fb = _forward_batch(ForwardMode.TARGET_VERIFY, [30, 50])
        fb.ragged_verify_layout = SimpleNamespace(
            verify_lens=torch.tensor([1, 4], dtype=torch.int32),
            qo_indptr_device=torch.tensor([0, 1, 5], dtype=torch.int32),
            verify_lens_cpu=[1, 4],
        )
        b.init_forward_metadata(fb)
        m = b.forward_metadata
        self.assertLess(int(m.cu_seqlens_q[-1]), fb.batch_size * m.max_seq_len_q)
        self.assertIsNone(m.scheduler_metadata)
        self.assertEqual(b.calls, [])
        b.fa_impl_ver = 3
        b.target_verify_metadata = {2: _graph_metadata(b, 2)}
        b.init_forward_metadata_in_graph(_verify_batch(2, fb.ragged_verify_layout))
        self.assertIsNone(b.target_verify_metadata[2].scheduler_metadata)
        self.assertEqual(b.calls, [])

    def test_sail_does_not_plan_verify(self):
        try:
            from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
                SailFlashAttentionBackend,
            )
        except ImportError:
            SailFlashAttentionBackend = None
        if SailFlashAttentionBackend is not None:
            self.assertFalse(
                SailFlashAttentionBackend.precompute_verify_scheduler_metadata
            )
        b = _backend()
        b.precompute_verify_scheduler_metadata = False
        b.init_forward_metadata(_forward_batch(ForwardMode.TARGET_VERIFY, [30, 50]))
        self.assertIsNone(b.forward_metadata.scheduler_metadata)
        b.fa_impl_ver = 3
        b.target_verify_metadata = {2: _graph_metadata(b, 2)}
        b.init_forward_metadata_in_graph(_verify_batch(2))
        self.assertIsNone(b.target_verify_metadata[2].scheduler_metadata)
        self.assertEqual(b.calls, [])


def _extend_backend():
    b = _backend(page_size=4)
    b.fa_impl_ver = 3
    b.fa_skip_kv_cache = False
    b.local_attn_builder = None
    b.kv_cache_is_mxfp8 = False
    b.mxfp8_via_bf16 = False
    b.kv_cache_dtype_str = "auto"
    b.device_capability = (9, 0)
    b.decode_num_splits = 0
    b.full_cg_prefill_metadata = None
    b._anchor_window_cache = {}
    b._anchor_first_layer = {}
    b.init_forward_metadata(_forward_batch(ForwardMode.TARGET_VERIFY, [30, 50]))
    b.seen = []

    def fa(*args, ver, **kwargs):
        b.seen.append(kwargs.get("scheduler_metadata"))
        return torch.zeros_like(kwargs["q"])

    b.flash_attn_with_kvcache = fa
    b.get_paged_mha_kv_cache = lambda layer: (
        (
            torch.zeros(
                8,
                b.page_size,
                layer.tp_k_head_num,
                layer.head_dim,
                dtype=torch.bfloat16,
            ),
        )
        * 2
    )
    return b


def _layer(**override):
    fields = dict(
        layer_id=0,
        sliding_window_size=-1,
        is_cross_attention=False,
        attn_type=None,
        pack_gqa=None,
        num_splits=None,
        window_anchor_at_start=False,
        out_dtype=None,
        logit_cap=0.0,
        scaling=0.125,
        tp_q_head_num=8,
        tp_k_head_num=2,
        tp_v_head_num=2,
        head_dim=64,
        v_head_dim=64,
    )
    fields.update(override)
    return SimpleNamespace(**fields)


class TestForwardExtendUsesThePlanOnlyWhenItFits(CustomTestCase):
    def _plan_seen(self, b, layer, q_rows=8):
        fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, batch_size=2)
        q = torch.zeros(
            q_rows, layer.tp_q_head_num * layer.head_dim, dtype=torch.bfloat16
        )
        with patch.object(flashattention_module, "is_cp_active", return_value=False):
            b.forward_extend(q, None, None, layer, fb, save_kv_cache=False)
        return b.seen[-1]

    def test_a_plain_layer_gets_the_plan(self):
        b = _extend_backend()
        self.assertIs(
            self._plan_seen(b, _layer()), b.forward_metadata.scheduler_metadata
        )

    def test_calls_planned_differently_do_not_get_the_plan(self):
        cases = {
            "sliding window": dict(layer=_layer(sliding_window_size=16)),
            "cross attention": dict(layer=_layer(is_cross_attention=True)),
            "kv heads": dict(layer=_layer(tp_k_head_num=1)),
            "softcap": dict(layer=_layer(logit_cap=30.0)),
            # Bidirectional layers (e.g. a DFlash draft) plan non-causal.
            "bidirectional": dict(
                layer=_layer(attn_type=AttentionType.DECODER_BIDIRECTIONAL)
            ),
            # Fewer query rows than batch x max_seqlen_q: mha_fwd plans on them.
            "query rows": dict(layer=_layer(), q_rows=5),
        }
        for name, case in cases.items():
            with self.subTest(name):
                b = _extend_backend()
                m = b.forward_metadata
                m.encoder_page_table = m.page_table.clone()
                m.encoder_lens_int32 = m.cache_seqlens_int32.clone()
                m.encoder_cu_seqlens_k = m.cu_seqlens_k
                self.assertIsNone(self._plan_seen(b, **case))


if __name__ == "__main__":
    unittest.main()
