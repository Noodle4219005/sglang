"""Wiring of the FA3 scheduler_metadata precompute for target verify.

test/registered/kernels/ops/attention/test_fa3_verify_scheduler_metadata.py
checks on SM90 that the plan is bit-exact.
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


def _verify_batch(ragged_verify_layout=None):
    seq_lens = torch.tensor([30, 50], dtype=torch.int64)
    return SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        ragged_verify_layout=ragged_verify_layout,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        batch_size=2,
        spec_info=SimpleNamespace(),
        req_pool_indices=torch.tensor([1, 2]),
        encoder_lens=None,
    )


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
    return SimpleNamespace(**{**fields, **override})


class TestVerifySchedulerMetadata(CustomTestCase):
    def _assert_planned(self, b, metadata):
        self.assertEqual(len(b.calls), 1)
        kw = b.calls[0]
        self.assertEqual(kw["batch_size"], 2)
        self.assertEqual(kw["max_seqlen_q"], b.speculative_num_draft_tokens)
        # mha_fwd derives max_seqlen_k for a paged cache from the table width.
        self.assertEqual(kw["max_seqlen_k"], metadata.page_table.shape[1] * b.page_size)
        self.assertIs(kw["cache_seqlens"], metadata.cache_seqlens_int32)
        self.assertIs(kw["cu_seqlens_q"], metadata.cu_seqlens_q)
        self.assertNotIn("cu_seqlens_k_new", kw)
        self.assertTrue(torch.equal(metadata.scheduler_metadata, _PLAN))

    def test_eager_and_in_graph_plan_once_on_the_page_table_width(self):
        b = _backend()
        b.init_forward_metadata(_verify_batch())
        m = b.forward_metadata
        self._assert_planned(b, m)

        b.calls.clear()
        m.scheduler_metadata = None
        b.target_verify_metadata = {2: m}
        b.init_forward_metadata_in_graph(_verify_batch())
        self._assert_planned(b, m)

    def test_unsupported_verify_is_not_planned(self):
        ragged = SimpleNamespace(
            verify_lens=torch.tensor([1, 4], dtype=torch.int32),
            qo_indptr_device=torch.tensor([0, 1, 5], dtype=torch.int32),
            verify_lens_cpu=[1, 4],
        )
        for name, attrs, layout in (
            ("ragged", {}, ragged),
            ("opted out (SAIL)", {"precompute_verify_scheduler_metadata": False}, None),
            ("disabled", {"_disable_scheduler_metadata_precompute": True}, None),
        ):
            with self.subTest(name):
                b = _backend(page_size=1)
                for key, value in attrs.items():
                    setattr(b, key, value)
                b.init_forward_metadata(_verify_batch(layout))
                m = b.forward_metadata
                b.target_verify_metadata = {2: m}
                b.init_forward_metadata_in_graph(_verify_batch(layout))
                self.assertIsNone(m.scheduler_metadata)
                self.assertEqual(b.calls, [])

    def test_graph_leaves_a_subclass_plan_alone(self):
        """MUSA stores its own plan object here and has no sgl_fa3 planner."""
        b = _backend()
        b._get_scheduler_metadata = None
        foreign = object()
        m = SimpleNamespace(
            scheduler_metadata=foreign,
            page_table=torch.zeros((2, 8), dtype=torch.int32),
            cache_seqlens_int32=None,
            cu_seqlens_q=None,
            max_seq_len_q=4,
        )
        b.target_verify_metadata = {2: m}
        b.init_forward_metadata_in_graph(_verify_batch())
        self.assertIs(m.scheduler_metadata, foreign)

    def test_layer_must_match_the_planned_shape(self):
        b = _backend()
        q = torch.zeros(1, dtype=torch.bfloat16)
        cache = torch.zeros(3, b.page_size, 2, 64, dtype=torch.bfloat16)
        self.assertTrue(b._layer_matches_scheduler_metadata(_layer(), q, cache))
        for override in (
            {"num_splits": 1},
            {"pack_gqa": True},
            {"tp_q_head_num": 16},
            {"tp_k_head_num": 4},
            {"head_dim": 128},
            {"v_head_dim": 128},
            {"logit_cap": 30.0},
        ):
            with self.subTest(**override):
                self.assertFalse(
                    b._layer_matches_scheduler_metadata(_layer(**override), q, cache)
                )
        self.assertFalse(b._layer_matches_scheduler_metadata(_layer(), q.half(), cache))
        self.assertFalse(b._layer_matches_scheduler_metadata(_layer(), q, cache[:, :1]))

    def _plan_seen_by_kernel(self, layer, q_rows=8):
        """The scheduler_metadata forward_extend passes, and the planned one."""
        b = _backend()
        b.init_forward_metadata(_verify_batch())
        m = b.forward_metadata
        m.encoder_page_table = m.page_table.clone()
        m.encoder_lens_int32 = m.cache_seqlens_int32.clone()
        m.encoder_cu_seqlens_k = m.cu_seqlens_k
        cache = torch.zeros(8, b.page_size, 2, 64, dtype=torch.bfloat16)
        b.get_paged_mha_kv_cache = lambda layer: (cache, cache)
        seen = []

        def fa(*args, ver, **kwargs):
            seen.append(kwargs.get("scheduler_metadata"))
            return torch.zeros_like(kwargs["q"])

        b.flash_attn_with_kvcache = fa
        fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, batch_size=2)
        q = torch.zeros(q_rows, 8 * 64, dtype=torch.bfloat16)
        with patch.object(flashattention_module, "is_cp_active", return_value=False):
            b.forward_extend(q, None, None, layer, fb, save_kv_cache=False)
        return seen[-1], m.scheduler_metadata

    def test_forward_extend_passes_the_plan_only_when_it_fits(self):
        seen, plan = self._plan_seen_by_kernel(_layer())
        self.assertIsNotNone(plan)
        self.assertIs(seen, plan)
        for name, override, q_rows in (
            ("sliding window", {"sliding_window_size": 16}, 8),
            ("cross attention", {"is_cross_attention": True}, 8),
            (
                "bidirectional",
                {"attn_type": AttentionType.DECODER_BIDIRECTIONAL},
                8,
            ),
            # mha_fwd plans on the real query rows, not batch x max_seqlen_q.
            ("query rows", {}, 5),
        ):
            with self.subTest(name):
                seen, _ = self._plan_seen_by_kernel(_layer(**override), q_rows)
                self.assertIsNone(seen)


if __name__ == "__main__":
    unittest.main()
