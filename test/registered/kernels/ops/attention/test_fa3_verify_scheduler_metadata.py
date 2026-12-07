"""FA3 target-verify calls with a precomputed scheduler_metadata must be
bit-identical to the same calls that plan inside mha_fwd.

The plan comes from FlashAttentionBackend._compute_verify_scheduler_metadata,
the helper the backend uses in eager and inside the CUDA graph. The reference call
has exactly the arguments forward_extend passes for target verify.

Each wrong way to build the plan (live max length instead of page-table width,
passing cu_seqlens_k_new, stale lengths) must be caught on at least one case,
or the sweep cannot tell a correct plan from a wrong one. These wrong plans
never exceed the split count mha_fwd sizes its accumulators for; a plan with a
different max_seqlen_q can, so it is not run.
"""

import itertools
import unittest
import zlib

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9

# (q heads, kv heads, head dim) per rank: Qwen3-8B at TP1/TP2, Qwen3-30B-A3B,
# Qwen3-32B, Qwen3-235B-A22B at TP4.
_HEADS = [(32, 8, 128), (16, 4, 128), (32, 4, 128), (64, 8, 128), (16, 1, 128)]


def _backend(nh, nkv, d, dtype, page_size, num_splits=0):
    from types import SimpleNamespace

    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
    from sglang.srt.mem_cache.kv.router import PlainPoolRouter
    from sglang.srt.runtime_context import get_context

    req_to_token = torch.zeros((2, 128), dtype=torch.int32, device="cuda")
    pool = SimpleNamespace(
        id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}
    )
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    allocator = SimpleNamespace(hands_out_virtual_ids=False)
    runner = SimpleNamespace(
        sliding_window_size=None,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            context_len=128,
            attention_arch=AttentionArch.MHA,
            is_local_attention_model=False,
            head_dim=d,
            hf_text_config=SimpleNamespace(
                num_attention_heads=nh, attn_logit_softcapping=None
            ),
            get_num_kv_heads=lambda tp_size: nkv,
        ),
        device="cuda",
        req_to_token_pool=SimpleNamespace(
            size=1, row_width=128, req_to_token=req_to_token
        ),
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=allocator,
        runner_ids=RunnerIds(
            req_to_token=req_to_token,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=pool,
            page_size=page_size,
            device="cuda",
        ),
        kv_cache_dtype=dtype,
        kv_cache_dtype_str="auto",
        page_size=page_size,
        is_draft_worker=False,
        attention_chunk_size=None,
    )
    with get_context().override_server_args():
        b = FlashAttentionBackend(runner)
    b.num_splits = num_splits
    return b


def _lengths(kind, bs, gen):
    if kind == "short":
        return torch.randint(1, 300, (bs,), generator=gen)
    if kind == "wide":
        return torch.randint(1, 16384, (bs,), generator=gen)
    # One long request among short ones.
    lens = torch.randint(1, 64, (bs,), generator=gen)
    lens[bs // 2] = 30000
    return lens


class _Case:
    """Verify-shaped inputs, laid out the way the backend builds them."""

    def __init__(self, bs, n_draft, page_size, heads, dtype, kind, graph_width):
        key = repr((bs, n_draft, page_size, heads, str(dtype), kind, graph_width))
        gen = torch.Generator().manual_seed(zlib.crc32(key.encode()))
        nh, nkv, d = heads
        dev = "cuda"
        self.n_draft = n_draft
        self.cache_seqlens = (_lengths(kind, bs, gen) + n_draft).to(
            device=dev, dtype=torch.int32
        )
        max_len = int(self.cache_seqlens.max())
        # Eager slices the page table to the batch max; a graph keeps the
        # static capture width.
        need_pages = -(-max_len // page_size)
        width = -(-40000 // page_size) if graph_width else need_pages
        # Rows may share pages: attention only reads the cache. Page 0 is
        # left out like the pool's padding slot.
        num_pages = max(2, (1 << 16) // page_size)
        self.page_table = torch.randint(
            1, num_pages, (bs, width), generator=gen, dtype=torch.int32
        ).to(dev)
        cgen = torch.Generator(device=dev).manual_seed(zlib.crc32(key.encode()))
        kv_shape = (num_pages, page_size, nkv, d)
        self.k_cache = (torch.randn(kv_shape, generator=cgen, device=dev) * 0.5).to(
            dtype
        )
        self.v_cache = torch.randn(kv_shape, generator=cgen, device=dev).to(dtype)
        self.q = torch.randn((bs * n_draft, nh, d), generator=cgen, device=dev).to(
            dtype
        )
        self.cu_seqlens_q = torch.arange(
            0, bs * n_draft + 1, n_draft, dtype=torch.int32, device=dev
        )
        self.cu_seqlens_k = torch.nn.functional.pad(
            torch.cumsum(self.cache_seqlens, 0, dtype=torch.int32), (1, 0)
        )

    def metadata(self):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionMetadata,
        )

        m = FlashAttentionMetadata()
        m.page_table = self.page_table
        m.cache_seqlens_int32 = self.cache_seqlens
        m.cu_seqlens_q = self.cu_seqlens_q
        m.max_seq_len_q = self.n_draft
        return m

    def run(self, scheduler_metadata=None, out=None, num_splits=0):
        from sglang.kernels.ops.attention.flash_attention_v3 import (
            flash_attn_with_kvcache,
        )

        # Same arguments as the forward_extend target-verify call.
        return flash_attn_with_kvcache(
            q=self.q,
            k_cache=self.k_cache,
            v_cache=self.v_cache,
            page_table=self.page_table,
            cache_seqlens=self.cache_seqlens,
            cu_seqlens_q=self.cu_seqlens_q,
            cu_seqlens_k_new=self.cu_seqlens_k,
            max_seqlen_q=self.n_draft,
            softmax_scale=self.q.shape[-1] ** -0.5,
            causal=True,
            window_size=(-1, -1),
            softcap=0.0,
            num_splits=num_splits,
            scheduler_metadata=scheduler_metadata,
            out=out,
        )


def _wrong_plans(b, case):
    """Plans built the ways the helper must not build them."""
    get = b._get_scheduler_metadata
    bs = case.cache_seqlens.shape[0]
    common = dict(
        batch_size=bs,
        num_heads=b.num_attention_heads,
        num_heads_k=b.num_kv_heads,
        headdim=b.head_dim,
        qkv_dtype=b.kv_cache_dtype,
        cu_seqlens_q=case.cu_seqlens_q,
        page_size=b.page_size,
        causal=True,
        num_splits=0,
    )
    width_k = case.page_table.shape[1] * b.page_size
    stale = torch.clamp(case.cache_seqlens.flip(0) // 3, min=case.n_draft)
    return {
        "live_max_len": lambda: get(
            max_seqlen_q=case.n_draft,
            max_seqlen_k=int(case.cache_seqlens.max()),
            cache_seqlens=case.cache_seqlens,
            **common,
        ),
        "cu_seqlens_k_new": lambda: get(
            max_seqlen_q=case.n_draft,
            max_seqlen_k=width_k,
            cache_seqlens=case.cache_seqlens,
            cu_seqlens_k_new=case.cu_seqlens_k,
            **common,
        ),
        "stale_lengths": lambda: get(
            max_seqlen_q=case.n_draft,
            max_seqlen_k=width_k,
            cache_seqlens=stale.contiguous(),
            **common,
        ),
    }


@unittest.skipUnless(_SM90, "FA3 scheduler metadata needs SM90")
class TestFA3VerifySchedulerMetadata(CustomTestCase):
    def _cases(self):
        grid = itertools.product(
            [1, 3, 17, 64, 160],  # batch size
            [2, 4, 8],  # draft tokens
            [1, 16, 64, 128],  # page size; 128 takes the paged-KV TMA path
            _HEADS,
            [torch.bfloat16, torch.float8_e4m3fn],
            ["short", "wide", "one_long"],
            [False, True],  # graph-width page table
            [0, 1],  # num_splits: heuristic, deterministic inference
        )
        for bs, nd, ps, heads, dtype, kind, gw, ns in grid:
            # Trim the grid: every axis value still appears many times.
            if (bs + nd + ps + heads[0] + len(kind) + gw + ns) % 5:
                continue
            yield (bs, nd, ps, heads, dtype, kind, gw, ns)

    def test_precomputed_plan_is_bit_exact_and_wrong_plans_are_caught(self):
        n_cases = 0
        caught = {}
        for bs, nd, ps, heads, dtype, kind, gw, ns in self._cases():
            n_cases += 1
            case = _Case(bs, nd, ps, heads, dtype, kind, gw)
            b = _backend(*heads, dtype, ps, num_splits=ns)
            ref = case.run(num_splits=ns)
            plan = b._compute_verify_scheduler_metadata(case.metadata(), bs)
            self.assertIsNotNone(plan)
            got = case.run(scheduler_metadata=plan, num_splits=ns)
            with self.subTest(
                bs=bs, nd=nd, ps=ps, heads=heads, dtype=dtype, kind=kind, gw=gw, ns=ns
            ):
                self.assertTrue(torch.equal(got, ref))
            if ns:
                continue  # One split: there is no split plan to get wrong.
            for name, make in _wrong_plans(b, case).items():
                try:
                    wrong = case.run(scheduler_metadata=make())
                    torch.cuda.synchronize()
                    hit = not torch.equal(wrong, ref)
                except RuntimeError:
                    hit = True
                caught[name] = caught.get(name, 0) + int(hit)
        print(f"cases={n_cases} wrong_plans_caught={caught}")
        for name, hits in caught.items():
            self.assertGreater(hits, 0, f"no case tells a {name} plan apart")

    def test_graph_planned_in_graph_is_bit_exact(self):
        """Plan inside the captured graph, as init_forward_metadata_in_graph
        does, with several layers sharing the plan; then replay with new
        lengths. A plan made once outside the graph goes stale."""
        heads, dtype, ps, bs, nd, layers = (64, 8, 128), torch.bfloat16, 16, 24, 4, 4
        case = _Case(bs, nd, ps, heads, dtype, "wide", graph_width=True)
        b = _backend(*heads, dtype, ps)
        m = case.metadata()
        outs = [torch.empty_like(case.q) for _ in range(layers)]
        stale_out = torch.empty_like(case.q)
        stale_plan = b._compute_verify_scheduler_metadata(m, bs)

        def forward():
            plan = b._compute_verify_scheduler_metadata(m, bs)
            for out in outs:
                case.run(scheduler_metadata=plan, out=out)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward()
            case.run(scheduler_metadata=stale_plan, out=stale_out)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            forward()
        stale_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(stale_graph, stream=stream):
            case.run(scheduler_metadata=stale_plan, out=stale_out)

        gen = torch.Generator().manual_seed(7)
        stale_detected = 0
        for step in range(6):
            kind = ("short", "wide", "one_long")[step % 3]
            live = (_lengths(kind, bs, gen) + nd).to("cuda", torch.int32)
            case.cache_seqlens.copy_(live)
            case.cu_seqlens_k.copy_(
                torch.nn.functional.pad(
                    torch.cumsum(live, 0, dtype=torch.int32), (1, 0)
                )
            )
            ref = case.run()
            graph.replay()
            stale_graph.replay()
            torch.cuda.synchronize()
            stale_detected += int(not torch.equal(stale_out, ref))
            for layer, out in enumerate(outs):
                with self.subTest(step=step, layer=layer):
                    self.assertTrue(torch.equal(out, ref))
        self.assertGreater(stale_detected, 0, "a stale plan was never caught")


if __name__ == "__main__":
    unittest.main()
