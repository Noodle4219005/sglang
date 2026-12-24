"""Prefill forwards that only fill the KV cache.

A prompt longer than ``chunked_prefill_size`` is prefilled in several forwards,
and only the last one yields a token. In the others nothing reads the last
layer's attention output, so once that layer stores its K/V the rest of the
forward (attention, o_proj, FFN, final norm, LM head and sampling) is skipped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import (
    get_exec,
    get_observability,
    get_parallel,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


def batch_only_fills_kv(batch: ForwardBatch) -> bool:
    """Whether no row of this batch needs an output, decided from host metadata."""
    return (
        batch.forward_mode == ForwardMode.EXTEND
        # Not contains_last_prefill_chunk, which ignores running decode rows.
        and bool(batch.extend_is_final_cpu)
        and not any(batch.extend_is_final_cpu)
        and not batch.return_logprob
        and batch.capture_hidden_mode in (None, CaptureHiddenMode.NULL)
        and not batch.return_hidden_states_before_norm
        and not batch.return_pooled_hidden_states
        and batch.spec_info is None
    )


def resolve_kv_only_layer_id(
    batch: ForwardBatch, model_runner: ModelRunner
) -> Optional[int]:
    """The layer this forward may stop at, or None to run it in full."""
    model = model_runner.model
    if not getattr(model, "supports_kv_only_prefill", False) or not batch_only_fills_kv(
        batch
    ):
        return None
    parallel = get_parallel()
    execution = get_exec()
    observability = get_observability()
    if (
        not model_runner.is_generation
        or model_runner.is_draft_worker
        or not model_runner.spec_algorithm.is_none()
        # Debug features that read module outputs or run at the end of a forward.
        or model_runner.forward_observer is not None
        or model_runner.canary_manager is not None
        or observability.forward_hooks
        or observability.debug_tensor_dump_output_folder is not None
        or model.capture_aux_hidden_states
        or parallel.tp_size != 1
        or parallel.pp_size != 1
        or parallel.dp_size != 1
        or parallel.attn_cp_size != 1
        or execution.overlap.enable_two_batch_overlap
        or execution.graph.cuda_graph_config.prefill.backend
        not in (Backend.BREAKABLE, Backend.DISABLED)
        or not model_runner.attn_backend.resolve(
            batch.forward_mode
        ).supports_kv_only_extend
    ):
        return None
    return model.end_layer - 1
