# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Reserve decode-side verification rows outside the public context limit.

Graph-only fine-grained TP needs every DP rank to replay a captured decode
graph.  Near the context limit the scheduler otherwise shortens a speculative
verification step below ``1 + num_speculative_tokens`` and the whole DP group
falls back to eager execution.  This module gives those verification rows a
private engine-side capacity while keeping the public model context and the
output stopping limit unchanged.
"""

from __future__ import annotations

import math
from functools import wraps
from typing import Any

from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

_PUBLIC_ASYNC_STOP_GUARD_SCHEDULERS = frozenset(
    {
        "vllm_ascend.core.recompute_scheduler.RecomputeScheduler",
        "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler",
        "vllm_ascend.core.recompute_scheduler.DyntraLBRecomputeScheduler",
        "vllm_ascend.core.recompute_scheduler.AsyncDyntraLBRecomputeScheduler",
        "vllm_ascend.core.dyntra_lb_scheduler.DyntraLBScheduler",
        "vllm_ascend.core.dyntra_lb_scheduler.AsyncDyntraLBScheduler",
    }
)


def get_verification_capacity_limits(scheduler_config: Any) -> tuple[int, int] | None:
    """Return ``(public_max_model_len, verification_capacity)`` when configured."""
    public_limit = getattr(scheduler_config, "public_max_model_len", None)
    capacity = getattr(scheduler_config, "decode_verification_capacity", None)
    if public_limit is None or capacity is None:
        return None
    return int(public_limit), int(capacity)


def _set_verification_capacity_limits(scheduler_config: Any, public_limit: int, capacity: int) -> None:
    object.__setattr__(scheduler_config, "public_max_model_len", public_limit)
    object.__setattr__(scheduler_config, "decode_verification_capacity", capacity)


def _scheduler_has_public_async_stop_guard(scheduler_config: Any) -> bool:
    from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig

    if isinstance(scheduler_config, RecomputeSchedulerConfig):
        return True
    scheduler_cls = getattr(scheduler_config, "scheduler_cls", None)
    if isinstance(scheduler_cls, str):
        return scheduler_cls in _PUBLIC_ASYNC_STOP_GUARD_SCHEDULERS
    if isinstance(scheduler_cls, type):
        qualname = f"{scheduler_cls.__module__}.{scheduler_cls.__qualname__}"
        return qualname in _PUBLIC_ASYNC_STOP_GUARD_SCHEDULERS
    return False


def apply_scheduler_verification_capacity_patch() -> None:
    """Patch upstream Scheduler so non-Recompute/Dyntra schedulers also work."""
    from vllm.v1.core.sched.scheduler import Scheduler

    original_init = Scheduler.__init__
    if not getattr(original_init, "_ascend_verification_capacity", False):

        @wraps(original_init)
        def init_with_verification_capacity(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if getattr(self, "_ascend_handles_verification_capacity", False):
                return
            limits = get_verification_capacity_limits(self.scheduler_config)
            if limits is None:
                return
            public_limit, capacity = limits
            # Upstream Scheduler.schedule() clamps and pads against
            # self.max_model_len. Keep it at the private verification capacity
            # and restore public_limit only inside _update_request_with_output().
            self._ascend_public_max_model_len = public_limit
            self.verification_capacity = capacity
            self.max_model_len = capacity

        init_with_verification_capacity._ascend_verification_capacity = True  # type: ignore[attr-defined]
        Scheduler.__init__ = init_with_verification_capacity

    original_update = Scheduler._update_request_with_output
    if not getattr(original_update, "_ascend_verification_capacity", False):

        @wraps(original_update)
        def update_with_public_limit(self, request, new_token_ids, is_stale=False):
            public_limit = getattr(self, "_ascend_public_max_model_len", None)
            if public_limit is None:
                return original_update(self, request, new_token_ids, is_stale=is_stale)
            orig_max_model_len = self.max_model_len
            self.max_model_len = public_limit
            try:
                return original_update(self, request, new_token_ids, is_stale=is_stale)
            finally:
                self.max_model_len = orig_max_model_len

        update_with_public_limit._ascend_verification_capacity = True  # type: ignore[attr-defined]
        Scheduler._update_request_with_output = update_with_public_limit


def _decode_graph_is_full(config: Any) -> bool:
    from vllm.config import CUDAGraphMode

    mode = config.compilation_config.cudagraph_mode
    decode_mode = mode.decode_mode() if hasattr(mode, "decode_mode") else mode
    return decode_mode == CUDAGraphMode.FULL


def compute_verification_capacity(config: Any) -> int | None:
    """Return the internal verification limit, or ``None`` when inactive.

    The public limit stays available as ``config.model_config.max_model_len``
    until :func:`reserve_verification_capacity` raises the engine-private
    storage limit.  Call this only after the final configuration has been
    validated (in particular after fine-grained TP downgrade checks and final
    cudagraph-mode selection).
    """
    spec = getattr(config, "speculative_config", None)
    if spec is None:
        return None
    if getattr(spec, "num_speculative_tokens", 0) <= 0:
        return None
    if getattr(spec, "enable_adaptive_verification", False):
        return None
    uses_dynamic = getattr(spec, "uses_dynamic_speculative_decoding", None)
    if callable(uses_dynamic) and uses_dynamic():
        return None

    target = config.model_config
    if getattr(target, "enforce_eager", False):
        return None
    if getattr(target, "original_max_model_len", None) == -1:
        return None

    kv_transfer = getattr(config, "kv_transfer_config", None)
    if (
        kv_transfer is None
        or getattr(kv_transfer, "kv_role", None) != "kv_consumer"
        or not getattr(kv_transfer, "is_kv_consumer", False)
        or getattr(kv_transfer, "is_kv_producer", False)
    ):
        return None

    scheduler = config.scheduler_config

    parallel = config.parallel_config
    if parallel.data_parallel_size <= 1 or parallel.pipeline_parallel_size != 1:
        return None

    if not _decode_graph_is_full(config):
        return None

    from vllm_ascend.ascend_config import get_ascend_config

    if not get_ascend_config().finegrained_tp_config.requires_graph(config):
        return None

    # K > 0.  This is independent of the speculative method: any fixed
    # verification width near the context limit can miss the captured graph.
    # Async scheduling can keep one verification step in flight; its drafts
    # must remain schedulable until rejection rolls them back.
    # Upstream AsyncScheduler does not cap its early-stop guard at the public
    # limit, so reserve one extra sampled-token slot for that check.
    num_spec = int(spec.num_speculative_tokens)
    public_limit = int(target.max_model_len)
    if scheduler.async_scheduling:
        extra = 2 * num_spec if _scheduler_has_public_async_stop_guard(scheduler) else 2 * num_spec + 1
    else:
        extra = num_spec
    return public_limit + extra


def _allocation_alignment(config: Any, public_max_model_len: int) -> int:
    """Keep internal storage aligned with the existing hybrid block geometry."""
    block_size = int(config.cache_config.block_size)
    alignment = block_size
    mamba_block_size = getattr(config.cache_config, "mamba_block_size", None)
    # With prefix caching disabled this is derived from max_model_len and is
    # changed to the internal allocation below.  With prefix caching enabled
    # it is a real cache granularity and must stay unchanged.
    if config.cache_config.enable_prefix_caching and mamba_block_size not in (None, public_max_model_len):
        alignment = math.lcm(alignment, int(mamba_block_size))
    return alignment


def reserve_verification_capacity(config: Any) -> None:
    """Apply the private capacity before workers and KV cache planning start.

    Only the engine subprocess mutates its config here.  The API server and
    the scheduler's public stopping limit continue to use the user-visible
    ``max_model_len``.
    """
    capacity = compute_verification_capacity(config)
    if capacity is None:
        return

    scheduler = config.scheduler_config
    if get_verification_capacity_limits(scheduler) is not None:
        return

    public_limit = int(config.model_config.max_model_len)
    alignment = _allocation_alignment(config, public_limit)
    # Round allocation, not the scheduling limit.  An unaligned context-sized
    # Mamba block can inflate the hybrid KV group LCM and graph workspace.
    allocation = int(round_up(capacity, alignment))

    _set_verification_capacity_limits(scheduler, public_limit, capacity)
    apply_scheduler_verification_capacity_patch()

    # Keep the public config unchanged.  This engine-private limit only sizes
    # workers, request state, block tables and KV planning for verification
    # rows that the scheduler is allowed to issue.
    config.model_config.max_model_len = allocation
    draft = getattr(config.speculative_config, "draft_model_config", None)
    if draft is not None:
        draft.max_model_len = allocation
    if not config.cache_config.enable_prefix_caching:
        config.cache_config.mamba_block_size = allocation

    logger.info(
        "Reserved internal verification capacity for graph-only fine-grained TP: "
        "public max_model_len=%d, verification capacity=%d, aligned allocation=%d",
        public_limit,
        capacity,
        allocation,
    )
