# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A long hybrid restore whose full-attention chunks are not yet readable.

A full-attention plus Mamba prompt of 124,935 tokens keeps its only recurrent
state at the partial tail, 124,928. While its full-attention chunks are
pending, whether a secondary-tier promotion or a GPU-to-CPU store is in flight,
the restore must wait without loading, then reach the tail once the chunks are
readable or recompute once they are gone.
"""

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockOffloadingSpec,
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.utils import as_single_stage, create_request
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

_BLOCK_SIZE = 1600
_NUM_TOKENS = 124_935
_TAIL = 124_928


def _make_scheduler(
    manager: CPUOffloadingManager | None = None,
) -> OffloadingConnectorScheduler:
    vllm_config = _make_vllm_config(extra_config={"self_describing_kv_events": True})
    vllm_config.cache_config.block_size = _BLOCK_SIZE
    vllm_config.cache_config.prefix_match_unit = 16
    vllm_config.model_config.max_model_len = 262_144
    kv_cache_config = KVCacheConfig(
        num_blocks=400,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["full_layer"],
                AttentionSpec(
                    block_size=_BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["mamba_layer"],
                mamba_layer(
                    block_size=_BLOCK_SIZE,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )
    kv_cache_config.cache_hit_alignment_tokens = 16
    kv_cache_config = as_single_stage(kv_cache_config)
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    if manager is not None:
        spec.manager = manager
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    assert scheduler.config.supports_partial_tail
    return scheduler


def _restore(scheduler, request, lookup_at_step, on_step=lambda step: None):
    """Ask for the hit once per step until it converges; the first step's
    lookup has not converged yet. No load may be prepared along the way."""
    loads = []

    def prepare_load(keys, positions, req_context):
        loads.append(list(keys))
        raise AssertionError("no load is prepared during the lookup")

    step = 0

    def lookup(keys, req_context, **kwargs):
        if step == 0:
            return [LookupResult.RETRY] * len(keys)
        return [lookup_at_step(step, key) for key in keys]

    scheduler.manager.lookup = lookup
    scheduler.manager.prepare_load = prepare_load
    hits: list[int | None] = []
    while not hits or hits[-1] is None:
        hits.append(scheduler.get_num_new_matched_tokens(request, 0)[0])
        step += 1
        on_step(step)
    assert loads == []
    return hits


def _new_request(scheduler):
    request = create_request(num_tokens=_NUM_TOKENS, block_size=16)
    scheduler.on_new_request(request)
    req_status = scheduler._req_status[request.request_id]
    stored = list(req_status.group_states[0].offload_keys[: _NUM_TOKENS // _BLOCK_SIZE])
    stored.extend(
        req_status.register_boundary_key(group_config, _TAIL)
        for group_config in scheduler.config.kv_group_configs
    )
    return request, req_status, stored


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("promoted", "expected"),
    [(True, [None, None, _TAIL]), (False, [None, None, 0])],
    ids=["promoted", "promotion_failed"],
)
def test_long_hybrid_restore_waits_for_promotion(promoted, expected):
    """Every stored key reports HIT_PENDING while its promotion from a
    secondary tier runs, then HIT once promoted or MISS once it failed."""
    scheduler = _make_scheduler()
    request, req_status, stored = _new_request(scheduler)

    def lookup_at_step(step, key):
        if key not in stored:
            return LookupResult.MISS
        if step == 1:
            return LookupResult.HIT_PENDING
        return LookupResult.HIT if promoted else LookupResult.MISS

    assert _restore(scheduler, request, lookup_at_step) == expected
    assert req_status.partial_tail_boundary == (_TAIL if promoted else None)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("stored_ok", "expected"),
    [(True, [None, None, _TAIL]), (False, [None, None, 0])],
    ids=["store_landed", "store_pending"],
)
def test_long_hybrid_restore_waits_for_in_flight_store(stored_ok, expected):
    """A CPU tier whose GPU-to-CPU store of every key is still in flight
    reports them pending; the restore waits for the store to complete, then
    reaches the tail, or recomputes once a failed store removed the keys."""
    manager = CPUOffloadingManager(num_chunks=128, store_threshold=0)
    scheduler = _make_scheduler(manager)
    request, req_status, stored = _new_request(scheduler)
    writer = ReqContext(req_id="writer")
    manager.on_new_request(writer)
    positions = [(i + 1) * _BLOCK_SIZE for i in range(len(stored) - 2)] + [_TAIL] * 2
    out = manager.prepare_store(
        stored, positions, writer, trigger=StoreTrigger.ON_COMPUTE
    )
    assert out is not None and list(out.keys_to_store) == stored
    real_lookup = manager.lookup

    def complete_after_pending_step(step):
        if step == 2:
            manager.complete_store(
                stored,
                positions,
                writer,
                trigger=StoreTrigger.ON_COMPUTE,
                success=stored_ok,
            )

    hits = _restore(
        scheduler,
        request,
        lambda step, key: real_lookup([key], req_status.make_req_context())[0],
        complete_after_pending_step,
    )
    assert hits == expected
    assert req_status.partial_tail_boundary == (_TAIL if stored_ok else None)
