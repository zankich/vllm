# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import mmap
import uuid
from dataclasses import replace
from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheLayout,
    KVCacheTensor,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    StoreTrigger,
    TransferResult,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)

NUM_BLOCKS = 10
BLOCK_SIZE = 16
NUM_KV_HEADS = 4
HEAD_SIZE = 64
DTYPE = torch.float16
DEVICE_TYPE = current_platform.device_type

# Attention backends to test
ATTN_BACKENDS: list[str] = []
if current_platform.is_cuda():
    ATTN_BACKENDS = [
        "FLASH_ATTN",
        "FLEX_ATTENTION",
        "FLASHINFER",
        "TRITON_ATTN",
    ]
elif current_platform.is_rocm():
    ATTN_BACKENDS = ["TRITON_ATTN"]
elif current_platform.is_xpu():
    ATTN_BACKENDS = ["TRITON_ATTN", "FLASH_ATTN"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _allocate_kv_caches(
    kv_cache_config: KVCacheConfig,
    attn_groups: list[list],
    device: torch.device,
):
    """Allocate kv_caches exactly as the model runner does at startup."""
    from vllm.v1.worker.utils import allocate_kv_cache

    kernel_block_sizes = [BLOCK_SIZE] * len(kv_cache_config.kv_cache_groups)
    return allocate_kv_cache(
        kv_cache_config, device, KVCacheLayout.LBNHC, kernel_block_sizes
    )


def _single_rank_vllm_config(total_kv_heads: int):
    """A one-rank (TP=1) parallel config, as canonical mappings are derived
    from it."""
    vllm_config = MagicMock()
    parallel_config = vllm_config.parallel_config
    parallel_config.tensor_parallel_size = 1
    parallel_config.max_dcp_size = 1
    parallel_config.prefill_context_parallel_size = 1
    parallel_config.cp_kv_cache_interleave_size = 1
    parallel_config.world_size = 1
    parallel_config.rank = 0
    vllm_config.model_config.get_total_num_kv_heads.return_value = total_kv_heads
    return vllm_config


def _make_worker(
    kv_cache_config: KVCacheConfig,
    replicated_layout: bool = False,
    rank: int = 0,
    canonical_layout: bool = False,
    config_replicated_layout: bool = True,
    store_triggers: tuple[StoreTrigger, ...] = (StoreTrigger.ON_COMPUTE,),
):
    """Create an OffloadingConnectorWorker with mocked dependencies."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    spec = MagicMock(spec=OffloadingSpec)
    spec.replicated_layout = replicated_layout
    spec.async_init = False
    spec.store_triggers = store_triggers
    spec.config = MagicMock()
    spec.config.replicated_layout = replicated_layout and config_replicated_layout
    spec.config.canonical_layout = canonical_layout
    spec.config.parallel.rank = rank
    spec.config.parallel.local_world_size = 4
    spec.get_worker.return_value = MagicMock()

    worker = OffloadingConnectorWorker(
        spec=spec,
        vllm_config=_single_rank_vllm_config(NUM_KV_HEADS),
        kv_cache_config=kv_cache_config,
    )
    worker.worker = MagicMock()

    page_size = 128
    tensor = torch.zeros(NUM_BLOCKS, page_size, dtype=torch.int8, device=DEVICE_TYPE)
    worker._kv_caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=tensor, page_size_bytes=page_size)],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]
        ],
    )

    return worker, spec


def _store_metadata(
    job_id: int,
    *,
    src_block_id: int = 0,
    dst_spec: LoadStoreSpec | None = None,
    jobs_to_flush: set[int] | None = None,
) -> OffloadingConnectorMetadata:
    return OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={
            job_id: TransferJob(
                req_id="req",
                src_spec=GPULoadStoreSpec(
                    [src_block_id], group_sizes=(1,), block_indices=(0,)
                ),
                dst_spec=dst_spec if dst_spec is not None else LoadStoreSpec(),
            )
        },
        jobs_to_flush=jobs_to_flush,
    )


def _load_metadata(job_id: int, sync: bool = False) -> OffloadingConnectorMetadata:
    return OffloadingConnectorMetadata(
        load_jobs={
            job_id: TransferJob(
                req_id="req",
                src_spec=LoadStoreSpec(),
                dst_spec=GPULoadStoreSpec([0], group_sizes=(1,), block_indices=(0,)),
                sync=sync,
            )
        },
        store_jobs={},
    )


def _empty_metadata() -> OffloadingConnectorMetadata:
    return OffloadingConnectorMetadata(load_jobs={}, store_jobs={})


def _offloading_config(rank: int = 0) -> OffloadingConfig:
    return OffloadingConfig(
        groups=(),
        worker_kv_bytes_per_block=0,
        enable_kv_cache_events=False,
        extra_config={},
        engine_id="test-engine",
        model=OffloadingModelConfig(name="test-model", dtype="float16"),
        cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=2,
            local_world_size=2,
            tp_size=2,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
    )


class BareExternalOffloadingSpec(OffloadingSpec):
    def get_manager(self, offloading_parent) -> OffloadingManager:
        raise NotImplementedError

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("rank", "config_replicated"), [(1, True), (4, False)])
def test_prepare_store_kv_non_writer_marks_completed_without_submit(
    rank, config_replicated
):
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=True,
        config_replicated_layout=config_replicated,
        rank=rank,
    )

    worker.prepare_store_kv(_store_metadata(7))
    worker.start_kv_transfers(_empty_metadata())

    assert worker._unsubmitted_store_jobs == []
    assert worker.worker is not None
    worker.worker.submit_store.assert_not_called()
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {7: 1}


@pytest.mark.parametrize(
    "rank,canonical_layout", [(0, False), (4, False), (0, True), (1, True)]
)
def test_prepare_store_kv_writer_submits_store(rank, canonical_layout):
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=True,
        rank=rank,
        canonical_layout=canonical_layout,
    )

    worker.prepare_store_kv(_store_metadata(8))
    assert worker.build_connector_worker_meta() is None
    worker.start_kv_transfers(_empty_metadata())

    assert worker.worker is not None
    worker.worker.submit_store.assert_called_once()


def test_prepare_store_kv_non_replicated_rank_gt_zero_queues_store():
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=False,
        rank=1,
    )

    worker.prepare_store_kv(_store_metadata(9))
    assert worker.build_connector_worker_meta() is None
    assert len(worker._unsubmitted_store_jobs) == 1

    worker.start_kv_transfers(_empty_metadata())

    assert worker.worker is not None
    worker.worker.submit_store.assert_called_once()
    assert worker._unsubmitted_store_jobs == []


def test_handle_preemptions_non_writer_acks_flushed_store():
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=True,
        rank=1,
    )
    metadata = _store_metadata(10)
    metadata.jobs_to_flush = {10}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    worker.worker.submit_store.assert_not_called()
    worker.worker.make_compute_wait.assert_called_once_with({10})
    worker.worker.wait.assert_not_called()
    assert metadata.store_jobs == {}
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {10: 1}


def test_start_kv_transfers_non_writer_still_submits_load():
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=True,
        rank=1,
    )

    worker.start_kv_transfers(_load_metadata(10))

    assert worker.worker is not None
    worker.worker.submit_load.assert_called_once()
    assert worker.build_connector_worker_meta() is None


@pytest.mark.parametrize("sync", [False, True])
def test_load_completion(sync: bool):
    """Sync loads are submitted expedited and waited on, skip
    finished_recving, and count as loads."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )

    worker.start_kv_transfers(_load_metadata(11, sync=sync))

    assert worker.worker is not None
    worker.worker.submit_load.assert_called_once()
    expedited = worker.worker.submit_load.call_args.kwargs.get("expedited", False)
    assert expedited == sync
    if sync:
        worker.worker.wait.assert_called_once_with({11})
    else:
        worker.worker.wait.assert_not_called()

    worker.worker.get_finished.return_value = [
        TransferResult(job_id=11, success=True, transfer_size=64, transfer_time=0.5)
    ]
    assert worker.get_finished(set()) == (set(), set() if sync else {"req"})
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {11: 1}
    assert meta.transfer_stats.load.bytes == 64
    assert meta.transfer_stats.store.is_empty()


def _kv_cache_config(num_groups: int) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[MagicMock() for _ in range(num_groups)],
    )


def _failed(job_id: int) -> list[TransferResult]:
    return [TransferResult(job_id=job_id, success=False)]


def test_failed_store_is_dropped_and_still_completes():
    """A failed store is a future cache miss, not an error.

    It must still be marked completed, or the scheduler's per-job pending
    count never reaches zero, and marked failed so it is not published.
    """
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(11))
    worker.start_kv_transfers(_empty_metadata())
    worker.worker.get_finished.return_value = _failed(11)

    finished_sending, finished_recving = worker.get_finished(set())

    assert finished_sending == set()
    assert finished_recving == set()
    assert worker.take_failed_recving() == set()
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {11: 1}
    assert meta.failed_jobs == {11}


def test_failed_load_fails_its_request():
    """A failed load leaves undefined KV in its destination blocks.

    The request is reported as finished, per the base contract, and as failed,
    which the scheduler handles for any number of KV cache groups.
    """
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.start_kv_transfers(_load_metadata(12))
    worker.worker.get_finished.return_value = _failed(12)

    _, finished_recving = worker.get_finished(set())

    assert finished_recving == {"req"}
    assert worker.take_failed_recving() == set()
    assert worker.get_block_ids_with_load_errors() == {0}
    assert worker.get_block_ids_with_load_errors() == set()
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {12: 1}
    assert meta.failed_jobs == {12}


def test_failed_sync_load_raises():
    """A sync load's request already ran on the KV it was meant to load."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.start_kv_transfers(_load_metadata(13, sync=True))
    worker.worker.get_finished.return_value = _failed(13)

    with pytest.raises(RuntimeError, match="sync load job 13 failed"):
        worker.get_finished(set())


def test_store_submit_rejected_marks_it_failed():
    """A direction that stopped taking work must not trip the connector's assert."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(14))
    worker.worker.submit_store.return_value = False

    worker.start_kv_transfers(_empty_metadata())

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {14: 1}
    assert meta.failed_jobs == {14}


def test_async_load_submit_rejected_fails_its_request():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.worker.submit_load.return_value = False
    worker.worker.get_finished.return_value = []

    worker.start_kv_transfers(_load_metadata(15))

    _, finished_recving = worker.get_finished(set())
    assert finished_recving == {"req"}
    assert worker.take_failed_recving() == set()
    assert worker.get_block_ids_with_load_errors() == {0}
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {15: 1}
    assert meta.failed_jobs == {15}


def test_sync_load_submit_rejected_raises():
    """A sync load's request runs this step, so a rejection must fail loudly."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.worker.submit_load.return_value = False

    with pytest.raises(RuntimeError, match="sync load job 16 failed"):
        worker.start_kv_transfers(_load_metadata(16, sync=True))


def test_fatal_store_is_reported_as_fatal():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(17))
    worker.start_kv_transfers(_empty_metadata())
    worker.worker.get_finished.return_value = [
        TransferResult(job_id=17, success=False, fatal=True)
    ]

    worker.get_finished(set())

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.failed_jobs == {17}
    assert meta.fatal_jobs == {17}


def test_fatal_load_is_terminal():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.start_kv_transfers(_load_metadata(18))
    worker.worker.get_finished.return_value = [
        TransferResult(job_id=18, success=False, fatal=True)
    ]

    with pytest.raises(RuntimeError, match="load job 18 failed fatally"):
        worker.get_finished(set())


def test_async_load_failure_with_multiple_groups_uses_failed_recving():
    worker, _ = _make_worker(_kv_cache_config(2))
    worker.start_kv_transfers(_load_metadata(20))
    worker.worker.get_finished.return_value = _failed(20)

    _, finished_recving = worker.get_finished(set())

    assert finished_recving == {"req"}
    assert worker.take_failed_recving() == {"req"}
    assert worker.get_block_ids_with_load_errors() == set()


def test_offloading_connector_worker_accepts_plugin_spec_default_layout():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    spec = BareExternalOffloadingSpec(_offloading_config(rank=1))

    OffloadingConnectorWorker(
        spec=spec,
        vllm_config=_single_rank_vllm_config(NUM_KV_HEADS),
        kv_cache_config=KVCacheConfig(
            num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
        ),
    )

    assert spec.replicated_layout is False


@pytest.mark.parametrize("backend", ATTN_BACKENDS)
def test_register_kv_caches(backend):
    """Test register_kv_caches with multiple groups covering all layer types.

    Creates one FullAttention group, one MLA group, one Mamba group, and
    one Mamba-padded group. Each group has GROUP_SIZE layers.

    KVCacheTensors mirror the real allocation in kv_cache_utils.py: each group is one
    run of the shared allocation starting at offset 0, so layer i of every group
    aliases the same bytes.

    Verifies that the canonicalized CanonicalKVCaches has the correct
    block tensors, tensor_idx references, and page sizes across all groups.
    """
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerBackend,
    )
    from vllm.v1.worker.utils import AttentionGroup

    MLA_HEAD_SIZE = NUM_KV_HEADS * HEAD_SIZE * 2

    # padded mamba (missing HEAD_SIZE)
    CONV_STATE_SHAPE = (BLOCK_SIZE * NUM_KV_HEADS, HEAD_SIZE)
    UNALIGNED_SSM_STATE_SHAPE = (BLOCK_SIZE * NUM_KV_HEADS - 1, HEAD_SIZE)

    PAGE_SIZE_BYTES = 2 * BLOCK_SIZE * NUM_KV_HEADS * HEAD_SIZE * get_dtype_size(DTYPE)
    unaligned_mamba_page_size = PAGE_SIZE_BYTES - HEAD_SIZE * get_dtype_size(DTYPE)

    # unpadded mamba (fills page exactly)
    ALIGNED_SSM_STATE_SHAPE = (BLOCK_SIZE * NUM_KV_HEADS, HEAD_SIZE)

    backend_cls = AttentionBackendEnum[backend].get_class()
    indexer_backend_cls = cast(type[AttentionBackend], DeepseekV32IndexerBackend)

    attn_spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    mla_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=MLA_HEAD_SIZE,
        dtype=DTYPE,
    )
    unaligned_mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=(CONV_STATE_SHAPE, UNALIGNED_SSM_STATE_SHAPE),
        dtypes=(DTYPE, DTYPE),
        page_size_padded=PAGE_SIZE_BYTES,
    )
    aligned_mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=(CONV_STATE_SHAPE, ALIGNED_SSM_STATE_SHAPE),
        dtypes=(DTYPE, DTYPE),
        page_size_padded=PAGE_SIZE_BYTES,
    )

    assert attn_spec.page_size_bytes == PAGE_SIZE_BYTES
    assert mla_spec.page_size_bytes == PAGE_SIZE_BYTES
    assert unaligned_mamba_spec.page_size_bytes == PAGE_SIZE_BYTES
    assert aligned_mamba_spec.page_size_bytes == PAGE_SIZE_BYTES

    GROUP_SIZE = 3

    # -- Build per-group layer info ----------------------------------------
    layer_idx = 0

    attn_layer_names = []
    for _ in range(GROUP_SIZE):
        attn_layer_names.append(f"model.layers.{layer_idx}.self_attn")
        layer_idx += 1

    mla_layer_names = []
    for _ in range(GROUP_SIZE):
        mla_layer_names.append(f"model.layers.{layer_idx}.self_attn")
        layer_idx += 1

    unaligned_mamba_layer_names = []
    for _ in range(GROUP_SIZE):
        unaligned_mamba_layer_names.append(f"model.layers.{layer_idx}.mamba_unpadded")
        layer_idx += 1

    aligned_mamba_layer_names = []
    for _ in range(GROUP_SIZE - 1):
        aligned_mamba_layer_names.append(f"model.layers.{layer_idx}.mamba_padded")
        layer_idx += 1

    layer_groups = [
        attn_layer_names,
        mla_layer_names,
        unaligned_mamba_layer_names,
        aligned_mamba_layer_names,
    ]

    kv_cache_tensors: list[KVCacheTensor] = [
        KVCacheTensor(
            size=PAGE_SIZE_BYTES * NUM_BLOCKS * GROUP_SIZE,
            layers=group_layer_names,
            layer_stride=PAGE_SIZE_BYTES * NUM_BLOCKS,
            block_stride=PAGE_SIZE_BYTES,
        )
        for group_layer_names in layer_groups
    ]

    kv_cache_groups = [
        make_kv_cache_group(attn_layer_names, attn_spec),
        make_kv_cache_group(mla_layer_names, mla_spec),
        make_kv_cache_group(unaligned_mamba_layer_names, unaligned_mamba_spec),
        make_kv_cache_group(aligned_mamba_layer_names, aligned_mamba_spec),
    ]

    attn_groups = [
        [
            AttentionGroup(
                backend=backend_cls,
                layer_names=attn_layer_names,
                kv_cache_spec=attn_spec,
                kv_cache_group_id=0,
            ),
            AttentionGroup(
                backend=indexer_backend_cls,
                layer_names=mla_layer_names,
                kv_cache_spec=mla_spec,
                kv_cache_group_id=1,
            ),
            AttentionGroup(
                backend=indexer_backend_cls,  # unused for mamba
                layer_names=unaligned_mamba_layer_names,
                kv_cache_spec=unaligned_mamba_spec,
                kv_cache_group_id=2,
            ),
            AttentionGroup(
                backend=indexer_backend_cls,  # unused for mamba
                layer_names=aligned_mamba_layer_names,
                kv_cache_spec=aligned_mamba_spec,
                kv_cache_group_id=3,
            ),
        ]
    ]

    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
    )

    kv_caches = _allocate_kv_caches(
        kv_cache_config,
        attn_groups,
        device=torch.device(f"{DEVICE_TYPE}:0"),
    )

    worker, spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = spec.get_worker.call_args[0][0]
    assert isinstance(canonical, CanonicalKVCaches)

    # -- Expected block tensors ----------------------------------------------
    # All tensors have the same padded page size (PAGE_SIZE_BYTES).
    # Tensor 0: shared by attn[0], mla[0], mamba_unaligned[0], mamba_aligned[0]
    # Tensor 1: shared by attn[1], mla[1], mamba_unaligned[1], mamba_aligned[1]
    # Tensor 2: shared by attn[2], mla[2], mamba_unaligned[2]
    #           (mamba_aligned has only GROUP_SIZE-1 = 2 layers)
    expected_tensors = [
        (NUM_BLOCKS, PAGE_SIZE_BYTES),
        (NUM_BLOCKS, PAGE_SIZE_BYTES),
        (NUM_BLOCKS, PAGE_SIZE_BYTES),
    ]

    # -- Expected group data refs (order matches kv_cache_groups) -------------
    ref = CanonicalKVCacheRef
    expected_group_refs = [
        # attn group: layers attn[0..2] → tensors 0,1,2 with full page size
        [
            ref(tensor_idx=0, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=1, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=2, page_size_bytes=PAGE_SIZE_BYTES),
        ],
        # mla group: layers mla[0..2] → tensors 0,1,2 with full page size
        [
            ref(tensor_idx=0, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=1, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=2, page_size_bytes=PAGE_SIZE_BYTES),
        ],
        # unaligned mamba group: layers [0..2] → tensors 0,1,2 with unaligned page
        [
            ref(tensor_idx=0, page_size_bytes=unaligned_mamba_page_size),
            ref(tensor_idx=1, page_size_bytes=unaligned_mamba_page_size),
            ref(tensor_idx=2, page_size_bytes=unaligned_mamba_page_size),
        ],
        # aligned mamba group: layers [0..1] → tensors 0,1 with full page size
        [
            ref(tensor_idx=0, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=1, page_size_bytes=PAGE_SIZE_BYTES),
        ],
    ]

    # Verify block tensors
    assert len(canonical.tensors) == len(expected_tensors)
    for block_tensor, (exp_num_blocks, exp_page_size) in zip(
        canonical.tensors, expected_tensors
    ):
        tensor = block_tensor.tensor
        assert tensor.dtype == torch.int8
        assert tensor.shape == (exp_num_blocks, exp_page_size)
        assert block_tensor.page_size_bytes == exp_page_size

    # Verify group data refs
    assert len(canonical.group_data_refs) == len(expected_group_refs)
    for actual_refs, exp_refs in zip(canonical.group_data_refs, expected_group_refs):
        assert len(actual_refs) == len(exp_refs)
        for actual, expected in zip(actual_refs, exp_refs):
            assert actual.tensor_idx == expected.tensor_idx
            assert actual.page_size_bytes == expected.page_size_bytes
            # Every layer gets a canonical mapping, certified or opaque
            assert actual.mapping is not None


def test_register_packed_kv_caches_skips_scratch_group():
    attn_spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    page = attn_spec.page_size_bytes
    layers = ["layer0", "layer1"]
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * page * NUM_BLOCKS,
                layers=layers,
                layer_stride=page,
                block_stride=2 * page,
            )
        ],
        kv_cache_groups=[
            make_kv_cache_group(layers, attn_spec),
            make_kv_cache_group(
                ["scratch"],
                AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=DTYPE),
                CircularBufferManager,
            ),
        ],
    )
    kv_caches = _allocate_kv_caches(
        kv_cache_config, [], device=torch.device(f"{DEVICE_TYPE}:0")
    )
    worker, spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = spec.get_worker.call_args[0][0]
    assert len(canonical.tensors) == 1
    assert canonical.tensors[0].tensor.shape == (NUM_BLOCKS, 2 * page)
    assert canonical.group_data_refs == [[CanonicalKVCacheRef(0, 2 * page)]]


def test_register_split_padded_pages_raises():
    """Offloading reads each page's payload from its start, which a padded page
    split into kernel blocks does not keep: its padding sits after every
    kernel block."""
    from vllm.v1.worker.utils import allocate_kv_cache

    unpadded = AttentionSpec(
        block_size=4 * BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    ).page_size_bytes
    spec = AttentionSpec(
        block_size=4 * BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
        page_size_padded=unpadded + 4 * 64,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=spec.page_size_bytes * NUM_BLOCKS,
                layers=["layer0"],
                layer_stride=spec.page_size_bytes * NUM_BLOCKS,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(["layer0"], spec)],
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config,
        torch.device(f"{DEVICE_TYPE}:0"),
        KVCacheLayout.LBNHC,
        [BLOCK_SIZE],
    )
    worker, _ = _make_worker(kv_cache_config)
    with pytest.raises(NotImplementedError, match="split into kernel blocks"):
        worker.register_kv_caches(kv_caches)


def _assert_registers_whole_blocks(
    kv_cache_config: KVCacheConfig, layout: KVCacheLayout
) -> None:
    """Row b of the registered tensors holds every byte of block b of every
    layer and nothing else."""
    from vllm.v1.worker.utils import allocate_kv_cache

    kv_caches = allocate_kv_cache(
        kv_cache_config, torch.device(f"{DEVICE_TYPE}:0"), layout, [BLOCK_SIZE]
    )
    worker, offloading_spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = offloading_spec.get_worker.call_args[0][0]
    for canonical_tensor in canonical.tensors:
        canonical_tensor.tensor[3] = 1
    for cache in kv_caches.values():
        assert (cache[3] != 0).all()
        assert not cache[:3].any() and not cache[4:].any()


@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_register_kv_caches_covers_whole_page(layout):
    """Registration covers whole blocks whichever dim order the layout uses."""
    from vllm.v1.kv_cache_interface import compute_layout_strides

    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    layers = ["layer0", "layer1"]
    layer_stride, block_stride, *_ = compute_layout_strides(
        spec, NUM_BLOCKS, len(layers), layout
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(layers) * spec.page_size_bytes * NUM_BLOCKS,
                layers=layers,
                layer_stride=layer_stride,
                block_stride=block_stride,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(layers, spec)],
    )
    _assert_registers_whole_blocks(kv_cache_config, layout)


def test_register_kv_caches_with_block_stride_past_page():
    """Layers whose block stride is aligned past their page still each own
    their block slots, so every layer is offloaded, not the first one's slots
    as if the layers were packed into them."""
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    stride = 3 * spec.page_size_bytes // 2
    spec = replace(spec, block_stride_alignment=stride)
    layers = ["layer0", "layer1"]
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(layers) * stride * NUM_BLOCKS,
                layers=layers,
                layer_stride=stride * NUM_BLOCKS,
                block_stride=stride,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(layers, spec)],
    )
    _assert_registers_whole_blocks(kv_cache_config, KVCacheLayout.LBNHC)


@pytest.mark.parametrize("backend", ATTN_BACKENDS)
def test_register_kv_caches_uniform_type(backend):
    """Test register_kv_caches with a group whose layer layouts differ.

    Two attention layers use the same backend but different num_kv_heads,
    giving them different per-layer page sizes. Each has its own
    KVCacheTensor and they share one KV cache group.
    Verifies that each layer gets the correct tensor_idx and
    page_size_bytes in its block data ref.
    """
    from vllm.v1.worker.utils import AttentionGroup

    backend_cls = AttentionBackendEnum[backend].get_class()

    layer_a = "model.layers.0.self_attn"
    layer_b = "model.layers.1.self_attn"
    spec_a = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    spec_b = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS * 2,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    assert spec_a.page_size_bytes != spec_b.page_size_bytes

    # The group packs its two layers densely, one run each as their pages differ:
    # layer_a occupies the first page of every block, layer_b the rest.
    window = spec_a.page_size_bytes + spec_b.page_size_bytes
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=window * NUM_BLOCKS,
                layers=[layer_a],
                layer_stride=spec_a.page_size_bytes * NUM_BLOCKS,
                block_stride=spec_a.page_size_bytes,
            ),
            KVCacheTensor(
                size=window * NUM_BLOCKS,
                layers=[layer_b],
                layer_stride=spec_b.page_size_bytes * NUM_BLOCKS,
                block_stride=spec_b.page_size_bytes,
                offset=spec_a.page_size_bytes * NUM_BLOCKS,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group_from_specs({layer_a: spec_a, layer_b: spec_b})
        ],
    )

    attn_groups = [
        [
            AttentionGroup(
                backend=backend_cls,
                layer_names=[layer_a],
                kv_cache_spec=spec_a,
                kv_cache_group_id=0,
            ),
            AttentionGroup(
                backend=backend_cls,
                layer_names=[layer_b],
                kv_cache_spec=spec_b,
                kv_cache_group_id=0,
            ),
        ]
    ]

    kv_caches = _allocate_kv_caches(
        kv_cache_config,
        attn_groups,
        device=torch.device(f"{DEVICE_TYPE}:0"),
    )

    worker, spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = spec.get_worker.call_args[0][0]
    assert isinstance(canonical, CanonicalKVCaches)

    for block_tensor in canonical.tensors:
        assert block_tensor.tensor.dtype == torch.int8

    # Single group with refs from both layers
    assert len(canonical.group_data_refs) == 1
    group_refs = canonical.group_data_refs[0]
    assert len(group_refs) == 2

    assert len(canonical.tensors) == 2
    assert canonical.tensors[0].page_size_bytes == spec_a.page_size_bytes
    assert canonical.tensors[1].page_size_bytes == spec_b.page_size_bytes
    assert canonical.tensors[0].tensor.shape == (NUM_BLOCKS, spec_a.page_size_bytes)
    assert canonical.tensors[1].tensor.shape == (NUM_BLOCKS, spec_b.page_size_bytes)

    for ref, expected_tensor_idx, expected_spec in (
        (group_refs[0], 0, spec_a),
        (group_refs[1], 1, spec_b),
    ):
        assert ref.tensor_idx == expected_tensor_idx
        assert ref.page_size_bytes == expected_spec.page_size_bytes
        assert ref.mapping is not None

    # Only layer_a matches the model's total KV head count, so layer_b gets an
    # opaque mapping rather than a certified, parallelism-agnostic one
    layer_a_mapping = group_refs[0].mapping
    layer_b_mapping = group_refs[1].mapping
    assert layer_a_mapping is not None
    assert layer_b_mapping is not None
    assert layer_a_mapping.parallelism_agnostic
    assert not layer_b_mapping.parallelism_agnostic


def _cpu_worker(worker, runtime=None):
    from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
    from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

    endpoint = LocalCPUEndpoint(
        kv_caches=worker._kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=NUM_BLOCKS,
        runtime=runtime,
    )
    return CPUOffloadingWorker(endpoint=endpoint)


def test_make_compute_wait_covers_every_direction_handler():
    """Store, regular load and expedited load leave the host unblocked."""
    from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime

    connector_worker, _ = _make_worker(_kv_cache_config(1))
    worker = _cpu_worker(connector_worker, runtime=MagicMock(spec=DeviceRuntime))
    handlers = (
        worker._store_handler,
        worker._load_handler,
        worker._expedited_load_handler,
    )
    for handler in handlers:
        handler.make_compute_wait = MagicMock()

    worker.make_compute_wait({3})

    for handler in handlers:
        handler.make_compute_wait.assert_called_once_with({3})


def test_a_flush_makes_compute_wait_on_the_device_and_not_the_host():
    worker, _ = _make_worker(_kv_cache_config(1))
    metadata = _store_metadata(25)
    metadata.jobs_to_flush = {25}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    worker.worker.make_compute_wait.assert_called_once_with({25})
    worker.worker.wait.assert_not_called()


def test_the_flush_copy_goes_out_before_the_background_ones():
    """A flush copy must not queue behind work submitted earlier."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(60))
    metadata = _store_metadata(61)
    metadata.jobs_to_flush = {61}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    submitted = [c.args[0] for c in worker.worker.submit_store.call_args_list]
    assert submitted == [61, 60]


def test_no_flush_submits_the_deferred_stores_without_a_wait():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(70))
    meta = _store_metadata(71)

    worker.handle_preemptions(meta)

    assert worker.worker is not None
    assert [c.args[0] for c in worker.worker.submit_store.call_args_list] == [70]
    assert list(meta.store_jobs) == [71]
    worker.worker.make_compute_wait.assert_not_called()

    worker.prepare_store_kv(meta)
    worker.handle_preemptions(_empty_metadata())
    assert [c.args[0] for c in worker.worker.submit_store.call_args_list] == [70, 71]


def test_a_flushed_load_job_makes_compute_wait():
    """A cache reset and a preempted sync load put load ids in jobs_to_flush."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.start_kv_transfers(_load_metadata(77))
    metadata = _empty_metadata()
    metadata.jobs_to_flush = {77}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    worker.worker.make_compute_wait.assert_called_once_with({77})
    worker.worker.wait.assert_not_called()


def test_make_compute_wait_covers_only_the_flush_jobs():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(50))
    metadata = _store_metadata(51)
    metadata.jobs_to_flush = {51}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    worker.worker.make_compute_wait.assert_called_once_with({51})


@pytest.mark.parametrize(
    ("jobs_to_flush", "expected"),
    [
        ({59, 60, 62}, [("wait", {59}), ("submit", 62), ("wait", {60, 62})]),
        ({60, 62}, [("submit", 62), ("wait", {60, 62})]),
        ({58, 60, 62}, [("wait", {58}), ("submit", 62), ("wait", {60, 62})]),
    ],
    ids=["async-load", "stores-only", "sync-load"],
)
def test_flushed_loads_are_fenced_before_current_stores(
    jobs_to_flush: set[int], expected: list[tuple[str, object]]
):
    """Submit flushed stores in order and leave background stores until last."""
    worker, _ = _make_worker(_kv_cache_config(1))
    events: list[tuple[str, object]] = []
    assert worker.worker is not None
    worker.worker.submit_store.side_effect = lambda job_id, *_: (
        events.append(("submit", job_id)) or True
    )
    worker.worker.make_compute_wait.side_effect = lambda job_ids: events.append(
        ("wait", set(job_ids))
    )

    worker.start_kv_transfers(_load_metadata(58, sync=True))
    worker.start_kv_transfers(_load_metadata(59, sync=False))
    worker.prepare_store_kv(_store_metadata(60))
    worker.prepare_store_kv(_store_metadata(61))
    worker.handle_preemptions(_store_metadata(62, jobs_to_flush=jobs_to_flush))

    assert events == [("submit", 60), *expected, ("submit", 61)]


@pytest.mark.parametrize(
    ("jobs_to_flush", "expected_events"),
    [
        ({62}, [("submit_store", 62), ("compute_wait", {62}), ("submit_store", 63)]),
        (None, [("submit_store", 62), ("submit_store", 63)]),
    ],
)
def test_preemption_stores_submit_in_handle_preemptions(
    jobs_to_flush: set[int] | None,
    expected_events: list[tuple[str, object]],
):
    worker, _ = _make_worker(
        _kv_cache_config(1), store_triggers=(StoreTrigger.ON_PREEMPTION,)
    )
    events: list[tuple[str, object]] = []
    assert worker.worker is not None
    worker.worker.submit_store.side_effect = lambda job_id, *_: (
        events.append(("submit_store", job_id)) or True
    )
    worker.worker.make_compute_wait.side_effect = lambda job_ids: events.append(
        ("compute_wait", set(job_ids))
    )

    meta = _store_metadata(62, jobs_to_flush=jobs_to_flush)
    meta.store_jobs.update(_store_metadata(63, src_block_id=1).store_jobs)

    worker.handle_preemptions(meta)
    assert events == expected_events
    assert meta.store_jobs == {}
    worker.prepare_store_kv(meta)
    assert worker._unsubmitted_store_jobs == []

    # Later reuse fences background store 63 once without resubmitting it.
    events.clear()
    later = _empty_metadata()
    later.jobs_to_flush = {63}
    worker.handle_preemptions(later)
    assert events == [("compute_wait", {63})]


def test_preemption_non_writer_acks_in_handle_preemptions():
    non_writer, _ = _make_worker(
        _kv_cache_config(1),
        replicated_layout=True,
        rank=1,
        store_triggers=(StoreTrigger.ON_PREEMPTION,),
    )
    meta = _store_metadata(80)
    non_writer.handle_preemptions(meta)
    assert non_writer.worker is not None
    non_writer.worker.submit_store.assert_not_called()
    assert meta.store_jobs == {}
    wmeta = non_writer.build_connector_worker_meta()
    assert wmeta is not None and wmeta.completed_jobs == {80: 1}


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_preemption_store_runs_async_and_fences_on_later_reuse():
    """Flushed urgent stores fence compute before overwrite, and background
    preemption stores submitted in handle_preemptions() preserve source bytes
    when fenced on a later step's reuse."""
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    connector_worker, _ = _make_worker(
        _kv_cache_config(1), store_triggers=(StoreTrigger.ON_PREEMPTION,)
    )
    worker = _cpu_worker(connector_worker)
    connector_worker.worker = worker
    try:
        kv_tensor = connector_worker._kv_caches.tensors[0].tensor
        kv_tensor[1].fill_(33)  # urgent reused block
        kv_tensor[2].fill_(44)  # background block reused on a later step
        kv_tensor[3].zero_()
        kv_tensor[4].zero_()

        metadata = _store_metadata(
            1, src_block_id=1, dst_spec=CPULoadStoreSpec([0]), jobs_to_flush={1}
        )
        metadata.store_jobs.update(
            _store_metadata(
                2, src_block_id=2, dst_spec=CPULoadStoreSpec([1])
            ).store_jobs
        )
        connector_worker.handle_preemptions(metadata)
        assert metadata.store_jobs == {}

        # Overwriting urgent block 1 must wait for job 1 via make_compute_wait.
        kv_tensor[1].fill_(99)

        # Next step reuses background block 2: handle_preemptions() fences job 2.
        later = _empty_metadata()
        later.jobs_to_flush = {2}
        connector_worker.handle_preemptions(later)
        kv_tensor[2].fill_(88)
        torch.accelerator.current_stream().synchronize()
        worker.wait({1, 2})
        finished = worker.get_finished()
        assert {(r.job_id, r.success) for r in finished} == {(1, True), (2, True)}

        load_ptrs = resolve_device_pointers(
            GPULoadStoreSpec([3, 4], group_sizes=(2,), block_indices=(0,)),
            connector_worker._kv_caches,
        )
        assert worker.submit_load(3, CPULoadStoreSpec([0, 1]), load_ptrs)
        worker.wait({3})
        assert torch.equal(kv_tensor[3], torch.full_like(kv_tensor[3], 33))
        assert torch.equal(kv_tensor[4], torch.full_like(kv_tensor[4], 44))
    finally:
        worker.shutdown()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_reset_flushed_store_is_not_overwritten_by_stale_deferred_store():
    """A pre-reset deferred store must not overwrite a post-reset flushed store
    that reuses the same CPU chunk."""
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    connector_worker, _ = _make_worker(_kv_cache_config(1))
    worker = _cpu_worker(connector_worker)
    connector_worker.worker = worker
    try:
        kv_tensor = connector_worker._kv_caches.tensors[0].tensor
        kv_tensor[1].fill_(11)  # stale pre-reset KV
        kv_tensor[2].fill_(22)  # fresh post-reset KV
        kv_tensor[3].zero_()

        connector_worker.prepare_store_kv(
            _store_metadata(1, src_block_id=1, dst_spec=CPULoadStoreSpec([0]))
        )
        connector_worker.handle_preemptions(
            _store_metadata(
                2,
                src_block_id=2,
                dst_spec=CPULoadStoreSpec([0]),
                jobs_to_flush={1, 2},
            )
        )
        torch.accelerator.current_stream().synchronize()

        finished = worker.get_finished()
        assert {(r.job_id, r.success) for r in finished} == {(1, True), (2, True)}

        load_ptrs = resolve_device_pointers(
            GPULoadStoreSpec([3], group_sizes=(1,), block_indices=(0,)),
            connector_worker._kv_caches,
        )
        assert worker.submit_load(3, CPULoadStoreSpec([0]), load_ptrs)
        worker.wait({3})
        assert torch.equal(kv_tensor[3], torch.full_like(kv_tensor[3], 22))
    finally:
        worker.shutdown()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_make_compute_wait_orders_the_compute_stream_after_a_flushed_copy():
    """A fresh store makes compute wait without blocking the host."""
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    connector_worker, _ = _make_worker(_kv_cache_config(1))
    worker = _cpu_worker(connector_worker)
    device_ptrs = resolve_device_pointers(
        GPULoadStoreSpec([0], group_sizes=(1,), block_indices=(0,)),
        connector_worker._kv_caches,
    )
    assert worker.submit_store(1, device_ptrs, CPULoadStoreSpec([0]))

    worker.make_compute_wait({1})
    torch.accelerator.current_stream().synchronize()

    finished = worker.get_finished()
    assert [(r.job_id, r.success) for r in finished] == [(1, True)]


def test_block_error_recovery_requires_one_full_attention_group():
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        _supports_block_error_recovery,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        MambaManager,
        SingleTypeKVCacheManager,
        SlidingWindowManager,
    )

    def config(params, count: int = 1):
        group = SimpleNamespace(
            manager_config=SimpleNamespace(params=params),
        )
        return SimpleNamespace(kv_cache_groups=[group] * count)

    assert _supports_block_error_recovery(config(SingleTypeKVCacheManager.Params()))
    assert not _supports_block_error_recovery(
        config(SlidingWindowManager.Params(sliding_window=32))
    )
    assert not _supports_block_error_recovery(
        config(MambaManager.Params(enable_prefix_caching=True))
    )
    assert not _supports_block_error_recovery(
        config(SingleTypeKVCacheManager.Params(), count=2)
    )


def test_register_mamba_cache_block_stride_exceeds_page():
    """Row b of the registered tensors is block b of a Mamba layer whose block
    stride exceeds its page (e.g. the HiSparse HMA slab rounds its block stride
    up to whole hot-cache rows), so offloading must address Mamba blocks by
    stride(0), not by page size."""
    spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((BLOCK_SIZE * NUM_KV_HEADS, HEAD_SIZE),),
        dtypes=(DTYPE,),
    )
    from vllm.v1.worker.utils import allocate_kv_cache

    page = spec.page_size_bytes
    block_stride = page + 192
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=NUM_BLOCKS * block_stride,
                layers=["mamba0"],
                layer_stride=page,
                block_stride=block_stride,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(["mamba0"], spec)],
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config,
        torch.device(f"{DEVICE_TYPE}:0"),
        KVCacheLayout.LBNHC,
        [BLOCK_SIZE],
    )
    cache = kv_caches["mamba0"]
    worker, offloading_spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = offloading_spec.get_worker.call_args[0][0]
    assert canonical.tensors
    for canonical_tensor in canonical.tensors:
        assert canonical_tensor.tensor.stride(0) == block_stride
        canonical_tensor.tensor[3] = 1
    assert (cache[3] != 0).all()
    assert not cache[:3].any() and not cache[4:].any()


def _overlaid_hisparse_config() -> KVCacheConfig:
    """Two indexer layers and one Mamba layer overlaid in one HiSparse pool
    block, whose stride is rounded up past the largest group, beside a host
    pool."""
    indexer_spec = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=HEAD_SIZE, dtype=DTYPE
    )
    mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE, shapes=((BLOCK_SIZE, HEAD_SIZE),), dtypes=(DTYPE,)
    )
    page = indexer_spec.page_size_bytes
    block_stride = 2 * page + 192
    host = make_kv_cache_group(["source"], indexer_spec, host_resident=True)
    indexer = make_kv_cache_group(
        ["indexer0", "indexer1"],
        indexer_spec,
        role=KVCacheGroupRole.HISPARSE_INDEXER,
    )
    mamba = make_kv_cache_group(
        ["mamba0"],
        mamba_spec,
        MambaManager,
        MambaManager.config(enable_prefix_caching=True),
    )
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=NUM_BLOCKS * page,
                layers=["source"],
                layer_stride=NUM_BLOCKS * page,
                block_stride=page,
                host_resident=True,
            ),
            KVCacheTensor(
                size=NUM_BLOCKS * block_stride,
                layers=["indexer0", "indexer1"],
                layer_stride=page,
                block_stride=block_stride,
            ),
            KVCacheTensor(
                size=NUM_BLOCKS * block_stride,
                layers=["mamba0"],
                layer_stride=mamba_spec.page_size_bytes,
                block_stride=block_stride,
            ),
        ],
        kv_cache_groups=[host, indexer, mamba],
        hisparse_host_num_blocks=NUM_BLOCKS,
    )


def _allocate_hisparse_kv_caches(kv_cache_config: KVCacheConfig) -> KVCacheViews:
    """Allocate a planned HiSparse config's device and host pools on the CPU."""
    from vllm.v1.hisparse.binding import allocate_hisparse_kv_caches

    host_pool = MagicMock()
    host_pool.allocate.side_effect = lambda size: torch.zeros(size, dtype=torch.int8)
    return allocate_hisparse_kv_caches(
        kv_cache_config,
        torch.device("cpu"),
        KVCacheLayout.BLNHC,
        [group.block_size for group in kv_cache_config.kv_cache_groups],
        host_pool,
    )


def test_register_hisparse_groups_overlay_one_region():
    """HiSparse device groups overlay one pool block from byte 0: each group
    offloads its own span of the block through one region whose width is the
    CPU chunk row, and row b of the region is block b of the pool."""
    from tests.v1.kv_connector.unit.offloading_connector.test_config import (
        _make_vllm_config,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )

    kv_cache_config = _overlaid_hisparse_config()
    _, indexer, mamba = kv_cache_config.kv_cache_groups
    assert indexer.page_size_bytes > mamba.page_size_bytes
    kv_caches = _allocate_hisparse_kv_caches(kv_cache_config)
    worker, offloading_spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = offloading_spec.get_worker.call_args[0][0]
    (region,) = canonical.tensors
    row = build_offloading_config(
        _make_vllm_config(), kv_cache_config
    ).worker_kv_bytes_per_block
    block_stride = kv_cache_config.kv_cache_tensors[1].block_stride
    assert row == indexer.page_size_bytes
    assert region.page_size_bytes == row
    assert region.tensor.shape == (NUM_BLOCKS, row)
    assert region.tensor.stride() == (block_stride, 1)
    assert canonical.group_data_refs == [
        [CanonicalKVCacheRef(0, indexer.page_size_bytes)],
        [CanonicalKVCacheRef(0, mamba.page_size_bytes)],
    ]
    region.tensor[3] = 1
    blocks = kv_caches.memory.base_tensors[0].view(NUM_BLOCKS, block_stride)
    assert (blocks[3, :row] == 1).all()
    assert not blocks[3, row:].any()
    assert not blocks[:3].any() and not blocks[4:].any()


def test_hisparse_canonical_layout_keeps_layer_regions():
    """Canonical pages are mapped per layer, so under canonical_layout each
    layer keeps its region and the row holds them side by side."""
    from tests.v1.kv_connector.unit.offloading_connector.test_config import (
        _make_vllm_config,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )

    kv_cache_config = _overlaid_hisparse_config()
    kv_caches = _allocate_hisparse_kv_caches(kv_cache_config)
    worker, offloading_spec = _make_worker(kv_cache_config, canonical_layout=True)
    worker.register_kv_caches(kv_caches)

    canonical = offloading_spec.get_worker.call_args[0][0]
    refs = [ref for group_refs in canonical.group_data_refs for ref in group_refs]
    offloading_config = build_offloading_config(
        _make_vllm_config(extra_config={"canonical_layout": True}), kv_cache_config
    )
    assert offloading_config.row_layout is None
    row = offloading_config.worker_kv_bytes_per_block
    assert [ref.tensor_idx for ref in refs] == [0, 1, 2]
    assert row == sum(ref.mapping.canonical_page_size_bytes for ref in refs)


@pytest.mark.parametrize("num_stages", [1, 2])
def test_register_hisparse_qfn_workers_fit_the_chunk_row(monkeypatch, num_stages):
    """On the QFN shape each Mamba state is its own group, so a pipeline stage
    holds offloaded groups it has no layer of. Every worker registers such a
    group with no transfer, and its one region is the chunk row the scheduler
    sizes for all stages."""
    from tests.v1.core.utils import qfn_hisparse_workers
    from tests.v1.kv_connector.unit.offloading_connector.test_config import (
        _plan_hisparse_stages,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
        get_offloading_group_ids,
    )

    vllm_config, configs = _plan_hisparse_stages(
        monkeypatch,
        num_stages,
        lambda vllm_config: qfn_hisparse_workers(vllm_config, num_stages),
    )
    *workers, scheduler_kv_cache_config = configs
    row = build_offloading_config(
        vllm_config, scheduler_kv_cache_config
    ).worker_kv_bytes_per_block

    for kv_cache_config in workers[::2]:
        groups = [
            kv_cache_config.kv_cache_groups[group_id]
            for group_id in get_offloading_group_ids(kv_cache_config)
        ]
        assert any(not group.layer_names for group in groups) == (num_stages == 2)
        kv_caches = _allocate_hisparse_kv_caches(kv_cache_config)
        assert len(kv_caches.memory.segments) > 1
        worker, offloading_spec = _make_worker(kv_cache_config)
        worker.register_kv_caches(kv_caches)

        canonical = offloading_spec.get_worker.call_args[0][0]
        assert all(tensor.page_size_bytes <= row for tensor in canonical.tensors)
        (region,) = canonical.tensors
        assert region.page_size_bytes == row
        assert canonical.group_data_refs == [
            [CanonicalKVCacheRef(0, group.page_size_bytes)] if group.layer_names else []
            for group in groups
        ]


def _hisparse_workers(vllm_config, shape: str):
    """The TP2 workers of each HiSparse shape the round trip covers."""
    from tests.v1.core.utils import (
        mamba_layer,
        qfn_hisparse_workers,
        qsa_hisparse_stage,
        with_hisparse_derived_layers,
    )

    if shape.startswith("qfn"):
        return qfn_hisparse_workers(vllm_config, 2 if shape == "qfn_pp2" else 1)
    # The Mamba group's page packs several indexer pages, so the two groups have
    # different block sizes. States of 250 do not fill whole indexer pages.
    mamba_layers = [[], []] if shape == "indexer_only_pp2" else [[4, 5], [6]]
    state_size = 250 if shape == "uneven_pages_pp2" else 256
    workers = [
        with_hisparse_derived_layers(vllm_config, layers)
        for host_layers, mamba in zip([[0, 1], [2]], mamba_layers)
        for layers in qsa_hisparse_stage(
            host_layers, mamba_layers=mamba, mamba_state_size=state_size
        )
    ]
    for layers in workers:
        for name, layer in layers.items():
            if name.endswith("linear_attn"):
                layers[name] = mamba_layer(layer.spec, enable_prefix_caching=True)
    return workers


@pytest.mark.parametrize(
    "shape",
    ["qfn", "qfn_pp2", "indexer_only_pp2", "mixed_block_sizes_pp2", "uneven_pages_pp2"],
)
@pytest.mark.parametrize(
    "blocks_per_chunk,first_slot",
    [(1, 0), (2, 0), (2, 1)],
    ids=["one_block", "two_blocks", "starts_inside"],
)
def test_hisparse_chunks_round_trip(
    monkeypatch, shape: str, blocks_per_chunk: int, first_slot: int
):
    """A stored chunk holds exactly its group's span of each block, inside the
    TP rank's slot of the row the scheduler sizes, and a load writes the same
    bytes back at the same offsets of the destination blocks and nowhere else.
    A transfer may start at a later block of the chunk."""
    from tests.v1.kv_connector.unit.offloading_connector.test_config import (
        _plan_hisparse_stages,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
        get_offloading_group_ids,
    )
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
    from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyEngine, CopyStream
    from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
    from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    def copy_now(batch: CopyBatch, num_ops: int) -> None:
        for src, dst, size in zip(
            batch.src_ptrs[:num_ops], batch.dst_ptrs[:num_ops], batch.sizes[:num_ops]
        ):
            ctypes.memmove(int(dst), int(src), int(size))

    engine = MagicMock(spec=CopyEngine)
    engine.new_stream.return_value = MagicMock(spec=CopyStream)
    engine.new_stream.return_value.submit.side_effect = copy_now
    engine.new_batch.side_effect = lambda n: CopyBatch(
        np.zeros(n, np.uint64), np.zeros(n, np.uint64), np.zeros(n, np.int64)
    )
    runtime = MagicMock(spec=DeviceRuntime)
    runtime.create_copy_engine.return_value = engine

    vllm_config, configs = _plan_hisparse_stages(
        monkeypatch,
        2 if shape.endswith("pp2") else 1,
        lambda vllm_config: _hisparse_workers(vllm_config, shape),
    )
    (row,) = {
        build_offloading_config(vllm_config, c).worker_kv_bytes_per_block
        for c in configs
    }
    slot_bytes = row * blocks_per_chunk
    blocks_per_group = blocks_per_chunk - first_slot
    for worker_index, kv_cache_config in enumerate(configs[:-1]):
        tp_rank = worker_index % 2
        group_ids = get_offloading_group_ids(kv_cache_config)
        groups = [kv_cache_config.kv_cache_groups[i] for i in group_ids]
        block_sizes = {group.block_size for group in groups}
        assert (len(block_sizes) > 1) == (
            shape in ("mixed_block_sizes_pp2", "uneven_pages_pp2")
        )
        kv_caches = _allocate_hisparse_kv_caches(kv_cache_config)
        connector_worker, offloading_spec = _make_worker(kv_cache_config)
        connector_worker.register_kv_caches(kv_caches)
        canonical = offloading_spec.get_worker.call_args[0][0]
        (tensor,) = canonical.tensors
        width = tensor.page_size_bytes
        assert width <= row

        # One chunk per group between two guard chunks, with a slot per TP rank.
        region = SharedOffloadRegion(
            engine_id=uuid.uuid4().hex,
            num_chunks=len(groups) + 2,
            rank=tp_rank,
            kv_bytes_per_chunk=round_up(2 * slot_bytes, mmap.PAGESIZE),
            cpu_page_size=slot_bytes,
            unlink_owner=True,
            private=True,
        )
        worker = CPUOffloadingWorker(
            LocalCPUEndpoint(
                kv_caches=canonical,
                blocks_per_chunk=blocks_per_chunk,
                num_cpu_chunks=region.num_chunks,
                mmap_region=region,
                runtime=runtime,
            )
        )
        chunks = CPULoadStoreSpec(list(range(1, len(groups) + 1)))

        src_blocks = list(range(1, len(groups) * blocks_per_group + 1))
        dst_blocks = src_blocks[::-1]
        src_ptrs, dst_ptrs = [
            resolve_device_pointers(
                GPULoadStoreSpec(
                    block_ids,
                    group_sizes=[blocks_per_group] * len(groups),
                    block_indices=[first_slot] * len(groups),
                ),
                canonical,
            )
            for block_ids in (src_blocks, dst_blocks)
        ]

        device, host = kv_caches.memory.base_tensors
        blocks = device.view(kv_cache_config.num_blocks, -1)
        blocks.random_(1, 127)
        stored = blocks.clone()
        assert worker.submit_store(1, src_ptrs, chunks)

        cpu = torch.frombuffer(region.create_kv_memoryview(), dtype=torch.int8)
        expected_cpu = torch.zeros(
            region.num_chunks, region._row_stride, dtype=torch.int8
        )
        # No stored byte is negative, so a load that copies too much shows.
        expected_blocks = torch.full_like(blocks, -1)
        for i, block_id in enumerate(src_blocks):
            chunk, block = divmod(i, blocks_per_group)
            group = groups[chunk]
            cpu_offset = tp_rank * slot_bytes + (first_slot + block) * width
            spans = [
                span
                for name in group.layer_names
                for span in kv_caches.memory.layer_spans[name]
            ]
            # The layers' pages tile the group's span of the block.
            assert sum(span.length for span in spans) == group.page_size_bytes
            for span in spans:
                assert span.offset + span.length <= group.page_size_bytes
                page = slice(span.offset, span.offset + span.length)
                payload = stored[block_id, page]
                expected_cpu[chunk + 1, cpu_offset:][page] = payload
                expected_blocks[dst_blocks[i], page] = payload
        assert torch.equal(cpu.view_as(expected_cpu), expected_cpu)

        blocks.fill_(-1)
        assert worker.submit_load(2, chunks, dst_ptrs)
        assert torch.equal(blocks, expected_blocks)
        assert not host.any()
        del cpu
        worker.shutdown()
