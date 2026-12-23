# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SharedOffloadRegion."""

import contextlib
import ctypes
import errno
import fcntl
import mmap
import os
import stat
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from tests.utils import core_dumped_bytes
from tests.v1.kv_offload.cpu.helpers import (
    PAGE_SIZE,
    _cleanup_file,
    _make_region,
    _region,
)
from vllm.utils.system_utils import get_mp_context
from vllm.v1.kv_offload.cpu import shared_offload_region as region_module
from vllm.v1.kv_offload.cpu.endpoints import local as endpoint_module
from vllm.v1.kv_offload.cpu.platforms import cuda as cuda_module
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    SharedOffloadRegion,
    _wait_for_file_size,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _page_residency(mmap_obj: mmap.mmap, length: int) -> list[bool]:
    """Return Linux page-residency bits for a writable mmap."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mincore = libc.mincore
    except AttributeError:
        pytest.skip("mincore is unavailable")

    page_count = (length + PAGE_SIZE - 1) // PAGE_SIZE
    mincore.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_ubyte),
    ]
    mincore.restype = ctypes.c_int
    vector = (ctypes.c_ubyte * page_count)()
    address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mmap_obj))
    result = mincore(ctypes.c_void_p(address), length, vector)
    if result != 0:
        raise OSError(ctypes.get_errno())
    return [bool(value & 1) for value in vector]


@contextlib.contextmanager
def _multi_region(
    engine_id: str,
    num_workers: int,
    num_chunks: int = 4,
    cpu_page_size: int = PAGE_SIZE,
):
    """Context manager: create one SharedOffloadRegion per rank, clean up on exit."""
    regions = [
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=num_chunks,
            rank=rank,
            kv_bytes_per_chunk=num_workers * cpu_page_size,
            cpu_page_size=cpu_page_size,
            # These workers intentionally construct without a barrier.  The
            # owner must therefore be assigned by the last opener, not rank 0.
            unlink_owner=rank == num_workers - 1,
        )
        for rank in range(num_workers)
    ]
    try:
        yield regions
    finally:
        for r in regions:
            r.cleanup()


def _race_construct(
    engine_id: str,
    num_workers: int,
    num_chunks: int = 4,
    cpu_page_size: int = PAGE_SIZE,
) -> tuple[list[SharedOffloadRegion], list[Exception]]:
    """Spawn num_workers threads that all race to construct SharedOffloadRegion."""
    regions: list[SharedOffloadRegion | None] = [None] * num_workers
    errors: list[Exception] = []
    barrier = threading.Barrier(num_workers)

    def worker(rank: int) -> None:
        barrier.wait()  # all threads start at the same instant
        try:
            regions[rank] = SharedOffloadRegion(
                engine_id=engine_id,
                num_chunks=num_chunks,
                rank=rank,
                kv_bytes_per_chunk=num_workers * cpu_page_size,
                cpu_page_size=cpu_page_size,
                unlink_owner=False,
            )
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return [r for r in regions if r is not None], errors


def _mp_race_construct_and_write(
    engine_id: str,
    num_chunks: int,
    rank: int,
    num_workers: int,
    cpu_page_size: int,
    fill_value: int,
    done_queue,
    cleanup_queue,
) -> None:
    """Race to construct a SharedOffloadRegion, write fill_value, then wait
    for the parent's cleanup signal before tearing down. The wait gives the
    parent a window to read the raw mmap before the unlink owner removes it."""
    try:
        region = SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=num_chunks,
            rank=rank,
            kv_bytes_per_chunk=num_workers * cpu_page_size,
            cpu_page_size=cpu_page_size,
            unlink_owner=False,
        )
        t = region.create_next_worker_view(cpu_page_size)
        t[:, :] = fill_value
        done_queue.put({"rank": rank, "error": None})
        cleanup_queue.get()  # wait for parent's verification to finish
        del t  # release view before cleanup to avoid BufferError
        region.cleanup()
    except Exception as e:
        done_queue.put({"rank": rank, "error": repr(e)})


def _mp_barrier_construct_and_hold(
    engine_id: str,
    rank: int,
    num_workers: int,
    barrier,
    fill_value: int,
    done_queue,
    replicated: bool = False,
) -> None:
    """Construct with a real cross-process barrier, write, then hold the
    mapping (no cleanup) until the parent SIGKILLs this process."""
    try:
        populate_calls = 0
        get_populate_write_fn = region_module._get_populate_write_fn

        def track_population(mmap_obj):
            nonlocal populate_calls
            populate_calls += 1
            return get_populate_write_fn(mmap_obj)

        region_module._get_populate_write_fn = track_population
        region = SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=2,
            rank=0 if replicated else rank,
            kv_bytes_per_chunk=PAGE_SIZE if replicated else num_workers * PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            barrier=lambda: barrier.wait(30),
            populate_shard=(rank, num_workers) if replicated else None,
            unlink_owner=rank == 0,
        )
        # The constructor's barrier precedes the unlink owner's unlink.
        barrier.wait(30)
        t = region.create_next_worker_view(PAGE_SIZE)
        if not replicated or rank == 0:
            t[:, :] = fill_value
        barrier.wait(30)
        # fd is only cleared by cleanup(), which this holder never calls.
        assert region.fd is not None
        done_queue.put(
            {
                "rank": rank,
                "error": None,
                "inode": os.fstat(region.fd).st_ino,
                "path_exists": os.path.exists(region.mmap_path),
                "populate_calls": populate_calls,
                "contents_match": bool((t == (1 if replicated else fill_value)).all()),
            }
        )
        time.sleep(60)  # hold the mapping until killed
    except Exception as e:
        done_queue.put({"rank": rank, "error": repr(e)})


def _mp_hisparse_allocate_and_hold(
    instance_id: str, tp_rank: int, local_world_size: int, barrier, done_queue
) -> None:
    """Allocate a shared HiSparse host pool as one TP rank, let each node's
    leader write it, then hold the mapping until the parent SIGKILLs us."""
    try:
        from vllm.v1.hisparse import runtime

        populated: list[tuple[int, int]] = []
        get_populate_write_fn = region_module._get_populate_write_fn

        def track_population(mmap_obj):
            populate = get_populate_write_fn(mmap_obj)

            def tracked(mm, offset, length):
                populated.append((offset, length))
                populate(mm, offset, length)

            return tracked

        region_module._get_populate_write_fn = track_population
        runtime.pin_tensor = lambda tensor: None
        runtime.check_hisparse_host_memory = lambda size: None
        tp_group = MagicMock(rank_in_group=tp_rank, world_size=4)
        tp_group.barrier.side_effect = lambda: barrier.wait(30)
        runtime.get_tp_group = lambda: tp_group
        runtime.get_tensor_model_parallel_rank = lambda: tp_rank
        config = SimpleNamespace(
            instance_id=instance_id,
            parallel_config=SimpleNamespace(
                data_parallel_index=0, local_world_size=local_world_size
            ),
        )
        _, region = runtime.allocate_hisparse_host_pools(
            config, [PAGE_SIZE], 4, PAGE_SIZE
        )
        pool = region.base_tensor
        leader = runtime.get_hisparse_host_leader_rank(config)
        if tp_rank == leader:
            pool.fill_(leader + 1)
        barrier.wait(30)
        done_queue.put(
            {
                "rank": tp_rank,
                "error": None,
                "leader": leader,
                "inode": os.fstat(region.fd).st_ino,
                "path_exists": os.path.exists(region.mmap_path),
                "populated": populated,
                "total_size": region.total_size_bytes,
                "contents_match": bool((pool == leader + 1).all()),
            }
        )
        time.sleep(60)  # hold the mapping until killed
    except Exception as e:
        done_queue.put({"rank": tp_rank, "error": repr(e)})


@pytest.fixture
def iid():
    """Fresh instance ID for each test."""
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# create_next_worker_view — shape, stride and storage offset
# ---------------------------------------------------------------------------


def test_create_next_worker_view_shape_and_stride(iid):
    """Returned tensor must have shape (num_chunks, tensor_page_size) and
    stride (row_stride, 1) where row_stride = cpu_page_size * num_workers."""
    with _region(iid, num_chunks=4, cpu_page_size=2 * PAGE_SIZE) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.shape == (4, PAGE_SIZE)
        # num_workers=1 → row_stride = cpu_page_size
        assert t.stride() == (2 * PAGE_SIZE, 1)
        del t


def test_create_next_worker_view_storage_offset_rank0(iid):
    """rank=0 worker's first tensor must start at byte 0 of the mmap."""
    with _region(iid, cpu_page_size=PAGE_SIZE, num_workers=2, rank=0) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.data_ptr() == r._base.data_ptr()  # storage_offset == 0
        del t


def test_create_next_worker_view_storage_offset_rank1(iid):
    """rank=1 worker's first tensor must start cpu_page_size bytes into the mmap."""
    with _multi_region(iid, num_workers=2, num_chunks=4) as (r0, r1):
        t1 = r1.create_next_worker_view(PAGE_SIZE)
        assert t1.data_ptr() == r1._base.data_ptr() + PAGE_SIZE
        del t1


def test_create_next_worker_view_row_stride_with_multiple_workers(iid):
    """With num_workers=4, row_stride must be 4 * cpu_page_size."""
    with _region(iid, num_chunks=2, num_workers=4) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.stride(0) == 4 * PAGE_SIZE
        del t


# ---------------------------------------------------------------------------
# create_next_worker_view — cursor advancement
# ---------------------------------------------------------------------------


def test_create_next_worker_view_cursor_advances(iid):
    """Each create_next_worker_view call must advance _worker_offset by
    tensor_page_size."""
    with _region(iid, cpu_page_size=3 * PAGE_SIZE) as r:
        assert r._worker_offset == 0
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == PAGE_SIZE
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == 2 * PAGE_SIZE
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == 3 * PAGE_SIZE  # exactly at area end


def test_create_next_worker_view_exact_fill_succeeds(iid):
    """Allocations whose total exactly equals cpu_page_size must all succeed."""
    with _region(iid, cpu_page_size=2 * PAGE_SIZE) as r:
        r.create_next_worker_view(PAGE_SIZE)  # first half
        r.create_next_worker_view(PAGE_SIZE)  # fills to area end — must not raise


# ---------------------------------------------------------------------------
# create_next_worker_view — overflow guard
# ---------------------------------------------------------------------------


def test_create_next_worker_view_single_overflow_raises(iid):
    """A single allocation larger than cpu_page_size must raise AssertionError."""
    with (
        _region(iid) as r,
        pytest.raises(AssertionError, match="exceeds worker area end"),
    ):
        r.create_next_worker_view(PAGE_SIZE + 1)


def test_create_next_worker_view_cumulative_overflow_raises(iid):
    """Successive allocations that cumulatively exceed cpu_page_size must raise."""
    with _region(iid, cpu_page_size=2 * PAGE_SIZE) as r:
        r.create_next_worker_view(PAGE_SIZE)  # ok — half used
        r.create_next_worker_view(PAGE_SIZE)  # ok — full
        with pytest.raises(AssertionError, match="exceeds worker area end"):
            r.create_next_worker_view(1)  # one byte too many


def test_create_next_worker_view_overflow_does_not_mutate_cursor(iid):
    """A failed create_next_worker_view must leave _worker_offset unchanged."""
    with _region(iid) as r:
        offset_before = r._worker_offset
        with pytest.raises(AssertionError):
            r.create_next_worker_view(PAGE_SIZE + 1)
        assert r._worker_offset == offset_before


# ---------------------------------------------------------------------------
# create_next_worker_view — data correctness and layout
# ---------------------------------------------------------------------------


def test_create_next_worker_view_write_visible_in_raw_mmap(iid):
    """Writes into a create_next_worker_view view must appear at the correct
    raw mmap offset"""
    with _region(iid, num_chunks=4) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        t[2, :] = 42  # write to chunk row 2

        raw = memoryview(r.mmap_obj)
        # num_workers=1 → row_stride = PAGE_SIZE; chunk 2 starts at byte 2*PAGE_SIZE
        chunk = bytes(raw[2 * PAGE_SIZE : 3 * PAGE_SIZE])
        assert all(b == 42 for b in chunk)
        del raw, t


def test_create_next_worker_view_multi_tensor_layout(iid):
    """Two tensors from the same worker land at consecutive byte offsets per row."""
    with _region(iid, num_chunks=2, cpu_page_size=2 * PAGE_SIZE) as r:
        ta = r.create_next_worker_view(PAGE_SIZE)
        tb = r.create_next_worker_view(PAGE_SIZE)

        ta[:, :] = 1
        tb[:, :] = 2

        raw = memoryview(r.mmap_obj)
        for chunk in range(2):
            row_offset = chunk * 2 * PAGE_SIZE  # num_workers=1
            assert all(b == 1 for b in raw[row_offset : row_offset + PAGE_SIZE])
            assert all(
                b == 2 for b in raw[row_offset + PAGE_SIZE : row_offset + 2 * PAGE_SIZE]
            )
        del raw, ta, tb


def test_create_next_worker_view_multiprocess_slots(iid):
    """Each worker process calls create_next_worker_view and writes distinct data;
    the parent verifies each slot lands at the correct interleaved offset."""
    num_workers = 2
    num_chunks = 4

    ctx = get_mp_context()
    done_queue = ctx.Queue()
    cleanup_queue = ctx.Queue()

    # Parent is rank 0; child is rank 1.
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=num_chunks,
        rank=0,
        kv_bytes_per_chunk=num_workers * PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        unlink_owner=False,
    )
    try:
        child = ctx.Process(
            target=_mp_race_construct_and_write,
            args=(
                iid,
                num_chunks,
                1,
                num_workers,
                PAGE_SIZE,
                22,
                done_queue,
                cleanup_queue,
            ),
        )
        child.start()

        t0 = region.create_next_worker_view(PAGE_SIZE)
        t0[:, :] = 11

        result = done_queue.get(timeout=30)
        assert result["error"] is None, result["error"]

        assert region.mmap_obj is not None
        raw = memoryview(region.mmap_obj)
        for chunk in range(num_chunks):
            row_start = chunk * num_workers * PAGE_SIZE
            w0 = bytes(raw[row_start : row_start + PAGE_SIZE])
            w1 = bytes(raw[row_start + PAGE_SIZE : row_start + 2 * PAGE_SIZE])
            assert all(b == 11 for b in w0), f"chunk {chunk}: rank0 slot wrong"
            assert all(b == 22 for b in w1), f"chunk {chunk}: rank1 slot wrong"

        del raw, t0  # release before finally triggers cleanup
        cleanup_queue.put(True)
        child.join(timeout=10)
        assert child.exitcode == 0
    finally:
        region.cleanup()
        _cleanup_file(region.mmap_path)


def test_create_next_worker_view_worker_isolation(iid):
    """Writes by worker 0 must not affect worker 1's slot and vice versa."""
    num_workers = 2
    num_chunks = 4
    with _multi_region(iid, num_workers=num_workers, num_chunks=num_chunks) as regions:
        t0 = regions[0].create_next_worker_view(PAGE_SIZE)
        t1 = regions[1].create_next_worker_view(PAGE_SIZE)

        t0[:, :] = 11
        t1[:, :] = 22

        raw = memoryview(regions[0].mmap_obj)
        for chunk in range(num_chunks):
            row_start = chunk * num_workers * PAGE_SIZE
            w0 = bytes(raw[row_start : row_start + PAGE_SIZE])
            w1 = bytes(raw[row_start + PAGE_SIZE : row_start + 2 * PAGE_SIZE])
            assert all(b == 11 for b in w0), f"chunk {chunk}: worker0 slot corrupted"
            assert all(b == 22 for b in w1), f"chunk {chunk}: worker1 slot corrupted"
        del raw, t0, t1  # release before finally triggers cleanup


# ---------------------------------------------------------------------------
# Constructor — initialization and joiner semantics
# ---------------------------------------------------------------------------


def test_file_exists_after_construction(iid):
    """The mmap file must be present on disk after __init__ completes."""
    with _region(iid, unlink_owner=False) as r:
        assert os.path.exists(r.mmap_path)


def test_file_has_correct_size(iid):
    """The mmap file size on disk must equal total_size_bytes."""
    with _region(iid, num_chunks=4, unlink_owner=False) as r:
        assert os.path.getsize(r.mmap_path) == 4 * PAGE_SIZE


# ---------------------------------------------------------------------------
# mmap_path
# ---------------------------------------------------------------------------


@pytest.fixture
def region_dir():
    """A fresh directory on /dev/shm, the filesystem regions live on."""
    with tempfile.TemporaryDirectory(prefix="vllm_offload_", dir="/dev/shm") as d:
        yield d


def test_mmap_path_places_every_segment_file(iid, region_dir, monkeypatch):
    """With mmap_path, every segment file is created there and nothing at the
    per-engine path, and cleanup removes them all."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    path = os.path.join(region_dir, "region.mmap")
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=3,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=3,
        mmap_path=path,
        unlink_owner=False,
    )
    segments = region._segments
    try:
        assert [p for p, _, _ in segments] == [path, f"{path}.1", f"{path}.2"]
        assert all(os.path.exists(p) for p, _, _ in segments)
        assert not os.path.exists(f"/dev/shm/vllm_offload_{iid}.mmap")
    finally:
        region._unlink()
        region.cleanup()
    assert not any(os.path.exists(p) for p, _, _ in segments)


@pytest.mark.parametrize(
    "custom_path", [False, True], ids=["engine-path", "custom-path"]
)
def test_restart_with_orphaned_segment(iid, tmp_path, monkeypatch, custom_path):
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    monkeypatch.setattr(region_module, "SHM_PATH", str(tmp_path))
    path = str(tmp_path / "caller.mmap") if custom_path else None
    with _region(iid, mmap_path=path, num_segments=2, unlink_owner=False) as old:
        old.mmap_obj[-1] = 42
        os.unlink(old.mmap_path)  # Interrupted cleanup left the suffix linked.
        if custom_path:
            with pytest.raises(FileExistsError):
                _make_region(iid, mmap_path=path, num_segments=2)
            assert (tmp_path / "caller.mmap.1").read_bytes()[-1] == 42
        else:
            with _region(iid, num_segments=2) as fresh:
                assert fresh.mmap_obj[-1] == 0
                fresh.mmap_obj[-1] = 7
            assert old.mmap_obj[-1] == 42


@pytest.mark.parametrize("relative", [False, True])
def test_mmap_path_checks_free_space_where_the_region_lives(
    iid, region_dir, monkeypatch, relative
):
    """The creator checks free space in mmap_path's directory, not /dev/shm;
    a relative path resolves against the working directory."""
    check = MagicMock()
    monkeypatch.setattr(region_module, "check_shm_free_space", check)
    monkeypatch.chdir(region_dir)
    path = "region.mmap" if relative else os.path.join(region_dir, "region.mmap")
    with _region(iid, mmap_path=path):
        assert os.path.exists(os.path.join(region_dir, "region.mmap"))
    check.assert_called_once_with(
        4 * PAGE_SIZE,
        shm_path=region_dir,
        allocation_name=f"CPU KV offload shared region in {region_dir}",
    )


def test_madvise_success_selects_madvise_population(iid, monkeypatch):
    """A successful probe must keep using MADV_POPULATE_WRITE — the fallback
    helper must never be invoked on a kernel that accepts the advice.

    Spies on both helpers so we can verify call counts: 1 probe call +
    N populate calls, fallback 0 times.
    """
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    madvise_calls: list[tuple[int, int, int]] = []
    fallback_calls: list[tuple[int, int]] = []

    def _spy_madvise(mm, off, ln):
        madvise_calls.append((off, ln, id(mm)))

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))

    monkeypatch.setattr(sor, "_madvise_populate_write", _spy_madvise)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    num_chunks = 3
    num_workers = 2
    with _region(iid, num_chunks=num_chunks, num_workers=num_workers, rank=1):
        # 1 probe (PAGESIZE) + N populate calls (one per chunk per worker column).
        expected_populate = num_chunks  # ranked path: one call per chunk
        mmap_id = madvise_calls[0][2]
        assert madvise_calls == [
            (0, mmap.PAGESIZE, mmap_id),
            (mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
            (3 * mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
            (5 * mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
        ]
        assert len(madvise_calls) == 1 + expected_populate
        assert fallback_calls == [], (
            "native-path constructor must not invoke the fallback helper"
        )


@pytest.mark.parametrize(
    "shard, expected",
    [((1, 2), [(3 * PAGE_SIZE, 3 * PAGE_SIZE)]), ((3, 4), [])],
)
def test_populate_shard_prefaults_only_its_share(iid, monkeypatch, shard, expected):
    """Workers that map the same bytes each pre-fault one contiguous share
    (page-rounded; a trailing share may be empty) instead of the whole region."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    madvise_calls: list[tuple[int, int]] = []

    def populate(mm, off, ln):
        assert not os.path.exists(f"/dev/shm/vllm_offload_{iid}.mmap")
        madvise_calls.append((off, ln))

    monkeypatch.setattr(sor, "_madvise_populate_write", populate)

    def check_population():
        if barrier.call_count == 2:
            assert madvise_calls == [(0, PAGE_SIZE), *expected]

    barrier = MagicMock(side_effect=check_population)
    with _region(
        iid, num_chunks=3, num_workers=2, populate_shard=shard, barrier=barrier
    ):
        assert madvise_calls == [(0, PAGE_SIZE), *expected]
        assert barrier.call_count == 2


def test_deferred_prefault_fills_worker_slots(iid):
    with _region(iid, num_chunks=3, num_workers=2, rank=1, populate=False) as r:
        assert not any(_page_residency(r.mmap_obj, r.total_size_bytes))
        for offset, length in r.prefault_ranges():
            r.prefault(offset, length)
        resident = _page_residency(r.mmap_obj, r.total_size_bytes)
        for offset, length in r.iter_worker_slot_ranges():
            first, last = offset // r.page_size, (offset + length - 1) // r.page_size
            assert all(resident[first : last + 1])


def test_deferred_prefault_shard_covers_region_from_its_share(iid):
    """Workers that share every byte pin all of it, so each pre-faults all of
    it, starting at its own share."""
    with _region(iid, num_chunks=3, num_workers=2, populate=False) as r:
        ranges = r.prefault_ranges((1, 2))
        assert ranges == [(3 * PAGE_SIZE, 3 * PAGE_SIZE), (0, 3 * PAGE_SIZE)]
        for offset, length in ranges:
            r.prefault(offset, length)
        assert all(_page_residency(r.mmap_obj, r.total_size_bytes))


def test_madvise_einval_selects_fallback_for_ranked_region(iid, monkeypatch):
    """An EINVAL probe must select fallback for every ranked chunk."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    fallback_calls: list[tuple[int, int]] = []
    real_fallback = sor._fallback_populate_write

    def _raise_einval(mm, off, ln):
        raise OSError(errno.EINVAL, "simulated unsupported kernel")

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(sor, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    with _region(iid, num_chunks=3, num_workers=2, rank=1):
        assert fallback_calls == [
            (mmap.PAGESIZE, mmap.PAGESIZE),
            (3 * mmap.PAGESIZE, mmap.PAGESIZE),
            (5 * mmap.PAGESIZE, mmap.PAGESIZE),
        ]


def test_madvise_einval_selects_fallback_for_unranked_region(iid, monkeypatch):
    """An EINVAL probe must select fallback for the whole unranked region."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    fallback_calls: list[tuple[int, int]] = []
    real_fallback = sor._fallback_populate_write

    def _raise_einval(mm, off, ln):
        raise OSError(errno.EINVAL, "simulated unsupported kernel")

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(sor, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    with _region(iid, num_chunks=3, num_workers=2, rank=None):
        assert fallback_calls == [(0, 6 * mmap.PAGESIZE)]


def test_fallback_populate_write_preserves_bytes_and_faults_pages():
    """Fallback preserves existing bytes and touches every target page."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    size = 3 * mmap.PAGESIZE
    if not hasattr(mmap, "MADV_DONTNEED"):
        pytest.skip("MADV_DONTNEED is unavailable")

    mmap_obj = mmap.mmap(
        -1,
        size,
        flags=mmap.MAP_SHARED,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    try:
        mmap_obj.madvise(mmap.MADV_DONTNEED, 0, size)
        if any(_page_residency(mmap_obj, size)):
            pytest.skip("kernel did not discard anonymous mmap pages")

        mmap_obj[0] = 0xAB
        assert _page_residency(mmap_obj, size) == [True, False, False]

        sor._fallback_populate_write(mmap_obj, 0, size)

        assert _page_residency(mmap_obj, size) == [True, True, True]
        assert mmap_obj[0] == 0xAB
    finally:
        mmap_obj.close()


def test_madvise_unexpected_oserror_propagates(iid, monkeypatch):
    """Only EINVAL triggers the fallback.  Other OSErrors (e.g. EIO) must
    propagate out of __init__, not be silently masked by the fallback branch.
    """
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    monkeypatch.setattr(
        sor,
        "_madvise_populate_write",
        lambda mm, off, ln: (_ for _ in ()).throw(
            OSError(errno.EIO, "simulated I/O failure")
        ),
    )
    with pytest.raises(OSError) as exc_info:
        _make_region(iid)
    assert exc_info.value.errno == errno.EIO


def test_madvise_efault_raises_shm_diagnostic():
    """EFAULT from MADV_POPULATE_WRITE (a full tmpfs) becomes an OSError naming
    /dev/shm, chained to the original error; EINVAL passes through."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    efault = OSError(errno.EFAULT, "Bad address")
    with pytest.raises(OSError, match="/dev/shm") as exc_info:
        sor._madvise_populate_write(
            SimpleNamespace(madvise=MagicMock(side_effect=efault)), 0, PAGE_SIZE
        )
    assert exc_info.value.errno == errno.EFAULT
    assert exc_info.value.__cause__ is efault

    einval = OSError(errno.EINVAL, "Invalid argument")
    with pytest.raises(OSError) as einval_info:
        sor._madvise_populate_write(
            SimpleNamespace(madvise=MagicMock(side_effect=einval)), 0, PAGE_SIZE
        )
    assert einval_info.value is einval


def test_segmented_region_maps_files_back_to_back(iid, monkeypatch):
    """Rows split over three shm files mapped back to back: each worker sees
    the other's writes in every file, and the creator removes every file."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    # The reservation must not need a writable temp directory.
    monkeypatch.setattr(tempfile, "tempdir", "/nonexistent")
    map_segments = SharedOffloadRegion._map_segments

    def check_reservation(region):
        base = ctypes.addressof(ctypes.c_char.from_buffer(region.mmap_obj))
        in_reservation = False
        with open("/proc/self/smaps") as smaps:
            for line in smaps:
                fields = line.split()
                if "-" in fields[0]:
                    start, end = (int(value, 16) for value in fields[0].split("-"))
                    in_reservation = start <= base < end
                elif in_reservation and fields[0] == "VmFlags:":
                    assert "ac" not in fields[1:]
                    break
            else:
                pytest.fail("Reservation mapping was absent from smaps")
        map_segments(region)

    monkeypatch.setattr(SharedOffloadRegion, "_map_segments", check_reservation)
    regions = [
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=5,
            rank=rank,
            kv_bytes_per_chunk=2 * PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            num_segments=3,
            unlink_owner=rank == 1,
        )
        for rank in range(2)
    ]
    segments = regions[0]._segments
    try:
        assert [length // PAGE_SIZE for _, _, length in segments] == [4, 4, 2]
        for rank, region in enumerate(regions):
            ranges = list(region.iter_worker_slot_ranges())
            first_row = rank * 5 // 2
            assert ranges[0] == ((first_row * 2 + rank) * PAGE_SIZE, PAGE_SIZE)
            assert sorted(ranges) == [
                ((row * 2 + rank) * PAGE_SIZE, PAGE_SIZE) for row in range(5)
            ]
            region.create_next_worker_view(PAGE_SIZE).fill_(rank + 1)
        rows = regions[0].base_tensor.view(5, 2, PAGE_SIZE)
        assert (rows[:, 0] == 1).all() and (rows[:, 1] == 2).all()
        del rows
    finally:
        for region in regions:
            region.cleanup()
    assert not any(os.path.exists(path) for path, _, _ in segments)


def test_segment_creation_failure_removes_partial_segments(iid, monkeypatch):
    """A failed segment truncate must close its fd and remove every pathname."""
    # Count only the region's own opens.
    monkeypatch.setattr(region_module, "_reclaim_orphaned_regions", lambda: None)
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    real_ftruncate = os.ftruncate
    real_open = os.open
    opened_fds: list[int] = []

    def track_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened_fds.append(fd)
        return fd

    def fail_first_ftruncate(fd, length):
        if len(opened_fds) == 2 and fd == opened_fds[1]:
            raise OSError(errno.EFBIG, "simulated segment size failure")
        return real_ftruncate(fd, length)

    monkeypatch.setattr(region_module.os, "open", track_open)
    monkeypatch.setattr(region_module.os, "ftruncate", fail_first_ftruncate)

    with pytest.raises(OSError, match="simulated segment size failure"):
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=2,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            num_segments=2,
            unlink_owner=True,
        )

    assert len(opened_fds) == 2
    for fd in opened_fds:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert not any(
        os.path.exists(path)
        for path in (
            f"/dev/shm/vllm_offload_{iid}.mmap",
            f"/dev/shm/vllm_offload_{iid}.mmap.1",
        )
    )


@pytest.mark.parametrize("num_segments", [1, 3])
def test_region_is_left_out_of_core_dumps(iid, monkeypatch, num_segments):
    """Every mapping of the region, segment files included, is skipped by
    core dumps."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=5,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=num_segments,
        unlink_owner=True,
    )
    try:
        assert len(region._segments) == num_segments
        start = region.base_tensor.data_ptr()
        assert core_dumped_bytes(start, start + region.total_size_bytes) == 0
    finally:
        region.cleanup()


@pytest.mark.parametrize("num_segments", [1, 3])
def test_single_chunk_segments_preserve_shared_canonical_views(
    iid, monkeypatch, num_segments
):
    """Backing boundaries must not change flat HiSparse views or peer writes."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    huge_page = 2 << 20
    pool_bytes = 5 * huge_page + PAGE_SIZE
    regions = [
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=pool_bytes,
            cpu_page_size=pool_bytes,
            num_segments=num_segments,
            unlink_owner=rank == 1,
        )
        for rank in range(2)
    ]
    paths = [path for path, _, _ in regions[0]._segments]
    try:
        assert len(paths) == num_segments
        segments = regions[0]._segments
        assert all(offset % huge_page == 0 for _, offset, _ in segments)
        assert sum(length for _, _, length in segments) == pool_bytes
        if num_segments > 1:
            assert [length for _, _, length in segments] == [
                2 * huge_page,
                2 * huge_page,
                huge_page + PAGE_SIZE,
            ]
        a = regions[0].create_next_canonical_view(pool_bytes)
        b = regions[1].create_next_canonical_view(pool_bytes)
        a.fill_(17)
        assert (b == 17).all()
        b[2 * huge_page - 1 : 2 * huge_page + 1] = 29
        assert (a[2 * huge_page - 1 : 2 * huge_page + 1] == 29).all()
        del a, b
    finally:
        for region in regions:
            region.cleanup()
    assert not any(os.path.exists(path) for path in paths)


# ---------------------------------------------------------------------------
# Multi-worker race — concurrent construction
# ---------------------------------------------------------------------------


def test_multi_worker_race_shared_memory_visible(iid):
    """After a concurrent construction race, MAP_SHARED is intact across all workers."""
    num_workers = 8
    regions, errors = _race_construct(iid, num_workers=num_workers)
    try:
        assert not errors, f"Workers raised: {errors}"
        assert len(regions) == num_workers, "Some workers failed to construct"

        writer_mmap = regions[0].mmap_obj
        assert writer_mmap is not None
        writer_mmap[0] = 0xAB
        for r in regions:
            assert r.total_size_bytes == 4 * num_workers * PAGE_SIZE
            assert r.mmap_obj is not None
            assert r.mmap_obj[0] == 0xAB
    finally:
        for r in regions:
            r.cleanup()
        if regions:
            _cleanup_file(regions[0].mmap_path)


def test_multiprocess_race_construct_and_write(iid):
    """N processes race to construct the same SharedOffloadRegion, each writes
    fill_value = rank+1 into their slot; parent verifies interleaved layout."""
    num_workers = 4
    num_chunks = 3

    ctx = get_mp_context()
    done_queue = ctx.Queue()
    cleanup_queue = ctx.Queue()

    procs = [
        ctx.Process(
            target=_mp_race_construct_and_write,
            args=(
                iid,
                num_chunks,
                rank,
                num_workers,
                PAGE_SIZE,
                rank + 1,
                done_queue,
                cleanup_queue,
            ),
        )
        for rank in range(num_workers)
    ]
    for p in procs:
        p.start()

    results = {}
    for _ in range(num_workers):
        r = done_queue.get(timeout=30)
        results[r["rank"]] = r

    for rank, r in results.items():
        assert r["error"] is None, f"rank {rank}: {r['error']}"

    # Read the raw file while all workers still hold it open.
    mmap_path = f"/dev/shm/vllm_offload_{iid}.mmap"
    with open(mmap_path, "rb") as f:
        raw = f.read()

    for chunk in range(num_chunks):
        for w in range(num_workers):
            slot_start = (chunk * num_workers + w) * PAGE_SIZE
            slot = raw[slot_start : slot_start + PAGE_SIZE]
            expected = w + 1  # fill_value = rank + 1
            assert all(b == expected for b in slot), (
                f"chunk {chunk}, worker {w}: expected {expected} but got wrong bytes"
            )

    # Unblock all workers to clean up.
    for _ in range(num_workers):
        cleanup_queue.put(True)
    for p in procs:
        p.join(timeout=10)
        assert p.exitcode == 0
    _cleanup_file(mmap_path)


def test_loser_of_create_race_opens_existing_full_size_file(iid):
    """A constructor that finds the file already at full size — it lost the
    O_EXCL race to a concurrent process that has already ftruncated — must
    open the existing file with its own fd and reach working state, never a
    recovery path that references an fd the failed create never set.

    The winner holds its shared lock, as a live sibling would: an unlocked
    full-size region under the booting engine's name is a dead prior
    incarnation, which the boot sweep reclaims before the create."""
    num_chunks = 4
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    winner_fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.ftruncate(winner_fd, num_chunks * PAGE_SIZE)
    fcntl.flock(winner_fd, fcntl.LOCK_SH)
    try:
        loser = SharedOffloadRegion(
            engine_id=iid,
            num_chunks=num_chunks,
            rank=None,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            unlink_owner=False,
        )
        try:
            assert not loser._created_for_peers
            assert loser.fd is not None and loser.fd != winner_fd
            mmap_obj = loser.mmap_obj
            assert mmap_obj is not None
            assert not mmap_obj.closed
            assert os.fstat(loser.fd).st_size == num_chunks * PAGE_SIZE
            mmap_obj[0:1] = b"\x5a"
            assert memoryview(mmap_obj)[0:1] == b"\x5a"
        finally:
            loser.cleanup()
    finally:
        os.close(winner_fd)
        _cleanup_file(path)


def test_loser_waits_for_creator_mid_creation_then_succeeds(iid, monkeypatch):
    """A constructor arriving between the winner's O_EXCL create and its
    ftruncate must wait for the file to reach full size, then succeed.

    The creator holds its shared lock for the whole creation, as in
    production, so the loser's boot sweep cannot mistake the file for a
    dead prior incarnation once it reaches full size. The creator finishes
    only once the loser is waiting on the zero-length file."""
    num_chunks = 2
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    creator_fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    fcntl.flock(creator_fd, fcntl.LOCK_SH)
    real_wait = region_module._wait_for_file_size
    waited_on_sizes: list[int] = []

    def finish_creation_while_waiting(fd, expected_size, *args, **kwargs):
        waited_on_sizes.append(os.fstat(fd).st_size)
        creator = threading.Thread(
            target=os.ftruncate, args=(creator_fd, num_chunks * PAGE_SIZE)
        )
        creator.start()
        try:
            real_wait(fd, expected_size, *args, **kwargs)
        finally:
            creator.join()

    monkeypatch.setattr(
        region_module, "_wait_for_file_size", finish_creation_while_waiting
    )
    try:
        loser = SharedOffloadRegion(
            engine_id=iid,
            num_chunks=num_chunks,
            rank=None,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            unlink_owner=False,
        )
        try:
            assert waited_on_sizes == [0]
            assert not loser._created_for_peers
            assert os.fstat(loser.fd).st_size == num_chunks * PAGE_SIZE
            mmap_obj = loser.mmap_obj
            assert mmap_obj is not None and not mmap_obj.closed
        finally:
            loser.cleanup()
    finally:
        os.close(creator_fd)
        _cleanup_file(path)


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


def test_cleanup_creator_all_effects(iid):
    """cleanup() on the creator closes mmap, closes fd, and removes the file."""
    r = _make_region(iid, unlink_owner=False)
    path = r.mmap_path
    assert os.path.exists(path)
    # captured before cleanup(), which clears both attributes on the region
    fd = r.fd
    mmap_obj = r.mmap_obj
    assert fd is not None
    assert mmap_obj is not None

    r.cleanup()

    assert mmap_obj.closed, "mmap should be closed after cleanup"
    assert not os.path.exists(path), "creator should remove the file"
    with pytest.raises(OSError):
        os.fstat(fd)  # fd should be closed


def test_cleanup_non_creator_all_effects(iid):
    """cleanup() on a non-creator closes mmap and fd, but leaves the file on disk."""
    r0 = _make_region(iid, unlink_owner=False)  # initializer
    r1 = _make_region(iid, unlink_owner=False)  # joiner
    path = r0.mmap_path
    # captured before cleanup(), which clears both attributes on the region
    fd1 = r1.fd
    mmap_obj1 = r1.mmap_obj
    assert fd1 is not None
    assert mmap_obj1 is not None
    try:
        r1.cleanup()

        assert mmap_obj1.closed, "mmap should be closed after cleanup"
        assert os.path.exists(path), "non-owner must not remove the file"
        with pytest.raises(OSError):
            os.fstat(fd1)  # fd should be closed
    finally:
        r0.cleanup()
        _cleanup_file(path)


def test_no_barrier_unlink_owner_failure_removes_joined_path(iid, monkeypatch):
    """A failed non-owner preserves the caller's file for the terminal owner."""
    initializer = _make_region(iid, unlink_owner=False)
    path = initializer.mmap_path
    monkeypatch.setattr(
        region_module.mmap,
        "mmap",
        MagicMock(side_effect=OSError("scheduler mmap failed")),
    )
    try:
        with pytest.raises(OSError, match="scheduler mmap failed"):
            _make_region(iid, rank=None, mmap_path=path, unlink_owner=False)
        assert os.path.exists(path)

        with pytest.raises(OSError, match="scheduler mmap failed"):
            _make_region(iid, rank=None, unlink_owner=True)

        assert not os.path.exists(path)
    finally:
        initializer.cleanup()
        _cleanup_file(path)


def test_cleanup_unregisters_every_pinned_chunk(iid):
    """cleanup() must release every chunk from a split host registration."""
    r = _make_region(iid)
    registrar = MagicMock(spec=DeviceRuntime)
    r._registrar = registrar
    r.pinned_addresses = [0x100000, 0x200000, 0x300000]
    r.is_pinned = True

    r.cleanup()

    assert registrar.unregister_host.call_args_list == [
        call(0x300000),
        call(0x200000),
        call(0x100000),
    ]


def test_cleanup_removes_reglock_file(iid, host_register):
    """cleanup() on the creator must remove the .reglock registration file.

    Registration creates `<mmap_path>.reglock` lazily and closes its fd
    when done, so without an explicit removal every engine start leaves a
    zero-byte inode in /dev/shm.
    """
    region = _make_region(iid, unlink_owner=False)
    reglock_path = region.mmap_path + ".reglock"
    try:
        endpoint_module.pin_mmap_region(region)
        assert os.path.exists(reglock_path), "registration must create the reglock"

        region.cleanup()

        assert not os.path.exists(reglock_path), (
            "creator cleanup must remove the reglock file"
        )
        assert not os.path.exists(region.mmap_path)
    finally:
        _cleanup_file(region.mmap_path)
        _cleanup_file(reglock_path)


def test_barrier_cleanup_removes_reglock_file(iid, host_register):
    """cleanup() must remove the reglock on the barrier flow too.

    The barrier drops the region name at construction, so the creator
    flag that gates the region unlink is already false by the time
    cleanup() runs. The reglock is then the only name the engine leaves
    in /dev/shm, and it would leak one inode per boot.
    """
    region = _make_region(iid, barrier=lambda: None)
    reglock_path = region.mmap_path + ".reglock"
    try:
        endpoint_module.pin_mmap_region(region)
        assert os.path.exists(reglock_path), "registration must create the reglock"

        region.cleanup()

        assert not os.path.exists(reglock_path), (
            "barrier-flow cleanup must remove the reglock file"
        )
    finally:
        region.cleanup()
        _cleanup_file(region.mmap_path)
        _cleanup_file(reglock_path)


def test_abort_startup_cleanup_removes_reglock_file(iid, host_register):
    region = _make_region(iid)
    reglock_path = region.mmap_path + ".reglock"
    try:
        endpoint_module.pin_mmap_region(region)
        assert os.path.exists(reglock_path)
        region.abort_startup_cleanup()
        assert not os.path.exists(reglock_path)
    finally:
        _cleanup_file(reglock_path)


def test_host_registration_reuses_cudart(monkeypatch):
    """Registering and releasing multiple slots constructs one runtime wrapper."""
    cudart = MagicMock()
    cudart.cudaHostRegister.return_value = 0
    cudart.cudaHostUnregister.return_value = 0
    constructor = MagicMock(return_value=cudart)
    monkeypatch.setattr(cuda_module, "CudaRTLibrary", constructor)
    cuda_module._get_cudart.cache_clear()
    try:
        runtime = cuda_module.CudaRuntime()
        for ptr in (0x100000, 0x200000):
            assert runtime.register_host(ptr, PAGE_SIZE)
            runtime.unregister_host(ptr)
        constructor.assert_called_once_with()
        assert cudart.cudaHostRegister.call_count == 2
        assert cudart.cudaHostUnregister.call_count == 2
    finally:
        cuda_module._get_cudart.cache_clear()


def test_cleanup_after_create_next_worker_view_releases_mmap(iid):
    """cleanup() must close the mmap even after create_next_worker_view was called.
    create_next_worker_view returns a view that shares storage with _base; both must be
    released before mmap.close() can succeed."""
    r = _make_region(iid)
    mmap_obj = r.mmap_obj  # captured before cleanup() clears it
    assert mmap_obj is not None

    t = r.create_next_worker_view(PAGE_SIZE)
    del t

    r.cleanup()

    assert mmap_obj.closed, "mmap should be closed after releasing the tensor"


# ---------------------------------------------------------------------------
# _wait_for_file_size
# ---------------------------------------------------------------------------


def test_wait_for_file_size_already_large_enough(tmp_path):
    """_wait_for_file_size must return immediately when file is already big enough."""
    fd = os.open(str(tmp_path / "ready.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, PAGE_SIZE)
        start = time.monotonic()
        _wait_for_file_size(fd, PAGE_SIZE, timeout=5.0)
        assert time.monotonic() - start < 0.5
    finally:
        os.close(fd)


def test_wait_for_file_size_waits_for_grow(tmp_path):
    """_wait_for_file_size must return once a background thread grows the file."""
    fd = os.open(str(tmp_path / "grow.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:

        def grow():
            time.sleep(0.05)
            os.ftruncate(fd, PAGE_SIZE)

        t = threading.Thread(target=grow)
        t.start()
        _wait_for_file_size(fd, PAGE_SIZE, timeout=5.0)  # must not raise
        t.join()
    finally:
        os.close(fd)


def test_wait_for_file_size_timeout(tmp_path):
    """_wait_for_file_size must raise TimeoutError when the file never grows."""
    fd = os.open(str(tmp_path / "stuck.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        with pytest.raises(TimeoutError):
            _wait_for_file_size(fd, PAGE_SIZE, timeout=0.1)
    finally:
        os.close(fd)


@pytest.mark.skip_global_cleanup
def test_wait_for_file_size_rejects_unlinked_file(tmp_path):
    path = tmp_path / "unlinked.mmap"
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.unlink(path)
        with pytest.raises(RuntimeError, match="creator failed"):
            _wait_for_file_size(fd, PAGE_SIZE, timeout=1.0)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Constructor — capacity validation
# ---------------------------------------------------------------------------


@pytest.mark.skip_global_cleanup
@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="requires /dev/shm")
def test_creator_memory_check_runs_only_for_creator(iid):
    checked_sizes: list[int] = []
    creator = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        creator_memory_check=checked_sizes.append,
        unlink_owner=False,
    )
    joiner: SharedOffloadRegion | None = None
    try:
        joiner = SharedOffloadRegion(
            engine_id=iid,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            creator_memory_check=checked_sizes.append,
            unlink_owner=False,
        )
        assert checked_sizes == [4 * PAGE_SIZE]
    finally:
        if joiner is not None:
            joiner.cleanup()
        creator.cleanup()
        _cleanup_file(creator.mmap_path)


def test_insufficient_space_raises_clear_error(monkeypatch):
    """A failed creator capacity check must clean up and give a clear error."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    engine_id = str(uuid.uuid4())
    mmap_path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    # A real fd and a real file keep os.fstat/os.stat unpatched: patching those
    # process-wide breaks unrelated machinery that runs during the test.
    fd = os.open(mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    # The sweep would consume the stubbed fd.
    monkeypatch.setattr(region, "_reclaim_orphaned_regions", lambda: None)
    mock_open = MagicMock(return_value=fd)
    mock_unlink = MagicMock()
    mock_close = MagicMock()
    monkeypatch.setattr(region.os, "open", mock_open)
    monkeypatch.setattr(region.os, "unlink", mock_unlink)
    monkeypatch.setattr(region.os, "close", mock_close)
    mock_check = MagicMock(
        side_effect=RuntimeError("Insufficient space in /dev/shm: 30 GB required.")
    )
    monkeypatch.setattr(
        region,
        "check_shm_free_space",
        mock_check,
    )

    with pytest.raises(RuntimeError, match="Insufficient space"):
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            unlink_owner=True,
        )

    try:
        mock_unlink.assert_called_once_with(mmap_path)
        mock_close.assert_called_once_with(fd)
        mock_check.assert_called_once_with(
            4 * PAGE_SIZE,
            shm_path="/dev/shm",
            allocation_name="CPU KV offload shared region in /dev/shm",
        )
    finally:
        # os.* are still patched on the real module; restore before real cleanup.
        monkeypatch.undo()
        os.close(fd)
        _cleanup_file(mmap_path)


def test_ftruncate_failure_removes_newly_created_file(monkeypatch):
    """A failed initialization must close and unlink its newly created file."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    engine_id = str(uuid.uuid4())
    mmap_path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    mock_unlink = MagicMock()
    mock_close = MagicMock()
    fd = os.open(mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    # The sweep would consume the stubbed fd.
    monkeypatch.setattr(region, "_reclaim_orphaned_regions", lambda: None)
    monkeypatch.setattr(region.os, "open", MagicMock(return_value=fd))
    monkeypatch.setattr(region.os, "unlink", mock_unlink)
    monkeypatch.setattr(region.os, "close", mock_close)
    monkeypatch.setattr(region, "check_shm_free_space", MagicMock())
    monkeypatch.setattr(
        region.os,
        "ftruncate",
        MagicMock(side_effect=OSError("ftruncate failed")),
    )

    with pytest.raises(OSError, match="ftruncate failed"):
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            unlink_owner=True,
        )

    try:
        mock_unlink.assert_called_once_with(mmap_path)
        mock_close.assert_called_once_with(fd)
    finally:
        # os.* are still patched on the real module; restore before real cleanup.
        monkeypatch.undo()
        os.close(fd)
        _cleanup_file(mmap_path)


# ---------------------------------------------------------------------------
# Unlink-after-barrier — leak immunity to hard kills
# ---------------------------------------------------------------------------


def test_cleanup_keeps_region_mapped_while_buffers_are_exported(iid):
    """A native user's buffer export must block unmapping -- unmapping under it
    would let the NIC write into reused address space. The pathname still goes."""
    region = _make_region(iid)
    export = ctypes.c_char.from_buffer(region.mmap_obj)
    try:
        region.cleanup()
        assert region.mmap_obj is not None and not region.mmap_obj.closed
        assert not os.path.exists(region.mmap_path), "pathname must still go"
        assert region.mmap_obj[0:1] == b"\x00", "mapping must stay readable"
    finally:
        del export
        region.mmap_obj.close()  # type: ignore[union-attr]
        _cleanup_file(region.mmap_path)


def test_cleanup_keeps_kv_memoryview_valid(iid):
    """A borrowed KV memoryview remains usable after region cleanup."""
    region = _make_region(iid)
    view = region.create_kv_memoryview()
    try:
        view[0, 0] = 17
        region.cleanup()

        assert region.mmap_obj is not None and not region.mmap_obj.closed
        assert view[0, 0] == 17
        view[0, 0] = 29
        assert region.mmap_obj[0:1] == b"\x1d"
    finally:
        view.release()
        if region.mmap_obj is not None and not region.mmap_obj.closed:
            region.mmap_obj.close()
        _cleanup_file(region.mmap_path)


def test_private_region_unlinked_once_mapped(iid):
    """A private region has no joiners, so its name is dropped without a
    barrier while the mapping stays valid."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"

    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        unlink_owner=True,
        private=True,
    )
    try:
        assert not os.path.exists(path)
        t = region.create_next_worker_view(PAGE_SIZE)
        t[:, :] = 7
        assert region.mmap_obj is not None
        assert memoryview(region.mmap_obj)[0] == 7
        del t
    finally:
        region.cleanup()
        _cleanup_file(path)


def test_backing_file_unlinked_after_barrier(iid):
    """The file must exist until the barrier releases (late joiners need the
    name) and be gone right after, so no exit path can leak it."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    seen_at_barrier = []

    region = _make_region(
        iid, barrier=lambda: seen_at_barrier.append(os.path.exists(path))
    )
    try:
        assert seen_at_barrier == [True], "file must exist during rendezvous"
        assert not os.path.exists(path), "name must be dropped after the barrier"
        t = region.create_next_worker_view(PAGE_SIZE)
        t[:, :] = 7
        assert region.mmap_obj is not None
        assert memoryview(region.mmap_obj)[0] == 7, "mapping must stay valid"
        del t
        # A stale generation must not unlink the path of its replacement.
        replacement = _make_region(iid, unlink_owner=False)
        try:
            region._unlink()
            assert os.stat(path).st_ino == os.fstat(replacement.fd).st_ino
        finally:
            replacement.cleanup()
    finally:
        region.cleanup()
        _cleanup_file(path)


def test_base_tensor_failure_after_barrier_aborts_region(iid, monkeypatch):
    """Post-barrier setup errors must release the mapping and shared path."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    real_mmap = mmap.mmap
    mapped_fds: list[int] = []
    mapped_objects: list[mmap.mmap] = []

    def record_mmap(fd, *args, **kwargs):
        mapped_fds.append(fd)
        mapped_obj = real_mmap(fd, *args, **kwargs)
        mapped_objects.append(mapped_obj)
        return mapped_obj

    def fail_frombuffer(*args, **kwargs):
        raise RuntimeError("base tensor failed")

    monkeypatch.setattr(region_module.mmap, "mmap", record_mmap)
    monkeypatch.setattr(region_module.torch, "frombuffer", fail_frombuffer)

    with pytest.raises(RuntimeError, match="base tensor failed"):
        _make_region(iid, barrier=lambda: None, unlink_owner=False)

    assert len(mapped_objects) == 1
    assert mapped_objects[0].closed
    with pytest.raises(OSError):
        os.fstat(mapped_fds[0])
    assert not os.path.exists(path)


def test_unlink_owner_tolerates_path_removed_by_peer(iid):
    """An already-unlinked path is a successful ownership handoff."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    region = _make_region(iid, barrier=lambda: os.unlink(path))
    try:
        assert not os.path.exists(path)
    finally:
        region.cleanup()
        _cleanup_file(path)


@pytest.mark.parametrize("populate_shard", [None, (0, 1)])
def test_barrier_failure_unlinks_local_owner_and_raises(iid, populate_shard):
    """A failed rendezvous must remove the local owner's file and re-raise, not
    leave a stub that wedges the next start in _wait_for_file_size."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    with pytest.raises(RuntimeError, match="peer died"):
        _make_region(
            iid,
            barrier=MagicMock(side_effect=RuntimeError("peer died")),
            populate_shard=populate_shard,
        )
    assert not os.path.exists(path)


def test_join_only_refuses_to_create(iid):
    """A join-only opener removes the empty file it won with O_EXCL."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    with pytest.raises(RuntimeError, match="must already exist"):
        _make_region(iid, join_only=True, unlink_owner=True, populate=False)
    assert not os.path.exists(path)


def test_join_only_maps_an_existing_file(iid, tmp_path, monkeypatch):
    """A join-only opener maps a file someone else already created."""
    monkeypatch.setattr(region_module, "SHM_PATH", str(tmp_path))
    path = tmp_path / f"vllm_offload_{iid}.mmap"
    with path.open("xb") as existing:
        existing.truncate(4 * PAGE_SIZE)
        # A live worker holds this lock; without it the file is an orphan.
        fcntl.flock(existing, fcntl.LOCK_SH)

        with _region(iid, unlink_owner=False, join_only=True, populate=False) as r:
            assert os.fstat(r.fd).st_ino == os.fstat(existing.fileno()).st_ino
            assert path.exists()


@pytest.mark.parametrize("barrier", [None, lambda: None], ids=["no-barrier", "barrier"])
def test_joiner_owner_unlinks_ready_file(iid, tmp_path, monkeypatch, barrier):
    """The designated owner must unlink a file that another opener sized."""
    monkeypatch.setattr(region_module, "SHM_PATH", str(tmp_path))
    path = tmp_path / f"vllm_offload_{iid}.mmap"
    with path.open("xb") as ready:
        ready.truncate(4 * PAGE_SIZE)
        # A live opener holds this lock; without it the file is an orphan.
        fcntl.flock(ready, fcntl.LOCK_SH)

        with _region(iid, barrier=barrier, unlink_owner=True) as r:
            assert os.fstat(r.fd).st_ino == os.fstat(ready.fileno()).st_ino
            assert not path.exists()


def test_joiner_preserves_replacement_after_open(iid, tmp_path, monkeypatch):
    """Once the opened file is fully sized, a replacement at the same path
    must survive the owner's unlink."""
    path = tmp_path / "region.mmap"
    path.write_bytes(bytes(4 * PAGE_SIZE))
    real_wait = region_module._wait_for_file_size
    replaced = False

    def wait_then_replace(fd, expected_size):
        nonlocal replaced
        real_wait(fd, expected_size)
        replaced = True
        path.unlink()
        path.write_bytes(b"replacement")

    monkeypatch.setattr(region_module, "_wait_for_file_size", wait_then_replace)
    with _region(iid, mmap_path=str(path), unlink_owner=True, populate=False):
        assert replaced
        assert path.read_bytes() == b"replacement"


@pytest.mark.parametrize("replicated", [False, True])
def test_mp_barrier_unlinks_file_and_survives_sigkill(iid, replicated):
    """With a real cross-process barrier every worker maps one shared inode,
    the name is gone while they run, and SIGKILL leaks nothing."""
    num_workers = 2
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    ctx = get_mp_context()
    barrier = ctx.Barrier(num_workers)
    done_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_barrier_construct_and_hold,
            args=(iid, rank, num_workers, barrier, rank + 1, done_queue, replicated),
        )
        for rank in range(num_workers)
    ]
    try:
        for p in procs:
            p.start()
        results = [done_queue.get(timeout=30) for _ in range(num_workers)]
        for r in results:
            assert r["error"] is None, f"rank {r['rank']}: {r['error']}"
        assert len({r["inode"] for r in results}) == 1, "workers split onto two files"
        assert not any(r["path_exists"] for r in results)
        assert all(r["contents_match"] for r in results)
        assert sum(r["populate_calls"] for r in results) == num_workers
        assert not os.path.exists(path)
    finally:
        for p in procs:
            p.kill()  # SIGKILL: no cleanup() runs
            p.join(timeout=10)

    assert not os.path.exists(path), "SIGKILL must not leak the file"
    with _region(iid, unlink_owner=False) as restarted:
        assert os.path.exists(restarted.mmap_path), "restart must create a new file"


@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="requires /dev/shm")
@pytest.mark.parametrize("local_world_size", [4, 2])
def test_mp_hisparse_host_pool_is_shared_per_node(iid, local_world_size):
    """TP ranks map one HiSparse host pool per node, created, fully populated
    by that node's ranks and written by its leader; SIGKILL leaks none."""
    tp_size = 4
    num_nodes = tp_size // local_world_size
    ctx = get_mp_context()
    barrier = ctx.Barrier(tp_size)
    done_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_hisparse_allocate_and_hold,
            args=(iid, rank, local_world_size, barrier, done_queue),
        )
        for rank in range(tp_size)
    ]

    def leaked_files() -> list[str]:
        return [f for f in os.listdir("/dev/shm") if f"hisparse_{iid}_" in f]

    try:
        for p in procs:
            p.start()
        results = [done_queue.get(timeout=30) for _ in range(tp_size)]
        for r in results:
            assert r["error"] is None, f"rank {r['rank']}: {r['error']}"
        nodes: dict[int, list[dict]] = {}
        for r in results:
            nodes.setdefault(r["leader"], []).append(r)
        assert sorted(nodes) == list(range(0, tp_size, local_world_size))
        assert len({r["inode"] for r in results}) == num_nodes
        for node in nodes.values():
            assert len({r["inode"] for r in node}) == 1
            covered = sorted(span for r in node for span in r["populated"])
            assert sum(length for _, length in covered) == node[0]["total_size"]
            assert covered[0][0] == 0
        assert all(r["contents_match"] for r in results)
        assert not any(r["path_exists"] for r in results)
    finally:
        for p in procs:
            p.kill()  # SIGKILL: no cleanup() runs
            p.join(timeout=10)

    assert leaked_files() == [], "SIGKILL must not leak the files"


@pytest.mark.parametrize(
    "failure_phase,populate_shard",
    [("shm", None), ("memory", None)]
    + [
        (phase, (0, 1))
        for phase in ("shm", "memory", "probe", "population", "population_view")
    ],
)
def test_setup_failure_before_barrier_releases_peers(
    iid, monkeypatch, failure_phase, populate_shard
):
    """A worker that dies before the rendezvous must still arrive at the
    barrier, or its peers block in the collective until it times out."""
    failure = MagicMock(side_effect=ValueError("setup failed"))
    memory_check = failure if failure_phase == "memory" else None
    if failure_phase == "shm":
        monkeypatch.setattr(region_module, "check_shm_free_space", failure)
    elif failure_phase in ("probe", "population", "population_view"):

        def populate(mm, offset, length):
            failure(memoryview(mm) if failure_phase == "population_view" else None)

        monkeypatch.setattr(
            region_module,
            "_get_populate_write_fn",
            failure if failure_phase == "probe" else lambda mm: populate,
        )
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    seen_at_barrier = []
    barrier = MagicMock(
        side_effect=lambda: seen_at_barrier.append(os.path.exists(path))
    )

    with pytest.raises(ValueError, match="setup failed"):
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            barrier=barrier,
            creator_memory_check=memory_check,
            populate_shard=populate_shard,
            unlink_owner=True,
        )

    assert barrier.call_count == (2 if populate_shard is not None else 1)
    assert seen_at_barrier == (
        [False] * barrier.call_count
        if failure_phase in ("shm", "memory")
        else [True, False]
    )


def test_mmap_failure_unlinks_initialized_file_before_releasing_peers(iid, monkeypatch):
    """A failed initialization must drop its file before arriving
    at the barrier, so the next start does not land on a stale file."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    monkeypatch.setattr("mmap.mmap", MagicMock(side_effect=OSError("mmap")))
    seen_at_barrier = []

    with pytest.raises(OSError, match="mmap"):
        _make_region(iid, barrier=lambda: seen_at_barrier.append(os.path.exists(path)))

    assert seen_at_barrier == [False], "file must be gone before peers release"


@pytest.mark.parametrize("failure_phase", ["shm", "population"])
def test_barrier_release_failure_keeps_original_error(iid, monkeypatch, failure_phase):
    """When releasing the peers fails too, the setup error that explains the
    failure must be the one that propagates."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    failure = MagicMock(side_effect=RuntimeError("setup failed"))
    if failure_phase == "shm":
        monkeypatch.setattr(region, "check_shm_free_space", failure)
    else:
        monkeypatch.setattr(region, "_get_populate_write_fn", lambda mm: failure)

    barrier = MagicMock(
        side_effect=[None, TimeoutError("barrier")]
        if failure_phase == "population"
        else TimeoutError("barrier")
    )
    with pytest.raises(RuntimeError, match="setup failed"):
        _make_region(
            iid,
            barrier=barrier,
            populate_shard=(0, 1) if failure_phase == "population" else None,
        )

    assert barrier.call_count == (2 if failure_phase == "population" else 1)
    assert not os.path.exists(f"/dev/shm/vllm_offload_{iid}.mmap")


# ---------------------------------------------------------------------------
# Orphan reclamation
# ---------------------------------------------------------------------------


def _write_orphan(engine_id: str, size: int = PAGE_SIZE) -> str:
    """Leave behind a region file the way a hard-killed engine would."""
    path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, size)
    finally:
        os.close(fd)
    return path


def _write_orphan_reglock(engine_id: str, age_s: float = 0.0) -> str:
    """Leave behind a registration lock whose region name is gone.

    The barrier flow drops the region name at construction, so a crashed
    engine leaves its reglock behind with no region file beside it. The
    age backdates the lock's mtime past the sweeper's orphan window."""
    path = f"/dev/shm/vllm_offload_{engine_id}.mmap.reglock"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(fd)
    if age_s:
        stamp = time.time() - age_s
        os.utime(path, (stamp, stamp))
    return path


def test_orphaned_region_is_reclaimed(iid):
    """A region left by a crashed engine is removed when the next one starts.

    cleanup() unlinks the file on a graceful shutdown, but a SIGKILL or an
    OOM kill skips it. Where /dev/shm outlives the process the orphan keeps
    consuming the tmpfs budget, so the next start must reclaim it.
    """
    orphan = _write_orphan(f"{iid}-orphan")
    assert os.path.exists(orphan)

    region = _make_region(iid)
    try:
        assert not os.path.exists(orphan)
    finally:
        region.cleanup()
        _cleanup_file(orphan)


def test_orphaned_segmented_region_is_reclaimed_with_its_segments(iid):
    """A multi-segment orphan must take its numbered segment files with it.

    Only the first segment carries the engine's liveness mark; the others
    are only reachable through the base name, so reclaiming the base
    without its siblings would trade one leak for another."""
    orphan = _write_orphan(f"{iid}-orphan")
    segments = []
    for i in (1, 2):
        segment = f"{orphan}.{i}"
        fd = os.open(segment, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.ftruncate(fd, PAGE_SIZE)
        os.close(fd)
        segments.append(segment)

    region = _make_region(iid)
    try:
        assert not os.path.exists(orphan)
        for segment in segments:
            assert not os.path.exists(segment), (
                f"segment {segment} must be reclaimed with its base file"
            )
    finally:
        region.cleanup()
        for segment in segments:
            _cleanup_file(segment)
        _cleanup_file(orphan)


def _write_stalled_creation(engine_id: str, age_s: float) -> tuple[str, list[str]]:
    """Leave behind a hard-killed creator's mid-creation state: a zero-length
    base (created first, sized last) with its numbered segments already at
    full size, the way a SIGKILL between the segment ftruncates and the base
    ftruncate would. The age backdates the base's mtime."""
    orphan = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    fd = os.open(orphan, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(fd)
    segments = []
    for i in (1, 2):
        segment = f"{orphan}.{i}"
        fd = os.open(segment, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.ftruncate(fd, PAGE_SIZE)
        os.close(fd)
        segments.append(segment)
    if age_s:
        stamp = time.time() - age_s
        os.utime(orphan, (stamp, stamp))
    return orphan, segments


@pytest.mark.parametrize("age_s,reclaimed", [(3600, True), (0, False)])
def test_stalled_creation_segments_reclaimed_by_base_age(iid, age_s, reclaimed):
    """A hard-killed creator's full-size segments are reclaimed through the
    zero-length base once its age proves the creator is gone.

    The creator sizes the base file last, so a size-0 base with full-size
    segments beside it is a creation that never finished. Inside the orphan
    window the creator may still be running and its liveness mark must be
    probed, not assumed away; past the window nothing live can own the
    files, and skipping the base forever would strand whole-gigabyte
    segments no glob matches.
    """
    orphan, segments = _write_stalled_creation(f"{iid}-stalled", age_s)
    assert os.path.exists(orphan) and all(os.path.exists(s) for s in segments)

    region = _make_region(iid)
    try:
        if reclaimed:
            assert not os.path.exists(orphan), (
                "an aged zero-length base must be reclaimed"
            )
            for segment in segments:
                assert not os.path.exists(segment), (
                    f"segment {segment} must be reclaimed with its stalled base"
                )
        else:
            assert os.path.exists(orphan), (
                "a fresh zero-length base may belong to a starting creator"
            )
    finally:
        region.cleanup()
        for segment in segments:
            _cleanup_file(segment)
        _cleanup_file(orphan)


@pytest.mark.parametrize("age_s,reclaimed", [(3600, True), (0, False)])
def test_own_stalled_creation_is_reclaimed_by_own_engine(iid, age_s, reclaimed):
    """A prior incarnation of this engine id that died mid-creation leaves
    its files under the same name the reboot is about to open.

    Skipping the own name in the sweep strands them forever where this is
    the only engine with that id, and the reboot wedges on the joiner's
    size wait against a zero-length base. The sweep must treat its own
    name like any other: the exclusive-lock probe is what protects a live
    region, and the age gate what protects a starting creator."""
    own, segments = _write_stalled_creation(f"{iid}", age_s)
    assert os.path.exists(own)

    region_module._reclaim_orphaned_regions()
    try:
        if reclaimed:
            assert not os.path.exists(own), (
                "an aged stalled creation under the booting engine's own "
                "name must be reclaimed"
            )
            for segment in segments:
                assert not os.path.exists(segment)
        else:
            assert os.path.exists(own), (
                "a fresh stalled creation may belong to a starting creator"
            )
    finally:
        for segment in segments:
            _cleanup_file(segment)
        _cleanup_file(own)


def test_own_live_region_is_not_reclaimed_by_own_sweep(iid):
    """A live region under the booting engine's own name survives the
    sweep: another rank of the same engine holds its shared lock, which
    must block the sweep's exclusive probe exactly as a foreign engine's
    would."""
    live = _make_region(iid, unlink_owner=False)
    try:
        assert os.path.exists(live.mmap_path), (
            "a live same-name region must survive the sweep's lock probe"
        )
        region_module._reclaim_orphaned_regions()
        assert os.path.exists(live.mmap_path)
    finally:
        live.cleanup()
        _cleanup_file(live.mmap_path)


def test_replaced_region_path_survives_stale_sweep_handle(iid, monkeypatch):
    """Between the sweep's open and its lock, another remover can unlink
    the orphan while a new engine creates a fresh region under the same
    name. The sweep's fd then names the dead inode; unlinking the path
    would delete the new region's file, whose lock the fd does not hold.

    The open is patched to hand the sweep a handle to the unlinked inode,
    the precise interleaving the race window produces."""
    base = f"/dev/shm/vllm_offload_{iid}-race.mmap"
    stale_fd = os.open(base, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.ftruncate(stale_fd, PAGE_SIZE)  # Past the zero-length age gate.
        os.unlink(base)
        live_fd = os.open(base, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.ftruncate(live_fd, PAGE_SIZE)
        try:
            real_open = os.open

            def stale_open(path, flags, *args, **kwargs):
                if path == base:
                    return os.dup(stale_fd)
                return real_open(path, flags, *args, **kwargs)

            monkeypatch.setattr(region_module.os, "open", stale_open)
            region_module._reclaim_orphaned_regions()
        finally:
            os.close(live_fd)
        assert os.path.exists(base), (
            "a region created at a name the sweep's fd no longer names "
            "must survive the sweep"
        )
        assert os.path.getsize(base) == PAGE_SIZE
    finally:
        os.close(stale_fd)
        _cleanup_file(base)


def test_live_region_is_not_reclaimed(iid):
    """A region another live engine is using must survive a new engine's start.

    Reclaiming by filename alone would delete it, breaking a second vLLM
    instance that shares this host's /dev/shm.
    """
    live = _make_region(f"{iid}-live", unlink_owner=False)
    live_path = live.mmap_path
    try:
        other = _make_region(f"{iid}-other")
        try:
            assert os.path.exists(live_path)
        finally:
            other.cleanup()
    finally:
        live.cleanup()
        _cleanup_file(live_path)


def test_empty_region_file_is_not_reclaimed(iid):
    """A zero-length file is a region mid-creation, not an orphan.

    The creator holds O_EXCL before it sizes the file, so an empty file may
    belong to an engine that is starting right now.
    """
    path = f"/dev/shm/vllm_offload_{iid}-starting.mmap"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(fd)
    try:
        region = _make_region(iid)
        try:
            assert os.path.exists(path)
        finally:
            region.cleanup()
    finally:
        _cleanup_file(path)


def test_symlink_in_shm_is_not_followed(iid, tmp_path):
    """A planted symlink must not be opened or removed.

    /dev/shm is world-writable, so a local user can create a name matching
    the region glob that points somewhere else. Reclamation must refuse to
    follow it rather than opening an arbitrary file for writing.
    """
    target = tmp_path / "victim"
    target.write_bytes(b"untouched")
    link = f"/dev/shm/vllm_offload_{iid}-evil.mmap"
    os.symlink(target, link)
    try:
        region = _make_region(iid)
        try:
            assert target.exists(), "the symlink target must not be removed"
            assert target.read_bytes() == b"untouched"
            # Without O_NOFOLLOW the open() follows the link, the flock
            # succeeds and the unlink below it removes the planted name --
            # so a surviving symlink is what shows we never opened it.
            assert os.path.islink(link), "the planted symlink must be left alone"
        finally:
            region.cleanup()
    finally:
        _cleanup_file(link)


@pytest.mark.parametrize("custom_path", [False, True])
def test_dangling_symlink_at_the_region_path_raises(
    iid, tmp_path, monkeypatch, custom_path
):
    """O_EXCL sees the name and a plain open does not, so a retry never ends."""
    link = f"/dev/shm/vllm_offload_{iid}.mmap"
    os.symlink(tmp_path / "missing", link)
    real_open, opens = os.open, []

    def bounded_open(path, *args, **kwargs):
        opens.append(path)
        assert opens.count(link) < 10, "the open spins on the symlink"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(region_module.os, "open", bounded_open)
    try:
        with pytest.raises(OSError) as error:
            _make_region(iid, mmap_path=link if custom_path else None)
        expected = errno.ENOENT if custom_path else errno.ELOOP
        assert error.value.errno == expected
        assert os.path.islink(link)
    finally:
        _cleanup_file(link)


def test_custom_path_joins_through_a_symlink(iid, region_dir):
    path, link = f"{region_dir}/region.mmap", f"{region_dir}/link.mmap"
    with _region(iid, mmap_path=path) as region:
        os.symlink(path, link)
        with _region(iid, mmap_path=link) as joiner:
            assert os.path.samestat(os.fstat(joiner.fd), os.fstat(region.fd))


def test_fd_matches_a_path_to_an_unlinked_file():
    """A caller's path under /proc names a file without links; calling that a
    mismatch would open it again forever."""
    with os.fdopen(os.memfd_create("region"), "r+b") as f:
        assert region_module._fd_matches_path(f.fileno(), f"/proc/self/fd/{f.fileno()}")


def test_orphan_sweep_follows_shm_path(iid, tmp_path, monkeypatch):
    """The orphan sweep reads SHM_PATH at call time, not a fixed directory."""
    monkeypatch.setattr(region_module, "SHM_PATH", str(tmp_path))
    orphan = tmp_path / f"vllm_offload_{iid}-dead.mmap"
    orphan.write_bytes(b"\0" * PAGE_SIZE)
    bystander = f"/dev/shm/vllm_offload_{iid}-bystander.mmap"
    with open(bystander, "wb") as f:
        f.write(b"\0" * PAGE_SIZE)
    region = None
    try:
        region = _make_region(iid)
        assert region.mmap_path.startswith(str(tmp_path))
        assert not orphan.exists(), "an orphan under SHM_PATH must be reclaimed"
        assert os.path.exists(bystander), "the sweep must not look outside SHM_PATH"
    finally:
        if region is not None:
            region.cleanup()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(bystander)


def test_orphaned_reglock_is_reclaimed_with_region(iid):
    """An orphaned .reglock sibling is reclaimed alongside its region.

    Registration opens the reglock file lazily and the orphan dies with its
    flock released, so the sibling reglock is harmless on its own. Hygiene
    reclaims it together with the region so the next start's glob scan is
    not cluttered by stale siblings.
    """
    orphan_id = f"{iid}-orphan"
    orphan = _write_orphan(orphan_id)
    orphan_reglock = orphan + ".reglock"
    with open(orphan_reglock, "wb") as f:
        f.write(b"\0")

    assert os.path.exists(orphan)
    assert os.path.exists(orphan_reglock)

    region = _make_region(iid)
    try:
        assert not os.path.exists(orphan)
        assert not os.path.exists(orphan_reglock)
    finally:
        region.cleanup()
        _cleanup_file(orphan_reglock)


def test_orphaned_reglock_without_region_is_reclaimed(iid):
    """A reglock with no region file beside it is reclaimed by the next start.

    The region name is gone, so the region sweep never matches the lock
    file and nothing else removes it: one inode leaked per engine boot.
    """
    orphan = _write_orphan_reglock(f"{iid}-orphan", age_s=3600)
    try:
        region = _make_region(iid)
        try:
            assert not os.path.exists(orphan), (
                "an orphaned reglock must be reclaimed by the next start"
            )
        finally:
            region.cleanup()
    finally:
        _cleanup_file(orphan)


def test_reglock_held_by_a_live_registration_is_not_reclaimed(iid):
    """A reglock a rank still holds is in use, not residue.

    The lock is held for the whole registration critical section, so a
    sweeper that took it would delete the file the other ranks are
    serializing on.
    """
    orphan = _write_orphan_reglock(f"{iid}-held", age_s=3600)
    fd = os.open(orphan, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        region = _make_region(iid)
        try:
            assert os.path.exists(orphan), (
                "a reglock held by a live registration must survive the sweep"
            )
        finally:
            region.cleanup()
    finally:
        os.close(fd)
        _cleanup_file(orphan)


def test_reglock_inside_the_orphan_window_is_not_reclaimed(iid):
    """A reglock younger than the orphan window may belong to a booting engine.

    Its region name is already gone while its ranks are still registering,
    so only its age says whether it is residue.
    """
    orphan = _write_orphan_reglock(f"{iid}-fresh")
    try:
        region = _make_region(iid)
        try:
            assert os.path.exists(orphan), (
                "a reglock inside the orphan window must survive the sweep"
            )
        finally:
            region.cleanup()
    finally:
        _cleanup_file(orphan)


def test_sweep_leaves_a_reglock_a_rank_recreated(iid, monkeypatch):
    """A remover must not unlink a path it does not own.

    Two removers can open the same reglock: the first one locks it and
    unlinks it, and a rank that is registering then creates the path
    again and locks the new inode. The second remover's fd still names
    the old inode and its lock is free again, so it takes the lock and
    would unlink the path -- which now names the file the rank is
    registering on, leaving that rank's lock on an inode nothing else
    can see. The removal must leave the path alone.
    """
    orphan = _write_orphan_reglock(f"{iid}-orphan", age_s=3600)
    orphan_ino = os.stat(orphan).st_ino

    real_flock = fcntl.flock
    state = {"raced": False}
    registrar_fd = []

    def racing_flock(fd, operation):
        # The sweep's remover has opened the reglock and is about to take
        # its lock. Before it does, another remover completes its own
        # removal of the same path, and a rank registers on a new file
        # created under the same name.
        if (
            not state["raced"]
            and operation == fcntl.LOCK_EX | fcntl.LOCK_NB
            and os.fstat(fd).st_ino == orphan_ino
        ):
            state["raced"] = True
            other = os.open(orphan, os.O_RDWR | os.O_NOFOLLOW)
            try:
                real_flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.unlink(orphan)
            finally:
                os.close(other)
            fd_y = os.open(orphan, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            real_flock(fd_y, fcntl.LOCK_EX)
            registrar_fd.append(fd_y)
        return real_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", racing_flock)
    try:
        region = _make_region(iid)
        try:
            assert state["raced"], "the sweep never took the orphan's lock"
            assert os.path.exists(orphan), (
                "the remover unlinked a path that a rank had recreated"
            )
            st = os.stat(orphan)
            assert st.st_ino == os.fstat(registrar_fd[0]).st_ino, (
                "the path must still name the file the rank registered on"
            )
            assert st.st_nlink == 1
            # The rank's lock on the surviving file still excludes
            # everyone else: no other rank can enter the critical section.
            probe = os.open(orphan, os.O_RDWR)
            try:
                with pytest.raises(OSError):
                    real_flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(probe)
        finally:
            region.cleanup()
    finally:
        for fd in registrar_fd:
            os.close(fd)
        _cleanup_file(orphan)


def _hold_scheduler_region_child(engine_id: str, ready) -> None:
    """Map the segmented region a tiering worker leaves for its scheduler to
    join, then hold it until killed."""
    import signal

    from vllm.v1.kv_offload.cpu import shared_offload_region as region_module

    # Small segments keep the region multi-file without gigabytes of tmpfs.
    region_module._MIN_SEGMENT_BYTES = PAGE_SIZE
    region = region_module.SharedOffloadRegion(
        engine_id=engine_id,
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=region_module.REGION_SEGMENTS,
        unlink_owner=False,
        populate=False,
    )
    assert region.fd is not None
    ready.set()
    # Touch no shared primitive after this point: the parent kills this
    # process, and a kill inside a shared wait would wedge the parent.
    while True:
        signal.pause()


def test_tiering_scheduler_region_orphan_is_reclaimed(iid):
    """The region a tiering scheduler joins keeps its name from the workers'
    mapping until that join. While the worker lives the sweep leaves the region
    and its segments alone. Once the process is killed without cleanup,
    the next start reclaims the base file with every numbered segment."""
    engine_id = f"{iid}-scheduler"
    base = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    segments = [f"{base}.{i}" for i in (1, 2, 3)]
    ctx = get_mp_context()
    ready = ctx.Event()
    child = ctx.Process(target=_hold_scheduler_region_child, args=(engine_id, ready))
    child.start()
    try:
        assert ready.wait(timeout=60), "the scheduler region was never created"
        assert all(os.path.exists(p) for p in [base, *segments])

        region_module._reclaim_orphaned_regions()
        assert all(os.path.exists(p) for p in [base, *segments]), (
            "the sweep reclaimed a region its live owner still holds"
        )

        child.kill()
        child.join(timeout=30)
        assert child.exitcode is not None

        region = _make_region(iid)
        try:
            for path in [base, *segments]:
                assert not os.path.exists(path), f"{path} survived its owner"
        finally:
            region.cleanup()
    finally:
        if child.is_alive():
            child.kill()
            child.join(timeout=10)
        for path in [base, *segments]:
            _cleanup_file(path)


def _fcntl_with_flock(flock):
    return SimpleNamespace(
        LOCK_SH=fcntl.LOCK_SH,
        LOCK_EX=fcntl.LOCK_EX,
        LOCK_NB=fcntl.LOCK_NB,
        LOCK_UN=fcntl.LOCK_UN,
        flock=flock,
    )


def test_joiner_racing_a_sweep_lands_on_the_live_region_inode(iid, monkeypatch):
    """A rank that joins a dead same-name region while a sweep holds its
    exclusive probe must not map the inode the sweep is about to unlink.

    The sweep pauses between its exclusive lock and its re-check until the
    joiner either waits for its liveness lock or finishes joining. A joiner
    that keeps the old inode maps a file no later rank can open, and the
    region splits silently."""
    engine_id = f"{iid}-split"
    path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    # Full size for the two-worker region below, so a joiner does not wait.
    os.ftruncate(fd, 4 * 2 * PAGE_SIZE)
    os.close(fd)

    sweep_locked, joiner_locking = threading.Event(), threading.Event()
    real_matches = region_module._fd_matches_path

    def pause_sweep(fd, p):
        if p == path and not sweep_locked.is_set():
            sweep_locked.set()
            assert joiner_locking.wait(timeout=30)
        return real_matches(fd, p)

    def flock(fd, op):
        if op == fcntl.LOCK_SH and threading.current_thread().name == "joiner":
            joiner_locking.set()
        fcntl.flock(fd, op)

    # The sweep is another engine's; the joiner's own ran before the orphan died.
    sweep = region_module._reclaim_orphaned_regions
    monkeypatch.setattr(region_module, "_reclaim_orphaned_regions", lambda: None)
    monkeypatch.setattr(region_module, "_fd_matches_path", pause_sweep)
    monkeypatch.setattr(region_module, "fcntl", _fcntl_with_flock(flock))

    regions: list[SharedOffloadRegion] = []
    errors: list[BaseException] = []

    def join() -> None:
        try:
            regions.append(
                _make_region(
                    engine_id,
                    num_workers=2,
                    rank=0,
                    unlink_owner=False,
                    populate=False,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            joiner_locking.set()

    sweeper = threading.Thread(target=sweep)
    joiner = threading.Thread(target=join, name="joiner")
    try:
        sweeper.start()
        assert sweep_locked.wait(timeout=30), "the sweep never probed the orphan"
        joiner.start()
        joiner.join(timeout=30)
        sweeper.join(timeout=30)
        assert not errors, errors
        later = _make_region(engine_id, num_workers=2, rank=1, populate=False)
        regions.append(later)
        joined_st, later_st = os.fstat(regions[0].fd), os.fstat(later.fd)
        assert joined_st.st_nlink == 1, "the joiner maps an unlinked inode"
        assert joined_st.st_ino == later_st.st_ino, (
            "two ranks of one engine map different region inodes"
        )
    finally:
        joiner_locking.set()
        sweeper.join(timeout=30)
        joiner.join(timeout=30)
        for region in regions:
            region.cleanup()
        _cleanup_file(path)
        _cleanup_file(path + ".reglock")


def test_sweep_leaves_a_fresh_creation_that_replaced_a_sized_orphan(iid, monkeypatch):
    """A sweep that sized an orphan before opening it must judge the file it
    opened. If the orphan is removed and a creator makes a fresh zero-length
    file at the name before the creator's liveness lock, the sweep's
    exclusive probe succeeds on the new file, which it must leave alone."""
    path = f"/dev/shm/vllm_offload_{iid}-replaced.mmap"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.ftruncate(fd, PAGE_SIZE)
    os.close(fd)

    creator_fd: list[int] = []
    real_open = os.open

    def replace_then_open(p, flags, *args, **kwargs):
        if p == path and not creator_fd:
            os.unlink(path)
            creator_fd.append(
                real_open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            )
        return real_open(p, flags, *args, **kwargs)

    monkeypatch.setattr(region_module.os, "open", replace_then_open)
    try:
        region_module._reclaim_orphaned_regions()
        monkeypatch.undo()
        assert creator_fd, "the sweep never opened the orphan"
        assert os.path.exists(path), "the sweep unlinked a creator's fresh file"
        assert os.stat(path).st_ino == os.fstat(creator_fd[0]).st_ino
    finally:
        for fd in creator_fd:
            os.close(fd)
        _cleanup_file(path)


def test_creator_whose_file_was_reclaimed_before_its_lock_recreates_it(
    iid, monkeypatch
):
    """A creator whose fresh file is unlinked before its liveness lock, as
    a sweep that probed it in that window would, must not build the region
    on the unlinked inode: every later rank would open a different file."""
    engine_id = f"{iid}-recreate"
    path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    reclaimed: list[int] = []

    def flock(fd, op):
        if op & fcntl.LOCK_SH and not reclaimed:
            reclaimed.append(os.fstat(fd).st_ino)
            os.unlink(path)
        fcntl.flock(fd, op)

    monkeypatch.setattr(region_module, "fcntl", _fcntl_with_flock(flock))
    regions: list[SharedOffloadRegion] = []
    try:
        regions.append(
            _make_region(engine_id, num_workers=2, rank=0, unlink_owner=False)
        )
        monkeypatch.undo()
        assert reclaimed, "the creator never took its liveness lock"
        regions.append(_make_region(engine_id, num_workers=2, rank=1))
        creator_st, joiner_st = (os.fstat(r.fd) for r in regions)
        assert creator_st.st_nlink == 1, "the creator maps an unlinked inode"
        assert creator_st.st_ino == joiner_st.st_ino
    finally:
        for region in regions:
            region.cleanup()
        _cleanup_file(path)
        _cleanup_file(path + ".reglock")


def _exclusive_probe_succeeds(path: str) -> bool:
    with open(path, "r+b") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
    return True


@pytest.mark.parametrize("join_only", [False, True])
def test_joined_region_outlives_its_creator_in_the_sweep(iid, monkeypatch, join_only):
    """A joiner alone keeps the region live, segments included."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    creator = _make_region(iid, num_segments=2, unlink_owner=False)
    paths = [path for path, _, _ in creator._segments]
    assert len(paths) == 2
    joiner = _make_region(
        iid, num_segments=2, unlink_owner=False, join_only=join_only, populate=False
    )
    try:
        creator._cleanup_local_resources()  # The creator exits without an unlink.
        region_module._reclaim_orphaned_regions()
        assert all(os.path.exists(path) for path in paths)
        joiner.cleanup()
        region_module._reclaim_orphaned_regions()
        assert not any(os.path.exists(path) for path in paths)
    finally:
        joiner.cleanup()
        for path in paths:
            _cleanup_file(path)


@pytest.mark.parametrize("phase", ["constructor", "abort_startup_cleanup"])
def test_abort_unlinks_under_the_liveness_lock(iid, monkeypatch, phase):
    """An abort that dropped its lock first would let a sweep free the name for
    a new engine between the abort's identity check and its unlink."""
    creator = _make_region(iid, unlink_owner=False)
    path = creator.mmap_path
    probes: list[bool] = []
    real_unlink = SharedOffloadRegion._unlink

    def probe_then_unlink(region):
        probes.append(_exclusive_probe_succeeds(path))
        real_unlink(region)

    monkeypatch.setattr(SharedOffloadRegion, "_unlink", probe_then_unlink)
    try:
        if phase == "constructor":
            monkeypatch.setattr(
                region_module.mmap, "mmap", MagicMock(side_effect=OSError("mmap"))
            )
            with pytest.raises(OSError, match="mmap"):
                # The creator exits while the failed joiner releases its peers.
                _make_region(
                    iid, unlink_owner=False, barrier=creator._cleanup_local_resources
                )
        else:
            joiner = _make_region(iid, unlink_owner=False)
            creator._cleanup_local_resources()
            joiner.abort_startup_cleanup()
        assert probes == [False]
        assert not os.path.exists(path)
    finally:
        creator._cleanup_local_resources()
        _cleanup_file(path)


def test_sweep_unlinks_the_first_file_last(iid, monkeypatch):
    """While the first file exists no new engine can create segments under the
    name, so the sweep takes only the orphan's. A sweep that died partway
    leaves a gap in the numbering, which must not strand the rest."""
    orphan = _write_orphan(f"{iid}-orphan")
    segments = [f"{orphan}.{i}" for i in (2, 10)]
    for segment in segments:
        with open(segment, "xb") as f:
            f.truncate(PAGE_SIZE)
    unlinked: list[str] = []
    real_unlink = os.unlink

    def record_unlink(path, *args, **kwargs):
        unlinked.append(path)
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(region_module.os, "unlink", record_unlink)
    try:
        region_module._reclaim_orphaned_regions()
        ours = [path for path in unlinked if path.startswith(orphan)]
        assert sorted(ours[:-1]) == sorted(segments)
        assert ours[-1] == orphan
    finally:
        monkeypatch.undo()
        for path in [orphan, *segments]:
            _cleanup_file(path)


def _sweep_and_pause_child(shm_path, orphan, after_unlink, paused, release) -> None:
    """Sweep, and stop beside the unlink of the orphan until released."""
    region_module.SHM_PATH = shm_path
    real_unlink = os.unlink

    def unlink_and_pause(path, *args, **kwargs):
        if path == orphan and not after_unlink:
            paused.set()
            release.wait(60)
        real_unlink(path, *args, **kwargs)
        if path == orphan and after_unlink:
            paused.set()
            release.wait(60)

    region_module.os.unlink = unlink_and_pause
    region_module._reclaim_orphaned_regions()


def _sweep_beside_a_peer_child(shm_path, orphan, settled, release, result) -> None:
    """Sweep, and signal once waiting for the sweep lock or done."""
    region_module.SHM_PATH = shm_path
    attempts = 0

    def flock(fd, op):
        nonlocal attempts
        if op != fcntl.LOCK_UN and stat.S_ISDIR(os.fstat(fd).st_mode):
            attempts += 1
            if attempts == 2:
                settled.set()
        fcntl.flock(fd, op)

    region_module.fcntl = _fcntl_with_flock(flock)
    region_module._reclaim_orphaned_regions()
    result.put((release.is_set(), os.path.exists(orphan)))
    settled.set()


@pytest.mark.parametrize("after_unlink", [False, True])
def test_sweep_waits_for_a_peer_that_is_reclaiming(iid, tmp_path, after_unlink):
    """A rank must not reach its free-space check while a peer still frees an
    orphan. The pages of the first file go at the peer's close, so a missing
    name does not mean that the peer is done."""
    orphan = tmp_path / f"vllm_offload_{iid}.mmap"
    orphan.write_bytes(bytes(PAGE_SIZE))
    ctx = get_mp_context()
    paused, settled, release = ctx.Event(), ctx.Event(), ctx.Event()
    result = ctx.Queue()
    winner = ctx.Process(
        target=_sweep_and_pause_child,
        args=(str(tmp_path), str(orphan), after_unlink, paused, release),
    )
    loser = ctx.Process(
        target=_sweep_beside_a_peer_child,
        args=(str(tmp_path), str(orphan), settled, release, result),
    )
    try:
        winner.start()
        assert paused.wait(60), "the winner never unlinked the orphan"
        loser.start()
        assert settled.wait(60), "the loser neither blocked nor returned"
        release.set()
        assert result.get(timeout=60) == (True, False)
    finally:
        release.set()
        for process in (winner, loser):
            if process.pid is not None:
                process.join(timeout=30)
                process.kill()


def test_sweep_goes_ahead_when_its_lock_stays_held(
    iid, tmp_path, monkeypatch, caplog_vllm
):
    """Any local user can lock the directory, which must not hang a start."""
    monkeypatch.setattr(region_module, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(region_module, "_SWEEP_LOCK_TIMEOUT_S", 0.1)
    orphan = tmp_path / f"vllm_offload_{iid}.mmap"
    orphan.write_bytes(bytes(PAGE_SIZE))
    sweep = threading.Thread(
        target=region_module._reclaim_orphaned_regions, daemon=True
    )
    holder = os.open(tmp_path, os.O_RDONLY)
    try:
        fcntl.flock(holder, fcntl.LOCK_SH)
        sweep.start()
        sweep.join(timeout=30)
        assert not sweep.is_alive(), "the wait for the sweep lock has no limit"
    finally:
        os.close(holder)
    assert not orphan.exists()
    assert caplog_vllm.text.count(f"for the lock on {tmp_path}") == 1
    assert caplog_vllm.text.count("goes ahead without it") == 1


def test_sweep_drops_its_probe_lock_when_a_forked_child_holds_the_fd(iid, monkeypatch):
    """A creator would otherwise wait for its own file until the child exits."""
    path = _write_orphan(f"{iid}-starting", size=0)
    real_open, inherited = os.open, []

    def open_and_inherit(p, *args, **kwargs):
        fd = real_open(p, *args, **kwargs)
        if p == path:
            inherited.append(os.dup(fd))
        return fd

    monkeypatch.setattr(region_module.os, "open", open_and_inherit)
    try:
        region_module._reclaim_orphaned_regions()
        assert len(inherited) == 1
        assert _exclusive_probe_succeeds(path)
    finally:
        for fd in inherited:
            os.close(fd)
        _cleanup_file(path)


def test_sweep_does_not_wait_for_a_live_region(iid):
    live = _make_region(iid, unlink_owner=False)
    sweep = threading.Thread(
        target=region_module._reclaim_orphaned_regions, daemon=True
    )
    try:
        sweep.start()
        sweep.join(timeout=30)
        assert not sweep.is_alive(), "the sweep waits for a live region"
        assert os.path.exists(live.mmap_path)
    finally:
        live.cleanup()
        _cleanup_file(live.mmap_path)


def test_constructor_sweeps_before_its_space_check(iid, monkeypatch):
    orphan = _write_orphan(f"{iid}-orphan")
    check = MagicMock(side_effect=lambda *a, **kw: seen.append(os.path.exists(orphan)))
    seen: list[bool] = []
    monkeypatch.setattr(region_module, "check_shm_free_space", check)
    try:
        with _region(iid):
            assert seen == [False]
    finally:
        _cleanup_file(orphan)
