# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FileSystemTierManager: pure-Python filesystem tier for KV cache offloading.

Store path:
    Data is written to a temp file (<dest_path.tmp>) via os.write,
    then os.replace'd to the final path (without .tmp).

Load path:
    Data is read from the block file directly via os.readv into the
    provided memoryview slice.

File naming:  <base_path>_r<rank>/<hhh>/<hh>_g<group_idx>/<hash_hex>.bin
              (hash-based subdirectories to limit directory fan-out)
"""

import json
import os
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.fs import integrity
from vllm.v1.kv_offload.tiering.fs.io import (
    batch_load_block,
    batch_store_block,
    probe_o_direct,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)


class FileSystemTierManager(SecondaryTierManager):
    """Pure-Python disk-backed secondary tier.

    Read-priority threads service load jobs preferentially; write-priority
    threads service store jobs preferentially.  Both groups can drain either
    queue, so neither starves.

    submit_store / submit_load are non-blocking: they enqueue tasks and return.
    get_finished_jobs() polls job completion and returns completed JobResults.

    Cross-process sharing:
        KV cache sharing between multiple vLLM instances using the same
        `root_dir` (e.g., via a shared PVC) works by default: `NONE_HASH`
        (the chain-hash seed for block content hashes) is derived from a fixed
        default seed, so identical token content produces identical block
        filenames across instances. Setting the `PYTHONHASHSEED` environment
        variable to the same value on all instances overrides the default seed,
        and is required to share a cache when using a non-cryptographic
        prefix-caching hash algorithm, which seeds `NONE_HASH` randomly.
    """

    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str,
        root_dir: str,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
    ):
        """Args:
        offloading_spec: Contains normalized offloading configuration and
            blocks_per_chunk.
        primary_kv_view: Memoryview of the primary tier's CPU KV cache.
        tier_type: Tier type identifier, set by SecondaryTierFactory.
        root_dir: Root directory for block files.
        n_read_threads: Number of read-priority I/O threads.
        n_write_threads: Number of write-priority I/O threads.
        enable_kv_events: Emit BlockStored KV events for blocks
            successfully stored to this tier. Effective only when KV
            cache events are enabled globally (kv_events_config).
        locality: Whether this tier's storage is LOCAL or REMOTE relative
            to the publishing vLLM instance.
        backpressure_detector: Optional backpressure detector.
        access_mode: `read` serves loads but never writes blocks, `write`
            writes blocks but never serves loads, and `readwrite` (default)
            does both.

        """
        super().__init__(
            offloading_spec,
            primary_kv_view,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        self.locality = Locality(locality) if locality is not None else None

        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if offloading_spec.kv_events_config.enable_kv_cache_events:
                self.events = []
            else:
                logger.warning(
                    "enable_kv_events is set on secondary tier '%s' but KV "
                    "cache events are disabled globally; the tier will not "
                    "emit events.",
                    tier_type,
                )
        # Track in-flight store jobs for lookup invalidation and KV events.
        self._store_jobs: dict[JobId, TransferJob] = {}
        # Keys of in-flight load (promotion) jobs, so a failed load can mark
        # its own cached lookup verdicts False (see get_finished_jobs).
        self._load_job_keys: dict[JobId, list[OffloadKey]] = {}
        # Per load job: how many blocks loaded before a failure (partial keep).
        # Written by the pool worker inside the load task before it raises (so
        # before task_done publishes the job); read on the scheduler thread in
        # get_finished_jobs only for job ids the finished queue returned. Under
        # the GIL that read cannot observe the finished job without the prior
        # write, so no extra lock is needed (get_finished is itself lock-free).
        self._load_progress: dict[JobId, int] = {}
        # Block count per in-flight job, used to report transfer_bytes. Loads
        # count their keys; stores count the blocks actually written (set by
        # the pool worker, same ordering as _load_progress).
        self._job_block_counts: dict[JobId, int] = {}
        # Keys each in-flight store job actually persisted (the cascade
        # cross-check may refuse some of the offered keys), written by the
        # pool worker in the store task; consumed in get_finished_jobs for
        # mark_present and the stored event. Same worker-to-scheduler handoff
        # as _load_progress.
        self._store_persisted_keys: dict[JobId, list[OffloadKey]] = {}
        # Per load job: the keys whose payload files the job rejected and
        # removed (definite corruption classes only). Same worker-to-scheduler
        # handoff as _load_progress; consumed to emit removed events.
        self._load_removed: dict[JobId, list[OffloadKey]] = {}
        # Integrity binding: payload path -> (st_dev, st_ino) at store time.
        # A mismatch at load means the tier's storage was replaced under a
        # live engine; the whole map is ground truth for nothing at that point.
        # Known ceiling: the map grows with every stored path for the
        # process lifetime and is never compacted. It bites only at
        # multi-terabyte tier sizes (millions of paths); revisit with a
        # rebuild-from-listdir compaction if a deployment approaches that
        # scale, not before.
        self._storage_ids: dict[str, tuple[int, int]] = {}

        # Extract block size from primary view
        assert primary_kv_view.strides is not None, (
            "primary_kv_view.strides cannot be None"
        )
        self._block_size: int = primary_kv_view.strides[0]

        # Opt in; FileMapper enables it only for a parallelism-invariant block.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk,
            parallel_agnostic=True,
        )

        config_path = self.file_mapper.get_config_file_path()

        # Write config file. A read-only tier must not write anything, and may
        # be backed by a read-only mount (where even mkdir fails), so only a
        # writable tier touches the directory or creates the file.
        if self.access_mode.can_write:
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            if not os.path.exists(config_path):
                with open(config_path, "w") as f:
                    json.dump(
                        self.file_mapper.get_run_config(), f, indent=2, sort_keys=True
                    )

        # Prefer O_DIRECT to bypass the page cache, but fall back to buffered
        # I/O on filesystems that reject it (e.g. overlayfs, some NFS mounts)
        # rather than failing every block.
        # This can result in a write as part of the probe even if we are in
        # read only mode.
        self._use_o_direct = probe_o_direct(os.path.dirname(config_path))
        if not self._use_o_direct:
            logger.warning(
                "O_DIRECT is not supported at '%s'; falling back to buffered "
                "I/O for the '%s' KV offload tier.",
                root_dir,
                tier_type,
            )
        # Integrity records ride user.* xattrs on the payload files; refuse to
        # serve as a silent 100% miss on filesystems without them. A tier that
        # cannot write must not write, and may sit on a read-only mount where
        # the probe write raises EROFS and would be reported as missing xattr
        # support.
        if self.access_mode.can_write:
            integrity.probe_xattr(root_dir)

        # Cascade cross-check: optional callable (key, payload) -> bool |
        # None from the primary tier's recorded checksums. False refuses
        # the fs write. Set by the tiering manager when the primary tier
        # exposes verify_stored_slot; None (no slot, no records) stays
        # inert so the load-side integrity checks remain the only guard.
        self._store_cross_check: (
            Callable[[OffloadKey, bytes | memoryview], bool | None] | None
        ) = None

        self._pool = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix="vllm_kv_py_fs",
        )

        self._lookup_manager = FsAsyncLookupManager(self.file_mapper, self.tier_type)

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        self._store_jobs[job_id] = job_metadata
        paths = [self.file_mapper.get_file_name(key) for key in keys]
        offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]

        def store_task() -> None:
            # Mint integrity records only for files this job creates. The
            # payload write skips files that already exist (both the C and
            # Python paths), and a record re-minted over a pre-existing file
            # binds bytes that may never have reached it: under FP8 KV a
            # recompute of the same prefix quantizes differently, so a
            # re-minted record described foreign bytes and every later load
            # failed the checksum deterministically.
            # A pre-existing file with a missing or foreign record is the
            # load path's to reject and remove; the next store rewrites
            # clean. Residual race: two same-key stores interleaving between
            # the existence snapshot and the rename can still cross-mint
            # (microsecond window); the escalation if it shows up is a
            # wrote-mask from the C store plus per-path serialization.
            fresh = [not os.path.exists(p) for p in paths]
            sel_paths, sel_keys, sel_offsets, sel_fresh = paths, keys, offsets, fresh
            if self._store_cross_check is not None:
                # Store-side self-verification: the bytes being persisted
                # must still match the primary tier's recorded checksum
                # for the key. Load-side integrity binds the key to the
                # bytes AS STORED, so a mislabel at write time would
                # verify clean forever; this check refuses it at the mint.
                view_c = self._primary_kv_view.cast("B")
                keep = []
                for i, is_fresh in enumerate(fresh):
                    if not is_fresh:
                        keep.append(True)
                    elif (
                        self._store_cross_check(
                            keys[i],
                            view_c[offsets[i] : offsets[i] + self._block_size],
                        )
                        is False
                    ):
                        logger.warning(
                            "cascade cross-check rejected %s: bytes diverged "
                            "from the primary tier's recorded checksum",
                            paths[i],
                        )
                        keep.append(False)
                    else:
                        keep.append(True)
                sel = [i for i, kp in enumerate(keep) if kp]
                sel_paths = [paths[i] for i in sel]
                sel_keys = [keys[i] for i in sel]
                sel_offsets = [offsets[i] for i in sel]
                sel_fresh = [fresh[i] for i in sel]
            written = batch_store_block(
                sel_paths,
                self._primary_kv_view,
                sel_offsets,
                self._block_size,
                self._use_o_direct,
            )
            view_b = self._primary_kv_view.cast("B")
            for path, key, offset, is_fresh in zip(
                sel_paths, sel_keys, sel_offsets, sel_fresh
            ):
                if is_fresh:
                    integrity.write_record(
                        path, key, view_b[offset : offset + self._block_size]
                    )
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                self._storage_ids[path] = (st.st_dev, st.st_ino)
            # Transfer bytes count the blocks written; the persisted keys are
            # tracked separately for the lookup state and the event feed.
            self._job_block_counts[job_id] = written
            self._store_persisted_keys[job_id] = sel_keys

        self._pool.enqueue_store(job_id, 1, [store_task])

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        # Track this load's keys so a failed promotion can mark only its failed
        # keys as a miss (see get_finished_jobs). Only a tier that can write
        # makes the record and mismatch removals in the load task.
        keys = list(job_metadata.keys)
        self._load_job_keys[job_id] = keys
        self._job_block_counts[job_id] = len(keys)
        paths = [self.file_mapper.get_file_name(key) for key in keys]
        offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]

        def load_task() -> None:
            # Keys whose payload files this job rejects and removes; handed
            # to get_finished_jobs for the removed event.
            removed: list[OffloadKey] = []
            try:
                # Integrity pre-checks, before any block is read. A missing
                # or foreign record, or a payload whose storage identity
                # changed under a live tier, rejects the whole job
                # (num_succeeded=0): the request recomputes cold, and no part
                # of the batch is trusted.
                for path, key in zip(paths, keys):
                    record = integrity.read_record(path)
                    if record is None or record[0] != bytes(key):
                        if self.access_mode.can_write:
                            integrity.remove_block(path, "record")
                            removed.append(key)
                        raise OSError(f"integrity record missing or foreign for {path}")
                    try:
                        st = os.stat(path)
                    except OSError as exc:
                        raise OSError(f"payload vanished under load: {path}") from exc
                    known = self._storage_ids.get(path)
                    if known is not None and known != (st.st_dev, st.st_ino):
                        # The storage this tier's in-memory state was built on
                        # was replaced underneath it; everything the tier
                        # believes is now suspect.
                        self._storage_ids.clear()
                        integrity.remove_block(path, "storage-id")
                        removed.append(key)
                        raise OSError(f"storage identity changed for {path}")
                load_failure: OSError | None = None
                try:
                    batch_load_block(
                        paths,
                        self._primary_kv_view,
                        offsets,
                        self._block_size,
                        self._use_o_direct,
                    )
                except OSError as exc:
                    load_failure = exc
                # Post-check every block that was read, including the prefix
                # of a batch that failed partway: its bytes must match the
                # record before it is kept.
                loaded = (
                    len(paths)
                    if load_failure is None
                    else getattr(load_failure, "num_succeeded", 0)
                )
                view_b = self._primary_kv_view.cast("B")
                for i, (path, key, offset) in enumerate(
                    zip(paths[:loaded], keys[:loaded], offsets[:loaded])
                ):
                    record = integrity.read_record(path)
                    if record is None or not (
                        record[0] == bytes(key)
                        and record[1]
                        == integrity.block_checksum(
                            key, view_b[offset : offset + self._block_size]
                        )
                    ):
                        if self.access_mode.can_write:
                            integrity.remove_block(path, "mismatch")
                            removed.append(key)
                        failure = OSError(f"integrity checksum mismatch for {path}")
                        # Blocks before the failing one passed verification
                        # and are kept, per the partial-keep contract.
                        failure.num_succeeded = i  # type: ignore[attr-defined]
                        raise failure
                if load_failure is not None:
                    raise load_failure
            except OSError as exc:
                # Runs on the pool worker thread. Record how many blocks loaded
                # before the failure so get_finished_jobs can keep them; this
                # write precedes task_done, so the scheduler reads it safely
                # under the GIL once the finished queue hands back this job.
                num_succeeded = getattr(exc, "num_succeeded", 0)
                self._load_progress[job_id] = num_succeeded
                if removed:
                    self._load_removed[job_id] = removed
                # Surfaces errno (e.g. EMFILE "Too many open files") for both
                # the C and Python load paths.
                logger.debug(
                    "Load of %d blocks for job %s failed at block %d: %s",
                    len(paths),
                    job_id,
                    num_succeeded,
                    exc,
                )
                raise

        self._pool.enqueue_load(job_id, 1, [load_task])

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        """Collect finished jobs; a failed promotion marks only its failed keys
        as a miss here (scheduler thread)."""
        results = []
        for job_id, success, transfer_time in self._pool.get_finished():
            block_count = self._job_block_counts.pop(job_id, None)
            transfer_bytes = (
                block_count * self._block_size if block_count is not None else None
            )
            job = self._store_jobs.pop(job_id, None)
            persisted_keys = self._store_persisted_keys.pop(job_id, None)
            if job is not None and success:
                # Successful store makes previously absent keys known-present
                # and reports only what the cross-check persisted: a rejected
                # key never reached the tier and must be neither marked
                # present nor announced as stored.
                stored_keys = persisted_keys if persisted_keys is not None else job.keys
                self._lookup_manager.mark_present(stored_keys)
                if self.events is not None and stored_keys:
                    self.events.append(
                        OffloadingEvent(
                            keys=list(stored_keys),
                            medium=self.medium,
                            removed=False,
                            locality=self.locality,
                            req_context=job.req_context,
                        )
                    )
            load_keys = self._load_job_keys.pop(job_id, None)
            num_succeeded = self._load_progress.pop(job_id, 0)
            removed_keys = self._load_removed.pop(job_id, None)
            if load_keys is not None and not success:
                # A batched load stops at the first bad block and reports how
                # many loaded before it. Those earlier blocks are kept in the
                # primary tier (reported via successful_keys); only this block
                # and the ones after it are marked a miss and recomputed.
                successful = load_keys[:num_succeeded]
                failed = load_keys[num_succeeded:]
                self._lookup_manager.mark_miss(failed)
                if removed_keys and self.events is not None:
                    # The pruner's feed learns the key died in this tier.
                    # Corruption removals are never expected evictions.
                    self.events.append(
                        OffloadingEvent(
                            keys=removed_keys,
                            medium=self.medium,
                            removed=True,
                            locality=self.locality,
                        )
                    )
                results.append(
                    JobResult(
                        job_id=job_id,
                        success=False,
                        successful_keys=tuple(successful) if successful else None,
                        transfer_time=transfer_time,
                        transfer_bytes=transfer_bytes,
                    )
                )
                continue
            results.append(
                JobResult(
                    job_id=job_id,
                    success=success,
                    transfer_time=transfer_time,
                    transfer_bytes=transfer_bytes,
                )
            )
        return results

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @override
    def drain_jobs(self) -> None:
        """Block until all in-flight transfers in the threadpool finish."""
        self._pool.wait_idle()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup_manager.flush()

    @override
    def shutdown(self) -> None:
        """Release resources held by this tier.

        Shuts down the lookup manager and the thread pool,
        clearing pending tasks and waiting for active threads to complete.
        """
        self._lookup_manager.shutdown()
        self._pool.shutdown(wait=True)
