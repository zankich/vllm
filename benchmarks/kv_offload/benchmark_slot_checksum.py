# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the serial block checksum with the parallel slot checksum.

Times one CPU-tier chunk and a batch of chunks the size of a long-prompt
restore, each from distinct buffers so the batch reads from DRAM.
"""

import argparse
import os
import time

import numpy as np

from vllm.v1.kv_offload.integrity import block_checksum, slot_checksum


def best_of(fn, payloads: list[memoryview], reps: int) -> float:
    best = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        for i, payload in enumerate(payloads):
            fn(i.to_bytes(8, "big"), payload)
        best = min(best, time.perf_counter() - start)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-bytes", type=int, default=13_520_000)
    parser.add_argument("--num-chunks", type=int, default=52)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    payloads = [
        memoryview(rng.integers(0, 256, args.chunk_bytes, dtype=np.uint8))
        for _ in range(args.num_chunks)
    ]
    print(f"cpus in affinity: {len(os.sched_getaffinity(0))}")
    for name, fn in (
        ("block_checksum", block_checksum),
        ("slot_checksum", slot_checksum),
    ):
        one = best_of(fn, payloads[:1], args.reps * 4)
        batch = best_of(fn, payloads, args.reps)
        total = args.chunk_bytes * args.num_chunks
        print(
            f"{name:15s} 1 chunk {one * 1e3:7.2f} ms  "
            f"{args.num_chunks} chunks {batch * 1e3:7.1f} ms  "
            f"({total / batch / 1e9:.2f} GB/s)"
        )


if __name__ == "__main__":
    main()
