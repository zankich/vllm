#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Max-merge per-rank QSA absmax dumps into the VLLM_QSA_KV_SCALES sidecar.

Fails closed: requires positive rank and layer counts, every rank file
(--ranks), exactly the expected number of QSA layers in each (--layers),
a tp_rank_count recording that agrees with --ranks and the rank files
present (dumps made by calib_launch.sh carry one), positive finite
per-rank maxima, a margin in [1.0, 2.0], and positive finite output
scales. scale = absmax / 448.0 (E4M3 max normal), per the collector
design.

    python calib/qsa_calib_merge.py <dump-dir> <out.json> \
        --ranks <tp> --layers <qsa-layers> [--margin 1.10]

--ranks and --layers carry no defaults: they describe the deployment the
dump was collected on, and a silent default under-reads any differently
shaped one (a missing rank silently shrinks the global absmax).

How the dumps are made: see calib/calib_launch.sh (serve with
VLLM_QSA_KV_COLLECT set and --enforce-eager, no speculative config) and
calib/qsa_calib_traffic.py (the depth ladder plus two image prompts, then
a flush phase). Each TP rank writes <dir>/qsa_absmax_rank<r>.json.

Why MTP must be off while collecting: the collector also sees the draft
head's own QSA layer, so a dump taken with MTP on holds one layer more than
the target model has and the --layers count check below rejects it. The
sidecar loader would skip a name it does not hold, so this check is the
guard. The draft QSA layer runs at scale 1.0 in the
served configuration; the clip counter logs by full layer name, so it
would show under its own name.

The collector persists its running maxima every 2,000 layer calls, not on
a timer, and the exit flush can race distributed teardown, so the traffic
script ends with a flush phase of short completions that pushes past the
next dump boundary. Use a fresh, empty dump directory per run and check
the rank files' mtimes are later than your last deep request before
merging.
"""

import argparse
import json
import math
import sys
from pathlib import Path

E4M3_MAX = 448.0


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dump_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--ranks",
        type=int,
        required=True,
        help="TP size the dump was collected at; one dump per rank is required",
    )
    ap.add_argument(
        "--layers",
        type=int,
        required=True,
        help="QSA layers the target model has",
    )
    ap.add_argument(
        "--margin",
        type=float,
        default=1.0,
        help="multiply absmax before dividing by E4M3 max; values above 1.0 "
        "add headroom against post-calibration clipping (1.10 gated the "
        "clip counts to a handful across a full calibration traffic pass)",
    )
    a = ap.parse_args()
    if a.ranks < 1 or a.layers < 1:
        sys.exit(
            f"FAIL: --ranks and --layers must be positive, got {a.ranks} / {a.layers}"
        )
    if not (math.isfinite(a.margin) and 1.0 <= a.margin <= 2.0):
        sys.exit(f"FAIL: --margin must be a finite value in [1.0, 2.0], got {a.margin}")

    files = [a.dump_dir / f"qsa_absmax_rank{r}.json" for r in range(a.ranks)]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        sys.exit(
            "FAIL: missing rank files (a missing rank under-estimates the "
            "global absmax):\n  " + "\n  ".join(missing)
        )

    # The launch script records the TP size it served at into the dump dir;
    # refuse a topology the recording contradicts, and rank files left over
    # in a reused dump dir from an earlier, differently-sized run.
    recorded_path = a.dump_dir / "tp_rank_count"
    if recorded_path.is_file():
        try:
            recorded = int(recorded_path.read_text(encoding="utf-8").strip())
        except ValueError:
            sys.exit(
                f"FAIL: unreadable {recorded_path.name}: expected an integer TP size"
            )
        if recorded != a.ranks:
            sys.exit(
                f"FAIL: dump was collected at TP={recorded} (per "
                f"{recorded_path.name}) but --ranks {a.ranks} was given"
            )
        present = len(list(a.dump_dir.glob("qsa_absmax_rank*.json")))
        if present != recorded:
            sys.exit(
                f"FAIL: {present} rank files present but {recorded_path.name} "
                f"records TP={recorded} (stale files from an earlier run in "
                "a reused dump dir?)"
            )

    merged: dict[str, dict[str, float]] = {}
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if len(d) != a.layers:
            sys.exit(
                f"FAIL: {f.name} has {len(d)} layers, expected {a.layers} "
                "(collected with MTP on? the draft QSA layer must not be in the dump)"
            )
        for name, st in d.items():
            k, v = float(st["k_absmax"]), float(st["v_absmax"])
            if not (math.isfinite(k) and math.isfinite(v) and k > 0 and v > 0):
                sys.exit(
                    f"FAIL: non-finite or non-positive absmax on {name} "
                    f"in {f.name}: k={k} v={v}"
                )
            m = merged.setdefault(name, {"k_absmax": 0.0, "v_absmax": 0.0})
            m["k_absmax"] = max(m["k_absmax"], k)
            m["v_absmax"] = max(m["v_absmax"], v)

    if len(merged) != a.layers:
        sys.exit(
            f"FAIL: merged {len(merged)} layers, expected {a.layers} "
            "(ranks disagree on the layer set)"
        )
    for name, m in merged.items():
        if m["k_absmax"] <= 0 or m["v_absmax"] <= 0:
            sys.exit(f"FAIL: non-positive absmax on {name}: {m}")

    sidecar = {
        name: {
            "k_scale": m["k_absmax"] * a.margin / E4M3_MAX,
            "v_scale": m["v_absmax"] * a.margin / E4M3_MAX,
        }
        for name, m in sorted(merged.items())
    }
    for name, sc in sidecar.items():
        if not all(math.isfinite(x) and x > 0 for x in sc.values()):
            sys.exit(
                f"FAIL: non-finite or non-positive scale computed for {name}: {sc}"
            )
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(sidecar, indent=1, allow_nan=False))
    print(f"wrote {a.out} ({len(sidecar)} layers)")
    for name, s in sidecar.items():
        m = merged[name]
        print(
            f"  {name}: k_absmax={m['k_absmax']:.4g} v_absmax={m['v_absmax']:.4g} "
            f"-> k_scale={s['k_scale']:.6g} v_scale={s['v_scale']:.6g}"
        )


if __name__ == "__main__":
    main()
