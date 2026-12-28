#!/usr/bin/env bash
# Record a baseline: run every suite of the suites file serially through suite.sh, then
# collect it, and keep the junit, text and collected node ids in one directory.
# Usage: [IMAGE=..] [TREE=..] [BASE=..] baseline.sh <dir> [suites-file]
# Every .xml, .txt and .collect file already in <dir> is removed first.
# A suites line is a name followed by pytest arguments, split on whitespace.
# Output: <dir>/<name>.{xml,txt,collect} and <dir>/summary.txt with one line per suite:
# name passed failed errors skipped collected, with dashes for counts that do not exist.
# Exit: 1 when a suite ended in BAD-RC or NO-JUNIT. A suite none of whose paths exist in
# the tree is recorded as dashes and is not a failure.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
dir=${1:?output directory}

root=$(git rev-parse --show-toplevel)
suites=${2:-$root/docs/superpowers/suites.txt}
env_file=$root/docs/superpowers/port.env
unset PORT_RUN
if [[ ! -f $env_file ]]; then
  echo "missing $env_file" >&2
  exit 6
fi
# shellcheck source=/dev/null
source "$env_file"
if [[ -z ${PORT_RUN:-} ]]; then
  echo "port.env does not set PORT_RUN" >&2
  exit 6
fi

readarray -t lines <"$suites"
mkdir -p "$dir"
rm -f "$dir"/*.{xml,txt,collect}
: >"$dir/summary.txt"

status=0
for line in "${lines[@]}"; do
  read -r -a fields <<<"$line"
  if ((${#fields[@]} == 0)) || [[ ${fields[0]} == \#* ]]; then
    continue
  fi
  name=${fields[0]}
  args=("${fields[@]:1}")

  rc=0
  COLLECT='' bash "$script_dir/suite.sh" "$name" "${args[@]}" || rc=$?
  collect_rc=0
  COLLECT=1 bash "$script_dir/suite.sh" "$name" "${args[@]}" || collect_rc=$?
  for code in "$rc" "$collect_rc"; do
    case $code in
      0 | 5) ;;
      3) status=1 ;;
      *) exit "$code" ;;
    esac
  done

  for ext in xml txt collect; do
    if [[ -e $PORT_RUN/$name.$ext ]]; then
      mv "$PORT_RUN/$name.$ext" "$dir/"
    fi
  done

  counts='- - - -'
  if [[ -s $dir/$name.xml ]]; then
    counts=$(
      uv run --quiet --no-project python -I - "$dir/$name.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

counts = dict.fromkeys(("passed", "failure", "error", "skipped"), 0)
for case in ET.parse(sys.argv[1]).iter("testcase"):
    for outcome in {c.tag for c in case if c.tag in counts} or {"passed"}:
        counts[outcome] += 1
print(*counts.values())
PY
    )
  fi
  collected=-
  if ((collect_rc == 0)); then
    # grep exits 1 on a zero count, which is a valid answer here.
    collected=$(grep -cE '^[^ ]+\.py::' "$dir/$name.collect" || (($? == 1)))
  fi
  echo "$name $counts $collected" >>"$dir/summary.txt"
done
exit "$status"
