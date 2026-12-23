#!/usr/bin/env bash
# Print what a run breaks against a reference: every (node id, failed|error) the
# reference does not hold with the same outcome, and every (node id, lost) the reference
# passed and the run did not.
# Usage: [PATH_MAP='old/=new/ ..'] new-red.sh [--whole-reference] <run> [ref-dir]
# <run> is a junit file, resolved against PORT_RUN when it has no slash. Only nodes of
# test files the run holds can be lost. With --whole-reference <run> is a directory of
# junit files, any reference node can be lost, and only lost nodes are printed.
# Exit: 0 nothing printed, 1 something printed, 2 usage, 6 port.env incomplete,
# 7 unusable junit.
set -euo pipefail

whole=0
if [[ ${1:-} == --whole-reference ]]; then
  whole=1
  shift
fi
run=${1:?run junit}
ref=${2:-}

root=$(git rev-parse --show-toplevel)
env_file=$root/docs/superpowers/port.env
required=(PORT_RUN PORT_BASELINE)
unset "${required[@]}" PORT_PATH_MAP
if [[ ! -f $env_file ]]; then
  echo "missing $env_file" >&2
  exit 6
fi
# shellcheck source=/dev/null
source "$env_file"
for name in "${required[@]}"; do
  if [[ -z ${!name:-} ]]; then
    echo "port.env does not set $name" >&2
    exit 6
  fi
done
# The map may be empty, but not absent.
if [[ ! -v PORT_PATH_MAP ]]; then
  echo "port.env does not set PORT_PATH_MAP" >&2
  exit 6
fi

if [[ $run != */* ]]; then
  run=$PORT_RUN/$run
fi

uv run --quiet --no-project python -I - \
  "$whole" "$run" "${ref:-$PORT_BASELINE/stock}" "${PATH_MAP-$PORT_PATH_MAP}" <<'PY'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def unusable(message):
    print(message, file=sys.stderr)
    sys.exit(7)


def locate(file, classname):
    """Return the test file and the class names of a testcase."""
    if not classname:  # a file that failed or skipped at collection
        return file, None
    module = file.removesuffix(".py").replace("/", ".")
    if f"{classname}.".startswith(f"{module}."):
        return file, classname[len(module) + 1 :].split(".")
    # An inherited or wrapped test: pytest records the file that defines the function,
    # and only classname names the module that ran it.
    parts = classname.split(".")
    for i in reversed(range(len(parts))):
        if parts[i].startswith("test_") or parts[i].endswith("_test"):
            return "/".join(parts[: i + 1]) + ".py", parts[i + 1 :]
    return file, [classname]


def load(paths, path_map=()):
    """Return {node id: (test file, outcomes)} over the union of junit files."""
    nodes = {}
    for path in paths:
        try:
            cases = list(ET.parse(path).iter("testcase"))
        except (OSError, ET.ParseError) as error:
            unusable(f"{path}: {error}")
        for case in cases:
            name = case.get("name", "")
            if not case.get("file"):
                unusable(f"{path}: testcase {name} has no file attribute")
            file, classes = locate(case.get("file"), case.get("classname", ""))
            for old, new in path_map:
                if file.startswith(old):
                    file = new + file[len(old) :]
                    break
            if classes is None:
                node = file
            else:
                node = "::".join([file, *filter(None, classes), name])
            kinds = {"failure": "failed", "error": "error", "skipped": "skipped"}
            outcomes = {kinds[child.tag] for child in case if child.tag in kinds}
            nodes.setdefault(node, (file, set()))[1].update(outcomes or {"passed"})
    return nodes


whole, run_arg, ref_arg, map_arg = sys.argv[1:]
whole = whole == "1"
path_map = [pair.split("=", 1) for pair in map_arg.split()]
if any(len(pair) != 2 for pair in path_map):
    print(f"path map entries are old=new: {map_arg}", file=sys.stderr)
    sys.exit(2)

run = load(sorted(Path(run_arg).glob("*.xml")) if whole else [run_arg])
if not run:
    unusable(f"{run_arg}: no test case")
ref = load(sorted(Path(ref_arg).glob("*.xml")), path_map)
if not ref:
    unusable(f"{ref_arg}: no junit with a test case")

run_files = {file for file, _ in run.values()}
nothing = ("", set())
red = []
if not whole:
    for node, (_, outcomes) in run.items():
        new = (outcomes & {"failed", "error"}) - ref.get(node, nothing)[1]
        red += [(node, outcome) for outcome in new]
for node, (file, outcomes) in ref.items():
    if "passed" in outcomes and "passed" not in run.get(node, nothing)[1]:
        if whole or file in run_files:
            red.append((node, "lost"))
for node, outcome in sorted(red):
    print(node, outcome)
sys.exit(bool(red))
PY
