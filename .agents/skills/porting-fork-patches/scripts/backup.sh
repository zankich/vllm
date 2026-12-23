#!/usr/bin/env bash
# Copy the port's plan, map and ledger out of the worktree and record a task's start sha.
# Usage: backup.sh <task>
# Output: $PORT_STATE/backups/ and one "<task>\t<sha of HEAD>" line in
# $PORT_STATE/starts.tsv. A label already recorded keeps its sha, so a resumed task still
# has the start its count gate needs.
# Exit: 1 when the plan or map is missing, 6 when port.env is incomplete. An absent
# ledger is skipped.
set -euo pipefail

task=${1:?task label}

root=$(git rev-parse --show-toplevel)
docs=$root/docs/superpowers
env_file=$docs/port.env
unset PORT_STATE
if [[ ! -f $env_file ]]; then
  echo "missing $env_file" >&2
  exit 6
fi
# shellcheck source=/dev/null
source "$env_file"
if [[ -z ${PORT_STATE:-} ]]; then
  echo "port.env does not set PORT_STATE" >&2
  exit 6
fi

shopt -s nullglob
plans=("$docs"/plans/*-port.md)
maps=("$docs"/*-map.md)
ledgers=("$docs"/ledgers/*.md)
if ((${#plans[@]} == 0)); then
  echo "no plan matches $docs/plans/*-port.md" >&2
  exit 1
fi
if ((${#maps[@]} == 0)); then
  echo "no map matches $docs/*-map.md" >&2
  exit 1
fi

mkdir -p "$PORT_STATE/backups"
cp -p -- "${plans[@]}" "${maps[@]}" "${ledgers[@]}" "$PORT_STATE/backups/"

starts=$PORT_STATE/starts.tsv
touch "$starts"
if ! awk -F'\t' -v task="$task" '$1 == task {found = 1} END {exit !found}' "$starts"; then
  head=$(git rev-parse HEAD)
  printf '%s\t%s\n' "$task" "$head" >>"$starts"
fi
