#!/usr/bin/env bash
# Run pytest on the CPU inside the upstream image, with the tree's tests/ and every
# vllm/ file that differs from the base commit mounted over the installed package.
# calib/, examples/ and rust/ are mounted too when the tree has them.
# Usage: [COLLECT=1] [GPUS=0,1] [IMAGE=..] [TREE=..] [BASE=..] suite.sh <label> <pytest args>
# GPUS names the devices a GPU window hands to the run; without it the run has no device.
# Test paths are the arguments under tests/ or calib/. Write options that take a path
# as --option=path.
# Output: $PORT_RUN/<label>.xml and .txt, or <label>.collect with COLLECT=1.
# Exit: 2 usage, 3 BAD-RC or NO-JUNIT, 4 the tree deletes or renames a vllm/ file, 5 no test
# path exists, 6 port.env incomplete.
set -euo pipefail

label=${1:?label}
shift
if [[ $label == */* ]]; then
  echo "label must not contain a slash: $label" >&2
  exit 2
fi

root=$(git rev-parse --show-toplevel)
env_file=$root/docs/superpowers/port.env
required=(PORT_BASE PORT_IMAGE PORT_RUN PORT_SITE PORT_STATE)
unset "${required[@]}"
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

image=${IMAGE:-$PORT_IMAGE}
base=${BASE:-$PORT_BASE}
tree=$(git -C "${TREE:-$root}" rev-parse --show-toplevel)
hf_cache=$PORT_STATE/hf-cache

# Clear this mode's old output before any early exit. A collect run keeps the junit,
# which baseline.sh has not moved yet.
mkdir -p "$PORT_RUN" "$hf_cache"
if [[ ${COLLECT:-} == 1 ]]; then
  text=$PORT_RUN/$label.collect
  rm -f "$text"
else
  text=$PORT_RUN/$label.txt
  rm -f "$text" "$PORT_RUN/$label.xml"
fi

deleted=$(git -C "$tree" diff --name-only --no-renames --diff-filter=D "$base" -- vllm/)
if [[ -n $deleted ]]; then
  printf 'a mount cannot delete:\n%s\n' "$deleted" >&2
  exit 4
fi

: >"$text"

args=()
paths=0
for arg in "$@"; do
  case $arg in
    tests | tests/* | calib | calib/*)
      if [[ ! -e $tree/${arg%%::*} ]]; then
        echo "SKIP-MISSING $arg" | tee -a "$text"
        continue
      fi
      paths=$((paths + 1))
      ;;
    *) ;;
  esac
  args+=("$arg")
done
if ((paths == 0)); then
  echo "no test path left to run" >&2
  exit 5
fi

mounts=(
  --mount "type=bind,src=$tree/tests,dst=/w/tests,readonly"
  --mount "type=bind,src=$hf_cache,dst=/root/.cache/huggingface"
  --mount "type=bind,src=$PORT_RUN,dst=/out"
)
for dir in calib examples rust; do
  if [[ -d $tree/$dir ]]; then
    mounts+=(--mount "type=bind,src=$tree/$dir,dst=/w/$dir,readonly")
  fi
done
changed=$(
  git -C "$tree" -c core.quotePath=false diff --name-only --no-renames --diff-filter=AMT "$base" -- vllm/
  git -C "$tree" -c core.quotePath=false ls-files --others --exclude-standard -- vllm/
)
if [[ -n $changed ]]; then
  while IFS= read -r file; do
    mounts+=(--mount "type=bind,src=$tree/$file,dst=$PORT_SITE/$file,readonly")
  done <<<"$changed"
fi

if [[ ${COLLECT:-} == 1 ]]; then
  pytest=(python3 -m pytest "${args[@]}" --collect-only -q)
else
  pytest=(timeout 7200 python3 -m pytest "${args[@]}" -q -rfEs
    "--junitxml=/out/$label.xml" -o junit_family=xunit1)
fi
pytest+=(-p no:cacheprovider --continue-on-collection-errors)

rc=0
# A failed install exits 97 so it cannot pass for pytest's exit 1.
# shellcheck disable=SC2016
device=(-e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu)
if [[ -n ${GPUS:-} ]]; then
  device=(--gpus all -e "CUDA_VISIBLE_DEVICES=$GPUS")
fi
docker run --rm --shm-size=8g -w /w --entrypoint bash \
  "${device[@]}" "${mounts[@]}" "$image" \
  -c 'pip install -q pytest pytest-asyncio tblib || exit 97; exec "$@"' suite "${pytest[@]}" \
  2>&1 | tee -a "$text" || rc=${PIPESTATUS[0]}

status=0
if ((rc > 1)); then
  echo "container exit $rc" | tee -a "$text"
  echo "BAD-RC $label" | tee -a "$text"
  status=3
fi
if [[ ${COLLECT:-} != 1 && ! -s $PORT_RUN/$label.xml ]]; then
  echo "NO-JUNIT $label" | tee -a "$text"
  status=3
fi
exit "$status"
