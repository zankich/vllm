#!/usr/bin/env bash
# Run cargo test on the invoking worktree's rust/ inside the pinned toolchain image.
# Usage: rust-test.sh <cargo test args>
# Exit: cargo's exit code, or 6 when port.env is incomplete.
set -euo pipefail

root=$(git rev-parse --show-toplevel)
env_file=$root/docs/superpowers/port.env
unset PORT_RUST_IMAGE
if [[ ! -f $env_file ]]; then
  echo "missing $env_file" >&2
  exit 6
fi
# shellcheck source=/dev/null
source "$env_file"
if [[ -z ${PORT_RUST_IMAGE:-} ]]; then
  echo "port.env does not set PORT_RUST_IMAGE" >&2
  exit 6
fi

docker run --rm -v "$root/rust":/src/rust -w /src/rust "$PORT_RUST_IMAGE" \
  cargo test --locked "$@"
