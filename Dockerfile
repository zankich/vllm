# Build:    mkdir -p forks \
#             && git diff fc69555920 HEAD -- vllm/ > forks/v0.36.0z-nightly.patch \
#             && docker build --build-arg FORK_VERSION=0.36.0z-nightly-rc<n> \
#                 -t zankich/vllm-openai:0.36.0z-nightly-rc<n> -f Dockerfile .

# Step 0: build the Rust frontend from this branch's rust/ tree. The
# base image ships the nightly's vllm-rs, which lacks the fork's
# renderer changes. Same toolchain as rust-toolchain.toml; bookworm's
# glibc is older than the base image's, so the binary runs there.
FROM rust:1.95-bookworm AS vllm-rs
ARG FORK_VERSION
COPY rust /src/rust
RUN cd /src/rust \
    && VLLM_RS_BUILD_VERSION="${FORK_VERSION:?}" cargo build --release --locked \
        --manifest-path src/cmd/Cargo.toml --bin vllm-rs --features native-tls-vendored \
    && cp target/release/vllm-rs /vllm-rs

# Step 1: start from the upstream nightly at fc6955592016, pinned by
# commit tag. Its kernels cover sm_86 and sm_120; the fork patches are
# Python, Triton and the Rust frontend binary, so no extension rebuild
# is needed.
FROM vllm/vllm-openai:nightly-fc6955592016cc3ab267446c9613936ef35e7823
ARG FORK_VERSION

# Step 2: apply the fork patches. The diff carries vllm/ source
# changes only. The install path is derived from the vllm package
# spec, which locates the package without importing it. The bytecode
# the base compiled for the patched modules is stale, so it goes.
COPY forks/v0.36.0z-nightly.patch /tmp/v0.36.0z-nightly.patch
RUN SITE="$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent.parent)')" \
    && cd "$SITE" \
    && patch -p1 --fuzz=0 < /tmp/v0.36.0z-nightly.patch \
    && sed -nE 's|^\+\+\+ b/(.*)/([^/]+)\.py$|\1/__pycache__/\2.cpython-314.pyc|p' /tmp/v0.36.0z-nightly.patch | xargs rm -f \
    && rm /tmp/v0.36.0z-nightly.patch

# Step 2.5: replace the packaged vllm-rs, which /usr/local/bin/vllm-rs
# links to, with the one Step 0 built.
COPY --from=vllm-rs /vllm-rs /tmp/vllm-rs
RUN SITE="$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent)')" \
    && install -m 0755 /tmp/vllm-rs "$SITE/vllm-rs" \
    && rm /tmp/vllm-rs \
    && test "$(vllm-rs --version)" = "vllm-rs ${FORK_VERSION:?}"

# Step 3: audio serving deps; the base image already ships
# libsndfile1, soundfile's system dep. torch 2.14.0 pins older
# nvidia-nccl-cu13 and nvidia-cublas in its metadata, but the base
# image deliberately ships the versions of upstream's NCCL_VERSION
# and CUBLAS_VERSION build args. That cuBLAS fixes GEMMs that return
# wrong results on Blackwell under load. Installing vllm[audio]
# re-resolves against torch's pins and downgrades both, so the second
# install restores the versions the base image came with. They must
# be separate invocations: asking one resolver pass for both
# backtracks to a PyPI vllm release, replacing the patched tree.
# librosa explicit: mistral_common is preinstalled without its [audio]
# extra, so pip's already-satisfied check skips expanding it.
RUN pip show vllm > /tmp/vllm-before.txt \
    && pip install --no-cache-dir "vllm[audio]" librosa \
    && pip install --no-cache-dir "nvidia-nccl-cu13==2.32.3" "nvidia-cublas==13.8.2.12" \
    && pip show vllm > /tmp/vllm-after.txt \
    && diff -u /tmp/vllm-before.txt /tmp/vllm-after.txt > /dev/null \
    && rm /tmp/vllm-before.txt /tmp/vllm-after.txt

# Step 3.5: stamp the fork version. The base image's build
# generates vllm/_version.py from the upstream commit via
# vcs-versioning, so the image reports "0.36.0rc1.dev564+gfc6955592", and the fork layer
# must report the fork version. Only the version string changes:
# __version_tuple__ and commit_id stay upstream's (the tuple feeds
# collect_env's per-element checks), and pip's dist metadata stays
# the base value deliberately: the Step 3 resolver pass treats the
# installed dist as its input, and a version string that exists
# nowhere on the index is a resolver-backtrack trap. Assert the
# base value first so a base-tag drift fails the build instead of
# silently stamping over something unexpected.
RUN python3 - <<'PY'
import importlib.util
import os
import pathlib

version = os.environ["FORK_VERSION"]
p = pathlib.Path(importlib.util.find_spec("vllm").origin).parent / "_version.py"
src = p.read_text(encoding="utf-8")
old = "__version__ = version = '0.36.0rc1.dev564+gfc6955592'"
assert old in src, f"unexpected _version.py: {src!r}"
src = src.replace(old, f"__version__ = version = {version!r}")
p.write_text(src, encoding="utf-8")
print("stamped: vllm.__version__ =", version)
PY

# Step 4: verify the fork patches actually landed (fail the build if not).
# Nothing here may need a GPU in the build container.
RUN python3 - <<'PY'
import ast
import importlib.metadata as md
import os
import pathlib

from packaging.version import Version

import vllm
from vllm.third_party import pynvml

# The image must report the fork version, not the base build's.
version = os.environ["FORK_VERSION"]
assert vllm.__version__ == version, f"version stamp lost: {vllm.__version__}"

# Qwen4 MoE needs transformers with qwen4_moe; Step 3 must not lower it.
transformers = md.version("transformers")
assert Version(transformers) >= Version("5.26"), f"transformers {transformers} < 5.26"

# flashinfer must stay at upstream's pin in requirements/cuda.txt.
flashinfer = md.version("flashinfer-python")
assert flashinfer == "0.7.7", f"flashinfer-python {flashinfer} != 0.7.7"

# Step 3 must restore every version the base image overrides.
for line in pathlib.Path("/etc/uv-overrides.txt").read_text().split():
    name, pinned = line.split("==")
    installed = md.version(name)
    assert installed == pinned, f"{name} {installed} != {pinned}, the base's version"

# Upstream ships this constant as a tuple, which NVML's ctypes binding rejects.
assert pynvml.NVML_P2P_CAPS_INDEX_READ == 0, "vllm/third_party/pynvml.py: not an int"

root = pathlib.Path(vllm.__file__).parent

# One entry per patched area: the file that carries it and text that the
# base image's copy of that file does not have.
CONNECTOR = "distributed/kv_transfer/kv_connector/v1"
checks = [
    # Attention and FP8 KV cache.
    ("v1/attention/ops/triton_reshape_and_cache_flash.py", "torch.float8_e5m2"),
    ("models/qwen4_exp/nvidia/qsa.py", "def load_qsa_static_kv_scales"),
    ("models/mistral/mistral5/nvidia/indexer.py", "SOFT_FP8"),
    # Loading, configuration and communication.
    ("model_executor/model_loader/utils.py", "uva_offloaded_data_ptrs"),
    ("model_executor/offloader/uva.py", "def build_embedding"),
    (
        "v1/worker/gpu/spec_decode/speculator_config.py",
        "enable_cumem_allocator=target.enable_cumem_allocator",
    ),
    ("config/reasoning.py", "def _encode_reasoning_str"),
    ("platforms/cuda.py", "def is_p2p_fully_connected"),
    # Chat rendering and the Messages API.
    ("tokenizers/mistral.py", "def _system_after_turn_as_user"),
    ("entrypoints/anthropic/serving.py", "continue_final_message=continuation"),
    ("entrypoints/anthropic/protocol.py", "metrics: PerRequestMetrics"),
    # HiSparse.
    ("v1/kv_cache_interface.py", "def global_kv_cache_specs"),
    ("v1/hisparse/backend.py", "torch.index_select"),
    (f"{CONNECTOR}/hisparse/worker.py", "def _max_slot_mapping_staging_rows"),
    ("v1/hisparse/coordinator.py", "Admission counted the revived copies as free"),
    # KV offload tiers.
    ("v1/kv_offload/integrity.py", "def block_checksum"),
    ("v1/kv_offload/base.py", "class OffloadKeyVanishedError"),
    ("v1/kv_offload/cpu/manager.py", "def verify_stored_slot"),
    ("v1/kv_offload/cpu/manager.py", "def _pin_for_plans"),
    ("v1/kv_offload/cpu/shared_offload_region.py", "def _reclaim_orphaned_regions"),
    ("v1/kv_offload/cpu/endpoints/local.py", "def _region_registration_lock"),
    ("v1/kv_offload/tiering/fs/manager.py", "persisted_keys"),
    # Offloading connector.
    (f"{CONNECTOR}/offloading/scheduler.py", "def restore_accounting_summary"),
    (f"{CONNECTOR}/offloading/common.py", "failed_loads"),
    (f"{CONNECTOR}/offloading/config.py", "not group.host_resident"),
    (f"{CONNECTOR}/offloading/config.py", "row_layout"),
    (f"{CONNECTOR}/offloading/worker.py", "hisparse_host_num_blocks"),
    ("v1/kv_offload/file_mapper.py", "row_layout"),
]
missing = [
    f"vllm/{path}: {text!r}"
    for path, text in checks
    if not (root / path).is_file()
    or text not in (root / path).read_text(encoding="utf-8")
]
assert not missing, "fork patches missing:\n" + "\n".join(missing)


def strings(path):
    """The file's string constants, adjacent literals joined."""
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


# HiSparse under pipeline parallelism is refused only with a total host budget.
config = strings("config/vllm.py")
assert (
    "HiSparse does not support pipeline parallelism with auto_total_host_mem_gib."
    in config
), "vllm/config/vllm.py: narrowed HiSparse refusal missing"
assert "HiSparse does not support pipeline parallelism." not in config, (
    "vllm/config/vllm.py: HiSparse still refuses pipeline parallelism"
)

# The Qwen4 renderer reopens a final assistant turn instead of refusing it.
renderer = strings("renderers/qwen4.py")
assert "<|im_end|>\n" in renderer, "vllm/renderers/qwen4.py: final turn stays closed"
assert (
    "Qwen4 native chat encoding does not support continuing a final message."
    not in renderer
), "vllm/renderers/qwen4.py: still refuses continue_final_message"

print(
    f"fork patches ok: vllm {version}, transformers {transformers}, "
    f"flashinfer-python {flashinfer}, {len(checks)} symbols"
)
PY
