# Build:    mkdir -p forks \
#             && git diff a7969e711d0c HEAD -- vllm/ > forks/v0.35.0z-qwen4.patch \
#             && docker build -t zankich/vllm-openai:0.35.0z-qwen4-rc7 -f Dockerfile .

# Step 0: build the Rust frontend from this branch's rust/ tree. The
# base image ships the nightly's vllm-rs, which lacks the fork's
# renderer changes. Same toolchain as rust-toolchain.toml; bookworm's
# glibc is older than the base image's, so the binary runs there.
FROM rust:1.95-bookworm AS vllm-rs
COPY rust /src/rust
RUN cd /src/rust \
    && VLLM_RS_BUILD_VERSION=0.35.0z-qwen4-rc7 cargo build --release --locked \
        --manifest-path src/cmd/Cargo.toml --bin vllm-rs --features native-tls-vendored \
    && cp target/release/vllm-rs /vllm-rs

# Step 1: start from the upstream nightly at a7969e711d0c, pinned by
# commit tag. Its kernels cover sm_86 and sm_120; the fork patches are
# Python, Triton and the Rust frontend binary, so no extension rebuild
# is needed.
FROM vllm/vllm-openai:nightly-a7969e711d0c399ab6e652d833873969d54ad5e4

# Step 2: apply the fork patches. The diff carries vllm/ source
# changes only. The install path is derived from the vllm package
# spec, which locates the package without importing it.
COPY forks/v0.35.0z-qwen4.patch /tmp/v0.35.0z-qwen4.patch
RUN SITE="$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent.parent)')" \
    && cd "$SITE" \
    && patch -p1 --fuzz=0 < /tmp/v0.35.0z-qwen4.patch \
    && rm /tmp/v0.35.0z-qwen4.patch

# Step 2.5: replace the packaged vllm-rs, which /usr/local/bin/vllm-rs
# links to, with the one Step 0 built.
COPY --from=vllm-rs /vllm-rs /tmp/vllm-rs
RUN SITE="$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent)')" \
    && install -m 0755 /tmp/vllm-rs "$SITE/vllm-rs" \
    && rm /tmp/vllm-rs \
    && test "$(vllm-rs --version)" = "vllm-rs 0.35.0z-qwen4-rc7"

# Step 3: audio serving deps; the base image already ships
# libsndfile1, soundfile's system dep. torch 2.14.0 pins
# nvidia-nccl-cu13==2.30.7 in its metadata, but this image
# deliberately ships 2.31.2, the version upstream's NCCL_VERSION
# build arg installs into the base image. Installing vllm[audio]
# re-resolves against torch's pin and downgrades NCCL, so the second
# install restores the version the base image came with. They must
# be separate invocations: asking one resolver pass for both
# backtracks to a PyPI vllm release, replacing the patched tree.
# librosa explicit: mistral_common is preinstalled without its [audio]
# extra, so pip's already-satisfied check skips expanding it.
RUN pip show vllm > /tmp/vllm-before.txt \
    && pip install --no-cache-dir "vllm[audio]" librosa \
    && pip install --no-cache-dir "nvidia-nccl-cu13==2.31.2" \
    && pip show vllm > /tmp/vllm-after.txt \
    && diff -u /tmp/vllm-before.txt /tmp/vllm-after.txt > /dev/null \
    && rm /tmp/vllm-before.txt /tmp/vllm-after.txt

# Step 3.5: stamp the fork version. The base image's build
# generates vllm/_version.py from the upstream commit via
# vcs-versioning, so the image reports "0.35.0rc1.dev714+ga7969e711", and the fork layer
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
import pathlib

p = pathlib.Path(importlib.util.find_spec("vllm").origin).parent / "_version.py"
src = p.read_text(encoding="utf-8")
old = "__version__ = version = '0.35.0rc1.dev714+ga7969e711'"
assert old in src, f"unexpected _version.py: {src!r}"
src = src.replace(old, "__version__ = version = '0.35.0z-qwen4-rc7'")
p.write_text(src, encoding="utf-8")
print("stamped: vllm.__version__ = 0.35.0z-qwen4-rc7")
PY

# Step 4: verify the fork patches actually landed (fail the build if not).
# Verify imports in this order: filesystem first, then leaf-only imports.
# Nothing here may need a GPU in the build container.
RUN python3 - <<'PY'
import importlib.util
import pathlib

def _source_path(name):
    spec = importlib.util.find_spec(name)
    if spec is None:
        return None
    if spec.origin in (None, "namespace"):
        # namespace package: any __init__.py counts, but for a vendor
        # overlay we expect a real one. Check the dir directly.
        paths = spec.submodule_search_locations or []
        return pathlib.Path(paths[0]).resolve() if paths else None
    return pathlib.Path(spec.origin).resolve()

modules = [
    "vllm.model_executor.layers.attention.attention",
    "vllm.v1.attention.ops.triton_reshape_and_cache_flash",
    "vllm.v1.attention.ops.triton_unified_attention",
    "vllm.v1.attention.backends.triton_attn",
    "vllm.models.qwen4_exp.nvidia.qsa",
    "vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4",
    "vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton",
    "vllm.model_executor.model_loader.utils",
    "vllm.v1.kv_offload.integrity",
    "vllm.v1.kv_offload.base",
    "vllm.v1.kv_offload.cpu.manager",
    "vllm.v1.kv_offload.cpu.worker",
    "vllm.v1.kv_offload.cpu.shared_offload_region",
    "vllm.v1.kv_offload.tiering.fs.manager",
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading.common",
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler",
    "vllm.platforms.cuda",
    "vllm.third_party.pynvml",
    "vllm.entrypoints.anthropic.serving",
    "vllm.v1.hisparse.layout",
    "vllm.v1.hisparse.backend",
]
sources = {m: _source_path(m) for m in modules}
missing = [m for m, p in sources.items() if p is None]
print("module sources ok:", not missing, missing)
if missing:
    raise SystemExit(1)

# NVFP4 QSA KV below SM89: integer conversions and the routing helper.
nvfp4 = sources["vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4"].read_text()
reader = sources["vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton"].read_text()
assert "def _encode_e4m3" in nvfp4, "integer E4M3 encoder missing"
assert "def uses_qsa_nvfp4_triton" in reader, "sub-SM89 NVFP4 routing missing"
print("nvfp4 below sm89: ok")

# UVA re-offload on a rebound .data.
loader = sources["vllm.model_executor.model_loader.utils"].read_text()
assert "uva_offloaded_data_ptrs" in loader, "UVA rebind re-offload missing"
print("uva rebind re-offload: ok")

# Qwen4 MoE needs transformers with qwen4_moe; Step 3 must not lower it.
import importlib.metadata as md
from packaging.version import Version
tf_version = md.version("transformers")
print("transformers:", tf_version)
assert Version(tf_version) >= Version("5.26"), f"transformers {tf_version} < 5.26"

# flashinfer must stay at upstream's pin, the version the SM8
# large-head fp8 probe runs against once GPU verification is done.
fi_version = md.version("flashinfer-python")
print("flashinfer-python:", fi_version)
assert fi_version == "0.7.6.post1", (
    f"flashinfer-python {fi_version} != 0.7.6.post1, the version "
    "upstream pins in requirements/cuda.txt. The SM8 large-head fp8 "
    "probe against it is pending GPU verification."
)

# fork version stamp: the image must report the fork version, not
# the base build's.
import vllm
print("fork version:", vllm.__version__)
assert vllm.__version__ == "0.35.0z-qwen4-rc7", (
    f"version stamp lost: {vllm.__version__}"
)

# qwen4 renderer continues a final assistant turn instead of refusing it.
renderer = _source_path("vllm.renderers.qwen4").read_text()
assert 'continue_final_message = kwargs.pop("continue_final_message"' in renderer, (
    "qwen4 renderer still refuses continue_final_message"
)

# The ported patch groups. Each check names the file that carries it, so
# a dropped or renamed symbol fails the build with the file to look at.
def _assert_in(module, needle, relpath):
    assert needle in sources[module].read_text(), f"{needle!r} missing from {relpath}"

# KV-offload integrity, restore correctness and region lifecycle.
_assert_in("vllm.v1.kv_offload.integrity", "def block_checksum",
           "vllm/v1/kv_offload/integrity.py")
_assert_in("vllm.v1.kv_offload.cpu.manager", "def verify_stored_slot",
           "vllm/v1/kv_offload/cpu/manager.py")
_assert_in("vllm.v1.kv_offload.cpu.manager", "commit_pins",
           "vllm/v1/kv_offload/cpu/manager.py")
_assert_in("vllm.v1.kv_offload.base", "class OffloadKeyVanishedError",
           "vllm/v1/kv_offload/base.py")
_assert_in("vllm.distributed.kv_transfer.kv_connector.v1.offloading.common",
           "failed_loads",
           "vllm/distributed/kv_transfer/kv_connector/v1/offloading/common.py")
_assert_in("vllm.v1.kv_offload.tiering.fs.manager", "_store_persisted_keys",
           "vllm/v1/kv_offload/tiering/fs/manager.py")
_assert_in("vllm.v1.kv_offload.cpu.worker", "def _open_and_lock_reglock",
           "vllm/v1/kv_offload/cpu/worker.py")
_assert_in("vllm.v1.kv_offload.cpu.shared_offload_region",
           "def _reclaim_orphaned_regions",
           "vllm/v1/kv_offload/cpu/shared_offload_region.py")
_assert_in("vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler",
           "def restore_accounting_summary",
           "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py")

# Custom all-reduce over PCIe P2P.
_assert_in("vllm.platforms.cuda", "def is_p2p_fully_connected",
           "vllm/platforms/cuda.py")
_assert_in("vllm.third_party.pynvml", "NVML_P2P_CAPS_INDEX_READ = 0",
           "vllm/third_party/pynvml.py")

# QSA static KV scales.
_assert_in("vllm.models.qwen4_exp.nvidia.qsa", "def load_qsa_static_kv_scales",
           "vllm/models/qwen4_exp/nvidia/qsa.py")

# HiSparse across pipeline stages.
_assert_in("vllm.v1.hisparse.layout", "def _hisparse_logical_block_bytes",
           "vllm/v1/hisparse/layout.py")
_assert_in("vllm.v1.hisparse.backend", "torch.index_select(flat, 0, flat_index",
           "vllm/v1/hisparse/backend.py")

# Anthropic messages API continues a final assistant turn.
_assert_in("vllm.entrypoints.anthropic.serving", "continue_final_message=continuation",
           "vllm/entrypoints/anthropic/serving.py")
print("ported patch groups: ok")
PY
