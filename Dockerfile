# Build:    mkdir -p forks \
#             && git diff a7969e711d0c HEAD -- vllm/ > forks/v0.35.0z-qwen4.patch \
#             && docker build -t 0.35.0z-qwen4-rc2 -f Dockerfile .

# Step 1: start from the upstream nightly at a7969e711d0c, pinned by
# commit tag. Its kernels cover sm_86 and sm_120; the fork patches are
# Python and Triton only, so no extension rebuild is needed.
FROM vllm/vllm-openai:nightly-a7969e711d0c399ab6e652d833873969d54ad5e4

# Step 2: apply the fork patches. The diff carries vllm/ source
# changes only. The install path is derived from the vllm package
# spec, which locates the package without importing it.
COPY forks/v0.35.0z-qwen4.patch /tmp/v0.35.0z-qwen4.patch
RUN SITE="$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent.parent)')" \
    && cd "$SITE" \
    && patch -p1 --fuzz=0 < /tmp/v0.35.0z-qwen4.patch \
    && rm /tmp/v0.35.0z-qwen4.patch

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
src = src.replace(old, "__version__ = version = '0.35.0z-qwen4-rc2'")
p.write_text(src, encoding="utf-8")
print("stamped: vllm.__version__ = 0.35.0z-qwen4-rc2")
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
assert vllm.__version__ == "0.35.0z-qwen4-rc2", (
    f"version stamp lost: {vllm.__version__}"
)
PY
