# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P2P-aware fully-connected probe for the custom all-reduce path.

is_fully_connected stays NVLink-only, as upstream has it, so PCIe-only
boxes with working P2P across all GPU pairs (nvidia-smi topo -p2p OK on
every pair) answer False there. is_p2p_fully_connected accepts generic
P2P read and write when NVLink is absent, and custom all-reduce consults
it on CUDA: the custom kernel's requirement is direct peer access, not
NVLink specifically, so the CUSTOM path stays open at world_size > 2
instead of leaving PYNCCL's per-hop latency floor on decode's small
messages.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True)
def _cuda_platform_importable(monkeypatch):
    """Let vllm.platforms.cuda import on hosts without the CUDA driver.

    The module only needs the compiled-ops import to succeed, and none of
    these tests call into it, so a stub stands in when the real import fails.
    """
    try:
        import vllm._C_stable_libtorch  # noqa: F401
    except ImportError:
        monkeypatch.setitem(
            sys.modules, "vllm._C_stable_libtorch", types.ModuleType("stub")
        )


class _ReachedCanP2P(Exception):
    pass


def _wrong_probe(ids):
    raise AssertionError("the wrong fully-connected probe was consulted")


def _probe(monkeypatch, nvlink_ok, read_ok, write_ok, method="is_p2p_fully_connected"):
    """Mock one P2P status answer per caps index, the way the probe fans
    out: NVLink first, then READ and WRITE separately. The mesh needs
    READ and WRITE both, so each caps index gets its own answer."""
    from vllm.platforms import cuda as cuda_mod

    nvml = cuda_mod.pynvml
    result = {
        nvml.NVML_P2P_CAPS_INDEX_NVLINK: 0 if nvlink_ok else 1,
        nvml.NVML_P2P_CAPS_INDEX_READ: 0 if read_ok else 1,
        nvml.NVML_P2P_CAPS_INDEX_WRITE: 0 if write_ok else 1,
    }

    def fake_status(handle, peer, caps_index):
        return result[caps_index]

    monkeypatch.setattr(nvml, "NVML_P2P_STATUS_OK", 0, raising=False)
    monkeypatch.setattr(
        nvml, "nvmlDeviceGetHandleByIndex", lambda i: f"handle{i}", raising=False
    )
    monkeypatch.setattr(nvml, "nvmlDeviceGetP2PStatus", fake_status, raising=False)
    # Bypass @with_nvml_context's process-global NVML init. The decorator
    # captured the wrapper at class-definition time, so patching
    # cuda_mod.with_nvml_context now would be a no-op and the real
    # pynvml.nvmlInit() would run; re-bind the method to the undecorated
    # function (@wraps left it on __wrapped__) instead.
    undecorated = getattr(cuda_mod.NvmlCudaPlatform, method).__func__.__wrapped__
    monkeypatch.setattr(
        cuda_mod.NvmlCudaPlatform,
        method,
        classmethod(undecorated),
        raising=False,
    )
    monkeypatch.setattr(
        cuda_mod.NvmlCudaPlatform,
        "device_id_to_physical_device_id",
        classmethod(lambda cls, i: i),
        raising=False,
    )
    return getattr(cuda_mod.NvmlCudaPlatform, method)([0, 1, 2, 3])


def test_probe_answers_without_real_nvml_init(monkeypatch):
    # The probe must not depend on the host's NVML: patching
    # cuda_mod.with_nvml_context after is_fully_connected was decorated
    # is a no-op (the decorator is bound at class-definition time), so a
    # broken patch silently runs pynvml.nvmlInit() for real and the suite
    # only passes on machines with a healthy NVML. If init raises here,
    # the probe must still answer from the mocked P2P statuses.
    from vllm.platforms import cuda as cuda_mod
    from vllm.third_party import pynvml as real_pynvml

    def broken_init():
        raise real_pynvml.NVMLError(real_pynvml.NVML_ERROR_UNINITIALIZED)

    monkeypatch.setattr(cuda_mod.pynvml, "nvmlInit", broken_init, raising=False)
    assert _probe(monkeypatch, nvlink_ok=False, read_ok=True, write_ok=True) is True


def test_p2p_caps_constants_are_ints():
    # nvmlDeviceGetP2PStatus's ctypes binding rejects non-int caps indexes;
    # the vendored READ constant is a trailing-comma tuple, and passing it
    # through crashes worker boot with a ctypes ArgumentError (argument 3).
    from vllm.third_party import pynvml

    assert isinstance(pynvml.NVML_P2P_CAPS_INDEX_READ, int)
    assert isinstance(pynvml.NVML_P2P_CAPS_INDEX_WRITE, int)
    assert isinstance(pynvml.NVML_P2P_CAPS_INDEX_NVLINK, int)


def test_p2p_mesh_accepted_without_nvlink(monkeypatch):
    # No NVLink anywhere, READ and WRITE OK on every pair: fully connected
    # for the IPC all-reduce path.
    assert _probe(monkeypatch, nvlink_ok=False, read_ok=True, write_ok=True) is True


def test_no_p2p_rejected(monkeypatch):
    # Neither NVLink nor P2P: not fully connected, same as stock.
    assert _probe(monkeypatch, nvlink_ok=False, read_ok=False, write_ok=False) is False


@pytest.mark.parametrize(
    "read_ok,write_ok",
    [(True, False), (False, True)],
)
def test_half_p2p_mesh_rejected(monkeypatch, read_ok, write_ok):
    # The probe requires direct peer access in both directions: a mesh
    # that answers OK on READ but not WRITE (or the reverse) is not
    # fully connected for the one-shot IPC all-reduce.
    assert (
        _probe(monkeypatch, nvlink_ok=False, read_ok=read_ok, write_ok=write_ok)
        is False
    )


def test_nvlink_fast_path(monkeypatch):
    # NVLink on every pair: fully connected without consulting P2P.
    assert _probe(monkeypatch, nvlink_ok=True, read_ok=False, write_ok=False) is True


def test_is_fully_connected_rejects_p2p_only_mesh(monkeypatch):
    # is_fully_connected keeps upstream's NVLink-only answer: a P2P-only
    # mesh is not fully connected for its other callers.
    assert (
        _probe(
            monkeypatch,
            nvlink_ok=False,
            read_ok=True,
            write_ok=True,
            method="is_fully_connected",
        )
        is False
    )


def test_is_fully_connected_accepts_nvlink_mesh(monkeypatch):
    assert (
        _probe(
            monkeypatch,
            nvlink_ok=True,
            read_ok=False,
            write_ok=False,
            method="is_fully_connected",
        )
        is True
    )


def test_p2p_probe_defaults_to_is_fully_connected(monkeypatch):
    # Platforms without an override answer the P2P probe with
    # is_fully_connected, so NonNvmlCudaPlatform keeps its answer.
    from vllm.platforms import cuda as cuda_mod

    monkeypatch.setattr(
        cuda_mod.NonNvmlCudaPlatform,
        "is_fully_connected",
        classmethod(lambda c, i: True),
    )
    assert cuda_mod.NonNvmlCudaPlatform.is_p2p_fully_connected([0, 1]) is True


def test_p2p_probe_nvml_error_is_false(monkeypatch):
    # An NVML failure on any pair answers False instead of raising.
    from vllm.platforms import cuda as cuda_mod
    from vllm.third_party import pynvml as real_pynvml

    nvml = cuda_mod.pynvml
    monkeypatch.setattr(nvml, "NVML_P2P_STATUS_OK", 0, raising=False)
    monkeypatch.setattr(
        nvml, "nvmlDeviceGetHandleByIndex", lambda i: f"handle{i}", raising=False
    )

    def fake_status(handle, peer, caps_index):
        if (handle, peer) == ("handle1", "handle2"):
            raise real_pynvml.NVMLError(real_pynvml.NVML_ERROR_UNKNOWN)
        return 0

    monkeypatch.setattr(nvml, "nvmlDeviceGetP2PStatus", fake_status, raising=False)
    probe = cuda_mod.NvmlCudaPlatform.is_p2p_fully_connected
    undecorated = getattr(probe.__func__, "__wrapped__")  # noqa: B009
    monkeypatch.setattr(
        cuda_mod.NvmlCudaPlatform,
        "is_p2p_fully_connected",
        classmethod(undecorated),
        raising=False,
    )
    assert cuda_mod.NvmlCudaPlatform.is_p2p_fully_connected([0, 1, 2, 3]) is False


def _construct_custom_allreduce(monkeypatch, *, is_cuda, p2p, plain):
    """Run CustomAllreduce.__init__ on a four-rank stand-in up to the
    P2P capability test, with the platform answering each probe."""
    import vllm.distributed.device_communicators.custom_all_reduce as car
    from vllm.distributed.device_communicators.nvlink_fabric import (
        SymmetricMemoryTopology,
    )
    from vllm.platforms.interface import DeviceCapability

    platform = SimpleNamespace(
        is_cuda=lambda: is_cuda,
        is_cuda_alike=lambda: True,
        is_rocm=lambda: False,
        is_device_capability_family=lambda *args: False,
        get_device_capability=lambda: DeviceCapability(8, 6),
        visible_device_id_to_physical_device_id=lambda i: i,
        is_fully_connected=plain,
        is_p2p_fully_connected=p2p,
    )

    def all_gather(out, tensor, group=None):
        for i, t in enumerate(out):
            t.copy_(torch.tensor([i]))

    def reached_can_p2p(rank, world_size):
        raise _ReachedCanP2P

    monkeypatch.setattr(car, "current_platform", platform)
    monkeypatch.setattr(car, "custom_ar", True)
    monkeypatch.setattr(
        car,
        "get_symmetric_memory_topology",
        lambda group: SymmetricMemoryTopology.INTRA_NODE,
    )
    monkeypatch.setattr(
        car,
        "dist",
        SimpleNamespace(
            Backend=torch.distributed.Backend,
            get_backend=lambda group: "gloo",
            get_rank=lambda group=None: 0,
            get_world_size=lambda group=None: 4,
            all_gather=all_gather,
        ),
    )
    monkeypatch.setattr(car, "_can_p2p", reached_can_p2p)
    return car.CustomAllreduce(object(), torch.device("cuda", 0))


def test_custom_allreduce_consults_p2p_probe_on_cuda(monkeypatch):
    # A four-GPU mesh only the P2P probe accepts clears the
    # world_size > 2 gate and reaches the P2P capability test.
    with pytest.raises(_ReachedCanP2P):
        _construct_custom_allreduce(
            monkeypatch, is_cuda=True, p2p=lambda ids: True, plain=_wrong_probe
        )


def test_custom_allreduce_disabled_when_p2p_probe_rejects(monkeypatch):
    ca = _construct_custom_allreduce(
        monkeypatch, is_cuda=True, p2p=lambda ids: False, plain=_wrong_probe
    )
    assert ca.disabled is True


def test_non_cuda_platform_keeps_is_fully_connected_probe(monkeypatch):
    # ROCm and out-of-tree platforms keep asking is_fully_connected.
    with pytest.raises(_ReachedCanP2P):
        _construct_custom_allreduce(
            monkeypatch, is_cuda=False, p2p=_wrong_probe, plain=lambda ids: True
        )
