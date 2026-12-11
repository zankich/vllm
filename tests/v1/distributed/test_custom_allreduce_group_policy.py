# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom all-reduce group policy: which process groups may build CustomAllreduce.

#54371 gated TP-only backends behind a 'tp' prefix so Engram (etp) groups
would not register IPC buffers. The exact-prefix match also excluded the
expert-parallel group, whose decode-time MoE combine all-reduces pay the
NCCL latency floor on PCIe-only boxes. This tree also admits single-node
'ep' groups on CUDA, scoped to CustomAllreduce: symm mem, FlashInfer and AITER
stay TP-only, and the dispatch chain still falls through to PYNCCL on
any size or dtype gate, so large EP combines keep the ring path.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.parallel import ParallelConfig
from vllm.distributed.device_communicators import cuda_communicator as cc_mod


class _FakeGroup:
    """Not registered with torch.distributed, so the base communicator
    __init__ takes its stateless path and reads rank()/size() only."""

    def __init__(self, size: int):
        self._size = size

    def rank(self):
        return 0

    def size(self):
        return self._size


class _FakeComm:
    def __init__(self, *args, **kwargs):
        self.disabled = False
        self.world_size = 4

    def all_reduce(self, inp):
        return inp


class _Platform:
    def __init__(self, cuda: bool):
        self._cuda = cuda

    def is_cuda(self):
        return self._cuda

    def is_rocm(self):
        return not self._cuda


_LAZY_COMMUNICATORS = (
    "custom_all_reduce.CustomAllreduce",
    "symm_mem.SymmMemCommunicator",
    "flashinfer_all_reduce.FlashInferAllReduce",
    "flashinfer_pcie_ipc_all_reduce.FlashInferPcieIpcAllReduce",
    "quick_all_reduce.QuickAllReduce",
    "aiter_custom_all_reduce.AiterCustomAllreduce",
)


def _build(monkeypatch, unique_name, ranks, world=None, cuda=True, nnodes=None):
    monkeypatch.setattr(cc_mod, "current_platform", _Platform(cuda))
    if nnodes is not None:
        # Only the parallel config's node count and the cumem flag are read,
        # so a namespace stands in for a VllmConfig that needs a device.
        config = SimpleNamespace(
            parallel_config=ParallelConfig(nnodes=nnodes),
            use_cumem_cudagraph_pool=False,
        )
        monkeypatch.setattr(cc_mod, "get_current_vllm_config_or_none", lambda: config)
    for name in _LAZY_COMMUNICATORS:
        module, cls = name.rsplit(".", 1)
        monkeypatch.setattr(
            f"vllm.distributed.device_communicators.{module}.{cls}", _FakeComm
        )
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.pynccl.PyNcclCommunicator",
        _FakeComm,
    )
    return cc_mod.CudaCommunicator(
        cpu_group=_FakeGroup(len(ranks)),
        device=torch.device("cpu"),
        unique_name=unique_name,
        global_ranks=list(ranks),
        global_world_size=world if world is not None else len(ranks),
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("tp:0", True),
        ("tp:1", True),
        ("ep:0", True),  # EP combine all-reduces take the IPC path
        ("etp:0", False),  # #54371's exclusion stands
        ("etp:1", False),
        ("pp:0", False),
        ("dp:0", False),
        ("", False),
        ("tpep:0", False),  # no substring matching
    ],
)
def test_group_policy(monkeypatch, name, expected):
    comm = _build(monkeypatch, name, [0, 1, 2, 3])
    assert comm.use_custom_allreduce is expected


def test_tp_admission_unchanged(monkeypatch):
    comm = _build(monkeypatch, "tp:0", [0, 1, 2, 3])
    assert comm.use_custom_allreduce is True
    assert comm.ca_comm is not None


def test_single_node_ep_group_admitted(monkeypatch):
    comm = _build(monkeypatch, "ep:0", [0, 1, 2, 3], nnodes=1)
    assert comm.use_custom_allreduce is True
    assert comm.ca_comm is not None


def test_multi_node_ep_group_rejected(monkeypatch):
    # dp=2, pp=2, tp=2 on two nodes: the EP group of pp stage 0 gathers
    # ranks {0, 1, 4, 5}, and each node holds ranks 0-3 then 4-7.
    comm = _build(monkeypatch, "ep:0", [0, 1, 4, 5], world=8, nnodes=2)
    assert comm.use_custom_allreduce is False
    assert comm.ca_comm is None


def test_rocm_ep_group_not_admitted(monkeypatch):
    # ROCm EP groups keep the TP-only policy, so neither CustomAllreduce
    # nor QuickAllReduce registers IPC buffers for them.
    comm = _build(monkeypatch, "ep:0", [0, 1, 2, 3], cuda=False)
    assert comm.use_custom_allreduce is False
    assert comm.ca_comm is None
    assert comm.qr_comm is None


def test_ep_admission_scoped_to_custom_allreduce(monkeypatch):
    # The symm-mem and FlashInfer envs default to on; the EP admission
    # must still keep those backends off.
    comm = _build(monkeypatch, "ep:0", [0, 1, 2, 3])
    assert comm.use_custom_allreduce is True
    assert comm.use_torch_symm_mem is False
    assert comm.use_flashinfer_allreduce is False
    assert comm.use_flashinfer_pcie_ipc_allreduce is False
    assert comm.use_aiter_allreduce is False
    assert comm.symm_mem_comm is None
    assert comm.fi_ar_comm is None
    assert comm.fi_pcie_ipc_ar_comm is None
    assert comm.aiter_ar_comm is None


def test_batch_invariant_ep_group_not_admitted(monkeypatch):
    # Under batch invariance an EP group keeps upstream's NCCL path, so no
    # backend switch depends on the all-reduce size; TP admission stands.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    comm = _build(monkeypatch, "ep:0", [0, 1, 2, 3])
    assert comm.use_custom_allreduce is False
    assert comm.ca_comm is None
    assert _build(monkeypatch, "tp:0", [0, 1, 2, 3]).ca_comm is not None
