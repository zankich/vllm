# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fixtures for the CPU offload tests."""

from unittest.mock import MagicMock

import pytest

from tests.v1.kv_offload.cpu.helpers import PAGE_SIZE
from vllm.v1.kv_offload.cpu import shared_offload_region as region_module
from vllm.v1.kv_offload.cpu.endpoints import local as endpoint_module
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime


@pytest.fixture(autouse=True)
def _set_spawn_method(monkeypatch):
    # On WSL, NVML is not compatible with fork so vLLM auto-overrides the
    # multiprocessing start method to 'spawn' with a warning. Set it explicitly
    # here so the override is a no-op and the warning is suppressed.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


@pytest.fixture
def host_register(monkeypatch):
    """Mock the platform runtime's host registration with registrations capped
    at seven pages. The same unregister mock backs both pin_mmap_region's
    rollback path and the region's cleanup() on exit from `_region`.
    """
    runtime = MagicMock(spec=DeviceRuntime)
    register = runtime.register_host
    register.return_value = True
    unregister = runtime.unregister_host
    monkeypatch.setattr(endpoint_module, "MAX_HOST_REGISTER_CHUNK_BYTES", 7 * PAGE_SIZE)
    monkeypatch.setattr(endpoint_module, "MIN_HOST_REGISTER_SAVED_BYTES", PAGE_SIZE)
    monkeypatch.setattr(region_module, "_NOOP_REGISTRAR", runtime)
    return register, unregister
