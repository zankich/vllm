# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile Triton launches for a CUDA architecture without a device."""

from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

SM86_SHARED_MEMORY_BYTES = 101376


@contextmanager
def compile_launches(cap: int) -> Generator[list[Any]]:
    """Compile every Triton launch in the block for SM`cap` instead of running
    it, and collect the compiled kernels. Arguments may be CPU tensors."""
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver
    from triton.runtime.jit import JITFunction

    kernels: list[Any] = []
    run = JITFunction.run

    def compile_only(self, *args, grid, warmup, **kwargs):
        kernels.append(run(self, *args, grid=grid, warmup=True, **kwargs))

    target = SimpleNamespace(
        # Triton caches the target and the compiled kernels per device.
        get_current_device=lambda: f"sm{cap}",
        get_current_stream=lambda device: None,
        get_current_target=lambda: GPUTarget("cuda", cap, 32),
    )
    with (
        patch.object(driver, "_active", target),
        patch.object(JITFunction, "run", compile_only),
    ):
        yield kernels
