# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 E4M3FN encoding and decoding with integer operations, for Triton
kernels below SM89, where Triton has no `float8e4nv`. Both match the SM89+
conversions bit for bit: round to nearest even, no NaN in range."""

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def soft_fp8() -> bool:
    """Whether Triton kernels must encode and decode E4M3 themselves."""
    return current_platform.is_cuda() and not current_platform.has_device_capability(89)


@triton.jit
def e4m3fn_bits(x: tl.tensor) -> tl.tensor:
    """E4M3FN bytes of FP32 `x` (|x| <= 448)."""
    bits = x.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    mag = bits & 0x7FFFFFFF
    # Normals: round the 23-bit mantissa to 3 bits (a carry bumps the
    # exponent), then rebias the exponent from 127 to 7.
    normal = ((mag + 0x7FFFF + ((mag >> 20) & 1)) >> 20) - (120 << 3)
    # Below 2^-6, multiples of 2^-9: the FP32 add rounds a * 2^9 to an integer
    # in the low mantissa bits (8 is the smallest normal, 2^-6).
    scaled = mag.to(tl.float32, bitcast=True) * 512.0 + 8388608.0
    subnormal = scaled.to(tl.uint32, bitcast=True) & 0x7FFFFF
    code = tl.where(mag < 0x3C800000, subnormal, normal)
    return (code | sign).to(tl.uint8)


@triton.jit
def e4m3fn_to_f32(byte: tl.tensor) -> tl.tensor:
    """FP32 value of E4M3FN bytes (exact; 0x7F and 0xFF, NaN, not handled)."""
    b = byte.to(tl.uint32)
    mag = b & 0x7F
    normal = ((mag << 20) + (120 << 23)).to(tl.float32, bitcast=True)
    subnormal = (b & 0x7).to(tl.float32) * 0.001953125
    value = tl.where(mag < 8, subnormal, normal)
    sign = (b & 0x80) << 24
    return (value.to(tl.uint32, bitcast=True) | sign).to(tl.float32, bitcast=True)
