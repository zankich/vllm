# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM80 indexer logits kernels on FP8 queries and keys with FP32 key
scales, ragged and paged, against the FP32 reference, and rows packed
into one CTA bitwise against each row alone."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="needs an SM80-or-newer CUDA GPU",
)

DEVICE = "cuda"


def _paged(blocks: int, block_size: int, record: int, pad: int) -> torch.Tensor:
    """A zeroed uint8 cache `[blocks, block_size, record]` whose pages are
    `pad` bytes longer than their records."""
    raw = torch.zeros(
        blocks, block_size * record + pad, dtype=torch.uint8, device=DEVICE
    )
    return raw[:, : block_size * record].view(blocks, block_size, record)


def _assert_rows_close(got, want, lens, rtol):
    for row in range(want.shape[0]):
        n = int(lens[row])
        if n:
            scale = want[row, :n].abs().max().clamp_min(1e-6)
            assert ((got[row, :n] - want[row, :n]).abs().max() / scale) < rtol


def _fp8_index_key_cache(blocks: int, block_size: int):
    """A paged SM90 FP8 index key cache (each page's E4M3 keys, then their
    FP32 scales) and its keys decoded, `[blocks * block_size, 128]`."""
    cache = _paged(blocks, block_size, 132, 32)
    keys = torch.randn(blocks, block_size, 128, device=DEVICE)
    scales = keys.abs().amax(-1) / 448
    values = (keys / scales[..., None]).to(torch.float8_e4m3fn)
    page = cache.view(blocks, block_size * 132)
    page[:, : block_size * 128] = values.view(torch.uint8).view(blocks, -1)
    page[:, block_size * 128 :] = scales.view(torch.uint8)
    return cache, (values.float() * scales[..., None]).view(-1, 128)


def _pad_heads(q: torch.Tensor, weights: torch.Tensor):
    """FP8 queries `[rows, heads, 128]` and their weights with zero heads
    appended up to a multiple of 16."""
    pad = -q.shape[1] % 16
    padded = torch.nn.functional.pad(q.view(torch.uint8), (0, 0, 0, pad))
    return padded.view(q.dtype), torch.nn.functional.pad(weights, (0, pad))


# 37 rows leave the last group of 16 or 2 rows short.
@pytest.mark.parametrize("heads,group", [(16, 1), (32, 1), (4, 1), (4, 16), (32, 2)])
def test_ragged_logits_fp8(heads, group):
    """Ragged logits of FP8 queries against gathered FP8 keys with FP32
    scales (SM90's index cache rows), against the FP32 reference, and packed
    rows bitwise against each row alone."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mqa_logits

    torch.manual_seed(0)
    rows, keys = 37, 900
    q = torch.randn(rows, heads, 128, device=DEVICE).to(torch.float8_e4m3fn)
    raw = torch.randn(keys, 128, device=DEVICE)
    scales = raw.abs().amax(-1) / 448
    k_values = (raw / scales[:, None]).to(torch.float8_e4m3fn)
    k_scales = scales.view(torch.uint8).view(keys, 4)
    k_rows = k_values.float() * scales[:, None]
    weights = torch.randn(rows, heads, device=DEVICE)
    starts = torch.randint(0, 300, (rows,), device=DEVICE, dtype=torch.int32)
    starts = starts[torch.arange(rows, device=DEVICE) // group * group]
    lengths = torch.randint(0, 600, (rows,), device=DEVICE, dtype=torch.int32)
    ends = (starts + lengths).clamp(max=keys)
    max_len = int((ends - starts).max())
    keys_and_rows = (starts, ends, max_len)
    got = mqa_logits.mqa_logits(
        q, None, k_values, k_scales, weights, *keys_and_rows, group
    )
    if heads == 4 or group > 1:
        padded_q, padded_weights = _pad_heads(q, weights)
        alone = mqa_logits.mqa_logits(
            padded_q, None, k_values, k_scales, padded_weights, *keys_and_rows
        )
        for row in range(rows):
            n = int(ends[row] - starts[row])
            assert torch.equal(got[row, :n], alone[row, :n])
    full = torch.einsum("mh,mhn->mn", weights, torch.relu(q.float() @ k_rows.T))
    want = torch.zeros(rows, max_len, device=DEVICE)
    for row in range(rows):
        want[row, : ends[row] - starts[row]] = full[row, starts[row] : ends[row]]
    _assert_rows_close(got, want, ends - starts, 1e-4)


def test_ragged_logits_write_only_their_rows(monkeypatch):
    """A launch writes nothing past a row's length or past its last row, here
    with memory behind the inputs and the output for the rows that its last
    group of 16 lacks."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mqa_logits

    torch.manual_seed(0)
    rows, group, keys = 37, 16, 900
    q = torch.randn(48, 4, 128, device=DEVICE).to(torch.float8_e4m3fn)
    k_values = torch.randn(keys, 128, device=DEVICE).to(torch.float8_e4m3fn)
    k_scales = torch.ones(keys, device=DEVICE).view(torch.uint8).view(keys, 4)
    weights = torch.randn(48, 4, device=DEVICE)
    starts = torch.zeros(48, device=DEVICE, dtype=torch.int32)
    ends = torch.randint(1, keys, (48,), device=DEVICE, dtype=torch.int32)
    memory = torch.full((48, keys), torch.nan, device=DEVICE)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", lambda shape, **_: memory[: shape[0], : shape[1]])
        mqa_logits.mqa_logits(
            q[:rows],
            None,
            k_values,
            k_scales,
            weights[:rows],
            starts[:rows],
            ends[:rows],
            keys,
            group,
        )
    want = torch.arange(keys, device=DEVICE) < ends[:, None]
    want[rows:] = False
    assert torch.equal(~memory.isnan(), want)


@pytest.mark.parametrize(
    "heads,next_n,group", [(16, 1, 1), (32, 1, 1), (16, 2, 1), (4, 1, 1), (4, 3, 3)]
)
def test_paged_logits_fp8(heads, next_n, group):
    """Paged logits of FP8 queries against SM90's FP8 cache, against the
    FP32 reference, and packed rows bitwise against each row alone."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mqa_logits

    torch.manual_seed(0)
    blocks, block_size, requests = 1200, 64, 4
    cache, keys = _fp8_index_key_cache(blocks, block_size)
    table = torch.randperm(blocks, device=DEVICE, dtype=torch.int32).view(requests, -1)
    rows = requests * next_n
    max_len = table.shape[1] * block_size
    lens = torch.randint(0, max_len + 1, (rows,), device=DEVICE, dtype=torch.int32)
    lens[0] = max_len
    q = torch.randn(rows, heads, 128, device=DEVICE).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, heads, device=DEVICE)
    paged = (lens, table, next_n, max_len)
    got = mqa_logits.paged_mqa_logits(q, None, cache, weights, *paged, group=group)
    if heads == 4:
        padded_q, padded_weights = _pad_heads(q, weights)
        alone = mqa_logits.paged_mqa_logits(
            padded_q, None, cache, padded_weights, *paged
        )
        for row in range(rows):
            n = int(lens[row])
            assert torch.equal(got[row, :n], alone[row, :n])
    want = torch.zeros(rows, max_len, device=DEVICE)
    for row in range(rows):
        n = int(lens[row])
        if n:
            positions = torch.arange(n, device=DEVICE)
            pages = table[row // next_n].long()[positions // block_size]
            k_rows = keys[pages * block_size + positions % block_size]
            want[row, :n] = weights[row] @ torch.relu(q[row].float() @ k_rows.T)
    _assert_rows_close(got, want, lens, 1e-4)
