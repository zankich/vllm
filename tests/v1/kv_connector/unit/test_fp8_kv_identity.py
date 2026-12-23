# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV connector identities name the fp8 format the Triton backend stores."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.kv_connector.unit.utils import (
    as_single_stage,
    create_vllm_config,
    make_kv_cache_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    _get_fp8_dtype,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    AttentionStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    compute_nixl_compatibility_hash,
    get_nixl_compatibility_factors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVQuantMode,
    MLAAttentionSpec,
)

_FP8_DTYPES = ["fp8", "fp8_e4m3", "fp8_e5m2"]


def _platform(sm: int):
    platform = MagicMock()
    platform.is_cuda.return_value = True
    platform.is_xpu.return_value = platform.is_rocm.return_value = False
    platform.has_device_capability.side_effect = lambda cap: sm >= cap
    platform.fp8_dtype.return_value = torch.float8_e4m3fn
    return patch("vllm.v1.attention.backends.triton_attn.current_platform", platform)


def _triton_spec(sm: int) -> AttentionSpec:
    """An fp8 layer's spec from the Triton backend on compute capability `sm`."""
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    with _platform(sm):
        return TritonAttentionBackend.customize_spec(spec)


def _stored_dtype(sm: int, cache_dtype: str) -> torch.dtype:
    with _platform(sm):
        return TritonAttentionImpl(
            num_heads=1,
            head_size=8,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=cache_dtype,
        ).fp8_dtype


def _kv_cache_config(*specs: AttentionSpec) -> KVCacheConfig:
    return as_single_stage(
        KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group([f"layer{i}"], spec) for i, spec in enumerate(specs)
            ],
        )
    )


def _nixl_hash(sm: int, cache_dtype: str) -> str:
    vllm_config = create_vllm_config(cache_dtype=cache_dtype)
    return compute_nixl_compatibility_hash(
        vllm_config,
        "TRITON_ATTN",
        kv_cache_config=_kv_cache_config(_triton_spec(sm)),
    )


@pytest.mark.parametrize("new_dtype", _FP8_DTYPES)
@pytest.mark.parametrize("old_dtype", _FP8_DTYPES)
def test_nixl_hash_names_the_stored_fp8_format(old_dtype, new_dtype):
    # SM89+ stores e4m3 even when fp8_e5m2 is configured.
    assert _stored_dtype(86, old_dtype) == torch.float8_e5m2
    assert _stored_dtype(90, new_dtype) == torch.float8_e4m3fn
    assert _nixl_hash(86, old_dtype) != _nixl_hash(90, new_dtype)
    # SM86 stores one format for every name.
    assert _nixl_hash(86, old_dtype) == _nixl_hash(86, new_dtype)
    # SM89+ keeps the configured name.
    assert _nixl_hash(90, new_dtype) == compute_nixl_compatibility_hash(
        create_vllm_config(cache_dtype=new_dtype), "TRITON_ATTN"
    )


def test_nixl_speculative_factor_names_the_stored_fp8_format():
    vllm_config = create_vllm_config(cache_dtype="fp8")
    speculative = {"kv_cache_dtype": "fp8"}
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata."
        "_get_speculative_compatibility_factors",
        return_value=speculative,
    ):
        factors = get_nixl_compatibility_factors(
            vllm_config,
            "TRITON_ATTN",
            kv_cache_config=_kv_cache_config(_triton_spec(86)),
        )
    assert factors["speculative_config"]["kv_cache_dtype"] == "fp8_stored_as_e5m2"


_FP16_SPEC = AttentionSpec(
    block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16
)
_MLA_SPEC = MLAAttentionSpec(
    block_size=16,
    num_kv_heads=1,
    head_size=8,
    dtype=torch.uint8,
    cache_dtype_str="fp8_ds_mla",
)


@pytest.mark.parametrize(
    ("sm", "cache_dtype", "other_specs", "expected"),
    [
        (86, "fp8", (), "fp8_stored_as_e5m2"),
        (86, "fp8_e4m3", (), "fp8_stored_as_e5m2"),
        (86, "fp8_e5m2", (), "fp8_stored_as_e5m2"),
        (90, "fp8", (), "fp8"),
        (90, "fp8_e4m3", (), "fp8_e4m3"),
        (90, "fp8_e5m2", (), "fp8_e5m2"),
        # A draft model can hold fp8 next to a target of another dtype.
        (86, "float16", (_FP16_SPEC,), "float16+fp8_stored_as_e5m2"),
        (90, "float16", (_FP16_SPEC,), "float16"),
        (86, "fp8", (_MLA_SPEC,), "fp8_ds_mla+fp8_stored_as_e5m2"),
        (90, "fp8", (_MLA_SPEC,), "fp8_ds_mla"),
    ],
)
def test_offloading_dtype_names_the_stored_fp8_format(
    sm, cache_dtype, other_specs, expected
):
    vllm_config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 20},
        cache_dtype=cache_dtype,
    )
    kv_cache_config = _kv_cache_config(*other_specs, _triton_spec(sm))
    assert build_offloading_config(vllm_config, kv_cache_config).model.dtype == expected


def test_stored_dtype_is_the_same_on_every_pipeline_stage():
    whole = _kv_cache_config(_FP16_SPEC, _triton_spec(86))
    stage = _kv_cache_config()
    stage.kv_cache_groups = [g.for_layers({"layer0"}) for g in whole.kv_cache_groups]
    assert whole.stored_cache_dtype("float16") == "float16+fp8_stored_as_e5m2"
    assert stage.stored_cache_dtype("float16") == "float16+fp8_stored_as_e5m2"


def test_mooncake_identities_name_the_stored_fp8_format():
    def signature(spec):
        worker = SimpleNamespace(
            _layer_specs={"layer0": spec},
            kv_cache_config=_kv_cache_config(spec),
            get_group_from_layer_name=lambda name: 0,
        )
        return MooncakeConnectorWorker._spec_signature(worker, "layer0")

    def fingerprint(spec):
        return AttentionStoreLayout.schema_fingerprint((spec,), 1, 1, 16)

    old, new = _triton_spec(86), _triton_spec(90)
    assert "fp8_e5m2" in signature(old)
    assert signature(old) != signature(new)
    assert fingerprint(old) != fingerprint(new)


@pytest.mark.parametrize(
    ("sm", "expected"), [(86, torch.float8_e5m2), (90, torch.float8_e4m3fn)]
)
def test_decode_bench_encodes_the_stored_fp8_format(sm, expected):
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector."
        "current_platform"
    ) as platform:
        platform.fp8_dtype.return_value = torch.float8_e4m3fn
        assert _get_fp8_dtype(_triton_spec(sm), "fp8") is expected
