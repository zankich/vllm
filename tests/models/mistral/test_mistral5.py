# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vLLM-native Mistral 5 config, pattern, and weight mapping."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from tests.kernels.triton_compile import SM86_SHARED_MEMORY_BYTES, compile_launches
from vllm.config import (
    CompilationMode,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.models.mistral.common.layer_pattern import (
    blocks_of_sublayers,
    get_mistral5_layer_specs,
    parse_hybrid_layer_pattern,
)
from vllm.models.mistral.mistral5.nvidia.all_reduce_wide_residual import (
    pick_geometry,
)
from vllm.models.mistral.mistral5.nvidia.indexer import packed_hybrid_block_size
from vllm.models.mistral.mistral5.nvidia.model import (
    map_mistral5_weight_name,
    prepare_mistral5_weights,
)
from vllm.models.mistral.mistral5.nvidia.mtp import map_mistral5_mtp_weight_name
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import (
    MistralSparseMQABackend,
)
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.mistral import (
    adapt_config_dict,
    get_mistral5_mtp_config,
)
from vllm.triton_utils import HAS_TRITON

MISTRAL5_FLASH_PATTERN = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM"
    "*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
)

MISTRAL5_NANO_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def _mistral5_flash_params(*, with_vision: bool = True) -> dict:
    sharing = ["off"] * len(MISTRAL5_FLASH_PATTERN)
    for idx, ch in enumerate(MISTRAL5_FLASH_PATTERN):
        if ch == "*":
            sharing[idx] = "full"
    params = {
        "dim": 5632,
        "n_layers": len(MISTRAL5_FLASH_PATTERN),
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "residual_in_fp32": True,
        "unemb_logits_in_fp32": True,
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "hybrid_layer_pattern": MISTRAL5_FLASH_PATTERN,
        "layer_naming_convention": "megatron",
        "nope": "nope",
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
            "num_householder": 3,
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "fp8_indexer_q_amax_floor": 0.0,
            "fp8_indexer_k_amax_floor": 0.0,
            "fp8_kv_cache_scale_floor": 0.0,
            "match_nope": True,
            "ssmax_scaling": False,
            "sharing": ",".join(sharing),
        },
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "quantization": None,
        "converted": {"PackMxfp4RoutedExperts": True},
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
        },
        "mtp": {"n_layers": 1, "depth": 3},
        "max_seq_len": 1048576,
        # Simulate MistralConfigParser's float32 inference from BF16 + F32 scales.
        "dtype": torch.float32,
    }
    if with_vision:
        params["multimodal"] = {
            "encoder_type": "vit_packed_sequence",
            "vision_encoder_args": {
                "hidden_size": 2048,
                "patch_size": 14,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "num_channels": 3,
                "max_image_size": 1540,
                "rope_theta": 10000.0,
            },
            "image_token_id": 10,
            "mm_projector_id": "patch_merge",
            "projector_gelu_tanh_approximate": True,
            "use_mlp_bias": False,
            "add_pre_mm_projector_layer_norm": True,
            "spatial_merge_size": 2,
        }
    return params


def test_mistral5_flash_pattern_parsing():
    layer_types, ffn_types = parse_hybrid_layer_pattern(MISTRAL5_FLASH_PATTERN)
    assert len(layer_types) == 52
    assert layer_types.count("full_attention") == 12
    assert layer_types.count("linear_attention") == 40
    assert ffn_types.count("dense") == 4
    assert ffn_types.count("moe") == 36
    assert ffn_types.count("none") == 12

    sublayer_blocks = blocks_of_sublayers(MISTRAL5_FLASH_PATTERN)
    assert len(sublayer_blocks) == 92
    # Slot 0 (M) + Slot 1 (-) -> block 0; Slot 2 (M) + Slot 3 (-) -> block 1;
    # Slot 4 (M) -> block 2; Slot 5 (*) + Slot 6 (E) -> block 3;
    # Slot 7 (M) + Slot 8 (E) -> block 4.
    assert sublayer_blocks[:9] == [0, 0, 1, 1, 2, 3, 3, 4, 4]


def test_mistral5_flash_config_adaptation_multimodal():
    config = adapt_config_dict(_mistral5_flash_params(with_vision=True), defaults={})
    assert config.architectures == ["Mistral5ForConditionalGeneration"]
    assert config.model_type == "pixtral"
    assert config.head_dtype == "float32"

    text = config.text_config
    assert text.architectures == ["Mistral5ForCausalLM"]
    assert text.model_type == "mistral5"
    assert text.dtype in ("bfloat16", torch.bfloat16)
    assert text.max_position_embeddings == 1048576
    assert text.num_hidden_layers == 52
    assert text.hidden_size == 5632
    assert text.intermediate_size == 22528
    assert text.num_attention_heads == 32
    assert text.num_key_value_heads == 1
    assert text.head_dim == 256
    assert text.num_residual_streams == 3
    assert text.wide_residual_max_forget == pytest.approx(0.1)
    assert text.residual_in_fp32 is True
    assert text.head_dtype == "float32"
    assert text.linear_attention_type == "gdp"
    assert text.linear_num_key_heads == 40
    assert text.linear_num_value_heads == 40
    assert text.linear_key_head_dim == 128
    assert text.linear_value_head_dim == 64
    assert text.linear_num_householder == 3
    assert text.linear_decay_lower_bound == pytest.approx(-20.0)
    assert text.n_routed_experts == 512
    assert text.num_experts_per_tok == 10
    assert text.moe_intermediate_size == 7168
    assert text.moe_latent_size == 1536
    assert text.scoring_func == "sigmoid"
    assert text.router_bias_space == "logit"
    assert text.index_topk == 2048
    assert text.index_n_heads == 8
    assert text.index_head_dim == 128
    assert text.dsa_fp8_kv_cache is True
    assert text.index_topk_pattern.count("F") == 12
    assert text.index_topk_pattern.count("D") == 40

    assert config.quantization_config["quant_method"] == "mistral5"

    vis = config.vision_config
    assert vis.hidden_size == 2048
    assert vis.patch_size == 14
    assert vis.spatial_merge_size == 2
    assert vis.mm_projector_id == "patch_merge"
    assert vis.add_pre_mm_projector_layer_norm is True
    assert vis.projector_gelu_tanh_approximate is True

    specs = get_mistral5_layer_specs(text)
    assert len(specs) == 52
    assert specs[0].is_linear_attention and specs[0].ffn_type == "dense"
    assert specs[2].is_linear_attention and not specs[2].has_ffn
    assert not specs[3].is_linear_attention and specs[3].use_sparse and specs[3].is_moe
    assert specs[4].is_linear_attention and specs[4].is_moe


def test_mistral5_flash_config_adaptation_text_only_and_nano():
    text_cfg = adapt_config_dict(_mistral5_flash_params(with_vision=False), defaults={})
    assert text_cfg.architectures == ["Mistral5ForCausalLM"]
    assert text_cfg.num_hidden_layers == 52

    nano_params = copy.deepcopy(_mistral5_flash_params(with_vision=False))
    nano_params["dim"] = 3072
    nano_params["hidden_dim"] = 12288
    nano_params["n_heads"] = 16
    nano_params["n_layers"] = len(MISTRAL5_NANO_PATTERN)
    nano_params["hybrid_layer_pattern"] = MISTRAL5_NANO_PATTERN
    nano_params["residual_in_fp32"] = False
    nano_params["gdp"]["n_qk_heads"] = 24
    nano_params["gdp"]["n_v_heads"] = 24
    nano_params["gdp"]["decay"]["lower_bound"] = None
    nano_params["dsa"]["n_heads"] = 4
    nano_params["dsa"]["sharing"] = ",".join(
        "full" if ch == "*" else "off" for ch in MISTRAL5_NANO_PATTERN
    )
    nano_params["moe"]["expert_hidden_dim"] = 4096
    nano_params["moe"]["expert_latent_dim"] = 768
    nano_params["moe"]["router_bias_space"] = "score"

    nano_cfg = adapt_config_dict(nano_params, defaults={})
    assert nano_cfg.architectures == ["Mistral5ForCausalLM"]
    assert nano_cfg.num_hidden_layers == 40
    assert nano_cfg.linear_decay_lower_bound is None
    assert nano_cfg.router_bias_space == "score"
    assert nano_cfg.index_topk_pattern.count("F") == 8


def test_mistral5_weight_name_mapping():
    sublayer_blocks = blocks_of_sublayers(MISTRAL5_FLASH_PATTERN)

    cases = {
        "mm_embeddings.tok_embeddings.weight": "model.embed_tokens.weight",
        "norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
        "wide_residual_readout.read_logit": "model.wide_residual_readout.read_logit",
        # Type #0: standalone GDP (slot 0 -> block 0)
        "layers.0.attention_norm.weight": "model.layers.0.input_layernorm.weight",
        "layers.0.attention_connection.reader.read_logit": (
            "model.layers.0.attention_wide_residual.read_logit"
        ),
        "layers.0.attention_connection.writer.write_logit": (
            "model.layers.0.attention_wide_residual.write_logit"
        ),
        "layers.0.attention_connection.writer.discount.retention_logit": (
            "model.layers.0.attention_wide_residual.retention_logit"
        ),
        "layers.0.attention.decay.A_log": "model.layers.0.self_attn.A_log",
        "layers.0.attention.decay.dt_bias": "model.layers.0.self_attn.dt_bias",
        "layers.0.attention.wq.weight": "model.layers.0.self_attn.wq.weight",
        "layers.0.attention.wo.weight": "model.layers.0.self_attn.o_proj.weight",
        # Type #1: standalone dense FFN (slot 1 -> block 0)
        "layers.1.ffn_norm.weight": "model.layers.0.post_attention_layernorm.weight",
        "layers.1.ffn_connection.reader.read_logit": (
            "model.layers.0.ffn_wide_residual.read_logit"
        ),
        "layers.1.ffn.ffn.w1.weight": "model.layers.0.mlp.w1.weight",
        "layers.1.ffn.ffn.w2.qscale_weight": "model.layers.0.mlp.w2.qscale_weight",
        # Type #2: fused DSA + shortcut MoE (slot 5 -> block 3)
        "layers.5.attention.wq.qscale_weight": (
            "model.layers.3.self_attn.wq.qscale_weight"
        ),
        "layers.5.attention.wo.weight": "model.layers.3.self_attn.o_proj.weight",
        "layers.5.attention.indexer.wq_b.weight": (
            "model.layers.3.self_attn.indexer.wq_b.weight"
        ),
        "layers.5.shortcut_moe_pre_norm.weight": (
            "model.layers.3.mlp.shortcut_norm.weight"
        ),
        "layers.5.shortcut_moe_reader.read_logit": (
            "model.layers.3.mlp.shortcut_wide_residual.read_logit"
        ),
        "layers.5.gate.weight": "model.layers.3.mlp.gate.weight",
        "layers.5.router_biases": "model.layers.3.mlp.router_biases",
        "layers.5.routed_expert_down_proj.weight": (
            "model.layers.3.mlp.routed_expert_down_proj.weight"
        ),
        "layers.5.experts.17.w1.weight": "model.layers.3.mlp.experts.17.w1.weight",
        "layers.5.shared_experts.w2.qscale_weight": (
            "model.layers.3.mlp.shared_experts.w2.qscale_weight"
        ),
        # Skipped keys
        "mtp_layers.0.attention.wq.weight": None,
        "mtp_norm.weight": None,
        "mm_embeddings.vision_encoder.patch_conv.weight": None,
    }
    for src, expected in cases.items():
        assert map_mistral5_weight_name(src, sublayer_blocks) == expected


def test_mistral5_dsa_sharing_pattern_and_packed_block_size():
    params = _mistral5_flash_params(with_vision=False)
    pattern = "M-*E*E*E"
    params["hybrid_layer_pattern"] = pattern
    params["n_layers"] = len(pattern)
    # 3 full-attention slots: first owns an indexer ("full"), second shares
    # it ("shared"), third is dense ("off").
    params["dsa"]["sharing"] = ",".join(
        ["off", "off", "full", "off", "shared", "off", "off", "off"]
    )
    cfg = adapt_config_dict(params, defaults={})
    assert cfg.index_topk_pattern == ["D", "F", "S", "D"]

    specs = get_mistral5_layer_specs(cfg)
    assert [(s.mixer_type, s.use_sparse, s.has_indexer) for s in specs] == [
        ("linear_attention", False, False),
        ("full_attention", True, True),
        ("full_attention", True, False),
        ("full_attention", False, False),
    ]

    # Packed hybrid block size must count only the 1 active indexer, not all 3
    # full-attention layers.
    vllm_cfg: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg),
        cache_config=SimpleNamespace(block_size=16),
    )
    all_full_cfg = copy.deepcopy(cfg)
    all_full_cfg.index_topk_pattern = ["D", "F", "F", "F"]
    vllm_all_full: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=all_full_cfg),
        cache_config=SimpleNamespace(block_size=16),
    )
    bs_shared = packed_hybrid_block_size(vllm_cfg, 528, 1 << 20, 16)
    bs_all_full = packed_hybrid_block_size(vllm_all_full, 528, 1 << 20, 16)
    assert bs_shared is not None and bs_all_full is not None
    # Fewer indexers => smaller row_bytes_per_token => larger block_size.
    assert bs_shared > bs_all_full


def test_mistral5_interleaved_is_moe_layer():
    # Interleaved pattern: block 0 dense, block 1 none, block 2 moe,
    # block 3 none, block 4 none, block 5 moe.
    pattern = "M-M*EMM*E"
    for with_vision in (False, True):
        params = _mistral5_flash_params(with_vision=with_vision)
        params["hybrid_layer_pattern"] = pattern
        params["n_layers"] = len(pattern)
        params["dsa"]["sharing"] = None
        cfg = adapt_config_dict(params, defaults={})
        text_cfg = cfg.text_config if with_vision else cfg
        assert text_cfg.ffn_layer_types == [
            "dense",
            "none",
            "moe",
            "none",
            "none",
            "moe",
        ]
        assert [text_cfg.is_moe_layer(i) for i in range(6)] == [
            False,
            False,
            True,
            False,
            False,
            True,
        ]
        # Cumulative MoE count before each layer (mirrors
        # ModelConfig.get_total_num_moe_layers(layer_id)).
        assert [sum(map(text_cfg.is_moe_layer, range(i))) for i in range(7)] == [
            0,
            0,
            0,
            1,
            1,
            1,
            2,
        ]
        # Ensure PreTrainedConfig JSON serialization stays clean.
        assert isinstance(text_cfg.to_json_string(), str)


def test_mistral5_mtp_config_weight_mapping_and_packed_block_size():
    params = _mistral5_flash_params(with_vision=True)
    params["mtp"] = {
        "n_layers": 1,
        "depth": 5,
        "norm_strategy": "megatron",
        "is_moe": True,
        "shortcut_moe": False,
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "fp8_indexer_q_amax_floor": 0.0,
            "fp8_indexer_k_amax_floor": 0.0,
        },
    }
    cfg = adapt_config_dict(params, defaults={})
    text = cfg.text_config
    assert text.mtp_config["depth"] == 5
    assert text.mtp_config["norm_strategy"] == "megatron"

    draft = get_mistral5_mtp_config(text)
    assert draft.model_type == "mistral5_mtp"
    assert draft.architectures == ["Mistral5MTP"]
    assert draft.num_hidden_layers == 1
    assert draft.n_predict == 1
    assert draft.mtp_depth == 5
    assert draft.num_residual_streams == 1
    assert draft.latent_moe_shortcut is False
    assert draft.mtp_norm_strategy == "megatron"
    assert draft.index_topk == 2048
    assert draft.dsa_fp8_kv_cache is True

    # Draft layer weight mapping (target has 52 layers -> offset 52).
    assert (
        map_mistral5_mtp_weight_name("mtp_linear.weight", 52, latent_moe_shortcut=False)
        == "model.eagle_linear.weight"
    )
    assert (
        map_mistral5_mtp_weight_name("mtp_norm_e.weight", 52, latent_moe_shortcut=False)
        == "model.norm_e.weight"
    )
    assert (
        map_mistral5_mtp_weight_name("mtp_norm_h.weight", 52, latent_moe_shortcut=False)
        == "model.norm_h.weight"
    )
    assert (
        map_mistral5_mtp_weight_name("mtp_norm.weight", 52, latent_moe_shortcut=False)
        == "model.norm.weight"
    )
    assert (
        map_mistral5_mtp_weight_name(
            "mtp_layers.0.attention.wo.weight", 52, latent_moe_shortcut=False
        )
        == "model.layers.52.self_attn.o_proj.weight"
    )
    assert (
        map_mistral5_mtp_weight_name(
            "mtp_layers.0.feed_forward.w1.weight", 52, latent_moe_shortcut=False
        )
        == "model.layers.52.mlp.w1.weight"
    )
    assert (
        map_mistral5_mtp_weight_name(
            "layers.0.attention.wq.weight", 52, latent_moe_shortcut=False
        )
        is None
    )
    with pytest.raises(ValueError, match="shortcut_moe"):
        map_mistral5_mtp_weight_name(
            "mtp_layers.0.shortcut_moe_pre_norm.weight",
            52,
            latent_moe_shortcut=False,
        )

    # Adding an MTP draft layer increases row_bytes_per_token, reducing block size.
    vllm_no_mtp: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=None,
    )
    vllm_with_mtp: Any = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft)
        ),
    )
    bs_no_mtp = packed_hybrid_block_size(vllm_no_mtp, 528, 1 << 21, 64)
    bs_with_mtp = packed_hybrid_block_size(vllm_with_mtp, 528, 1 << 21, 64)
    assert bs_no_mtp is not None and bs_with_mtp is not None
    assert bs_with_mtp < bs_no_mtp


def test_mistral5_kv_connector_and_ar_wide_geometry():
    assert MistralSparseMQABackend.supports_kv_connector() is True
    for hidden_size in (3072, 5632):
        for num_tokens in (1, 16, 48, 128):
            _, cs, th = pick_geometry(hidden_size, num_tokens)
            assert cs in (1, 2, 4, 8)
            assert 32 <= th <= 1024 and th % 32 == 0


def test_mistral5_fused_ar_wide_residual_needs_symmetric_memory(
    monkeypatch: pytest.MonkeyPatch,
):
    """TP ranks without a shared symmetric-memory fabric (e.g. multi-node over
    RoCE) keep the unfused path instead of rendezvousing across nodes."""
    from vllm.distributed.device_communicators.nvlink_fabric import (
        SymmetricMemoryTopology,
    )
    from vllm.models.mistral.mistral5.nvidia import all_reduce_wide_residual as fused

    group = SimpleNamespace(world_size=4, device_group=object(), cpu_group=object())
    monkeypatch.setattr(fused, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(fused, "get_tp_group", lambda: group)
    monkeypatch.setattr(fused, "get_dcp_world_size_and_rank", lambda: (1, 0))
    monkeypatch.setattr(
        fused, "is_fused_allreduce_wide_residual_enabled", lambda *a, **k: True
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    classified = []

    def topology(cpu_group):
        classified.append(cpu_group)
        return SymmetricMemoryTopology.UNSUPPORTED

    monkeypatch.setattr(fused, "get_symmetric_memory_topology", topology)
    monkeypatch.setattr(fused, "_WORKSPACE_CACHE", {})

    assert fused._get_or_create_workspace(5632, 3) is None
    # Later steps reuse the decision without another collective.
    assert fused._get_or_create_workspace(5632, 3) is None
    assert classified == [group.cpu_group]


# Model-variant coverage: behavior that differs between Mistral 5 nano and flash, and
# vLLM-native helper plumbing.


def _mistral5_nano_params(*, with_vision: bool = True) -> dict:
    params = copy.deepcopy(_mistral5_flash_params(with_vision=with_vision))
    params.update(
        dim=3072,
        hidden_dim=12288,
        n_heads=16,
        n_layers=len(MISTRAL5_NANO_PATTERN),
        hybrid_layer_pattern=MISTRAL5_NANO_PATTERN,
        residual_in_fp32=False,
        quantization={"qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK"},
    )
    params["gdp"].update(n_qk_heads=24, n_v_heads=24)
    params["gdp"]["decay"]["lower_bound"] = None
    params["dsa"]["n_heads"] = 4
    params["dsa"]["sharing"] = ",".join(
        "full" if ch == "*" else "off" for ch in MISTRAL5_NANO_PATTERN
    )
    params["moe"].update(
        expert_hidden_dim=4096, expert_latent_dim=768, router_bias_space="score"
    )
    return params


MISTRAL5_SIZES = {
    "nano": (_mistral5_nano_params, None, False),
    "flash": (_mistral5_flash_params, -20.0, True),
}


@pytest.mark.parametrize("size", list(MISTRAL5_SIZES))
def test_mistral5_size_specific_config(size: str):
    make_params, lower_bound, residual_in_fp32 = MISTRAL5_SIZES[size]
    text = adapt_config_dict(make_params(with_vision=False), defaults={})
    assert text.architectures == ["Mistral5ForCausalLM"]
    assert text.linear_decay_lower_bound == lower_bound
    assert text.residual_in_fp32 is residual_in_fp32


@pytest.mark.parametrize("size", list(MISTRAL5_SIZES))
def test_mistral5_vision_config_builds_pixtral_encoder_args(size: str):
    """Upstream Pixtral's VisionEncoderArgs needs image_size and image_token_id,
    which Mistral 5 keeps as `max_image_size` and next to the encoder args."""
    from dataclasses import fields

    from vllm.model_executor.models.pixtral import VisionEncoderArgs

    config = adapt_config_dict(MISTRAL5_SIZES[size][0](with_vision=True), defaults={})
    names = {f.name for f in fields(VisionEncoderArgs)}
    vision_args = VisionEncoderArgs(
        **{k: v for k, v in config.vision_config.to_dict().items() if k in names}
    )
    assert vision_args.image_size == 1540
    assert vision_args.image_token_id == 10
    assert vision_args.spatial_merge_size == 2
    assert vision_args.adapter_bias is False


@pytest.mark.parametrize("size", list(MISTRAL5_SIZES))
@pytest.mark.parametrize("fp8_indexer", [True, False])
def test_mistral5_indexer_prefill_buffer_size(size: str, fp8_indexer: bool):
    from vllm.models.mistral.mistral5.nvidia.indexer import (
        _max_prefill_buffer_size,
        indexer_cache_row,
    )

    params = MISTRAL5_SIZES[size][0](with_vision=False)
    params["dsa"]["fp8_indexer"] = fp8_indexer
    text = adapt_config_dict(params, defaults={})
    head_dim, dtype = indexer_cache_row(text)
    assert (head_dim, dtype) == (
        (132, torch.uint8) if fp8_indexer else (128, torch.bfloat16)
    )

    def vllm_config(hf_text_config: Any) -> SimpleNamespace:
        return SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=65536, hf_text_config=hf_text_config
            ),
            attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=5),
        )

    # Mistral 5 has no MLA latent: it uses DeepSeek-V3.2's sizing.
    assert _max_prefill_buffer_size(vllm_config(text), head_dim, dtype) == (
        65536 * (576 * 2 // 132) * 5
    )
    # With an MLA latent, the budget is counted in entries of the cache row and
    # always holds at least one full-length request.
    mla = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    entry_bytes = head_dim * dtype.itemsize
    expected = 65536 * max(1, (576 * 2 // entry_bytes) * 5)
    assert _max_prefill_buffer_size(vllm_config(mla), head_dim, dtype) == expected
    tiny = SimpleNamespace(kv_lora_rank=1, qk_rope_head_dim=1)
    assert _max_prefill_buffer_size(vllm_config(tiny), head_dim, dtype) == 65536


@pytest.mark.parametrize("decay_lower_bound", [None, -20.0])
@pytest.mark.parametrize("cake_has_lower_bound", [True, False])
def test_mistral5_cake_gdp_gating_on_decay_lower_bound(
    monkeypatch: pytest.MonkeyPatch,
    decay_lower_bound: float | None,
    cake_has_lower_bound: bool,
):
    """Released FlashInfer's Cake GDP kernel cannot clamp the log decay: flash's
    layers (lower bound -20) must leave those windows to FLA, nano's may use it."""
    from vllm.models.mistral.mistral5.nvidia import gdp

    monkeypatch.setattr(gdp, "_HAS_CAKE_GDP", True)
    monkeypatch.setattr(gdp, "_CAKE_HAS_DECAY_LOWER_BOUND", cake_has_lower_bound)
    monkeypatch.setattr(gdp, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(gdp, "is_cake_gdp_supported", lambda *args: True, raising=False)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    layer = SimpleNamespace(
        get_state_dtype=lambda: (torch.bfloat16, torch.float32),
        decay_lower_bound=decay_lower_bound,
        head_k_dim=128,
        head_v_dim=64,
        local_k_heads=10,
        local_v_heads=10,
        num_householder=3,
    )
    supported = gdp.MistralGDPAttention._cake_supports_windows(layer, 4)
    assert supported == (decay_lower_bound is None or cake_has_lower_bound)


@pytest.mark.parametrize("decay_lower_bound", [None, -20.0])
def test_mistral5_cake_gdp_call_passes_decay_lower_bound_only_when_set(
    monkeypatch: pytest.MonkeyPatch, decay_lower_bound: float | None
):
    from vllm.models.mistral.mistral5.nvidia import gdp

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        gdp,
        "cake_gated_delta_product_mtp",
        lambda *args, **kwargs: calls.append(kwargs),
        raising=False,
    )
    tokens, heads, householder = 2, 4, 3
    gdp.gated_delta_net_decode_fp32_state(
        q=torch.zeros(tokens, heads, 128),
        k=torch.zeros(tokens, heads, householder, 128),
        v=torch.zeros(tokens, heads, householder, 64),
        decay=torch.zeros(tokens, heads),
        beta_logits=torch.zeros(tokens, heads, householder),
        a_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads),
        decay_lower_bound=decay_lower_bound,
        ssm_state=torch.zeros(4, heads, 64, 128),
        state_indices=torch.tensor([[0], [1]]),
        num_accepted_tokens=None,
        output=torch.zeros(tokens, heads, 64),
    )
    assert len(calls) == 1
    if decay_lower_bound is None:
        assert "decay_lower_bound" not in calls[0]
    else:
        assert calls[0]["decay_lower_bound"] == decay_lower_bound


def test_mistral5_sparse_mqa_sm100_kernel_selection():
    """Selects vLLM's FlashMLA sparse-MQA kernels when this build has them, else
    None (the Triton kernels)."""
    from vllm.models.mistral.mistral5.nvidia import sparse_mqa

    sparse_mqa._sm100_sparse_mqa_kernels.cache_clear()
    try:
        kernels = sparse_mqa._sm100_sparse_mqa_kernels()
        has_flashmla = False
        try:
            import vllm._flashmla_C  # noqa: F401

            has_flashmla = hasattr(torch.ops._flashmla_C, "sparse_mqa_prefill_fwd")
        except ImportError:
            pass
        if has_flashmla:
            assert kernels is not None and all(callable(k) for k in kernels)
            assert [k.__name__ for k in kernels] == list(
                sparse_mqa._SPARSE_MQA_KERNEL_NAMES
            )
        else:
            assert kernels is None
    finally:
        sparse_mqa._sm100_sparse_mqa_kernels.cache_clear()


def test_mistral5_clamped_relu2_moe_activation_plumbing():
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )

    activation = MoEActivation.CLAMPED_RELU2_NO_MUL
    assert MoEActivation(activation.value) is activation
    assert not activation.is_gated
    moe_config = SimpleNamespace(
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        activation_clamped_relu2_limit=16.0,
    )
    quant_config = SimpleNamespace(
        gemm1_clamp_limit=None, gemm1_alpha=None, gemm1_beta=None
    )
    config = ApplyMoEActivationConfig.from_configs(moe_config, quant_config)
    assert config.activation_clamped_relu2_limit == 16.0


def test_mistral5_clamped_relu2_flashinfer_activation_type():
    pytest.importorskip("flashinfer")
    from flashinfer.fused_moe.core import ActivationType

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_type,
    )

    if not hasattr(ActivationType, "ClampedRelu2"):
        with pytest.raises(ValueError, match="ClampedRelu2"):
            activation_to_flashinfer_type(MoEActivation.CLAMPED_RELU2_NO_MUL)
        return
    assert (
        activation_to_flashinfer_type(MoEActivation.CLAMPED_RELU2_NO_MUL)
        == ActivationType.ClampedRelu2
    )


@pytest.mark.parametrize(
    ("version", "safe"),
    [("0.7.6.post1", False), ("0.7.7", True), ("0.8.0rc1", True)],
)
def test_mistral5_swap_ab_moe_pdl_gated_on_flashinfer_version(version: str, safe: bool):
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_mxfp4_moe import (  # noqa: E501
        swap_ab_pdl_is_safe,
    )

    assert swap_ab_pdl_is_safe(version) is safe


@pytest.mark.parametrize(
    "device_name", ["NVIDIA_B300_SXM6_AC", "NVIDIA_GB300", "NVIDIA_H200"]
)
def test_mistral5_moe_tactics_are_shared_by_board_variants(
    monkeypatch: pytest.MonkeyPatch, device_name: str
):
    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_tactics as tactics,
    )

    monkeypatch.setattr(tactics, "get_device_name_as_file_name", lambda: device_name)
    for hidden, intermediate in ((768, 4096), (768, 2048), (1536, 1792)):
        name = tactics.tactics_file_name("w4a8", 512, 10, hidden, intermediate)
        assert (tactics.load_tactics(name) is not None) == ("B300" in device_name)


def test_moe_tactic_tables_leave_out_hanging_tactics():
    """In FlashInfer < 0.7.8 their FC1 can wait forever (flashinfer#10950)."""
    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_tactics as tactics,
    )

    hanging = [
        (path.name, bucket)
        for path in tactics.CONFIGS_DIR.glob("*.json")
        for bucket, (route_tile, (_, cluster, _), _, k_steps, _) in (
            tactics.load_tactics(path.name).items()
        )
        if route_tile == 16 and cluster == (2, 1) and k_steps[0] == 4
    ]
    assert not hanging


@pytest.mark.parametrize("max_seq_len", [335872, 1048576])
def test_mistral5_max_position_embeddings_from_max_seq_len(max_seq_len: int):
    """Real Mistral 5 params.json has `max_seq_len` but no `max_position_embeddings`;
    the derived max length must follow `max_seq_len`, not the generic 128000."""
    params = _mistral5_nano_params(with_vision=False)
    params["max_seq_len"] = max_seq_len
    params.pop("max_position_embeddings", None)
    text = adapt_config_dict(params, defaults={})
    assert text.max_position_embeddings == max_seq_len


def test_mistral5_cudnn_gdp_prefill_casts_beta_logits_to_fp32(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify cuDNN GDP prefill casts BF16 beta_logits to FP32 before the kernel."""
    from vllm.models.mistral.mistral5.nvidia import gdp

    captured: dict[str, torch.Tensor] = {}

    def fake_run_gdp_fwd(q, k, v, decay, beta_logits, cu_seqlens, n_hh, **kwargs):
        del k, v, decay, cu_seqlens, n_hh, kwargs
        captured["beta_logits"] = beta_logits
        return (torch.zeros_like(q),)

    monkeypatch.setattr(
        gdp,
        "cudnn_gdp",
        SimpleNamespace(fprop_cache={}, run_gdp_fwd=fake_run_gdp_fwd),
        raising=False,
    )
    monkeypatch.setattr(gdp, "_GDP_IN_POOL_GRAPHS", {})

    tokens, heads, n_hh, dim = 4, 2, 2, 8
    q = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16)
    k = torch.zeros(tokens, heads, n_hh, dim, dtype=torch.bfloat16)
    v = torch.zeros(tokens, heads, n_hh, dim, dtype=torch.bfloat16)
    decay = torch.zeros(tokens, heads, dtype=torch.bfloat16)
    beta_logits = torch.full((tokens, heads, n_hh), 7.0, dtype=torch.bfloat16)
    a_log = torch.zeros(heads, dtype=torch.float32)
    dt_bias = torch.zeros(heads, dtype=torch.float32)
    ssm_state = torch.zeros(2, heads, dim, dim, dtype=torch.float32)
    state_indices = torch.tensor([0], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32)

    gdp.gated_delta_net_prefill_cudnn_in_pool(
        q,
        k,
        v,
        decay,
        beta_logits,
        a_log,
        dt_bias,
        None,
        ssm_state,
        state_indices,
        cu_seqlens,
    )
    assert captured["beta_logits"].dtype == torch.float32
    assert captured["beta_logits"].shape == (tokens, n_hh, heads)
    assert captured["beta_logits"].is_contiguous()


def test_mistral5_sigmoid_bias_routing_resolves_padding_mask(
    monkeypatch: pytest.MonkeyPatch,
):
    """CUDA-graph padding rows from get_moe_padding_mask must route to -1 / 0."""
    from vllm.models.mistral.mistral5.nvidia import moe

    padding = torch.tensor([False, True, False, True])
    monkeypatch.setattr(moe, "get_moe_padding_mask", lambda n: padding[:n])

    gating = torch.randn(4, 16, dtype=torch.bfloat16)
    bias = torch.zeros(16, dtype=torch.float32)
    topk_weights, topk_ids = moe.sigmoid_bias_routing(
        hidden_states=torch.empty(0),
        gating_output=gating,
        topk=4,
        renormalize=True,
        router_biases=bias,
        routed_scale=1.0,
        bias_space="score",
    )
    assert torch.all(topk_ids[padding] == -1)
    assert torch.all(topk_weights[padding] == 0.0)
    assert torch.all(topk_ids[~padding] >= 0)
    assert torch.allclose(topk_weights[~padding].sum(dim=-1), torch.ones(2), atol=1e-5)


def test_mistral5_blackwell_vit_defaults_to_torch_sdpa(monkeypatch: pytest.MonkeyPatch):
    """Blackwell Mistral 5 multimodal defaults mm_encoder_attn_backend to TORCH_SDPA
    without clobbering an explicit user choice or changing non-Blackwell GPUs."""
    from vllm.model_executor.models import config as models_config
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    def _make_vllm_config(mm_backend):
        text_cfg = SimpleNamespace(index_topk=None)
        mm_cfg = SimpleNamespace(mm_encoder_attn_backend=mm_backend)
        model_cfg = SimpleNamespace(
            hf_text_config=text_cfg,
            multimodal_config=mm_cfg,
            quantization=None,
        )
        return SimpleNamespace(
            model_config=model_cfg,
            quant_config=None,
            cache_config=SimpleNamespace(
                cache_dtype="auto", user_specified_block_size=False, block_size=16
            ),
            kernel_config=SimpleNamespace(enable_flashinfer_autotune=False),
            compilation_config=SimpleNamespace(_attention_ops=[], splitting_ops=[]),
        )

    monkeypatch.setattr(
        models_config.HybridAttentionMambaModelConfig,
        "verify_and_update_config",
        staticmethod(lambda _cfg: None),
    )

    monkeypatch.setattr(models_config.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        models_config.current_platform,
        "is_device_capability_family",
        lambda fam: fam == 100,
    )
    cfg = _make_vllm_config(None)
    models_config.Mistral5ForCausalLMConfig.verify_and_update_config(cfg)
    assert (
        cfg.model_config.multimodal_config.mm_encoder_attn_backend
        == AttentionBackendEnum.TORCH_SDPA
    )

    explicit = _make_vllm_config(AttentionBackendEnum.FLASH_ATTN)
    models_config.Mistral5ForCausalLMConfig.verify_and_update_config(explicit)
    assert (
        explicit.model_config.multimodal_config.mm_encoder_attn_backend
        == AttentionBackendEnum.FLASH_ATTN
    )

    monkeypatch.setattr(
        models_config.current_platform,
        "is_device_capability_family",
        lambda _fam: False,
    )
    hopper = _make_vllm_config(None)
    models_config.Mistral5ForCausalLMConfig.verify_and_update_config(hopper)
    assert hopper.model_config.multimodal_config.mm_encoder_attn_backend is None


def test_mistral5_humming_clamped_relu2_activation():
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )
    from vllm.model_executor.layers.quantization.utils.humming.activation import (
        get_humming_activation,
    )

    with pytest.raises(ValueError, match="activation_clamped_relu2_limit"):
        get_humming_activation(MoEActivation.CLAMPED_RELU2_NO_MUL)

    act = get_humming_activation(
        MoEActivation.CLAMPED_RELU2_NO_MUL,
        ApplyMoEActivationConfig(activation_clamped_relu2_limit=16.0),
    )
    assert act["activation_type"] == "unary"
    assert "__float2bfloat16_rn((16.0f) * tanhf(a / (16.0f)))" in act["activation_impl"]


def test_mistral5_mtp_propagates_target_max_model_len(monkeypatch: pytest.MonkeyPatch):
    from vllm.models.mistral.mistral5.nvidia import mtp as mtp_mod
    from vllm.models.mistral.mistral5.nvidia.indexer import (
        _max_prefill_buffer_size,
    )
    from vllm.models.mistral.mistral5.nvidia.sparse_mqa import (
        _prefill_workspace_rows,
    )

    draft_hf = SimpleNamespace(
        vocab_size=131072,
        hidden_size=256,
        softmax_tanh_gating=None,
    )
    draft_hf.get_text_config = lambda: draft_hf

    target_model_config = SimpleNamespace(
        max_model_len=1_048_576,
        get_total_num_hidden_layers=lambda: 40,
    )
    draft_model_config = SimpleNamespace(
        max_model_len=128_000,
        hf_config=draft_hf,
        hf_text_config=draft_hf,
    )
    vllm_config = SimpleNamespace(
        model_config=target_model_config,
        quant_config=None,
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=2),
        speculative_config=SimpleNamespace(
            draft_model_config=draft_model_config,
            draft_load_config=None,
        ),
        load_config=SimpleNamespace(load_format="auto"),
    )

    observed: dict[str, int] = {}

    class _DummyMTPModel(torch.nn.Module):
        def __init__(self, *, vllm_config: Any, **_kwargs: Any) -> None:
            super().__init__()
            observed["max_model_len"] = vllm_config.model_config.max_model_len
            observed["workspace_rows"] = _prefill_workspace_rows(vllm_config)
            observed["indexer_buf"] = _max_prefill_buffer_size(
                vllm_config, 132, torch.uint8
            )

    monkeypatch.setattr(mtp_mod, "Mistral5MTPModel", _DummyMTPModel)
    monkeypatch.setattr(mtp_mod, "get_draft_quant_config", lambda _cfg: None)
    monkeypatch.setattr(
        mtp_mod, "ParallelLMHead", lambda *_a, **_kw: torch.nn.Identity()
    )
    monkeypatch.setattr(
        mtp_mod, "LogitsProcessor", lambda *_a, **_kw: torch.nn.Identity()
    )

    mtp_mod.Mistral5MTP(vllm_config=vllm_config)  # type: ignore[arg-type]

    assert observed["max_model_len"] == 1_048_576
    assert observed["workspace_rows"] == 1_048_576 * 2
    assert observed["indexer_buf"] == 1_048_576 * (576 * 2 // 132) * 2
    assert vllm_config.model_config is target_model_config
    assert draft_model_config.max_model_len == 128_000


def _mistral5_tiny_params(*, with_vision: bool) -> dict:
    """Nano cut down to one GDP block and a dense FFN, so it builds on CPU. The
    vocabulary is not a multiple of the head's padding, so the head has padding
    rows. The draft has two layers and a BF16 indexer, as the FP8 one needs
    128-wide heads."""
    params = _mistral5_nano_params(with_vision=with_vision)
    params.update(
        dim=64,
        vocab_size=500,
        n_layers=2,
        hybrid_layer_pattern="M-",
        quantization=None,
        max_seq_len=4096,
        max_position_embeddings=4096,
        dtype="bfloat16",
    )
    params["dsa"]["sharing"] = "off,off"
    params["mtp"]["n_layers"] = 2
    params["mtp"]["dsa"] = {
        "topk": 16,
        "n_heads": 2,
        "head_dim": 16,
        "fp8_indexer": False,
    }
    if with_vision:
        params["multimodal"]["vision_encoder_args"].update(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    return params


def _mistral5_tiny_vllm_config(tmp_path: Path, *, with_vision: bool) -> VllmConfig:
    params = _mistral5_tiny_params(with_vision=with_vision)
    (tmp_path / "params.json").write_text(json.dumps(params), encoding="utf-8")
    model_config = ModelConfig(
        model=str(tmp_path), config_format="mistral", skip_tokenizer_init=True
    )
    return create_test_vllm_config(
        model_config=model_config,
        speculative_config=SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1,
            target_model_config=model_config,
            target_parallel_config=ParallelConfig(),
        ),
    )


def _seed_head_and_hidden_states(
    lm_head: torch.nn.Module, num_rows: int
) -> torch.Tensor:
    """Fill the head, which construction leaves uninitialized, and its inputs."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        lm_head.weight.normal_(generator=generator)
    hidden_states = torch.randn(num_rows, lm_head.weight.shape[1], generator=generator)
    return hidden_states.to(torch.bfloat16)


@pytest.fixture
def workspace():
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    init_workspace_manager(torch.device(current_platform.device_type))
    yield
    reset_workspace_manager()


def test_mistral5_mtp_local_argmax_picks_the_greedy_draft_token(
    tmp_path: Path, dist_init, workspace
):
    """`use_local_argmax_reduction` drafts through `get_top_tokens`, which must
    select the token a greedy draft takes from `compute_logits`."""
    from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTP

    vllm_config = _mistral5_tiny_vllm_config(tmp_path, with_vision=False)
    with set_current_vllm_config(vllm_config):
        draft = Mistral5MTP(vllm_config=vllm_config)
    hidden_states = _seed_head_and_hidden_states(draft.lm_head, num_rows=8)

    greedy = draft.compute_logits(hidden_states).argmax(dim=-1)
    assert torch.equal(draft.get_top_tokens(hidden_states), greedy)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_mistral5_mtp_prefill_finishes_only_the_sampled_rows(
    tmp_path: Path, dist_init, workspace
):
    """The speculator samples a draft prefill at its last-token rows. Once the
    attention has taken every row, a step of at least twice those rows runs the
    output projection and the FFN on them alone and returns there what a
    forward of every row does. A smaller step, as a draft decode step is, keeps
    every row."""
    from vllm.forward_context import set_forward_context
    from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTP

    vllm_config = _mistral5_tiny_vllm_config(tmp_path, with_vision=False)
    with set_current_vllm_config(vllm_config):
        draft = Mistral5MTP(vllm_config=vllm_config).to("cuda", torch.bfloat16)
    layer = list(draft.model.layers.values())[-1]
    torch.manual_seed(0)
    with torch.no_grad():
        for param in draft.parameters():
            param.normal_(std=0.1)
        # A GEMM rounds a row differently at another batch size. With one
        # weight per output its sums are exact, so the rows compare exactly.
        for linear in (layer.self_attn.o_proj, layer.mlp.w1, layer.mlp.w2):
            linear.weight.mul_(torch.eye(*linear.weight.shape, device="cuda"))
    rows = torch.tensor([7, 2, 8, 0, 0], device="cuda")
    num_tokens, hidden_size = 2 * len(rows), draft.config.hidden_size
    input_ids = torch.randint(draft.config.vocab_size, (num_tokens,), device="cuda")
    positions = torch.arange(num_tokens, device="cuda")
    hidden_states = torch.randn(
        num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16
    )

    @torch.inference_mode()
    def forward(n: int) -> torch.Tensor:
        with set_forward_context(None, vllm_config, num_tokens=n):
            return draft(input_ids[:n], positions[:n], hidden_states[:n])

    # Without attention metadata the attention returns zeros, which would hide
    # its row pick: give each row its own output.
    layer.self_attn.attn.register_forward_hook(
        lambda _, __, out: out.copy_(torch.arange(out.numel()).view_as(out).sin())
    )
    want = forward(num_tokens)
    seen: list[int] = []
    for module in (layer.self_attn.o_proj, layer.mlp):
        module.register_forward_pre_hook(lambda _, args: seen.append(len(args[0])))
    draft.model.set_prefill_rows(rows)

    got = forward(num_tokens)
    assert seen == [len(rows)] * 2
    torch.testing.assert_close(got[rows], want[rows], rtol=0, atol=0)

    seen.clear()
    forward(num_tokens - 1)
    assert seen == [num_tokens - 1] * 2


@pytest.mark.parametrize(
    "section, field, value",
    [
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "data_parallel_size", 2),
        ("compilation_config", "mode", CompilationMode.VLLM_COMPILE),
    ],
    ids=["pcp", "dp", "compile"],
)
def test_mistral5_mtp_declines_prefill_rows_under_pcp_dp_and_compile(
    tmp_path: Path, dist_init, workspace, section: str, field: str, value: Any
):
    """PCP shards a draft prefill away from the speculator's rows, the MoE
    exchange across DP ranks is sized by the step's rows and a torch.compile
    trace keeps one branch for every step size, so the draft takes the rows
    under none of them."""
    from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTP

    rows = torch.zeros(4, dtype=torch.int64)

    def takes_rows(changed: bool) -> bool:
        vllm_config = _mistral5_tiny_vllm_config(tmp_path, with_vision=False)
        vllm_config.compilation_config.mode = CompilationMode.NONE
        if changed:
            setattr(getattr(vllm_config, section), field, value)
        with set_current_vllm_config(vllm_config):
            draft = Mistral5MTP(vllm_config=vllm_config)
        draft.model.set_prefill_rows(rows)
        return draft.model.prefill_rows is rows

    assert takes_rows(changed=False)
    assert not takes_rows(changed=True)


@pytest.mark.parametrize("with_vision", [False, True], ids=["text", "pixtral"])
def test_mistral5_compute_logits_local_is_the_rank_vocab_shard(
    tmp_path: Path, dist_init, with_vision: bool
):
    """Batch-sharded sampling reads `compute_logits_local` from the served
    model. On one rank the shard is the whole vocabulary with the head's
    padding, which `compute_logits` drops."""
    from vllm.model_executor.model_loader.utils import initialize_model

    vllm_config = _mistral5_tiny_vllm_config(tmp_path, with_vision=with_vision)
    with set_current_vllm_config(vllm_config):
        model = initialize_model(vllm_config)
    lm_head = (model.language_model if with_vision else model).lm_head
    hidden_states = _seed_head_and_hidden_states(lm_head, num_rows=4)

    local = model.compute_logits_local(hidden_states)
    logits = model.compute_logits(hidden_states)
    vocab_size = logits.shape[-1]
    assert local.shape[-1] == lm_head.num_embeddings_per_partition > vocab_size
    assert torch.equal(local[:, :vocab_size], logits)


@pytest.mark.parametrize(
    ("make_params", "mxfp8_linears"),
    [(_mistral5_nano_params, True), (_mistral5_flash_params, False)],
)
def test_mistral5_quantization_config(make_params: Any, mxfp8_linears: bool):
    """Nano stores scales for its linears; Flash quantizes the experts only."""
    quant_cfg = adapt_config_dict(make_params(), defaults={}).quantization_config
    assert get_quantization_config(quant_cfg["quant_method"]) is Mistral5QuantConfig
    config = Mistral5QuantConfig.from_config(quant_cfg)
    assert config.mxfp8_linears is mxfp8_linears

    unpacked = {**_mistral5_nano_params(), "converted": None}
    with pytest.raises(ValueError, match="packed MXFP4"):
        adapt_config_dict(unpacked, defaults={})


def test_prepare_mistral5_weights_pairs_weights_with_scales():
    class _DummyLinear(LinearBase):
        def __init__(self, dtype: torch.dtype) -> None:
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(
                torch.empty(64, 128, dtype=dtype), requires_grad=False
            )

    root = torch.nn.Module()
    root.qkv_proj = _DummyLinear(torch.float8_e4m3fn)
    root.bf16_proj = _DummyLinear(torch.bfloat16)
    packed = {"qkv_proj": ["wq", "wk"]}

    torch.manual_seed(1)
    weight = torch.randn(64, 128, dtype=torch.bfloat16) * 0.5
    scale = torch.pow(2.0, torch.randint(-6, 4, (64, 4)).float())
    # Either tensor of a pair may come first.
    stream = [
        ("wq.weight", weight),
        ("wk.qscale_weight", scale),
        ("bf16_proj.weight", weight),
        ("wk.weight", weight),
        ("wq.qscale_weight", scale),
    ]
    out = dict(prepare_mistral5_weights(root, packed, stream, lambda n: n))
    assert out.pop("bf16_proj.weight") is weight
    assert set(out) == {
        f"{name}.{leaf}" for name in ("wq", "wk") for leaf in ("weight", "weight_scale")
    }
    for name in ("wq", "wk"):
        values, exponents = out[f"{name}.weight"], out[f"{name}.weight_scale"]
        assert torch.equal(exponents.cpu(), (scale.log2() + 127).to(torch.uint8))
        restored = values.cpu().float().view(64, 4, 32) * scale[..., None]
        torch.testing.assert_close(
            restored.view_as(weight), weight.float(), atol=0.15, rtol=0.15
        )

    with pytest.raises(AssertionError, match="wq"):
        dict(prepare_mistral5_weights(root, packed, stream[:1], lambda n: n))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
@pytest.mark.parametrize(
    ("capability", "backend"),
    [
        ((8, 6), "MARLIN"),
        ((9, 0), "HUMMING"),
        ((10, 3), "FLASHINFER_CUTEDSL_MXFP4_MXFP8"),
    ],
)
def test_mistral5_mxfp4_experts_backend(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int], backend: str
):
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_deepseek_v4_mxfp4_moe_backend,
    )
    from vllm.platforms.interface import DeviceCapability

    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        lambda *args, **kwargs: DeviceCapability(*capability),
    )
    moe_config = make_dummy_moe_config(activation=MoEActivation.CLAMPED_RELU2_NO_MUL)
    assert select_deepseek_v4_mxfp4_moe_backend(moe_config)[0].value == backend


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="needs an SM80-or-newer CUDA GPU",
)
def test_mistral5_indexer_q_quant_matches_torch_e4m3():
    """The fused indexer Q quant writes the bytes of torch's E4M3 cast (by
    integer encoding below SM89, where Triton has no FP8), pads heads with
    zeros and folds each head's UE8M0 scale into its weight."""
    from vllm.models.mistral.mistral5.nvidia.indexer import (
        _mistral5_indexer_q_quant_scale,
    )

    torch.manual_seed(0)
    tokens, heads, padded, head_dim = 33, 4, 16, 128
    q = torch.randn(tokens, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    q[0, 0, :8] = 0.0
    q[1, 1] *= 1e-3
    weights = torch.randn(tokens, heads, device="cuda", dtype=torch.bfloat16)
    q_fp8, weights_out = _mistral5_indexer_q_quant_scale(
        q, weights, padded, weights_scale=0.125, amax_floor=1e-10
    )
    amax = q.float().abs().amax(-1).clamp_min(1e-10)
    # Round amax / 448 up to a power of two, as the kernel does on its bits.
    bits = (amax / 448.0).view(torch.int32)
    scale = ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    want = (q.float() / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(q_fp8[:, :heads].view(torch.uint8), want.view(torch.uint8))
    assert (q_fp8[:, heads:].view(torch.uint8) == 0).all()
    assert torch.equal(weights_out[:, :heads], weights.float() * scale * 0.125)
    assert (weights_out[:, heads:] == 0).all()


@pytest.mark.skipif(not HAS_TRITON, reason="needs Triton")
def test_mistral5_soft_fp8_kernels_compile_and_fit_sm86(
    monkeypatch: pytest.MonkeyPatch,
):
    """Without a native FP8 type, the FP8 row writer and the final and split
    attention kernels compile for SM86 and stay within its shared memory."""
    from vllm.models.mistral.mistral5.nvidia import e4m3
    from vllm.models.mistral.mistral5.nvidia.sparse_mqa_fp8_cache import (
        write_fp8_rows,
    )
    from vllm.models.mistral.mistral5.nvidia.sparse_mqa_triton import (
        triton_sparse_mqa_fp8_fwd,
    )

    monkeypatch.setattr(
        e4m3,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True, has_device_capability=lambda cap: cap <= 86
        ),
    )
    tokens, topk = 2, 2048
    rows = torch.zeros(tokens, 256, dtype=torch.bfloat16)
    cache = torch.zeros(1, 16, 528, dtype=torch.uint8)
    slots = torch.arange(tokens)
    indices = torch.zeros(tokens, 1, topk, dtype=torch.int32)
    lengths = torch.full((tokens,), topk, dtype=torch.int32)
    with compile_launches(86) as kernels:
        write_fp8_rows(rows, rows, cache, slots)
        for heads in (16, 32, 64):
            q = torch.zeros(tokens, heads, 256, dtype=torch.bfloat16)
            for splits in (1, 16):
                triton_sparse_mqa_fp8_fwd(
                    q,
                    cache.view(16, 1, 528),
                    indices,
                    1.0,
                    topk_length=lengths,
                    num_splits=splits,
                )
    attention = [
        "_sparse_mqa_fp8_final_kernel",
        "_sparse_mqa_fp8_split_kernel",
        "_sparse_mqa_merge_kernel",
    ]
    assert [kernel.metadata.name for kernel in kernels] == (
        ["_write_fp8_rows_kernel"] + attention * 3
    )
    for kernel in kernels:
        assert kernel.metadata.shared <= SM86_SHARED_MEMORY_BYTES


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="needs an SM80-or-newer CUDA GPU",
)
def test_mistral5_fp8_kv_cache_matches_bf16_attention():
    """The fp8_ds_mla KV path (integer E4M3 below SM89): rows written as
    torch's E4M3 cast with power-of-two scales, gathered back bitwise to BF16,
    and FP8 attention bitwise equal to BF16 attention over the dequantized
    rows. The FP8 kernel sums q.k as two 128-wide dots and the BF16 kernel as
    one 256-wide dot, so q and K are integers in [-8, 8], whose dot products
    are exact in any order; V stays random, which the two order alike."""
    from vllm.models.mistral.mistral5.nvidia.sparse_mqa_fp8_cache import (
        FP8_ROW_BYTES,
        write_fp8_rows,
    )
    from vllm.models.mistral.mistral5.nvidia.sparse_mqa_triton import (
        triton_sparse_mqa_fp8_fwd,
        triton_sparse_mqa_fp8_gather_bf16,
        triton_sparse_mqa_fwd,
    )

    torch.manual_seed(0)
    blocks, block_size, tokens, heads, topk = 8, 64, 300, 4, 256
    key = torch.randint(-8, 9, (tokens, 256), device="cuda").to(torch.bfloat16)
    value = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)
    key[0, :128] = 0.0
    slots = torch.randperm(blocks * block_size, device="cuda")[:tokens]
    cache = torch.zeros(
        blocks, block_size, FP8_ROW_BYTES, device="cuda", dtype=torch.uint8
    )
    write_fp8_rows(key, value, cache, slots)

    groups = torch.cat([key, value], -1).float().view(tokens, 4, 128)
    bits = (groups.abs().amax(-1) / 448.0).view(torch.int32)
    scales = ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    safe = torch.where(scales == 0, 1.0, scales)
    codes = (groups / safe[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    rows = cache.view(-1, FP8_ROW_BYTES)[slots]
    assert torch.equal(rows[:, :512], codes.view(torch.uint8).view(tokens, 512))
    assert torch.equal(rows[:, 512:].view(torch.float32), scales)

    kv = cache.view(-1, 1, FP8_ROW_BYTES)
    every = torch.arange(kv.shape[0], device="cuda", dtype=torch.int32)
    dequant = triton_sparse_mqa_fp8_gather_bf16(kv, every)
    want_rows = (codes.float() * scales[..., None]).view(tokens, 512)
    assert torch.equal(dequant[slots.int(), 0].float(), want_rows)

    q = torch.randint(-8, 9, (5, heads, 256), device="cuda").to(torch.bfloat16)
    indices = slots[torch.randint(0, tokens, (5, 1, topk), device="cuda")].int()
    indices[1, 0, 100:] = -1
    got = triton_sparse_mqa_fp8_fwd(q, kv, indices, 256**-0.5)[0]
    want = triton_sparse_mqa_fwd(q, dequant, indices, 256**-0.5)[0]
    assert torch.equal(got, want)
