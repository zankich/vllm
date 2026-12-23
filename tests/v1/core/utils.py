# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import torch

from tests.v1.kv_connector.unit.utils import MockKVConfig
from vllm.config import (
    CacheConfig,
    DiffusionConfig,
    ECTransferConfig,
    KVTransferConfig,
    LoRAConfig,
    ModelConfig,
    MultiModalConfig,
    ObservabilityConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.attention import HiSparseConfig
from vllm.config.model import RunnerOption
from vllm.config.scheduler import SchedulerPolicy
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.layout import (
    get_hisparse_layers,
    get_hisparse_page_layer_configs,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheBlockSpan,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheMemory,
    KVCacheSpec,
    KVQuantMode,
    MambaSpec,
    ManagerConfig,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

EOS_TOKEN_ID = 50256


def mock_kv(matched_tokens: int, is_async: bool, num_defers_before_matching: int = 0):
    return MockKVConfig(
        matched_tokens=matched_tokens,
        is_async=is_async,
        num_defers_before_matching=num_defers_before_matching,
    )


def create_scheduler(
    model: str = "facebook/opt-125m",
    max_num_seqs: int = 16,
    max_num_active_seqs: int | None = None,
    max_num_batched_tokens: int = 8192,
    enable_chunked_prefill: bool = True,
    enable_prefix_caching: bool = False,
    long_prefill_token_threshold: int = 0,
    long_prefill_token_threshold_adaptive: bool = False,
    enable_prefill_progress: bool = False,
    disable_chunked_mm_input: bool = False,
    mm_encoder_only: bool = False,
    use_kv_connector: None | bool | str | MockKVConfig = None,
    kv_role: str = "kv_both",
    num_blocks: int = 10000,
    block_size: int = 16,
    max_model_len: int | None = None,
    num_speculative_tokens: int | None = None,
    speculative_method: str | None = None,
    skip_tokenizer_init: bool = False,
    async_scheduling: bool = False,
    pipeline_parallel_size: int = 1,
    data_parallel_size: int = 1,
    num_speculative_tokens_per_batch_size: list[tuple[int, int, int]] | None = None,
    use_ec_connector: bool | ECTransferConfig = False,
    ec_role: str | None = None,
    kv_cache_layer_config: KVCacheLayerConfig | None = None,
    mamba_layer_config: KVCacheLayerConfig | None = None,
    runner: RunnerOption = "auto",
    per_request_spec_decode_metrics: str = "none",
    cache_aware_admission_window: int = 0,
    cache_aware_admission_threshold: float = 0.5,
    enable_prefill_hold: bool = False,
    prefill_hold_max_wait: float = 1.0,
    scheduling_policy: SchedulerPolicy = "fcfs",
    diffusion_canvas_length: int | None = None,
    scheduler_cls: type[Scheduler] | None = None,
    lora_config: LoRAConfig | None = None,
    speculative_config: SpeculativeConfig | None = None,
    encoder_cache_size: int | None = None,
    prefix_cache_retention_interval: int | None = None,
    enable_logging_iteration_details: bool = False,
) -> Scheduler | AsyncScheduler:
    """Create scheduler under test.

    Args:
      model: model under test
      max_num_seqs: max sequences to schedule
      max_num_batch_tokens: max num tokens to batch
      enable_prefix_caching: optionally force APC config
                             (True/False) or use default
                             (False)
      long_prefill_token_threshold: cap on prefill chunk size
      long_prefill_token_threshold_adaptive: floor the cap at a
                             fair share of the token budget

    Returns:
      {class}`Scheduler` instance

    """
    model_config = ModelConfig(
        model=model,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=skip_tokenizer_init,
        # The scheduler reads model_config.max_model_len, not the
        # SchedulerConfig one, so both must agree.
        max_model_len=max_model_len,
        runner=runner,
    )
    if mm_encoder_only:
        assert model_config.multimodal_config is not None
        model_config.multimodal_config.mm_encoder_only = True
    if use_ec_connector and ec_role == "ec_producer":
        model_config.multimodal_config = MultiModalConfig()
    if max_model_len is None:
        max_model_len = max_num_batched_tokens
        if not enable_chunked_prefill:
            # Without chunked prefill a prompt has to fit one step, and the
            # config rejects a context longer than the step budget.
            model_config.max_model_len = min(
                model_config.max_model_len, max_num_batched_tokens
            )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_active_seqs=max_num_active_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        long_prefill_token_threshold=long_prefill_token_threshold,
        long_prefill_token_threshold_adaptive=(long_prefill_token_threshold_adaptive),
        enable_prefill_progress=enable_prefill_progress,
        disable_chunked_mm_input=disable_chunked_mm_input,
        encoder_cache_size=encoder_cache_size,
        enable_chunked_prefill=enable_chunked_prefill,
        async_scheduling=async_scheduling,
        is_encoder_decoder=model_config.is_encoder_decoder,
        cache_aware_admission_window=cache_aware_admission_window,
        cache_aware_admission_threshold=cache_aware_admission_threshold,
        enable_prefill_hold=enable_prefill_hold,
        prefill_hold_max_wait=prefill_hold_max_wait,
        # Ensure admission/preemption mechanics are deterministic
        watermark=0.0,
        policy=scheduling_policy,
    )
    # Cache config, optionally force APC
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    kv_transfer_config = None
    if isinstance(use_kv_connector, MockKVConfig):
        kv_transfer_config = KVTransferConfig(
            kv_connector="MockKVConnector",
            kv_role=kv_role,
            kv_connector_extra_config={
                "matched_tokens": use_kv_connector.matched_tokens,
                "is_async": use_kv_connector.is_async,
                "num_defers_before_matching": (
                    use_kv_connector.num_defers_before_matching
                ),
            },
        )
    elif isinstance(use_kv_connector, str):
        kv_transfer_config = KVTransferConfig(
            kv_connector=use_kv_connector,
            kv_role=kv_role,
        )
    elif use_kv_connector:
        kv_transfer_config = KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role=kv_role,
            kv_connector_extra_config={"shared_storage_path": "local_storage"},
        )

    if num_speculative_tokens is not None:
        assert speculative_config is None
        spec_kwargs: dict = dict(
            model="ngram", num_speculative_tokens=num_speculative_tokens
        )
        if num_speculative_tokens_per_batch_size is not None:
            spec_kwargs["num_speculative_tokens_per_batch_size"] = (
                num_speculative_tokens_per_batch_size
            )
        if speculative_method is not None:
            spec_kwargs["method"] = speculative_method
            spec_kwargs["prompt_lookup_max"] = num_speculative_tokens
            spec_kwargs["prompt_lookup_min"] = 1
        speculative_config = SpeculativeConfig(**spec_kwargs)

    ec_transfer_config = None
    if isinstance(use_ec_connector, ECTransferConfig):
        ec_transfer_config = use_ec_connector
    elif use_ec_connector:
        ec_transfer_config = ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role=ec_role,
            ec_connector_extra_config={"shared_storage_path": "/tmp/ec_test"},
        )

    diffusion_config: DiffusionConfig | None = None
    if diffusion_canvas_length is not None:
        # A diffusion checkpoint declares its canvas in the HF config.
        model_config.hf_config.canvas_length = diffusion_canvas_length
        diffusion_config = DiffusionConfig(canvas_length=diffusion_canvas_length)

    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(
            pipeline_parallel_size=pipeline_parallel_size,
            data_parallel_size=data_parallel_size,
        ),
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
        diffusion_config=diffusion_config,
        ec_transfer_config=ec_transfer_config,
        lora_config=lora_config,
        observability_config=ObservabilityConfig(
            per_request_spec_decode_metrics=per_request_spec_decode_metrics,
            enable_logging_iteration_details=enable_logging_iteration_details,
        ),
    )
    if kv_cache_layer_config is None:
        kv_cache_layer_config = full_layer(
            AttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
            )
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,  # A large number of blocks to hold all requests
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["layer"], kv_cache_layer_config)]
        + (
            [new_kv_cache_group(["mamba"], mamba_layer_config)]
            if mamba_layer_config
            else []
        ),
        prefix_cache_retention_interval=prefix_cache_retention_interval,
    )
    cache_config.num_gpu_blocks = num_blocks
    if scheduler_cls is None:
        scheduler_cls = AsyncScheduler if async_scheduling else Scheduler
    scheduler = scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    return scheduler


_none_hash_initialized = False


def create_requests(
    num_requests: int,
    num_tokens: int = 10,
    mm_hashes_list: list[list[str]] | None = None,
    mm_positions: list[list[PlaceholderRange]] | None = None,
    ignore_eos: bool = False,
    max_tokens: int = 16,
    stop_token_ids: list[int] | None = None,
    prompt_logprobs: int | None = None,
    same_prompt: bool = False,
    block_size: int = 16,
    req_ids: list[str] | None = None,
    sampling_params: SamplingParams | None = None,
) -> list[Request]:
    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(sha256)
        _none_hash_initialized = True

    block_hasher = get_request_block_hasher(block_size, sha256)
    if sampling_params is None:
        sampling_params = SamplingParams(
            ignore_eos=ignore_eos,
            max_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
            prompt_logprobs=prompt_logprobs,
        )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    requests = []

    if mm_hashes_list is not None:
        # NOTE: allow manual input; some mm items can have the same identifier
        # no. of mm_hashes and mm_positions for each request should be identical
        assert mm_positions is not None, (
            "mm_positions must be provided when mm_hashes_list is provided"
        )
        assert len(mm_hashes_list) == len(mm_positions) == num_requests
        assert [len(h) for h in mm_hashes_list] == [len(p) for p in mm_positions]

        # Since same identifier would imply they are identical encoder output
        # Verify mm items with identical identifier are having mm_position.length
        seen_hashes: dict[str, int] = {}

    if req_ids:
        assert len(req_ids) == num_requests
    else:
        req_ids = [f"{i}" for i in range(num_requests)]

    for i in range(num_requests):
        mm_features = []

        for j, position in enumerate(
            mm_positions[i] if mm_positions is not None else []
        ):
            if mm_hashes_list is not None:
                identifier = mm_hashes_list[i][j]

                # Verify if position length is identical
                position_length = position.length
                if identifier in seen_hashes:
                    assert seen_hashes[identifier] == position_length, (
                        f"mm_hash '{identifier}' has inconsistent position lengths: "
                        f"previously {seen_hashes[identifier]}, now {position_length} "
                        f"at request {i}, position {j}"
                    )
                else:
                    seen_hashes[identifier] = position_length
            else:
                # Unique dummy hash for each mm item
                identifier = f"hash{i}_{j}"
            mm_feature = MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=position,
                identifier=identifier,
                modality="image",
            )
            mm_features.append(mm_feature)

        prompt_token_ids = [0] * num_tokens if same_prompt else [i] * num_tokens
        request = Request(
            request_id=req_ids[i],
            prompt_token_ids=prompt_token_ids,
            sampling_params=sampling_params,
            pooling_params=None,
            mm_features=mm_features if mm_features else None,
            block_hasher=block_hasher,
        )
        requests.append(request)
    return requests


def new_kv_cache_spec(
    block_size=16,
    num_kv_heads=2,
    head_size=64,
    dtype=torch.float32,
    page_size_padded=None,
    kv_quant_mode=KVQuantMode.NONE,
):
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        page_size_padded=page_size_padded,
        kv_quant_mode=kv_quant_mode,
    )


def new_mamba_spec(
    block_size=16,
    shapes=((2, 512), (3, 32, 32)),
    dtypes=(torch.float32, torch.float32),
    page_size_padded=None,
):
    return MambaSpec(
        block_size=block_size,
        shapes=shapes,
        dtypes=dtypes,
        page_size_padded=page_size_padded,
    )


def full_layer(spec: KVCacheSpec) -> KVCacheLayerConfig:
    return FullAttentionManager.layer_config(spec)


def sliding_window_layer(
    spec: KVCacheSpec, sliding_window: int, **config_kwargs
) -> KVCacheLayerConfig:
    return SlidingWindowManager.layer_config(
        spec, sliding_window=sliding_window, **config_kwargs
    )


def chunked_local_layer(
    spec: KVCacheSpec, attention_chunk_size: int
) -> KVCacheLayerConfig:
    return ChunkedLocalAttentionManager.layer_config(
        spec, attention_chunk_size=attention_chunk_size
    )


def mamba_layer(
    spec: MambaSpec,
    enable_prefix_caching=False,
    num_speculative_blocks=2,
    **config_kwargs,
) -> KVCacheLayerConfig:
    return MambaManager.layer_config(
        spec,
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_speculative_blocks,
        **config_kwargs,
    )


def new_kv_cache_layer(sliding_window=None, attention_chunk_size=None, **spec_kwargs):
    """Attention layer config; the window args pick the manager."""
    spec = new_kv_cache_spec(**spec_kwargs)
    if sliding_window is not None:
        return sliding_window_layer(spec, sliding_window)
    if attention_chunk_size is not None:
        return chunked_local_layer(spec, attention_chunk_size)
    return full_layer(spec)


def new_sliding_window_layer(sliding_window=1, **spec_kwargs):
    return sliding_window_layer(new_kv_cache_spec(**spec_kwargs), sliding_window)


def new_mamba_layer(
    enable_prefix_caching=False, num_speculative_blocks=2, **spec_kwargs
) -> KVCacheLayerConfig:
    return mamba_layer(
        new_mamba_spec(**spec_kwargs),
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_speculative_blocks,
    )


def uniform_spec(group: KVCacheGroup) -> KVCacheSpec:
    """The layout every layer of `group` shares."""
    (spec,) = set(group.kv_cache_specs.values())
    return spec


def new_kv_cache_group(
    layer_names: list[str],
    layer: KVCacheLayerConfig | KVCacheSpec,
    manager_config: ManagerConfig | None = None,
    **kwargs,
) -> KVCacheGroup:
    """Group spec from a layer config, or from a bare spec with the default
    manager for its type (full attention, or Mamba for `MambaSpec`)."""
    if isinstance(layer, KVCacheSpec):
        manager_cls = (
            MambaManager if isinstance(layer, MambaSpec) else FullAttentionManager
        )
        layer = KVCacheLayerConfig(manager_config or manager_cls.config(), layer)
    else:
        assert manager_config is None
    return KVCacheGroup(
        dict.fromkeys(layer_names, layer.spec),
        layer.manager_config,
        layer.spec.block_size,
        layer.spec.dcp_sharded,
        **kwargs,
    )


def new_mla_spec(cache_dtype_str=None, block_size: int = 16):
    # head_size = kv_lora_rank(512) + qk_rope_head_dim(64) = 576
    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=576,
        dtype=torch.float32,
        cache_dtype_str=cache_dtype_str,
    )


def plan_kv_cache(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
    available_memory: list[int],
) -> tuple[KVCacheConfig, list[KVCacheConfig]]:
    """Plan scheduler and worker configs from the workers' layer configs."""
    return kv_cache_planning.plan_kv_cache(
        vllm_config,
        layer_configs,
        available_memory,
        kv_cache_planning.get_global_kv_cache_groups(vllm_config, layer_configs),
    )


def element_byte_addrs(view: torch.Tensor) -> list[int]:
    """Absolute byte addresses of every element of a (possibly strided) view."""
    offsets = torch.zeros(view.shape, dtype=torch.int64)
    for dim, (size, stride) in enumerate(zip(view.shape, view.stride())):
        shape = [1] * view.ndim
        shape[dim] = size
        offsets = offsets + torch.arange(size, dtype=torch.int64).view(shape) * stride
    esize = view.element_size()
    byte_offsets = (offsets.flatten() * esize).tolist()
    base = view.data_ptr()
    return [base + offset + i for offset in byte_offsets for i in range(esize)]


def span_bytes(
    memory: KVCacheMemory, spans: tuple[KVCacheBlockSpan, ...], block: int
) -> set[int]:
    """Absolute byte addresses `spans` hold in `block`."""
    return {
        memory.address(span) + block * span.block_stride + i
        for span in spans
        for i in range(span.length)
    }


def get_kv_cache_configs(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
    available_memory: list[int],
) -> list[KVCacheConfig]:
    """Each worker's config, without the layout and the whole model's groups
    and stages, which have tests of their own."""
    _, worker_configs = plan_kv_cache(vllm_config, layer_configs, available_memory)
    return [
        replace(
            config,
            kv_cache_layout=None,
            global_kv_cache_groups=(),
            pipeline_stages=(),
        )
        for config in worker_configs
    ]


def qsa_hisparse_layer_configs(
    host_layers: list[int],
    indexer_layers: list[int],
    mamba_layers: list[int],
    mtp_layer: int | None,
    block_size: int,
    num_kv_heads: int,
    total_num_kv_heads: int,
    head_size: int,
    topk_buffer_width: int,
    indexer_head_size: int = 16,
    indexer_tokens_per_state: int = 4,
    mamba_state_size: int | None = None,
) -> list[dict[str, KVCacheLayerConfig]]:
    """One pipeline stage's HiSparse layer configs, one dict per TP rank.

    The index lists name the layers this stage holds: the sparse attention
    host layers, their MLA indexers, and the linear-attention state.
    `mtp_layer` adds the draft host layer of the stage that holds it. Every TP
    rank of a stage reports the same layers, one rank per `num_kv_heads` of the
    model's `total_num_kv_heads`. Caches are bf16.
    """
    mamba_state_size = head_size if mamba_state_size is None else mamba_state_size

    def host_layer(draft: bool = False) -> KVCacheLayerConfig:
        return replace(
            full_layer(
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=num_kv_heads,
                    head_size=head_size,
                    dtype=torch.bfloat16,
                    cache_role=SparseCacheRole.SPARSE,
                    topk_buffer_width=topk_buffer_width,
                    is_index_group_leader=True,
                )
            ),
            is_draft=draft,
        )

    layer_configs: dict[str, KVCacheLayerConfig] = {
        f"model.layers.{index}.self_attn.indexer": full_layer(
            MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=indexer_head_size,
                dtype=torch.bfloat16,
                tokens_per_state=indexer_tokens_per_state,
                cache_role=SparseCacheRole.INDEXER,
            )
        )
        for index in indexer_layers
    } | {
        f"model.layers.{index}.linear_attn": mamba_layer(
            MambaSpec(
                block_size=block_size,
                shapes=((2, mamba_state_size),),
                dtypes=(torch.bfloat16,),
            )
        )
        for index in mamba_layers
    }
    layer_configs |= {
        f"model.layers.{index}.self_attn": host_layer() for index in host_layers
    }
    if mtp_layer is not None:
        layer_configs[f"model.layers.{mtp_layer}.self_attn"] = host_layer(draft=True)
    replicas = total_num_kv_heads // num_kv_heads
    return [dict(layer_configs) for _ in range(replicas)]


def qsa_hisparse_stage(
    host_layers: list[int],
    indexer_layers: list[int] | None = None,
    mamba_layers: list[int] | None = None,
    block_size: int = 16,
    mamba_state_size: int | None = None,
) -> list[dict[str, KVCacheLayerConfig]]:
    """One pipeline stage of a small QSA shape, on its two TP ranks: one of the
    model's two KV heads per rank, head size 32, bf16, and a 35-wide top-k
    buffer. The indexers default to one per host layer."""
    return qsa_hisparse_layer_configs(
        host_layers,
        host_layers if indexer_layers is None else indexer_layers,
        mamba_layers or [],
        None,
        block_size=block_size,
        num_kv_heads=1,
        total_num_kv_heads=2,
        head_size=32,
        topk_buffer_width=35,
        mamba_state_size=mamba_state_size,
    )


def qfn_hisparse_stage(
    host_layers: list[int], mamba_layers: list[int], mtp_layer: int | None
) -> list[dict[str, KVCacheLayerConfig]]:
    """One pipeline stage of a production-like QFN shape, on its two TP ranks:
    16-token blocks, one of the model's two KV heads per rank, head size 32, bf16,
    a 64-wide top-k buffer, 16-dimension indexers holding four tokens per state,
    and a 128-wide linear-attention state. Every value here sets a page size. The
    state makes the Mamba group's page 18432 B, the hot group page limit, which
    nine of the 2048 B hot pages fit: the shape's 13 host layers need two hot
    groups."""
    return qsa_hisparse_layer_configs(
        host_layers,
        host_layers,
        mamba_layers,
        mtp_layer,
        block_size=16,
        num_kv_heads=1,
        total_num_kv_heads=2,
        head_size=32,
        topk_buffer_width=64,
        mamba_state_size=128,
    )


def qfn_hisparse_workers(
    vllm_config: VllmConfig, num_stages: int = 2
) -> list[dict[str, KVCacheLayerConfig]]:
    """The TP2 workers of a 48-layer QSA model over `num_stages` (1 or 2)
    pipeline stages: host layers and their indexers on every 4th layer, linear
    attention on the rest, split 0-25 and 26-47 plus the draft host layer.
    The linear-attention states are prefix-cached and stage 0 adds a replicated
    short-conv state, as the production model has: the two state kinds split
    the states into one-layer groups, so a stage holds groups it has no layer
    of."""
    assert num_stages in (1, 2)
    hosts = [index for index in range(48) if index % 4 == 3]
    mamba = [index for index in range(48) if index % 4 != 3]
    stage_layers = (
        [(hosts, mamba, 48)]
        if num_stages == 1
        else [(hosts[:6], mamba[:20], None), (hosts[6:], mamba[20:], 48)]
    )
    workers = [
        with_hisparse_derived_layers(vllm_config, layers)
        for host_layers, mamba_layers, mtp_layer in stage_layers
        for layers in qfn_hisparse_stage(host_layers, mamba_layers, mtp_layer)
    ]
    conv = MambaSpec(
        block_size=16,
        shapes=((2, 64),),
        dtypes=(torch.bfloat16,),
        tp_replicated=True,
        page_size_padded=512,
    )
    for index, layers in enumerate(workers):
        for name, layer in layers.items():
            if name.endswith("linear_attn"):
                layers[name] = mamba_layer(layer.spec, enable_prefix_caching=True)
        if index < 2:
            layers["model.conv"] = mamba_layer(conv, enable_prefix_caching=True)
    return workers


def with_hisparse_derived_layers(
    vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> dict[str, KVCacheLayerConfig]:
    """Add the device and hot layers a HiSparse worker reports next to the
    host and indexer layers it holds, as `resolve_hisparse_specs` does."""
    return layer_configs | get_hisparse_page_layer_configs(
        vllm_config, get_hisparse_layers(layer_configs)
    )


def hisparse_pp_vllm_config(
    max_model_len: int,
    host_pool_gib: float,
    pipeline_parallel_size: int,
    tensor_parallel_size: int,
    index_topk: int,
    total_num_kv_heads: int = 2,
) -> VllmConfig:
    """Config that plans a HiSparse model over `pipeline_parallel_size` stages.

    HiSparse is attached after the config is built, keeping the engine-side
    HiSparse checks of `VllmConfig.__post_init__` out of what a planning test
    exercises. The model keeps the default text model with `total_num_kv_heads`
    KV heads, which the layer configs of `qsa_hisparse_layer_configs` must match.
    """
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            max_model_len=max_model_len,
            hf_overrides={"num_key_value_heads": total_num_kv_heads},
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            distributed_executor_backend="mp",
        ),
    )
    vllm_config.cache_config.kv_cache_layout = "BLNHC"
    vllm_config.attention_config.hisparse_config = HiSparseConfig()
    vllm_config.model_config.hf_config.index_topk = index_topk
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"host_pool_gib": host_pool_gib},
    )
    return vllm_config
