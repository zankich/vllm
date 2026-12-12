<!-- markdownlint-disable MD001 MD041 -->
<!-- fork-preamble-start -->
# zankich/vllm: fork of vllm-project/vllm

Fork of vLLM carrying model-specific enablement and fixes (Qwen3.8-27B,
Qwen3.8-Flash-Next, Gemma-4) plus cross-model patches for KV-offload
integrity and restore correctness, FP8 KV serving on SM80-class GPUs,
and fixes to the upstream Anthropic `/v1/messages` endpoint. Upstream
vLLM is excellent; this fork exists to carry fixes that had not shipped
in a release at deploy time.

This branch, `v0.35.0z-qwen4`, sits on the upstream nightly
`a7969e711d0c`, not on a release tag. See what it changes with:

```bash
git log a7969e711d0c..HEAD --oneline    # everything on top of the nightly
git log a7969e711d0c..HEAD --stat       # full delta of the nightly
```

Pre-built images: [zankich/vllm-openai on Docker Hub](https://hub.docker.com/r/zankich/vllm-openai/tags).
Each `vX.Y.Zz` tag is built from the matching branch tip with the root
`Dockerfile`; `latest` tracks the newest `z` tag. This branch builds
`zankich/vllm-openai:0.35.0z-qwen4-rc5` with the same `Dockerfile` on
the nightly base image. Its rc images stay local until the GPU
verification listed in the tables passes, and no `0.35.0z` or `latest`
tag is moved for them.

## Branches

- `v0.35.0z-qwen4`: current, on the upstream nightly `a7969e711d0c`. Carries the fork's patch set re-authored onto the nightly. Pending GPU verification.
- `v0.35.0z`: on the v0.35.0 tag, the same patch set retargeted onto v0.35.0. Pending verification.
- `v0.34.0z`: previous release branch, on the v0.34.0 tag
- `v0.33.0z`: previous release branch, on the v0.33.0 tag

## Cross-model patches

Apply to every model this fork serves.

| commit | what it does | origin | status |
| --- | --- | --- | --- |
| `Fix intermittent offload-region pinning failure` | concurrent `cudaHostRegister` of the shared region across TP ranks intermittently fails and poisons the CUDA context; registration, through upstream's `host_register` helper from [#51956](https://github.com/vllm-project/vllm/pull/51956), is now serialized by an exclusive flock on a dedicated `.reglock` file beside the region. The lock is a plain blocking `fcntl.flock(fd, LOCK_EX)` taken for each `host_register` call and released before upstream's pace sleep, so a blocked rank never waits through a sibling's sleep. A rollback re-takes it, blocking, only when there are registered addresses to unregister, and a `host_register` call that raises rolls back the chunks registered before it. The separate lock file means it can never conflict with the shared liveness marks every region participant holds on the region itself, and upstream's chunked registration from [#51081](https://github.com/vllm-project/vllm/pull/51081) drains and rolls back a failed chunk with the region left pageable under a warning. A rank that takes the lock re-verifies that the locked file is still the one the path names and retries otherwise, so no removal of the `.reglock` file by this tree can split the critical section; the lock file's fd is closed whenever the re-check raises, and a symlinked reglock path is refused with `O_NOFOLLOW` since `/dev/shm` is world-writable; region cleanup removes the lock through the same guarded removal, so a graceful shutdown leaves no residue per boot | fork-local | carried, re-authored; GPU proof G1 open |
| `Reclaim orphaned offload regions` | a SIGKILL'd engine leaks its `vllm_offload_*.mmap` region files under `SHM_PATH`, wedging the next boot on shared memory. A sweep at construction reclaims regions whose exclusive flock can be taken (port of upstream [#54124](https://github.com/vllm-project/vllm/pull/54124), closed unmerged). The sweep globs derive from `SHM_PATH`, the same root the region files are created under, so the sweep follows it and leaves other directories alone. The region is split across shm files beneath one contiguous mapping and only the base file carries the engine's liveness mark, so the base is the probe for the whole region: once it proves orphaned, the numbered segment files are unlinked with it. A zero-length base is a region mid-creation, since the creator sizes the base last, and is skipped inside an age window, then falls through to the lock probe once it can belong to no live creation, which reclaims the whole-gigabyte segment residue a hard kill in the sizing window leaves behind. A `.reglock` whose region name is already gone is swept by age so a booting engine's lock is never taken for residue | [upstream PR #54124](https://github.com/vllm-project/vllm/pull/54124), adapted | carried, re-authored; GPU proof G2 open |
| `Bind fs-tier blocks to their keys, detect replaced storage` | the tier's files were content-addressed by path only: full-length wrong-for-key bytes restored silently (a real incident class: index/path confusion, replaced storage, pruner-damaged trees). Each store records a key-bound checksum in a `user.vllm_kv_integrity` xattr on the payload, and loads verify before any block is trusted; a missing or foreign record, a storage-identity change under a live tier, or a post-read mismatch rejects the load, removes the payload, and degrades to a miss and a cold recompute, never a partial trust of the rest of the batch. Construction probes xattr support and fails loud rather than serving as a silent 100% miss. A tier whose `access_mode` cannot write neither probe-writes into its root nor runs these integrity removals: a missing or bad record on it is a miss that leaves the file for the writer that owns it, while upstream's removal of a provably short payload still applies. Store jobs report upstream's written-block count, so transfer bytes stay exact for already-published blocks | fork-local, Linux-only | carried, re-authored |
| `fs tier: stop re-minting integrity records over skipped payloads` | the batch store skips writing payloads whose files already exist, but the record mint ran unconditionally from the live view. A cascaded re-store of a key whose recompute quantized differently (FP8 KV) bound the record to bytes that never reached the file, and every later load failed the checksum deterministically, was removed, and the next cascade re-poisoned the fresh file. The store now mints only for files absent before the batch write; definite-corruption removals log a distinct `integrity-<reason>` line and emit `OffloadingEvent(removed=True)` so the pruner feed learns the key died; a post-check mismatch carries `num_succeeded` so the verified prefix keeps its verdict | fork-local | carried, re-authored |
| `CPU shm tier: in-memory slot checksums` | post-store slot clobber, aliasing, and torn writers had no detection anywhere in the cascade. `complete_store` records `sha256(key, slot bytes)`, lookup re-verifies once per key per request, and a mismatch answers MISS, evicts the corrupt block, and emits a removal event. `verify_stored_slot` exposes the record as the cascade cross-check source for secondary tiers. `prepare_load` pre-scans for a key this step's lookup confirmed that is no longer in the cache and raises `OffloadKeyVanishedError` before consuming any key, so earlier keys keep their ref count and the load stays all-or-nothing. In-memory carrier: the CPU tier has no cross-restart reuse, and regions die with their engine | fork-local | carried, re-authored; hashing cost measured in G5 |
| `offload cascade: store-time cross-check against the armed primary tier` | store-side self-verification closing the blind spot the load-side integrity could never see: it binds a key to the bytes AS STORED, so a mislabel at write time (foreign KV persisted under a correct key) verifies clean forever. The tiering manager arms the CPU primary tier's slot checksums and wires `verify_stored_slot` into every secondary tier that declares the cross-check slot; the fs store task hashes the bytes it is about to persist and refuses the write on divergence. A refusal costs a miss and recompute, while a silent write costs permanent poison. `None` (no record, checksums off) stays inert so the load-side checks remain the only guard | fork-local | carried, re-authored |
| `OffloadingConnector: per-request restore-accounting line` | one DEBUG line per restore with external hits carrying the assembly arithmetic (`prompt`/`local`/`ext`/`boundary`/`keys`/`chunk`) plus ERROR violations on boundary-exceeds-request and non-window capacity below the restored extent. It is the correlation instrument for restore-shape debugging and the restore observation point for synchronous loads | fork-local | carried, re-authored |
| `offloading: report a vanished load as a failed receive` | a key this step's lookup confirmed can be gone by load time, evicted by a later corruption rejection or idle-chunk eviction inside the step, and the manager raises for it at `prepare_load`. The scheduler catches the error, clears the request's load ranges, records it in the batch's failed set carried by `OffloadingConnectorMetadata.failed_loads`, and every rank reports the request in both `finished_recving` and `failed_recving` so the aggregator's intersection count completes and the failure surfaces. `kv_load_failure_policy` then decides the request's fate: `"fail"` finishes it with an error, `"recompute"` resets it to a local recompute where the vanished key answers MISS | fork-local | carried, re-authored; six new tests run in G6 |
| `Surface per-request spec-decode metrics on the Anthropic messages API` | `--per-request-spec-decode-metrics` stats reach `/v1/chat/completions` upstream but were dropped by the `/v1/messages` converter; both the response and the final `message_delta` stream event now carry the same `metrics.speculative_decoding` field, serialized only when populated so the flag-off wire carries no extension key | fork-local | carried |
| `anthropic streaming: split usage on every chunk, map engine error codes` | `message_start` carried `input_tokens` = the whole prompt because the OpenAI generator attached `prompt_tokens_details` only to the final usage chunk even though the cache counts are read at first_iteration, while `message_delta` carried the split. At `prompt == cached + created` a field-wise client merge kept the whole prompt next to cache fields that also sum to it, so a merging client counted 2x the prompt and compacted at half the true context. The generator now stamps the details on every usage-carrying chunk, only when non-None so flag-off wire output stays byte-identical; both events agree by construction and nothing is buffered. Engine error codes map through upstream's [#62294](https://github.com/vllm-project/vllm/pull/62294) vocabulary table, with the single addition of 529 → `overloaded_error` so retrying clients recognize Anthropic's own overload status | fork-local | carried |
| `custom all-reduce: P2P-aware fully-connected probe, expert-parallel group` | two coordinated changes. `NvmlCudaPlatform.is_p2p_fully_connected` accepts NVLink or PCIe P2P read and write on every pair, and only custom all-reduce consults it, so PCIe-only boxes whose every pair has working P2P keep the one-shot IPC path at world_size > 2. Readers of `CustomAllreduce.fully_connected`, including the `deepseek_v41` model, `mhc` and Ampere specialized-decode paths, see that P2P-scoped answer. `is_fully_connected` stays upstream's NVLink-only answer for its direct callers: the PP copy engine, symmetric-memory EPLB, the `muse_spark` `gemm_rs` peer path and the `deepseek_v41` engram peer paths. The stock inline communicator gate admits the `ep` group to CustomAllreduce alongside `tp`, scoped to single-node EP groups ([#54371](https://github.com/vllm-project/vllm/pull/54371)'s ETP-scoped prefix gate excluded it as collateral; decode-time MoE combine all-reduces then pay the NCCL latency floor). Multi-node EP groups keep stock behavior, symm mem, FlashInfer, FlashInfer PCIe-IPC and AITER stay off for EP groups, and the `VLLM_BATCH_INVARIANT` every-size path is gated for EP groups so large combines keep the ring path. The vendored NVML P2P caps READ constant carried a trailing comma that made it a tuple, which the P2P probe's first ctypes query would reject. It is now an int. Mutually exclusive with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` (workers die in `custom_all_reduce.cuh`) | fork-local | carried, re-authored; GPU proofs G3 and G6 open |
| `qwen4 renderers: continue a final assistant turn` | both the Rust frontend's qwen4 renderer and the Python one refused `continue_final_message`, so assistant prefill on `/v1/messages` and `continue_final_message` on `/v1/chat/completions` returned 400. A final assistant turn now renders as the checkpoint encoder renders it without its closing `<\|im_end\|>` and newline, leaving the turn open for generation. As in the encoder, the turn's outer whitespace is trimmed, and a prefill with no reasoning carries an empty `<think></think>`, so the continuation runs with thinking skipped. The image rebuilds `vllm-rs` from this branch's `rust/` tree | fork-local | carried |
| `kv_offload: shared integrity record module` | key-bound checksum records, the xattr probe and the guarded block removal live in `vllm/v1/kv_offload/integrity.py`, which both the fs tier and the CPU tier import, so the CPU tier no longer imports from the fs tier. `block_checksum(key, payload)` is the one record function, `verify_stored_slot` on the CPU manager exposes the in-memory record to the cascade cross-check, and `remove_block` logs `integrity-<reason> removed <path>` | fork-local | carried, re-authored, moved out of the fs tier package |
| `kv_offload cpu: pin committed keys until their load` | a committed plan's readable keys were evictable between the commit and a deferred `prepare_load`, so a load the request had already counted on could lose a key. CPU `commit_hits` now pins the readable keys of a committed plan with one reference each, following the tiering manager's commit-pin lifecycle: a repeat commit re-pins newly readable keys and unpins dropped ones, a refused or empty commit releases the plan, a store that completes pins its key for every plan holding it, and `prepare_load`, `on_request_finished` and `on_schedule_end` release it. Pins do not survive `reset_cache`, which drops every plan with the cache, and `OffloadKeyVanishedError` covers that case: `_prepare_load` checks every key before taking any reference and raises for a key the cache no longer holds, so earlier keys keep their ref count and the caller can fail the load as a whole | fork-local | carried; the pins are new relative to both the fork and this base |
| `kv_offload cpu: no request state for a lookup after finish` | a store can complete after its request finished, and the tiering cascade then looks the key up in the armed primary tier. The lookup recreated per-request state that nothing popped and logged a late-use warning for every such store. An armed lookup for a finished request id now verifies the slot without creating or recording per-request state | fork-local | carried, fixed on this branch |
| `kv_offload fs tier: verify the loaded prefix of a failed batch` | when a batched load failed partway, for example on a short read, the exception skipped the checksum postcheck and the tier kept the blocks read before the failure as loaded, so a block overwritten in place under its own key's integrity record was served as a hit. The load task now catches the load failure, postchecks the blocks read before it, then re-raises it. A mismatch in that prefix removes and reports the block as on the full path and keeps only the blocks before it | fork-local | carried, defect inherited from 96db28fef7, fixed here |
| `kv_offload cpu: keep ranks on one region inode when a sweep races the join` | a rank joining a dead full-size region under its own engine's name while another rank's orphan sweep held the exclusive probe on it failed its non-blocking shared lock, passed the size wait at once and mapped the inode the sweep then unlinked. Later ranks mapped a fresh inode, so the region split without an error. A sweep that had sized an orphan before opening its name could also probe a creator's fresh zero-length file before the creator's lock and unlink it. Creators and joiners now open the region's first file through one helper that takes a blocking shared lock, re-checks that the fd still names the path and opens the path again, `O_EXCL` first, when it does not. The only exclusive lock on a region file is the sweep's non-blocking probe, held across `fstat`, `stat` and unlink calls only, so the shared lock waits at most for that section. The sweep judges zero length and age on the fd it locked | fork-local | carried, defect inherited from 7dea7e7008, fixed here |
| `kv_offload cpu: a pending key at load time is a vanished key` | after `reset_cache` another request can store a key again that an earlier request committed. While that new chunk was still pending, the earlier request's `prepare_load` passed the vanished-key pre-scan, since the key was present, took references on the keys before it and then failed on the readiness assert. `_prepare_load` only loads ready keys, so a pending key at load time is a different chunk stored after the committed one vanished. The pre-scan now treats an absent or not-ready key as vanished and raises `OffloadKeyVanishedError` before any reference is taken | fork-local | carried, defect inherited from 7dea7e7008, fixed here |
| `anthropic: continue a final assistant turn on /v1/messages` | a request whose last message is an assistant turn with text is a prefill: the model continues that text instead of starting a new reply. The Messages conversion never set `continue_final_message`, so the prefill was closed and answered as history. The conversion now sets it and clears `add_generation_prompt` when the last converted message is an assistant turn with non-empty text and no tool calls, matching the rule the Rust frontend applies. A turn that calls tools stays closed history, and `count_tokens` applies the same rule so it counts the prompt the request renders | fork-local | carried |
| `model loader: re-offload a UVA parameter whose .data was rebound` | `replace_parameter` keeps the Parameter object and rebinds `.data` when a repacked tensor does not fit the old storage, so the UVA-offloaded marker survives on a parameter whose data is now a fresh device tensor. The loading context read the surviving marker as still offloaded and skipped the re-offload, leaving repacked expert weights resident in device memory. It now records each offloaded parameter's `data_ptr` before the yield and re-offloads when the marker is lost or the pointer moved | fork-local | carried |
| `spec decode: carry the target's allocator settings onto the draft model config` | drafters build their config with the draft `ModelConfig` swapped in, which reruns validation against it. The draft never inherited `enable_cumem_allocator` or `enable_sleep_mode`, so with a KV connector and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` the connector guard saw the cumem allocator as off and rejected the drafter's config at engine init, although the target had it on. Both settings are process-wide, so the draft `ModelConfig` now takes them from the target where it is constructed | fork-local | carried |

## Qwen3.8 patches

### 27B stack

Upstream v0.34.0 and later absorb the thinking-budget wrap-up sentence: the
fork's `VLLM_THINKING_WRAPUP_TOKEN_IDS` env and its forced `</think>`
close are replaced by upstream's `reasoning_end_str`, with the total
reasoning length becoming budget plus phrase. Nothing fork-local
remains for the 27B stack on this base.

### Flash-Next

Upstream v0.34.0 and later serve FP8 E4M3 KV for the QSA family on SM8x directly:
the below-SM89 byte decode rides a uint8 cache view with folded scales
inside upstream's kernel, and the warmup is capability-aware, so the
fork's software-decode and unfused-write patches are absorbed and not
carried. With [#70349](https://github.com/vllm-project/vllm/pull/70349),
v0.35.0 also takes FP8 Q on an FP8 cache, so Q rounds
to e4m3 at unit scale and the sidecar below scales K and V only. What
this fork still adds for Flash-Next is the NVFP4 QSA cache on SM8x
below SM89, calibrated static KV scales and the calibration tooling.

| commit | what it does | origin | status |
| --- | --- | --- | --- |
| `QSA: static KV scale sidecar loader` | `VLLM_QSA_KV_SCALES` applies calibrated scalar K/V dequant scales from a JSON sidecar after checkpoint weights are placed and before profiling or cudagraph capture, filling both the `_k_scale`/`_v_scale` tensors the cache writer quantizes with and the float mirrors the sparse-attention kernel folds into its scales, so a sidecar that fills only one form cannot decode at scale 1.0 against a calibrated writer. Fail-closed: partial coverage under strict mode, non-scalar, non-positive or non-finite values, and non-fp8 layers all raise; sidecar names absent from the local module are skipped under pipeline parallelism (they belong to another rank's stage) while strict coverage of local layers still holds | port of [halt95/qwen38-flash-next-3090s](https://github.com/halt95/qwen38-flash-next-3090s) reader design (Apache-2.0), re-authored onto the upstream weight-load seam | carried, re-authored; GPU proof G4 open |
| `QSA: serve the NVFP4 KV cache below SM89` | SM8x GPUs below SM89 have no fp8e4nv type and no `cvt.e2m1x2`, so the NVFP4 QSA cache was gated to SM89 and up. Store and read the same layout there with integer conversions: the per-16 E4M3 scale encodes with round-to-nearest-even in integer math and returns the rounded value for the E2M1 midpoints, selected by a constexpr so SM89 and up keep the native cast, and the E4M3 scale bytes and E2M1 nibbles decode to fp16 in integer math below SM100, with `0x7F` scales staying NaN. NVFP4 attention below SM89 routes to the Triton split-K kernel, which has no other SM89 dependency, and warms up there. The fused prepare writer stays off below SM89 through its existing uint8 gate, so the unfused store kernel is the writer there | fork-local | carried |
| `QSA: KV clip counter and absmax calibration tooling` | `VLLM_QSA_KV_COLLECT` records a GPU-side running absmax of the pre-quantization BF16 K/V per layer, persisting per-rank JSON for an offline fail-closed merge into the sidecar (`scale = absmax × margin / 448`). `VLLM_QSA_KV_CLIP_COUNT` counts K/V elements that would saturate E4M3 after scaling, the under-coverage guard for a calibrated sidecar, with per-layer totals drained once at engine shutdown. The clip counter covers K and V only, since Q rounds to e4m3 at unit scale upstream. `VLLM_QSA_KV_CLIP_READER` adds a live reader restricted to diagnostic `--enforce-eager` boots: CUDA forbids sync reads, pinned-host allocation, stream creation and event queries from another thread during graph capture, and no API exposes capture state to that thread. Both readers read the BF16 K/V that only the unfused writer materializes, so `use_fused_qsa_prepare` gains a calibration switch that forces the unfused writer while either is armed | port of halt95's collector/counter design, margin 1.10 rationale from their clip-count measurements | carried, re-authored; CUDA-only tests run in G6 |

## Gemma-4 patches

Gemma-4 (31B-it, W8A16 + FP8-KV checkpoints) has a 256-dim QK head and
512-dim value head, FlashInfer's large-head class. Measured against
FlashInfer 0.7.3, the precompiled sm80 cache covers e4m3 at head_dim 256
only, so the model's 512-dim value head under fp8 KV has no FlashInfer
kernel on SM8x and fp8-KV serving rides the Triton path; text-only
FlashInfer serving needs a bf16 KV cache there. The image now ships
upstream's FlashInfer 0.7.6.post1, and this coverage has not been
re-measured on it.

| commit | what it does | origin | status |
| --- | --- | --- | --- |
| `triton attention: serve FP8 KV on SM80+ via e5m2 storage` | stock gates the Triton FP8 KV path on SM89+ because triton cannot compile fp8e4nv below SM89. On SM80/SM86, quantized KV instead serves as e5m2 storage, which triton compiles natively there: the backend gate drops to SM80, the impl resolves its fp8 view dtype to e5m2 below SM89, the cache-store wrappers quantize K/V in torch (round-to-nearest-even, since triton's implicit e5m2 cast rounds ties away from even) and view the caches as e5m2 so the kernel's is-fp8 input branch stores raw bytes, and decode dequantizes e5m2 tiles in software. Attention layers skip QuantFP8 query setup when the storage dtype was substituted (an fp8 Q pointer makes the unified kernel cast K/V tiles to fp8e4nv, which does not compile below SM89), and a calibrated fp8 checkpoint accepts the explicit fp8_e5m2 config only on CUDA below SM89 with the layer on the Triton backend, where e5m2 is the only fp8 KV flavor triton compiles. Scales calibrated for e4m3 semantics carry no range risk in e5m2 storage. Every other platform, capability and backend keeps upstream's raise. On CUDA below SM89, fp8-KV launches pin num_stages to 1 and halve the prefill tile for heads above 256, keeping head_dim-512 tiles inside the SM80/86 shared-memory limit. SM89 and SM90+ keep upstream's launch parameters | fork-local | carried; SM8 large-head fp8 probe pending GPU verification |

## Rebase policy

Each upstream release: check which patches upstream has absorbed
(`git merge-base --is-ancestor <upstream-sha> <tag>`), re-port the rest.
Patches here exist to be deleted: the permanent fixes are the
fork-local ones until upstream takes them.

<!-- fork-preamble-end -->

<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vLLM website to help you get started with vLLM. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, Intel GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, Iluvatar CoreX GPU, and more.

vLLM seamlessly supports 200+ model architectures on Hugging Face, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv pip install vllm
vllm download-kernels  # precompiled kernels for faster startup
```

Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)
