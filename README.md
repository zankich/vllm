<!-- markdownlint-disable MD001 MD041 -->
<!-- fork-preamble-start -->
# zankich/vllm: fork of vllm-project/vllm

Fork of vLLM carrying model-specific enablement and fixes
(Qwen3.8-Flash-Next and Qwen4-35B-A3B, Mistral 5, Gemma-4) plus
cross-model patches for
KV-offload integrity and restore correctness, HiSparse under pipeline
parallelism, FP8 KV serving on SM80-class GPUs and fixes to the upstream
Anthropic `/v1/messages` endpoint. Upstream vLLM is excellent; this fork
exists to carry fixes that had not shipped in a release at deploy time.

This branch, `v0.36.0z-nightly`, sits on the upstream nightly
`fc6955592016`, not on a release tag. See what it changes with:

```bash
git log fc6955592016..HEAD --oneline    # everything on top of the nightly
git log fc6955592016..HEAD --stat       # full delta of the nightly
```

Pre-built images: [zankich/vllm-openai on Docker Hub](https://hub.docker.com/r/zankich/vllm-openai/tags).
Each `X.Y.Zz` tag is built from the matching `vX.Y.Zz` branch tip with
the root `Dockerfile`. This branch publishes
`zankich/vllm-openai:0.36.0z-nightly-rc<n>`, built with the same
`Dockerfile` on the nightly base image, and the highest `rc` is the one
to pull. `latest` is moved by hand and trails the release branches, so it
does not point at an image of this branch.

## Branches

- `v0.36.0z-nightly`: current, on the upstream nightly `fc6955592016`. Carries the patches of `v0.35.0z` and `v0.35.0z-qwen4` that upstream has not absorbed, plus Mistral 5 on SM8x. Status: verified and serving on SM86, see Verification. There is no `v0.36.0z` branch, see Rebase policy.
- `v0.35.0z-qwen4`: previous nightly branch, on the upstream nightly `a7969e711d0c`
- `v0.35.0z`: previous release branch, on the v0.35.0 tag
- `v0.34.0z`: previous release branch, on the v0.34.0 tag
- `v0.33.0z`: previous release branch, on the v0.33.0 tag

In the tables below, "carried" is a patch from an earlier branch adapted
to this base, and "new" is a fix first made on this branch. A status
that says "not run" names a check that has not run on this base.
Verification lists what ran and on which cards.

## Cross-model patches

Apply to every model this fork serves.

### KV offload

| commit | what it does | origin | status |
| --- | --- | --- | --- |
| `kv_offload: add the integrity record module` | key-bound checksum records, the xattr probe and the guarded removal of a rejected block live in `vllm/v1/kv_offload/integrity.py`, which the CPU tier and the fs tier both import. `block_checksum(key, payload)` is the on-disk record function, and `remove_block` logs `integrity-<reason> removed <path>` | fork-local | carried |
| `kv_offload cpu: verify slot checksums before serving a hit` | nothing detected a CPU slot whose bytes changed after its store completed. Under tiered offloading the CPU primary tier now records a checksum of the key and the slot bytes when a store completes and verifies it on a request's first lookup of a ready chunk that nothing references. A mismatch evicts the chunk, emits a removal event and answers MISS. The records live in memory only, and plain CPU offloading without tiers does not take them | fork-local | carried |
| `kv_offload: hash CPU slot checksums in parallel` | the CPU tier hashed whole slots on the scheduler thread. It now hashes 1 MiB slices on a pool of at most four threads and combines the key with the slice digests. The on-disk record of the fs tier is unchanged | fork-local | carried |
| `kv_offload cpu: do not recreate request state for a lookup after finish` | a store can complete after its request finished, and the cascade to a secondary tier then looks the key up again. That lookup recreated per-request state that nothing removed and logged a late-use warning for every such store. It now verifies the slot and records nothing | fork-local | carried |
| `kv_offload cpu: pin committed keys and signal keys that vanish before their load` | the CPU tier could evict a committed plan's keys between the commit and a deferred `prepare_load`. `commit_hits` now pins the readable keys of the plan, a store that completes pins its key for every plan that waits for it, and the load, the end of the request or the end of a step that no longer needs the plan releases them. A cache reset drops the pins with the cache, so `prepare_load` checks every key before it takes any reference and raises `OffloadKeyVanishedError` for one that is absent or pending again | fork-local | carried |
| `kv_offload fs tier: bind payloads to their keys and verify partial loads` | the fs tier addressed its files by path only, so full-length bytes stored under the wrong key restored without an error. Each file a store creates now carries a key-bound checksum in a `user.vllm_kv_integrity` xattr. A load checks the record and the storage identity before the read and the checksum after it, also for the blocks a partly failed batch did read, and keeps only the verified blocks before a mismatch. A store compares the bytes with the primary tier's checksum and refuses to persist them when they differ. It writes no record over a file that already existed. A writable tier refuses to start on a filesystem without user xattrs, and a tier that cannot write treats a bad record as a miss and leaves the file to its owner | fork-local, Linux-only | carried |
| `kv_offload cpu: serialize shared-region registration and reclaim orphaned regions` | concurrent host registration of the shared region by several ranks fails intermittently on some drivers. Each registration call now holds an exclusive flock on a `.reglock` file beside the region and releases it before the pace sleep, and a failed call unregisters the chunks registered before it. An engine killed before it unlinks its region also left the `vllm_offload_*.mmap` files in `SHM_PATH`, where they used up the shared memory of the next start. Every rank now holds a shared flock on the region's first file, and a start reclaims each region whose lock nobody holds. Empty region files and lock files younger than 90 seconds are left alone, since they can belong to an engine that is starting. The sweep runs before any free-space check, so a start beside a large orphan does not fail with "Insufficient space", and its waits are bounded: a dangling symlink at a region path raises, and a sweep that waits 60 seconds for the `SHM_PATH` lock warns and goes ahead | orphan reclaim after [#54124](https://github.com/vllm-project/vllm/pull/54124), closed unmerged. The rest is fork-local | carried. Four workers attached to one region with no registration failure, the dedicated registration check has not run |
| `offloading connector: restore accounting and vanished loads` | a key that left the CPU tier between the lookup and the load now fails that load as a whole. Every worker reports the request as a failed receive, and `kv_load_failure_policy` decides whether it ends with an error, the default, or recomputes. A synchronous load cannot be undone and raises an error that names the request. Each restore also logs one debug line with its token arithmetic, and an error when the restored extent exceeds the request or the loaded chunks fall short of it | fork-local | carried |
| `kv connector: aggregate onto a copy of the shared empty output` | prevents one step's transfer results from showing up on every later empty output when an in-process caller aggregates the workers' outputs | fork-local | new |
| `kv_offload tiering: a corrupt slot found while cascading costs a miss` | prevents a CPU slot that fails its checksum on the way to a secondary tier from stopping the engine with an assertion error | fork-local | new |
| `kv_offload: hash the cross-check on its own thread` | prevents the scheduler from waiting behind the fs tier's store checks on the checksum pool, and a failed hash from leaving a store half completed | fork-local | new |
| `offloading connector: a drain waits for commit pins to go` | prevents the last chunks of a finished request from being dropped when the CPU tier is full of chunks pinned for a request that is about to load them | fork-local | new |
| `kv_offload: keep a verified prefix and name a lost key` | prevents a payload file that disappears during a load from discarding the verified blocks ahead of it | fork-local | new |
| `kv_offload tiering: settle a promotion whose hashing fails` | prevents a promotion from a secondary tier whose checksum pass raises from leaving its chunks pending forever. The write now fails and the error is raised | fork-local | new |

### HiSparse

| commit | what it does | origin | status |
| --- | --- | --- | --- |
| `hisparse: size the host pool once for every pipeline stage` | upstream refuses HiSparse with pipeline parallelism. Every stage now derives its host block count from the whole model's layers, so the stages agree on the count while each pins only its own layers' memory. A stage without host layers raises an error that names its layer range in numeric order. The combination with `auto_total_host_mem_gib` stays refused, because the indexer's share of that budget is sized from one stage's layers | fork-local | carried |
| `hisparse: place hot units on the least-filled of the fewest groups` | hot cache groups were filled in layer order, which could leave a group wholly on one pipeline stage. Each unit now joins the group that holds the fewest bytes, which evens out the groups. A stage with fewer units than there are groups still holds no layer of some groups. It also changes which layers share a group on a single stage | fork-local | carried |
| `hisparse: size slot-mapping staging with room for two forwards` | sizes the pinned staging buffer for twice the rows of one forward. A step stages one forward, so the second half is headroom | upstream PR [#73397](https://github.com/vllm-project/vllm/pull/73397), closed unmerged | carried, the HiSparse e2e tests have not run |
| `hisparse: gather device rows into the staging buffer without a temporary copy` | the gather built a temporary copy as large as its payload, enough to run a small card out of memory. It now selects the rows straight into the destination and rejects a source layout it cannot address | fork-local | carried, the gapped-source comparison and the peak-allocation check have not run |
| `hisparse: snapshot hot-buffer counters every second instead of every 2000 calls` | at a few steps per second most stats intervals held no snapshot, so the hit, miss and transfer counters read zero | fork-local | carried, the HiSparse e2e tests have not run |
| `offloading connector: offload every device prefix group under HiSparse` | the connector stored only the indexer group. On hybrid models the linear-attention state groups were then lost once evicted, which capped every prefix hit at the shortest group. It now stores every prefix-cacheable group that lives on the device | upstream PR [#73372](https://github.com/vllm-project/vllm/pull/73372), open | carried, a boot with the tiers on an MLA model has not run |
| `offloading connector: overlay HiSparse groups in one CPU chunk row` | a CPU chunk holds the blocks of one group, but its row was as wide as all offloaded groups together. The row is now as wide as the largest group's share on any stage, so the CPU tier holds more chunks and the scheduler and the workers agree on the size with uneven stages. With `blocks_per_chunk` above 1 this changes the byte order inside a chunk | fork-local | carried, a boot with the tiers on an MLA model has not run |
| `offloading connector: name the HiSparse row layout in the storage namespace` | prevents two deployments that lay out a chunk differently, for example with another split of layers over the pipeline stages, from sharing a storage directory and restoring another layer's bytes. Under HiSparse without `canonical_layout` the directory name of the fs and object tiers now covers the row layout, so directories written before this change are not reused and can be deleted. Every other directory keeps its name | fork-local | new |
| `hisparse: cap a partial import at admission like a cold prefill` | a request that restores the first part of its prompt from an offload tier was admitted only if the device pages of all the rest fit the GPU pool at once, so a long remainder waited forever and held up the queue. Imports now use the in-flight window that caps a cold request, and a finished import no longer pins the GPU copies of a local hit that admission counted as free | fork-local | new |

### Serving, loading and communication

| commit | what it does | origin | status |
| --- | --- | --- | --- |
| `anthropic: messages API metrics and usage-details parity` | the per-request metrics that `/v1/chat/completions` reports, timing and speculative decoding, were dropped by `/v1/messages`. The response and the final `message_delta` event now carry the same `metrics` field, left out when there is nothing to report. With prompt token details enabled, every streamed chunk that carries usage also carries the cached and created token split, where upstream sets it on the first and the final one. HTTP 529 maps to `overloaded_error`, which clients retry | fork-local | carried |
| `anthropic: continue a final assistant turn on /v1/messages` | a request whose last message is an assistant turn with text is a prefill: the model continues that text instead of starting a new reply. The conversion never set `continue_final_message`, so the prefill was closed and answered as history. DeepSeek V4 is an exception with the Python renderer, which does not read `continue_final_message` and still closes the turn, as upstream does; the Rust renderer continues it. With a reasoning parser that starts in reasoning and has no turn boundary tokens (`kimi_k2`, `deepseek_v4`, `deepseek_r1`, `minimax_m2`, `step3`), a non-streamed prefill whose prompt already closes reasoning returns the continuation as a thinking block. The Qwen parsers are not affected. A turn that calls tools stays closed history, and `count_tokens` applies the same rule so it counts the prompt the request renders | fork-local | carried |
| `platforms: custom all-reduce over PCIe P2P` | `NvmlCudaPlatform.is_p2p_fully_connected` accepts NVLink or PCIe P2P read and write on every pair, and only custom all-reduce consults it, so PCIe-only boxes whose every pair has working P2P keep the one-shot IPC path at world_size > 2. Readers of `CustomAllreduce.fully_connected`, including the `deepseek_v41` model, `mhc` and Ampere specialized-decode paths, see that P2P-scoped answer. `is_fully_connected` stays upstream's NVLink-only answer for its direct callers: the PP copy engine, symmetric-memory EPLB, the `muse_spark` `gemm_rs` peer path and the `deepseek_v41` engram peer paths. The vendored NVML P2P caps READ constant carried a trailing comma that made it a tuple, which the P2P probe's first ctypes query would reject. It is now an int. Known defect: with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` the workers die in `custom_all_reduce.cuh`, and no check refuses the combination. Expert-parallel groups stay off custom all-reduce, as upstream has them | fork-local | carried |
| `model loader: re-offload a UVA parameter whose .data was rebound` | `replace_parameter` keeps the Parameter object and rebinds `.data` when a repacked tensor does not fit the old storage, so the UVA-offloaded marker survives on a parameter whose data is now a fresh device tensor. The loading context read the surviving marker as still offloaded and skipped the re-offload, leaving repacked expert weights resident in device memory. It now records each offloaded parameter's `data_ptr` before the yield and re-offloads when the marker is lost or the pointer moved | fork-local | carried |
| `offloader: name single decoder layers in cpu_offload_params` | a selector such as `layers.3.mlp.experts` matched nothing, because the offloader never saw layer names. It now offloads the named layers only, on both backends | fork-local | new |
| `offloader: build the drafter's target embedding in CPU memory` | the copy of the input embedding that the last pipeline stage builds for the drafter was allocated on the device before it was offloaded, which ran a small card out of memory during the load under the cumem allocator | fork-local | new |
| `spec decode: carry the target's allocator settings onto the draft model config` | drafters build their config with the draft `ModelConfig` swapped in, which reruns validation against it. The draft never inherited `enable_cumem_allocator` or `enable_sleep_mode`, so with a KV connector and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` the connector guard saw the cumem allocator as off and rejected the drafter's config at engine init, although the target had it on. Both settings are process-wide, so the draft `ModelConfig` now takes them from the target where it is constructed | fork-local | carried |
| `[Spec Decode] Allow draft_lm_head_quantization with an fp32 target head (#75378)` | `draft_lm_head_quantization` in `--speculative-config` was refused for a checkpoint that asks for fp32 logits, Mistral 5 among them. The drafter's quantized copy of the shared head now computes in its own dtype and casts to the head's | upstream [#75378](https://github.com/vllm-project/vllm/pull/75378), merged after this branch's base, picked unchanged | new, dropped with the next base |

## Qwen patches

### Qwen3.8-27B

Upstream's `reasoning_end_str` covers the thinking-budget wrap-up
sentence: the fork's `VLLM_THINKING_WRAPUP_TOKEN_IDS` env and its forced
`</think>` close are gone, and the total reasoning length is budget plus
phrase. Nothing fork-local remains for Qwen3.8-27B on this base.

### Qwen3.8-Flash-Next and Qwen4-35B-A3B

Both checkpoints run on the same `qwen4_exp` implementation, so these
patches apply to both. Upstream serves both quantized QSA caches on SM8x
by itself. FP8 E4M3 has been there since v0.34.0, and
[#73459](https://github.com/vllm-project/vllm/pull/73459) adds NVFP4,
so the fork's own NVFP4 patch is not carried. What this fork still adds
is continuing a final assistant turn, calibrated static KV scales and the
calibration tooling. The qwen4 renderer is selected automatically for
Qwen4-35B-A3B, and Qwen3.8-Flash-Next takes it with
`--tokenizer-mode qwen4`.

| commit | what it does | origin | status |
| --- | --- | --- | --- |
| `qwen4 renderers: continue a final assistant turn` | both the Rust frontend's qwen4 renderer and the Python one refused `continue_final_message`, so assistant prefill on `/v1/messages` and `continue_final_message` on `/v1/chat/completions` returned 400. A final assistant turn now renders as the checkpoint encoder renders it without its closing `<\|im_end\|>` and newline, leaving the turn open for generation. As in the encoder, the turn's outer whitespace is trimmed, and a prefill with no reasoning carries an empty `<think></think>`, so the continuation runs with thinking skipped. The image rebuilds `vllm-rs` from this branch's `rust/` tree | fork-local | carried |
| `qsa: static KV scales, calibration tooling and topology guards` | `VLLM_QSA_KV_SCALES` names a JSON sidecar of calibrated K and V scales, applied after the checkpoint weights load and before profiling or graph capture. It fails closed: a local layer the sidecar misses, a value that is not a finite positive number and a layer whose cache is not FP8 all raise, while names that belong to another pipeline stage are skipped. `VLLM_QSA_KV_COLLECT` records the largest K and V values per layer, and the scripts under `calib/` merge them into a sidecar. `VLLM_QSA_KV_CLIP_COUNT` counts values that would saturate after scaling and logs the totals at shutdown. `VLLM_QSA_KV_CLIP_READER` logs them live and is only safe with `--enforce-eager`. The collector and the counter turn the fused prepare off, because it never exposes the unquantized K and V | port of the [halt95/qwen38-flash-next-3090s](https://github.com/halt95/qwen38-flash-next-3090s) reader, collector and counter design (Apache-2.0) | carried |

## Mistral 5 patches

Upstream serves Mistral 5 on SM90 and up. These twelve commits run it on
SM8x, keep the prefix cache of `/v1/messages` clients that send a system
message with every turn, make the thinking budget work, opt the model in
to upstream's rank-local sampling under tensor parallelism, shorten the MTP
drafter's share of a prefill and score long contexts faster on SM8x.

| commits | what they do | origin | status |
| --- | --- | --- | --- |
| `[Model] Score the FP8 DSA indexer on SM8x with the SM80 CuTe DSL logits`, `[Model] Allow Mistral 5 on SM8x with a 16-bit KV cache`, `[Model] Support the Mistral 5 fp8_ds_mla KV cache on SM8x` | DeepGEMM has no SM8x kernels for the sparse indexer and Triton has no FP8 E4M3 below SM89. The indexer now scores on the SM80 CuTe DSL kernel there, and the Mistral 5 kernels encode and decode E4M3 with integer operations that match the SM89 conversions bit for bit. Both a 16-bit and an `fp8_ds_mla` KV cache serve. On SM8x the indexer supports the FP8 index cache only, without candidate blocks or context parallelism | fork-local | carried |
| `[Frontend] Keep inline system turns that close themselves in /v1/messages`, `[Frontend] Render a Mistral system message after a turn as a user turn` | a system message in the middle of a conversation was merged into the leading system prompt, so every per-turn reminder changed the prompt prefix and missed the prefix cache. It now stays in place for Mistral tokenizers that render it as its own block. `mistral_common` rejects a system message right after an assistant or tool message, so that one renders as a user turn at its position | fork-local | carried |
| `[Bugfix] Match Mistral reasoning markers by special token ID` | the Mistral tokenizer encodes `[THINK]` and `[/THINK]` as literal text, so the reasoning config held token IDs that never appear in a request and `thinking_token_budget` had no effect. The markers now map to their special token IDs | fork-local, upstream has [#76178](https://github.com/vllm-project/vllm/pull/76178), [#75145](https://github.com/vllm-project/vllm/pull/75145) and [#64372](https://github.com/vllm-project/vllm/pull/64372) open for the same bug | carried, dropped once upstream takes one |
| `mistral5: opt in to draft local argmax and batch-sharded sampling` | under tensor parallelism every draft and target step gathered logits over the full vocabulary from all ranks, because the Mistral 5 classes implemented neither of upstream's opt-in hooks. The MTP drafter now implements `get_top_tokens`, so `use_local_argmax_reduction` in `--speculative-config` exchanges one value and index pair per rank and row for a greedy draft. The text model implements `compute_logits_local` and the Pixtral wrapper forwards it, so with `--enable-batch-sharded-sampling` each rank samples its own slice of the batch. Both stay off unless configured | fork-local | new |
| `mistral5: finish only the sampled rows of a draft prefill` | the MTP drafter ran its output projection and its FFN over every row of a prefill chunk, although the speculator samples a draft prefill at each request's last token only. The last draft layer still runs its indexer and attention over every row, so the KV cache is complete, and now finishes only the rows that upstream's `set_prefill_rows` hook names. It applies to passes of at least twice `--max-num-seqs` rows and stays off under prefill context parallelism, data parallelism and torch.compile | fork-local | new |
| `deepseek_v41: pack rows of 4 heads in the SM80 indexer logits`, `sparse indexer: score one request's prefill rows together on SM8x`, `sparse indexer: score one request's decode rows together on SM8x`, `tests: SM80 logits write nothing past a row's length or the last row` | the SM80 indexer kernel scored rows of 16 heads, so the 4 heads of Mistral 5 were padded with 12 empty ones, and every row decoded all of its request's keys again. It now takes 4 heads as they are, and consecutive rows of one request share a thread block and the keys it decodes: up to 16 rows of a prefill chunk that holds one request, and the rows of one request in a decode step where every request has the same number of rows. Scores are unchanged. A decode graph fixes that layout at capture, so on SM8x the sparse indexer now declares its graphs valid for uniform batches only | fork-local | new |

## Gemma-4 patches

Gemma-4 (31B-it, W8A16 + FP8-KV checkpoints) has a 256-dim QK head and
512-dim value head, FlashInfer's large-head class. Measured against
FlashInfer 0.7.3, the precompiled sm80 cache covers e4m3 at head_dim 256
only, so the model's 512-dim value head under fp8 KV has no FlashInfer
kernel on SM8x and fp8-KV serving rides the Triton path; text-only
FlashInfer serving needs a bf16 KV cache there. The image now ships
upstream's FlashInfer 0.7.7, and this coverage has not been re-measured
on it.

| commit | what it does | origin | status |
| --- | --- | --- | --- |
| `triton attention: FP8 KV cache via e5m2 storage and e4m3 keying`, `kv connectors: name the fp8 format the Triton backend stores` | stock gates the Triton FP8 KV path on SM89+ because triton cannot compile fp8e4nv below SM89. On SM80 and SM86, per-tensor FP8 KV now serves as e5m2 storage, which triton compiles there: the cache-store wrappers quantize K and V in torch with round-to-nearest-even, and the kernel dequantizes them. Per-token-head FP8 KV still needs SM89+. Queries stay bf16 with e5m2 KV, and an FP8 query without its scale raises before the launch. KV transfer and offload identities name this storage `fp8_stored_as_e5m2`, so a host below SM89 never shares a transfer or a cache directory with an SM89+ host, which stores e4m3. A calibrated fp8 checkpoint accepts an explicit `fp8_e5m2` only on CUDA below SM89 with the layer on the Triton backend, and every other case keeps upstream's error. Below SM89, FP8 KV prefills skip upstream's tuned large-head launch, pin `num_stages` to 1 and halve the prefill tile for heads above 256, which keeps head_dim-512 tiles inside SM86's shared-memory limit. SM89 and up keep upstream's launch parameters | fork-local | carried |

## Verification

What ran on this base, by card:

- Four RTX 3090 Ti (SM86): the GPU-only tests of the carried patches, which cover the Triton FP8 KV path, the QSA FP8 KV cache, the Mistral 5 kernels and indexer, custom all-reduce over PCIe P2P, the model loader and the HiSparse unit tests. Mistral 5 and a HiSparse stack each served at tensor parallel 2 by pipeline parallel 2 with the CPU and fs offload tiers, compared against the previous image on a graded battery with needles up to 150k tokens. Mistral 5 serves from this image.
- Two RTX 3060 (SM86): Qwen4-35B-A3B with the FP8 QSA cache on two pipeline stages with HiSparse and the offload tiers. It serves from this image.
- One SM120 card: Qwen4-35B-A3B serves from this image. The SM120 kernel tests and a 250k-token HiSparse prompt have not run there.

Not run on any card: the HiSparse e2e tests, which need a sparse MLA model and SM90, a boot with the offload tiers on an MLA model under HiSparse, the gapped-source gather comparison with its peak allocation, the FlashInfer 0.7.7 large-head FP8 probe and the NVFP4 cases of the fused QSA prepare test on SM86.

Known issues:

- A HiSparse stack restores nothing from the fs tier after a restart. The previous image behaves the same and the cause is not found. Without HiSparse the fs tier restores after a restart.
- Custom all-reduce fails with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`.
- The NVFP4 QSA cache boots only with `VLLM_QSA_KV_SCALES` unset.
- Greedy output is not reproducible across boots, or within one boot, on the stacks above, so image comparisons use graded answers and logprob drift, not text equality.

## Differences from the earlier branches

Where this branch deliberately behaves or is built differently from
`v0.35.0z` and `v0.35.0z-qwen4`:

- SM80 and SM86 read the NVFP4 QSA cache through upstream's FlashInfer reader. The fork's Triton reader for them is gone.
- The image ships flashinfer-python 0.7.7, NCCL 2.32.3 and cuBLAS 13.8.2.12, the versions of the nightly.
- A restore that finds its chunks still being stored is deferred by upstream until every committed chunk is readable ([#71362](https://github.com/vllm-project/vllm/pull/71362)). The fork's own deferral is gone, and the restore ends with the same result.
- On SM120, tensor parallelism over 2, 4 or 8 cards runs upstream's FlashInfer PCIe IPC all-reduce ahead of the fork's custom all-reduce. Set `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` to turn it off. On SM8x upstream disables it, so the custom all-reduce over PCIe P2P is used there as before.
- A load whose key vanished reaches the scheduler through upstream's own failed-receive path ([#74963](https://github.com/vllm-project/vllm/pull/74963)). The fork only names the request.
- The layers of each pipeline stage and the scheduler's and workers' cache configs come from upstream's `plan_kv_cache`. The fork adds the whole model's layer specs to a group, which the HiSparse host pool sizing reads. HiSparse with pipeline parallelism and `auto_total_host_mem_gib` is refused.
- The registration lock lives in `vllm/v1/kv_offload/cpu/endpoints/local.py`, where upstream moved host registration.
- The Mistral 5 patches no longer lower a capability gate in `sparse_mqa.py`, because upstream removed it.
- The image reports `0.36.0z-nightly-rc<n>` for `vllm.__version__` and `vllm-rs --version`. `__version_tuple__`, the commit ID and pip's metadata stay those of the nightly.
- Three Mistral fixes come from upstream instead of the fork: the Mistral 5 MTP shortcut ([#75718](https://github.com/vllm-project/vllm/pull/75718)), vision encoder data parallelism ([#71968](https://github.com/vllm-project/vllm/pull/71968)) and `tool_calls` handling ([#75904](https://github.com/vllm-project/vllm/pull/75904)).
- Expert-parallel groups do not use custom all-reduce, as upstream.

## Rebase policy

Each upstream release: check which patches upstream has absorbed
(`git merge-base --is-ancestor <upstream-sha> <tag>`), re-port the rest.
Patches here exist to be deleted: the permanent fixes are the
fork-local ones until upstream takes them.

Upstream `v0.36.0` is skipped. Its release branch left main at
`v0.36.0rc0`, 564 commits before the nightly this branch sits on. Mistral 5
entered main after that point and was never carried onto the release
branch, so a port to the tag would move backwards and lose a model this
fork serves. This branch stays the 0.36 line, and the next port targets
the first upstream release that contains `fc6955592016`.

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
