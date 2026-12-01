# SM120 overlay

vLLM's Inkling-2-Mini day-0 image (`vllm/vllm-openai:inkling-2-mini`, vLLM `0.1.dev25855+g7cb5dae22`) builds its compiled
core library (`_C_stable_libtorch`) for sm_80, sm_89, sm_90 and sm_100 only, with no PTX to fall back on. The RTX 5090
is sm_120. Inkling-2-Mini's own kernels are Triton and Gluon and run there, but these paths reach the compiled core and
fail with `cudaErrorNoKernelImageForDevice`:

| Path | Fix |
| --- | --- |
| The DSpark drafter writes its KV cache with `reshape_and_cache_flash` | `kv_write_sm120.py`: the same scatter as a Triton kernel; `patch_dspark.py` routes the drafter's `_write_kv` to it on SM12x with the unquantized cache |
| At tensor parallel 2, `VocabParallelEmbedding` uses the fused `ops.vocab_parallel_embedding` | `patch_embedding.py`: on SM12x, vLLM's unfused path (masked lookup, then all-reduce), which computes the same values |
| The DFlash2 drafter's context-KV precompute calls `rotary_embedding`, the grouped and hidden `rms_norm` and, through `_custom_ops`, `reshape_and_cache_flash`; Qwen3MLP reaches `silu_and_mul` | `patch_dflash2_sm120.py` (r15): Triton RoPE and norm kernels, the cache write routed to the same scatter, and the MLP activation via `--compilation-config {"custom_ops":["-silu_and_mul"]}` |
| FlashAttention's fa3 kernels, the draft's default backend | `"attention_backend":"TRITON_ATTN"` in the speculative config |
| vLLM's custom all-reduce | `--disable-custom-all-reduce` in `scripts/serve.sh` (NCCL) |

FlashInfer's warmup autotune also profiles kernels with no sm_120 build; `scripts/serve.sh` turns it off.

Each patch script checks its input files' SHA-256 and requires a unique match for each replacement anchor. A base
package with different source files fails the build at these checks. The scatter covers the
unquantized KV cache only: on SM12x an fp8 drafter cache is refused at startup instead of reaching the missing kernel.
The target's cache can be fp8 (Inkling's own kernels write it); `scripts/serve.sh` keeps the drafter's in bf16 with
`"kv_cache_dtype":"auto"` in the speculative config.

## Images

[`Dockerfile`](Dockerfile) has six stages, and [`scripts/build-image.sh`](../scripts/build-image.sh) builds the two that are served and the rollback:

| Stage | Contents | Tag | Served by |
| --- | --- | --- | --- |
| `r14` | the day-0 base plus the patches from `patch_dspark.py` to `patch_ropetable.py` below | not tagged | (common base of the others) |
| `r28` | `r14` + the four upstream fixes in [`upstream/`](upstream) (r26) + `patch_prefill_split.py` (r28) | not tagged by the build script (`--target r28` builds it) | the DSpark default on the morning of 2026-12-01; base of `r29` |
| `r29` | `r28` + `patch_dbo_keep_pcie.py` (r29) | not tagged by the build script (`--target r29` builds it) | the DSpark default on the afternoon of 2026-12-01; base of `r30` |
| `r30` | `r29` + `patch_ordered_gemm.py` and the GEMM gate `gpu_gate_gemm.py` at `/opt/inkling2/` (r30) | `inkling2-rtx5090:sm120-r30` (`scripts/build-image.sh r30`) | the DSpark default on the evening of 2026-12-01; the rollback for `r31` |
| `r31` | `r29` + `patch_verify_shard.py` (r31), then `patch_ordered_gemm.py` (r30); both gates, `gpu_gate_gemm.py` and `gpu_gate_verify_shard.py`, at `/opt/inkling2/` | `inkling2-rtx5090:sm120-r31` | `scripts/serve.sh` with the default DSpark drafter (measured 2026-12-01) |
| `r15` | `r14` + `patch_dflash2_sm120.py` | `inkling2-rtx5090:sm120-r15` | `DRAFTER=dflash2` (`scripts/build-image.sh dflash2`, measured 2026-11-24) |

## Patch order

Paths below are relative to the installed `vllm` package. `None` in the predecessor column means the patch hashes the clean base file. The Dockerfile copies `kv_write_sm120.py` and `decode_sm120.py` into `models/inkling2/nvidia/ops/` before applying the patches.

| Patch in Dockerfile order | Files edited | Predecessors whose output it hashes | Runtime switch or guard | Required or optional |
| --- | --- | --- | --- | --- |
| `patch_dspark.py` | `models/inkling2/nvidia/dspark.py` | None | SM12x DSpark KV scatter. Uses the unquantized drafter cache. | Required for DSpark on the pinned SM120 base. |
| `patch_bss.py` | `models/inkling2/nvidia/model.py`, `models/inkling2/speculator.py` | None | `--enable-batch-sharded-sampling` uses `compute_logits_local`. | Optional for basic serving. Required for batch-sharded sampling and by the draft-sharding build. |
| `patch_decode.py` | `models/inkling2/nvidia/loop.py`, `models/inkling2/nvidia/sconv.py` | None | Shape-selected SM12x bf16 GEMVs with cuBLAS fallback. No launch flag. | Optional performance patch. |
| `patch_sched.py` | `v1/core/sched/scheduler.py` | None | Positive `VLLM_DECODE_STEP_BUDGET` below the step budget caps chunks during decode. | Optional at runtime. Required by the conv-page build. |
| `patch_convpage.py` | `models/inkling/nvidia/sconv_swa_attn.py`, `v1/core/sched/scheduler.py` | `patch_sched.py` for the scheduler | `VLLM_INKLING_CONV_PAGE=1` with `--block-size 64` and the [cache and TP guards](../docs/CONFIGURATION.md#knobs). `VLLM_INKLING_CONVPAGE_PROBE=1` enables diagnostic logs. | Optional cache and diagnostics patch. |
| `patch_embedding.py` | `model_executor/layers/vocab_parallel_embedding.py` | None | SM12x disables the fused TP embedding path. | Required for the pinned SM120 TP2 path. |
| `patch_draftshard.py` | `models/inkling2/nvidia/dspark.py`, `models/inkling2/speculator.py`, `v1/worker/gpu/model_runner.py`. Hashes `v1/worker/gpu/sample/gumbel.py` and uses it to generate `v1/worker/gpu/sample/inkling_draftshard.py`. | `patch_dspark.py` for DSpark, `patch_bss.py` for the speculator | `VLLM_INKLING_DRAFT_SHARD=1` with a supported TP2 DSpark layout and batch-sharded sampling. | Optional performance patch. |
| `patch_lora.py` | `models/inkling2/nvidia/lora.py`, `models/inkling2/nvidia/model.py`. The build also checks vLLM's Punica metadata keeps its `no_lora_flag_cpu` contract. | `patch_bss.py` (hashes `model.py` after it) | `VLLM_INKLING_LORA_SKIP=1` skips the attention LoRA delta in steps with no adapter request; `VLLM_INKLING_LORA_HEAD=1` keeps the Inkling logits head when `lm_head` is not a LoRA target. Both only matter with `--enable-lora`. | Optional performance patch (r13). Do not combine with `--specialize-active-lora`. |
| `patch_ropetable.py` | `models/inkling2/nvidia/dspark.py`, `models/inkling2/nvidia/ops/dspark.py` | `patch_dspark.py` and `patch_draftshard.py` (hashes `dspark.py` after them) | `VLLM_INKLING_DRAFT_ROPE_ONTHEFLY=1` at model load. | Optional memory patch (r14). |
| `upstream/pr70246.diff`, `pr69452.diff`, `pr69288.diff`, `pr61087.diff` (stage `r28`, applied with `patch -F0`) | `models/inkling2/nvidia/ops/sconv.py`, `models/inkling2/nvidia/ops/attention_sm90.py`, `models/inkling2/nvidia/ops/trtllm_bmm.py`, `lora/ops/triton_ops/lora_shrink_op.py` | None: no earlier patch edits these files; `patch` refuses any hunk that does not apply exactly | None. #70246 fixes short-conv prefill tiles that end in padding; #69452 and #69288 stop Triton from recompiling these kernels for new prompt sizes; #61087 caps the LoRA shrink split-K (adapter only). | Required by `patch_prefill_split.py`, which pins the #69452 output of `attention_sm90.py`. |
| `patch_prefill_split.py` (stage `r28`) | `models/inkling2/nvidia/attention.py` (three insertions); writes `models/inkling2/nvidia/ops/attention_prefill_sm120.py`. Reads `ops/attention_sm90.py` and `ops/attention.py` without editing them. | `pr69452.diff` for `attention_sm90.py`; the two other inputs are the base files. It also pins both outputs. | `VLLM_INKLING_PREFILL_SPLIT=1` and `VLLM_INKLING_PREFILL_SHORT=1`, both default off; any other value fails the boot. | Optional performance patch (r28), on in `scripts/serve.sh`. |
| `patch_dbo_keep_pcie.py` (stage `r29`) | `distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py` (warmup branch), `distributed/device_communicators/cuda_communicator.py` (all-reduce dispatch) | None: no earlier patch edits these files | `VLLM_INKLING_DBO_KEEP_PCIE=1`, default off; it only acts with `--enable-dbo`. | Optional performance patch (r29), on in `scripts/serve.sh` together with the dual-batch overlap flags. |
| `patch_verify_shard.py` (stage `r31`, before `patch_ordered_gemm.py`) | `v1/worker/gpu/model_runner.py`, `v1/worker/gpu/sample/batch_shard.py`, `v1/worker/gpu/sample/inkling_draftshard.py`; installs `v1/worker/gpu/sample/inkling_verify_shard.py`. Hashes `distributed/parallel_state.py`, `sample/gumbel.py`, `spec_decode/draft_logits.py`, `spec_decode/rejection_sampler.py` and `spec_decode/rejection_sampler_utils.py` without editing them. | `patch_draftshard.py` for `model_runner.py` and `inkling_draftshard.py`; the other inputs are base files. r28 and r29 edit none of the eight, so it applies to `r29` unchanged. | `VLLM_INKLING_VERIFY_SHARD=1` on both ranks with batch-sharded sampling and draft sharding at TP2; unset, the runner takes the dense path after one startup agreement between the ranks. | Optional performance patch (r31), on in `scripts/serve.sh`. |
| `patch_ordered_gemm.py` (stage `r30`, and `r31` after `patch_verify_shard.py`) | `models/inkling2/nvidia/attention.py`, `models/inkling2/nvidia/dspark.py`, `v1/worker/gpu/model_runner.py`; writes `models/inkling2/nvidia/ops/ordered_gemm.py`. Hashes `ops/linear.py` and `ops/gemv.py` without editing them. | `patch_prefill_split.py` for `attention.py` (the r14 hash is also accepted); `patch_dspark.py`, `patch_draftshard.py` and `patch_ropetable.py` for `dspark.py`; `patch_draftshard.py` for `model_runner.py`, or `patch_verify_shard.py` in `r31` | `VLLM_INKLING_ORDERED_GEMM=1` routes the projections; `=shadow` serves cuBLAS and counts differing bits; unset leaves every call on `linear`. | Optional performance patch (r30), on in `scripts/serve.sh`. |
| `patch_dflash2_sm120.py` (stage `r15`) | `model_executor/models/qwen3_dflash.py`, `model_executor/models/qwen3_dflash2.py`, `_custom_ops.py`, `v1/worker/gpu/spec_decode/dflash/utils.py` | None (hashes the clean base files) | `VLLM_INKLING_DFLASH2_SM120=1`, `"attention_backend":"TRITON_ATTN"`, `--ir-op-priority` on native norms and RoPE, `--compilation-config {"custom_ops":["-silu_and_mul"]}` (all set by `scripts/serve.sh` for `DRAFTER=dflash2`). | Required for the DFlash2 drafter on the pinned SM120 base. |

The guards expect each replacement anchor exactly once in the input. The DFlash2 block parses its four files and checks
the switch, the RoPE anchor, the grouped norm, the cache shim, the embedding-norm attach and the selector softcap. The
conv-page patch also looks for the decode-budget code inserted by the scheduler patch. A changed or missing predecessor can stop the build even if its runtime switch is off. The Dockerfile parses selected Python files and checks markers for KV scatter, GEMV routing, local logits, scheduler budget, conv layout and probe telemetry. The draft-sharding block checks local draft logits, its runtime switch, the winner gather and runner cache materialization. Subsequent blocks check LoRA and RoPE markers.

## Draft-sharding A/B

Use the same r14 image and leave the checkpoint, adapter, frontend, target KV dtype, DSpark, RoPE and batch-sharded sampling fixed. For the second boot, stop the first and run `VLLM_INKLING_DRAFT_SHARD=0 scripts/serve.sh`. Run `scripts/check.sh`, the lone-request captures in [`bench/greedy.py`](../bench/greedy.py) with `--long` (also with `--seeded`), and [Spec-Bench](../bench/specbench.sh) into separate report directories. Compare final outputs and counters.

### Removing the source patches

Keep the shared `ARG VLLM_DIR` near the top of the Dockerfile. Remove the r10 `COPY` and `RUN` for `patch_draftshard.py`, including its marker checks. The r13 LoRA block can stay. Either remove the r14 `COPY` and `RUN` for `patch_ropetable.py` too, or rebase its expected SHA-256 and anchors for `models/inkling2/nvidia/dspark.py` onto the output of `patch_dspark.py` alone. Its current guard expects the post-draft-shard file. Keep the final copy of the licence and credits.

Build with `IMAGE=inkling2-rtx5090:sm120-test scripts/build-image.sh`. Launch that tag with `VLLM_INKLING_DRAFT_SHARD=0` and, if the r14 block was removed, set `VLLM_INKLING_DRAFT_ROPE_ONTHEFLY=0` on both the test and control boots. This source-removal variant has no archived r14 measurement.

## Move to a newer base image

1. Record the new base digest, vLLM version, Python package location, entrypoint and SM120 kernel coverage. Extract the clean files in the table and diff them against the pinned base. Check for fixes already upstream.
2. Apply the surviving patches in Dockerfile order. Inspect each patch's input after its predecessors run. Update hashes and anchors against that input. Update the build markers when the checked code changes.
3. Build under a new tag. Boot it and run `scripts/check.sh` and both lone-request captures with the same settings as the r14 control. Use the [reproduction commands](../docs/REPRODUCE.md) for benchmark comparisons. Repeat concurrent comparisons on the baseline to measure normal output and timing variation. Rerun the relevant GPU gates if available. The checkout includes [conv-page gate captures](../bench/results/20261122T032748Z-inkling2-r10-combined) and [draft-sharding gate captures](../bench/results/20261122T012901Z-inkling2-draftshard). Save baseline and candidate flags, results and image digests.

## DFlash2 drafter (r15)

This drafter is **opt-in and off by default**: the served default is the checkpoint's own DSpark head, because
the agent replay is 11-16 % faster without it. `DRAFTER=dflash2` serves `incoai/Inkling-2-Mini-DFlash2` ([`scripts/fetch-drafter.sh`](../scripts/fetch-drafter.sh)), a
0.5B block-diffusion drafter with eight-token blocks and seven draft tokens, instead of the checkpoint's own DSpark head.
It binds without engine changes but does not run unpatched on SM120: its own layers go through `vllm.ir`
(`--ir-op-priority` moves the norms and RoPE to `native`), while its context-KV precompute calls `_C`/`torch.ops._C`
directly, which the day-0 image builds only for sm_80/89/90/100. The r15 patch shims each of those calls with Triton
kernels (`_dflash2_rope_neox_inplace`, `_dflash2_rms_norm_out`, `_dflash2_rms_norm_grouped_out`), routes
`reshape_and_cache{,_flash}` to r8's `kv_scatter` for the unquantized drafter cache, and carries two Inkling binding
fixes the drafter needs: the target's `embed_norm` applied to the drafter's input embeddings, and the selector's
`after_correction` softcap order (`30 * tanh((unary + correction) / 30)`) instead of capping the unary logits.

Kernel numerics were checked against a CPU fp32 reference (max relative difference 1.2e-3; limit 2e-2) — the compiled
core cannot serve as the reference on SM120, because its non-neox rotary has no image. The drafter needs
`"kv_cache_dtype":"auto"` (bf16) for the same reason: the scatter covers unquantized caches only, while the target keeps
fp8.

Every DFlash2 edit is behind `VLLM_INKLING_DFLASH2_SM120=1`. The r15 image has none of the r26, r28, r29 or r30 changes; the
DSpark default is served from the separate r30 image.

## Upstream fixes (r26)

Four vLLM pull requests, applied as their `vllm/` hunks only (tests dropped), verbatim in [`upstream/`](upstream):

| Pull request | Status when taken (2026-11-30) | What it changes |
| --- | --- | --- |
| [vllm#70246](https://github.com/vllm-project/vllm/pull/70246) | merged, `da11057ed9` | Short-conv prefill: a tile that ends in padding tokens now reads the conv cache instead of zeros. The served r14 kernel had the bug: the PR's `test_short_conv_chunked_matches_full_sequence` failed its two padded cases on r14 and passed on r26 ([test](../bench/results/20261130T224907Z-inkling2-r26-test)). |
| [vllm#69452](https://github.com/vllm-project/vllm/pull/69452) | merged, `0ee12948bc` | `do_not_specialize_on_alignment` on the attention kernel and two short-conv prologue kernels, so new prompt sizes do not trigger Triton recompiles mid-request. Kernels unchanged. |
| [vllm#69288](https://github.com/vllm-project/vllm/pull/69288) | open, head `31e6bb2164` | The same for the expert-routing plan in `ops/trtllm_bmm.py` (its CTA bound is rounded up to a power of two). |
| [vllm#61087](https://github.com/vllm-project/vllm/pull/61087) | merged, `a53e0a0516` | LoRA shrink split-K capped at `cdiv(K, BLOCK_K)`. Reached only with the adapter loaded. |

The gate on 2026-11-30 (four boots, A U U A, then-served configuration with the adapter loaded) matched greedy and seeded outputs on 11 prompts on every boot and measured the same speed within the spread between same-image boots ([gate](../bench/results/20261130T224916Z-inkling2-abreplay-r26-gate)).

## Split-KV prefill attention (r28)

Inkling-2-Mini's full-attention layers (one in six; 8 of the 48 layer applications per token) read every earlier token. When a coding agent sends a 2K-token tool output on top of a 100K-token cached conversation, the prefill of that turn is dominated by these layers: the 2026-11-30 profile put 62 % of such a turn in attention. The day-0 kernel gives each tile of query rows one CTA that walks all the keys, so a 2,048-token chunk is 196 CTAs (two waves on 170 SMs) and the 93-token tail of a turn is 12 CTAs, leaving most of the GPU idle.

`patch_prefill_split.py` adds a second kernel, generated from the day-0 one, and a planner:

- **`VLLM_INKLING_PREFILL_SPLIT=1`**: for chunks whose deepest request has at least 8,192 keys, the keys are split S ways (S from a wave plan over the live CTAs, at most 31 and never 16), each split writes a partial result, and the decode path's existing combine kernel merges them and applies the gate and sink. The key blocks that lie beyond the relative-bias extent of every row in the tile run a bias-free loop. Below 8,192 keys and on sliding-window layers nothing changes.
- **`VLLM_INKLING_PREFILL_SHORT=1`**: short single-request chunks whose 64-row grid fits one wave use 64-row tiles of the same day-0 kernel. Bitwise.
- **Both off**: the day-0 branch after one attribute read.

On one RTX 5090 the attention call for a 93-token tail over 128K cached keys went from 9,069 to 566 us and a 2,048-token chunk from 18,056 to 8,692 us ([bench](../bench/results/20261201T015020Z-inkling2-prefill-attn-bench)).

**Numerics.** Split-KV merges partial softmax sums in a different fp32 order, so it is not bit-identical: about half of the bf16 attention outputs differ in the last bit, the distance to an fp32 reference is the same as the day-0 kernel's, and the GPU test passed 45 of 45 case-trials, with every row within one bf16 row-ulp of the day-0 kernel and the merged log-sum-exp within 4.3e-6 of its fp32 value ([test](../bench/results/20261201T034300Z-inkling2-r28-gpu-test)). End to end, the greedy and logprob drift between r26 and r28 on 12 long prompts (KL mean 0.0088) equals the drift r26 already shows between a prompt sent alone and the same prompt under concurrent load (0.0086) ([fidelity floor](../bench/results/20261201T034351Z-inkling2-fidelity-floor)).

**Compiles.** The split kernel's combine step has one Triton variant per split count. Compiled on first use they stall requests for seconds, so [`warm_cache.py`](warm_cache.py) launches all 129 variants once through the image's own code into the mounted Triton cache; `scripts/serve.sh` runs it on one GPU before the first boot of each image and window.

**Generated file.** The served image's `attention_prefill_sm120.py` (sha256 `da0eb12f...`) differs from the one this patch generates (`3e0dd998...`) in two comment lines that named the author's working files; the code is identical, and `attention.py` matches byte for byte (`e222242c...`).

## Dual-batch overlap with the PCIe all-reduce kept (r29)

At tensor parallel 2 every layer application all-reduces its attention output and its expert output over PCIe: 96 all-reduces per chunk, each 0.41 ms for a 2,048-token chunk with NCCL ([microbench](../bench/results/20261201T094129Z-inkling2-nccl-bench)), about 40 ms per chunk. vLLM's dual-batch overlap with the `all-reduce-overlap` schedule ([vllm#63483](https://github.com/vllm-project/vllm/pull/63483), already in the day-0 image) splits a step into two halves and runs one half's all-reduce on a second stream while the other half computes. `scripts/serve.sh` enables it for prefill steps of at least 1,536 tokens, which in practice means the 2,048-token chunks of a long prompt or of an agent turn, and never for decode (`--dbo-decode-token-threshold 1000000`).

On its own the flag cost decode about 10 % in the 2026-12-01 overlap screen: when dual-batch overlap is configured, vLLM's FlashInfer PCIe IPC wrapper switches itself off at warmup ("does not yet support DBO or multi-ubatch execution"), so every decode step, although never split, fell back to NCCL ([overlap screen](../bench/results/20261201T095630Z-inkling2-abreplay-overlap)). `patch_dbo_keep_pcie.py` keeps the backend under `VLLM_INKLING_DBO_KEEP_PCIE=1`:

- the warmup sets the backend up as without dual-batch overlap and logs "kept under DBO for unsplit steps";
- `CudaCommunicator.all_reduce` skips it while a microbatch context is active, so the all-reduces of the two halves of a split step go to NCCL, and unsplit steps use FlashInfer as before.

Unset, the two files behave as the base after one environment read at import. The patch pins the SHA-256 of both inputs.

**Measured** (same session, two boots per arm, no adapter, [r29 screen](../bench/results/20261201T105924Z-inkling2-abreplay-r29)): cold 128K-token prompt 8.91 s to 7.72 s (means of two boots), agent turn over 100K cached tokens 0.203 to 0.184 s, fixed-work decode at 10 agent sessions 167.5 to 166.0 tok/s of service (-0.9 %, inside the spread between boots of one arm). A 768-token threshold, which also splits the agent replay's mixed steps, gained nothing more on prefill and lowered fixed-work decode by 3.8 % ([768 screen](../bench/results/20261201T124227Z-inkling2-abreplay-r29-t768)).

**Numerics.** Splitting a step changes which tokens share a kernel launch, so outputs are not bit-identical to r28: on 12 long prompts (greedy, 64 tokens, top-20 logprobs) the KL mean against r28 is 0.0112, 1 of 12 prompts identical throughout and 24 tokens matched on average before the first difference; two boots of each arm are bit for bit identical. For scale, r26 drifted by 0.0086 between a prompt sent alone and under concurrent load ([fidelity floor](../bench/results/20261201T034351Z-inkling2-fidelity-floor)). The 8 short greedy prompts (29 to 56 tokens) matched r28 exactly.

**LoRA.** vLLM refuses dual-batch overlap together with `--enable-lora`, so `scripts/serve.sh` leaves it off with `ABLIT=1`.

## Ordered BF16 GEMM, bit-identical to cuBLAS (r30)

With the drafter, every decode step verifies 8 tokens per running request, so with 3 to 8 requests in a step the bf16 attention and drafter projections see 17 to 64 rows. `patch_ordered_gemm.py` adds a Triton tile for six of these projections at those row counts (TP2 shapes), faster than the cuBLAS kernels used there:

| Site | Weight per card [N, K] | Rows routed |
| --- | ---: | ---: |
| target attention QKV and gates (`qkvr`) | 4304 × 2304 | 17–64 |
| target attention padded Q side (`q_side`) | 3280 × 2304 | 17–64 |
| target attention output (`attention_out`, only without an `out=` buffer) | 2304 × 1536 | 48–64 |
| DSpark QKV | 2560 × 2304 | 17–64 |
| DSpark output | 2304 × 1536 | 48–64 |
| DSpark gate/up | 9216 × 2304 | 17–64 |

The tile keeps one fp32 accumulator per output element through K and casts once to bf16. For these shapes its output matched cuBLAS bit for bit in every test below, so it is not a numerics trade: the served output is **bit-identical** to r29. Calls with any other shape, dtype, layout, alignment or GPU fall back to the day-0 `linear`. LoRA deltas, where loaded, are still added after the base projection.

Evidence, all 2026-12-01 on the r30 image:

- **One-card gate** ([`gpu_gate_gemm.py`](gpu_gate_gemm.py), [result](../bench/results/20261201T144553Z-inkling2-r30-gate)): every routed (site, rows) cell, 226 in all, 204 trials each including outlier rows, near-cancellation and bf16 rounding midpoints, eager and in a CUDA graph: 226 of 226 bitwise, and the tile faster than cuBLAS in every cell (by about 0.9 us at 17 rows of `qkvr`).
- **Live shadow boot** (`VLLM_INKLING_ORDERED_GEMM=shadow`, [result](../bench/results/20261201T144620Z-inkling2-abreplay-r30-shadow)): under the agent replay, Spec-Bench and probes, every routed call computed both paths and counted differing bf16 elements on the GPU: 8,016 snapshot lines, 0 cells with a differing bit.
- **Screen** (A O O A against r29, [result](../bench/results/20261201T150040Z-inkling2-abreplay-r30)): greedy output 8 of 8 and the 12-prompt logprob dumps identical on every boot.

## Shard-local draft verification (r31)

At tensor parallel 2 with batch-sharded sampling each card computes the target logits for its half of the vocabulary, and each request is sampled by one of the two cards (its owner). Before r31 the cards exchanged every verify row's FP32 target logits over the full vocabulary so that the owner could run the stock rejection sampler: with 8 requests decoding, 12.9 MB per step on greedy rows and 18.5 MB on sampled rows in the gate below. `patch_verify_shard.py` installs `inkling_verify_shard.py`, which verifies on each card's own shard and exchanges small packets instead:

- each card computes, for its own columns, the per-tile statistics the stock verifier uses (target and draft maximum and sum of exponentials over 8,192-token tiles, or the argmax for greedy rows), with the stock FP32 expressions and the same thread layout as the stock kernel, so the additions round in the same order; the one tile that straddles the two shards is stitched from both halves before its statistics are taken;
- the cards exchange these statistics and each shard's candidate tokens; the owner folds the tiles in the stock order and draws the same Philox numbers for acceptance and recovery;
- both ranks vote on every step and take the packet path only together; steps the packets do not cover (logprobs, structured output, top-k/top-p/min-p, penalties, bias or bad words, custom logits processors, admitted-draft batches and the other cases listed in the module) take the dense exchange as before. After the vote a failure on either rank stops the engine on both rather than falling back.

The design is this project's own; the module and its [gate](gpu_gate_verify_shard.py) were implemented from it in OpenAI Codex rounds and reviewed independently before serving.

Evidence, 2026-12-01 on the r31 image:

- **Two-rank gate** ([`gpu_gate_verify_shard.py`](gpu_gate_verify_shard.py), [result](../bench/results/20261201T200525Z-inkling2-abreplay-r31fix2-gate)): 22 parity cases of 20 trials each (greedy, sampled, mixed, temperature-scaled and padded batches at 1, 8 and 16 requests, near-cutoff and near-recovery draws, NaN and all-`-inf` rows) and three cases at the served vocabulary's tail, plus CUDA-graph replay, skipped and resumed slots and slot reuse: every returned token, both accept counts and every FP32 tile plane equal to the dense sampler's bit for bit. With 8 sampled requests, rank 0 sent 0.78 MB instead of 18.5 MB and the exchange took 0.18 ms instead of 0.85 ms (medians of 20 trials).
- **Serving boot** (same directory): 8 greedy and 3 long greedy prompts, and 11 seeded prompts at temperature 1, each sent alone, identical to the r30 boot; 91 % of verify steps took the packet path under the live traffic.
- **Screen** (A V V A A V against r30, [result](../bench/results/20261201T200903Z-inkling2-abreplay-r31fix2)): the 8 greedy prompts identical on every boot.

The tile layouts encode how Triton 3.8.0, the base image's compiler, lays out the stock statistics kernel. Triton is not among the installer's pins: after any change of Triton, re-run the gate (inside the running container, `torchrun --standalone --nproc-per-node=2 /opt/inkling2/gpu_gate_verify_shard.py`) before serving. The flag unset on the r31 image was not measured, so the rollback is the r30 image (`scripts/build-image.sh r30`, then `IMAGE=inkling2-rtx5090:sm120-r30 VLLM_INKLING_VERIFY_SHARD=0 scripts/serve.sh`).

## Decode products moved off cuBLAS

The overlay routes the loop controllers' bf16 down projection to a Triton kernel on selected SM12x decode shapes and uses Inkling's own GEMV for short-conv dynamic taps. The code keeps the cuBLAS paths outside the selected shapes. See [`patch_decode.py`](patch_decode.py) and [`decode_sm120.py`](decode_sm120.py).

## Scheduler, sampling and cache layout (r7 to r14)

| Patch | What it changes | Enabled by |
| --- | --- | --- |
| `patch_sched.py` (vLLM's V1 scheduler) | while any running request is decoding, a step carries at most `VLLM_DECODE_STEP_BUDGET` tokens; a prefill with nobody decoding keeps the full 2,048 | `-e VLLM_DECODE_STEP_BUDGET=1024`; unset or 0 = off |
| `patch_bss.py` (Inkling's model and drafter) | adds `compute_logits_local` (the same head and soft-cap without the TP gather), so vLLM's batch-sharded sampling engages; the drafter's logits cache stays replicated | `--enable-batch-sharded-sampling` |
| `patch_convpage.py` (Inkling's short-conv layer, vLLM's scheduler) | the short-conv state gets eight-token pages of its own size (4 heads × 8 tokens × 1,408 bf16 values = 88 KiB) in vLLM's block-outer `BLNHC` layout, instead of pages sized like the attention pages; attention pages and prefix-cache granularity go from 128 to 64 tokens, and the historical r8/r10 A/B logged a rise from 699,885 to 818,388 KV tokens with compact conv pages and draft sharding | `-e VLLM_INKLING_CONV_PAGE=1` with `--block-size 64` |
| `patch_draftshard.py` (the DSpark drafter and vLLM's GPU sampler) | each card draws the drafter's sampled token from its own vocabulary shard and the cards exchange one small winner packet per draft position, instead of all-gathering the full-vocabulary draft logits seven times per step | `-e VLLM_INKLING_DRAFT_SHARD=1` (with `--enable-batch-sharded-sampling`) |
| `patch_lora.py` (Inkling's attention LoRA hook and logits head) | with the abliteration adapter loaded, a step with no adapter request skips the LoRA delta (a zero buffer and an add on 44 projections) and keeps Inkling's own logits head, so `inkling-2-mini` runs as without LoRA: same output, speed within noise (2026-11-22, [`r13-ab`](../bench/results/20261122T182215Z-inkling2-r13-ab)) | `-e VLLM_INKLING_LORA_SKIP=1 -e VLLM_INKLING_LORA_HEAD=1` (set by `scripts/serve.sh` with the adapter) |
| `patch_ropetable.py` (the DSpark drafter's RoPE) | the drafter computes cos/sin from the position in its RoPE kernels from a 256-byte inverse-frequency vector instead of an fp32 `[window, 128]` table: removing a 512 MiB table per card at the 1M window. The A/B recorded 819 more KV blocks per card and matching one-stream draft counters (2026-11-22, [`r14-ab`](../bench/results/20261122T203506Z-inkling2-r14-ab)) | `-e VLLM_INKLING_DRAFT_ROPE_ONTHEFLY=1` |

The historical r8/r10 comparison matched 11 lone-request outputs with greedy and fixed-seed sampling. The r14 comparison matched 11 outputs in each sampling mode and the one-stream counters. The archived metrics do not capture individual draft tokens. [r8/r10 result](../bench/results/20261122T032748Z-inkling2-r10-combined), [r13/r14 result](../bench/results/20261122T203506Z-inkling2-r14-ab/summary.json)

## Credits

The [RTX PRO 6000 recipe](https://github.com/hyudryu/Inkling-2-Mini-2xRTXPro6000) inspired moving the loop-controller and short-conv products off cuBLAS on SM120. The [third-party credits](../THIRD_PARTY.md) identify the vLLM and Inkling code in the overlay, including the Llama and Qwen3 logits path, Inkling GEMV and the generated Gumbel sampler. The r26 layer applies four vLLM pull requests, r30's ordered GEMM is this project's own, and so is r31's verify-shard design, implemented in OpenAI Codex rounds and adapting the stock verifier's FP32 statistics expressions; r29 builds on the dual-batch overlap schedule of [vllm#63483](https://github.com/vllm-project/vllm/pull/63483) and r28's split-KV design follows the idea of [vllm#70582](https://github.com/vllm-project/vllm/pull/70582) (split-KV prefill for a short chunk over a long cached prefix); all are credited in [`THIRD_PARTY.md`](../THIRD_PARTY.md). The image build copies the project's licence texts and credits into `/usr/share/doc/inkling-overlay/`.
