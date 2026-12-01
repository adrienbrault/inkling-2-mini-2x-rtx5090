# Configuration choices

The served image is `sm120-r31` (DSpark); `sm120-r30` is its rollback; the opt-in DFlash2 drafter runs on `sm120-r15`. The headline measurements are from the served configuration on 2026-12-01, and the older comparisons retain their original image revisions. See the [measurement boot](REPRODUCE.md#measurement-boot), the [r26 and r28 screens](#split-kv-prefill-attention-and-upstream-fixes-r26-r28) the [r29 screens](#dual-batch-overlap-r29), the [r30 screen](#ordered-bf16-gemm-r30) and the [r31 screen](#shard-local-draft-verification-r31).

## Knobs

Set these variables before running [`scripts/serve.sh`](../scripts/serve.sh). It prints every effective value. The defaults below describe the served TP2 profile. A switch set to `0` omits the associated Docker environment variable or serving flag, except for the decode budget, which passes `0` to the scheduler.

| Variable or flag | Default | Effect | Cost | Tested values | What breaks |
| --- | --- | --- | --- | --- | --- |
| `MODEL_DIR` | Required | Mounts the official checkpoint read-only. | Disk for weights and the drafter. | Official Inkling-2-Mini checkpoint. | Needs an absolute path, readable config and tokenizer files, target weight shards and `mtp.safetensors`. |
| `CACHE_DIR` | `$HOME/.cache/inkling2-vllm` | Mounts a writable cache and persists Triton kernels between boots. | Disk and container-written files. | Cache mount used by the historical recipe. | An inaccessible path stops launch. An empty cache recompiles the kernels. |
| `IMAGE` | `inkling2-rtx5090:sm120-r31`, or `sm120-r15` with `DRAFTER=dflash2` | Selects the local serving image. `sm120-r30` (`scripts/build-image.sh r30`) is the rollback for r31. | A new build may pull the base image and recompile kernels at startup. | r31 headline (2026-12-01), r30 the same evening, r15 with DFlash2 (2026-11-24). | Build with the same tag before serving (`scripts/build-image.sh`, `scripts/build-image.sh r30` or `scripts/build-image.sh dflash2`). Other builds may lack the required SM120 paths. |
| `PORT` | `8000` | Sets the published host port. The container listens on 8000. | Update client URLs when it changes. | Host ports `8000` and `8022` appear in the recipe and archived launch commands. | Docker fails to publish an occupied port. |
| `BIND` | `127.0.0.1` | Sets the host IPv4 address. Use `0.0.0.0` for all interfaces. | Exposing the port gives reachable clients access to the API. | Untested as a launcher override. | Docker must be able to bind the address. The recipe provides no API key. |
| `GPUS` | `0,1` | Selects devices by index and derives tensor parallelism from their count. | TP2 communicates over PCIe and leaves more room for KV. | TP2 on two RTX 5090s. TP1 at 32K without DSpark on an earlier image. | Unknown device IDs fail in Docker. TP1 requires `DRAFTER=none` and disables TP-only switches. |
| `MAX_MODEL_LEN` | `1048576` | Caps the total prompt plus output tokens per request. | A request near 1M slows other traffic while prefilling and decoding. | r10 compared 1M and 262,144. The r14 A/B used 1M. [Window results](../README.md#1m-window) | Startup rejects a window that cannot fit. Prompts beyond the window get HTTP 400. |
| `MAX_NUM_SEQS` | `16` | Caps concurrently scheduled sequences. Admission also needs enough free KV. | Larger limits can change activation and CUDA graph reserves. | 16 on r13 and in the r14 A/B setup. Earlier runs also used the engine default. | If VRAM is insufficient, try a shorter window and a smaller sequence cap. |
| `GPU_MEMORY_UTILIZATION` | `0.92` | Sets the vLLM device memory fraction. | A higher fraction reduces the headroom available to other work. | 0.92 in the [2026-12-01 memory capture](../bench/results/20261201T212222Z-inkling2-boot-r31/boot-memory.txt). | The launcher accepts values above 0 and up to 1. Startup and workload memory depend on the configuration. |
| `ABLIT` / `ABLIT_DIR` | `0` / `MODEL_DIR-ablit` | `ABLIT=1` mounts the abliteration LoRA from `ABLIT_DIR` read-only and adds the request name `inkling-2-mini-ablit`. Off by default since 2026-12-01. | With the r13 LoRA fast path (`VLLM_INKLING_LORA_SKIP`, `VLLM_INKLING_LORA_HEAD`, set automatically), requests to `inkling-2-mini` ran as without LoRA in the 2026-11-22 A/B: same output, speed within noise. The adapter uses a second set of CUDA graphs and a little KV. | The pinned OpenUncensored rank-2 adapter on `attn.wo_ud` (`scripts/fetch-adapter.sh`), on r13 and r14; the 2026-11-30 and 2026-12-01 split-KV screens also had it loaded. Not measured on r29, r30 or r31; with `ABLIT=1` the shard-local verification stays on, an unscreened combination. | `--specialize-active-lora` must stay off: its capture drops the adapter in batches that mix both names. With `ABLIT=1` the launcher leaves `DBO` off (vLLM refuses dual-batch overlap with LoRA); `ABLIT=1 DBO=1` is refused at launch. |
| `VLLM_INKLING_PREFILL_SPLIT` | `1` with DSpark at TP2 | Overlay r28: split-KV prefill attention for full-attention chunks over at least 8,192 cached keys. | Not bit-identical (fp32 merge order); 129 Triton variants to compile, done once by the warm-up. | `0` and `1` in the [r28 screen](#split-kv-prefill-attention-and-upstream-fixes-r26-r28) and [GPU test](../bench/results/20261201T034300Z-inkling2-r28-gpu-test). | Refused with `DRAFTER=dflash2` (its image has no r28 code). Values other than `0` or `1` fail the boot. |
| `VLLM_INKLING_PREFILL_SHORT` | `1` with DSpark at TP2 | Overlay r28: 64-row tiles of the day-0 kernel for short single-request chunks whose grid fits one wave. | None measured; bitwise. | `0` and `1` in the GPU test. | As above. |
| `DBO` | `1` with DSpark at TP2 and `ABLIT=0` | vLLM's dual-batch overlap: `--enable-dbo --dbo-schedule all-reduce-overlap --dbo-prefill-token-threshold 1536 --dbo-decode-token-threshold 1000000`. Prefill steps of at least 1,536 tokens run as two halves whose all-reduces overlap the other half's compute; decode steps never split. | Not bit-identical (which tokens share a launch changes); a lone fresh prompt of 1.5K to 2K tokens 3 to 7 ms slower (different boots). | `0` (r28 image) and `1` in the [r29 screens](#dual-batch-overlap-r29); thresholds 1,536 and 768. | Refused with `ABLIT=1`, with one GPU and with `DRAFTER=dflash2`. Values other than `0` or `1` fail the launch. |
| `VLLM_INKLING_DBO_KEEP_PCIE` | same as `DBO` | Overlay r29: keeps the FlashInfer PCIe IPC all-reduce for unsplit steps under dual-batch overlap; the halves of a split step use NCCL. Acts only with `DBO=1`. | None measured on decode (−0.9 %, noise); without it, dual-batch overlap costs about 10 % of decode. | `0` and `1` with dual-batch overlap in the [overlap and r29 screens](#dual-batch-overlap-r29). | Refused with `DRAFTER=dflash2` (its image has no r29 code). |
| `VLLM_INKLING_ORDERED_GEMM` | `1` with DSpark at TP2 | Overlay r30: the attention and drafter bf16 projections at 17 to 64 rows run on a Triton tile, bit-identical to cuBLAS. `shadow` serves cuBLAS, runs both and logs differing bits per site. | None measured: Spec-Bench +3.3 % at 8 streams; fixed-work decode at 10 agent sessions +3.3 % (three boots per arm, one slow off boot excluded; every on boot above every off boot). Shadow mode runs both paths and is slower. | `0` and `1` in the [r30 screen and decode check](#ordered-bf16-gemm-r30); `shadow` in the shadow boot. | Refused with `DRAFTER=dflash2` (its image has no r30 code); values other than `0`, `1` or `shadow` fail the launch. Shapes, dtypes or GPUs outside the routes fall back to cuBLAS. |
| `VLLM_INKLING_VERIFY_SHARD` | `1` with DSpark at TP2 and draft sharding | Overlay r31: each card verifies the drafts on its vocabulary shard and the cards exchange packets instead of the FP32 full-row target logits; steps the packets do not cover (logprobs, structured output, top-k/top-p/min-p, penalties and the like) take the dense exchange. | None measured: fixed-work decode at 10 agent sessions +9.2 % and Spec-Bench at 8 streams +3.5 % (three boots per arm, every r31 boot above every r30 boot). The packet layouts are tied to Triton 3.8.0. A failure after both cards agreed on the packet path stops the engine. | `1` on the r31 image against r30 in the [r31 screen](#shard-local-draft-verification-r31) and the gate; `0` on the r31 image not measured. | Refused without `VLLM_INKLING_DRAFT_SHARD=1` and with `DRAFTER=dflash2`. Re-run `docker/gpu_gate_verify_shard.py` after any Triton change. Roll back with the r30 image, not with `0`. |
| `WARM_CACHE` | `1` | Runs `docker/warm_cache.py` on the first GPU before the first boot of an image and window, and records a marker in `CACHE_DIR/warm-cache/`. | About 15 s on a cold cache (an estimate from the promotion warm-up, which is not archived), then nothing. | The 2026-12-01 served boots ran after the warm-up; at 10 agent sessions they still logged replay stalls of at least 0.25 s: 2 on r28 (3.9 s in total), 3 on r29 (15.2 s), 2 on r30 (2.7 s) and none on r31, against 3 and 5 on the unwarmed r28 screen boots. What stalled was not recorded. | With `0`, the variants compile on first use, on the request path. |
| `DRAFTER` | `dspark` | Selects the drafter: `dspark` (the checkpoint's own head, the served default), `dflash2` (the block-diffusion drafter in `DRAFT_DIR`) or `none`. | Drafter weights and KV take memory. DFlash2 is 37 % faster at one stream on short prompts but loses 11-16 % per stream on the agent replay. | DSpark on the 2026-12-01 headline, the r13 headline runs and the r14 A/B; DFlash2 in the [2026-11-24 screen](../bench/results/20261124T152845Z-inkling2-ab-dflash2); `none` in earlier TP1 and TP2 boots. |
| `DRAFT_DIR` | Unset | Mounts the DFlash2 drafter read-only at `/draft`; required with `DRAFTER=dflash2`. | 945 MB of disk, about 0.5 GB of memory per card. | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), fetched by [`scripts/fetch-drafter.sh`](../scripts/fetch-drafter.sh). | Needs an absolute path with `config.json` and at least one `*.safetensors`. The fetch script writes `eagle_aux_hidden_state_layer_ids`, which must stay equal to the drafter's `dflash_config.target_layer_ids`. |
| `KV_CACHE_DTYPE` | `fp8` | Target KV accepts `fp8` or `auto`. `auto` lets the engine select the dtype and disables conv pages by default. | bf16 held a smaller pool and produced different greedy text in the r5 comparison. | fp8 on r13 and r14 A/B. bf16 on r5. Confirm the resolved dtype in the log for `auto`. | Compact conv pages require fp8 target KV. |
| `VLLM_INKLING_CONV_PAGE` | `1` | Selects compact short-conv pages and passes `--block-size 64`. | Disabling it gives up the pool gain. | On in r9/r10. Off in the r8 baseline. | Requires SM120 TP2, the checkpoint's conv geometry, fp8 target and bf16 DSpark KV, hybrid KV management, BLNHC or automatic layout, and no KV connector, PP or CP. |
| `VLLM_INKLING_DRAFT_SHARD` | `1` | Samples draft tokens from the two local vocabulary shards. | Sharded sampling adds buffers. See [the historical A/B](#conv-pages-and-draft-sharding-overlay-r10). | `0` and `1` in the paired draft-sharding boots. | Needs DSpark, TP2 and batch-sharded sampling. Unsupported communicator, head or draft layouts can fall back to dense drafting. Check for `Inkling2 DSpark vocab-sharded draft sampling enabled (TP2).` |
| `VLLM_INKLING_DRAFT_ROPE_ONTHEFLY` | `1` with DSpark | r14 computes the drafter's RoPE cos/sin in its kernels. | 819 more KV blocks per card at 1M, with matched lone-request outputs and one-stream draft counters. | r13 table and r14 in-kernel RoPE on the same window. [A/B](../bench/results/20261122T203506Z-inkling2-r14-ab/summary.json) | Disabling this switch brings back the full RoPE table. |
| `VLLM_DECODE_STEP_BUDGET` | `1024` | Caps a step while a request decodes. `0` disables the cap. | Smaller budgets can slow prefills under load. | Off and 1024 in the r8 comparison. | The overlay expects an integer. A value at or above the current step budget has no effect. |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` | `1` | Enables FlashInfer PCIe IPC for TP all-reduce with NCCL fallback. | FlashInfer improved decode by about 10% over NCCL in the measured comparison. | Enabled and omitted on two RTX 5090s. See [all-reduce](#all-reduce-and-one-card-versus-two). | Requires TP2 in this launcher. Keep `--disable-custom-all-reduce` on the pinned base. |
| `VLLM_USE_RUST_FRONTEND` | `1` | Selects the Rust frontend. `0` keeps Python. | Python adds about 0.1 s to median TTFT on long replay prompts. The frontends differ in reported trailing reasoning whitespace. | Both in the [paired boots](#rust-frontend). | Keep the frontend fixed when comparing TTFT or exact reasoning text. |
| `FAIR_PREFILL` / `--long-prefill-token-threshold 768` and `--long-prefill-token-threshold-adaptive` | `1` | Caps each prefill chunk when multiple requests prefill. `0` drops both flags. | Faster newcomer TTFT with 2–4% lower aggregate decode at 10 agent sessions in the paired experiment. | The pair on and off. See [fair prefill](#fair-prefill---long-prefill-token-threshold-768---long-prefill-token-threshold-adaptive). | A single flag changes the experiment. The 768 threshold and adaptive mode were tested together. |
| `BATCH_SHARDED_SAMPLING` / `--enable-batch-sharded-sampling` | `1` | Samples each target request on one TP rank from both vocabulary shards. | Turning it off gathers full logits and disables draft sharding. | The flag on and off in the [r8 comparison](#batch-sharded-sampling---enable-batch-sharded-sampling-image-r8). | Needs TP2 and `compute_logits_local` from the overlay. |
| `VLLM_INKLING_CONVPAGE_PROBE` | `0` | Enables diagnostic queue, scheduler and KV layout messages for probe requests. | Adds diagnostic log output. | Used by [`bench/kv_probe.py`](../bench/kv_probe.py) for admission probes. | Admission analysis needs a readable, continuously captured log with the probe events. |
| `TRITON_CACHE_DIR` | `/root/.cache/triton` | Fixed container path inside the `CACHE_DIR` mount. | Cold starts compile kernels. | The launcher persists the cache between boots. | Losing the persisted cache makes subsequent boots recompile. |

For scheduler telemetry, launch with `VLLM_INKLING_CONVPAGE_PROBE=1`, then follow the [admission commands](REPRODUCE.md#admission-diagnostics).

## Compatibility profiles

Start from the repository root with `MODEL_DIR` exported as in [Quick start](../README.md#quick-start). Stop the current container before starting the next profile.

| Profile | Block size and switches | Evidence |
| --- | --- | --- |
| Default TP2 with DSpark | Block size 64 with compact conv pages, split-KV and short prefill attention, dual-batch overlap with the PCIe all-reduce kept, ordered GEMM, shard-local verification. | 2026-12-01 headline. |
| TP2 without DSpark | vLLM selects the block size. The default conv pages, draft sharding, drafter RoPE, prefill attention, dual-batch overlap, ordered GEMM and verify-shard switches are off. | Earlier TP2 images. This r31 profile is untested on GPUs. |
| One card, 32K, without DSpark | vLLM selects the block size. Compact conv pages, draft sharding, drafter RoPE, batch-sharded sampling and FlashInfer PCIe IPC are off. | [Historical TP1](../bench/results/20261121T014555Z-inkling2-specbench-tp1-nospec-32k/server.txt) used a 32,768-token window, the default target KV dtype and the base name only. r14 TP1 is untested on GPUs. |

```bash
scripts/serve.sh

DRAFTER=none scripts/serve.sh

GPUS=0 DRAFTER=none MAX_MODEL_LEN=32768 KV_CACHE_DTYPE=auto VLLM_USE_RUST_FRONTEND=0 \
  VLLM_DECODE_STEP_BUDGET=0 FAIR_PREFILL=0 scripts/serve.sh
```

For TP2 with the engine's target KV dtype, use `KV_CACHE_DTYPE=auto scripts/serve.sh` and verify the dtype at startup. The bf16 comparison below used r5. This r14 profile is untested on GPUs. All profiles keep custom all-reduce and FlashInfer warmup autotune disabled for SM120.

## Split-KV prefill attention and upstream fixes (r26, r28)

What the two layers change is in [`docker/README.md`](../docker/README.md#upstream-fixes-r26). Both screens ran four boots in the then-served configuration with the abliteration adapter loaded as a second name; every measured request used `inkling-2-mini`.

**r26 gate, 2026-11-30** (A = r14, U = r26, order A U U A, [gate](../bench/results/20261130T224916Z-inkling2-abreplay-r26-gate)):

| boot | 6 sessions per stream / aggregate | 10 sessions per stream / aggregate | Spec-Bench 1 stream median / 8 streams aggregate |
| --- | ---: | ---: | ---: |
| A1 | 219.7 / 525.6 tok/s | 148.1 / 732.8 tok/s | 378.3 / 1,553 tok/s |
| U1 | 219.0 / 553.6 tok/s | 144.2 / 717.0 tok/s | 378.1 / 1,572 tok/s |
| U2 | 206.1 / 516.2 tok/s | 144.7 / 697.4 tok/s | 378.0 / 1,560 tok/s |
| A2 | 194.1 / 500.1 tok/s | 139.3 / 692.9 tok/s | 375.5 / 1,578 tok/s |

Greedy and seeded outputs on 11 prompts (3 long) matched A1 on every boot. Speed is the same within the spread between the two A boots. The upstream short-conv test failed its two padded cases on r14 and passed on r26 ([test](../bench/results/20261130T224907Z-inkling2-r26-test)).

**r28 screen, 2026-12-01** (A = r26, R = r28 with `VLLM_INKLING_PREFILL_SPLIT=1` and `VLLM_INKLING_PREFILL_SHORT=1`, order A R R A, before the Triton warm-up existed, [screen](../bench/results/20261201T024215Z-inkling2-abreplay-r28)):

| | r26 A1 / A2 | r28 R1 / R2 | change of the means |
| --- | ---: | ---: | ---: |
| agent turn TTFT, 2.2K new over 32K cached | 0.193 / 0.193 s | 0.160 / 0.159 s | −17 % |
| over 100K cached | 0.306 / 0.305 s | 0.200 / 0.201 s | −34 % |
| over 200K cached | 0.474 / 0.473 s | 0.257 / 0.259 s | −45 % |
| cold 32K / 128K TTFT | 2.02 / 11.07 s (both boots) | 1.88 / 8.92 s (both boots) | −7 % / −19 % |
| 6 sessions: first token p50 / p90 | 0.160, 0.148 / 0.708, 0.601 s | 0.110, 0.113 / 0.421, 0.436 s | −28 % / −34 % |
| 6 sessions: per-stream decode | 207.3, 217.1 tok/s | 235.3, 272.3 tok/s | +20 % |
| 10 sessions: first token p50 / p90 | 0.244, 0.222 / 0.680, 0.813 s | 0.174, 0.159 / 0.566, 0.492 s | −28 % / −29 % |
| 10 sessions: per-stream decode / aggregate | 146.2, 144.2 / 701.9, 691.9 tok/s | 154.5, 156.0 / 800.6, 858.6 tok/s | +7 % / +19 % |

Turn TTFT repetitions agreed within 1–4 %. Drafter acceptance did not change (3.81–4.04 against 3.85–3.98); the decode gain comes from shorter prefill pieces inside the steps that mix prefill and decode. The R boots logged 3 and 5 replay stalls of at least 0.25 s at 10 sessions against none on A, consistent with first-use compiles of the split kernels' variants; the launcher now compiles them before the first boot.

**Fidelity** (12 prompts of code at 4K to 150K tokens plus a question, greedy, 64 tokens, top-20 logprobs, [fidelity floor](../bench/results/20261201T034351Z-inkling2-fidelity-floor)):

| comparison | greedy match prefix (mean, of 64) | full match | KL mean | KL p99 | KL max |
| --- | ---: | ---: | ---: | ---: | ---: |
| r26 alone vs r26 beside 6 other requests | 25.8 | 0 / 12 | 0.0086 | 0.061 | 0.395 |
| r28 alone vs r28 beside 6 other requests | 34.8 | 0 / 12 | 0.0087 | 0.081 | 0.097 |
| r26 alone vs r28 alone | 31.1 | 3 / 12 | 0.0088 | 0.091 | 0.146 |

Two boots of the same image gave identical dumps in the screen, so the r26-to-r28 difference is a fixed rounding change; it is the size of the drift a prompt already shows when other requests share its steps. The 4K prompts, below the 8,192-key threshold, were identical.

## Dual-batch overlap (r29)

Three same-session screens on 2026-12-01, all without the adapter, against the r28 served defaults (image `sm120-r28`). Each boot ran the agent-turn and cold TTFT probe and a fixed-work agent replay at 10 sessions (every boot sends the same request plan; `service_tok_s` is the scored output tokens over the summed service time of the scored requests). Means of two boots; per-boot values in each screen's `summary.json`.

**Overlap screen** (order A N D D N A, [screen](../bench/results/20261201T095630Z-inkling2-abreplay-overlap)): N = `NCCL_MIN_NCHANNELS=16 NCCL_MAX_NCHANNELS=16`, D = the dual-batch overlap flags on the r28 image.

| | A (r28) | N (NCCL 16 channels) | D (dual-batch overlap) |
| --- | ---: | ---: | ---: |
| turn over 32K / 100K / 200K cached, first token | 0.157 / 0.198 / 0.263 s | 0.156 / 0.195 / 0.253 s | 0.149 / 0.179 / 0.240 s |
| cold 32K / 128K, first token | 1.87 / 8.92 s | 1.83 / 8.74 s | 1.71 / 7.63 s |
| fixed-work decode, 10 sessions (tok/s of service) | 168.4 | 146.6 | 151.4 |
| greedy and logprob dumps against A | — | identical | KL mean 0.0112 |

NCCL with 16 channels was bitwise identical and 2 to 4 % faster on prefill, as the [microbench](../bench/results/20261201T094129Z-inkling2-nccl-bench) predicted (6 % on a 2,048-token all-reduce); it was not adopted. N1's decode (135.4) was an outlier and A1 and A2 differed by 5 % (172.5 / 164.3), so one boot per arm does not settle a decode difference of a few percent. D cut prefill by 9 to 14 % but decode by 10 %: under dual-batch overlap, vLLM's FlashInfer PCIe IPC wrapper turns itself off at warmup, so every decode step used NCCL.

**r29 screen** (order A K K A, [screen](../bench/results/20261201T105924Z-inkling2-abreplay-r29)): K = image `sm120-r29` with `VLLM_INKLING_DBO_KEEP_PCIE=1` and the dual-batch overlap flags, the served configuration.

| | A (r28) | K (r29) | change |
| --- | ---: | ---: | ---: |
| turn over 32K / 100K / 200K cached, first token | 0.159 / 0.203 / 0.285 s | 0.142 / 0.184 / 0.246 s | −10 / −9 / −13 % |
| cold 32K / 128K, first token | 1.87 / 8.91 s | 1.73 / 7.72 s | −7.5 / −13 % |
| fixed-work decode, 10 sessions (tok/s of service) | 167.5 | 166.0 | −0.9 % |
| greedy and logprob dumps against A | — | KL mean 0.0112, 1 / 12 identical, 24.3 tokens matched on average | |

A1's turn over 200K (0.311 s) was high; against A2 alone the 200K turn gained 5 %. Both K boots logged that the PCIe all-reduce was kept under dual-batch overlap and no fallback warning. A1 = A2 and K1 = K2 bit for bit; the dumps of D (overlap screen) and K (r29 screen) are identical to each other, so the r29 patch adds no drift of its own.

**768-token threshold** (order A K K A, [screen](../bench/results/20261201T124227Z-inkling2-abreplay-r29-t768)): K with `--dbo-prefill-token-threshold 768`, which also splits the agent replay's mixed steps of up to 1,024 tokens.

| | A (r28) | K (r29, 768) |
| --- | ---: | ---: |
| turn over 32K / 100K / 200K cached, first token | 0.158 / 0.198 / 0.260 s | 0.145 / 0.180 / 0.245 s |
| cold 32K / 128K, first token | 1.88 / 8.92 s | 1.82 / 7.69 s |
| fixed-work decode, 10 sessions (tok/s of service) | 157.9 | 151.9 (−3.8 %) |
| greedy and logprob dumps against A | — | KL mean 0.0121 |

No prefill gain over the 1,536-token threshold and lower decode, so 1,536 was served.

## Ordered BF16 GEMM (r30)

**Screen, 2026-12-01** (order A O O A, no adapter, [screen](../bench/results/20261201T150040Z-inkling2-abreplay-r30)): A = the r29 served defaults (image `sm120-r29`), O = image `sm120-r30` with `VLLM_INKLING_ORDERED_GEMM=1`. Per boot: Spec-Bench at 8 streams, then the TTFT probe and the fixed-work replay as in the r29 screens.

| | A1 / A2 (r29) | O1 / O2 (r30) | change of the means |
| --- | ---: | ---: | ---: |
| Spec-Bench aggregate, 8 streams | 1,591.9 / 1,575.6 tok/s | 1,625.8 / 1,645.3 tok/s | +3.3 % |
| Spec-Bench per-stream median, 8 streams | 180.7 / 182.8 tok/s | 191.5 / 189.3 tok/s | +4.8 % |
| fixed-work decode, 10 sessions (tok/s of service) | 164.3 / 172.4 | 158.0 / 165.3 | −4.0 %, boot noise (see the decode check) |
| turn over 32K / 100K / 200K cached, first token | 0.147 / 0.200 / 0.237 ; 0.148 / 0.189 / 0.247 s | 0.143 / 0.179 / 0.240 ; 0.140 / 0.183 / 0.253 s | within the spread |
| cold 32K / 128K, first token | 1.72 / 7.68 ; 1.76 / 7.63 s | 1.78 / 7.67 ; 1.74 / 7.73 s | none |
| greedy (8 prompts) and logprob dumps (12 prompts) against A1 | identical | identical | bit for bit |

The fixed-work decode difference (−4.0 %) is within the 5 % between the two A boots.

**Decode check, 2026-12-01** (order F O O F F O, no adapter, [check](../bench/results/20261201T163048Z-inkling2-abreplay-r30-decode)): one image (`sm120-r30`), F = `VLLM_INKLING_ORDERED_GEMM=0`, O = `1`; each boot ran only the fixed-work replay at 10 sessions and the 8 greedy prompts.

| | F1 / F2 / F3 (off) | O1 / O2 / O3 (on) | change of the means |
| --- | ---: | ---: | ---: |
| fixed-work decode, 10 sessions (tok/s of service) | 165.0 / 141.4 / 164.6 | 167.9 / 168.5 / 174.6 | +3.3 % without F2; +8.5 % with it |
| requests decoding per step (mean) | 3.72 / 3.81 / 3.54 | 3.65 / 3.68 / 3.61 | |
| greedy (8 prompts) against F1 | identical | identical | bit for bit |

Every O boot is above every F boot; F2 is a slow boot, so the headline excludes it. This check supersedes the screen's −4.0 %, which was boot noise. The tile is engaged at this load (about 4 requests decode per step, about 30 rows). Bit-identity beyond the screen: a one-card gate of 204 trials on each of the 226 routed (site, rows) cells, eager and in CUDA graphs ([gate](../bench/results/20261201T144553Z-inkling2-r30-gate)), and a shadow boot that compared both paths on every routed serving call (8,016 snapshot lines, 0 cells with a differing bit; [shadow](../bench/results/20261201T144620Z-inkling2-abreplay-r30-shadow)).

## Shard-local draft verification (r31)

**Gate, 2026-12-01** ([gate](../bench/results/20261201T200525Z-inkling2-abreplay-r31fix2-gate)): A1 = the r30 served defaults, V1 = image `sm120-r31` with `VLLM_INKLING_VERIFY_SHARD=1`, both with `--cudagraph-metrics`. On V1, [`docker/gpu_gate_verify_shard.py`](../docker/gpu_gate_verify_shard.py) ran on both cards (`torchrun --standalone --nproc-per-node=2`): 22 parity cases of 20 trials each, three served-tail cases and the lifecycle checks, every token, accept count and FP32 tile plane equal to the dense sampler's. A live smoke at T 0 and 1, one and eight requests at a time, took the packet path on 668 verify steps and the dense exchange on 68 (share 0.908), 562 of them after a full CUDA-graph replay. 11 greedy and 11 seeded prompts sent alone matched A1 on all 11 of each.

| exchange per step, 8 requests, rank 0 (median of 20 trials) | dense | packets |
| --- | ---: | ---: |
| greedy rows: bytes sent / exchange time | 12.9 MB / 0.57 ms | 0.53 MB / 0.10 ms |
| sampled rows: bytes sent / exchange time | 18.5 MB / 0.85 ms | 0.78 MB / 0.18 ms |

**Screen, 2026-12-01** (order A V V A A V, no adapter, [screen](../bench/results/20261201T200903Z-inkling2-abreplay-r31fix2)): A = the r30 served defaults (image `sm120-r30`), V = image `sm120-r31` with `VLLM_INKLING_VERIFY_SHARD=1`. Per boot: Spec-Bench at 8 streams, the fixed-work replay at 10 sessions and the 8 greedy prompts.

| | A1 / A2 / A3 (r30) | V1 / V2 / V3 (r31) | change of the means |
| --- | ---: | ---: | ---: |
| fixed-work decode, 10 sessions (tok/s of service) | 167.9 / 159.8 / 171.6 | 180.3 / 184.7 / 180.4 | +9.2 % |
| Spec-Bench aggregate, 8 streams | 1,611.8 / 1,616.3 / 1,601.8 tok/s | 1,646.8 / 1,673.8 / 1,677.2 tok/s | +3.5 % |
| Spec-Bench per-stream median, 8 streams | 187.7 / 190.7 / 187.0 tok/s | 190.3 / 192.8 / 194.1 tok/s | +2.1 % |
| greedy (8 prompts) against A1 | identical | identical | bit for bit |

Every V boot is above every A boot on fixed-work decode and on the Spec-Bench aggregate; all six boots replayed the same requests (equal `work_hash`). The served re-measure's last counter line shows 95.1 % of verify steps on the packet path ([counters](../bench/results/20261201T212222Z-inkling2-boot-r31/verify-shard-counters.txt)).

**Conditions.** The packet tiles reproduce the thread layout that Triton 3.8.0 gives the stock statistics kernel, and Triton is not among the installer's pins: re-run the gate on any image with another Triton before serving. The flag set to `0` on the r31 image was not measured, so roll back with the r30 image: `scripts/build-image.sh r30`, then `IMAGE=inkling2-rtx5090:sm120-r30 VLLM_INKLING_VERIFY_SHARD=0 scripts/serve.sh`. The independent review before serving found no path where the two cards enter different collectives; it noted that seeded parity past the tile statistics (the final fold and the random draws) rests on the gate's token and count checks rather than a bit-level comparison of those values, and that a failure after both cards agreed to use the packets stops the engine on both instead of falling back.

## Reasoning effort

The recipe records `none` and `max` as the endpoints. It exercises `none` in GSM8K and uses the checkpoint default in agent replay. The archived results do not contain the template's complete accepted-value list or its literal default. Check the selected checkpoint's `chat_template.jinja` or the `chat_template` field in `tokenizer_config.json` for intermediate values. The launcher leaves the default to that template.

Send the effort in `chat_template_kwargs`, as shown in [Quick start](../README.md#quick-start). The [headline benchmark](../bench/headline_inkling.py) also sets it for tokenization.

Set this field in your client for requests that should use the same effort. Even `none` can spend generation tokens on reasoning. Leave enough output budget for the answer. The [r13 GSM8K reference](../bench/results/20261122T192343Z-inkling2-quality-r13) uses 4,096 generation tokens and a non-matching stop string.

## Historical overlay progression

Spec-Bench per stream (median), one boot each, README protocol:

| Configuration | 1 stream | 4 streams | 8 streams | KV pool | Results |
| --- | ---: | ---: | ---: | ---: | --- |
| r4: first published (bf16 KV, vLLM's default sequence limit) | 351 | 205 | 138 | 312,417 | [r4](../bench/results/20261121T021530Z-inkling2-specbench-served-r4) |
| r5: decode products off cuBLAS, 16 sequences, bf16 KV | 373 | 225 | 171 | 481,529 | [bf16 boot](../bench/results/20261121T131647Z-inkling2-fp8kv) |
| r5 with the fp8 KV cache | 369 | 226 | 171 | 699,259 | [fp8 boot](../bench/results/20261121T131647Z-inkling2-fp8kv) |
| r8: + step budget + batch-sharded sampling | 372 | 237 | 181 | 699,885 | [r8](../bench/results/20261121T222403Z-inkling2-specbench-served-r8) |
| r10: + conv pages + draft sharding | 376 | 242 | 188 | 818,388 | [r10](../bench/results/20261122T053112Z-inkling2-specbench-served-r10) |

The r8 changes target concurrent traffic with long prompts. Median TTFT at four and eight streams went from 56 / 74 ms
(r5 fp8) to 55 / 70 ms on Spec-Bench, whose prompts are short. The scheduler budget matters most when a long prefill
arrives while other streams decode, as in agent sessions.

## fp8 KV cache

`--kv-cache-dtype fp8` stores the target's KV cache in unit-scale E4M3, which Inkling's SM120 attention reads natively.
The drafter's own cache stays bf16 (the overlay's drafter KV write covers the unquantized cache only).
[Results](../bench/results/20261121T131647Z-inkling2-fp8kv), two boots of image r5:

| | bf16 | fp8 |
| --- | ---: | ---: |
| KV pool | 481,529 tokens | 699,259 tokens |
| Spec-Bench per stream, 1 / 4 / 8 streams | 373 / 225 / 171 tok/s | 369 / 226 / 171 tok/s |
| Cold prefill at 8K / 246K | 18,577 / 8,680 tok/s | 18,160 / 8,559 tok/s |
| Mean NLL, 8,191-token code text | 0.4035 | 0.4025 |
| Mean NLL, 32,767-token code text | 0.3186 | 0.3197 |

Paired over the same tokens, fp8 minus bf16 is −0.00099 nats/token (standard error 0.00148) at 8K and +0.00109
(0.00073) at 32K. fp8 is not bitwise identical to bf16: greedy text diverges after 0–204 characters.

## Decode-aware step budget (`VLLM_DECODE_STEP_BUDGET`, image r8)

vLLM schedules up to 2,048 tokens per step here, so a long prefill runs in 2,048-token chunks. Every decoding stream
waits for each chunk. The overlay's `patch_sched.py` caps a step at `VLLM_DECODE_STEP_BUDGET` tokens while any running
request is decoding. A prefill with nobody decoding keeps the 2,048-token chunks, so a request served alone is
scheduled exactly as without the patch. Both alternatives cost something:

- **vLLM's global `--max-num-batched-tokens 1024`** caps every step. It changed greedy output on all three long prompts,
  because their prefill is cut differently, and cost 5–10 % cold prefill
  ([results](../bench/results/20261121T173337Z-inkling2-global-batch-1024)).
- **`--long-prefill-token-threshold`** caps each request's chunk. It kept output and prefill, but several prefilling
  requests still filled 2,048-token steps.

With the budget, greedy output matched on the same 11 prompts and cold prefill stayed within 1 %. [r8 results](../bench/results/20261121T192820Z-inkling2-stepbudget-identity)

## Fair prefill (`--long-prefill-token-threshold 768 --long-prefill-token-threshold-adaptive`)

This is the historical r10 comparison, with a 262,144-token window, the base name and the Python frontend.

With the step budget alone, one long cold prompt takes most of every step until it is done, so a short request that arrives behind it waits for the whole prefill: 20 s behind a 196K-token prompt. With `-adaptive`, vLLM caps each prefilling request's chunk at max(768, 2,048 / number of prefilling requests) only while more than one request is prefilling. A request served alone is scheduled exactly as before, so its output and cold prefill rate do not change.

On four boots in the order A G A G ([results](../bench/results/20261122T092118Z-inkling2-fair-prefill-768)), the short newcomer's first token came after 0.5 s instead of 20.4 s and a 16K newcomer's after 6.7 s instead of 21.5 s. The long prompt took 1.16x its time alone instead of 1.07x. Greedy output on 11 prompts stayed identical and cold prefill stayed within 1 %. The agent replay's aggregate decode at 10 sessions was 2–4 % lower (both G boots below both A boots); at 6 sessions it was within the A-to-A spread.

## Rust frontend

`VLLM_USE_RUST_FRONTEND=1` replaces vLLM's Python API server with its Rust one; the engine is unchanged. On four historical r10 boots in the order A F A F (A: Python frontend, F: Rust frontend; [results](../bench/results/20261122T133833Z-inkling2-rustfe-ab)), the agent replay's median first token was 0.08–0.10 s sooner on both F boots at 6 and 10 sessions, with long prompts (median about 85–90K tokens) whose request handling the Python frontend does per request. Throughput stayed within the A-to-A spread.

| Boot | 6 sessions: aggregate, first token p50 / p90 | 10 sessions: aggregate, first token p50 / p90 | Spec-Bench 8 / 16 streams aggregate |
| --- | ---: | ---: | ---: |
| A1 | 517 tok/s, 0.26 / 0.71 s | 695 tok/s, 0.32 / 0.84 s | 1,586 / 2,420 tok/s |
| F1 | 533 tok/s, 0.16 / 0.58 s | 703 tok/s, 0.23 / 0.73 s | 1,610 / 2,410 tok/s |
| A2 | 514 tok/s, 0.23 / 0.70 s | 708 tok/s, 0.30 / 0.87 s | 1,611 / 2,456 tok/s |
| F2 | 517 tok/s, 0.15 / 0.55 s | 706 tok/s, 0.20 / 0.79 s | 1,604 / 2,417 tok/s |

At temperature 0 the 11 `bench/greedy.py --long` outputs had the same content, reasoning text and completion token counts on all four boots, except one long prompt whose reasoning ends in `"\n  "` on the F boots: the Rust frontend returns the last whitespace characters of the reasoning that the Python frontend drops. Its `usage` also omits the empty `prompt_tokens_details.multimodal_tokens` field. The tool-call, image and sampled smoke checks passed on all four boots, and tool-eval (tool-eval-bench 2.1.0) on the historical r10 Rust boot scored 83.5 ± 3.0 (82.8 ± 2.5 with the Python frontend).

## Batch-sharded sampling (`--enable-batch-sharded-sampling`, image r8)

At tensor parallel 2, vLLM gathers the full logits on both cards and samples every request on both. With batch-sharded
sampling, each request is sampled on one card from the two cards' vocabulary shards. The day-0 image disables it for
Inkling ("does not implement compute_logits_local"). The overlay's `patch_bss.py` adds that method: the same head and
soft-cap without the gather. The drafter's logits cache stays replicated. Spec-Bench at eight streams, paired boots, both
with the step budget: 167 / 169 → 182 / 180 tok/s per stream (+7.6 %), TTFT unchanged
([results](../bench/results/20261121T212103Z-inkling2-sharded-sampling-specbench)). One request at a time, output is
identical with and without it: at temperature 0, and at temperature 1.0 with a fixed seed per request, on 11 prompts
over four boots ([results](../bench/results/20261121T231722Z-inkling2-seeded-identity)).

## Conv pages and draft sharding (overlay r10)

The historical r10 A/B covered these two changes. The captured lone-request outputs matched on 11 prompts:

- **Conv pages** (`VLLM_INKLING_CONV_PAGE=1` with `--block-size 64`, `patch_convpage.py`). Inkling's short-conv layers
  keep a small rolling state per request. The day-0 image stores it in pages sized like the attention pages, so most of
  each conv page is padding. The overlay gives it eight-token pages of its own size in vLLM's block-outer layout. The
  GPU gate compares every kernel that reads or writes the state with the unpatched layout: unaligned and chunked
  prefill, block boundaries, decode with verification, prefix copies and CUDA-graph replay, 20 trials each.
- **Draft sharding** (`VLLM_INKLING_DRAFT_SHARD=1`, `patch_draftshard.py`). DSpark proposes 7 tokens per step, and for
  each it gathered the full-vocabulary draft logits from both cards. With the overlay each card samples from its own
  vocabulary shard (the Gumbel noise is keyed by global token id, so it is the same noise), and the cards exchange one
  small packet each with their winner. The two-card gate checks that draft token ids and the verifier's inputs are
  bitwise equal for greedy and probabilistic drafting (fp32 and fp64 noise, mixed batches), eager and in CUDA-graph
  replay, 20 trials each.

Paired boots (A C A C), r8 against r10 with both on
([results](../bench/results/20261122T032748Z-inkling2-r10-combined)):

| | r8 | r10 |
| --- | ---: | ---: |
| KV pool | 699,885 tokens | 818,388 tokens |
| Cold prefill at 2K / 8K / 246K | 17,911–17,949 / 18,253–18,367 / 8,572–8,577 tok/s | 18,702–18,778 / 18,446–18,483 / 8,691–8,692 tok/s |
| Spec-Bench per stream, 1 / 4 / 8 streams | 371 / 238–242 / 176–178 tok/s | 376–378 / 242 / 181–189 tok/s |
| Spec-Bench aggregate at 8 streams | 1,517 / 1,536 tok/s | 1,592 / 1,600 tok/s |
| Text vs the first r8 boot, one request at a time (11 prompts, greedy and seeded) | identical | identical |

Draft sharding alone, paired boots (A S A S): Spec-Bench aggregate at 4 / 8 streams 1,002 / 1,538–1,545 →
1,030–1,033 / 1,587–1,596 tok/s, one stream 372 → 374 tok/s, text identical
([results](../bench/results/20261122T012901Z-inkling2-draftshard)).

## Output under concurrency (image r8)

With several requests in flight, output is not reproducible on this engine. Which requests share a step changes the
kernels' arithmetic. Two passes of the same 22 concurrent requests on the same boot gave 0 of 22 identical outputs, in
every configuration tried. Measured by how long two passes' texts stay identical, sharded sampling diverges no sooner
than the configuration without it diverges from itself
([results](../bench/results/20261121T221734Z-inkling2-batched-parity), `bench/batched.py`). One request at a time,
greedy output is deterministic (`bench/greedy.py`).

## Drafter on or off

Spec-Bench with the README's protocol (forced 256 tokens), tensor parallel 2 with NCCL all-reduce both ways, the same
image: [drafter off](../bench/results/20261121T012150Z-inkling2-specbench-nospec-r3); drafter on gave 319 / 184 / 115
tok/s per stream and 347 / 719 / 997 aggregate at 1 / 4 / 8 streams on the same boot setup (before the PCIe all-reduce
below, which adds about 10 % to both).

| Streams | Off: per stream / aggregate / TTFT | On: per stream / aggregate / TTFT |
| ---: | ---: | ---: |
| 1 | 206 / 203 tok/s / 34 ms | 319 / 347 tok/s / 37 ms |
| 4 | 128 / 492 tok/s / 99 ms | 184 / 719 tok/s / 62 ms |
| 8 | 114 / 905 tok/s / 2.1 s | 115 / 997 tok/s / 81 ms |

The drafter helps most at low concurrency. The drafter-off run's median TTFT at eight streams was 2.1 s on its boot.

## All-reduce and one card versus two

Inkling's fused all-reduce needs NVLink multicast, which the PCIe-only RTX 5090 lacks, and vLLM's custom all-reduce has
no sm_120 code in the day-0 image, so tensor parallel 2 falls back to NCCL. Drafter off, Spec-Bench c1 / c4:

| Configuration | Per stream, 1 stream | Aggregate, 4 streams | Mean time per output token, 1 stream |
| --- | ---: | ---: | ---: |
| One card (tensor parallel 1, 32K context) | 177 tok/s | 418 tok/s | 5.67 ms |
| Two cards, NCCL | 206 tok/s | 492 tok/s | 4.92 ms |
| Two cards, FlashInfer PCIe IPC all-reduce | 222 tok/s | 546 tok/s | 4.52 ms |

Results: [one card](../bench/results/20261121T014555Z-inkling2-specbench-tp1-nospec-32k),
[PCIe IPC](../bench/results/20261121T015459Z-inkling2-specbench-tp2-nospec-pcieipc). Communication is about 0.4 ms of the
per-token time; the rest is spent inside each card (48 layer applications per token on the sm_120 Triton paths). With
the drafter, the PCIe all-reduce raises Spec-Bench from 319 / 184 / 115 to 351 / 205 / 138 tok/s per stream, with the
drafter's drafted and accepted token counts unchanged at one and four streams.

DSpark only accepts 7 draft tokens: the checkpoint's block size is 8, and vLLM refuses any other
`num_speculative_tokens`.

## Correctness of drafted output

Speculative decoding is lossless in exact arithmetic. On this engine, greedy output with the drafter is deterministic
for a request served alone (identical across runs and across server restarts) but is not token-identical to greedy output without it: the two
diverge after a few hundred characters. To check that the drafter is not the cause, `bench/teacher_check.py`
replays each greedy generation as a prompt, where prefill never uses the drafter,
and checks whether each generated token is the target's top choice:

| Server | Generated tokens | Not the prefill top choice | Median / max log-prob gap |
| --- | ---: | ---: | ---: |
| Drafter on | 3,781 | 136 (3.6 %) | 0.20 / 1.16 |
| Drafter off | 3,602 | 131 (3.6 %) | 0.17 / 1.24 |

The rate and the gap distribution are the same with and without the drafter: decode and prefill take different kernel
paths in this engine (NVFP4/MXFP8 GEMMs at different batch shapes), and near-ties flip either way. The drafter adds
nothing measurable on top. Its acceptance length (2.95 on Spec-Bench, 3.16 on long code output) also matches the
model card's. Raw: [teacher check](../bench/results/20261121T0022Z-inkling2-teacher-check).

The teacher check ran on image r3, before its patch guards were hardened (same kernels and patched code paths).

## One model copy per card

The historical [TP1 Spec-Bench run](../bench/results/20261121T014555Z-inkling2-specbench-tp1-nospec-32k/server.txt) used one card, a 32K context and no drafter. The current TP2 launcher shares the model over both cards. See [Compatibility profiles](#compatibility-profiles) for the unmeasured r14 TP1 launch shape.

## Unsupported on sm_120 in the day-0 image

Without the overlay and flags in `scripts/serve.sh`, these fail with `cudaErrorNoKernelImageForDevice`:

| Path | Where | Handling |
| --- | --- | --- |
| FlashInfer warmup autotune | `kernel_warmup.flashinfer_autotune` | `--kernel-config '{"enable_flashinfer_autotune":false}'` |
| DSpark KV-cache write | `reshape_and_cache_flash` from the drafter's `_write_kv` | Triton scatter (`docker/kv_write_sm120.py`) |
| Fused vocab-parallel embedding (TP 2) | `ops.vocab_parallel_embedding` | unfused path on SM12x (`docker/patch_embedding.py`) |
| Custom all-reduce (TP 2) | vLLM `custom_all_reduce` | `--disable-custom-all-reduce` |

## DFlash2 drafter versus the checkpoint's DSpark head (opt-in, overlay r15, 2026-11-24)

The DFlash2 drafter replaces the checkpoint's DSpark head. Same boot settings, same prompts, tensor parallel 2, 1M
window, both names: Spec-Bench c1 and c4 at 60 prompts per cell, forced 256 tokens, temperature 0, run twice each way
(A B A B). Result: [screen](../bench/results/20261124T152845Z-inkling2-ab-dflash2).

| | DSpark A1 / A2 | DFlash2 B1 / B2 | Change |
| --- | ---: | ---: | ---: |
| Decode median, one stream (tok/s) | 384.0 / 385.0 | 525.8 / 524.7 | **+37 %** |
| Decode median, four streams (tok/s) | 233.1 / 238.9 | 305.0 / 320.7 | **+33 %** |
| Aggregate, one stream (tok/s) | 426.8 / 428.2 | 549.0 / 547.6 | +29 % |
| Aggregate, four streams (tok/s) | 981.7 / 991.2 | 1,267.7 / 1,281.4 | +29 % |
| Acceptance length, c1 / c4 | 3.061 / 2.906 | 4.172 / 4.022–4.035 | +36 % / +38 % |
| Median TTFT, c1 / c4 (ms) | 32.4 / 59.9 | 33.3 / 60.5 | unchanged |
| KV pool (tokens) | 1,264,522 | 1,357,651 | +7.4 % |
| Greedy text versus A1 | 8/8 | 8/8 | identical |

Both repeats agree on draft counts and acceptances (the workload is deterministic at temperature 0), so the A-A spread
is effectively zero. The DSpark arm keeps compact conv pages and draft sharding; the DFlash2 arm runs stock cache pages
with `--block-size 64` and, because the target and drafter share a boot, its pool is larger rather than smaller.

Two things the drafter needs that are not flag choices, both in overlay r15 ([`docker/README.md`](../docker/README.md)):
the target's embedding norm applied to the drafter's inputs, and the selector's `after_correction` softcap order.
Without them the drafter binds but accepts about 0.2 % of its draft tokens. Keeping the drafter's own
`eagle_aux_hidden_state_layer_ids` verbatim matters for the same reason: the engine-derived `+1` form selects the wrong
layer visits and accepts nothing.

The agent replay inverts this comparison: at six sessions DFlash2 reached 189.2 tok/s per stream and 509
aggregate against DSpark's 212.6 / 501, and at ten 130.6 / 628 against 155.9 / 733, with acceptance 3.10 / 3.05
against 3.82 / 3.96. That is why `DRAFTER` defaults to `dspark` since 2026-11-25.

