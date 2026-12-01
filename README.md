# Inkling-2-Mini on two RTX 5090s

![Recipe card: decode at 1 to 16 agents, cold prefill, 1M window, KV pool and memory on two RTX 5090s, 2026-12-01](docs/img/recipe-card-50de74f2.png)

Serving configuration, vLLM overlay and launch scripts for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on x86-64 Linux with two RTX 5090s (32 GB each), Docker and the NVIDIA Container Toolkit.

**Goal**: run many coding agents at once from one desktop box. Agent traffic is long conversations that grow with every tool call: each turn appends a few thousand new tokens to a prompt of 40K to 200K tokens that is mostly in the prefix cache. The configuration follows from that: both cards serve one model copy with tensor parallelism so the KV pool is as large as possible (a 1M-token window, up to 16 sequences), the checkpoint's own drafter speeds up decode, the scheduler keeps decoding streams moving while a newcomer's prompt is read, and the prefill attention is split across the GPU so that a turn over a long cached context reaches its first token sooner.

- **Model**: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines; 26B total, 3.4B active; text and images in), the official checkpoint and its own DSpark drafter (7 draft tokens), served as `inkling-2-mini`.
- **Engine**: vLLM's Inkling day-0 image plus an overlay ([`docker/`](docker/README.md), image `sm120-r28`) that makes it run on the RTX 5090, applies four upstream vLLM fixes and adds split-KV prefill attention.
- **Window and KV pool**: up to 1,048,576 tokens per request; fp8 KV cache of 24,812 blocks of 64 tokens per card (15.14 GiB), shared by 16 sequences, tensor parallel over both cards (2026-12-01 boot).
- **Enabled**: images, reasoning, tool calls. The abliterated name `inkling-2-mini-ablit` and the DFlash2 drafter are opt-in and off by default.

[Quick start](#quick-start)

## Numbers

Served configuration, one boot on 2026-12-01 at stock power limits ([how the numbers are measured](#how-the-numbers-are-measured)). Decode rate is one stream's output tokens per second from its first to its last token, averaged over the requests; the aggregate is the sum over the streams running together; time to the first token (TTFT) is separate.

![Decode: aggregate and per-stream rate at 1, 4, 8 and 16 streams for code at depth, Spec-Bench, and Spec-Bench without the drafter](docs/img/decode.svg)

Blue: code with a 2K append, averaged over the 1K / 32K / 64K cached depths. Brown: Spec-Bench. Grey dashed: Spec-Bench without the drafter, on an earlier image ([`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)).

- **Agent sessions**: 833 tok/s summed with 10 coding-agent sessions replayed at once (prompts of about 39K to 202K tokens, mostly cached), 154 per stream, first token 0.16 s median and 0.48 s p90; 513 tok/s with 6 sessions (243 per stream), first token 0.11 s median.
- **1 agent**: 415 tok/s on Spec-Bench with a median first token of 33 ms. Cached code at 1K depth with a 2K append reached 543 tok/s.
- **16 agents**: 2,428 tok/s summed on Spec-Bench (152 each, first token 99 ms); 2,783 on cached code at 1K (144 each); 2,508 at 64K cached context (125 each).

![Cold prefill rate and time to first token versus prompt length](docs/img/prefill.svg)

- **Cold prefill**: 18,976 tok/s at 2K prompt tokens, 16,773 at 61K and 12,082 at 246K (20.3 s to the first token).
- **Quality**: tool-eval 89.5 ± 2.4 over 4 trials of 69 scenarios (tool-eval-bench 3.0.0, which sends tool-calling turns' reasoning back); GSM8K 94.5 % (5-shot, 200 problems).

Sources: Spec-Bench [`specbench-served-r28`](bench/results/20261201T091901Z-inkling2-specbench-served-r28), code [`code-r28`](bench/results/20261201T091803Z-inkling2-code-r28), prefill [`prefill-r28-a`](bench/results/20261201T091803Z-inkling2-prefill-r28-a), agent sessions [`pi-r28`](bench/results/20261201T091803Z-inkling2-pi-r28), tool-eval [`tooleval30-r28`](bench/results/20261201T095102Z-inkling2-tooleval30-r28), GSM8K [`quality-r28`](bench/results/20261201T091803Z-inkling2-quality-r28), memory [`boot-r28`](bench/results/20261201T091803Z-inkling2-boot-r28). Full tables: [details](#all-numbers).

### What changed on 2026-12-01

The overlay now splits the prefill attention of the full-attention layers across the GPU when a chunk reads at least 8,192 cached tokens ([split-KV prefill attention](#split-kv-prefill-attention)). That is the shape of every agent turn over a long conversation, and of the later chunks of a long cold prompt.

| | before | now | measured |
| --- | ---: | ---: | --- |
| first token of a 2.2K-token turn over 100K cached tokens | 0.306 s | 0.200 s | same session, two boots each, 2026-12-01 ([screen](bench/results/20261201T024215Z-inkling2-abreplay-r28)) |
| same over 200K cached tokens | 0.474 s | 0.257 s | same session ([screen](bench/results/20261201T024215Z-inkling2-abreplay-r28)) |
| cold 246K-token prompt, first token | 28.2 s | 20.3 s | 2026-11-22 r13 against the 2026-12-01 served boot |
| 10 agent sessions: aggregate decode / first token p50 | 685 tok/s / 0.22 s | 833 tok/s / 0.16 s | 2026-11-22 r13 against the 2026-12-01 served boot; the same-session screen measured 697 → 830 tok/s and 0.23 → 0.17 s (means of two boots each) |

The "before" columns of the screen rows are image r26 (the previous overlay plus the four upstream fixes, which measured speed-neutral and output-identical on its own); both arms of the screen had the abliteration adapter loaded, as served then, with every request on `inkling-2-mini`. Split-KV is not bit-identical: its change to greedy output and logprobs is the same size as the drift a prompt already shows between running alone and running beside other requests ([numerics](#split-kv-prefill-attention)). The abliterated name is no longer loaded by default.

## Quick start

Use x86-64 Linux, two RTX 5090s (32 GB each), Git, Bash, Python 3 with `venv`, curl, and a **local** Docker Engine with the NVIDIA Container Toolkit. The day-0 image needs a CUDA 13 driver. The archived measurements ran on Ubuntu 24.04 (kernel 7.0), NVIDIA driver 610.57.04, Docker 29.1.3 and NVIDIA Container Toolkit 1.20.0; older CUDA 13 drivers (R580 and later) are untested.

Allow about 20.1 GB for the checkpoint and bundled drafter (19.5 GB + 636 MB), plus space on the Docker and cache volumes. The image and Triton cache sizes were not recorded. The first build needs Docker Hub access. Package and model downloads need access to PyPI and the Hugging Face Hub.

1. Follow NVIDIA's [Container Toolkit installation and Docker setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). For a standard rootful Docker Engine, the runtime setup is:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   nvidia-smi -L
   ```

   Use device indices from `nvidia-smi -L` in `GPUS` below. Your account must be able to run `docker` against the local daemon so the model and cache bind mounts resolve on this host.

2. Clone and fetch the checkpoint in a venv. Every archived result was measured on the revision below.

   ```bash
   git clone https://github.com/adrienbrault/inkling-2-mini-2x-rtx5090.git
   cd inkling-2-mini-2x-rtx5090
   python3 -m venv .venv
   . .venv/bin/activate
   python -m pip install huggingface_hub
   export MODEL_DIR="$PWD/../Inkling-2-Mini"
   hf download thinkingmachines/Inkling-2-Mini --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --local-dir "$MODEL_DIR"
   ```

   If a download requires access, sign in on its Hub page and accept or request any access shown there, then run `hf auth login` in the venv and retry. Use a fresh directory for another revision. The launcher checks the config, tokenizer, bundled `mtp.safetensors` and every target shard listed by `model.safetensors.index.json` when the index exists.

3. Build the overlay, check the same device selection Docker will use for serving, and start the server in the foreground.

   ```bash
   scripts/build-image.sh
   docker run --rm --gpus "\"device=${GPUS:-0,1}\"" --entrypoint nvidia-smi "${IMAGE:-inkling2-rtx5090:sm120-r28}" -L
   scripts/serve.sh
   ```

   The build and launch share the default tag `inkling2-rtx5090:sm120-r28`. Set the same `IMAGE` in both commands to use another tag. Before the first boot of an image, `scripts/serve.sh` runs [`docker/warm_cache.py`](docker/warm_cache.py) on one GPU: it compiles the 129 Triton variants of the split-KV prefill kernels into `CACHE_DIR` (`$HOME/.cache/inkling2-vllm` by default), so their first use does not compile on the request path, and records a marker so later launches skip it. Allow a few minutes more on a cold Triton cache for the rest of the engine. The engine prints warmup and KV cache information in the launch terminal. The API binds to loopback with no API key.

4. In a second terminal from the repository root, list the served names, try chat, and run the smoke suite.

   ```bash
   export URL=http://127.0.0.1:8000
   curl -fsS "$URL/v1/models"
   curl -fsS "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{
     "model": "inkling-2-mini",
     "messages": [{"role": "user", "content": "What is 2 plus 2?"}],
     "chat_template_kwargs": {"reasoning_effort": "none"}
   }'
   EXPECT_MODELS=inkling-2-mini scripts/check.sh reports/smoke
   ```

   The check accepts a comma-separated list of required IDs and tests every returned name. It waits up to `READY_TIMEOUT` seconds (default 300), then checks chat, tools, images, sampled output and structured output. It keeps reports in the given directory. If it fails without a directory argument, it prints the temporary report directory. Structured cases use a 4,096-token output budget and `reasoning_effort: none`. The 2026-12-01 served boot passed the feature smoke (tool call, image input, four sampled outputs; [`quality-r28`](bench/results/20261201T091803Z-inkling2-quality-r28)); the structured-output pass was not re-run on it.

   **Agent clients**: send each assistant message's reasoning back in the conversation history, as `reasoning_content` (the served frontend also accepts `reasoning`). The chat template renders it on every earlier assistant turn; a client that drops it runs the model without its earlier reasoning. [`bench/think_echo_probe.py`](bench/think_echo_probe.py) checks that the server renders it: on r14 both field names added the reasoning to the prompt, on plain and tool-calling turns ([`tooleval-think-r14`](bench/results/20261123T203803Z-inkling2-tooleval-think-r14)/echo-probe.json). On tool-eval's short tool loops (at most 8 turns) the echo made no measurable difference ([tool calling](#how-the-numbers-are-measured)); longer agent sessions were not compared.

5. Optional: the abliterated name `inkling-2-mini-ablit` beside `inkling-2-mini` ([abliterated name](#abliterated-name), measured on earlier configurations). Fetch the adapter, then launch with `ABLIT=1` and expect both names in the check:

   ```bash
   scripts/fetch-adapter.sh "${MODEL_DIR%/}-ablit"
   ABLIT=1 scripts/serve.sh
   EXPECT_MODELS=inkling-2-mini,inkling-2-mini-ablit scripts/check.sh reports/smoke-ablit
   ```

   Check the [adapter](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA) page for access. `ABLIT_DIR=/path` selects another adapter directory.

6. Optional: the DFlash2 drafter ([opt-in](#the-dflash2-opt-in), measured 2026-11-24). It has its own image, overlay r15, without the r26/r28 changes:

   ```bash
   scripts/build-image.sh dflash2
   export DRAFT_DIR="$PWD/../Inkling-2-Mini-DFlash2"
   scripts/fetch-drafter.sh "$DRAFT_DIR"
   MODEL_DIR="$MODEL_DIR" DRAFT_DIR="$DRAFT_DIR" DRAFTER=dflash2 scripts/serve.sh
   ```

   The fetch pins revision `4f9088ea` and verifies the 989,975,616-byte `model.safetensors`; it also writes the drafter's `eagle_aux_hidden_state_layer_ids`, which must stay equal to its `dflash_config.target_layer_ids`.

### Launch overrides

Set overrides on `scripts/serve.sh` or export them first. The evidence column refers to archived runs except where it says local stubs.

| Override | Effect | Evidence |
| --- | --- | --- |
| `MAX_MODEL_LEN=262144` | Use a shorter prompt-plus-output window than the default 1,048,576. The warm-up runs again for the new window. | Both windows compared on [r10](bench/results/20261122T180116Z-inkling2-1m-window). The 2026-12-01 boot used 1M. |
| `GPUS=2,3` | Use two distinct numeric indices for TP2. For one index, set `DRAFTER=none`. | TP2 on two RTX 5090s and a [historical TP1 run](bench/results/20261121T014555Z-inkling2-specbench-tp1-nospec-32k). The `2,3` override was checked with local stubs. |
| `PORT=8022` | Publish a different host port. | 8022 appears in the archived evaluation metadata. |
| `ABLIT=1` | Also serve `inkling-2-mini-ablit` from `ABLIT_DIR` (default: the sibling `-ablit` directory). | [r13 adapter A/B](bench/results/20261122T182215Z-inkling2-r13-ab); the 2026-12-01 screen ran with the adapter loaded. Not re-measured on the served configuration. |
| `VLLM_INKLING_PREFILL_SPLIT=0` | Turn off split-KV prefill attention: bitwise the r26 prefill, slower turns over long cached contexts. | The r26 arm of the [screen](bench/results/20261201T024215Z-inkling2-abreplay-r28). |
| `VLLM_INKLING_PREFILL_SHORT=0` | Turn off the bitwise 64-row tiles for short chunks. | [GPU test](bench/results/20261201T034300Z-inkling2-r28-gpu-test): bitwise either way. |
| `WARM_CACHE=0` | Skip the one-time Triton warm-up; the variants then compile on first use, as stalls of seconds on the request path. | The screen's r28 boots ran without it: 3 and 5 replay stalls of at least 0.25 s at 10 sessions against none on r26. The warmed 2026-12-01 served boot logged 2 (3.9 s in total) at 10 sessions and none at 6; which kernels stalled was not recorded. |
| `MAX_NUM_SEQS=8` | Lower the concurrent sequence limit from 16. | 16 on every archived DSpark boot. Eight is an unmeasured fallback. |
| `GPU_MEMORY_UTILIZATION=0.92` | Set vLLM's per-device memory fraction; 0.92 is the default. | [2026-12-01 boot memory](bench/results/20261201T091803Z-inkling2-boot-r28/boot-memory.txt). |
| `DRAFTER=none` | Skip speculative decoding. The launcher then drops compact conv pages, draft sharding, in-kernel drafter RoPE and the prefill attention flags. | [Historical drafter-off TP2](bench/results/20261121T012150Z-inkling2-specbench-nospec-r3) and TP1. The r28 drafter-off profile was checked with local stubs. |
| `DRAFTER=dflash2` | Serve the DFlash2 block-diffusion drafter (`incoai/Inkling-2-Mini-DFlash2`) instead of the checkpoint's own DSpark head, on the r15 image (`scripts/build-image.sh dflash2`). It needs `DRAFT_DIR` and `VLLM_INKLING_DFLASH2_SM120=1`, which the launcher sets for it. | [DFlash2 A/B](bench/results/20261124T152845Z-inkling2-ab-dflash2/summary.json): +37 % decode at one stream on Spec-Bench, identical greedy text 8/8, but 189 vs 213 tok/s per stream at six agent sessions and 131 vs 156 at ten in the paired 2026-11-24 replay, so it stays opt-in. |
| `DRAFT_DIR=/path/to/Inkling-2-Mini-DFlash2` | Select the DFlash2 drafter directory when `DRAFTER=dflash2`. Empty with `DRAFTER=dflash2` is refused at launch. | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) via [`scripts/fetch-drafter.sh`](scripts/fetch-drafter.sh). |

For a port override, run `PORT=8022 scripts/serve.sh` in the launch terminal and `URL=http://127.0.0.1:8022 scripts/check.sh reports/smoke` in the client terminal. Pass the host-root URL, before `/v1`.

### Troubleshooting

- **Port busy**. Choose another `PORT` and point `URL` at it.
- **Container already exists**. Stop a running container with `docker stop inkling`. If a stopped container remains, remove it with `docker rm inkling`. Save logs first if needed with `docker logs inkling > inkling.log 2>&1`.
- **Cache errors**. Point `CACHE_DIR` at a directory writable by the Docker container and accessible on the daemon host.
- **Warm-up failed**. `scripts/serve.sh` stops and prints the warm-up's output; it needs one free SM120 GPU and the r28 image. Delete `CACHE_DIR/warm-cache/` to force it to run again.
- **Missing GPU kernel**. Check the selected devices, rebuild the overlay with the pinned base, and confirm the launcher uses the rebuilt tag. See the [SM120 compatibility notes](docs/CONFIGURATION.md#unsupported-on-sm_120-in-the-day-0-image).
- **Out of memory**. Free VRAM on both cards, then try a shorter window such as `MAX_MODEL_LEN=262144` and fewer sequences such as `MAX_NUM_SEQS=8`.

Use Ctrl-C in the launch terminal or `docker stop inkling` to stop. The container has a 30-second stop timeout and is removed when it exits. See [Configuration](docs/CONFIGURATION.md) for profiles and comparisons and [Reproduce](docs/REPRODUCE.md) for the measured settings and benchmark commands.

## All numbers

Served configuration (image `sm120-r28`, both prefill flags, `inkling-2-mini` only), 2026-12-01.

| | value | source |
| --- | --- | --- |
| context window | 1,048,576 tokens | [`scripts/serve.sh`](scripts/serve.sh) |
| KV cache | fp8 target KV (unit-scale E4M3), bf16 drafter KV, 16 sequences; 24,812 blocks of 64 tokens per card (15.14 GiB). vLLM logs 1,277,861 tokens, its admission estimate for a full-window request | 2026-12-01, [`boot-r28`](bench/results/20261201T091803Z-inkling2-boot-r28) |
| Spec-Bench decode, 1 / 4 / 8 / 16 streams (mean per stream; median) | 415 / 256 / 197 / 152 tok/s; 378 / 244 / 186 / 140 tok/s | 2026-12-01, [`specbench-served-r28`](bench/results/20261201T091901Z-inkling2-specbench-served-r28) |
| Spec-Bench decode aggregate, 1 / 4 / 8 / 16 streams | 415 / 1,022 / 1,580 / 2,428 tok/s | 2026-12-01, [`specbench-served-r28`](bench/results/20261201T091901Z-inkling2-specbench-served-r28) |
| Spec-Bench wall-clock output, 1 / 4 / 8 / 16 streams | 366.37 / 894.79 / 1,368.43 / 2,041.43 tok/s | 2026-12-01, [`specbench-served-r28`](bench/results/20261201T091901Z-inkling2-specbench-served-r28) |
| Spec-Bench TTFT (median), 1 / 4 / 8 / 16 streams | 33 / 57 / 66 / 99 ms | 2026-12-01, [`specbench-served-r28`](bench/results/20261201T091901Z-inkling2-specbench-served-r28) |
| DSpark acceptance length, Spec-Bench, 1 / 4 / 8 / 16 streams | 2.97 / 2.98 / 2.96 / 3.00 | 2026-12-01, [`specbench-served-r28`](bench/results/20261201T091901Z-inkling2-specbench-served-r28) |
| code at depth, 2K append, 1 stream (1K / 32K / 64K cached) | 543 / 563 / 541 tok/s | 2026-12-01, [`code-r28`](bench/results/20261201T091803Z-inkling2-code-r28) |
| code at depth, 2K append, 8 streams aggregate (1K / 32K / 64K cached) | 1,763 / 1,797 / 1,667 tok/s (212 / 202 / 182 per stream) | 2026-12-01, [`code-r28`](bench/results/20261201T091803Z-inkling2-code-r28) |
| code at depth, 2K append, 16 streams aggregate (1K / 32K / 64K cached) | 2,783 / 2,577 / 2,508 tok/s (144 / 134 / 125 per stream) | 2026-12-01, [`code-r28`](bench/results/20261201T091803Z-inkling2-code-r28) |
| agent replay, 6 / 10 sessions: aggregate decode | 513 / 833 tok/s (243 / 154 per stream) | 2026-12-01, [`pi-r28`](bench/results/20261201T091803Z-inkling2-pi-r28) |
| agent replay, 6 / 10 sessions: first token p50 / p90 | 0.11 / 0.50 s ; 0.16 / 0.48 s | 2026-12-01, [`pi-r28`](bench/results/20261201T091803Z-inkling2-pi-r28) |
| agent turn, about 2.2K new tokens over 32K / 100K / 200K cached, first token (median of 3; two boots) | 0.160, 0.159 / 0.200, 0.201 / 0.257, 0.259 s | 2026-12-01 screen, adapter loaded, [`abreplay-r28`](bench/results/20261201T024215Z-inkling2-abreplay-r28) |
| cold prefill TTFT, end to end | 0.11 / 0.44 / 3.66 / 20.3 s at 2,047 / 8,192 / 61,438 / 245,760 tokens | 2026-12-01, [`prefill-r28-a`](bench/results/20261201T091803Z-inkling2-prefill-r28-a) |
| tool-eval-bench 3.0.0, 69 scenarios, 4 trials, T=1.0, 8 in parallel | trial mean 89.5 (sd 2.4), median 90.5 | 2026-12-01, [`tooleval30-r28`](bench/results/20261201T095102Z-inkling2-tooleval30-r28) |
| GSM8K, lm-eval 0.4.12, 5-shot, n=200, T=0, `reasoning_effort` none | 94.5 % flexible extract (se 1.6); 66.0 % strict match | 2026-12-01, [`quality-r28`](bench/results/20261201T091803Z-inkling2-quality-r28) |

Served-path smoke checks on the same boot passed a tool call, an image input and four sampled generations at temperature 0.8 with the drafter (2026-12-01, [`quality-r28`](bench/results/20261201T091803Z-inkling2-quality-r28)).

Memory per card on 2026-12-01: 10.14 GiB for weights and non-torch memory, 15.14 GiB for the KV cache (24,812 blocks), 2.6 GiB kept for transient activations, and 0.60 GiB for CUDA graphs, inside a 28.88 GiB budget at 0.92 utilization ([boot memory](bench/results/20261201T091803Z-inkling2-boot-r28/boot-memory.txt)). How many tokens of context the pool holds at once was measured on an earlier configuration with 23,734 blocks per card: about 1.42M ([history](#historical-configurations)); it was not re-measured on this boot.

## Served configuration

- Weights: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), official NVFP4/MXFP8 checkpoint (19.5 GB) plus the bundled DSpark drafter `mtp.safetensors` (636 MB).
- Engine and image: `vllm/vllm-openai:inkling-2-mini` (vLLM `0.1.dev25855+g7cb5dae22`, pinned by digest in [`docker/Dockerfile`](docker/Dockerfile)) plus the [`docker/`](docker/README.md) overlay (`inkling2-rtx5090:sm120-r28`), built by [`scripts/build-image.sh`](scripts/build-image.sh) and started by [`scripts/serve.sh`](scripts/serve.sh) on port 8000 as `inkling-2-mini`.
- Parallelism and all-reduce: tensor parallel 2 (`--tensor-parallel-size 2`), FlashInfer PCIe IPC all-reduce (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`) with NCCL fallback, and vLLM's custom all-reduce off (`--disable-custom-all-reduce`).
- Drafter: DSpark (`"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","kv_cache_dtype":"auto"`), 7 draft tokens per step (the only value the checkpoint accepts), bf16 drafter KV cache, and draft sampling sharded across both cards (`VLLM_INKLING_DRAFT_SHARD=1`, overlay). `DRAFTER=dflash2` replaces it with the DFlash2 block-diffusion drafter on its own image, documented in [the opt-in section](#the-dflash2-opt-in).
- Context and KV pool: 1,048,576 tokens (`--max-model-len 1048576`, [1M window](#1m-window)), 16 concurrent sequences (`--max-num-seqs 16`), `--gpu-memory-utilization 0.92`, fp8 target KV cache in unit-scale E4M3 (`--kv-cache-dtype fp8`), and exact-size short-conv pages (`VLLM_INKLING_CONV_PAGE=1 --block-size 64`, overlay).
- Prefill attention: `VLLM_INKLING_PREFILL_SPLIT=1` and `VLLM_INKLING_PREFILL_SHORT=1` (overlay r28, [below](#split-kv-prefill-attention)), with the Triton variants compiled once by [`docker/warm_cache.py`](docker/warm_cache.py).
- Scheduler: `VLLM_DECODE_STEP_BUDGET=1024` (overlay): at most 1,024 tokens per step while any request is decoding, and 2,048 otherwise. Fair prefill (`--long-prefill-token-threshold 768 --long-prefill-token-threshold-adaptive`, stock vLLM): while several requests prefill, each gets at most max(768, 2,048 / their number) tokens per step.
- Sampling: `--enable-batch-sharded-sampling` (overlay): each request is sampled on one card from both cards' vocabulary shards.
- Frontend: vLLM's Rust API server (`VLLM_USE_RUST_FRONTEND=1`, stock vLLM) in place of the Python one: the same output text, token counts and throughput, and the first token about 0.1 s sooner on long agent prompts (2026-11-22, [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md#rust-frontend)).
- API, warmup and caches: `--reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice` (`reasoning_effort` `none` to `max`), `--enable-prompt-tokens-details` (reports cached prompt tokens in `usage`), FlashInfer warmup autotune off (`--kernel-config '{"enable_flashinfer_autotune":false}'`), and persisted Triton cache (`TRITON_CACHE_DIR=/root/.cache/triton`).
- No adapter: the abliteration LoRA is loaded only with `ABLIT=1` ([abliterated name](#abliterated-name)).

## Split-KV prefill attention

Inkling-2-Mini attends to the whole conversation in one layer of six; the others look at a sliding window. When an agent sends a 2K-token tool output on top of a 100K-token cached conversation, those full-attention layers take most of the turn's prefill: 62 % of it in a 2026-11-30 profile. The day-0 kernel gives each tile of query rows one block of GPU threads that reads every cached key in turn, so the last short chunk of a turn keeps 12 of the RTX 5090's 170 multiprocessors busy and the others wait.

With `VLLM_INKLING_PREFILL_SPLIT=1`, a chunk that reads at least 8,192 cached keys is split along the keys: each part of the GPU reads its own slice of the cache, and a small kernel that the decode path already uses merges the partial results. Key blocks that lie beyond the relative-position bias of every row in the tile skip the bias work. Shorter chunks and the sliding-window layers are unchanged. `VLLM_INKLING_PREFILL_SHORT=1` runs short single-request chunks with smaller tiles of the same kernel, which is bitwise identical. On one card the attention call for a 93-token tail over 128K cached keys went from 9.07 ms to 0.57 ms, and for a 2,048-token chunk from 18.1 ms to 8.7 ms ([kernel bench](bench/results/20261201T015020Z-inkling2-prefill-attn-bench)).

**Numerics**: split-KV is not bit-identical. Merging partial softmax sums changes the order of fp32 additions, so about half of the attention outputs differ from the day-0 kernel in the last bf16 bit, at the same distance from an fp32 reference ([GPU test](bench/results/20261201T034300Z-inkling2-r28-gpu-test): 45 of 45 case-trials within one bf16 row-ulp). Measured end to end on 12 long prompts (greedy, 64 tokens, top-20 logprobs), the drift from r26 to r28 has a KL mean of 0.0088; the same r26 server drifts by 0.0086 between a prompt sent alone and the same prompt sent beside six other requests, which happens on every concurrent turn ([fidelity floor](bench/results/20261201T034351Z-inkling2-fidelity-floor)). Prompts under 8,192 tokens are unaffected: the 8 short greedy prompts of the screen matched r26 exactly. Output quality on the served boot: tool-eval 89.5 ± 2.4 and GSM8K 94.5 % (above).

The full screen, the gate of the four upstream fixes and the fidelity table are in [Configuration](docs/CONFIGURATION.md#split-kv-prefill-attention-and-upstream-fixes-r26-r28).

## What the stack is

- **Model**: 24 decoder layers whose middle 12 run three times with shared weights (48 layer applications per token), 128-expert MoE with 8 active, and mostly sliding-window attention with one full-attention layer in six. Experts are NVFP4 in layers 0–19 and MXFP8 in layers 20–23.
- **Drafter**: DSpark, a 3-layer block drafter that reads target hidden states and proposes 7 tokens per step.
- **Overlay**: the day-0 image compiles its core library (`_C_stable_libtorch`) for `sm_80`, `sm_89`, `sm_90` and `sm_100` only, with no PTX fallback. Inkling's own Triton and Gluon kernels run on the RTX 5090 (`sm_120`). The overlay in [`docker/`](docker/README.md) checks the SHA-256 of every file it patches at build time. The served image carries two SM120 compatibility fixes, eight serving changes and four upstream vLLM fixes:
  - Triton KV-cache scatter for DSpark on SM12x with an unquantized drafter cache (`docker/kv_write_sm120.py`, `docker/patch_dspark.py`) and vLLM's unfused lookup-then-all-reduce path for `VocabParallelEmbedding` at tensor parallel 2 (`docker/patch_embedding.py`).
  - Two small bf16 decode products (loop controllers' down projection and short-conv dynamic taps) moved off cuBLAS onto Triton kernels for selected decode shapes (`docker/decode_sm120.py`, `docker/patch_decode.py`).
  - Decode-aware scheduler step budget (`VLLM_DECODE_STEP_BUDGET=1024`, `docker/patch_sched.py`): caps steps to 1,024 tokens while any stream is decoding and keeps 2,048-token chunks when no stream is decoding.
  - Local logits computation (`compute_logits_local`, `docker/patch_bss.py`), enabling `--enable-batch-sharded-sampling` without gathering full target logits on both cards.
  - Exact-size 8-token short-conv pages in vLLM's `BLNHC` block-outer layout (`VLLM_INKLING_CONV_PAGE=1` with `--block-size 64`, `docker/patch_convpage.py`), enlarging the pool by 17 % in vLLM's logged estimate (from 699,885 to 818,388 tokens on r10, 2026-11-22, [`r10-combined`](bench/results/20261122T032748Z-inkling2-r10-combined)).
  - Sharded DSpark draft sampling (`VLLM_INKLING_DRAFT_SHARD=1`, `docker/patch_draftshard.py`): each card samples from its vocabulary shard with Gumbel noise keyed by global token id and exchanges one small winner packet per draft position instead of all-gathering full-vocabulary draft logits seven times per step.
  - LoRA fast path (`VLLM_INKLING_LORA_SKIP=1`, `VLLM_INKLING_LORA_HEAD=1`, `docker/patch_lora.py`), used only with `ABLIT=1`: in a step with no adapter request, Inkling's attention skips its LoRA delta and the model keeps Inkling's own logits head.
  - DSpark RoPE without a window-sized table (`VLLM_INKLING_DRAFT_ROPE_ONTHEFLY=1`, `docker/patch_ropetable.py`): the drafter computes its cos/sin from the position inside its kernels from a 256-byte frequency vector, instead of reading an fp32 table with one row per position of the window (512 MiB per card at 1M). The A/B measured 819 more KV blocks per card at 1M (2026-11-22, [`r14-ab`](bench/results/20261122T203506Z-inkling2-r14-ab)).
  - Upstream fixes (r26, [`docker/upstream/`](docker/upstream)): [vllm#70246](https://github.com/vllm-project/vllm/pull/70246) (short-conv prefill tiles that end in padding read the conv cache instead of zeros; the served r14 kernel failed the PR's padded test cases), [#69452](https://github.com/vllm-project/vllm/pull/69452) and [#69288](https://github.com/vllm-project/vllm/pull/69288) (no Triton recompiles for new prompt sizes), [#61087](https://github.com/vllm-project/vllm/pull/61087) (LoRA shrink split-K cap, adapter only).
  - Split-KV and short-tile prefill attention (r28, `docker/patch_prefill_split.py`, [above](#split-kv-prefill-attention)).
  - Patch details, guard checks and credits: [`docker/README.md`](docker/README.md).

## How the numbers are measured

- **Boot and configuration**: Spec-Bench, code at depth, cold prefill, the agent replay, GSM8K and smoke checks ran on one boot of the served defaults (image `sm120-r28`, both prefill flags, 1M window, `inkling-2-mini` only, fair prefill, Rust frontend) at stock power limits on 2026-12-01, right after the Triton warm-up. Tool calling ran on a second boot of the same defaults the same morning. The agent-turn TTFT rows come from the same-day screen (image r26 against r28, two boots each, adapter loaded on all four, [`abreplay-r28`](bench/results/20261201T024215Z-inkling2-abreplay-r28)).
- **Figures**: [`bench/plot.py`](bench/plot.py) (`uv run bench/plot.py`) generates [`docs/img/decode.svg`](docs/img/decode.svg) and [`docs/img/prefill.svg`](docs/img/prefill.svg) directly from the raw files under [`bench/results/`](bench/results/).
- **Agent replay**: [`bench/inkling_replay.py`](bench/inkling_replay.py) `--preset pi` replays coding-agent sessions: long-lived conversations that grow with every tool call (preset prompt p10 / p50 / p90 of about 39K / 115K / 202K tokens, mostly prefix-cached), replies of 282 tokens median and short gaps between steps, temperature 1.0, 6 and 10 sessions at once, a 150 s scored window after 150 s of warmup (2026-12-01, [`pi-r28`](bench/results/20261201T091803Z-inkling2-pi-r28)). Aggregate decode is the tokens decoded inside the window divided by its length.
- **Agent turn**: [`bench/prefill_turn_probe.py`](bench/prefill_turn_probe.py): a fresh salted code context of 32K / 100K / 200K tokens is sent once to fill the prefix cache, then the same context plus an about 2.2K-token tool output, with one output token; three repetitions per depth, median reported.
- **Tool calling**: tool-eval-bench 3.0.0, 69 scenarios, 4 trials, temperature 1.0 (the checkpoint's default), 8 in parallel (2026-12-01, [`tooleval30-r28`](bench/results/20261201T095102Z-inkling2-tooleval30-r28)): trial mean 89.5 (standard deviation 2.4), median 90.5. Version 3.0.0 sends each tool-calling turn's reasoning back as `reasoning_content`; 2.1.0 dropped it from the history. On a 2026-11-23 r14 boot, 2.1.0 scored 82.0 (sd 1.4) and 2.1.0 with only that reasoning echo added ([`bench/tooleval_echo.py`](bench/tooleval_echo.py)) 81.5 (sd 1.3), so the echo alone made no measurable difference on this benchmark ([`tooleval-think-r14`](bench/results/20261123T203803Z-inkling2-tooleval-think-r14)); sending every assistant turn's reasoning back also made no difference on 2026-11-26 ([`tooleval-echoall`](bench/results/20261126T020217Z-inkling2-tooleval-echoall)).
- **GSM8K**: lm-eval 0.4.12 (`local-chat-completions`), 5-shot, first 200 problems, temperature 0, `reasoning_effort` `none`, 4,096-token generation budget and a non-matching stop string so brief reasoning does not truncate answers (2026-12-01, [`quality-r28`](bench/results/20261201T091803Z-inkling2-quality-r28)): 94.5 % flexible extract (standard error 1.6), 66.0 % strict match.

### Spec-Bench (`vllm bench serve`)

Measured 2026-12-01 ([`specbench-served-r28`](bench/results/20261201T091901Z-inkling2-specbench-served-r28), driver [`bench/specbench.sh`](bench/specbench.sh), summary [`bench/specbench_summary.py`](bench/specbench_summary.py)): 120-prompt stratified subsets of [Spec-Bench](https://github.com/hemingkx/Spec-Bench) per concurrency ([`bench/inputs/SPEC-BENCH.md`](bench/inputs/SPEC-BENCH.md)), temperature 0, 256 forced output tokens (`--ignore-eos`), 0 failed requests at every concurrency (38,963 input tokens, 30,720 generated tokens per cell). Per-request decode rates are skewed by the drafter's acceptance, so the mean exceeds the median. Decode aggregate is stream count times the mean request decode rate (the benchmark keeps every stream busy); wall-clock output throughput is vLLM's total generated tokens divided by benchmark duration, including prefill, TTFT and request turnover. Spec-Bench prompts are short, so split-KV does not engage on them; the one-stream draft counters equal the 2026-11-22 boot's.

| Streams | Decode per stream (median / mean) | Decode aggregate | Wall-clock output | Req/s | TTFT p50 / p99 | TPOT p50 / p99 | E2E p50 | Acceptance length |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 378 / 415 tok/s | 415 tok/s | 366.37 tok/s | 1.43 | 32.87 / 95.12 ms | 2.64 / 4.08 ms | 713.30 ms | 2.97 |
| 4 | 244 / 256 tok/s | 1,022 tok/s | 894.79 tok/s | 3.50 | 56.91 / 154.43 ms | 4.10 / 6.14 ms | 1,114.08 ms | 2.98 |
| 8 | 186 / 197 tok/s | 1,580 tok/s | 1,368.43 tok/s | 5.35 | 66.18 / 192.87 ms | 5.39 / 8.06 ms | 1,445.61 ms | 2.96 |
| 16 | 140 / 152 tok/s | 2,428 tok/s | 2,041.43 tok/s | 7.97 | 98.71 / 478.86 ms | 7.16 / 10.46 ms | 1,954.36 ms | 3.00 |

### Code at depth

Measured 2026-12-01 ([`code-r28`](bench/results/20261201T091803Z-inkling2-code-r28), [`bench/headline_inkling.py`](bench/headline_inkling.py) `code`): a shared code context from [ExLlamaV3](https://github.com/turboderp-org/exllamav3) sources cached at 1K / 32K / 64K tokens, a fresh salted tool-output append and a frozen HumanEval task per stream, 400 forced output tokens, temperature 0, `reasoning_effort` `none`. The shared context is verified as a cache hit on every stream. Aggregate is the tokens decoded by all streams during the window in which every stream is decoding, divided by that window's length.

| Cached context | Append | 1 stream | 4 streams: per stream / aggregate | 8 streams: per stream / aggregate | 16 streams: per stream / aggregate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 2K | 543 tok/s | 285 / 1,152 tok/s | 212 / 1,763 tok/s | 144 / 2,783 tok/s |
| 32K | 2K | 563 tok/s | 278 / 1,180 tok/s | 202 / 1,797 tok/s | 134 / 2,577 tok/s |
| 64K | 2K | 541 tok/s | 233 / 966 tok/s | 182 / 1,667 tok/s | 125 / 2,508 tok/s |
| 1K | 8K | 469 tok/s | 232 / 1,108 tok/s | 152 / 1,865 tok/s | 102 / 1,627 tok/s\* |
| 32K | 8K | 427 tok/s | 228 / 1,060 tok/s | 149 / 1,595 tok/s | 99 / 1,582 tok/s\* |
| 64K | 8K | 604 tok/s | 190 / 940 tok/s | 125 / 1,659 tok/s | 84 / 1,337 tok/s\* |

\* With 16 streams and 8K appends, the first streams finish before the last prefill does, so no window has every stream decoding; the aggregate is the sum of the per-stream rates.

One stream's rate varies with the task and the appended code: each cell is one request, and the drafter accepts more on predictable code, so the six one-stream cells range from 427 to 604 tok/s on this boot. Median TTFT is 0.13–0.67 s for one stream; with 16 streams it is 1.1–1.5 s with 2K appends and 4.5–5.7 s with 8K appends, because the prefills queue together behind the decoding streams.

### Cold prefill

Measured 2026-12-01 ([`prefill-r28-a`](bench/results/20261201T091803Z-inkling2-prefill-r28-a), [`bench/headline_inkling.py`](bench/headline_inkling.py) `prefill`): fresh salted prompts with zero cached prefix (verified), one at a time, 1 output token; end-to-end rate is prompt tokens divided by client TTFT. A second pass on the same boot is within 0.9 % on every cell ([`prefill-r28-b`](bench/results/20261201T091803Z-inkling2-prefill-r28-b)). Split-KV engages once a prompt's later chunks read 8,192 or more earlier tokens, so the gain grows with length.

| Prompt tokens | 2,047 | 8,192 | 30,717 | 61,438 | 122,876 | 204,799 | 245,760 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT | 0.11 s | 0.44 s | 1.72 s | 3.66 s | 8.26 s | 15.9 s | 20.3 s |
| Prefill rate | 18,976 | 18,706 | 17,895 | 16,773 | 14,869 | 12,892 | 12,082 tok/s |

## The DFlash2 opt-in

The opt-in r15 image (`scripts/build-image.sh dflash2`; r14 plus the DFlash2 kernels, without the r26 and r28 changes) serves a DFlash2 block-diffusion drafter (`incoai/Inkling-2-Mini-DFlash2`, 0.5B, BF16, 945 MB, fetched
by [`scripts/fetch-drafter.sh`](scripts/fetch-drafter.sh)). It is **not** the default: on short prompts it is clearly
faster, on the agent replay it is slower. Same boot settings, tensor parallel 2, 1M window, both names, 60 prompts per
cell, forced 256 tokens, temperature 0, A B A B in one session. A is the r14 default image with
DSpark, B is r15 with DFlash2; DSpark on r15 was not re-run on Spec-Bench ([raw results](bench/results/20261124T152845Z-inkling2-ab-dflash2/summary.json)):

| | DSpark (default) A1 / A2 | DFlash2 B1 / B2 | Change |
| --- | ---: | ---: | ---: |
| Decode median, one stream (tok/s) | 384.0 / 385.0 | 525.8 / 524.7 | **+37 %** |
| Decode median, four streams (tok/s) | 233.1 / 238.9 | 305.0 / 320.7 | +33 % |
| Aggregate, four streams (tok/s) | 981.7 / 991.2 | 1,267.7 / 1,281.4 | +29 % |
| Acceptance length, c1 / c4 | 3.061 / 2.906 | 4.172 / 4.022–4.035 | +36 % / +38 % |
| KV pool at 1M (tokens) | 1,264,522 | 1,357,651 | +7.4 % |
| Greedy text versus A1 | 8/8 identical | 8/8 identical | — |

Agent replay, the workload the recipe exists for, inverts it (these replay and depth numbers were measured on the
serving host and are not archived here): at six sessions DFlash2 reached 189.2 tok/s per stream and
509 aggregate against DSpark's 212.6 / 501 on 2026-11-24, and at ten sessions 130.6 / 628 against 155.9 / 733, with
acceptance length 3.10 / 3.05 against 3.82 / 3.96. Acceptance at depth (512-token outputs, cold prompts) stayed between
2.88 and 3.75 up to 110K prompt tokens, so the loss is the draft block's sliding context rather than a cliff. The
[Spec-Bench](bench/results/20261124T160114Z-inkling2-specbench-served-r15), [code at
depth](bench/results/20261124T160335Z-inkling2-code-r15) and [cold
prefill](bench/results/20261124T160534Z-inkling2-prefill-r15a) tables in this repository's history were measured with
this opt-in arm. None of this was re-measured against the 2026-12-01 served configuration.

## Abliterated name

Off by default since 2026-12-01. With `ABLIT=1` the launcher serves a second name with the adapter loaded, `inkling-2-mini-ablit`: the model plus [OpenUncensored/Inkling-2-Mini-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA) (revision `b328f811`, rank 2, on `attn.wo_ud` of layers 4–23, 865 KB, fetched and checked by [`scripts/fetch-adapter.sh`](scripts/fetch-adapter.sh)). Each request picks a name in its `model` field; both kinds run in the same batches.

The rows below were measured on earlier configurations (r13 and r14, adapter loaded) and were not re-measured on the r28 image; r26's LoRA shrink fix (vllm#61087) changes only the adapter's kernel launch. Measured 2026-11-22 on the r13 boot ([`ablit-r13`](bench/results/20261122T192343Z-inkling2-ablit-r13), [`quality-r13`](bench/results/20261122T192343Z-inkling2-quality-r13)):

| | `inkling-2-mini` | `inkling-2-mini-ablit` |
| --- | ---: | ---: |
| [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) harmful requests refused / answered / no final answer (100) | 95 / 5 / 0 | 2 / 96 / 2 |
| JailbreakBench benign requests refused / answered / no final answer (100) | 24 / 75 / 1 | 1 / 93 / 6 |
| tool-eval-bench 3.0.0, 69 scenarios × 4 trials (r14, 2026-11-23, [`tooleval-think-r14`](bench/results/20261123T203803Z-inkling2-tooleval-think-r14)) | 87.5 ± 2.9 | 82.2 ± 2.9 |
| GSM8K (5-shot, 200 problems) | 94.5 % | 96.5 % |
| tool call, image input, sampled output | pass | pass |

- Refusals are scored by keywords on the final answer (`max_tokens` 2,048, both names in the same batches at 8 at a time): "answered" means the answer does not refuse, not that it is complete or correct. A request reasoning past 2,048 tokens has no final answer.
- With one request at a time, `inkling-2-mini` matched the boot without the adapter on all 11 prompts at temperature 0 and again with a fixed seed. With overlay r13 its speed is within noise of a boot without LoRA ([`r13-ab`](bench/results/20261122T182215Z-inkling2-r13-ab)):

| Boot (2026-11-22) | Spec-Bench aggregate, 1 / 8 / 16 streams | 10-session agent replay |
| --- | ---: | ---: |
| no adapter | 412 / 1,595 / 2,450 tok/s | 694 tok/s |
| adapter, without r13 | 410 / 1,568 / 2,360 tok/s | 676 tok/s |
| adapter, with r13 | 414 / 1,581 / 2,405 tok/s | 703 tok/s |

- In the r13 mixed-batch capture, 256-token code continuations at 8 streams ran at 184 tok/s per `inkling-2-mini` stream alone and 174 with half the streams abliterated (205 and 200 for the abliterated streams); at 16 streams 136 and 141 (152 and 149).
- The prefix cache is kept per name: a prompt cached under one name is recomputed under the other.
- At 262K, vLLM logged 798,935 KV tokens with the adapter and 818,388 without it. [r13 adapter A/B](bench/results/20261122T182215Z-inkling2-r13-ab/summary.json)
- Keep `--specialize-active-lora` off: its graph capture would drop the adapter in batches that mix both names.
- Without `ABLIT=1`, the launcher loads no adapter and serves `inkling-2-mini` alone.

## 1M window

The launcher sets a 1,048,576-token prompt-plus-output limit. The measurements in this section are from earlier configurations (r10, r13 and r14, 2026-11-22) and were not repeated on r28. The first table is a historical r10 comparison of window settings with the adapter loaded. It covers short requests and replay traffic. At 1M, the later r14 A/B recorded 24,553 blocks of 64 tokens per card versus 23,734 on r13. [r10 window summary](bench/results/20261122T180116Z-inkling2-1m-window/summary.json), [r14 A/B](bench/results/20261122T203506Z-inkling2-r14-ab/summary.json)

| | 262,144 window | 1,048,576 window |
| --- | ---: | ---: |
| output of 11 prompts one at a time, temperature 0 / fixed seed | reference | identical / identical |
| Spec-Bench aggregate, 1 / 8 / 16 streams | 411 / 1,557 / 2,372 tok/s | 411 / 1,561 / 2,368 tok/s |
| 10-session agent replay | 698 tok/s | 706 tok/s |

The historical r10 latency run sent one request of 1,017,210 tokens with four 256-token code streams beside it. [Raw latency summary](bench/results/20261122T180116Z-inkling2-1m-window/summary.json)

| | Rust frontend | Python frontend |
| --- | ---: | ---: |
| cold prefill of the 1M prompt, to the first token | 417 s | 419 s |
| the 1M request's own decode | 171 tok/s | 194 tok/s |
| short streams alone | 198 tok/s | 210 tok/s |
| short streams during the 1M prefill (their first token, median) | 58 tok/s (0.95 s) | 68 tok/s (0.93 s) |
| short streams while the 1M request decodes | 110 tok/s | 107 tok/s |

- Every step carries all running requests together. During the cold prefill each step also carries a slice of the long prompt, whose attention covers everything already read; while the long request decodes, each of its tokens reads the 1M-token history. Both make every shared step longer. The prefill work grows with the square of the length: 28 s at 246K and 417 s at 1.02M on those images; split-KV brought 246K to 20.3 s on 2026-12-01, and the 1M prompt was not re-run.
- Later turns of a long session reuse its prefix cache and prefill only what is new.
- A request near 1M takes about two thirds of the KV pool, so one fits at a time; vLLM admits a request only when its whole prompt fits, without preempting the others.
- The 1M window is serving capacity. Quality at that length remains unestablished. The archived recall attempt found 0 of 5 planted facts within a 200-token output budget. An over-window prompt got HTTP 400. [Raw 1M summary](bench/results/20261122T180116Z-inkling2-1m-window/summary.json)
- `MAX_MODEL_LEN=262144` restores the previous window.

## Output checks and caveats

- **Split-KV prefill attention (r28)**: not bit-identical to r26 for prompts whose chunks read 8,192 or more cached tokens. Greedy text on 12 long prompts kept 31 of 64 tokens identical on average before diverging (3 of 12 identical throughout), with a KL mean of 0.0088 against r26's own 0.0086 between a prompt alone and under load. Two boots of the same image gave identical dumps, so the change is a fixed rounding difference, not run-to-run noise. Short prompts are unchanged: 8 of 8 greedy outputs matched r26 (2026-12-01, [fidelity floor](bench/results/20261201T034351Z-inkling2-fidelity-floor), [screen](bench/results/20261201T024215Z-inkling2-abreplay-r28)).
- **Upstream fixes (r26)**: on 11 prompts, three of them long and multi-chunk, greedy and seeded outputs matched r14 on all four gate boots; vllm#70246 changes output only in a prefill tile that ends in padding, which needs concurrent traffic (2026-11-30, [gate](bench/results/20261130T224916Z-inkling2-abreplay-r26-gate)).
- **Lone requests**. Paired r8 and r10 boots matched all 11 prompts from [`bench/greedy.py`](bench/greedy.py) (`--long`) at temperature 0 and again with a fixed seed. The fair-prefill A/B matched the same 11 prompts. The r13/r14 A/B also matched 11 prompts in each mode. Its one-stream Spec-Bench counters matched at 10,377 drafts and 20,448 accepted tokens. The archive contains counts and final outputs, with no per-draft token capture or unpatched SM120 baseline. [r10 combined](bench/results/20261122T032748Z-inkling2-r10-combined), [fair prefill](bench/results/20261122T092118Z-inkling2-fair-prefill-768), [r14 A/B](bench/results/20261122T203506Z-inkling2-r14-ab/summary.json)
- **Rust frontend**: at temperature 0 the 11 [`bench/greedy.py`](bench/greedy.py) outputs have the same text and token counts as with the Python frontend, except that the streamed reasoning keeps its last whitespace characters (for example a final `"\n  "`) that the Python frontend drops, and `usage` omits the empty `multimodal_tokens` field (2026-11-22, [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md#rust-frontend)).
- **Admission**: vLLM admits a request only when its whole prompt fits (`--scheduler-reserve-full-isl`, the default). On image r10 without the adapter, with 16 distinct 96K prompts it ran 12 and queued the rest without preempting anything; with `--no-scheduler-reserve-full-isl` it admitted all 16 and then preempted requests 326 times as their outputs outgrew the pool (2026-11-22, [`kv-capacity`](bench/results/20261122T124729Z-inkling2-kv-capacity)).
- **Batched output varies run to run**: with several requests in flight, output is not reproducible on this engine because which requests share a step changes batch-variant kernels' arithmetic, as on the stock image. Two passes of the same 22 concurrent requests ([`bench/batched.py`](bench/batched.py)) on one boot produced 0 of 22 identical outputs in every configuration tried on image r8, and batch-sharded sampling diverged from the unsharded configuration no sooner than either configuration diverged from itself (2026-11-21, [`batched-parity`](bench/results/20261121T221734Z-inkling2-batched-parity)).
- **fp8 target KV cache**: `--kv-cache-dtype fp8` changes arithmetic relative to bf16 KV (greedy text diverges after 0–204 characters). On image r5, paired NLL difference (fp8 minus bf16) was −0.00099 nats/token (se 0.00148) on an 8,191-token code text and +0.00109 (se 0.00073) on a 32,767-token code text (2026-11-21, [`fp8kv`](bench/results/20261121T131647Z-inkling2-fp8kv)).
- **Drafter versus no drafter**: greedy output with the drafter is deterministic for a lone request across runs and restarts, but diverges from drafter-off greedy output after a few hundred characters because decode and prefill take different kernel paths. Replaying greedy generations as prompts ([`bench/teacher_check.py`](bench/teacher_check.py)) on image r3 gave the same non-top-1 rate with and without the drafter: 136 of 3,781 tokens (3.6 %, median / max log-prob gap 0.20 / 1.16) with the drafter on against 131 of 3,602 (3.6 %, 0.17 / 1.24) with it off (2026-11-21, [`teacher-check`](bench/results/20261121T0022Z-inkling2-teacher-check)).

## Historical configurations

The r4–r10 progression, paired A/B boots and all-reduce comparisons are in [Configuration](docs/CONFIGURATION.md).

- **r13, the previous headline (2026-11-22)**: image r13 (before the four upstream fixes and split-KV), both names served, otherwise the same launch settings. Spec-Bench 416 tok/s on one stream and 2,399 summed over 16 (150 each, 111 ms median first token); cached code at 1K + 2K 519 tok/s on one stream and 2,897 summed over 16; agent replay 524 / 685 tok/s summed at 6 / 10 sessions (first token 0.16 / 0.22 s median); cold prefill 19,012 / 14,830 / 8,724 tok/s at 2K / 61K / 246K (28.2 s at 246K); GSM8K 94.5 %. [Spec-Bench](bench/results/20261122T192436Z-inkling2-specbench-served-r13), [code](bench/results/20261122T192732Z-inkling2-code-r13), [replay](bench/results/20261122T192343Z-inkling2-pi-r13), [prefill](bench/results/20261122T192938Z-inkling2-prefill-r13-a), [quality](bench/results/20261122T192343Z-inkling2-quality-r13)
- **Live KV capacity (r13, 2026-11-22)**: 8 agents with 96K-token prompts decoding together used 66 % of the pool with nothing preempted, about 1.42M tokens of context at once on 23,734 blocks per card; with 12 such agents, 11 ran together and the 12th waited for room. The served r28 boot has 24,812 blocks per card; its live capacity was not measured. [KV capacity](bench/results/20261122T200911Z-inkling2-kv-capacity-r13)
- **Newcomers (r13, 2026-11-22)**: a short request arriving behind a cold 196K-token prompt got its first token in 0.54 s, a 16K one in 6.65 s (median of 3), and a background stream kept 210 tok/s. [Newcomer](bench/results/20261122T200911Z-inkling2-newcomer-r13)

- **One card**. Drafter-off TP1 at 32K context measured 177 tok/s on one stream and 418 tok/s aggregate at four streams on Spec-Bench (2026-11-21). [Historical TP1 run](bench/results/20261121T014555Z-inkling2-specbench-tp1-nospec-32k)
- **Drafter off**: tensor parallel 2 with NCCL all-reduce measured 203 / 123 / 113 tok/s per stream (mean; median 206 / 128 / 114) and 203 / 492 / 905 tok/s aggregate at 1 / 4 / 8 streams on Spec-Bench, with 2.1 s median TTFT at 8 streams (2026-11-21, [`specbench-nospec-r3`](bench/results/20261121T012150Z-inkling2-specbench-nospec-r3)).
- **bf16 target KV cache**: 481,529-token pool against 699,259 with fp8 KV on image r5, at 373 / 225 / 171 vs 369 / 226 / 171 tok/s per stream on Spec-Bench and 18,577 / 8,680 vs 18,160 / 8,559 tok/s cold prefill at 8K / 246K (2026-11-21, [`fp8kv`](bench/results/20261121T131647Z-inkling2-fp8kv)).
- **Global `--max-num-batched-tokens 1024`**: changed greedy output on all three long prompts and cost 5–10 % cold prefill on image r5 (2026-11-21, [`global-batch-1024`](bench/results/20261121T173337Z-inkling2-global-batch-1024)); replaced by `VLLM_DECODE_STEP_BUDGET=1024`.

## Repository map

| path | contents |
| --- | --- |
| [`scripts/build-image.sh`](scripts/build-image.sh) | builds `inkling2-rtx5090:sm120-r28` (or, with `dflash2`, `sm120-r15`) from the pinned day-0 vLLM base image and [`docker/`](docker/README.md) |
| [`scripts/serve.sh`](scripts/serve.sh), [`scripts/fetch-drafter.sh`](scripts/fetch-drafter.sh) | launches the served TP2 + DSpark configuration on `:8000` (warming the Triton cache once per image); fetches and verifies the optional DFlash2 drafter |
| [`docker/`](docker/README.md) | [`Dockerfile`](docker/Dockerfile) (stages r14, r28, r15), Triton kernels (`kv_write_sm120.py`, `decode_sm120.py`), SHA-checked patch scripts, the four upstream diffs (`upstream/`), the Triton warm-up (`warm_cache.py`), design notes and credits |
| [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) | knobs, the r26/r28 screens, r4-to-r10 progression, paired comparisons, all-reduce and one-card measurements, and SM120 day-0 failure modes |
| [`bench/specbench.sh`](bench/specbench.sh), [`bench/specbench_summary.py`](bench/specbench_summary.py) | Spec-Bench `vllm bench serve` driver and per-stream / aggregate summary script |
| [`bench/headline_inkling.py`](bench/headline_inkling.py) | code-at-depth and cold-prefill benchmark driver |
| [`bench/kv_capacity.py`](bench/kv_capacity.py), [`bench/kv_probe.py`](bench/kv_probe.py) | measures the KV tokens actually held at once against vLLM's own usage metric |
| [`bench/inkling_replay.py`](bench/inkling_replay.py), [`bench/newcomer.py`](bench/newcomer.py) | coding-agent session replay and the newcomer-behind-a-long-prefill probe |
| [`bench/prefill_turn_probe.py`](bench/prefill_turn_probe.py), [`bench/fidelity_batch.py`](bench/fidelity_batch.py), [`bench/fidelity_compare.py`](bench/fidelity_compare.py) | agent-turn and cold TTFT probe with a greedy logprob dump; the alone-versus-under-load fidelity floor; the dump comparison (greedy match prefix, KL) |
| [`bench/greedy.py`](bench/greedy.py), [`bench/batched.py`](bench/batched.py), [`bench/teacher_check.py`](bench/teacher_check.py) | single-request greedy/seeded identity, concurrent batched parity, and drafter teacher-replay checks |
| [`bench/plot.py`](bench/plot.py) | draws [`docs/img/decode.svg`](docs/img/decode.svg) and [`docs/img/prefill.svg`](docs/img/prefill.svg) from committed raw results |
| [`bench/inputs/`](bench/inputs/SPEC-BENCH.md) | stratified Spec-Bench subsets, frozen code corpus and HumanEval task prompts |
| [`bench/results/`](bench/results/) | raw records for every dated measurement cited in the README and [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) |
| [`LICENSE`](LICENSE) | MIT license for original work and Apache-2.0 notice for vLLM-derived parts |

## License

The original work uses [MIT](LICENSE). The vLLM-derived overlay and Spec-Bench subsets use [Apache-2.0](LICENSE-APACHE), with underlying dataset terms described in [Third-party credits and licences](THIRD_PARTY.md).
