# Inkling-2-Mini on two RTX 5090s

![Recipe card: decode at 1 to 16 agents, cold prefill, 1M window, KV pool and memory on two RTX 5090s, 2026-12-01](docs/img/recipe-card-68715de0.png)

Serving configuration, vLLM overlay and launch scripts for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on x86-64 Linux with two RTX 5090s (32 GB each), Docker and the NVIDIA Container Toolkit.

**Goal**: run many coding agents at once from one desktop box. Agent traffic is long conversations that grow with every tool call: each turn appends a few thousand new tokens to a prompt of 40K to 200K tokens that is mostly in the prefix cache. The configuration follows from that: both cards serve one model copy with tensor parallelism so the KV pool is as large as possible (a 1M-token window, up to 16 sequences), the checkpoint's own drafter speeds up decode, the scheduler keeps decoding streams moving while a newcomer's prompt is read, the prefill attention is split across the GPU so that a turn over a long cached context reaches its first token sooner, each long prefill step runs as two halves whose all-reduces between the cards overlap the other half's compute, the small projections of a verify step run on a faster tile that gives the same bits as cuBLAS, and each card checks the drafter's tokens against its own half of the vocabulary, so the cards exchange small packets instead of full rows of logits.

- **Model**: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines; 26B total, 3.4B active; text and images in), the official checkpoint and its own DSpark drafter (7 draft tokens), served as `inkling-2-mini`.
- **Engine**: vLLM's Inkling day-0 image plus an overlay ([`docker/`](docker/README.md), image `sm120-r31`) that makes it run on the RTX 5090, applies four upstream vLLM fixes, adds split-KV prefill attention, keeps the fast PCIe all-reduce on under vLLM's dual-batch overlap, adds a bit-identical GEMM tile for small projections and verifies the drafts on each card's vocabulary shard.
- **Window and KV pool**: up to 1,048,576 tokens per request; fp8 KV cache of 24,934 blocks of 64 tokens per card (15.22 GiB), shared by 16 sequences, tensor parallel over both cards (2026-12-01 boot).
- **Enabled**: images, reasoning, tool calls. The abliterated name `inkling-2-mini-ablit` and the DFlash2 drafter are opt-in and off by default.

[Quick start](#quick-start)

## Numbers

Served configuration, one boot on 2026-12-01 at stock power limits ([how the numbers are measured](#how-the-numbers-are-measured)). Decode rate is one stream's output tokens per second from its first to its last token, averaged over the requests; the aggregate is the sum over the streams running together; time to the first token (TTFT) is separate.

![Decode: aggregate and per-stream rate at 1, 4, 8 and 16 streams for code at depth, Spec-Bench, and Spec-Bench without the drafter](docs/img/decode.svg)

Blue: code with a 2K append, averaged over the 1K / 32K / 64K cached depths. Brown: Spec-Bench. Grey dashed: Spec-Bench without the drafter, on an earlier image ([`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)).

- **Agent sessions**: 868 tok/s summed with 10 coding-agent sessions replayed at once (prompts of about 39K to 202K tokens, mostly cached), 174 per stream, first token 0.17 s median and 0.87 s p90; 524 tok/s with 6 sessions (247 per stream), first token 0.11 s median. These time-window replays move by several percent from boot to boot (861 and 514 on the r30 boot earlier the same day), so changes are measured in same-session fixed-work screens instead: there the ordered GEMM raised the decode rate at 10 sessions by 3.3 % and the shard-local verification by 9.2 % (three boots per arm each, [what changed](#what-changed-on-2026-12-01)).
- **1 agent**: 418 tok/s on Spec-Bench with a median first token of 33 ms. Cached code with a 2K append: 736 / 556 / 520 tok/s at 1K / 32K / 64K depth (one request per cell, so the rate follows how predictable the task is: the 1K cell measured 507 on the r30 boot).
- **8 agents**: 1,675 tok/s summed on Spec-Bench (209 each, first token 66 ms); 1,945 on cached code at 1K (217 each). The ordered GEMM (+3.3 % on Spec-Bench) and the shard-local verification (+3.5 %) were each screened at this load and at 10 agent sessions, same session against the previous image (below).
- **16 agents**: 2,525 tok/s summed on Spec-Bench (158 each, first token 98 ms); 3,085 on cached code at 1K (159 each); 2,436 at 64K cached context (125 each).

![Cold prefill rate and time to first token versus prompt length](docs/img/prefill.svg)

- **Cold prefill** (mean of two passes): about 18,200 tok/s at 8K prompt tokens, 18,500 at 61K, 17,000 at 123K and 13,700 at 246K (18.0 s to the first token). At 2K the two passes measured 18,238 and 16,391 tok/s; one pass of the two has been slower at 2K on each recent boot, for a reason not identified. A lone fresh prompt of 1.5K to 2K tokens reaches its first token 3 to 7 ms later than before the dual-batch overlap (comparing different boots), because its one step is now split in two ([dual-batch overlap](#dual-batch-overlap)); turns over a cached context gain.
- **Quality**: tool-eval 86 ± 2.2 over 4 trials of 69 scenarios (tool-eval-bench 3.0.0, which sends tool-calling turns' reasoning back; temperature 1.0); the r30 boot scored 87.8 ± 2.5, and r31's greedy and seeded outputs matched r30's on every prompt compared. GSM8K 94.5 % (5-shot, 200 problems).

Sources: Spec-Bench [`specbench-served-r31`](bench/results/20261201T212309Z-inkling2-specbench-served-r31), code [`code-r31`](bench/results/20261201T212222Z-inkling2-code-r31), prefill [`prefill-r31-a`](bench/results/20261201T212222Z-inkling2-prefill-r31-a) and [`-b`](bench/results/20261201T212222Z-inkling2-prefill-r31-b), agent sessions [`pi-r31`](bench/results/20261201T212222Z-inkling2-pi-r31), tool-eval [`tooleval30-r31`](bench/results/20261201T214450Z-inkling2-tooleval30-r31), GSM8K [`quality-r31`](bench/results/20261201T212222Z-inkling2-quality-r31), memory [`boot-r31`](bench/results/20261201T212222Z-inkling2-boot-r31). Full tables: [details](#all-numbers).

### What changed on 2026-12-01

Four changes, served one after the other the same day:

1. **Split-KV prefill attention** (morning, image r28): the overlay splits the prefill attention of the full-attention layers across the GPU when a chunk reads at least 8,192 cached tokens ([split-KV prefill attention](#split-kv-prefill-attention)). That is the shape of every agent turn over a long conversation, and of the later chunks of a long cold prompt.
2. **Dual-batch overlap** (afternoon, image r29): every prefill step of at least 1,536 tokens runs as two halves, and each half's all-reduce between the cards overlaps the other half's compute; decode steps are never split ([dual-batch overlap](#dual-batch-overlap)).
3. **Ordered BF16 GEMM** (late afternoon, image r30): the bf16 projections of verify steps with 17 to 64 token rows (3 to 8 requests decoding together) run on a Triton tile whose output is bit-identical to cuBLAS ([ordered GEMM](#ordered-bf16-gemm)).
4. **Shard-local draft verification** (evening, image r31): each card checks the drafted tokens against its own half of the vocabulary and the cards exchange small packets, instead of exchanging every verify row's FP32 logits over the full vocabulary; greedy and seeded output unchanged ([shard-local verification](#shard-local-draft-verification)).

| | before | now | measured |
| --- | ---: | ---: | --- |
| split-KV: first token of a 2.2K-token turn over 100K cached tokens | 0.306 s | 0.200 s | r26 against r28, same session, two boots each ([screen](bench/results/20261201T024215Z-inkling2-abreplay-r28)) |
| split-KV: same over 200K cached tokens | 0.474 s | 0.257 s | same screen |
| overlap: cold 128K-token prompt, first token | 8.91 s | 7.72 s | r28 against r29, same session, two boots each, means ([screen](bench/results/20261201T105924Z-inkling2-abreplay-r29)) |
| overlap: cold 32K-token prompt, first token | 1.87 s | 1.73 s | same screen |
| overlap: first token of a 2.2K-token turn over 100K cached tokens | 0.203 s | 0.184 s | same screen |
| overlap: decode at 10 agent sessions, fixed work (tok/s of service) | 167.5 | 166.0 | same screen; −0.9 %, inside the spread between two boots of one configuration |
| ordered GEMM: Spec-Bench aggregate at 8 streams | 1,584 tok/s | 1,636 tok/s | r29 against r30, same session, two boots each, means; +3.3 %, the boots do not overlap (1,592 / 1,576 against 1,626 / 1,645) ([screen](bench/results/20261201T150040Z-inkling2-abreplay-r30)) |
| ordered GEMM: decode at 10 agent sessions, fixed work (tok/s of service) | 165.0 / 141.4 / 164.6 | 167.9 / 168.5 / 174.6 | r30 image with the tile off against on, a second same-day session, three boots each (order off on on off off on); every on boot is above every off boot, +3.3 % on the means without the slow off boot at 141.4 ([decode check](bench/results/20261201T163048Z-inkling2-abreplay-r30-decode)). It supersedes the first screen's −4.0 % with two boots per arm (168.4 against 161.6), which was within the spread between boots. The tile is engaged at this load (about 4 requests decode per step, about 30 rows) |
| ordered GEMM: greedy output and logprobs | | identical | same screen: 8 of 8 greedy outputs and 12 of 12 logprob dumps bit for bit on every boot |
| verify-shard: decode at 10 agent sessions, fixed work (tok/s of service) | 166.4 | 181.8 | r30 against r31, same session, three boots each (order r30 r31 r31 r30 r30 r31), means; +9.2 %, every r31 boot above every r30 boot (167.9 / 159.8 / 171.6 against 180.3 / 184.7 / 180.4) ([screen](bench/results/20261201T200903Z-inkling2-abreplay-r31fix2)) |
| verify-shard: Spec-Bench aggregate at 8 streams | 1,610 tok/s | 1,666 tok/s | same screen; +3.5 %, every r31 boot above every r30 boot (1,612 / 1,616 / 1,602 against 1,647 / 1,674 / 1,677) |
| verify-shard: greedy and seeded output | | identical | 11 greedy and 11 seeded prompts, each sent alone, identical to r30; a two-rank gate (22 cases × 20 trials and three served-tail cases) matched the dense sampler's tokens, accept counts and FP32 tiles bit for bit ([gate](bench/results/20261201T200525Z-inkling2-abreplay-r31fix2-gate)); the screen's 8 greedy outputs identical on all six boots |
| all four: cold 246K-token prompt, first token | 28.2 s | 18.0 s | the 2026-11-22 r13 boot against the 2026-12-01 served r31 boot |

The rows of each change come from one session that alternated two images, two boots each, except the ordered-GEMM decode row, which alternated the flag on the r30 image, three boots each, and the verify-shard rows, three boots of each image. The split-KV screen ran with the abliteration adapter loaded on all four boots, as served then, with every request on `inkling-2-mini`; its "before" image r26 is the previous overlay plus the four upstream fixes, which measured speed-neutral and output-identical on their own. The overlap, ordered-GEMM and verify-shard screens ran without the adapter. In the split-KV screen, 10 agent sessions summed 697 → 830 tok/s (means of two boots); the overlap left the fixed-work decode rate at 10 sessions within the spread between boots, the ordered GEMM raised it by 3.3 % and verify-shard by 9.2 %, while the served boots' time-window figures (833, 892, 861 and 868 tok/s for r28, r29, r30 and r31, single boots) move by several percent from boot to boot. Split-KV and the overlap are not bit-identical (split-KV changes greedy output and logprobs by as much as running beside other requests already does, the overlap slightly more; [numerics](#dual-batch-overlap)); the ordered GEMM is, and verify-shard kept greedy and seeded output identical in every check above. The abliterated name is no longer loaded by default, and loading it turns the overlap off.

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
   docker run --rm --gpus "\"device=${GPUS:-0,1}\"" --entrypoint nvidia-smi "${IMAGE:-inkling2-rtx5090:sm120-r31}" -L
   scripts/serve.sh
   ```

   The build and launch share the default tag `inkling2-rtx5090:sm120-r31`. Set the same `IMAGE` in both commands to use another tag. Before the first boot of an image, `scripts/serve.sh` runs [`docker/warm_cache.py`](docker/warm_cache.py) on one GPU: it compiles the 129 Triton variants of the split-KV prefill kernels into `CACHE_DIR` (`$HOME/.cache/inkling2-vllm` by default), so their first use does not compile on the request path, and records a marker so later launches skip it. Allow a few minutes more on a cold Triton cache for the rest of the engine. The engine prints warmup and KV cache information in the launch terminal. The API binds to loopback with no API key.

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

   The check accepts a comma-separated list of required IDs and tests every returned name. It waits up to `READY_TIMEOUT` seconds (default 300), then checks chat, tools, images, sampled output and structured output. It keeps reports in the given directory. If it fails without a directory argument, it prints the temporary report directory. Structured cases use a 4,096-token output budget and `reasoning_effort: none`. The 2026-12-01 served boot passed the feature smoke (tool call, image input, four sampled outputs; [`quality-r31`](bench/results/20261201T212222Z-inkling2-quality-r31)); the structured-output pass was not re-run on it.

   **Agent clients**: send each assistant message's reasoning back in the conversation history, as `reasoning_content` (the served frontend also accepts `reasoning`). The chat template renders it on every earlier assistant turn; a client that drops it runs the model without its earlier reasoning. [`bench/think_echo_probe.py`](bench/think_echo_probe.py) checks that the server renders it: on r14 both field names added the reasoning to the prompt, on plain and tool-calling turns ([`tooleval-think-r14`](bench/results/20261123T203803Z-inkling2-tooleval-think-r14)/echo-probe.json). On tool-eval's short tool loops (at most 8 turns) the echo made no measurable difference ([tool calling](#how-the-numbers-are-measured)); longer agent sessions were not compared.

5. Optional: the abliterated name `inkling-2-mini-ablit` beside `inkling-2-mini` ([abliterated name](#abliterated-name), measured on earlier configurations). vLLM refuses dual-batch overlap with an adapter, so this launch runs without it. Fetch the adapter, then launch with `ABLIT=1` and expect both names in the check:

   ```bash
   scripts/fetch-adapter.sh "${MODEL_DIR%/}-ablit"
   ABLIT=1 scripts/serve.sh
   EXPECT_MODELS=inkling-2-mini,inkling-2-mini-ablit scripts/check.sh reports/smoke-ablit
   ```

   Check the [adapter](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA) page for access. `ABLIT_DIR=/path` selects another adapter directory.

6. Optional: the DFlash2 drafter ([opt-in](#the-dflash2-opt-in), measured 2026-11-24). It has its own image, overlay r15, without the r26, r28, r29, r30 and r31 changes:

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
| `ABLIT=1` | Also serve `inkling-2-mini-ablit` from `ABLIT_DIR` (default: the sibling `-ablit` directory). | [r13 adapter A/B](bench/results/20261122T182215Z-inkling2-r13-ab); the 2026-12-01 split-KV screen ran with the adapter loaded. The launcher then leaves dual-batch overlap off (vLLM refuses it with LoRA) and keeps the shard-local verification on, as on the measurement host; that profile on the r29, r30 and r31 images was checked with local stubs only and not measured. |
| `VLLM_INKLING_PREFILL_SPLIT=0` | Turn off split-KV prefill attention: bitwise the r26 prefill, slower turns over long cached contexts. | The r26 arm of the [screen](bench/results/20261201T024215Z-inkling2-abreplay-r28). |
| `VLLM_INKLING_PREFILL_SHORT=0` | Turn off the bitwise 64-row tiles for short chunks. | [GPU test](bench/results/20261201T034300Z-inkling2-r28-gpu-test): bitwise either way. |
| `DBO=0` | Turn off dual-batch overlap (and with it `VLLM_INKLING_DBO_KEEP_PCIE`): slower long prefill, output as on r28. | The r28 arm of the [r29 screen](bench/results/20261201T105924Z-inkling2-abreplay-r29) ran the r28 image; `DBO=0` on the r31 image was checked with local stubs only. |
| `VLLM_INKLING_DBO_KEEP_PCIE=0` | Keep dual-batch overlap but let vLLM switch the FlashInfer PCIe all-reduce off, as stock vLLM does: about 10 % slower decode. | The D arm of the [overlap screen](bench/results/20261201T095630Z-inkling2-abreplay-overlap) (r28 image with the overlap flags). |
| `VLLM_INKLING_ORDERED_GEMM=0` | Keep every projection on cuBLAS (the r29 configuration). `shadow` serves cuBLAS, also runs the ordered tile, and logs `INKLING_ORDERED_GEMM_SHADOW` lines counting differing bits per site; its speed is not representative. | The r29 arm of the [r30 screen](bench/results/20261201T150040Z-inkling2-abreplay-r30), the off boots of the [decode check](bench/results/20261201T163048Z-inkling2-abreplay-r30-decode) and the [shadow boot](bench/results/20261201T144620Z-inkling2-abreplay-r30-shadow). |
| `VLLM_INKLING_VERIFY_SHARD=0` | Exchange the full FP32 logits again (the r30 sampling path). | Not measured on the r31 image: to go back to r30, build it with `scripts/build-image.sh r30` and launch `IMAGE=inkling2-rtx5090:sm120-r30 VLLM_INKLING_VERIFY_SHARD=0` (the r30 arm of the [r31 screen](bench/results/20261201T200903Z-inkling2-abreplay-r31fix2)). |
| `WARM_CACHE=0` | Skip the one-time Triton warm-up; the variants then compile on first use, as stalls of seconds on the request path. | The split-KV screen's r28 boots ran without it: 3 and 5 replay stalls of at least 0.25 s at 10 sessions against none on r26. Warmed served boots still logged some: r28 2 at 10 sessions (3.9 s in total) and none at 6; r29 3 at 10 sessions (15.2 s in total) and 1 at 6 (1.5 s); r30 2 at 10 sessions (2.7 s) and none at 6; r31 none at either. Which requests stalled, and why, was not recorded. |
| `MAX_NUM_SEQS=8` | Lower the concurrent sequence limit from 16. | 16 on every archived DSpark boot. Eight is an unmeasured fallback. |
| `GPU_MEMORY_UTILIZATION=0.92` | Set vLLM's per-device memory fraction; 0.92 is the default. | [2026-12-01 boot memory](bench/results/20261201T212222Z-inkling2-boot-r31/boot-memory.txt). |
| `DRAFTER=none` | Skip speculative decoding. The launcher then drops compact conv pages, draft sharding, in-kernel drafter RoPE, the prefill attention flags, dual-batch overlap, the ordered GEMM and the shard-local verification. | [Historical drafter-off TP2](bench/results/20261121T012150Z-inkling2-specbench-nospec-r3) and TP1. The r31 drafter-off profile was checked with local stubs. |
| `DRAFTER=dflash2` | Serve the DFlash2 block-diffusion drafter (`incoai/Inkling-2-Mini-DFlash2`) instead of the checkpoint's own DSpark head, on the r15 image (`scripts/build-image.sh dflash2`). It needs `DRAFT_DIR` and `VLLM_INKLING_DFLASH2_SM120=1`, which the launcher sets for it. | [DFlash2 A/B](bench/results/20261124T152845Z-inkling2-ab-dflash2/summary.json): +37 % decode at one stream on Spec-Bench, identical greedy text 8/8, but 189 vs 213 tok/s per stream at six agent sessions and 131 vs 156 at ten in the paired 2026-11-24 replay, so it stays opt-in. |
| `DRAFT_DIR=/path/to/Inkling-2-Mini-DFlash2` | Select the DFlash2 drafter directory when `DRAFTER=dflash2`. Empty with `DRAFTER=dflash2` is refused at launch. | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) via [`scripts/fetch-drafter.sh`](scripts/fetch-drafter.sh). |

For a port override, run `PORT=8022 scripts/serve.sh` in the launch terminal and `URL=http://127.0.0.1:8022 scripts/check.sh reports/smoke` in the client terminal. Pass the host-root URL, before `/v1`.

### Troubleshooting

- **Port busy**. Choose another `PORT` and point `URL` at it.
- **Container already exists**. Stop a running container with `docker stop inkling`. If a stopped container remains, remove it with `docker rm inkling`. Save logs first if needed with `docker logs inkling > inkling.log 2>&1`.
- **Cache errors**. Point `CACHE_DIR` at a directory writable by the Docker container and accessible on the daemon host.
- **Warm-up failed**. `scripts/serve.sh` stops and prints the warm-up's output; it needs one free SM120 GPU and the served image. Delete `CACHE_DIR/warm-cache/` to force it to run again.
- **Missing GPU kernel**. Check the selected devices, rebuild the overlay with the pinned base, and confirm the launcher uses the rebuilt tag. See the [SM120 compatibility notes](docs/CONFIGURATION.md#unsupported-on-sm_120-in-the-day-0-image).
- **Out of memory**. Free VRAM on both cards, then try a shorter window such as `MAX_MODEL_LEN=262144` and fewer sequences such as `MAX_NUM_SEQS=8`.

Use Ctrl-C in the launch terminal or `docker stop inkling` to stop. The container has a 30-second stop timeout and is removed when it exits. See [Configuration](docs/CONFIGURATION.md) for profiles and comparisons and [Reproduce](docs/REPRODUCE.md) for the measured settings and benchmark commands.

## All numbers

Served configuration (image `sm120-r31`, both prefill flags, dual-batch overlap, ordered GEMM, shard-local verification, `inkling-2-mini` only), 2026-12-01.

| | value | source |
| --- | --- | --- |
| context window | 1,048,576 tokens | [`scripts/serve.sh`](scripts/serve.sh) |
| KV cache | fp8 target KV (unit-scale E4M3), bf16 drafter KV, 16 sequences; 24,934 blocks of 64 tokens per card (15.22 GiB). vLLM logs 1,284,145 tokens, its admission estimate for a full-window request | 2026-12-01, [`boot-r31`](bench/results/20261201T212222Z-inkling2-boot-r31) |
| Spec-Bench decode, 1 / 4 / 8 / 16 streams (mean per stream; median) | 418 / 266 / 209 / 158 tok/s; 380 / 252 / 190 / 147 tok/s | 2026-12-01, [`specbench-served-r31`](bench/results/20261201T212309Z-inkling2-specbench-served-r31) |
| Spec-Bench decode aggregate, 1 / 4 / 8 / 16 streams | 418 / 1,063 / 1,675 / 2,525 tok/s | 2026-12-01, [`specbench-served-r31`](bench/results/20261201T212309Z-inkling2-specbench-served-r31) |
| Spec-Bench wall-clock output, 1 / 4 / 8 / 16 streams | 367.90 / 925.12 / 1,428.41 / 2,076.53 tok/s | 2026-12-01, [`specbench-served-r31`](bench/results/20261201T212309Z-inkling2-specbench-served-r31) |
| Spec-Bench TTFT (median), 1 / 4 / 8 / 16 streams | 33 / 56 / 66 / 98 ms | 2026-12-01, [`specbench-served-r31`](bench/results/20261201T212309Z-inkling2-specbench-served-r31) |
| DSpark acceptance length, Spec-Bench, 1 / 4 / 8 / 16 streams | 2.97 / 3.02 / 3.00 / 2.94 | 2026-12-01, [`specbench-served-r31`](bench/results/20261201T212309Z-inkling2-specbench-served-r31) |
| code at depth, 2K append, 1 stream (1K / 32K / 64K cached) | 736 / 556 / 520 tok/s | 2026-12-01, [`code-r31`](bench/results/20261201T212222Z-inkling2-code-r31) |
| code at depth, 2K append, 8 streams aggregate (1K / 32K / 64K cached) | 1,945 / 1,694 / 1,711 tok/s (217 / 202 / 194 per stream) | 2026-12-01, [`code-r31`](bench/results/20261201T212222Z-inkling2-code-r31) |
| code at depth, 2K append, 16 streams aggregate (1K / 32K / 64K cached) | 3,085 / 2,742 / 2,436 tok/s (159 / 140 / 125 per stream) | 2026-12-01, [`code-r31`](bench/results/20261201T212222Z-inkling2-code-r31) |
| agent replay, 6 / 10 sessions: aggregate decode | 524 / 868 tok/s (247 / 174 per stream) | 2026-12-01, [`pi-r31`](bench/results/20261201T212222Z-inkling2-pi-r31) |
| agent replay, 6 / 10 sessions: first token p50 / p90 | 0.11 / 0.46 s ; 0.17 / 0.87 s | 2026-12-01, [`pi-r31`](bench/results/20261201T212222Z-inkling2-pi-r31) |
| cold prefill TTFT, end to end (passes a, b) | 0.112, 0.125 / 0.463, 0.436 / 3.30, 3.33 / 18.0, 17.9 s at 2K / 8K / 61K / 246K tokens | 2026-12-01, [`prefill-r31-a`](bench/results/20261201T212222Z-inkling2-prefill-r31-a), [`-b`](bench/results/20261201T212222Z-inkling2-prefill-r31-b) |
| tool-eval-bench 3.0.0, 69 scenarios, 4 trials, T=1.0, 8 in parallel | trial mean 86 (sd 2.2), median 86.5 | 2026-12-01, [`tooleval30-r31`](bench/results/20261201T214450Z-inkling2-tooleval30-r31) |
| GSM8K, lm-eval 0.4.12, 5-shot, n=200, T=0, `reasoning_effort` none | 94.5 % flexible extract (se 1.6); 68.0 % strict match | 2026-12-01, [`quality-r31`](bench/results/20261201T212222Z-inkling2-quality-r31) |

Served-path smoke checks on the same boot passed a tool call, an image input and four sampled generations at temperature 0.8 with the drafter (2026-12-01, [`quality-r31`](bench/results/20261201T212222Z-inkling2-quality-r31)). GSM8K's strict-match score was 66.0, 69.0, 67.0 and 68.0 % on the r28, r29, r30 and r31 boots with flexible extraction at 94.5 % on all four; the harness sends 4 requests at a time ([`bench/gsm8k.sh`](bench/gsm8k.sh)), and batched output varies run to run on this engine ([caveats](#output-checks-and-caveats)).

Memory per card on 2026-12-01: 10.14 GiB for weights and non-torch memory, 15.22 GiB for the KV cache (24,934 blocks, 16 fewer than on the r30 boot), 2.5 GiB kept for transient activations, and 0.60 GiB for CUDA graphs, inside a 28.88 GiB budget at 0.92 utilization ([boot memory](bench/results/20261201T212222Z-inkling2-boot-r31/boot-memory.txt)). How many tokens of context the pool holds at once was measured on an earlier configuration with 23,734 blocks per card: about 1.42M ([history](#historical-configurations)); it was not re-measured on this boot.

## Served configuration

- Weights: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), official NVFP4/MXFP8 checkpoint (19.5 GB) plus the bundled DSpark drafter `mtp.safetensors` (636 MB).
- Engine and image: `vllm/vllm-openai:inkling-2-mini` (vLLM `0.1.dev25855+g7cb5dae22`, pinned by digest in [`docker/Dockerfile`](docker/Dockerfile)) plus the [`docker/`](docker/README.md) overlay (`inkling2-rtx5090:sm120-r31`), built by [`scripts/build-image.sh`](scripts/build-image.sh) and started by [`scripts/serve.sh`](scripts/serve.sh) on port 8000 as `inkling-2-mini`.
- Parallelism and all-reduce: tensor parallel 2 (`--tensor-parallel-size 2`), FlashInfer PCIe IPC all-reduce (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`) with NCCL fallback, and vLLM's custom all-reduce off (`--disable-custom-all-reduce`).
- Dual-batch overlap: `--enable-dbo --dbo-schedule all-reduce-overlap --dbo-prefill-token-threshold 1536 --dbo-decode-token-threshold 1000000` (stock vLLM) with `VLLM_INKLING_DBO_KEEP_PCIE=1` (overlay r29, [below](#dual-batch-overlap)); off with `ABLIT=1`.
- Ordered BF16 GEMM: `VLLM_INKLING_ORDERED_GEMM=1` (overlay r30, [below](#ordered-bf16-gemm)): the attention and drafter projections at 17 to 64 rows on a Triton tile, bit-identical to cuBLAS.
- Draft verification: `VLLM_INKLING_VERIFY_SHARD=1` (overlay r31, [below](#shard-local-draft-verification)): each card verifies the drafts against its vocabulary shard and the cards exchange packets; requests that need the full logits (logprobs, structured output, top-k/top-p/min-p, penalties and the like) take the dense exchange.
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

**Numerics**: split-KV is not bit-identical. Merging partial softmax sums changes the order of fp32 additions, so about half of the attention outputs differ from the day-0 kernel in the last bf16 bit, at the same distance from an fp32 reference ([GPU test](bench/results/20261201T034300Z-inkling2-r28-gpu-test): 45 of 45 case-trials within one bf16 row-ulp). Measured end to end on 12 long prompts (greedy, 64 tokens, top-20 logprobs), the drift from r26 to r28 has a KL mean of 0.0088; the same r26 server drifts by 0.0086 between a prompt sent alone and the same prompt sent beside six other requests, which happens on every concurrent turn ([fidelity floor](bench/results/20261201T034351Z-inkling2-fidelity-floor)). Prompts under 8,192 tokens are unaffected by split-KV: the 8 short greedy prompts of the screen matched r26 exactly. The served configuration adds dual-batch overlap on top, which has its own drift ([below](#dual-batch-overlap)); output quality on the served boot: tool-eval 86 ± 2.2 and GSM8K 94.5 % (above).

The full screen, the gate of the four upstream fixes and the fidelity table are in [Configuration](docs/CONFIGURATION.md#split-kv-prefill-attention-and-upstream-fixes-r26-r28).

## Dual-batch overlap

At tensor parallel 2, each of the 48 layer applications per token ends its attention and its expert block with an all-reduce between the cards over PCIe. For a 2,048-token prefill chunk that is 96 all-reduces of 0.41 ms each with NCCL ([microbench](bench/results/20261201T094129Z-inkling2-nccl-bench)), about 40 ms per chunk during which the next computation waits. vLLM's dual-batch overlap with the `all-reduce-overlap` schedule ([vllm#63483](https://github.com/vllm-project/vllm/pull/63483), in the day-0 image) splits such a step into two halves and runs each half's all-reduce on a second stream while the other half computes. The launcher enables it for steps of at least 1,536 tokens (in practice the 2,048-token chunks of a long prompt or of an agent turn) and never for decode.

Stock vLLM switches its FlashInfer PCIe IPC all-reduce off as soon as dual-batch overlap is configured, so every decode step, although never split, falls back to NCCL: that cost 10 % of decode in the 2026-12-01 overlap screen ([`abreplay-overlap`](bench/results/20261201T095630Z-inkling2-abreplay-overlap)). Overlay r29 (`VLLM_INKLING_DBO_KEEP_PCIE=1`, [`docker/patch_dbo_keep_pcie.py`](docker/patch_dbo_keep_pcie.py)) keeps that backend for unsplit steps and sends only the two halves' all-reduces to NCCL. With it, the same-session screen against r28 (two boots each, no adapter, [`abreplay-r29`](bench/results/20261201T105924Z-inkling2-abreplay-r29)) measured:

| | r28 | r29 | change |
| --- | ---: | ---: | ---: |
| cold 32K-token prompt, first token | 1.87 s | 1.73 s | −7.5 % |
| cold 128K-token prompt, first token | 8.91 s | 7.72 s | −13 % |
| 2.2K-token turn over 32K / 100K cached, first token | 0.159 / 0.203 s | 0.142 / 0.184 s | −10 % / −9 % |
| 2.2K-token turn over 200K cached, first token | 0.285 s | 0.246 s | −13 % (−5 % against the second r28 boot alone, 0.258 s) |
| decode at 10 agent sessions, fixed work (tok/s of service) | 167.5 | 166.0 | −0.9 %, inside the spread between boots (two boots of r28 differed by 5 % in the overlap screen) |

Values are means of the two boots. Splitting the agent replay's mixed steps too (a 768-token threshold) gained no prefill time and lowered fixed-work decode by 3.8 % ([`abreplay-r29-t768`](bench/results/20261201T124227Z-inkling2-abreplay-r29-t768)), so the threshold stays at 1,536.

**Cost on short fresh prompts**: a lone fresh prompt of 1,536 to 2,048 tokens is one step, which is now split; with nothing else running, the halves only add overhead. The 2K cold cell measured 0.115 s on the second pass of the r29 served boot and 0.111 s on that of the r30 one, against 0.108 s on both passes of the r28 one: 3 to 7 ms (different boots, not a same-session pair). The first passes took 0.137 and 0.123 s, for a reason not identified. Longer prompts run in 2,048-token chunks, so a higher threshold could not avoid this without losing the gain.

**Numerics**: not bit-identical. Splitting a step changes which tokens share each kernel launch, and the drift from r28 on 12 long prompts (greedy, 64 tokens, top-20 logprobs) has a KL mean of 0.0112, with 1 of 12 prompts identical throughout and 24 tokens matched on average before the first difference. That is somewhat above the 0.0086 that the r26 engine drifted between a prompt sent alone and under concurrent load ([fidelity floor](bench/results/20261201T034351Z-inkling2-fidelity-floor)). The result is deterministic per configuration: two boots of each image gave identical dumps, and the 8 short greedy prompts (29 to 56 tokens) matched r28 exactly. Tool-eval (89.5 ± 1.3 against 89.5 ± 2.4 on r28) and GSM8K (94.5 % on both) did not move.

vLLM refuses dual-batch overlap together with LoRA, so `ABLIT=1` turns it off.

## Ordered BF16 GEMM

With the drafter, every decode step verifies 8 tokens per running request, so when 3 to 8 requests decode together the bf16 projections of attention and of the drafter see 17 to 64 rows. Overlay r30 (`VLLM_INKLING_ORDERED_GEMM=1`, [`docker/patch_ordered_gemm.py`](docker/patch_ordered_gemm.py)) runs six of them at those row counts on a Triton tile that is faster than the cuBLAS kernels used there and gives the same bits: one fp32 accumulator per output through K, one cast to bf16. Other shapes keep cuBLAS. Details and the routed sites: [`docker/README.md`](docker/README.md#ordered-bf16-gemm-bit-identical-to-cublas-r30).

Bit-identity was checked three ways on 2026-12-01: a one-card gate over every routed (site, rows) cell, 226 cells of 204 trials each including outlier, cancellation and rounding-midpoint inputs, eager and in CUDA graphs (226 of 226 identical, [gate](bench/results/20261201T144553Z-inkling2-r30-gate)); a serving boot in shadow mode that ran both paths on every routed call under the agent replay and Spec-Bench and counted differing bits on the GPU (8,016 snapshot lines, 0 cells with a differing bit, [shadow](bench/results/20261201T144620Z-inkling2-abreplay-r30-shadow)); and the screen's greedy and logprob dumps, identical to r29 on every boot.

Speed, same session against r29, two boots each, no adapter ([`abreplay-r30`](bench/results/20261201T150040Z-inkling2-abreplay-r30)):

| | r29 | r30 | change |
| --- | ---: | ---: | ---: |
| Spec-Bench aggregate at 8 streams | 1,592 / 1,576 tok/s | 1,626 / 1,645 tok/s | +3.3 % (means) |
| Spec-Bench per-stream median at 8 streams | 181 / 183 tok/s | 192 / 189 tok/s | +5 % |
| decode at 10 agent sessions, fixed work (tok/s of service) | 164.3 / 172.4 | 158.0 / 165.3 | −4.0 %, boot noise (r29's own boots differ by 5 %); superseded by the decode check below |
| cold 128K-token prompt, first token | 7.68 / 7.63 s | 7.67 / 7.73 s | none |

In the fixed-work replay at 10 sessions about 4 requests decode per step on average (about 30 rows, inside the routed range), so the tile is engaged there too. Its −4.0 % above was within the 5 % between r29's own two boots, so a second session the same afternoon ran the replay alone on the r30 image with the flag off and on, three boots each, order off on on off off on ([decode check](bench/results/20261201T163048Z-inkling2-abreplay-r30-decode)): off 165.0 / 141.4 / 164.6, on 167.9 / 168.5 / 174.6 tok/s of service. Every on boot is above every off boot; the means differ by +3.3 % without the slow off boot (141.4) and +8.5 % with it. The 8 greedy outputs were identical on all six boots. At 16 streams of Spec-Bench a verify step carries 128 rows, above the routes. On the r30 served boot, 4 and 16 streams measured 1,026 and 2,434 tok/s against 1,035 and 2,441 on the r29 boot (single boots each, within run-to-run variation). Prefill is unchanged.

## Shard-local draft verification

With batch-sharded sampling each card computes the target logits for its half of the vocabulary and samples half of the requests. Up to r30, every decode step exchanged each verify row's FP32 target logits over the full vocabulary between the cards so that the sampling card could run vLLM's rejection sampler: with 8 requests decoding, 12.9 MB per card for greedy rows and 18.5 MB for sampled rows in the gate below. Overlay r31 (`VLLM_INKLING_VERIFY_SHARD=1`, [`docker/patch_verify_shard.py`](docker/patch_verify_shard.py)) verifies on each card's own shard: per 8,192-token tile, each card computes the statistics the stock verifier uses (maxima and sums of exponentials, or the argmax for greedy rows) with the stock FP32 expressions and the stock kernel's thread layout, so the additions round in the same order; the cards exchange these packets, and the sampling card folds them in the stock order and draws the same random numbers. Steps the packets do not cover take the dense exchange. Details: [`docker/README.md`](docker/README.md#shard-local-draft-verification-r31).

Output checks on 2026-12-01: a two-rank gate of 22 cases, 20 trials each (greedy, sampled, mixed, temperature-scaled and padded batches of 1, 8 and 16 requests, near-cutoff and NaN rows), three cases at the vocabulary's tail, plus CUDA-graph replay and slot reuse, matched the dense sampler's tokens, accept counts and FP32 tiles bit for bit; on a serving boot, 11 greedy and 11 seeded temperature-1 prompts, each sent alone, gave the same output as r30 ([gate](bench/results/20261201T200525Z-inkling2-abreplay-r31fix2-gate)). Under concurrent traffic outputs vary from run to run on this engine anyway ([caveats](#output-checks-and-caveats)); the gate is the evidence for batched steps.

Speed, same session against r30, three boots each, no adapter ([`abreplay-r31fix2`](bench/results/20261201T200903Z-inkling2-abreplay-r31fix2)):

| | r30 | r31 | change of the means |
| --- | ---: | ---: | ---: |
| decode at 10 agent sessions, fixed work (tok/s of service) | 167.9 / 159.8 / 171.6 | 180.3 / 184.7 / 180.4 | +9.2 % |
| Spec-Bench aggregate at 8 streams | 1,612 / 1,616 / 1,602 tok/s | 1,647 / 1,674 / 1,677 tok/s | +3.5 % |
| Spec-Bench per-stream median at 8 streams | 188 / 191 / 187 tok/s | 190 / 193 / 194 tok/s | +2.1 % |

Every r31 boot is above every r30 boot on the first two rows. On the served boot, 95.1 % of verify steps (65,675 of 69,056) took the packet path over the whole re-measure ([counters](bench/results/20261201T212222Z-inkling2-boot-r31/verify-shard-counters.txt)). Prefill does not go through the verifier and was not screened.

Caveats: the tile layouts reproduce what Triton 3.8.0, the base image's compiler, chooses for the stock kernel; after any change of Triton, re-run the gate ([`docker/gpu_gate_verify_shard.py`](docker/gpu_gate_verify_shard.py)) before serving. After the two cards have agreed to use the packets for a step, a failure on either card stops the engine rather than falling back. The flag set to 0 on the r31 image was not measured, so the rollback is the r30 image (`scripts/build-image.sh r30`, then `IMAGE=inkling2-rtx5090:sm120-r30 VLLM_INKLING_VERIFY_SHARD=0 scripts/serve.sh`). The design is this project's own; the module and its gate were implemented in OpenAI Codex rounds and reviewed independently before serving ([credits](docker/README.md#credits)).

## What the stack is

- **Model**: 24 decoder layers whose middle 12 run three times with shared weights (48 layer applications per token), 128-expert MoE with 8 active, and mostly sliding-window attention with one full-attention layer in six. Experts are NVFP4 in layers 0–19 and MXFP8 in layers 20–23.
- **Drafter**: DSpark, a 3-layer block drafter that reads target hidden states and proposes 7 tokens per step.
- **Overlay**: the day-0 image compiles its core library (`_C_stable_libtorch`) for `sm_80`, `sm_89`, `sm_90` and `sm_100` only, with no PTX fallback. Inkling's own Triton and Gluon kernels run on the RTX 5090 (`sm_120`). The overlay in [`docker/`](docker/README.md) checks the SHA-256 of every file it patches at build time. The served image carries two SM120 compatibility fixes, eleven serving changes and four upstream vLLM fixes:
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
  - FlashInfer PCIe IPC all-reduce kept under vLLM's dual-batch overlap for unsplit steps (r29, `VLLM_INKLING_DBO_KEEP_PCIE=1`, `docker/patch_dbo_keep_pcie.py`, [above](#dual-batch-overlap)).
  - Ordered BF16 GEMM tile for the 17-to-64-row attention and drafter projections, bit-identical to cuBLAS (r30, `VLLM_INKLING_ORDERED_GEMM=1`, `docker/patch_ordered_gemm.py`, gate `docker/gpu_gate_gemm.py`, [above](#ordered-bf16-gemm)).
  - Shard-local draft verification packets in place of the full-vocabulary FP32 logits exchange (r31, `VLLM_INKLING_VERIFY_SHARD=1`, `docker/patch_verify_shard.py`, gate `docker/gpu_gate_verify_shard.py`, [above](#shard-local-draft-verification)).
  - Patch details, guard checks and credits: [`docker/README.md`](docker/README.md).

## How the numbers are measured

- **Boot and configuration**: Spec-Bench, code at depth, cold prefill, the agent replay, GSM8K and smoke checks ran on one boot of the served defaults (image `sm120-r31`, both prefill flags, dual-batch overlap, ordered GEMM, shard-local verification, 1M window, `inkling-2-mini` only, fair prefill, Rust frontend) at stock power limits on 2026-12-01. Tool calling ran on a second boot of the same defaults right after. The agent-turn probe was not run on r31; its latest figures are the r30 screen's, under [ordered GEMM](docs/CONFIGURATION.md#ordered-bf16-gemm-r30).
- **Figures**: [`bench/plot.py`](bench/plot.py) (`uv run bench/plot.py`) generates [`docs/img/decode.svg`](docs/img/decode.svg) and [`docs/img/prefill.svg`](docs/img/prefill.svg) directly from the raw files under [`bench/results/`](bench/results/).
- **Agent replay**: [`bench/inkling_replay.py`](bench/inkling_replay.py) `--preset pi` replays coding-agent sessions: long-lived conversations that grow with every tool call (preset prompt p10 / p50 / p90 of about 39K / 115K / 202K tokens, mostly prefix-cached), replies of 282 tokens median and short gaps between steps, temperature 1.0, 6 and 10 sessions at once, a 150 s scored window after 150 s of warmup (2026-12-01, [`pi-r31`](bench/results/20261201T212222Z-inkling2-pi-r31)). Aggregate decode is the tokens decoded inside the window divided by its length. Because the requests sent depend on how fast the server answered, these figures move by several percent between boots of one configuration. Screens compare decode with `--fixed-work` instead: every boot sends the same plan of requests (3 warm-up turns, then 20 scored turns per session), and `service_tok_s` divides the scored output tokens by the summed service time of the scored requests.
- **Agent turn**: [`bench/prefill_turn_probe.py`](bench/prefill_turn_probe.py): a fresh salted code context of 32K / 100K / 200K tokens is sent once to fill the prefix cache, then the same context plus an about 2.2K-token tool output, with one output token; three repetitions per depth, median reported.
- **Tool calling**: tool-eval-bench 3.0.0, 69 scenarios, 4 trials, temperature 1.0 (the checkpoint's default), 8 in parallel (2026-12-01, [`tooleval30-r31`](bench/results/20261201T214450Z-inkling2-tooleval30-r31)): trial mean 86 (standard deviation 2.2), median 86.5. Earlier boots the same day: r30 87.8 (2.5) ([`tooleval30-r30`](bench/results/20261201T161235Z-inkling2-tooleval30-r30)) and r29 89.5 (1.3) ([`tooleval30-r29`](bench/results/20261201T135033Z-inkling2-tooleval30-r29)); r29, r30 and r31 gave identical greedy output on every prompt compared. Version 3.0.0 sends each tool-calling turn's reasoning back as `reasoning_content`; 2.1.0 dropped it from the history. On a 2026-11-23 r14 boot, 2.1.0 scored 82.0 (sd 1.4) and 2.1.0 with only that reasoning echo added ([`bench/tooleval_echo.py`](bench/tooleval_echo.py)) 81.5 (sd 1.3), so the echo alone made no measurable difference on this benchmark ([`tooleval-think-r14`](bench/results/20261123T203803Z-inkling2-tooleval-think-r14)); sending every assistant turn's reasoning back also made no difference on 2026-11-26 ([`tooleval-echoall`](bench/results/20261126T020217Z-inkling2-tooleval-echoall)).
- **GSM8K**: lm-eval 0.4.12 (`local-chat-completions`), 5-shot, first 200 problems, temperature 0, `reasoning_effort` `none`, 4,096-token generation budget and a non-matching stop string so brief reasoning does not truncate answers (2026-12-01, [`quality-r31`](bench/results/20261201T212222Z-inkling2-quality-r31)): 94.5 % flexible extract (standard error 1.6), 68.0 % strict match.

### Spec-Bench (`vllm bench serve`)

Measured 2026-12-01 ([`specbench-served-r31`](bench/results/20261201T212309Z-inkling2-specbench-served-r31), driver [`bench/specbench.sh`](bench/specbench.sh), summary [`bench/specbench_summary.py`](bench/specbench_summary.py)): 120-prompt stratified subsets of [Spec-Bench](https://github.com/hemingkx/Spec-Bench) per concurrency ([`bench/inputs/SPEC-BENCH.md`](bench/inputs/SPEC-BENCH.md)), temperature 0, 256 forced output tokens (`--ignore-eos`), 0 failed requests at every concurrency (38,963 input tokens, 30,720 generated tokens per cell). Per-request decode rates are skewed by the drafter's acceptance, so the mean exceeds the median. Decode aggregate is stream count times the mean request decode rate (the benchmark keeps every stream busy); wall-clock output throughput is vLLM's total generated tokens divided by benchmark duration, including prefill, TTFT and request turnover. Spec-Bench prompts are short, so split-KV does not engage on them; the one-stream draft counters (10,377 drafts, 20,448 accepted tokens) equal those of the 2026-11-22, r28, r29 and r30 boots.

| Streams | Decode per stream (median / mean) | Decode aggregate | Wall-clock output | Req/s | TTFT p50 / p99 | TPOT p50 / p99 | E2E p50 | Acceptance length |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 380 / 418 tok/s | 418 tok/s | 367.90 tok/s | 1.44 | 33.03 / 97.37 ms | 2.63 / 4.04 ms | 710.83 ms | 2.97 |
| 4 | 252 / 266 tok/s | 1,063 tok/s | 925.12 tok/s | 3.61 | 55.71 / 162.80 ms | 3.97 / 5.83 ms | 1,086.13 ms | 3.02 |
| 8 | 190 / 209 tok/s | 1,675 tok/s | 1,428.41 tok/s | 5.58 | 66.37 / 191.75 ms | 5.28 / 7.85 ms | 1,432.22 ms | 3.00 |
| 16 | 147 / 158 tok/s | 2,525 tok/s | 2,076.53 tok/s | 8.11 | 97.97 / 475.28 ms | 6.83 / 10.02 ms | 1,838.18 ms | 2.94 |

### Code at depth

Measured 2026-12-01 ([`code-r31`](bench/results/20261201T212222Z-inkling2-code-r31), [`bench/headline_inkling.py`](bench/headline_inkling.py) `code`): a shared code context from [ExLlamaV3](https://github.com/turboderp-org/exllamav3) sources cached at 1K / 32K / 64K tokens, a fresh salted tool-output append and a frozen HumanEval task per stream, 400 forced output tokens, temperature 0, `reasoning_effort` `none`. The shared context is verified as a cache hit on every stream. Aggregate is the tokens decoded by all streams during the window in which every stream is decoding, divided by that window's length.

| Cached context | Append | 1 stream | 4 streams: per stream / aggregate | 8 streams: per stream / aggregate | 16 streams: per stream / aggregate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 2K | 736 tok/s | 308 / 1,206 tok/s | 217 / 1,945 tok/s | 159 / 3,085 tok/s |
| 32K | 2K | 556 tok/s | 279 / 1,149 tok/s | 202 / 1,694 tok/s | 140 / 2,742 tok/s |
| 64K | 2K | 520 tok/s | 267 / 1,108 tok/s | 194 / 1,711 tok/s | 125 / 2,436 tok/s |
| 1K | 8K | 591 tok/s | 229 / 1,198 tok/s | 154 / 1,949 tok/s | 102 / 1,624 tok/s\* |
| 32K | 8K | 496 tok/s | 214 / 1,111 tok/s | 147 / 1,856 tok/s | 96 / 1,528 tok/s\* |
| 64K | 8K | 485 tok/s | 206 / 1,047 tok/s | 133 / 1,489 tok/s | 84 / 1,350 tok/s\* |

\* With 16 streams and 8K appends, the first streams finish before the last prefill does, so no window has every stream decoding; the aggregate is the sum of the per-stream rates.

One stream's rate varies with the task and the appended code: each cell is one request, and the drafter accepts more on predictable code, so the six one-stream cells range from 485 to 736 tok/s on this boot (471 to 584 on the r30 boot, 436 to 655 on the r29 boot and 427 to 604 on the r28 boot). Median TTFT is 0.13–0.48 s for one stream; with 16 streams it is 1.2–1.5 s with 2K appends and 4.4–5.6 s with 8K appends, because the prefills queue together behind the decoding streams.

### Cold prefill

Measured 2026-12-01 ([`prefill-r31-a`](bench/results/20261201T212222Z-inkling2-prefill-r31-a), [`prefill-r31-b`](bench/results/20261201T212222Z-inkling2-prefill-r31-b), [`bench/headline_inkling.py`](bench/headline_inkling.py) `prefill`): fresh salted prompts with zero cached prefix (verified), one at a time, 1 output token; end-to-end rate is prompt tokens divided by client TTFT. Two passes on the same boot, pass a first, both after the code-at-depth cells; the chart and the headline use their mean. Split-KV engages once a prompt's later chunks read 8,192 or more earlier tokens, and dual-batch overlap on every 2,048-token chunk, so most of the gain over the earlier images is at long prompts. The ordered GEMM and the shard-local verification do not change prefill.

| Prompt tokens | 2K | 8K | 30K | 61K | 123K | 205K | 246K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT, pass a / b | 0.112 / 0.125 s | 0.463 / 0.436 s | 1.58 / 1.64 s | 3.30 / 3.33 s | 7.27 / 7.21 s | 13.9 / 14.0 s | 18.0 / 17.9 s |
| Prefill rate, pass a / b (tok/s) | 18,238 / 16,391 | 17,676 / 18,763 | 19,443 / 18,704 | 18,605 / 18,463 | 16,914 / 17,033 | 14,711 / 14,650 | 13,653 / 13,711 |
| Prefill rate, mean (tok/s) | 17,314 | 18,220 | 19,073 | 18,534 | 16,973 | 14,681 | 13,682 |

Pass b's 2K rate is 10 % below pass a's on this boot; on the r30 and r29 boots it was pass a that was slower at 2K (10 % and 16 %), for a reason not identified. Against the r30 served boot (a different boot, not a same-session pair) the means are 1 to 5 % lower from 8K to 123K and within 0.3 % at 246K; no same-session prefill comparison of r30 and r31 was run. Prompts of 1,536 to 2,048 tokens are one split step each, 3 to 7 ms slower than on r28 ([dual-batch overlap](#dual-batch-overlap)).

## The DFlash2 opt-in

The opt-in r15 image (`scripts/build-image.sh dflash2`; r14 plus the DFlash2 kernels, without the r26, r28, r29, r30 and r31 changes) serves a DFlash2 block-diffusion drafter (`incoai/Inkling-2-Mini-DFlash2`, 0.5B, BF16, 945 MB, fetched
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

Off by default since 2026-12-01. With `ABLIT=1` the launcher leaves dual-batch overlap off, which vLLM refuses with LoRA, and serves a second name with the adapter loaded, `inkling-2-mini-ablit`: the model plus [OpenUncensored/Inkling-2-Mini-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA) (revision `b328f811`, rank 2, on `attn.wo_ud` of layers 4–23, 865 KB, fetched and checked by [`scripts/fetch-adapter.sh`](scripts/fetch-adapter.sh)). Each request picks a name in its `model` field; both kinds run in the same batches.

The rows below were measured on earlier configurations (r13 and r14, adapter loaded) and were not re-measured on the r28, r29, r30 or r31 image (the `ABLIT=1` profile on r31, with split-KV, the ordered GEMM and the shard-local verification and without dual-batch overlap, has not been measured); r26's LoRA shrink fix (vllm#61087) changes only the adapter's kernel launch. Measured 2026-11-22 on the r13 boot ([`ablit-r13`](bench/results/20261122T192343Z-inkling2-ablit-r13), [`quality-r13`](bench/results/20261122T192343Z-inkling2-quality-r13)):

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

The launcher sets a 1,048,576-token prompt-plus-output limit. The measurements in this section are from earlier configurations (r10, r13 and r14, 2026-11-22) and were not repeated on r28, r29, r30 or r31. The first table is a historical r10 comparison of window settings with the adapter loaded. It covers short requests and replay traffic. At 1M, the later r14 A/B recorded 24,553 blocks of 64 tokens per card versus 23,734 on r13. [r10 window summary](bench/results/20261122T180116Z-inkling2-1m-window/summary.json), [r14 A/B](bench/results/20261122T203506Z-inkling2-r14-ab/summary.json)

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

- Every step carries all running requests together. During the cold prefill each step also carries a slice of the long prompt, whose attention covers everything already read; while the long request decodes, each of its tokens reads the 1M-token history. Both make every shared step longer. The prefill work grows with the square of the length: 28 s at 246K and 417 s at 1.02M on those images; split-KV and dual-batch overlap brought 246K to about 18 s on 2026-12-01, and the 1M prompt was not re-run.
- Later turns of a long session reuse its prefix cache and prefill only what is new.
- A request near 1M takes about two thirds of the KV pool, so one fits at a time; vLLM admits a request only when its whole prompt fits, without preempting the others.
- The 1M window is serving capacity. Quality at that length remains unestablished. The archived recall attempt found 0 of 5 planted facts within a 200-token output budget. An over-window prompt got HTTP 400. [Raw 1M summary](bench/results/20261122T180116Z-inkling2-1m-window/summary.json)
- `MAX_MODEL_LEN=262144` restores the previous window.

## Output checks and caveats

- **Shard-local verification (r31)**: greedy and seeded output identical to r30 on 11 prompts each, sent alone; a two-rank gate matched the dense sampler's tokens, accept counts and FP32 tiles in 22 cases of 20 trials and three served-tail cases; the screen's 8 greedy outputs identical on all six boots (2026-12-01, [gate](bench/results/20261201T200525Z-inkling2-abreplay-r31fix2-gate), [screen](bench/results/20261201T200903Z-inkling2-abreplay-r31fix2)). The packet tiles' layouts are tied to Triton 3.8.0.
- **Ordered GEMM (r30)**: bit-identical to r29. A one-card gate over all 226 routed (site, rows) cells, a serving boot in shadow mode (8,016 snapshot lines, 0 differing bits) and the screen's 8 greedy outputs and 12 logprob dumps on every boot (2026-12-01, [gate](bench/results/20261201T144553Z-inkling2-r30-gate), [shadow](bench/results/20261201T144620Z-inkling2-abreplay-r30-shadow), [screen](bench/results/20261201T150040Z-inkling2-abreplay-r30)).
- **Dual-batch overlap (r29)**: not bit-identical to r28 for prompts with prefill steps of 1,536 or more tokens. Greedy text on 12 long prompts kept 24 of 64 tokens identical on average before diverging (1 of 12 identical throughout), KL mean 0.0112, against 0.0086 for r26 between a prompt alone and under load. Two boots of each image gave identical dumps. The 8 short greedy prompts (29 to 56 tokens) matched r28 (2026-12-01, [screen](bench/results/20261201T105924Z-inkling2-abreplay-r29)).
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

- **r30, the late afternoon of 2026-12-01**: image r30 (split-KV, dual-batch overlap, ordered GEMM, no shard-local verification; greedy and seeded output identical to r31), no adapter. Spec-Bench 416 tok/s on one stream, 1,626 summed over 8 and 2,434 over 16 (152 each, 95 ms median first token); cached code at 1K + 2K 507 tok/s on one stream and 2,931 summed over 16; agent replay 514 / 861 tok/s summed at 6 / 10 sessions (first token 0.10 / 0.17 s median); cold prefill 17,510 / 19,332 / 13,722 tok/s at 2K / 61K / 246K, means of two passes (17.9 s at 246K); tool-eval 87.8 ± 2.5; GSM8K 94.5 %; 24,950 KV blocks per card. [Spec-Bench](bench/results/20261201T155025Z-inkling2-specbench-served-r30), [code](bench/results/20261201T154928Z-inkling2-code-r30), [replay](bench/results/20261201T154928Z-inkling2-pi-r30), [prefill](bench/results/20261201T154928Z-inkling2-prefill-r30-a), [tool-eval](bench/results/20261201T161235Z-inkling2-tooleval30-r30), [quality](bench/results/20261201T154928Z-inkling2-quality-r30), [boot](bench/results/20261201T154928Z-inkling2-boot-r30)
- **r29, the afternoon of 2026-12-01**: image r29 (split-KV, dual-batch overlap, no ordered GEMM; greedy output identical to r30), no adapter. Spec-Bench 416 tok/s on one stream, 1,604 summed over 8 and 2,441 over 16 (153 each, 89 ms median first token); cached code at 1K + 2K 436 tok/s on one stream and 2,731 summed over 16; agent replay 522 / 892 tok/s summed at 6 / 10 sessions (first token 0.13 / 0.17 s median); cold prefill 14,965 and 17,856 tok/s at 2K (two passes), means 19,178 at 61K and 13,820 at 246K (17.8 s); tool-eval 89.5 ± 1.3; GSM8K 94.5 %. [Spec-Bench](bench/results/20261201T132820Z-inkling2-specbench-served-r29), [code](bench/results/20261201T132738Z-inkling2-code-r29), [replay](bench/results/20261201T132738Z-inkling2-pi-r29), [prefill](bench/results/20261201T132738Z-inkling2-prefill-r29-a), [tool-eval](bench/results/20261201T135033Z-inkling2-tooleval30-r29), [quality](bench/results/20261201T132738Z-inkling2-quality-r29), [boot](bench/results/20261201T132738Z-inkling2-boot-r29)
- **r28, the morning of 2026-12-01**: image r28 (split-KV prefill and the four upstream fixes, no dual-batch overlap), no adapter, otherwise the same launch settings. Spec-Bench 415 tok/s on one stream and 2,428 summed over 16 (152 each, 99 ms median first token); cached code at 1K + 2K 543 tok/s on one stream and 2,783 summed over 16; agent replay 513 / 833 tok/s summed at 6 / 10 sessions (first token 0.11 / 0.16 s median); cold prefill 18,976 / 16,773 / 12,082 tok/s at 2K / 61K / 246K (20.3 s at 246K); tool-eval 89.5 ± 2.4; GSM8K 94.5 %; 24,812 KV blocks per card. [Spec-Bench](bench/results/20261201T091901Z-inkling2-specbench-served-r28), [code](bench/results/20261201T091803Z-inkling2-code-r28), [replay](bench/results/20261201T091803Z-inkling2-pi-r28), [prefill](bench/results/20261201T091803Z-inkling2-prefill-r28-a), [tool-eval](bench/results/20261201T095102Z-inkling2-tooleval30-r28), [quality](bench/results/20261201T091803Z-inkling2-quality-r28), [boot](bench/results/20261201T091803Z-inkling2-boot-r28)
- **r13, the headline before (2026-11-22)**: image r13 (before the four upstream fixes and split-KV), both names served, otherwise the same launch settings. Spec-Bench 416 tok/s on one stream and 2,399 summed over 16 (150 each, 111 ms median first token); cached code at 1K + 2K 519 tok/s on one stream and 2,897 summed over 16; agent replay 524 / 685 tok/s summed at 6 / 10 sessions (first token 0.16 / 0.22 s median); cold prefill 19,012 / 14,830 / 8,724 tok/s at 2K / 61K / 246K (28.2 s at 246K); GSM8K 94.5 %. [Spec-Bench](bench/results/20261122T192436Z-inkling2-specbench-served-r13), [code](bench/results/20261122T192732Z-inkling2-code-r13), [replay](bench/results/20261122T192343Z-inkling2-pi-r13), [prefill](bench/results/20261122T192938Z-inkling2-prefill-r13-a), [quality](bench/results/20261122T192343Z-inkling2-quality-r13)
- **Live KV capacity (r13, 2026-11-22)**: 8 agents with 96K-token prompts decoding together used 66 % of the pool with nothing preempted, about 1.42M tokens of context at once on 23,734 blocks per card; with 12 such agents, 11 ran together and the 12th waited for room. The served r31 boot has 24,934 blocks per card; its live capacity was not measured. [KV capacity](bench/results/20261122T200911Z-inkling2-kv-capacity-r13)
- **Newcomers (r13, 2026-11-22)**: a short request arriving behind a cold 196K-token prompt got its first token in 0.54 s, a 16K one in 6.65 s (median of 3), and a background stream kept 210 tok/s. [Newcomer](bench/results/20261122T200911Z-inkling2-newcomer-r13)

- **One card**. Drafter-off TP1 at 32K context measured 177 tok/s on one stream and 418 tok/s aggregate at four streams on Spec-Bench (2026-11-21). [Historical TP1 run](bench/results/20261121T014555Z-inkling2-specbench-tp1-nospec-32k)
- **Drafter off**: tensor parallel 2 with NCCL all-reduce measured 203 / 123 / 113 tok/s per stream (mean; median 206 / 128 / 114) and 203 / 492 / 905 tok/s aggregate at 1 / 4 / 8 streams on Spec-Bench, with 2.1 s median TTFT at 8 streams (2026-11-21, [`specbench-nospec-r3`](bench/results/20261121T012150Z-inkling2-specbench-nospec-r3)).
- **bf16 target KV cache**: 481,529-token pool against 699,259 with fp8 KV on image r5, at 373 / 225 / 171 vs 369 / 226 / 171 tok/s per stream on Spec-Bench and 18,577 / 8,680 vs 18,160 / 8,559 tok/s cold prefill at 8K / 246K (2026-11-21, [`fp8kv`](bench/results/20261121T131647Z-inkling2-fp8kv)).
- **Global `--max-num-batched-tokens 1024`**: changed greedy output on all three long prompts and cost 5–10 % cold prefill on image r5 (2026-11-21, [`global-batch-1024`](bench/results/20261121T173337Z-inkling2-global-batch-1024)); replaced by `VLLM_DECODE_STEP_BUDGET=1024`.

## Repository map

| path | contents |
| --- | --- |
| [`scripts/build-image.sh`](scripts/build-image.sh) | builds `inkling2-rtx5090:sm120-r31` (or, with `r30`, the rollback `sm120-r30`; with `dflash2`, `sm120-r15`) from the pinned day-0 vLLM base image and [`docker/`](docker/README.md) |
| [`scripts/serve.sh`](scripts/serve.sh), [`scripts/fetch-drafter.sh`](scripts/fetch-drafter.sh) | launches the served TP2 + DSpark configuration on `:8000` (warming the Triton cache once per image); fetches and verifies the optional DFlash2 drafter |
| [`docker/`](docker/README.md) | [`Dockerfile`](docker/Dockerfile) (stages r14, r15, r28, r29, r30, r31), Triton kernels (`kv_write_sm120.py`, `decode_sm120.py`), SHA-checked patch scripts, the ordered-GEMM and verify-shard gates (`gpu_gate_gemm.py`, `gpu_gate_verify_shard.py`), the four upstream diffs (`upstream/`), the Triton warm-up (`warm_cache.py`), design notes and credits |
| [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) | knobs, the r26/r28/r29/r30/r31 screens, r4-to-r10 progression, paired comparisons, all-reduce and one-card measurements, and SM120 day-0 failure modes |
| [`bench/specbench.sh`](bench/specbench.sh), [`bench/specbench_summary.py`](bench/specbench_summary.py) | Spec-Bench `vllm bench serve` driver and per-stream / aggregate summary script |
| [`bench/headline_inkling.py`](bench/headline_inkling.py) | code-at-depth and cold-prefill benchmark driver |
| [`bench/kv_capacity.py`](bench/kv_capacity.py), [`bench/kv_probe.py`](bench/kv_probe.py) | measures the KV tokens actually held at once against vLLM's own usage metric |
| [`bench/inkling_replay.py`](bench/inkling_replay.py), [`bench/newcomer.py`](bench/newcomer.py) | coding-agent session replay (time-window or `--fixed-work`) and the newcomer-behind-a-long-prefill probe |
| [`bench/prefill_turn_probe.py`](bench/prefill_turn_probe.py), [`bench/fidelity_batch.py`](bench/fidelity_batch.py), [`bench/fidelity_compare.py`](bench/fidelity_compare.py) | agent-turn and cold TTFT probe with a greedy logprob dump; the alone-versus-under-load fidelity floor; the dump comparison (greedy match prefix, KL) |
| [`bench/greedy.py`](bench/greedy.py), [`bench/batched.py`](bench/batched.py), [`bench/teacher_check.py`](bench/teacher_check.py) | single-request greedy/seeded identity, concurrent batched parity, and drafter teacher-replay checks |
| [`bench/plot.py`](bench/plot.py) | draws [`docs/img/decode.svg`](docs/img/decode.svg) and [`docs/img/prefill.svg`](docs/img/prefill.svg) from committed raw results |
| [`bench/inputs/`](bench/inputs/SPEC-BENCH.md) | stratified Spec-Bench subsets, frozen code corpus and HumanEval task prompts |
| [`bench/results/`](bench/results/) | raw records for every dated measurement cited in the README and [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) |
| [`LICENSE`](LICENSE) | MIT license for original work and Apache-2.0 notice for vLLM-derived parts |

## License

The original work uses [MIT](LICENSE). The vLLM-derived overlay and Spec-Bench subsets use [Apache-2.0](LICENSE-APACHE), with underlying dataset terms described in [Third-party credits and licences](THIRD_PARTY.md).
