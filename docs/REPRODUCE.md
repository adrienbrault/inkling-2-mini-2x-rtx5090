# Reproduce the benchmark protocol

Run from the repository root after [Quick start](../README.md#quick-start). Keep the server idle between workloads and use separate report directories. The harness passes the host-root URL, without `/v1`, to the clients. This preserves a URL you already exported:

```bash
export URL="${URL:-http://127.0.0.1:${PORT:-8000}}"
```

## Measurement boot

The headline measurements were taken on 2026-12-01 on image `inkling2-rtx5090:sm120-r31` (the measurement host's build, image id `sha256:39141b3a...`, built on the host's r29 and r28 images; the public `r31` stage applies the same patches, whose files differ from the host's only in docstrings and comments, and also copies the verify-shard gate into `/opt/inkling2/`; the Dockerfile's public `r28` stage reproduces that base except for two comment lines in one generated file, see [`docker/README.md`](../docker/README.md#split-kv-prefill-attention-r28), so a public build has a different image id) with `VLLM_INKLING_PREFILL_SPLIT=1`, `VLLM_INKLING_PREFILL_SHORT=1`, `VLLM_INKLING_DBO_KEEP_PCIE=1`, `VLLM_INKLING_ORDERED_GEMM=1`, `VLLM_INKLING_VERIFY_SHARD=1` and `--enable-dbo --dbo-schedule all-reduce-overlap --dbo-prefill-token-threshold 1536 --dbo-decode-token-threshold 1000000`, after the Triton warm-up. The configuration was two RTX 5090s at stock power limits, TP2, a 1,048,576-token window, `inkling-2-mini` only (no adapter), fp8 target KV, bf16 DSpark KV, fair prefill and the Rust frontend: the defaults of `scripts/serve.sh`. Spec-Bench, code at depth, cold prefill, the agent replay, GSM8K and the smoke checks share one boot ([server arguments](../bench/results/20261201T212222Z-inkling2-boot-r31/server.txt)); tool-eval ran on a second boot of the same defaults. The measurement host's launcher passed the same arguments plus `--data-parallel-size 1` and the two LoRA fast-path variables, which have no effect without an adapter. The measurement host's checkpoint copy is the quick-start revision `ed40e7da` ([credits](../THIRD_PARTY.md)).

The agent-turn probe was last run in the same-day r30 screen without the adapter ([screen](../bench/results/20261201T150040Z-inkling2-abreplay-r30)), on r29 and r30 images; the r28-to-r29 fidelity comparison from the r29 screen ([r29 screen](../bench/results/20261201T105924Z-inkling2-abreplay-r29)); the alone-versus-loaded fidelity floor and the split-KV screen ran earlier that day on r26 and r28 with the adapter loaded ([fidelity floor](../bench/results/20261201T034351Z-inkling2-fidelity-floor), [split-KV screen](../bench/results/20261201T024215Z-inkling2-abreplay-r28)). Live KV capacity and the newcomer probe were last measured on r13 (2026-11-22, below). The DFlash2 arm's measurements are from 2026-11-24 on r15. Record the image digest, checkpoint revision, window, drafter, adapter and frontend, along with the host setup and dependency versions, for any new run.

The ordered GEMM's one-card gate runs inside the image with one GPU visible: `docker run --rm --gpus '"device=0"' --ipc=host --entrypoint python3 inkling2-rtx5090:sm120-r30 /opt/inkling2/gpu_gate_gemm.py`; it must end with `ORDERED PASS bitwise=226/226` ([2026-12-01 result](../bench/results/20261201T144553Z-inkling2-r30-gate)). The verify-shard gate needs both cards and the CUDA build of the serving image; the 2026-12-01 run copied it into the running r31 server container and executed it there with `torchrun --standalone --nproc-per-node=2`; with the public image: `docker exec inkling torchrun --standalone --nproc-per-node=2 /opt/inkling2/gpu_gate_verify_shard.py`. Every case must print `PASS parity` and the run must end with `PASS verify_shard GPU TP2 IDs, accept counts, and exchange checks` ([2026-12-01 result](../bench/results/20261201T200525Z-inkling2-abreplay-r31fix2-gate/V1.gate.txt)). Re-run it after any change of Triton.

## Performance

The Spec-Bench wrapper requires curl, awk, Python 3 and a local Linux Docker Engine with host networking so the client container can reach the server's loopback URL. It builds a client from `IMAGE` by installing the wrapper's pins, `pandas==3.1.1` and `datasets==5.2.0`, from PyPI into the base's Python 3.14. The historical client environment and an install of these pins on that base are **TO CONFIRM**. A failing build is a client dependency failure. Use the top-level harness below when reading older archived job scripts.

```bash
bash bench/specbench.sh runs/specbench
python3 bench/headline_inkling.py code runs/code --url "$URL"
python3 bench/headline_inkling.py prefill runs/prefill --url "$URL"
python3 bench/inkling_replay.py runs/pi-6 --url "$URL" --preset pi --slots 6 --duration 300 --warmup 150
python3 bench/inkling_replay.py runs/pi-10 --url "$URL" --preset pi --slots 10 --duration 300 --warmup 150
URL="$URL" python3 bench/prefill_turn_probe.py runs/turn
# screens: the same request plan on every boot, for decode comparisons between boots
python3 bench/inkling_replay.py runs/fixed-pi-10 --url "$URL" --preset pi --slots 10 --fixed-work \
  --fixed-warm-turns 3 --fixed-scored-turns 20 --duration 900 --grace 60
```

| Workload | Outputs and checks | 2026-12-01 reference |
| --- | --- | --- |
| Spec-Bench | Read `specbench-summary.jsonl` and the counter snapshots. Each of the four frozen subsets needs 120 successful responses of exactly 256 output tokens. | At 1 / 4 / 8 / 16 streams, mean 418 / 266 / 209 / 158 tok/s per stream and aggregate 418 / 1,063 / 1,675 / 2,525 tok/s. [Raw results](../bench/results/20261201T212309Z-inkling2-specbench-served-r31) |
| Code at depth | Read `code-summary.json`. Each stream needs a cache hit for the warmed context and 400 output tokens. Use the shared decode window when present, and label the sum of rates when used as a fallback. | At 1K cached depth and a 2K append, 736 tok/s on one stream and 3,085 tok/s shared-window aggregate at 16 streams. [Raw results](../bench/results/20261201T212222Z-inkling2-code-r31) |
| Cold prefill | Read `prefill-summary.json`. Salted prompts need zero cached tokens and one output token. Divide actual input tokens by end-to-end TTFT. | First / second pass: 18,238 / 16,391 tok/s at 2K, 18,605 / 18,463 at 61K, 13,653 / 13,711 at 246K. TTFT at 246K was 18.0 / 17.9 s. [First pass](../bench/results/20261201T212222Z-inkling2-prefill-r31-a), [second pass](../bench/results/20261201T212222Z-inkling2-prefill-r31-b) |
| Agent replay | Read `summary.json` and `requests.jsonl`. Score the last 150 s after 150 s of warmup. Require `valid: true`, zero request errors and no forced-length misses. | 6 / 10 sessions: 524 / 868 tok/s aggregate, median first token 0.11 / 0.17 s. Expect several percent between boots. [Raw results](../bench/results/20261201T212222Z-inkling2-pi-r31) |
| Agent turn | Read `ttft.json`. Each turn needs its context as a cache hit (`cached_tokens` close to the depth) and one output token; compare medians of three. | 0.143 / 0.179 / 0.240 s over 32K / 100K / 200K cached (r30 screen boot O1, no adapter; not run on r31). [Raw results](../bench/results/20261201T150040Z-inkling2-abreplay-r30) |
| Fixed-work replay | Read `summary.json`. Require `valid: true`, `timed_out: false` and zero errors; `work_hash` must be equal across the boots compared. Compare `service_tok_s`. | 10 sessions: 180.3 / 184.7 / 180.4 tok/s of service on r31, 167.9 / 159.8 / 171.6 on r30 (r31 screen, equal `work_hash` on all six boots). [Raw results](../bench/results/20261201T200903Z-inkling2-abreplay-r31fix2) |

The drafter-off line in the decode chart comes from a historical r3/NCCL boot. [Drafter comparison](CONFIGURATION.md#drafter-on-or-off)

## Fidelity

Two dumps of the same 12 prompts can be compared across images or between a prompt alone and under load:

```bash
URL="$URL" python3 bench/fidelity_batch.py runs/fidelity      # alone.json, then loaded.json beside 6 background requests
python3 bench/fidelity_compare.py runs/fidelity/alone.json runs/fidelity/loaded.json
```

The last line printed is the summary (greedy match prefix, KL mean, p99 and max). On 2026-12-01 the alone-versus-loaded KL mean was 0.0086 on r26 and 0.0087 on r28, and r26 alone against r28 alone was 0.0088 ([raw results](../bench/results/20261201T034351Z-inkling2-fidelity-floor)). The r29 screen compared the dumps of `bench/prefill_turn_probe.py` (same 12-prompt format) across boots: r28 against r29 0.0112, two boots of one image 0 ([r29 screen](../bench/results/20261201T105924Z-inkling2-abreplay-r29/summary.json)).

## KV capacity and newcomer

These were not re-measured on r28, r29, r30 or r31. The KV probe used r13, a 1M window and both names. Use the following parameters to match the workload. Read the timestamped `summary.json` and both cohort files. The 8-request cohort reached simultaneous decode, 66% peak KV usage and zero preemptions. Its capacity estimate was about 1.42M live tokens. Eleven of the twelve requests in the other cohort decoded together, so it yielded no full-cohort capacity estimate. [Raw KV results](../bench/results/20261122T200911Z-inkling2-kv-capacity-r13)

```bash
python3 bench/kv_capacity.py bench/inputs/code-corpus.txt runs/kv --url "$URL" \
  --cohorts 8,12 --prompt-tokens 96000 --output-tokens 24576
```

The r13 newcomer run used fair prefill and three trials. A background stream is already decoding when a salted 196,608-token prefill starts. The tool waits two seconds before sending the 1K and 16K newcomers. Read `newcomer-summary.json` for the median newcomer TTFT and the long request's slowdown relative to its solo run. [Raw newcomer results](../bench/results/20261122T200911Z-inkling2-newcomer-r13)

```bash
python3 bench/newcomer.py runs/newcomer --url "$URL" --long 196608 --trials 3
```

The historical r10 KV residency and admission runs used a 262,144-token window, base name only and the Python frontend. The separately archived fair-prefill off/on A/B also used r10 with a 262,144-token window, base name only and the Python frontend. Follow their archives for the different cohorts and controls. [r10 KV](../bench/results/20261122T124729Z-inkling2-kv-capacity), [r10 fair prefill](../bench/results/20261122T092118Z-inkling2-fair-prefill-768)

## Admission diagnostics

Launch with `VLLM_INKLING_CONVPAGE_PROBE=1` and capture the scheduler log from another terminal. Set `URL` to the port you chose for the launch.

```bash
mkdir -p runs/admission
docker logs -f inkling > runs/admission/scheduler.log 2>&1 &
log_pid=$!
python3 bench/kv_probe.py admission bench/inputs/code-corpus.txt runs/admission \
  --url "$URL" --scheduler-log runs/admission/scheduler.log
kill "$log_pid"
```

The log needs the `INKLING_KV_PROBE_CONFIG` entry and the queued and scheduled events for each probe request.

## Quality

Use a client venv with PyPI access. The package versions below come from the reports. The complete venv lock is **TO CONFIRM**.

```bash
python3 -m venv .venv-eval
. .venv-eval/bin/activate
python -m pip install 'tool-eval-bench==3.0.0' 'lm-eval[api]==0.4.12'
```

### Tool-eval

```bash
bash bench/tooleval.sh runs/tooleval
MODEL=inkling-2-mini-ablit bash bench/tooleval.sh runs/tooleval-ablit   # only with ABLIT=1
```

The wrapper sends 69 scenarios (TC-01 to TC-69) in four trials at temperature 1.0 and parallelism 8. Use tool-eval-bench 3.0.0 or later: it sends each tool-calling turn's reasoning back as `reasoning_content`, while 2.1.0 dropped it from the history. Require a completed report with zero request errors. Read `trial_statistics.final_score_mean` in each `tooleval.json`. The served 2026-12-01 configuration scored 87.8 (trial standard deviation 2.5) ([tool-eval](../bench/results/20261201T161235Z-inkling2-tooleval30-r30)); r29, with identical greedy output, 89.5 (1.3) ([r29 tool-eval](../bench/results/20261201T135033Z-inkling2-tooleval30-r29)); the morning's r28 configuration 89.5 (2.4) ([r28 tool-eval](../bench/results/20261201T095102Z-inkling2-tooleval30-r28)). The r14 means with 3.0.0 were 87.5 (trial standard deviation 2.9) for the base name and 82.2 (2.9) for the adapter ([r14 tool-eval](../bench/results/20261123T203803Z-inkling2-tooleval-think-r14)). On the same boot, 2.1.0 gave 82.0 and 78.5, and 2.1.0 with the reasoning echo added (`bench/tooleval_echo.py`, run with the 2.1.0 environment's Python and the same arguments) gave 81.5 and 77.2. The r13 means with 2.1.0 were 83.2 (1.9) and 78.2 (2.2). The earlier Rust frontend comparison is historical r10. [r13 quality](../bench/results/20261122T192343Z-inkling2-quality-r13), [r10 quality](../bench/results/20261122T143310Z-inkling2-quality-rustfe)

### GSM8K

```bash
bash bench/gsm8k.sh runs/gsm8k
MODEL=inkling-2-mini-ablit bash bench/gsm8k.sh runs/gsm8k-ablit   # only with ABLIT=1
```

The wrapper inherits the harness task and pins [`openai/gsm8k` at `740312add88f781978c0658806c59bc2815b9866`](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866). The archived task configuration names `openai/gsm8k` and `main`. Its resolved revision was not recorded by lm-eval. Compare the first 200 test examples with five shots, the same extractors and the 4,096-token budget with `reasoning_effort` set to `none`. Read flexible extraction and strict match from `gsm8k-results.json`. The served 2026-12-01 configuration yielded 94.5% and 67.0% ([quality](../bench/results/20261201T154928Z-inkling2-quality-r30)); r29 94.5% and 69.0% ([r29 quality](../bench/results/20261201T132738Z-inkling2-quality-r29)); r28 the same morning 94.5% and 66.0% ([r28 quality](../bench/results/20261201T091803Z-inkling2-quality-r28)). The r13 base name also yielded 94.5% and 66.0%, and the adapter yielded 96.5% and 73.5%. [r13 quality](../bench/results/20261122T192343Z-inkling2-quality-r13)
