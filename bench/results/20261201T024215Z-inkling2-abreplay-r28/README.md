# Split-KV prefill attention screen, r26 against r28, 2026-12-01

Four boots in the order A R R A on one host: A = image r26 (r14 + four upstream vLLM fixes), R = image r28 (r26 + the split-KV and short prefill kernels) with `VLLM_INKLING_PREFILL_SPLIT=1` and `VLLM_INKLING_PREFILL_SHORT=1`. Every boot was otherwise the then-served configuration, including the abliteration adapter loaded as the second name (`*.server.txt`); every probe and replay request used `inkling-2-mini`. The R boots ran before the Triton cache warm-up existed.

Per boot: `*.greedy.json` (8 lone short prompts at temperature 0 against A1; all identical, below the 8K-key threshold where the split engages), `*.smoke.json` (tool call, image, four sampled outputs; all pass), `*-pi-6.json` / `*-pi-10.json` (agent replay summaries, `bench/inkling_replay.py --preset pi`, 300 s), `*-ttft.json` ([`bench/prefill_turn_probe.py`](../../prefill_turn_probe.py): an about 2.2K-token tool-output turn over a cached 32K / 100K / 200K context, three repetitions each, and cold 32K / 128K prompts, one output token). `screen.log` is the unit log with host-path lines removed.

| | r26 A1 / A2 | r28 R1 / R2 |
| --- | ---: | ---: |
| turn TTFT (median of 3), 2.2K new over 32K cached | 0.193 / 0.193 s | 0.160 / 0.159 s |
| over 100K cached | 0.306 / 0.305 s | 0.200 / 0.201 s |
| over 200K cached | 0.474 / 0.473 s | 0.257 / 0.259 s |
| cold 32K / 128K TTFT | 2.02 / 11.07 s; 2.02 / 11.07 s | 1.88 / 8.92 s; 1.88 / 8.92 s |
| 6 sessions: per-stream decode / aggregate | 207.3 / 510.7; 217.1 / 512.5 tok/s | 235.3 / 529.0; 272.3 / 540.9 tok/s |
| 6 sessions: first token p50 / p90 | 0.160 / 0.708; 0.148 / 0.601 s | 0.110 / 0.421; 0.113 / 0.436 s |
| 10 sessions: per-stream decode / aggregate | 146.2 / 701.9; 144.2 / 691.9 tok/s | 154.5 / 800.6; 156.0 / 858.6 tok/s |
| 10 sessions: first token p50 / p90 | 0.244 / 0.680; 0.222 / 0.813 s | 0.174 / 0.566; 0.159 / 0.492 s |
| drafter acceptance length, 6 / 10 sessions | 3.90, 3.97 / 3.98, 3.85 | 3.81, 4.04 / 3.85, 3.95 |
| replay stalls >= 0.25 s, 10 sessions (count / total) | 0 / 0 s; 0 / 0 s | 3 / 9.9 s; 5 / 20.8 s |

The extra stalls on the R boots are consistent with first-use compiles of the split kernels' variants; the served launcher compiles them before the first boot (`docker/warm_cache.py`). The fidelity dumps of this screen are not archived: their r26-against-r28 comparison is reproduced exactly by [`20261201T034351Z-inkling2-fidelity-floor`](../20261201T034351Z-inkling2-fidelity-floor).
