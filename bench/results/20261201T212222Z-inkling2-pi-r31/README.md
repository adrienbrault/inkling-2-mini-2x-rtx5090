# Agent replay on the served configuration (image sm120-r31 (r29 + verify-shard + the ordered GEMM; `VLLM_INKLING_VERIFY_SHARD=1`), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

`bench/inkling_replay.py --preset pi --slots N --warmup 150 --duration 300` on `inkling-2-mini`. Same boot as `20261201T212222Z-inkling2-*-r31`. Coding-agent sessions whose prompts grow with every tool call (mostly prefix-cached), temperature 1.0; requests submitted in a 150 s window after a 150 s warmup are scored. Time-window replays vary from boot to boot by several percent; the same-session fixed-work comparison is in `20261201T200903Z-inkling2-abreplay-r31fix2`.

| Sessions | aggregate decode | per stream | first token p50 / p90 | drafter acceptance length | stalls >= 0.25 s (total) | errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 524 tok/s | 247 tok/s | 0.11 / 0.46 s | 3.73 | 0 (0 s) | 0 |
| 10 | 868 tok/s | 174 tok/s | 0.17 / 0.87 s | 4.16 | 0 (0 s) | 0 |

`pi-6.json` and `pi-10.json` hold the summaries; per-request records are not published.
