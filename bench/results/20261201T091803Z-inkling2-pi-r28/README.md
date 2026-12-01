# Agent replay on the served configuration (image sm120-r28 (r14 + r26 + r28, split-KV and short prefill flags on), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

`bench/inkling_replay.py --preset pi --slots N --warmup 150 --duration 300` on `inkling-2-mini`, same boot as `20261201T091901Z-inkling2-specbench-served-r28`. Coding-agent sessions whose prompts grow with every tool call (mostly prefix-cached), temperature 1.0; requests submitted in a 150 s window after a 150 s warmup are scored.

| Sessions | aggregate decode | per stream | first token p50 / p90 | drafter acceptance length | errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 513 tok/s | 243 tok/s | 0.11 / 0.50 s | 3.81 | 0 |
| 10 | 833 tok/s | 154 tok/s | 0.16 / 0.48 s | 3.80 | 0 |

`pi-6.json` and `pi-10.json` hold the summaries; per-request records are not published.
