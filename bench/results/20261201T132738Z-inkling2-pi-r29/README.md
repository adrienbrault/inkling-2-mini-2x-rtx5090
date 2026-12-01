# Agent replay on the served configuration (image sm120-r29 (r28 + dual-batch overlap with the PCIe all-reduce kept for unsplit steps), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

`bench/inkling_replay.py --preset pi --slots N --warmup 150 --duration 300` on `inkling-2-mini`. Same boot as `20261201T132738Z-inkling2-*-r29`. Coding-agent sessions whose prompts grow with every tool call (mostly prefix-cached), temperature 1.0; requests submitted in a 150 s window after a 150 s warmup are scored. Time-window replays vary from boot to boot by several percent; the same-session fixed-work comparison is in `20261201T105924Z-inkling2-abreplay-r29`.

| Sessions | aggregate decode | per stream | first token p50 / p90 | drafter acceptance length | stalls >= 0.25 s (total) | errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 522 tok/s | 226 tok/s | 0.13 / 0.45 s | 3.73 | 1 (1.51 s) | 0 |
| 10 | 892 tok/s | 158 tok/s | 0.17 / 0.56 s | 4.11 | 3 (15.24 s) | 0 |

`pi-6.json` and `pi-10.json` hold the summaries; per-request records are not published.
