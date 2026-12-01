# Agent replay on the served configuration (image sm120-r30 (r29 + the ordered BF16 GEMM tile, bit-identical to cuBLAS), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

`bench/inkling_replay.py --preset pi --slots N --warmup 150 --duration 300` on `inkling-2-mini`. Same boot as `20261201T154928Z-inkling2-*-r30`. Coding-agent sessions whose prompts grow with every tool call (mostly prefix-cached), temperature 1.0; requests submitted in a 150 s window after a 150 s warmup are scored. Time-window replays vary from boot to boot by several percent; the same-session fixed-work comparison is in `20261201T150040Z-inkling2-abreplay-r30`.

| Sessions | aggregate decode | per stream | first token p50 / p90 | drafter acceptance length | stalls >= 0.25 s (total) | errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 514 tok/s | 240 tok/s | 0.10 / 0.44 s | 3.70 | 0 (0 s) | 0 |
| 10 | 861 tok/s | 166 tok/s | 0.17 / 0.62 s | 3.94 | 2 (2.65 s) | 0 |

`pi-6.json` and `pi-10.json` hold the summaries; per-request records are not published.
