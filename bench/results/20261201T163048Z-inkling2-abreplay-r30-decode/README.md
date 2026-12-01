# r30 decode check: ordered GEMM off against on, fixed-work agent replay, 2026-12-01

Six boots of the served r30 image (`sha256:18d07785...`) in the order F O O F F O, one session, no adapter. F: `VLLM_INKLING_ORDERED_GEMM=0` (every projection on cuBLAS, the r29 behaviour); O: `VLLM_INKLING_ORDERED_GEMM=1`, the served default (`*.server.txt`). Each boot ran only the fixed-work replay at 10 sessions (`bench/inkling_replay.py OUT --preset pi --slots 10 --fixed-work --fixed-warm-turns 3 --fixed-scored-turns 20 --duration 900 --grace 60`; the same request plan on every boot, equal `work_hash`) and the 8 short greedy prompts, whose outputs were identical on all six boots.

| boot | ordered GEMM | service tok/s | per-stream decode | requests decoding per step (mean) |
| --- | ---: | ---: | ---: | ---: |
| F1 | off | 164.98 | 187.3 | 3.72 |
| O1 | on | 167.86 | 184.0 | 3.65 |
| O2 | on | 168.47 | 183.2 | 3.68 |
| F2 | off | 141.43 | 165.3 | 3.81 |
| F3 | off | 164.6 | 189.5 | 3.54 |
| O3 | on | 174.59 | 191.1 | 3.61 |

Every on boot is above every off boot. Means: off 157.0, on 170.31 tok/s of service (+8.5 %); without F2, a slow boot (141.4), the off mean is 164.8 and the change +3.4 %. With about 4 requests decoding per step (about 30 verify rows), the routed 17-to-64-row projections are in use. This check supersedes the two-boot comparison in `20261201T150040Z-inkling2-abreplay-r30` (-4.0 %, inside the spread between boots). `summary.json` collects the per-boot figures; per-request records are not published.
