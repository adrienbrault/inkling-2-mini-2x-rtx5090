# Upstream-fixes gate, r14 against r26, 2026-11-30

Four boots in the order A U U A: A = image r14 (then served), U = image r26 (r14 + vllm#70246, #69452, #69288 and #61087), both in the then-served configuration with the abliteration adapter loaded as a second name (`*.server.txt`).

| boot | 6 sessions per stream / aggregate / acceptance | 10 sessions per stream / aggregate / acceptance | Spec-Bench 1 stream median / 8 streams aggregate |
| --- | ---: | ---: | ---: |
| A1 | 219.7 / 525.6 / 3.90 | 148.1 / 732.8 / 4.12 | 378.3 / 1,553 tok/s |
| U1 | 219.0 / 553.6 / 3.97 | 144.2 / 717.0 / 4.05 | 378.1 / 1,572 tok/s |
| U2 | 206.1 / 516.2 / 3.86 | 144.7 / 697.4 / 3.84 | 378.0 / 1,560 tok/s |
| A2 | 194.1 / 500.1 / 3.59 | 139.3 / 692.9 / 3.84 | 375.5 / 1,578 tok/s |

Greedy (11 prompts, 3 of them long multi-chunk) and seeded temperature-1 outputs matched A1 on every boot (`*.greedy.json`, `*.seeded.json`); smoke checks passed. The difference between the arms is within the spread between same-image boots (A1 / A2). `screen.log` is the unit log with host-path lines removed. The upstream short-conv test is in [`20261130T224907Z-inkling2-r26-test`](../20261130T224907Z-inkling2-r26-test).
