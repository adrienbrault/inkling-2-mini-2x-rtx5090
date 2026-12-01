# Spec-Bench on the served configuration (image sm120-r29 (r28 + dual-batch overlap with the PCIe all-reduce kept for unsplit steps), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

Same boot as `20261201T132738Z-inkling2-*-r29`. Driver [`bench/specbench.sh`](../../specbench.sh), summary [`bench/specbench_summary.py`](../../specbench_summary.py). The measurement host named this directory `20261201T132820Z-inkling2-specbench-served-r10` (the driver's default label); it is the r29 boot, as `server.txt` shows (image `sha256:06e9a786...`, `--enable-dbo`).
