# Spec-Bench on the served configuration (image sm120-r30 (r29 + the ordered BF16 GEMM tile, bit-identical to cuBLAS), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

Same boot as `20261201T154928Z-inkling2-*-r30`. Driver [`bench/specbench.sh`](../../specbench.sh), summary [`bench/specbench_summary.py`](../../specbench_summary.py). The measurement host named this directory `20261201T155025Z-inkling2-specbench-served-r10` (the driver's default label); it is the r30 boot, as `server.txt` shows (image `sha256:18d07785...`, `VLLM_INKLING_ORDERED_GEMM=1`).
