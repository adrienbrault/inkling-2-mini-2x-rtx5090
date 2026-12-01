# Spec-Bench on the served configuration (image sm120-r31 (r29 + verify-shard + the ordered GEMM; `VLLM_INKLING_VERIFY_SHARD=1`), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

Same boot as `20261201T212222Z-inkling2-*-r31`. Driver [`bench/specbench.sh`](../../specbench.sh), summary [`bench/specbench_summary.py`](../../specbench_summary.py). The measurement host named this directory `20261201T212309Z-inkling2-specbench-served-r10` (the driver's default label); it is the r31 boot, as `server.txt` shows (image `sha256:39141b3a...`, `VLLM_INKLING_VERIFY_SHARD=1`).
