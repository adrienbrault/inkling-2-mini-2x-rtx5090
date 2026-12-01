# Cold prefill, pass b, on the served configuration (image sm120-r31 (r29 + verify-shard + the ordered GEMM; `VLLM_INKLING_VERIFY_SHARD=1`), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

[`bench/headline_inkling.py`](../../headline_inkling.py) `prefill`. Same boot as `20261201T212222Z-inkling2-*-r31`. Fresh salted prompts, zero cached tokens, one output token; rate = prompt tokens / client TTFT. `prefill-summary.json` is the unit's one-line-per-cell output reformatted as a JSON array (no value changed).
