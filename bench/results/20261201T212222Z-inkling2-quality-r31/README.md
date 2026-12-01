# Quality on the served configuration (image sm120-r31 (r29 + verify-shard + the ordered GEMM; `VLLM_INKLING_VERIFY_SHARD=1`), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

Same boot as `20261201T212222Z-inkling2-*-r31`. [`bench/gsm8k.sh`](../../gsm8k.sh): lm-eval 0.4.12, 5-shot, 200 problems, `reasoning_effort` none: flexible extract 94.5 % (se 1.6), strict match 68.0 %.

`smoke.json`: tool call, image input and four sampled generations at T 0.8, all pass. The published tool-calling row is tool-eval-bench 3.0.0 over four trials (`20261201T214450Z-inkling2-tooleval30-r31`).
