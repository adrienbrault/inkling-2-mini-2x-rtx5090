# Quality on the served configuration (image sm120-r28 (r14 + r26 + r28, split-KV and short prefill flags on), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

Same boot as `20261201T091901Z-inkling2-specbench-served-r28`. [`bench/gsm8k.sh`](../../gsm8k.sh): lm-eval 0.4.12, 5-shot, 200 problems, `reasoning_effort` none: flexible extract 94.5 % (se 1.6), strict match 66.0 %.

`smoke.json`: tool call, image input and four sampled generations at T 0.8, all pass. The unit also ran one tool-eval-bench 2.1.0 trial; it is not archived here because the published tool-calling row is tool-eval-bench 3.0.0 over four trials (`20261201T095102Z-inkling2-tooleval30-r28`).
