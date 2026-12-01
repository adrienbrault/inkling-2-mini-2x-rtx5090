# Cold prefill, pass a, on the served configuration (image sm120-r28 (r14 + r26 + r28, split-KV and short prefill flags on), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

[`bench/headline_inkling.py`](../../headline_inkling.py) `prefill`, same boot as the Spec-Bench run: fresh salted prompts, zero cached tokens, one output token; rate = prompt tokens / client TTFT. `prefill-summary.json` is the unit's one-line-per-cell output reformatted as a JSON array (no value changed).
