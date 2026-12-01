# Cold prefill, pass b, on the served configuration (image sm120-r29 (r28 + dual-batch overlap with the PCIe all-reduce kept for unsplit steps), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

[`bench/headline_inkling.py`](../../headline_inkling.py) `prefill`. Same boot as `20261201T132738Z-inkling2-*-r29`. Fresh salted prompts, zero cached tokens, one output token; rate = prompt tokens / client TTFT. `prefill-summary.json` is the unit's one-line-per-cell output reformatted as a JSON array (no value changed).
