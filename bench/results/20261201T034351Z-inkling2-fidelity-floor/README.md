# Fidelity of split-KV prefill against the batch-composition floor, 2026-12-01

One boot of image r26 and one of image r28 with both prefill flags, each otherwise the then-served configuration (abliteration adapter loaded as a second name; the prompts use `inkling-2-mini`). [`bench/fidelity_batch.py`](../../fidelity_batch.py) sends 12 fixed prompts (code at 4K to 150K tokens plus a question; greedy, 64 output tokens, top-20 logprobs at every position) alone, then again while 6 background requests decode code continuations at temperature 1.0. [`bench/fidelity_compare.py`](../../fidelity_compare.py) compares two dumps: greedy tokens matching before the first divergence, and KL between the top-20 distributions over the shared positions.

| comparison | greedy match prefix (mean, of 64) | prompts fully matching | KL mean | KL p99 | KL max | positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r26 alone vs r26 under load (batch composition) | 25.8 | 0 / 12 | 0.0086 | 0.061 | 0.395 | 321 |
| r28 alone vs r28 under load | 34.8 | 0 / 12 | 0.0087 | 0.081 | 0.097 | 430 |
| r26 alone vs r28 alone (the split-KV change) | 31.1 | 3 / 12 | 0.0088 | 0.091 | 0.146 | 382 |

`summary.json` holds these rows; `r26-alone.json`, `r26-loaded.json`, `r28-alone.json` and `r28-loaded.json` the dumps. In the A R R A screen two boots of the same image produced identical dumps (KL 0, 12 / 12), so the r26-against-r28 difference is a fixed rounding change, and the screen's comparison gave the same figures as the third row.
