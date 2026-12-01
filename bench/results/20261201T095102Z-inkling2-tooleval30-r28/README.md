# Tool calling on the served configuration (image sm120-r28 (r14 + r26 + r28, split-KV and short prefill flags on), 1M window, inkling-2-mini only (no adapter)), 2026-12-01

A separate boot of the served defaults. [`bench/tooleval.sh`](../../tooleval.sh) with tool-eval-bench 3.0.0, which sends each tool-calling turn's reasoning back as `reasoning_content`: 69 scenarios, 4 trials, temperature 1.0, 8 in parallel. Trial mean 89.5 (sd 2.4), median 90.5. The report has its local `report_path` removed; `models.json` shows the one served name.
