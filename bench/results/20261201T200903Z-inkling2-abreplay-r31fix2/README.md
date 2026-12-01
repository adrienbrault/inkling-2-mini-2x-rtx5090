# r31 screen: verify-shard against the r30 served defaults, 2026-12-01

Boots in the order A V V A A V, one session, no adapter. A: the r30 served defaults (image `sha256:18d07785...`). V: the r31 image (`sha256:39141b3a...`) with `VLLM_INKLING_VERIFY_SHARD=1`, otherwise the same flags, the configuration served since (`*.server.txt`). Per boot: Spec-Bench at 8 streams (`bench/specbench.sh`; the summary line is in `screen.log` and `summary.json`, the drafter counters in `*.specbench-counters.txt`; per-request files were not kept), then the fixed-work replay at 10 sessions (`bench/inkling_replay.py OUT --preset pi --slots 10 --fixed-work --fixed-warm-turns 3 --fixed-scored-turns 20 --duration 900 --grace 60`; the same requests on every boot, equal `work_hash`; `service_tok_s` is the scored tokens over the summed request service time) and the 8 short greedy prompts (`*.greedy.json`, temperature 0), identical on all six boots.

| boot | image | fixed-work service tok/s | Spec-Bench c8 aggregate tok/s | Spec-Bench c8 per-stream median tok/s |
| --- | --- | ---: | ---: | ---: |
| A1 | r30 | 167.85 | 1,611.8 | 187.7 |
| V1 | r31 | 180.3 | 1,646.8 | 190.3 |
| V2 | r31 | 184.66 | 1,673.8 | 192.8 |
| A2 | r30 | 159.82 | 1,616.3 | 190.7 |
| A3 | r30 | 171.59 | 1,601.8 | 187.0 |
| V3 | r31 | 180.42 | 1,677.2 | 194.1 |

Means: fixed-work 166.42 to 181.79 (+9.2 %), Spec-Bench aggregate 1,610.0 to 1,665.9 (+3.5 %). Every V boot is above every A boot on both.
