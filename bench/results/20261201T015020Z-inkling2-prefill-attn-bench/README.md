# Prefill attention kernel bench on one RTX 5090, 2026-12-01

`prefill_attn_bench.py` (`bench.log`, `result.json`): the full-attention layer's prefill kernel at one rank's geometry (12 query / 4 KV heads, head dim 128, fp8 paged KV), 10 trials per variant, image r26. Time per call of today's kernel and the split-KV variant with the bias-free prefix loop (the one r28 serves), for a 2,048-token chunk and a 93-token tail over a cached context:

| cached keys | chunk | today | split-KV + bias-free prefix |
| ---: | ---: | ---: | ---: |
| 8K | 2,048 | 1,282 us | 701 us |
| 8K | 93 | 559 us | 45 us |
| 32K | 2,048 | 4,610 us | 2,284 us |
| 32K | 93 | 2,191 us | 139 us |
| 128K | 2,048 | 18,056 us | 8,692 us |
| 128K | 93 | 9,069 us | 566 us |
| 246K | 2,048 | 34,665 us | 16,554 us |
| 246K | 93 | 17,429 us | 1,076 us |

Today's kernel reaches about 92 TFLOP/s on 2,048-token chunks and about 8.4 TFLOP/s on the 93-token tail, which fills 12 of the GPU's 170 SMs. Split-KV changes the fp32 merge order, so it is not bitwise: about half of the bf16 outputs differ by rounding, with the same distance to an fp32 reference as today's kernel.
