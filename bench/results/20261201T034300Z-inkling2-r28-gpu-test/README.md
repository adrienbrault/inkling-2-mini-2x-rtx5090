# GPU exactness test of the split-KV and short prefill kernels, 2026-12-01

`test_prefill_split_gpu.py` in image r28 on one RTX 5090 (it also needs the r26 `attention.py` sources beside it, not archived here). It runs the image's real attention layer on fixed inputs: 15 cases (2,048-token chunks over 8K / 32K / 128K / 246K cached keys, 93-token tails, 768 tokens over 128K, multi-request, mixed decode and prefill, padded batches), 3 trials each.

Result: 45 of 45 case-trials pass (`test.log`, `gpu-result.json`). With both flags off the output is bitwise equal to r26; SHORT is bitwise equal to off; SPLIT stays within one bf16 row-ulp of today's kernel on every prefill row (about 50 % of bf16 outputs differ in the last bit), and in the kernel-level check its merged log-sum-exp is within 4.3e-6 of r26's fp32 result (a missing or doubled 64-key block would move it by at least 2.5e-4).
