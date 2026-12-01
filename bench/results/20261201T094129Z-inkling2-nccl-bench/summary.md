# Inkling-2-Mini TP2 all-reduce bench

status: {'default.rank0': 'timeout', 'proto_simple.rank0': 0, 'proto_ll.rank0': 0, 'ch2.rank0': 0, 'ch4.rank0': 0, 'ch8.rank0': 0, 'ch16.rank0': 0, 'buff8m.rank0': 0, 'ce_memcpy.rank0': 0}

device NVIDIA GeForce RTX 5090, torch 2.14.0+cu130, NCCL 2.31.2, backend vllm-pynccl

## A. all-reduce us (busbw GB/s); bitwise mismatches vs fp32-add-round in []

| variant | 93 tok | 768 tok | 1024 tok | 2048 tok | 4096 tok |
|---|---|---|---|---|---|
| default | 33 (12.9) [0] | 161 (21.9) [0] | 211 (22.4) [0] | 413 (22.9) [0] | 811 (23.3) [0] |
| proto_simple | 33 (12.9) [0] | 161 (22.0) [0] | 211 (22.4) [0] | 412 (22.9) [0] | 810 (23.3) [0] |
| proto_ll | 41 (10.4) [0] | 284 (12.5) [0] | 376 (12.6) [0] | 744 (12.7) [0] | 1481 (12.7) [0] |
| ch2 | 34 (12.5) [0] | 162 (21.9) [0] | 211 (22.3) [0] | 413 (22.9) [0] | 811 (23.3) [0] |
| ch4 | 33 (12.8) [0] | 163 (21.8) [0] | 212 (22.3) [0] | 411 (23.0) [0] | 808 (23.4) [0] |
| ch8 | 31 (13.7) [0] | 155 (22.9) [0] | 204 (23.2) [0] | 396 (23.8) [0] | 777 (24.3) [0] |
| ch16 | 32 (13.6) [0] | 152 (23.3) [0] | 199 (23.8) [0] | 388 (24.3) [0] | 763 (24.7) [0] |
| buff8m | 34 (12.5) [0] | 161 (22.0) [0] | 211 (22.4) [0] | 411 (23.0) [0] | 813 (23.2) [0] |
| ce_memcpy | 56 (7.7) [0] | 177 (20.0) [0] | 220 (21.4) [0] | 420 (22.5) [0] | 774 (24.4) [0] |

## D1. concurrency_nccl (default)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 310 | 416 | 486 | 0.77 | 451 | 398 |
| oproj_chain/lo | 310 | 415 | 468 | 0.83 | 451 | 316 |
| long_cta_k16384/hi | 5 | 416 | 466 | -9.83 | 450 | 56 |
| long_cta_k16384/lo | 5 | 415 | 477 | -12.34 | 456 | 73 |

## D1. concurrency_fi (default)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 289 | 374 | 436 | 0.78 | 413 | 396 |
| oproj_chain/lo | 289 | 373 | 463 | 0.69 | 411 | 329 |
| long_cta_k16384/hi | 10 | 372 | 425 | -4.37 | 402 | 78 |
| long_cta_k16384/lo | 10 | 372 | 424 | -4.33 | 407 | 73 |

## D1. concurrency_nccl (proto_simple)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 298 | 415 | 482 | 0.77 | 460 | 339 |
| oproj_chain/lo | 298 | 414 | 490 | 0.75 | 460 | 386 |
| long_cta_k16384/hi | 8 | 416 | 477 | -7.07 | 460 | 55 |
| long_cta_k16384/lo | 8 | 413 | 479 | -7.74 | 468 | 48 |

## D1. concurrency_nccl (proto_ll)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 463 | 746 | 822 | 0.84 | 801 | 512 |
| oproj_chain/lo | 463 | 746 | 820 | 0.84 | 794 | 527 |
| long_cta_k16384/hi | 6 | 746 | 865 | -17.86 | 848 | 78 |
| long_cta_k16384/lo | 6 | 749 | 858 | -16.20 | 835 | 69 |

## D1. concurrency_nccl (ch2)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 231 | 415 | 496 | 0.65 | 461 | 330 |
| oproj_chain/lo | 231 | 418 | 492 | 0.68 | 465 | 324 |
| long_cta_k16384/hi | 10 | 417 | 471 | -4.63 | 454 | 70 |
| long_cta_k16384/lo | 10 | 414 | 483 | -6.27 | 460 | 93 |

## D1. concurrency_nccl (ch4)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 319 | 412 | 461 | 0.85 | 444 | 400 |
| oproj_chain/lo | 319 | 414 | 470 | 0.82 | 448 | 390 |
| long_cta_k16384/hi | 9 | 413 | 471 | -5.34 | 448 | 86 |
| long_cta_k16384/lo | 9 | 413 | 479 | -6.20 | 458 | 87 |

## D1. concurrency_nccl (ch8)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 345 | 398 | 474 | 0.78 | 444 | 446 |
| oproj_chain/lo | 345 | 398 | 465 | 0.81 | 438 | 438 |
| long_cta_k16384/hi | 11 | 398 | 448 | -3.35 | 427 | 76 |
| long_cta_k16384/lo | 11 | 398 | 445 | -3.07 | 427 | 69 |

## D1. concurrency_nccl (ch16)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 242 | 389 | 463 | 0.70 | 431 | 274 |
| oproj_chain/lo | 242 | 390 | 451 | 0.75 | 432 | 323 |
| long_cta_k16384/hi | 8 | 389 | 438 | -5.32 | 416 | 79 |
| long_cta_k16384/lo | 8 | 388 | 447 | -6.69 | 425 | 87 |

## D1. concurrency_nccl (buff8m)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 232 | 416 | 479 | 0.73 | 448 | 292 |
| oproj_chain/lo | 232 | 413 | 474 | 0.74 | 448 | 298 |
| long_cta_k16384/hi | 8 | 413 | 483 | -8.21 | 454 | 86 |
| long_cta_k16384/lo | 8 | 414 | 477 | -7.33 | 460 | 69 |

## D1. concurrency_nccl (ce_memcpy)

| probe | gemm us | ar us | both us | overlap eff | ar conc us | gemm conc us |
|---|---|---|---|---|---|---|
| oproj_chain/hi | 431 | 427 | 526 | 0.78 | 478 | 440 |
| oproj_chain/lo | 431 | 422 | 521 | 0.79 | 494 | 512 |
| long_cta_k16384/hi | 9 | 426 | 490 | -6.28 | 473 | 87 |
| long_cta_k16384/lo | 9 | 422 | 486 | -6.22 | 467 | 84 |
