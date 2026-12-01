# Ordered GEMM gate on one RTX 5090, 2026-12-01

[`docker/gpu_gate_gemm.py`](../../../docker/gpu_gate_gemm.py) in the r30 image (`sha256:18d07785...`), one card visible: for each routed site and every M from its first routed row to 64 (226 cells), 204 trials (4 seeds x 3 rounds x 17 operand cases, including outlier rows, near-cancellation and BF16 rounding midpoints) compare the ordered tile with the day-0 `linear` (cuBLAS) bit for bit, eager and in a CUDA graph, and time both. Result: `ORDERED PASS bitwise=226/226 routed_speed_losses=0` (`gemm-gate.txt`; `r14 us` is the day-0 path's time).
