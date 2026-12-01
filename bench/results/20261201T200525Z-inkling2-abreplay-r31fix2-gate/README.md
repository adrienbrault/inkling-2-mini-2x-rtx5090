# Verify-shard gate and identity boot, 2026-12-01

A1: the r30 served defaults (image `sha256:18d07785...`). V1: the r31 image (`sha256:39141b3a...`) with `VLLM_INKLING_VERIFY_SHARD=1`, otherwise the same flags; both boots add `--cudagraph-metrics` so that the counters record steps run after a full CUDA-graph replay. The measurement host labelled the image r31fix2 (the second fix round of the module); its live-smoke output labels the verifier "r20", the round that first wrote it.

- `V1.gate.txt`: [`docker/gpu_gate_verify_shard.py`](../../../docker/gpu_gate_verify_shard.py), run with `torchrun --standalone --nproc-per-node=2` inside the running V1 container. 25 parity cases of 20 trials each and the lifecycle checks pass: tokens, accept counts and every FP32 tile plane equal to the dense sampler's bit for bit. The `exchange_ms_p50` and `sent_bytes_p50` lines time the dense and packet exchanges per rank.
- `*.live.txt`: live-traffic smoke (8 requests each at T 0 and T 1, one at a time and 8 at once). V1's verify-shard counters: packet path on 668 steps, dense exchange on 68 (share 0.908), 562 of them after a full CUDA-graph replay. Per-request token records are not published.
- `*.greedy.json` (8 short and 3 long prompts, temperature 0) and `*.seeded.json` (11 prompts, temperature 1, fixed seeds), each request sent alone: V1 identical to A1 on all 11 of each. `*.smoke.json`: tool call, image and T 0.8 generations pass on both boots.
- `*.server.txt`: image id, arguments and VLLM_/NCCL_ environment; `screen.log`: the run's log with host lines and paths removed.
