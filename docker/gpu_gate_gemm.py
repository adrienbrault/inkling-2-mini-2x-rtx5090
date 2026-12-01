#!/usr/bin/env python3
"""In the patched serving image, run with exactly one desktop RTX 5090 visible."""

import math
import os
import signal
import statistics
import sys
import time
from functools import partial


SEEDS = (20261121, 20261122, 20261123, 20261124)
TRIAL_ROUNDS = 3
L2_BYTES = 96 << 20
MIN_CALLS = 24
SAMPLES = 3
REPLAYS = 3
BUDGET_SECONDS = 14 * 60

# Retain the original scale pairs and near-cancellation cases, then add
# post-norm outliers, boundary cancellation, and BF16 midpoint probes.
TRIALS = (
    ("normal", 1.0, 0.02), ("normal", 1.0, 1.0),
    ("normal", 0.125, 0.04), ("normal", 0.015625, 0.002),
    ("normal", 8.0, 0.125), ("normal", 32.0, 0.5),
    ("normal", 0.5, 4.0), ("normal", 4.0, 0.005),
    ("normal", 0.03125, 16.0), ("normal", 2.0, 0.25),
    ("cancel", 1.0, 0.25), ("cancel", 16.0, 0.03125),
    ("outlier", 30., 0.02), ("outlier", 100., 0.04),
    ("boundary", 128, 0.02), ("boundary", 1024, 0.02),
    ("midpoint", 1.0, 0.02),
)
TRIAL_COUNT = len(SEEDS) * TRIAL_ROUNDS * len(TRIALS)


def signs(randn, size, dtype):
    return (randn((size,), dtype) >= 0).to(dtype) * 2 - 1


def trial_inputs(torch, randn, m, n, k, trial, with_bias):
    kind, x_param, sw = trial
    bf16, fp32 = torch.bfloat16, torch.float32
    if kind == "cancel":
        a = randn((m, k // 2), fp32)
        noise = randn(a.shape, fp32) * (2 ** -8)
        half = randn((n, k // 2), bf16) * sw
        x = (torch.cat((a, -a + noise), dim=1) * x_param).to(bf16)
        w = torch.cat((half, half), dim=1)
    elif kind == "outlier":
        # Unit-variance Gaussian background with 30-100x channels, then
        # normalize the whole row as in a post-RMSNorm activation.
        x = randn((m, k), fp32)
        for channel, scale in zip((k // 8, k // 3, 3 * k // 4), (30., x_param, 100.)):
            x[:, channel] = signs(randn, m, fp32) * scale
        x = (x / x.square().mean(dim=1, keepdim=True).sqrt()).to(bf16)
        w = randn((n, k), bf16) * sw
    elif kind in ("boundary", "midpoint"):
        x = torch.zeros((m, k), dtype=bf16, device="cuda")
        w = torch.zeros((n, k), dtype=bf16, device="cuda")
        if kind == "boundary":
            boundary = min(x_param, k - 64)
            row_signs = signs(randn, m, bf16)
            col_signs = signs(randn, n, bf16)
            # The review's signed products (2**25, -2**25, 1) split across K.
            x[:, boundary - 1] = 4096 * row_signs
            x[:, boundary] = -4096 * row_signs
            x[:, boundary + 1] = row_signs
            w[:, boundary - 1] = w[:, boundary] = 8192 * col_signs
            w[:, boundary + 1] = col_signs
        else:
            x[:, :3] = signs(randn, m, bf16)[:, None]
            # Exercise even and odd mantissas, both midpoint ties and their
            # immediate perturbations on either side.
            w[:, 0] = 1
            w[::2, 0] = 1 + 2 ** -7
            w[:, 1] = 2 ** -8
            w[1::3, 2] = 2 ** -16
            w[2::3, 2] = -(2 ** -16)
    else:
        x = (randn((m, k), fp32) * x_param).to(bf16)
        w = randn((n, k), bf16) * sw
    bias = randn((n,), bf16) * sw if with_bias else None
    return x, w, bias


def timing_bank(randn, bf16, n, k, with_bias):
    copies = max(2, math.ceil(2 * L2_BYTES / (2 * n * k)))
    calls = copies * math.ceil(MIN_CALLS / copies)
    # Give every weight its own zero-offset storage. Unbinding a 3-D bank
    # would make all weights after the first ineligible for the ordered tile.
    operands = tuple(
        (randn((n, k), bf16), randn((n,), bf16) if with_bias else None)
        for _ in range(copies)
    )
    return operands, calls


def mismatch(torch, a, b):
    if a.shape != b.shape or a.dtype != torch.bfloat16 or b.dtype != a.dtype:
        raise RuntimeError("unexpected comparison output shape or dtype")
    bits_a, bits_b = a.view(torch.int16), b.view(torch.int16)
    invalid_or_different = (bits_a != bits_b) | ~torch.isfinite(a) | ~torch.isfinite(b)
    return invalid_or_different.count_nonzero()


def capture(torch, stream, fn, x, operands, calls):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for w, b in operands[:2]:
            fn(x, w, b)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for i in range(calls):
            w, b = operands[i % len(operands)]
            output = fn(x, w, b)
    return graph, output


def measure_graphs(torch, base, candidate, x, next_x, operands, calls):
    stream = torch.cuda.Stream()
    base_graph, base_last = capture(torch, stream, base, x, operands, calls)
    new_graph, new_last = capture(torch, stream, candidate, x, operands, calls)
    replay_mismatches = 0
    for inputs in (x, next_x):
        if inputs is not x:
            x.copy_(inputs)
        base_graph.replay()
        new_graph.replay()
        replay_mismatches += mismatch(torch, base_last, new_last).item()

    # Rotate each arm through the same bank and alternate the order of samples.
    samples = ([], [])
    graphs = (base_graph, new_graph)
    for sample in range(SAMPLES):
        for arm in (sample % 2, 1 - sample % 2):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(REPLAYS):
                graphs[arm].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) * 1000 / (REPLAYS * calls))
    return statistics.median(samples[0]), statistics.median(samples[1]), replay_mismatches


def run_site(torch, seeded_randn, name, rows, n, k, baseline, candidate, check_dispatch,
             with_bias=False):
    timing_randn = seeded_randn(SEEDS[0] - 1)
    operands, calls = timing_bank(timing_randn, torch.bfloat16, n, k, with_bias)
    required_failures = speed_losses = required_cases = 0
    for m in rows:
        timing_x = timing_randn((m, k), torch.bfloat16)
        next_x = timing_randn((m, k), torch.bfloat16)
        w, bias = operands[0]
        required = check_dispatch(timing_x, w, bias)
        trial_misses = []
        for seed in SEEDS:
            randn = seeded_randn(seed)
            for trial in TRIALS * TRIAL_ROUNDS:
                x, w, bias = trial_inputs(torch, randn, m, n, k, trial, with_bias)
                trial_misses.append(mismatch(torch, baseline(x, w, bias), candidate(x, w, bias)))
        counts = torch.stack(trial_misses).tolist()
        matching = counts.count(0)
        base_us, new_us, graph_misses = measure_graphs(
            torch, baseline, candidate, timing_x, next_x, operands, calls,
        )
        exact = matching == TRIAL_COUNT and graph_misses == 0
        if required:
            required_cases += 1
            required_failures += int(not exact)
            speed_losses += int(new_us >= base_us)
        print(f"{name:16} {m:3d} {'yes' if required else 'probe':>6}"
              f" {matching:3d}/{TRIAL_COUNT:<3d} {sum(counts):12d} {graph_misses:12d}"
              f" {base_us:10.3f} {new_us:10.3f} {base_us - new_us:+10.3f}", flush=True)
        if matching != TRIAL_COUNT:
            first_miss = next(i for i, count in enumerate(counts) if count)
            seed_index, trial_index = divmod(first_miss, len(TRIALS) * TRIAL_ROUNDS)
            print(f"  first diff seed={SEEDS[seed_index]} trial={trial_index}"
                  f" input={TRIALS[trial_index % len(TRIALS)]}"
                  f" elements={counts[first_miss]}", flush=True)
    return required_cases, required_failures, speed_losses


def report(label, results, expected):
    tested, failed, speed_losses = map(sum, zip(*results))
    if tested != expected:
        raise RuntimeError(f"incomplete {label} route matrix: {tested}/{expected} required pairs")
    print(f"{label} {'FAIL' if failed else 'PASS'} bitwise={tested - failed}/{tested}"
          f" routed_speed_losses={speed_losses}", flush=True)
    return failed


def run():
    import torch
    import triton

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device from the serving image.")
    name = torch.cuda.get_device_name()
    if torch.cuda.get_device_capability() != (12, 0) or "RTX 5090" not in name or "Laptop" in name:
        raise RuntimeError(f"Expected an RTX 5090 (SM120), found {name}.")

    from vllm.models.inkling2.nvidia.ops.linear import linear
    from vllm.models.inkling2.nvidia.ops.ordered_gemm import (
        ROUTES, SHADOW, ordered_config, ordered_linear,
    )

    if SHADOW:
        raise RuntimeError("Unset VLLM_INKLING_ORDERED_GEMM for the standalone gate.")
    print(f"{name} torch={torch.__version__} cuda={torch.version.cuda} triton={triton.__version__}"
          f" seeds={SEEDS} trials_per_cell={TRIAL_COUNT} L2={L2_BYTES >> 20}MiB"
          f" bf16_reduced={torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}"
          f" cublas_workspace={os.environ.get('CUBLAS_WORKSPACE_CONFIG', 'default')}",
          flush=True)
    print("site               M routed   exact    trial diff   graph diff     r14 us   triton us    save us",
          flush=True)

    def seeded_randn(seed):
        rng = torch.Generator(device="cuda").manual_seed(seed)

        def randn(shape, dtype):
            return torch.randn(shape, dtype=dtype, device="cuda", generator=rng)

        return randn

    def baseline_linear(x, weight, _):
        return linear(x, weight)

    def candidate_linear(site, x, weight, _):
        check_ordered(site, x, weight, None)
        return ordered_linear(site, x, weight)

    def check_ordered(site, x, weight, _):
        if ordered_config(site, x, weight) is None:
            raise RuntimeError(f"{site} M={x.shape[0]} unexpectedly fell back")
        return True

    with torch.inference_mode():
        ordered_results = [
            run_site(torch, seeded_randn, site, range(first_m, 65), n, k, baseline_linear,
                     partial(candidate_linear, site), partial(check_ordered, site))
            for site, (n, k, first_m) in ROUTES.items()
        ]
        ordered_failed = report("ORDERED", ordered_results, expected=226)
    return ordered_failed


def timed_out(_signum, _frame):
    raise TimeoutError(f"exceeded the {BUDGET_SECONDS // 60}-minute gate budget")


def main():
    start = time.monotonic()
    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(BUDGET_SECONDS)
    try:
        failed = run()
    except Exception as exc:
        print(f"FAIL {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        signal.alarm(0)
    print(f"elapsed={time.monotonic() - start:.1f}s", flush=True)
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
