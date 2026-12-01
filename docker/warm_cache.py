#!/usr/bin/env python3
"""Pre-compile every Triton variant the r28 prefill flags can launch in serving, into the mounted Triton cache.

  python3 /overlay/warm_cache.py      # in the r28 image, ONE GPU, TRITON_CACHE_DIR = the serving mount; exit 1 on any failure
  python3 warm_cache.py --list        # CPU, stdlib only: print the variant list

Serving (scripts/serve.sh) mounts CACHE_DIR at /root/.cache with TRITON_CACHE_DIR=/root/.cache/triton, so a variant
compiled here is a disk-cache hit for later boots of the same image. scripts/serve.sh runs this once per image and
window before the first boot (WARM_CACHE=0 skips it). Each launch goes through the image's own
`attention_prefill_sm120.prefill_attention` (and so its `_launch`, `_rel_decode_combine_kernel` and `gate_sink` calls),
with only the planner's answer forced, so constexprs, num_warps, launch_pdl and int/pointer specialisations are the
serving ones. Geometry per TP2 rank: 12 q / 4 KV heads, head_dim 128, fp8 KV in 64-token blocks (--block-size 64),
rel extent 1024 (+256 sheared columns), d_rel 16, gate/sink columns of the 3,280-wide query-side projection, block table
rows of cdiv(max_model_len, 64) entries (--max-model-len, default scripts/serve.sh's MAX_MODEL_LEN 1048576).

What a launch's cache key depends on, and what is covered:
- `_rel_prefill_kernel` (SPLIT): MODE_PARTIAL (num_splits is a runtime int: one variant for every S > 1, since S is
  never 16 or 32) and MODE_OUT_LSE at S = 1 (specialised num_splits == 1).
- r26 `_rel_attention_kernel` at BLOCK_M 64 / 4 warps (SHORT).
- `_rel_decode_combine_kernel`: NUM_SPLITS / BLOCK_S constexpr, so one per S in 2..31 (no 16); its num_tokens ints are
  specialised on divisibility by 16, and the merge shape switches at rows x 12 heads < 512, so each S is warmed at
  nt = 96, 93, 32 and 30 tokens (as allowed by S x nt <= SPLIT_ROWS).
- `gate_sink` after the S = 1 and SHORT launches: its LSE row stride is the row count (93 and 96 cover both classes).
- Mixed decode+prefill steps (1-3 leading decode requests) for the pointer offsets of the sliced block table.
Assumed equal to serving and not knowable here: KV page/slot/head strides and the block-table row width divisible by
16 (true for 64-slot pages of 4 x 256 B and 16,384 / 4,096-entry rows), 16-byte aligned base pointers.
"""
import argparse
import math
import sys
import time
import types
from types import SimpleNamespace

H, KVH, D, E, PAGE, DREL = 12, 4, 128, 1024, 64, 16
PROJ_WIDTH, GATE_COL, SINK_COL = 3280, H * D + H * DREL, 2 * H * D + H * DREL  # attention.py q_side_splits
SPLITS = tuple(s for s in range(1, 32) if s % 16)  # = attention_prefill_sm120.SPLITS (checked at run time)
SPLIT_ROWS = 6 * 2048
PAST = 1536  # >= E, so the bias-free prefix loop runs too
MAX_SEQS = 16


def variants():
    """(label, plan, prefill tokens, leading decode requests): every (fast, block_m, S) x int-specialisation class."""
    out = []
    for nt in (96, 93):
        out.append((f"short bm64 nt={nt}", (False, 64, 1), nt, 0))
        out.append((f"split S=1 nt={nt}", (True, 128, 1), nt, 0))
    for s in SPLITS[1:]:
        for nt in (96, 93, 32, 30):
            if s * nt <= SPLIT_ROWS:
                out.append((f"split S={s} nt={nt}", (True, 128, s), nt, 0))
    for nd in (1, 2, 3):
        for plan in ((False, 64, 1), (True, 128, 1), (True, 128, 6)):
            out.append((f"mixed decodes={nd} plan={plan} nt=93", plan, 93, nd))
    return out


def warm(torch, P, layer_cls, device="cuda", max_model_len=1048576, check_output=True, log=print):
    """Run every variant through P.prefill_attention (planner answer forced); return the failing labels."""
    import numpy as np

    bf16, i32 = torch.bfloat16, torch.int32
    todo = variants()
    width = -(-max_model_len // PAGE)
    max_tokens = max(nt + 8 * nd for _, _, nt, nd in todo)
    blocks_per_req = -(-(PAST + max_tokens) // PAGE)
    num_blocks = MAX_SEQS * blocks_per_req + 1
    kv_cache = torch.randint(0, 120, (num_blocks, KVH, PAGE, 2 * D), dtype=torch.uint8, device=device)  # finite e4m3
    table_buf = torch.zeros((MAX_SEQS, width), dtype=i32, device=device)
    for r in range(MAX_SEQS):
        table_buf[r, :blocks_per_req] = torch.arange(1 + r * blocks_per_req, 1 + (r + 1) * blocks_per_req)
    # The layer's own _split_kv_cache (fp8 view + transpose + split + stride canonicalisation), on a stub.
    stub = SimpleNamespace(fp8_kv=True, head_dim=D)
    layer = SimpleNamespace(num_heads=H, num_kv_heads=KVH, head_dim=D, scaling=D ** -0.5,
                            _split_kv_cache=types.MethodType(layer_cls._split_kv_cache, stub))
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    real_plan, failures = P.plan_prefill, []
    try:
        for label, plan, nt, nd in todo:
            q_lens = [8] * nd + [nt]
            ndt, T = 8 * nd, 8 * nd + nt
            starts = np.concatenate([[0], np.cumsum(q_lens)])
            md = SimpleNamespace(
                query_lens_cpu=np.array(q_lens, np.int64), seq_lens_cpu=np.array([PAST + q for q in q_lens], np.int64),
                max_query_len=max(q_lens), num_actual_tokens=T, num_decode_tokens=ndt,
                query_start_loc=torch.tensor(starts, dtype=i32, device=device),
                seq_lens=torch.tensor([PAST + q for q in q_lens], dtype=i32, device=device),
                block_table=table_buf[: len(q_lens)])
            clipped_q = torch.randn((T, H, D), dtype=bf16, device=device) * 0.5
            rel = torch.randn((T + 128, H, E + 256), dtype=bf16, device=device) * 0.5
            proj = torch.randn((T, PROJ_WIDTH), dtype=bf16, device=device)
            proj[:, SINK_COL:SINK_COL + H] += math.log(PAST)
            gate, sinks = proj[:, GATE_COL:SINK_COL], proj[:, SINK_COL:SINK_COL + H]
            output = torch.full((T, H * D), float("nan"), dtype=bf16, device=device)
            P.plan_prefill = lambda *a, _plan=plan, **k: _plan
            sync()
            t0 = time.perf_counter()
            try:
                done = P.prefill_attention(layer, md, kv_cache, clipped_q[ndt:], rel[ndt:], gate[ndt:], sinks[ndt:],
                                           output[ndt:], nd)
                sync()
                ok = done is True and (not check_output or bool(torch.isfinite(output[ndt:]).all().item()))
                err = "" if ok else f"returned {done!r} or non-finite output"
            except Exception as exc:  # keep going: report every failing variant
                ok, err = False, repr(exc)[:300]
            ms = (time.perf_counter() - t0) * 1e3
            log(f"{'ok  ' if ok else 'FAIL'} {ms:9.1f} ms  {label}{'  ' + err if err else ''}")
            if not ok:
                failures.append(label)
    finally:
        P.plan_prefill = real_plan
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the variants and exit (CPU)")
    ap.add_argument("--max-model-len", type=int, default=1048576)
    args = ap.parse_args()
    todo = variants()
    if args.list:
        for label, *_ in todo:
            print(label)
        print(f"{len(todo)} launches")
        return
    import torch
    from vllm.models.inkling2.nvidia import attention as layer_mod
    from vllm.models.inkling2.nvidia.ops import attention_prefill_sm120 as P
    from vllm.models.inkling2.nvidia.ops import use_sm100_kernels

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 12 or use_sm100_kernels():
        sys.exit("warm_cache: run inside the r28 image on one SM12x GPU")
    if tuple(P.SPLITS) != SPLITS or P.SPLIT_ROWS != SPLIT_ROWS:
        sys.exit(f"warm_cache: planner constants changed ({P.SPLITS}, {P.SPLIT_ROWS}); update variants()")
    torch.cuda.set_device(0)
    began = time.perf_counter()
    failures = warm(torch, P, layer_mod.Inkling2Attention, "cuda", args.max_model_len,
                    log=lambda line: print(line, flush=True))
    total = time.perf_counter() - began
    print(f"warm_cache: {len(todo) - len(failures)}/{len(todo)} launches ok in {total:.1f} s "
          f"(a warm cache: every launch a few ms, total a few seconds)", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
