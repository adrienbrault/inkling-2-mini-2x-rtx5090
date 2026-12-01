#!/usr/bin/env python3
"""Inkling-2-Mini long-KV prefill attention bench: full layers, one TP2 rank, one RTX 5090.

  python3 /out/prefill_attn_bench.py /out/result.json     # in the serving image (r14 or r26), ~5-10 min
  python3 prefill_attn_bench.py --selftest                 # CPU-only bookkeeping (stdlib)
  python3 prefill_attn_bench.py --trace rank0.pt.trace.json.gz   # per-grid _rel_attention_kernel time of a profile

Times today's SM120 prefill path (attention_sm90.rel_attention, MODE_OUT_LSE, one split, then gate_sink) for a
2,048-token chunk and the 93-token tail over cached prefixes of 8K-246K keys, and candidate launch configs, a
bias-free prefix loop (patched copy of the installed kernel) and split-KV (existing MODE_PARTIAL + the decode
combine). Every candidate is compared with today's output over TRIALS random trials (bitwise where claimed, else
max abs error) and, on trial 0, with an fp32 torch reference on sampled rows.
"""
import argparse
import gzip
import importlib.util
import json
import random
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

DEPTHS = (8192, 32768, 65536, 131072, 251904)  # cached prefix; 246K + 2,048 < 262,144
CHUNKS = (2048, 93)  # the turn's chunks: 2,141 new tokens at a 2,048 budget
H, KVH, D, E, PAGE = 12, 4, 128, 1024, 128  # per rank; full layer rel_extent; fp8 target page
G = H // KVH
TRIALS = 10
SEED = 20261201
GATE_COL, SINK_COL, PROJ_WIDTH = H * D + H * 16, 2 * H * D + H * 16, 3280  # q | r | gate | sinks | pad
DIAG_PAST = 131072
REF_TOKENS = (0, 1, 41, 42, 127, 128, 1000, 2047, 92)

# (name, kernel, BLOCK_M, BLOCK_N, num_warps, num_stages, splits, claim). "up" = installed kernel, "fast" =
# patched copy with FAST_PREFIX. Claims: bitwise = must match today bit for bit (a mismatch is a bug);
# bitwise-pending = same per-row arithmetic if every warp owns 16 whole rows (bench decides); not-lossless = other
# fp32 summation order, outside COMMON's lossless classes (user's call): report errors. Today = ("up", 128, 64, 8, 2, 1).
COMMON = [
    ("fast_off", "fast", 128, 64, 8, 2, 1, "bitwise"),  # gate: the patched copy with the flag off
    ("stages3", "up", 128, 64, 8, 3, 1, "bitwise"),
    ("fast_prefix", "fast", 128, 64, 8, 2, 1, "bitwise"),
    ("bm64_w4", "up", 64, 64, 4, 2, 1, "bitwise-pending"),
    ("bm64_w4_st3", "up", 64, 64, 4, 3, 1, "bitwise-pending"),
    ("bm32_w2", "up", 32, 64, 2, 2, 1, "bitwise-pending"),
    ("bm16_w1", "up", 16, 64, 1, 2, 1, "bitwise-pending"),
    ("bn128", "up", 128, 128, 8, 2, 1, "not-lossless"),
    ("bm64_bn128", "up", 64, 128, 4, 2, 1, "not-lossless"),
]


def cdiv(a, b):
    return -(-a // b)


def today_tiling(m):
    """_block_m and the launch constants of attention_sm90.py:234-236,290-297,339-342."""
    rows = m * G
    block_m = 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128
    block_n = 64 if block_m >= 128 else 128 if block_m <= 32 else 64
    return block_m, block_n, 8 if block_m >= 128 else 4, 2


def grid(m, block_m, splits=1, kv_heads=KVH):
    return (cdiv(m, block_m // G), kv_heads * splits, 1)


def rel_base(past, m, t):
    """Key held by column 0 of token t's sheared rel row (attention_sm90.py:143-145)."""
    tile_end = min((t // 128 + 1) * 128, m)
    return cdiv(past + tile_end, 128) * 128 - (E + 256)


def mtiles(past, m, tokens, block_n):
    """(pos_lo, pos_hi, n_hi) per query tile, full layer (n_lo = 0), attention_sm90.py:108-134."""
    out = []
    for first in range(0, m, tokens):
        pos_hi = past + min(first + tokens, m) - 1
        out.append((past + first, pos_hi, cdiv(min(pos_hi + 1, past + m), block_n)))
    return out


def split_tiles(n_lo, n_hi, split, splits):
    num_iters = max(n_hi - n_lo - split + splits - 1, 0) // splits
    return [n_lo + split + i * splits for i in range(num_iters)]


def fast_count(pos_lo, n_lo, split, splits, num_iters, block_n, extent=E):
    """Leading iterations of a split whose key block is >= extent from every row (FAST_PREFIX)."""
    n_fast = max(pos_lo - extent + 1, 0) // block_n
    return min(max(n_fast - n_lo - split + splits - 1, 0) // splits, num_iters)


def useful_flop(past, m, heads=H):
    return 4 * D * heads * (m * past + m * (m + 1) // 2)  # QK + PV over each query's visible keys


def launched_flop(past, m, block_m, block_n, kv_heads=KVH):
    return sum(kv_heads * block_m * n_hi * block_n * 4 * D for _, _, n_hi in mtiles(past, m, block_m // G, block_n))


def occupancy(n_regs, warps, shared, regs_sm=65536, smem_sm=102400, max_warps=48, max_ctas=32):
    by_regs = regs_sm // (cdiv(n_regs * 32, 256) * 256 * warps) if n_regs else max_ctas
    by_smem = smem_sm // (shared + 1024) if shared else max_ctas
    return min(by_regs, by_smem, max_warps // warps, max_ctas)


def plan_splits(ctas, sms, occ=1, max_splits=32, tol=1.02):
    """Wave-quantized split count: min ceil(ctas*S/slots)/S, smallest S within tol (cf. ops/attention.py:35-75)."""
    cost = {s: cdiv(ctas * s, sms * max(occ, 1)) / s for s in range(1, max_splits + 1)}
    best = min(cost.values())
    return min(s for s, c in cost.items() if c <= tol * best)


def block_table(pages, rng):
    ids = list(range(1, pages + 1))  # page 0 stays zero, as an evicted page
    rng.shuffle(ids)
    return ids


# ---- patched kernel copy: bias-free prefix loop ------------------------------------------------------------
SIG_OLD = "    BLOCK_N: tl.constexpr,\n):\n"
SIG_NEW = "    BLOCK_N: tl.constexpr,\n    FAST_PREFIX: tl.constexpr,\n):\n"
LOOP_OLD = "    for i in range(num_iters):\n"
FAST_LOOP = '''    num_fast = 0
    if FAST_PREFIX:
        if WINDOW == 0:
            if not DRAFT:
                # Key blocks >= E from every row are visible with zero bias: same order, no bias/mask work.
                n_fast = tl.maximum(pos_lo - E + 1, 0) // BLOCK_N
                num_fast = tl.minimum(
                    tl.maximum(n_fast - n_lo - split + num_splits - 1, 0) // num_splits, num_iters
                )
                for i in range(num_fast):
                    n = n_lo + split + i * num_splits
                    keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
                    key_valid = keys < seqlen_k
                    page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
                    kv_ptrs = page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
                    if K.dtype.element_ty.primitive_bitwidth == 8:
                        k = _load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D).T
                    else:
                        k = tl.load(
                            K + kv_ptrs[None, :] + offs_d[:, None], mask=key_valid[None, :], other=0.0
                        ).to(q.dtype)
                    # The general loop adds a zero bias here; keep the add (rounding, signed zero).
                    s = tl.dot(q, k) * qk_scale + 0.0
                    m_new = tl.maximum(m_i, tl.max(s, 1))
                    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                    alpha = tl.exp2(m_i - m_safe)
                    p = tl.exp2(s - m_safe[:, None])
                    l_i = l_i * alpha + tl.sum(p, 1)
                    if V.dtype.element_ty.primitive_bitwidth == 8:
                        v = _load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)
                    else:
                        v = tl.load(
                            V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0
                        ).to(q.dtype)
                    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                    m_i = m_new
    for i in range(num_fast, num_iters):
'''


def patch_source(text):
    for old in (SIG_OLD, LOOP_OLD):
        if text.count(old) != 1:
            raise RuntimeError(f"attention_sm90.py changed: anchor {old!r} found {text.count(old)} times")
    return text.replace(SIG_OLD, SIG_NEW).replace(LOOP_OLD, FAST_LOOP)


def load_patched(sm90_file):
    path = Path(tempfile.mkdtemp(prefix="prefill_attn_")) / "inkling2_sm90_fast_prefix.py"
    path.write_text(patch_source(Path(sm90_file).read_text()))  # Triton reads the jit source from this file
    spec = importlib.util.spec_from_file_location("inkling2_sm90_fast_prefix", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---- profiler trace summary (CPU) ---------------------------------------------------------------------------
TRACE_ARGS = ("registers per thread", "shared memory", "blocks per SM", "warps per SM", "est. achieved occupancy %")


def trace_summary(path, split_us=1000.0):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as f:
        data = json.load(f)
    groups = {}
    for ev in data["traceEvents"] if isinstance(data, dict) else data:
        if ev.get("ph") != "X" or "rel_attention" not in ev.get("name", "") or ev.get("cat", "").lower() != "kernel":
            continue
        args = ev.get("args", {})
        key = f"{ev['name']} grid={list(args.get('grid', []))} block={list(args.get('block', []))}"
        dur = float(ev.get("dur", 0.0))
        g = groups.setdefault(key, {"n": 0, "us": 0.0, "n_long": 0, "us_long": 0.0, "max_us": 0.0})
        for name in TRACE_ARGS:  # kineto's static occupancy fields, when recorded
            if name in args:
                g.setdefault("args", {})[name] = args[name]
        g["n"] += 1
        g["us"] += dur
        g["max_us"] = max(g["max_us"], dur)
        if dur >= split_us:
            g["n_long"] += 1
            g["us_long"] += dur
    return dict(sorted(groups.items(), key=lambda kv: -kv[1]["us"]))


# ---- CPU selftest -------------------------------------------------------------------------------------------
def selftest(source=None):
    # Today's launch for the two chunks and the diagnostics.
    assert today_tiling(2048) == (128, 64, 8, 2) and today_tiling(93) == (128, 64, 8, 2)
    assert grid(2048, 128) == (49, 4, 1) and grid(93, 128) == (3, 4, 1) and grid(1764, 128) == (42, 4, 1)
    assert grid(2048, 128, kv_heads=1) == (49, 1, 1) and today_tiling(5)[:3] == (16, 128, 4)
    assert [grid(93, bm)[0] * KVH for bm in (64, 32, 16)] == [20, 40, 76]
    assert plan_splits(196, 170) == 6 and plan_splits(12, 170) == 14 and plan_splits(168, 170) == 1
    assert cdiv(196, 170) == 2 and occupancy(255, 8, 65536) == 1 and occupancy(128, 4, 40000) == 2
    rng = random.Random(SEED)
    # Pinned against test_attention.py's shear (column 0 = key (n_max - 10) * 128, n_max = cdiv(past + tile_end, 128)).
    assert [rel_base(*a) for a in ((0, 2048, 0), (0, 2048, 2047), (100, 20, 0), (102400, 93, 92))] == \
        [128 - 1280, 2048 - 1280, 128 - 1280, 102528 - 1280]
    # Rel columns stay inside the sheared row for every in-extent key, aligned or not.
    for past in (0, 1, 127, 128, 8192, 8192 + 37, 251904 + 5):
        for m in (1, 5, 93, 130, 1764, 2048):
            for t in range(m):
                pos, base = past + t, rel_base(past, m, t)
                lo = max(0, pos - E + 1)
                assert 0 <= lo - base and pos - base < E + 256, (past, m, t)
    # FLOP accounting.
    for past in (0, 3, 200):
        for m in (1, 7, 93):
            assert useful_flop(past, m) == sum(4 * D * H * (past + t + 1) for t in range(m))
    assert launched_flop(0, 42, 128, 64) == KVH * 128 * 64 * 4 * D
    # Split coverage and the FAST_PREFIX prefix: brute force on small shapes, the real shape analytically.
    for extent, block_n, tokens in ((128, 16, 5), (128, 64, 21), (E, 64, 42)):
        for past in (0, 5, 129, 600, 8192 + 37):
            for m in (1, 13, 93, 300):
                for pos_lo, pos_hi, n_hi in mtiles(past, m, tokens, block_n):
                    for splits in (1, 2, 6, 14):
                        seen = []
                        for s in range(splits):
                            tiles = split_tiles(0, n_hi, s, splits)
                            seen += tiles
                            nf = fast_count(pos_lo, 0, s, splits, len(tiles), block_n, extent)
                            for j, n in enumerate(tiles):
                                far = all(pos_lo + r // 3 - key >= extent  # every row of the tile, padding too
                                          for r in (0, 3 * tokens - 1) for key in (n * block_n, n * block_n + block_n - 1))
                                assert far == (j < nf), (extent, past, m, pos_lo, splits, s, n)
                                assert not far or n * block_n + block_n <= past + m
                        assert sorted(seen) == list(range(n_hi))
    pages = cdiv(251904 + 127 + 2048, PAGE)
    table = block_table(pages, rng)
    assert sorted(table) == list(range(1, pages + 1))
    # Profiler trace grouping.
    tmp = Path(tempfile.mkdtemp(prefix="prefill_attn_selftest_")) / "t.json.gz"
    evs = [{"ph": "X", "cat": "kernel", "name": "_rel_attention_kernel", "dur": d,
            "args": {"grid": g, "block": [256, 1, 1], "registers per thread": 255}}
           for g, d, n in (([49, 4, 1], 13000.0, 8), ([49, 4, 1], 250.0, 40), ([3, 4, 1], 6500.0, 8), ([3, 4, 1], 40.0, 40))
           for _ in range(n)] + [{"ph": "X", "cat": "kernel", "name": "_gate_sink_kernel", "dur": 9.0}]
    with gzip.open(tmp, "wt") as f:
        json.dump({"traceEvents": evs}, f)
    summ = list(trace_summary(tmp).values())
    assert [(g["n"], g["n_long"], g["us_long"]) for g in summ] == [(48, 8, 104000.0), (48, 8, 52000.0)]
    assert summ[0]["args"] == {"registers per thread": 255}
    # The kernel patch applies to the snapshot, also with r26's #69452 decorator, and compiles.
    checked = "skipped (snapshot not found)"
    if source and Path(source).is_file():
        text = Path(source).read_text()
        r26 = text.replace("@triton.jit\ndef _rel_attention_kernel(",
                           '@triton.jit(do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"])\n'
                           "def _rel_attention_kernel(", 1)
        assert r26 != text
        for variant in (text, r26):
            compile(patch_source(variant), "patched", "exec")
        checked = source
    print(f"CPU bookkeeping selftest passed (kernel patch: {checked})")


# ---- GPU bench ----------------------------------------------------------------------------------------------
class Inputs:
    """One request: past cached keys + m new queries, fp8 paged KV (K|V adjacent per head, as attn_bench.py)."""

    def __init__(self, torch, raw, past, m, seed):
        dev, bf16 = "cuda", torch.bfloat16
        gen = torch.Generator(device=dev).manual_seed(seed)
        self.past, self.m, self.seqlen = past, m, past + m
        pages = cdiv(self.seqlen, PAGE)
        fp8 = raw.view(torch.float8_e4m3fn)
        for chunk in fp8[1:pages + 1].split(64):
            chunk.copy_(torch.randn(chunk.shape, dtype=bf16, device=dev, generator=gen).to(fp8.dtype))
        self.raw = raw
        self.k, self.v = fp8.split(D, dim=-1)  # (pages, PAGE, KVH, D) each, as _split_kv_cache
        ids = block_table(pages, random.Random(seed))
        self.table = torch.tensor([ids], dtype=torch.int32, device=dev)
        self.q = torch.randn((m, H, D), dtype=bf16, device=dev, generator=gen) * 0.5
        self.rel = torch.randn((m + 128, H, E + 256), dtype=bf16, device=dev, generator=gen) * 0.5
        proj = torch.randn((m, PROJ_WIDTH), dtype=bf16, device=dev, generator=gen)
        self.gate, self.sinks = proj[:, GATE_COL:SINK_COL], proj[:, SINK_COL:SINK_COL + H]
        self.seqlens = torch.tensor([self.seqlen], dtype=torch.int32, device=dev)
        self.cu = torch.tensor([0, m], dtype=torch.int32, device=dev)


def launch(kernel, x, out, lse, block_m, block_n, warps, stages, splits, mode, fast=None, heads=H, kv_heads=KVH):
    """attention_sm90.rel_attention's launch (attention_sm90.py:269-343) with explicit constexprs."""
    q, k, v, rel = x.q[:, :heads], x.k[:, :, :kv_heads], x.v[:, :, :kv_heads], x.rel[:, :heads]
    strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1)) if splits == 1 else (0, 0, 0, 0)
    extra = {} if fast is None else {"FAST_PREFIX": fast}
    return kernel[grid(x.m, block_m, splits, kv_heads)](
        q, k, v, rel, x.table, x.seqlens, x.cu, out, lse, x.gate, x.sinks, D ** -0.5, x.m, splits,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2), rel.stride(0), x.table.stride(0),
        *strides, x.gate.stride(0), x.sinks.stride(0),
        H=heads, G=heads // kv_heads, D=D, E=E, PAGE=PAGE, WINDOW=0, DRAFT=False, MODE=0 if splits == 1 else 2,
        BLOCK_M=block_m, BLOCK_N=block_n, num_warps=warps, num_stages=stages, **extra)


def kernel_meta(ck):
    if ck is None:
        return {}
    meta = {"n_regs": getattr(ck, "n_regs", None), "n_spills": getattr(ck, "n_spills", None),
            "shared": getattr(getattr(ck, "metadata", None), "shared", None)}
    try:
        ptx, ttgir = ck.asm["ptx"], ck.asm["ttgir"]
    except Exception as exc:
        meta["asm_error"] = repr(exc)[:200]
        ptx = ttgir = ""
    if ptx:
        meta["ptx_counts"] = {s: ptx.count(s) for s in ("mma.sync", "cvt.rn.f16x2.e4m3x2", "ex2.approx", "ld.global")}
    meta["mma_layouts"] = sorted({ln.split("warpsPerCTA = ")[1].split("]")[0] + "]"
                                  for ln in ttgir.splitlines() if "nvidia_mma" in ln and "warpsPerCTA = " in ln})
    return meta


def time_us(torch, fn, target_ms=30.0):
    fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record(); fn(); end.record(); end.synchronize()
    n = max(1, min(50, round(target_ms / max(start.elapsed_time(end), 1e-3))))
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(n):
            fn()
        end.record(); end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / n)
    return median(samples)


def reference_rows(torch, x, tokens):
    """fp32 gated output (len(tokens), H*D) as test_attention.py:62-93, plus the gate and sink of attention.py."""
    pages = cdiv(x.seqlen, PAGE)
    kv = x.raw[x.table[0, :pages].long()]  # (pages, PAGE, KVH, 2D) int8 gather
    y = torch.empty((len(tokens), H, D), dtype=torch.float32, device="cuda")
    for kvh in range(KVH):
        cache = kv[:, :, kvh].reshape(-1, 2 * D)[:x.seqlen].view(torch.float8_e4m3fn).float()
        for i, t in enumerate(tokens):
            pos = x.past + t
            keys = torch.arange(max(0, pos - E + 1), pos + 1, device="cuda")
            for h in range(kvh * G, kvh * G + G):
                s = cache[:pos + 1, :D] @ x.q[t, h].float() * D ** -0.5
                s[keys] += x.rel[t, h, keys - rel_base(x.past, x.m, t)].float()
                lse = torch.logsumexp(s, 0)
                o = torch.softmax(s, 0) @ cache[:pos + 1, D:]
                gate = x.gate[t, h * D:(h + 1) * D].float()
                y[i, h] = o * torch.sigmoid(gate) * torch.sigmoid(lse - x.sinks[t, h].float())
    return y.reshape(len(tokens), H * D)


def bench_cell(torch, mods, raw, past, m, sms, report_meta):
    sm90, attn, fastmod, triton = mods
    block_m0, block_n0, warps0, stages0 = today_tiling(m)
    splits = (2, 3, 4, 6, 8) if m >= 1024 else (4, 8, 14, 28)
    s_plan = plan_splits(grid(m, block_m0)[0] * KVH, sms)
    variants = COMMON + [(f"split{s}", "up", 128, 64, 8, 2, s, "not-lossless") for s in splits]
    variants.append((f"split{s_plan}_fast", "fast", 128, 64, 8, 2, s_plan, "not-lossless"))
    if m < 1024:
        variants.append(("fast_bm32_w2", "fast", 32, 64, 2, 2, 1, "bitwise-pending"))
    f32, bf16 = torch.float32, torch.bfloat16
    out0, lse0 = torch.empty((m, H, D), dtype=f32, device="cuda"), torch.empty((H, m), dtype=f32, device="cuda")
    y0 = torch.empty((m, H * D), dtype=bf16, device="cuda")
    bufs = {}

    def op(name, kern, bm, bn, w, st, s, x, kernel_only=False):
        if name not in bufs:
            out = torch.empty((s, m, H, D) if s > 1 else (m, H, D), dtype=f32, device="cuda")
            lse = torch.empty((s, m, H) if s > 1 else (H, m), dtype=f32, device="cuda")
            bufs[name] = (out, lse, torch.empty((m, H * D), dtype=bf16, device="cuda"))
        out, lse, y = bufs[name]
        ck = launch(fastmod._rel_attention_kernel if kern == "fast" else sm90._rel_attention_kernel, x, out, lse,
                    bm, bn, w, st, s, None, fast=(name != "fast_off") if kern == "fast" else None)
        if kernel_only:
            return ck
        if s == 1:
            attn.gate_sink(out, x.gate, lse.t(), x.sinks, y)
        else:  # attention.py _decode_attention's merge (ops/attention.py:1276-1299)
            attn._rel_decode_combine_kernel[(m, H, 1)](
                out, lse, x.gate, x.sinks, y, m, m, x.gate.stride(0), x.sinks.stride(0), H=H, D=D, NUM_SPLITS=s,
                BLOCK_S=triton.next_power_of_2(s), BLOCK_D=D, GATED=True, num_warps=2 if s > 32 else 1,
                launch_pdl=True)
        return ck

    def today(x, kernel_only=False):
        sm90.rel_attention(x.q, x.k, x.v, out0, lse0, x.rel, block_table=x.table, cache_seqlens=x.seqlens,
                           cu_seqlens_q=x.cu, max_query_len=m, softmax_scale=D ** -0.5, window=0, num_splits=1,
                           mode=sm90.MODE_OUT_LSE)  # attention.py:610-626
        if not kernel_only:
            attn.gate_sink(out0, x.gate, lse0.t(), x.sinks, y0)  # attention.py:519-525

    flop = useful_flop(past, m)
    cell = {"past": past, "m": m, "useful_flop": flop, "planned_splits": s_plan, "variants": {}}
    res = {name: {"claim": claim, "kernel": kern, "block_m": bm, "block_n": bn, "num_warps": w, "num_stages": st,
                  "splits": s, "grid": list(grid(m, bm, s)), "ctas": grid(m, bm, s)[0] * KVH * s,
                  "launched_flop": launched_flop(past, m, bm, bn), "trials": 0, "bitwise_all": True,
                  "y_max_abs": 0.0, "y_max_rel": 0.0, "y_frac_equal_min": 1.0, "out_max_abs": 0.0, "lse_max_abs": 0.0}
           for name, kern, bm, bn, w, st, s, claim in variants}
    for r in res.values():
        if r["kernel"] == "fast" and isinstance(fastmod, str):
            r["error"] = fastmod
    for trial in range(TRIALS):
        off = 0 if trial == 0 else random.Random(SEED + trial).randrange(0, PAGE)  # odd depths after trial 0
        x = Inputs(torch, raw, past + off, m, SEED + 1000 * trial + past + m)
        today(x)
        ref_out, ref_lse, ref_y = out0.clone(), lse0.clone(), y0.clone()
        if not torch.isfinite(ref_y).all().item():
            raise RuntimeError(f"non-finite output past={past + off} m={m}")
        if trial == 0:
            toks = sorted({t for t in REF_TOKENS if t < m})
            cell["today"] = {"grid": list(grid(m, block_m0)), "ctas": grid(m, block_m0)[0] * KVH, "ref_tokens": toks}
            try:
                yr = reference_rows(torch, x, toks)
                cell["today"]["ref_max_abs"] = (ref_y[toks].float() - yr).abs().max().item()
            except Exception as exc:
                yr, cell["today"]["ref_error"] = None, repr(exc)[:500]
            try:
                ck = launch(sm90._rel_attention_kernel, x, out0, lse0, block_m0, block_n0, warps0, stages0, 1, None)
                cell["today"]["launcher_bitwise"] = bool(
                    torch.equal(out0.view(torch.int32), ref_out.view(torch.int32))
                    and torch.equal(lse0.view(torch.int32), ref_lse.view(torch.int32)))
                cell["today"]["meta"] = kernel_meta(ck)
            except Exception as exc:
                cell["today"]["launcher_error"], cell["today"]["meta"] = repr(exc)[:500], {}
            cell["today"]["kernel_us"] = time_us(torch, lambda: today(x, True))
            cell["today"]["op_us"] = time_us(torch, lambda: today(x))
            cell["today"]["useful_tflops"] = flop / cell["today"]["kernel_us"] / 1e6
        for name, kern, bm, bn, w, st, s, claim in variants:
            r = res[name]
            if "error" in r:
                continue
            try:
                ck = op(name, kern, bm, bn, w, st, s, x)
                out, lse, y = bufs[name]
                eq_y = y.view(torch.int16) == ref_y.view(torch.int16)
                bitwise = bool(eq_y.all().item())
                if s == 1:
                    bitwise &= torch.equal(out.view(torch.int32), ref_out.view(torch.int32))
                    bitwise &= torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32))
                    r["out_max_abs"] = max(r["out_max_abs"], (out - ref_out).abs().max().item())
                    r["lse_max_abs"] = max(r["lse_max_abs"], (lse - ref_lse).abs().max().item())
                r["bitwise_all"] &= bitwise
                err = (y.float() - ref_y.float()).abs()
                r["y_max_abs"] = max(r["y_max_abs"], err.max().item())
                r["y_max_rel"] = max(r["y_max_rel"], (err / ref_y.float().abs().clamp_min(1e-3)).max().item())
                r["y_frac_equal_min"] = min(r["y_frac_equal_min"], eq_y.float().mean().item())
                r["trials"] += 1
                if trial == 0:
                    r["meta"] = kernel_meta(ck)
                    if yr is not None:
                        r["ref_max_abs"] = (y[toks].float() - yr).abs().max().item()
                    r["kernel_us"] = time_us(torch, lambda: op(name, kern, bm, bn, w, st, s, x, True))
                    r["op_us"] = time_us(torch, lambda: op(name, kern, bm, bn, w, st, s, x))
                    r["useful_tflops"] = flop / r["kernel_us"] / 1e6
                    r["op_speedup_vs_today"] = cell["today"]["op_us"] / r["op_us"]
            except Exception as exc:  # keep the other variants
                r["error"] = repr(exc)[:500]
        del x
    meta = cell["today"].get("meta", {})
    if meta.get("n_regs") is not None:
        occ = occupancy(meta["n_regs"], warps0, meta.get("shared") or 0, report_meta["regs_per_sm"],
                        report_meta["smem_per_sm"])
        cell["today"]["est_ctas_per_sm"] = occ
        cell["today"]["est_waves"] = cdiv(cell["today"]["ctas"], sms * max(occ, 1))
    for name, r in res.items():
        if r["claim"] == "bitwise" and r["trials"] and not r["bitwise_all"]:
            r["claim_violated"] = True
    cell["variants"] = res
    return cell


def diagnostics(torch, mods, raw, past):
    """Wave test at one depth: M=2,048 (196 CTAs) vs M=1,764 (168) vs one KV head (49), today's config."""
    sm90 = mods[0]
    out = {}
    for name, m, kvh in (("m2048_196ctas", 2048, KVH), ("m1764_168ctas", 1764, KVH), ("m2048_1kvhead_49ctas", 2048, 1)):
        x = Inputs(torch, raw, past, m, SEED)
        o = torch.empty((m, H, D), dtype=torch.float32, device="cuda")
        lse = torch.empty((H, m), dtype=torch.float32, device="cuda")
        us = time_us(torch, lambda: launch(sm90._rel_attention_kernel, x, o, lse, 128, 64, 8, 2, 1, None,
                                           heads=G * kvh, kv_heads=kvh))
        out[name] = {"ctas": grid(m, 128)[0] * kvh, "kernel_us": us,
                     "useful_tflops": useful_flop(past, m, G * kvh) / us / 1e6}
    return out


def default_source():
    parents = Path(__file__).resolve().parents  # repo: flan/inkling2/designs/prefill-attn/out/
    snap = "external/inkling2-src/vllm/models/inkling2/nvidia/ops/attention_sm90.py"
    return str(parents[5] / snap) if len(parents) > 5 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output", type=Path, nargs="?")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--source", default=default_source(), help="attention_sm90.py for the selftest's patch check")
    ap.add_argument("--trace", type=Path, help="torch profiler trace (.json[.gz]) to summarise, CPU only")
    ap.add_argument("--trace-split-us", type=float, default=1000.0, help="'long' launch threshold for --trace")
    ap.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
    args = ap.parse_args()
    if args.selftest:
        return selftest(args.source)
    if args.trace:
        for key, g in trace_summary(args.trace, args.trace_split_us).items():
            print(f"{key}: n={g['n']} total={g['us'] / 1000:.2f} ms  >= {args.trace_split_us:.0f} us: "
                  f"n={g['n_long']} total={g['us_long'] / 1000:.2f} ms  max={g['max_us']:.0f} us  {g.get('args', '')}")
        return
    if args.output is None:
        ap.error("output is required unless --selftest or --trace")
    began = perf_counter()
    import torch
    import vllm
    from vllm.models.inkling2.nvidia.ops import attention as attn, attention_sm90 as sm90, use_sm100_kernels
    from vllm.triton_utils import triton

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0) or use_sm100_kernels():
        ap.error("run inside the serving image on one SM120 GPU (the Triton prefill path)")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    try:
        fastmod = load_patched(sm90.__file__)
    except Exception as exc:
        fastmod = f"FAST_PREFIX patch failed to load: {exc!r}"[:500]
    mods = (sm90, attn, fastmod, triton)
    report = {"gpu": props.name, "sms": sms, "torch": torch.__version__, "vllm": vllm.__version__,
              "triton": getattr(triton, "__version__", "?"), "seed": SEED, "trials": TRIALS,
              "regs_per_sm": getattr(props, "regs_per_multiprocessor", 65536),
              "smem_per_sm": getattr(props, "shared_memory_per_multiprocessor", 102400),
              "geometry": {"q_heads": H, "kv_heads": KVH, "head_dim": D, "rel_extent": E, "page": PAGE,
                           "kv": "fp8 e4m3, K|V adjacent", "layer": "full (window 0)"},
              "fast_prefix_loaded": not isinstance(fastmod, str), "cells": []}
    with torch.inference_mode():
        a = torch.randn((8192, 8192), dtype=torch.bfloat16, device="cuda")
        report["cublas_bf16_tflops"] = 2 * 8192 ** 3 / time_us(torch, lambda: a @ a) / 1e6
        del a
        max_pages = cdiv(max(args.depths + [DIAG_PAST]) + PAGE + max(CHUNKS), PAGE)
        raw = torch.zeros((max_pages + 1, PAGE, KVH, 2 * D), dtype=torch.int8, device="cuda")
        report["diagnostics_past"] = DIAG_PAST
        report["diagnostics"] = diagnostics(torch, mods, raw, DIAG_PAST)  # first: it decides the wave model
        print(json.dumps(report["diagnostics"]), flush=True)
        args.output.write_text(json.dumps(report, indent=1) + "\n")
        for past in args.depths:
            for m in CHUNKS:
                t0 = perf_counter()
                cell = bench_cell(torch, mods, raw, past, m, sms, report)
                cell["seconds"] = perf_counter() - t0
                report["cells"].append(cell)
                today = cell["today"]
                best = min((r for r in cell["variants"].values() if "op_us" in r), key=lambda r: r["op_us"],
                           default={"kernel": "-", "block_m": 0, "block_n": 0, "splits": 0, "op_us": float("nan"),
                                    "claim": "-", "bitwise_all": False})
                print(f"past={past:6d} m={m:4d} today {today['op_us']:9.1f} us {today['useful_tflops']:6.1f} TF/s | "
                      f"best {best['kernel']}/bm{best['block_m']}/bn{best['block_n']}/S{best['splits']} "
                      f"{best['op_us']:9.1f} us ({best['claim']}, bitwise={best['bitwise_all']})", flush=True)
                report["elapsed_seconds"] = perf_counter() - began
                args.output.write_text(json.dumps(report, indent=1) + "\n")
    report["elapsed_seconds"] = perf_counter() - began
    args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
