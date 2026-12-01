#!/usr/bin/env python3
"""GPU test for overlay r28 (prefill attention flags), run inside the built image on ONE SM120 GPU:

  python3 /r28/test_prefill_split_gpu.py /r28/out/gpu-result.json   # exits 1 on any failed check
  python3 test_prefill_split_gpu.py --cpu-smoke                      # CPU: case builder + fp32 reference only

Calls the image's real `Inkling2Attention._attention` (r28, and r26's from vendor/r26 loaded beside it) on a stub
layer object: only `attention_prologue` (replaced by a copy of fixed random clipped q / sheared rel logits),
`conv_metadata` and `get_forward_context` are stubbed; the decode path, the prefill launchers, the kernels, gate_sink
and the combine are the image's. Per case and trial (trial 0 at the listed depths, later trials at unaligned depths):

  r28 flags off == r26 file .................... bitwise (every output row); prefill_attention never called
  SHORT == off ................................ bitwise (every row); prefill_attention returned True iff planned
  SPLIT, SPLIT+SHORT vs off ................... engaged iff planned; decode and padding rows bitwise; each prefill
                                                row within SPLIT_ROW_ULPS bf16 ulps of its max |today| (row-scaled:
                                                p is rounded to bf16 before PV, so a new running max moves outputs
                                                by a fraction of the row's magnitude); an engaged S > 1 not bitwise;
                                                on trial 0, sampled rows vs an fp32 torch reference: today within 2
                                                row ulps (reference sanity), candidate within max(2x today, 2)
  sliding layer, every flag ................... bitwise vs off; prefill_attention never called
  SPLIT kernel level (review P1-2) .......... `_rel_prefill_kernel` launched at the planned S, partials merged in
                                                fp64, vs r26's rel_attention fp32 out/LSE on the same slice: |dLSE| <=
                                                LSE_TOL (one 64-key block moves it >= 2.5e-4), |do| <= O_REL_TOL x row
                                                max; at q, rel x1 and x4
Inputs: sinks sit at each row's expected LSE (review P1-1), so a doubled or missing sink is visible.
Plus: a CUDA-graph capture with SPLIT on records r26's launch (prefill_attention returns False while capturing) and
replays bitwise equal to eager off; a profile-style call (no metadata) with SPLIT on raises the allocator peak over
flags off by at least the reservation minus r26's own out + lse (review P2-1).
"""
import argparse
import importlib.util
import json
import math
import random
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

H, KVH, D, E, PAGE, DREL = 12, 4, 128, 1024, 128, 16  # full layer per TP2 rank; fp8 target page
G = H // KVH
GATE_COL, SINK_COL, PROJ_WIDTH = H * D + H * 16, 2 * H * D + H * 16, 3280
SEED = 20261201
TRIALS = 3
SPLIT_ROW_ULPS = 4.0  # first GPU run (45/45): worst observed 1.0
# Kernel-level fp32 check (review P1-2). One dropped or duplicated 64-key block moves the LSE by ~64/seq_len, >= 2.5e-4
# at 254K keys. The fp32 noise between two summation orders (l accumulated over up to ~4,000 blocks) is estimated at
# <= ~1e-5 worst case over a chunk, so 2e-5 keeps a >= 12x margin to a block error at every depth here.
LSE_TOL = 2e-5
# Partial outputs: p is rounded to bf16 before PV against each split's own running max, so o moves by ~2^-9 of the
# row's spread (estimate ~3e-3 of the row max); a wrong merge weight or a missing split moves it by >= ~1/S.
O_REL_TOL = 1e-2
KERNEL_QSCALES = (1.0, 4.0)  # 4: sharper attention, the in-extent bias matters
CASES = [  # (name, [(query_len, past)], padding rows); decode/verify requests (<= 8 tokens) first
    *[(f"chunk2048_{d // 1024}k", [(2048, d)], 0) for d in (8192, 32768, 131072, 251904)],
    *[(f"tail93_{d // 1024}k", [(93, d)], 0) for d in (8192, 102400, 251904)],
    ("chunk768_128k", [(768, 131072)], 0),
    ("one_wave1764_20k", [(1764, 20000)], 0),
    ("cold2048", [(2048, 0)], 0),
    ("short500_2k", [(500, 2048)], 0),
    ("multi3", [(700, 40000), (93, 9000), (1200, 0)], 0),
    ("mixed_decode", [(8, 50000), (8, 50001), (5, 60000), (8, 128), (768, 20000), (93, 70000)], 0),
    ("mixed_padded", [(8, 9000), (8, 9100), (300, 250000)], 24),
    ("padded", [(1000, 30000)], 5),
]
FLAGSETS = {"short": (False, True), "split": (True, False), "split_short": (True, True)}
METHODS = ("_pass_cache", "_split_kv_cache", "_attention", "_plan_decode", "_decode_attention", "_fa4_attention")
HERE = Path(__file__).resolve().parent


def cdiv(a, b):
    return -(-a // b)


class Case:
    """One batch: fp8 paged KV (K|V adjacent per KV head, shuffled pages), fixed prologue outputs, metadata."""

    def __init__(self, torch, reqs, pad, seed, device):
        gen = torch.Generator(device=device).manual_seed(seed)
        rng = random.Random(seed)
        bf16, i32 = torch.bfloat16, torch.int32
        self.reqs = reqs
        q_lens = [q for q, _ in reqs]
        self.seq = [q + p for q, p in reqs]
        self.nt = sum(q_lens)
        self.T = self.nt + pad
        pages = [cdiv(s, PAGE) for s in self.seq]
        ids = list(range(1, sum(pages) + 1))  # page 0 stays zero
        rng.shuffle(ids)
        self.raw = torch.zeros((sum(pages) + 1, PAGE, KVH, 2 * D), dtype=torch.int8, device=device)
        fp8 = self.raw.view(torch.float8_e4m3fn)
        for chunk in fp8[1:].split(64):
            chunk.copy_(torch.randn(chunk.shape, dtype=bf16, device=device, generator=gen).to(fp8.dtype))
        table = torch.zeros((len(reqs), max(pages)), dtype=i32)
        at = 0
        for r, n in enumerate(pages):
            table[r, :n] = torch.tensor(ids[at:at + n], dtype=i32)
            at += n
        self.kv_cache = self.raw.transpose(1, 2)  # Inkling2Attention._split_kv_cache transposes back
        self.q = torch.randn((self.T, H, D), dtype=bf16, device=device, generator=gen) * 0.5
        self.rel = torch.randn((self.T + 128, H, E + 256), dtype=bf16, device=device, generator=gen) * 0.5
        proj = torch.randn((self.T, PROJ_WIDTH), dtype=bf16, device=device, generator=gen)
        starts = [0]
        for q in q_lens:
            starts.append(starts[-1] + q)
        self.starts = starts
        # Review P1-1: sinks near each row's LSE (s ~ N(0, 0.25): lse ~ ln(keys) + 0.125), so sigmoid(lse - sink) is
        # ~0.3-0.7 and a doubled or missing sink moves outputs by tens of percent. Padding rows keep N(0, 1).
        offset = torch.tensor([math.log(p + t + 1) + 0.125 for q, p in reqs for t in range(q)], device=device)
        proj[: self.nt, SINK_COL:SINK_COL + H] += offset[:, None].to(bf16)
        self.gate, self.sinks = proj[:, GATE_COL:SINK_COL], proj[:, SINK_COL:SINK_COL + H]
        num_decodes = 0
        while num_decodes < len(reqs) and q_lens[num_decodes] <= 8:
            num_decodes += 1
        import numpy as np

        self.md = SimpleNamespace(
            query_lens_cpu=np.array(q_lens, np.int64), seq_lens_cpu=np.array(self.seq, np.int64),
            max_query_len=max(q_lens), num_actual_tokens=self.nt, num_decode_reqs=num_decodes,
            num_decode_tokens=sum(q_lens[:num_decodes]), slot_mapping=None,
            query_start_loc=torch.tensor(starts, dtype=i32, device=device),
            seq_lens=torch.tensor(self.seq, dtype=i32, device=device), block_table=table.to(device),
        )
        self.table = table
        # The rows the prefill branch owns: after the decode part when _plan_decode splits the batch (max 21 tokens
        # per request on the decode plan, 0 < decodes < requests), else all.
        split_batch = max(q_lens) > 64 // G and 0 < num_decodes < len(reqs)
        self.decode_rows = self.md.num_decode_tokens if split_batch else 0
        self.prefill_reqs = range(num_decodes if split_batch else 0, len(reqs))


def reference_rows(torch, case, req, tokens):
    """fp32 gated output (len(tokens), H*D) of request `req` (attention_sm90 semantics + gate_sink)."""
    q_len, past = case.reqs[req]
    seqlen = case.seq[req]
    kv = case.raw[case.table[req, :cdiv(seqlen, PAGE)].long().to(case.raw.device)]
    y = torch.empty((len(tokens), H, D), dtype=torch.float32, device=case.raw.device)
    for kvh in range(KVH):
        cache = kv[:, :, kvh].reshape(-1, 2 * D)[:seqlen].view(torch.float8_e4m3fn).float()
        for i, t in enumerate(tokens):
            row, pos = case.starts[req] + t, past + t
            keys = torch.arange(max(0, pos - E + 1), pos + 1, device=case.raw.device)
            tile_end = min((t // 128 + 1) * 128, q_len)
            base = cdiv(past + tile_end, 128) * 128 - (E + 256)
            for h in range(kvh * G, kvh * G + G):
                s = cache[:pos + 1, :D] @ case.q[row, h].float() * D ** -0.5
                s[keys] += case.rel[row, h, keys - base].float()
                lse = torch.logsumexp(s, 0)
                o = torch.softmax(s, 0) @ cache[:pos + 1, D:]
                gate = case.gate[row, h * D:(h + 1) * D].float()
                y[i, h] = o * torch.sigmoid(gate) * torch.sigmoid(lse - case.sinks[row, h].float())
    return y.reshape(len(tokens), H * D)


def sample_tokens(q_len):
    return sorted({t for t in (0, 1, 41, 42, q_len // 2, q_len - 1) if 0 <= t < q_len})


def bf16_ulp(torch, x):
    """One bf16 ulp of |x| (8 significant bits)."""
    return torch.ldexp(torch.ones_like(x), torch.frexp(x.float().abs()).exponent - 8)


def row_ulps(torch, y, ref):
    """Per row: max |y - ref| in units of one bf16 ulp of the row's max |ref|. Row-scaled, not elementwise: the
    kernel rounds p to bf16 before the PV dot (attention_sm90.py:192), so a different running max (split) moves an
    output by a fraction of the row's typical magnitude, which is many ulps of an element near zero."""
    err = (y.float() - ref.float()).abs().amax(dim=1)
    return err / bf16_ulp(torch, ref.float().abs().amax(dim=1).clamp_min(1e-30))


def merge_partials(torch, o_part, lse_part):
    """fp64 merge of MODE_PARTIAL output: o (S, T, H, D), log2 LSE (S, T, H) -> o (T, H, D), log2 LSE (T, H).
    Empty splits (LSE -inf, o 0) get weight 0."""
    o_part, lse_part = o_part.double(), lse_part.double()
    m = lse_part.amax(0)
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    w = torch.exp2(lse_part - m)
    w_sum = w.sum(0)
    o = (o_part * w[..., None]).sum(0) / w_sum.clamp_min(1e-300)[..., None]
    return o, torch.log2(w_sum) + m


def emulate_partials(torch, s, v, splits, block=64, drop=None):
    """Torch model of the kernel's split assignment (block n -> split n % S) for one row: scores s (N,) in log2
    units, values v (N, D). Returns o (S, 1, 1, D) and log2 LSE (S, 1, 1); `drop` omits one block."""
    n_blocks = -(-s.shape[0] // block)
    o = torch.zeros((splits, 1, 1, v.shape[1]), dtype=torch.float64)
    lse = torch.full((splits, 1, 1), float("-inf"), dtype=torch.float64)
    for sp in range(splits):
        idx = torch.cat([torch.arange(b * block, min((b + 1) * block, s.shape[0]))
                         for b in range(sp, n_blocks, splits) if b != drop] or [torch.zeros(0, dtype=torch.long)])
        if idx.numel():
            lse[sp] = torch.logsumexp(s[idx].double() * math.log(2), 0) / math.log(2)
            o[sp, 0, 0] = torch.softmax(s[idx].double() * math.log(2), 0) @ v[idx].double()
    return o, lse


def cpu_smoke_merge(torch):
    gen = torch.Generator().manual_seed(SEED)
    for n, splits in ((5000, 6), (93 + 8192, 14), (130, 31), (64, 3)):
        s, v = torch.randn(n, generator=gen) * 0.7, torch.randn((n, D), generator=gen)
        o, lse2 = merge_partials(torch, *emulate_partials(torch, s, v, splits))
        full_lse = torch.logsumexp(s.double() * math.log(2), 0)
        assert abs(lse2.item() * math.log(2) - full_lse.item()) < 1e-12, (n, splits)
        assert torch.allclose(o[0, 0], torch.softmax(s.double() * math.log(2), 0) @ v.double(), atol=1e-12)
        if n > 128:  # one dropped block is far outside LSE_TOL
            _, lse_drop = merge_partials(torch, *emulate_partials(torch, s, v, splits, drop=1))
            assert abs(lse_drop.item() - lse2.item()) * math.log(2) > 10 * LSE_TOL, (n, splits)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output", type=Path, nargs="?")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--trials", type=int, default=TRIALS)
    args = ap.parse_args()
    import torch

    if args.cpu_smoke:
        for name, reqs, pad in CASES:
            small = [(q, min(p, 300)) for q, p in reqs]
            case = Case(torch, small, pad, SEED, "cpu")
            req = case.prefill_reqs[-1]
            y = reference_rows(torch, case, req, sample_tokens(small[req][0])[:2])
            assert y.shape == (min(2, len(sample_tokens(small[req][0]))), H * D) and torch.isfinite(y).all()
            sink = case.sinks[case.starts[req]: case.starts[req + 1]].float().mean(1)
            want = torch.tensor([math.log(small[req][1] + t + 1) + 0.125 for t in range(small[req][0])])
            assert (sink - want).abs().mean() < 0.3  # N(0, 1) per head, averaged over 12 heads
        cpu_smoke_merge(torch)
        print("cpu smoke passed")
        return
    if args.output is None:
        ap.error("output is required")
    import vllm
    from vllm.models.inkling2.nvidia import attention as a28
    from vllm.models.inkling2.nvidia.ops import attention_prefill_sm120 as P
    from vllm.models.inkling2.nvidia.ops import attention_sm90 as sm90
    from vllm.models.inkling2.nvidia.ops import use_sm100_kernels
    from vllm.utils.platform_utils import num_compute_units

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 12 or use_sm100_kernels():
        ap.error("run inside the r28 image on one SM12x GPU")
    spec = importlib.util.spec_from_file_location(
        "vllm.models.inkling2.nvidia._r26_attention", HERE / "vendor/r26/nvidia/attention.py")
    a26 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = a26
    spec.loader.exec_module(a26)
    torch.cuda.set_device(0)
    sms = num_compute_units()
    report = {"gpu": torch.cuda.get_device_name(0), "sms": sms, "vllm": vllm.__version__, "torch": torch.__version__,
              "flags_at_boot": [P.FLAGS.split, P.FLAGS.short], "trials": args.trials, "cases": [], "failures": []}
    ctx = SimpleNamespace(case=None, md=None)

    def prologue(*a, **k):
        a[21].copy_(ctx.case.q[: a[21].shape[0]])
        a[22].copy_(ctx.case.rel[: a[22].shape[0]])

    for mod in (a26, a28):
        mod.attention_prologue = prologue
        mod.conv_metadata = lambda cs: SimpleNamespace(block_table=None, seq_idx=None, slot_mapping=None,
                                                       query_start=None)
        mod.get_forward_context = lambda: SimpleNamespace(
            attn_metadata=None if ctx.md is None else {"layer": ctx.md})
    classes = {name: type(name, (), {m: mod.Inkling2Attention.__dict__[m] for m in METHODS})
               for name, mod in (("r26", a26), ("r28", a28))}

    def layer(which, case, is_local=False):
        obj = classes[which]()
        obj.__dict__.update(
            prefix="layer", is_local=is_local, num_heads=H, num_kv_heads=KVH, head_dim=D, d_rel=DREL,
            scaling=D ** -0.5, sliding_window=1024, rel_extent=1024, fp8_kv=True, pass_caches=[],
            max_decode_query_len=8, conv_states=(SimpleNamespace(kv_cache=None),), kv_cache=case.kv_cache,
            k_sconv=SimpleNamespace(conv_weight=None), v_sconv=SimpleNamespace(conv_weight=None), q_scale=None,
            r_scale=None, rel_proj_shifted=None, qk_clip=0.0, rel_clip=0.0, eps=0.0)
        return obj

    def run(which, case, flags=(False, False), is_local=False, md=True, output=None):
        P.FLAGS.set(*flags)
        ctx.case, ctx.md = case, case.md if md else None
        out = output if output is not None else torch.full((case.T, H * D), float("nan"), dtype=torch.bfloat16,
                                                           device="cuda")
        r = torch.zeros((case.T, H * DREL), dtype=torch.bfloat16, device="cuda")
        layer(which, case, is_local)._attention(None, torch.zeros((case.T, H * D), dtype=torch.bfloat16,
                                                                  device="cuda"),
                                                r, case.gate, case.sinks, None, None, None, None, None, out, 0)
        torch.cuda.synchronize()
        return out

    returns = []  # what prefill_attention returned during the last run() (r28 only calls it with a flag on)
    real_prefill = P.prefill_attention

    def spy(*a, **k):
        returns.append(real_prefill(*a, **k))
        return returns[-1]

    P.prefill_attention = spy

    def run_spied(*a, **k):
        returns.clear()
        out = run(*a, **k)
        return out, list(returns)

    def check(cond, what):
        if not cond:
            report["failures"].append(what)
            print("FAIL", what, flush=True)
        return cond

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1) + "\n")

    def kernel_fp32(case, splits, qscale):
        """Review P1-2: the image's split kernel at op level vs r26's rel_attention on the prefill slice, in fp32/fp64:
        partials merged in fp64; max |dLSE| (natural log) and max |do| / per-(token, head) max |out_r26|."""
        md, dr, nd = case.md, case.decode_rows, case.prefill_reqs.start
        nt = case.nt - dr
        q = (case.q[dr:dr + nt].float() * qscale).to(torch.bfloat16)
        rel = (case.rel[dr:].float() * qscale).to(torch.bfloat16)
        kc, vc = case.raw.view(torch.float8_e4m3fn).split(D, dim=-1)
        cu = md.query_start_loc[nd:] - dr if dr else md.query_start_loc[nd:]
        common = dict(block_table=md.block_table[nd:], cache_seqlens=md.seq_lens[nd:], cu_seqlens_q=cu,
                      max_query_len=md.max_query_len, softmax_scale=D ** -0.5)
        f32 = torch.float32
        out = torch.empty((nt, H, D), dtype=f32, device="cuda")
        lse = torch.empty((H, nt), dtype=f32, device="cuda")
        sm90.rel_attention(q, kc, vc, out, lse, rel, **common, window=0, num_splits=1, mode=sm90.MODE_OUT_LSE)
        if splits == 1:
            o = torch.empty_like(out)
            l_nat = torch.empty_like(lse)
            P._launch(P._rel_prefill_kernel, q, kc, vc, o, l_nat, rel, **common, num_splits=1,
                      mode=sm90.MODE_OUT_LSE, block_m=P.BLOCK_M, FAST_PREFIX=True)
            o, l_nat = o.double(), l_nat.double()
        else:
            o_part = torch.empty((splits, nt, H, D), dtype=f32, device="cuda")
            lse_part = torch.empty((splits, nt, H), dtype=f32, device="cuda")
            P._launch(P._rel_prefill_kernel, q, kc, vc, o_part, lse_part, rel, **common, num_splits=splits,
                      mode=sm90.MODE_PARTIAL, block_m=P.BLOCK_M, FAST_PREFIX=True)
            o, lse2 = merge_partials(torch, o_part, lse_part)
            l_nat = (lse2 * math.log(2)).t()
        torch.cuda.synchronize()
        dlse = (l_nat - lse.double()).abs().max().item()
        row = out.double().abs().amax(dim=2).clamp_min(1e-30)
        do = ((o - out.double()).abs().amax(dim=2) / row).max().item()
        return {"splits": splits, "max_dlse": dlse, "max_o_rel": do, "finite": bool(torch.isfinite(o).all().item())}

    with torch.inference_mode():
        for name, reqs0, pad in CASES:
            for trial in range(args.trials):
                rng = random.Random(SEED + trial)
                reqs = [(q, p + (rng.randrange(1, PAGE) if trial and p else 0)) for q, p in reqs0]
                tag = f"{name}/t{trial}"
                cell = {"case": name, "trial": trial, "reqs": reqs}
                try:
                    case = Case(torch, reqs, pad, SEED + 1000 * trial + len(name), "cuda")
                    nd = case.prefill_reqs.start
                    plan_args = (case.md.query_lens_cpu[nd:], case.md.seq_lens_cpu[nd:], case.md.max_query_len, G,
                                 KVH, sms)
                    cell["plan"] = {k: P.plan_prefill(*plan_args, *f) for k, f in FLAGSETS.items()}
                    off, rets = run_spied("r28", case)
                    check(rets == [], f"{tag}: flags off reached prefill_attention")
                    check(not off[: case.nt].isnan().any().item(), f"{tag}: off left rows unwritten")
                    check(torch.equal(off.view(torch.int16), run("r26", case).view(torch.int16)),
                          f"{tag}: r28 flags off != r26")
                    for key, flags in FLAGSETS.items():
                        y, rets = run_spied("r28", case, flags)
                        plan = cell["plan"][key]
                        check(rets == [plan is not None], f"{tag}: {key} engaged {rets}, plan {plan}")
                        if key == "short":
                            check(torch.equal(y.view(torch.int16), off.view(torch.int16)), f"{tag}: SHORT not bitwise")
                            continue
                        dr = case.decode_rows
                        ok = torch.equal(y[:dr].view(torch.int16), off[:dr].view(torch.int16))
                        ok &= torch.equal(y[case.nt:].view(torch.int16), off[case.nt:].view(torch.int16))
                        check(ok, f"{tag}: {key} changed decode or padding rows")
                        ulps = row_ulps(torch, y[dr:case.nt], off[dr:case.nt]).max().item()
                        check(ulps <= SPLIT_ROW_ULPS, f"{tag}: {key} {ulps:.2f} row ulps from today")
                        eq = (y[dr:case.nt].view(torch.int16) == off[dr:case.nt].view(torch.int16)).float().mean()
                        err = (y[dr:case.nt].float() - off[dr:case.nt].float()).abs().max().item()
                        cell[key] = {"max_abs_vs_today": err, "max_row_ulps_vs_today": ulps, "frac_equal": eq.item()}
                        if plan is not None and plan[2] > 1:  # a split that engaged must show its rounding
                            check(eq.item() < 1.0, f"{tag}: {key} S={plan[2]} bitwise equal to today (not engaged?)")
                        if trial == 0 and cell["plan"][key] is not None and cell["plan"][key][0]:
                            worst = {"today": 0.0, "candidate": 0.0, "today_row_ulps": 0.0, "candidate_row_ulps": 0.0}
                            for req in case.prefill_reqs:
                                toks = sample_tokens(reqs[req][0])
                                ref = reference_rows(torch, case, req, toks)
                                rows = [case.starts[req] + t for t in toks]
                                worst["today"] = max(worst["today"], (off[rows].float() - ref).abs().max().item())
                                worst["candidate"] = max(worst["candidate"], (y[rows].float() - ref).abs().max().item())
                                for who, got in (("today", off), ("candidate", y)):
                                    worst[f"{who}_row_ulps"] = max(worst[f"{who}_row_ulps"],
                                                                   row_ulps(torch, got[rows], ref).max().item())
                            cell[key]["ref_max_abs"] = worst
                            # The reference itself: today = its bf16 rounding (half an ulp) + p rounded to bf16 before PV.
                            check(worst["today_row_ulps"] <= 2.0, f"{tag}: today far from the fp32 reference "
                                  f"({worst['today_row_ulps']:.2f} row ulps: reference bug?)")
                            check(worst["candidate_row_ulps"] <= max(2 * worst["today_row_ulps"], 2.0),
                                  f"{tag}: {key} further from the fp32 reference than 2x today (row ulps)")
                    plan = cell["plan"]["split"]
                    if plan is not None and plan[0]:
                        cell["kernel_fp32"] = {}
                        for qscale in KERNEL_QSCALES:
                            res = kernel_fp32(case, plan[2], qscale)
                            cell["kernel_fp32"][f"q{qscale:g}"] = res
                            check(res["finite"] and res["max_dlse"] <= LSE_TOL,
                                  f"{tag}: split kernel LSE {res['max_dlse']:.2e} from r26 (q x{qscale:g}, S={plan[2]})")
                            check(res["max_o_rel"] <= O_REL_TOL,
                                  f"{tag}: split kernel out {res['max_o_rel']:.2e} of row max from r26 (q x{qscale:g})")
                    local_off = run("r28", case, is_local=True)
                    for key, flags in FLAGSETS.items():
                        y, rets = run_spied("r28", case, flags, is_local=True)
                        check(rets == [], f"{tag}: sliding layer reached prefill_attention under {key}")
                        check(torch.equal(y.view(torch.int16), local_off.view(torch.int16)),
                              f"{tag}: sliding layer changed by {key}")
                except Exception:
                    cell["error"] = traceback.format_exc()[-2000:]
                    check(False, f"{tag}: exception")
                report["cases"].append(cell)
                print(json.dumps({k: v for k, v in cell.items() if k != "reqs"})[:400], flush=True)
                save()

        # CUDA graph capture with SPLIT on: r26's launch is recorded and replays like eager off.
        try:
            case = Case(torch, [(2048, 32768)], 0, SEED, "cuda")
            off = run("r28", case)
            static = torch.zeros((case.T, H * D), dtype=torch.bfloat16, device="cuda")
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                _, warm = run_spied("r28", case, (True, False), output=static)  # warm-up (compiles), split engages
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            static.zero_()
            P.FLAGS.set(True, False)
            ctx.case, ctx.md = case, case.md
            r = torch.zeros((case.T, H * DREL), dtype=torch.bfloat16, device="cuda")
            x = torch.zeros((case.T, H * D), dtype=torch.bfloat16, device="cuda")
            returns.clear()
            with torch.cuda.graph(graph):
                layer("r28", case)._attention(None, x, r, case.gate, case.sinks, None, None, None, None, None,
                                              static, 0)
            graph.replay()
            torch.cuda.synchronize()
            report["graph"] = {"warm_up": warm, "during_capture": list(returns)}
            check(warm == [True] and returns == [False], "graph: no split eagerly, or no fallback while capturing")
            check(torch.equal(static.view(torch.int16), off.view(torch.int16)), "graph: replay != eager off")
        except Exception:
            report["graph"] = {"error": traceback.format_exc()[-2000:]}
            check(False, "graph: exception")

        # Profile-style call (no attention metadata): SPLIT reserves the workspace in the allocator peak.
        try:
            case = Case(torch, [(2048, 0)], 0, SEED, "cuda")
            peaks, raw = {}, {}
            for key, flags in (("off", (False, False)), ("split", (True, False)), ("off_again", (False, False))):
                y = None
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                y = run("r28", case, flags, md=False)
                peak = torch.cuda.max_memory_allocated()
                peaks[key] = peak - base
                raw[key] = {"base": base, "peak": peak}
                check(not y.any().item(), f"profile/{key}: output not zero")
                del y
            want = P.SPLIT_ROWS * H * (D + 1) * 4
            # Review P2-1: with SPLIT on, the reservation precedes r26's out/lse, so the peak rises by the reservation
            # minus r26's own out + lse (fails when nothing is reserved, unlike the old peak >= reserved).
            r26_out_lse = case.T * H * D * 4 + H * case.T * 4
            report["profile_peak_bytes"] = {**peaks, "reserved": want, "r26_out_lse": r26_out_lse, "raw": raw}
            check(peaks["split"] - max(peaks["off"], peaks["off_again"]) >= want - r26_out_lse,
                  "profile: workspace not in the allocator peak")
        except Exception:
            report["profile"] = {"error": traceback.format_exc()[-2000:]}
            check(False, "profile: exception")
    P.FLAGS.set(*report["flags_at_boot"])
    report["passed"] = not report["failures"]
    save()
    print(f"{'PASSED' if report['passed'] else 'FAILED'}: {len(report['failures'])} failures, {len(report['cases'])}"
          f" case-trials -> {args.output}")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
