"""Opt-in prefill attention for Inkling2 full-attention layers on the r26 image (overlay r28, default off).

Usage: python3 patch_prefill_split.py [--dry-run] /usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia

Edits models/inkling2/nvidia/attention.py (three insertions) and writes ops/attention_prefill_sm120.py, whose kernel
is generated here from r26's ops/attention_sm90.py `_rel_attention_kernel` plus the bias-free prefix loop of the
prefill attention bench (bench/results/20261201T015020Z-inkling2-prefill-attn-bench/prefill_attn_bench.py, SIG/LOOP
edits, verbatim) and a rename. ops/attention_sm90.py and ops/attention.py are only read (sha256-pinned): r26's
kernels, launchers and the decode path are not touched.

VLLM_INKLING_PREFILL_SPLIT=1 / VLLM_INKLING_PREFILL_SHORT=1: see the module docstring below. Both unset: the layer's
prefill branch is r26's after one attribute read. Every input is checked and every output computed (and its sha256
compared with the pin) before anything is written; a re-run on a patched tree is a no-op.
"""
import ast
import hashlib
import sys
from pathlib import Path

ATTN = "attention.py"
SM90 = "ops/attention_sm90.py"
OPS_ATTN = "ops/attention.py"
NEW = "ops/attention_prefill_sm120.py"

# r26 = served r14 (no overlay touches these files) + vllm#69452 on attention_sm90.py (blob c1bbac688545).
EXPECT = {
    ATTN: "6ca5999f5f6254b88e0b6d55840c255603e80a03b004bee16f681bc3bd9a27b5",
    SM90: "5b5faa4eb8ccb083744a1d3277fafa3d90006331a66e1f1cd70f32faccc7946f",
    OPS_ATTN: "2c18a3c6697a10dd0702c2563ef0eb12d7e3f6232d5369848ae9c13c004896c4",
}
AFTER = {
    ATTN: "e222242cbaf5db2f97efc08069d535f6d2449e64189f286aee0de0a4d88db3c0",
    # The served image's module (sha256 da0eb12f...) differs from this one in two docstring/comment lines only: it
    # named the author's design directory and notes file where this names docker/patch_prefill_split.py and the bench.
    NEW: "3e0dd998e5296c07213367d92b20d56cbfa3133457db66bd8d921a0239be1bc4",
}

ATTN_EDITS = [
    (
        "from .ops.attention_sm90 import MODE_OUT_LSE, rel_attention\n",
        "from .ops.attention_sm90 import MODE_OUT_LSE, rel_attention\n"
        "from .ops import attention_prefill_sm120 as prefill_sm120  # overlay r28\n",
    ),
    (
        "        forward_context[prefix] = self\n"
        "        if vllm_config.kernel_config.enable_jit_warmup and use_sm100_kernels():\n",
        "        forward_context[prefix] = self\n"
        "        prefill_sm120.log_flags()  # overlay r28: one line per worker process\n"
        "        if vllm_config.kernel_config.enable_jit_warmup and use_sm100_kernels():\n",
    ),
    (
        "        if num_decode_tokens < num_tokens:\n"
        "            out = q.new_empty(\n",
        "        if num_decode_tokens < num_tokens:\n"
        "            # Overlay r28: opt-in prefill attention for full layers (VLLM_INKLING_PREFILL_SPLIT,\n"
        "            # VLLM_INKLING_PREFILL_SHORT). Flags off: r26's branch below after one attribute read.\n"
        "            if (\n"
        "                prefill_sm120.FLAGS.active\n"
        "                and not self.is_local\n"
        "                and prefill_sm120.prefill_attention(\n"
        "                    self,\n"
        "                    md,\n"
        "                    kv_cache,\n"
        "                    clipped_q[num_decode_tokens:],\n"
        "                    rel_logits[num_decode_tokens:],\n"
        "                    gate[num_decode_tokens:],\n"
        "                    sinks[num_decode_tokens:],\n"
        "                    output[num_decode_tokens:],\n"
        "                    num_decodes,\n"
        "                )\n"
        "            ):\n"
        "                return\n"
        "            out = q.new_empty(\n",
    ),
]

# ---- the generated module ------------------------------------------------------------------------------------------
KERNEL_START = (
    '@triton.jit(do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"])\n'
    "def _rel_attention_kernel(\n"
)
KERNEL_END = "\n\ndef _block_m("
# The bench's FAST_PREFIX edits (bench/results/20261201T015020Z-inkling2-prefill-attn-bench/prefill_attn_bench.py:122-162),
# verbatim.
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
RENAME = ("def _rel_attention_kernel(\n", "def _rel_prefill_kernel(\n")

MODULE_HEAD = '''# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlay r28 (docker/patch_prefill_split.py): opt-in prefill attention for Inkling2 full-attention layers
on the Triton path (SM90 / SM12x). Generated by patch_prefill_split.py; both flags default off.

`Inkling2Attention._attention` calls `prefill_attention` for the prefill part of a full layer's batch only when a flag
is on; it returns False to leave the chunk to r26's code (sliding layers, SM100, CUDA-graph capture, profile runs,
shallow or tiny chunks).

VLLM_INKLING_PREFILL_SPLIT=1: chunks whose deepest request has >= SPLIT_MIN_KEYS keys run `_rel_prefill_kernel` below
(r26's `_rel_attention_kernel` plus a bias-free loop over the key blocks >= rel_extent behind every row of a tile)
with the keys split S ways (MODE_PARTIAL); the decode path's `_rel_decode_combine_kernel` merges the partials and
applies the gate and sink (instead of `gate_sink`). S is a wave plan over the launch's live CTAs. Not bitwise: the
fp32 merge order changes, and the bias-free loop alone measured 99.9994 % equal.
VLLM_INKLING_PREFILL_SHORT=1: launches that r26 tiles at BLOCK_M=128 and whose BLOCK_M=64 grid fits in one wave run
r26's own `_rel_attention_kernel` at BLOCK_M=64 (BLOCK_N 64, 4 warps, 2 stages by r26's rule): bitwise (measured).
With both on, SPLIT takes the deep chunks and SHORT the shallow ones.
"""

import functools
import os

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

from . import use_sm100_kernels
from .attention import _rel_decode_combine_kernel, gate_sink
from .attention_sm90 import (  # noqa: F401 (_SHEAR_TILE, _load_fp8_kv, _sigmoid: globals of the kernel below)
    _SHEAR_TILE,
    MODE_OUT_LSE,
    MODE_PARTIAL,
    _block_m,
    _load_fp8_kv,
    _rel_attention_kernel,
    _sigmoid,
)

logger = init_logger(__name__)

SPLIT_ENV = "VLLM_INKLING_PREFILL_SPLIT"
SHORT_ENV = "VLLM_INKLING_PREFILL_SHORT"
# Shallowest cached depth the bench measured a split gain at (the prefill attention bench: 8K, 1.83x).
SPLIT_MIN_KEYS = 8192
# Workspace cap: split count x prefill tokens of one launch's fp32 partials (6 x a 2,048-token chunk). At 12 heads x
# 128 that is 12,288 x 12 x 129 x 4 B = 76 MB; profile runs reserve it once per full layer (see prefill_attention).
SPLIT_ROWS = 6 * 2048
# No multiple of 16: Triton specializes int arguments divisible by 16, so S = 16 would compile the big kernel again.
SPLITS = tuple(s for s in range(1, 32) if s % 16)
BLOCK_M = 128  # r26's tile for chunks of more than 21 tokens (attention_sm90.py:234-236)
SHORT_BLOCK_M = 64


def _env_flag(name: str) -> bool:
    raw = os.environ.get(name, "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"{name}={raw!r}: expected 0 or 1")


class Flags:
    def __init__(self, split: bool, short: bool) -> None:
        self.set(split, short)

    def set(self, split: bool, short: bool) -> None:
        self.split, self.short, self.active = split, short, split or short


FLAGS = Flags(_env_flag(SPLIT_ENV), _env_flag(SHORT_ENV))


@functools.cache
def log_flags() -> None:
    state = f"{SPLIT_ENV}={int(FLAGS.split)} {SHORT_ENV}={int(FLAGS.short)}"
    if use_sm100_kernels():
        logger.info("Inkling2 prefill attention (overlay r28): %s, inert on SM100 (tml_fa4)", state)
        return
    logger.info(
        "Inkling2 prefill attention (overlay r28): %s (split: chunks over >= %d keys, S x tokens <= %d; "
        "short: BLOCK_M 64 when its grid fits one wave); full-attention layers only",
        state,
        SPLIT_MIN_KEYS,
        SPLIT_ROWS,
    )


def _cdiv(a, b):
    return -(-a // b)


def plan_splits(ctas: int, num_sms: int, num_tokens: int, max_rows: int = SPLIT_ROWS, tol: float = 1.02) -> int:
    """Smallest S of SPLITS (S x num_tokens <= max_rows) within `tol` of the best wave-quantized CTA time
    `ceil(ctas * S / num_sms) / S`, at one CTA per SM (r26's 128-row prefill tile: 255 registers, measured)."""
    cost = {s: _cdiv(ctas * s, num_sms) / s for s in SPLITS if s == 1 or s * num_tokens <= max_rows}
    best = min(cost.values())
    return min(s for s, c in cost.items() if c <= tol * best)


def plan_prefill(
    query_lens: np.ndarray,
    seq_lens: np.ndarray,
    max_query_len: int,
    group: int,
    num_kv_heads: int,
    num_sms: int,
    split: bool,
    short: bool,
) -> tuple[bool, int, int] | None:
    """Return `(fast_kernel, block_m, num_splits)` for one full-layer prefill launch, or None for r26's launch.

    `query_lens` / `seq_lens`: host copies for the launch's requests. A CTA is one (request, 128-row query tile,
    KV head); tiles past a request's last token exit at once and are not counted.
    """
    num_tokens = int(query_lens.sum())
    if num_tokens == 0 or _block_m(max_query_len, group) != BLOCK_M:
        return None
    if split and int(seq_lens.max()) >= SPLIT_MIN_KEYS:
        ctas = num_kv_heads * int(_cdiv(query_lens, BLOCK_M // group).sum())
        return True, BLOCK_M, plan_splits(ctas, num_sms, num_tokens)
    if short and num_kv_heads * int(_cdiv(query_lens, SHORT_BLOCK_M // group).sum()) <= num_sms:
        return False, SHORT_BLOCK_M, 1
    return None


def _launch(
    kernel,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    rel_logits: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    num_splits: int,
    mode: int,
    block_m: int,
    **constexprs,
) -> None:
    """attention_sm90.rel_attention's launch (attention_sm90.py:269-343) for a full layer (window 0, relative bias,
    MODE_OUT_LSE or MODE_PARTIAL), with the tile height given; BLOCK_N and num_warps follow r26's rule."""
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(2) == 1
    assert rel_logits.stride(1) == rel_logits.shape[2] and rel_logits.stride(2) == 1
    if mode == MODE_OUT_LSE:
        out_strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    else:
        assert mode == MODE_PARTIAL and out.is_contiguous() and lse.is_contiguous()
        out_strides = (0, 0, 0, 0)
    grid = (
        triton.cdiv(max_query_len, block_m // group),
        num_kv_heads * num_splits,
        cache_seqlens.shape[0],
    )
    kernel[grid](
        q,
        key_cache,
        value_cache,
        rel_logits,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        lse,
        q,  # Gate and Sink: unused outside MODE_GATED; r26 passes q (attention_sm90.py:285-287)
        q,
        softmax_scale,
        num_tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        rel_logits.stride(0),
        block_table.stride(0),
        *out_strides,
        q.stride(0),
        q.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=rel_logits.shape[2] - 256,
        PAGE=page,
        WINDOW=0,
        DRAFT=False,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,
        num_warps=8 if block_m >= 128 else 4,
        num_stages=2,
        **constexprs,
    )


def prefill_attention(
    layer,
    md,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    output: torch.Tensor,
    num_decodes: int,
) -> bool:
    """Write the gated bf16 attention output of the prefill part of a full layer's batch (`q`, `rel_logits`, `gate`,
    `sinks` and `output` are its slices, as attention.py:491-525 passes them to `_fa4_attention` / `gate_sink`).

    Returns False, having written nothing, to leave the chunk to r26's code.
    """
    if use_sm100_kernels() or (q.is_cuda and torch.cuda.is_current_stream_capturing()):
        # Under a capture r26's launch is recorded, as before (no length-dependent plan or workspace in a graph).
        return False
    num_heads, head_dim = layer.num_heads, layer.head_dim
    if md is None:
        if FLAGS.split:
            # Profile / dummy run (no attention metadata, so r26 zero-fills): allocate the largest partial workspace
            # once so the profiled peak, and hence the KV pool, accounts for it. Freed at once.
            q.new_empty((SPLIT_ROWS, num_heads, head_dim + 1), dtype=torch.float32)
        return False
    num_decode_tokens = md.num_decode_tokens if num_decodes else 0  # as _fa4_attention
    nt = md.num_actual_tokens - num_decode_tokens
    plan = plan_prefill(
        md.query_lens_cpu[num_decodes:],
        md.seq_lens_cpu[num_decodes:],
        md.max_query_len,
        num_heads // layer.num_kv_heads,
        layer.num_kv_heads,
        num_compute_units(),
        FLAGS.split,
        FLAGS.short,
    )
    if plan is None:
        return False
    fast, block_m, num_splits = plan
    key_cache, value_cache = layer._split_kv_cache(kv_cache)
    cu_seqlens_q = md.query_start_loc[num_decodes:]
    if num_decodes:
        cu_seqlens_q = cu_seqlens_q - num_decode_tokens
    launch = functools.partial(
        _launch,
        _rel_prefill_kernel if fast else _rel_attention_kernel,
        q[:nt],
        key_cache,
        value_cache,
        block_table=md.block_table[num_decodes:],
        cache_seqlens=md.seq_lens[num_decodes:],
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=md.max_query_len,
        softmax_scale=layer.scaling,
        num_splits=num_splits,
        block_m=block_m,
        **({"FAST_PREFIX": True} if fast else {}),
    )
    num_rows = q.shape[0]
    if num_splits == 1:  # r26's sequence (attention.py:492-525, 610-628) with this plan's kernel and tile
        out = q.new_empty((num_rows, num_heads, head_dim), dtype=torch.float32)
        lse = q.new_empty((num_heads, num_rows), dtype=torch.float32)
        launch(out, lse, rel_logits, mode=MODE_OUT_LSE)
        out[nt:].zero_()
        lse[:, nt:].zero_()
        gate_sink(out, gate, lse.t(), sinks, output)
        return True
    o_part = q.new_empty((num_splits, nt, num_heads, head_dim), dtype=torch.float32)
    lse_part = q.new_empty((num_splits, nt, num_heads), dtype=torch.float32)
    launch(o_part, lse_part, rel_logits, mode=MODE_PARTIAL)
    # The decode path's merge (ops/attention.py:1276-1299); rows >= nt (padding) come out zero.
    if num_rows * num_heads >= 512:
        block_d, num_warps = head_dim, 2 if num_splits > 32 else 1
    else:
        block_d, num_warps = 32, 4
    _rel_decode_combine_kernel[(num_rows, num_heads, head_dim // block_d)](
        o_part,
        lse_part,
        gate,
        sinks,
        output,
        nt,
        nt,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        D=head_dim,
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        BLOCK_D=block_d,
        GATED=True,
        num_warps=num_warps,
        launch_pdl=True,
    )
    return True


# r26's _rel_attention_kernel (ops/attention_sm90.py) with the bench's FAST_PREFIX loop, renamed.
'''


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_once(source: str, old: str, new: str, where: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"{where}: anchor matched {count} times: {old[:90]!r}")
    return source.replace(old, new, 1)


def generate_module(sm90_source: str) -> str:
    start = sm90_source.find(KERNEL_START)
    end = sm90_source.find(KERNEL_END, start)
    if start < 0 or end < 0 or sm90_source.count(KERNEL_START) != 1:
        raise ValueError(f"{SM90}: _rel_attention_kernel not found")
    kernel = sm90_source[start:end]
    for old, new in ((SIG_OLD, SIG_NEW), (LOOP_OLD, FAST_LOOP), RENAME):
        kernel = replace_once(kernel, old, new, f"{SM90} kernel")
    return MODULE_HEAD + "\n\n" + kernel + "\n"


def patched_attention(source: str) -> str:
    for old, new in ATTN_EDITS:
        source = replace_once(source, old, new, ATTN)
    return source


def apply(root: Path, dry_run: bool = False) -> dict:
    data = {name: (root / name).read_bytes() for name in EXPECT}
    new_path = root / NEW
    if sha(data[ATTN]) == AFTER[ATTN]:
        if new_path.is_file() and sha(new_path.read_bytes()) == AFTER[NEW]:
            print(f"prefill-split: already patched {root / ATTN}")
            print(f"prefill-split: already patched {new_path}")
            return {}
        raise ValueError(f"{root / ATTN} is patched but {new_path} is missing or differs")
    for name, expected in EXPECT.items():
        if sha(data[name]) != expected:
            raise ValueError(f"{root / name}: sha256 {sha(data[name])} is not the r26 input {expected}")
    if new_path.exists():
        raise ValueError(f"{new_path} exists on an unpatched tree")
    outputs = {
        root / ATTN: patched_attention(data[ATTN].decode()).encode(),
        new_path: generate_module(data[SM90].decode()).encode(),
    }
    for (path, out), name in zip(outputs.items(), (ATTN, NEW)):
        ast.parse(out, filename=str(path))
        if sha(out) != AFTER[name]:
            raise ValueError(f"{path}: output sha256 {sha(out)} != pinned {AFTER[name]}")
    if not dry_run:
        # All inputs checked and all outputs computed before any write: a refusal leaves the tree untouched.
        for path, out in outputs.items():
            path.write_bytes(out)
            print(f"prefill-split: patched {path}")
    return {str(path): sha(out) for path, out in outputs.items()}


def main():
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    if len(args) != 1:
        sys.exit(__doc__)
    try:
        out = apply(Path(args[0]), dry_run="--dry-run" in sys.argv)
    except (ValueError, OSError, SyntaxError) as exc:
        sys.exit(f"prefill-split: REFUSED: {exc}")
    for path, digest in out.items():
        print(f"prefill-split: output sha256 {digest} {path}")


if __name__ == "__main__":
    main()
