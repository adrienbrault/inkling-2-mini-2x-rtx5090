# SPDX-License-Identifier: Apache-2.0
"""TP2 packets for Inkling's standard probabilistic DSpark verifier."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import os

import numpy as np
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.batch_shard import (
    gather_sampler_output,
    get_tp_pynccl_comm,
    shard_owners,
)
from vllm.v1.worker.gpu.sample.gumbel import (
    apply_temperature,
    gumbel_noised_argmax,
    tl_rand32,
)
from vllm.v1.worker.gpu.sample.inkling_draftshard import verifier_plan
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)

logger = init_logger(__name__)
STATS = 8192
RECOVERY = 1024
LOG_INTERVAL = 32
BASE_ROW_WORDS = 11
STEP_VOTE_WORDS = BASE_ROW_WORDS + 5  # Status, transport, packet-ready and two signature words.
NO_LOGPROBS_DIMS = (-1, -1)
# First packet per-row header. IDs and seed words are int32 bitcasts.
P_TOKEN, Q_TOKEN, SEED_LO, SEED_HI, BONUS_KEY = range(5)
TILES = BONUS_KEY + 2
# Row plan columns are slot, draft step, request end, left fragment, right fragment.
# Request plan columns are start, end, slot, and owner | (skip masked tiles << 1).
ROW_FIELDS = 5
REQ_FIELDS = 4

_STATS = tl.constexpr(STATS)
_RECOVERY = tl.constexpr(RECOVERY)
_ROW_FIELDS = tl.constexpr(ROW_FIELDS)
_REQ_FIELDS = tl.constexpr(REQ_FIELDS)
_P_TOKEN = tl.constexpr(P_TOKEN)
_Q_TOKEN = tl.constexpr(Q_TOKEN)
_SEED_LO = tl.constexpr(SEED_LO)
_SEED_HI = tl.constexpr(SEED_HI)
_BONUS_KEY = tl.constexpr(BONUS_KEY)
_TILES = tl.constexpr(TILES)


@dataclass(frozen=True)
class Layout:
    width: int
    vocab: int

    @property
    def supported(self):
        # Match r10's contiguous physical concatenation and keep whole spans
        # on both devices. The physical row stride aligns tiles and packets.
        # The logical vocabulary can end anywhere in the last masked tile.
        return (
            self.width % 32 == 0
            and self.width % STATS != 0
            and self.width % RECOVERY != 0
            and STATS <= self.width
            and triton.cdiv(self.width, STATS) * STATS < self.vocab <= 2 * self.width
        )

    @property
    def tiles(self):
        return triton.cdiv(self.vocab, STATS)

    @property
    def header(self):
        return triton.cdiv(TILES + 4 * self.tiles, 32) * 32

    def intact(self, rank, tile):
        split = self.width // tile
        if rank == 0:
            return 0, split
        return split + 1, triton.cdiv(self.vocab, tile) - split - 1


def build_plan(layout, slots, counts, owners, temperature, may_mask, needs_logits_processing=None):
    """Replicated host plan in the BatchSharder owner-major order."""
    req_order = np.argsort(owners, kind="stable")
    counts = counts[req_order]
    slots = slots[req_order]
    owners = owners[req_order]
    greedy = temperature[slots] == 0
    ends = np.cumsum(counts, dtype=np.int32)
    starts = ends - counts
    skip = [bool(np.any(may_mask[slots[owners == rank]])) for rank in range(2)]
    flags = owners | (np.asarray(skip, dtype=np.int32)[owners] << 1)
    requests = np.stack((starts, ends, slots, flags), axis=1).astype(np.int32)
    row_ends = np.repeat(ends, counts)
    steps = np.arange(ends[-1], dtype=np.int32) - np.repeat(starts, counts)
    bonus = np.arange(ends[-1]) + 1 == row_ends
    tile = np.where(bonus, RECOVERY, STATS)
    cut = layout.width % tile
    # Non-bonus sampled rows send raw BF16 q after FP32 p. Round q's
    # footprint to keep the next fragment aligned for both load widths.
    with_q = ~bonus & ~np.repeat(greedy, counts)
    p_words = np.stack((cut, tile - cut), axis=1)
    q_words = ((p_words // 2 + 31) // 32) * 32
    lengths = p_words + q_words * with_q[:, None]
    fragment_ends = np.cumsum(lengths, axis=0, dtype=np.int32)
    fragments = fragment_ends - lengths + ends[-1] * layout.header
    rows = np.column_stack((np.repeat(slots, counts), steps, row_ends, fragments))
    sizes = (fragment_ends[-1] + ends[-1] * layout.header).tolist()
    # Stock Triton 3.8 CUDA coalescing for 8192 lanes / four warps:
    # padded FP32 rows select four adjacent lanes per thread; an aligned dense
    # BF16 draft stride raises that to eight. With neither stride aligned it
    # selects one. apply_sampling_params compacts the entire owner's FP32 chunk
    # when any of its requests needs processing. Our admission allows one chunk.
    lanes = 8 if layout.vocab % 16 == 0 else 4
    stats_rows = [(0, int(ends[-1]), lanes)]
    if lanes == 4 and needs_logits_processing is not None:
        needs = needs_logits_processing[slots]
        split = int(np.searchsorted(owners, 1))
        lo = 1 if needs[:split].any() else 4
        hi = 1 if needs[split:].any() else 4
        if split == 0 or split == len(slots) or lo == hi:
            stats_rows[0] = (0, int(ends[-1]), lo if split else hi)
        else:
            boundary = int(ends[split - 1])
            stats_rows = [(0, boundary, lo), (boundary, int(ends[-1]) - boundary, hi)]
    return (requests, rows.astype(np.int32), sizes, bool(greedy.any()),
            bool((~greedy).any()), stats_rows)


@triton.jit
def _proposal(INDICES, IDS, POS, PREFILL, row, step, end, slot):
    next_index = tl.load(INDICES + row + 1, row + 1 < end, 0)
    token = tl.load(IDS + next_index).to(tl.int64)
    pos = tl.load(POS + next_index)
    prefill = tl.load(PREFILL + slot)
    return tl.where((row + 1 < end) & (pos - (step + 1) >= prefill), token, -1)


@triton.jit
def _pack_rows(
    P, Q, Q_BITS, SEND, SEND_BITS, ROWS, INDICES, IDS, POS, PREFILL, TEMP, SEEDS,
    WIDTH: tl.constexpr, VOCAB: tl.constexpr, STEPS: tl.constexpr,
    RANK: tl.constexpr, HEADER: tl.constexpr,
):
    row = tl.program_id(0)
    plan = ROWS + row * _ROW_FIELDS
    slot = tl.load(plan).to(tl.int64)
    step = tl.load(plan + 1)
    end = tl.load(plan + 2)
    frag = tl.multiple_of(tl.load(plan + 3 + RANK), 32)
    bonus = row + 1 == end
    base = tl.where(bonus, WIDTH // _RECOVERY * _RECOVERY, WIDTH // _STATS * _STATS)
    if RANK == 0:
        start = base
        length = WIDTH - base
    else:
        start = WIDTH
        length = tl.where(bonus, _RECOVERY, _STATS) - (WIDTH - base)
    lane = tl.arange(0, _STATS)
    valid = lane < length
    off = start - RANK * WIDTH + lane
    p = tl.load(P + row * WIDTH + off, valid, float("-inf"))
    tl.store(SEND + frag + lane, p, valid)
    seed = tl.load(SEEDS + slot).to(tl.uint64, bitcast=True)
    words = SEND + row * HEADER
    tl.store(words + _SEED_LO, seed.to(tl.uint32).to(tl.float32, bitcast=True))
    tl.store(words + _SEED_HI, (seed >> 32).to(tl.uint32).to(tl.float32, bitcast=True))
    if not bonus and tl.load(TEMP + slot) != 0.0:
        q_offset = (slot * STEPS + step) * WIDTH
        q = tl.load(Q_BITS + q_offset + off, valid, 0)
        tl.store(SEND_BITS + 2 * (frag + length) + lane, q, valid)
        token = _proposal(INDICES, IDS, POS, PREFILL, row, step, end, slot)
        owns = (token >= RANK * WIDTH) & (token < tl.minimum((RANK + 1) * WIDTH, VOCAB))
        if owns:
            off_token = token - RANK * WIDTH
            tl.store(words + _P_TOKEN, tl.load(P + row * WIDTH + off_token))
            tl.store(words + _Q_TOKEN, tl.load(Q + q_offset + off_token).to(tl.float32))


@triton.jit
def _stitch_fragments(LEFT, RIGHT, LEFT_Q, RIGHT_Q, P, Q_BITS, ROWS, TEMP,
                      WIDTH: tl.constexpr, TILE: tl.constexpr, HAS_SAMPLED: tl.constexpr):
    # Materialize the boundary tile before reducing it. The verifier can then
    # load every tile with one aligned vector load, with the draft still BF16.
    row = tl.program_id(0).to(tl.int64)
    plan = ROWS + row * _ROW_FIELDS
    bonus = row + 1 == tl.load(plan + 2)
    if bonus != (TILE == _RECOVERY):
        return
    cut: tl.constexpr = WIDTH % TILE
    f0 = tl.multiple_of(tl.load(plan + 3), 32)
    f1 = tl.multiple_of(tl.load(plan + 4), 32)
    lane = tl.arange(0, TILE)
    low = lane < cut
    p = tl.where(low, tl.load(LEFT + f0 + lane, low, 0.0),
                 tl.load(RIGHT + f1 + lane - cut, ~low, 0.0))
    tl.store(P + row * _STATS + lane, p)
    if HAS_SAMPLED and TILE == _STATS:
        if tl.load(TEMP + tl.load(plan)) != 0.0:
            q = tl.where(low, tl.load(LEFT_Q + 2 * (f0 + cut) + lane, low, 0),
                         tl.load(RIGHT_Q + 2 * (f1 + TILE - cut) + lane - cut, ~low, 0))
            tl.store(Q_BITS + row * _STATS + lane, q)


@gluon.jit
def _tile_max_and_sumexp(logits):
    # Keep the FP32 expression from stock _compute_max_and_sumexp. The
    # explicit layout at the load also fixes the order of its rounded adds.
    maximum = gl.max(logits, axis=0)
    sumexp = gl.where(maximum > float("-inf"), gl.sum(gl.exp(logits - maximum)), 0.0)
    return maximum, sumexp


@gluon.jit
def _tile_argmax_combine(a, i, b, j):
    # Stock tl.max(..., return_indices=True) keeps the first index on ties.
    left = a > b or (a == b and i < j)
    return gl.where(left, a, b), gl.where(left, i, j)


@gluon.jit
def _stats_tiles(
    P, Q, OUT, ROWS, TEMP, row_start,
    WIDTH: gl.constexpr, VOCAB: gl.constexpr, STEPS: gl.constexpr,
    RANK: gl.constexpr, HEADER: gl.constexpr, BLOCKS: gl.constexpr,
    FIRST: gl.constexpr, CROSSING: gl.constexpr, LANES: gl.constexpr,
):
    row = (gl.program_id(0) + row_start).to(gl.int64)
    plan = ROWS + row * _ROW_FIELDS
    if row + 1 == gl.load(plan + 2):
        return
    slot = gl.load(plan).to(gl.int64)
    temp = gl.load(TEMP + slot).to(gl.float32)
    tile = FIRST + gl.program_id(1)
    lane_layout: gl.constexpr = gl.BlockedLayout([LANES], [32], [4], [0])
    lane = gl.arange(0, _STATS, layout=lane_layout)
    columns = tile * _STATS + lane
    local = lane
    stride: gl.constexpr = _STATS if CROSSING else WIDTH
    if not CROSSING:
        local = columns - RANK * WIDTH
    p = gl.load(P + row * stride + local, columns < VOCAB, float("-inf"))
    dst = OUT + row * HEADER + _TILES + tile
    if temp == 0.0:
        score, i = gl.reduce((p, lane), 0, _tile_argmax_combine)
        gl.store(dst, score)
        gl.store(dst + BLOCKS, (tile * _STATS + i).to(gl.int32).to(gl.float32, bitcast=True))
    else:
        pmax, psum = _tile_max_and_sumexp(p)
        step = gl.load(plan + 1)
        if CROSSING:
            q = gl.load(Q + row * _STATS + local, columns < VOCAB, float("-inf")).to(gl.float32)
        else:
            q = gl.load(Q + (slot * STEPS + step) * WIDTH + local,
                        columns < VOCAB, float("-inf")).to(gl.float32)
        qmax, qsum = _tile_max_and_sumexp(q / temp)
        gl.store(dst, pmax)
        gl.store(dst + BLOCKS, psum)
        gl.store(dst + 2 * BLOCKS, qmax)
        gl.store(dst + 3 * BLOCKS, qsum)


@triton.jit
def _tile_plane(LEFT, RIGHT, row, plane, i, HEADER: tl.constexpr,
                BLOCKS: tl.constexpr, LEFT_LAST: tl.constexpr, DEFAULT: tl.constexpr):
    base = row * HEADER + _TILES + plane * BLOCKS + i
    left = tl.load(LEFT + base, i <= LEFT_LAST, DEFAULT)
    right = tl.load(RIGHT + base, (i > LEFT_LAST) & (i < BLOCKS), DEFAULT)
    return tl.where(i <= LEFT_LAST, left, right)


@triton.jit
def _ordered_lse(maxes, sums):
    # Same FP32 expression and power-of-two vector as _compute_global_logsumexp.
    maximum = tl.max(maxes, axis=0)
    return maximum + tl.log(tl.sum(sums * tl.exp(maxes - maximum)))


@triton.jit
def _safe_key(x):
    # r10 sanitizes the computed tile maximum, not the input logit lanes.
    return tl.where(x != x, float("-inf"), x)


@triton.jit
def _owner_seed(LEFT, RIGHT, row, owner, HEADER: tl.constexpr):
    header = LEFT + row * HEADER
    if owner == 1:
        header = RIGHT + row * HEADER
    lo = tl.load(header + _SEED_LO).to(tl.uint32, bitcast=True).to(tl.uint64)
    hi = tl.load(header + _SEED_HI).to(tl.uint32, bitcast=True).to(tl.uint64)
    return (lo | (hi << 32)).to(tl.int64, bitcast=True)


@triton.jit
def _prefix(
    LEFT, RIGHT, REQS, INDICES, IDS, POS, PREFILL, TEMP,
    SAMPLED, COUNTS, P_LSE, Q_LSE,
    WIDTH: tl.constexpr, STEPS: tl.constexpr, HEADER: tl.constexpr,
    BLOCKS: tl.constexpr, PADDED: tl.constexpr,
):
    req = tl.program_id(0)
    meta = REQS + req * _REQ_FIELDS
    start = tl.load(meta)
    end = tl.load(meta + 1)
    slot = tl.load(meta + 2)
    owner = tl.load(meta + 3) & 1
    temp = tl.load(TEMP + slot).to(tl.float32)
    seed = _owner_seed(LEFT, RIGHT, start, owner, HEADER)
    accepted = 0
    p_lse, q_lse = 0.0, 0.0
    verifying = True
    for row in range(start, end - 1):
        if verifying:
            step = row - start
            proposal = _proposal(INDICES, IDS, POS, PREFILL, row, step, end, slot)
            if temp == 0.0 or proposal >= 0:
                i = tl.arange(0, PADDED)
                pmax = _tile_plane(LEFT, RIGHT, row, 0, i, HEADER, BLOCKS,
                                   WIDTH // _STATS, float("-inf"))
                if temp == 0.0:
                    tile = tl.argmax(_safe_key(pmax), axis=0)
                    argmax = _tile_plane(LEFT, RIGHT, row, 1, tile, HEADER, BLOCKS,
                                         WIDTH // _STATS, 0.0).to(tl.int32, bitcast=True)
                    verifying = (argmax == proposal) & (proposal >= 0)
                    tl.store(SAMPLED + req * (STEPS + 1) + step,
                             tl.where(verifying, proposal, argmax))
                else:
                    psum = _tile_plane(LEFT, RIGHT, row, 1, i, HEADER, BLOCKS, WIDTH // _STATS, 0.0)
                    qmax = _tile_plane(LEFT, RIGHT, row, 2, i, HEADER, BLOCKS,
                                       WIDTH // _STATS, float("-inf"))
                    qsum = _tile_plane(LEFT, RIGHT, row, 3, i, HEADER, BLOCKS, WIDTH // _STATS, 0.0)
                    p_lse = _ordered_lse(pmax, psum)
                    q_lse = _ordered_lse(qmax, qsum)
                    token_header = LEFT + row * HEADER
                    if proposal >= WIDTH:
                        token_header = RIGHT + row * HEADER
                    log_p = tl.load(token_header + _P_TOKEN) - p_lse
                    log_q = tl.load(token_header + _Q_TOKEN) / temp - q_lse
                    pos = tl.load(POS + tl.load(INDICES + row))
                    u = tl_rand32(seed, pos, includes_zero=False)
                    verifying = log_p > tl.log(u) + log_q
                    tl.store(SAMPLED + req * (STEPS + 1) + step, proposal)
                accepted += verifying.to(tl.int32)
            else:
                verifying = False
    tl.store(COUNTS + req, accepted)
    tl.store(P_LSE + req, p_lse)
    tl.store(Q_LSE + req, q_lse)


@triton.jit
def _recovery_tiles(
    P, Q, CROSS_P, CROSS_Q, LEFT, RIGHT, REQS, INDICES, IDS, POS, PREFILL, TEMP,
    COUNTS, P_LSE, Q_LSE, KEY, TOKEN,
    WIDTH: tl.constexpr, VOCAB: tl.constexpr, STEPS: tl.constexpr,
    RANK: tl.constexpr, HEADER: tl.constexpr, FIRST: tl.constexpr,
    N_TILES: tl.constexpr, GREEDY: tl.constexpr, CROSSING: tl.constexpr,
):
    req = tl.program_id(0)
    meta = REQS + req * _REQ_FIELDS
    end = tl.load(meta + 1)
    slot = tl.load(meta + 2).to(tl.int64)
    temp = tl.load(TEMP + slot).to(tl.float32)
    if (temp == 0.0) != GREEDY:
        return
    if GREEDY:
        row = end - 1
        step = 0
        proposal = -1
    else:
        start = tl.load(meta)
        step = tl.load(COUNTS + req)
        row = start + step
        proposal = _proposal(INDICES, IDS, POS, PREFILL, row, step, end, slot)
    tile = FIRST + tl.program_id(1)
    lane = tl.arange(0, _RECOVERY)
    within: tl.constexpr = WIDTH // _RECOVERY * _RECOVERY - WIDTH // _STATS * _STATS
    columns = tile * _RECOVERY + lane
    mask = columns < VOCAB
    local = columns - RANK * WIDTH
    # Keep the constexpr in the condition. Assigning False to a normal local
    # makes it a tensor, so the frontend would lower loads from absent pointers.
    p = tl.full((_RECOVERY,), float("-inf"), tl.float32)
    if CROSSING and tile == WIDTH // _RECOVERY:
        offset = tl.where(row == end - 1, 0, within)
        p = tl.load(CROSS_P + row.to(tl.int64) * _STATS + offset + lane,
                    mask, float("-inf"))
    else:
        p = tl.load(P + row * WIDTH + local, mask, float("-inf"))
    value = float("-inf")
    token = tile * _RECOVERY
    skip = (tl.load(meta + 3) & 2) != 0
    if not skip or tl.max(p, axis=0) != float("-inf"):
        residual = p
        if not GREEDY and proposal >= 0:
            q = tl.full((_RECOVERY,), float("-inf"), tl.float32)
            if CROSSING and tile == WIDTH // _RECOVERY:
                q = tl.load(CROSS_Q + row.to(tl.int64) * _STATS + within + lane,
                            mask, float("-inf")).to(tl.float32)
            else:
                q = tl.load(Q + (slot * STEPS + step) * WIDTH + local,
                            mask, float("-inf")).to(tl.float32)
            log_p = p - tl.load(P_LSE + req)
            log_q = q / temp - tl.load(Q_LSE + req)
            ratio = tl.exp(log_q - log_p)
            residual = tl.where(ratio < 1.0, log_p + tldevice.log1p(-ratio), float("-inf"))
        if GREEDY:
            value, i = tl.max(residual, axis=0, return_indices=True)
        else:
            seed = _owner_seed(LEFT, RIGHT, tl.load(meta), tl.load(meta + 3) & 1, HEADER)
            pos = tl.load(POS + tl.load(INDICES + row))
            value, i = gumbel_noised_argmax(
                residual, columns, mask, seed, pos, temp,
                IS_DRAFTING=False, USE_FP64=False, APPLY_TEMPERATURE=False,
            )
        token += i
    dst = req * N_TILES + tl.program_id(1)
    tl.store(KEY + dst, value)
    tl.store(TOKEN + dst, token)


@triton.jit
def _fold_winners(
    KEY, TOKEN, REQS, TEMP, OUT,
    N_TILES: tl.constexpr, PADDED: tl.constexpr, HEADER: tl.constexpr,
    GREEDY: tl.constexpr, HEADER_OUTPUT: tl.constexpr,
):
    req = tl.program_id(0)
    meta = REQS + req * _REQ_FIELDS
    if (tl.load(TEMP + tl.load(meta + 2)) == 0.0) != GREEDY:
        return
    i = tl.arange(0, PADDED)
    scores = _safe_key(tl.load(KEY + req * N_TILES + i, i < N_TILES, float("-inf")))
    winner = tl.argmax(scores, axis=0)
    token = tl.load(TOKEN + req * N_TILES + winner)
    if HEADER_OUTPUT:
        dst = OUT + (tl.load(meta + 1) - 1) * HEADER + _BONUS_KEY
    else:
        dst = OUT + 2 * req
    tl.store(dst, tl.max(scores, axis=0))
    tl.store(dst + 1, token.to(tl.float32, bitcast=True))


@triton.jit
def _finish(
    LEFT, RIGHT, SAMPLED_LEFT, SAMPLED_RIGHT, CROSS_KEY, CROSS_ID,
    REQS, TEMP, SAMPLED, COUNTS,
    STEPS: tl.constexpr, HEADER: tl.constexpr,
):
    req = tl.program_id(0)
    meta = REQS + req * _REQ_FIELDS
    step = tl.load(COUNTS + req)
    tl.store(COUNTS + req, step + 1)
    greedy = tl.load(TEMP + tl.load(meta + 2)) == 0.0
    word = req * 2
    left, right = SAMPLED_LEFT, SAMPLED_RIGHT
    if greedy:
        row = tl.load(meta + 1) - 1
        if tl.load(meta) + step != row:
            return  # The 8K argmax was already written at the rejection.
        word = row * HEADER + _BONUS_KEY
        left, right = LEFT, RIGHT
    best, token = tl.load(left + word), tl.load(left + word + 1).to(tl.int32, bitcast=True)
    if greedy:
        cross = _safe_key(tl.load(CROSS_KEY + req))
        token = tl.where(cross > best, tl.load(CROSS_ID + req), token)
        best = tl.maximum(best, cross)
    right_key = tl.load(right + word)
    token = tl.where(right_key > best, tl.load(right + word + 1).to(tl.int32, bitcast=True), token)
    tl.store(SAMPLED + req * (STEPS + 1) + step, token.to(tl.int64))


@triton.jit
def _mask_stops(P, ROWS, INDICES, POS, MIN_LEN, NUM_STOPS, STOPS,
                STRIDE: tl.constexpr, WIDTH: tl.constexpr, RANK: tl.constexpr,
                VOCAB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(ROWS + row * _ROW_FIELDS).to(tl.int64)
    pos = tl.load(POS + tl.load(INDICES + row))
    count = tl.load(NUM_STOPS + slot)
    if count > 0 and pos + 1 < tl.load(MIN_LEN + slot):
        i = tl.arange(0, BLOCK)
        ids = tl.load(STOPS + slot * STRIDE + i, i < count, -1)
        owned = (ids >= RANK * WIDTH) & (ids < tl.minimum((RANK + 1) * WIDTH, VOCAB))
        tl.store(P + row * WIDTH + ids - RANK * WIDTH, float("-inf"), (i < count) & owned)


def _prepare_exchange(send, words, rank):
    """Allocate packet storage and views before the TP vote."""
    recv = send.new_empty(words)
    source, dest = send.view(torch.int32), recv.view(torch.int32)
    send_splits = [0, send.numel()] if rank == 0 else [send.numel(), 0]
    recv_splits = [0, words] if rank == 0 else [words, 0]

    def exchange(comm):
        comm.all_to_all_single(dest, source, recv_splits, send_splits)

    left, right = (send, recv) if rank == 0 else (recv, send)
    return exchange, left, right


def _prepare_packets(logits, cache, rank, layout, plan, indices, input_ids, positions,
                     prefill, temp, seeds, *, stop_state=None, scale_target=False):
    """Build local packets and allocate scratch for both exchanges before the vote."""
    requests_np, rows_np, words, has_greedy, has_sampled, stats_rows = plan
    requests = torch.from_numpy(requests_np).to(logits.device, non_blocking=True)
    rows = torch.from_numpy(rows_np).to(logits.device, non_blocking=True)
    nreq, nrow = len(requests_np), len(rows_np)
    width, vocab, header = layout.width, layout.vocab, layout.header
    steps = cache.shape[1]
    if stop_state is not None:
        stops = stop_state.stop_token_ids.gpu
        _mask_stops[(nrow,)](
            logits, rows, indices, positions, stop_state.min_lens.gpu,
            stop_state.num_stop_token_ids.gpu, stops, stops.stride(0),
            width, rank, vocab, triton.next_power_of_2(stops.shape[1]),
        )
    if scale_target:
        apply_temperature(logits, rows[:, 0].contiguous(), temp)

    def recovery(first, keys, ids, left, right, *, greedy, crossing, cross_p=None, cross_q=None):
        tiles = keys.shape[1]
        _recovery_tiles[(nreq, tiles)](
            logits, cache, cross_p, cross_q, left, right, requests, indices, input_ids,
            positions, prefill, temp, counts, p_lse, q_lse, keys, ids,
            width, vocab, steps, rank, header, first, tiles, greedy, crossing, num_warps=4,
        )

    sampled = logits.new_empty((nreq, steps + 1), dtype=torch.int64)
    counts = logits.new_empty(nreq, dtype=torch.int32)
    p_lse = logits.new_empty(nreq)
    q_lse = logits.new_empty(nreq)
    send = logits.new_zeros(words[rank])
    exchange_prefix, left, right = _prepare_exchange(send, words[1 - rank], rank)
    left_bits, right_bits = left.view(torch.int16), right.view(torch.int16)
    cross_p = logits.new_empty((nrow, STATS))
    cross_q = cache.new_empty((nrow, STATS)) if has_sampled else None
    cross_q_bits = cross_q.view(torch.int16) if cross_q is not None else None
    _pack_rows[(nrow,)](
        logits, cache, cache.view(torch.int16), send, send.view(torch.int16),
        rows, indices, input_ids, positions, prefill, temp, seeds,
        width, vocab, steps, rank, header,
    )

    def tile_stats(p, q, out, first, tiles, *, crossing):
        for row_start, row_count, lanes in stats_rows:
            _stats_tiles[(row_count, tiles)](
                p, q, out, rows, temp, row_start,
                width, vocab, steps, rank, header, layout.tiles, first, crossing, lanes, num_warps=4,
            )

    start, tiles = layout.intact(rank, STATS)
    tile_stats(logits, cache, send, start, tiles, crossing=False)
    first, intact = layout.intact(rank, RECOVERY)
    cross_keys, cross_ids = send, send.view(torch.int32)
    if has_greedy:
        keys = logits.new_empty((nreq, intact))
        ids = logits.new_empty((nreq, intact), dtype=torch.int32)
        recovery(first, keys, ids, send, send, greedy=True, crossing=False)
        _fold_winners[(nreq,)](
            keys, ids, requests, temp, send, intact, triton.next_power_of_2(intact),
            header, True, True, num_warps=1,
        )
        cross_keys = logits.new_empty((nreq, 1))
        cross_ids = logits.new_empty((nreq, 1), dtype=torch.int32)
    sampled_left = sampled_right = send
    if has_sampled:
        # Rank 0 owns the stitched tile for the recovery fold. This leaves both
        # ranks' tile ranges contiguous and preserves first-tile ties.
        tiles = intact + int(rank == 0)
        sampled_keys = logits.new_empty((nreq, tiles))
        sampled_ids = logits.new_empty((nreq, tiles), dtype=torch.int32)
        winners = logits.new_zeros(2 * nreq)
        exchange_winners, sampled_left, sampled_right = _prepare_exchange(winners, 2 * nreq, rank)

    def recover():
        # One program per row. A bonus row occupies just the first 1K lanes.
        for tile in (STATS, RECOVERY):
            _stitch_fragments[(nrow,)](
                left, right, left_bits, right_bits, cross_p, cross_q_bits,
                rows, temp, width, tile, has_sampled,
            )
        tile_stats(cross_p, cross_q if cross_q is not None else cache,
                   left, width // STATS, 1, crossing=True)
        _prefix[(nreq,)](
            left, right, requests, indices, input_ids, positions, prefill, temp,
            sampled, counts, p_lse, q_lse, width, steps, header,
            layout.tiles, triton.next_power_of_2(layout.tiles), num_warps=1,
        )
        if has_greedy:
            recovery(width // RECOVERY, cross_keys, cross_ids, left, right,
                     greedy=True, crossing=True, cross_p=cross_p)
        if has_sampled:
            recovery(first, sampled_keys, sampled_ids, left, right, greedy=False, crossing=rank == 0,
                     cross_p=cross_p, cross_q=cross_q)
            _fold_winners[(nreq,)](
                sampled_keys, sampled_ids, requests, temp, winners, tiles, triton.next_power_of_2(tiles),
                header, False, False, num_warps=1,
            )

    def finish():
        if not has_sampled:
            recover()
        _finish[(nreq,)](
            left, right, sampled_left, sampled_right, cross_keys, cross_ids,
            requests, temp, sampled, counts, steps, header, num_warps=1,
        )
        return sampled, counts

    def complete(comm, *, guard=nullcontext):
        exchange_prefix(comm)
        if has_sampled:
            with guard("packet winner preparation"):
                recover()
            exchange_winners(comm)
        return finish

    return complete


def verify_packets(logits, cache, rank, layout, plan, indices, input_ids, positions,
                   prefill, temperature, seeds, comm, *, stop_state=None, scale_target=False):
    """Run the packet verifier directly on owner-ordered logits."""
    complete = _prepare_packets(
        logits, cache, rank, layout, plan, indices, input_ids, positions,
        prefill, temperature, seeds, stop_state=stop_state, scale_target=scale_target,
    )
    return complete(comm)()


def _finish_owner(runner, batch, local_batch, metadata, rank, finish, *, guard):
    def prepare_local():
        sampled, counts = finish()
        if not metadata.num_local_reqs:
            return None
        start = 0 if rank == 0 else batch.num_reqs - metadata.num_local_reqs
        end = start + metadata.num_local_reqs
        counts, rejected = get_num_sampled_and_rejected(
            counts[start:end], local_batch.seq_lens, local_batch.cu_num_logits,
            local_batch.idx_mapping, runner.sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled[start:end], logprobs_tensors=None, num_nans=None,
            num_sampled=counts, num_rejected=rejected,
        )

    output = gather_sampler_output(
        None, metadata, runner.device, batch, local_batch,
        guard=guard, prepare_local_output=prepare_local,
    )
    return output, output.num_sampled, output.num_rejected


def _vote(tp, votes, words):
    """Each TP rank writes its own row of the fixed-size host vote."""
    host = votes.numpy()
    host.fill(0)
    host[tp.rank_in_group] = words
    # Each rank writes only its own row, so summation preserves signed words.
    tp.cpu_all_reduce_(votes)
    return host.tolist()


def _r10_layout(runner, has_pynccl):
    """Static wire layout of the r10 target and optional draft exchanges."""
    sharder = runner.batch_sharder
    if sharder is None:
        return (), None, None
    processor = getattr(runner.model, "logits_processor", None)
    head = getattr(runner.model, "lm_head", None)
    dtype = getattr(processor, "head_dtype", None) or getattr(runner, "dtype", None)
    width = getattr(head, "num_embeddings_per_partition", None)
    draft = getattr(runner.speculator, "_draft_shard_cache", None)
    draft_layout = None
    if draft is not None:
        draft_layout = (
            draft.steps, draft.layout.width, draft.layout.vocab,
            draft.local.dtype, tuple(draft.local.shape), draft.local.stride(),
        )
    dense = sharder.draft_logits
    dense_layout = None
    if dense is not None:
        dense_layout = (
            dense.row_mapping is not None, dense.values.dtype,
            tuple(dense.values.shape), dense.values.stride(),
        )
    return (
        has_pynccl, sharder.tp_size, sharder.adaptive_verification_enabled,
        dtype, width, runner.vocab_size, getattr(runner.sampler, "compute_nans", False),
        dense_layout, draft_layout,
    ), dtype, width


def _r10_rows(runner, batch):
    """Mirror the dense exchange and output-gather protocol on the host."""
    sharder = runner.batch_sharder
    if sharder.tp_size != 2 or sharder.tp_rank != runner._inkling_verify_tp.rank_in_group:
        raise _UnsafeR10("dense sharder rank or size changed")
    slots = batch.idx_mapping_np
    dense = sharder.draft_logits
    owners = shard_owners(len(slots), 2) if dense is None else dense.owners_of(slots)[0]
    rows = np.diff(batch.cu_num_logits_np)
    if batch.num_admitted_draft_tokens is not None:
        rows = rows - batch.num_draft_tokens_per_req + batch.num_admitted_draft_tokens.wait()
    target = np.bincount(owners, weights=rows, minlength=2).astype(np.int64).tolist()
    max_reqs = int(np.bincount(owners, minlength=2).max()) if len(slots) else 1
    max_rows = int(rows.max()) if len(slots) else 1

    draft_rows = (0, 0)
    draft = getattr(runner.speculator, "_draft_shard_cache", None)
    if draft is not None and draft.layout.rank != sharder.tp_rank:
        raise _UnsafeR10("dense draft-cache rank disagrees with sharder rank")
    materialize = draft is not None and bool(batch.num_draft_tokens)
    if materialize:
        temp = runner.sampler.sampling_states.temperature.np
        _, counts, _ = verifier_plan(slots, batch.cu_num_logits_np, temp, sharder.tp_rank)
        draft_rows = tuple(n * draft.steps for n in counts)
    logprobs_dims = runner.sampler.get_logprobs_dims(slots)
    return (
        *target, *draft_rows, max_reqs, max_rows, materialize,
        runner.sampler.compute_nans, sharder.adaptive_verification_enabled,
        *(NO_LOGPROBS_DIMS if logprobs_dims is None else logprobs_dims),
    )


def _failed_capabilities(runner, tp, comm, layout, cache):
    """Yield names and observed values for checkable failures."""
    sharder = runner.batch_sharder
    verifier = runner.rejection_sampler
    sampler = runner.sampler
    spec = runner.speculative_config
    if sharder is None:
        yield "batch_sharder", None
    else:
        if sharder.tp_size != 2:
            yield "sharder.tp_size", sharder.tp_size
        if sharder.tp_rank != tp.rank_in_group:
            yield "sharder.tp_rank", sharder.tp_rank
        if sharder.adaptive_verification_enabled:
            yield "sharder.adaptive_verification_enabled", sharder.adaptive_verification_enabled
    if type(verifier) is not RejectionSampler:
        yield "type(verifier)", type(verifier)
    if type(sampler) is not Sampler:
        yield "type(sampler)", type(sampler)
    if spec is None:
        yield "speculative_config", None
    else:
        if spec.method != "dspark":
            yield "spec.method", spec.method
        if spec.draft_sample_method != "probabilistic":
            yield "spec.draft_sample_method", spec.draft_sample_method
        if spec.rejection_sample_method != "standard":
            yield "spec.rejection_sample_method", spec.rejection_sample_method
    if isinstance(verifier, RejectionSampler):
        if verifier.use_block_verification:
            yield "verifier.use_block_verification", verifier.use_block_verification
        if verifier.fly_window_size:
            yield "verifier.fly_window_size", verifier.fly_window_size
        if verifier.enable_adaptive_verification:
            yield "verifier.enable_adaptive_verification", verifier.enable_adaptive_verification
        if verifier.synthetic_conditional_rates is not None:
            # Avoid reading GPU tensor contents at startup.
            yield "verifier.synthetic_conditional_rates", type(verifier.synthetic_conditional_rates)
        if verifier.watermark_key is not None:
            yield "verifier.watermark_key is None", False
    if isinstance(sampler, Sampler):
        if sampler.trace_replay_state is not None:
            yield "sampler.trace_replay_state", type(sampler.trace_replay_state)
        if sampler.return_sampling_mask:
            yield "sampler.return_sampling_mask", sampler.return_sampling_mask
        if sampler.use_fp64_gumbel:
            yield "sampler.use_fp64_gumbel", sampler.use_fp64_gumbel
        if sampler.compute_nans:
            yield "sampler.compute_nans", sampler.compute_nans
    processors = getattr(sampler, "logits_processors", None)
    if processors is not None and len(processors) != 3:
        names = [type(processor).__name__ for processor in processors]
        yield "len(sampler.logits_processors), classes", (len(processors), names)
    if comm is None:
        yield "get_tp_pynccl_comm()", None
    if cache is None:
        yield "speculator._draft_shard_cache", None
        return
    if sharder is not None and sharder.draft_logits is not cache.dense:
        yield "sharder.draft_logits is cache.dense", False
    if runner.speculator.draft_logits is not cache.dense:
        yield "speculator.draft_logits is cache.dense", False
    if not layout.supported:
        yield "layout.supported (width, vocab)", (layout.width, layout.vocab)
    if sharder is not None and cache.layout.rank != sharder.tp_rank:
        yield "cache.layout.rank", cache.layout.rank
    if cache.layout.vocab != layout.vocab:
        yield "cache.layout.vocab", cache.layout.vocab
    if cache.dense.row_mapping is not None:
        yield "cache.dense.row_mapping is None", False
    if cache.dense.values.shape != (*cache.local.shape[:2], layout.vocab):
        yield "cache.dense.values.shape", tuple(cache.dense.values.shape)
    if cache.dense.values.dtype != torch.bfloat16:
        yield "cache.dense.values.dtype", cache.dense.values.dtype
    if cache.local.dtype != torch.bfloat16:
        yield "cache.local.dtype", cache.local.dtype
    if not cache.local.is_contiguous():
        yield "cache.local.is_contiguous()", False
    steps = getattr(verifier, "num_speculative_steps", None)
    if steps is not None and cache.local.shape[1:] != (steps, layout.width):
        yield "cache.local.shape", tuple(cache.local.shape)


def _static_capabilities(runner, tp, *, failures=None):
    cache = getattr(runner.speculator, "_draft_shard_cache", None)
    layout = Layout(cache.layout.width, runner.vocab_size) if cache is not None else None
    comm = get_tp_pynccl_comm()
    rejected = _failed_capabilities(runner, tp, comm, layout, cache)
    if failures is not None:
        failures.extend(rejected)
        if failures:
            return None
    elif next(rejected, None) is not None:
        return None
    return comm, layout, cache


def _signature(*parts):
    digest = hashlib.blake2b(digest_size=16)
    for part in parts:
        digest.update(part)
    data = digest.digest()
    return tuple(int.from_bytes(data[i:i + 8], "little", signed=True) for i in (0, 8))


def initialize(runner):
    """Called on both TP ranks after loading the drafter and samplers, before capture."""
    tp = get_tp_group()
    if tp.world_size != 2:
        return None
    requested = os.environ.get("VLLM_INKLING_VERIFY_SHARD") == "1"
    # A single requesting rank still needs agreement. With both off, leave
    # r14 in charge of its own startup and dense sampling path.
    requests = torch.tensor([int(requested)], dtype=torch.int64, device="cpu")
    tp.cpu_all_reduce_(requests)
    if not requests.item():
        return None
    r10_layout, dtype, width = _r10_layout(runner, get_tp_pynccl_comm() is not None)
    r10_signature = _signature(repr(r10_layout).encode("ascii"))
    failures = []
    static = None
    if requested:
        if dtype is None:
            failures.append(("r14 target head dtype", dtype))
        if width is None:
            failures.append(("r14 target head shard width", width))
        static = _static_capabilities(runner, tp, failures=failures)
    signature = (0, 0)
    if static is not None:
        _, layout, cache = static
        signature = _signature(np.asarray(
            (layout.width, layout.vocab, *cache.local.shape[:2]), dtype=np.int64
        ).tobytes())
    sharder = runner.batch_sharder
    draft = getattr(runner.speculator, "_draft_shard_cache", None)
    blocked = (
        getattr(runner, "_inkling_verify_r10_error", None) is not None
        or (sharder is not None and (
            sharder.tp_rank != tp.rank_in_group
            or (draft is not None and draft.layout.rank != sharder.tp_rank)
        ))
    )
    votes = torch.empty((2, 6), dtype=torch.int64, device="cpu")
    a, b = _vote(tp, votes, (blocked, *r10_signature, static is not None, *signature))
    if a[0] or b[0] or a[1:3] != b[1:3]:
        runner._inkling_verify_r10_error = (
            "INKLING_VERIFY_SHARD disabled for the process: TP ranks disagree on "
            "r10 fallback transport or static layout"
        )
        logger.error(runner._inkling_verify_r10_error)
    elif runner.batch_sharder is not None:
        runner._inkling_verify_tp = tp
        runner._inkling_verify_dense_guard = _DenseGuard(tp, dtype, width)
        runner._inkling_verify_dense_sample = sample_dense
        runner._inkling_verify_vote = torch.empty((2, STEP_VOTE_WORDS), dtype=torch.int64, device="cpu")
        if a[3] and a == b:
            if tp.rank_in_group == 0:
                logger.info("INKLING_VERIFY_SHARD enabled on both TP ranks")
            return try_sample
    if requested and not getattr(runner, "_inkling_verify_startup_warned", False):
        runner._inkling_verify_startup_warned = True
        details = ", ".join(f"{name}={observed!r}" for name, observed in failures)
        if not details:
            details = f"TP votes differ or startup was previously blocked (rank 0={a}, rank 1={b})"
        status = "using r14"
        if getattr(runner, "_inkling_verify_r10_error", None):
            status = "fallback blocked"
        logger.warning(
            "INKLING_VERIFY_SHARD startup agreement failed on TP rank %d (%s): %s",
            tp.rank_in_group, status, details,
        )
    return None


def admit(runner, batch, grammar):
    """Check local eligibility. The caller must agree with the peer before use."""
    if (grammar is not None or batch.has_structured_output_reqs or not batch.num_reqs
            or not batch.num_draft_tokens or batch.num_admitted_draft_tokens is not None):
        return None
    static = _static_capabilities(runner, runner._inkling_verify_tp)
    if static is None:
        return None
    comm, layout, cache = static
    sampler = runner.sampler
    slots = batch.idx_mapping_np
    counts = np.diff(batch.cu_num_logits_np)
    drafts = batch.num_draft_tokens_per_req
    owners = shard_owners(batch.num_reqs, 2)
    if (
        drafts is None or counts.shape != slots.shape or drafts.shape != slots.shape
        or np.any(counts != drafts + 1)
        or np.any(counts < 1) or np.any(counts > cache.local.shape[1] + 1)
        or np.any(slots < 0) or np.any(slots >= cache.local.shape[0])
        or any(np.any(owners == rank) and
               (not np.any(drafts[owners == rank]) or
                counts[owners == rank].sum() > get_max_chunk_logits(layout.vocab))
               for rank in range(2))
        or sampler.get_logprobs_dims(slots) is not None
    ):
        return None
    states = sampler.sampling_states
    t = states.temperature.np[slots]
    bias, penalties, bad_words = sampler.logits_processors
    thinking = sampler.thinking_budget_state
    if (
        np.any(~np.isfinite(t) | (t < 0))
        or np.any(states.top_k.np[slots] != states.vocab_size)
        or np.any(states.top_p.np[slots] != 1) or np.any(states.min_p.np[slots] != 0)
        or np.any(bias.num_allowed_token_ids.np[slots] | bias.num_logit_bias.np[slots])
        or np.any(bias.restore_when_all_masked.np[slots])
        or np.any(penalties.use_penalty[slots]) or np.any(bad_words.num_bad_words.np[slots])
        or (thinking.enabled and np.any(thinking.use_thinking_budget[slots]))
    ):
        return None
    stop_state = bias if np.any(bias.num_stop_token_ids.np[slots]) else None
    scale = bool(np.any((t != 0) & (t != 1)))
    return comm, layout, cache, counts, owners, stop_state, scale


class _UnsafeR10(RuntimeError):
    pass


class _DenseGuard:
    """Vote after rank-local work and before proceeding to the next collective."""

    def __init__(self, tp, dtype, width):
        self.tp = tp
        self.dtype = dtype
        self.width = width
        self.logprobs_dims = None
        self.failed = torch.empty(1, dtype=torch.int64, device="cpu")

    def validate_head(self, logits, rows):
        if (logits is None or not logits.is_cuda or logits.dtype != self.dtype
                or logits.shape != (rows, self.width)):
            raise _UnsafeR10("local head output is incompatible with the r10 dense exchange")

    @contextmanager
    def __call__(self, phase, *, path="r10 fallback"):
        failed = False
        try:
            yield
        except Exception as exc:
            failed = True
            logger.warning("INKLING_VERIFY_SHARD rank %d %s: %s", self.tp.rank_in_group, phase, exc)
        self.failed.fill_(failed)
        self.tp.cpu_all_reduce_(self.failed)
        if self.failed.item():
            raise RuntimeError(f"INKLING_VERIFY_SHARD unsafe {path}: {phase}")

    def packet(self, phase):
        return self(phase, path="packet")


def _prepare_step(runner, hidden_states, batch, grammar, rank, target_rows):
    # sample_tokens runs after forward replay and before draft capture/propose.
    # A rank detecting capture still votes, but prepares no plan or device copies.
    if torch.cuda.is_current_stream_capturing():
        return None
    admission = admit(runner, batch, grammar)
    if admission is None:
        return None
    comm, layout, cache, counts, owners, stop_state, scale = admission
    try:
        local_batch, indices, _, metadata = runner.batch_sharder.shard_sampler_inputs(batch, None)
        logits = runner.model.compute_logits_local(hidden_states[indices])
        runner._inkling_verify_dense_guard.validate_head(logits, target_rows)
    except Exception as exc:
        raise _UnsafeR10(f"shared owner or local head preparation failed: {exc}") from exc
    if logits.dtype != torch.float32 or logits.shape[1] != layout.width or not logits.is_contiguous():
        return None
    sampler = runner.sampler
    states = sampler.sampling_states
    plan = build_plan(layout, batch.idx_mapping_np, counts, owners,
                      states.temperature.np, sampler.may_mask_logits, sampler.needs_logits_processing)
    requests, rows, words, has_greedy, has_sampled, stats_rows = plan
    protocol = np.asarray(
        (layout.width, layout.vocab, len(requests), len(rows), *words,
         has_greedy, has_sampled, stop_state is not None, scale), dtype=np.int64
    )
    signature = _signature(
        protocol.tobytes(), requests.tobytes(), rows.tobytes(),
        states.temperature.np[batch.idx_mapping_np].tobytes(),
        np.asarray(stats_rows, dtype=np.int64).tobytes(),
    )
    complete = _prepare_packets(
        logits, cache.local, rank, layout, plan, indices, batch.input_ids,
        batch.positions, sampler.req_states.prefill_len.gpu,
        states.temperature.gpu, states.seeds.gpu,
        stop_state=stop_state, scale_target=scale,
    )
    return signature, complete, comm, local_batch, metadata, (has_greedy, has_sampled)


def _agree_step(runner, hidden_states, batch, grammar, *, allow_packets):
    tp = runner._inkling_verify_tp
    rank = tp.rank_in_group
    base_rows = (0,) * BASE_ROW_WORDS
    has_pynccl = False
    unsafe = False
    prepared = None
    try:
        has_pynccl = get_tp_pynccl_comm() is not None
        base_rows = _r10_rows(runner, batch)
    except Exception as exc:
        unsafe = True
        logger.warning("INKLING_VERIFY_SHARD rank %d could not plan r10 fallback: %s", rank, exc)
    if not unsafe and allow_packets:
        try:
            prepared = _prepare_step(runner, hidden_states, batch, grammar, rank, sum(base_rows[:2]))
        except _UnsafeR10 as exc:
            unsafe = True
            logger.warning("INKLING_VERIFY_SHARD rank %d: %s", rank, exc)
        except Exception as exc:
            logger.warning("INKLING_VERIFY_SHARD rank %d packet preparation failed: %s", rank, exc)

    local_base = (unsafe, has_pynccl, *base_rows)
    signature = prepared[0] if prepared is not None else (0, 0)
    a, b = _vote(tp, runner._inkling_verify_vote, (*local_base, prepared is not None, *signature))
    base_size = len(local_base)
    if a[0] or b[0] or a[1:base_size] != b[1:base_size]:
        raise RuntimeError(
            "INKLING_VERIFY_SHARD unsafe r10 fallback: "
            "TP ranks disagree on the dense collective protocol, or failed shared preparation "
            f"(rank 0={a[:base_size]}, rank 1={b[:base_size]})"
        )

    dims = base_rows[-2:]
    runner._inkling_verify_dense_guard.logprobs_dims = None if dims == NO_LOGPROBS_DIMS else dims
    return prepared if a[base_size] and a == b else None


def sample_dense(runner, hidden_states, batch, grammar):
    if runner._inkling_verify_sample is None:
        # Packet startup refusal can still leave a valid sharded dense path.
        _agree_step(runner, hidden_states, batch, grammar, allow_packets=False)
    return runner.sample(hidden_states, batch, grammar, guard=runner._inkling_verify_dense_guard)


def try_sample(runner, hidden_states, batch, grammar, *, cudagraph_stats=None,
               skip_drafts=False, finished_req_ids=()):
    """Return None to dispatch the whole step to guarded dense sampling."""
    prepared = _agree_step(runner, hidden_states, batch, grammar, allow_packets=True)
    rank = runner._inkling_verify_tp.rank_in_group
    result = None
    modes = None
    if prepared is not None:
        _, complete, comm, local_batch, metadata, modes = prepared
        guard = runner._inkling_verify_dense_guard.packet
        finish = complete(comm, guard=guard)
        result = _finish_owner(runner, batch, local_batch, metadata, rank, finish, guard=guard)
    if rank == 0:
        _record_step(runner, batch, modes, cudagraph_stats, skip_drafts, finished_req_ids)
    return result


def _record_step(runner, batch, modes, cudagraph_stats, skip_drafts, finished_req_ids):
    fast, fallback, mixed, mixed_fast, skipped, resumed, graph_fast, greedy_fast, sampled_fast = getattr(
        runner, "_inkling_verify_counts", (0,) * 9
    )
    hit = modes is not None
    if hit:
        greedy_fast += modes[0]
        sampled_fast += modes[1]
    fast += hit
    fallback += not hit
    is_mixed = batch.has_prefill and not batch.is_prefilling_np.all()
    mixed += bool(is_mixed)
    mixed_fast += hit and bool(is_mixed)
    skipped += skip_drafts
    # This counts packet steps after FULL target forward replay.
    graph_fast += hit and getattr(cudagraph_stats, "runtime_mode", None) == "FULL"
    awaiting = getattr(runner, "_inkling_verify_awaiting_drafts", None)
    if awaiting is None:
        awaiting = runner._inkling_verify_awaiting_drafts = set()
    awaiting.difference_update(finished_req_ids)
    if skip_drafts and batch.has_prefill:
        awaiting.update(req for req, prefill in zip(batch.req_ids, batch.is_prefilling_np) if prefill)
    if awaiting and batch.num_draft_tokens:
        drafted = {req for req, n in zip(batch.req_ids, batch.num_draft_tokens_per_req) if n}
        resumed += len(awaiting & drafted)
        awaiting.difference_update(drafted)
    runner._inkling_verify_counts = (
        fast, fallback, mixed, mixed_fast, skipped, resumed, graph_fast, greedy_fast, sampled_fast
    )
    total = fast + fallback
    if total == 1 or total % LOG_INTERVAL == 0:
        logger.info("INKLING_VERIFY_SHARD fast=%d fallback=%d share=%.3f mixed=%d mixed_fast=%d "
                    "skip_drafts=%d resume_drafts=%d graph_fast=%d greedy_fast=%d sampled_fast=%d",
                    fast, fallback, fast / total, mixed, mixed_fast, skipped, resumed, graph_fast,
                    greedy_fast, sampled_fast)
