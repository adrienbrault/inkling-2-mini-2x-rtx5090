#!/usr/bin/env python3
"""Two-rank parity gate for the verify-shard packets (overlay r31).

Run inside the r31 image with both cards visible: torchrun --standalone --nproc-per-node=2 gpu_gate_verify_shard.py.
Every case compares the packet verifier with the dense batch-sharded sampler, tokens, accept counts and FP32 tiles
bit for bit; the exit code is nonzero on any mismatch."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
from itertools import zip_longest
import os
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

WIDTH = 100512
VOCAB = 201024
SERVED_VOCAB = 200058
SLOTS = 23
STEPS = 7
STOP_COUNT = 2
BOUNDARIES = ("near-cutoff", "near-recovery", "nan", "all-inf")
GREEDY_BOUNDARIES = ("greedy-nan", "greedy-all-inf", "greedy-padded")
TAIL_CASES = (("greedy bonus", "greedy", STEPS), ("sampled bonus", "sampled", STEPS),
              ("sampled residual", "sampled", 0))


def fixture(nreq, trial, mode, width, vocab, rank, device, slots=None):
    """Identical owner input metadata on each rank; independent physical vocab shards."""
    if slots is None:
        slots = (np.arange(nreq, dtype=np.int32) * 7 + 3 * trial) % SLOTS
    counts = np.full(nreq, STEPS + 1, dtype=np.int32)
    edge = mode.removeprefix("greedy-")
    kind = -2 if edge in BOUNDARIES else (trial - 8) % 6 if trial >= 8 else -1
    if kind == 4 and nreq >= 8:
        counts[0] = 1  # This owner's other requests still run the verifier.
        counts[-1] = 3
    cu = np.concatenate((np.zeros(1, dtype=np.int32), counts.cumsum(dtype=np.int32)))
    lengths = counts + (np.arange(nreq, dtype=np.int32) % 3)
    query = np.concatenate((np.zeros(1, dtype=np.int32), lengths.cumsum(dtype=np.int32)))
    nrow, ninput = int(cu[-1]), int(query[-1])
    row_slots = np.repeat(slots, counts)
    row_steps = np.concatenate([np.arange(k, dtype=np.int32) for k in counts])
    indices = np.repeat(query[1:] - counts, counts) + row_steps
    proposals = np.array([
        width - 1, width, width + 1, width // 8192 * 8192,
        width // 1024 * 1024, vocab - 1, 1,
    ], dtype=np.int32)
    ids = np.zeros(ninput, dtype=np.int32)
    positions = np.zeros(ninput, dtype=np.int64)
    prefill = np.zeros(SLOTS, dtype=np.int32)
    prompt = np.zeros(SLOTS, dtype=np.int32)
    min_lens = np.zeros(SLOTS, dtype=np.int32)
    stop_counts = np.zeros(SLOTS, dtype=np.int32)
    stop_ids = np.zeros((SLOTS, STOP_COUNT), dtype=np.int32)
    temp = np.zeros(SLOTS, dtype=np.float32)
    seeds = np.arange(SLOTS, dtype=np.int64) * 0x38733F159 + 0x791123456789ABC
    seeds *= np.where(np.arange(SLOTS) % 2 == 0, -1, 1)
    seeds += 7121951 * trial
    # Exercise owner-generated seeds, which need not agree on non-owner TP ranks.
    if kind == 0:
        seeds += rank * 0x10003B014
    for i, slot in enumerate(slots):
        start = int(query[i + 1] - counts[i])
        pos = 50000 + trial * 113 + i * 41
        positions[start:query[i + 1]] = pos + np.arange(counts[i])
        ids[start + 1:query[i + 1]] = proposals[:counts[i] - 1]
        prompt[slot] = prefill[slot] = pos - 5
        if kind == 3:
            ids[start + min(3, counts[i] - 1)] = -1
        if kind == 4 and i == 0 and trial == 12:
            prefill[slot] = pos + counts[i] + 1  # Suppressed chunk.
        if kind == 4 and counts[i] > 2 and (i == 1 or trial != 12):
            prefill[slot] = pos + 2  # First draft is a placeholder in a final chunk.
        if kind == 5 and i % 2 == 0:
            # Apply the min-token stop mask on each side of the cut, with an
            # unmasked row exactly at pos+1 == min_len.
            min_lens[slot], stop_counts[slot] = pos + 4, STOP_COUNT
            stop_ids[slot] = [width - 1, width]
        if mode in ("sampled", "padded", *BOUNDARIES) or (mode == "mixed" and (i + trial) % 2):
            temp[slot] = 1.0
        elif mode == "scaled":
            temp[slot] = 0.7 if (i + trial) % 2 == 0 else 1.6

    generator = torch.Generator(device=device).manual_seed(12799 + 173 * trial + 13919 * rank)
    # A full physical shard for each rank, including deliberately dirty right padding.
    p = torch.randn(nrow, width, device=device, generator=generator)
    q = torch.randn(SLOTS, STEPS, width, device=device, generator=generator, dtype=torch.bfloat16)
    off = rank * width
    valid = min(width, vocab - off)
    if valid < width:
        p[:, valid:] = float("nan")
        q[..., valid:] = float("nan")

    def set_global(x, index, value):
        if off <= index < off + valid:
            x[index - off] = value

    if kind == -1:  # Exactly each first rejection position, then full acceptance.
        p[:, :valid] = float("-inf")
        for i, slot in enumerate(slots):
            for j in range(STEPS):
                proposal = int(proposals[j])
                alt = (proposal + 23) % vocab
                q[slot, j, :valid] = float("-inf")
                set_global(q[slot, j], proposal, 10)
                set_global(p[int(cu[i] + j)], alt if j == trial else proposal, 10)
            set_global(p[cu[i + 1] - 1], width + 7, 10)
    elif kind in (1, 2):
        p[:, :valid] = float("-inf")
        for j in (1, width - 1, width, width + 10, vocab - 1):
            if kind == 1:
                if off <= j < off + valid:
                    p[::2, j - off] = 4.0  # Ties in both tile sizes.
            elif off <= j < off + valid:
                p[::2, j - off] = float("nan")
                q[..., j - off] = float("nan")
        if kind == 2:  # Also retain finite lanes beside poisoned tiles.
            if rank == 1:
                p[:, valid // 2] = 1.0
    elif kind == 5 and rank == 0:
        p[:, :1024] = float("-inf")  # Entire masked recovery block.
    if edge in ("nan", "all-inf"):
        begin = width // 8192 * 8192
        cross = slice(max(0, begin - off), min(valid, begin + 8192 - off))
        p[::2, cross] = float("-inf")
        q[:, ::2, cross] = float("-inf")
        if edge == "nan":
            for token, val in ((width - 1, 4.0), (width, float("nan")), (width + 1, 4.0)):
                if off <= token < off + valid:
                    p[::2, token - off] = val
                    q[:, ::2, token - off] = val
        else:
            p[::3, :valid] = float("-inf")
    return SimpleNamespace(
        nreq=nreq, slots=slots, counts=counts, cu=cu, lengths=lengths, query=query,
        nrow=nrow, ids=ids, positions=positions, prefill=prefill, prompt=prompt,
        row_slots=row_slots, row_steps=row_steps, indices=indices, p=p, q=q,
        min_lens=min_lens, stop_counts=stop_counts, stop_ids=stop_ids, temp=temp, seeds=seeds,
        seq=(positions[query[1:] - 1] + 1).astype(np.int32),
    )


def check_outputs(dense, candidate, label):
    for name in ("num_sampled", "num_rejected"):
        lhs, rhs = getattr(dense, name), getattr(candidate, name)
        if not torch.equal(lhs, rhs):
            raise RuntimeError(f"{label}: {name} dense={lhs.tolist()} packet={rhs.tolist()}")
    # Both kernels leave unreturned suffix columns unspecified.
    cols = torch.arange(dense.sampled_token_ids.shape[1], device=dense.num_sampled.device)
    mask = cols[None, :] < dense.num_sampled[:, None]
    lhs, rhs = dense.sampled_token_ids[mask], candidate.sampled_token_ids[mask]
    if not torch.equal(lhs, rhs):
        raise RuntimeError(f"{label}: returned IDs dense={lhs.tolist()} packet={rhs.tolist()}")


def force_served_tail_winner(case, rank, trial):
    row = case.nrow - 1 if trial == STEPS else 0
    last_valid = SERVED_VOCAB - WIDTH - 1
    case.p[row].fill_(float("-inf"))
    if rank == 1:
        case.p[row, last_valid] = 4.0
        case.p[row, last_valid + 1] = 80.0
        case.q[..., last_valid + 1:] = float("-inf")


def check_served_tail_winner(output, trial, label):
    count = trial + 1
    if (output.num_sampled.tolist() != [count]
            or output.sampled_token_ids[0, count - 1].item() != SERVED_VOCAB - 1):
        raise RuntimeError(f"{label}: expected {count} returned IDs ending in {SERVED_VOCAB - 1}")


class MeasuredComm:
    def __init__(self, comm):
        self.comm = comm
        self.events = []

    def all_to_all_single(self, output, source, output_splits, input_splits):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        self.comm.all_to_all_single(output, source, output_splits, input_splits)
        end.record()
        sent = input_splits[1 - self.comm.rank] * source.numel() // source.shape[0]
        self.events.append((start, end, sent * source.element_size()))

    def timings(self):
        return [(start.elapsed_time(end), nbytes) for start, end, nbytes in self.events]

    def all_gather(self, output, source):
        # The guarded owner gather shares the communicator. Keep it outside
        # the packet-vs-dense all-to-all timings and exchange counts.
        self.comm.all_gather(output, source)


def make_runner(config, width, vocab, rank, device):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.batch_shard import BatchSharder
    from vllm.v1.worker.gpu.sample.inkling_draftshard import DraftShardCache, DraftShardLayout
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from vllm.v1.worker.gpu.states import RequestState

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device = device
    runner.vocab_size = vocab
    req = RequestState(SLOTS, 128, SLOTS * (STEPS + 3), STEPS, vocab, device)
    runner.sampler = Sampler(config, SLOTS, vocab, device, req, num_speculative_tokens=STEPS)
    spec = SimpleNamespace(
        method="dspark", draft_sample_method="probabilistic", num_speculative_tokens=STEPS,
        enable_adaptive_verification=False, rejection_sample_method="standard",
        fly_entropy_threshold=0.3, fly_entropy_top_k=3,
    )
    runner.speculative_config = spec
    runner.rejection_sampler = RejectionSampler(runner.sampler, spec, device)
    cache = DraftLogitsCache(SLOTS, STEPS, vocab, dtype=torch.bfloat16, fill=0.0, device=device)
    runner.batch_sharder = BatchSharder(SLOTS, STEPS + 1, device, False, draft_logits=cache)
    runner.speculator = SimpleNamespace(
        draft_logits=cache, _draft_shard_cache=DraftShardCache(cache, DraftShardLayout(width, vocab, rank)),
    )
    runner.model = SimpleNamespace(
        compute_logits_local=lambda selected: selected,
        lm_head=SimpleNamespace(num_embeddings_per_partition=width),
        logits_processor=SimpleNamespace(head_dtype=torch.float32),
    )
    return runner


def set_batch(runner, case):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.input_batch import InputBatch

    device = runner.device

    def upload(a):
        return torch.as_tensor(a, device=device)

    sampler = runner.sampler
    req = sampler.req_states
    req.prompt_len.np[:] = case.prompt
    req.prefill_len.np[:] = case.prefill
    req.prompt_len.copy_to_uva()
    req.prefill_len.copy_to_uva()
    for slot in case.slots.tolist():
        min_tokens = (int(case.min_lens[slot] - case.prompt[slot])
                      if case.stop_counts[slot] else 0)
        params = SamplingParams(
            temperature=float(case.temp[slot]), seed=int(case.seeds[slot]), top_k=0,
            min_tokens=min_tokens, max_tokens=100,
            stop_token_ids=case.stop_ids[slot, :case.stop_counts[slot]].tolist(),
        )
        sampler.add_request(slot, params)
    sampler.apply_staged_writes()
    seq = upload(case.seq)
    batch = InputBatch(
        req_ids=[f"slot-{slot}" for slot in case.slots], num_reqs=case.nreq,
        num_reqs_after_padding=case.nreq, idx_mapping=upload(case.slots), idx_mapping_np=case.slots,
        expanded_idx_mapping=upload(case.row_slots), expanded_local_pos=upload(case.row_steps),
        num_scheduled_tokens=case.lengths, num_tokens=len(case.ids),
        num_tokens_after_padding=len(case.ids), num_draft_tokens=int(sum(case.counts - 1)),
        num_draft_tokens_per_req=case.counts - 1, query_start_loc=upload(case.query),
        query_start_loc_np=case.query, seq_lens=seq, seq_lens_cpu_upper_bound=torch.from_numpy(case.seq),
        dcp_local_seq_lens=None, num_computed_tokens_np=case.seq - case.lengths,
        prefill_len_np=case.prefill[case.slots], num_computed_prefill_tokens_np=case.seq - case.lengths,
        is_prefilling_np=case.seq < case.prefill[case.slots],
        has_prefill=bool(np.any(case.seq < case.prefill[case.slots])), decode_graph_eligible=False,
        input_ids=upload(case.ids), positions=upload(case.positions),
        is_padding=torch.zeros(len(case.ids), dtype=torch.bool, device=device),
        logits_indices=upload(case.indices).long(), cu_num_logits=upload(case.cu),
        cu_num_logits_np=case.cu, has_structured_output_reqs=False, prompt_lens=None,
    )
    hidden = torch.empty((len(case.ids), case.p.shape[1]), device=device)
    hidden[batch.logits_indices] = case.p
    return hidden, batch


def stage_rows(runner, case, requests=None):
    """Use r10's slot/step writes. Skipped rows and greedy slots retain old data."""
    selected = np.arange(case.nreq) if requests is None else requests
    slots = torch.as_tensor(case.slots[selected], dtype=torch.int64, device=runner.device)
    q = case.q.index_select(0, slots)
    cache = runner.speculator._draft_shard_cache
    temp = runner.sampler.sampling_states.temperature.gpu
    for step in range(STEPS):
        cache.stage(q[:, step].contiguous(), slots, temp, step)


def make_boundary_kernel():
    from vllm.triton_utils import tl, tldevice, triton
    from vllm.v1.worker.gpu.sample.gumbel import (
        _log1p_neg_stable, murmur3_uniform32, tl_rand32,
    )

    @triton.jit
    def boundary(SEEDS, POS, CENTER, LOG_U, NOISE_A, NOISE_B, A: tl.constexpr, B: tl.constexpr):
        i = tl.program_id(0)
        seed, pos = tl.load(SEEDS + i), tl.load(POS + i)
        u = tl_rand32(seed, pos, includes_zero=False)
        tl.store(LOG_U + i, tl.log(u))
        tl.store(CENTER + i, tl.log(u) - tldevice.log1p(-u))
        ua = murmur3_uniform32(seed, pos, tl.full((), A, tl.int32))
        ub = murmur3_uniform32(seed, pos, tl.full((), B, tl.int32))
        tl.store(NOISE_A + i, -tl.log(-_log1p_neg_stable(ua)))
        tl.store(NOISE_B + i, -tl.log(-_log1p_neg_stable(ub)))

    return boundary


def place_boundary(case, mode, trial, rank, kernel):
    """Move the first decision to either side of its stock RNG boundary."""
    width = case.p.shape[1]
    first = torch.as_tensor(case.cu[:-1], device=case.p.device)
    slots = torch.as_tensor(case.slots, dtype=torch.int64, device=case.p.device)
    seeds = torch.as_tensor(case.seeds[case.slots], device=case.p.device)
    pos = torch.as_tensor(case.positions[case.indices[case.cu[:-1]]], device=case.p.device)
    proposal = width - 1
    a = width + 1
    # Compete across the stitched recovery tile and an intact tile on alternating trials.
    b = width - 2 if trial % 2 == 0 else width // 1024 * 1024 - 1
    center, log_u, gumbel_a, gumbel_b = (case.p.new_empty(case.nreq) for _ in range(4))
    for _ in range(32):
        kernel[(case.nreq,)](seeds, pos, center, log_u, gumbel_a, gumbel_b, a, b)
        bad = (log_u < -1.6) | (log_u > -0.22)
        if mode != "near-cutoff" or not torch.any(bad):
            break
        seeds[bad] ^= 0x3732A2A30
        seeds[bad] += 5173901
    else:
        raise RuntimeError("could not place the acceptance draw away from the endpoints")
    case.seeds[case.slots] = seeds.cpu().numpy()
    positive = (torch.arange(case.nreq, device=case.p.device) + trial) % 2 == 0
    case.p[first] = float("-inf")
    case.q[slots, 0] = float("-inf")

    def target(token, value):
        if token // width == rank:
            case.p[first, token % width] = value

    if rank == 0:
        case.q[slots, 0, proposal] = 0.0
    if mode == "near-cutoff":
        if trial % 2:
            # Full crossing tile with varied finite lanes to exercise the native
            # sumexp reduction tree next to a threshold, as well as sparse cases.
            tile = width // 8192 * 8192
            lanes = torch.arange(8192, device=case.p.device)
            background = ((lanes * 13 + trial * 17) % 113).float() / 23 - 2
            background[proposal - tile] = float("-inf")
            first_lane = max(0, rank * width - tile)
            end_lane = min(8192, (rank + 1) * width - tile)
            lo = tile + first_lane - rank * width
            case.p[first, lo:lo + end_lane - first_lane] = background[first_lane:end_lane]
            background_lse = torch.logsumexp(background, dim=0)
        else:
            target(a, 0.0)
            background_lse = case.p.new_zeros(())
        x = center + background_lse + torch.where(positive, 9e-6, -9e-6)
        target(proposal, x)
        gap = x - torch.logaddexp(x, background_lse) - log_u
        expected = positive
    else:
        x = gumbel_a - gumbel_b + torch.where(positive, 4e-6, -4e-6)
        target(a, 0.0)
        target(b, x)
        lse = torch.logaddexp(x, torch.zeros_like(x))
        gap = ((x - lse) + gumbel_b) - (gumbel_a - lse)
        expected = torch.where(positive, b, a)
    if not torch.all((gap.abs() < 1e-5) & (gap != 0) & ((gap > 0) == positive)):
        raise RuntimeError(f"{mode}: fixture missed both sides of the FP32 boundary: {gap.tolist()}")
    return expected


class CapturePrefix:
    def __init__(self, kernel):
        self.kernel = kernel
        self.packets = None

    def __getitem__(self, grid):
        def launch(left, right, *args, **kwargs):
            self.packets = left, right
            return self.kernel[grid](left, right, *args, **kwargs)
        return launch


class CaptureStockStats:
    """Retain the actual stock verifier's buffers instead of re-running its kernel."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append(args)
            return self.kernel[grid](*args, **kwargs)
        return launch


def tile_mismatches(case, stock, captured, rank, row_counts, width, vocab,
                    outputs, label, limit):
    from vllm.v1.worker.gpu.sample import inkling_verify_shard as packets

    nrows = int(row_counts[rank])
    if not nrows and not stock.launches:
        return 0, []
    if len(stock.launches) != 1 or captured is None:
        raise RuntimeError(f"{label}: rank={rank} missing or unexpected tile stats launches")
    (argmax, _, *args) = stock.launches[0]
    expected_planes = args[:8:2]
    slots, local_pos, temp, stock_vocab, stock_rows = args[-5:]
    if stock_rows != nrows or stock_vocab != vocab:
        raise RuntimeError(f"{label}: rank={rank} stock tile input shape changed")
    # Same lookahead as stock _is_bonus_logit.
    active = torch.zeros(nrows, dtype=torch.bool, device=local_pos.device)
    active[:-1] = local_pos[1:] != 0
    greedy = active & (temp[slots] == 0)
    sampled = active & ~greedy

    layout = packets.Layout(width, vocab)
    start = int(row_counts[:rank].sum())
    stop = start + nrows
    all_rows = int(row_counts.sum())
    left, right = (words[:all_rows * layout.header].view(all_rows, layout.header)[start:stop]
                   for words in captured)
    split = width // packets.STATS + 1

    def packet_plane(i):
        base = packets.TILES + i * layout.tiles
        return torch.cat((left[:, base:base + split],
                          right[:, base + split:base + layout.tiles]), dim=1).view(torch.int32)

    checks = [
        (str(i), packet_plane(i), expected.view(torch.int32), active if i == 0 else sampled)
        for i, expected in enumerate(expected_planes)
    ]
    checks.append(("1-greedy-ID", packet_plane(1), argmax, greedy))
    count = 0
    details = []
    dense, packet = outputs["dense"], outputs["packet"]
    for plane, actual, expected, mask in checks:
        bad = ((actual != expected) & mask[:, None]).nonzero()
        count += len(bad)
        for row, tile in bad[:max(0, limit - len(details))].tolist():
            slot = int(slots[row].item())
            req = int(np.flatnonzero(case.slots == slot)[0])
            nd = int(dense.num_sampled[req].item())
            npacket = int(packet.num_sampled[req].item())
            td = int(dense.sampled_token_ids[req, nd - 1].item()) if nd else None
            tp = int(packet.sampled_token_ids[req, npacket - 1].item()) if npacket else None
            a = actual[row, tile].item() & 0xFFFFFFFF
            e = expected[row, tile].item() & 0xFFFFFFFF
            details.append(
                f"rank={rank} {label} row={start + row} owner_row={row} tile={tile} plane={plane} "
                f"stock=0x{e:08x} packet=0x{a:08x} final_token_diff={td != tp} "
                f"accept_count_diff={max(nd - 1, 0) != max(npacket - 1, 0)} "
                f"returned_counts={nd}/{npacket} final_tokens={td}/{tp}"
            )
    return count, details


def report_case(label, count, details, errors, rank, limit):
    from vllm.distributed.parallel_state import get_tp_group

    reports = [None, None]
    torch.distributed.all_gather_object(reports, (count, details, errors),
                                        group=get_tp_group().cpu_group)
    total = sum(report[0] for report in reports)
    if rank == 0:
        messages = [message for pair in zip_longest(*(report[1] for report in reports))
                    for message in pair if message is not None]
        for message in messages[:limit]:
            print(f"TILE MISMATCH {message}", flush=True)
        for _, _, failures in reports:
            for failure in failures:
                print(f"PARITY MISMATCH {failure}", flush=True)
        if total:
            print(f"FAIL parity {label}: {total} tile mismatches, "
                  f"printed {min(total, limit)} (rank 0={reports[0][0]}, rank 1={reports[1][0]})",
                  flush=True)
        elif not any(report[2] for report in reports):
            print(f"PASS parity {label}", flush=True)
    return not total and not any(report[2] for report in reports)


def run_case(config, comm, rank, device, nreq, mode, trials, *,
             qualify, boundary, tile_mismatch_limit=16, tail=None):
    from vllm.v1.worker.gpu.sample import batch_shard, inkling_verify_shard as packets
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as stock

    # Keep the previous aligned-padding case and use the real DSpark cutoff
    # for the rest, including near-cutoff and recovery parity.
    vocab = VOCAB - 32 if mode.endswith("padded") else SERVED_VOCAB
    runner = make_runner(config, WIDTH, vocab, rank, device)
    sample = packets.initialize(runner)
    if sample is None:
        raise RuntimeError("startup vote rejected the stock replicated-cache configuration")
    stats = {"dense": [], "packet": []}
    phases = {label: [] for label in ("target", "draft", "prefix", "winner")}
    tile_count, tile_details, errors = 0, [], []
    trial_numbers = [-1, *range(trials)] if tail is None else [tail[1]]
    for trial in trial_numbers:
        case = fixture(nreq, max(0, trial), mode, WIDTH, vocab, rank, device)
        if tail is not None:
            force_served_tail_winner(case, rank, trial)
        expected = None
        if mode in ("near-cutoff", "near-recovery"):
            expected = place_boundary(case, mode, max(0, trial), rank, boundary)
        hidden, batch = set_batch(runner, case)
        stage_rows(runner, case)
        measured = MeasuredComm(comm)
        outputs = {}
        exchanges = {}
        check_stats = qualify and trial >= 0
        capture = CapturePrefix(packets._prefix) if check_stats else None
        dense_stats = CaptureStockStats(stock._compute_local_logits_stats_kernel) if check_stats else None
        for arm in (("dense", "packet") if trial % 2 == 0 else ("packet", "dense")):
            measured.events.clear()
            if capture and arm == "packet":
                capture_context = patch.object(packets, "_prefix", capture)
            elif dense_stats and arm == "dense":
                capture_context = patch.object(stock, "_compute_local_logits_stats_kernel", dense_stats)
            else:
                capture_context = nullcontext()
            with (
                patch.object(batch_shard, "get_tp_pynccl_comm", return_value=measured),
                patch.object(packets, "get_tp_pynccl_comm", return_value=measured),
                capture_context,
            ):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                if arm == "dense":
                    result = runner.sample(hidden, batch, None)
                else:
                    result = sample(runner, hidden, batch, None)
                    if result is None:
                        raise RuntimeError(f"c{nreq} {mode} trial {trial}: unexpectedly fell back")
                end.record()
                end.synchronize()
                outputs[arm] = result[0]
                exchanges[arm] = len(measured.events)
                if trial >= 0 and not qualify:
                    timings = measured.timings()
                    if arm == "dense":
                        phases["target"].append(timings[-1][0])
                        if len(timings) == 2:
                            phases["draft"].append(timings[0][0])
                    else:
                        phases["prefix"].append(timings[0][0])
                        if len(timings) == 2:
                            phases["winner"].append(timings[1][0])
                    stats[arm].append((sum(ms for ms, _ in timings),
                                       sum(n for _, n in timings), start.elapsed_time(end)))
        sampled = bool(np.any(case.temp[case.slots]))
        if exchanges != {"dense": 1 + int(sampled), "packet": 1 + int(sampled)}:
            raise RuntimeError(f"c{nreq} {mode} trial {trial}: unexpected exchanges {exchanges}")
        label = f"c{nreq} {mode} trial {trial}"
        if check_stats:
            owners = batch_shard.shard_owners(nreq, 2)
            row_counts = np.bincount(owners, weights=case.counts, minlength=2).astype(np.int32)
            count, details = tile_mismatches(
                case, dense_stats, capture.packets, rank, row_counts, WIDTH, vocab,
                outputs, label, tile_mismatch_limit - len(tile_details),
            )
            tile_count += count
            tile_details.extend(details)
        try:
            check_outputs(outputs["dense"], outputs["packet"], label)
            if tail is not None:
                check_served_tail_winner(outputs["dense"], trial, tail[0])
            if expected is not None:
                first = outputs["dense"].sampled_token_ids[:, 0]
                got = first == WIDTH - 1 if mode == "near-cutoff" else first
                if not torch.equal(got, expected):
                    raise RuntimeError(f"{label}: dense first token missed the intended boundary winner")
            if (mode.removeprefix("greedy-") not in BOUNDARIES and 0 <= trial <= STEPS
                    and not torch.all(outputs["dense"].num_sampled == trial + 1)):
                raise RuntimeError(f"{label}: missed forced rejection/bonus")
        except RuntimeError as exc:
            if not qualify:
                raise
            errors.append(f"rank={rank} {exc}")

    if qualify:
        label = f"c{nreq} {mode} trials={trials}" if tail is None else f"served tail {tail[0]}"
        return report_case(label, tile_count, tile_details, errors, rank, tile_mismatch_limit)
    # Rank 1 reports separately because the full-row c1 traffic is one-way.
    for arm, values in stats.items():
        exchange_ms, sent, total_ms = map(median, zip(*values))
        print(f"c{nreq} {mode} rank={rank} {arm} trials={trials} "
              f"exchange_ms_p50={exchange_ms:.4f} sent_bytes_p50={sent:.0f} "
              f"sample_ms_p50={total_ms:.4f}", flush=True)
    for phase, elapsed in phases.items():
        if elapsed:
            print(f"c{nreq} {mode} rank={rank} {phase} trials={len(elapsed)} "
                  f"exchange_ms_p50={median(elapsed):.4f}", flush=True)

    # Each disqualifier should choose the untouched r10 path on both ranks.
    def check_fallback():
        if sample(runner, hidden, batch, None) is not None:
            raise RuntimeError("unsupported whole step was admitted")

    batch.has_structured_output_reqs = True
    check_fallback()
    batch.has_structured_output_reqs = False
    for marginal in ("top_p", "min_p"):
        state = getattr(runner.sampler.sampling_states, marginal).np
        state[batch.idx_mapping_np[-1]] = 0.5
        check_fallback()
        state[batch.idx_mapping_np[-1]] = 1.0 if marginal == "top_p" else 0.0
    runner.sampler.use_fp64_gumbel = True
    check_fallback()


def run_lifecycle(config, rank, device):
    from vllm.v1.worker.gpu.sample import inkling_verify_shard as packets

    runner = make_runner(config, WIDTH, SERVED_VOCAB, rank, device)
    sample = packets.initialize(runner)
    if sample is None:
        raise RuntimeError("lifecycle fixture never enabled r20")
    nreq = 8
    cache = runner.speculator._draft_shard_cache
    src_slots = torch.full((nreq,), -1, dtype=torch.int64, device=device)
    src_q = torch.zeros((STEPS, nreq, WIDTH), dtype=torch.bfloat16, device=device)
    src_temp = torch.ones(SLOTS, device=device)
    src_hidden = torch.empty((nreq * (STEPS + 3), WIDTH), device=device)
    replayed_hidden = torch.empty_like(src_hidden)

    def stage():
        for step in range(STEPS):
            cache.stage(src_q[step], src_slots, src_temp, step)

    warm = torch.cuda.Stream(device=device)
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        stage()
        replayed_hidden.copy_(src_hidden)
    torch.cuda.current_stream().wait_stream(warm)
    target_graph, draft_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(target_graph):
        replayed_hidden.copy_(src_hidden)
    with torch.cuda.graph(draft_graph):
        stage()

    slot_orders = ([0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8],
                   [1, 0, 2, 3, 4, 5, 6, 8], [1, 0, 2, 3, 4, 5, 6, 8])
    saved = None
    for step, slots in enumerate(slot_orders):
        # The second step mixes an unfinished prefill with decoders.
        trial = 12 if step == 1 else 8 + 6 * step
        case = fixture(nreq, trial, "sampled", WIDTH, SERVED_VOCAB, rank, device,
                       slots=np.asarray(slots, dtype=np.int32))
        hidden, batch = set_batch(runner, case)
        if step == 3:
            batch.req_ids[1] = "replacement-in-slot-0"
        src_hidden[:len(hidden)].copy_(hidden)
        selected = np.flatnonzero(case.counts > 1)
        if step == 2:
            selected = selected[case.slots[selected] != 0]  # Reuse the retained drafts.
        write_slots = torch.as_tensor(case.slots[selected], dtype=torch.int64, device=device)
        src_slots.fill_(-1)
        src_slots[:len(selected)].copy_(write_slots)
        src_q[:, :len(selected)].copy_(case.q.index_select(0, write_slots).transpose(0, 1))
        draft_graph.replay()
        target_graph.replay()
        if step == 0:
            saved = cache.local[0].clone()
        elif step in (1, 2) and not torch.equal(cache.local[0].view(torch.int16), saved.view(torch.int16)):
            raise RuntimeError("skipped/resumed slot lost its retained BF16 drafts")
        elif step == 3 and not torch.equal(cache.local[0].view(torch.int16), case.q[0].view(torch.int16)):
            raise RuntimeError("replacement request did not overwrite its reused cache slot")
        dense = runner.sample(replayed_hidden, batch, None)[0]
        candidate = sample(runner, replayed_hidden, batch, None)
        if candidate is None:
            raise RuntimeError(f"graph lifecycle step {step} fell back")
        check_outputs(dense, candidate[0], f"graph lifecycle step {step}")
        if step == 1 and dense.num_sampled[0].item() != 0:
            raise RuntimeError("mixed-step unfinished prefill was not suppressed")
    if rank == 0:
        print("PASS graph replay, skipped/resumed slot and owner change, slot reuse", flush=True)


def main():
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel, init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.worker.gpu.sample.batch_shard import get_tp_pynccl_comm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--tile-mismatch-limit", type=int, default=16,
                        help="maximum tile diagnostics printed per case across both ranks")
    args = parser.parse_args()
    if args.tile_mismatch_limit < 1:
        parser.error("--tile-mismatch-limit must be positive")
    if args.trials < 20:
        parser.error("at least 20 trials per case")
    if int(os.environ.get("WORLD_SIZE", 0)) != 2:
        parser.error("use torchrun with two local ranks")
    rank = int(os.environ["RANK"])
    os.environ["VLLM_INKLING_VERIFY_SHARD"] = "1"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=2))
    with set_current_vllm_config(config):
        init_distributed_environment(world_size=2, rank=rank, local_rank=device.index,
                                     timeout=timedelta(minutes=3))
        initialize_model_parallel(tensor_model_parallel_size=2)
        try:
            comm = get_tp_pynccl_comm()
            if comm is None:
                raise RuntimeError("requires the image's TP PyNCCL communicator")
            with torch.inference_mode():
                boundary = make_boundary_kernel()
                cases = [
                    (nreq, mode, args.trials, None)
                    for nreq in (1, 8, 16)
                    for mode in ("greedy", "sampled", "mixed", "scaled", "padded")
                ]
                cases.extend((8, mode, args.trials, None) for mode in (*BOUNDARIES, *GREEDY_BOUNDARIES))
                cases.extend((1, mode, 1, (label, trial)) for label, mode, trial in TAIL_CASES)
                failed = 0
                for nreq, mode, trials, tail in cases:
                    passed = run_case(
                        config, comm, rank, device, nreq, mode, trials, qualify=True, boundary=boundary,
                        tail=tail, tile_mismatch_limit=args.tile_mismatch_limit,
                    )
                    failed += int(not passed)
                run_lifecycle(config, rank, device)
                if failed:
                    raise RuntimeError(f"{failed}/{len(cases)} qualification cases failed")
                torch.distributed.barrier()
                for nreq in (1, 8, 16):
                    for mode in ("greedy", "sampled"):
                        run_case(config, comm, rank, device, nreq, mode, args.trials,
                                 qualify=False, boundary=boundary)
            torch.distributed.barrier()
            if rank == 0:
                print("PASS verify_shard GPU TP2 IDs, accept counts, and exchange checks", flush=True)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL verify_shard GPU rank={os.environ.get('RANK', '?')}: {exc}", flush=True)
        raise
