#!/usr/bin/env python3
"""Agent-shaped traffic for Inkling-2-Mini on vLLM: prefill interleaved with in-flight decode, prompts mostly cached.

Shape: growing conversations, mostly prefix-cached, tool output and model reply appended every step, think time
between steps, staggered and respawned sessions. Specific to this engine:
  * chat endpoint (Inkling's template), template-default reasoning effort, temperature 1.0 (the checkpoint default);
  * real code (inputs/code-corpus.txt) instead of word salad: DSpark acceptance sets the decode rate here;
  * scored client-side from the server's per-chunk usage counts (continuous_usage_stats), plus /metrics deltas for
    drafter acceptance (no TabbyAPI log exists to score from).

Session s (slot i of the ladder): base = a salted, slot-unique corpus slice of LADDER base tokens; step k sends
[user: base + task, assistant: reply0, user: tool0, ..., assistant: reply(k-1), user: tool(k-1)] and forces G tokens
(lognormal-ish around --gen); then sleeps --think seconds (gaussian, 40 % sd). A finished slot restarts (--respawn
semantics always on) with a new salt, so the ladder's prompt distribution holds for the whole run.

Window: requests SUBMITTED in [warmup, duration) are scored; nothing is submitted after `duration`; in-flight requests
finish (bounded by --grace). Reported (summary.json):
  per_stream_decode   token-weighted: sum(tokens after the first text chunk) / sum(first-to-last text seconds)
  request_decode_p50  median of per-request decode rates
  aggregate_decode    tokens the scored requests decoded inside the window / window length
  mean_decoding       mean number of scored requests in their decode phase over the window (concurrency actually hit)
  ttft p50 / p90, prompt tokens p50 / p90, cached share (sum cached / sum prompt), stalls (chunk gaps >= 0.25 s),
  forced-length violations, errors, drafter acceptance length (1 + accepted / drafts over the window, /metrics; Spec-Bench's definition).
Validity gates (summary "valid"): no errors, every scored request returned exactly its forced length, cached share
>= 0.85, and at least 30 scored requests.

usage: inkling_replay.py OUTDIR [--url URL] [--sessions-ladder L] [--think S] [--duration S] [--warmup S] ...

--fixed-work (opt-in): every run issues the same per-slot request plan whatever the server
speed and scores a fixed set of turns (warm turns, a barrier, then --fixed-scored-turns per slot) instead of a time window.
Without the flag nothing above changes.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics as st
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "inkling-2-mini"
# SWE-agent shape: (base tokens, steps) per slot, ~2,700 prompt tokens added per step (gen 700 + tool 2,020).
LADDER_PROD = "3500:9,4000:9,5000:28,6000:23,7000:16,9000:28,9500:7,10500:23,12500:30,20500:19"
TASK = ("\n\nTask: find why the loader refuses the shard and propose a patch. Work step by step; read the tool output "
        "after each step.")


def post_json(url, path, body, timeout=600):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def spec_counters(url):
    try:
        text = urllib.request.urlopen(url + "/metrics", timeout=10).read().decode()
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for line in text.splitlines():
        for k in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_accepted_tokens_total",
                  "vllm:spec_decode_num_draft_tokens_total"):
            if line.startswith(k):
                out[k] = out.get(k, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def chat(url, messages, n, timeout):
    body = {"model": MODEL, "messages": messages, "max_tokens": n, "min_tokens": n, "ignore_eos": True,
            "temperature": 1.0, "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    marks, usage, text, first_any = [], None, [], None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            now = time.time()
            if d.get("usage"):
                usage = d["usage"]
            piece = ""
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                piece += (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
            if d.get("choices") and usage:
                if first_any is None:
                    first_any = now
                marks.append((now, usage["completion_tokens"], bool(piece)))
            text.append(piece)
    return t0, first_any, marks, usage, "".join(text)


def draw(rng, p50, p90):
    """Lognormal with the given median and 90th percentile."""
    sigma = math.log(p90 / p50) / 1.2815515655446004
    return p50 * math.exp(rng.gauss(0.0, sigma))


def quantile_draw(rng, table):
    """Inverse-CDF draw, linear between the given (probability, value) points."""
    pts = [tuple(float(x) for x in e.split(":")) for e in table.split(",")]
    u = rng.random()
    for (p0, v0), (p1, v1) in zip(pts, pts[1:]):
        if u <= p1:
            return v0 + (v1 - v0) * (u - p0) / (p1 - p0) if p1 > p0 else v1
    return pts[-1][1]


# ---- --fixed-work: a request plan that does not depend on timing -------------------------------
NONCE_RE = re.compile(r" n=[0-9a-f]+ ")


def work_digest(body, replies):
    """sha256 of the client-controlled request: salt nonce removed; with --fixed-replies real, history replies (server text)
    replaced by a marker. Two runs of one plan give the same digest per request whatever the server did."""
    msgs = []
    for m in body["messages"]:
        c = NONCE_RE.sub(" n=* ", m["content"])
        if replies == "real" and m["role"] == "assistant":
            c = "<reply>"
        msgs.append({"role": m["role"], "content": c})
    return hashlib.sha256(json.dumps(dict(body, messages=msgs), sort_keys=True).encode()).hexdigest()


class SlotPlan:
    """Slot i's turns, drawn from a private stream seeded by (seed, i) only: the same sequence whatever the server speed,
    the slot count, the think mode or the other slots. Turn t is step t % steps of session instance t // steps (a fresh
    salted session every `steps` turns, as --respawn). Filler turns past the scored ones come from the same stream."""

    def __init__(self, a, i, base_tokens, steps, corpus_len, cpt):
        self.a, self.i, self.base_tokens, self.steps, self.corpus_len, self.cpt = a, i, base_tokens, steps, corpus_len, cpt
        self.rng = random.Random(f"replay-det:{a.seed}:{i}")
        self.turns = []

    def turn(self, t):
        while len(self.turns) <= t:
            self.turns.append(self._draw(len(self.turns)))
        return self.turns[t]

    def _draw(self, t):
        a, rng = self.a, self.rng
        rec = {"turn": t, "inst": t // self.steps, "step": t % self.steps}
        if rec["step"] == 0:
            rec["salt"] = f"{rng.getrandbits(64):016x}"
            rec["off"] = rng.randrange(0, self.corpus_len - 4_000_000)
        if a.dist == "lognormal":
            g = int(min(4096, max(16, draw(rng, a.gen, a.gen_p90))))
            tool_tokens = min(8000.0, max(8.0, draw(rng, a.tool, a.tool_p90)))
        else:
            g = max(64, int(rng.gauss(a.gen, a.gen * 0.5)))
            tool_tokens = a.tool
        if a.think_quantiles:
            think = quantile_draw(rng, a.think_quantiles)
        elif a.dist == "lognormal":
            think = min(120.0, draw(rng, a.think, a.think_p90))
        else:
            think = max(0.0, rng.gauss(a.think, a.think * 0.4))
        rec.update(gen=g, reply_chars=int(g * self.cpt), tool_chars=int(tool_tokens * self.cpt),
                   think_s=0.0 if a.closed_loop else round(think, 6))
        if a.request_seed:
            rec["seed"] = int.from_bytes(hashlib.sha256(f"{a.seed}:{self.i}:{t}".encode()).digest()[:4], "big") >> 1
        return rec


def chat_fixed(url, body, timeout, stop):
    """chat() for --fixed-work: takes the body, and drops the stream (the server aborts the request) once `stop` is set."""
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    marks, usage, text, first_any, aborted = [], None, [], None, False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            if stop.is_set():
                aborted = True
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            now = time.time()
            if d.get("usage"):
                usage = d["usage"]
            piece = ""
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                piece += (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
            if d.get("choices") and usage:
                if first_any is None:
                    first_any = now
                marks.append((now, usage["completion_tokens"], bool(piece)))
            text.append(piece)
    return t0, first_any, marks, usage, "".join(text), aborted


def _q(xs, p):
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else None


def run_fixed(a, out, corpus, cpt, slots):
    """Warm turns per slot, a start barrier (window opens, /metrics snapshot), scored turns, filler turns that hold the
    concurrency until the last slot's last scored turn completes (window closes, fillers dropped)."""
    if a.warm_turns < 1 or a.scored_turns < 1:
        raise SystemExit("--fixed-warm-turns and --fixed-scored-turns must be >= 1")
    nonce = a.salt_nonce or os.urandom(8).hex()
    if not re.fullmatch(r"[0-9a-f]+", nonce):
        raise SystemExit("--fixed-salt-nonce must be lowercase hex")
    W, S, n = a.warm_turns, a.scored_turns, len(slots)
    plans = [SlotPlan(a, i, b, s, len(corpus), cpt) for i, (b, s) in enumerate(slots)]
    plan_doc = {"seed": a.seed, "chars_per_token": cpt, "replies": a.replies, "warm_turns": W, "scored_turns": S,
                "slots": [{"base_tokens": p.base_tokens, "steps": p.steps, "turns": [p.turn(t) for t in range(W + S)]}
                          for p in plans]}
    plan_hash = hashlib.sha256(json.dumps(plan_doc, sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps(plan_doc, indent=1) + "\n")
    lock, stop = threading.Lock(), threading.Event()
    state = {"remaining": n, "t0": None, "t1": None, "m0": {}, "slot_end": {}}
    errors = []
    sink = open(out / "requests.jsonl", "w")
    t_start = time.time()
    deadline = t_start + a.duration + a.grace

    def opened():   # barrier action: runs once, in one slot thread, before any scored turn is submitted
        state["m0"] = spec_counters(a.url)
        state["t0"] = time.time()

    barrier = threading.Barrier(n, action=opened)

    def fail(i, t, e):
        with lock:
            errors.append({"slot": i, "turn": t, "error": repr(e)[:300], "t": time.time()})
        stop.set()
        barrier.abort()

    def slot_worker(i):
        plan, t, msgs, cur, sess = plans[i], 0, None, 0, (0, 0)   # sess: (instance, its first turn)
        frozen = False   # a filler past the session's step limit resends its last prompt (bounded context)
        if stop.wait(i * a.stagger):
            return
        while not stop.is_set():
            p = plan.turn(t)
            phase = "warm" if t < W else "scored" if t < W + S else "filler"
            if "salt" in p and phase == "filler" and msgs:
                frozen = True   # fillers never respawn (no timing-dependent cold prefill) and never outgrow the ladder
            if "salt" in p and not frozen:
                salt = f"[session {i}.{p['inst']} n={nonce} {p['salt']}]\n"
                base_chars = int(plan.base_tokens * cpt)
                msgs = [{"role": "user", "content": salt + "Repository context:\n" + corpus[p["off"]:p["off"] + base_chars] + TASK}]
                cur = p["off"] + base_chars
                sess = (p["inst"], t)
            body = {"model": MODEL, "messages": msgs, "max_tokens": p["gen"], "min_tokens": p["gen"], "ignore_eos": True,
                    "temperature": 1.0, "stream": True,
                    "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
            if "seed" in p:
                body["seed"] = p["seed"]
            digest = work_digest(body, a.replies)
            try:
                t0, first_any, marks, usage, text, aborted = chat_fixed(a.url, body, max(1.0, deadline - time.time()), stop)
            except Exception as e:  # noqa: BLE001
                fail(i, t, e)
                return
            tx = [m for m in marks if m[2]] or marks
            rec = {"slot": i, "inst": sess[0], "step": t - sess[1], "turn": t, "phase": phase, "aborted": aborted,
                   "work_sha": digest, "t_submit": t0, "ttft_s": (first_any - t0) if first_any else None,
                   "first_s": tx[0][0] if tx else None, "last_s": tx[-1][0] if tx else None,
                   "first_tok": tx[0][1] if tx else None, "last_tok": tx[-1][1] if tx else None,
                   "asked": p["gen"], "completion_tokens": (usage or {}).get("completion_tokens"),
                   "prompt_tokens": (usage or {}).get("prompt_tokens"),
                   "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                   "marks": [[round(m[0], 4), m[1]] for m in marks]}
            with lock:
                sink.write(json.dumps(rec) + "\n")
                sink.flush()
            if aborted:
                return
            reply = text if a.replies == "real" else corpus[cur:cur + p["reply_chars"]]
            if a.replies == "synthetic":
                cur += p["reply_chars"]
            tool = corpus[cur:cur + p["tool_chars"]]
            cur += p["tool_chars"]
            if not frozen:
                msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": "[tool output]\n" + tool}]
            if t == W - 1:   # the window opens when every slot has finished its warm turns
                try:
                    barrier.wait(timeout=max(0.0, deadline - time.time()))
                except threading.BrokenBarrierError:
                    return
            if t == W + S - 1:
                with lock:
                    state["slot_end"][i] = time.time()
                    state["remaining"] -= 1
                    if state["remaining"] == 0:
                        state["t1"] = state["slot_end"][i]
                        stop.set()
            if stop.wait(p["think_s"]):
                return
            t += 1

    threads = [threading.Thread(target=slot_worker, args=(i,), daemon=True) for i in range(n)]
    for th in threads:
        th.start()
    timed_out = not stop.wait(timeout=max(0.0, deadline - time.time()))
    m1 = spec_counters(a.url)
    if timed_out:
        stop.set()
        barrier.abort()
    for th in threads:
        th.join(timeout=max(5.0, min(a.grace, 60.0)))
    with lock:
        sink.close()
    recs = [json.loads(l) for l in open(out / "requests.jsonl")]
    scored = [r for r in recs if r["phase"] == "scored" and not r["aborted"]]
    complete = state["t0"] is not None and state["t1"] is not None and not timed_out
    w0 = state["t0"] or t_start
    w1 = state["t1"] or time.time()
    win = max(1e-9, w1 - w0)
    ok = [r for r in scored if r["first_s"] and r["last_s"] and r["last_s"] > r["first_s"]]
    dec_tok = sum(r["last_tok"] - r["first_tok"] for r in ok)
    dec_s = sum(r["last_s"] - r["first_s"] for r in ok)
    rates = [(r["last_tok"] - r["first_tok"]) / (r["last_s"] - r["first_s"]) for r in ok]
    scored_tokens = sum(r["completion_tokens"] or 0 for r in scored)
    service = sum(r["last_s"] - r["t_submit"] for r in scored if r["last_s"])

    def busy(rs):   # decode-phase seconds inside the window
        return sum(max(0.0, min(r["last_s"], w1) - max(r["first_s"], w0)) for r in rs if r["first_s"] and r["last_s"])

    def tokens_in(r):   # tokens any request (scored or filler) decoded inside the window
        def at(ts):
            return max((m[1] for m in r["marks"] if m[0] <= ts), default=0)
        return at(w1) - at(w0)
    stalls = []
    for r in ok:
        ms = [m for m in r["marks"] if m[0] >= r["first_s"]]
        stalls += [b[0] - a_[0] for a_, b in zip(ms, ms[1:]) if b[0] - a_[0] >= 0.25]
    prompt = sum(r["prompt_tokens"] or 0 for r in scored)
    cached = sum(r["cached_tokens"] or 0 for r in scored)
    forced_bad = [r for r in scored if r["completion_tokens"] != r["asked"]]
    c0, c1 = state["m0"], m1
    drafts = c1.get("vllm:spec_decode_num_drafts_total", 0) - c0.get("vllm:spec_decode_num_drafts_total", 0)
    acc = c1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - c0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    ttfts = sorted(r["ttft_s"] for r in scored if r["ttft_s"] is not None)
    pts = sorted(r["prompt_tokens"] or 0 for r in scored)
    gens = sorted(r["asked"] for r in scored)
    work_hash = hashlib.sha256("".join(f"{r['slot']}:{r['turn']}:{r['work_sha']}\n" for r in
                                       sorted(scored, key=lambda r: (r["slot"], r["turn"]))).encode()).hexdigest()
    ends = sorted(state["slot_end"].values())
    summary = {"window_s": round(win, 1), "scored_requests": len(scored), "errors": len(errors),
               "chars_per_token": round(cpt, 3), "slots": n, "preset": a.preset, "dist": a.dist,
               "think_s": a.think, "gen": a.gen, "tool": a.tool,
               "per_stream_decode": round(dec_tok / dec_s, 1) if dec_s else None,
               "request_decode_p50": round(st.median(rates), 1) if rates else None,
               "aggregate_decode": round(sum(tokens_in(r) for r in recs) / win, 1),
               "mean_decoding": round(busy(recs) / win, 2),
               "ttft_p50_s": _q(ttfts, 0.5), "ttft_p90_s": _q(ttfts, 0.9),
               "prompt_p50": _q(pts, 0.5), "prompt_p90": _q(pts, 0.9),
               "cached_share": round(cached / prompt, 3) if prompt else None,
               "stalls_ge_0_25s": len(stalls), "stall_s_total": round(sum(stalls), 2),
               "forced_length_bad": len(forced_bad),
               "acceptance_length": round(1 + acc / drafts, 3) if drafts else None,
               "reply_p50": _q(gens, 0.5), "reply_p90": _q(gens, 0.9)}
    cache_ok = a.preset == "pi" or (summary["cached_share"] or 0) >= 0.85
    summary["valid"] = bool(complete and not errors and not forced_bad and len(scored) == n * S
                            and len(scored) >= 30 and cache_ok)
    summary.update({
        "mode": "fixed-work", "warm_turns": W, "scored_turns": S,
        "think_mode": "closed-loop" if a.closed_loop else "plan", "replies": a.replies, "request_seed": a.request_seed,
        "salt_nonce": nonce, "timed_out": timed_out,
        "scored_tokens": scored_tokens,                       # fixed by the plan
        "scored_tokens_per_s": round(scored_tokens / win, 1),  # fixed work / window (diluted by the slowest slot's think)
        "service_s_sum": round(service, 3),                   # sum over scored turns of submit -> last token (no think)
        "service_tok_s": round(scored_tokens / service, 2) if service else None,
        "mean_decoding_scored": round(busy(scored) / win, 2),
        "slot_end_spread_s": round(ends[-1] - ends[0], 2) if ends else None,   # first to last slot finishing its scored turns
        "filler_requests": sum(1 for r in recs if r["phase"] == "filler"),
        "filler_aborted": sum(1 for r in recs if r["phase"] == "filler" and r["aborted"]),
        "plan_hash": plan_hash, "work_hash": work_hash})
    (out / "errors.json").write_text(json.dumps(errors, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--corpus", default=str(HERE / "inputs/code-corpus.txt"))
    ap.add_argument("--ladder", default=LADDER_PROD, help="base:steps per slot (one session slot each)")
    ap.add_argument("--slots", type=int, default=0, help="use this many slots, cycling the ladder (0 = ladder length)")
    ap.add_argument("--gen", type=int, default=700)
    ap.add_argument("--tool", type=int, default=2020)
    ap.add_argument("--think", type=float, default=11.0)
    ap.add_argument("--stagger", type=float, default=3.0)
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--warmup", type=float, default=90.0)
    ap.add_argument("--grace", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--dist", choices=("gauss", "lognormal"), default="gauss",
                    help="lognormal: --gen / --tool / --think are medians and the --*-p90 options their p90")
    ap.add_argument("--gen-p90", type=float, default=0.0)
    ap.add_argument("--tool-p90", type=float, default=0.0)
    ap.add_argument("--think-p90", type=float, default=0.0)
    ap.add_argument("--think-quantiles", default="", help="p:seconds,... empirical think-time quantile table (overrides --think)")
    ap.add_argument("--preset", choices=("swe", "pi"), default="swe",
                    help="pi: a coding-agent traffic shape (think = autonomous step gaps, see main): prompt p10/p50/p90"
                         " 39K/115K/202K tokens, ~99 %% cached, reply p50/p90 282/1,430 tokens, tool output p50/p90"
                         " 680/6,643 chars, 8 deep long-lived slots (6-10 sessions at once)")
    fx = ap.add_argument_group("fixed work (opt-in)")
    fx.add_argument("--fixed-work", action="store_true",
                    help="same per-slot request plan every run; score turns [warm, warm+scored) of every slot; "
                         "--duration + --grace become a safety timeout (hit = invalid); --warmup is unused")
    fx.add_argument("--fixed-warm-turns", dest="warm_turns", type=int, default=3, help="unscored turns per slot before the start barrier (>= 1)")
    fx.add_argument("--fixed-scored-turns", dest="scored_turns", type=int, default=20, help="scored turns per slot")
    fx.add_argument("--fixed-closed-loop", dest="closed_loop", action="store_true", help="zero think time (same requests, no gaps)")
    fx.add_argument("--fixed-replies", dest="replies", choices=("synthetic", "real"), default="synthetic",
                    help="history replies: corpus text of the forced length (byte-identical prompts) or the server's own text")
    fx.add_argument("--fixed-request-seed", dest="request_seed", action="store_true", help="per-request sampling seed derived from (seed, slot, turn)")
    fx.add_argument("--fixed-salt-nonce", dest="salt_nonce", default="", help="hex nonce in every salt (default: random per run; never feeds the plan)")
    a = ap.parse_args()
    if a.preset == "pi":
        a.ladder = "15000:40,35000:40,55000:40,75000:40,95000:40,115000:40,135000:40,160000:40"   # + ~1.4K/step
        a.slots = a.slots or 8
        a.dist, a.gen, a.gen_p90, a.tool, a.tool_p90 = "lognormal", 282, 1430, 218, 2129
        # gap from a reply's end to the session's next request (tool run + client), autonomous steps only:
        # p10 0.01, p50 0.05, p75 0.48, p90 5.17, p99 229 s (cap 60)
        a.think_quantiles = "0:0,0.1:0.01,0.5:0.05,0.75:0.48,0.9:5.17,0.99:60,1:60"
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    corpus = Path(a.corpus).read_text()
    while len(corpus) < 6_000_000:
        corpus += corpus
    probe = corpus[:200_000]
    cpt = len(probe) / post_json(a.url, "/tokenize", {"model": MODEL, "prompt": probe, "add_special_tokens": False})["count"]
    ladder = [tuple(int(x) for x in e.split(":")) for e in a.ladder.split(",") if e.strip()]
    slots = [ladder[i % len(ladder)] for i in range(a.slots or len(ladder))]
    if a.fixed_work:
        return run_fixed(a, out, corpus, cpt, slots)
    rng0 = random.Random(a.seed)
    t_start = time.time()
    deadline = t_start + a.duration
    lock = threading.Lock()
    sink = open(out / "requests.jsonl", "w")
    errors = []
    m0 = {}

    def slot_worker(i, base_tokens, steps):
        rng = random.Random(rng0.randrange(1 << 30) + i)
        time.sleep(i * a.stagger)
        inst = 0
        while time.time() < deadline:
            salt = f"[session {i}.{inst} {rng.getrandbits(64):016x}]\n"
            off = rng.randrange(0, len(corpus) - 4_000_000)
            base_chars = int(base_tokens * cpt)
            msgs = [{"role": "user", "content": salt + "Repository context:\n" + corpus[off:off + base_chars] + TASK}]
            cur = off + base_chars
            for step in range(steps):
                if time.time() >= deadline:
                    return
                if a.dist == "lognormal":
                    g = int(min(4096, max(16, draw(rng, a.gen, a.gen_p90))))
                else:
                    g = max(64, int(rng.gauss(a.gen, a.gen * 0.5)))
                try:
                    t0, first_any, marks, usage, text = chat(a.url, msgs, g, a.duration + a.grace)
                except Exception as e:  # noqa: BLE001
                    with lock:
                        errors.append({"slot": i, "inst": inst, "step": step, "error": repr(e)[:300], "t": time.time()})
                    return
                tx = [m for m in marks if m[2]] or marks
                rec = {"slot": i, "inst": inst, "step": step, "t_submit": t0, "ttft_s": (first_any - t0) if first_any else None,
                       "first_s": tx[0][0] if tx else None, "last_s": tx[-1][0] if tx else None,
                       "first_tok": tx[0][1] if tx else None, "last_tok": tx[-1][1] if tx else None,
                       "asked": g, "completion_tokens": (usage or {}).get("completion_tokens"),
                       "prompt_tokens": (usage or {}).get("prompt_tokens"),
                       "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                       "marks": [[round(m[0], 4), m[1]] for m in marks]}
                with lock:
                    sink.write(json.dumps(rec) + "\n")
                    sink.flush()
                tool_tokens = min(8000.0, max(8.0, draw(rng, a.tool, a.tool_p90))) if a.dist == "lognormal" else a.tool
                tool = corpus[cur:cur + int(tool_tokens * cpt)]
                cur += int(tool_tokens * cpt)
                msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "[tool output]\n" + tool}]
                if time.time() + 0.0 >= deadline:
                    return
                if a.think_quantiles:
                    think = quantile_draw(rng, a.think_quantiles)
                elif a.dist == "lognormal":
                    think = min(120.0, draw(rng, a.think, a.think_p90))
                else:
                    think = max(0.0, rng.gauss(a.think, a.think * 0.4))
                time.sleep(think)
            inst += 1

    def metrics_at(t):
        time.sleep(max(0.0, t - time.time()))
        m0[t] = spec_counters(a.url)

    threads = [threading.Thread(target=slot_worker, args=(i, b, s), daemon=True) for i, (b, s) in enumerate(slots)]
    mt = [threading.Thread(target=metrics_at, args=(t_start + a.warmup,), daemon=True),
          threading.Thread(target=metrics_at, args=(deadline,), daemon=True)]
    for t in threads + mt:
        t.start()
    for t in mt:
        t.join()
    for t in threads:
        t.join(timeout=max(0.0, deadline + a.grace - time.time()))
    sink.close()
    w0, w1 = t_start + a.warmup, deadline
    recs = [json.loads(l) for l in open(out / "requests.jsonl")]
    scored = [r for r in recs if w0 <= r["t_submit"] < w1]
    ok = [r for r in scored if r["first_s"] and r["last_s"] and r["last_s"] > r["first_s"]]
    dec_tok = sum(r["last_tok"] - r["first_tok"] for r in ok)
    dec_s = sum(r["last_s"] - r["first_s"] for r in ok)

    def tokens_in(r, t0, t1):
        def at(ts):
            return max((m[1] for m in r["marks"] if m[0] <= ts), default=0)
        return at(t1) - at(t0)
    agg = sum(tokens_in(r, w0, w1) for r in ok) / (w1 - w0)
    busy = sum(max(0.0, min(r["last_s"], w1) - max(r["first_s"], w0)) for r in ok)
    stalls = []
    for r in ok:
        ms = [m for m in r["marks"] if m[0] >= r["first_s"]]
        stalls += [b[0] - a_[0] for a_, b in zip(ms, ms[1:]) if b[0] - a_[0] >= 0.25]
    prompt = sum(r["prompt_tokens"] or 0 for r in scored)
    cached = sum(r["cached_tokens"] or 0 for r in scored)
    forced_bad = [r for r in scored if r["completion_tokens"] != r["asked"]]
    c0, c1 = m0.get(w0, {}), m0.get(w1, {})
    drafts = c1.get("vllm:spec_decode_num_drafts_total", 0) - c0.get("vllm:spec_decode_num_drafts_total", 0)
    acc = c1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - c0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    ttfts = sorted(r["ttft_s"] for r in scored if r["ttft_s"] is not None)
    pts = sorted(r["prompt_tokens"] or 0 for r in scored)
    rates = [(r["last_tok"] - r["first_tok"]) / (r["last_s"] - r["first_s"]) for r in ok]

    def q(xs, p):
        return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else None
    summary = {"window_s": round(w1 - w0, 1), "scored_requests": len(scored), "errors": len(errors),
               "chars_per_token": round(cpt, 3), "slots": len(slots), "preset": a.preset, "dist": a.dist,
               "think_s": a.think, "gen": a.gen, "tool": a.tool,
               "per_stream_decode": round(dec_tok / dec_s, 1) if dec_s else None,
               "request_decode_p50": round(st.median(rates), 1) if rates else None,
               "aggregate_decode": round(agg, 1), "mean_decoding": round(busy / (w1 - w0), 2),
               "ttft_p50_s": q(ttfts, 0.5), "ttft_p90_s": q(ttfts, 0.9),
               "prompt_p50": q(pts, 0.5), "prompt_p90": q(pts, 0.9),
               "cached_share": round(cached / prompt, 3) if prompt else None,
               "stalls_ge_0_25s": len(stalls), "stall_s_total": round(sum(stalls), 2),
               "forced_length_bad": len(forced_bad),
               "acceptance_length": round(1 + acc / drafts, 3) if drafts else None}   # = Spec-Bench mean_acceptance_length
    gens = sorted(r["asked"] for r in scored)
    summary["reply_p50"], summary["reply_p90"] = q(gens, 0.5), q(gens, 0.9)
    # pi preset: deep sessions can outgrow the KV pool; a low cached share is then a finding, not a harness fault
    cache_ok = a.preset == "pi" or (summary["cached_share"] or 0) >= 0.85
    summary["valid"] = bool(not errors and not forced_bad and len(scored) >= 30 and cache_ok)
    (out / "errors.json").write_text(json.dumps(errors, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
