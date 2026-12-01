#!/usr/bin/env python3
"""Batch-composition noise floor for fidelity comparisons (2026-12-01, split-KV screen follow-up): runs
prefill_turn_probe.py's 12 fixed fidelity prompts (greedy, 64 tokens, top-20 logprobs) on one server twice: alone,
then each one while 6 background requests decode long code continuations at T=1. Same model, same weights; only the batch composition (and so
the kernels' rounding order) differs. Compare with fidelity_compare.py OUTDIR/alone.json OUTDIR/loaded.json.
  URL=http://127.0.0.1:8000 python3 bench/fidelity_batch.py OUTDIR
Reads bench/inputs/code-corpus.txt. The archived 2026-12-01 runs read the measurement host's copy of the
headline code corpus; that copy was not re-compared with this file.
"""
import json, os, sys, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = os.environ.get("URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
corpus = (HERE / "inputs/code-corpus.txt").read_text()
while len(corpus) < 4_000_000:
    corpus += corpus
QS = ["What does the last function above do? Answer in two sentences.", "List three possible bugs in the code above.",
      "Write a docstring for the first class above.", "Which external libraries does this code use?"]


def ask(content, max_tokens, temp=0.0, logprobs=False):
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temp, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
    if logprobs:
        body.update(logprobs=True, top_logprobs=20)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    toks = []; usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("choices"):
                for c in (d["choices"][0].get("logprobs") or {}).get("content") or []:
                    toks.append({"t": c["token"], "lp": c["logprob"],
                                 "top": {x["token"]: x["logprob"] for x in c.get("top_logprobs", [])}})
            if d.get("usage"):
                usage = d["usage"]
    return {"prompt_tokens": usage["prompt_tokens"], "tokens": toks}


def run_all():
    fid = []
    for i, depth in enumerate((4_000, 16_000, 32_000, 64_000, 100_000, 150_000) * 2):
        start = (i * 99_991) % 1_000_000
        msg = f"Document {i}.\n\n" + corpus[start:start + int(depth * 3.2)] + "\n\n" + QS[i % 4]
        r = ask(msg, 64, logprobs=True)
        fid.append({"i": i, "depth": depth, "prompt_tokens": r["prompt_tokens"], "tokens": r["tokens"]})
    return fid


(out / "alone.json").write_text(json.dumps(run_all()))
stop = threading.Event()


def background(k):
    while not stop.is_set():
        ask(f"[bg {k} {time.time_ns()}]\n" + corpus[k * 50_000:k * 50_000 + 20_000] + "\n\nContinue this code.", 1024, 1.0)


ts = [threading.Thread(target=background, args=(k,), daemon=True) for k in range(6)]
[t.start() for t in ts]
time.sleep(5)
(out / "loaded.json").write_text(json.dumps(run_all()))
stop.set()
print("wrote", out / "alone.json", out / "loaded.json")
