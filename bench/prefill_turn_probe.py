#!/usr/bin/env python3
"""Per-boot probe of the split-KV prefill screen (2026-12-01): TTFT of agent-shaped turns and cold prompts, plus a
fidelity dump to compare boots offline (fidelity_compare.py).
  TTFT: for each depth in 32K / 100K / 200K, a fresh salted context is warmed (cached), then a 2,141-token "tool output"
        turn over it is timed (1 output token); 3 reps each. Cold: fresh salted 32K and 128K prompts, 1 output token.
  Fidelity: 12 fixed prompts (deterministic text, no salt, so both arms see byte-identical input) at depths 4K-150K, greedy
        64 tokens with the top-20 logprobs at every position; written to OUTDIR/fidelity.json.
  URL=http://127.0.0.1:8000 python3 bench/prefill_turn_probe.py OUTDIR
Reads bench/inputs/code-corpus.txt. The archived 2026-12-01 runs read the measurement host's copy of the
headline code corpus; that copy was not re-compared with this file.
"""
import json, os, random, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = os.environ.get("URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
corpus = (HERE / "inputs/code-corpus.txt").read_text()
while len(corpus) < 4_000_000:
    corpus += corpus


def ask(content, max_tokens=1, logprobs=False):
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
    if logprobs:
        body.update(logprobs=True, top_logprobs=20)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; usage = None; toks = []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("choices"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                lp = d["choices"][0].get("logprobs") or {}
                for c in lp.get("content") or []:
                    toks.append({"t": c["token"], "lp": c["logprob"],
                                 "top": {x["token"]: x["logprob"] for x in c.get("top_logprobs", [])}})
            if d.get("usage"):
                usage = d["usage"]
    return {"ttft_s": round(ttft, 4), "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "tokens": toks}


res = {"turn": [], "cold": []}
for depth in (32_000, 100_000, 200_000):
    for rep in range(3):
        salt = f"{random.SystemRandom().getrandbits(96):024x}\n"
        ctx = salt + "Repository context follows.\n\n" + corpus[:int(depth * 3.2)]
        ask(ctx + "\n\nReply OK.")
        tool = corpus[int(depth * 3.2):int(depth * 3.2) + 6850]
        r = ask(ctx + "\n\nTool output:\n" + tool + "\n\nReply OK.")
        r.pop("tokens"); r.update(depth=depth, rep=rep, new_tokens=r["prompt_tokens"] - (r["cached_tokens"] or 0))
        res["turn"].append(r); print(json.dumps({"turn": r}), flush=True)
for n in (32_000, 128_000):
    salt = f"{random.SystemRandom().getrandbits(96):024x}\n"
    r = ask(salt + corpus[:int(n * 3.2)] + "\n\nSummarize the code above in one sentence.")
    r.pop("tokens"); r.update(target=n); res["cold"].append(r); print(json.dumps({"cold": r}), flush=True)
fid = []
QS = ["What does the last function above do? Answer in two sentences.", "List three possible bugs in the code above.",
      "Write a docstring for the first class above.", "Which external libraries does this code use?"]
for i, depth in enumerate((4_000, 16_000, 32_000, 64_000, 100_000, 150_000) * 2):
    start = (i * 99_991) % 1_000_000
    msg = f"Document {i}.\n\n" + corpus[start:start + int(depth * 3.2)] + "\n\n" + QS[i % 4]
    r = ask(msg, max_tokens=64, logprobs=True)
    fid.append({"i": i, "depth": depth, "prompt_tokens": r["prompt_tokens"], "tokens": r["tokens"]})
(out / "fidelity.json").write_text(json.dumps(fid))
t = {d: sorted(x["ttft_s"] for x in res["turn"] if x["depth"] == d) for d in (32_000, 100_000, 200_000)}
summary = {"turn_ttft_median": {d: v[1] for d, v in t.items()}, "cold_ttft": {x["target"]: x["ttft_s"] for x in res["cold"]}}
(out / "ttft.json").write_text(json.dumps({**res, "summary": summary}, indent=1))
print(json.dumps({"summary": summary}), flush=True)
