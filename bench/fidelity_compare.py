#!/usr/bin/env python3
"""Compare two fidelity dumps from prefill_turn_probe.py or fidelity_batch.py (arm X vs arm Y): per prompt, greedy
tokens matching before the first divergence, and over the positions both arms share (up to and including the first divergence) the KL(X||Y) of the
top-20 logprob distributions (renormalised over their union, missing entries at the smaller arm's floor) and
top-1 agreement. Two boots of the same arm give the noise floor.
  python3 bench/fidelity_compare.py A1/fidelity.json R1/fidelity.json"""
import json, math, sys


def kl(p, q):
    keys = set(p) | set(q)
    fp, fq = min(p.values()) - 1.0, min(q.values()) - 1.0
    P = {k: math.exp(p.get(k, fp)) for k in keys}; Q = {k: math.exp(q.get(k, fq)) for k in keys}
    sp, sq = sum(P.values()), sum(Q.values())
    return sum((P[k] / sp) * math.log((P[k] / sp) / (Q[k] / sq)) for k in keys if P[k] > 0)


a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
rows = []; kls = []; top1 = []
for x, y in zip(a, b):
    assert x["prompt_tokens"] == y["prompt_tokens"], "different prompts"
    n = min(len(x["tokens"]), len(y["tokens"])); div = next((j for j in range(n) if x["tokens"][j]["t"] != y["tokens"][j]["t"]), n)
    k = [kl(x["tokens"][j]["top"], y["tokens"][j]["top"]) for j in range(min(div + 1, n))]
    kls += k; top1 += [x["tokens"][j]["t"] == y["tokens"][j]["t"] for j in range(min(div + 1, n))]
    rows.append({"i": x["i"], "depth": x["depth"], "match_prefix": div, "of": n, "kl_mean": round(sum(k) / len(k), 6), "kl_max": round(max(k), 6)})
for r in rows:
    print(json.dumps(r))
print(json.dumps({"prompts": len(rows), "full_match": sum(r["match_prefix"] == r["of"] for r in rows),
                  "match_prefix_mean": round(sum(r["match_prefix"] for r in rows) / len(rows), 1),
                  "kl_mean": round(sum(kls) / len(kls), 6), "kl_p99": round(sorted(kls)[int(0.99 * (len(kls) - 1))], 6),
                  "kl_max": round(max(kls), 6), "positions": len(kls)}))
