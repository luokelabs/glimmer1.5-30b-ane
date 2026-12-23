"""Grade and compare: acc_grade.py gpu.jsonl ane.jsonl   (needs lm_eval[ifeval] and evalplus, see docs/results.md)
Writes acc_verdicts.json next to the second file."""
import json, os, re, sys
from math import comb, sqrt
from grade import humaneval, process_results


def num(t):
    m = re.findall(r"####\s*\**\$?(-?[\d,]*\.?\d+)", t) or re.findall(r"-?\d[\d,]*\.?\d*", t)
    try: return float(m[-1].replace(",", "")) if m else None
    except ValueError: return None


def grade(p):
    rows = [json.loads(l) for l in open(p)]; ok = {}
    for r in rows:
        if r["task"] == "gsm8k": ok[r["id"]] = num(r["text"]) == float(r["doc"]["answer"])
        if r["task"] == "cmmlu":
            m = re.search(r"(?<![A-Za-z])[ABCD](?![A-Za-z])", r["text"]); ok[r["id"]] = bool(m) and m.group(0) == r["doc"]["answer"]
        if r["task"] == "ifeval": ok[r["id"]] = bool(process_results(r["doc"], [r["text"]])["prompt_level_strict_acc"])
    h = [r for r in rows if r["task"] == "humaneval"]
    for t, v in (humaneval(h, "g").items() if h else ()): ok[f"humaneval/{t}"] = v["plus"]
    return {r["id"]: r for r in rows}, ok


(ra, a), (rb, b) = grade(sys.argv[1]), grade(sys.argv[2]); ids = [i for i in ra if i in rb]
for t in ("gsm8k", "cmmlu", "humaneval", "ifeval", "ALL"):
    I = [i for i in ids if t in ("ALL", ra[i]["task"])]
    if not I: continue
    n = len(I); x = sum(a[i] for i in I); y = sum(b[i] for i in I); ao = sum(a[i] and not b[i] for i in I); bo = sum(b[i] and not a[i] for i in I)
    d = ao + bo; p = min(1.0, 2 * sum(comb(d, k) for k in range(min(ao, bo) + 1)) / 2 ** d) if d else 1.0
    diff = (y - x) / n; se = sqrt(max(d - (bo - ao) ** 2 / n, 0)) / n
    print(f"{t:10s} n {n:3d}  GPU {x} ({100 * x / n:.1f}%)  ANE {y} ({100 * y / n:.1f}%)  diff {100 * diff:+.1f} pt [95% {100 * (diff - 1.96 * se):+.1f}, {100 * (diff + 1.96 * se):+.1f}]"
          f"  only GPU right {ao}, only ANE right {bo}, McNemar p {p:.2f}")
for n, r in (("GPU", ra), ("ANE", rb)):
    R = [r[i] for i in ids]; L = [len(q["out"]) for q in R]
    print(f"{n}: truncated {sum(q['finish_reason'] == 'length' for q in R)}, no final answer {sum(not q['has_final'] for q in R)}, tokens {sum(L)} (mean {sum(L) / len(L):.0f}, max {max(L)}), "
          f"past 2048 total {sum(q['prompt_tokens'] + len(q['out']) > 2048 for q in R)}, {sum(q['seconds'] for q in R) / 60:.0f} min")
json.dump({"gpu": a, "ane": b}, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "acc_verdicts.json"), "w"))
