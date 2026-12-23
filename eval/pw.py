"""Integrate mactop headless samples over a bench's decode or prefill windows (after gemma4-31b-ane/eval/pw_an.py).
    pw.py <mactop.json> <bench.json> [idle_W] [--pf]  -> avg machine W, avg GPU W, J/token (decode) or mJ/prompt token (--pf)"""
import json, sys, re
from datetime import datetime


def samples(p):
    s = open(p).read(); out = []
    for m in re.finditer(r'\{"timestamp":"([^"]+)","soc_metrics":(\{[^}]*\})', s):
        t = datetime.fromisoformat(m.group(1)).timestamp(); d = json.loads(m.group(2)); out.append((t, d["total_power"], d["gpu_power"]))
    return out


a = [x for x in sys.argv[1:] if not x.startswith("--")]; pf = "--pf" in sys.argv
S = samples(a[0])
if len(a) == 1 or a[1] == "-":
    print(f"avg {sum(x[1] for x in S) / len(S):.2f} W over {len(S)} samples"); sys.exit()
B = json.load(open(a[1])); idle = float(a[2]) if len(a) > 2 else 0.0
E = Eg = T = N = 0.0; ns = 0
for r in B["res"]:
    w0, w1 = r["pf_wall"] if pf else r["wall"]
    ss = [x for x in S if w0 <= x[0] <= w1 + 0.5]
    if not ss: continue
    p = sum(x[1] for x in ss) / len(ss); g = sum(x[2] for x in ss) / len(ss); dt = w1 - w0
    n = r["prompt_tokens"] if pf else r["tokens"] - 1
    E += p * dt; Eg += g * dt; T += dt; N += n; ns += len(ss)
unit = (1e3, "mJ/prompt-token") if pf else (1.0, "J/token")
print(f"{'prefill' if pf else 'decode'}: avg machine {E / T:.1f} W (GPU part {Eg / T:.1f} W), {N / T:.1f} tok/s, "
      f"{unit[0] * E / N:.3f} {unit[1]} (above idle {unit[0] * (E - idle * T) / N:.3f}), {int(N)} tokens, {ns} samples")
