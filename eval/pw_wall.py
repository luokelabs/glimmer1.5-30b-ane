"""pw_wall.py <mactop.json> <multi.json>: average machine power and J/token over the whole run (wall incl. prefill)."""
import json, re, sys
from datetime import datetime
S = [(datetime.fromisoformat(m.group(1)).timestamp(), json.loads(m.group(2)))
     for m in re.finditer(r'\{"timestamp":"([^"]+)","soc_metrics":(\{[^}]*\})', open(sys.argv[1]).read())]
d = json.load(open(sys.argv[2])); w0, w1 = d["wall"]; ss = [x for t, x in S if w0 <= t <= w1]
P = sum(x["total_power"] for x in ss) / len(ss); G = sum(x["gpu_power"] for x in ss) / len(ss); N = sum(r["tokens"] for r in d["res"])
print(f"{d['streams']} streams: avg machine {P:.1f} W (GPU {G:.1f} W), {N / (w1 - w0):.2f} tok/s aggregate, {P * (w1 - w0) / N:.3f} J/token "
      f"(above idle {(P - 7.96) * (w1 - w0) / N:.3f}), {len(ss)} samples")
