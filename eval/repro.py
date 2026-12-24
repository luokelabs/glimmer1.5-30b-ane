"""Is the hybrid prefill reproducible? repro.py <md> <prompts.json> <c0> [n]: per prompt, prefill n times pipelined and once serial; compare KV, features, logits bit for bit."""
import os, sys, json, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_prefill import *
md, src, c0 = sys.argv[1], sys.argv[2], int(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 4
target, _, tok = load_drafter(); m = GlimmerANE(md); m.load(verbose=False); hy = Hybrid(target, m, c0)
h = lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()[:6]
for p in json.load(open(src)):
    e = tok.encode(tok.apply_chat_template([{"role": "user", "content": p[1]}], add_generation_prompt=True, tokenize=False, reasoning_effort="low"), add_special_tokens=False)
    for k in range(n + 1):
        lg, f = hy.prefill(e, serial=(k == n)); L = 4 * c0
        kv = lambda a, b: h(np.stack([x[:, :len(e)] for i in range(a, b) if not sliding(i) for x in (m._k(i, m.kv[i][0]), m.kv[i][1].np)])) if b > a else "-"
        print(p[0], len(e), "serial" if k == n else f"pipe{k}", "kv gpu", kv(0, L), "kv ane", kv(L, 52), "feat", h(f), "logits", h(lg), int(lg[-1].argmax()), flush=True)
