"""KL / top-1 vs the GPU reference through the decode entries: val16.py <md> <ref_dir>  (64 reference rows fed 64, 16, 8, 1 at a time)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glimmer_rt import GlimmerANE
md, rd = sys.argv[1:3]; m = GlimmerANE(md); m.load(verbose=False); R = json.load(open(f"{rd}/ref.json"))["seqs"]; ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64), -1, keepdims=True)
for B in (64, 16, 8, 1):
    K = []; ok = n = 0
    for k, s in enumerate(R):
        ref = np.load(f"{rd}/logits_{k}.npy"); a = s["prompt_len"] - 1; m.reset(); m.step(s["seq"][:a], want_logits=False)
        lg = np.concatenate([m.step(s["seq"][a + j:a + min(j + B, len(ref))]) for j in range(0, len(ref), B)]); lr, la = ls(ref), ls(lg)
        K += (np.exp(lr) * (lr - la)).sum(-1).tolist(); ok += int((ref.argmax(-1) == lg.argmax(-1)).sum()); n += len(ref)
        if B == 64: s["l64"] = lg.argmax(-1)
        else: s["d"] = int((s["l64"] != lg.argmax(-1)).sum())
    print(f"T={B}: KL {np.mean(K):.4f} median {np.median(K):.4f} top-1 {ok}/{n}", "argmax differs from T=64 in", sum(s.get("d", 0) for s in R) if B != 64 else 0, flush=True)
