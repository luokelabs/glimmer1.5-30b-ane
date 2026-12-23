"""Check the T=16 tree entry of the first chunk: tree_check.py <new chunk.aimodel> <old chunk.aimodel>
1 causal mask: new == old entry; 2 a random tree: every node's output == the same path run as a plain chain (old entry), with random KV history."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import BRIDGE; sys.path.insert(0, str(BRIDGE))
import coreai_bridge as B
from glimmer_ane import WIN, NEG, inv_freq, hid
T, H = 16, 300; rng = np.random.default_rng(0)


class F:
    def __init__(s, p):
        s.m = B.Model(p, compute="ane"); s.f = f = s.m.function("v16"); s.i = {n: f.buffer("input", n) for n in f.input_names}; s.o = {n: f.buffer("output", n) for n in f.output_names}
        s.pl = B.Plan([f.bind(s.i, s.o)]); print(p.split("/")[-2], sorted(n for n in s.i if n[0] not in "kv"))

    def __call__(s, x, dep, see, kv):
        p = H + dep; fr = np.outer(p, inv_freq()); e = np.concatenate([fr, fr], -1); I = s.i
        I["x"].np[...] = x.T.reshape(1, hid, 1, T); I["cos_s"].np[...] = np.cos(e); I["sin_s"].np[...] = np.sin(e)
        for n in ("mask_s", "mask_g"): I[n].np[...] = np.where(np.arange(I[n].np.shape[1])[None] < H, 0, NEG)
        if "mask_b" in I: I["mask_b"].np[...] = np.where(see, 0, NEG)
        for n, v in kv.items(): I[n].np[...] = 0; I[n].np[:, :H] = v
        s.pl.run(); return s.o["y"].np.reshape(hid, T).T.astype(np.float64).copy(), {n: s.o[n].np.astype(np.float64).copy() for n in s.o if n[:2] in ("kn", "vn")}


cos = lambda a, b: float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))
new, old = F(sys.argv[1]), F(sys.argv[2]); tri = np.tril(np.ones((T, T), bool)); chain = np.arange(T)
# realistic history: K normed rows (rms 1), V small; x = embedding-like rows
kv = {n: (lambda z: z / np.sqrt((z * z).mean(-1, keepdims=True)) if n[0] == "k" else z)(rng.standard_normal((2, H, 128))).astype(np.float16) for n in new.i if n[0] in "kv" and n[1:].isdigit()}
x = rng.standard_normal((T, hid)); x = (x / np.sqrt((x * x).mean(-1, keepdims=True))).astype(np.float16)
a, ka = new(x, chain, tri, kv); b, kb = old(x, chain, tri, kv); print(f"causal: new vs old cos {cos(a, b):.7f} max|d| {np.abs(a - b).max():.4g} equal {np.array_equal(a, b)}; finite {np.isfinite(a).all()}")
par = [-1] + [int(rng.integers(max(0, r - 5), r)) for r in range(1, T)]; dep = np.zeros(T, int); see = np.eye(T, dtype=bool)
for r in range(1, T): dep[r] = dep[par[r]] + 1; see[r] |= see[par[r]]
t, kt = new(x, dep, see, kv); worst = 1; wk = 1; nb = 1
for r in range(T):
    path = np.flatnonzero(see[r]); xx = np.zeros_like(x); xx[:len(path)] = x[path]; y, ky = old(xx, chain, tri, kv); worst = min(worst, cos(t[r], y[len(path) - 1]))
    wk = min([wk] + [cos(kt[n][:, r], ky[n][:, len(path) - 1]) for n in kt])
t2, _ = new(x, dep, tri, kv); print(f"tree parents {par}\ntree vs chain: worst node cos y {worst:.6f}, kv {wk:.6f}; control (tree positions, causal mask) worst {min(cos(t2[r], t[r]) for r in range(T)):.6f}")
print("CHECKDONE", flush=True)
