"""Record DFlash-2's full candidate lattice at every position of known greedy outputs: tree_collect.py <out.npz> <ane_spec output of spec_prompts.json> <acc_gen output.jsonl>
Any draft shape (chain / tree) can then be replayed offline (tree_sim.py). Outputs: the 16 speed prompts + a sample of the accuracy run."""
import json, os, sys, time, gc
import numpy as np, mlx.core as mx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from ane_spec import load_drafter
from glimmer_rt import GlimmerANE
target, dr, tok = load_drafter()
enc = lambda p: tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False, reasoning_effort="low"), add_special_tokens=False)
S = []
for (cat, p, *_), r in zip(json.load(open(paths.ROOT / "eval/prompts/spec_prompts.json")), json.load(open(sys.argv[2]))["res"]): S.append(("bench/" + cat, enc(p), r["out"]))
cnt = {}
for l in open(sys.argv[3]):
    r = json.loads(l); t = r["task"]
    if len(r["out"]) >= 40 and cnt.get(t, 0) < 12: cnt[t] = cnt.get(t, 0) + 1; S.append(("acc/" + t, enc(r["prompt"]), r["out"][:300]))
m = GlimmerANE(paths.ANE_MODEL); m.load(verbose=False); F = []; Tm = max(m.Ts)
for c, ids, out in S:
    m.reset(); a = ids + out[:-1]; f = []
    for j in range(0, len(a), Tm): m.step(a[j:j + Tm], want_logits=False); f.append(m.features(len(a[j:j + Tm])).astype(np.float16))
    F.append(np.concatenate(f))
assert all(np.isfinite(f).all() for f in F)
del m; gc.collect(); print("features done", sum(map(len, F)), flush=True)
B, cfg = 16, dr.config; dr.reset(target); sel = dr.candidate_selector; K = sel.top_k; greedy = lambda l: mx.argmax(l, axis=-1)


def lattice(last, hidden, cache):
    h = dr._hidden(mx.array([[last] + [int(cfg.mask_token_id)] * (B - 1)], dtype=mx.int32), hidden, cache)[:, 1:]
    lg = dr._logits(h)[0].astype(mx.float32); c = mx.argpartition(lg, -K, axis=-1)[:, -K:]; u = mx.take_along_axis(lg, c, axis=-1)
    hp = sel.hidden_projection(h)[0].astype(mx.float32); su = sel.successor_codebook(c).astype(mx.float32) * hp[:, None]   # (15,K,r)
    e0 = su[0] @ sel.predecessor_codebook(mx.array([last])).astype(mx.float32)[0]
    e = sel.predecessor_codebook(c[:-1]).astype(mx.float32) @ su[1:].transpose(0, 2, 1)     # (14, parent, child)
    r = (c, u, mx.logsumexp(lg, axis=-1), e0, e); mx.eval(*r, *[s for q in cache for s in (q.keys, q.values) if s is not None]); return [np.array(x) for x in r]


R = dict(c=[], u=[], z=[], e0=[], e=[]); t0 = time.time(); bad = 0
for n, ((cat, ids, out), f) in enumerate(zip(S, F)):
    P, cache, ref = len(ids), dr.reset(target), dr.reset(target)
    for t in range(len(out) - 1):
        hid = mx.array(f[None, :P] if t == 0 else f[None, P + t - 1:P + t], dtype=mx.bfloat16)
        r = lattice(out[t], hid, cache)
        if n < 4:                      # self-check: greedy walk through the lattice == draft_block
            d = np.array(dr.draft_block(out[t], hid, ref, B, greedy, mx.int32))[0]; j = int((r[1][0] + r[3]).argmax()); w = [j]
            for k in range(14): j = int((r[1][k + 1] + r[4][k][j]).argmax()); w.append(j)
            bad += int((d != r[0][np.arange(15), w]).any())
        for k, x in zip(R, r): R[k].append(x.astype(np.int32 if k == "c" else np.float16 if k == "e" else np.float32))
    print(n + 1, len(S), cat, len(out), f"{time.time() - t0:.0f}s, chain mismatch {bad}", flush=True)
np.savez(sys.argv[1], **{k: np.stack(v) for k, v in R.items()}, out=np.concatenate([o for _, _, o in S]), n=[len(o) for _, _, o in S], cat=[c for c, _, _ in S])
print("COLLECTED", flush=True)
