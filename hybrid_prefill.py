"""GPU + ANE pipelined prefill: the GPU (MLX INT4, main thread) runs the first 4*c0 layers of prompt segment j+1 while the ANE
(worker thread) runs the remaining chunks of segment j. KV and tap features of the GPU layers are written into the ANE buffers,
so decoding afterwards is the usual GPU-draft + ANE-verify loop.
  hybrid_prefill.py bench <md> <prompts.json> <c0> <out.json> [reps]    c0 = 0: ANE only
  hybrid_prefill.py val   <md> <ref dir> <c0>                           KL / top-1 against the GPU reference
  hybrid_prefill.py ident <md> <prompts.json> <c0>                      pipelined == same split run serially (logits, features)"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.base import create_causal_mask
from glimmer_rt import GlimmerANE, wired_gb
from glimmer_ane import sliding, WIN
from ane_spec import load_drafter, MLX, DWIN


class Hybrid:
    def __init__(self, target, m, c0):
        self.m, self.c0, self.nl = m, c0, sum(len(c["layers"]) for c in m.man["chunks"][:c0])
        self.lm = target.language_model.model; self.pool = ThreadPoolExecutor(1)
        self.taps = [t for t in m.man["taps"] if t < self.nl]

    def gpu(self, ids, cache):
        """first nl layers of one segment on the GPU -> numpy hidden, new K/V, tap hiddens"""
        n, p = len(ids), cache[0].offset; h = self.lm.embed_norm(self.lm.embed_tokens(mx.array([ids]))); taps = {}
        full, win = create_causal_mask(n, p), create_causal_mask(n, p, window_size=WIN)
        for i in range(self.nl):
            h = self.lm.layers[i](h, mask=win if sliding(i) else full, cache=cache[i])
            if i in self.taps: taps[i] = h
        f = lambda a: a.astype(mx.float16)
        r = [f(h[0])] + [f(taps[i][0]) for i in self.taps]
        for i in range(self.nl): r += [f(cache[i].keys[0, :, p:p + n]), f(cache[i].values[0, :, p:p + n])]
        mx.eval(r); r = [np.array(a) for a in r]; k = 1 + len(self.taps)
        return r[0], {i: (r[k + 2 * i], r[k + 2 * i + 1]) for i in range(self.nl)}, dict(zip(self.taps, r[1:k]))

    def ane(self, seg, g, last, keep=True):
        t = time.perf_counter(); m = self.m
        lg = m.step_tail(*g, self.c0, want_logits=last) if self.c0 else m.step(seg, want_logits=last)
        return lg, m.features(len(seg)) if keep else None, time.perf_counter() - t

    def prefill(self, ids, serial=False):
        """logits of the last segment's rows, drafter features of the last DWIN rows; self.busy = (GPU s, ANE s)"""
        self.m.reset(); cache = [KVCache() for _ in range(self.nl)]; futs = []; tg = 0.0
        for a, b in self.m.segments(len(ids)):
            seg = ids[a:b]; g = None
            if self.c0: t = time.perf_counter(); g = self.gpu(seg, cache); tg += time.perf_counter() - t
            futs.append(self.pool.submit(self.ane, seg, g, b == len(ids), b > len(ids) - DWIN))
            if serial: futs[-1].result()
            if self.c0: self.m._embed(seg)   # keep the embedding cache as warm as an ANE-only prefill does (else ~3 ms of misses per verify call); the ANE is the bottleneck here
        r = [f.result() for f in futs]; self.busy = (tg, sum(x[2] for x in r))
        return r[-1][0], np.concatenate([x[1] for x in r if x[1] is not None])[-DWIN:]


if __name__ == "__main__":
    mode, md, src, c0 = sys.argv[1:4] + [int(sys.argv[4])]
    target, _, tok = load_drafter(); m = GlimmerANE(md); m.load(verbose=False); hy = Hybrid(target, m, c0)
    enc = lambda p: tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False, reasoning_effort="low"), add_special_tokens=False)
    if mode == "val":
        R = json.load(open(f"{src}/ref.json")); K = []; ok = n = 0; ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64), -1, keepdims=True)
        for k, s in enumerate(R["seqs"]):
            ref = np.load(f"{src}/logits_{k}.npy").astype(np.float64); a = s["prompt_len"] - 1; hy.prefill(s["seq"][:a])
            lg = np.concatenate([m.step(s["seq"][a + j:min(a + j + 16, a + len(ref))]) for j in range(0, len(ref), 16)]); lr, la = ls(ref), ls(lg)
            K += (np.exp(lr) * (lr - la)).sum(-1).tolist(); print(f"  seq {k} ({a} tok): KL {np.mean(K[-len(ref):]):.4f} top-1 {int((ref.argmax(-1) == lg.argmax(-1)).sum())}/{len(ref)}");
            ok += int((ref.argmax(-1) == lg.argmax(-1)).sum()); n += len(ref)
        print(f"c0 {c0}: KL mean {np.mean(K):.4f} median {np.median(K):.4f}; top-1 {ok}/{n}", flush=True); sys.exit()
    P = json.load(open(src)); E = [enc(p[1]) for p in P]
    if mode == "ident":
        for e in E[:3]:
            a = hy.prefill(e, serial=True); b = hy.prefill(e); print(len(e), "logits equal", np.array_equal(a[0], b[0]), "features equal", np.array_equal(a[1], b[1]), flush=True)
        sys.exit()
    hy.prefill(E[0]); hy.prefill(E[0]); res = []
    for rep in range(int(sys.argv[6]) if len(sys.argv) > 6 else 3):
        for p, e in zip(P, E):
            t0 = time.time(); lg, _ = hy.prefill(e); t1 = time.time()
            res.append({"cat": p[0], "prompt_tokens": len(e), "tokens": 1, "pf_wall": [t0, t1], "wall": [t1, t1], "ttft": t1 - t0, "first": int(lg[-1].argmax()), "busy": hy.busy})
    N = sum(r["prompt_tokens"] for r in res); W = sum(r["ttft"] for r in res); G, A = (sum(r["busy"][k] for r in res) for k in (0, 1))
    print(f"c0 {c0} ({hy.nl} GPU layers): prefill {N / W:.1f} tok/s; GPU busy {100 * G / W:.0f}%, ANE busy {100 * A / W:.0f}%; GPU {1e3 * G / N:.2f} ms/tok, ANE {1e3 * A / N:.2f} ms/tok; wired {wired_gb():.1f} GB, MLX active {mx.get_active_memory() / 1e9:.1f} GB", flush=True)
    json.dump({"res": res, "c0": c0}, open(sys.argv[5], "w"))
