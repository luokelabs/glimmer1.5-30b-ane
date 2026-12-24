"""Muse Glimmer 1.5 ANE runtime over the ANEMLL Forge Swift bridge (after gemma4-31b-ane/gemma_rt.py): every input,
output and KV buffer is an IOSurface bound once; chunk k output y is chunk k+1 input; calls allocate nothing.
  GlimmerANE(dir).load(); step(ids) -> logits (n, VOCAB) float32 (after output_multiplier and softcap)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import BRIDGE
sys.path.insert(0, str(BRIDGE))
import coreai_bridge as B
from glimmer_ane import sliding, WIN, NEG, hid, nkv, hd, VOCAB, OUT_MUL, SOFTCAP, embed_rows

f16 = np.float16
SHARED = ("cos_s", "sin_s", "mask_s", "mask_g", "mask_b")


def wired_gb():
    import subprocess
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    return next(int(l.split()[-1].rstrip(".")) for l in out.splitlines() if "wired down" in l) * page / 2**30


class GlimmerANE:
    def __init__(self, d):
        self.d = Path(os.path.expanduser(d)); self.man = json.loads((self.d / "manifest.json").read_text())
        self.ctx = self.man["ctx"]; self.Ts = self.man["Ts"]; self.inv = np.array(self.man["inv_freq"])
        self.tiers = sorted(self.man.get("tiers", [])) + [self.ctx]
        self.kT = bool(self.man.get("kT"))   # KT_ATTN build: K of the global layers is stored (nkv, hd, ctx)

    def _k(self, i, K):
        """K buffer of layer i as a (nkv, rows, hd) view whatever its storage layout"""
        return K.np.transpose(0, 2, 1) if self.kT and not sliding(i) else K.np

    def load(self, unit="ane", verbose=True, share=None):
        """share=<loaded GlimmerANE>: reuse its loaded models; only this instance's own KV / IO buffers and plans are made
        (a second request in flight costs ~KV + IO buffers, not another copy of the weights)."""
        w0 = wired_gb(); self.verbose = verbose
        if share is not None:
            self.models, self.fns, self.head_m, self.head = share.models, share.fns, share.head_m, share.head
            self.tiers = sorted(self.man.get("tiers", [])) + [self.ctx]
        else:
            self.models, self.fns = [], []
            for c in self.man["chunks"]:
                t0 = time.time(); m = B.Model(self.d / c["path"], compute=unit); self.models.append(m)
                self.fns.append({})
                if verbose: print(f"  loaded {c['path']} {time.time() - t0:.1f}s wired +{wired_gb() - w0:.2f} GB", flush=True)
            self.head_m = B.Model(self.d / "head.aimodel", compute=unit)
            self.head = {T: self.head_m.function(f"v{T}") for T in self.Ts if f"v{T}" in set(self.head_m.function_names)}
        self.S, self.slide = {}, {}; self.tiers = [t for t in self.tiers if any(self._nm(T, t) in self.models[0].function_names for T in self.Ts)]
        self._bind(self.tiers[0])   # larger contexts are loaded when a request grows into them: their working memory is ~2 GB
        if verbose: print(f"  tiers {self.tiers}, bound {self.tiers[0]}; wired +{wired_gb() - w0:.2f} GB", flush=True)
        self.reset()

    def _nm(self, T, tier): return f"v{T}" if tier == self.ctx else f"v{T}c{tier}"

    def _bind(self, tier):
        t0 = time.time(); slide = self.slide
        for m, fn in zip(self.models, self.fns):
            have = set(m.function_names); fn.update({(T, tier): m.function(self._nm(T, tier)) for T in self.man["Ts"] if self._nm(T, tier) in have and (T, tier) not in fn})
        st = {"kv": {}, "io": {}, "new": {}, "plan": {}, "logits": {}, "y": {}, "hb": {}, "binds": {}, "ys": {}}
        Ts = [T for T in self.man["Ts"] if all((T, tier) in fn for fn in self.fns)]
        st["Ts"] = Ts
        for c, fn in zip(self.man["chunks"], self.fns):
            f = fn[(Ts[0], tier)]
            for i in c["layers"]:
                if sliding(i):
                    if i not in slide: slide[i] = (f.buffer("input", f"k{i}"), f.buffer("input", f"v{i}"))
                    st["kv"][i] = slide[i]
                else:
                    st["kv"][i] = (f.buffer("input", f"k{i}"), f.buffer("input", f"v{i}"))
        for T in Ts:
            io, binds, new, hb, ys = {}, [], {}, {}, []
            x = self.fns[0][(T, tier)].buffer("input", "x"); io["x"] = x
            for c, fn in zip(self.man["chunks"], self.fns):
                f = fn[(T, tier)]; ins = {"x": x}
                for n in f.input_names:
                    if n in SHARED:
                        if n not in io: io[n] = f.buffer("input", n)
                        ins[n] = io[n]
                outs = {"y": f.buffer("output", "y")}
                for i in c.get("taps", []):
                    outs[f"h{i}"] = hb[i] = f.buffer("output", f"h{i}")
                hb[c["layers"][-1]] = outs["y"]
                for i in c["layers"]:
                    ins[f"k{i}"], ins[f"v{i}"] = st["kv"][i]
                    new[i] = (f.buffer("output", f"kn{i}"), f.buffer("output", f"vn{i}"))
                    outs[f"kn{i}"], outs[f"vn{i}"] = new[i]
                binds.append(f.bind(ins, outs)); x = outs["y"]; ys.append(x)
            st["io"][T], st["new"][T], st["y"][T], st["hb"][T] = io, new, x, hb
            st["plan"][T] = {False: B.Plan(binds)}; st["binds"][T], st["ys"][T] = binds, ys
            if T in self.head:
                h = self.head[T]; st["logits"][T] = h.buffer("output", "logits")
                st["plan"][T][True] = B.Plan(binds + [h.bind({"x": x}, {"logits": st["logits"][T]})])
        self.S[tier] = st; self.t_bind = time.time() - t0

    def _leave(self):
        """drop the current context size before another one is loaded, so two are never in memory at once"""
        for k in self.S[self.tier]: setattr(self, k, None)
        for t in list(self.S): self._drop(t)

    def _drop(self, tier):
        """free the functions and buffers of a context size (not the shared sliding-window KV)"""
        self.S.pop(tier, None)
        for fn in self.fns:
            for k in [k for k in fn if k[1] == tier]: del fn[k]

    def _use(self, tier):
        self.tier = self.cap = tier
        if tier not in self.S:
            self._bind(tier)
            if self.verbose: print(f"  context {tier} loaded in {self.t_bind:.1f}s", flush=True)
        for k, v in self.S[tier].items(): setattr(self, k, v)

    def _ensure(self, need):
        if need <= self.cap: return
        old = {i: (self._k(i, k)[:, :self.pos].copy(), v.np[:, :self.pos].copy()) for i, (k, v) in self.kv.items() if not sliding(i)}
        self._leave(); self._use(min(t for t in self.tiers if t >= need))
        for i, (k, v) in old.items():
            self._k(i, self.kv[i][0])[:, :self.pos] = k; self.kv[i][1].np[:, :self.pos] = v

    def reset(self):
        if getattr(self, "tier", None) not in (None, self.tiers[0]): self._leave()
        self._use(self.tiers[0]); self.pos = 0; self.rowpos = np.full(WIN, -10**9)

    def segments(self, n, pos=0):
        """[(a, b)] prefill calls for n prompt tokens from position pos: the largest entry of the context size each call lands in
        (e.g. 64 below 4K, 32 above); the last call fits an entry the output head also has."""
        has = lambda t: [T for T in self.man["Ts"] if self._nm(T, t) in self.models[0].function_names]
        out, a = [], 0; tier = lambda need: min(t for t in self.tiers if t >= max(need, self.cap))   # never below the context size already in use
        while a < n:
            m = min(n - a, max(has(tier(0)))); Ts = has(tier(pos + a + m)); m = min(m, max(Ts))
            if a + m == n and min(T for T in Ts if T >= m) not in self.head: m = min(m, max(T for T in Ts if T in self.head))
            out.append((a, a + m)); a += m
        return out

    def _embed(self, ids):
        """embed_rows with a per-token cache (dequantizing from the MLX weights costs ~ms per call)."""
        c = self.__dict__.setdefault("_ecache", {})
        miss = sorted({int(t) for t in ids if int(t) not in c})
        if miss:
            for t, r in zip(miss, embed_rows(miss)): c[t] = r.astype(f16)
        return np.stack([c[int(t)] for t in ids])

    def step(self, ids, want_logits=True, commit=True, times=False, argmax=False, tree=None):
        """Run len(ids) new tokens (split into the largest entries that fit). Returns logits of the last call's rows.
        tree = (depth, mask) (n,), (n, n) bool: row a sits at position pos + depth[a] and sees row b of this call where mask[a, b]
        (needs an entry with mask_b); commit the chosen rows with commit_path."""
        n = len(ids); assert self.pos + n <= self.ctx
        self._ensure(self.pos + n)
        Tm = max(self.Ts)
        if n > Tm or (want_logits and tree is None and min(t for t in self.Ts if t >= n) not in self.head):   # the head lacks the largest entry
            seg = self.segments(n, self.pos)
            for a, b in seg[:-1]: self.step(ids[a:b], want_logits=False)
            return self.step(ids[seg[-1][0]:], want_logits, commit, times, argmax)
        T = min(t for t in self.Ts if t >= n)
        io = self.io[T]
        x = np.zeros((T, hid), f16); x[:n] = self._embed(ids)
        p = self._positions(T, tree)
        io["x"].np[...] = x.T.reshape(1, hid, 1, T)
        wl = bool(want_logits and T in self.head)
        t_run = time.perf_counter(); self.times = self.plan[T][wl].run(times); self.t_run = time.perf_counter() - t_run
        self._pend = (T, p, n)
        if commit: self.commit_rows(n)
        if not wl: return None
        if argmax:   # greedy only: output multiplier (>0) and softcap are monotonic, so take argmax of the raw fp16 logits
            try:   # torch's CPU argmax is ~4x faster than numpy's on (VOCAB, T) fp16 (1.1 vs 4.5 ms)
                import torch; return torch.from_numpy(self.logits[T].np.reshape(VOCAB, T)).argmax(0)[:n].numpy()
            except ImportError:
                return self.logits[T].np.reshape(VOCAB, T)[:, :n].argmax(0)
        lg = self.logits[T].np.astype(np.float32).T[:n] * OUT_MUL
        return np.tanh(lg / SOFTCAP) * SOFTCAP

    def step_tail(self, h, kv, taps, c0, want_logits=False):
        """Finish n <= max(Ts) tokens whose layers before chunk c0 were computed elsewhere (GPU).
        h (n, hid) f16 = hidden entering chunk c0; kv {layer: (k, v)} each (nkv, n, hd) f16; taps {layer: (n, hid)}."""
        n = len(h); self._ensure(self.pos + n); T = min(t for t in self.Ts if t >= n)
        p = self._positions(T); x = self.ys[T][c0 - 1].np
        x[...] = 0; x[0, :, 0, :n] = h.T
        for i, (k, v) in kv.items(): self.new[T][i][0].np[:, :n], self.new[T][i][1].np[:, :n] = k, v
        for i, t in taps.items(): self.hb[T][i].np[0, :, 0, :n] = t.T
        wl = bool(want_logits); key = (T, c0, wl); plans = self.S[self.tier].setdefault("tail", {})
        if key not in plans:
            b = self.binds[T][c0:]
            plans[key] = B.Plan(b + [self.head[T].bind({"x": self.y[T]}, {"logits": self.logits[T]})] if wl else b)
        plans[key].run(); self._pend = (T, p, n); self.commit_rows(n)
        if not wl: return None
        lg = self.logits[T].np.astype(np.float32).T[:n] * OUT_MUL
        return np.tanh(lg / SOFTCAP) * SOFTCAP

    def _positions(self, T, tree=None):
        """positions of the next T rows; also fills the rotary and mask inputs of entry T."""
        io = self.io[T]; p = self.pos + np.arange(T)
        if "mask_b" in io:
            see = np.tril(np.ones((T, T), bool))
            if tree is not None: n = len(tree[0]); p[:n] = self.pos + tree[0]; see[:n, :n] = tree[1]
            io["mask_b"].np[...] = np.where(see, 0, NEG)
        else: assert tree is None, f"entry T={T} has a fixed causal mask"
        if "cos_s" in io:
            fr = np.outer(p, self.inv); emb = np.concatenate([fr, fr], -1)
            io["cos_s"].np[...] = np.cos(emb); io["sin_s"].np[...] = np.sin(emb)
        if "mask_s" in io:
            d = p[:, None] - self.rowpos[None, :]
            io["mask_s"].np[...] = np.where((d > 0) & (d < WIN), 0, NEG)
        if "mask_g" in io:
            io["mask_g"].np[...] = np.where(np.arange(self.cap)[None, :] < self.pos, 0, NEG)
        return p

    def commit_path(self, rows):
        """commit the given rows (root to leaf) of the last tree step as the next len(rows) positions."""
        T, _, _ = self._pend; m = len(rows); p = self.pos + np.arange(m)
        for i, (kn, vn) in self.new[T].items():
            K, V = self.kv[i]; dst = p % WIN if sliding(i) else p
            self._k(i, K)[:, dst] = kn.np[:, rows]; V.np[:, dst] = vn.np[:, rows]
        self.rowpos[p % WIN] = p; self.pos += m

    def features(self, k):
        """(k, len(taps)*hid) float32: drafter features (outputs of the tap layers) of the first k rows (or the rows in list k) of the last step."""
        T = self._pend[0]; k = slice(k) if isinstance(k, (int, np.integer)) else k
        return np.concatenate([self.hb[T][l].np.reshape(hid, T).T[k] for l in self.man["taps"]], -1).astype(np.float32)

    def commit_rows(self, m):
        T, p, n = self._pend
        a = int(p[0])
        for i, (kn, vn) in self.new[T].items():
            K, V = self.kv[i]
            if sliding(i):
                s = a % WIN; parts = [(s, 0, min(m, WIN - s))]
                if s + m > WIN: parts.append((0, WIN - s, m - (WIN - s)))
            else:
                parts = [(a, 0, m)]
            for dst, src, k in parts:
                self._k(i, K)[:, dst:dst + k] = kn.np[:, src:src + k]; V.np[:, dst:dst + k] = vn.np[:, src:src + k]
        self.rowpos[p[:m] % WIN] = p[:m]
        self.pos += m

    def rollback(self, L):
        """forget positions >= L (only safe while the sliding ring has not wrapped past them)."""
        self.rowpos[self.rowpos >= L] = -10**9; self.pos = L
