"""Muse Glimmer 1.5 30B (text) on the Apple Neural Engine via Core AI, after gemma4-31b-ane.
  quant  <qdir> [--layers a-b] [--head]      fit 4-bit LUT (per tensor) + per-output-channel scale from the MLX 4-bit weights
  build  <out_dir> --qdir <qdir> [--layers a-b] [--chunk 4] [--ctx 4096]
  head   <out_dir> --qdir <qdir>
Weights: Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX (Meta INT4 QAT codes, byte-identical, in MLX affine g64 layout).
Design (gemma4-31b-ane): x as (1, C, 1, T); 1x1 convs; fp16-safe RMSNorm (scale by max before squaring); KV history as
read-only inputs, new K/V rows as outputs, host commits rows; several entry points (T) share one weight copy."""
from __future__ import annotations
import gc, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import GLIM_MLX as MODEL
_c = json.loads((MODEL / "config.json").read_text())
CFG = _c.get("text_config", _c)
hid, inter, nh, nkv, hd, NL = (CFG[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim", "num_hidden_layers"))
EPS, PEPS, WIN, VOCAB = CFG["rms_norm_eps"], CFG["post_norm_eps"], CFG["sliding_window"], CFG["vocab_size"]
QK, OUT_MUL, SOFTCAP = CFG["qk_scale_factor"], CFG["output_multiplier"], CFG["final_logit_softcapping"]
THETA = CFG["rope_parameters"]["rope_theta"]
LT = CFG.get("layer_types") or ["full_attention" if (NL - 1 - i) % 4 == 0 else "sliding_attention" for i in range(NL)]
f16 = np.float16
NEG = -1e4
PFX = "language_model.model."


def sliding(i): return LT[i] == "sliding_attention"


# ---------------------------------------------------------------- MLX 4-bit weights
_idx = None
_files = {}


def raw(key):
    """numpy array of one tensor from the MLX safetensors (bf16 -> float32)."""
    global _idx
    from safetensors import safe_open
    if _idx is None:
        _idx = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    fn = _idx[key]
    if fn not in _files:
        _files[fn] = safe_open(str(MODEL / fn), "pt")
    t = _files[fn].get_tensor(key)
    return t.float().numpy() if t.dtype in (torch.bfloat16, torch.float16, torch.float32) else t.numpy()


def unpack4(w):
    """uint32 (O, I/8) -> uint8 (O, I), low nibble first (MLX affine packing)."""
    w = w.astype(np.uint32)
    sh = (np.arange(8, dtype=np.uint32) * 4)
    return ((w[..., None] >> sh) & 15).astype(np.uint8).reshape(w.shape[0], -1)


def dequant(name, rows=None):
    """float32 (O, I) = scale * q + bias per group of 64 inputs (MLX affine)."""
    w, s, b = raw(name + ".weight"), raw(name + ".scales"), raw(name + ".biases")
    if rows is not None:
        w, s, b = w[rows], s[rows], b[rows]
    q = unpack4(w).astype(np.float32)
    g = q.shape[1] // s.shape[1]
    return (q.reshape(q.shape[0], -1, g) * s[..., None] + b[..., None]).reshape(q.shape[0], -1)


MATS = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", ag="self_attn.gate_proj", o="self_attn.o_proj",
            gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")
NORMS = dict(ln_in="input_layernorm", ln_post_attn="post_attention_layernorm", ln_pre_ff="pre_feedforward_layernorm",
             ln_post_ff="post_feedforward_layernorm")


def layer_dense(i):
    pre = f"{PFX}layers.{i}."
    W = {k: dequant(pre + n) for k, n in MATS.items()}
    W.update({k: raw(pre + n + ".weight").astype(np.float32) for k, n in NORMS.items()})
    return W


# ---------------------------------------------------------------- LUT fit (RTN baseline)
def fit_lut(w, iters=int(os.environ.get("LUT_ITERS", 6)), nb=4, sample=2_000_000, seed=0):
    """w (O, I) float32 -> (lut (16,) f16, idx (O, I) uint8, scale (O,) f16), W ~ scale[:, None] * lut[idx].
    Alternating: per-row scale (least squares) and one shared 16-level codebook (Lloyd on a sample)."""
    K = 2 ** nb
    sub = int(os.environ.get("FIT_SUB", 1))   # default off: fitting is ~20 s of the ~80 s per layer
    if sub > 1 and w.shape[1] >= 64 * sub:   # iterate on every sub-th column, then one full pass (5-8x faster, same SNR)
        lut16, _, s16 = fit_lut(w[:, ::sub].copy(), iters, nb, sample, seed)
        lut = lut16.astype(np.float32); edges = (lut[1:] + lut[:-1]) / 2
        idx = np.searchsorted(edges, w / s16.astype(np.float32)[:, None]).astype(np.uint8); v = lut[idx]
        s = ((w * v).sum(1) / np.maximum((v * v).sum(1), 1e-20)).astype(f16)
        idx = np.searchsorted(edges, w / s.astype(np.float32)[:, None]).astype(np.uint8)
        return lut16, idx, s
    s = np.abs(w).max(1) + 1e-12
    rng = np.random.default_rng(seed)
    lut = None
    for it in range(iters):
        u = w / s[:, None]
        flat = u.ravel(); smp = flat[rng.integers(0, flat.size, min(sample, flat.size))]
        if lut is None:
            lut = np.quantile(smp, (np.arange(K) + 0.5) / K)
        for _ in range(8):   # Lloyd on the sample
            edges = (lut[1:] + lut[:-1]) / 2
            a = np.searchsorted(edges, smp)
            for k in range(K):
                m = a == k
                if m.any(): lut[k] = smp[m].mean()
            lut.sort()
        edges = (lut[1:] + lut[:-1]) / 2
        idx = np.searchsorted(edges, u).astype(np.uint8)
        v = lut[idx]
        s = (w * v).sum(1) / np.maximum((v * v).sum(1), 1e-20)   # least-squares row scale
        s = np.where(np.abs(s) < 1e-12, 1e-12, s)
    lut16 = lut.astype(f16); s16 = s.astype(f16)
    idx = np.searchsorted(((lut16[1:].astype(np.float32) + lut16[:-1]) / 2), w / s16.astype(np.float32)[:, None]).astype(np.uint8)
    return lut16, idx, s16


def snr_db(w, wq):
    return 10 * np.log10((w.astype(np.float64) ** 2).sum() / max(((w - wq).astype(np.float64) ** 2).sum(), 1e-30))


def qmat(z, name):
    return z[f"{name}.lut"].astype(f16)[z[f"{name}.idx"]], z[f"{name}.scale"].astype(f16)


def quant_layer(i, qdir):
    out = Path(qdir) / f"L{i}.npz"
    if out.exists(): return
    t0 = time.time(); W = layer_dense(i); z = {}; rep = []
    for k in MATS:
        lut, idx, s = fit_lut(W[k])
        z[f"{k}.lut"], z[f"{k}.idx"], z[f"{k}.scale"] = lut, idx, s
        rep.append(f"{k} {snr_db(W[k], s.astype(np.float32)[:, None] * lut.astype(np.float32)[idx]):.1f}")
    np.savez(out, **z)
    print(f"L{i}: weight SNR dB " + " ".join(rep) + f" ({time.time() - t0:.0f}s)", flush=True)


def quant_head(qdir):
    out = Path(qdir) / "head.npz"
    if out.exists(): return
    t0 = time.time(); z = {}; rep = []
    # lm_head in row slabs (202048 x 6656 float32 = 5.4 GB at once)
    luts, idxs, ss = [], [], []
    W = dequant("language_model.lm_head")
    lut, idx, s = fit_lut(W)
    rep = snr_db(W, s.astype(np.float32)[:, None] * lut.astype(np.float32)[idx]); del W
    np.savez(out, **{"lm.lut": lut, "lm.idx": idx, "lm.scale": s})
    print(f"head: weight SNR {rep:.1f} dB ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- ANE modules
def rms_hidden(x, w, eps):
    """RMSNorm over channels of (1, C, 1, T) in fp16 without overflow: scale by max |x| before squaring."""
    m = x.abs().amax(1, keepdim=True).clamp_min(1e-3)
    xs = x / m
    y = xs * torch.rsqrt((xs * xs).mean(1, keepdim=True) + eps / (m * m))
    return y if w is None else y * w


def rms_last(x, eps=EPS):
    m = x.abs().amax(-1, keepdim=True).clamp_min(1e-3)
    xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(-1, keepdim=True) + eps / (m * m))


class SConv(nn.Module):
    def __init__(self, w, s=None):
        super().__init__()
        self.c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
        self.c.weight = nn.Parameter(torch.as_tensor(w).reshape(w.shape[0], w.shape[1], 1, 1), requires_grad=False)
        self.has_s = s is not None
        if self.has_s: self.register_buffer("s", torch.as_tensor(s).reshape(1, -1, 1, 1))

    def forward(self, x):
        return self.c(x) * self.s if self.has_s else self.c(x)


QDIR = None
TAPS = {int(t) for t in os.environ.get("TAPS", "1,13,25,37,49").split(",") if t}   # DFlash-2 drafter feature layers
TREE_T = {int(t) for t in os.environ.get("TREE_T", "").split(",") if t}   # entries whose within-block mask is an input (mask_b): tree drafts
KT_ATTN = os.environ.get("KT_ATTN", "0") == "1"   # long context: global K history as (nkv, hd, ctx), keys in blocks of KT_BLOCK, mask_g row 0 only; the only way 32K compiles for the ANE
KT_BLOCK = int(os.environ.get("KT_BLOCK", 2048))
KT_STREAM = os.environ.get("KT_STREAM", "1") == "1"   # 0: keep the scores of every block until the shared max is known (~+0.2 GB per chunk at 32K)
DOWN_PRE = float(os.environ.get("DOWN_PRE", 1.0))   # scale the down_proj input by 1/DOWN_PRE (fp16 headroom), undone by the scale


def layer_weights(i):
    """Dense fp16 weights (W[k]) and per-channel scales (W[k_s]) from QDIR (LUT) or the MLX weights (no QDIR)."""
    pre = f"{PFX}layers.{i}."
    W = {k: raw(pre + n + ".weight").astype(np.float32) for k, n in NORMS.items()}
    if QDIR is None and os.environ.get("FIT", "1") == "1":   # fit the 4-bit LUT on the fly (indices are 25 GB if stored)
        rep = []
        for k, n in MATS.items():
            w = dequant(pre + n); lut, idx, s = fit_lut(w)
            W[k], W[k + "_s"] = lut[idx], s
            rep.append(f"{k} {snr_db(w, s.astype(np.float32)[:, None] * lut.astype(np.float32)[idx]):.1f}")
        print(f"L{i}: weight SNR dB " + " ".join(rep), flush=True)
    elif QDIR is None:
        for k, n in MATS.items(): W[k] = dequant(pre + n).astype(f16)
    else:
        z = np.load(Path(QDIR) / f"L{i}.npz")
        for k in MATS:
            W[k], W[k + "_s"] = qmat(z, k)
    return W


class Layer(nn.Module):
    def __init__(self, W, i, T, ctx):
        super().__init__()
        self.sl = sliding(i); self.T = T; self.ctx = WIN if self.sl else ctx; self.grp = nh // nkv
        g = lambda n: SConv(W[n], W.get(n + "_s"))
        for n in MATS: setattr(self, "m_" + n, g(n))
        if DOWN_PRE != 1.0:
            s = self.m_down.s if self.m_down.has_s else torch.ones(1, hid, 1, 1, dtype=self.m_down.c.weight.dtype)
            self.m_down.has_s = True; self.m_down.register_buffer("s", (s.float() * DOWN_PRE).to(s.dtype))
        for n in NORMS:   # centered RMSNorm: effective scale 1 + w
            self.register_buffer(n, torch.as_tensor(1.0 + W[n]).reshape(1, -1, 1, 1))
        i_, j_ = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
        self.register_buffer("causal", torch.as_tensor(np.where(j_ <= i_, 0, NEG).astype(np.float32)), persistent=False)

    def forward(self, x, cos, sin, mask, k_st, v_st, mb=None):
        T, grp, ctx = self.T, self.grp, self.ctx
        h = rms_hidden(x, self.ln_in, EPS)
        tm = lambda t, c: t.reshape(c, T).transpose(0, 1)
        qh = rms_last(tm(self.m_q(h), nh * hd).reshape(T, nh, hd)) * (QK / hd ** 0.5)
        kh = rms_last(tm(self.m_k(h), nkv * hd).reshape(T, nkv, hd))
        vh = tm(self.m_v(h), nkv * hd).reshape(T, nkv, hd)
        if self.sl:
            c3, s3 = cos.reshape(T, 1, hd), sin.reshape(T, 1, hd)
            rope = lambda t: t * c3 + torch.cat([-t[..., hd // 2:], t[..., :hd // 2]], -1) * s3
            qh, kh = rope(qh), rope(kh)
        kt, vt = kh.permute(1, 0, 2), vh.permute(1, 0, 2)   # (nkv, T, hd)
        q4 = qh.reshape(T, nkv, grp, hd).permute(1, 2, 0, 3).reshape(nkv, grp * T, hd)
        sc_b = (q4 @ kt.transpose(1, 2)).reshape(nkv, grp, T, T) + (self.causal if mb is None else mb.reshape(1, 1, T, T))
        if KT_ATTN and not self.sl:   # softmax over history blocks + the new block, sharing one max
            n = min(ctx, KT_BLOCK); m1 = mask[:1].reshape(1, 1, ctx); sc_b = sc_b.reshape(nkv, grp * T, T)
            if KT_STREAM:   # one block alive at a time: running max, earlier sums rescaled when it grows (working memory independent of ctx)
                mx = sc_b.amax(-1, keepdim=True); e = torch.exp(sc_b - mx); den = e.sum(-1, keepdim=True); o = e @ vt
                for j in range(0, ctx, n):
                    sc = q4 @ k_st[..., j:j + n] + m1[..., j:j + n]; m2 = torch.maximum(mx, sc.amax(-1, keepdim=True)); r = torch.exp(mx - m2); e = torch.exp(sc - m2)
                    den = den * r + e.sum(-1, keepdim=True); o = o * r + e @ v_st[:, j:j + n]; mx = m2
            else:
                scs = [q4 @ k_st[..., j:j + n] + m1[..., j:j + n] for j in range(0, ctx, n)]
                mx = sc_b.amax(-1, keepdim=True)
                for sc in scs: mx = torch.maximum(mx, sc.amax(-1, keepdim=True))
                eb = torch.exp(sc_b - mx); den = eb.sum(-1, keepdim=True); o = eb @ vt
                for b, sc in enumerate(scs):
                    e = torch.exp(sc - mx); den = den + e.sum(-1, keepdim=True); o = o + e @ v_st[:, b * n:(b + 1) * n]
            o = o / den
        else:
            sc_h = (q4 @ k_st.transpose(1, 2)).reshape(nkv, grp, T, ctx) + mask.reshape(1, 1, T, ctx)
            pr = torch.softmax(torch.cat([sc_h, sc_b], -1), -1).reshape(nkv, grp * T, ctx + T)
            o = pr[:, :, :ctx] @ v_st + pr[:, :, ctx:] @ vt
        o = o.reshape(nkv, grp, T, hd).permute(2, 0, 1, 3).reshape(T, nh * hd).transpose(0, 1).reshape(1, nh * hd, 1, T)
        o = o * torch.sigmoid(self.m_ag(h))   # gated attention
        x = x + rms_hidden(self.m_o(o), self.ln_post_attn, PEPS)
        h = rms_hidden(x, self.ln_pre_ff, EPS)
        a = F.silu(self.m_gate(h)) * self.m_up(h)
        if DOWN_PRE != 1.0: a = a * (1.0 / DOWN_PRE)
        x = x + rms_hidden(self.m_down(a), self.ln_post_ff, PEPS)
        return x, kt, vt


class Chunk(nn.Module):
    def __init__(self, Ws, layers, T, ctx):
        super().__init__()
        self.ids, self.T, self.ctx = list(layers), T, ctx
        self.layers = nn.ModuleList(Layer(W, i, T, ctx) for W, i in zip(Ws, layers))
        self.has_s = any(sliding(i) for i in self.ids); self.has_g = any(not sliding(i) for i in self.ids)
        self.taps = [i for i in self.ids if i in TAPS and i != self.ids[-1]]   # last layer's output is y anyway

    def input_names(self):
        n = ["x"] + (["cos_s", "sin_s", "mask_s"] if self.has_s else []) + (["mask_g"] if self.has_g else []) + (["mask_b"] if self.T in TREE_T else [])
        return n + [f"{s}{i}" for i in self.ids for s in ("k", "v")]

    def output_names(self):
        return ["y"] + [f"h{i}" for i in self.taps] + [f"{s}{i}" for i in self.ids for s in ("kn", "vn")]

    def forward(self, x, *a):
        it = iter(a)
        rs = (next(it), next(it), next(it)) if self.has_s else None
        mg = next(it) if self.has_g else None
        mb = next(it) if self.T in TREE_T else None
        outs, hs = [], []
        for i, l in zip(self.ids, self.layers):
            c, s, m = rs if l.sl else (None, None, mg)
            x, kt, vt = l(x, c, s, m, next(it), next(it), mb)
            outs += [kt, vt]
            if i in self.taps: hs.append(x)
        return (x, *hs, *outs)

    def example(self):
        T = self.T; ex = [torch.zeros(1, hid, 1, T)]
        if self.has_s: ex += [torch.ones(T, hd), torch.zeros(T, hd), torch.zeros(T, WIN)]
        if self.has_g: ex += [torch.zeros(T, self.ctx)]
        if T in TREE_T: ex += [torch.zeros(T, T)]
        for l in self.layers: ex += [torch.zeros(nkv, hd, l.ctx) if KT_ATTN and not l.sl else torch.zeros(nkv, l.ctx, hd), torch.zeros(nkv, l.ctx, hd)]
        return tuple(e.to(torch.float16) for e in ex)


class Head(nn.Module):
    """final RMSNorm (plain scale) + lm_head in slabs; logits before output_multiplier / softcap (host applies them)."""
    SLAB = 32768

    def __init__(self, E, S, nw, T):
        super().__init__()
        self.T = T
        self.register_buffer("nw", torch.as_tensor(nw).reshape(1, -1, 1, 1))
        self.convs = nn.ModuleList(SConv(E[a:a + self.SLAB], None if S is None else S[a:a + self.SLAB]) for a in range(0, VOCAB, self.SLAB))

    def input_names(self): return ["x"]
    def output_names(self): return ["logits"]
    def example(self): return (torch.zeros(1, hid, 1, self.T, dtype=torch.float16),)

    def forward(self, x):
        h = rms_hidden(x, self.nw, EPS)
        return torch.cat([c(h) for c in self.convs], 1).reshape(VOCAB, self.T)


# ---------------------------------------------------------------- export
def export(module_for_T, Ts, out, quant):
    import coreai_torch, glimq
    from coreai_opt.casting import cast_to_16_bit_precision
    cv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    base = None
    for T in Ts:
        m = module_for_T(T, base); base = base or m
        ep = torch.export.export(m, m.example(), strict=False).run_decompositions(coreai_torch.get_decomp_table())
        cast_to_16_bit_precision(ep)
        cv.add_exported_program(ep, input_names=m.input_names(), output_names=m.output_names(), entrypoint_name=f"v{T}")
    prog = cv.to_coreai()
    if quant != "none": prog = glimq.quantize(prog, quant)
    prog.optimize()
    shutil.rmtree(out, ignore_errors=True); prog.save_asset(out)
    return sum(f.stat().st_size for f in Path(out).rglob("*") if f.is_file()) / 1e6


def Ts_env():
    return tuple(x if "c" in x else int(x) for x in os.environ.get("TS", "1,8,64").split(","))


def build_chunk(out_dir, layers, ctx, quant):
    t0 = time.time(); Ws = [layer_weights(i) for i in layers]

    def mk(T, base):
        t, c = (int(a) for a in T.split("c")) if isinstance(T, str) else (T, ctx)
        m = Chunk(Ws, layers, t, c).eval().to(torch.float16)
        if base is not None: m.load_state_dict(base.state_dict(), assign=True)
        return m
    name = f"chunk_L{layers[0]:02d}-{layers[-1]:02d}.aimodel"
    mb = export(mk, Ts_env(), Path(out_dir) / name, quant)
    print(f"{name}: {mb:.0f} MB ({time.time() - t0:.0f}s)", flush=True)
    return name


def build_head(out_dir, quant):
    t0 = time.time()
    nw = raw(PFX + "norm.weight").astype(np.float32)
    np.save(Path(out_dir) / "final_norm.npy", nw)
    if QDIR is not None:
        z = np.load(Path(QDIR) / "head.npz"); E, S = qmat(z, "lm")
    elif os.environ.get("FIT", "1") == "1":
        # memory-frugal: fit the codebook on 16K sampled rows, then quantize the vocab slab by slab (full fp32 head is 5.4 GB)
        rows = np.sort(np.random.default_rng(0).choice(VOCAB, 16384, replace=False))
        lut16, _, _ = fit_lut(dequant("language_model.lm_head", rows=rows)); lut = lut16.astype(np.float32); edges = (lut[1:] + lut[:-1]) / 2
        E = np.empty((VOCAB, hid), f16); S = np.empty(VOCAB, f16); num = den = 0.0
        for a in range(0, VOCAB, 16384):
            w = dequant("language_model.lm_head", rows=np.arange(a, min(a + 16384, VOCAB)))
            s0 = np.abs(w).max(1) / np.abs(lut).max() + 1e-12
            for _ in range(3):
                v = lut[np.searchsorted(edges, w / s0[:, None])]; s0 = (w * v).sum(1) / np.maximum((v * v).sum(1), 1e-20)
            s16 = s0.astype(f16); v = lut[np.searchsorted(edges, w / s16.astype(np.float32)[:, None])]
            E[a:a + len(w)] = v.astype(f16); S[a:a + len(w)] = s16
            num += (w * w).sum(); den += ((w - s16.astype(np.float32)[:, None] * v) ** 2).sum()
        print(f"head: weight SNR {10 * np.log10(num / den):.1f} dB", flush=True); del w, v
    else:
        E, S = dequant("language_model.lm_head").astype(f16), None

    def mk(T, base):
        m = Head(E, S, nw, T).eval().to(torch.float16)
        if base is not None: m.load_state_dict(base.state_dict(), assign=True)
        return m
    Ts = tuple(int(t) for t in os.environ.get("HEAD_TS", os.environ.get("TS", "1,8,64")).split(",") if "c" not in t)
    mb = export(mk, Ts, Path(out_dir) / "head.aimodel", quant)
    print(f"head.aimodel: {mb:.0f} MB ({time.time() - t0:.0f}s)", flush=True)


def inv_freq():
    return 1.0 / (THETA ** (np.arange(0, hd, 2, dtype=np.float64) / hd))


def embed_rows(ids):
    """token embeddings after embed_norm (RMSNorm without scale), float32 (n, hid); dequantized from the MLX weights."""
    ids = np.asarray(ids)
    e = dequant(PFX + "embed_tokens", rows=ids)
    return e / np.sqrt((e * e).mean(-1, keepdims=True) + EPS)


def parse_layers(s):
    a, b = s.split("-"); return list(range(int(a), int(b) + 1))


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = {args[j][2:]: (args[j + 1] if j + 1 < len(args) and not args[j + 1].startswith("--") else "1") for j in range(len(args)) if args[j].startswith("--")}
    out = Path(os.path.expanduser(args[1])); out.mkdir(parents=True, exist_ok=True)
    if "qdir" in opt: QDIR = os.path.expanduser(opt["qdir"])
    layers = parse_layers(opt.get("layers", f"0-{NL - 1}"))
    if args[0] == "quant":
        for i in layers: quant_layer(i, out); gc.collect()
        if "head" in opt: quant_head(out)
    elif args[0] == "build":
        quant = opt.get("quant", "lut" if (QDIR or os.environ.get("FIT", "1") == "1") else "none"); ctx = int(opt.get("ctx", 4096)); cs = int(opt.get("chunk", 4))
        mp = out / "manifest.json"
        man = json.loads(mp.read_text()) if mp.exists() else {"ctx": ctx, "Ts": sorted({t if isinstance(t, int) else int(t.split("c")[0]) for t in Ts_env()}), "quant": quant, "chunks": [],
                                                             "inv_freq": inv_freq().tolist(), "taps": sorted(TAPS), "tiers": sorted({int(t.split("c")[1]) for t in Ts_env() if isinstance(t, str)}), "kT": KT_ATTN}
        for a in range(0, len(layers), cs):
            ls = layers[a:a + cs]
            if any(c["layers"] == ls for c in man["chunks"]): continue
            name = build_chunk(out, ls, ctx, quant)
            man["chunks"].append({"path": name, "layers": ls, "taps": [i for i in ls if i in TAPS and i != ls[-1]]}); man["chunks"].sort(key=lambda c: c["layers"][0])
            mp.write_text(json.dumps(man)); gc.collect()
    elif args[0] == "head":
        build_head(out, opt.get("quant", "lut" if (QDIR or os.environ.get("FIT", "1") == "1") else "none"))
