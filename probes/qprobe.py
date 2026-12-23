"""Weight-format probe for Muse Glimmer 1.5 sizes on the ANE (random weights).
qprobe.py export|run <FMT> [T list]   FMT: lut | lutg128 | b64 | b256 | b64s | c4 | f16
Module = one Glimmer MLP (6656->19968 x2, swiglu, ->6656) + attention projections q,gate(6656->4096), o(4096->6656), k,v(6656->256)."""
import asyncio, gc, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK
H, I, QD, KD = 6656, 19968, 4096, 256
ROOT = WORK / "artifacts"; CACHE = Path.home() / "Library/Caches/coreai-cache"
f16 = np.float16
FMT = sys.argv[2]; Ts = [int(t) for t in (sys.argv[3] if len(sys.argv) > 3 else "1,8,32,64").split(",")]
PART = os.environ.get("PART", "mlp")   # mlp | attn | layer

def wired_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    return next(int(l.split()[-1].rstrip(".")) for l in out.splitlines() if "wired down" in l) * page / 2**30

g = np.random.default_rng(0)
LUT16 = np.sort(g.standard_normal(16)).astype(f16) * f16(0.02)
def W(o, i):
    if FMT == "gq": return np.zeros((1, 1), f16)
    if FMT.startswith("lut"):
        return LUT16[g.integers(0, 16, (o, i))]
    return (g.standard_normal((o, i)) * 0.02).astype(f16)

class C(nn.Module):
    def __init__(s, w):
        super().__init__(); s.c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
        s.c.weight = nn.Parameter(torch.as_tensor(w).reshape(*w.shape, 1, 1), requires_grad=False)
    def forward(s, x): return s.c(x)

WS = {}
def weights():
    if not WS:
        if PART in ("mlp", "layer"): WS.update(gate=W(I, H), up=W(I, H), down=W(H, I))
        if PART in ("attn", "layer"): WS.update(q=W(QD, H), ag=W(QD, H), o=W(H, QD), k=W(KD, H), v=W(KD, H))
    return WS

BS = int(os.environ.get("BS", 256)); GQS = {}
class GQ(nn.Module):
    """exact blockwise affine int4: W[o, i] = s[o, b] * (q[o, i] - z[o, b]), b = i // BS.
    y = sum_b s[:, b] * (Q_b x_b) - (s*z) @ blocksum(x); Q as a grouped 1x1 conv with integer weights 0..15 (exact 16-entry LUT)."""
    def __init__(s, o, i):
        super().__init__(); nb = i // BS; s.nb, s.o = nb, o
        q = g.integers(0, 16, (o, i)).astype(f16)
        qg = q.reshape(o, nb, BS).transpose(1, 0, 2).reshape(nb * o, BS, 1, 1)
        s.c = nn.Conv2d(i, nb * o, 1, groups=nb, bias=False); s.c.weight = nn.Parameter(torch.as_tensor(np.ascontiguousarray(qg)), requires_grad=False)
        sc = (g.random((o, nb)) * 0.004 + 0.001).astype(f16); zp = g.integers(0, 16, (o, nb)).astype(f16)
        s.register_buffer("s", torch.as_tensor(np.ascontiguousarray(sc.T.reshape(1, nb, o, 1))))
        s.sg = nn.Conv2d(nb * o, o, 1, groups=o, bias=False)
        s.sg.weight = nn.Parameter(torch.as_tensor(np.ascontiguousarray(sc.reshape(o, nb, 1, 1))), requires_grad=False)
        s.z = nn.Conv2d(nb, o, 1, bias=False); s.z.weight = nn.Parameter(torch.as_tensor((sc * zp).reshape(o, nb, 1, 1)), requires_grad=False)
    def forward(s, x):
        T = x.shape[-1]; V = os.environ.get("GQV", "sum")
        if V == "conv":   # lower bound: grouped conv only
            return s.c(x)[:, :s.o]
        if V == "gsum":   # (b,o) -> (o,b) transpose, then groups=O conv with weights s[o,:]
            z = s.c(x).reshape(1, s.nb, s.o, T).permute(0, 2, 1, 3).reshape(1, s.o * s.nb, 1, T)
            y = s.sg(z)
        elif V == "psum":   # sum only (scale assumed folded into the conv's per-channel scale)
            y = s.c(x).reshape(1, s.nb, s.o, T).sum(1).reshape(1, s.o, 1, T)
        else:
            y = (s.c(x).reshape(1, s.nb, s.o, T) * s.s).sum(1).reshape(1, s.o, 1, T)
        return y - s.z(x.reshape(1, s.nb, BS, T).sum(2).reshape(1, s.nb, 1, T))

class M(nn.Module):
    def __init__(s, T):
        super().__init__(); s.T = T; w = weights()
        if FMT == "gq":
            dims = dict(gate=(I, H), up=(I, H), down=(H, I), q=(QD, H), ag=(QD, H), o=(H, QD), k=(KD, H), v=(KD, H))
            if not GQS: GQS.update({k: GQ(*dims[k]) for k in w})
            s.m = nn.ModuleDict(GQS)
        else:
            s.m = nn.ModuleDict({k: C(v) for k, v in w.items()})
    def forward(s, x):
        y = x
        if "q" in s.m:
            q, k, v = s.m["q"](x), s.m["k"](x), s.m["v"](x)
            a = q * torch.sigmoid(s.m["ag"](x))
            y = y + s.m["o"](a) + (k.sum(1, keepdim=True) + v.sum(1, keepdim=True)) * 0
        if "gate" in s.m:
            y = y + s.m["down"](F.silu(s.m["gate"](y)) * s.m["up"](y))
        return (y,)
    def example(s): return (torch.zeros(1, H, 1, s.T, dtype=torch.float16),)

def quantize(prog):
    from coreai_opt.coreai_utils.common import CompressionGranularity as CG, DType, QScheme
    if FMT == "f16": return prog
    if FMT == "gq":
        import glimq as G; os.environ["LUT_GROUP"] = os.environ.get("GQ_GROUP", "0")
        return G.quantize(prog, "lut")
    if FMT.startswith("lut"):
        import glimq as G
        if FMT == "lutg128": os.environ["LUT_GROUP"] = "128"
        return G.quantize(prog, "lut")
    from coreai_opt.coreai_utils.passes.weight_quantization import quantize_weights
    if FMT == "c4": return quantize_weights(prog, dtype=DType.INT4, granularity=CG.PER_CHANNEL, weight_num_threshold=100000)
    bs = int(FMT[1:].rstrip("s")); qs = QScheme.SYMMETRIC if FMT.endswith("s") else QScheme.ASYMMETRIC
    return quantize_weights(prog, dtype=DType.INT4, qscheme=qs, granularity=CG.PER_BLOCK, block_size=bs, weight_num_threshold=100000)

def out_path(): return ROOT / f"q_{PART}_{FMT}{os.environ.get('BS','') + os.environ.get('GQV','') if FMT=='gq' else ''}.aimodel"

def export():
    import coreai_torch
    from coreai_opt.casting import cast_to_16_bit_precision
    t0 = time.time(); cv = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE); base = None
    for T in Ts:
        m = M(T).eval().to(torch.float16)
        ep = torch.export.export(m, m.example(), strict=False).run_decompositions(coreai_torch.get_decomp_table())
        cast_to_16_bit_precision(ep)
        cv.add_exported_program(ep, input_names=["x"], output_names=["y"], entrypoint_name=f"v{T}")
    prog = quantize(cv.to_coreai()); prog.optimize()
    out = out_path(); ROOT.mkdir(parents=True, exist_ok=True); shutil.rmtree(out, ignore_errors=True); prog.save_asset(out)
    print(f"saved {out.name}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file())/1e6:.0f} MB ({time.time()-t0:.0f}s)", flush=True)

def placement(since):
    mans = [p for p in CACHE.glob("*/*/*/*/model.aimodelx/**/manifest.plist") if p.stat().st_mtime >= since]
    if not mans: return "cached"
    t = max(mans, key=lambda p: p.stat().st_mtime).read_bytes()
    return ("fullyANE" if b"mps.fullyPlacedOnANE" in t else "NOT-fullyANE") + f" regions={t.count(b'_ANE_region_')}"

async def run():
    from coreai.runtime import AIModel, NDArray, ComputeUnitKind, SpecializationOptions
    gc.collect(); w0, t0 = wired_gb(), time.time()
    model = await AIModel.load(out_path(), specialization_options=SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))
    print(f"[{PART} {FMT}] load {time.time()-t0:.0f}s {placement(t0)}", flush=True)
    for T in Ts:
        fn = model.load_function(f"v{T}")
        x = np.ascontiguousarray((np.random.default_rng(1).standard_normal((1, H, 1, T)) * 0.5).astype(f16))
        feed = {"x": NDArray(x)}
        for _ in range(5): await fn(inputs=feed)
        ts = []
        for _ in range(30):
            t1 = time.perf_counter(); await fn(inputs=feed); ts.append(1e3 * (time.perf_counter() - t1))
        print(f"  T={T}: median {np.median(ts):.2f} ms p10 {np.percentile(ts,10):.2f}  wired +{wired_gb()-w0:.2f} GB", flush=True)

if __name__ == "__main__":
    export() if sys.argv[1] == "export" else asyncio.run(run())
