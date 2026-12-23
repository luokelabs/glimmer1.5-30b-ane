"""Numerical check of the ANE rewrite on real weights, first T tokens of a prompt.
  .venv:  chunk_check.py mlx  <out.npz> <a> <b>        hidden after each MLX layer a..b (and the input of layer a)
  .venv-export: chunk_check.py torch <ref.npz> <a> <b>       torch fp32 Chunk (same module as exported) vs MLX
  .venv-export: chunk_check.py ane <ref.npz> <aimodel> <a> <b>   ANE chunk vs MLX
T = 8 tokens at positions 0..7, empty KV history."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T = int(os.environ.get("T", 8))
PROMPT = "用三句话解释为什么天空是蓝色的。Explain hash tables briefly."


def cos(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)


def mode_mlx(out, a, b):
    import mlx.core as mx
    from mlx_vlm import load
    model, proc = load(str(__import__("paths").GLIM_MLX))
    tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
    ids = tok.encode(PROMPT, add_special_tokens=False)[:T]
    m = model.language_model.model
    x = m.embed_norm(m.embed_tokens(mx.array(ids)[None]))
    hs = {}
    for i, layer in enumerate(m.layers[:b + 1]):
        if i == a: hs["x_in"] = np.array(x[0].astype(mx.float32))
        x = layer(x, mask="causal", cache=None)
        if i >= a: hs[f"h{i}"] = np.array(x[0].astype(mx.float32))
    np.savez(out, ids=np.array(ids), **hs)
    print("saved", out, {k: float(np.abs(v).max()) for k, v in hs.items()})


def inputs(ids_n, ctx):
    import glimmer_ane as G
    p = np.arange(T); fr = np.outer(p, G.inv_freq()); emb = np.concatenate([fr, fr], -1)
    return dict(cos_s=np.cos(emb), sin_s=np.sin(emb), mask_s=np.full((T, G.WIN), G.NEG), mask_g=np.full((T, ctx), G.NEG))


def mode_torch(ref, a, b):
    import torch, glimmer_ane as G
    R = np.load(ref); ctx = int(os.environ.get("CTX", 4096))
    Ws = [G.layer_weights(i) for i in range(a, b + 1)]
    ch = G.Chunk(Ws, list(range(a, b + 1)), T, ctx).eval().float()
    I = inputs(T, ctx); x = torch.tensor(R["x_in"].T.reshape(1, G.hid, 1, T), dtype=torch.float32)
    args = [x]
    if ch.has_s: args += [torch.tensor(I[k], dtype=torch.float32) for k in ("cos_s", "sin_s", "mask_s")]
    if ch.has_g: args += [torch.tensor(I["mask_g"], dtype=torch.float32)]
    for l in ch.layers: args += [torch.zeros(G.nkv, l.ctx, G.hd), torch.zeros(G.nkv, l.ctx, G.hd)]
    hs = []
    xx = x
    with torch.no_grad():
        it = iter(args[1:])
        rs = (next(it), next(it), next(it)) if ch.has_s else None
        mg = next(it) if ch.has_g else None
        for i, l in zip(ch.ids, ch.layers):
            c, s, m = rs if l.sl else (None, None, mg)
            xx, _, _ = l(xx, c, s, m, next(it), next(it))
            y = xx.numpy().reshape(G.hid, T).T
            print(f"torch L{i}: cos vs MLX {cos(y, R[f'h{i}']):.6f}  max|x| {np.abs(y).max():.1f}", flush=True)


def mode_ane(ref, path, a, b):
    import glimmer_ane as G
    from paths import BRIDGE; sys.path.insert(0, str(BRIDGE))
    import coreai_bridge as B
    R = np.load(ref); m = B.Model(path, compute="ane"); f = m.function(f"v{T}")
    ins = {n: f.buffer("input", n) for n in f.input_names}
    ctx = ins["mask_g"].np.shape[1] if "mask_g" in ins else 4096
    I = inputs(T, ctx)
    ins["x"].np[...] = R["x_in"].T.reshape(1, G.hid, 1, T)
    for k, v in I.items():
        if k in ins: ins[k].np[...] = v
    for n, buf in ins.items():
        if n[0] in "kv" and n[1:].isdigit(): buf.np[...] = 0
    outs = {n: f.buffer("output", n) for n in f.output_names}
    B.Plan([f.bind(ins, outs)]).run()
    y = outs["y"].np.reshape(G.hid, T).T.astype(np.float32)
    print(f"ANE L{a}-{b}: cos vs MLX {cos(y, R[f'h{b}']):.6f}  max|y| {np.abs(y).max():.1f} (MLX {np.abs(R[f'h{b}']).max():.1f})", flush=True)


if __name__ == "__main__":
    md = sys.argv[1]
    if md == "mlx": mode_mlx(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif md == "torch": mode_torch(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else: mode_ane(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
