"""Answer the accuracy items, greedy, with the DFlash-2 drafter: acc_gen.py gpu|ane|best <items.json> <out.jsonl> [limit]
gpu = mlx-vlm default drafting; ane = GPU draft + ANE verify (env MD); best = tree drafts + first GPU_LAYERS (12) layers of the prefill on the GPU. Same prompts, reasoning effort and token cap. Resumable."""
import json, os, sys, time
import numpy as np, mlx.core as mx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
mode, items, outp = sys.argv[1:4]; its = json.load(open(items))[:int(sys.argv[4]) if len(sys.argv) > 4 else None]
from ane_spec import load_drafter, MLX, DRAFT
from paths import ANE_MODEL
CAP, CTX, B = int(os.environ.get("CAP", 3072)), 4096, 16
eos = set(json.load(open(f"{MLX}/generation_config.json"))["eos_token_id"])
if mode == "gpu":
    from mlx_vlm import load
    from mlx_vlm.generate.ar import generate_step
    from mlx_vlm.speculative.drafters import load_drafter as ld
    model, proc = load(MLX); tok = getattr(proc, "tokenizer", proc); dr, kind = ld(DRAFT)

    def gen(ids, cap):
        out = []
        for t, _ in generate_step(mx.array(ids)[None], model, None, None, max_tokens=cap, temperature=0.0, draft_model=dr, draft_kind=kind):
            out.append(int(t.item() if hasattr(t, "item") else t))
            if out[-1] in eos: break
        return out
elif mode == "best":
    from glimmer_rt import GlimmerANE
    from ane_spec import make_tree_drafter
    from hybrid_prefill import Hybrid
    target, dr, tok = load_drafter(); m = GlimmerANE(ANE_MODEL); m.load(verbose=False)
    hy = Hybrid(target, m, int(os.environ.get("GPU_LAYERS", 12)) // 4); tree = make_tree_drafter(dr, target, B); st = [0, 0]

    def gen(ids, cap):   # same loop as ane_spec.py gen() with TREE=1
        lg, f = hy.prefill(ids); out = [int(lg[-1].argmax())]; cache = dr.reset(target)
        while len(out) < cap and out[-1] not in eos:
            toks, par, dep, see = tree(out[-1], mx.array(f[None], dtype=mx.bfloat16), cache); tgt = m.step(toks, commit=False, argmax=True, tree=(dep, see))
            kids = {(p, t): r for r, (p, t) in enumerate(zip(par, toks)) if r}; path = [0]
            while (path[-1], int(tgt[path[-1]])) in kids: path.append(kids[path[-1], int(tgt[path[-1]])])
            path = path[:cap - len(out)]; m.commit_path(path); f = m.features(path); st[0] += 1; st[1] += len(path) - 1
            for r in path:
                out.append(int(tgt[r]))
                if out[-1] in eos or len(out) >= cap: break
        return out
else:
    from glimmer_rt import GlimmerANE
    target, dr, tok = load_drafter(); m = GlimmerANE(ANE_MODEL); m.load(verbose=False)
    greedy = lambda l: mx.argmax(l, axis=-1)

    def gen(ids, cap):
        m.reset(); feats = []; Tm = max(m.Ts)
        for a in range(0, len(ids), Tm):
            c = ids[a:a + Tm]; lg = m.step(c, want_logits=a + Tm >= len(ids)); feats.append(m.features(len(c)))
        out = [int(lg[-1].argmax())]; f = np.concatenate(feats); cache = dr.reset(target)
        while len(out) < cap and out[-1] not in eos:
            d = dr.draft_block(out[-1], mx.array(f[None], dtype=mx.bfloat16), cache, min(B, cap - len(out) + 1), greedy, mx.int32); mx.eval(d)
            d = [int(x) for x in np.array(d[0])]; tgt = m.step([out[-1]] + d, commit=False, argmax=True); k = 0
            while k < len(d) and d[k] == int(tgt[k]): k += 1
            m.commit_rows(k + 1); f = m.features(k + 1)
            for t in d[:k] + [int(tgt[k])]:
                out.append(t)
                if t in eos or len(out) >= cap: break
        return out
done = {json.loads(l)["id"] for l in open(outp)} if os.path.exists(outp) else set()
fo = open(outp, "a"); T0 = time.time(); N = 0
for j, it in enumerate(its):
    if it["id"] in done: continue
    s = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], add_generation_prompt=True, tokenize=False, reasoning_effort="low")
    ids = tok.encode(s, add_special_tokens=False); t0 = time.time(); out = gen(ids, min(CAP, CTX - len(ids) - B)); dt = time.time() - t0
    raw = tok.decode(out[:-1] if out[-1] in eos else out); fin = out[-1] in eos; key = "to=user<|message|>"
    fo.write(json.dumps({**it, "raw": raw, "text": raw.rsplit(key, 1)[1] if key in raw else "", "has_final": key in raw, "out": out,
                         "prompt_tokens": len(ids), "finish_reason": "stop" if fin else "length", "seconds": dt}, ensure_ascii=False) + "\n"); fo.flush()
    N += len(out); print(f"{j + 1}/{len(its)} {it['id'][:40]} {len(ids)}+{len(out)} {'' if fin else 'TRUNC'} {N / (time.time() - T0):.1f} tok/s avg", flush=True)
if mode == "best" and st[0]: print(f"accepted {st[1] / st[0]:.2f}/round over {st[0]} rounds")
print("GENDONE", flush=True)
