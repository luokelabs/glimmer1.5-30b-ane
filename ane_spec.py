"""Speculative decoding: DFlash-2 drafter on the GPU (mlx-vlm), Muse Glimmer 1.5 target on the ANE; greedy, exact.
  ane_spec.py <model_dir> <prompts.json> [--max 128] [--block 16] [--out x.json]
Round: drafter proposes block-1 tokens from the target's tap-layer features; the ANE verifies [bonus] + drafts in one
call (entry T >= block); the longest matching prefix plus the target's next token is committed (rejected KV rows are
simply overwritten later). Runs in .venv (Forge bridge + mlx-vlm; no coreai-torch).
Best setup: GPU_LAYERS=12 TREE=1."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
from glimmer_rt import GlimmerANE, wired_gb

import paths
MLX, DRAFT = str(paths.GLIM_MLX), str(paths.DRAFT)
ADAPT = float(os.environ.get("ADAPT", 0)); SMALL = int(os.environ.get("SMALL", 8))   # ADAPT=t: block SMALL while the EMA of accepted drafts < t
TREE = os.environ.get("TREE", "0") == "1"   # verify a best-first candidate tree instead of a chain (needs a build with TREE_T=<block>)
GPU_LAYERS = int(os.environ.get("GPU_LAYERS", 0))   # >0 (multiple of 4): prefill runs these first layers on the GPU, pipelined with the ANE (hybrid_prefill.py)
DWIN = 2047   # the drafter only attends to this many past positions (sliding_window - 1): older prompt features are dropped


mx.set_cache_limit(int(os.environ.get("MLX_CACHE_MB", 256)) << 20)   # default limit let freed buffers pile up to 4+ GB on long prompts


def load_drafter():
    from mlx_vlm import load
    from mlx_vlm.speculative.drafters import load_drafter as ld
    target, proc = load(MLX, lazy=True)        # lazy: only embed_tokens / lm_head get materialized (shared with the drafter)
    d, kind = ld(DRAFT)
    tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
    return target, d, tok


def make_sub_drafter(dr, target, ids_path):
    """Draft over a token subset: the drafter's output layer keeps only those rows of the (shared) target lm_head; the
    candidate selector still works on real token ids. Proposals only, so the result stays exact; acceptance may drop."""
    import mlx.nn as nn
    ids = np.sort(np.load(ids_path)).astype(np.int32); I = mx.array(ids)
    dr.reset(target); lm = dr.lm_head   # bind first: lm_head is the target's
    sub = nn.QuantizedLinear(lm.weight.shape[1] * 32 // lm.bits, len(ids), bias=False, group_size=lm.group_size, bits=lm.bits)
    sub.weight, sub.scales = lm.weight[I], lm.scales[I]
    if getattr(lm, "biases", None) is not None: sub.biases = lm.biases[I]
    mx.eval(sub.parameters())
    cfg, sel = dr.config, dr.candidate_selector

    def draft(last, hidden, cache, bs):
        inp = mx.array([[last] + [int(cfg.mask_token_id)] * (bs - 1)], dtype=mx.int32)
        h = dr._hidden(inp, hidden, cache)[:, 1:]
        lg = sub(h) * cfg.output_multiplier
        if cfg.final_logit_softcapping is not None: lg = mx.tanh(lg / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
        cand = I[mx.argpartition(lg, -sel.top_k, axis=-1)[..., -sel.top_k:]]          # real token ids
        unary = mx.take_along_axis(lg, mx.argpartition(lg, -sel.top_k, axis=-1)[..., -sel.top_k:], axis=-1)
        hp = sel.hidden_projection(h); pred = inp[:, 0]; path = []
        for k in range(hp.shape[1]):
            e = mx.sum(sel.predecessor_codebook(pred)[:, None] * hp[:, k, None] * sel.successor_codebook(cand[:, k]), axis=-1)
            j = mx.argmax(unary[:, k] + e, axis=-1).reshape(-1)
            pred = mx.take_along_axis(cand[:, k], j[:, None], axis=-1)[:, 0]; path.append(pred)
        return mx.stack(path, axis=1)
    print(f"sub-vocab drafter: {len(ids)} tokens", flush=True)
    return draft


def make_tree_drafter(dr, target, B=16):
    """DFlash-2 candidates as a tree: draft(last, hidden, cache) -> tokens, parent, depth, mask of up to B rows (row 0 = last).
    Best-first by path probability: unary logits + selector pair scores, normalized over the 16 candidates of each depth and
    scaled by the share of the full softmax those candidates hold."""
    import heapq
    dr.reset(target); cfg, sel = dr.config, dr.candidate_selector; K = sel.top_k
    lsm = lambda s: s - np.logaddexp.reduce(s, -1, keepdims=True)

    def draft(last, hidden, cache):
        h = dr._hidden(mx.array([[last] + [int(cfg.mask_token_id)] * (B - 1)], dtype=mx.int32), hidden, cache)[:, 1:]
        lg = dr._logits(h)[0].astype(mx.float32); c = mx.argpartition(lg, -K, axis=-1)[:, -K:]; u = mx.take_along_axis(lg, c, axis=-1)
        hp = sel.hidden_projection(h)[0].astype(mx.float32); su = sel.successor_codebook(c).astype(mx.float32) * hp[:, None]
        e0 = su[0] @ sel.predecessor_codebook(mx.array([last])).astype(mx.float32)[0]
        e = sel.predecessor_codebook(c[:-1]).astype(mx.float32) @ su[1:].transpose(0, 2, 1)
        z = mx.logsumexp(lg, axis=-1); mx.eval(c, u, z, e0, e); c, u, z, e0, e = (np.array(x) for x in (c, u, z, e0, e))
        mass = np.logaddexp.reduce(u, -1) - z; q = lsm(u[0] + e0) + mass[0]; memo = {}
        heap = [(-q[j], 0, 1, j) for j in range(K)]; heapq.heapify(heap); toks, par, dep = [last], [-1], [0]; see = np.zeros((B, B), bool); see[0, 0] = True
        while heap and len(toks) < B:
            p, pa, d, j = heapq.heappop(heap); r = len(toks); toks.append(int(c[d - 1, j])); par.append(pa); dep.append(d); see[r] = see[pa]; see[r, r] = True
            if d < B - 1:
                if (d, j) not in memo: memo[d, j] = lsm(u[d] + e[d - 1, j]) + mass[d]
                for k, v in enumerate(memo[d, j]): heapq.heappush(heap, (p - v, r, d + 1, k))
        return toks, par, np.array(dep), see
    return draft


def main(md, prompts, maxtok, block, outp):
    target, dr, tok = load_drafter()
    eos = set(json.load(open(f"{MLX}/generation_config.json"))["eos_token_id"])
    effort = os.environ.get("EFFORT", "low")
    enc = lambda p: tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False,
                                                        reasoning_effort=effort), add_special_tokens=False)
    P = json.load(open(prompts)); encs = [enc(p[1]) for p in P]
    sub_draft = make_sub_drafter(dr, target, os.path.expanduser(os.environ["SUBVOCAB"])) if os.environ.get("SUBVOCAB") else None
    m = GlimmerANE(md); m.load()
    tree = make_tree_drafter(dr, target, block) if TREE else None
    if GPU_LAYERS:
        from hybrid_prefill import Hybrid
        assert GPU_LAYERS % 4 == 0; hy = Hybrid(target, m, GPU_LAYERS // 4)
    assert any(t >= block for t in m.Ts), f"need an entry with T >= {block}: {m.Ts}"
    greedy = lambda lg: mx.argmax(lg, axis=-1)
    stats = {"rounds": 0, "accepted": 0, "draft_s": 0.0, "verify_s": 0.0, "ane_s": 0.0, "post_s": 0.0, "hist": [0] * block}

    def prefill(ids):
        """run the prompt; returns logits of its last row and the tap features of the last DWIN prompt rows."""
        if GPU_LAYERS: return hy.prefill(ids)
        m.reset(); feats = []; lg = None
        for a, b in m.segments(len(ids)):
            lg = m.step(ids[a:b], want_logits=(b == len(ids))); feats += [m.features(b - a)] if b > len(ids) - DWIN else []
        return lg, np.concatenate(feats)[-DWIN:]

    def gen(ids, mxt):
        t0 = time.time()
        lg, feats = prefill(ids)
        out = [int(lg[-1].argmax())]; ts = [time.time()]
        prep = getattr(dr, "prepare_target_hidden", None); kw = {"target_hidden_prepared": True} if callable(prep) else {}
        P_ = (lambda h: prep(h)) if callable(prep) else (lambda h: h)
        hidden = P_(mx.array(feats[None], dtype=mx.bfloat16))
        cache = dr.reset(target)
        for c in cache: c.offset = len(ids) - len(feats)   # rotary positions of the kept rows
        ema = float(block)
        while len(out) < mxt and out[-1] not in eos:
            if tree:
                t1 = time.perf_counter(); toks, par, dep, see = tree(out[-1], hidden, cache); t2 = time.perf_counter()
                tgt = m.step(toks, commit=False, argmax=True, tree=(dep, see)); t3 = time.perf_counter(); stats["ane_s"] += m.t_run
                kids = {(p, t): r for r, (p, t) in enumerate(zip(par, toks)) if r}; path = [0]
                while (path[-1], int(tgt[path[-1]])) in kids: path.append(kids[path[-1], int(tgt[path[-1]])])
                path = path[:mxt - len(out)]; acc = len(path) - 1; new = [int(tgt[r]) for r in path]
                m.commit_path(path); hidden = P_(mx.array(m.features(path)[None], dtype=mx.bfloat16))
                stats["post_s"] += time.perf_counter() - t3; stats["hist"][acc] += 1
                stats["rounds"] += 1; stats["accepted"] += acc; stats["draft_s"] += t2 - t1; stats["verify_s"] += t3 - t2
                for t in new:
                    out.append(t); ts.append(time.time())
                    if t in eos or len(out) >= mxt: break
                continue
            bs = min(block if (not ADAPT or ema >= ADAPT) else SMALL, mxt - len(out) + 1)
            t1 = time.perf_counter()
            dt = sub_draft(out[-1], hidden, cache, bs) if sub_draft else dr.draft_block(out[-1], hidden, cache, bs, greedy, mx.int32, **kw)
            mx.eval(dt)
            drafts = [int(x) for x in np.array(dt[0])]
            t2 = time.perf_counter()
            tgt = m.step([out[-1]] + drafts, commit=False, argmax=True)
            t3 = time.perf_counter(); stats["ane_s"] += m.t_run
            acc = 0
            while acc < len(drafts) and drafts[acc] == int(tgt[acc]): acc += 1
            new = drafts[:acc] + [int(tgt[acc])]
            m.commit_rows(acc + 1); ema = 0.5 * ema + 0.5 * (acc if acc < bs - 1 else block)
            hidden = P_(mx.array(m.features(acc + 1)[None], dtype=mx.bfloat16))
            stats["post_s"] += time.perf_counter() - t3; stats["hist"][acc] += 1
            stats["rounds"] += 1; stats["accepted"] += acc; stats["draft_s"] += t2 - t1; stats["verify_s"] += t3 - t2
            for t in new:
                out.append(t); ts.append(time.time())
                if t in eos or len(out) >= mxt: break
        return t0, ts, out

    gen(encs[0], 16)   # warm-up (MLX shape compile)
    for k in stats: stats[k] = [0] * block if k == "hist" else 0
    res = []
    for (cat, prompt, *nn), ids in zip(P, encs):
        r0 = {k: v for k, v in stats.items() if k != "hist"}
        t0, ts, out = gen(ids, nn[0] if nn else maxtok)
        n = len(out); dt = ts[-1] - ts[0] if n > 1 else float("nan")
        rr = stats["rounds"] - r0["rounds"]; ac = stats["accepted"] - r0["accepted"]
        row = {"cat": cat, "prompt_tokens": len(ids), "tokens": n, "wall": [ts[0], ts[-1]], "pf_wall": [t0, ts[0]], "ttft": ts[0] - t0,
               "decode_s": dt, "tok_s": (n - 1) / dt if n > 1 else float("nan"), "rounds": rr, "acc_per_round": ac / max(rr, 1),
               "out": out, "text": tok.decode(out)}
        res.append(row)
        print(f"{cat:6s} pf {len(ids):5d} ttft {row['ttft']:.2f}s | gen {n:4d} {row['tok_s']:5.1f} tok/s, accepted {row['acc_per_round']:.2f}/round | {prompt[:30]!r}", flush=True)
    tot = sum(r["tokens"] - 1 for r in res) / sum(r["decode_s"] for r in res)
    cats = sorted({r["cat"] for r in res})
    summ = {c: sum(r["tokens"] - 1 for r in res if r["cat"] == c) / sum(r["decode_s"] for r in res if r["cat"] == c) for c in cats}
    R = max(stats["rounds"], 1)
    print("ALL %.2f tok/s; " % tot + " ".join(f"{c} {v:.1f}" for c, v in summ.items()) +
          f"; accepted {stats['accepted'] / R:.2f}/round, draft {1e3 * stats['draft_s'] / R:.1f} ms, verify {1e3 * stats['verify_s'] / R:.1f} ms "
          f"(ANE run {1e3 * stats['ane_s'] / R:.1f}), post {1e3 * stats['post_s'] / R:.1f} ms; wired {wired_gb():.1f} GB, MLX active {mx.get_active_memory() / 1e9:.1f} peak {mx.get_peak_memory() / 1e9:.1f} cache {mx.get_cache_memory() / 1e9:.1f} GB\nacc hist {stats['hist']}", flush=True)
    N, W = sum(r["prompt_tokens"] for r in res), sum(r["ttft"] for r in res)
    print(f"ALL prefill {N / W:.1f} tok/s, mean ttft {W / len(res):.2f} s, prefill + decode {sum(r['wall'][1] - r['pf_wall'][0] for r in res):.1f} s; GPU layers {GPU_LAYERS}", flush=True)
    json.dump({"res": res, "summary": summ, "all": tot, "stats": stats, "block": block, "model": md}, open(outp, "w"), ensure_ascii=False)


if __name__ == "__main__":
    a = sys.argv[1:]; opt = {a[j][2:]: a[j + 1] for j in range(len(a)) if a[j].startswith("--")}
    main(a[0], a[1], int(opt.get("max", 128)), int(opt.get("block", 16)), opt.get("out", "ane_spec.json"))
