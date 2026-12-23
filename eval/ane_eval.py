"""ANE checks and speed for a Glimmer ANE build.
  ane_eval.py val   <model_dir> <ref_dir>        KL / top-1 vs the GPU (MLX) reference logits from mlx_ref.py
  ane_eval.py bench <model_dir> <prompts.json> [--max 128] [--out x.json]   greedy decode (no drafter), prefill, TTFT
decode tok/s = (n-1)/(t_last - t_first) per prompt, ALL = total tokens / total decode time (same as gpu_bench.py)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glimmer_rt import GlimmerANE, wired_gb


def logsm(x):
    x = x.astype(np.float64); x = x - x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))


def val(md, ref):
    R = json.load(open(f"{ref}/ref.json")); m = GlimmerANE(md); m.load()
    kls, agree, n_all = [], 0, 0
    for k, s in enumerate(R["seqs"]):
        seq, P = s["seq"], s["prompt_len"]; ref_lg = np.load(f"{ref}/logits_{k}.npy"); N = ref_lg.shape[0]
        m.reset()
        m.step(seq[:P - 1], want_logits=False)
        lg = []
        a = P - 1
        while a < P - 1 + N:
            T = max(m.Ts); b = min(a + T, P - 1 + N)
            lg.append(m.step(seq[a:b])); a = b
        lg = np.concatenate(lg)[:N]
        lr, la = logsm(ref_lg), logsm(lg)
        kl = (np.exp(lr) * (lr - la)).sum(-1)
        t1 = (ref_lg.argmax(-1) == lg.argmax(-1))
        kls += kl.tolist(); agree += int(t1.sum()); n_all += N
        print(f"seq {k}: KL mean {kl.mean():.4f} median {np.median(kl):.4f} max {kl.max():.3f}; top-1 {t1.sum()}/{N}", flush=True)
    print(f"ALL: KL mean {np.mean(kls):.4f} median {np.median(kls):.4f}; top-1 {agree}/{n_all} = {agree / n_all:.3f}", flush=True)


def bench(md, prompts, maxtok, outp):
    from transformers import AutoTokenizer
    from paths import GLIM_MLX; MLX = str(GLIM_MLX)
    tok = AutoTokenizer.from_pretrained(MLX)
    eos = set(json.load(open(f"{MLX}/generation_config.json"))["eos_token_id"])
    effort = os.environ.get("EFFORT", "low")
    enc = lambda p: tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False,
                                                        reasoning_effort=effort), add_special_tokens=False)
    P = json.load(open(prompts)); encs = [enc(p[1]) for p in P]
    m = GlimmerANE(md); m.load()
    w = wired_gb(); res = []

    def gen(ids, mx):
        m.reset(); t0 = time.time()
        lg = m.step(ids); ts = [time.time()]; out = [int(lg[-1].argmax())]
        while len(out) < mx and out[-1] not in eos:
            lg = m.step([out[-1]]); out.append(int(lg[-1].argmax())); ts.append(time.time())
        return t0, ts, out
    gen(encs[0], 8)   # warm-up
    for (cat, prompt, *nn), ids in zip(P, encs):
        t0, ts, out = gen(ids, nn[0] if nn else maxtok)
        n = len(out); dt = ts[-1] - ts[0] if n > 1 else float("nan")
        row = {"cat": cat, "prompt_tokens": len(ids), "tokens": n, "wall": [ts[0], ts[-1]], "pf_wall": [t0, ts[0]], "ttft": ts[0] - t0,
               "prefill_tps": len(ids) / (ts[0] - t0), "decode_s": dt, "tok_s": (n - 1) / dt if n > 1 else float("nan"), "out": out, "text": tok.decode(out)}
        res.append(row)
        print(f"{cat:6s} pf {len(ids):5d} tok {row['prefill_tps']:6.1f} tok/s ttft {row['ttft']:.2f}s | gen {n:4d} {row['tok_s']:5.1f} tok/s | {prompt[:30]!r}", flush=True)
    tot = sum(r["tokens"] - 1 for r in res) / sum(r["decode_s"] for r in res)
    cats = sorted({r["cat"] for r in res})
    summ = {c: sum(r["tokens"] - 1 for r in res if r["cat"] == c) / sum(r["decode_s"] for r in res if r["cat"] == c) for c in cats}
    print("ALL decode %.2f tok/s; " % tot + " ".join(f"{c} {v:.1f}" for c, v in summ.items()) + f"; wired {w:.1f} GB", flush=True)
    json.dump({"res": res, "summary": summ, "all": tot, "model": md}, open(outp, "w"), ensure_ascii=False)


if __name__ == "__main__":
    a = sys.argv[1:]; opt = {a[j][2:]: a[j + 1] for j in range(len(a)) if a[j].startswith("--")}
    if a[0] == "val": val(a[1], a[2])
    else: bench(a[1], a[2], int(opt.get("max", 128)), opt.get("out", "ane_bench.json"))
