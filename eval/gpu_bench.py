"""GPU baseline (mlx-vlm) for Muse Glimmer 1.5: per prompt prefill time / tok/s, TTFT, decode tok/s; greedy.
  [PLAIN=1] [EFFORT=low] [MAXTOK=128] OUT=logs/x.json python eval/gpu_bench.py prompts.json     PLAIN=1: no drafter
decode tok/s = (n-1)/(t_last - t_first); ALL = total tokens / total decode time (gemma4-31b-ane aggregation)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.generate.ar import generate_step

MODEL = str(paths.GLIM_MLX); DRAFT = None if os.environ.get("PLAIN") == "1" else str(paths.DRAFT)
EFFORT = os.environ.get("EFFORT", "low"); MAXTOK = int(os.environ.get("MAXTOK", 128))
model, proc = load(MODEL, lazy=True)   # materialized by the warm-up run (an eager load spikes memory pressure)
if os.environ.get("MLX_CACHE_MB"): mx.set_cache_limit(int(os.environ["MLX_CACHE_MB"]) << 20)
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
draft = kind = None
if DRAFT:
    from mlx_vlm.speculative.drafters import load_drafter
    draft, kind = load_drafter(DRAFT, os.environ.get("DRAFT_KIND"))
    print("drafter kind", kind, flush=True)
EOS = set(json.load(open(os.path.join(MODEL, "generation_config.json")))["eos_token_id"])


def ids_for(prompt):
    msgs = [{"role": "user", "content": prompt}]
    s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, reasoning_effort=EFFORT)
    return tok.encode(s, add_special_tokens=False)


def run(prompt, max_tokens):
    ids = ids_for(prompt)
    x = mx.array(ids)[None]
    kw = dict(max_tokens=max_tokens, temperature=0.0)
    if draft is not None: kw.update(draft_model=draft, draft_kind=kind)
    if os.environ.get("PFSTEP"): kw["prefill_step_size"] = int(os.environ["PFSTEP"])   # 512: needed for 8K+ prompts on a 32 GB machine
    if os.environ.get("BLOCK"): kw["draft_block_size"] = int(os.environ["BLOCK"])
    t0 = time.time(); times = []; out = []
    for t, _ in generate_step(x, model, None, None, **kw):
        t = int(t.item() if hasattr(t, "item") else t)
        times.append(time.time()); out.append(t)
        if t in EOS: break
    return ids, t0, times, out


prompts = json.load(open(sys.argv[1])); res = []
run(prompts[0][1], 16)   # warm-up
for cat, prompt, *nn in prompts:
    ids, t0, ts, out = run(prompt, nn[0] if nn else MAXTOK)
    n = len(out); dt = ts[-1] - ts[0] if n > 1 else float("nan")
    row = {"cat": cat, "prompt_tokens": len(ids), "tokens": n, "wall": [ts[0], ts[-1]], "pf_wall": [t0, ts[0]], "ttft": ts[0] - t0,
           "prefill_tps": len(ids) / (ts[0] - t0), "decode_s": dt, "tok_s": (n - 1) / dt if n > 1 else float("nan"), "out": out,
           "text": tok.decode(out)}
    res.append(row)
    print(f"{cat:6s} pf {len(ids):5d} tok {row['prefill_tps']:6.1f} tok/s ttft {row['ttft']:.2f}s | gen {n:4d} {row['tok_s']:5.1f} tok/s | {prompt[:30]!r}", flush=True)
tot = sum(r["tokens"] - 1 for r in res) / sum(r["decode_s"] for r in res)
cats = sorted({r["cat"] for r in res})
summ = {c: sum(r["tokens"] - 1 for r in res if r["cat"] == c) / sum(r["decode_s"] for r in res if r["cat"] == c) for c in cats}
print("ALL decode %.2f tok/s; " % tot + " ".join(f"{c} {v:.1f}" for c, v in summ.items()), flush=True)
N, W = sum(r["prompt_tokens"] for r in res), sum(r["ttft"] for r in res)
print(f"ALL prefill {N / W:.1f} tok/s, mean ttft {W / len(res):.2f} s, prefill + decode {sum(r['wall'][1] - r['pf_wall'][0] for r in res):.1f} s; MLX cache {mx.get_cache_memory() / 1e9:.1f} GB", flush=True)
print("peak mem %.1f GB" % (mx.get_peak_memory() / 1e9), flush=True)
json.dump({"res": res, "summary": summ, "all": tot, "model": MODEL, "draft": DRAFT, "effort": EFFORT}, open(os.environ.get("OUT", "gpu_bench.json"), "w"), ensure_ascii=False)
