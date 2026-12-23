"""Several requests in flight: while the ANE verifies one request (worker thread; the Forge bridge releases the GIL), the
GPU drafts the next block of another (DFlash-2, main thread). Greedy and exact per request.
  ane_multi.py <model_dir> <prompts.json> [--streams 2] [--max 128] [--block 16] [--out x.json]
Each stream owns its KV / IO buffers (GlimmerANE.load(share=...)) and its drafter cache; the weights are loaded once.
With one stream this is the plain serial loop of ane_spec.py."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from glimmer_rt import GlimmerANE, wired_gb
from ane_spec import load_drafter, MLX


class Stream:
    def __init__(self, m):
        self.m = m; self.job = None

    def start(self, j, cat, ids, mxt):
        self.job, self.cat, self.ids, self.mxt = j, cat, ids, mxt
        self.state = "prefill"; self.out = []; self.ts = []; self.t0 = time.time()
        self.rounds = self.acc = 0; self.drafts = None; self.feats = None


def main(md, prompts, nstreams, maxtok, block, outp):
    sys.setswitchinterval(float(os.environ.get("SWITCH", 0.005)))   # GIL hand-off interval (default 5 ms)
    target, dr, tok = load_drafter()
    eos = set(json.load(open(f"{MLX}/generation_config.json"))["eos_token_id"])
    effort = os.environ.get("EFFORT", "low")
    enc = lambda p: tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False,
                                                        reasoning_effort=effort), add_special_tokens=False)
    P = json.load(open(prompts)); encs = [enc(p[1]) for p in P]
    m0 = GlimmerANE(md); m0.load()
    ms = [m0] + [GlimmerANE(md) for _ in range(nstreams - 1)]
    w1 = wired_gb()
    for m in ms[1:]: m.load(share=m0, verbose=False)
    print(f"{nstreams} streams; extra buffers +{wired_gb() - w1:.2f} GB wired", flush=True)
    greedy = lambda lg: mx.argmax(lg, axis=-1)
    prep = getattr(dr, "prepare_target_hidden", None)   # same fallback as ane_spec.py (DFlash2DraftModel has none)
    kw = {"target_hidden_prepared": True} if callable(prep) else {}
    if not callable(prep): prep = lambda h: h
    pool = ThreadPoolExecutor(1)
    T = {"ane_busy": 0.0, "gpu_busy": 0.0, "slots": 0, "ane_run": 0.0, "verifies": 0, "drafts": 0, "job_n": 0}

    def ane_job(s):
        """runs on the worker thread: numpy + ANE only (no MLX)."""
        t = time.perf_counter(); m = s.m
        if s.state == "prefill":
            m.reset(); feats = []; Tm = max(m.Ts); a = 0; lg = None
            while a < len(s.ids):
                b = min(a + Tm, len(s.ids)); lg = m.step(s.ids[a:b], want_logits=(b == len(s.ids))); feats.append(m.features(b - a)); a = b
            s.new = [int(lg[-1].argmax())]; s.feats = np.concatenate(feats); s.fresh = True
        else:
            tgt = m.step([s.out[-1]] + s.drafts, commit=False, argmax=True)
            acc = 0
            while acc < len(s.drafts) and s.drafts[acc] == int(tgt[acc]): acc += 1
            s.new = s.drafts[:acc] + [int(tgt[acc])]; m.commit_rows(acc + 1); s.feats = m.features(acc + 1); s.fresh = False
            s.rounds += 1; s.acc += acc; T["ane_run"] += m.t_run; T["verifies"] += 1
        T["job_n"] += 1
        return time.perf_counter() - t

    def absorb(s):
        """after an ANE job: append tokens, decide whether the request is done."""
        now = time.time()
        for t in s.new:
            s.out.append(t); s.ts.append(now)
            if t in eos or len(s.out) >= s.mxt: s.state = "done"; return
        s.state = "draft"

    def draft(s):
        t = time.perf_counter()
        if s.fresh: s.cache = dr.reset(target)
        hidden = prep(mx.array(s.feats[None], dtype=mx.bfloat16))
        bs = min(block, s.mxt - len(s.out) + 1)
        dt = dr.draft_block(s.out[-1], hidden, s.cache, bs, greedy, mx.int32, **kw); mx.eval(dt)
        s.drafts = [int(x) for x in np.array(dt[0])]; s.state = "verify"
        return time.perf_counter() - t

    def run(jobs, streams):
        queue = list(jobs); res = []; st = streams
        for s in st:
            if queue: s.start(*queue.pop(0))
        while any(s.job is not None for s in st):
            a = next((s for s in st if s.job is not None and s.state in ("prefill", "verify")), None)
            g = next((s for s in st if s.job is not None and s.state == "draft"), None)
            fut = pool.submit(ane_job, a) if a else None
            if g: T["gpu_busy"] += draft(g); T["drafts"] += 1
            if fut: T["ane_busy"] += fut.result(); absorb(a)
            T["slots"] += 1
            for s in st:
                if s.job is not None and s.state == "done":
                    res.append((s.job, s.cat, s.ids, list(s.out), list(s.ts), s.t0, s.rounds, s.acc)); s.job = None
                    if queue: s.start(*queue.pop(0))
        return res

    # warm-up: one short request per stream
    run([(-1 - k, "warm", encs[k % len(encs)], 16) for k in range(nstreams)], [Stream(m) for m in ms])
    for k in T: T[k] = 0
    jobs = [(j, p[0], ids, p[2] if len(p) > 2 else maxtok) for j, (p, ids) in enumerate(zip(P, encs))]
    streams = [Stream(m) for m in ms]
    t_start = time.time(); rows = {}
    done = run(jobs, streams)
    t_end = time.time()
    for j, cat, ids, out, ts, t0, rr, ac in done:
        n = len(out); dt = ts[-1] - ts[0] if n > 1 else float("nan")
        rows[j] = {"cat": cat, "prompt_tokens": len(ids), "tokens": n, "wall": [ts[0], ts[-1]], "pf_wall": [t0, ts[0]], "ttft": ts[0] - t0,
                   "decode_s": dt, "tok_s": (n - 1) / dt if n > 1 else float("nan"), "rounds": rr, "acc_per_round": ac / max(rr, 1),
                   "out": out, "text": tok.decode(out)}
    res = [rows[j] for j in sorted(rows)]
    for r, p in zip(res, P):
        print(f"{r['cat']:6s} gen {r['tokens']:4d} {r['tok_s']:5.1f} tok/s (per request), accepted {r['acc_per_round']:.2f}/round | {p[1][:30]!r}", flush=True)
    ntok = sum(r["tokens"] for r in res); W = t_end - t_start
    per = sum(r["tokens"] - 1 for r in res) / sum(r["decode_s"] for r in res)
    S = max(T["slots"], 1)
    print(f"ALL streams {nstreams}: aggregate {ntok / W:.2f} tok/s over {W:.1f}s wall (incl. prefill), per-request decode {per:.2f} tok/s; "
          f"slot {1e3 * W / S:.1f} ms, ANE job {1e3 * T['ane_busy'] / max(T['job_n'], 1):.1f} ms, verify ANE run {1e3 * T['ane_run'] / max(T['verifies'], 1):.1f} ms, draft {1e3 * T['gpu_busy'] / max(T['drafts'], 1):.1f} ms, ANE busy {100 * T['ane_busy'] / W:.0f}%, GPU draft busy {100 * T['gpu_busy'] / W:.0f}%; wired {wired_gb():.1f} GB", flush=True)
    json.dump({"res": res, "aggregate": ntok / W, "wall": [t_start, t_end], "per_request": per, "streams": nstreams, "T": T, "model": md},
              open(outp, "w"), ensure_ascii=False)


if __name__ == "__main__":
    a = sys.argv[1:]; opt = {a[j][2:]: a[j + 1] for j in range(len(a)) if a[j].startswith("--")}
    main(a[0], a[1], int(opt.get("streams", 2)), int(opt.get("max", 128)), int(opt.get("block", 16)), opt.get("out", "ane_multi.json"))
