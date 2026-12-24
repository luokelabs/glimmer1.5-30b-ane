"""GPU reference at 8K / 16K / 30K tokens: long_ref32.py <en.txt> <zh.md> <code.py> <ref_dir> <out_prompts.json>   (like long_ref.py)
Each source text must be at least 30K tokens long.
A passcode is planted 5% into the text and asked for at the end. Saves ref.json + logits_<k>.npy (64 greedy tokens), readable by hybrid_prefill.py val."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import GLIM_MLX
import numpy as np, mlx.core as mx
from mlx_vlm import load
en, zh, code, rd, outp = sys.argv[1:6]; os.makedirs(rd, exist_ok=True); N = 64; SIZES = [int(s) for s in os.environ.get("SIZES", "8000,16000,30000").split(",")]
model, proc = load(str(GLIM_MLX), lazy=True); mx.set_cache_limit(256 << 20); tok = getattr(proc, "tokenizer", proc); lm = model.language_model
enc = lambda p: tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False, reasoning_effort="low"), add_special_tokens=False)
T = {"en": open(en).read(), "zh": open(zh).read(), "code": open(code).read()}
Q = {"en": ("The passcode is {}.", "What is the passcode mentioned in the text above? Reply first in the form 'Passcode: <number>'. Then write a three-bullet summary of the text."),
     "zh": ("口令是 {}。", "上文提到的口令是多少？先按“口令：<数字>”的格式回答，然后用三条要点概括上文。"),
     "code": ("# The passcode is {}.", "What is the passcode mentioned in the code above? Reply first in the form 'Passcode: <number>'. Then describe in three bullets what the code does.")}
P, seqs = [], []
for k, (n, c) in enumerate([(n, c) for n in SIZES for c in T]):
    ids = tok.encode(T[c], add_special_tokens=False); assert len(ids) >= n - 230, (c, len(ids)); ids = ids[:n - 230]; pc = 48213 + 7919 * k; cut = len(ids) // 20
    p = f"{tok.decode(ids[:cut])}\n{Q[c][0].format(pc)}\n{tok.decode(ids[cut:])}\n\n{Q[c][1]}"; e = enc(p); P.append([f"{c}{n // 1000}k", p, 128, str(pc)])
    cache = lm.make_cache(); L = []; gen = []; t0 = time.time()
    for a in range(0, len(e) - 1, 256): lm(mx.array([e[a:min(a + 256, len(e) - 1)]]), cache=cache); mx.eval([x.state for x in cache]); mx.clear_cache()
    t = e[-1]; t1 = time.time()
    for _ in range(N):
        lg = lm(mx.array([[t]]), cache=cache).logits[0, -1].astype(mx.float32); L.append(np.array(lg)); t = int(L[-1].argmax()); gen.append(t)
    np.save(f"{rd}/logits_{k}.npy", np.stack(L)); seqs.append({"prompt_len": len(e), "seq": e + gen, "pc": str(pc), "cat": P[-1][0]})
    print(c, len(e), f"GPU prefill {t1 - t0:.1f} s ({len(e) / (t1 - t0):.0f} tok/s), decode {N / (time.time() - t1):.1f} tok/s, MLX peak {mx.get_peak_memory() / 1e9:.1f} GB;", "passcode ok" if str(pc) in tok.decode(gen) else "passcode MISSING", repr(tok.decode(gen)[-90:]), flush=True)
    json.dump({"seqs": seqs}, open(f"{rd}/ref.json", "w")); json.dump(P, open(outp, "w"), ensure_ascii=False)
