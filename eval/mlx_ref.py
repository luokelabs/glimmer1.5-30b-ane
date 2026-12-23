"""Reference from the GPU model (mlx-vlm, Meta INT4 QAT in MLX layout).
  mlx_ref.py <out_dir> [N=64]
Builds a few chat prompts, extends each with N greedy tokens, then runs the whole sequence teacher-forced and saves
  ids.npy (list of int arrays as object), logits_<k>.npy (last N positions, float32, after multiplier+softcap),
  stats.json: per layer max |residual|, max |down_proj input|, max |o_proj input| (fp16 headroom check)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import GLIM_MLX
import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.generate.ar import generate_step

MODEL = str(GLIM_MLX)
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
os.makedirs(out, exist_ok=True)
model, proc = load(MODEL)
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
lm = model.language_model
PROMPTS = [
    "Explain how a hash table works to a beginner programmer.",
    "用三句话解释为什么天空是蓝色的。",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "A train travels 120 km in 1.5 hours. What is its average speed in m/s?",
]


def ids_for(p):
    s = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False, reasoning_effort="low")
    return tok.encode(s, add_special_tokens=False)


def forward_stats(ids):
    """teacher-forced pass layer by layer (no cache), collecting activation maxima; returns float32 logits (L, V)."""
    from mlx_vlm.models.muse_glimmer import language as L
    m = lm.model
    x = m.embed_norm(m.embed_tokens(mx.array(ids)[None]))
    mask = "causal"
    st = []
    for i, layer in enumerate(m.layers):
        # sliding layers need the window mask once the sequence exceeds the window (not the case here: < 2048)
        h = layer.input_layernorm(x)
        att = layer.self_attn
        a_out = att(h, mask=mask, cache=None)
        r, mlp_in = L._prepare_mlp_input(x, a_out, layer.post_attention_layernorm.weight, layer.pre_feedforward_layernorm.weight,
                                         layer.post_attention_layernorm.eps, layer.pre_feedforward_layernorm.eps)
        g = layer.mlp.gate_proj(mlp_in); u = layer.mlp.up_proj(mlp_in)
        dn_in = (g * mx.sigmoid(g)) * u
        x = L._finish_mlp(r, layer.mlp.down_proj(dn_in), layer.post_feedforward_layernorm.weight, layer.post_feedforward_layernorm.eps)
        mx.eval(x, dn_in, a_out, g, u)
        st.append({"layer": i, "resid": float(mx.abs(x).max()), "down_in": float(mx.abs(dn_in).max()),
                   "gate": float(mx.abs(g).max()), "up": float(mx.abs(u).max()), "attn_out": float(mx.abs(a_out).max())})
    h = m.norm(x)
    lg = lm.lm_head(h) * lm.output_multiplier
    lg = mx.tanh(lg / lm.final_logit_softcapping) * lm.final_logit_softcapping
    return np.array(lg[0].astype(mx.float32)), st


allids, stats = [], []
for k, p in enumerate(PROMPTS):
    ids = ids_for(p)
    gen = []
    for t, _ in generate_step(mx.array(ids)[None], model, None, None, max_tokens=N, temperature=0.0):
        gen.append(int(t.item() if hasattr(t, "item") else t))
    seq = ids + gen
    lg, st = forward_stats(seq)
    np.save(f"{out}/logits_{k}.npy", lg[len(ids) - 1:len(seq) - 1])   # predictions for the generated positions
    # greedy check: teacher-forced argmax vs generated tokens
    agree = float(np.mean(lg[len(ids) - 1:len(seq) - 1].argmax(-1) == np.array(gen)))
    allids.append({"prompt_len": len(ids), "seq": seq, "agree_tf_vs_gen": agree})
    stats.append(st)
    print(f"prompt {k}: {len(ids)} + {len(gen)} tokens, tf-vs-gen argmax agree {agree:.3f}; max resid {max(s['resid'] for s in st):.1f} "
          f"max down_in {max(s['down_in'] for s in st):.1f} (layer {max(st, key=lambda s: s['down_in'])['layer']})", flush=True)
    print("   ", tok.decode(gen)[:200].replace("\n", " "), flush=True)
json.dump({"seqs": allids, "stats": stats, "model": MODEL}, open(f"{out}/ref.json", "w"))
