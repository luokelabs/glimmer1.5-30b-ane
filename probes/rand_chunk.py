"""Export + time one Glimmer chunk with random LUT weights (pipeline smoke test and speed estimate before real weights).
  rand_chunk.py <out_dir> <a> <b>   (env TS, CTX, LUT_GROUP)"""
import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glimmer_ane as G
g = np.random.default_rng(0)
NB = int(os.environ.get("LUT_NB", 4)); LUT = (np.sort(g.standard_normal(2 ** NB)) * 0.02).astype(np.float16)
SH = dict(q=(G.nh * G.hd, G.hid), k=(G.nkv * G.hd, G.hid), v=(G.nkv * G.hd, G.hid), ag=(G.nh * G.hd, G.hid), o=(G.hid, G.nh * G.hd),
          gate=(G.inter, G.hid), up=(G.inter, G.hid), down=(G.hid, G.inter))
def rw(i):
    W = {k: np.zeros(G.hid, np.float32) for k in G.NORMS}
    for k, s in SH.items():
        W[k] = LUT[g.integers(0, 2 ** NB, s, dtype=np.uint8)]; W[k + "_s"] = np.ones(s[0], np.float16)
    return W
G.layer_weights = rw
out = sys.argv[1]; a, b = int(sys.argv[2]), int(sys.argv[3]); os.makedirs(out, exist_ok=True)
name = G.build_chunk(out, list(range(a, b + 1)), int(os.environ.get("CTX", 4096)), "lut")
