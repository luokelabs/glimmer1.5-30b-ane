"""Offline weight SNR of LUT fits on real Glimmer matrices (layer L, matrices given).
  lut_snr.py L name[,name]   options compared: per-tensor LUT4+row scale, per-row-group LUT4 (k-means per group of G rows), LUT6."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glimmer_ane as G

def kmeans1d(v, K, iters=12):
    """v (n, m) rows of samples -> centroids (n, K), per row, Lloyd from quantiles."""
    c = np.quantile(v, (np.arange(K) + 0.5) / K, axis=1).T.copy()
    for _ in range(iters):
        e = (c[:, 1:] + c[:, :-1]) / 2
        a = np.stack([np.searchsorted(e[i], v[i]) for i in range(v.shape[0])])
        for k in range(K):
            msk = a == k; cnt = msk.sum(1); s = (v * msk).sum(1)
            c[:, k] = np.where(cnt > 0, s / np.maximum(cnt, 1), c[:, k])
        c.sort(1)
    e = (c[:, 1:] + c[:, :-1]) / 2
    a = np.stack([np.searchsorted(e[i], v[i]) for i in range(v.shape[0])])
    return c, a

def group_lut(w, Gr, K=16):
    """LUT shared by Gr consecutive rows, after normalizing each row by its RMS (scale kept per row)."""
    s = np.sqrt((w * w).mean(1)) + 1e-12; u = w / s[:, None]
    O, I = u.shape; v = u.reshape(O // Gr, Gr * I)
    c, a = kmeans1d(v, K)
    q = np.take_along_axis(c, a, 1).reshape(O, I)
    s2 = (w * q).sum(1) / (q * q).sum(1)
    return s2[:, None] * q

L = int(sys.argv[1]); names = sys.argv[2].split(",")
pre = f"{G.PFX}layers.{L}."
for n in names:
    w = G.dequant(pre + G.MATS[n]); t0 = time.time()
    r = {}
    lut, idx, s = G.fit_lut(w); r["tensor LUT4"] = G.snr_db(w, s.astype(np.float32)[:, None] * lut.astype(np.float32)[idx])
    lut, idx, s = G.fit_lut(w, nb=6); r["tensor LUT6"] = G.snr_db(w, s.astype(np.float32)[:, None] * lut.astype(np.float32)[idx])
    for Gr in (128, 32, 8, 1):
        r[f"group{Gr} LUT4"] = G.snr_db(w, group_lut(w, Gr))
    print(f"L{L} {n} {w.shape}: " + "  ".join(f"{k} {v:.1f}" for k, v in r.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
