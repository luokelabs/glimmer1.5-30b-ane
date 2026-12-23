import os, sys, time; import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glimmer_ane as G
w = G.dequant(f"{G.PFX}layers.10.mlp.down_proj")
for sub, nb in ((1, 4), (8, 4), (8, 6)):
    os.environ["FIT_SUB"] = str(sub); t = time.time(); lut, idx, s = G.fit_lut(w, nb=nb)
    print(f"sub {sub} nb {nb}: SNR {G.snr_db(w, s.astype(np.float32)[:, None] * lut.astype(np.float32)[idx]):.2f} dB, {time.time() - t:.1f}s", flush=True)
