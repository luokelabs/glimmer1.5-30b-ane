"""Time every entry of one chunk on the ANE via the Forge bridge (inputs as bound, random x).
  time_chunk.py <chunk.aimodel> [n=30]"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import BRIDGE; sys.path.insert(0, str(BRIDGE))
import coreai_bridge as B
from glimmer_rt import wired_gb
p = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
w0 = wired_gb(); t0 = time.time(); m = B.Model(p, compute="ane")
print(f"load {time.time() - t0:.1f}s, functions {m.function_names}", flush=True)
for name in m.function_names:
    f = m.function(name)
    ins = {k: f.buffer("input", k) for k in f.input_names}; outs = {k: f.buffer("output", k) for k in f.output_names}
    ins["x"].np[...] = (np.random.default_rng(0).standard_normal(ins["x"].np.shape) * 0.5).astype(np.float16)
    for k in ins:
        if k.startswith("mask"): ins[k].np[...] = 0
    pl = B.Plan([f.bind(ins, outs)])
    for _ in range(3): pl.run()
    ts = []
    for _ in range(n):
        t1 = time.perf_counter(); pl.run(); ts.append(1e3 * (time.perf_counter() - t1))
    y = outs["y"].np
    print(f"  {name}: median {np.median(ts):.2f} ms p10 {np.percentile(ts, 10):.2f}  finite {np.isfinite(y).all()}  wired +{wired_gb() - w0:.2f} GB", flush=True)
