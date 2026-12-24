"""Growing past the small context must not change anything: tier_check.py <model_dir>
the same 4300 tokens + 16 greedy steps, (a) starting in the 4K entries and switching, (b) in the 32K entries from the start."""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glimmer_rt import GlimmerANE, wired_gb
m = GlimmerANE(sys.argv[1]); m.load(); ids = np.random.default_rng(0).integers(1000, 150000, 4300).tolist(); R = []
for mode in "ab":
    m.reset()
    if mode == "b": m._ensure(m.ctx)
    t = time.time()
    for a in range(0, len(ids), 64): lg = m.step(ids[a:a + 64], want_logits=a + 64 >= len(ids))
    out, L = [], [lg[-1]]
    for _ in range(16): out.append(int(L[-1].argmax())); L.append(m.step([out[-1]])[-1])
    R.append((out, np.stack(L))); print(mode, "context", m.tier, f"{time.time() - t:.1f}s wired {wired_gb():.1f} GB", flush=True)
a, b = R; cos = (a[1] * b[1]).sum(-1) / np.linalg.norm(a[1], axis=-1) / np.linalg.norm(b[1], axis=-1)
print("same tokens", a[0] == b[0], f"worst logits cos {cos.min():.6f}"); 
m.reset(); m.step(ids[:4000], want_logits=False); lg = m.step(ids[4000:])   # one call that crosses the boundary
print("one long call across it: cos", f"{(lg[-1] * b[1][0]).sum() / np.linalg.norm(lg[-1]) / np.linalg.norm(b[1][0]):.6f}")
m.reset(); print("after reset:", m.tier, m.Ts, f"wired {wired_gb():.1f} GB")
