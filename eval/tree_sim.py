"""Replay draft shapes over the recorded lattices: tree_sim.py tree.npz
Every position has the drafter's 16 candidates per depth + pair scores, so a round started anywhere can be replayed exactly.
Tree = best-first: repeatedly add the node with the highest path probability until the budget (nodes besides the bonus token) is spent."""
import sys, heapq, time
import numpy as np
D = np.load(sys.argv[1]); C, U, Z, E0, E = (D[k] for k in ("c", "u", "z", "e0", "e")); N, cat, out = D["n"], D["cat"], D["out"]
lsm = lambda s: s - np.logaddexp.reduce(s, -1, keepdims=True)
mass = np.logaddexp.reduce(U, -1) - Z                                 # log of the probability the 16 candidates hold at each depth


def tree(i, budget, T=1.0, width=16):
    """set of nodes as {(path of candidate indices)}; children limited to the `width` best"""
    first = lsm((U[i, 0] + E0[i]) / T) + mass[i, 0]; h = [(-first[j], (int(j),)) for j in np.argsort(-first)[:width]]; heapq.heapify(h); S = set(); cache = {}
    while h and len(S) < budget:
        p, path = heapq.heappop(h); S.add(path); d = len(path)
        if d < 15:
            q = (d, path[-1])
            if q not in cache: cache[q] = lsm((U[i, d] + E[i, d - 1, path[-1]]) / T) + mass[i, d]
            for j in np.argsort(-cache[q])[:width]: heapq.heappush(h, (p - cache[q][j], path + (int(j),)))
    return S


def chain(i, n):
    j = int((U[i, 0] + E0[i]).argmax()); w = [j]
    for d in range(1, n): j = int((U[i, d] + E[i, d - 1, j]).argmax()); w.append(j)
    return {tuple(w[:k + 1]) for k in range(n)}


base = np.concatenate([[0], np.cumsum(N)]); lat = np.concatenate([[0], np.cumsum(N - 1)])


def accept(i, S, nxt):
    path = ()
    for d, t in enumerate(nxt[:15]):
        j = np.flatnonzero(C[i, d] == t)
        if not len(j) or path + (int(j[0]),) not in S: break
        path += (int(j[0]),)
    return len(path)


def run(make, sel):
    rounds = toks = 0
    for s in sel:
        o = out[base[s]:base[s + 1]]; t = 0
        while t < N[s] - 1:
            a = accept(lat[s] + t, make(lat[s] + t), o[t + 1:]); a = min(a, N[s] - 2 - t); rounds += 1; toks += a + 1; t += a + 1
    return toks, rounds


# round time: measured 153 ms at T=16; ANE part 121 ms scales with the per-chunk timing of each entry (8.7 / 9.8 / 20.9 ms for T=16 / 32 / 64)
MS = {16: 153.0, 32: 153 + 121 * (9.8 / 8.7 - 1), 64: 153 + 121 * (20.9 / 8.7 - 1)}
shapes = [("chain 16", 16, lambda i: chain(i, 15)), ("tree 16", 16, lambda i: tree(i, 15)), ("tree 16 T=1.5", 16, lambda i: tree(i, 15, 1.5)), ("tree 16 T=0.7", 16, lambda i: tree(i, 15, .7)),
          ("tree 32", 32, lambda i: tree(i, 31)), ("tree 32 T=1.5", 32, lambda i: tree(i, 31, 1.5)), ("tree 64", 64, lambda i: tree(i, 63))]
G = [("bench", [i for i, c in enumerate(cat) if c.startswith("bench")]), ("acc", [i for i, c in enumerate(cat) if c.startswith("acc")])] + [(c, [i for i, k in enumerate(cat) if k == c]) for c in sorted(set(cat))]
print(f"{len(N)} outputs, {lat[-1]} positions; sanity: chain 16 on bench should give ~2.74 accepted/round\n" + f"{'shape':14s}" + "".join(f"{g[-14:]:>16s}" for g, _ in G))
ref = {}
for name, T, f in shapes:
    r = []
    for g, sel in G:
        t, n = run(f, sel); v = 1000 * t / n / MS[T]; ref.setdefault(g, v); r.append(f"{t / n - 1:5.2f} {100 * (v / ref[g] - 1):+5.0f}%")
    print(f"{name:14s}" + "".join(f"{x:>16s}" for x in r), flush=True)
t0 = time.time(); [tree(i, 15) for i in range(200)]; print(f"python tree build {1e3 * (time.time() - t0) / 200:.2f} ms")
