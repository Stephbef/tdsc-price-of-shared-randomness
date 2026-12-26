#!/usr/bin/env python3
"""Further quantities of the manuscript (v2.5), recomputed from the archived tree files of both runs. NumPy only, no new run. None is a registered criterion.
  tree size   the other way to save target passes: a larger tree with nothing shared. For every arm, drafter and run, all relative to 32 nodes with nothing shared:
              gain of 64 nodes with nothing shared, gain at 32 nodes of price 5 and of full sharing, their differences with paired bootstrap intervals, and the number of
              nodes with nothing shared that gives the tokens per pass of price 5 at 32 nodes (log-linear interpolation between the five measured sizes)
  same size   gain of price 5 at 64 nodes over 64 nodes with nothing shared
  passes      target passes saved by price 5 at 32 nodes, 1 - 1/(1 + gain)
  positions   gain of price 5 per start, by block of sixteen starting positions (first 96 starts), for the three drafters at temperature 1.0 in the second run
usage: v25_extra.py <E9 npz dir> <E13 npz dir> <out json>"""
import json, math, sys, numpy as np
n9, n13, outp = sys.argv[1:4]; OUT = {"tree_size": {}, "positions": {}}; rng = np.random.default_rng(2501); NB = 4000
def rounds(M, n):                                                           # M[text, start]: accepted tokens; number of rounds that write each response
    out = np.empty(len(M))
    for i, r in enumerate(M):
        t = k = 0
        while t < n: t += min(int(r[t]) + 1, n - t); k += 1
        out[i] = k
    return out
CELLS = [(f"1|{t}|{d}", f"{n9}/tree_{d}_{tag}.npz") for t, tag in (("1.0", "T1000"), ("0.7", "T700")) for d in ("d1", "d2")]
CELLS += [(f"2|{t}|{d}", f"{n13}/tree_{arm}_{d}.npz") for t, arm, ds in (("1.0", "A10", ("d1", "d2")), ("1.0", "OL", ("od",)), ("0.7", "A07", ("d1", "d2")), ("top-p", "TP", ("d1", "d2"))) for d in ds]
for name, path in CELLS:
    z = np.load(path); m = z["m"].astype(int); ru = [str(r) for r in z["rules"]]; sz = [int(s) for s in z["sizes"]]; n = int(z["n_new"])
    R = {(r, s): rounds(m[:, ru.index(r), :, sz.index(s)], n) for r in ("none", "ssg0.2", "full") for s in sz}; T = len(m); idx = rng.integers(0, T, (NB, T)); base = R["none", 32]
    g = lambda c, i=slice(None): base[i].sum(-1) / c[i].sum(-1) - 1                    # gain over 32 nodes with nothing shared
    big, p5, fu = R["none", 64], R["ssg0.2", 32], R["full", 32]; q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    y = [T * n / R["none", s].sum() for s in sz]; t = T * n / p5.sum(); assert y == sorted(y)
    j = next((i for i in range(1, len(sz)) if y[i] >= t), len(sz) - 1)                  # past 64 nodes: the slope between 32 and 64 is extended
    eq = math.exp(math.log(sz[j - 1]) + (t - y[j - 1]) / (y[j] - y[j - 1]) * math.log(sz[j] / sz[j - 1]))
    OUT["tree_size"][name] = {"n": T, "none64": float(g(big)), "p5_32": float(g(p5)), "full_32": float(g(fu)), "none64_minus_p5": [float(g(big) - g(p5))] + q(g(big, idx) - g(p5, idx)),
        "none64_minus_full": [float(g(big) - g(fu))] + q(g(big, idx) - g(fu, idx)), "equivalent_nodes": eq, "extrapolated": bool(t > y[-1]), "p5_at_64": float(big.sum() / R["ssg0.2", 64].sum() - 1), "passes_saved_p5_32": float(1 - p5.sum() / base.sum())}
    if name in ("2|1.0|d1", "2|1.0|d2", "2|1.0|od"):
        a, b = (1.0 + m[:, ru.index(r), :, sz.index(32)] for r in ("ssg0.2", "none")); OUT["positions"][name[-2:]] = [float(a[:, s:s + 16].mean() / b[:, s:s + 16].mean() - 1) for s in range(0, 96, 16)]
json.dump(OUT, open(outp, "w"), indent=1)
for k, v in OUT["tree_size"].items(): print(f"{k:10s} 64 nodes, nothing shared {100*v['none64']:5.1f} | 32 nodes, price 5 {100*v['p5_32']:5.1f}, full {100*v['full_32']:5.1f} | 64 none minus price 5 {100*v['none64_minus_p5'][0]:+.1f} [{100*v['none64_minus_p5'][1]:.1f}, {100*v['none64_minus_p5'][2]:.1f}], minus full {100*v['none64_minus_full'][0]:+.1f} [{100*v['none64_minus_full'][1]:.1f}, {100*v['none64_minus_full'][2]:.1f}] | nodes worth price 5: {v['equivalent_nodes']:.0f}{' (extrapolated)' if v['extrapolated'] else ''} | price 5 at 64 nodes {100*v['p5_at_64']:.1f} | passes saved {100*v['passes_saved_p5_32']:.1f}")
print("positions:", {k: [round(100 * x, 1) for x in v] for k, v in OUT["positions"].items()})
