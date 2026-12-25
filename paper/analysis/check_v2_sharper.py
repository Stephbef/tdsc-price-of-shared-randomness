#!/usr/bin/env python3
"""Two checks added after reading Javidnia (2026). NumPy only.
1. Real data: in how many contexts does the standard accept/reject test pass the ceiling max P? (E1, 1,000 contexts, Qwen2.5-7B)
2. Sharper budget theorem: E[sum of -ln(1 - g_i/kappa) over the accepted tokens] <= 2 + ln N for N leaves, any lossless rule,
   any drafter, any tree. With nothing shared (kappa = 1) each term is the collision entropy of the context.
usage: check_v2_sharper.py results_tdsc_n1_confirm.tar.gz"""
import io, json, math, sys, tarfile, numpy as np
with tarfile.open(sys.argv[1]) as t: E1 = [json.loads(l) for l in io.TextIOWrapper(t.extractfile("results/confirm/E1/records.jsonl"), encoding="utf-8") if l.strip()]
mx = np.array([max(r["e3_ctx"]["p_red"][:-1]) for r in E1]); print(f"contexts {len(mx)} | mean max P {mx.mean():.4f}")
for d, n in (("tv_d1", "0.5B"), ("tv_d2", "1.5B")):
    a = 1-np.array([r["e3_ctx"][d] for r in E1]); e = a-mx; k = e > 1e-6
    print(f"Qwen {n}: standard test accepts {a.mean():.3f} on average; above max P in {100*k.mean():.1f}% of contexts, by {e[k].mean():.3f} on average there (largest {e.max():.3f})")
rng = np.random.default_rng(20261223); worst = {1: 0., 4: 0., 16: 0.}; wt = -9.; wk1 = 0.
for trial in range(160):
    V, T, R = 3, 8, int(rng.integers(1, 6)); conc = rng.choice([.05, .3, 1.]); laws = rng.dirichlet(np.ones(V)*conc, (V+1, R))       # R = 1: nothing shared
    if rng.random() < .5: laws[rng.integers(0, V+1)] = np.eye(V)[0]
    P = laws.mean(1); g = 1-(P**2).sum(-1); trK = 1-(laws**2).sum(-1).mean(1); ok = g > 1e-12
    if not ok.any() or (trK[ok] < 1e-9).any(): continue
    kap = max(1., (g[ok]/trK[ok]).max()); h = -np.log(1-np.minimum(g/kap, 1-1e-12)); draws = 1 if R == 1 else 300; sv = np.linspace(1e-9, 8, 40); tail = {n: np.zeros(len(sv)) for n in worst}
    for _ in range(draws):
        r = rng.integers(0, R, T); q = np.ones(1); w = np.zeros(1); last = np.array([V]); allq = []
        for t in range(T):
            nq = (q[:, None]*laws[last, r[t]]).ravel(); nw = np.repeat(w+h[last], V); pw = np.repeat(w, V); last = np.tile(np.arange(V), len(q)); q, w = nq, nw; allq.append((q, pw, w))
        for j, s in enumerate(sv):
            c = np.sort(np.concatenate([x[(b < s) & (d >= s)] for x, b, d in allq]))[::-1]
            for n in tail: tail[n][j] += c[:n].sum()/draws
    for n in tail:
        wt = max(wt, (tail[n]-np.minimum(1, math.sqrt(n)*np.exp(-sv/2))).max()); m = float(((tail[n][1:]+tail[n][:-1])/2*np.diff(sv)).sum())/(2+math.log(n)); worst[n] = max(worst[n], m); wk1 = max(wk1, m) if R == 1 else wk1
print(f"sharper budget: largest (tail - bound) {wt:+.4f} (theory <= 0); largest mean/bound for N = 1, 4, 16 leaves: "+", ".join(f"{worst[n]:.2f}" for n in worst)+f"; nothing shared only: {wk1:.2f}")
