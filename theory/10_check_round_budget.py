#!/usr/bin/env python3
"""Numerical check of the round budget (Theorem 3) and of Theorem 2(iv) of the article. NumPy only.
A. arbitrary exact rules with finite public randomness: exact enumeration of all paths of a context-dependent model
   (some contexts deterministic); at every level the best N paths are kept, which is stronger than any tree with N leaves.
B. SSG on a context-dependent model with nearly deterministic contexts: a drafter equal to the target, one chain.
C. protocols without public randomness: acceptance above max P forces an integrity loss of at least the excess."""
import math, time, numpy as np
rng = np.random.default_rng(20261223); t0 = time.time()

worst = {1: 0., 4: 0., 16: 0.}; worst_tail = -9.
for trial in range(120):
    V, T, R = 3, 8, int(rng.integers(2, 6)); conc = rng.choice([.05, .3, 1.]); laws = rng.dirichlet(np.ones(V)*conc, (V+1, R))
    if rng.random() < .5: laws[rng.integers(0, V+1)] = np.eye(V)[0]            # one deterministic context
    P = laws.mean(1); g = 1-(P**2).sum(-1); trK = 1-(laws**2).sum(-1).mean(1); ok = g > 1e-12
    if not ok.any() or (trK[ok] < 1e-9).any(): continue
    kap = max(1., (g[ok]/trK[ok]).max()); draws = 300; svals = np.linspace(1e-9, 3*kap, 24); tail = {n: np.zeros(len(svals)) for n in worst}
    for _ in range(draws):
        r = rng.integers(0, R, T); q = np.ones(1); w = np.zeros(1); last = np.array([V]); allq = []
        for t in range(T):
            nq = (q[:, None]*laws[last, r[t]]).ravel(); nw = np.repeat(w+g[last], V); pw = np.repeat(w, V); last = np.tile(np.arange(V), len(q)); q, w = nq, nw; allq.append((q, pw, w))
        for j, s in enumerate(svals):                                          # first-passage paths of the accumulated Gini above s
            c = np.sort(np.concatenate([a[(b < s) & (d >= s)] for a, b, d in allq]))[::-1]
            for n in tail: tail[n][j] += c[:n].sum()/draws
    for n in tail:
        bound = np.minimum(1, math.sqrt(n)*np.exp(-svals/(2*kap))); worst_tail = max(worst_tail, (tail[n]-bound).max())
        worst[n] = max(worst[n], float(((tail[n][1:]+tail[n][:-1])/2*np.diff(svals)).sum())/(kap*(2+math.log(n))))
print(f"A. arbitrary rules: largest (tail - bound) = {worst_tail:+.4f} (theory <= 0); largest mean/bound for N = 1, 4, 16 leaves: "+", ".join(f"{worst[n]:.2f}" for n in worst), flush=True)

def logS(a, shape):
    U = np.clip(rng.random(shape)*np.pi, 1e-300, np.pi-1e-15); E = rng.exponential(size=shape)
    return ((1-a)/a)*((a/(1-a))*np.log(np.sin(a*U))+np.log(np.sin((1-a)*U))-(1/(1-a))*np.log(np.sin(U))-np.log(E))
def sm(z): e = np.exp(z-z.max(-1, keepdims=True)); return e/e.sum(-1, keepdims=True)
V, C = 6, 40; lp = np.log(sm(rng.normal(size=(C, V))*rng.uniform(.2, 9, size=(C, 1)))); G = 1-(np.exp(lp)**2).sum(-1); nxt = rng.integers(0, C, (C, V))
print(f"B. contexts: Gini from {G.min():.4f} to {G.max():.3f}, median {np.median(G):.3f}")
def chain(a, M, best):
    c = rng.integers(0, C, M); alive = np.ones(M, bool); mass, last, L = np.zeros(M), np.zeros(M), np.zeros(M)
    for t in range(6000):
        i = np.flatnonzero(alive)
        if len(i) == 0: break
        q = sm(lp[c[i]]/a+logS(a, (len(i), V))); cu = q.cumsum(-1); pick = lambda: np.minimum((cu < rng.random((len(i), 1))).sum(-1), V-1)
        y = pick(); x = q.argmax(-1) if best else pick(); m = x == y; last[i[~m]] = G[c[i[~m]]]; mass[i[m]] += G[c[i[m]]]; L[i[m]] += 1; c[i] = nxt[c[i], y]; alive[i[~m]] = False
    return mass, last, L, int(alive.sum())
for a in (.5, .2, .1):
    m, l, L, u = chain(a, 40000, False); b, _, _, ub = chain(a, 40000, True)
    print(f"   price {1/a:4.0f}: drafter = target, resolved uncertainty {m.mean():.3f} +- {m.std()/200:.3f}, theory {1/a-l.mean():.3f}; best single chain {b.mean():.3f} (theory between {1/a-1:.0f} and {2/a:.0f}); accepted run {L.mean():.1f} tokens; unfinished {u+ub}", flush=True)

mn = 9.
for _ in range(20000):                                                         # finite protocols: message i proposes token x_i and is answered with law W_i
    V, m = int(rng.integers(2, 9)), int(rng.integers(1, 7)); W = rng.dirichlet(np.ones(V)*rng.choice([.1, .5, 2.]), m); w = rng.dirichlet(np.ones(m)); x = rng.integers(0, V, m)
    P = w@W; A = (w*W[np.arange(m), x]).sum(); mn = min(mn, float(.5*np.abs(W-P).sum(-1).max()-(A-P.max())))
print(f"C. no public randomness: min[worst integrity loss - (acceptance - max P)] = {mn:.2e} (theory >= 0) | {time.time()-t0:.0f}s")
