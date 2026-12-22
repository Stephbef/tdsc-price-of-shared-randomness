"""06: Target D. D1: a lying drafter in Leviathan-style verification with a reported scalar q_hat(x).
D2: what DSSD and Daliri et al.'s Protocol 4 reveal. D4a: chosen r => binary search. D4b: chosen seed, public PRG
modelled as a random oracle => grinding."""
import numpy as np
from common import *
rng = np.random.default_rng(6)

print("== D1: target accepts x w.p. min(1, p(x)/q_hat(x)); drafter drafts x ~ mu and reports q_hat(x)=1e-12 ==")
P = peaked(100); N = 400000
for mu_name, mu in [("point mass on least likely token", np.eye(100)[99]), ("uniform", np.ones(100)/100), ("reverse-Zipf", zipf(100)[::-1])]:
    x = rng.choice(100, size=N, p=mu)
    acc = rng.random(N) < np.minimum(1, P[x]/1e-12)
    print(f"  mu = {mu_name:32s} acceptance rate = {acc.mean():.6f}  TV(output law, mu) = {TV(np.bincount(x[acc], minlength=100)/acc.sum(), mu):.4f}  (MC noise ~1e-2 for uniform-type mu)")
Qd = zipf(100); x = rng.choice(100, size=N, p=Qd); acc = rng.random(N) < np.minimum(1, P[x]/Qd[x])
res = np.maximum(P-Qd, 0); res /= res.sum(); y = np.where(acc, x, rng.choice(100, size=N, p=res))
print(f"  honest control (q_hat = Q): TV(output, P) = {TV(np.bincount(y, minlength=100)/N, P):.4f}")

print("\n== D2a: DSSD - one rejection reveals the full target distribution; drafter forces rejection ==")
x = 99   # least likely token, reported q_hat(x)=1
print(f"  reject probability with q_hat(x)=1 on token {x}: 1 - p(x) = {1-P[x]:.6f}; expected rounds to obtain P exactly = {1/(1-P[x]):.6f}")

print("\n== D2b: Daliri et al. Protocol 4 with an always-rejecting Alice (drafter); Bob (target) has distribution T ==")
T = peaked(1000); cdf = np.concatenate([[0], np.cumsum(T)])
for K in (10, 100, 1000, 10000):
    known = np.zeros(1001, bool); known[0] = known[-1] = True
    for rep in range(1):
        u = rng.random(K); jj = np.searchsorted(cdf, u, side="right")   # index j (1-based) with cdf[j-1] <= u < cdf[j]
        known[jj-1] = True                                         # Bob reveals (j, cdf[j-1])
    exact = known[:-1] & known[1:]                                   # p_j = cdf[j]-cdf[j-1] known exactly
    print(f"  K={K:6d} inner iterations: tokens with exactly revealed probability = {exact.sum():4d}, their total mass = {T[exact].sum():.4f}")

print("\n== D4a: adversary sets r (Gumbel uniforms): binary search on g = theta_k - theta_j ==")
P = zipf(1000); th = np.log(P)
for (k, j) in [(0, 1), (3, 500)]:
    g = th[k]-th[j]; lo, hi = -40.0, 40.0; rounds = 0
    while hi-lo > 2e-6:
        c = 0.5*(lo+hi)
        # choose E_k, E_j with log(E_k/E_j) = c; all other u_i = 0 (E_i = +inf): output is k iff E_k/p_k < E_j/p_j
        Ek, Ej = np.exp(c/2), np.exp(-c/2)
        out_k = Ek/P[k] < Ej/P[j]
        lo, hi = (c, hi) if out_k else (lo, c)
        rounds += 1
    print(f"  gap ({k},{j}): rounds={rounds}  (log2(80/2e-6)={np.log2(80/2e-6):.1f})  |estimate-g|={abs(0.5*(lo+hi)-g):.1e}")

print("\n== D4b: adversary supplies a seed, r = PRG(seed) modelled as a random oracle; warm start |theta_hat-theta|<=0.5 ==")
P = peaked(50, 0.8); th = np.log(P); n = len(P)
for (k, j) in [(0, 3), (2, 7)]:
    g = th[k]-th[j]; th_hat = th + rng.uniform(-0.5, 0.5, n)
    lo, hi = th_hat[k]-th_hat[j]-1, th_hat[k]-th_hat[j]+1
    rounds = seeds = 0; eps = 1e-3
    others = np.array([i for i in range(n) if i not in (k, j)])
    while hi-lo > 2*eps:
        w = hi-lo; a, b = lo+w/4, hi-w/4
        while True:
            E = rng.exponential(size=(20000, n)); seeds += 20000
            c = np.log(E[:, k]/E[:, j])
            ok = (c > a) & (c < b)
            ok &= np.all(E[:, others] > E[:, [k]]*np.exp(th_hat[others]-th_hat[k]+1), 1)
            ok &= np.all(E[:, others] > E[:, [j]]*np.exp(th_hat[others]-th_hat[j]+1), 1)
            if ok.any():
                i = np.flatnonzero(ok)[0]; seeds -= 20000-(i+1); break
        e = E[i]; Y = int(np.argmin(e/P)); assert Y in (k, j)
        lo, hi = (c[i], hi) if Y == k else (lo, c[i])
        rounds += 1
    pk, pj = P[k], P[j]
    print(f"  gap ({k},{j}) p_k={pk:.4f} p_j={pj:.4f}: online rounds={rounds}, offline seed evaluations={seeds:.3e}, "
          f"|err|={abs(0.5*(lo+hi)-g):.1e};  1/(p_k p_j eps)={1/(pk*pj*eps):.2e}")
