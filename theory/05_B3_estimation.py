"""05: B3 numerics. Median |error| of a logit-gap estimate after m rounds of model V1 (fixed context, fresh r),
for private sampling, Gumbel (direct pairwise bracket and longest-path closure), and SSG_alpha (conditional-logit MLE)."""
import numpy as np
from common import *
rng = np.random.default_rng(5)
CHECK = [300, 1000, 3000, 10000, 30000]
REPS = 40

def closure(D):
    D = D.copy(); n = len(D)
    for c in range(n):
        D = np.maximum(D, D[:, [c]] + D[[c], :])
    return D

def est_private(Y, k, j, n):
    out = []
    for m in CHECK:
        c = np.bincount(Y[:m], minlength=n)
        out.append(np.log((c[k]+.5)/(c[j]+.5)))
    return out

def est_gumbel(G, Y, k, j, n):
    D = np.full((n, n), -np.inf); np.fill_diagonal(D, 0.0)
    prev = 0; out_c, out_d = [], []
    for m in CHECK:
        Gc, Yc = G[prev:m], Y[prev:m]
        for y in np.unique(Yc):
            rows = Gc[Yc == y]
            D[y] = np.maximum(D[y], np.max(rows - rows[:, [y]], 0))   # theta_y - theta_i >= G_i - G_y
        prev = m
        Dc = closure(D)
        for DD, out in ((Dc, out_c), (D, out_d)):
            lo, hi = DD[k, j], -DD[j, k]
            out.append(0.5*(lo+hi) if np.isfinite(lo) and np.isfinite(hi) else (lo if np.isfinite(lo) else (hi if np.isfinite(hi) else 0.0)))
    return out_c, out_d

def est_ssg(W, Y, k, j, n, a):
    """conditional-logit MLE of phi = theta/alpha (gauge phi_0 = 0), damped Newton with backtracking."""
    out = []; phi = None
    for m in CHECK:
        Wm, Ym = W[:m], Y[:m]; cnt = np.bincount(Ym, minlength=n)
        if phi is None:
            phi = np.log((cnt+0.5)/m)/a; phi -= phi[0]
        def ll(f):
            X = f[None] + Wm; mx = X.max(1)
            return f@cnt - np.sum(mx + np.log(np.exp(X-mx[:, None]).sum(1))) - 1e-8*f@f
        for it in range(100):
            R = softmax_rows(phi[None] + Wm)
            g = cnt - R.sum(0) - 2e-8*phi
            H = np.diag(R.sum(0)) - R.T@R + 2e-8*np.eye(n)
            step = np.zeros(n); step[1:] = np.linalg.solve(H[1:, 1:], g[1:])
            f0, t = ll(phi), 1.0
            while ll(phi + t*step) < f0 + 1e-4*t*(g@step) and t > 1e-12:
                t *= 0.5
            phi = phi + t*step
            if np.max(np.abs(t*step)) < 1e-9: break
        out.append(a*(phi[k]-phi[j]))   # phi = theta/alpha up to a constant
    return out

configs = [("peaked12 (p0=0.8)", peaked(12, 0.8), [(0, 3), (2, 6)]),
           ("uniform12", np.ones(12)/12, [(0, 5)]),
           ("Zipf12", zipf(12), [(0, 3), (2, 6)])]
mmax = CHECK[-1]
for name, P, gaps in configs:
    n = len(P); th = np.log(P)
    print(f"\n### {name}: p = {np.round(P, 4).tolist()}")
    errs = {}
    for rep in range(REPS):
        E = rng.exponential(size=(mmax, n)); Yg = np.argmin(E/P, 1); G = -np.log(E)
        Yp = rng.choice(n, size=mmax, p=P)
        ssg = {}
        for a in (0.2, 0.05):
            W = log_stable(a, (mmax, n), rng); R = ssg_rows(P, a, W)
            u = rng.random(mmax)[:, None]; Ys = (R.cumsum(1) < u).sum(1); Ys = np.minimum(Ys, n-1)
            ssg[a] = (W, Ys)
        for (k, j) in gaps:
            g = th[k]-th[j]
            res = {"private": est_private(Yp, k, j, n)}
            res["Gumbel closure"], res["Gumbel direct"] = est_gumbel(G, Yg, k, j, n)
            for a in (0.2, 0.05):
                res[f"SSG a={a}"] = est_ssg(ssg[a][0], ssg[a][1], k, j, n, a)
            for s, v in res.items():
                errs.setdefault((k, j, s), []).append(np.abs(np.array(v)-g))
    for (k, j, s), v in errs.items():
        med = np.median(np.array(v), 0)
        slope = np.polyfit(np.log(CHECK[1:]), np.log(med[1:]), 1)[0]
        pk, pj = P[k], P[j]
        if s == "private":
            norm = med*np.sqrt(np.array(CHECK)/(1/pk+1/pj)); nl = "err*sqrt(m/(1/pk+1/pj))"
        elif s.startswith("SSG"):
            a = float(s.split("=")[1]); norm = med*np.sqrt(np.array(CHECK)/(a*(1/pk+1/pj))); nl = "err*sqrt(m/(a(1/pk+1/pj)))"
        else:
            mc = min(pk*(1-pk), pj*(1-pj)); norm = med*np.array(CHECK)*mc; nl = "err*m*min(pk(1-pk),pj(1-pj))"
        print(f"gap ({k},{j}) {s:15s} median|err| at m={CHECK}: " + " ".join(f"{x:.2e}" for x in med)
              + f"  slope(m>=1000)={slope:+.2f}  {nl}: " + " ".join(f"{x:.2f}" for x in norm))
