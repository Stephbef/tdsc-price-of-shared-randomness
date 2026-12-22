"""03: (a) non-asymptotic bound (Theorem B2'): L(P,P') >= (sqrt(tau^2+D^2)-tau)/4, D=||P-P'||_2,
tau = [(1-g_P)s_P + (1-g_P')s_P']/2, s_P = 1-||P||^2, g = normalized self-gain tr C/s.
(b) B4: SSG_alpha vs time-sharing TS_lambda with equal self-gain (lambda = 1-alpha): agreement on drafter pairs,
and leakage on finite single-logit perturbations."""
import numpy as np
from common import *
rng = np.random.default_rng(3)
M = 200000

def bound(P, Pp, gP, gPp):
    sP, sPp = 1-P@P, 1-Pp@Pp
    tau = 0.5*((1-gP)*sP + (1-gPp)*sPp); D = np.linalg.norm(P-Pp)
    return 0.25*(np.sqrt(tau**2+D**2)-tau)

pairs = []
for name, P in [("Dir n=5", rng.dirichlet(np.ones(5))), ("Zipf n=50", zipf(50)), ("peaked n=100", peaked(100))]:
    for k in (0, len(P)-1):
        for d in (0.01, 0.1, 1.0):
            pairs.append((f"{name} k={k} d={d}", P, logit_pert(P, k, d)))
for i in range(10):
    P, Pp = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5)); pairs.append((f"random Dir5 #{i}", P, Pp))

print("== (a) Theorem B2' : min over pairs of L / bound (must be >= 1) ==")
worst = {}
for name, P, Pp in pairs:
    n = len(P)
    L = {"private": (H2(P, Pp), 0, 0), "Gumbel": (1-gumbel_A(P, Pp), 1, 1)}
    for lam in (0.2, 0.8):
        L[f"TS lambda={lam}"] = (lam*(1-gumbel_A(P, Pp))+(1-lam)*H2(P, Pp), lam, lam)
    for a in (0.5, 0.1):
        lS = log_stable(a, (M, n), rng)
        L[f"SSG alpha={a}"] = (np.mean(H2(ssg_rows(P, a, lS), ssg_rows(Pp, a, lS))), 1-a, 1-a)
    u = rng.normal(size=n); u -= u.mean(); u /= np.abs(u).max(); kap = .5
    Rp = lambda R: np.array([R+kap*R.min()*u, R-kap*R.min()*u])
    gE = lambda R: kap**2*R.min()**2*np.sum(u*u)/(1-R@R)
    L["E4 shift"] = (np.mean(H2(Rp(P), Rp(Pp))), gE(P), gE(Pp))
    for s, (l, g1, g2) in L.items():
        r = l/bound(P, Pp, g1, g2)
        if s not in worst or r < worst[s][0]: worst[s] = (r, name)
for s, (r, name) in worst.items():
    print(f"{s:18s} min L/bound = {r:8.3f}   (attained on: {name})")

print("\n== (b) agreement on drafter pairs: SSG_alpha vs TS_(1-alpha) (equal self-agreement) ==")
print("P          sigma  alpha   TV      A_Gumbel  A_SSG    A_TS     A_G-a(1-|Q|^2)  gain_SSG/gain_TS")
cnt = tot = 0; ratios = []
for name, P in [("Zipf50", zipf(50)), ("peaked100", peaked(100))]:
    n = len(P)
    for sig in (0.1, 0.3, 1.0):
        for rep in range(3):
            Q = softmax_rows(np.log(P)+sig*rng.standard_normal(n))
            AG = gumbel_A(P, Q)
            for a in (0.5, 0.2, 0.05):
                lS = log_stable(a, (M, n), rng)
                AS = np.mean(np.sum(ssg_rows(P, a, lS)*ssg_rows(Q, a, lS), 1))
                AT = (1-a)*AG + a*(P@Q)
                gr = (AS-P@Q)/(AT-P@Q); ratios.append(gr); tot += 1; cnt += AS >= AT
                if rep == 0:
                    print(f"{name:10s} {sig:4.1f}  {a:5.2f}  {TV(P,Q):.4f}  {AG:.4f}    {AS:.4f}   {AT:.4f}   {AG-a*(1-Q@Q):.4f}          {gr:.3f}")
print(f"A_SSG >= A_TS on {cnt}/{tot} (pair, alpha) cases; gain ratio SSG/TS: min {min(ratios):.3f}, median {np.median(ratios):.3f}, max {max(ratios):.3f}")

print("\n== (c) finite-delta leakage, single-logit perturbations: SSG_alpha vs TS_(1-alpha) ==")
for name, P in [("Zipf50", zipf(50)), ("peaked100", peaked(100))]:
    n = len(P)
    for a in (0.5, 0.2, 0.05):
        lS = log_stable(a, (M, n), rng); R = ssg_rows(P, a, lS)
        for k in (0, n-1):
            row = []
            for d in (0.003, 0.03, 0.3):
                Pp = logit_pert(P, k, d)
                Ls = np.mean(H2(R, ssg_rows(Pp, a, lS)))
                Lt = (1-a)*(1-gumbel_A(P, Pp)) + a*H2(P, Pp)
                row.append(f"d={d}: L_SSG={Ls:.2e} L_TS={Lt:.2e} ratio={Lt/Ls:7.1f}")
            print(f"{name:9s} alpha={a:4.2f} k={k:3d}  " + " | ".join(row))
