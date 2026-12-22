"""01: re-verify identities (I1)-(I5) and reference strategies (E0)-(E4) of 01_PROBLEM_STATEMENT."""
import numpy as np
from common import *
rng = np.random.default_rng(1)

print("== (I1),(I2),(I3),(I5) on random finite CSS (|R|=7, n=5) ==")
worst = dict(I1=0, I2=0, I3=0, I5viol=0)
for trial in range(500):
    n, R = 5, 7
    rho = rng.dirichlet(np.ones(R))
    Pr  = rng.dirichlet(np.ones(n)*0.7, size=R)   # target-side conditional laws
    Ppr = rng.dirichlet(np.ones(n)*0.7, size=R)   # same map at another P'
    Qr  = rng.dirichlet(np.ones(n)*0.7, size=R)   # drafter side (different map)
    P, Pp, Q = rho@Pr, rho@Ppr, rho@Qr
    A = rho@np.sum(Pr*Qr, 1)
    G_cov = rho@np.sum((Pr-P)*(Qr-Q), 1)
    worst["I1"] = max(worst["I1"], abs((A-P@Q) - G_cov))
    # (I2): Hellinger of the joint law of (r,Y)
    J, Jp = rho[:, None]*Pr, rho[:, None]*Ppr
    L_joint = 1 - np.sum(np.sqrt(J*Jp)); L_avg = rho@H2(Pr, Ppr)
    worst["I2"] = max(worst["I2"], abs(L_joint-L_avg))
    # (I3): two independent rounds at a fixed context
    J2, Jp2 = np.kron(J.ravel(), J.ravel()), np.kron(Jp.ravel(), Jp.ravel())
    worst["I3"] = max(worst["I3"], abs(np.sum(np.sqrt(J2*Jp2)) - (1-L_avg)**2))
    # (I5) without symmetry
    V, Vt = rho@np.sum((Pr-P)**2, 1), rho@np.sum((Qr-Q)**2, 1)
    worst["I5viol"] += G_cov > np.sqrt(V*Vt) + 1e-14
print({k: (float(v) if k != "I5viol" else int(v)) for k, v in worst.items()})

print("\n== (I4) Fisher decomposition on the E4 shift strategy (finite differences) ==")
P = rng.dirichlet(np.ones(5)); u = np.array([1, -1, .5, -.5, 0.]); kap = .5; k = 1; h = 1e-6
Pr = lambda R, s: R + s*kap*R.min()*u
v = (logit_pert(P, k, h)-logit_pert(P, k, -h))/(2*h); IP = np.sum(v**2/P); IS = ex = 0
for s in (1, -1):
    a = Pr(P, s); da = (Pr(logit_pert(P, k, h), s)-Pr(logit_pert(P, k, -h), s))/(2*h)
    IS += .5*np.sum(da**2/a); ex += .5*np.sum(a*(da/a - v/P)**2)
print(f"I_S={IS:.10f}  I_P+excess={IP+ex:.10f}  I_P={IP:.10f}")

print("\n== (E0) private: H2/(p_k(1-p_k)d^2/8), d=1e-3 ==")
P = zipf(200)
for k in (0, 10, 199):
    print(f"k={k:3d}  ratio={H2(P, logit_pert(P, k, 1e-3))/(P[k]*(1-P[k])*1e-6/8):.6f}")

print("\n== (E1) Gumbel single-logit: 1-A = TV = closed form (delta>0) ==")
for P, name in [(rng.dirichlet(np.ones(5)), "Dir n=5"), (zipf(200), "Zipf n=200")]:
    for k in (0, len(P)//2):
        for d in (0.5, 0.01):
            Pp = logit_pert(P, k, d); pk = P[k]
            cf = pk*(1-pk)*(np.exp(d)-1)/(1+pk*(np.exp(d)-1))
            print(f"{name:10s} k={k:3d} d={d:.2f}  1-A={1-gumbel_A(P,Pp):.8e}  TV={TV(P,Pp):.8e}  closed={cf:.8e}")
P = rng.dirichlet(np.ones(5)); Pp = logit_pert(P, 2, .5); N = 400000
E = rng.exponential(size=(N, 5))
print(f"Monte Carlo self-disagreement {np.mean(np.argmin(E/P,1)!=np.argmin(E/Pp,1)):.4f} vs 1-A {1-gumbel_A(P,Pp):.4f} (N={N})")

print("\n== Coupling inequality: Gumbel L >= TV on 2000 random pairs ==")
r = [ (1-gumbel_A(P,Q))/TV(P,Q) for P,Q in ((rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(m))) for m in rng.integers(2,8,2000)) ]
print(f"min L/TV={min(r):.6f}  max L/TV={max(r):.6f}")

print("\n== (E3) time-sharing lambda=0.3: gain and leakage are the convex combinations ==")
lam = .3; P = zipf(30); Q = softmax_rows(np.log(P)+0.5*rng.standard_normal(30)); Pp = logit_pert(P, 0, .05)
print(f"G_TS={lam*(gumbel_A(P,Q)-P@Q):.6e}  L_TS={lam*(1-gumbel_A(P,Pp))+(1-lam)*H2(P,Pp):.6e}")

print("\n== (E4) shift strategy: gain formula, and leakage relative to private ==")
for P, name in [(rng.dirichlet(np.ones(5)), "Dir n=5"), (zipf(200), "Zipf n=200")]:
    n = len(P); u = rng.choice([-1., 1.], n); u -= u.mean(); u /= np.abs(u).max(); kap = .5
    Q = rng.dirichlet(np.ones(n))
    Gex = .5*(np.dot(P+kap*P.min()*u, Q+kap*Q.min()*u)+np.dot(P-kap*P.min()*u, Q-kap*Q.min()*u))-P@Q
    print(f"{name}: gain exact={Gex:.4e}  formula={kap**2*P.min()*Q.min()*np.sum(u*u):.4e}")
    for k in (int(P.argmax()), int(P.argmin())):
        for d in (1e-2, 1e-3):
            Pp = logit_pert(P, k, d)
            Ls = .5*(H2(P+kap*P.min()*u, Pp+kap*Pp.min()*u)+H2(P-kap*P.min()*u, Pp-kap*Pp.min()*u))
            print(f"   k={k:3d} d={d:.0e}  L_shift/L_private={Ls/H2(P,Pp):.4f}")
