"""08: scope of the frontier (added with v1.5 of the paper; numerical checks of statements, no model data).
(a) Regular rules that are NOT tilt-covariant: the matrix frontier holds strictly, and both scalar
    inflations (trace, worst direction) strictly exceed 1/(1-gamma).
(b) The bound is not uniform over directions: a rule with gamma > 0 whose inflation along one
    direction is exactly 1 (cell of a partition drawn privately, shared noise inside the cell).
(c) Fisher information defined as liminf 8 H^2/t^2 (H^2 = 1 - BC): finite and equal to Sigma/alpha for
    SSG, divergent for the shared Gumbel draw and for time-sharing.
(d) Theorem 2(iv) is two-sided: |A_SSG - A_Gumbel| <= alpha min(sigma_P, sigma_Q).
(e) The six "violations" among the 16,000 Monte-Carlo checks of Theorem 2(iv) in E6a: with 128 draws of S, the
    estimate and its standard error are both near zero when agreement is a rare event (Q gives the target's
    near-certain token a small probability), so the standard error is far too small.
(f) Constants of Theorem 3 (lower and upper bounds, and the factor e^{3 eps} between theta and its neighbours).
Run from theory/: python 08_scope_checks.py > 08_scope_checks.out.txt"""
import numpy as np
from common import *

rng = np.random.default_rng(8)


def Sig(p):
    return np.diag(p) - np.outer(p, p)


def tangent_pinv(M):
    return np.linalg.pinv(M, rcond=1e-12)


def sm(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def report(P, K, I):
    """gamma, trace inflation, worst-direction inflation, min eigenvalue of I - Sigma K^+ Sigma, min direction."""
    S = Sig(P)
    gam = 1 - np.trace(K) / np.trace(S)
    w, U = np.linalg.eigh(S)
    U = U[:, 1:]; w = w[1:]                                     # tangent space (drop the constant direction)
    Sm = U / np.sqrt(w)
    ev = np.linalg.eigvalsh(Sm.T @ I @ Sm)
    F = S @ tangent_pinv(K) @ S
    evF = np.linalg.eigvalsh(Sm.T @ (I - F) @ Sm)
    return gam, np.trace(I) / np.trace(S), ev.max(), ev.min(), evF.min(), evF.max()


print("== (a) P_r = softmax(a_r psi + z_r): lossless for P := E_r P_r, regular, tilt slope depends on r ==")
print("   (directions are read in the logit coordinates of P; exact finite-R computation)")
worst_tr = worst_dir = np.inf
minF = np.inf; maxF = 0
for trial in range(400):
    n = int(rng.integers(3, 7)); R = int(rng.integers(3, 9))
    psi = rng.normal(size=n); a = rng.uniform(0.3, 2.5, size=R); z = rng.normal(size=(R, n)) * rng.uniform(0.3, 2)
    rho = rng.dirichlet(np.ones(R))
    Pr = sm(a[:, None] * psi + z)
    P = rho @ Pr
    Sr = np.array([Sig(p) for p in Pr])
    K = np.einsum("r,rij->ij", rho, Sr)
    J = np.einsum("r,rij->ij", rho * a, Sr)                     # dP = J u for d psi = u
    Iu = np.einsum("r,rij->ij", rho * a**2, Sr)                 # Fisher information in the psi coordinates
    T = tangent_pinv(J) @ Sig(P)                                # logit direction h of P -> psi direction u
    I = T.T @ Iu @ T
    gam, tr, wd, md, f0, f1 = report(P, K, I)
    worst_tr = min(worst_tr, tr * (1 - gam)); worst_dir = min(worst_dir, wd * (1 - gam))
    minF = min(minF, f0); maxF = max(maxF, f1)
print(f"400 random rules: min trace inflation x (1-gamma) = {worst_tr:.6f}, "
      f"min worst-direction inflation x (1-gamma) = {worst_dir:.6f}")
print(f"generalised eigenvalues of I - Sigma K^+ Sigma: min over rules {minF:.2e} (>= 0 up to rounding), max {maxF:.3f}")

print("\n== (a') control: common tilt (a_r = 1), the matrix frontier is attained ==")
mx = 0
for trial in range(200):
    n = int(rng.integers(3, 7)); R = int(rng.integers(3, 9))
    psi = rng.normal(size=n); z = rng.normal(size=(R, n)); rho = rng.dirichlet(np.ones(R))
    Pr = sm(psi + z); P = rho @ Pr; Sr = np.array([Sig(p) for p in Pr]); K = np.einsum("r,rij->ij", rho, Sr)
    T = tangent_pinv(K) @ Sig(P); I = T.T @ K @ T
    mx = max(mx, max(abs(v) for v in report(P, K, I)[4:]))
print(f"max |eigenvalue of I - Sigma K^+ Sigma| = {mx:.1e}")

print("\n== (b) cell drawn privately, shared noise inside the cell: one direction keeps inflation 1 ==")
for name, psiA, psiB, cA in [("P=(.3,.3,.2,.2)", np.zeros(2), np.zeros(2), 0.6), ("peaked", np.array([4., 0, -1]), np.zeros(4), 0.9)]:
    R = 4000; nA, nB = len(psiA), len(psiB)
    # shared logit noise inside each cell; the conditional law of the cell is DEFINED as its average, so the rule is lossless
    prA = sm(psiA + 3 * rng.gumbel(size=(R, nA))); prB = sm(psiB + 3 * rng.gumbel(size=(R, nB)))
    Pr = np.concatenate([cA * prA, (1 - cA) * prB], axis=1); P = Pr.mean(0)
    K = np.mean([Sig(p) for p in Pr], axis=0); gam = 1 - np.trace(K) / np.trace(Sig(P))
    h = np.r_[np.ones(nA), np.zeros(nB)]
    dP = Pr * (h - (Pr @ h)[:, None])                           # exact derivative along h = 1_A: only the cell masses move
    I_h = np.mean((dP**2 / Pr).sum(1)); I_p = h @ Sig(P) @ h
    print(f"{name}: gamma = {gam:.3f}, 1/(1-gamma) = {1/(1-gam):.3f}, inflation along 1_A = {I_h/I_p:.6f}")

print("\n== (c) 8 H^2 / t^2 as t -> 0, single-logit direction, P = Zipf(8) ==")
P = zipf(8); k = 1; S = Sig(P); M = 400000
for t in (0.1, 0.03, 0.01):
    Pp = sm(np.log(P) + t * np.eye(8)[k]); tv = 0.5 * np.abs(P - Pp).sum()
    priv = 1 - np.sqrt(P * Pp).sum()
    row = [f"private {8*priv/t**2/S[k,k]:.3f}"]
    for a in (0.5, 0.2):
        lS = log_stable(a, (M, 8), np.random.default_rng(80))
        A = sm(np.log(P) / a + lS); B = sm(np.log(Pp) / a + lS)
        L = np.mean(1 - np.sqrt(A * B).sum(1))
        row.append(f"SSG a={a}: {8*L/t**2/S[k,k]:.3f} (1/a = {1/a:.0f})")
    row.append(f"Gumbel (L = TV) {8*tv/t**2/S[k,k]:.0f}"); row.append(f"TS 0.8 (L >= 0.8 TV) >= {8*0.8*tv/t**2/S[k,k]:.0f}")
    print(f"t={t}: inflation " + "; ".join(row))

print("\n== (d) |A_SSG - A_Gumbel| <= alpha min(sigma_P, sigma_Q) ==")
def gumbel_agree(P, Q):
    return sum(P[j] * Q[j] / np.maximum(P * Q[j], Q * P[j]).sum() for j in range(len(P)))
mxr = -np.inf; mnr = np.inf
for trial in range(12):
    n = int(rng.integers(3, 30)); P = sm(rng.normal(size=n) * 1.5); Q = sm(np.log(P) + rng.normal(size=n) * rng.choice([0.2, 1.0]))
    Ag = gumbel_agree(P, Q); s = min(1 - P @ P, 1 - Q @ Q)
    for a in (0.5, 0.2, 0.05):
        lS = log_stable(a, (100000, n), rng)
        A = np.mean((sm(np.log(P) / a + lS) * sm(np.log(Q) / a + lS)).sum(1))
        r = (A - Ag) / (a * s); mxr = max(mxr, r); mnr = min(mnr, r)
print(f"36 cases: (A_SSG - A_Gumbel) / (alpha min sigma) in [{mnr:.3f}, {mxr:.3f}]  (must lie in [-1, 1])")

print("\n== (e) 128-draw estimator of A_SSG where the drafter gives the target's near-certain token a small probability ==")
for a, sp, q1 in ((0.2, 0.0031, 0.039), (0.02, 0.0080, 0.153), (0.05, 0.0497, 0.007)):      # as in three of the six cases
    n = 200; P = np.concatenate([[1 - sp / 2], zipf(n - 1) * sp / 2]); Q = np.concatenate([[q1], zipf(n - 1)[::-1] * (1 - q1)])
    bound = gumbel_agree(P, Q) - a * min(1 - P @ P, 1 - Q @ Q); reps = 1500; est = np.empty(reps); se = np.empty(reps)
    for k in range(reps):
        lS = log_stable(a, (128, n), rng); v = (sm(np.log(P) / a + lS) * sm(np.log(Q) / a + lS)).sum(1)
        est[k] = v.mean(); se[k] = v.std(ddof=1) / np.sqrt(128)
    print(f"alpha={a}, sigma_P={sp}, Q(top)={q1}: mean of {reps*128} draws minus bound {est.mean()-bound:+.5f} (se {est.std(ddof=1)/np.sqrt(reps):.5f}); "
          f"single 128-draw estimates more than 4 of their own SE below the bound: {100*np.mean(est < bound - 4*se):.1f}% (0.003% if normal)")

print("\n== (f) constants of Theorem 3 ==")
c0 = np.log(9 / 8) / 4
print(f"ln(9/8)/4 = {c0:.6f} >= 0.0294; -ln(1-0.79) = {-np.log(1-0.79):.4f} <= 2*0.79 = 1.58")
print(f"(i)   (9/8) e^1.5 = {9/8*np.exp(1.5):.4f} <= 5.05;  {c0/5.05:.6f} >= 0.0057")
print(f"(ii)  (e^x - 1)/x <= e^x: 3 e^1.5 = {3*np.exp(1.5):.4f} <= 13.45;  {c0/13.45:.6f} >= 0.0021")
print(f"(iii) 9 e / 8 = {9*np.e/8:.5f};  {c0/(9*np.e/8):.6f} >= 0.0095")
print(f"      Chebyshev: 9/(1/6) = {9*6}; union bound 4 exp(-ln 12) = {4*np.exp(-np.log(12)):.4f} <= 1/3")
worst = 0; Lmax = 0
for trial in range(20000):
    n = int(rng.integers(2, 12)); th = rng.normal(size=n) * rng.uniform(0.2, 4); e = rng.uniform(0.001, 0.5); k, j = rng.choice(n, 2, replace=False)
    P = sm(th)
    for d in (3 * e, -3 * e):
        Pp = sm(th + d * np.eye(n)[k]); worst = max(worst, np.max(np.log(P / Pp)) / (3 * e)); Lmax = max(Lmax, 0.5 * np.abs(P - Pp).sum())
print(f"20,000 random models: largest log(P/P') / (3 eps) = {worst:.6f} (must be <= 1); largest per-round leakage of the full draw = {Lmax:.3f}")
q = np.linspace(1e-6, 1 - 1e-6, 200001); a = np.expm1(1.5); ex = np.exp(1.5) * q / (1 + a * q)
print(f"largest L at eps = 1/2 over P_k: full draw {np.max(q * (1 - q) * a / (1 + q * a)):.4f} = tanh(3/8) = {np.tanh(3/8):.4f}; private "
      f"{np.max(1 - np.sqrt(q * ex) - np.sqrt((1 - q) * (1 - ex))):.4f}; SSG <= e/32 = {np.e/32:.4f}; all <= 0.36 <= 0.79")
for trial in range(300):                                        # exact probability of 'a wins with slack <= x on b'
    n = int(rng.integers(3, 8)); P = rng.dirichlet(np.ones(n)); a, b = rng.choice(n, 2, replace=False); x = rng.uniform(0.01, 1)
    exact = P[a] - P[a] / (1 + P[b] * np.expm1(x)); form = P[a] * P[b] * np.expm1(x) / (1 + P[b] * np.expm1(x))
    assert abs(exact - form) < 1e-12 and form >= P[a] * P[b] * x / np.e
print("slack event: closed form and lower bound P_a P_b x / e hold on 300 random cases")
