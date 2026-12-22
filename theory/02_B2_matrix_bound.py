"""02: (a) the stable-split Gumbel strategy SSG_alpha: Laplace check of the stable sampler, marginal correctness,
K = alpha*Sigma, C=(1-alpha)*Sigma, self-agreement, Fisher I_S = I_P/alpha.
(b) the matrix lower bound I_S(P) >= Sigma K^+ Sigma (Theorem B2) on exact finite-R strategies:
    discrete public-logit-noise (PLN, predicted equality), E4 shift (strict), mixtures (strict)."""
import numpy as np
from common import *
rng = np.random.default_rng(2)

print("== stable sampler: E exp(-s S) vs exp(-s^alpha) (M=10^6) ==")
for a in (0.8, 0.5, 0.2):
    lS = log_stable(a, 10**6, rng)
    print(f"alpha={a}: " + "  ".join(f"s={s}: MC={np.mean(np.exp(-s*np.exp(lS))):.4f} exact={np.exp(-s**a):.4f}" for s in (0.5, 1, 2)))

print("\n== SSG_alpha: marginal, K, C, self-agreement, Fisher (M=4*10^5 draws of r) ==")
M = 400000
cases = [("Dir n=5", rng.dirichlet(np.ones(5))), ("Zipf n=50", zipf(50)), ("peaked n=100 (p1=0.9)", peaked(100))]
for name, P in cases:
    n = len(P); Sg = Sigma(P)
    for a in (0.8, 0.5, 0.2, 0.05):
        lS = log_stable(a, (M, n), rng); R = ssg_rows(P, a, lS)
        mean_err = np.max(np.abs(R.mean(0)-P))/P.min()
        K = np.diag(R.mean(0)) - (R.T@R)/M
        C = (R.T@R)/M - np.outer(R.mean(0), R.mean(0))
        relK = np.linalg.norm(K-a*Sg)/np.linalg.norm(a*Sg); relC = np.linalg.norm(C-(1-a)*Sg)/np.linalg.norm(Sg)
        selfA = np.mean(np.sum(R*R, 1)); selfA_th = 1-a*(1-P@P)
        k1, k2 = 0, n-1
        IS = [np.mean(R[:, k]*(1-R[:, k]))/a**2 for k in (k1, k2)]
        IPk = [P[k]*(1-P[k]) for k in (k1, k2)]
        print(f"{name:22s} a={a:4.2f}  max|E P_r-P|/min p={mean_err:.3f}  |K-aS|/|aS|={relK:.3f}  |C-(1-a)S|/|S|={relC:.3f}  "
              f"A(P,P) MC={selfA:.4f} th={selfA_th:.4f}  alpha*I_S/I_P: k=0 {a*IS[0]/IPk[0]:.3f}, k=n-1 {a*IS[1]/IPk[1]:.3f}")

def fisher_fd(Pr_of_theta, theta, rho, h=1e-5):
    """Fisher matrix in logit coordinates of the experiment (r,Y), finite R with weights rho."""
    n = len(theta); base = Pr_of_theta(theta); D = []
    for i in range(n):
        e = np.zeros(n); e[i] = h
        D.append((Pr_of_theta(theta+e)-Pr_of_theta(theta-e))/(2*h))
    D = np.array(D)                      # D[i, r, y]
    F = np.einsum('r,iry,jry->ij', rho, D, D/base[None])
    return F, base

def check(name, Pr_of_theta, theta, rho):
    P = softmax_rows(theta[None])[0]; n = len(P); Sg = Sigma(P)
    F, R = fisher_fd(Pr_of_theta, theta, rho)
    mean_err = np.max(np.abs(rho@R - P))
    K = np.diag(P) - np.einsum('r,ry,rz->yz', rho, R, R)
    C = Sg - K
    B = Sg @ pinv_tangent(K, n) @ Sg
    ev = tangent_eigs(F-B, n)
    gam = np.trace(C)/np.trace(Sg)
    # worst-direction inflation: generalized eigenvalue of (F, Sigma) on the tangent space
    Sih = np.real(pinv_tangent(Sg, n)); w, V = np.linalg.eigh(Sg); w = np.where(w > 1e-12, w**-0.5, 0); Sm = V@np.diag(w)@V.T
    infl = np.max(tangent_eigs(Sm@F@Sm, n)) if True else None
    print(f"{name:34s} |E P_r-P|={mean_err:.1e}  min eig(F-B)={ev.min():+.3e}  max eig(F-B)={ev.max():.3e}  "
          f"gamma={gam:.4f}  worst inflation={infl:.4f}  1/(1-gamma)={1/(1-gam):.4f}")

def pln_factory(Z, rho):
    """discrete public logit noise: P_r(theta)=softmax(psi(theta)+Z_r), psi solves sum_r rho_r softmax(psi+Z_r)=softmax(theta)."""
    n = Z.shape[1]
    def psi_of(theta):
        P = softmax_rows(theta[None])[0]; psi = np.log(P).copy()
        for it in range(200):
            R = softmax_rows(psi[None]+Z); g = rho@R - P
            if np.max(np.abs(g)) < 1e-15: break
            Kp = np.diag(rho@R) - np.einsum('r,ry,rz->yz', rho, R, R)
            psi = psi - pinv_tangent(Kp, n)@g
        return psi
    return lambda th: softmax_rows(psi_of(th)[None]+Z)

print("\n== Theorem B2 check on exact finite-R strategies (finite differences, h=1e-5) ==")
for trial in range(3):
    n, Rn = 6, 8
    theta = rng.normal(0, 1.0, n); rho = rng.dirichlet(np.ones(Rn))
    Z = rng.normal(0, [1.0, 1.5, 2.0][trial], (Rn, n))
    pln = pln_factory(Z, rho)
    check(f"PLN (scale {[1.0,1.5,2.0][trial]})  [equality expected]", pln, theta, rho)
    u = rng.normal(size=(Rn, n)); u -= u.mean(1, keepdims=True); u /= np.abs(u).max(1, keepdims=True)
    u -= rho@u     # zero-mean over r (still zero-sum; sup-norm <= 2)
    kap = 0.4
    shift = lambda th, u=u: (lambda P: P[None] + kap/2*P.min()*u)(softmax_rows(th[None])[0])
    check("E4 shift (kappa=0.4)", shift, theta, rho)
    a = 0.6
    mix = lambda th, pln=pln: (1-a)*softmax_rows(th[None]) + a*pln(th)
    check("mixture 0.4*private + 0.6*PLN", mix, theta, rho)
