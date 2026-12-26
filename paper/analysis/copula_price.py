#!/usr/bin/env python3
"""Price of the Gaussian-copula rule of AutoMark and TextSeal2 at the collision probability of SSG, for the law of Fig. 2.
Public uniforms U, private Gaussians eta: U~ = Phi(rho Phi^-1(U) + sqrt(1-rho^2) eta), token = argmax theta - log(-log U~).
Given U, the law of the token and its gradient are one-dimensional integrals (trapezoid rule); the average over U is Monte Carlo.
The price is the largest generalized eigenvalue of (mean Fisher information, covariance of P). Needs numpy and scipy."""
import numpy as np
from scipy.special import ndtr, ndtri_exp
from scipy.linalg import eigh
L2 = np.log(2*np.pi); P = np.array([.5, .25, .15, .1]); th = np.log(P); g = 1-(P**2).sum(); V = 4
def H(t):
    e = np.exp(-t); h = np.empty_like(t); b = e < .5; h[~b] = ndtri_exp(-e[~b]); h[b] = -ndtri_exp(np.log(-np.expm1(-e[b])))
    return h, -t-e+.5*h*h+.5*L2
def stats(rho, z, ds=.03, lo=-3.8, hi=26., batch=4000):
    sig = np.sqrt(1-rho*rho); s = np.arange(lo, hi, ds); hv = [H(s-t) for t in th]; h = np.array([x[0] for x in hv]); lh = np.array([x[1] for x in hv]); I, c2, mx = [], [], []
    for k in range(0, len(z), batch):
        m = rho*z[k:k+batch]; x = (h[None]-m[:, :, None])/sig; F = ndtr(x); f = np.exp(-.5*x*x-.5*L2+lh[None])/sig; p = np.empty((len(m), V)); J = np.zeros((len(m), V, V))
        for y in range(V):
            o = [v for v in range(V) if v != y]; p[:, y] = (f[:, y]*np.prod(F[:, o], axis=1)).sum(-1)*ds
            for v in o:
                if v > y: J[:, y, v] = J[:, v, y] = -(f[:, y]*f[:, v]*np.prod(F[:, [w for w in o if w != v]], axis=1)).sum(-1)*ds
        for y in range(V): J[:, y, y] = -J[:, y].sum(-1)
        I.append(np.einsum('byi,byj->bij', J/np.maximum(p, 1e-300)[:, :, None], J)); c2.append((p**2).sum(1)); mx.append(p.max(1))
    return np.concatenate(I), np.concatenate(c2), np.concatenate(mx)
def price(I):
    S = np.diag(P)-np.outer(P, P); Q = np.linalg.qr(np.concatenate([np.ones((V, 1)), np.eye(V)[:, :V-1]], 1))[0][:, 1:]; return eigh(Q.T@I@Q, Q.T@S@Q, eigvals_only=True)
if __name__ == "__main__":
    rng = np.random.default_rng(77)
    for k, lo, hi in ((2, .86, .89), (5, .978, .987)):
        zc = rng.standard_normal((24000, 4)); tgt = 1-g/k
        for _ in range(11):
            r = .5*(lo+hi); lo, hi = (r, hi) if stats(r, zc)[1].mean() < tgt else (lo, r)
        r = .5*(lo+hi); I, c2, mx = stats(r, rng.standard_normal((90000, 4))); w = price(I.mean(0)); eq = g/(1-c2.mean())
        print("SSG at price %d: copula weight %.4f, price of the copula at the same collision probability %.2f" % (k, r, w[-1]/eq*k))
