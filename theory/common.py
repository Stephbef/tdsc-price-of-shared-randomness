"""Shared helpers for the TDSC N1 theory report. numpy only (scipy optional)."""
import numpy as np

def zipf(n, a=1.1):
    w = 1.0/np.arange(1, n+1)**a
    return w/w.sum()

def peaked(n, top=0.9, a=1.1):
    """Mass `top` on token 0, Zipf(a) tail on the other n-1 tokens."""
    return np.concatenate([[top], zipf(n-1, a)*(1-top)])

def softmax_rows(X):
    X = X - X.max(axis=-1, keepdims=True)
    E = np.exp(X)
    return E/E.sum(axis=-1, keepdims=True)

def logit_pert(P, k, d):
    Q = P.copy(); Q[k] *= np.exp(d); return Q/Q.sum()

def H2(a, b):  # squared Hellinger, H2 = 1 - BC (no factor 1/2 in front of the BC)
    return 1.0 - np.sum(np.sqrt(a*b), axis=-1)

def TV(a, b):
    return 0.5*np.abs(a-b).sum(axis=-1)

def gumbel_A(P, Q):
    """Daliri-Musco-Suresh Th. 3: exact Gumbel agreement."""
    s = 0.0
    for j in range(len(P)):
        if min(P[j], Q[j]) > 0:
            s += 1.0/np.sum(np.maximum(P/P[j], Q/Q[j]))
    return s

def Sigma(P):
    return np.diag(P) - np.outer(P, P)

def log_stable(alpha, size, rng):
    """log of a positive alpha-stable variable with E exp(-s S) = exp(-s^alpha) (Kanter / Chambers-Mallows-Stuck)."""
    if alpha == 1.0:
        return np.zeros(size)
    U = rng.uniform(0.0, np.pi, size); E = rng.exponential(size=size)
    return (np.log(np.sin(alpha*U)) - np.log(np.sin(U))/alpha
            + (1-alpha)/alpha*(np.log(np.sin((1-alpha)*U)) - np.log(E)))

def ssg_rows(P, alpha, logS):
    """SSG_alpha conditional laws P_r(y) proportional to p_y^(1/alpha) S_y; rows indexed by r."""
    with np.errstate(divide="ignore"):
        lp = np.log(P)
    return softmax_rows(lp/alpha + logS)

def pinv_tangent(M, n):
    """Moore-Penrose inverse restricted to the tangent space (orthogonal complement of the all-ones vector)."""
    Pi = np.eye(n) - np.ones((n, n))/n
    return np.linalg.pinv(Pi @ M @ Pi, rcond=1e-12)

def tangent_eigs(M, n):
    Pi = np.eye(n) - np.ones((n, n))/n
    B = np.linalg.svd(Pi)[0][:, :n-1]   # orthonormal basis of the tangent space
    return np.linalg.eigvalsh(B.T @ M @ B)
