#!/usr/bin/env python3
"""Numerical check of Theorem 4(c) of the article: the exact exchange rate for whole responses and for an adaptive user. NumPy only.
Two toy models whose next-token law depends on the last token (5 tokens). Transcripts are drawn under the first model.
1. Fixed prompt, 4 generated tokens: mean log-likelihood ratio of (all S, all Y) against KL(texts)/alpha, enumerated exactly.
2. Adaptive user: the next prompt depends on the public draw and on the output of the round before; the mean ratio is compared
   with 1/alpha times the mean of the ordinary divergences in the contexts that were visited."""
import itertools, math, numpy as np
rng = np.random.default_rng(20261223); V, T, M = 5, 4, 400000
lsm = lambda z: (lambda m: z-m-np.log(np.exp(z-m).sum(-1, keepdims=True)))(z.max(-1, keepdims=True))
def logS(a, shape):
    U = np.clip(rng.random(shape)*np.pi, 1e-300, np.pi-1e-15); E = rng.exponential(size=shape)
    return ((1-a)/a)*((a/(1-a))*np.log(np.sin(a*U))+np.log(np.sin((1-a)*U))-(1/(1-a))*np.log(np.sin(U))-np.log(E))
A = lsm(rng.normal(size=(V, V))*1.5); B = lsm(A+rng.normal(size=(V, V))*.35); D = (np.exp(A)*(A-B)).sum(-1)      # contexts = last token
exact = 0.
for y in itertools.product(range(V), repeat=T):
    c, la, lb = 0, 0., 0.
    for v in y: la += A[c, v]; lb += B[c, v]; c = v
    exact += math.exp(la)*(la-lb)
def draw(c, a):
    W = logS(a, (len(c), V)); p, q = lsm(A[c]/a+W), lsm(B[c]/a+W); y = np.minimum((np.exp(p).cumsum(-1) < rng.random((len(c), 1))).sum(-1), V-1); i = np.arange(len(c)); return W, y, p[i, y]-q[i, y]
for a in (.5, .2):
    c = np.zeros(M, int); r = np.zeros(M)
    for t in range(T): _, c, d = draw(c, a); r += d
    print(f"fixed prompt,  alpha={a}: transcripts {r.mean():.4f} +- {r.std()/M**.5:.4f} | KL(texts)/alpha = {exact/a:.4f} | z = {(r.mean()-exact/a)/(r.std()/M**.5):+.2f}")
    c = np.zeros(M, int); r = np.zeros(M); s = np.zeros(M)
    for t in range(T): s += D[c]/a; W, y, d = draw(c, a); r += d; c = np.where(W.argmax(-1) == y, D.argmax(), (W.argmax(-1)+y) % V)
    e = r-s; print(f"adaptive user, alpha={a}: transcripts {r.mean():.4f} | mean of visited divergences / alpha = {s.mean():.4f} | difference {e.mean():+.4f} +- {e.std()/M**.5:.4f}")
