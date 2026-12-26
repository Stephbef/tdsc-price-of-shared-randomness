#!/usr/bin/env python3
"""Numerical check of the sentence after Corollary 2: with an ideal drafter, kappa (1 - E max P_S) / g_P tends to ln 2 as the price kappa grows, for every law P,
so that the price of SSG tends to 2 ln 2 = 1.386 times the floor g_P / (1 - A^2) of Theorem 2(ii). NumPy only, no model involved.
Why: let D be the gap between the two largest values of theta + alpha log S, and f its density at 0. As alpha -> 0, 1 - max P_S = 1/(1 + e^{D/alpha}) up to terms of order
alpha^2 in expectation, so E(1 - max P_S) ~ alpha f ln 2; in the same way E(1 - |P_S|^2) ~ alpha f; Lemma 1 gives E(1 - |P_S|^2) = alpha g_P, hence f = g_P.
usage: check_acceptance_limit.py"""
import numpy as np
rng = np.random.default_rng(11)
def logS(a, shape):                                                         # positive alpha-stable, E exp(-uS) = exp(-u^a)
    U = np.clip(rng.random(shape) * np.pi, 1e-300, np.pi - 1e-15); E = rng.exponential(size=shape)
    return ((1 - a) / a) * ((a / (1 - a)) * np.log(np.sin(a * U)) + np.log(np.sin((1 - a) * U)) - (1 / (1 - a)) * np.log(np.sin(U)) - np.log(E))
print("ln 2 = %.4f, 2 ln 2 = %.4f; four million draws per line; standard errors in brackets" % (np.log(2), 2 * np.log(2)))
for P in ([.5, .25, .15, .1], [.9, .05, .03, .02], [.25] * 4, [.6, .4], [.4] + [.06] * 10):
    P = np.array(P) / np.sum(P); th = np.log(P); g = 1 - (P ** 2).sum()
    for kap in (20, 100):
        x = []; y = []
        for _ in range(10): z = kap * th + logS(1 / kap, (400000, len(P))); z -= z.max(1, keepdims=True); e = np.exp(z); q = e / e.sum(1, keepdims=True); x.append(1 - q.max(1)); y.append(1 - (q ** 2).sum(1))
        x, y = np.concatenate(x), np.concatenate(y); d = x.mean(); s = x.std() / np.sqrt(len(x))
        print("largest probabilities", P[:4].round(3), "price %3d:" % kap, "kappa (1-A)/g = %.4f [%.4f]" % (kap * d / g, kap * s / g), "| kappa (1-E|P_S|^2)/g = %.4f" % (kap * y.mean() / g), "| price over floor = %.4f" % (kap * (1 - (1 - d) ** 2) / g))
