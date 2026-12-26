#!/usr/bin/env python3
"""Numerical check of Theorem 3 for whole responses: a random dependent target (the law of the next token depends on the two last tokens), SSG with one public part per
position, and drafters that know the target and all the public parts from the start. The first drafter sends at each round the N most probable continuations given the public
parts; the second one wastes a round (empty tree) when the coming positions look hard, to move the starts of the rounds. NumPy only, no model involved.
prints the left side of the theorem over its bound; the bound holds if every ratio is at most 1.   usage: check_theorem3_responses.py"""
import heapq, math, numpy as np
rng = np.random.default_rng(303); V, n = 6, 40
def logS(a, shape):
    if a == 1: return np.zeros(shape)
    U = np.clip(rng.random(shape) * np.pi, 1e-300, np.pi - 1e-15); E = rng.exponential(size=shape)
    return ((1 - a) / a) * ((a / (1 - a)) * np.log(np.sin(a * U)) + np.log(np.sin((1 - a) * U)) - (1 / (1 - a)) * np.log(np.sin(U)) - np.log(E))
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
def tree(Q, t, c, N):                                                        # the N nodes of largest probability from position t and context c; Q[t][c] is the law given the public part
    heap = [(-float(p), (y,)) for y, p in enumerate(Q[t][c])]; heapq.heapify(heap); out = set()
    while heap and len(out) < N:
        w, x = heapq.heappop(heap); out.add(x)
        if t + len(x) < n:
            a = (c[-1], x[-1]) if len(x) == 1 else x[-2:]
            for y, p in enumerate(Q[t + len(x)][a]): heapq.heappush(heap, (w * float(p), x + (y,)))
    return out
worst = 0
for sharp in (1.0, 2.5):
    theta = rng.normal(0, sharp, (V, V, V)); P = softmax(theta); g = 1 - (P ** 2).sum(-1)
    for kap in (1, 2, 5, 20):
        a = 1 / kap; h = -np.log1p(-g / kap * (1 - 1e-12))
        for N in (1, 4, 16):
            for lazy in (False, True):
                L = R = 0.0; reps = 160
                for _ in range(reps):
                    Q = softmax(theta[None] / a + logS(a, (n, 1, 1, V))); y = [0, 0]; t = 0
                    while t < n:
                        c = (y[-2], y[-1]); T = tree(Q, t, c, N); R += 1
                        if lazy and max(float(Q[t][c].max()), 0) < 0.6: T = set()
                        x = ()
                        while True:
                            c = (y[-2], y[-1]); tok = int(rng.choice(V, p=Q[t][c])); w = h[c]; y.append(tok); t += 1; x += (tok,)
                            if x in T: L += w
                            else: break
                            if t >= n: break
                L /= reps; R /= reps; b = R * (2 + math.log(N) + math.log(n / R)); worst = max(worst, L / b)
                print("logit scale %.1f, price %2d, N = %2d, %s drafter: weight of the accepted tokens %.2f, bound %.2f, ratio %.3f" % (sharp, kap, N, "lazy " if lazy else "ideal", L, b, L / b))
print("largest ratio: %.3f" % worst)
