#!/usr/bin/env python3
"""Numerical check of Proposition 1: Algorithm 1 as printed (one public part per position, sent at the start), run with four drafters, gives texts with the law of the target.
Small dependent target (three tokens, responses of four tokens, 81 texts), price 5. For each drafter: chi-square statistic of the 81 text frequencies against the exact law of the
target, and the joint statistic between the text and the sign of the public part of the last position, whose law must not depend on the drafter either. NumPy only.
usage: check_proposition1.py"""
import itertools, numpy as np
rng = np.random.default_rng(404); V, n, a, reps = 3, 4, 0.2, 60000
def logS(shape):                                                            # positive alpha-stable, E exp(-uS) = exp(-u^a)
    U = np.clip(rng.random(shape) * np.pi, 1e-300, np.pi - 1e-15); E = rng.exponential(size=shape)
    return ((1 - a) / a) * ((a / (1 - a)) * np.log(np.sin(a * U)) + np.log(np.sin((1 - a) * U)) - (1 / (1 - a)) * np.log(np.sin(U)) - np.log(E))
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
theta = rng.normal(0, 1.2, (V + 1, V)); P = softmax(theta)                  # row V: law of the first token; row y: law after token y
texts = list(itertools.product(range(V), repeat=n)); index = {x: i for i, x in enumerate(texts)}
exact = np.array([np.prod([P[x[i - 1] if i else V][x[i]] for i in range(n)]) for x in texts]); assert abs(exact.sum() - 1) < 1e-12
def path(Q, t, last, L):                                                    # most probable next token given the public part, repeated L times
    x = ()
    for i in range(t, min(n, t + L)): last = int(Q[i][last].argmax()); x += (last,)
    return x
def d_none(Q, t, last): return set()
def d_chain(Q, t, last): x = path(Q, t, last, 4); return {x[:i + 1] for i in range(len(x))}
def d_wide(Q, t, last): return {(y,) for y in range(V)}
def d_moody(Q, t, last): return d_chain(Q, t, last) if Q[t][last].max() > 0.8 else (d_wide(Q, t, last) if t % 2 else set())
base = None
for name, drafter in (("no draft", d_none), ("most probable chain", d_chain), ("every next token", d_wide), ("mixed", d_moody)):
    c = np.zeros(len(texts)); joint = np.zeros((len(texts), 2)); rounds = 0
    for _ in range(reps):
        S = logS((n, V)); Q = softmax(theta[None] / a + S[:, None, :]); x = (); t = 0                      # Q[t][last]: law of token t given the public part and the last token
        U = rng.random(n)                                                  # private coins of the provider
        while t < n:
            T = drafter(Q, t, x[-1] if x else V); rounds += 1; u = ()
            while True:
                y = int(min(V - 1, np.searchsorted(np.cumsum(Q[t][x[-1] if x else V]), U[t]))); x += (y,); u += (y,); t += 1
                if u not in T or t >= n: break
        c[index[x]] += 1; joint[index[x], int(S[n - 1, 0] > S[n - 1, 1])] += 1
    chi = float(((c - reps * exact) ** 2 / (reps * exact)).sum()); dof = len(texts) - 1; f = joint / reps
    if base is None: base = f; z2 = float("nan")
    else: v = (f + base) / reps; k = v > 0; s = float(((f - base)[k] ** 2 / v[k]).sum()); m = int(k.sum()) - 1; z2 = (s - m) / np.sqrt(2 * m)
    print("drafter: %-20s tokens per round %.2f | texts against the law of the target: chi-square %.1f for %d degrees of freedom, z = %+.2f | text and public part against the first drafter: z = %+.2f" % (name, reps * n / rounds, chi, dof, (chi - dof) / np.sqrt(2 * dof), z2))
