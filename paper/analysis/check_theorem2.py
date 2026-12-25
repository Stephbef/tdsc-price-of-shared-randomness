#!/usr/bin/env python3
"""Numerical check of Theorem 2 (price of acceptance) on random small laws. NumPy only, no model involved.

A protocol with a given drafter is a map: target law P -> joint law J[r, y], where r is all that the drafter holds before
the token is written (its law does not depend on P) and y is the token. The price is computed from its definition: the
largest ratio, over directions in logit space, of the Fisher information of (r, y) to that of y alone (the limit of the
ratio of KL divergences of two close models).

Protocols, all exact with the stated drafter:
  std    the standard accept/reject test on one draft x ~ q                                  k = 1, no public randomness
  rrs2   recursive rejection sampling with two independent drafts from q                     k = 2, no public randomness
  match  token matching with nothing shared, k candidates                                    k = 1, 2
  icdf   inverse-CDF sampling whose uniform is published to one part in m (public randomness), best single candidate
  mix    the standard test used with probability w, private sampling otherwise (the drafter knows which)
Checked for each: exactness; (i) price >= g/trK; (ii) price >= g/(1 - A^2/k); (iii) price >= g/(g - (A-M_k)^2/k) when
A > M_k, and then price > 1; (iv) price >= g/H(Y|r); (v) without public randomness some message moves the output law by
at least A - M_k. Also: the closed form q(1-p)/(q-p) for two tokens, and its growth when q approaches P.
usage: check_theorem2.py [number of random draws per protocol]"""
import sys, numpy as np
rng = np.random.default_rng(20261225); NT = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
pos = lambda x: np.maximum(x, 0.0)
def softmax(t): e = np.exp(t - t.max()); return e / e.sum()
def std_rows(P, q):
    """rows[x] = law of the token given the draft x."""
    acc = np.minimum(1.0, P / q); res = pos(P - q); tv = res.sum(); res = res / tv if tv > 0 else P
    return np.diag(acc) + (1 - acc)[:, None] * res[None, :]
def proto(kind, P, par):
    """returns law of r (n,), rows P_r (n, V), candidate sets (list of index arrays), k, public randomness?"""
    V = len(P)
    if kind == "std": return par["q"], std_rows(P, par["q"]), [np.array([x]) for x in range(V)], 1, False
    if kind == "rrs2":
        q = par["q"]; r0 = pos(P - q); tv = r0.sum(); P2 = r0 / tv; a1 = np.minimum(1, P / q); a2 = np.minimum(1, P2 / q); r2 = pos(P2 - q); r2 = r2 / r2.sum()
        law, rows, C = [], [], []
        for x in range(V):
            for z in range(V):
                w = (1 - a1[x]) * (1 - a2[z]) * r2; w = w.copy(); w[x] += a1[x]; w[z] += (1 - a1[x]) * a2[z]
                law.append(q[x] * q[z]); rows.append(w); C.append(np.unique([x, z]))
        return np.array(law), np.array(rows), C, 2, False
    if kind == "match": k = par["k"]; return np.ones(1), P[None, :], [par["C"]], k, False
    if kind == "icdf":
        m = par["m"]; c = np.concatenate([[0], np.cumsum(P)]); lo = np.arange(m)[:, None] / m; hi = lo + 1 / m
        rows = m * pos(np.minimum(hi, c[None, 1:]) - np.maximum(lo, c[None, :-1])); return np.full(m, 1 / m), rows, [np.array([j]) for j in rows.argmax(1)], 1, True
    if kind == "mix":
        w, q = par["w"], par["q"]; b = int(P.argmax())
        return np.concatenate([w * q, [1 - w]]), np.vstack([std_rows(P, q), P[None, :]]), [np.array([x]) for x in range(V)] + [np.array([b])], 1, False
def price(kind, th, par, h=1e-6):
    P = softmax(th); V = len(P); law, rows, *_ = proto(kind, P, par); J = law[:, None] * rows; n = J.size
    dJ, dP = np.zeros((V, n)), np.zeros((V, V))
    for v in range(V):
        e = np.zeros(V); e[v] = h; Pp, Pm = softmax(th + e), softmax(th - e); dP[v] = (Pp - Pm) / (2 * h)
        a, b = proto(kind, Pp, par), proto(kind, Pm, par); dJ[v] = ((a[0][:, None] * a[1] - b[0][:, None] * b[1]) / (2 * h)).ravel()
    j = J.ravel(); ok = j > 1e-13; IJ = (dJ[:, ok] / j[ok]) @ dJ[:, ok].T; IY = (dP / P) @ dP.T
    U = np.linalg.svd(np.eye(V) - 1.0 / V)[0][:, : V - 1]; A, B = U.T @ IJ @ U, U.T @ IY @ U; L = np.linalg.inv(np.linalg.cholesky(B)); return float(np.linalg.eigvalsh(L @ A @ L.T)[-1])
def draw(kind):
    V = int(rng.integers(2, 7)); th = rng.normal(0, rng.uniform(0.3, 2.0), V); P = softmax(th)
    q = softmax(th + rng.normal(0, rng.uniform(0.05, 1.5), V)); par = {"q": q}
    if kind == "match": k = int(rng.integers(1, 3)); k = min(k, V); par = {"k": k, "C": np.argsort(-P)[:k]}
    if kind == "icdf": par = {"m": int(rng.integers(2, 9))}
    if kind == "mix": par["w"] = float(rng.uniform(0.1, 0.9))
    return th, par
tot = 0; low = {}
for kind in ("std", "rrs2", "match", "icdf", "mix"):
    n = above = 0; gap = {"i": [], "ii": [], "iii": [], "iv": [], "v": []}; pr = []; err = 0.0
    while n < NT:
        th, par = draw(kind); P = softmax(th); law, rows, C, k, public = proto(kind, P, par)
        if kind == "rrs2" and (pos(P - par["q"]).sum() < 1e-3): continue
        if kind == "icdf":                                   # stay away from the kinks of the published partition
            c = np.cumsum(P)[:-1] * par["m"]
            if np.abs(c - np.round(c)).min() < 1e-3: continue
            s = np.sort(rows, 1)
            if (s[:, -1] - s[:, -2]).min() < 1e-4: continue
        if kind in ("std", "rrs2", "mix") and np.abs(P - par["q"]).min() < 1e-4: continue
        err = max(err, np.abs(law @ rows - P).max(), np.abs(rows.sum(1) - 1).max())
        kap = price(kind, th, par); g = 1 - (P * P).sum(); trK = float(law @ (1 - (rows * rows).sum(1)))
        A = float(sum(l * r[c].sum() for l, r, c in zip(law, rows, C))); M = np.sort(P)[::-1][:k].sum()
        lr = np.where(rows > 0, np.log(np.where(rows > 0, rows, 1)), 0); H = float(-(law @ (rows * lr).sum(1)))
        tol = 1e-4 * max(1, kap)
        gap["i"].append(kap - g / trK if trK > 1e-9 else np.inf); gap["ii"].append(kap - g / (1 - A * A / k) if A * A / k < 1 - 1e-12 else np.inf); gap["iv"].append(kap - g / H if H > 1e-9 else np.inf)
        if A > M + 1e-9: above += 1; gap["iii"].append(kap - g / (g - (A - M) ** 2 / k)); assert kap > 1 + 1e-9 or kap > 1, (kind, kap)
        if not public: gap["v"].append(max(0.5 * np.abs(r - P).sum() for r in rows) - (A - M))
        assert min(x[-1] for x in gap.values() if x) > -tol, (kind, {a: x[-1] for a, x in gap.items() if x}, kap)
        pr.append(kap); n += 1
    tot += n; low[kind] = {a: (min(x) if x else None) for a, x in gap.items()}
    print(f"{kind:5s} {n} laws | exactness error {err:.1e} | acceptance above the ceiling in {above} | price: median {np.median(pr):.2f}, 95th pct {np.percentile(pr, 95):.1f}, max {max(pr):.0f} | smallest margins "
          + " ".join(f"({a}) {v:+.1e}" if v is not None else f"({a}) n/a" for a, v in low[kind].items()))
print("violations: 0 of", tot)
print("two tokens, closed form q(1-p)/(q-p) against the computed price of the standard test:")
for p, q in ((0.5, 0.6), (0.9, 0.95), (0.9, 0.99), (0.5, 0.51), (0.3, 0.35)):
    P, Q = np.array([p, 1 - p]), np.array([q, 1 - q]); k = price("std", np.log(P), {"q": Q}); trK = float(Q @ (1 - (std_rows(P, Q) ** 2).sum(1)))
    print(f"  p={p} q={q}: closed form {q * (1 - p) / (q - p):.4f}, computed {k:.4f}, bound (i) {2 * p * (1 - p) / trK:.4f}, acceptance {1 - (q - p):.2f}, ceiling {max(p, 1 - p):.2f}")
print("the price of the standard test as the drafter improves (five tokens, q = P tilted by eps):")
th = np.array([1.0, 0.4, 0.0, -0.6, -1.2]); P = softmax(th); d = np.array([0.7, -0.5, 0.3, -0.9, 0.4])
for eps in (1.0, 0.3, 0.1, 0.03, 0.01):
    q = softmax(th + eps * d); A = np.minimum(P, q).sum(); print(f"  eps={eps:<5} acceptance {A:.3f}  price {price('std', th, {'q': q}):8.1f}  bound (ii) {(1 - (P * P).sum()) / (1 - A * A):6.1f}")
# exact rules with the same tr K as SSG: none has a smaller price (Theorem 2(i) with Lemma 1)
print("smallest price*trK/g over the exact protocols above (1 would match SSG):", end=" ")
best = []
for kind in ("std", "rrs2", "icdf", "mix"):
    b = np.inf
    for _ in range(400):
        th, par = draw(kind); P = softmax(th); law, rows, *_ = proto(kind, P, par); t = float(law @ (1 - (rows * rows).sum(1)))
        if kind == "rrs2" and pos(P - par["q"]).sum() < 1e-3: continue
        if kind == "icdf" and np.abs(np.cumsum(P)[:-1] * par["m"] - np.round(np.cumsum(P)[:-1] * par["m"])).min() < 1e-3: continue
        if kind != "icdf" and np.abs(P - par["q"]).min() < 1e-4: continue
        if len(P) > 2 and t > 1e-9: b = min(b, price(kind, th, par) * t / (1 - (P * P).sum()))
    best.append(f"{kind} {b:.3f}")
print(", ".join(best))
