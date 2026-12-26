#!/usr/bin/env python3
"""Numerical checks of remarks made around the theorems (v2.5). NumPy only, no model involved.
  A  Fig. 2b: share of the random drafters whose standard test has a price above that of SSG at the same acceptance, for the direction in which the observer gains most
     (Definition 1) and averaged over directions, by two averages: the mean of the price over the principal directions, and the ratio of the traces of the two Fisher informations
  B  Theorem 5: the rule that publishes alpha*G and keeps alpha*log S private adds i.i.d. public noise to the logits and is exact, but the law of its token given the public
     part is not a softmax; its collision probability and the price of SSG at that collision probability
  C  Theorem 3: the bound grows with the price, the length of the rounds need not stay in proportion to it: uniform law over 20,000 tokens, chain of 32 tokens, ideal drafter
  D  Corollary 2: at equal acceptance SSG is not optimal for every law: two equally likely tokens, rule p +- delta with delta flat at 1/2
usage: check_statements.py <price_example.json> <out json>"""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); pF, out = sys.argv[1:3]; sys.argv = [sys.argv[0], "1"]
src = open(os.path.join(HERE, "check_theorem2.py")).read().split("tot = 0; low = {}")[0]; exec(compile(src, "check_theorem2.py", "exec"))      # softmax, std_rows, proto, price
OUT = {}; P = np.array([0.50, 0.25, 0.15, 0.10]); th = np.log(P); g = 1 - (P * P).sum()
def logS(a, shape, rng):                                                    # positive alpha-stable, E exp(-uS) = exp(-u^a), as in price_example.py
    U = np.clip(rng.random(shape) * np.pi, 1e-300, np.pi - 1e-15); E = rng.exponential(size=shape)
    return ((1 - a) / a) * ((a / (1 - a)) * np.log(np.sin(a * U)) + np.log(np.sin((1 - a) * U)) - (1 / (1 - a)) * np.log(np.sin(U)) - np.log(E))
# ---- A
def spectrum(q, h=1e-7):                                                    # generalized eigenvalues of (information of (r, y), information of y): the price in each principal direction
    V = 4; law, rows, *_ = proto("std", P, {"q": q}); J = (law[:, None] * rows).ravel(); dJ, dP = np.zeros((V, V * V)), np.zeros((V, V))
    for v in range(V):
        e = np.zeros(V); e[v] = h; Pp, Pm = softmax(th + e), softmax(th - e); dP[v] = (Pp - Pm) / (2 * h); a, b = proto("std", Pp, {"q": q}), proto("std", Pm, {"q": q}); dJ[v] = ((a[0][:, None] * a[1] - b[0][:, None] * b[1]) / (2 * h)).ravel()
    ok = J > 1e-13; IJ = (dJ[:, ok] / J[ok]) @ dJ[:, ok].T; IY = (dP / P) @ dP.T; return IJ, IY
F = json.load(open(pF)); ssg = np.array(F["ssg"]); old = np.array(F["standard"]); rng = np.random.default_rng(232); acc, worst, mean, trace = [], [], [], []
U4 = np.linalg.svd(np.eye(4) - 0.25)[0][:, :3]
while len(acc) < 1200:                                                      # the same drafters as in price_example.py
    q = softmax(th + rng.normal(0, 10 ** rng.uniform(-2.2, 0.4), 4))
    if np.abs(P - q).min() < 1e-6: continue
    IJ, IY = spectrum(q); L = np.linalg.inv(np.linalg.cholesky(U4.T @ IY @ U4)); w = np.linalg.eigvalsh(L @ (U4.T @ IJ @ U4) @ L.T)
    acc.append(float(np.minimum(P, q).sum())); worst.append(float(w[-1])); mean.append(float(w.mean())); trace.append(float(np.trace(IJ) / np.trace(IY)))
acc, worst, mean, trace = map(np.array, (acc, worst, mean, trace)); assert np.allclose(acc, old[0]) and np.allclose(worst, old[1], rtol=1e-6)
at = np.exp(np.interp(acc, ssg[0], np.log(ssg[1]))); OUT["A"] = {"worst": float((worst > at).mean()), "mean": float((mean > at).mean()), "trace": float((trace > at).mean()), "median_ratio_mean": float(np.median(mean / at))}
print(f"A  standard test above SSG at the same acceptance: {100 * OUT['A']['worst']:.1f}% in the worst direction, {100 * OUT['A']['mean']:.1f}% with the price averaged over the principal directions (median ratio {OUT['A']['median_ratio_mean']:.2f}), {100 * OUT['A']['trace']:.1f}% with the ratio of traces")
# ---- B: given lam_v = exp((theta_v + alpha G_v)/alpha) the token is argmax lam_v S_v. For alpha = 1/2, S = 1/(4 Gamma(1/2)); two tokens: P(1|G) = (2/pi) arctan((l1/l2)^(1/2))
rng = np.random.default_rng(11); m = 4000000; G = rng.gumbel(size=(m, 4)); Y = lambda G_, r: (th + 0.5 * G_ + 0.5 * logS(0.5, G_.shape, r)).argmax(1); y1, y2 = Y(G, rng), Y(G, rng)                # two tokens with the same public part
law = np.bincount(y1, minlength=4) / m; col = float((y1 == y2).mean()); OUT["B"] = {"law": law.tolist(), "largest_z": float(np.abs((law - P) / np.sqrt(P * (1 - P) / m)).max()), "collision": col, "ssg_price_at_this_collision": float(g / (1 - col))}
r = 2.0; s = logS(0.5, (2000000, 2), rng); mc = float((2 * np.log(r) + s[:, 0] > s[:, 1]).mean()); OUT["B"].update({"two_tokens": mc, "closed_form": float(2 / np.pi * np.arctan(r)), "softmax": r * r / (r * r + 1)})
print(f"B  mirrored rule at alpha = 1/2: law {np.round(law, 4).tolist()} against {P.tolist()} (largest deviation {OUT['B']['largest_z']:.1f} standard errors); collision {col:.4f}, where SSG has price {OUT['B']['ssg_price_at_this_collision']:.2f}; two tokens: {mc:.4f}, (2/pi) arctan {OUT['B']['closed_form']:.4f}, softmax {OUT['B']['softmax']:.4f}")
# ---- C
rng = np.random.default_rng(12); V, N = 20000, 32; OUT["C"] = {"1": (1 - (1 / V) ** (N + 1)) / (1 - 1 / V)}
for k in (2, 5):
    t = np.mean([(lambda x: 1 / np.exp(x - x.max()).sum())(logS(1 / k, V, rng)) for _ in range(20000)]); OUT["C"][str(k)] = float((1 - t ** (N + 1)) / (1 - t))
print("C  tokens per pass, uniform law over 20,000 tokens, chain of 32, ideal drafter, by price:", {k: round(v, 2) for k, v in OUT["C"].items()})
# ---- D: price of p +- delta at p = 1/2 with delta' = 0 is (1/4)/(1/4 - delta^2)
rng = np.random.default_rng(13); OUT["D"] = {}
for k in (2, 5):
    x = logS(1 / k, (4000000, 2), rng); A = float((1 / (1 + np.exp(-np.abs(x[:, 0] - x[:, 1])))).mean()); OUT["D"][str(k)] = {"acceptance": A, "price_other_rule": 0.25 / (0.25 - (A - 0.5) ** 2)}
print("D  two equally likely tokens, price of the other rule at the acceptance of SSG:", {k: (round(v["acceptance"], 3), round(v["price_other_rule"], 2)) for k, v in OUT["D"].items()})
json.dump(OUT, open(out, "w"), indent=1)
