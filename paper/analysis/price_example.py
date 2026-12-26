#!/usr/bin/env python3
"""Fig. 2: price against acceptance for one example law of the next token, one drafted token. No model involved.
  bound      Theorem 2, (ii) and (iii): no exact protocol lies below max(1, g/(1-A^2), g/(g-(A-M)^2))
  ssg        Stable-Split Gumbel with an ideal drafter (it proposes the most likely token given the public part):
             A = E max P_S by Monte Carlo (4 million draws per price), price 1/alpha
  standard   the standard accept/reject test with random drafters q: exact acceptance sum min(P, q), exact price in the worst
             direction (as in check_theorem2.py) and price averaged over directions (trace of the Fisher information over its
             value for ordinary samples)
  one_draw   one nested draw of the noise in which the second token is written, chosen close to the average: law of the next token given the public part
  copula     price of the Gaussian-copula rule at the collision probability of SSG (function of copula_price.py)
usage: price_example.py <out json>            NumPy and SciPy"""
import importlib.util, json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); out = sys.argv[1]; sys.argv = [sys.argv[0], "1"]
src = open(os.path.join(HERE, "check_theorem2.py")).read().split("tot = 0; low = {}")[0]; exec(compile(src, "check_theorem2.py", "exec"))      # softmax, std_rows, proto, price
P = np.array([0.50, 0.25, 0.15, 0.10]); th = np.log(P); g = 1 - (P * P).sum(); M = P.max(); rng = np.random.default_rng(231)
def logS(a, shape, rng):                                                    # positive alpha-stable, E exp(-uS) = exp(-u^a)
    U = np.clip(rng.random(shape) * np.pi, 1e-300, np.pi - 1e-15); E = rng.exponential(size=shape)
    return ((1 - a) / a) * ((a / (1 - a)) * np.log(np.sin(a * U)) + np.log(np.sin((1 - a) * U)) - (1 / (1 - a)) * np.log(np.sin(U)) - np.log(E))
floor = lambda A: np.maximum(1.0, np.maximum(g / (1 - A ** 2), np.where(A > M, g / np.maximum(g - (A - M) ** 2, 1e-12), 1.0)))
# ---- SSG with an ideal drafter
r2 = np.random.default_rng(2024); ssg = [[M, 1.0]]
for kap in np.unique(np.concatenate([np.geomspace(1.02, 200, 45), [2.0, 5.0, 10.0]])):
    tot = 0.0
    for _ in range(8): z = kap * th + logS(1 / kap, (500000, 4), r2); z -= z.max(1, keepdims=True); tot += float((1 / np.exp(z).sum(1)).mean())
    ssg.append([tot / 8, float(kap)])
s = np.array(ssg); at_price = {k: float(s[np.argmin(np.abs(s[:, 1] - k)), 0]) for k in (2, 5, 10)}
# ---- the standard test with random drafters (same drafters as in v2.3)
_ = rng.random(1); rng = np.random.default_rng(232); std = []
while len(std) < 1200:
    q = softmax(th + rng.normal(0, 10 ** rng.uniform(-2.2, 0.4), 4))
    if np.abs(P - q).min() < 1e-6: continue
    std.append([float(np.minimum(P, q).sum()), price("std", th, {"q": q}, h=1e-7)])
std = np.array(std); ssg_at = np.exp(np.interp(std[:, 0], s[:, 0], np.log(s[:, 1])))
# ---- one nested draw for the illustration: the public part at a higher price contains the public part at a lower one. Among 200,000 draws, keep those in which the
# second token is written and is the best guess at prices 2 and 5 (the most frequent case), and take the draw whose best guesses are the closest to the averages above
rowmax = lambda z: (lambda e: e / e.sum(1, keepdims=True))(np.exp(z - z.max(1, keepdims=True)))      # softmax of every row
r3 = np.random.default_rng(5); m = 200000; pub2 = 0.5 * logS(0.5, (m, 4), r3); pub5 = pub2 + 0.5 * 0.4 * logS(0.4, (m, 4), r3); law2, law5 = rowmax((th + pub2) / 0.5), rowmax((th + pub5) / 0.2)
y = (th + pub5 + 0.2 * r3.gumbel(size=(m, 4))).argmax(1); right = {"2": float((law2.argmax(1) == y).mean()), "5": float((law5.argmax(1) == y).mean())}
ok = np.flatnonzero((y == 1) & (law2.argmax(1) == 1) & (law5.argmax(1) == 1)); j = ok[np.argmin(np.abs(law2[ok].max(1) - at_price[2]) + np.abs(law5[ok].max(1) - at_price[5]))]
laws = {"1": P.tolist(), "2": law2[j].tolist(), "5": law5[j].tolist(), "inf": np.eye(4)[1].tolist()}
# ---- the copula rule at equal collision probability
spec = importlib.util.spec_from_file_location("copula_price", os.path.join(HERE, "copula_price.py")); cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp); r4 = np.random.default_rng(77); cop = {}
for k, lo, hi in ((2, .86, .89), (5, .978, .987)):
    zc = r4.standard_normal((24000, 4)); tgt = 1 - g / k
    for _ in range(11):
        r = .5 * (lo + hi); lo, hi = (r, hi) if cp.stats(r, zc)[1].mean() < tgt else (lo, r)
    r = .5 * (lo + hi); I_, c2, mx = cp.stats(r, r4.standard_normal((90000, 4))); w = cp.price(I_.mean(0)); cop[str(k)] = {"weight": float(r), "price": float(w[-1] / (g / (1 - c2.mean())) * k), "acceptance": float(mx.mean())}
res = {"P": P.tolist(), "ceiling": M, "gini": g, "ssg": s.T.tolist(), "ssg_acceptance": at_price, "standard": std.T.tolist(), "one_draw": laws, "best_guess_right_nested": right, "copula": cop,
       "max_ratio_to_floor": float((s[:, 1] / floor(s[:, 0])).max()), "share_standard_above": float((std[:, 1] > ssg_at).mean()), "median_ratio": float(np.median(std[:, 1] / ssg_at))}
A = np.concatenate([np.linspace(M, 0.999, 400), 1 - np.geomspace(1e-3, 1e-5, 50)]); res["bound"] = [A.tolist(), floor(A).tolist()]
json.dump(res, open(out, "w"))
print(f"law {P.tolist()}, ceiling {M}, Gini index {g:.4f}; acceptance of an ideal drafter at prices 2, 5, 10: {at_price}")
print(f"SSG over the floor: largest ratio {res['max_ratio_to_floor']:.3f} (at price {s[np.argmax(s[:, 1] / floor(s[:, 0])), 1]:.0f}); values at prices above 20:", np.round((s[:, 1] / floor(s[:, 0]))[s[:, 1] > 20], 3).tolist())
print(f"standard test: {len(std)} random drafters, {100 * res['share_standard_above']:.1f}% above SSG at the same acceptance, median ratio {res['median_ratio']:.2f}, smallest price over the floor {(std[:, 1] / floor(std[:, 0])).min():.3f}")
print("one draw, close to the average:", {k: np.round(v, 3).tolist() for k, v in laws.items()}, "| best guess right in the 200,000 nested draws:", right); print("copula at the collision probability of SSG:", cop)
