#!/usr/bin/env python3
"""Fig. 1(D): price against acceptance for one example law of the next token, one drafted token. NumPy only.
  bound      Theorem 2, (ii) and (iii): no exact protocol lies below max(1, g/(1-A^2), g/(g-(A-M)^2))
  ssg        Stable-Split Gumbel with an ideal drafter (it proposes the most likely token given the public part):
             A = E max P_S by Monte Carlo, price 1/alpha
  standard   the standard accept/reject test with random drafters q: exact acceptance sum min(P, q) and exact price,
             from the Fisher information of (draft, token), as in check_theorem2.py
usage: frontier_example.py <out json>"""
import json, sys, importlib.util, os, numpy as np
sys.argv, out = [sys.argv[0], "1"], sys.argv[1]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_theorem2.py")).read().split("tot = 0; low = {}")[0]
exec(compile(src, "check_theorem2.py", "exec"))                                    # softmax, std_rows, proto, price
P = np.array([0.50, 0.25, 0.15, 0.10]); th = np.log(P); g = 1 - (P * P).sum(); M = P.max(); rng = np.random.default_rng(231)
def logS(a, shape):                                                               # positive alpha-stable, E exp(-uS) = exp(-u^a)
    U = np.clip(rng.random(shape) * np.pi, 1e-300, np.pi - 1e-15); E = rng.exponential(size=shape)
    return ((1 - a) / a) * ((a / (1 - a)) * np.log(np.sin(a * U)) + np.log(np.sin((1 - a) * U)) - (1 / (1 - a)) * np.log(np.sin(U)) - np.log(E))
ssg = [[M, 1.0]]
for kap in np.geomspace(1.02, 200, 60):
    z = kap * th + logS(1 / kap, (400000, 4)); z -= z.max(1, keepdims=True); ssg.append([float((1 / np.exp(z).sum(1)).mean()), float(kap)])
A = np.concatenate([np.linspace(M, 0.999, 400), 1 - np.geomspace(1e-3, 1e-5, 50)]); bound = np.maximum(1.0, np.maximum(g / (1 - A ** 2), g / np.maximum(g - (A - M) ** 2, 1e-12)))
std = []
while len(std) < 1200:
    q = softmax(th + rng.normal(0, 10 ** rng.uniform(-2.2, 0.4), 4))
    if np.abs(P - q).min() < 1e-6: continue
    std.append([float(np.minimum(P, q).sum()), price("std", th, {"q": q}, h=1e-7)])
std = np.array(std); s = np.array(ssg)
b_at = lambda a: np.maximum(1.0, np.maximum(g / (1 - a ** 2), np.where(a > M, g / (g - (a - M) ** 2), 1)))
ssg_at = np.exp(np.interp(std[:, 0], s[:, 0], np.log(s[:, 1])))
print(f"law {P.tolist()}, ceiling {M}, Gini index {g:.4f}")
print(f"SSG: smallest price/bound {np.min(s[:, 1] / b_at(s[:, 0])):.3f}, at prices 2, 5, 10: acceptance", [round(float(np.interp(np.log(k), np.log(s[:, 1]), s[:, 0])), 3) for k in (2, 5, 10)])
print(f"standard test, {len(std)} random drafters: smallest price/bound {np.min(std[:, 1] / b_at(std[:, 0])):.3f}; share with a price above that of SSG at the same acceptance {np.mean(std[:, 1] > ssg_at):.3f} (smallest ratio {np.min(std[:, 1] / ssg_at):.3f}, median {np.median(std[:, 1] / ssg_at):.1f})")
for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, .97), (.97, .99), (.99, 1)):
    k = (std[:, 0] >= lo) & (std[:, 0] < hi)
    if k.any(): print(f"   acceptance in [{lo}, {hi}): {k.sum()} drafters, price median {np.median(std[k, 1]):.1f}, min {std[k, 1].min():.2f}; SSG there {np.median(ssg_at[k]):.1f}")
json.dump({"P": P.tolist(), "ceiling": M, "gini": g, "bound": [A.tolist(), bound.tolist()], "ssg": s.T.tolist(), "standard": std.T.tolist()}, open(out, "w"))
