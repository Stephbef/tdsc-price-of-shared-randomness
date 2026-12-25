#!/usr/bin/env python3
"""Numerical checks of Lemma 1, Theorems 2, 4 and 5 and Proposition 1 of the article. NumPy only. Every check has a known answer.
Thm 4(a) exact exchange rate in KL divergence for all pairs; Thm 4(b) Renyi orders; Thm 4(d) information about the model, any prior;
Thm 2 price inequalities for arbitrary rules; Thm 5 only stable noise is exact; Thm 3 accepted length of a chain at each price;
Prop 1 public part chosen by the observer. (Theorem 4(c), whole responses: 11_check_whole_responses.py.)"""
import math, itertools, numpy as np
rng = np.random.default_rng(20261223)
def lsm(z): m = z.max(-1, keepdims=True); return z-m-np.log(np.exp(z-m).sum(-1, keepdims=True))
def logS(a, shape):
    if a >= 1: return np.zeros(shape)
    U = np.clip(rng.random(shape)*np.pi, 1e-300, np.pi-1e-15); E = rng.exponential(size=shape)
    return ((1-a)/a)*((a/(1-a))*np.log(np.sin(a*U))+np.log(np.sin((1-a)*U))-(1/(1-a))*np.log(np.sin(U))-np.log(E))
kl = lambda a, b: (np.exp(a)*(a-b)).sum(-1); ent = lambda q: -(np.where(q > 0, q*np.log(np.maximum(q, 1e-300)), 0)).sum(-1)
def rnd(V=None, s=None): V = V or int(rng.integers(2, 25)); return rng.normal(size=V)*(s or rng.uniform(.5, 3.5))

z = []
for a in (.8, .5, .2, .1):
    for _ in range(10):
        t = rnd(); u = t+rng.normal(size=len(t))*rng.choice([.05, .5, 2.]); p, q = lsm(t), lsm(u); W = logS(a, (200000, len(t))); v = kl(lsm(p/a+W), lsm(q/a+W)); z.append((v.mean()-kl(p, q)/a)/(v.std()/math.sqrt(len(v))))
z = np.array(z); print(f"Thm 4(a) KL(SSG token) = KL(P,P')/alpha: {len(z)} cases, mean z {z.mean():+.2f}, sd {z.std():.2f}, max |z| {abs(z).max():.2f}")

ok = True
for a in (.5, .2):
    for _ in range(10):
        t = rnd(); u = t+rng.normal(size=len(t))*.7; p, q = lsm(t), lsm(u); W = logS(a, (100000, len(t))); A, B = lsm(p/a+W), lsm(q/a+W)
        for l in (.25, .5, .75): x = np.exp(l*A+(1-l)*B).sum(-1); ok &= x.mean()+4*x.std()/math.sqrt(len(x)) >= np.exp(l*p+(1-l)*q).sum()**(1/a)
print("Thm 4(b) Chernoff coefficient of a token >= (ordinary)^(1/alpha), orders 0.25-0.75:", ok)

# mutual information about the model for a random prior on 5 models: I(M;(S,Y)) <= I(M;Y)/alpha
worst = 9
for a in (.5, .2):
    for _ in range(10):
        V = int(rng.integers(3, 12)); T = lsm(rng.normal(size=(5, V))*rng.uniform(.3, 2.5)); w = rng.dirichlet(np.ones(5))
        mi = lambda L: (w*kl(L, np.log(np.maximum((w[:, None]*np.exp(L)).sum(-2, keepdims=True), 1e-300)))).sum(-1)
        W = logS(a, (40000, 1, V)); worst = min(worst, float(mi(T)/a-mi(lsm(T[None]/a+W)).mean()))
print(f"Thm 4(d) I(M;Y)/alpha - I(M;(S,Y)) over random priors: smallest value {worst:+.4f} (theory >= 0)")

# arbitrary exact rules with finite public randomness: P_r random with mean P
m1 = m2 = 9
for _ in range(4000):
    V, R = int(rng.integers(2, 9)), int(rng.integers(2, 7)); Pr = rng.dirichlet(np.ones(V)*rng.choice([.05, .3, 1.]), R); w = rng.dirichlet(np.ones(R)); P = w@Pr
    trK = (w*(1-(Pr**2).sum(1))).sum(); s = 1-(P**2).sum(); A = (w*Pr.max(1)).sum(); m1 = min(m1, (1-A*A)-trK); m2 = min(m2, (w*ent(Pr)).sum()-trK)
print(f"Thm 2    arbitrary rules: min[(1-A^2) - trK] = {m1:.2e}, min[H(Y|r) - trK] = {m2:.2e} (theory >= 0, so price >= Gini/(1-A^2) and Gini/H)")

# only stable public noise is exact: same split with a Gaussian, and with a public Gumbel part of the same variance
t = lsm(np.array([1.5, .3, -.8, -2.])); P = np.exp(t)
for a in (.5, .2):
    b = 1/a; W = logS(a, (400000, 4)); sd = math.sqrt(math.pi**2/6*(b*b-1)); e = lambda Z: abs(np.exp(lsm(b*t+Z)).mean(0)-P).max()
    print(f"Thm 5    alpha={a}: largest error on the marginal, stable {e(W):.4f} | Gaussian of same variance {e(rng.normal(size=W.shape)*sd):.4f} | Gumbel of same variance {e(-np.log(-np.log(rng.random(W.shape)))*sd/math.sqrt(math.pi**2/6)):.4f}")

# linear price of the accepted run, perfect drafter, one candidate per position, iid positions with the same P
P = np.array([.62, .2, .1, .05, .03]); s = 1-(P**2).sum(); lp = np.log(P)
for a in (.5, .2, .1, .05):
    q = np.exp(lsm(lp/a+logS(a, (400000, 5)))); A = q.max(1).mean(); L = A/(1-A); print(f"Thm 3    price {1/a:4.0f}: accepted run {L:6.1f}  | between kappa/Gini-1 = {1/a/s-1:6.1f} and the bound for every rule 2 kappa/Gini = {2/a/s:6.1f}")
print(f"Thm 3    no sharing: accepted run {P.max()/(1-P.max()):.1f}")

# public part chosen by the observer: KL of a round is at most (spread/alpha)^2/8
mx = 0
for _ in range(20000):
    a = rng.uniform(.05, 1); V = int(rng.integers(2, 10)); t = rng.normal(size=V)*2; d = rng.normal(size=V)*rng.uniform(.01, 1); c = rng.normal(size=V)*rng.uniform(0, 30)
    mx = max(mx, float(kl(lsm(t/a+c), lsm((t+d)/a+c)))/((d.max()-d.min())**2/(8*a*a)))
print(f"Prop 1   KL of a token with an arbitrary public part / bound: largest ratio {mx:.3f} (theory <= 1)")
