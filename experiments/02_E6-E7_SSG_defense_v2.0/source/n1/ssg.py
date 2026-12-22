"""Stable-split Gumbel (SSG_alpha) — the defence of THEORY_REPORT §4, and its attacker.

Public randomness S = (S_1..S_n), i.i.d. positive alpha-stable with E exp(-s S) = exp(-s**alpha).
Target: Y ~ P_S := softmax(theta/alpha + log S), sampled with private coins.
alpha = 1 is private sampling (S == 1); alpha -> 0 is Gumbel-max.

Facts used here (all proved in THEORY_REPORT §4 and re-checked numerically by E6 known-truth tests):
  * E_S P_S = P (lossless);
  * A(P,Q) = E_S <P_S, Q_S> (agreement with an honest SSG drafter using its own private coins);
  * per-round Fisher information = I_P / alpha;
  * lumping a set T of tokens is exact for ONE distribution: sum_{z in T} (p_z/p_T)^{1/alpha} S_z ~ S
    by stability, so top-m + lumped tail is an exact reduction of P_S's law (not of its pairing with Q).
"""
from __future__ import annotations

import math

import torch


def log_stable(alpha: float, shape, generator: torch.Generator, device, dtype=torch.float64) -> torch.Tensor:
    """log S for positive alpha-stable S (Kanter / Chambers-Mallows-Stuck), E exp(-sS) = exp(-s^alpha).
    Computed in log space (float64) to avoid overflow for small alpha."""
    if alpha >= 1.0:
        return torch.zeros(shape, dtype=dtype, device=device)
    U = torch.rand(shape, generator=generator, device=device, dtype=dtype) * math.pi
    U = U.clamp(1e-300, math.pi - 1e-15)
    E = torch.empty(shape, dtype=dtype, device=device).exponential_(generator=generator)
    a = alpha
    logA = (a / (1 - a)) * torch.log(torch.sin(a * U)) + torch.log(torch.sin((1 - a) * U)) \
        - (1 / (1 - a)) * torch.log(torch.sin(U))
    return ((1 - a) / a) * (logA - torch.log(E))


def log_stable_from_ue(alpha: float, U01: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    """Same transform from given U ~ U(0,1) and E ~ Exp(1) (common random numbers across alpha)."""
    if alpha >= 1.0:
        return torch.zeros_like(U01)
    a = alpha
    U = (U01 * math.pi).clamp(1e-300, math.pi - 1e-15)
    logA = (a / (1 - a)) * torch.log(torch.sin(a * U)) + torch.log(torch.sin((1 - a) * U)) \
        - (1 / (1 - a)) * torch.log(torch.sin(U))
    return ((1 - a) / a) * (logA - torch.log(E))


def cond_law(logp: torch.Tensor, alpha: float, logS: torch.Tensor) -> torch.Tensor:
    """P_S = softmax(log p / alpha + log S). logp (..., n) broadcast against logS (..., n)."""
    return torch.softmax(logp / alpha + logS, dim=-1)


@torch.no_grad()
def agreement_mc(logp: torch.Tensor, logqs: list[torch.Tensor], alpha: float, U01: torch.Tensor, E: torch.Tensor,
                 chunk: int = 32) -> tuple[list[float], list[float], float, float]:
    """Rao-Blackwellised Monte-Carlo estimate of A(P,Q) = E_S <P_S,Q_S> for several drafters Q,
    for ONE position. logp, logq: (V,) float64 log-probabilities (-inf allowed).
    U01, E: (M, V) common random numbers. Returns (means, std errors) per drafter, and the
    self-agreement mean/se (known truth: 1 - alpha * sigma_P)."""
    M = U01.shape[0]
    vals = [[] for _ in logqs]
    selfv = []
    for m0 in range(0, M, chunk):
        logS = log_stable_from_ue(alpha, U01[m0:m0 + chunk], E[m0:m0 + chunk])
        PS = cond_law(logp[None, :], alpha, logS)
        selfv.append((PS * PS).sum(-1))
        for i, lq in enumerate(logqs):
            QS = cond_law(lq[None, :], alpha, logS)
            vals[i].append((PS * QS).sum(-1))
    out_m, out_se = [], []
    for v in vals:
        t = torch.cat(v)
        out_m.append(float(t.mean()))
        out_se.append(float(t.std(unbiased=True) / math.sqrt(M)) if M > 1 else float("nan"))
    s = torch.cat(selfv)
    return out_m, out_se, float(s.mean()), (float(s.std(unbiased=True) / math.sqrt(M)) if M > 1 else float("nan"))


# --------------------------------------------------------------------------- attacker (E6b)
@torch.no_grad()
def simulate_rounds(p_red: torch.Tensor, alpha: float, n: int, generator: torch.Generator, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw n SSG rounds for each reduced context. p_red (C, m+1) float64 (last = lumped tail, exact
    by stability). Returns logS (C, n, m+1) and Y (C, n)."""
    C, m1 = p_red.shape
    logS = log_stable(alpha, (C, n, m1), generator, device)
    logp = torch.log(p_red.to(device).clamp_min(1e-300))
    PS = cond_law(logp[:, None, :], alpha, logS)
    Y = torch.multinomial(PS.reshape(-1, m1), 1, generator=generator).view(C, n)
    return logS, Y


@torch.no_grad()
def mle_gaps(logS: torch.Tensor, Y: torch.Tensor, alpha: float, K: int, phi0: torch.Tensor | None = None,
             ridge: float = 1e-4, iters: int = 30, tol: float = 1e-10) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Attacker's conditional maximum-likelihood estimate of theta from SSG transcripts (logS, Y).

    Observability: the attacker sees S for every real token but not the lumped tail's S, so only
    rounds with Y in the top-m real tokens are used, with the likelihood CONDITIONAL on Y in top-m:
        P(Y=y | Y in top-m, S) = softmax_{top-m}(phi + log S)_y,   phi = theta/alpha,
    which needs no tail information (conservative for the attacker).
    Damped Newton with backtracking on the ridge-penalised concave objective; phi_1 is pinned to 0.
    The ridge acts on theta = alpha * phi (penalty ridge/2 * ||theta||^2), so it is alpha-invariant.
    Returns (gap estimates theta_k - theta_1 for k=2..K (C, K-1), phi (C, m), number of used rounds)."""
    C, n, m1 = logS.shape
    m = m1 - 1
    ridge = ridge * alpha * alpha
    lS = logS[..., :m]
    keep = (Y < m)
    w = keep.to(lS.dtype)                                   # (C, n)
    onehot = torch.zeros((C, n, m), dtype=lS.dtype, device=lS.device)
    onehot.scatter_(2, Y.clamp_max(m - 1)[..., None], 1.0)
    onehot = onehot * w[..., None]
    cnt = onehot.sum(1)                                     # (C, m)
    phi = torch.zeros((C, m), dtype=lS.dtype, device=lS.device) if phi0 is None else phi0.clone()
    phi[:, 0] = 0.0
    free = torch.ones(m, dtype=torch.bool, device=lS.device)
    free[0] = False

    def objective(ph):
        z = ph[:, None, :] + lS
        ll = (onehot * z).sum((1, 2)) - (w * torch.logsumexp(z, -1)).sum(1)
        return ll - 0.5 * ridge * (ph * ph).sum(1)

    f = objective(phi)
    for _ in range(iters):
        z = phi[:, None, :] + lS
        pi = torch.softmax(z, -1) * w[..., None]            # (C, n, m)
        g = cnt - pi.sum(1) - ridge * phi                   # gradient
        H = torch.einsum("cni,cnj->cij", pi, torch.softmax(z, -1)) - torch.diag_embed(pi.sum(1))
        H = H - ridge * torch.eye(m, dtype=lS.dtype, device=lS.device)   # Hessian (negative definite)
        Hf = H[:, free][:, :, free]
        gf = g[:, free]
        step_f = torch.linalg.solve(-Hf, gf[..., None])[..., 0]
        step = torch.zeros_like(phi)
        step[:, free] = step_f
        t = torch.ones(C, dtype=lS.dtype, device=lS.device)
        for _ls in range(30):
            cand = phi + t[:, None] * step
            fc = objective(cand)
            ok = fc >= f + 1e-4 * t * (g * step).sum(1)
            if bool(ok.all()):
                break
            t = torch.where(ok, t, t * 0.5)
        phi = phi + t[:, None] * step
        f_new = objective(phi)
        if float((f_new - f).abs().max()) < tol:
            f = f_new
            break
        f = f_new
    gaps = alpha * (phi[:, 1:K] - phi[:, :1])
    return gaps, phi, int(keep.sum())
