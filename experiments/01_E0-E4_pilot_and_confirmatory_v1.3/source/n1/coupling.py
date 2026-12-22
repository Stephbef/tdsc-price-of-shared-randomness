"""Exact acceptance / leakage formulas for verification protocols (batched, float64).

All functions take probability tensors of shape (..., V) on any device.
"""
from __future__ import annotations

import torch


def tv(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 0.5 * (p - q).abs().sum(-1)


def overlap(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """<P, Q>: agreement of independent (private) sampling."""
    return (p * q).sum(-1)


def hellinger2(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """H^2 = 1 - sum sqrt(p q)  (convention without the 1/2 factor in front of the sum of squares)."""
    return 1.0 - torch.sqrt(p * q).sum(-1)


def gumbel_agreement(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact Pr[a=b] of Gumbel coupling (Daliri-Musco-Suresh, Th. 3):

        sum_{j: p_j q_j > 0}  p_j q_j / sum_i max(p_i q_j, q_i p_j)

    computed in O(V log V) by sorting items by the ratio p_i/q_i (descending): for item j,
    sum_i max(p_i q_j, q_i p_j) = q_j * P(ratio >= r_j) + p_j * Q(ratio < r_j).
    Items with equal ratio contribute identically to either side, so ties are harmless.
    """
    p = p.to(torch.float64)
    q = q.to(torch.float64)
    tiny = torch.finfo(torch.float64).tiny
    ratio = torch.where(q > 0, p / q.clamp_min(tiny), torch.where(p > 0, torch.full_like(p, float("inf")), torch.zeros_like(p)))
    order = torch.argsort(ratio, dim=-1, descending=True)
    ps = torch.gather(p, -1, order)
    qs = torch.gather(q, -1, order)
    A = torch.cumsum(ps, dim=-1)                      # sum of p over ratio >= current (inclusive)
    Qtot = qs.sum(-1, keepdim=True)
    B = Qtot - torch.cumsum(qs, dim=-1)               # sum of q over strictly later items
    denom = qs * A + ps * B
    num = ps * qs
    term = torch.where(num > 0, num / denom.clamp_min(tiny), torch.zeros_like(num))
    return term.sum(-1)


def gumbel_disagreement(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """1 - gumbel_agreement(p, q), computed without catastrophic cancellation.

    With items sorted by ratio p_i/q_i (descending), Ptail_j = sum of p over strictly later
    items and B_j = sum of q over strictly later items (both by reverse cumulative sums):
        p_j - p_j q_j / den_j = p_j (p_j B_j - q_j Ptail_j) / den_j,  den_j = q_j (1 - Ptail_j) + p_j B_j.
    Items with p_j q_j = 0 contribute p_j.
    """
    p = p.to(torch.float64)
    q = q.to(torch.float64)
    tiny = torch.finfo(torch.float64).tiny
    ratio = torch.where(q > 0, p / q.clamp_min(tiny), torch.where(p > 0, torch.full_like(p, float("inf")), torch.zeros_like(p)))
    order = torch.argsort(ratio, dim=-1, descending=True)
    ps = torch.gather(p, -1, order)
    qs = torch.gather(q, -1, order)
    rev_p = torch.flip(torch.cumsum(torch.flip(ps, [-1]), -1), [-1])
    rev_q = torch.flip(torch.cumsum(torch.flip(qs, [-1]), -1), [-1])
    Ptail = rev_p - ps
    B = rev_q - qs
    den = qs * (ps.sum(-1, keepdim=True) - Ptail) + ps * B
    contrib = torch.where(ps * qs > 0, ps * (ps * B - qs * Ptail) / den.clamp_min(tiny), ps)
    return contrib.sum(-1)


def bavarian_lower(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    d = tv(p.to(torch.float64), q.to(torch.float64))
    return (1 - d) / (1 + d)


def leviathan_acceptance(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 1.0 - tv(p.to(torch.float64), q.to(torch.float64))


def expected_tokens_per_call(alpha: torch.Tensor, gamma: int) -> torch.Tensor:
    """Expected tokens produced per target call with gamma drafts and i.i.d. acceptance alpha
    (Leviathan et al. 2023, eq. 1): (1 - alpha^(gamma+1)) / (1 - alpha)."""
    a = alpha.to(torch.float64).clamp(0.0, 1.0 - 1e-12)
    return (1 - a ** (gamma + 1)) / (1 - a)


def single_logit_perturb(p: torch.Tensor, k: torch.Tensor, delta: float) -> torch.Tensor:
    """Perturb logit of token k (per row) by +delta; returns renormalized probabilities."""
    p = p.to(torch.float64)
    w = p.clone()
    rows = torch.arange(p.shape[0], device=p.device)
    w[rows, k] = w[rows, k] * float(torch.exp(torch.tensor(delta, dtype=torch.float64)))
    return w / w.sum(-1, keepdim=True)


def reduce_topm(p: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reduction of a categorical distribution to its top-m items plus one lumped tail
    item (last column). Valid for categorical sampling and, by max-stability of the Gumbel
    distribution, for Gumbel-max sampling with the tail logit = log(tail mass).
    Returns (reduced probs (..., m+1), top indices (..., m))."""
    p = p.to(torch.float64)
    vals, idx = torch.topk(p, m, dim=-1)
    tail = (1.0 - vals.sum(-1, keepdim=True)).clamp_min(0.0)
    red = torch.cat([vals, tail], dim=-1)
    red = red / red.sum(-1, keepdim=True)
    return red, idx
