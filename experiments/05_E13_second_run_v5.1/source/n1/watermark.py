"""Token-decision rules (plain sampling, Gumbel/Aaronson watermark with optional partial
reveal, KGW watermark), the corresponding spoofing rules for an attacker who receives the
revealed watermark randomness, and the detectors.

Conventions
-----------
* All randomness = keyed PRF (n1.prf). Plain sampling uses Gumbel-max with a key seeded by
  (sequence id, step), which is an exact categorical draw.
* WM-G: u = PRF_K(window of h previous tokens); token = argmax(logp - log(-log u)).
  Detection: S = sum over unique (window, token) of -log(1 - u_token); H0: S ~ Gamma(n, 1).
* Partial reveal (defense, E5): coin = PRF_K0(window) < lam -> key K1 (revealed to the
  drafter) else K2 (secret). The detector knows K0, K1, K2.
* WM-K (KGW): green_i = [u_i < gamma] with u = PRF_Kk(previous token); logits += delta*green.
  Detection: z-test on unique (prev, token) pairs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from . import prf


def _window(full: torch.Tensor, h: int) -> torch.Tensor:
    return full[:, -h:]


def _gumbel_from_u(u: torch.Tensor) -> torch.Tensor:
    return -torch.log(-torch.log(u))


@dataclass
class Keys:
    sample: int = 0x1111
    k0: int = 0x2222      # coin key (partial reveal)
    k1: int = 0x3333      # revealed WM-G key
    k2: int = 0x4444      # secret WM-G key
    kk: int = 0x5555      # KGW key
    attacker: int = 0x6666


@dataclass
class WMConfig:
    h_g: int = 4
    h_k: int = 1
    gamma: float = 0.25
    delta: float = 2.0
    lam: float = 1.0
    vocab: int = 0          # real vocabulary size (needed for the exact KGW partition)
    keys: Keys = field(default_factory=Keys)


def plain_rule(key: int):
    def rule(lp, full, sid, step):
        st = torch.full_like(sid, step)
        u = prf.uniforms(prf.seed_from_ints(key, sid, st), lp.shape[1]).to(lp.device)
        return torch.argmax(lp.double() + _gumbel_from_u(u), dim=-1)
    return rule


def _coin(cfg: WMConfig, win: torch.Tensor) -> torch.Tensor:
    return prf.scalar_uniform(prf.seed_from_window(cfg.keys.k0, win), 0xA5A5)


def wmg_rule(cfg: WMConfig):
    """Genuine provider-side Gumbel watermark (with partial reveal if lam < 1)."""
    def rule(lp, full, sid, step):
        win = _window(full, cfg.h_g)
        V = lp.shape[1]
        u1 = prf.uniforms(prf.seed_from_window(cfg.keys.k1, win), V)
        if cfg.lam < 1.0:
            u2 = prf.uniforms(prf.seed_from_window(cfg.keys.k2, win), V)
            pub = (_coin(cfg, win) < cfg.lam)[:, None]
            u = torch.where(pub, u1, u2)
        else:
            u = u1
        return torch.argmax(lp.double() + _gumbel_from_u(u.to(lp.device)), dim=-1)
    return rule


def wmg_spoof_rule(cfg: WMConfig):
    """Attacker with its own model: uses the revealed randomness (K1) on revealed positions,
    its own private sampling elsewhere (it never sees K2)."""
    def rule(lp, full, sid, step):
        win = _window(full, cfg.h_g)
        V = lp.shape[1]
        u1 = prf.uniforms(prf.seed_from_window(cfg.keys.k1, win), V)
        st = torch.full_like(sid, step)
        ua = prf.uniforms(prf.seed_from_ints(cfg.keys.attacker, sid, st), V)
        if cfg.lam < 1.0:
            pub = (_coin(cfg, win) < cfg.lam)[:, None]
            u = torch.where(pub, u1, ua)
        else:
            u = u1
        return torch.argmax(lp.double() + _gumbel_from_u(u.to(lp.device)), dim=-1)
    return rule


def kgw_green_k(V: int, gamma: float) -> int:
    return max(1, int(round(gamma * V)))


def kgw_green_mask(seeds: torch.Tensor, V: int, gamma: float) -> torch.Tensor:
    """Exact random partition of the vocabulary (Kirchenbauer et al. 2023): the green list is
    the set of the gamma*|V| tokens with the smallest PRF values (a uniformly random subset of
    size gamma*|V|)."""
    u = prf.uniforms(seeds, V)
    k = kgw_green_k(V, gamma)
    thr = torch.kthvalue(u, k, dim=-1, keepdim=True).values
    return u <= thr


def kgw_rule(cfg: WMConfig, sample_key: int):
    """KGW (soft): +delta on the exact green list, then exact sampling with `sample_key`.
    The same rule is used by the provider (sample_key = provider key) and by the spoofing
    attacker who receives the green lists (sample_key = attacker key)."""
    def rule(lp, full, sid, step):
        win = _window(full, cfg.h_k)
        V = lp.shape[1]
        green = kgw_green_mask(prf.seed_from_window(cfg.keys.kk, win), V, cfg.gamma)
        z = lp.double() + cfg.delta * green.to(lp.device).double()
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        st = torch.full_like(sid, step)
        u = prf.uniforms(prf.seed_from_ints(sample_key, sid, st), V).to(lp.device)
        return torch.argmax(z + _gumbel_from_u(u), dim=-1)
    return rule


# --------------------------------------------------------------------------- detection
def _unique_pairs(tokens: list[int], h: int):
    seen = set()
    out = []
    for t in range(h, len(tokens)):
        key = (tuple(tokens[t - h:t]), tokens[t])
        if key in seen:
            continue
        seen.add(key)
        out.append((tokens[t - h:t], tokens[t]))
    return out


def detect_wmg(tokens: list[int], cfg: WMConfig, use_partial: bool | None = None) -> dict:
    """Score a response (token ids only, no prompt). Positions t >= h are scored."""
    pairs = _unique_pairs(tokens, cfg.h_g)
    n = len(pairs)
    if n == 0:
        return {"n": 0, "score": 0.0, "pvalue": 1.0, "z": 0.0}
    win = torch.tensor([w for w, _ in pairs], dtype=torch.int64)
    tok = torch.tensor([y for _, y in pairs], dtype=torch.int64)
    s1 = prf.seed_from_window(cfg.keys.k1, win)
    # u_y only: uniforms at index y  -> uniforms(seed, 1, offset=y)
    u1 = _u_at(s1, tok)
    partial = (cfg.lam < 1.0) if use_partial is None else use_partial
    if partial:
        s2 = prf.seed_from_window(cfg.keys.k2, win)
        u2 = _u_at(s2, tok)
        pub = _coin(cfg, win) < cfg.lam
        u = torch.where(pub, u1, u2)
    else:
        u = u1
    S = float((-torch.log1p(-u)).sum())
    pval = float(torch.special.gammaincc(torch.tensor(float(n), dtype=torch.float64), torch.tensor(S, dtype=torch.float64)))
    z = (S - n) / math.sqrt(n)
    return {"n": n, "score": S, "pvalue": pval, "z": z}


def _u_at(seeds: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """u[seed, idx] without materializing the full vocabulary row."""
    z = prf.mix64(seeds + (idx.to(torch.int64) + 1) * prf.GOLDEN)
    top53 = prf._srl(z, 11).to(torch.float64)
    return (top53 + 0.5) / float(1 << 53)


def binom_sf(g: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) >= g) (log-space sum of the pmf)."""
    if g <= 0:
        return 1.0
    if g > n:
        return 0.0
    k = torch.arange(g, n + 1, dtype=torch.float64)
    n_ = torch.tensor(float(n), dtype=torch.float64)
    logpmf = (torch.lgamma(n_ + 1) - torch.lgamma(k + 1) - torch.lgamma(n_ - k + 1)
              + k * math.log(p) + (n_ - k) * math.log1p(-p))
    return float(torch.exp(torch.logsumexp(logpmf, 0)).clamp(max=1.0))


def detect_kgw(tokens: list[int], cfg: WMConfig, device: str = "cpu", chunk: int = 64) -> dict:
    """KGW detection on unique (previous token, token) pairs with the exact partition used at
    generation. Reports the z-score (Kirchenbauer et al.) and the exact binomial p-value
    (Fernandez et al., Three Bricks)."""
    pairs = _unique_pairs(tokens, cfg.h_k)
    n = len(pairs)
    if n == 0:
        return {"n": 0, "green": 0, "z": 0.0, "pvalue": 1.0}
    V = cfg.vocab
    assert V > 0, "WMConfig.vocab must be set for KGW detection"
    win = torch.tensor([w for w, _ in pairs], dtype=torch.int64, device=device)
    tok = torch.tensor([y for _, y in pairs], dtype=torch.int64, device=device)
    g = 0
    for c0 in range(0, n, chunk):
        mask = kgw_green_mask(prf.seed_from_window(cfg.keys.kk, win[c0:c0 + chunk]), V, cfg.gamma)
        g += int(mask.gather(1, tok[c0:c0 + chunk, None]).sum())
    z = (g - cfg.gamma * n) / math.sqrt(n * cfg.gamma * (1 - cfg.gamma))
    return {"n": n, "green": g, "z": z, "pvalue": binom_sf(g, n, cfg.gamma)}
