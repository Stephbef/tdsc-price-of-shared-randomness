"""Keyed counter-based PRF (splitmix64), vectorized in torch int64.

All randomness of the experiments (watermarks, coupling noise, sampling) goes through
this module, so every draw is reproducible and the detector can recompute it.

torch int64 arithmetic wraps modulo 2**64 (two's complement); logical right shifts are
emulated with a mask. `selftest()` checks the torch implementation against a pure-Python
reference (exact integer equality) and must pass before any experiment.
"""
from __future__ import annotations

import torch

MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


def _s64(x: int) -> int:
    """Unsigned 64-bit python int -> signed int64 value."""
    x &= MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


GOLDEN = _s64(_GOLDEN)
M1 = _s64(_M1)
M2 = _s64(_M2)


def _srl(x: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift for int64 tensors."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def mix64(x: torch.Tensor) -> torch.Tensor:
    """splitmix64 finalizer applied elementwise (int64 tensor)."""
    z = x
    z = (z ^ _srl(z, 30)) * M1
    z = (z ^ _srl(z, 27)) * M2
    z = z ^ _srl(z, 31)
    return z


def mix64_py(x: int) -> int:
    z = x & MASK64
    z = ((z ^ (z >> 30)) * _M1) & MASK64
    z = ((z ^ (z >> 27)) * _M2) & MASK64
    z = z ^ (z >> 31)
    return z & MASK64


def seed_from_window(key: int, window: torch.Tensor) -> torch.Tensor:
    """Hash a key and a (B, h) int64 tensor of token ids into (B,) int64 seeds."""
    B, h = window.shape
    s = torch.full((B,), _s64(key), dtype=torch.int64, device=window.device)
    s = mix64(s + GOLDEN)
    for j in range(h):
        s = mix64(s ^ (window[:, j].to(torch.int64) + GOLDEN))
    return s


def seed_from_window_py(key: int, window: list[int]) -> int:
    s = mix64_py((key + _GOLDEN) & MASK64)
    for t in window:
        s = mix64_py(s ^ ((t + _GOLDEN) & MASK64))
    return s


def seed_from_ints(key: int, *cols: torch.Tensor) -> torch.Tensor:
    """Hash a key and several (B,) integer tensors (e.g. sequence id, position)."""
    win = torch.stack([c.to(torch.int64) for c in cols], dim=1)
    return seed_from_window(key, win)


def uniforms(seeds: torch.Tensor, n: int, offset: int = 0) -> torch.Tensor:
    """(B,) int64 seeds -> (B, n) float64 uniforms in the open interval (0, 1).

    u[b, i] = ((mix64(seed_b + (offset+i+1)*GOLDEN) >>> 11) + 0.5) / 2**53
    """
    idx = torch.arange(offset + 1, offset + n + 1, dtype=torch.int64, device=seeds.device)
    z = mix64(seeds[:, None] + idx[None, :] * GOLDEN)
    top53 = _srl(z, 11).to(torch.float64)
    return (top53 + 0.5) / float(1 << 53)


def uniforms_py(seed: int, n: int, offset: int = 0) -> list[float]:
    out = []
    for i in range(offset + 1, offset + n + 1):
        z = mix64_py((seed + i * _GOLDEN) & MASK64)
        out.append(((z >> 11) + 0.5) / float(1 << 53))
    return out


def scalar_uniform(seeds: torch.Tensor, salt: int) -> torch.Tensor:
    """One uniform per seed (used for coins/acceptance), independent of `uniforms` via salt."""
    return uniforms(mix64(seeds ^ _s64(salt)), 1)[:, 0]


def selftest(device: str = "cpu") -> dict:
    """Exact known-answer test of the torch PRF against the pure-Python reference."""
    import random

    rng = random.Random(12345)
    keys = [rng.getrandbits(63) for _ in range(4)]
    wins = [[rng.randrange(0, 200000) for _ in range(4)] for _ in range(6)]
    max_err = 0.0
    n_checked = 0
    for key in keys:
        w = torch.tensor(wins, dtype=torch.int64, device=device)
        s_t = seed_from_window(key, w).cpu().tolist()
        for b, win in enumerate(wins):
            s_p = _s64(seed_from_window_py(key, win))
            if s_t[b] != s_p:
                raise AssertionError(f"PRF seed mismatch on {device}: {s_t[b]} vs {s_p}")
            u_t = uniforms(torch.tensor([s_t[b]], dtype=torch.int64, device=device), 64, offset=7)[0].cpu().tolist()
            u_p = uniforms_py(s_p & MASK64, 64, offset=7)
            for a, c in zip(u_t, u_p):
                max_err = max(max_err, abs(a - c))
                n_checked += 1
    if max_err != 0.0:
        raise AssertionError(f"PRF uniform mismatch on {device}: max_err={max_err}")
    return {"device": device, "n_checked": n_checked, "max_abs_err": max_err}
