"""Shared helpers of the re-analysis (v1.5). Reads the frozen result archives; changes nothing in them.

* archive(name): checks the SHA-256 of results/<name>.tar.gz against results/SHA256SUMS.txt and unpacks it
  once into analysis/.cache/.
* X: the FROZEN extraction module of the experiments (experiments/02.../source/n1/extraction.py), imported
  unchanged, so that medians, slopes and rounds-to-epsilon are computed by the code that was frozen before the runs.
* boot_curves: percentile bootstrap over contexts of the same three quantities.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "analysis" / ".cache"
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments" / "02_E6-E7_SSG_defense_v2.0" / "source"))
from n1 import coupling as C  # noqa: E402  (frozen)
from n1 import extraction as X  # noqa: E402  (frozen)

EPS = (0.1, 0.05, 0.02)
B_ACC, B_EXT = 10000, 5000      # bootstrap resamples: acceptance (prompts), extraction (contexts)


def archive(name: str) -> Path:
    tar = ROOT / "results" / f"{name}.tar.gz"
    want = {l.split()[1]: l.split()[0] for l in open(ROOT / "results" / "SHA256SUMS.txt")}[tar.name]
    got = hashlib.sha256(tar.read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"{tar.name}: SHA-256 mismatch")
    dst = CACHE / name
    if not dst.exists():
        dst.mkdir(parents=True)
        with tarfile.open(tar) as t:
            t.extractall(dst, filter="data")
    return dst


def jsonl(p: Path) -> list:
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def pct(a, lo=2.5, hi=97.5):
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def boot_idx(n: int, B: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (B, n))


def mean_ci(v, B=B_ACC, seed=0):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "ci95": pct(v[boot_idx(len(v), B, seed)].mean(1)), "n": len(v)}


def curves(err: dict, ck: list, gaps: int, fallback: dict | None = None) -> dict:
    """Frozen summary (median over contexts x gaps, slope for n >= 256, rounds to epsilon)."""
    return X.summarize({"err": err, "fallback": fallback or {}, "checkpoints": ck}, list(EPS), slope_from=256, n_gaps=gaps)


def boot_curves(err: dict, ck: list, gaps: int = 4, B: int = B_EXT, seed: int = 0) -> dict:
    """Bootstrap over contexts, paired across methods. The aggregation is the frozen one: torch.nanmedian, i.e. the
    lower median of the pooled contexts x gaps. A method that does not reach epsilon in a resample is 'censored':
    its rounds enter as the last checkpoint (2**15), a lower bound."""
    n = next(iter(err.values())).shape[0]
    idx = boot_idx(n, B, seed)
    lx = np.log(np.asarray(ck, float)); sel = np.asarray(ck) >= 256
    out = {}
    for m, e in err.items():
        a = e[:, :, :gaps].numpy()
        assert not np.isnan(a).any(), f"{m}: missing values would be dropped silently"
        sl = np.empty(B); last = np.empty(B); r = {q: np.empty(B) for q in EPS}; meds = np.empty((B, len(ck)))
        for b in range(B):
            x = a[idx[b]].transpose(1, 0, 2).reshape(len(ck), -1)
            k = (x.shape[1] - 1) // 2
            med = meds[b] = np.partition(x, k, axis=1)[:, k]
            ok = sel & (med > 0)
            sl[b] = np.polyfit(lx[ok], np.log(med[ok]), 1)[0]
            last[b] = med[-1]
            for q in EPS:
                v = X.rounds_to_eps(ck, med.tolist(), q)
                r[q][b] = np.nan if v is None else v
        out[m] = {"slope": sl, "last": last, "rounds": r,
                  "band": [np.percentile(meds, q, axis=0).tolist() for q in (2.5, 97.5)]}
    return out


def cens(v: np.ndarray, ck: list) -> np.ndarray:
    return np.where(np.isnan(v), max(ck), v)


def ratio(cur: dict, bt: dict, num: str, den: str, eps: float, ck: list) -> dict:
    """rounds(num) / rounds(den) at eps, with the censored bootstrap interval."""
    a, b = cur["rounds_to_eps"][num][str(eps)], cur["rounds_to_eps"][den][str(eps)]
    ba, bb = bt[num]["rounds"][eps], bt[den]["rounds"][eps]
    q = cens(ba, ck) / cens(bb, ck)
    return {"value": None if b is None else (max(ck) if a is None else a) / b,
            "lower_bound_only": a is None, "ci95_censored": pct(q),
            "censored_share_num": float(np.isnan(ba).mean()), "censored_share_den": float(np.isnan(bb).mean())}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float):
        return float(f"{o:.12g}") if math.isfinite(o) else None      # 12 digits: the last bits depend on the BLAS threads
    return o
