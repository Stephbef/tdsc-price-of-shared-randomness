"""E3: extraction of the target's logits from protocol transcripts.

Contexts are given as reduced distributions p_red (C, m+1) (top-m + lumped tail; exact).
Each round the attacker re-queries the same context with fresh public randomness u.

Transcripts compared on the SAME draws (paired design):
  private  : Y only                      (Y = argmax(theta + g) is an exact categorical draw)
  gumbel   : (u, Y)                      (drafter-invariant Gumbel verification reveals u)
  partial  : (u, Y) on public rounds (coin < lam), Y only on secret rounds

Gumbel estimator: every observation (u, Y=a) implies theta_a - theta_i >= g_i - g_a for all i.
Only constraints between real top-m tokens are used (the lumped tail's Gumbel value is not
observable by the attacker), so the estimator is conservative.
The tightest implied bounds on all pairwise differences are the longest paths of this
difference-constraint system (max-plus Floyd-Warshall), i.e. exactly what an LP would give.
"""
from __future__ import annotations

import math

import torch

from . import prf


def _gumbel_noise(key: int, ctx_ids: torch.Tensor, r0: int, r1: int, m1: int, device) -> torch.Tensor:
    """(C, r1-r0, m1) float64 standard Gumbel noise, keyed by (context id, round)."""
    C = ctx_ids.shape[0]
    rounds = torch.arange(r0, r1, device=device, dtype=torch.int64)
    cc = ctx_ids.to(device).repeat_interleave(r1 - r0)
    rr = rounds.repeat(C)
    seeds = prf.seed_from_ints(key, cc, rr)
    u = prf.uniforms(seeds, m1).view(C, r1 - r0, m1)
    return -torch.log(-torch.log(u))


def _coins(key: int, ctx_ids: torch.Tensor, r0: int, r1: int, device) -> torch.Tensor:
    C = ctx_ids.shape[0]
    rounds = torch.arange(r0, r1, device=device, dtype=torch.int64)
    cc = ctx_ids.to(device).repeat_interleave(r1 - r0)
    rr = rounds.repeat(C)
    seeds = prf.seed_from_ints(key ^ 0x5DEECE66D, cc, rr)
    return prf.scalar_uniform(seeds, 0xC0FFEE).view(C, r1 - r0)


def _closure(lb: torch.Tensor) -> torch.Tensor:
    """Max-plus transitive closure of lower bounds lb[c, a, b] on theta_a - theta_b."""
    D = lb.clone()
    m1 = D.shape[-1]
    eye = torch.eye(m1, dtype=torch.bool, device=D.device)
    D[:, eye] = torch.maximum(D[:, eye], torch.zeros_like(D[:, eye]))
    for k in range(m1):
        D = torch.maximum(D, D[:, :, k : k + 1] + D[:, k : k + 1, :])
    return D


def run_extraction(
    p_red: torch.Tensor,
    K: int,
    checkpoints: list[int],
    lams: list[float],
    key: int,
    device: str = "cpu",
    chunk: int = 8,
    ctx_offset: int = 0,
) -> dict:
    """Returns abs errors of the K-1 gaps theta_k - theta_1 (k=2..K), shape (C, n_ckpt, K-1),
    for 'private', 'gumbel' and 'partial_<lam>' transcripts, plus fallback rates."""
    p_red = p_red.to(torch.float64)
    C, m1 = p_red.shape
    theta = torch.log(p_red.clamp_min(1e-300))
    true_gap = theta[:, 1:K] - theta[:, :1]  # (C, K-1)
    n_max = max(checkpoints)
    methods = ["private", "gumbel"] + [f"partial_{l}" for l in lams]
    err = {m: torch.full((C, len(checkpoints), K - 1), float("nan"), dtype=torch.float64) for m in methods}
    width = {m: torch.full((C, len(checkpoints), K - 1), float("nan"), dtype=torch.float64) for m in methods if m != "private"}
    fallback = {m: torch.zeros((C, len(checkpoints), K - 1), dtype=torch.float64) for m in methods if m != "private"}

    for c0 in range(0, C, chunk):
        c1 = min(C, c0 + chunk)
        cs = c1 - c0
        ids = torch.arange(c0 + ctx_offset, c1 + ctx_offset, dtype=torch.int64)
        th = theta[c0:c1].to(device)
        lb_g = torch.full((cs, m1, m1), float("-inf"), dtype=torch.float64, device=device)
        lb_p = {l: torch.full((cs, m1, m1), float("-inf"), dtype=torch.float64, device=device) for l in lams}
        counts = torch.zeros((cs, m1), dtype=torch.float64, device=device)
        r_prev = 0
        for ci, n in enumerate(checkpoints):
            if n > r_prev:
                g = _gumbel_noise(key, ids, r_prev, n, m1, device)            # (cs, R, m1)
                Y = torch.argmax(th[:, None, :] + g, dim=-1)                   # (cs, R)
                counts.scatter_add_(1, Y, torch.ones_like(Y, dtype=torch.float64))
                gY = torch.gather(g, 2, Y[..., None])                          # (cs, R, 1)
                contrib = g - gY                                               # lower bound on theta_Y - theta_i
                # Observability: the attacker sees u (hence g) of every REAL token, but the
                # lumped tail item's Gumbel value depends on the unknown tail logits. Keep only
                # constraints between top-m real tokens (conservative for the attacker).
                contrib[..., m1 - 1] = float("-inf")
                contrib = torch.where((Y == m1 - 1)[..., None], torch.full_like(contrib, float("-inf")), contrib)
                rows = (torch.arange(cs, device=device)[:, None] * m1 + Y).reshape(-1)
                flat = contrib.reshape(-1, m1)
                seg = torch.full((cs * m1, m1), float("-inf"), dtype=torch.float64, device=device)
                seg.scatter_reduce_(0, rows[:, None].expand(-1, m1), flat, reduce="amax", include_self=True)
                lb_g = torch.maximum(lb_g, seg.view(cs, m1, m1))
                if lams:
                    coin = _coins(key, ids, r_prev, n, device)
                    for l in lams:
                        pub = (coin < l).reshape(-1)
                        segl = torch.full((cs * m1, m1), float("-inf"), dtype=torch.float64, device=device)
                        if pub.any():
                            segl.scatter_reduce_(0, rows[pub][:, None].expand(-1, m1), flat[pub], reduce="amax", include_self=True)
                        lb_p[l] = torch.maximum(lb_p[l], segl.view(cs, m1, m1))
                r_prev = n
            # private (Jeffreys) estimate
            est_priv = torch.log((counts[:, 1:K] + 0.5) / (counts[:, :1] + 0.5))
            err["private"][c0:c1, ci] = (est_priv - true_gap[c0:c1].to(device)).abs().cpu()
            for m, lb in [("gumbel", lb_g)] + [(f"partial_{l}", lb_p[l]) for l in lams]:
                D = _closure(lb)
                lo = D[:, 1:K, 0]            # theta_k - theta_1 >= lo
                hi = -D[:, 0, 1:K]           # theta_k - theta_1 <= hi
                ok = torch.isfinite(lo) & torch.isfinite(hi)
                est = torch.where(ok, 0.5 * (lo + hi), est_priv)
                err[m][c0:c1, ci] = (est - true_gap[c0:c1].to(device)).abs().cpu()
                width[m][c0:c1, ci] = torch.where(ok, hi - lo, torch.full_like(lo, float("nan"))).cpu()
                fallback[m][c0:c1, ci] = (~ok).to(torch.float64).cpu()
    return {"err": err, "width": width, "fallback": fallback, "true_gap": true_gap.cpu(), "checkpoints": checkpoints}


def rounds_to_eps(ck: list[int], med: list[float], eps: float):
    """First crossing of the median-error curve below eps, linearly interpolated in
    log(rounds)-log(error) between the two bracketing checkpoints. None if never reached."""
    for i, (n, v) in enumerate(zip(ck, med)):
        if v <= eps:
            if i == 0 or not (med[i - 1] > eps > 0 and v > 0):
                return float(n)
            x0, x1 = math.log(ck[i - 1]), math.log(n)
            y0, y1 = math.log(med[i - 1]), math.log(v)
            if y1 == y0:
                return float(n)
            return float(math.exp(x0 + (math.log(eps) - y0) * (x1 - x0) / (y1 - y0)))
    return None


def checkpoint_grid(log2_max: int, log2_min: int = 4) -> list[int]:
    """Checkpoints at powers of sqrt(2), from 2**log2_min to 2**log2_max."""
    out = sorted({int(round(2 ** (k / 2))) for k in range(2 * log2_min, 2 * log2_max + 1)})
    return out


def summarize(res: dict, eps_list: list[float], slope_from: int = 256, n_gaps: int | None = None) -> dict:
    """Median error curves, fitted log-log slopes, rounds-to-eps and ratios vs private.
    n_gaps: use only the first n_gaps gaps (theta_2..theta_{n_gaps+1} minus theta_1)."""
    ck = res["checkpoints"]
    out = {"checkpoints": ck, "n_gaps": n_gaps, "median_err": {}, "median_err_by_rank": {}, "slope": {}, "rounds_to_eps": {}, "fallback_rate": {}}
    for m, e in res["err"].items():
        if n_gaps is not None:
            e = e[:, :, :n_gaps]
        out["median_err_by_rank"][m] = torch.nanmedian(e, dim=0).values.T.tolist()  # [rank][checkpoint]
        med = torch.nanmedian(e.permute(1, 0, 2).reshape(len(ck), -1), dim=1).values
        med = med.tolist()
        out["median_err"][m] = med
        xs = [math.log(n) for n, v in zip(ck, med) if n >= slope_from and v > 0 and math.isfinite(v)]
        ys = [math.log(v) for n, v in zip(ck, med) if n >= slope_from and v > 0 and math.isfinite(v)]
        if len(xs) >= 3:
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            out["slope"][m] = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else float("nan")
        else:
            out["slope"][m] = float("nan")
        r2e = {}
        for eps in eps_list:
            r2e[str(eps)] = rounds_to_eps(ck, med, eps)
        out["rounds_to_eps"][m] = r2e
        if m in res["fallback"]:
            fb = res["fallback"][m] if n_gaps is None else res["fallback"][m][:, :, :n_gaps]
            out["fallback_rate"][m] = fb.mean(dim=(0, 2)).tolist()
    ratios = {}
    for m in out["rounds_to_eps"]:
        if m == "private":
            continue
        ratios[m] = {}
        for eps in eps_list:
            a = out["rounds_to_eps"]["private"][str(eps)]
            b = out["rounds_to_eps"][m][str(eps)]
            if b is None:
                ratios[m][str(eps)] = None
            elif a is None:
                ratios[m][str(eps)] = f">{max(ck) / b:.3g}"
            else:
                ratios[m][str(eps)] = a / b
    out["ratio_private_over"] = ratios
    return out


def bootstrap_ratio(res: dict, eps: float, n_gaps: int | None, method: str = "gumbel", n_boot: int = 500, seed: int = 0) -> dict:
    """Bootstrap over contexts of R(eps) = rounds_private / rounds_method (percentile 95% CI).
    Unreached targets are recorded as +inf (private never reached) or excluded (method never reached)."""
    ck = res["checkpoints"]
    ep = res["err"]["private"]
    em = res["err"][method]
    if n_gaps is not None:
        ep, em = ep[:, :, :n_gaps], em[:, :, :n_gaps]
    C_ = ep.shape[0]
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_boot):
        idx = torch.randint(0, C_, (C_,), generator=g)
        mp = torch.nanmedian(ep[idx].permute(1, 0, 2).reshape(len(ck), -1), dim=1).values.tolist()
        mm = torch.nanmedian(em[idx].permute(1, 0, 2).reshape(len(ck), -1), dim=1).values.tolist()
        a, b = rounds_to_eps(ck, mp, eps), rounds_to_eps(ck, mm, eps)
        if b is None:
            continue
        vals.append(float("inf") if a is None else a / b)
    if not vals:
        return {"n_valid": 0}
    t = torch.tensor(vals, dtype=torch.float64)
    finite = torch.isfinite(t)
    lo = float(torch.quantile(torch.where(finite, t, torch.full_like(t, 1e30)), 0.025))
    hi = float(torch.quantile(torch.where(finite, t, torch.full_like(t, 1e30)), 0.975))
    return {"n_valid": len(vals), "ci95": [lo, hi if hi < 1e29 else float("inf")], "frac_ge_2": float((t >= 2).double().mean())}
