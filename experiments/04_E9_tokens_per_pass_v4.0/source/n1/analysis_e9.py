"""E9 analysis: every number of the summary is computed here from the raw result files."""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import e9_core as C
from .exp_e9 import tag
from .runtime import read_json, read_jsonl, write_json

PRICE = {"none": 1.0, "full": float("inf")}


def _price(r: str) -> float:
    return PRICE[r] if r in PRICE else 1.0 / float(r[3:])


def _ci(x: np.ndarray) -> list:
    x = np.asarray(x, dtype=np.float64)
    se = x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [float(x.mean()), float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)]


def _pct(v, q):
    return float(np.percentile(v, q))


def _trees(cfg, out, d, t, rng) -> dict | None:
    e9 = cfg["E9"]
    p = os.path.join(out, "E9", f"tree_{d}_{tag(t)}.pt")
    if not os.path.exists(p):
        return None
    z = torch.load(p)
    m = z["m"].numpy().astype(np.int64)                      # (texts, rules, starts, sizes)
    rules, sizes, n_new = z["rules"], z["sizes"], z["n_new"]
    NT = m.shape[0]
    rounds = np.zeros((NT, len(rules), len(sizes)))
    for i in range(NT):
        for ri in range(len(rules)):
            for si in range(len(sizes)):
                rounds[i, ri, si] = C.walk_rounds(m[i, ri, :, si], n_new)
    acc = m.mean(2)                                          # accepted draft tokens per round start, per text
    idx = rng.integers(0, NT, size=(e9["n_boot"], NT))
    res = {"n_texts": NT, "n_new": n_new, "seconds": z.get("seconds"), "sizes": {}}
    i0 = rules.index("none")
    for si, n in enumerate(sizes):
        R = rounds[:, :, si]
        tot, bt = R.sum(0), R[idx].sum(1)                    # (rules,), (boot, rules)
        row = {"tokens_per_round": {r: float(NT * n_new / tot[ri]) for ri, r in enumerate(rules)},
               "accepted_per_start": {r: _ci(acc[:, ri, si]) for ri, r in enumerate(rules)}, "gain": {}}
        g = {r: tot[i0] / tot[ri] - 1 for ri, r in enumerate(rules)}
        gb = {r: bt[:, i0] / bt[:, ri] - 1 for ri, r in enumerate(rules)}
        for r in rules:
            if r != "none":
                row["gain"][r] = [float(g[r]), _pct(gb[r], 2.5), _pct(gb[r], 97.5)]
        row["retention"] = {}
        for r in rules:
            if r not in ("none", "full"):
                ok = gb["full"] > 0
                rb = gb[r][ok] / gb["full"][ok]
                row["retention"][r] = {"point": float(g[r] / g["full"]) if g["full"] > 0 else None,
                                       "ci95": [_pct(rb, 2.5), _pct(rb, 97.5)] if ok.sum() > 10 else None,
                                       "boot_share_full_gain_positive": float(ok.mean()),
                                       "gain_minus_0.8_full": [float(g[r] - 0.8 * g["full"]),
                                                               _pct(gb[r] - 0.8 * gb["full"], 2.5), _pct(gb[r] - 0.8 * gb["full"], 97.5)]}
        res["sizes"][str(n)] = row
    res["_first"] = {r: m[:, ri, :, sizes.index(1)].mean(1) for ri, r in enumerate(rules)} if 1 in sizes else None
    res["_ids"] = z["ids"]
    return res


def analyze(cfg: dict, out: str) -> dict:
    e9 = cfg["E9"]
    rng = np.random.default_rng(20261224)
    names = C.rule_names(e9["alphas"])
    S = {"mode": cfg.get("mode"), "rules": {r: {"price": _price(r)} for r in names}, "temps": {}}
    for t in sorted(e9["temps"], reverse=True):
        T = {"calibration": None, "one_step": None, "trees": {}, "checks": {}}
        cp = os.path.join(out, "E9", f"calib_{tag(t)}.json")
        if os.path.exists(cp):
            T["calibration"] = read_json(cp)
        one = read_jsonl(os.path.join(out, "E9", f"one_{tag(t)}.jsonl"))
        by_id = {r["id"]: r for r in one}
        if one:
            keys = [k for k in one[0] if k != "id"]
            T["one_step"] = {"n_texts": len(one), **{k: _ci(np.array([r[k] for r in one])) for k in keys}}
            # known truth on real models: E ||P_S||^2 = 1 - alpha * Gini (exact for every context)
            for a in e9["alphas"]:
                dlt = np.array([r[f"self_agreement|ssg{a:g}"] - (1 - a * r["gini"]) for r in one])
                se = dlt.std(ddof=1) / math.sqrt(len(dlt)) if len(dlt) > 1 else float("nan")
                T["checks"][f"self_agreement_ssg{a:g}"] = {"mean_diff": float(dlt.mean()), "z": float(dlt.mean() / se) if se > 0 else None}
            T["checks"]["tf_match"] = _ci(np.array([r["tf_match"] for r in one]))
        for d in e9["drafters"]:
            R = _trees(cfg, out, d, t, rng)
            if R is None:
                continue
            first, ids = R.pop("_first"), R.pop("_ids")
            if first is not None and one and all(i in by_id for i in ids):
                # the first node of a tree is the one-step proposal: realized frequency against the exact probability
                z = {}
                for r in names:
                    ex = np.array([by_id[i][f"{d}|{r}|k1"] for i in ids])
                    dlt = first[r] - ex
                    se = dlt.std(ddof=1) / math.sqrt(len(dlt)) if len(dlt) > 1 else float("nan")
                    z[r] = {"tree": float(first[r].mean()), "one_step": float(ex.mean()), "z": float(dlt.mean() / se) if se > 0 else None}
                T["checks"][f"tree_first_node_vs_one_step|{d}"] = z
            T["trees"][d] = R
        S["temps"][str(t)] = T

    # ---- pre-registered hypothesis H11 (PREREGISTRATION_E9.md)
    pr = e9["primary"]
    rule = f"ssg{pr['alpha']:g}"
    H = {"rule": rule, "temp": pr["temp"], "sizes": pr["sizes"], "min_gain": pr["min_gain"], "min_retention": pr["min_retention"], "drafters": {}}
    Tp = S["temps"].get(str(pr["temp"]), {"trees": {}})
    for d in e9["drafters"]:
        if d not in Tp["trees"]:
            H["drafters"][d] = {"available": False, "holds": None}
            continue
        per = {}
        for n in pr["sizes"]:
            row = Tp["trees"][d]["sizes"][str(n)]
            g, gf = row["gain"][rule], row["gain"]["full"]
            per[str(n)] = {"gain": g, "gain_full": gf, "c1_gain_at_least_min": g[0] >= pr["min_gain"], "c2_ci_above_zero": g[1] > 0,
                           "c3_keeps_min_share_of_full_gain": g[0] >= pr["min_retention"] * gf[0]}
            per[str(n)]["all"] = all(per[str(n)][k] for k in ("c1_gain_at_least_min", "c2_ci_above_zero", "c3_keeps_min_share_of_full_gain"))
        H["drafters"][d] = {"available": True, "per_size": per, "holds": all(v["all"] for v in per.values())}
    avail = [v for v in H["drafters"].values() if v["available"]]
    H["complete"] = len(avail) == len(e9["drafters"])
    H["holds"] = any(v["holds"] for v in avail) if avail else None
    if not H["complete"] and not H["holds"]:
        H["holds"] = None                                    # a missing drafter leaves a failed test undecided
    S["H11"] = H
    write_json(os.path.join(out, "summary_e9.json"), S)
    return S
