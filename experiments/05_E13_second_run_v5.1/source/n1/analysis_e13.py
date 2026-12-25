"""E13 analysis: every number of the summary is computed here from the raw result files (PREREGISTRATION_E13.md).

Each section runs on its own: a missing file or an error in one section is reported in the summary and does not stop
the others. Can be run again off-line on an extracted archive:  python3 run_e13.py --mode e13 --phase final --out <dir>
"""
from __future__ import annotations

import math
import os
import traceback

import numpy as np
import torch

from . import e9_core as C
from . import extraction as X
from .exp_e13 import adir, arm_of
from .runtime import read_json, read_jsonl, write_json

SEED = 20261225


def price(r: str) -> float:
    return 1.0 if r == "none" else float("inf") if r == "full" else 1.0 / float(r[3:])


def _pct(v, q) -> float:
    return float(np.percentile(v, q))


def _ci(x) -> list:
    x = np.asarray(x, dtype=np.float64)
    se = x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [float(x.mean()), float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)]


def _z(d) -> dict:
    d = np.asarray(d, dtype=np.float64)
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"mean_diff": float(d.mean()), "z": float(d.mean() / se) if se and se > 0 else None}


# --------------------------------------------------------------------------- raw data of one arm
class Arm:
    """Raw results of one arm: trees (accepted draft tokens m), rounds, one-token statistics, bootstrap indices."""

    def __init__(self, cfg, out, name):
        self.cfg, self.out, self.name = cfg, out, name
        self.A = arm_of(cfg, name)
        self.e = cfg["E13"]
        self.dir = adir(out, name)
        self.trees, self.rounds = {}, {}
        self.ids = None
        for d in self.A["drafters"]:
            p = os.path.join(self.dir, f"tree_{d}.pt")
            if not os.path.exists(p):
                continue
            z = torch.load(p)
            if self.ids is None:
                self.ids, self.rules, self.sizes, self.n_new = list(z["ids"]), list(z["rules"]), list(z["sizes"]), int(z["n_new"])
            assert list(z["ids"]) == self.ids and list(z["rules"]) == self.rules and list(z["sizes"]) == self.sizes
            m = z["m"].numpy().astype(np.int64)                        # (texts, rules, starts, sizes)
            self.trees[d] = m
            self.rounds[d] = rounds_of(m, self.n_new)
        one = read_jsonl(os.path.join(self.dir, "one.jsonl"))
        self.one = {r["id"]: r for r in one}
        self.src_one = self.one                                      # one-token statistics of the texts (own, or the source arm's)
        if not one and self.A["src"] != name:
            self.src_one = {r["id"]: r for r in read_jsonl(os.path.join(adir(out, self.A["src"]), "one.jsonl"))}
        self.idx = None
        if self.ids is not None:
            rng = np.random.default_rng([SEED, int(self.A["code"]), len(self.ids)])
            self.idx = rng.integers(0, len(self.ids), size=(self.e["n_boot"], len(self.ids)))

    def gini(self):
        """(texts, positions) Gini index of the target's law at every position of the committed texts."""
        if self.ids is None or not all(i in self.src_one and "gini_pos" in self.src_one[i] for i in self.ids):
            return None
        return np.array([self.src_one[i]["gini_pos"] for i in self.ids], dtype=np.float64)


def rounds_of(m: np.ndarray, n_new: int) -> np.ndarray:
    NT, NR, _, NS = m.shape
    R = np.zeros((NT, NR, NS))
    for i in range(NT):
        for ri in range(NR):
            for si in range(NS):
                R[i, ri, si] = C.walk_rounds(m[i, ri, :, si], n_new)
    return R


def gains(tot: np.ndarray, i0: int) -> np.ndarray:
    """Gain in tokens per round over 'nothing shared': rounds_none / rounds_rule - 1. tot (..., rules, sizes)."""
    return tot[..., i0:i0 + 1, :] / tot - 1


def kept(tot: np.ndarray, rules, r: str, si: list) -> np.ndarray:
    """Share of the gain of full sharing kept by rule r, pooled over the tree sizes si:
    mean over sizes of the gains of r, divided by the mean over sizes of the gains of full sharing."""
    g = gains(tot, rules.index("none"))
    return g[..., rules.index(r), :][..., si].mean(-1) / g[..., rules.index("full"), :][..., si].mean(-1)


# --------------------------------------------------------------------------- sections
def sec_arm(arm: Arm) -> dict:
    e, A = arm.e, arm.A
    T = {"arm": {k: A.get(k) for k in ("target", "drafters", "temp", "top_p", "alphas", "dtype", "src", "cal", "test", "n_test")},
         "calibration": None, "one_step": None, "trees": {}, "checks": {}}
    cp = os.path.join(adir(arm.out, A["src"]), "calib.json")
    if os.path.exists(cp):
        T["calibration"] = read_json(cp)
    one = list(arm.one.values())
    names = C.rule_names(A["alphas"])
    if one:
        keys = [k for k in one[0] if k not in ("id", "gini_pos")]
        T["one_step"] = {"n_texts": len(one), **{k: _ci([r[k] for r in one]) for k in keys}}
        for a in A["alphas"]:                                        # known truth: E ||P_S||^2 = 1 - alpha * Gini, every context
            T["checks"][f"self_agreement_ssg{a:g}"] = _z([r[f"self_agreement|ssg{a:g}"] - (1 - a * r["gini"]) for r in one])
        T["checks"]["tf_match"] = _ci([r["tf_match"] for r in one])
    if arm.ids is None:
        return T
    rules, sizes, NT = arm.rules, arm.sizes, len(arm.ids)
    i0 = rules.index("none")
    for d, R in arm.rounds.items():
        tot, bt = R.sum(0), R[arm.idx].sum(1)                        # (rules, sizes), (boot, rules, sizes)
        g, gb = gains(tot, i0), gains(bt, i0)
        res = {"n_texts": NT, "n_new": arm.n_new, "rules": rules, "sizes": {}}
        for si, n in enumerate(sizes):
            row = {"tokens_per_round": {r: float(NT * arm.n_new / tot[ri, si]) for ri, r in enumerate(rules)},
                   "gain": {r: [float(g[ri, si]), _pct(gb[:, ri, si], 2.5), _pct(gb[:, ri, si], 97.5)] for ri, r in enumerate(rules) if r != "none"},
                   "target_calls_avoided": {r: float(1 - tot[ri, si] / tot[i0, si]) for ri, r in enumerate(rules) if r != "none"},
                   "retention": {}}
            if "full" in rules:
                jf = rules.index("full")
                for ri, r in enumerate(rules):
                    if r in ("none", "full"):
                        continue
                    ok = gb[:, jf, si] > 0
                    rb = gb[ok, ri, si] / gb[ok, jf, si]
                    row["retention"][r] = {"point": float(g[ri, si] / g[jf, si]) if g[jf, si] > 0 else None,
                                           "ci95": [_pct(rb, 2.5), _pct(rb, 97.5)] if ok.sum() > 10 else None,
                                           "gain_minus_0.8_full": [float(g[ri, si] - 0.8 * g[jf, si]),
                                                                   _pct(gb[:, ri, si] - 0.8 * gb[:, jf, si], 2.5),
                                                                   _pct(gb[:, ri, si] - 0.8 * gb[:, jf, si], 97.5)]}
            res["sizes"][str(n)] = row
        T["trees"][d] = res
        if 1 in sizes and arm.src_one and all(i in arm.src_one for i in arm.ids):
            # the first node of a tree is the one-token proposal: realized frequency against the exact probability
            # (ideal drafter: the exact value is the one-token value of an ideal drafter, computed with the source arm)
            z, pre = {}, ("ideal" if A.get("ideal_scores") else d)
            for ri, r in enumerate(rules):
                if f"{pre}|{r}|k1" not in arm.src_one[arm.ids[0]]:
                    continue
                first = arm.trees[d][:, ri, :, sizes.index(1)].mean(1)
                ex = np.array([arm.src_one[i][f"{pre}|{r}|k1"] for i in arm.ids])
                z[r] = {"tree": float(first.mean()), "one_step": float(ex.mean()), **_z(first - ex)}
            T["checks"][f"tree_first_node_vs_one_step|{d}"] = z
    return T


def sec_retention(arms: dict, hyp: dict) -> dict:
    """H12: share of the gain of full sharing kept at each price, pooled over tree sizes, against 1 - alpha^2."""
    out = {"statement": "share kept (pooled over tree sizes, mean of the conditions) = 1 - alpha^2 within the tolerance, for each new price",
           "sizes": hyp["sizes"], "tolerance": hyp["tolerance"], "conditions": [], "alphas": {}}
    conds = [(a, d) for a in hyp["arms"] if a in arms for d in arms[a].A["drafters"] if d in arms[a].rounds]
    expected = [(a, d) for a in hyp["arms"] for d in (arms[a].A["drafters"] if a in arms else ["?"])]
    out["conditions"] = [f"{a}|{d}" for a, d in conds]
    out["complete"] = len(conds) == len(expected) and len(conds) > 0 and "?" not in [d for _, d in expected]
    for al in hyp["old_alphas"] + hyp["new_alphas"]:
        r = f"ssg{al:g}"
        per, boots = {}, []
        for a, d in conds:
            arm = arms[a]
            if r not in arm.rules or "full" not in arm.rules:
                continue
            si = [arm.sizes.index(n) for n in hyp["sizes"]]
            R = arm.rounds[d]
            p = float(kept(R.sum(0), arm.rules, r, si))
            b = kept(R[arm.idx].sum(1), arm.rules, r, si)
            per[f"{a}|{d}"] = [p, _pct(b, 2.5), _pct(b, 97.5)]
            boots.append(b)
        if not per:
            continue
        mean = float(np.mean([v[0] for v in per.values()]))
        mb = np.mean(np.stack(boots), 0)                             # same resampled texts for the two drafters of an arm
        pred = 1 - al * al
        out["alphas"][f"{al:g}"] = {"price": 1 / al, "prediction": pred, "per_condition": per, "mean": mean,
                                    "mean_ci95": [_pct(mb, 2.5), _pct(mb, 97.5)], "abs_error": abs(mean - pred),
                                    "within_tolerance": abs(mean - pred) <= hyp["tolerance"], "new": al in hyp["new_alphas"]}
    new = [out["alphas"].get(f"{al:g}") for al in hyp["new_alphas"]]
    out["holds"] = (all(v["within_tolerance"] for v in new) if all(v is not None for v in new) else None) if out["complete"] else None
    if out["holds"] is None and any(v is not None and not v["within_tolerance"] for v in new):
        out["holds_on_available_data"] = False
    return out


def sec_h11(arms: dict, hyp: dict, name: str, need_min_gain: bool) -> dict:
    H = {"arm": hyp["arm"], "rule": f"ssg{hyp['alpha']:g}", "sizes": hyp["sizes"], "min_gain": hyp.get("min_gain"),
         "min_retention": hyp["min_retention"], "drafters": {}}
    arm = arms.get(hyp["arm"])
    drafters = arm_of(arm.cfg, hyp["arm"])["drafters"] if arm else []
    for d in drafters:
        if arm is None or d not in arm.rounds:
            H["drafters"][d] = {"available": False, "holds": None}
            continue
        R, rules = arm.rounds[d], arm.rules
        i0, jr, jf = rules.index("none"), rules.index(H["rule"]), rules.index("full")
        g, gb = gains(R.sum(0), i0), gains(R[arm.idx].sum(1), i0)
        per = {}
        for n in hyp["sizes"]:
            si = arm.sizes.index(n)
            row = {"gain": [float(g[jr, si]), _pct(gb[:, jr, si], 2.5), _pct(gb[:, jr, si], 97.5)],
                   "gain_full": [float(g[jf, si]), _pct(gb[:, jf, si], 2.5), _pct(gb[:, jf, si], 97.5)],
                   "c2_ci_above_zero": bool(_pct(gb[:, jr, si], 2.5) > 0),
                   "c3_keeps_min_share_of_full_gain": bool(g[jr, si] >= hyp["min_retention"] * g[jf, si])}
            cs = ["c2_ci_above_zero", "c3_keeps_min_share_of_full_gain"]
            if need_min_gain:
                row["c1_gain_at_least_min"] = bool(g[jr, si] >= hyp["min_gain"])
                cs.append("c1_gain_at_least_min")
            row["all"] = all(row[c] for c in cs)
            per[str(n)] = row
        H["drafters"][d] = {"available": True, "per_size": per, "holds": all(v["all"] for v in per.values())}
    avail = [v for v in H["drafters"].values() if v["available"]]
    H["complete"] = len(avail) == len(drafters) and len(drafters) > 0
    H["holds"] = any(v["holds"] for v in avail) if avail else None
    if not H["complete"] and not H["holds"]:
        H["holds"] = None                                            # a missing drafter leaves a failed test undecided
    H["holds_for_every_drafter"] = all(v["holds"] for v in avail) if H["complete"] else None
    return H


def sec_exchange(arms: dict, hyp: dict, extra: list) -> dict:
    """H14: on real pairs of models, E_S KL(P_S || Q_S) = KL(P || Q) / alpha (T3a), over whole responses.
    Per text, the values are means over the positions of the response. The pre-registered ratio pools, for each price,
    the conditions (arm x drafter) of the primary arms; the ratio of every condition is reported next to it."""
    out = {"statement": "for each price, (divergence of an SSG round) / (ordinary divergence / alpha), pooled over the conditions, within the tolerance",
           "tolerance": hyp["tolerance"], "arms": {}, "alphas": {}}
    pool, n_expected = {}, 0
    for a in hyp["arms"] + [x for x in extra if x not in hyp["arms"]]:
        primary = a in hyp["arms"]
        if a not in arms:
            n_expected += 2 * int(primary)
            continue
        arm = arms[a]
        ids = sorted(arm.one)
        one = [arm.one[i] for i in ids]
        rng = np.random.default_rng([SEED, 14, int(arm.A["code"]), len(one)])
        idx = rng.integers(0, max(1, len(one)), size=(arm.e["n_boot"], len(one)))
        res = {}
        for d in arm.A["drafters"]:
            n_expected += int(primary)
            if not one or f"kl|{d}" not in one[0]:
                continue
            kl = np.array([r[f"kl|{d}"] for r in one])
            res[d] = {"kl_per_token": _ci(kl), "alphas": {}}
            for al in arm.A["alphas"]:
                ks = np.array([r[f"kl|{d}|ssg{al:g}"] for r in one])
                rb = ks[idx].mean(1) / (kl[idx].mean(1) / al)
                res[d]["alphas"][f"{al:g}"] = {"ratio": float(ks.mean() / (kl.mean() / al)), "ci95": [_pct(rb, 2.5), _pct(rb, 97.5)], **_z(ks - kl / al)}
                if primary:
                    pool.setdefault(al, []).append((ks.sum(), kl.sum() / al, ks[idx].sum(1), kl[idx].sum(1) / al))
        out["arms"][a] = res
    ok_all = True
    for al, v in sorted(pool.items(), reverse=True):
        ratio = float(sum(x[0] for x in v) / sum(x[1] for x in v))
        rb = sum(x[2] for x in v) / sum(x[3] for x in v)
        w = abs(ratio - 1) <= hyp["tolerance"]
        out["alphas"][f"{al:g}"] = {"price": 1 / al, "conditions": len(v), "ratio": ratio, "ci95": [_pct(rb, 2.5), _pct(rb, 97.5)], "within_tolerance": bool(w)}
        ok_all = ok_all and w
    out["complete"] = bool(pool) and all(len(v) == n_expected for v in pool.values())
    out["holds"] = bool(ok_all) if out["complete"] else (False if (pool and not ok_all) else None)
    return out


def sec_budget(arm: Arm) -> dict | None:
    """T5 on the measured rounds: mean over all round starts of the sum, over the accepted positions, of
    -ln(1 - g_i / price) must not exceed 2 + ln N (N nodes is at least the number of leaves)."""
    G = arm.gini()
    if G is None:
        return None
    out = {}
    for d, m in arm.trees.items():
        res = {}
        for ri, r in enumerate(arm.rules):
            k = price(r)
            h = G if not math.isfinite(k) else -np.log1p(-np.minimum(G / k, 1 - 1e-9))
            Hc = np.concatenate([np.zeros((G.shape[0], 1)), np.cumsum(h, 1)], 1)
            Gc = np.concatenate([np.zeros((G.shape[0], 1)), np.cumsum(G, 1)], 1)
            t = np.arange(arm.n_new)[None, :]
            row = {}
            for si, n in enumerate(arm.sizes):
                end = np.minimum(t + m[:, ri, :, si], arm.n_new)
                keep = slice(0, arm.n_new - n + 1)                    # round starts that cannot reach the end of the text
                b = (np.take_along_axis(Hc, end, 1) - Hc[:, :-1])[:, keep]
                gs = (np.take_along_axis(Gc, end, 1) - Gc[:, :-1])[:, keep]
                bound = 2 + math.log(n)
                row[str(n)] = {"resolved_gini": float(gs.mean()), "accepted": float(m[:, ri, keep, si].mean()), "starts_per_text": int(b.shape[1])}
                if math.isfinite(k):
                    row[str(n)].update({"mean": float(b.mean()), "bound": bound, "ratio": float(b.mean() / bound),
                                        "linear_bound": k * bound, "linear_ratio": float(gs.mean() / (k * bound))})
            res[r] = row
        out[d] = res
    return out


def sec_std(arm: Arm) -> dict | None:
    """Reference that trusts the drafter (not robust): standard test on a sampled chain of gamma tokens, against the
    robust rules with a tree of gamma nodes, at the same round starts. Tokens per round = 1 + accepted draft tokens."""
    out = {}
    for d in arm.A["drafters"]:
        recs = {r["id"]: r for r in read_jsonl(os.path.join(arm.dir, f"std_{d}.jsonl"))}
        if not recs or d not in arm.trees or not all(i in recs for i in arm.ids):
            continue
        starts = recs[arm.ids[0]]["starts"]
        m = arm.trees[d]
        res = {"n_texts": len(arm.ids), "starts_per_text": len(starts),
               "accept_first_token": _ci([np.mean(recs[i]["accept_first"]) for i in arm.ids]), "chains": {}}
        if arm.one and all(i in arm.one for i in arm.ids):
            res["one_step_standard_all_positions"] = _ci([arm.one[i][f"{d}|standard"] for i in arm.ids])
        for g in arm.e["std"]["report"]:
            if f"acc{g}" not in recs[arm.ids[0]] or g not in arm.sizes:
                continue
            si = arm.sizes.index(g)
            s = 1 + np.array([np.mean(recs[i][f"acc{g}"]) for i in arm.ids])
            row = {"standard": _ci(s), "rules": {}}
            for ri, r in enumerate(arm.rules):
                v = 1 + m[:, ri, :, si][:, starts].mean(1)
                dv = v - s
                db = dv[arm.idx].mean(1)
                row["rules"][r] = {"tokens_per_round": _ci(v), "minus_standard": [float(dv.mean()), _pct(db, 2.5), _pct(db, 97.5)]}
            res["chains"][str(g)] = row
        out[d] = res
    return out or None


def sec_fp(arms: dict, name: str, ctrl: dict) -> dict | None:
    """Full-precision control: the same texts, noise and calibration as the source arm, drafters and target in fp32."""
    if name not in arms or arms[name].ids is None:
        return None
    fp = arms[name]
    src = arms.get(fp.A["src"])
    if src is None or src.ids is None:
        return None
    pos = [src.ids.index(i) for i in fp.ids]
    out = {"n_texts": len(fp.ids), "source": fp.A["src"], "max_abs_gain_difference": ctrl["max_abs_gain_difference"], "drafters": {}}
    ok_all, seen = True, 0
    for d in fp.A["drafters"]:
        if d not in fp.rounds or d not in src.rounds:
            continue
        seen += 1
        rs = [src.rules.index(r) for r in fp.rules]
        Rb, Rf = src.rounds[d][pos][:, rs], fp.rounds[d]
        mb, mf = src.trees[d][pos][:, rs], fp.trees[d]
        i0 = fp.rules.index("none")
        gb_, gf_ = gains(Rb.sum(0), i0), gains(Rf.sum(0), i0)
        bb, bf = gains(Rb[fp.idx].sum(1), i0), gains(Rf[fp.idx].sum(1), i0)
        res = {"share_of_starts_with_different_count": float((mb != mf).mean()), "sizes": {}}
        for n in ctrl["sizes"]:
            si = fp.sizes.index(n)
            row = {}
            for ri, r in enumerate(fp.rules):
                if r == "none":
                    row[r] = {"tokens_per_round_source": float(len(fp.ids) * fp.n_new / Rb.sum(0)[ri, si]),
                              "tokens_per_round_full_precision": float(len(fp.ids) * fp.n_new / Rf.sum(0)[ri, si])}
                    continue
                dg = bf[:, ri, si] - bb[:, ri, si]
                w = abs(gf_[ri, si] - gb_[ri, si]) <= ctrl["max_abs_gain_difference"]
                row[r] = {"gain_source": float(gb_[ri, si]), "gain_full_precision": float(gf_[ri, si]),
                          "difference": [float(gf_[ri, si] - gb_[ri, si]), _pct(dg, 2.5), _pct(dg, 97.5)], "within": bool(w)}
                if r in ctrl["rules"]:
                    ok_all = ok_all and w
            res["sizes"][str(n)] = row
        out["drafters"][d] = res
    out["holds"] = bool(ok_all) if seen == len(fp.A["drafters"]) else None
    return out


def sec_throughput(arms: dict, out_dir: str, e: dict) -> dict | None:
    """Throughput model from measured component times (E13 task TIM) and the measured tokens per round.
    One round with a tree of N nodes: N drafter steps one after the other, one target pass over N tokens, one network
    round trip (2 x delay), and the public noise of the positions written. Without speculation: one target step per token."""
    p = os.path.join(out_dir, "E13", "timing.json")
    hyp = e["hyp"]["H16"]
    if not os.path.exists(p) or hyp["arm"] not in arms or arms[hyp["arm"]].ids is None:
        return None
    tim, arm = read_json(p), arms[hyp["arm"]]
    ms = tim["ms"]
    tT = {int(k): v for k, v in ms[arm.A["target"]].items()}
    noise = ms["noise_per_position"]["one_price"]
    NT, rules, sizes = len(arm.ids), arm.rules, [n for n in arm.sizes if n in tT]
    i0, rule = rules.index("none"), f"ssg{hyp['alpha']:g}"
    out = {"timing": tim, "model": "round = N * drafter_step + target_pass(N) + 2 * delay + noise * tokens (rules with public noise)",
           "autoregressive_tokens_per_s": 1000.0 / tT[1], "drafters": {}}
    ok_all, seen = True, 0
    for d, R in arm.rounds.items():
        seen += 1
        td = ms[d]["1"]
        tot, bt = R.sum(0), R[arm.idx].sum(1)
        tau = NT * arm.n_new / tot                                    # (rules, sizes) tokens per round
        taub = NT * arm.n_new / bt
        res = {"drafter_step_ms": td, "server_ms_per_token": {r: {str(n): float(tT[n] / tau[ri, arm.sizes.index(n)]) for n in sizes} for ri, r in enumerate(rules)},
               "delays": {}}
        for dl in e["throughput"]["delays_ms"]:
            row = {}
            for ri, r in enumerate(rules):
                tps = {n: 1000.0 * tau[ri, arm.sizes.index(n)] / (n * td + tT[n] + 2 * dl + (0 if r == "none" else noise) * tau[ri, arm.sizes.index(n)]) for n in sizes}
                best = max(tps, key=tps.get)
                row[r] = {"best_N": best, "tokens_per_s": float(tps[best])}
            for r in rules:
                if r == "none":
                    continue
                ri, n1, n0 = rules.index(r), row[r]["best_N"], row["none"]["best_N"]
                s1, s0 = arm.sizes.index(n1), arm.sizes.index(n0)
                f1 = taub[:, ri, s1] / (n1 * td + tT[n1] + 2 * dl + noise * taub[:, ri, s1])
                f0 = taub[:, i0, s0] / (n0 * td + tT[n0] + 2 * dl)
                gb = f1 / f0 - 1
                row[r]["gain_over_none"] = [float(row[r]["tokens_per_s"] / row["none"]["tokens_per_s"] - 1), _pct(gb, 2.5), _pct(gb, 97.5)]
            res["delays"][str(dl)] = row
        out["drafters"][d] = res
        g = res["delays"].get(str(hyp["delay_ms"]), {}).get(rule, {}).get("gain_over_none")
        ok_all = ok_all and g is not None and g[1] > 0
    out["H16"] = {"statement": f"at {hyp['delay_ms']} ms of one-way network delay, the modelled throughput of {rule} exceeds that of nothing shared "
                               "(each at its best tree size), 95% interval above 0, for every drafter",
                  "holds": bool(ok_all) if seen == len(arm.A["drafters"]) else None}
    return out


def sec_x12(cfg: dict, out_dir: str) -> dict | None:
    """H15: cost of extraction under SSG relative to private sampling, second family against the first, same design."""
    x, c6 = cfg["E13"]["x12"], cfg["E6"]
    fams = {}
    for fam in x["families"]:
        d = os.path.join(out_dir, "X12", fam, "E6")
        if not os.path.exists(os.path.join(d, "extraction_summary.json")):
            continue
        S = read_json(os.path.join(d, "extraction_summary.json"))
        raw = torch.load(os.path.join(d, "extraction_raw.pt"))
        res = {"err": {("private" if k == "private_mle" else k): v for k, v in raw["err"].items()}, "fallback": raw["fallback"], "checkpoints": raw["checkpoints"]}
        prim = X.summarize(res, x["eps_ladder"], n_gaps=c6["K_primary"] - 1)
        fams[fam] = {"n_contexts": S["n_contexts"], "max_rounds": max(raw["checkpoints"]), "top1_prob_median": S["top1_prob_median"],
                     "slope": {k: prim["slope"][k] for k in prim["slope"]}, "rounds_to_eps": prim["rounds_to_eps"],
                     "ratio_private_over": prim["ratio_private_over"], "_res": res}
    if not fams:
        return None
    methods = [f"ssg_{a}" for a in x["alphas"]]
    eps_star = None
    for eps in x["eps_ladder"]:                                      # first precision reached by private sampling and by SSG in every family
        if all(isinstance(f["ratio_private_over"][m][str(eps)], float) for f in fams.values() for m in methods):
            eps_star = eps
            break
    out = {"statement": f"extraction-cost ratios (rounds of private sampling / rounds under SSG) of the second family within {int(100 * x['tolerance'])}% "
                        "of those of the first family measured in the same run, for each alpha, at the first precision of the ladder reached by all",
           "eps_ladder": x["eps_ladder"], "eps_used": eps_star, "tolerance": x["tolerance"], "families": {}, "alphas": {},
           "archived_E6b_qwen_200_contexts_2e15_rounds_eps_0.1": {"0.5": 1.9751044179211314, "0.2": 4.313916621865045}}
    if eps_star is not None:
        for fam, f in fams.items():
            f["ci95_at_eps_used"] = {m: X.bootstrap_ratio(f["_res"], eps_star, c6["K_primary"] - 1, method=m, n_boot=x["n_boot"], seed=7) for m in methods}
    for fam, f in fams.items():
        f.pop("_res")
        out["families"][fam] = f
    names = list(x["families"])
    ok, complete = True, eps_star is not None and all(n in fams for n in names)
    if complete:
        first, second = names[0], names[1]
        for a, m in zip(x["alphas"], methods):
            r1, r2 = fams[first]["ratio_private_over"][m][str(eps_star)], fams[second]["ratio_private_over"][m][str(eps_star)]
            w = abs(r2 / r1 - 1) <= x["tolerance"]
            out["alphas"][f"{a:g}"] = {"price": 1 / a, first: r1, second: r2, "second_over_first": r2 / r1, "within_tolerance": bool(w)}
            ok = ok and w
    out["holds"] = bool(ok) if complete else None
    return out


# --------------------------------------------------------------------------- driver
def analyze(cfg: dict, out: str, log=print) -> dict:
    e = cfg["E13"]
    S = {"mode": cfg.get("mode"), "version": cfg.get("version"), "errors": {}, "arms": {}}

    def run(name, fn, *a):
        try:
            r = fn(*a)
            log(f"analysis: {name} done")
            return r
        except Exception:
            S["errors"][name] = traceback.format_exc()
            log(f"ANALYSIS section {name} failed:\n{S['errors'][name]}")
            return None

    arms = {}
    for name in e["arms"]:
        A = run(f"load|{name}", Arm, cfg, out, name)
        if A is not None and (A.ids is not None or A.one):
            arms[name] = A
    for name, arm in arms.items():
        T = run(f"arm|{name}", sec_arm, arm) or {}
        T["budget_T5"] = run(f"budget|{name}", sec_budget, arm)
        T["standard_reference"] = run(f"std|{name}", sec_std, arm)
        S["arms"][name] = T
    hyp = e["hyp"]
    S["H11r"] = run("H11r", sec_h11, arms, hyp["H11r"], "H11r", True)
    S["H12"] = run("H12", sec_retention, arms, hyp["H12"])
    S["H13"] = run("H13", sec_h11, arms, hyp["H13"], "H13", False)
    S["H14"] = run("H14", sec_exchange, arms, hyp["H14"], [n for n in arms if arms[n].A.get("top_p") is None and "dtype" not in e["arms"][n]])
    S["FP"] = run("FP", sec_fp, arms, "FP", {"sizes": hyp["H11r"]["sizes"], "rules": [f"ssg{hyp['H11r']['alpha']:g}", "full"], "max_abs_gain_difference": 0.01})
    S["throughput"] = run("throughput", sec_throughput, arms, out, e)
    S["H15"] = run("H15", sec_x12, cfg, out)
    if "OL" in arms:
        S["H17"] = run("H17", sec_h11, arms, {"arm": "OL", "alpha": 0.2, "sizes": hyp["H13"]["sizes"], "min_retention": 0.8}, "OL", False)
    write_json(os.path.join(out, "summary_e13.json"), S)
    return S
