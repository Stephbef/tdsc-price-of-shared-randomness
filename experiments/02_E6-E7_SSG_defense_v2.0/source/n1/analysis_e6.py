"""Analysis of E6/E7 against the pre-registered hypotheses H5-H8 (PREREGISTRATION_E6.md)."""
from __future__ import annotations

import json
import math
import os

import torch

from .runtime import read_json, read_jsonl, write_json


def _boot_mean_ci(vals: list[float], n_boot: int = 1000, seed: int = 0):
    t = torch.tensor(vals, dtype=torch.float64)
    if t.numel() == 0:
        return float("nan"), [float("nan"), float("nan")]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, t.numel(), (n_boot, t.numel()), generator=g)
    bm = t[idx].mean(1)
    return float(t.mean()), [float(torch.quantile(bm, 0.025)), float(torch.quantile(bm, 0.975))]


def _e6a(cfg, out):
    path = os.path.join(out, "E6", "acceptance.jsonl")
    recs = read_jsonl(path) if os.path.exists(path) else []
    if not recs:
        return None, None
    alphas = cfg["E6"]["alphas"]
    S = {"n_prompts": len(recs), "n_positions": sum(len(r["pos"]) for r in recs), "pairs": {}}
    h5_all = True
    h5_detail = {}
    c4_viol, c4_tot, self_z = 0, 0, []
    for pair in ("d1", "d2"):
        rows = {}
        per_prompt = {k: [] for k in ["private", "gumbel", "leviathan"]}
        for r in recs:
            for k in per_prompt:
                per_prompt[k].append(sum(p[pair][k] for p in r["pos"]) / len(r["pos"]))
        base = {k: _boot_mean_ci(v) for k, v in per_prompt.items()}
        rows["exact"] = {k: {"mean": m, "ci95": ci} for k, (m, ci) in base.items()}
        for a in alphas:
            ssg_v, ts_v, diff_v, ret_v = [], [], [], []
            for r in recs:
                s = sum(p["ssg"][str(a)][pair] for p in r["pos"]) / len(r["pos"])
                ts = sum((1 - a) * p[pair]["gumbel"] + a * p[pair]["private"] for p in r["pos"]) / len(r["pos"])
                ssg_v.append(s)
                ts_v.append(ts)
                diff_v.append(s - ts)
                for p in r["pos"]:
                    sig = min(p["sigma_P"], p[pair]["sigma_Q"])
                    se = p["ssg"][str(a)][f"{pair}_se"]
                    c4_tot += 1
                    if p["ssg"][str(a)][pair] < p[pair]["gumbel"] - a * sig - 4 * (se if math.isfinite(se) else 0):
                        c4_viol += 1
                    if pair == "d1":
                        sse = p["ssg"][str(a)]["self_se"]
                        if sse and math.isfinite(sse) and sse > 0:
                            self_z.append((p["ssg"][str(a)]["self"] - p["ssg"][str(a)]["self_theory"]) / sse)
            mG, mP = base["gumbel"][0], base["private"][0]
            m_s, ci_s = _boot_mean_ci(ssg_v)
            m_t, ci_t = _boot_mean_ci(ts_v)
            m_d, ci_d = _boot_mean_ci(diff_v)
            rows[f"alpha_{a}"] = {"ssg": {"mean": m_s, "ci95": ci_s}, "ts_equal_selfgain": {"mean": m_t, "ci95": ci_t},
                                  "ssg_minus_ts": {"mean": m_d, "ci95": ci_d},
                                  "gain_retained_vs_gumbel": (m_s - mP) / (mG - mP) if mG > mP else float("nan")}
            if a in cfg["E6"]["h5_alphas"]:
                ok = ci_d[0] > 0
                h5_detail[f"{pair}_alpha{a}"] = {"diff_mean": m_d, "ci95": ci_d, "holds": ok}
                h5_all = h5_all and ok
        S["pairs"][pair] = rows
    S["lemmaC4_violations"] = {"violations": c4_viol, "total": c4_tot}
    zt = torch.tensor(self_z, dtype=torch.float64) if self_z else torch.zeros(1)
    S["self_agreement_check"] = {"mean_z": float(zt.mean()), "sd_z": float(zt.std()) if zt.numel() > 1 else float("nan"), "n": len(self_z)}
    H5 = {"statement": "SSG_alpha acceptance > time-sharing acceptance at equal self-gain (lambda = 1 - alpha), "
                       "95% bootstrap CI over prompts of the mean difference above 0, for both drafters and every alpha in h5_alphas",
          "detail": h5_detail, "holds": h5_all}
    return S, H5


def _rounds(summ, method, eps):
    return summ["rounds_to_eps"].get(method, {}).get(str(eps))


def _e6b(cfg, out):
    p = os.path.join(out, "E6", "extraction_summary.json")
    if not os.path.exists(p):
        return None, None, None
    S = read_json(p)
    prim = S["primary"]
    ck_max = max(prim["checkpoints"])
    lo, hi = cfg["E6"]["h6_slope_range"]
    eps = cfg["E6"]["h_eps"]
    eps_used = eps if _rounds(prim, "private", eps) is not None else cfg["E6"]["h_eps_fallback"]
    h6 = {}
    ok6 = True
    for a in cfg["E6"]["h6_alphas"]:
        m = f"ssg_{a}"
        sl = prim["slope"].get(m, float("nan"))
        r_s, r_p = _rounds(prim, m, eps_used), _rounds(prim, "private", eps_used)
        ratio = (r_s / r_p) if (r_s is not None and r_p is not None) else None
        okr = ratio is not None and a / 3 <= ratio <= 3 * a
        oks = math.isfinite(sl) and lo <= sl <= hi
        h6[m] = {"slope": sl, "rounds_ssg": r_s, "rounds_private_mle": r_p, "ratio": ratio,
                 "ratio_range": [a / 3, 3 * a], "slope_ok": oks, "ratio_ok": okr}
        ok6 = ok6 and oks and okr
    H6 = {"statement": f"SSG keeps the private rate: slope in [{lo}, {hi}] and rounds(eps)_SSG / rounds(eps)_private "
                       f"in [alpha/3, 3 alpha] (eps = {eps}, fallback {cfg['E6']['h_eps_fallback']} if private never reaches eps)",
          "eps_used": eps_used, "detail": h6, "holds": ok6}
    h7 = {}
    ok7 = True
    for a in cfg["E6"]["h7_alphas"]:
        lam = round(1 - a, 6)
        ms, mt = f"ssg_{a}", f"ts_{lam}"
        r_s, r_t = _rounds(prim, ms, eps), _rounds(prim, mt, eps)
        if r_t is None:
            ratio, ok = None, False
        elif r_s is None:
            ratio, ok = f">{ck_max / r_t:.3g}", ck_max / r_t >= 2
        else:
            ratio, ok = r_s / r_t, r_s / r_t >= 2
        h7[f"alpha{a}_vs_lambda{lam}"] = {"rounds_ssg": r_s, "rounds_ts": r_t, "ratio": ratio, "holds": ok}
        ok7 = ok7 and ok
    H7 = {"statement": f"at equal self-gain, extraction from SSG needs >= 2x the rounds of time-sharing (eps = {eps})",
          "detail": h7, "holds": ok7}
    return S, H6, H7


def _e7(cfg, out):
    p = os.path.join(out, "E7", "attacker_summary.json")
    if not os.path.exists(p):
        return None, None
    S = read_json(p)
    rate = S["reconstruction"]["rate"]
    sl_s = S["primary"]["slope"].get("seeded", float("nan"))
    sl_p = S["primary"]["slope"].get("private", float("nan"))
    h = cfg["E7"]
    ok = rate >= h["h8_min_rate"] and math.isfinite(sl_s) and sl_s <= h["h8_seeded_slope_max"] \
        and math.isfinite(sl_p) and sl_p >= h["h8_private_slope_min"]
    H8 = {"statement": f"seeded-sampler noise is reconstructed bit-exactly in >= {h['h8_min_rate']} of requests, "
                       f"seeded transcripts give slope <= {h['h8_seeded_slope_max']}, unseeded >= {h['h8_private_slope_min']}",
          "reconstruction_rate": rate, "slope_seeded": sl_s, "slope_unseeded": sl_p, "holds": bool(ok)}
    return S, H8


def analyze(cfg: dict, out: str) -> dict:
    A, H5 = _e6a(cfg, out)
    B, H6, H7 = _e6b(cfg, out)
    C7, H8 = _e7(cfg, out)
    cost_p = os.path.join(out, "E6", "cost.json")
    cost = read_json(cost_p) if os.path.exists(cost_p) else None
    summary = {"mode": cfg.get("mode"), "E6a": A, "H5": H5, "E6b": B, "H6": H6, "H7": H7, "E6c": cost, "E7": C7, "H8": H8}
    write_json(os.path.join(out, "summary_e6.json"), summary)
    md = ["# TDSC N1 — E6/E7 results (" + str(cfg.get("mode")) + ")", ""]
    for name, H in [("H5", H5), ("H6", H6), ("H7", H7), ("H8", H8)]:
        if H is None:
            md.append(f"- **{name}**: missing component (counts as not established)")
        else:
            md.append(f"- **{name}** = {H['holds']} — {H['statement']}")
    md.append("")
    if A:
        md.append("## E6a — acceptance (mean over prompts, 95% bootstrap CI)")
        for pair, rows in A["pairs"].items():
            ex = rows["exact"]
            md.append(f"\n**{pair}**: Leviathan {ex['leviathan']['mean']:.4f}, Gumbel {ex['gumbel']['mean']:.4f}, private {ex['private']['mean']:.4f}\n")
            md.append("| alpha | SSG | TS (lambda = 1 - alpha) | SSG - TS [CI] | gain retained vs Gumbel |")
            md.append("|---|---|---|---|---|")
            for a in cfg["E6"]["alphas"]:
                r = rows[f"alpha_{a}"]
                md.append(f"| {a} | {r['ssg']['mean']:.4f} | {r['ts_equal_selfgain']['mean']:.4f} | "
                          f"{r['ssg_minus_ts']['mean']:+.4f} [{r['ssg_minus_ts']['ci95'][0]:+.4f}, {r['ssg_minus_ts']['ci95'][1]:+.4f}] | "
                          f"{r['gain_retained_vs_gumbel']:.3f} |")
        md.append(f"\nLemma C.4 check: {A['lemmaC4_violations']}; self-agreement z: {A['self_agreement_check']}")
    if B:
        prim = B["primary"]
        md.append("\n## E6b — extraction (primary gaps, median abs error)")
        md.append("| transcript | slope | rounds eps=0.1 | eps=0.05 | eps=0.02 |")
        md.append("|---|---|---|---|---|")
        for m in prim["slope"]:
            r = prim["rounds_to_eps"][m]
            md.append(f"| {m} | {prim['slope'][m]:.3f} | {r.get('0.1')} | {r.get('0.05')} | {r.get('0.02')} |")
        md.append(f"\nNote: {B['note']}")
    if cost:
        md.append("\n## E6c — cost (microseconds per sampling step)")
        md.append("```\n" + json.dumps(cost["rows"], indent=1) + "\n```")
    if C7:
        md.append("\n## E7 — seeded-sampler emulation")
        md.append(f"Reconstruction: {C7['reconstruction']} (attacker device: {C7['attacker_device']})")
        prim = C7["primary"]
        md.append("| transcript | slope | rounds eps=0.1 | eps=0.05 | eps=0.02 |")
        md.append("|---|---|---|---|---|")
        for m in prim["slope"]:
            r = prim["rounds_to_eps"][m]
            md.append(f"| {m} | {prim['slope'][m]:.3f} | {r.get('0.1')} | {r.get('0.05')} | {r.get('0.02')} |")
    with open(os.path.join(out, "report_e6.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    return summary
