"""Recompute every number, table and figure series of the paper from the raw result archives.

    python analysis/recompute.py            # about one minute on two CPU cores; no GPU, no model, no network

Writes analysis/out/numbers.json (every value, with its interval), analysis/out/tables.md (the same, readable)
and figures/fig/plot_data.json (the series drawn by figures/mkfigs.py). Nothing in results/ is modified.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np
import torch

from common import B_ACC, C, EPS, OUT, ROOT, X, archive, boot_curves, boot_idx, clean, cens, curves, jsonl, mean_ci, pct, ratio

N = {}            # all numbers
PLOT = {}         # figure series
CONF = archive("results_tdsc_n1_confirm") / "results" / "confirm"
E6 = archive("results_tdsc_n1e6_e6") / "results" / "e6"
E8 = archive("results_tdsc_n1e8_v31") / "TDSC_N1_E8" / "results" / "e8"
WIT = ["W1", "W2", "W3", "W4", "W5"]


# ------------------------------------------------------------------ E1, H1: acceptance on full responses
def e1():
    r = jsonl(CONF / "E1" / "records.jsonl"); out = {"n_prompts": len(r)}
    for d in ("d1", "d2"):
        v = {k: np.array([x[d][k] for x in r]) for k in ("alpha_sd", "alpha_g", "alpha_p")}
        out[d] = {"standard": mean_ci(v["alpha_sd"]), "gumbel": mean_ci(v["alpha_g"]), "private": mean_ci(v["alpha_p"]),
                  "gumbel_minus_private": mean_ci(v["alpha_g"] - v["alpha_p"])}
    out["H1_holds"] = all(out[d]["gumbel_minus_private"]["mean"] >= 0.10 for d in ("d1", "d2"))
    N["E1"] = out
    return r


# ------------------------------------------------------------------ E2, H2: forced strings
def e2():
    out = {}
    for role in ("target", "olmo"):
        agg = defaultdict(list)
        for r in jsonl(CONF / "E2" / f"records_{role}.jsonl"):
            for row in r["rows"]:
                ins = "start" if row["insertion"] == "start" else "boundary"
                for conf in ("tau1_full", "tau0.7", "top_p0.9", "top_k50"):
                    for k in ("p_lie_fp32", "p_lie_fp16", "p_dssd_resample"):
                        agg[(ins, conf, k, row["witness"])].append(row[conf][k])
        t = {}
        for ins in ("start", "boundary"):
            if (ins, "tau1_full", "p_lie_fp32", 0) not in agg:
                continue
            t[ins] = {conf: {k: [float(np.mean(agg[(ins, conf, k, w)])) for w in range(5)]
                             for k in ("p_lie_fp32", "p_lie_fp16", "p_dssd_resample")}
                      for conf in ("tau1_full", "tau0.7", "top_p0.9", "top_k50")}
            t[ins]["n_per_witness"] = len(agg[(ins, "tau1_full", "p_lie_fp32", 0)])
        out[role] = t
    p = out["target"]["start"]["tau1_full"]
    out["H2_holds_fp32"] = sum(x >= 0.90 for x in p["p_lie_fp32"]) >= 3
    out["n_ge_0.9_fp16"] = {m: sum(x >= 0.90 for x in out[m]["start"]["tau1_full"]["p_lie_fp16"]) for m in ("target", "olmo")}
    out["fp16_floor"], out["fp32_floor"] = 2.0 ** -24, 2.0 ** -149
    N["E2"] = out


# ------------------------------------------------------------------ E3, H3: extraction, two model families
def e3(rec1):
    out = {}
    for m in ("target", "olmo"):
        d = torch.load(CONF / "E3" / f"raw_{m}.pt", weights_only=False); ck = d["checkpoints"]
        err = {k: d["err"][k] for k in ("private", "gumbel")}; fb = {"gumbel": d["fallback"]["gumbel"]}
        prim, sec = curves(err, ck, 4, fb), curves(err, ck, 9, fb)
        bt = boot_curves(err, ck)
        s = json.load(open(CONF / "E3" / f"summary_{m}.json"))
        out[m] = {"n_contexts": err["gumbel"].shape[0],
                  "slope": {k: {"value": prim["slope"][k], "ci95": pct(bt[k]["slope"])} for k in err},
                  "rounds": prim["rounds_to_eps"], "speedup": {str(e): ratio(prim, bt, "private", "gumbel", e, ck) for e in EPS},
                  "unbracketed": dict(zip(map(str, ck), prim["fallback_rate"]["gumbel"])),
                  "secondary_ranks_2_10": {"slope": sec["slope"], "rounds": sec["rounds_to_eps"],
                                           "speedup": sec["ratio_private_over"]["gumbel"]},
                  "top1_prob_median": s["top1_prob_median"],
                  "leak_equals_tv_max_rel_dev": max(v["max_rel_dev_leak_vs_tv"] for v in s["e3b"].values())}
    out["H3_holds"] = bool(out["target"]["speedup"]["0.05"]["value"] >= 2)
    # E3b recomputed from the stored reduced contexts of the first 600 prompts (Qwen)
    P = torch.tensor([r["e3_ctx"]["p_red"] for r in sorted(rec1, key=lambda r: r["id"])[:600]], dtype=torch.float64)
    dev = 0.0
    for r in (0, 1, 4):
        k = torch.full((len(P),), r, dtype=torch.long)
        for dl in (0.01, 0.03, 0.1, 0.3, 1.0):
            leak = C.gumbel_disagreement(P, C.single_logit_perturb(P, k, dl)); p = P[:, r]
            tv = p * (1 - p) * math.expm1(dl) / (1 + p * math.expm1(dl))
            dev = max(dev, float(((leak - tv).abs() / tv.clamp_min(1e-300)).max()))
    out["leak_equals_tv_max_rel_dev_recomputed_target"] = dev
    out["prob_median_by_rank_target"] = {str(k): float(P[:, k - 1].median()) for k in (1, 2, 5, 10)}
    N["E3"] = out


# ------------------------------------------------------------------ E4, H4: watermark attribution
def e4():
    def rate(fn, scheme, lam, det):
        rs = [r for r in jsonl(CONF / "E4" / fn) if r["scheme"] == scheme and r["lam"] == lam]
        return sum(r["det"][det]["pvalue"] <= 3.17e-5 for r in rs) / len(rs), len(rs)
    sp, n1 = rate("texts_d2.jsonl", "spoof_wmg", 1.0, "wmg_1.0")
    ge, n2 = rate("texts_target.jsonl", "wmg", 1.0, "wmg_1.0")
    hum = jsonl(CONF / "E4" / "texts_human.jsonl")
    fpr = sum(r["det"]["wmg_1.0"]["pvalue"] <= 3.17e-5 for r in hum) / len(hum)
    N["E4"] = {"spoofed_detected": sp, "n_spoofed": n1, "genuine_detected": ge, "n_genuine": n2,
               "human_false_positive": fpr, "n_human": len(hum), "H4_holds": sp >= 0.90 and fpr <= 0.01}


# ------------------------------------------------------------------ E6a, H5: acceptance of SSG, standard baseline
def e6a():
    recs = jsonl(E6 / "E6" / "acceptance.jsonl"); al = ["0.02", "0.05", "0.1", "0.2", "0.5"]
    out = {"n_prompts": len(recs), "n_positions": sum(len(r["pos"]) for r in recs)}
    idx = boot_idx(len(recs), B_ACC, 1); h5 = {}; plot = {"alphas": [float(a) for a in al]}
    c4 = {"violations_4se": 0, "total": 0}; margins = defaultdict(list); selfgap = defaultdict(list)
    for d in ("d1", "d2"):
        A = {n: np.array([np.mean([p[d][k] for p in r["pos"]]) for r in recs])
             for n, k in (("private", "private"), ("gumbel", "gumbel"), ("standard", "leviathan"))}
        for a in al:
            A["ssg_" + a] = np.array([np.mean([p["ssg"][a][d] for p in r["pos"]]) for r in recs])
        G = A["gumbel"] - A["private"]; t = {k: mean_ci(v, seed=1) for k, v in A.items()}; keep = {}
        for k in ["standard"] + ["ssg_" + a for a in al]:
            g = A[k] - A["private"]                         # frozen estimator: ratio of the means over prompts
            keep[k] = {"value": float(g.mean() / G.mean()), "ci95": pct(g[idx].mean(1) / G[idx].mean(1))}
        for a in al:
            ts = (1 - float(a)) * A["gumbel"] + float(a) * A["private"]
            diff = mean_ci(A["ssg_" + a] - ts, seed=1); t["ts_equal_gamma_" + a] = mean_ci(ts, seed=1)
            if a != "0.02":
                h5[f"{d}_{a}"] = diff
        out[d] = {"acceptance": t, "gain_retained": keep}
        plot[d] = {"ssg": [[keep["ssg_" + a]["value"], *keep["ssg_" + a]["ci95"]] for a in al], "standard": keep["standard"]["value"]}
        for a in al:
            for r in recs:
                for p in r["pos"]:
                    s = min(p["sigma_P"], p[d]["sigma_Q"]); se = p["ssg"][a][d + "_se"]; m = p["ssg"][a][d] - p[d]["gumbel"] + float(a) * s
                    c4["total"] += 1; c4["violations_4se"] += int(m < -4 * (se if math.isfinite(se) else 0))
                    margins[f"{d}_{a}"].append(m)
                    if d == "d1":
                        selfgap[a].append(p["ssg"][a]["self"] - p["ssg"][a]["self_theory"])
    out["H5"] = {"detail": h5, "holds": all(v["ci95"][0] > 0 for v in h5.values()), "n": len(h5)}
    out["thm2iv_check"] = {**c4, "min_mean_margin": min(float(np.mean(v)) for v in margins.values())}
    out["self_agreement_mean_gap"] = {a: float(np.mean(v)) for a, v in selfgap.items()}
    red = np.array([r["ctx_red"] for r in recs]); out["top1_prob_median_E6b_contexts"] = float(np.median(red[:, 0]))
    out["prob_median_by_rank_E6b_contexts"] = {str(k): float(np.median(red[:, k - 1])) for k in (1, 2, 5, 10)}
    bad = [(r["id"], j, d, a, p["sigma_P"], p[d]["sigma_Q"]) for r in recs for j, p in enumerate(r["pos"]) for d in ("d1", "d2") for a in al
           if p["ssg"][a][d] - p[d]["gumbel"] + float(a) * min(p["sigma_P"], p[d]["sigma_Q"]) < -4 * p["ssg"][a][d + "_se"]]
    out["thm2iv_cases"] = {"alpha": [b[3] for b in bad], "sigma_P": [b[4] for b in bad], "sigma_Q": [b[5] for b in bad]}
    N["E6a"] = out; PLOT["acceptance"] = plot


# ------------------------------------------------------------------ E6b, H6, H7: extraction from SSG transcripts
def e6b():
    d = torch.load(E6 / "E6" / "extraction_raw.pt", weights_only=False); ck = d["checkpoints"]
    err = {("private" if k == "private_mle" else k): v for k, v in d["err"].items()}
    prim, sec = curves(err, ck, 4, d["fallback"]), curves(err, ck, 9, d["fallback"]); bt = boot_curves(err, ck)
    cost = {str(e): {m: ratio(prim, bt, m, "gumbel", e, ck) for m in err if m != "gumbel"} for e in (0.05, 0.1)}
    r = lambda m, e: prim["rounds_to_eps"][m][str(e)]
    h6 = {a: {"slope": prim["slope"][f"ssg_{a}"], "rounds_over_private_eps0.1": r(f"ssg_{a}", 0.1) / r("private", 0.1)} for a in ("0.2", "0.1")}
    h7 = {a: ratio(prim, bt, f"ssg_{a}", f"ts_{l}", 0.05, ck) for a, l in (("0.5", "0.5"), ("0.2", "0.8"), ("0.1", "0.9"))}
    N["E6b"] = {"n_contexts": err["gumbel"].shape[0],
                "slope": {m: {"value": prim["slope"][m], "ci95": pct(bt[m]["slope"])} for m in err},
                "rounds": prim["rounds_to_eps"], "cost_over_gumbel": cost,
                "unbracketed_gumbel": dict(zip(map(str, ck), prim["fallback_rate"]["gumbel"])),
                "secondary_ranks_2_10": {"slope": sec["slope"], "rounds": sec["rounds_to_eps"]},
                "H6": {"eps_used": 0.1 if r("private", 0.05) is None else 0.05, "detail": h6,
                       "holds": all(-0.70 <= v["slope"] <= -0.35 and float(a) / 3 <= v["rounds_over_private_eps0.1"] <= 3 * float(a) for a, v in h6.items())},
                "H7": {"detail": h7, "holds": all(v["value"] >= 2 for v in h7.values()), "min": min(v["value"] for v in h7.values())}}
    PLOT["E6b"] = {"ck": ck, "median_err": {m: prim["median_err"][m] for m in ("private", "gumbel", "ts_0.8", "ssg_0.5", "ssg_0.2", "ssg_0.1", "ssg_0.05")}}
    N["E6c"] = json.load(open(E6 / "E6" / "cost.json"))


# ------------------------------------------------------------------ E7, H8: generator-based seeded sampler
def e7():
    d = torch.load(E6 / "E7" / "attacker_raw.pt", weights_only=False); ck = d["checkpoints"]
    prim, sec = curves(d["err"], ck, 4, d["fallback"]), curves(d["err"], ck, 9, d["fallback"]); bt = boot_curves(d["err"], ck)
    a = json.load(open(E6 / "E7" / "attacker_summary.json"))["reconstruction"]
    S = torch.load(E6 / "E7" / "server.pt", weights_only=False)
    N["E7"] = {"n_contexts": d["err"]["seeded"].shape[0], "requests_per_context": max(ck), "exact": [a["exact_both"], a["total"]],
               "slope": {m: {"value": prim["slope"][m], "ci95": pct(bt[m]["slope"])} for m in d["err"]},
               "rounds": prim["rounds_to_eps"], "error_ratio_at_max": {"value": prim["median_err"]["private"][-1] / prim["median_err"]["seeded"][-1],
                                                                      "ci95": pct(bt["private"]["last"] / bt["seeded"]["last"])},
               "unbracketed_at_max": prim["fallback_rate"]["seeded"][-1], "secondary_ranks_2_10_slope": sec["slope"],
               "top1_prob_median": float(torch.stack(S["true_logp_top"])[:, 0].exp().median())}
    N["E7"]["H8_holds"] = a["rate"] >= 0.999 and prim["slope"]["seeded"] <= -0.8 and prim["slope"]["private"] >= -0.65


# ------------------------------------------------------------------ E8, H9, H10: hash-based seeded sampler, corrected
def e8():
    out = {}; PLOT["E8"] = {}
    for m in ("target", "olmo"):
        d = torch.load(E8 / m / "E8" / "raw.pt", weights_only=False); ck = d["checkpoints"]
        s, p = d["err"]["seeded"], d["err"]["private"]; miss = torch.isnan(s)
        assert not torch.isnan(p).any()
        # Pre-registered estimator (E3/E7): bracket midpoint; count log-ratio of the SAME transcript when the gap is
        # not bracketed. In run_e8.py both arms use the same tokens, so the stored 'private' error IS that value.
        fixed = {"seeded": torch.where(miss, p, s), "private": p}
        worst = {"seeded": torch.where(miss, torch.full_like(s, float("inf")), s), "private": p}
        first = curves({"seeded": s, "private": p}, ck, 4)                       # analysis as first run
        cur = curves(fixed, ck, 4, {"seeded": miss.double()}); inf = curves(worst, ck, 4); bt = boot_curves(fixed, ck)
        aud = json.load(open(E8 / m / "E8" / "summary.json"))["audit"]
        last = lambda c: c["median_err"]["private"][-1] / c["median_err"]["seeded"][-1]
        out[m] = {"n_contexts": s.shape[0], "audit": aud,
                  "winner_disagreement_upper95": 1 - 0.05 ** (1 / aud["winner_checked"]),
                  "unbracketed": dict(zip(map(str, ck), cur["fallback_rate"]["seeded"])),
                  "slope": {k: {"value": cur["slope"][k], "ci95": pct(bt[k]["slope"])} for k in fixed},
                  "rounds": cur["rounds_to_eps"],
                  "rounds_ci95_censored": {k: {str(e): pct(cens(bt[k]["rounds"][e], ck)) for e in EPS} for k in fixed},
                  "speedup": {str(e): ratio(cur, bt, "private", "seeded", e, ck) for e in EPS},
                  "error_ratio_at_max": {"value": last(cur), "ci95": pct(bt["private"]["last"] / bt["seeded"]["last"])},
                  "missing_as_infinite_error": {"rounds": inf["rounds_to_eps"]["seeded"], "slope": inf["slope"]["seeded"]},
                  "first_analysis_missing_dropped": {"slope": first["slope"]["seeded"], "rounds": first["rounds_to_eps"]["seeded"],
                                                     "speedup": first["ratio_private_over"]["seeded"], "error_ratio_at_max": last(first)}}
        v = out[m]
        v["H10_holds"] = v["slope"]["seeded"]["value"] <= -0.8 and v["error_ratio_at_max"]["value"] >= 3 and v["slope"]["private"]["value"] >= -0.65
        f = v["first_analysis_missing_dropped"]; f["H10_holds"] = f["slope"] <= -0.8 and f["error_ratio_at_max"] >= 3
        PLOT["E8"][m] = {"ck": ck, "seeded": cur["median_err"]["seeded"], "private": cur["median_err"]["private"],
                         "seeded_band": bt["seeded"]["band"], "private_band": bt["private"]["band"], "unbracketed": cur["fallback_rate"]["seeded"]}
    N["E8"] = out


# ------------------------------------------------------------------ E0 gate, protocol facts
def meta():
    t = json.load(open(CONF / "E0" / "model_tests.json"))
    N["E0"] = {"bf16_batched_vs_single_tv_max": t["bf16_batched_vs_single_tv"]["max"], "fp32_batched_vs_single_tv_max": t["fp32_batched_vs_single_tv"]["max"]}
    log = open(archive("results_tdsc_n1e8_v31") / "tdsc_n1e8_e8_run0154_preuve_H9.log", encoding="utf-8").read()
    N["E8_first_run"] = {"last_line_contexts": max(int(l.split("E8 ")[1].split("/")[0]) for l in log.splitlines() if "/200 ctx" in l),
                         "blocks_full_vocab_exact": log.split("exact cells ")[-1].split()[0], "rounds_per_block": 2048}


def fmt(x, nd=3):
    return "–" if x is None else (f"{x:,.0f}" if abs(x) >= 100 else f"{x:.{nd}f}")


def tables():
    o = ["# Recomputed values (generated by analysis/recompute.py)\n", "Intervals are 95% percentile bootstrap intervals over prompts (acceptance) or contexts (extraction).",
         "`>`: the slower method never reaches the accuracy within 2^15 = 32,768 rounds. In resamples where that happens, 2^15 is used, so upper ends are conservative.\n"]
    o += ["## Acceptance (E6a, 200 prompts, 1,600 positions)\n", "| rule | 0.5B | 1.5B | gain retained 0.5B | gain retained 1.5B |", "|---|---|---|---|---|"]
    for k in ("standard", "gumbel", "ssg_0.05", "ssg_0.1", "ssg_0.2", "ssg_0.5", "private"):
        g = [N["E6a"][d]["gain_retained"].get(k) for d in ("d1", "d2")]
        o.append(f"| {k} | " + " | ".join(f"{N['E6a'][d]['acceptance'][k]['mean']:.3f}" for d in ("d1", "d2")) + " | " +
                 " | ".join("–" if x is None else f"{x['value']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]" for x in g) + " |")
    o += ["\n## Attacker cost relative to the full Gumbel draw (E6b, 200 contexts)\n", "| rule | slope | ε = 0.1 | ε = 0.05 |", "|---|---|---|---|"]
    for m in ("ssg_0.05", "ssg_0.1", "ssg_0.2", "ssg_0.5", "ts_0.9", "ts_0.8", "ts_0.5", "private"):
        c = [N["E6b"]["cost_over_gumbel"][e][m] for e in ("0.1", "0.05")]; s = N["E6b"]["slope"][m]
        o.append(f"| {m} | {s['value']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}] | " +
                 " | ".join(f"{'>' if x['lower_bound_only'] else ''}{x['value']:.2f} [{x['ci95_censored'][0]:.2f}, {x['ci95_censored'][1]:.2f}]" for x in c) + " |")
    o += ["\n## Client-seeded sampler (E8, 200 contexts per model)\n", "| | Qwen2.5-7B | OLMo-2-7B |", "|---|---|---|"]
    row = lambda name, f: o.append(f"| {name} | {f(N['E8']['target'])} | {f(N['E8']['olmo'])} |")
    for e in ("0.1", "0.05", "0.02"):
        row(f"rounds to ε = {e}, seed known / unknown", lambda v: f"{fmt(v['rounds']['seeded'][e])} / {fmt(v['rounds']['private'][e])}")
        row(f"reduction at ε = {e}", lambda v: f"{'>' if v['speedup'][e]['lower_bound_only'] else ''}{v['speedup'][e]['value']:.1f} [{v['speedup'][e]['ci95_censored'][0]:.1f}, {v['speedup'][e]['ci95_censored'][1]:.1f}]")
    row("slope, seed known", lambda v: f"{v['slope']['seeded']['value']:.3f} [{v['slope']['seeded']['ci95'][0]:.3f}, {v['slope']['seeded']['ci95'][1]:.3f}]")
    row("slope, seed unknown", lambda v: f"{v['slope']['private']['value']:.3f} [{v['slope']['private']['ci95'][0]:.3f}, {v['slope']['private']['ci95'][1]:.3f}]")
    row("error ratio at 2^15", lambda v: f"{v['error_ratio_at_max']['value']:.1f} [{v['error_ratio_at_max']['ci95'][0]:.1f}, {v['error_ratio_at_max']['ci95'][1]:.1f}]")
    for n in ("181", "1024", "32768"):
        row(f"gaps not bracketed at n = {n}", lambda v: f"{100*v['unbracketed'][n]:.1f}%")
    row("H10", lambda v: "holds" if v["H10_holds"] else "fails")
    row("first analysis (missing dropped): rounds to 0.05", lambda v: fmt(v["first_analysis_missing_dropped"]["rounds"]["0.05"]))
    row("first analysis: slope", lambda v: f"{v['first_analysis_missing_dropped']['slope']:.3f}")
    row("first analysis: H10", lambda v: "holds" if v["first_analysis_missing_dropped"]["H10_holds"] else "fails")
    row("missing counted as infinite error: rounds to 0.05", lambda v: fmt(v["missing_as_infinite_error"]["rounds"]["0.05"]))
    o += ["\n## Hypotheses\n", "| | holds |", "|---|---|"]
    H = {"H1": N["E1"]["H1_holds"], "H2 (32-bit)": N["E2"]["H2_holds_fp32"], "H3": N["E3"]["H3_holds"], "H4": N["E4"]["H4_holds"], "H5": N["E6a"]["H5"]["holds"],
         "H6": N["E6b"]["H6"]["holds"], "H7": N["E6b"]["H7"]["holds"], "H8": N["E7"]["H8_holds"],
         "H9": all(N["E8"][m]["audit"][k + a] == N["E8"][m]["audit"][k + b] for m in ("target", "olmo")
                   for k, a, b in (("full_rounds_", "exact", "checked"), ("topm_rounds_", "exact", "checked"), ("winner_", "agree", "checked"))),
         "H10 (corrected, both models)": all(N["E8"][m]["H10_holds"] for m in ("target", "olmo")),
         "H10 (first analysis, both models)": all(N["E8"][m]["first_analysis_missing_dropped"]["H10_holds"] for m in ("target", "olmo"))}
    N["hypotheses"] = H
    o += [f"| {k} | {v} |" for k, v in H.items()]
    (OUT / "tables.md").write_text("\n".join(o) + "\n", encoding="utf-8")


if __name__ == "__main__":
    r = e1(); e2(); e3(r); e4(); e6a(); e6b(); e7(); e8(); meta(); tables()
    json.dump(clean(N), open(OUT / "numbers.json", "w"), indent=1, sort_keys=False)
    (ROOT / "figures" / "fig").mkdir(parents=True, exist_ok=True)
    json.dump(clean(PLOT), open(ROOT / "figures" / "fig" / "plot_data.json", "w"), indent=0)
    print((OUT / "tables.md").read_text(encoding="utf-8"))
