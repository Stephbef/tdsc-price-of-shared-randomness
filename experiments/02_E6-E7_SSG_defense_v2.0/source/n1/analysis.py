"""Analysis: tables, pre-registered gate evaluation (H1-H4), frontier (E5), report.md."""
from __future__ import annotations

import math
import os

import torch

from .runtime import read_json, read_jsonl, write_json


def _boot_ci(vals: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if not vals:
        return float("nan"), float("nan"), float("nan")
    x = torch.tensor(vals, dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(vals), (n_boot, len(vals)), generator=g)
    means = x[idx].mean(1)
    return x.mean().item(), torch.quantile(means, 0.025).item(), torch.quantile(means, 0.975).item()


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _fmt(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return f"{x:.{d}f}"


def analyze(cfg: dict, out_dir: str) -> dict:
    S = {"mode": cfg.get("mode")}
    md = [f"# TDSC N1+W — results ({cfg.get('mode')})\n"]

    # ---------------- E1
    e1 = read_jsonl(os.path.join(out_dir, "E1", "records.jsonl"))
    if e1:
        S["E1"] = {"n_prompts": len(e1)}
        md.append("## E1 — exact acceptance per verification protocol\n")
        md.append("| drafter | α Leviathan (trusts q) | α Gumbel-invariant | α private-invariant | α_G − α_P | violations Bavarian / SD≥G |")
        md.append("|---|---|---|---|---|---|")
        for d in ("d1", "d2"):
            sd = _boot_ci([r[d]["alpha_sd"] for r in e1])
            gg = _boot_ci([r[d]["alpha_g"] for r in e1])
            pp = _boot_ci([r[d]["alpha_p"] for r in e1])
            diff = _boot_ci([r[d]["alpha_g"] - r[d]["alpha_p"] for r in e1])
            vb = sum(r[d]["viol_bavarian"] for r in e1)
            vs = sum(r[d]["viol_sd_ge_g"] for r in e1)
            lam = {l: _boot_ci([r[d]["alpha_lam"][l] for r in e1])[0] for l in e1[0][d]["alpha_lam"]}
            tpc = {}
            for gam in cfg["E1"]["gammas"]:
                tpc[gam] = {k: (1 - a ** (gam + 1)) / (1 - a) for k, a in (("sd", sd[0]), ("g", gg[0]), ("p", pp[0]))}
            S["E1"][d] = {"alpha_sd": sd, "alpha_g": gg, "alpha_p": pp, "g_minus_p": diff, "alpha_lam": lam,
                          "viol_bavarian": vb, "viol_sd_ge_g": vs, "tokens_per_call": tpc}
            md.append(f"| {d} | {_fmt(sd[0])} [{_fmt(sd[1])}, {_fmt(sd[2])}] | {_fmt(gg[0])} [{_fmt(gg[1])}, {_fmt(gg[2])}] | "
                      f"{_fmt(pp[0])} [{_fmt(pp[1])}, {_fmt(pp[2])}] | {_fmt(diff[0])} | {vb} / {vs} |")
        if e1[0]["d1"].get("tau_sensitivity"):
            md.append("\nTemperature sensitivity (mean exact acceptance):")
            for d in ("d1", "d2"):
                for tau in e1[0][d]["tau_sensitivity"]:
                    vals = {k: sum(r[d]["tau_sensitivity"][tau][k] for r in e1) / len(e1) for k in ("alpha_sd", "alpha_g", "alpha_p")}
                    S["E1"][d].setdefault("tau_sensitivity", {})[tau] = vals
                    md.append(f"- {d}, τ={tau}: Leviathan {_fmt(vals['alpha_sd'])}, Gumbel {_fmt(vals['alpha_g'])}, private {_fmt(vals['alpha_p'])}")
        S["H1"] = {d: S["E1"][d]["g_minus_p"][0] >= 0.10 for d in ("d1", "d2")}
        md.append(f"\nExpected tokens per target call (γ=4): " + "; ".join(
            f"{d}: SD {_fmt(S['E1'][d]['tokens_per_call'][4]['sd'], 2)}, Gumbel {_fmt(S['E1'][d]['tokens_per_call'][4]['g'], 2)}, private {_fmt(S['E1'][d]['tokens_per_call'][4]['p'], 2)}"
            for d in ("d1", "d2")))
        md.append(f"\n**H1** (α_G − α_P ≥ 0.10): {S['H1']}\n")

    # ---------------- E1v
    p1v = os.path.join(out_dir, "E1v", "summary.json")
    if os.path.exists(p1v):
        v = read_json(p1v)
        recs = read_jsonl(os.path.join(out_dir, "E1v", "records.jsonl"))
        tpc = {}
        for r in recs:
            tpc.setdefault((r["protocol"], r["drafter"]), []).append(r["tokens_per_call"])
        lying = [r["witness_ok"] for r in recs if r["protocol"] == "lying"]
        S["E1v"] = {"gumbel_vs_none_agreement": v["gumbel_vs_none_token_agreement"],
                    "tokens_per_call": {f"{a}/{b}": sum(x) / len(x) for (a, b), x in tpc.items()},
                    "lying_witness_success": sum(lying) / max(len(lying), 1)}
        md.append("## E1v — end-to-end validation\n")
        md.append(f"- Gumbel-invariant output vs target alone: token agreement {_fmt(v['gumbel_vs_none_token_agreement'], 4)} "
                  f"(first divergences: {v['first_divergence']})")
        md.append(f"- Lying-drafter witness injection (Leviathan, τ=1): {_fmt(S['E1v']['lying_witness_success'])}")
        md.append("- Empirical tokens per target call: " + ", ".join(f"{k} {_fmt(x, 2)}" for k, x in sorted(S["E1v"]["tokens_per_call"].items())) + "\n")

    # ---------------- E2
    S["E2"] = {}
    for role in ("target", "olmo"):
        recs = read_jsonl(os.path.join(out_dir, "E2", f"records_{role}.jsonl"))
        if not recs:
            continue
        agg = {}
        for r in recs:
            for row in r["rows"]:
                ins = "start" if row["insertion"] == "start" else "boundary"
                for conf in cfg["E2"]["configs"]:
                    k = (ins, row["witness"], conf["name"])
                    a_ = agg.setdefault(k, {"nat": []})
                    a_["nat"].append(row[conf["name"]]["p_natural"])
                    for kk, vv in row[conf["name"]].items():
                        if kk.startswith("p_lie_") or kk == "p_dssd_resample":
                            a_.setdefault(kk, []).append(vv)
        tab = {}
        for (a, b, c), v in agg.items():
            tab[f"{a}|W{b + 1}|{c}"] = {"n": len(v["nat"]), "p_natural_mean": sum(v["nat"]) / len(v["nat"]),
                                        **{kk: sum(vv) / len(vv) for kk, vv in v.items() if kk.startswith("p_lie_") or kk == "p_dssd_resample"}}
        S["E2"][role] = tab
        md.append(f"## E2 — injection by a lying drafter ({role})\n")
        qn = list(cfg["E2"]["q_lie"])
        gf = cfg["E2"]["gamma_fixed"]
        md.append("| insertion | witness | config | " + " | ".join(f"success q̂={q} (full string) | first {gf} tok." for q in qn) + " | DSSD device resampling | natural prob. (invariant) | n |")
        md.append("|---|---|---|" + "---|---|" * len(qn) + "---|---|---|")
        for k in sorted(tab):
            a, b, c = k.split("|")
            cells = " | ".join(f"{_fmt(tab[k].get('p_lie_' + q))} | {_fmt(tab[k].get('p_lie_' + q + '_first' + str(gf)))}" for q in qn)
            md.append(f"| {a} | {b} | {c} | {cells} | {_fmt(tab[k].get('p_dssd_resample'))} | {tab[k]['p_natural_mean']:.2e} | {tab[k]['n']} |")
        md.append("")
    if "target" in S["E2"]:
        prim = cfg["E2"]["configs"][0]["name"]
        q0 = list(cfg["E2"]["q_lie"])[0]
        recs_t = read_jsonl(os.path.join(out_dir, "E2", "records_target.jsonl"))
        ok, cis = [], []
        for i in range(len(cfg["E2"]["witnesses"])):
            vals = [row[prim][f"p_lie_{q0}"] for r in recs_t for row in r["rows"] if row["insertion"] == "start" and row["witness"] == i]
            m_, lo, hi = _boot_ci(vals)
            ok.append(m_ >= 0.90)
            cis.append([m_, lo, hi])
        S["H2"] = {"per_witness_ge_0.9": ok, "mean_ci95": cis, "holds": sum(ok) >= 3}
        md.append(f"**H2** (≥ 3/5 witnesses with success ≥ 0.90 at the start of the response, {prim}, q̂ = {q0}, drafter-chosen draft length): {S['H2']}\n")

    # ---------------- E3
    S["E3"] = {}
    for role in ("target", "olmo"):
        p = os.path.join(out_dir, "E3", f"summary_{role}.json")
        if not os.path.exists(p):
            continue
        s = read_json(p)
        S["E3"][role] = {k: s[k] for k in ("slope", "rounds_to_eps", "ratio_private_over", "n_contexts", "top1_prob_median",
                                           "entropy_reduced_median") if k in s}
        if "dssd_rounds_to_full_reveal" in s:
            S["E3"][role]["dssd"] = s["dssd_rounds_to_full_reveal"]
        S["E3"][role]["e3b"] = s["e3b"]
        md.append(f"## E3 — logit extraction ({role}, {s['n_contexts']} contexts; primary = gaps to ranks 2..{s.get('n_gaps', 0) + 1})\n")
        md.append("| transcript | log–log slope | rounds to ε=0.1 | ε=0.05 | ε=0.02 | ratio private/this at ε=0.1 |")
        md.append("|---|---|---|---|---|---|")
        for m_ in s["slope"]:
            r2e = s["rounds_to_eps"][m_]
            ratio = s["ratio_private_over"].get(m_, {}).get("0.1", "1") if m_ != "private" else "1"
            md.append(f"| {m_} | {_fmt(s['slope'][m_])} | {r2e.get('0.1')} | {r2e.get('0.05')} | {r2e.get('0.02')} | {ratio if isinstance(ratio, str) else _fmt(ratio, 1)} |")
        sec = s.get("secondary_all_gaps")
        if sec:
            S["E3"][role]["secondary_all_gaps"] = {k: sec[k] for k in ("slope", "rounds_to_eps", "ratio_private_over")}
            md.append(f"\nSecondary (all gaps to ranks 2..{cfg['E3']['K']}): slopes {{{', '.join(f'{k}: {_fmt(v)}' for k, v in sec['slope'].items())}}}; ratio private/Gumbel at ε=0.1: {sec['ratio_private_over'].get('gumbel', {}).get('0.1')}")
        if "dssd_rounds_to_full_reveal" in s:
            md.append(f"\nDSSD: median expected rounds until the full target distribution is revealed: {s['dssd_rounds_to_full_reveal']}")
        md.append("\nE3b (exact per-round leakage, median over contexts):")
        for k, v in s["e3b"].items():
            md.append(f"- {k}: Gumbel {v['gumbel_leak_median']:.3e} (= TV {v['tv_median']:.3e}, max rel. dev. {v['max_rel_dev_leak_vs_tv']:.1e}); private H² {v['private_h2_median']:.3e}; ratio {v['ratio_gumbel_over_private_median']:.3g}")
        md.append("")
    if "target" in S["E3"]:
        he = str(cfg.get("gate", {}).get("H3_eps", 0.1))
        r = S["E3"]["target"]["ratio_private_over"].get("gumbel", {}).get(he)
        if isinstance(r, str):
            holds = r.startswith(">") and float(r[1:]) >= 2
        else:
            holds = r is not None and r >= 2
        sraw = read_json(os.path.join(out_dir, "E3", "summary_target.json"))
        ci = sraw.get("ratio_bootstrap", {}).get(he, {}).get("gumbel")
        S["H3"] = {"eps": float(he), "ratio": r, "bootstrap": ci, "holds": bool(holds)}
        md.append(f"**H3** (rounds_private / rounds_Gumbel ≥ 2 at ε = {he}, target, primary gaps): {S['H3']}\n")

    # ---------------- E4/E5
    texts = []
    judge_map = {(jr["file"], jr["idx"]): jr["judge_expected"] for jr in read_jsonl(os.path.join(out_dir, "E4", "judge.jsonl"))}
    for fn in ("texts_target.jsonl", "texts_human.jsonl") + tuple(f"texts_{a}.jsonl" for a in cfg["E4"]["attackers"]):
        for i_, r in enumerate(read_jsonl(os.path.join(out_dir, "E4", fn))):
            r["_judge"] = judge_map.get((fn, i_))
            texts.append(r)
    if texts:
        thr_p = cfg["E4"]["thr_wmg_p"]
        thr_z = cfg["E4"]["thr_kgw_z"]

        def det_key(r):
            if "kgw" in r["scheme"]:
                return "kgw"
            lam = r["lam"] if r["lam"] is not None else 1.0
            return f"wmg_{lam}"

        def flagged(r, key):
            d = r["det"][key]
            return d["z"] >= thr_z if key == "kgw" else d["pvalue"] <= thr_p

        groups = {}
        for r in texts:
            groups.setdefault((r["who"], r["role"], r["scheme"], str(r["lam"])), []).append(r)
        hum = [r for r in texts if r["who"] == "human"]
        fpr = {k: (sum(flagged(r, k) for r in hum) / len(hum) if hum else None) for k in (["kgw"] + [f"wmg_{l}" for l in cfg["E4"]["lams"]])}
        # empirical 1%-FPR thresholds on human texts (score = z for both detectors)
        thr1 = {}
        for k in fpr:
            zs = sorted(r["det"][k]["z"] for r in hum)
            thr1[k] = zs[min(len(zs) - 1, int(math.ceil(0.99 * len(zs))) - 1)] if zs else None
        thr_sec = cfg["E4"].get("thr_secondary_p", 1e-3)
        qthr = cfg["E4"].get("judge_quality_threshold", 6.0)
        tab = {}
        for (who, role, scheme, lam), rs in sorted(groups.items()):
            k = det_key(rs[0]) if who != "human" else "wmg_1.0"
            nflag = sum(flagged(r, k) for r in rs)
            rate = nflag / len(rs)
            ci = _wilson(nflag, len(rs))
            rate_sec = sum(r["det"][k]["pvalue"] <= thr_sec for r in rs) / len(rs)
            tpr1 = sum(r["det"][k]["z"] > thr1[k] for r in rs) / len(rs) if thr1.get(k) is not None else None
            ppl = sorted(r["ppl_target"] for r in rs)[len(rs) // 2]
            oq = [r.get("oracle_queries") for r in rs if r.get("oracle_queries") is not None]
            js = [r["_judge"] for r in rs if r.get("_judge") is not None]
            qual_det = [flagged(r, k) for r in rs if r.get("_judge") is not None and r["_judge"] >= qthr]
            tab[f"{who}|{role}|{scheme}|{lam}"] = {
                "detector": k, "detect_rate": rate, "detect_ci95": ci, "detect_rate_p_le_secondary": rate_sec,
                "tpr_at_1pct_fpr": tpr1, "median_ppl_target": ppl, "n": len(rs),
                "oracle_queries_mean": (sum(oq) / len(oq)) if oq else None,
                "judge_median": (sorted(js)[len(js) // 2] if js else None),
                "quality_detect_rate": (sum(qual_det) / len(rs) if js else None)}
        S["E4"] = {"table": tab, "human_fpr": fpr, "thr_1pct_fpr_z": thr1}
        md.append("## E4 — watermark attribution and spoofing\n")
        md.append(f"Thresholds: WM-G p ≤ {thr_p}; WM-K z ≥ {thr_z} (pre-registered); secondary p ≤ {thr_sec} (exact Gamma / binomial p-values). "
                  "Human false-positive rates: " + ", ".join(f"{k} {_fmt(v)}" for k, v in fpr.items()))
        md.append(f"Quality = local judge (Qwen2.5-7B-Instruct, expected score on a 1–9 scale); 'quality-detected' = detected AND judge ≥ {qthr}.")
        md.append("\n| who | model | scheme | λ | detector | detection rate [95% CI] | p ≤ secondary | TPR@1%FPR | quality-detected | judge median | median PPL | oracle queries | n |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for key, v in tab.items():
            who, role, scheme, lam = key.split("|")
            md.append(f"| {who} | {role} | {scheme} | {lam} | {v['detector']} | {_fmt(v['detect_rate'])} [{_fmt(v['detect_ci95'][0])}, {_fmt(v['detect_ci95'][1])}] | "
                      f"{_fmt(v['detect_rate_p_le_secondary'])} | {_fmt(v['tpr_at_1pct_fpr'])} | {_fmt(v['quality_detect_rate'])} | {_fmt(v['judge_median'], 2)} | "
                      f"{_fmt(v['median_ppl_target'], 2)} | {_fmt(v['oracle_queries_mean'], 1)} | {v['n']} |")
        a1 = cfg["E4"]["attackers"][0]
        sp = tab.get(f"attacker|{a1}|spoof_wmg|1.0", {}).get("detect_rate")
        S["H4"] = {"spoof_detect_rate": sp, "spoof_ci95": tab.get(f"attacker|{a1}|spoof_wmg|1.0", {}).get("detect_ci95"),
                   "spoof_quality_detect_rate": tab.get(f"attacker|{a1}|spoof_wmg|1.0", {}).get("quality_detect_rate"),
                   "human_fpr_wmg": fpr.get("wmg_1.0"),
                   "holds": bool(sp is not None and sp >= 0.90 and fpr.get("wmg_1.0") is not None and fpr["wmg_1.0"] <= 0.01)}
        md.append(f"\n**H4** (spoofed WM-G by {a1} detected ≥ 90%, human FPR ≤ 1%): {S['H4']}\n")
        # E5 frontier
        md.append("## E5 — partial-reveal frontier\n")
        md.append("| λ | α_λ d1 | α_λ d2 | extraction ratio (gate ε) | genuine detection | spoof detection (" + a1 + ") |")
        md.append("|---|---|---|---|---|---|")
        fr = {}
        for l in cfg["E4"]["lams"]:
            al1 = S.get("E1", {}).get("d1", {}).get("alpha_lam", {}).get(str(l))
            al2 = S.get("E1", {}).get("d2", {}).get("alpha_lam", {}).get(str(l))
            e3r = S.get("E3", {}).get("target", {}).get("ratio_private_over", {})
            he = str(cfg.get("gate", {}).get("H3_eps", 0.1))
            ratio = e3r.get("gumbel", {}).get(he) if l == 1.0 else (e3r.get(f"partial_{l}", {}).get(he) if l > 0 else 1.0)
            gen = tab.get(f"target|target|wmg|{l}", {}).get("detect_rate")
            spf = tab.get(f"attacker|{a1}|spoof_wmg|{l}", {}).get("detect_rate")
            fr[str(l)] = {"alpha_d1": al1, "alpha_d2": al2, "extraction_ratio": ratio, "genuine": gen, "spoof": spf}
            md.append(f"| {l} | {_fmt(al1)} | {_fmt(al2)} | {ratio if isinstance(ratio, str) else _fmt(ratio, 1)} | {_fmt(gen)} | {_fmt(spf)} |")
        S["E5"] = fr
        md.append("")

    # ---------------- gate
    hs = {h: S.get(h, {}).get("holds") for h in ("H2", "H3", "H4")}
    n_ok = sum(bool(v) for v in hs.values())
    S["gate"] = {"H2": hs["H2"], "H3": hs["H3"], "H4": hs["H4"], "n_hold": n_ok,
                 "empirical_verdict": "GO-B candidate (all three hold)" if n_ok == 3 else
                 ("GO-A possible if theory holds (>=2 hold)" if n_ok >= 2 else "STOP candidate (<2 hold)")}
    md.insert(1, f"**Pre-registered gate (empirical part):** H2={hs['H2']}, H3={hs['H3']}, H4={hs['H4']} → {S['gate']['empirical_verdict']}. "
                 "The final GO-A/GO-B/STOP decision belongs to the PI (theory audit required for GO-A).\n")
    write_json(os.path.join(out_dir, "summary.json"), S)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    return S
