#!/usr/bin/env python3
"""Secondary quantities of the article, recomputed from the archived raw files. NumPy only, no new run.
None of these quantities is a registered criterion; each is labelled so where the article uses it.
  extraction   intervals of the round counts; error ratio at the full budget of rounds; contexts where the target hesitates;
               the ratio between the two families (H15); publishing the whole noise in a random share of the rounds
  hesitation   gain at price 5 by tercile of the target's Gini index, and by position in the response
  ceiling      one-token acceptance against the ceiling max P: standard test, robust rules, ideal drafter
  exponent     least-squares exponent b of 1 - alpha^b on the six shares kept
  prompts      prompts whose instruction refers to a passage that the data set stores apart
  precision    signed mean difference of the precision control
usage: v23_reanalysis.py <npz dir> <extracted E13 archive (second launch)> <e13_independent.json> <n1_data.json> <out json>"""
import json, math, sys, numpy as np
npz, src, pI, pD, outp = sys.argv[1:6]; R0 = f"{src}/results/e13"; I = json.load(open(pI)); OUT = {}
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def ci(v): v = np.asarray(v, float); return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
# ---------------------------------------------------------------- extraction
def med_curve(e, gaps=4):                                                    # lower median over contexts x gaps, as registered
    x = e[:, :, :gaps].transpose(1, 0, 2).reshape(e.shape[1], -1); k = (x.shape[1] - 1) // 2; return np.partition(x, k, axis=1)[:, k].copy()
def to_eps(ck, med, eps):
    for i in range(len(ck)):
        if med[i] <= eps:
            if i == 0: return float(ck[0])
            x0, x1, y0, y1 = math.log(ck[i - 1]), math.log(ck[i]), math.log(med[i - 1]), math.log(med[i]); return math.exp(x0 + (math.log(eps) - y0) * (x1 - x0) / (y1 - y0))
    return float("nan")
NAMES = {"private": "private_mle", "ssg_0.5": "ssg_0.5", "ssg_0.2": "ssg_0.2", "ssg_0.1": "ssg_0.1", "ssg_0.05": "ssg_0.05", "gumbel": "gumbel", "ts_0.5": "ts_0.5", "ts_0.8": "ts_0.8", "ts_0.9": "ts_0.9", "private_jeffreys": "private_jeffreys"}
X = OUT["extraction"] = {}; BR = {}
for fam, seed in (("qwen", 2301), ("olmo", 2302)):
    z = np.load(f"{npz}/x12_{fam}.npz"); ck = z["checkpoints"].tolist(); E = {k: z["err_" + v] for k, v in NAMES.items()}; n = E["private"].shape[0]
    rec = {r["id"]: r for r in jl(f"{R0}/X12/{fam}/E6/acceptance.jsonl")}; ids = json.load(open(f"{R0}/X12/{fam}/E6/extraction_summary.json"))["context_ids"]; assert len(ids) == n
    p1 = np.array([rec[i]["ctx_red"][0] for i in ids]); idx = np.random.default_rng(seed).integers(0, n, (2000, n))
    F = X[fam] = {"n": n, "top1_median": float(np.median(p1)), "share_top1_above_0.9": float((p1 > 0.9).mean()), "n_hesitant": int((p1 <= 0.9).sum()), "rounds": {}, "error_ratio_at_max": {}, "hesitant": {}}
    B = {k: [med_curve(e[i]) for i in idx] for k, e in E.items()}; M = {k: med_curve(e) for k, e in E.items()}; BR[fam] = {k: np.array([to_eps(ck, m, 0.1) for m in B[k]]) for k in E}
    for k in E:
        F["rounds"][k] = {"value": to_eps(ck, M[k], 0.1), "ci95": ci(BR[fam][k]), "not_reached": float(np.isnan(BR[fam][k]).mean())}
        if k != "private":
            r = [(a[-1] / b[-1]) ** 2 for a, b in zip(B["private"], B[k])]; F["error_ratio_at_max"][k] = {"value": float((M["private"][-1] / M[k][-1]) ** 2), "ci95": ci(r)}
            F.setdefault("saving", {})[k] = {"value": F["rounds"]["private"]["value"] / F["rounds"][k]["value"], "ci95": ci(BR[fam]["private"] / BR[fam][k])}
    F["checkpoints"] = ck; F["error_ratio_curve"] = {k: [float((a / b) ** 2) for a, b in zip(M["private"], M[k])] for k in ("ssg_0.5", "ssg_0.2", "ssg_0.1", "ssg_0.05", "gumbel", "ts_0.5")}
    j0 = ck.index(8192); F["error_ratio_from_8192"] = {k: [min(v[j0:]), max(v[j0:])] for k, v in F["error_ratio_curve"].items()}
    h = np.where(p1 <= 0.9)[0]; ih = np.random.default_rng(seed + 10).integers(0, len(h), (2000, len(h)))
    pr0 = to_eps(ck, med_curve(E["private"][h]), 0.1); prb = np.array([to_eps(ck, med_curve(E["private"][h[i]]), 0.1) for i in ih]); F["hesitant"]["private"] = {"rounds": pr0}
    for k in ("ssg_0.5", "ssg_0.2", "ssg_0.1", "ssg_0.05", "gumbel"):
        v = to_eps(ck, med_curve(E[k][h]), 0.1); b = np.array([to_eps(ck, med_curve(E[k][h[i]]), 0.1) for i in ih]); F["hesitant"][k] = {"rounds": v, "saving": pr0 / v, "ci95": ci(prb / b)}
OUT["H15_ratio"] = {k: {"value": (X["olmo"]["saving"][k]["value"] / X["qwen"]["saving"][k]["value"]), "ci95": ci((BR["olmo"]["private"] / BR["olmo"][k]) / (BR["qwen"]["private"] / BR["qwen"][k]))} for k in ("ssg_0.5", "ssg_0.2")}
# ---------------------------------------------------------------- trees: terciles, positions, prompts
def rounds_of(row, n):
    t = k = 0
    while t < n: t += min(int(row[t]) + 1, n - t); k += 1
    return k
D = json.load(open(pD))["splits"]; cat = {int(x["id"]): x["category"] for sp in ("human_confirm", "human_pilot", "confirm") for x in D[sp]}; NEED = {"summarization", "information_extraction", "closed_qa"}
H = OUT["hesitation"] = {}; PR = OUT["prompts"] = {}
for arm, d in (("A10", "d1"), ("A10", "d2"), ("OL", "od"), ("A07", "d1"), ("A07", "d2")):
    z = np.load(f"{npz}/tree_{arm}_{d}.npz"); m = z["m"].astype(int); rules = [str(r) for r in z["rules"]]; s = [int(x) for x in z["sizes"]].index(32); ids = [int(i) for i in z["ids"]]; n = int(z["n_new"])
    one = {r["id"]: r for r in jl(f"{R0}/E13/{arm}/one.jsonl")}; g = np.array([one[i]["gini"] for i in ids]); G = np.array([one[i]["gini_pos"] for i in ids]); j0, j5 = rules.index("none"), rules.index("ssg0.2")
    R = np.array([[rounds_of(m[i, j, :, s], n) for j in (j0, j5)] for i in range(len(ids))], float); gain = lambda sel: float(R[sel, 0].sum() / R[sel, 1].sum() - 1); o = np.argsort(g, kind="stable"); k = len(ids) // 3
    rng = np.random.default_rng(2310); bt = lambda sel: ci([gain(sel[rng.integers(0, len(sel), len(sel))]) for _ in range(2000)])
    T = {nm: {"gini": float(g[sel].mean()), "gain": gain(sel), "ci95": bt(sel)} for nm, sel in (("low", o[:k]), ("mid", o[k:2 * k]), ("high", o[2 * k:]))}
    pos = {f"{a}-{a + 16}": {"gini": float(G[:, a:a + 16].mean()), "gain_per_start": float((1 + m[:, j5, a:a + 16, s].mean()) / (1 + m[:, j0, a:a + 16, s].mean()) - 1)} for a in range(0, 96, 16)}
    H[f"{arm}|{d}"] = {"terciles": T, "positions": pos}
    if arm in ("A10", "OL"):
        need = np.array([cat[i] in NEED for i in ids]); PR[f"{arm}|{d}"] = {"n": len(ids), "n_passage": int(need.sum())}
        if need.any(): PR[f"{arm}|{d}"].update({"gain_passage": gain(np.where(need)[0]), "gain_other": gain(np.where(~need)[0])})
# ---------------------------------------------------------------- acceptance against the ceiling (exact one-token probabilities)
C = OUT["ceiling"] = {}
for arm, drs in (("A10", ("d1", "d2")), ("OL", ("od",))):
    rec = jl(f"{R0}/E13/{arm}/one.jsonl"); mp = np.array([r["max_p"] for r in rec]); idx = np.random.default_rng(2320).integers(0, len(rec), (2000, len(rec)))
    f = lambda key: (lambda x: {"mean": float(x.mean()), "ci95": ci(x[idx].mean(1)), "share_of_texts_above": float((x > 0).mean())})(np.array([r[key] for r in rec]) - mp)
    C[arm] = {"ceiling": float(mp.mean()), **{f"ideal|{r}": f(f"ideal|{r}|k1") for r in ("ssg0.5", "ssg0.2")}}
    for d in drs: C[arm].update({f"{d}|{r}": f(f"{d}|{r}" + ("" if r == "standard" else "|k1")) for r in ("standard", "none", "ssg0.5", "ssg0.2", "full")})
# ---------------------------------------------------------------- exponent of the share kept
al = np.array([0.8, 0.65, 0.5, 0.35, 0.2, 0.1]); grid = np.linspace(1.4, 3.0, 1601); fit = lambda y: float(grid[((1 - al[:, None] ** grid[None, :] - np.asarray(y)[:, None]) ** 2).sum(0).argmin()])
OUT["exponent"] = {"mean": fit([I["H12"]["alphas"][f"{a:g}"]["mean"] for a in al]), "per_condition": {c: fit([I["H12"]["alphas"][f"{a:g}"]["per_condition"][c][0] for a in al]) for c in ("A10|d1", "A10|d2", "A07|d1", "A07|d2")}}
for b in (1.8, 1.9, 2.0, 2.1): OUT["exponent"][f"max_error_new_prices_b{b}"] = float(max(abs(1 - a ** b - I["H12"]["alphas"][f"{a:g}"]["mean"]) for a in (0.8, 0.65, 0.35, 0.1)))
FP = I["FP"]; OUT["precision"] = {"signed_mean_registered_points": 100 * float(np.mean([FP["cells"][k]["difference"][0] for k in FP["registered_cells"]]))}
json.dump(OUT, open(outp, "w"), indent=1)
for fam in X:
    F = X[fam]; print(f"{fam}: n={F['n']} top-1 median {F['top1_median']:.3f}, above 0.9 in {100 * F['share_top1_above_0.9']:.0f}%")
    for k, v in F["rounds"].items():
        e = F["error_ratio_at_max"].get(k); s = F.get("saving", {}).get(k); hh = F["hesitant"].get(k)
        print(f"   {k:16s} rounds {v['value']:8.0f} [{v['ci95'][0]:.0f}; {v['ci95'][1]:.0f}]" + (f" saving {s['value']:.2f} [{s['ci95'][0]:.2f}; {s['ci95'][1]:.2f}] | squared-error ratio at {ck[-1]} rounds {e['value']:.1f} [{e['ci95'][0]:.1f}; {e['ci95'][1]:.1f}]" if e else "")
              + (f" | hesitant contexts (n={F['n_hesitant']}): rounds {hh['rounds']:.0f}" + (f" saving {hh['saving']:.2f} [{hh['ci95'][0]:.2f}; {hh['ci95'][1]:.2f}]" if "saving" in hh else "") if hh else ""))
print("error ratio from 8,192 rounds on, both families:", {k: [round(min(X[f]["error_ratio_from_8192"][k][0] for f in X), 2), round(max(X[f]["error_ratio_from_8192"][k][1] for f in X), 2)] for k in ("ssg_0.5", "ssg_0.2", "ssg_0.1", "ssg_0.05", "gumbel", "ts_0.5")})
print("H15 ratio OLMo/Qwen", {k: (round(v["value"], 3), [round(x, 2) for x in v["ci95"]]) for k, v in OUT["H15_ratio"].items()})
for c, h in H.items(): print(c, "terciles", {k: (round(v["gini"], 3), round(100 * v["gain"], 1), [round(100 * x, 1) for x in v["ci95"]]) for k, v in h["terciles"].items()}, "positions", {k: (round(v["gini"], 2), round(100 * v["gain_per_start"], 1)) for k, v in h["positions"].items()})
print("prompts", PR)
for a, c in C.items():
    print(a, "ceiling", round(c["ceiling"], 3))
    for k, v in c.items():
        if isinstance(v, dict): print(f"   {k:14s} acceptance minus ceiling {100 * v['mean']:+.1f} points [{100 * v['ci95'][0]:+.1f}; {100 * v['ci95'][1]:+.1f}], above it in {100 * v['share_of_texts_above']:.0f}% of the texts")
print("exponent", OUT["exponent"]); print("precision", OUT["precision"])
