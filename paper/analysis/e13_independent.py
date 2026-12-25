#!/usr/bin/env python3
"""E13, independent recomputation from the raw files (NumPy only). Written without reusing the packaged analysis.
It recomputes: tokens per round, gains and their bootstrap intervals for every arm; the share of the full-sharing gain
that each price keeps (H12); the exchange-rate ratios (H14); the one-token acceptance table; the extraction-cost
ratios of both families (H15); the full-precision control (FP). It then compares each value with the packaged summary.
usage: e13_independent.py <npz dir> <extracted archive dir> <packaged summary json> <out json>"""
import json, math, sys, numpy as np
npz, src, pk, outp = sys.argv[1:5]
R0 = f"{src}/results/e13/E13"; PK = json.load(open(pk)); NB = 4000
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def ci(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def rounds_of(row, n):
    t = k = 0
    while t < n: t += min(int(row[t]) + 1, n - t); k += 1
    return k
def alpha_of(r): return 1.0 if r == "none" else 0.0 if r == "full" else float(r[3:])
ARMS = {"A10": ["d1", "d2"], "A07": ["d1", "d2"], "TP": ["d1", "d2"], "OL": ["od"], "ID": ["target"], "FP": ["d1", "d2"]}
OUT = {"arms": {}}; ROUNDS = {}; IDX = {}; worst = {"tpr": 0.0, "gain": 0.0, "gain_ci": 0.0}
for a, (arm, drs) in enumerate(ARMS.items()):
    OUT["arms"][arm] = {}
    for d in drs:
        z = np.load(f"{npz}/tree_{arm}_{d}.npz"); m = z["m"].astype(np.int64); rules = [str(r) for r in z["rules"]]; sizes = [int(s) for s in z["sizes"]]; n = int(z["n_new"]); T = m.shape[0]
        left = (n - np.arange(n))[None, None, :, None]
        assert (m <= np.array(sizes)[None, None, None, :]).all() and (m <= left).all() and (np.diff(m, axis=3) >= 0).all() and (m >= 0).all()
        R = np.array([[[rounds_of(m[i, r, :, s], n) for s in range(len(sizes))] for r in range(len(rules))] for i in range(T)], float)
        ROUNDS[(arm, d)] = (R, rules, sizes, [int(i) for i in z["ids"]])
        if arm not in IDX: IDX[arm] = np.random.default_rng(1000 + a).integers(0, T, (NB, T))
        idx = IDX[arm]; D = OUT["arms"][arm][d] = {"n_texts": T, "rules": rules, "sizes": {}}
        for s, N in enumerate(sizes):
            tot = R[:, :, s].sum(0); bt = R[:, :, s][idx].sum(1)
            row = {"tokens_per_round": {r: float(T * n / tot[j]) for j, r in enumerate(rules)},
                   "target_passes_per_token": {r: float(tot[j] / (T * n)) for j, r in enumerate(rules)},
                   "gain": {r: [float(tot[0] / tot[j] - 1)] + ci(bt[:, 0] / bt[:, j] - 1) for j, r in enumerate(rules) if j},
                   "fewer_target_passes": {r: float(1 - tot[j] / tot[0]) for j, r in enumerate(rules) if j}}
            pt = R[:, 0, s][:, None] / R[:, :, s] - 1
            row["share_of_texts_faster"] = {r: float((pt[:, j] > 0).mean()) for j, r in enumerate(rules) if j}
            q = PK["arms"][arm]["trees"][d]["sizes"][str(N)]
            worst["tpr"] = max(worst["tpr"], max(abs(q["tokens_per_round"][r] - row["tokens_per_round"][r]) for r in rules))
            worst["gain"] = max(worst["gain"], max(abs(q["gain"][r][0] - row["gain"][r][0]) for r in rules[1:]))
            worst["gain_ci"] = max(worst["gain_ci"], max(abs(q["gain"][r][i] - row["gain"][r][i]) for r in rules[1:] for i in (1, 2)))
            D["sizes"][str(N)] = row
        # share of the full-sharing gain kept by each price, pooled over tree sizes 8..64
        si = [sizes.index(N) for N in (8, 16, 32, 64)]; jf = rules.index("full")
        def kept(tot):  # tot: (..., rules, sizes)
            g = tot[..., :1, :] / tot - 1; g = g[..., si].mean(-1); return g / g[..., jf:jf + 1]
        k0 = kept(R.sum(0)[None])[0]; kb = kept(R[idx].sum(1))
        D["kept"] = {r: [float(k0[j])] + ci(kb[:, j]) for j, r in enumerate(rules) if 0 < j < jf}; D["_kb"] = kb; D["_k0"] = k0
OUT["compare_trees"] = worst

# H11r, H13, H17 (same criteria as registered)
def h11(arm, sizes, need_min):
    o = {}
    for d in ARMS[arm]:
        c = {}
        for N in sizes:
            g = OUT["arms"][arm][d]["sizes"][str(N)]["gain"]; c[str(N)] = {"gain": g["ssg0.2"], "gain_full": g["full"], "c1": g["ssg0.2"][0] >= 0.05, "c2": g["ssg0.2"][1] > 0, "c3": g["ssg0.2"][0] >= 0.8 * g["full"][0]}
        o[d] = {"per_size": c, "holds": all((v["c1"] or not need_min) and v["c2"] and v["c3"] for v in c.values())}
    return {"drafters": o, "holds": any(v["holds"] for v in o.values()), "holds_for_every_drafter": all(v["holds"] for v in o.values())}
OUT["H11r"] = h11("A10", (32, 64), True); OUT["H13"] = h11("TP", (32,), False); OUT["H17"] = h11("OL", (32,), False)

# H12: mean of the four conditions, bootstrap over the texts of each arm (same resample for both drafters of an arm)
H12 = {"alphas": {}}; conds = [("A10", "d1"), ("A10", "d2"), ("A07", "d1"), ("A07", "d2")]
rules = ROUNDS[("A10", "d1")][1]
for j, r in enumerate(rules):
    if r in ("none", "full"): continue
    al = alpha_of(r); pred = 1 - al * al
    pm = float(np.mean([OUT["arms"][a][d]["_k0"][j] for a, d in conds])); bm = np.mean([OUT["arms"][a][d]["_kb"][:, j] for a, d in conds], axis=0)
    H12["alphas"][f"{al:g}"] = {"price": 1 / al, "prediction": pred, "mean": pm, "ci95": ci(bm), "abs_error": abs(pm - pred), "within_0.04": abs(pm - pred) <= 0.04, "new": al not in (0.5, 0.2),
                                "per_condition": {f"{a}|{d}": OUT["arms"][a][d]["kept"][r] for a, d in conds}, "packaged_mean": PK["H12"]["alphas"][f"{al:g}"]["mean"]}
H12["holds"] = all(v["within_0.04"] for v in H12["alphas"].values() if v["new"]); H12["max_abs_diff_vs_packaged"] = max(abs(v["mean"] - v["packaged_mean"]) for v in H12["alphas"].values())
OUT["H12"] = H12
for arm in OUT["arms"]:
    for d in OUT["arms"][arm]: OUT["arms"][arm][d].pop("_kb"); OUT["arms"][arm][d].pop("_k0")

# one-token table and H14 (exchange rate), from the per-text records
ONE = {}; H14 = {"per_condition": {}, "pooled": {}}; num = {}; den = {}
for arm in ("A10", "A07", "TP", "OL"):
    rec = jl(f"{R0}/{arm}/one.jsonl"); keys = [k for k in rec[0] if k not in ("id", "gini_pos")]; ONE[arm] = {"n_texts": len(rec)}
    for k in keys:
        x = np.array([r[k] for r in rec], float); se = x.std(ddof=1) / math.sqrt(len(x)); ONE[arm][k] = [float(x.mean()), float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)]
    for d in ARMS[arm]:
        if f"kl|{d}" not in rec[0]: continue
        base = np.array([r[f"kl|{d}"] for r in rec])
        for k in keys:
            if k.startswith(f"kl|{d}|ssg"):
                al = float(k.split("ssg")[1]); s = np.array([r[k] for r in rec]); H14["per_condition"].setdefault(f"{arm}|{d}", {})[f"{al:g}"] = float(s.sum() / (base.sum() / al))
                if arm in ("A10", "A07"): num[al] = num.get(al, 0) + s.sum(); den[al] = den.get(al, 0) + base.sum() / al
for al in sorted(num, reverse=True):
    H14["pooled"][f"{al:g}"] = {"price": 1 / al, "ratio": float(num[al] / den[al]), "packaged": PK["H14"]["alphas"][f"{al:g}"]["ratio"], "packaged_ci95": PK["H14"]["alphas"][f"{al:g}"]["ci95"], "within_5pct": abs(num[al] / den[al] - 1) <= 0.05}
H14["holds"] = all(v["within_5pct"] for v in H14["pooled"].values()); H14["max_abs_diff_vs_packaged"] = max(abs(v["ratio"] - v["packaged"]) for v in H14["pooled"].values())
OUT["one"] = ONE; OUT["H14"] = H14

# X12 / H15: rounds needed for a median error below eps, by log-log interpolation between checkpoints
def med_curve(e, gaps=4):  # lower median over contexts x gaps, as torch.nanmedian
    x = e[:, :, :gaps].transpose(1, 0, 2).reshape(e.shape[1], -1); k = (x.shape[1] - 1) // 2; return np.partition(x, k, axis=1)[:, k]
def to_eps(ck, med, eps):
    lx, lm = np.log(np.asarray(ck, float)), np.log(np.maximum(med, 1e-300))
    for i in range(len(ck)):
        if med[i] <= eps:
            if i == 0: return float(ck[0])
            return float(math.exp(lx[i - 1] + (math.log(eps) - lm[i - 1]) * (lx[i] - lx[i - 1]) / (lm[i] - lm[i - 1])))
    return None
X = {}; EPSL = (0.1, 0.15, 0.2, 0.3)
for fam in ("qwen", "olmo"):
    z = np.load(f"{npz}/x12_{fam}.npz"); ck = z["checkpoints"].tolist(); meth = {"private": "private_mle", "ssg_0.5": "ssg_0.5", "ssg_0.2": "ssg_0.2", "ssg_0.1": "ssg_0.1", "ssg_0.05": "ssg_0.05", "gumbel": "gumbel"}
    E = {k: z["err_" + v] for k, v in meth.items()}; nC = E["private"].shape[0]; F = X[fam] = {"n_contexts": nC, "max_rounds": ck[-1], "rounds": {}, "ratio": {}, "slope": {}, "median_error": {}}
    lx = np.log(np.asarray(ck, float)); sel = np.asarray(ck) >= 256
    for k, e in E.items():
        med = med_curve(e); F["rounds"][k] = {f"{q:g}": to_eps(ck, med, q) for q in EPSL}; F["slope"][k] = float(np.polyfit(lx[sel], np.log(med[sel]), 1)[0]); F["median_error"][k] = {str(c): float(v) for c, v in zip(ck, med)}
    idx = np.random.default_rng(77).integers(0, nC, (1000, nC)); bs = {k: {q: [] for q in EPSL} for k in E}
    for b in range(len(idx)):
        for k, e in E.items():
            med = med_curve(e[idx[b]])
            for q in EPSL: v = to_eps(ck, med, q); bs[k][q].append(np.nan if v is None else v)
    for k in E:
        if k == "private": continue
        F["ratio"][k] = {}
        for q in EPSL:
            a, b = F["rounds"]["private"][f"{q:g}"], F["rounds"][k][f"{q:g}"]; ra = np.array(bs["private"][q]) / np.array(bs[k][q]); ok = ~np.isnan(ra)
            F["ratio"][k][f"{q:g}"] = {"value": None if a is None or b is None else a / b, "ci95": ci(ra[ok]) if ok.sum() > 50 else None, "n_valid": int(ok.sum()),
                                      "packaged": PK["H15"]["families"][fam]["ratio_private_over"].get(k, {}).get(f"{q:g}")}
    F["top1_prob_median"] = PK["H15"]["families"][fam]["top1_prob_median"]
H15 = {"eps": 0.1, "alphas": {}}
for k, al in (("ssg_0.5", 0.5), ("ssg_0.2", 0.2)):
    a, b = X["qwen"]["ratio"][k]["0.1"]["value"], X["olmo"]["ratio"][k]["0.1"]["value"]; H15["alphas"][f"{al:g}"] = {"price": 1 / al, "qwen": a, "olmo": b, "second_over_first": b / a, "within_25pct": abs(b / a - 1) <= 0.25}
H15["holds"] = all(v["within_25pct"] for v in H15["alphas"].values())
H15["max_rel_diff_vs_packaged"] = max(abs(v["value"] / v["packaged"] - 1) for f in X.values() for k in f["ratio"] for v in f["ratio"][k].values() if v["value"] and v["packaged"])
OUT["X12"] = X; OUT["H15"] = H15

# FP control: gain in full precision minus gain in half precision, same 64 texts, paired bootstrap
FP = {"cells": {}, "threshold": 0.01}
for d in ("d1", "d2"):
    Rf, rf, sf, idf = ROUNDS[("FP", d)]; Ra, ra, sa, ida = ROUNDS[("A10", d)]; pos = [ida.index(i) for i in idf]; idx = np.random.default_rng(5).integers(0, len(idf), (NB, len(idf)))
    for N in (32, 64):
        s = sf.index(N); s2 = sa.index(N)
        for r in ("ssg0.5", "ssg0.2", "full"):
            A = Ra[pos][:, [0, ra.index(r)], s2]; B = Rf[:, [0, rf.index(r)], s]; g = lambda M: M[..., 0].sum(-1) / M[..., 1].sum(-1) - 1
            dv = g(B[None])[0] - g(A[None])[0]; db = g(B[idx]) - g(A[idx])
            FP["cells"][f"{d}|{N}|{r}"] = {"gain_bf16": float(g(A[None])[0]), "gain_fp32": float(g(B[None])[0]), "difference": [float(dv)] + ci(db), "within": abs(dv) <= 0.01}
reg = [k for k in FP["cells"] if not k.endswith("ssg0.5")]
FP["registered_cells"] = reg; FP["holds"] = all(FP["cells"][k]["within"] for k in reg); FP["max_abs_difference_registered"] = max(abs(FP["cells"][k]["difference"][0]) for k in reg); FP["n_within"] = sum(FP["cells"][k]["within"] for k in reg)
OUT["FP"] = FP
json.dump(OUT, open(outp, "w"), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
pc = lambda x: f"{100 * x:+.1f}"
print("trees vs packaged: max |diff| tokens/round %.1e, gain %.1e, gain CI %.4f" % (worst["tpr"], worst["gain"], worst["gain_ci"]))
for arm in OUT["arms"]:
    for d in OUT["arms"][arm]:
        D = OUT["arms"][arm][d]; row = D["sizes"]["32"]
        print(f"{arm} {d} N=32 tok/round none {row['tokens_per_round']['none']:.3f} | gain% " + " ".join(f"{r} {pc(v[0])} [{pc(v[1])};{pc(v[2])}]" for r, v in row["gain"].items()) + " | kept " + " ".join(f"{r} {v[0]:.3f}" for r, v in D["kept"].items()))
print("H11r", OUT["H11r"]["holds"], OUT["H11r"]["holds_for_every_drafter"], "| H13", OUT["H13"]["holds"], OUT["H13"]["holds_for_every_drafter"], "| H17", OUT["H17"]["holds"])
print("H12", H12["holds"], "max diff vs packaged %.4f" % H12["max_abs_diff_vs_packaged"], {a: (round(v["mean"], 4), [round(x, 4) for x in v["ci95"]], round(v["prediction"], 4)) for a, v in H12["alphas"].items()})
print("H14", H14["holds"], "max diff vs packaged %.1e" % H14["max_abs_diff_vs_packaged"], {a: round(v["ratio"], 4) for a, v in H14["pooled"].items()}, "| OL", H14["per_condition"].get("OL|od"))
print("H15", H15["holds"], H15["alphas"], "max rel diff vs packaged %.2e" % H15["max_rel_diff_vs_packaged"])
for fam in X: print(fam, "rounds@0.1", {k: (None if v["0.1"] is None else round(v["0.1"])) for k, v in X[fam]["rounds"].items()}, "ratios@0.1", {k: (round(v["0.1"]["value"], 2), None if v["0.1"]["ci95"] is None else [round(x, 2) for x in v["0.1"]["ci95"]]) for k, v in X[fam]["ratio"].items()}, "slopes", {k: round(v, 3) for k, v in X[fam]["slope"].items()})
print("FP", FP["holds"], FP["n_within"], "of", len(reg), "max |diff| %.4f" % FP["max_abs_difference_registered"])
