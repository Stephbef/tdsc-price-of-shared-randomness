#!/usr/bin/env python3
"""E9, independent recomputation from the raw files (NumPy only). Written without reusing the packaged analysis.
usage: e9_independent.py <npz dir> <extracted archive dir> <packaged summary json or -> <out json>"""
import json, math, sys, numpy as np
npz, src, pk, outp = sys.argv[1:5]
RULES = ["none", "ssg0.5", "ssg0.2", "full"]; rng = np.random.default_rng(4242); NB = 5000
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def rounds_of(mrow, n):
    t = k = 0
    while t < n: t += min(int(mrow[t]) + 1, n - t); k += 1
    return k
def ci(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def mci(x): x = np.asarray(x, float); se = x.std(ddof=1)/math.sqrt(len(x)); return [float(x.mean()), float(x.mean()-1.96*se), float(x.mean()+1.96*se)]
OUT = {}
PK = json.load(open(pk)) if pk != "-" else None
for T, tag in (("1.0", "T1000"), ("0.7", "T700")):
    one = {r["id"]: r for r in jl(f"{src}/results/e9/E9/one_{tag}.jsonl")}
    texts = jl(f"{src}/results/e9/E9/texts_{tag}_test.jsonl"); cal = json.load(open(f"{src}/results/e9/E9/calib_{tag}.json"))
    assert all(len(t["gen"]) == 128 for t in texts) and len(texts) == 500 and len(one) == 500
    O = OUT[T] = {"one": {}, "trees": {}, "calib": {d: {r: [round(cal[d][r]["u"], 3), round(cal[d][r]["w"], 3)] for r in RULES} for d in ("d1", "d2")}, "cal_positions": cal["positions"]}
    for k in [k for k in next(iter(one.values())) if k != "id"]: O["one"][k] = mci([one[i][k] for i in one])
    for d in ("d1", "d2"):
        z = np.load(f"{npz}/tree_{d}_{tag}.npz"); m = z["m"].astype(np.int64); ids = z["ids"].tolist(); sizes = z["sizes"].tolist(); n = int(z["n_new"])
        assert list(z["rules"]) == RULES and m.shape == (500, 4, 128, 5) and set(ids) == set(one)
        left = (n - np.arange(n))[None, None, :, None]; sz = np.array(sizes)[None, None, None, :]
        inv = {"m<=size": bool((m <= sz).all()), "m<=tokens_left": bool((m <= left).all()), "monotone_in_size": bool((np.diff(m, axis=3) >= 0).all())}
        R = np.array([[[rounds_of(m[i, r, :, s], n) for s in range(len(sizes))] for r in range(4)] for i in range(len(ids))], float)   # texts x rules x sizes
        idx = rng.integers(0, len(ids), (NB, len(ids))); D = O["trees"][d] = {"invariants": inv, "sizes": {}}
        gin = np.array([one[i]["gini"] for i in ids])
        for s, N in enumerate(sizes):
            tot = R[:, :, s].sum(0); bt = R[:, :, s][idx].sum(1); tpr = len(ids)*n/tot
            g = {r: tot[0]/tot[j]-1 for j, r in enumerate(RULES)}; gb = {r: bt[:, 0]/bt[:, j]-1 for j, r in enumerate(RULES)}
            row = {"tokens_per_round": {r: float(tpr[j]) for j, r in enumerate(RULES)}, "tpr_ci": {r: ci(len(ids)*n/bt[:, j]) for j, r in enumerate(RULES)},
                   "gain": {r: [float(g[r])]+ci(gb[r]) for r in RULES[1:]}, "accepted_per_start": {r: float(m[:, j, :, s].mean()) for j, r in enumerate(RULES)},
                   "retention": {r: [float(g[r]/g["full"])]+ci(gb[r]/gb["full"]) for r in ("ssg0.5", "ssg0.2")},
                   "full_minus_ssg0.2": [float(g["full"]-g["ssg0.2"])]+ci(gb["full"]-gb["ssg0.2"]), "ssg0.2_minus_ssg0.5": [float(g["ssg0.2"]-g["ssg0.5"])]+ci(gb["ssg0.2"]-gb["ssg0.5"]),
                   "fewer_target_calls": {r: float(1-tot[j]/tot[0]) for j, r in enumerate(RULES)}}
            pt = R[:, 0, s][:, None]/R[:, :, s]-1                                   # per-text gain
            row["per_text"] = {r: {"share_positive": float((pt[:, j] > 0).mean()), "share_negative": float((pt[:, j] < 0).mean()), "median": float(np.median(pt[:, j]))} for j, r in enumerate(RULES) if j}
            ter = np.argsort(gin); k = len(ids)//3; row["gain_by_gini_tercile"] = {}
            for name, sel in (("low", ter[:k]), ("mid", ter[k:2*k]), ("high", ter[2*k:])):
                t2 = R[sel, :, s].sum(0); row["gain_by_gini_tercile"][name] = {"mean_gini": float(gin[sel].mean()), "tpr_none": float(len(sel)*n/t2[0]), **{r: float(t2[0]/t2[j]-1) for j, r in enumerate(RULES) if j}}
            row["corr_text_gain_ssg0.2_vs_gini"] = float(np.corrcoef(pt[:, 2], gin)[0, 1])
            if PK:
                q = PK["temps"][T]["trees"][d]["sizes"][str(N)]
                row["max_abs_diff_vs_packaged"] = float(max([abs(q["tokens_per_round"][r]-row["tokens_per_round"][r]) for r in RULES]+[abs(q["gain"][r][0]-row["gain"][r][0]) for r in RULES[1:]]))
                row["max_ci_diff_vs_packaged"] = float(max(abs(q["gain"][r][i]-row["gain"][r][i]) for r in RULES[1:] for i in (1, 2)))
            D["sizes"][str(N)] = row
        f = m[:, :, :, sizes.index(1)].mean(2); D["first_node_vs_exact"] = {}
        for j, r in enumerate(RULES):
            ex = np.array([one[i][f"{d}|{r}|k1"] for i in ids]); dl = f[:, j]-ex; se = dl.std(ddof=1)/math.sqrt(len(dl))
            D["first_node_vs_exact"][r] = {"tree": float(f[:, j].mean()), "exact": float(ex.mean()), "z": float(dl.mean()/se) if se > 0 else None, "identical": bool((dl == 0).all())}
    for a in (0.5, 0.2):
        dl = np.array([one[i][f"self_agreement|ssg{a:g}"]-(1-a*one[i]["gini"]) for i in one]); O.setdefault("identity", {})[f"ssg{a:g}"] = {"mean_diff": float(dl.mean()), "z": float(dl.mean()/(dl.std(ddof=1)/math.sqrt(len(dl))))}
P = {"temp": "1.0", "rule": "ssg0.2", "sizes": [32, 64], "drafters": {}}
for d in ("d1", "d2"):
    c = {}
    for N in (32, 64):
        row = OUT["1.0"]["trees"][d]["sizes"][str(N)]; g = row["gain"]["ssg0.2"]; gf = row["gain"]["full"][0]
        c[str(N)] = {"c1": g[0] >= 0.05, "c2": g[1] > 0, "c3": g[0] >= 0.8*gf, "gain": g, "gain_full": gf}
    P["drafters"][d] = {"per_size": c, "holds": all(v["c1"] and v["c2"] and v["c3"] for v in c.values())}
P["holds"] = any(v["holds"] for v in P["drafters"].values()); OUT["H11"] = P
json.dump(OUT, open(outp, "w"), indent=1)
pc = lambda x: f"{100*x:+.1f}"
print("H11:", P["holds"], {d: v["holds"] for d, v in P["drafters"].items()})
for T in ("1.0", "0.7"):
    for d in ("d1", "d2"):
        D = OUT[T]["trees"][d]; print(f"\nT={T} {d} invariants {D['invariants']}")
        for N, row in D["sizes"].items():
            print(f" N={N:>2}: tok/round " + " ".join(f"{r} {row['tokens_per_round'][r]:.3f}" for r in RULES) + " | gain% " + " ".join(f"{r} {pc(row['gain'][r][0])} [{pc(row['gain'][r][1])};{pc(row['gain'][r][2])}]" for r in RULES[1:])
                  + f" | kept {row['retention']['ssg0.5'][0]:.2f} {row['retention']['ssg0.2'][0]:.2f} [{row['retention']['ssg0.2'][1]:.2f};{row['retention']['ssg0.2'][2]:.2f}] | full-ssg0.2 {pc(row['full_minus_ssg0.2'][0])} [{pc(row['full_minus_ssg0.2'][1])};{pc(row['full_minus_ssg0.2'][2])}]"
                  + (f" | diff vs packaged {row['max_abs_diff_vs_packaged']:.1e}, CI {row['max_ci_diff_vs_packaged']:.4f}" if PK else ""))
        print("  first node vs exact:", {r: (round(v["tree"], 4), round(v["exact"], 4), None if v["z"] is None else round(v["z"], 2), v["identical"]) for r, v in D["first_node_vs_exact"].items()})
    print(f" T={T} identity E||P_S||^2 = 1 - a*Gini:", OUT[T]["identity"], "| calib", OUT[T]["calib"])
