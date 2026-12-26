#!/usr/bin/env python3
"""Every number of the manuscript (v2.5), as a flat table key -> printed string, with its source.
Sources (all recomputed from raw results by kept scripts):
  I   out/e13_independent.json   e13_independent.py on the raw E13 files (independent code)
  S   summary_e13.json           the frozen E13 analysis (identical on the server and off-line)
  E9  e9_independent.json        e9_independent.py on the raw E9 files
  E1  out/check_v2_sharper_output.txt   check_v2_sharper.py on results_tdsc_n1_confirm.tar.gz
  V15 numbers.json               analysis/recompute.py of the repository (E8, corrected analysis)
  R   out/v23_reanalysis.json    v23_reanalysis.py on the raw E13 files (secondary quantities, none registered)
  F   out/price_example.json     price_example.py (numerical example of Theorem 2, no model involved)
  Q   out/v24_extra.json         v24_extra.py on the raw E13 files (further secondary quantities, none registered)
  W   out/v25_extra.json         v25_extra.py on the raw tree files of E9 and E13 (tree sizes, target passes saved, positions; secondary, none registered)
  C   out/check_statements.json  check_statements.py (numerical checks of remarks, no model involved)
usage: paper_numbers.py <e13_independent.json> <summary_e13.json> <e9_independent.json> <check_v2_sharper_output.txt> <v1.5 numbers.json> <v23_reanalysis.json> <price_example.json> <v24_extra.json> <v25_extra.json> <check_statements.json> <out dir>"""
import json, re, sys
pI, pS, pE9, pE1, pV, pR, pF, pQ, pW, pC, out = sys.argv[1:12]
I, S, E9, V15, R, Fr, Q, Wx, Cx = (json.load(open(p)) for p in (pI, pS, pE9, pV, pR, pF, pQ, pW, pC)); E1 = open(pE1).read()
VAL = {}; SRC = {}
def put(k, v, src): assert k not in VAL, k; VAL[k] = v; SRC[k] = src
pc = lambda x, n=1: f"{100 * x:.{n}f}"
ci = lambda lo, hi, f=pc: f"[{f(lo)},\\,{f(hi)}]"
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
def thousands(x): return f"{int(round(x)):,}".replace(",", "{,}")

# ---- trees: tokens per target pass, gains, passes per token
for arm, drs in I["arms"].items():
    for d, D in drs.items():
        put(f"n.{arm}", str(D["n_texts"]), "I") if f"n.{arm}" not in VAL else None
        for N, row in D["sizes"].items():
            for r, v in row["tokens_per_round"].items(): put(f"tpr.{arm}.{d}.{N}.{r}", f2(v), "I"); put(f"ppt.{arm}.{d}.{N}.{r}", f3(row["target_passes_per_token"][r]), "I"); put(f"passes.{arm}.{d}.{N}.{r}", f"{128 * row['target_passes_per_token'][r]:.1f}", "I")   # target passes for a response of 128 tokens
            for r, g in row["gain"].items():
                nd = 1 if g[2] < 0.9995 else 0   # gains above 100% (ideal drafter) are printed without decimals
                put(f"g.{arm}.{d}.{N}.{r}", pc(g[0], nd), "I"); put(f"gci.{arm}.{d}.{N}.{r}", ci(g[1], g[2], lambda x: pc(x, nd)), "I"); put(f"fewer.{arm}.{d}.{N}.{r}", pc(row["fewer_target_passes"][r]), "I")
                put(f"faster.{arm}.{d}.{N}.{r}", pc(row["share_of_texts_faster"][r], 0), "I")
        for r, k in D["kept"].items(): put(f"kept.{arm}.{d}.{r}", f2(k[0]), "I"); put(f"keptci.{arm}.{d}.{r}", ci(k[1], k[2], f2), "I")
# ranges used in the abstract and the introduction (three drafters, price 5 and price 2, trees of 32 nodes, temperature 1)
trio = [("A10", "d1"), ("A10", "d2"), ("OL", "od")]
for r, name in (("ssg0.2", "p5"), ("ssg0.5", "p2"), ("full", "full")):
    g = [I["arms"][a][d]["sizes"]["32"]["gain"][r][0] for a, d in trio]; put(f"range.{name}.lo", pc(min(g), 0), "I"); put(f"range.{name}.hi", pc(max(g), 0), "I")
    f = [I["arms"][a][d]["sizes"]["32"]["fewer_target_passes"][r] for a, d in trio]; put(f"rangefewer.{name}.lo", pc(min(f), 0), "I"); put(f"rangefewer.{name}.hi", pc(max(f), 0), "I")
g07 = [I["arms"]["A07"][d]["sizes"]["32"]["gain"]["ssg0.2"][0] for d in ("d1", "d2")]; put("range07.p5.lo", pc(min(g07), 0), "I"); put("range07.p5.hi", pc(max(g07), 0), "I")
gtp = [I["arms"]["TP"][d]["sizes"]["32"]["gain"]["ssg0.2"][0] for d in ("d1", "d2")]; put("rangetp.p5.lo", pc(min(gtp), 0), "I"); put("rangetp.p5.hi", pc(max(gtp), 0), "I")
# envelope over tree sizes of the gain of price 5 (bounds any throughput gain when both rules share the round time)
for a, d in trio:
    gg = [I["arms"][a][d]["sizes"][N]["gain"]["ssg0.2"][0] for N in ("1", "8", "16", "32", "64")]; put(f"env.{a}.{d}.lo", pc(min(gg)), "I"); put(f"env.{a}.{d}.hi", pc(max(gg)), "I")

# ---- H11r, H13, H17, H12, H14, H15, FP
for h in ("H11r", "H13", "H17"): put(f"{h}.holds", "holds" if I[h]["holds"] else "fails", "I"); put(f"{h}.every", "yes" if I[h]["holds_for_every_drafter"] else "no", "I")
for d in ("d1", "d2"):
    for N in ("32", "64"):
        c = I["H11r"]["drafters"][d]["per_size"][N]; put(f"H11r.ret.{d}.{N}", f2(c["gain"][0] / c["gain_full"][0]), "I")
for a, v in I["H12"]["alphas"].items():
    put(f"h12.{a}.price", f"{v['price']:.2f}".rstrip("0").rstrip("."), "I"); put(f"h12.{a}.pred", f3(v["prediction"] + 1e-9), "I"); put(f"h12.{a}.mean", f3(v["mean"]), "I"); put(f"h12.{a}.ci", ci(*v["ci95"], f3), "I"); put(f"h12.{a}.err", f3(v["abs_error"]), "I")
for a, v in I["H12"]["alphas"].items():
    for c, w in v["per_condition"].items(): put(f"h12c.{a}.{c}", f2(w[0]), "I")
put("h12.maxerr", f3(max(v["abs_error"] for v in I["H12"]["alphas"].values())), "I"); put("h12.maxerr.new", f3(max(v["abs_error"] for v in I["H12"]["alphas"].values() if v["new"])), "I"); put("H12.holds", "holds" if I["H12"]["holds"] else "fails", "I")
put("h12.p10.more", pc(I["H12"]["alphas"]["0.1"]["mean"] - I["H12"]["alphas"]["0.2"]["mean"], 0), "I")                       # share of the gain that price 10 adds to price 5, in points
put("h12.0.35.pct", pc(I["H12"]["alphas"]["0.35"]["mean"], 0), "I"); put("h12.p5.pct", pc(I["H12"]["alphas"]["0.2"]["mean"], 0), "I"); put("h12.p2.pct", pc(I["H12"]["alphas"]["0.5"]["mean"], 0), "I")
for a, v in I["H14"]["pooled"].items(): put(f"h14.{a}", f3(v["ratio"]), "I"); put(f"h14ci.{a}", ci(*v["packaged_ci95"], f3), "S")
put("h14.maxdev", pc(max(abs(v["ratio"] - 1) for v in I["H14"]["pooled"].values())), "I"); put("H14.holds", "holds" if I["H14"]["holds"] else "fails", "I")
allc = [abs(x - 1) for c in I["H14"]["per_condition"].values() for x in c.values()]; put("h14.maxdev.cond", pc(max(allc)), "I"); put("h14.ncond", str(len(allc)), "I")
for a in ("0.5", "0.2"): put(f"h14.OL.{a}", f3(I["H14"]["per_condition"]["OL|od"][a]), "I")
npos = sum(I["one"][a]["n_texts"] for a in ("A10", "A07")) * 128   # target positions; each is compared with both drafters
put("h14.npos", thousands(npos), "I")
X = I["X12"]
for fam in ("qwen", "olmo"):
    F = X[fam]; put(f"x.{fam}.n", str(F["n_contexts"]), "I"); put(f"x.{fam}.maxrounds", thousands(F["max_rounds"]), "I"); put(f"x.{fam}.top1", f2(F["top1_prob_median"]), "S")
    for m, v in F["rounds"].items(): put(f"x.{fam}.rounds.{m}", thousands(v["0.1"]), "I"); put(f"x.{fam}.slope.{m}", "-" + f2(abs(F["slope"][m])), "I"); put(f"x.{fam}.slopeabs.{m}", f2(abs(F["slope"][m])), "I")
    for m, v in F["ratio"].items(): put(f"x.{fam}.ratio.{m}", f"{v['0.1']['value']:.1f}", "I"); put(f"x.{fam}.ratioci.{m}", ci(*v["0.1"]["ci95"], lambda x: f"{x:.1f}"), "I")
for a, v in I["H15"]["alphas"].items(): put(f"h15.{a}.rel", pc(abs(v["second_over_first"] - 1), 0), "I")
put("H15.holds", "holds" if I["H15"]["holds"] else "fails", "I")
FP = I["FP"]; put("fp.max", f2(100 * FP["max_abs_difference_registered"]), "I"); put("fp.nwithin", str(int(FP["n_within"])), "I"); put("fp.ncells", str(len(FP["registered_cells"])), "I"); put("FP.holds", "holds" if FP["holds"] else "fails", "I")
worst = max(FP["registered_cells"], key=lambda k: abs(FP["cells"][k]["difference"][0])); put("fp.worst.ci", ci(*FP["cells"][worst]["difference"][1:], lambda x: f"{100 * x:.1f}"), "I"); put("fp.worst.cell", worst.replace("|", ", "), "I")
allfp = [abs(c["difference"][0]) for c in FP["cells"].values()]; put("fp.nall", str(len(allfp)), "I"); put("fp.nall.within", str(sum(x <= 0.01 for x in allfp)), "I")

# ---- one-token acceptance (exact probabilities) and standard-test reference
for arm in ("A10", "A07", "OL", "TP"): put(f"tfmatch.{arm}", pc(I["one"][arm]["tf_match"][0]), "I")
for arm, o in I["one"].items():
    for k, v in o.items():
        if k != "n_texts": put(f"one.{arm}.{k}", f3(v[0]), "I")
for arm, d in trio:
    o = I["one"][arm]; put(f"distrust.{arm}.{d}", pc(o[f"{d}|standard"][0] - o[f"{d}|none|k1"][0]), "I"); put(f"back.{arm}.{d}", pc(o[f"{d}|ssg0.2|k1"][0] - o[f"{d}|none|k1"][0]), "I")
for arm, d in trio:
    sr = S["arms"][arm]["standard_reference"][d]
    for c, cv in sr["chains"].items():
        put(f"std.{arm}.{d}.{c}.standard", f2(cv["standard"][0]), "S")
        for r, x in cv["rules"].items(): put(f"std.{arm}.{d}.{c}.{r}", f2(x["tokens_per_round"][0]), "S"); put(f"stdd.{arm}.{d}.{c}.{r}", f"{x['minus_standard'][0]:+.2f}", "S"); put(f"stddci.{arm}.{d}.{c}.{r}", ci(*x["minus_standard"][1:], f2), "S")
# self-agreement identity E||P_S||^2 = 1 - alpha * Gini on real distributions
zs = [abs(v["z"]) for a in ("A10", "A07") for k, v in S["arms"][a]["checks"].items() if k.startswith("self_agreement")]; put("ident.maxz", f"{max(zs):.1f}", "S"); put("ident.n", str(len(zs)), "S")
md = [abs(v["mean_diff"]) for a in ("A10", "A07") for k, v in S["arms"][a]["checks"].items() if k.startswith("self_agreement")]; put("ident.maxdiff", f"{max(md):.4f}", "S")
# budget of Theorem 3: largest measured / bound over all arms, drafters, rules, sizes
br = [(x["ratio"], a, d, r, N) for a in S["arms"] for d, dv in (S["arms"][a].get("budget_T5") or {}).items() for r, rv in dv.items() for N, x in rv.items() if isinstance(x, dict) and x.get("ratio") is not None]
put("budget.max", f2(max(br)[0]), "S"); put("budget.max.where", "{} {} {} N={}".format(*max(br)[1:]), "S"); put("budget.ncells", str(len(br)), "S")
real = [b for b in br if b[1] != "ID"]; put("budget.max.real", f2(max(real)[0]), "S")
# throughput model (H16) and timings
T = S["throughput"]; put("H16.holds", "holds" if T["H16"]["holds"] else "fails", "S"); put("thr.auto", f"{T['autoregressive_tokens_per_s']:.1f}", "S")
for d in ("d1", "d2"):
    v = T["drafters"][d]["delays"]["50"]; put(f"thr.{d}.50.gain", pc(v["ssg0.2"]["gain_over_none"][0]), "S"); put(f"thr.{d}.50.ci", ci(*v["ssg0.2"]["gain_over_none"][1:]), "S"); put(f"thr.{d}.50.tps", f"{v['ssg0.2']['tokens_per_s']:.1f}", "S")
    v = T["drafters"][d]["delays"]["100"]; put(f"thr.{d}.100.gain", pc(v["ssg0.2"]["gain_over_none"][0]), "S"); put(f"thr.{d}.step", f"{T['drafters'][d]['drafter_step_ms']:.0f}", "S")
put("thr.target.ms", f"{T['timing']['ms']['target']['1']:.0f}", "S"); put("thr.noise.us", f"{1000 * T['timing']['ms']['noise_per_position']['one_price']:.0f}", "S")

for arm in ("A10", "A07", "OL", "TP"):
    for d, cv in S["arms"][arm]["calibration"].items():
        if isinstance(cv, dict) and "none" in cv:
            for r, v in cv.items(): put(f"cal.{arm}.{d}.{r}.w", f2(v["w"]), "S"); put(f"cal.{arm}.{d}.{r}.u", f2(v["u"]), "S")
# ---- E9 (first registered run), E1 (ceiling), E8 (seeded sampler, corrected analysis)
for T_, tag in (("1.0", "10"), ("0.7", "07")):
    for d in ("d1", "d2"):
        for N in ("32", "64"):
            for r, g in E9[T_]["trees"][d]["sizes"][N]["gain"].items(): put(f"e9.{tag}.{d}.{N}.{r}", pc(g[0]), "E9"); put(f"e9ci.{tag}.{d}.{N}.{r}", ci(g[1], g[2]), "E9")
put("H11.holds", "holds" if E9["H11"]["holds"] else "fails", "E9")
for d in ("d1", "d2"):
    for t in ("low", "mid", "high"): put(f"e9.terc.{d}.{t}", pc(E9["1.0"]["trees"][d]["sizes"]["32"]["gain_by_gini_tercile"][t]["ssg0.2"]), "E9")
m = re.search(r"contexts (\d+) \| mean max P ([\d.]+)", E1); put("e1.n", thousands(int(m.group(1))), "E1"); put("e1.maxp", f"{float(m.group(2)):.3f}", "E1")
for d, name in (("d1", "0.5B"), ("d2", "1.5B")):
    m = re.search(rf"Qwen {re.escape(name)}: standard test accepts ([\d.]+) on average; above max P in ([\d.]+)% of contexts, by ([\d.]+) on average there", E1)
    put(f"e1.{d}.acc", m.group(1), "E1"); put(f"e1.{d}.share", m.group(2), "E1"); put(f"e1.{d}.excess", m.group(3), "E1")
for fam, key in (("qwen", "target"), ("olmo", "olmo")):
    e = V15["E8"][key]; put(f"e8.{fam}.n", str(e["n_contexts"]), "V15")
    for q in ("0.1", "0.05"):
        put(f"e8.{fam}.seeded.{q}", thousands(e["rounds"]["seeded"][q]), "V15"); p = e["rounds"]["private"][q]; put(f"e8.{fam}.private.{q}", "{>}32{,}768" if p is None else thousands(p), "V15")
        s = e["speedup"][q]; put(f"e8.{fam}.red.{q}", f"{s['value']:.1f}", "V15"); put(f"e8.{fam}.redlb.{q}", "yes" if s["lower_bound_only"] else "no", "V15"); put(f"e8.{fam}.redci.{q}", ci(*s["ci95_censored"], lambda x: f"{x:.1f}"), "V15")
    put(f"e8.{fam}.slope.seeded", f2(abs(e["slope"]["seeded"]["value"])), "V15"); put(f"e8.{fam}.slope.private", f2(abs(e["slope"]["private"]["value"])), "V15")

# ---- both registered runs side by side (E9 and E13), trees of 32 nodes unless stated
def e9gain(T_, d, N, r): return E9[T_]["trees"][d]["sizes"][str(N)]["gain"][r]
for T_, tag in (("1.0", "10"), ("0.7", "07")):
    for d in ("d1", "d2"):
        t = E9[T_]["trees"][d]["sizes"]; put(f"e9tpr.{tag}.{d}.32", f2(t["32"]["tokens_per_round"]["none"]), "E9")
        for r in ("ssg0.5", "ssg0.2"): put(f"e9kept.{tag}.{d}.{r}", f2(sum(t[N]["gain"][r][0] for N in ("8", "16", "32", "64")) / sum(t[N]["gain"]["full"][0] for N in ("8", "16", "32", "64"))), "E9")
def both(N, r, temp):
    if temp == "1.0": return [e9gain("1.0", d, N, r)[0] for d in ("d1", "d2")] + [I["arms"][a][d]["sizes"][str(N)]["gain"][r][0] for a, d in trio]
    return [e9gain("0.7", d, N, r)[0] for d in ("d1", "d2")] + [I["arms"]["A07"][d]["sizes"][str(N)]["gain"][r][0] for d in ("d1", "d2")]
for name, N, r, temp in (("both.p5", 32, "ssg0.2", "1.0"), ("both07.p5", 32, "ssg0.2", "0.7"), ("both.p5.N1", 1, "ssg0.2", "1.0"), ("both.p5.N8", 8, "ssg0.2", "1.0"), ("both.p5.N64", 64, "ssg0.2", "1.0"), ("both.p2", 32, "ssg0.5", "1.0")):
    g = both(N, r, temp); put(f"{name}.lo", pc(min(g), 0), "I"); put(f"{name}.hi", pc(max(g), 0), "I")
# ---- secondary quantities (v23_reanalysis.py)
f0 = lambda x: f"{x:.0f}"; f1 = lambda x: f"{x:.1f}"; big = lambda x: thousands(x) if x >= 100 else f1(x)
XR = R["extraction"]
for fam, F in XR.items():
    put(f"xr.{fam}.peaked", pc(F["share_top1_above_0.9"], 0), "R"); put(f"xr.{fam}.nhes", str(F["n_hesitant"]), "R")
    for k, v in F["rounds"].items(): put(f"xr.{fam}.rci.{k}", ci(*v["ci95"], thousands), "R")
    for k, v in F["error_ratio_at_max"].items(): put(f"xr.{fam}.er.{k}", big(v["value"]), "R"); put(f"xr.{fam}.erci.{k}", ci(*v["ci95"], big), "R")
    for k, v in F["hesitant"].items():
        if "saving" in v: put(f"xr.{fam}.hes.{k}", f1(v["saving"]), "R"); put(f"xr.{fam}.hesci.{k}", ci(*v["ci95"], f1), "R")
for k in ("ssg_0.5", "ssg_0.2", "ssg_0.1", "ssg_0.05"):
    lo = min(XR[f]["error_ratio_from_8192"][k][0] for f in XR); hi = max(XR[f]["error_ratio_from_8192"][k][1] for f in XR); put(f"xr.plateau.{k}.lo", f1(lo), "R"); put(f"xr.plateau.{k}.hi", f1(hi), "R")
for k, a in (("ssg_0.5", "0.5"), ("ssg_0.2", "0.2")): put(f"h15.{a}.ci", ci(*R["H15_ratio"][k]["ci95"], f2), "R")
for c, h in R["hesitation"].items():
    arm, d = c.split("|")
    for t, v in h["terciles"].items(): put(f"terc.{arm}.{d}.{t}", pc(v["gain"]), "R")
for c, h in R["hesitation"].items():
    arm, d = c.split("|"); q = [100 * v["gain_per_start"] for v in h["positions"].values()]; put(f"pos.{arm}.{d}.first", f0(q[0]), "R"); put(f"pos.{arm}.{d}.last", f0(q[-1]), "R"); put(f"pos.{arm}.{d}.min", f0(min(q)), "R"); put(f"pos.{arm}.{d}.max", f0(max(q)), "R")   # gain at price 5 for rounds that start at positions 0-15, ..., 80-95
for arm, c in R["ceiling"].items():
    for r in ("ssg0.5", "ssg0.2"): put(f"ceil.{arm}.ideal.{r}", pc(c[f"ideal|{r}"]["mean"], 0), "R")
put("exp.mean", f2(R["exponent"]["mean"]), "R"); put("exp.lo", f2(min(R["exponent"]["per_condition"].values())), "R"); put("exp.hi", f2(max(R["exponent"]["per_condition"].values())), "R")
put("fp.signed", f2(R["precision"]["signed_mean_registered_points"]), "R")
# ---- one-token table in percent, and the ranges quoted in the text
for arm, o in I["one"].items():
    for k, v in o.items():
        if k != "n_texts" and (k == "max_p" or "|" in k) and not k.startswith(("kl", "entropy", "self")): put(f"onep.{arm}.{k}", pc(v[0]), "I")
dd = [I["one"][a][f"{d}|standard"][0] - I["one"][a][f"{d}|none|k1"][0] for a, d in trio]; bb = [I["one"][a][f"{d}|ssg0.2|k1"][0] - I["one"][a][f"{d}|none|k1"][0] for a, d in trio]
put("distrust.lo", pc(min(dd), 0), "I"); put("distrust.hi", pc(max(dd), 0), "I"); put("back.lo", pc(min(bb), 0), "I"); put("back.hi", pc(max(bb), 0), "I")
for a, d in trio + [("A07", "d1"), ("A07", "d2")]: put(f"p5std.{a}.{d}", f"{100 * abs(I['one'][a][f'{d}|ssg0.2|k1'][0] - I['one'][a][f'{d}|standard'][0]):.1f}", "I")            # one token: distance of price 5 from the standard test, in points
for a, v in I["H12"]["alphas"].items(): w = [x[0] for x in v["per_condition"].values()]; put(f"h12.{a}.range", f"{min(w):.2f}--{max(w):.2f}", "I")
dif = [100 * (I["arms"][arm][d]["sizes"]["32"]["gain"]["ssg0.2"][0] - e9gain(t, d, 32, "ssg0.2")[0]) for arm, t in (("A10", "1.0"), ("A07", "0.7")) for d in ("d1", "d2")]; put("rundiff.lo", f"{min(dif):.1f}", "I"); put("rundiff.hi", f"{max(dif):.1f}", "I")
for a, d in trio: c = S["arms"][a]["calibration"][d]["ssg0.2"]; put(f"calr.{a}.{d}", f2(c["w"] / c["u"]), "S")                               # weight of the public part relative to that of the drafter's log-probabilities (ideal drafter: 1)
for fam in ("qwen", "olmo"): F = XR[fam]["rounds"]; put(f"xr.{fam}.saving.ts_0.5", f1(F["private"]["value"] / F["ts_0.5"]["value"]), "R")
for fam, key in (("qwen", "target"), ("olmo", "olmo")): put(f"e8.{fam}.seededci.0.05", ci(*V15["E8"][key]["rounds_ci95_censored"]["seeded"]["0.05"], thousands), "V15")
# ---- further secondary quantities (v24_extra.py)
XQ = Q["extraction"]
for fam, F in XQ.items():
    for e, sv in F["saving_by_accuracy"].items():
        for m, v in sv.items(): put(f"sav.{fam}.{e}.{m}", f1(v), "Q")
    for k, name in (("ssg_0.2", "p5"), ("gumbel", "full")): put(f"xe.{fam}.nine.{name}", big(F["nine_gaps"][k]), "Q")
    put(f"xe.{fam}.fallback", pc(F["fallback_full"], 0), "Q")
    for m, v in F["saving_by_accuracy"]["0.1"].items(): assert abs(v - X[fam]["ratio"][m]["0.1"]["value"]) < 1e-6 * v, (fam, m)          # the same registered saving at 0.1, by a second code path
bu = [(x, c) for c, D in Q["budget"].items() for x in D.values()]; put("bu.ncells", str(len(bu)), "Q"); put("bu.max", f2(max(x for x, c in bu if c.startswith("ID"))), "Q"); put("bu.max.real", f2(max(x for x, c in bu if not c.startswith("ID"))), "Q")
assert max(bu)[1].startswith("ID")
PO = Q["positions"]; after = [100 * x for c in ("A10|d1", "A10|d2") for x in PO[c][1:]]; put("pos.after.lo", f0(min(after)), "Q"); put("pos.after.hi", f0(max(after)), "Q")
assert all(PO[c][0] < min(PO[c][1:]) for c in ("A10|d1", "A10|d2")) and all(f0(100 * PO[f"A10|{d}"][0]) == VAL[f"pos.A10.{d}.first"] for d in ("d1", "d2"))
PR = Q["prompts"]; df = [100 * (v["gain_other"] - v["gain_passage"]) for v in PR.values()]; put("pr.diff.lo", f0(min(df)), "Q"); put("pr.diff.hi", f0(max(df)), "Q"); assert min(df) > 0 and all(0.24 < v["n_passage"] / v["n"] < 0.27 for v in PR.values())   # "the quarter of the prompts"
put("exp.pass.lo", f1(Q["exponents"]["lo"]), "Q"); put("exp.pass.hi", f1(Q["exponents"]["hi"]), "Q"); put("fp.abs", f2(Q["precision"]["absolute_mean"]), "Q"); put("id.exact", f0(Q["ideal"]["exact_tokens_per_pass_N32"]), "Q")
# ---- throughput model: best tree sizes and the gain from 100 ms on
best = {(d, dl): (v["none"]["best_N"], v["ssg0.2"]["best_N"], v["ssg0.2"]["gain_over_none"][0]) for d in ("d1", "d2") for dl, v in T["drafters"][d]["delays"].items()}
assert all((a, b) == ((1, 1) if float(dl) <= 50 else (8, 8)) for (d, dl), (a, b, _) in best.items()), best                               # "one node up to 50 ms, eight nodes from 100 to 300 ms"
for d in ("d1", "d2"): assert len({pc(g) for (dd_, dl), (_, _, g) in best.items() if dd_ == d and float(dl) >= 100}) == 1                # the same printed gain at 100, 200 and 300 ms
# ---- numerical example of Theorem 2 (Fig. 2)
import numpy as np
ss, st, gF, MF = np.array(Fr["ssg"]), np.array(Fr["standard"]), Fr["gini"], Fr["ceiling"]
lowb = lambda A: np.maximum(1.0, np.maximum(gF / (1 - A ** 2), np.where(A > MF + 1e-9, gF / (gF - (A - MF) ** 2), 1.0))); at = np.exp(np.interp(st[0], ss[0], np.log(ss[1])))
put("fr.n", thousands(st.shape[1]), "F"); put("fr.share", pc(float((st[1] > at).mean())), "F"); put("fr.median", f1(float(np.median(st[1] / at))), "F"); put("fr.maxratio", f1(float((ss[1] / lowb(ss[0])).max())), "F")
for k in ("2", "5"): put(f"fr.cop.{k}", f1(Fr["copula"][k]["price"]), "F")                                                                 # price of the copula rule at the collision probability that SSG has at price k

# ---- larger trees with nothing shared, target passes saved, positions (v25_extra.py), remarks (check_statements.py)
TS = Wx["tree_size"]; hot, cold = ([v for k, v in TS.items() if k.split("|")[1] == T_] for T_ in ("1.0", "0.7")); assert len(hot) == 5 and len(cold) == 4
def rng_(name, xs): put(f"{name}.lo", pc(min(xs), 0), "W"); put(f"{name}.hi", pc(max(xs), 0), "W")
rng_("ts.none64.10", [v["none64"] for v in hot]); rng_("ts.none64.07", [v["none64"] for v in cold]); rng_("ts.full32.07", [v["full_32"] for v in cold]); rng_("ts.p5at64.07", [v["p5_at_64"] for v in cold]); rng_("pass.p5", [v["passes_saved_p5_32"] for v in hot])
assert all(abs(TS[f"2|{t}|{d}"]["p5_32"] - I["arms"][a][d]["sizes"]["32"]["gain"]["ssg0.2"][0]) < 1e-12 for t, a, d in (("1.0", "A10", "d1"), ("1.0", "A10", "d2"), ("1.0", "OL", "od"), ("0.7", "A07", "d1"), ("0.7", "A07", "d2"), ("top-p", "TP", "d1"), ("top-p", "TP", "d2")))   # the same gains by a second code path
assert all(abs(TS[f"1|{t}|{d}"]["p5_32"] - e9gain(t, d, 32, "ssg0.2")[0]) < 1e-12 for t in ("1.0", "0.7") for d in ("d1", "d2"))
assert [pc(f(v["p5_at_64"] for v in hot), 0) for f in (min, max)] == [VAL["both.p5.N64.lo"], VAL["both.p5.N64.hi"]]
assert all(v["none64_minus_full"][1] > 0 for v in cold)                                                                              # "at 0.7, 64 nodes with nothing shared save more passes than full sharing at 32 nodes": every interval above 0
assert all(v["none64_minus_p5"][1] <= 0 for v in hot) and sum(v["none64_minus_p5"][2] < 0 for v in hot) == 4                          # at 1.0 price 5 at 32 nodes is ahead in four conditions of five and tied in one
PO = Wx["positions"]; assert all(abs(PO[d][i] - Q["positions"][f"A10|{d}"][i]) < 1e-12 for d in ("d1", "d2") for i in range(6)); put("pos.OL.od.first16", f0(100 * PO["od"][0]), "W"); put("pos.OL.after.lo", f0(100 * min(PO["od"][1:])), "W"); put("pos.OL.after.hi", f0(100 * max(PO["od"][1:])), "W")
assert min(PO["od"][1:]) < PO["od"][0] < max(PO["od"][1:])                                                                           # "OLMo-2 shows no such effect"
put("fr.share.mean", pc(Cx["A"]["mean"], 0), "C"); assert Cx["B"]["largest_z"] < 3 and Cx["B"]["softmax"] - Cx["B"]["two_tokens"] > 0.05 and Cx["C"]["2"] > 2 * Cx["C"]["1"] and Cx["C"]["5"] > 5 * Cx["C"]["1"] and Cx["D"]["2"]["price_other_rule"] < 2 and Cx["D"]["5"]["price_other_rule"] < 5
gthr = [v["ssg0.2"]["gain_over_none"][0] for d in ("d1", "d2") for v in T["drafters"][d]["delays"].values()]; put("thr.p5.lo", pc(min(gthr), 0), "S"); put("thr.p5.hi", pc(max(gthr), 0), "S")
for fam in ("qwen", "olmo"): lo, hi = X[fam]["ratio"]["ssg_0.1"]["0.3"]["ci95"]; assert hi < 10                                     # at an error of 0.3 the saving at price 10 is below the price on both families

# ---- sentences that summarize several numbers: checked here, so that the text cannot drift from the data
verd = {h: VAL[f"{h}.holds"] for h in ("H11", "H11r", "H12", "H13", "H14", "H15", "H16", "H17", "FP")}
assert sum(v == "holds" for v in verd.values()) == 7 and verd["H15"] == "fails" and verd["FP"] == "fails", verd                    # "seven hold, two fail"
for fam in ("qwen", "olmo"):
    for m, k in (("ssg_0.5", 2), ("ssg_0.2", 5), ("ssg_0.1", 10)):
        lo, hi = X[fam]["ratio"][m]["0.1"]["ci95"]; assert lo <= k <= hi, (fam, m)                                                  # "the price lies inside the 95% interval in all six cases"
    lo, hi = X[fam]["ratio"]["ssg_0.05"]["0.1"]["ci95"]; assert hi < 20                                                             # "at price 20 the saving is smaller than the price"
assert all(I["arms"][a][d]["sizes"]["32"]["gain"]["full"][0] - I["arms"][a][d]["sizes"]["32"]["gain"]["ssg0.2"][0] <= 0.01 for a, d in trio)   # "at most one percentage point"
assert all(abs(I["arms"][a][d]["kept"]["ssg0.5"][0] - 0.75) <= 0.04 and abs(I["arms"][a][d]["kept"]["ssg0.2"][0] - 0.96) <= 0.04 for a, d in (("OL", "od"), ("TP", "d1"), ("TP", "d2")))  # "fall on the same curve"
assert all(I["one"][a][f"{d}|ssg0.2|k1"][0] > I["one"][a][f"{d}|none|k1"][0] for a, d in trio)
assert all(S["arms"][a]["standard_reference"][d]["chains"]["16"]["rules"]["ssg0.2"]["minus_standard"][1] > 0 for a, d in trio)      # robust tree at price 5 above the standard chain, interval above 0
assert I["H12"]["alphas"]["0.5"]["mean"] > 0.745 and I["H12"]["alphas"]["0.5"]["mean"] < 0.755                                      # "three quarters"
assert abs(I["H15"]["alphas"]["0.2"]["second_over_first"] - 1) - 0.25 < 0.015                                                        # "fails by one point"
assert all(I["arms"]["ID"]["target"]["kept"][r][2] < 1 - float(r[3:]) ** 2 - 0.1 for r in ("ssg0.5", "ssg0.2"))                     # ideal drafter well below the curve
assert all(e9gain("1.0", d, 32, "full")[0] - e9gain("1.0", d, 32, "ssg0.2")[0] <= 0.01 for d in ("d1", "d2"))                          # "at most one percentage point", first run
inside = [(fam, k) for fam in XR for m, k in (("ssg_0.5", 2), ("ssg_0.2", 5), ("ssg_0.1", 10), ("ssg_0.05", 20)) if XR[fam]["error_ratio_at_max"][m]["ci95"][0] <= k <= XR[fam]["error_ratio_at_max"][m]["ci95"][1]]
assert len(inside) == 7 and ("olmo", 2) not in inside, inside                                                                        # "the price lies inside seven of the eight intervals"; the exception is price 2 on OLMo-2
for a, d in trio:
    c8, c16 = (S["arms"][a]["standard_reference"][d]["chains"][c]["rules"] for c in ("8", "16")); assert c8["ssg0.2"]["minus_standard"][1] > 0 and c16["none"]["minus_standard"][1] > 0   # price 5 above the standard chain at 8 tokens; nothing shared above it at 16
assert [S["arms"][a]["standard_reference"][d]["chains"]["8"]["rules"]["none"]["minus_standard"][0] < 0 for a, d in trio] == [False, True, True]                                             # "below it for two of the three drafters" at 8 tokens
assert [I["one"][a][f"{d}|ssg0.2|k1"][0] > I["one"][a][f"{d}|standard"][0] for a, d in trio] == [True, False, False] and all(abs(I["one"][a][f"{d}|ssg0.2|k1"][0] - I["one"][a][f"{d}|standard"][0]) < 0.015 for a, d in trio)   # one token: above for the 0.5B drafter, about one point below for the two others
assert all(v["tokens_per_s"] < T["autoregressive_tokens_per_s"] for d in ("d1", "d2") for dl in T["drafters"][d]["delays"].values() for v in dl.values() if isinstance(v, dict) and "tokens_per_s" in v)   # "the target alone outruns every drafter-based configuration"
for gg in ([[I["arms"][a][d]["sizes"][N]["gain"]["ssg0.2"][0] for N in ("1", "8", "16", "32", "64")] for a, d in trio] + [[e9gain("1.0", d, N, "ssg0.2")[0] for N in ("1", "8", "16", "32", "64")] for d in ("d1", "d2")]): assert gg == sorted(gg)   # "the gain grows with the tree"
for a, d in trio: assert float(VAL[f"terc.{a}.{d}.low"]) < float(VAL[f"terc.{a}.{d}.mid"]) < float(VAL[f"terc.{a}.{d}.high"])                    # "the gain rises" from the most certain to the least certain third
for a, d in trio: assert all(I["one"][a][k][0] < I["one"][a]["max_p"][0] for k in (f"{d}|standard", f"{d}|none|k1", f"{d}|ssg0.2|k1", f"{d}|full|k1"))   # one token: every drafter stays below the mean ceiling under every protocol of the table
assert all(I["one"]["A07"][f"{d}|ssg0.2|k1"][0] < I["one"]["A07"][f"{d}|standard"][0] for d in ("d1", "d2"))                                  # "at temperature 0.7 it ends ... below"
assert min(dif) > 0                                                                                                                      # "higher in the second run" in the four Qwen conditions
json.dump({"values": VAL, "sources": SRC}, open(f"{out}/values.json", "w"), indent=0, sort_keys=True)
with open(f"{out}/numbers.tex", "w") as f:
    f.write("% generated by analysis/paper_numbers.py -- do not edit\n")
    for k in sorted(VAL): f.write("\\expandafter\\def\\csname v@%s\\endcsname{%s}\n" % (k, VAL[k]))
print(len(VAL), "values written")
