#!/usr/bin/env python3
"""Further quantities of the manuscript (v2.4), recomputed from the archived raw files. NumPy only, no new run.
None of them is a registered criterion.
  extraction   median error against the number of draws with bootstrap bands (Fig. 3c,d); draws saved at three accuracies; the ratio of
               squared errors with all nine archived gaps instead of four; share of the gaps for which the estimator under full sharing still falls back on counts
  budget       Theorem 3 for whole responses: weight of the accepted tokens along the rounds that write a response, over its bound
  prompts      gain at price 5 on prompts whose instruction refers to a passage that is not given, and on the others
  positions    gain at price 5 by block of sixteen starting positions
  precision    absolute mean and largest change of the eight registered gains in 32-bit arithmetic
  exponents    exponents b for which 1 - alpha^b meets the registered tolerance at the four predicted prices
  ideal        share of the trees that the ideal drafter gets accepted in full under full sharing
usage: v24_extra.py <npz dir> <extracted E13 archive (second launch)> <e13_independent.json> <v23_reanalysis.json> <n1_data.json> <out json>"""
import json, math, sys, numpy as np
npz, src, pI, pR, pD, outp = sys.argv[1:7]; R0 = f"{src}/results/e13"; I = json.load(open(pI)); RE = json.load(open(pR)); OUT = {}
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def low_median(x, axis=None):                                               # lower median, as registered
    x = np.sort(x, axis=axis); n = x.shape[axis] if axis is not None else x.size; return np.take(x, (n - 1) // 2, axis=axis if axis is not None else 0)
# ---------------------------------------------------------------- extraction
X = OUT["extraction"] = {}; NAMES = {"private": "private_mle", "ssg_0.5": "ssg_0.5", "ssg_0.2": "ssg_0.2", "ssg_0.1": "ssg_0.1", "ssg_0.05": "ssg_0.05", "gumbel": "gumbel"}
for fam, seed in (("qwen", 2401), ("olmo", 2402)):
    z = np.load(f"{npz}/x12_{fam}.npz"); ck = z["checkpoints"].tolist(); n = z["err_private_mle"].shape[0]; idx = np.random.default_rng(seed).integers(0, n, (2000, n)); F = X[fam] = {"checkpoints": ck, "curves": {}, "nine_gaps": {}}
    E = {k: z["err_" + v].astype(float) for k, v in NAMES.items()}
    flat = lambda e: e[:, :, :4].transpose(1, 0, 2).reshape(e.shape[1], -1)
    for k in ("private", "ssg_0.5", "ssg_0.2", "ssg_0.1", "gumbel"):
        b = np.stack([low_median(flat(E[k][i]), 1) for i in idx]); F["curves"][k] = {"median": low_median(flat(E[k]), 1).tolist(), "lo": np.percentile(b, 2.5, 0).tolist(), "hi": np.percentile(b, 97.5, 0).tolist()}
    p9 = low_median(E["private"][:, -1].ravel())
    for k in NAMES:
        if k != "private": F["nine_gaps"][k] = float((p9 / low_median(E[k][:, -1].ravel())) ** 2)
    def to_eps(med, eps):                                                   # draws needed for a median error eps, as registered (log-log interpolation)
        i = next(i for i in range(len(ck)) if med[i] <= eps)
        if i == 0: return float(ck[0])
        x0, x1, y0, y1 = math.log(ck[i - 1]), math.log(ck[i]), math.log(med[i - 1]), math.log(med[i]); return math.exp(x0 + (math.log(eps) - y0) * (x1 - x0) / (y1 - y0))
    C = {k: np.array(v["median"]) for k, v in F["curves"].items()}; F["saving_by_accuracy"] = {str(e): {k: to_eps(C["private"], e) / to_eps(C[k], e) for k in C if k != "private"} for e in (0.3, 0.2, 0.1)}
    F["private_error_above_1"] = float((E["private"][:, -1, :4] > 1).mean()); F["fallback_full"] = float(z["fb_gumbel"][:, -1, :4].mean())
# ---------------------------------------------------------------- trees
def walk(m, n):                                                             # m[text, start]: accepted tokens; returns the rounds and the list of starts that write a response
    t = 0; st = []
    while t < n: st.append(t); t += min(int(m[t]) + 1, n - t)
    return st
def rounds(M, n): return np.array([len(walk(r, n)) for r in M], float)
D = json.load(open(pD))["splits"]; cat = {int(x["id"]): x["category"] for sp in D for x in D[sp]}; NEED = {"summarization", "information_extraction", "closed_qa"}
PR = OUT["prompts"] = {}; BU = OUT["budget"] = {}; PO = OUT["positions"] = {}
for arm, d in (("A10", "d1"), ("A10", "d2"), ("A07", "d1"), ("A07", "d2"), ("OL", "od"), ("TP", "d1"), ("TP", "d2"), ("ID", "target")):
    z = np.load(f"{npz}/tree_{arm}_{d}.npz"); m = z["m"].astype(int); rules = [str(r) for r in z["rules"]]; sizes = [int(x) for x in z["sizes"]]; ids = [int(i) for i in z["ids"]]; n = int(z["n_new"])
    s32 = sizes.index(32)
    if arm in ("A10", "A07"):
        r0, r5 = (rounds(m[:, rules.index(r), :, s32], n) for r in ("none", "ssg0.2")); need = np.array([cat[i] in NEED for i in ids]); g = lambda s: float(r0[s].sum() / r5[s].sum() - 1)
        PR[f"{arm}|{d}"] = {"n": len(ids), "n_passage": int(need.sum()), "gain_passage": g(need), "gain_other": g(~need)}
    if arm in ("A10", "OL"):
        a, b = (1.0 + m[:, rules.index(r), :, s32] for r in ("ssg0.2", "none")); PO[f"{arm}|{d}"] = [float(a[:, s:s + 16].mean() / b[:, s:s + 16].mean() - 1) for s in range(0, 96, 16)]
    p1 = f"{R0}/E13/{'A10' if arm == 'ID' else arm}/one.jsonl"; one = {r["id"]: r for r in jl(p1)}
    if not all("gini_pos" in one.get(i, {}) for i in ids): print("no Gini index by position for", arm); continue
    G = np.array([one[i]["gini_pos"] for i in ids]); BU[f"{arm}|{d}"] = {}
    for ri, r in enumerate(rules):
        if r == "full": continue
        k = 1.0 if r == "none" else 1 / float(r[3:]); h = -np.log1p(-np.minimum(G / k, 1 - 1e-9))
        for si, N in enumerate(sizes):
            tot = 0.0; R_ = 0
            for i in range(len(ids)):
                st = walk(m[i, ri, :, si], n); R_ += len(st)
                for t in st: tot += h[i, t:min(t + m[i, ri, t, si], n)].sum()
            ER = R_ / len(ids); BU[f"{arm}|{d}"][f"{r}|{N}"] = float(tot / len(ids) / (ER * (2 + math.log(N) + math.log(n / ER))))
    if arm == "ID":
        mf = m[:, rules.index("full"), : n - 33, s32]; OUT["ideal"] = {"whole_tree_accepted_N32": float((mf == 32).mean()), "exact_tokens_per_pass_N32": n / math.ceil(n / 33)}
        OUT["ideal"]["target_token_recovered"] = float(np.mean([r["tf_match"] for r in one.values()]))
# ---------------------------------------------------------------- precision, exponents
c = I["FP"]["cells"]; v = 100 * np.array([c[k]["difference"][0] for k in I["FP"]["registered_cells"]]); OUT["precision"] = {"absolute_mean": float(np.abs(v).mean()), "max": float(np.abs(v).max()), "n": len(v)}
al = {a: I["H12"]["alphas"][a]["mean"] for a in ("0.8", "0.65", "0.35", "0.1")}; ok = [b / 10 for b in range(10, 31) if max(abs(1 - float(a) ** (b / 10) - y) for a, y in al.items()) <= 0.04]; OUT["exponents"] = {"lo": min(ok), "hi": max(ok)}
json.dump(OUT, open(outp, "w"), indent=1)
for fam, F in X.items(): print(fam, "saving at a median error of 0.3, 0.2, 0.1:", {e: {k: round(x, 2) for k, x in v.items()} for e, v in F["saving_by_accuracy"].items()})
for fam, F in X.items(): print(fam, "nine gaps:", {k: round(v, 1) for k, v in F["nine_gaps"].items()}, "| private error above 1 nat: %.3f | fallback under full sharing: %.3f" % (F["private_error_above_1"], F["fallback_full"]))
print("budget of whole responses, largest ratio:", {k: round(max(v.values()), 3) for k, v in BU.items()})
print("prompts:", {k: {a: (round(100 * b, 2) if a.startswith("gain") else b) for a, b in v.items()} for k, v in PR.items()})
print("positions:", {k: [round(100 * x, 1) for x in v] for k, v in PO.items()}); print("precision:", OUT["precision"], "| exponents:", OUT["exponents"], "| ideal:", OUT["ideal"])
