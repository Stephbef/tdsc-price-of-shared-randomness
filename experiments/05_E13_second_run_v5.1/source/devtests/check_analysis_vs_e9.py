"""Developer check: the E13 analysis code, applied to the raw E9 results, must give the E9 numbers (document 44).
Builds an E13-layout copy of the E9 raw files in a scratch folder. usage: check_analysis_vs_e9.py <E9 results/e9 dir> <scratch>"""
import copy, json, os, shutil, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run_e13
from n1 import analysis_e13 as AN

src, scratch = sys.argv[1], sys.argv[2]
cfg = run_e13.load_cfg("e13", False)
for arm, tag in (("A10", "T1000"), ("A07", "T700")):
    d = os.path.join(scratch, "E13", arm)
    os.makedirs(d, exist_ok=True)
    for dr in ("d1", "d2"):
        shutil.copy(os.path.join(src, "E9", f"tree_{dr}_{tag}.pt"), os.path.join(d, f"tree_{dr}.pt"))
    shutil.copy(os.path.join(src, "E9", f"one_{tag}.jsonl"), os.path.join(d, "one.jsonl"))
    shutil.copy(os.path.join(src, "E9", f"calib_{tag}.json"), os.path.join(d, "calib.json"))
    cfg["E13"]["arms"][arm]["alphas"] = [0.5, 0.2]
for a in ("TP", "FP", "OL"):
    cfg["E13"]["arms"].pop(a)
cfg["E13"]["hyp"]["H12"].update(new_alphas=[], old_alphas=[0.5, 0.2])
S = AN.analyze(cfg, scratch, print)
print("errors:", S["errors"])
want = {("A10", "d1", "32"): (3.931, 4.274, 4.361, 4.380), ("A10", "d2", "32"): (4.475, 5.072, 5.242, 5.269),
        ("A10", "d1", "64"): (4.369, 4.793, 4.890, 4.921), ("A10", "d2", "8"): (3.306, 3.629, 3.728, 3.742)}
ok = True
for (a, d, n), w in want.items():
    got = tuple(round(v, 3) for v in S["arms"][a]["trees"][d]["sizes"][n]["tokens_per_round"].values())
    print(a, d, n, got, "expected", w); ok &= got == w
g = S["arms"]["A10"]["trees"]["d2"]["sizes"]["32"]["gain"]["ssg0.2"]; print("gain d2 N=32 price 5:", [round(100 * x, 1) for x in g], "expected 17.1 [16.2; 18.1]")
ok &= round(100 * g[0], 1) == 17.1 and abs(100 * g[1] - 16.2) < 0.15 and abs(100 * g[2] - 18.1) < 0.15
g = S["arms"]["A07"]["trees"]["d1"]["sizes"]["64"]["gain"]; print("T=0.7 d1 N=64:", {r: round(100 * v[0], 1) for r, v in g.items()}, "expected 4.3 / 5.6 / 5.9")
ok &= [round(100 * v[0], 1) for v in g.values()] == [4.3, 5.6, 5.9]
exp = {"0.5": {"A10|d1": 0.771, "A10|d2": 0.751, "A07|d1": 0.744, "A07|d2": 0.756}, "0.2": {"A10|d1": 0.961, "A10|d2": 0.959, "A07|d1": 0.969, "A07|d2": 0.963}}
for al, e in exp.items():
    got = {k: round(v[0], 3) for k, v in S["H12"]["alphas"][al]["per_condition"].items()}
    print("share kept, alpha", al, got, "mean", round(S["H12"]["alphas"][al]["mean"], 3), S["H12"]["alphas"][al]["mean_ci95"]); ok &= got == e
H = S["H11r"]; print("H11 on E9 data:", H["holds"], H["holds_for_every_drafter"], {d: v["holds"] for d, v in H["drafters"].items()}); ok &= H["holds"] is True
c = S["arms"]["A10"]["checks"]; print("first node z:", {k: {r: round(v["z"], 1) for r, v in z.items()} for k, z in c.items() if k.startswith("tree_first")})
print("calls avoided N=32 price 5:", [round(100 * S["arms"]["A10"]["trees"][d]["sizes"]["32"]["target_calls_avoided"]["ssg0.2"], 1) for d in ("d1", "d2")], "expected 9.9, 14.6")
print("one token:", {k: round(S["arms"]["A10"]["one_step"][k][0], 3) for k in ("d1|standard", "d1|none|k1", "d1|ssg0.2|k1", "d2|standard", "d2|full|k1", "max_p", "gini")})
print("ALL EXPECTED VALUES REPRODUCED" if ok else "MISMATCH")
