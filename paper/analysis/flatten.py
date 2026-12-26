#!/usr/bin/env python3
"""Replace every \\V{key} of main_src.tex by its value from values.json and write main.tex (no macro left).
Also writes the list of keys used, with value and source, as traceability.md.
usage: flatten.py <main_src.tex> <values.json> <main.tex> <traceability.md>"""
import json, re, sys
src, vals, dst, trace = sys.argv[1:5]
J = json.load(open(vals)); V, S = J["values"], J["sources"]; t = open(src, encoding="utf-8").read(); used = []
def rep(m):
    k = m.group(1)
    if k not in V: raise SystemExit(f"undefined value: {k}")
    used.append(k); return V[k]
t = re.sub(r"\\V\{([^{}]+)\}", rep, t)
t = t.replace("\\makeatletter\n\\input{numbers}\n\\newcommand{\\V}[1]{\\@ifundefined{v@#1}{\\errmessage{undefined value #1}}{\\@nameuse{v@#1}}}\n\\makeatother\n", "")
t = t.replace("%% Every measured number is a macro defined in numbers.tex, which analysis/paper_numbers.py writes from the raw results.\n", "%% Generated from main_src.tex by analysis/flatten.py: every measured number comes from analysis/out/values.json.\n")
assert "\\V{" not in t and "numbers}" not in t
open(dst, "w", encoding="utf-8").write(t)
NAMES = {"I": "e13_independent.py on the raw E13 files", "S": "frozen E13 analysis (summary_e13.json)", "E9": "e9_independent.py on the raw E9 files", "E1": "check_v2_sharper.py on the confirmatory archive (E1)", "V15": "analysis/recompute.py of the repository (E8, corrected)", "R": "v23_reanalysis.py on the raw E13 files (secondary, not registered)", "F": "price_example.py (numerical example, no model)", "Q": "v24_extra.py on the raw E13 files (secondary, not registered)", "W": "v25_extra.py on the raw tree files of E9 and E13 (secondary, not registered)", "C": "check_statements.py (numerical checks, no model)"}
with open(trace, "w", encoding="utf-8") as f:
    f.write("# Traceability of the numbers of the article\n\nWritten when the article is typeset. One line per measured value printed in the article, in order of first use: its key in `values.json`, the printed value and the script that computes it.\n\n| Key | Printed value | Source |\n|---|---|---|\n")
    seen = set()
    for k in used:
        if k in seen: continue
        seen.add(k); f.write(f"| `{k}` | {V[k].replace('{,}', ',').replace(chr(92)+',', ' ').replace('{>}', '>')} | {NAMES[S[k]]} |\n")
print(len(used), "uses,", len(set(used)), "distinct values")
