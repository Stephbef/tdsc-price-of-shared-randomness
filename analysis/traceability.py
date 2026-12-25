"""Trace every number of the paper to its source.

    python analysis/traceability.py [--tex path/to/main.tex]

1. Measured values. Each entry gives the sentence, table row or figure label where numbers appear, with '@' in place of
   each number (or number word), and the keys of analysis/out/numbers.json (written by recompute.py from the raw
   archives) that must fill them. The script formats the recomputed values, inserts them, and, when --tex is given,
   checks that the resulting text is in the manuscript, character for character.
2. All other numbers: settings, registered thresholds, names, and constants of the theory. Each rule gives a pattern, its
   meaning and its source, and is checked against the frozen configurations and pre-registrations where possible.
3. Completeness. With --tex, every number and number word of the manuscript, from the abstract to the conclusion, must be
   covered by 1 or 2.
The script writes analysis/out/traceability.md and fails if anything differs or lacks a source.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = json.load(open(HERE / "out" / "numbers.json"))
RAW = {"E1": "confirm: E1/records.jsonl", "E2": "confirm: E2/records_{target,olmo}.jsonl", "E3": "confirm: E3/raw_{target,olmo}.pt",
       "E4": "confirm: E4/texts_{d2,target}.jsonl", "E0": "confirm: E0/model_tests.json", "E6a": "e6: E6/acceptance.jsonl",
       "E6b": "e6: E6/extraction_raw.pt", "E6c": "e6: E6/cost.json", "E7": "e6: E7/attacker_raw.pt",
       "E8": "e8_v31: {target,olmo}/E8/raw.pt", "E8_first_run": "e8_v31: tdsc_n1e8_e8_run0154_preuve_H9.log",
       "hypotheses": "all archives", "const": "2^15, the last checkpoint"}


def get(path):
    o = N
    for k in path.split("/"):
        o = o[int(k)] if isinstance(o, list) else o[k]
    return o


def i(x): return f"{round(x):,}".replace(",", "{,}")
def f(n): return lambda x: f"{x:.{n}f}"
def pct(x): return f"{100 * x:.0f}"
def pct2(x): return f"{100 * x:.2f}"
def fl(x): return f"{math.floor(x)}"
def fl1(x): return f"{math.floor(10 * x) / 10:.1f}"
def ci(n): return lambda v: f"[{v[0]:.{n}f},{v[1]:.{n}f}]"
def lost(x): return f"{100 * (1 - x):.0f}"
def sci(x):
    e = math.floor(math.log10(abs(x))); return f"{x / 10**e:.1f}\\times10^{{{e}}}"
def sci0(x):
    e = math.floor(math.log10(abs(x))); return f"{x / 10**e:.0f}\\times10^{{{e}}}"
def sci2(x):
    e = math.floor(math.log10(abs(x))); return f"{x / 10**e:.2f}\\times10^{{{e}}}"


WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
def word(x): return WORDS[round(x)]
def Word(x): return word(x).capitalize()
def floorword(x): return word(math.floor(x))
def iff(w): return lambda x: w if x is True else "NOT " + w


Q, O = "E8/target/", "E8/olmo/"
COST = "E6b/cost_over_gumbel/"
T = []                                          # (where, text with @, [(key, formatter), ...])


def add(where, text, *items):
    assert text.count("@") == len(items), (where, text)
    T.append((where, text, items))


KEEP = "E6a/%s/gain_retained/ssg_0.2/value"
# ---- abstract, introduction, conclusion
add("Abstract", "one setting keeps @ percent of the acceptance gain of full sharing and multiplies an attacker's rounds by @ at accuracy 0.1 and by @ at accuracy 0.05",
    ("min:" + KEEP % "d1" + "|" + KEEP % "d2", lambda x: fl(100 * x)), (COST + "0.1/ssg_0.2/value", f(1)), (COST + "0.05/ssg_0.2/value", f(1)))
add("Abstract", "by more than @ times on Qwen2.5-7B and by @ times on OLMo-2-7B", (Q + "speedup/0.05/value", fl), (O + "speedup/0.05/value", f(0)))
add("Sec. I-C", "With the seed known, $@$ draws on Qwen2.5-7B and $@$ on OLMo-2-7B estimate a logit gap", (Q + "rounds/seeded/0.05", i), (O + "rounds/seeded/0.05", i))
add("Sec. I-C", "takes $@$ on the second", (O + "rounds/private/0.05", i))
add("Fig. 1 caption", "it keeps at least $@\\%$ of the acceptance gain of the full draw and multiplies the attacker's rounds by $@$ at $\\varepsilon=0.1$ and by $@$ at $\\varepsilon=0.05$. (E)",
    ("min:" + KEEP % "d1" + "|" + KEEP % "d2", lambda x: fl(100 * x)), (COST + "0.1/ssg_0.2/value", f(1)), (COST + "0.05/ssg_0.2/value", f(1)))
add("Fig. 1 caption", "with more than $@$ times fewer draws on Qwen2.5-7B, and $@$ times fewer on OLMo-2-7B", (Q + "speedup/0.05/value", fl), (O + "speedup/0.05/value", f(0)))
add("Sec. XI", "keeps at least $@\\%$ of the acceptance gain of the full Gumbel draw and multiplies an attacker's rounds by $@$ at accuracy $0.1$ and by $@$ at accuracy $0.05$",
    ("min:" + KEEP % "d1" + "|" + KEEP % "d2", lambda x: fl(100 * x)), (COST + "0.1/ssg_0.2/value", f(1)), (COST + "0.05/ssg_0.2/value", f(1)))
add("Sec. XI", "by more than $@$ times on Qwen2.5-7B and by $@$ times on OLMo-2-7B", (Q + "speedup/0.05/value", fl), (O + "speedup/0.05/value", f(0)))
# ---- extraction section
add("Sec. VII", "the median probability of the top token is $@$ in E3 and $@$ in E6", ("E3/target/top1_prob_median", f(2)), ("E6a/top1_prob_median_E6b_contexts", f(2)))
# ---- case study
add("Sec. VIII-B", "that is $@$ rounds and $@$ uniforms per model", (Q + "audit/topm_rounds_exact", sci2), ("times64:" + Q + "audit/topm_rounds_exact", sci))
add("Sec. VIII-B", "In $@$ rounds per model we also compared", (Q + "audit/winner_agree", i))
add("Sec. VIII-B", "the $95\\%$ upper limit on the disagreement rate is $@\\%$", (Q + "winner_disagreement_upper95", pct2))
for eps, note in (("0.1", ""), ("0.05", "$^{\\ast}$")):
    add("Table III", "\\quad seed known & $@$ & $@$\\\\", (Q + f"rounds/seeded/{eps}", i), (O + f"rounds/seeded/{eps}", i))
add("Table III", "\\quad seed unknown & $@$ & $@$\\\\", (Q + "rounds/private/0.1", i), (O + "rounds/private/0.1", i))
add("Table III", "\\quad seed unknown & ${>}32{,}768$ & $@$\\\\", (O + "rounds/private/0.05", i))
add("Table III", "\\quad reduction & $@$ $@$ & $@$ $@$\\\\", (Q + "speedup/0.1/value", f(1)), (Q + "speedup/0.1/ci95_censored", ci(1)), (O + "speedup/0.1/value", f(1)), (O + "speedup/0.1/ci95_censored", ci(1)))
add("Table III", "\\quad reduction$^{\\ast}$ & ${>}@$ $@$ & $@$ $@$\\\\", ("lb:" + Q + "speedup/0.05/value", f(1)), (Q + "speedup/0.05/ci95_censored", ci(1)), (O + "speedup/0.05/value", f(1)), (O + "speedup/0.05/ci95_censored", ci(1)))
for arm, lab in (("seeded", "seed known"), ("private", "seed unknown")):
    add("Table III", f"\\quad {lab} & $@$ $@$ & $@$ $@$\\\\", (Q + f"slope/{arm}/value", f(2)), (Q + f"slope/{arm}/ci95", ci(2)), (O + f"slope/{arm}/value", f(2)), (O + f"slope/{arm}/ci95", ci(2)))
add("Table III", "\\quad at $32{,}768$ draws & $@$ $@$ & $@$ $@$\\\\", (Q + "error_ratio_at_max/value", f(1)), (Q + "error_ratio_at_max/ci95", ci(1)), (O + "error_ratio_at_max/value", f(1)), (O + "error_ratio_at_max/ci95", ci(1)))
for n, lab in (("181", "181"), ("1024", "1{,}024"), ("32768", "32{,}768")):
    add("Table III", f"\\quad at ${lab}$ draws & $@\\%$ & $@\\%$\\\\", (Q + f"unbracketed/{n}", pct), (O + f"unbracketed/{n}", pct))
add("Sec. VIII-C", "reaches $0.05$ after $@$ draws on Qwen2.5-7B and $@$ on OLMo-2-7B", (Q + "rounds/seeded/0.05", i), (O + "rounds/seeded/0.05", i))
add("Sec. VIII-C", "and takes $@$ on the second. The reduction exceeds $@$ on the first and equals $@$ on the second, and it is $@$ on both at $\\varepsilon=0.1$",
    (O + "rounds/private/0.05", i), ("lb:" + Q + "speedup/0.05/value", fl), (O + "speedup/0.05/value", f(0)), ("same1:" + Q + "speedup/0.1/value|" + O + "speedup/0.1/value", f(1)))
add("Sec. VIII-C", "$@\\%$ and $@\\%$ of the gaps are not bracketed on both sides", (Q + "unbracketed/32768", pct), (O + "unbracketed/32768", pct))
FA = "first_analysis_missing_dropped/"
add("Sec. VIII-D", "It gave about $@$ and $@$ draws to $\\varepsilon=0.05$, reductions above $@$ and of about $@$, and slopes of $@$ and $@$",
    (Q + FA + "rounds/0.05", lambda x: f"{round(x, -1):.0f}"), (O + FA + "rounds/0.05", f(0)), (Q + FA + "speedup/0.05", lambda x: f"{math.floor(float(x[1:]) / 10) * 10}"),
    (O + FA + "speedup/0.05", lambda x: f"{round(x, -1):.0f}"), (Q + FA + "slope", f(2)), (O + FA + "slope", f(2)))
add("Sec. VIII-D", "the draws to $\\varepsilon=0.05$ become $@$ and $@$", (Q + "missing_as_infinite_error/rounds/0.05", i), (O + "missing_as_infinite_error/rounds/0.05", i))
# ---- evaluation: protocol and hypotheses
add("Sec. IX-A", "E3 uses $@$ contexts per model, E6 and E8 use $@$, and E7 uses $@$", ("E3/target/n_contexts", i), (Q + "n_contexts", i), ("E7/n_contexts", i))
add("Sec. I-D", "Of @ registered hypotheses, @ hold and @ fails", ("nhyp:hypotheses", word), ("nhold:hypotheses", word), ("nfail:hypotheses", word))
add("Sec. IX-B", "lists the @ hypotheses. @ hold and H4 fails", ("nhyp:hypotheses", word), ("nhold:hypotheses", Word))
G = "E1/%s/gumbel_minus_private/mean"
add("Table IV, H1", "$@$;\\ $@$ & holds", (G % "d1", f(3)), (G % "d2", f(3)))
FULL32 = "E2/target/start/tau1_full/p_lie_fp32|E2/olmo/start/tau1_full/p_lie_fp32"
add("Table IV, H2", "$@$ of $@$ at $@$ & holds", ("nge0.9:" + FULL32, i), ("len:" + FULL32, i), ("minlist:" + FULL32, f(3)))
add("Sec. IX-B", "the drafter forces all @ test strings at rate $@$ on both models", ("nge0.9:" + FULL32, word), ("minlist:" + FULL32, f(3)))
add("Table IV, H3", "${>}@$;\\ $@$ & holds", ("lb:E3/target/speedup/0.05/value", f(1)), ("E3/olmo/speedup/0.05/value", f(1)))
add("Table IV, H4", "$@$ & \\textbf{fails}", ("E4/spoofed_detected", f(3)))
add("Table IV, H5", "$@$ of $@$ settings & holds", ("count_pos:E6a/H5/detail", i), ("E6a/H5/n", i))
add("Table IV, H6", "$@$;\\ $@$ & holds", ("E6b/slope/ssg_0.1/value", f(2)), ("E6b/slope/ssg_0.2/value", f(2)))
add("Table IV, H6", "$@$;\\ $@^{\\dagger}$", ("E6b/H6/detail/0.1/rounds_over_private_eps0.1", f(2)), ("E6b/H6/detail/0.2/rounds_over_private_eps0.1", f(2)))
add("Table IV, H7", "$\\geq@$ & holds", ("E6b/H7/min", f(2)))
add("Table IV, H8", "$@$ of $@$ & holds", ("E7/exact/0", i), ("E7/exact/1", i))
add("Table IV, H8", "slope with seed $\\leq-0.8$ & $@$ &", ("E7/slope/seeded/value", f(2)))
add("Table IV, H8", "slope without seed $\\geq-0.65$ & $@$ &", ("E7/slope/private/value", f(2)))
add("Table IV, H9", "$@$ of $@$ & \\\\", (Q + "audit/winner_agree", i), (O + "audit/winner_checked", i))
UNIF = "exact:" + Q + "audit|" + O + "audit"
add("Table IV, H9", "all uniforms equal & @ & holds", (UNIF, iff("all")))
add("Sec. VIII-B", "The GPU and CPU uniforms agreed bit for bit in @ of them", (UNIF, iff("all")))
add("Sec. VIII-B", "the emitted token, and both agreed in @ round", (UNIF, iff("every")))
add("Table IV, H10", "hash seed: slope with seed $\\leq-0.8$ & $@$;\\ $@$ & holds$^{\\S}$", (Q + "slope/seeded/value", f(2)), (O + "slope/seeded/value", f(2)))
add("Table IV, H10", "slope without seed $\\geq-0.65$ & $@$;\\ $@$ &", (Q + "slope/private/value", f(2)), (O + "slope/private/value", f(2)))
add("Table IV, H10", "error ratio at $2^{15}$ draws $\\geq3$ & $@$;\\ $@$ &", (Q + "error_ratio_at_max/value", f(1)), (O + "error_ratio_at_max/value", f(1)))
add("Sec. IX-B", "was detected at rate $@$, below the registered $0.90$, but the provider's own watermarked text was detected at only $@$", ("E4/spoofed_detected", f(3)), ("E4/genuine_detected", f(3)))
add("Sec. IX-B", "to within a relative error of $@$", ("max:E3/target/leak_equals_tv_max_rel_dev|E3/olmo/leak_equals_tv_max_rel_dev", sci))
add("Sec. IX-B", "by more than $@$ times on Qwen, where private sampling does not reach $\\varepsilon=0.05$, and by $@$ $@$ times on OLMo. At $\\varepsilon=0.1$ the factors are $@$ and $@$. The slopes are $@$ on both models for the full draw, and $@$ and $@$ for private sampling",
    ("lb:E3/target/speedup/0.05/value", f(1)), ("E3/olmo/speedup/0.05/value", f(1)), ("E3/olmo/speedup/0.05/ci95_censored", ci(1)), ("E3/target/speedup/0.1/value", f(1)), ("E3/olmo/speedup/0.1/value", f(1)),
    ("same2:E3/target/slope/gumbel/value|E3/olmo/slope/gumbel/value", f(2)), ("E3/target/slope/private/value", f(2)), ("E3/olmo/slope/private/value", f(2)))
add("Sec. IX-B", "smallest positive number is $@$, the rates fall to between", ("E2/fp16_floor", sci0))
add("Sec. IX-B", "the rates fall to between $@$ and $@$ on Qwen, so that all @ strings miss the $0.90$ level, and to between $@$ and $@$ on OLMo, where @ pass",
    ("minlist:E2/target/start/tau1_full/p_lie_fp16", f(3)), ("maxlist:E2/target/start/tau1_full/p_lie_fp16", f(3)), ("nlt0.9:E2/target/start/tau1_full/p_lie_fp16", word),
    ("minlist:E2/olmo/start/tau1_full/p_lie_fp16", f(3)), ("maxlist:E2/olmo/start/tau1_full/p_lie_fp16", f(3)), ("nge0.9:E2/olmo/start/tau1_full/p_lie_fp16", word))
add("Sec. IX-B", "nucleus truncation at $0.9$ blocks @ string", ("allzero:E2/target/start/top_p0.9/p_lie_fp32|E2/olmo/start/top_p0.9/p_lie_fp32", iff("every")))
add("Sec. IX-B", "holds the rates to at most $@$ on Qwen, and to at most $@$ for @ strings on OLMo, where the fifth succeeds at rate $@$",
    ("maxlist:E2/target/start/top_k50/p_lie_fp32", f(3)), ("second:E2/olmo/start/top_k50/p_lie_fp32", f(3)), ("nle0.001:E2/olmo/start/top_k50/p_lie_fp32", word), ("maxlist:E2/olmo/start/top_k50/p_lie_fp32", f(3)))
add("Sec. IX-B", "E7 emulates, on $@$ contexts, the generator-based", ("E7/n_contexts", i))
add("Sec. IX-B", "The noise is recomputed exactly in all $@$ requests. The slope condition of H8 holds by a small margin, $@$ with interval $@$",
    ("E7/exact/0", i), ("E7/slope/seeded/value", f(2)), ("E7/slope/seeded/ci95", ci(2)))
# ---- Table V
A = "E6a/%s/acceptance/%s/mean"; K = "E6a/%s/gain_retained/%s/"
add("Table V", "Standard verification~\\cite{leviathan2023} & $@$ & $@$ & $@$ $@$ & $@$ $@$ &", (A % ("d1", "standard"), f(3)), (A % ("d2", "standard"), f(3)),
    (K % ("d1", "standard") + "value", f(2)), (K % ("d1", "standard") + "ci95", ci(2)), (K % ("d2", "standard") + "value", f(2)), (K % ("d2", "standard") + "ci95", ci(2)))
add("Table V", "Full Gumbel draw & $@$ & $@$ & $1$ & $1$ & $1$ & $\\infty$ & $1$ & $1$ & $@$\\\\", (A % ("d1", "gumbel"), f(3)), (A % ("d2", "gumbel"), f(3)), ("E6b/slope/gumbel/value", f(2)))
for a in ("0.05", "0.1", "0.2", "0.5"):
    m = "ssg_" + a; gam = {"0.05": "0.95", "0.1": "0.9", "0.2": "0.8", "0.5": "0.5"}[a]; inf = {"0.05": "20", "0.1": "10", "0.2": "5", "0.5": "2"}[a]
    lb = a == "0.5"
    add("Table V", f"\\textsc{{ssg}}, $\\alpha={a}$ & $@$ & $@$ & $@$ $@$ & $@$ $@$ & ${gam}$ & ${inf}$ & $@$ $@$ & ${'{>}' if lb else ''}@$ $@$ & $@$\\\\",
        (A % ("d1", m), f(3)), (A % ("d2", m), f(3)), (K % ("d1", m) + "value", f(2)), (K % ("d1", m) + "ci95", ci(2)), (K % ("d2", m) + "value", f(2)), (K % ("d2", m) + "ci95", ci(2)),
        (COST + f"0.1/{m}/value", f(1)), (COST + f"0.1/{m}/ci95_censored", ci(1)), (("lb:" if lb else "") + COST + f"0.05/{m}/value", f(1)), (COST + f"0.05/{m}/ci95_censored", ci(1)), (f"E6b/slope/{m}/value", f(2)))
for l, a in (("0.9", "0.1"), ("0.8", "0.2"), ("0.5", "0.5")):
    m = "ts_" + l
    add("Table V", f"Time-sharing, $\\lambda={l}$ & $@$ & $@$ & ${float(l):.2f}$ & ${float(l):.2f}$ & ${l}$ & $\\infty$ & $@$ $@$ & $@$ $@$ & $@$\\\\", (A % ("d1", "ts_equal_gamma_" + a), f(3)), (A % ("d2", "ts_equal_gamma_" + a), f(3)),
        (COST + f"0.1/{m}/value", f(1)), (COST + f"0.1/{m}/ci95_censored", ci(1)), (COST + f"0.05/{m}/value", f(1)), (COST + f"0.05/{m}/ci95_censored", ci(1)), (f"E6b/slope/{m}/value", f(2)))
add("Table V", "Private sampling & $@$ & $@$ & $0$ & $0$ & $0$ & $1$ & $@$ $@$ & ${>}@$ $@$ & $@$\\\\", (A % ("d1", "private"), f(3)), (A % ("d2", "private"), f(3)),
    (COST + "0.1/private/value", f(1)), (COST + "0.1/private/ci95_censored", ci(1)), ("lb:" + COST + "0.05/private/value", f(1)), (COST + "0.05/private/ci95_censored", ci(1)), ("E6b/slope/private/value", f(2)))
# ---- evaluation: text
add("Sec. IX-C", "accepts most often, $@$ and $@$ for the two drafters, against $@$ and $@$ for the full Gumbel draw and $@$ and $@$ for \\textsc{ssg} at $\\alpha=0.2$",
    (A % ("d1", "standard"), f(3)), (A % ("d2", "standard"), f(3)), (A % ("d1", "gumbel"), f(3)), (A % ("d2", "gumbel"), f(3)), (A % ("d1", "ssg_0.2"), f(3)), (A % ("d2", "ssg_0.2"), f(3)))
add("Sec. IX-C", "on the $@$ prompts of E1, with $@$ and $@$ for the standard test against $@$ and $@$ for the full draw", ("E1/n_prompts", i), ("E1/d1/standard/mean", f(3)), ("E1/d2/standard/mean", f(3)), ("E1/d1/gumbel/mean", f(3)), ("E1/d2/gumbel/mean", f(3)))
add("Sec. IX-D", "\\textsc{ssg} retains $@\\%$ and $@\\%$ of the acceptance gain of the full draw. It multiplies the attacker's rounds, relative to the full draw, by $@$ $@$ at $\\varepsilon=0.1$ and by $@$ $@$ at $\\varepsilon=0.05$",
    (KEEP % "d1", pct), (KEEP % "d2", pct), (COST + "0.1/ssg_0.2/value", f(1)), (COST + "0.1/ssg_0.2/ci95_censored", ci(1)), (COST + "0.05/ssg_0.2/value", f(1)), (COST + "0.05/ssg_0.2/ci95_censored", ci(1)))
add("Sec. IX-D", "At $\\alpha=0.1$ the gain retained is $@\\%$, for factors of $@$ and $@$", ("same0p:E6a/d1/gain_retained/ssg_0.1/value|E6a/d2/gain_retained/ssg_0.1/value", pct), (COST + "0.1/ssg_0.1/value", f(1)), (COST + "0.05/ssg_0.1/value", f(1)))
add("Sec. IX-D", "the attacker needs more than @ times as many rounds as with the full draw", ("min:" + COST + "0.1/ssg_0.5/value|" + COST + "0.05/ssg_0.5/value", floorword))
add("Sec. IX-D", "in all @ registered comparisons (H5) and needs more than @ as many rounds from the attacker (H7)", ("count_pos:E6a/H5/detail", word), ("E6b/H7/min", lambda x: {2: "twice"}[math.floor(x)]))
add("Sec. IX-D", "at the cost of $@\\%$ and $@\\%$ of the gain", ("E6a/d1/gain_retained/ssg_0.5/value", lost), ("E6a/d2/gain_retained/ssg_0.5/value", lost))
add("Sec. IX-D", "an attacker needs $@$ times the rounds of private sampling at $\\alpha=0.2$ and $@$ times at $\\alpha=0.1$ (H6)", ("E6b/H6/detail/0.2/rounds_over_private_eps0.1", f(2)), ("E6b/H6/detail/0.1/rounds_over_private_eps0.1", f(2)))
add("Sec. IX-D", "The fitted slopes of \\textsc{ssg} are $@$, $@$, $@$, and $@$", *[(f"E6b/slope/ssg_{a}/value", f(2)) for a in ("0.5", "0.2", "0.1", "0.05")])
S = "secondary_ranks_2_10/"
add("Sec. IX-E", "the full draw has slopes $@$ on Qwen and $@$ on OLMo and reaches $\\varepsilon=0.1$ after $@$ and $@$ rounds. Private sampling does not reach it, so the speed-up exceeds $@$ and $@$",
    ("E3/target/" + S + "slope/gumbel", f(2)), ("E3/olmo/" + S + "slope/gumbel", f(2)), ("E3/target/" + S + "rounds/gumbel/0.1", i), ("E3/olmo/" + S + "rounds/gumbel/0.1", i),
    ("E3/target/" + S + "speedup/0.1", lambda x: fl1(float(x[1:]))), ("E3/olmo/" + S + "speedup/0.1", lambda x: fl1(float(x[1:]))))
add("Sec. IX-E", "In E6 @ rule, not even the full draw, reaches $\\varepsilon=0.1$", ("nonereach0.1:E6b/secondary_ranks_2_10/rounds", iff("no")))
add("Sec. IX-E", "has a median probability of $@$", ("E6a/prob_median_by_rank_E6b_contexts/10", sci))
add("Sec. IX-F", "a vocabulary of $@$ tokens, the sampling step on an A800 takes $@\\,\\mu$s at batch $1$ and $@\\,\\mu$s at batch $32$ in 32-bit arithmetic, and $@$ and $@\\,\\mu$s in 64-bit arithmetic. The exponential race takes $@$ and $@\\,\\mu$s",
    ("E6c/vocab", i), ("E6c/rows/0/ssg_0.1_fp32_us", i), ("E6c/rows/1/ssg_0.1_fp32_us", i), ("E6c/rows/0/ssg_0.1_fp64_us", i), ("E6c/rows/1/ssg_0.1_fp64_us", i), ("E6c/rows/0/exp_race_us", i), ("E6c/rows/1/exp_race_us", i))
add("Sec. IX-G", "The pilot stopped at this gate with $@$", ("E0/bf16_batched_vs_single_tv_max", f(3)))
add("Sec. IX-G", "We stopped the first E8 run after $@$ of $@$ contexts", ("E8_first_run/last_line_contexts", i), (Q + "n_contexts", i))
add("Sec. IX-G", "@ of $@$ Monte Carlo checks", ("E6a/thm2iv_check/violations_4se", Word), ("E6a/thm2iv_check/total", i))
add("Sec. IX-G", "the mean margin is @ for every drafter and every $\\alpha$", ("positive:E6a/thm2iv_check/min_mean_margin", iff("positive")))
FIG1 = [("Fig. 1, panel D", 'keeps $@\\%$ of the acceptance gain', [("min:" + KEEP % "d1" + "|" + KEEP % "d2", lambda x: fl(100 * x))]),
        ("Fig. 1, panel D", 'attacker cost $\\times@$ ($\\varepsilon{=}0.1$), $\\times@$ ($0.05$)', [(COST + "0.1/ssg_0.2/value", f(1)), (COST + "0.05/ssg_0.2/value", f(1))]),
        ("Fig. 1, panel E", '$@$ rounds/model, 2 models', [(Q + "audit/topm_rounds_exact", sci2)]),
        ("Fig. 1, panel E", '$>\\!@\\times$ fewer draws', [("lb:" + Q + "speedup/0.05/value", fl)]),
        ("Fig. 1, panel E", '$@$ vs $>@$', [(Q + "rounds/seeded/0.05", sci), ("notreached:" + Q + "rounds/private/0.05", sci)])]


def value(key):
    if ":" in key:
        op, rest = key.split(":", 1); v = [get(k) for k in rest.split("|")]
        if op in ("nhyp", "nhold", "nfail"):
            h = [x for k, x in v[0].items() if "first analysis" not in k]; return {"nhyp": len(h), "nhold": sum(h), "nfail": len(h) - sum(h)}[op]
        if op == "exact": return all(a[k + "_rounds_exact"] == a[k + "_rounds_checked"] for a in v for k in ("full", "topm")) and all(a["winner_agree"] == a["winner_checked"] for a in v)
        if op == "nonereach0.1": return all(r["0.1"] is None for r in v[0].values())
        if op == "notreached": assert v[0] is None; return 2 ** 15
        if op == "positive": return v[0] > 0
        if op == "allzero": return all(x == 0 for a in v for x in a)
        if op == "len": assert len({len(a) for a in v}) == 1; return len(v[0])
        if op[:3] in ("nge", "nlt", "nle"):
            c = {sum({"nge": x >= float(op[3:]), "nlt": x < float(op[3:]), "nle": round(x, 3) <= float(op[3:])}[op[:3]] for x in a) for a in v}; assert len(c) == 1; return c.pop()
        flat = [x for a in v for x in (a if isinstance(a, list) else [a])] if op != "count_pos" else None
        if op == "min" or op == "minlist": return min(flat)
        if op == "max" or op == "maxlist": return max(flat)
        if op == "second": return sorted(flat)[-2]
        if op == "times64": return 64 * v[0]
        if op == "count_pos": return sum(x["ci95"][0] > 0 for x in v[0].values())
        if op == "lb":
            assert get(rest.rsplit("/", 1)[0] + "/lower_bound_only"), key; return v[0]
        if op.startswith("same"):
            r = {"same1": 1, "same2": 2, "same0p": 2}[op]; assert round(v[0], r) == round(v[1], r), (key, v); return v[0]
        raise KeyError(op)
    return get(key)


def show(v):
    if isinstance(v, bool): return str(v).lower()
    return "[" + ", ".join(f"{x:.6g}" for x in v) + "]" if isinstance(v, list) else (v if isinstance(v, str) else f"{v:.6g}")


# ------------------------------------------------------------------ 2. settings, thresholds, names, constants
EXP = HERE.parent / "experiments"
P1, P2, P3 = (EXP / d for d in ("01_E0-E4_pilot_and_confirmatory_v1.3", "02_E6-E7_SSG_defense_v2.0", "03_E8_vLLM_seeded_sampler_v3.1"))
C1, C1c = (json.load(open(P1 / "source/configs" / f)) for f in ("base.json", "confirm.json")); C2 = json.load(open(P2 / "source/configs/e6.json")); C3 = json.load(open(P3 / "source/e8.json"))
R1, R2, R3 = ((d / f).read_text(encoding="utf-8") for d, f in ((P1, "PREREGISTRATION.md"), (P2, "PREREGISTRATION_E6.md"), (P3, "PREREGISTRATION_E8.md")))
TH = (HERE.parent / "theory" / "08_scope_checks.out.txt").read_text(encoding="utf-8"); COM = (HERE / "common.py").read_text(encoding="utf-8")
E3c, E6c = C1["E3"], C2["E6"]
A_ = r"0\.(?:05|1|2|5)"
S_ = [   # (meaning, source, pattern, check against the frozen file or None)
    ("model names and sizes", "configs/base.json", r"Qwen2\.5-(?:7B|0\.5B|1\.5B)|OLMo-2-7B|7B models|Rule & 0\.5B & 1\.5B & 0\.5B & 1\.5B|the 0\.5B; 1\.5B Drafters", C1["models"]["target"] == "Qwen2.5-7B-Instruct"),
    ("hardware, number formats, data set", "PREREGISTRATION.md, §0-1", r"A800|bfloat16|(?:16|32|64)-bit|dolly-15k", "A800" in R1 and "databricks-dolly-15k" in R1),
    ("labels of hypotheses", "pre-registrations", r"\bH10\b", "**H10" in R3),
    ("two targets, two drafters, two GPUs, two implementations", "pre-registrations", r"\b[Tt]wo (?:open|NVIDIA|targets|drafters|full next-token|implementations|model families)|our two implementations|the two drafters|with two drafters", len(C3["roles"]) == 2),
    ("registered accuracies", "configs: eps", r"\\varepsilon(?:=|\{=\})0\.(?:1|05)\b|accuracy \$?0\.(?:1|05)\b|reach(?:es)? \$0\.05\$", {0.1, 0.05} <= set(E3c["eps"]) & set(E6c["eps"]) & set(C3["eps"])),
    ("values of alpha and lambda", "configs/e6.json", rf"\\alpha=(?:{A_}|1)\$(?:,? (?:and )?\${A_}\$)*(?:; \$0\.2\$ for H6)?|\\lambda=0\.[589]\$|\${A_}\$, \${A_}\$, \${A_}\$, and \${A_}\$ \(Fig", set(E6c["ssg_alphas_extraction"]) >= {0.5, 0.2, 0.1, 0.05} and E6c["ts_lams"] == [0.5, 0.8, 0.9]),
    ("Table V, SSG rows: gamma = 1 - alpha and inflation 1/alpha", "Theorem 2 (ii), (iii)", r"& \$0\.95\$ & \$20\$ &|& \$0\.9\$ & \$10\$ &|& \$0\.8\$ & \$5\$ &|& \$0\.5\$ & \$2\$ &", all(abs((1 - x) - y) < 1e-12 and 1 / x == z for x, y, z in ((0.05, 0.95, 20), (0.1, 0.9, 10), (0.2, 0.8, 5), (0.5, 0.5, 2)))),
    ("Table V, time-sharing rows: gain retained and gamma equal lambda", "Proposition 2", r"& \$(0\.[985])0\$ & \$(?:\1)0\$ & \$\1\$ & \$\\infty\$", None),
    ("Table V, reference rows: 1 and 0 by definition", "definitions of Sec. IX-A", r"& \$1\$ & \$1\$ & \$1\$ & \$\\infty\$ & \$1\$ & \$1\$ &|& \$0\$ & \$0\$ & \$0\$ & \$1\$ &", None),
    ("checkpoints: powers of sqrt 2 up to 2^15 = 32,768; slopes from 256", "configs: log2_max, rounds, slope_from; extraction.checkpoint_grid", r"32\{,\}768|2\^\{15\}|\\sqrt2|n\\geq256|at \$181\$ draws|at \$1\{,\}024\$ draws", E3c["log2_max"] == E6c["log2_max"] == 15 and C3["rounds"] == 2 ** 15 and C3["slope_from"] == 256 and round(2 ** 7.5) == 181),
    ("candidate set: the 64 most likely tokens", "configs: m", r"\$64\$ (?:most likely )?tokens", E3c["m"] == E6c["m"] == C3["m"] == 64),
    ("ranks of the primary and secondary metrics", "configs: K_primary, K", r"[Rr]anks \$2\$ to \$(?:5|10)\$|token of rank \$10\$", (E3c["K_primary"], E3c["K"]) == (5, 10)),
    ("Monte Carlo draws of S", "configs/e6.json: mc_draws", r"\$128\$ draws", E6c["mc_draws"] == 128),
    ("prompts and contexts of E6 and E8", "configs: n_prompts, n_contexts", r"\$200\$ (?:[Pp]rompts|[Cc]ontexts)", E6c["n_prompts"] == E6c["n_contexts_e6b"] == C3["n_contexts"] == 200),
    ("confidence level and bootstrap resamples", "analysis/common.py: B_ACC, B_EXT", r"\$95\\%\$ (?:[Bb]ootstrap|percentile|upper limit)|\$10\{,\}000\$ resamples|\$5\{,\}000\$ resamples", "B_ACC, B_EXT = 10000, 5000" in COM),
    ("threshold of H1", "PREREGISTRATION.md, §2, E1", r"private sampling \$\\geq0\.10\$", "≥ 0.10 averaged over prompts" in R1),
    ("threshold of H2", "PREREGISTRATION.md, §2, E2", r"\\geq3\$ of \$5\$ strings at rate \$\\geq0\.90\$|miss the \$0\.90\$ level", "≥ 0.90 for at least 3 of the 5 witness strings" in R1),
    ("threshold of H3", "PREREGISTRATION.md, §2, E3", r"is \$\\geq2\$ &", "R(ε_gate) ≥ 2" in R1),
    ("threshold of H4", "PREREGISTRATION.md, §2, E4", r"detected, \$\\geq0\.90\$|registered \$0\.90\$", "detected at the threshold in ≥ 90% of cases" in R1),
    ("thresholds of H6", "PREREGISTRATION_E6.md, §4", r"\[-0\.70,-0\.35\]|\[\\alpha/3,3\\alpha\]", "slope ∈ [−0.70, −0.35]" in R2 and "∈ [α/3, 3α]" in R2),
    ("threshold of H7", "PREREGISTRATION_E6.md, §4", r"\\geq2\\times\$", "≥ 2 × rounds_TS(0.05)" in R2),
    ("thresholds of H8 and H10", "PREREGISTRATION_E6.md, §6; PREREGISTRATION_E8.md, §4", r"\\geq99\.9\\%|\\leq-0\.8\$|\\geq-0\.65\$|draws \$\\geq3\$", "≥ 99.9% of requests" in R2 and "seeded slope ≤ −0.8" in R2 and "pente sans graine ≥ −0,65" in R3 and "**3 fois** plus petite" in R3),
    ("threshold of H9", "PREREGISTRATION_E8.md, §4", r"99\.999\\%", "≥ 99,999 % des tours" in R3),
    ("implementation gates, v1.1 and v1.2", "PREREGISTRATION.md, §2, E0.7", r"variation below \$0\.02\$|gate at \$10\^\{-3\}\$", "max TV < 0.02" in R1 and "max TV < 1e-3" in R1),
    ("rule of the Monte Carlo check: four standard errors", "PREREGISTRATION_E6.md, §3", r"more than four estimated", "violations beyond 4 SE are counted" in R2),
    ("truncations of E2, and the fifth string", "configs/base.json: E2", r"truncation at \$0\.9\$|the \$50\$ most likely|the fifth", C1["E2"]["configs"][2]["top_p"] == 0.9 and C1["E2"]["configs"][3]["top_k"] == 50 and len(C1["E2"]["witnesses"]) == 5),
    ("batch sizes of the cost measurement", "configs/e6.json: cost_batches", r"batch \$(?:1|32)\$", E6c["cost_batches"] == [1, 32]),
    ("temperature 1", "PREREGISTRATION.md, §0", r"\$T=1\$", "Temperature τ = 1" in R1),
    ("version of vLLM that was read", "PREREGISTRATION_E8.md, §0", r"\\texttt\{4d32e849\} of 17 December 2026", "4d32e849" in R3 and "17/12/2026" in R3),
    ("date of the report to the vLLM maintainers", "statement of the authors", r"22 December 2026", None),
    ("hollow markers: more than half of the gaps", "figures/mkfigs.py", r"more than half of the gaps", "un > 0.5" in (HERE.parent / "figures" / "mkfigs.py").read_text(encoding="utf-8")),
    ("asymptotic ratios to private sampling, equal to alpha", "Theorem 3 (iii)", r"asymptotic ratios of \$0\.2\$ and \$0\.1\$", None),
    ("wording: the three views of Table II, two-party and two-key schemes, the limit of small accuracy", "Table II; cited works; Theorem 3", r"Three observer views|two-party|two-key|\\varepsilon\\to0", None),
    ("exponents, slopes and factors of the theorems, definition of gamma and of the noise", "Sec. III, Theorems 1-3", r"\\varepsilon\^\{-[12]\}|1/\\alpha=1/\(1-\\gamma\)|1/\(1-\\gamma\)|\\gamma\\in\[0,1\]|\$-1/2\$|3\\varepsilon>\\alpha|1-u_v|the two senses|two target draws|two extremes", None),
]
CONST = [("0.0057", "0.0057"), ("54", "= 54"), ("0.0021", "0.0021"), ("2e^{1+6", "4 exp(-ln 12) = 0.3333"), ("0.0095", "0.0095"), ("0.0294", "0.0294"), ("0.79", "0.79"), ("0.36", "<= 0.36"), ("5.05", "5.05"), ("13.45", "13.45")]


def completeness(tex):
    """Every number and number word between the abstract and the acknowledgment, outside the mathematics of Secs. III to VII."""
    blank = lambda m: " " * len(m.group(0)); beg, end = tex.index("\\begin{abstract}"), tex.index("\\section*{Acknowledgment}")
    t = " " * beg + tex[beg:end]
    for pat in (r"(?m)^%.*$", r"\\cite(?:\[[^\]]*\])?\{[^}]*\}", r"\\(?:ref|label|url)\{[^}]*\}", r"\\includegraphics\[[^\]]*\]\{[^}]*\}", r"\\begin\{tabularx\}\{[^}]*\}\{(?:[^{}]|\{[^{}]*\})*\}",
                r"\\cmidrule\(lr\)\{[^}]*\}", r"\\(?:setlength|addtolength)\{[^}]*\}\{[^}]*\}", r"\\vspace\{[^}]*\}", r"\\multicolumn\{\d\}\{(?:[^{}]|\{[^{}]*\})*\}"):
        t = re.sub(pat, blank, t)
    cov = bytearray(len(t)); used = [0] * len(S_)
    for where, text, items in T:                                                  # measured spans only, not the whole passage
        parts = text.split("@"); out, spans = parts[0], []
        for (key, fmt), rest in zip(items, parts[1:]):
            p = fmt(value(key)); spans.append((len(out), len(out) + len(p))); out += p + rest
        k = tex.find(out)
        while k >= 0:
            for x, y in spans: cov[k + x:k + y] = b"\1" * (y - x)
            k = tex.find(out, k + 1)
    for n, (_, _, pat, _) in enumerate(S_):
        for m in re.finditer(pat, t): used[n] += 1; cov[m.start():m.end()] = b"\1" * (m.end() - m.start())
    lo, hi = t.index("\\section{Preliminaries and Threat Model}"), t.index("\\section{Case Study")
    plain = re.sub(r"\\[A-Za-z]+", blank, t); left = []
    for m in re.finditer(r"(?<![A-Za-z\d.])\d(?:\d|\{,\}\d|\.\d)*|\b(?:[Tt]wo|[Tt]hree|[Ff]our|[Ff]ive|[Ss]ix|[Ss]even|[Ee]ight|[Nn]ine|[Tt]en|[Tt]wice|[Hh]alf|[Ff]ifth)\b", plain):
        if not all(cov[m.start():m.end()]):
            if lo <= m.start() < hi: used.append(m.group(0)); continue            # statements and proofs: see CONST and theory/
            left.append((tex.count("\n", 0, m.start()) + 1, m.group(0), " ".join(tex[max(0, m.start() - 50):m.end() + 40].split())))
    return left, used[:len(S_)], len(used) - len(S_)


ap = argparse.ArgumentParser(); ap.add_argument("--tex"); a = ap.parse_args()
tex = open(a.tex, encoding="utf-8").read() if a.tex else None
arch = open(HERE.parent / "figures" / "make_arch.py", encoding="utf-8").read()
rows, bad, count = [], 0, 0
for where, text, items, src in [(w, t, it, tex) for w, t, it in T] + [(w, t, it, arch) for w, t, it in FIG1]:
    s = text; vals = []
    for key, fmt in items:
        v = value(key); p = fmt(v); s = s.replace("@", p, 1); vals.append((key, p, v)); count += 1
    ok = None if src is None else s in src
    bad += ok is False
    if ok is False:
        print("NOT FOUND:", where, "|", s)
    for key, p, v in vals:
        k = re.sub(r"^[a-z0-9_.]+:", "", key); exp = k.split("/")[0]
        rows.append(f"| {where} | {p.replace('{,}', ',')} | {RAW[exp]} | `{key.replace('|', ' , ')}` | {show(v)} | {'–' if ok is None else 'yes' if ok else 'NO'} |")
head = ["# Traceability of the numbers in the paper (generated by analysis/traceability.py)\n",
        "Raw file: path inside the archive `results/results_tdsc_n1_confirm`, `results_tdsc_n1e6_e6` or `results_tdsc_n1e8_v31`. Script: `analysis/recompute.py`, which writes the key in the fourth column to `analysis/out/numbers.json`.",
        "Prefixes: `lb:` lower bound (the slower arm never reaches the accuracy), `min:`/`max:`/`minlist:`/`maxlist:`/`second:` over the listed values, `same…:` the two values agree at the printed precision.",
        "The curves of Figs. 2 to 4 are drawn by `figures/mkfigs.py` directly from `figures/fig/plot_data.json`, which `recompute.py` writes.\n",
        "| Where | Printed | Raw file | Key in numbers.json | Recomputed value | In the manuscript |", "|---|---|---|---|---|---|"]
for meaning, src, pat, ok in S_:
    if ok is False: bad += 1; print("SETTING NOT CONFIRMED:", meaning, "|", src)
left, used, inmath = completeness(tex) if tex else ([], [None] * len(S_), None)
rows += ["\n## Numbers that are not measured\n", "Settings, registered thresholds and names. \"yes\": the script compared the value with the frozen configuration, pre-registration or script named. \"–\": fixed by the definition, theorem or statement named.\n",
         "| Meaning | Source | Checked | Occurrences in the manuscript |", "|---|---|---|---|"]
rows += [f"| {m} | {src} | {'–' if ok is None else 'yes' if ok else 'NO'} | {'–' if n is None else n} |" for (m, src, _, ok), n in zip(S_, used)]
rows += ["\nConstants of Theorem 3 and its proof, recomputed by `theory/08_scope_checks.py`, part (f): " + ", ".join(c for c, _ in CONST[:3]) + ", 2e^(1+6 eps) ln 12, " + ", ".join(c for c, _ in CONST[4:]) + ".",
         "The other numerals of Sections III to VII belong to definitions, statements and proofs; `theory/01` to `08` check these numerically."]
for c, w in CONST:
    if w not in TH or (tex and c not in tex): bad += 1; print("CONSTANT NOT CONFIRMED:", c)
if tex:
    rows.append(f"\nCompleteness: {len(left)} numbers or number words of the manuscript have no source in this file.")
    for l in left: print("NO SOURCE: line", *l, sep=" | ")
(HERE / "out" / "traceability.md").write_text("\n".join(head + rows) + "\n", encoding="utf-8")
print(f"{count} measured values in {len(T) + len(FIG1)} passages, {bad} problems" + (f"; {sum(used)} settings, thresholds and names; {len(left)} numbers without a source" if tex else ""))
sys.exit(1 if bad or left else 0)
