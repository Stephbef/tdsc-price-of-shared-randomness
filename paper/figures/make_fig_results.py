"""Fig. 3 (v2.4): (a) gain in tokens per target pass against the price, (b) share of the full-sharing gain kept, (c), (d) error of an observer against the number of draws.
usage: make_fig_results.py <e13_independent.json> <v24_extra.json> <out.pdf>"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fig_common import *
IND, EXTRA, OUTPDF = sys.argv[1:4]; I, Q = json.load(open(IND)), json.load(open(EXTRA)); plt = setup(sizes=(8.4, 7.6, 7.2)); W, H = 7.16, 2.02
fig = plt.figure(figsize=(W, H)); B, T = 0.178, 0.905; ax = [fig.add_axes([l, B, w, T - B]) for l, w in ((0.0465, 0.2065), (0.309, 0.190), (0.558, 0.177), (0.780, 0.177))]
C = {"d1": "#A98BD3", "d2": "#5A3A8E", "od": "#2F6FB7"}; DK = {"d1": "#7550AB", "d2": "#4B2E7A", "od": "#1B4B85"}; MK = {"d1": "o", "d2": "s", "od": "^"}; MS = {"d1": 3.6, "d2": 3.3, "od": 4.0}; XINF = 21.0
px = lambda r: XINF if r == "full" else 1 / float(r[3:])
# ---- (a) gain at 32 nodes, second run
a = ax[0]
for arm, d in (("A07", "d1"), ("A07", "d2"), ("A10", "d1"), ("OL", "od"), ("A10", "d2")):
    g = I["arms"][arm][d]["sizes"]["32"]["gain"]; rules = sorted(g, key=px); x = np.array([px(r) for r in rules]); y, lo, hi = (100 * np.array([g[r][i] for r in rules]) for i in range(3)); cool = arm == "A07"; fin = x < XINF
    a.plot(np.r_[1.0, x[fin]], np.r_[0.0, y[fin]], color=C[d], linewidth=1.0, linestyle=(0, (3.2, 1.8)) if cool else "-", zorder=3); a.plot([x[fin][-1], XINF], [y[fin][-1], y[~fin][0]], color=C[d], linewidth=0.7, linestyle=(0, (1, 1.6)), zorder=3)
    a.errorbar(x, y, yerr=[y - lo, hi - y], fmt=MK[d], color=C[d], markersize=MS[d], markerfacecolor="#FFFFFF" if cool else C[d], markeredgewidth=0.8, elinewidth=0.7, capsize=0, zorder=4)
a.axvspan(15.2, 30, color="#FBEDEC", zorder=0, linewidth=0); a.text(21.3, 0.6, "all\nshared", fontsize=7.4, ha="center", va="bottom", color=PTEXT["inf"], linespacing=1.0)
a.set_xscale("log"); a.set_xlim(1.0, 30); a.set_ylim(0, 32); a.set_yticks([0, 5, 10, 15, 20, 25, 30]); a.set_xticks([1, 2, 5, 10, XINF]); a.set_xticklabels(["1", "2", "5", "10", "∞"]); a.minorticks_off(); a.set_xlabel(r"Price $\kappa$"); a.set_ylabel("Gain in tokens per pass (%)")
for y_, d, s in ((30.6, "d2", "Qwen, 1.5B drafter"), (27.7, "od", "OLMo-2, 1B drafter"), (24.8, "d1", "Qwen, 0.5B drafter")): a.plot([1.14], [y_], MK[d], color=C[d], markersize=MS[d], zorder=6); a.text(1.30, y_, s, color=DK[d], fontsize=7.4, ha="left", va="center", zorder=6)
a.text(3.2, 2.4, r"open: $T=0.7$", color=INK, fontsize=7.4, ha="left", va="center")
# ---- (b) share of the full-sharing gain that each price keeps
b = ax[1]; k_ = np.geomspace(1.0, 12.8, 300); law = 1 - 1 / k_**2; b.fill_between(k_, np.clip(law - 0.04, 0, None), np.minimum(law + 0.04, 1.06), color="#DDE2E8", linewidth=0, zorder=0); b.plot(k_, law, color=INK, linewidth=0.9, zorder=1); b.axhline(1, color=HAIR, linewidth=0.6, zorder=0)
off = {"A10|d1": 0.955, "A10|d2": 0.985, "A07|d1": 1.015, "A07|d2": 1.045}
for v in I["H12"]["alphas"].values():
    for c, w in v["per_condition"].items(): arm, d = c.split("|"); b.errorbar(v["price"] * off[c], w[0], yerr=[[w[0] - w[1]], [w[2] - w[0]]], fmt=MK[d], color=C[d], markersize=MS[d] - 0.4, markerfacecolor=C[d] if arm == "A10" else "#FFFFFF", markeredgewidth=0.8, elinewidth=0.6, zorder=3)
for r, w in I["arms"]["OL"]["od"]["kept"].items(): b.errorbar(px(r) * 1.085, w[0], yerr=[[w[0] - w[1]], [w[2] - w[0]]], fmt="^", color=C["od"], markersize=3.7, elinewidth=0.6, zorder=3)
for r, w in I["arms"]["ID"]["target"]["kept"].items(): b.errorbar(px(r), w[0], yerr=[[w[0] - w[1]], [w[2] - w[0]]], fmt="D", color=MUTE, markersize=3.3, markerfacecolor="#FFFFFF", markeredgewidth=0.9, elinewidth=0.6, zorder=3)
b.set_xscale("log"); b.set_xlim(1.0, 12.8); b.set_ylim(0, 1.06); b.set_xticks([1, 2, 5, 10]); b.set_xticklabels(["1", "2", "5", "10"]); b.minorticks_off(); b.set_yticks([0, 0.25, 0.5, 0.75, 1]); b.set_yticklabels(["0", "25", "50", "75", "100"]); b.set_xlabel(r"Price $\kappa$"); b.set_ylabel("Share of full gain kept (%)")
b.text(1.07, 0.90, r"$1-1/\kappa^{2}$", fontsize=8.4, ha="left", va="center"); b.plot([1.72, 1.90], [0.845, 0.755], color=INK, linewidth=0.6); b.text(5.4, 0.36, "ideal drafter\n(target itself)", fontsize=7.2, color=MUTE, ha="center", va="top", linespacing=1.0)
# ---- (c), (d) median error of an observer against the number of draws
R = {"private": "1", "ssg_0.2": "5", "gumbel": "inf"}; LS = {"private": "-", "ssg_0.2": "-", "gumbel": "-"}
for x_, fam, name in ((ax[2], "qwen", "Qwen2.5-7B"), (ax[3], "olmo", "OLMo-2-7B")):
    F = Q["extraction"][fam]; n = np.array(F["checkpoints"], float); on = n >= 64
    x_.plot([64, 65536], [0.1, 0.1], color=MUTE, linewidth=0.7, linestyle=(0, (1, 1.6)), zorder=1)
    for r, p in R.items(): y, lo, hi = (np.array(F["curves"][r][q])[on] for q in ("median", "lo", "hi")); x_.fill_between(n[on], lo, hi, color=PRICE[p], alpha=0.28, linewidth=0, zorder=2); x_.plot(n[on], y, color=PRICE[p], linewidth=1.4, zorder=3)
    x_.set_xscale("log"); x_.set_yscale("log"); x_.set_xlim(64, 65536); x_.set_ylim(0.0004, 3.2); x_.set_xticks([100, 1000, 10000]); x_.set_xticklabels(["100", "1k", "10k"]); x_.set_yticks([0.001, 0.01, 0.1, 1]); x_.set_yticklabels(["0.001", "0.01", "0.1", "1"]); x_.minorticks_off(); x_.set_xlabel("Draws seen by the observer"); x_.set_title(name, fontsize=8.4, pad=2.5, loc="center")
    ends = {p: np.array(F["curves"][r]["median"])[-1] for r, p in R.items()}
    for p, lab in (("1", r"$\kappa=1$"), ("5", r"$\kappa=5$"), ("inf", r"$\kappa=\infty$")): x_.text(65536 * 1.18, ends[p], lab, fontsize=7.8, color=PTEXT[p], ha="left", va="center", clip_on=False)
ax[2].set_ylabel("Median error (nats)"); ax[3].set_yticklabels([])
ax[2].text(2600, 0.62, r"$\propto 1/\sqrt{n}$", fontsize=7.8, color=INK, ha="left", va="center"); ax[2].text(900, 0.022, r"$\propto 1/n$", fontsize=7.8, color=PTEXT["inf"], ha="left", va="center")
for (l, s) in zip((0.001, 0.265, 0.508, 0.762), "abcd"): letter(fig, l, 0.995, f"({s})")
fig.savefig(OUTPDF); print("saved")
if os.environ.get("CHECK_FIGURE") and "check_figure" in globals(): check_figure(fig, OUTPDF, final_width_in=W, min_pt=7, pictures=False)
