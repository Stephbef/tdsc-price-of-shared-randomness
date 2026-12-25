"""Fig. 2: (a) gain against price, (b) share of the full-sharing gain kept, (c) observer's advantage against the number of draws.
usage: make_fig_results.py <e13_independent.json> <v23_reanalysis.json> <out.pdf>"""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
IND, REAN, OUTPDF = sys.argv[1:4]
def apply_figure_style(sizes=(9, 8, 7)):
    b, m_, s_ = sizes
    plt.rcParams.update({"font.size": b, "axes.labelsize": b, "axes.titlesize": b, "legend.fontsize": m_, "xtick.labelsize": s_, "ytick.labelsize": s_, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 400})
def panel_letter(ax, letter, dx=-0.18, dy=1.02): ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=plt.rcParams["font.size"] + 1, fontweight="bold", va="bottom", ha="left")
I, R = json.load(open(IND)), json.load(open(REAN)); apply_figure_style(sizes=(8.5, 7.8, 7.4))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": 0.6, "savefig.bbox": "standard"})
C = {"d1": "#0B5FA5", "d2": "#C2491D", "od": "#0B7F63", "id": "#6b6b6b"}; MK = {"d1": "o", "d2": "s", "od": "^"}; DK = {"d1": "#084A82", "d2": "#96370F", "od": "#075D48"}
XINF = 22.0
def px(rule): return XINF if rule == "full" else 1 / float(rule[3:])
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.36)); fig.subplots_adjust(left=0.052, right=0.955, bottom=0.165, top=0.955, wspace=0.25)
# ---- (a) gain in tokens per target pass against the price of a round
a = ax[0]
def series(arm, d, **kw):
    g = I["arms"][arm][d]["sizes"]["32"]["gain"]; rules = [r for r in g]; x = np.array([px(r) for r in rules]); y = np.array([100 * g[r][0] for r in rules]); lo = np.array([100 * g[r][1] for r in rules]); hi = np.array([100 * g[r][2] for r in rules])
    fin = x < XINF; a.plot(x[fin], y[fin], **kw); a.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=kw["color"], elinewidth=0.6, capsize=1.2)
    a.plot(x[~fin], y[~fin], linestyle="none", marker=kw["marker"], color=kw["color"], markersize=kw["markersize"], markerfacecolor=kw.get("markerfacecolor", kw["color"]), markeredgewidth=0.7)
    a.plot([x[fin][-1], XINF], [y[fin][-1], y[~fin][0]], color=kw["color"], linewidth=0.6, linestyle=":")
series("A10", "d2", color=C["d2"], marker="s", markersize=3.2, linewidth=1.1)
series("OL", "od", color=C["od"], marker="^", markersize=3.6, linewidth=1.1)
series("A10", "d1", color=C["d1"], marker="o", markersize=3.2, linewidth=1.1)
series("A07", "d2", color=C["d2"], marker="s", markersize=3.2, linewidth=0.8, linestyle="--", markerfacecolor="white")
series("A07", "d1", color=C["d1"], marker="o", markersize=3.2, linewidth=0.8, linestyle="--", markerfacecolor="white")
a.set_xscale("log"); a.set_xlim(1.0, 30); a.set_ylim(0, 30); a.set_xticks([1.25, 2, 5, 10, XINF]); a.set_xticklabels(["1.25", "2", "5", "10", r"$\infty$"]); a.minorticks_off()
a.set_xlabel(r"Price $\kappa=1/\alpha$"); a.set_ylabel("Gain in tokens per target pass (%)")
for y_, d, s in ((28.0, "d2", "Qwen, 1.5B drafter"), (25.6, "od", "OLMo-2, 1B drafter"), (23.2, "d1", "Qwen, 0.5B drafter")):
    a.plot([1.13], [y_], MK[d], color=C[d], markersize=3.4); a.text(1.3, y_, s, color=DK[d], fontsize=7.4, ha="left", va="center")
a.text(1.08, 20.8, "dashed: $T=0.7$", color="#4a4a4a", fontsize=7.4, ha="left", va="center")
a.axvspan(15, 30, color="#eceef1", zorder=0, linewidth=0); a.text(21.2, 0.8, "full\nsharing", fontsize=7.4, ha="center", va="bottom", color="#4a4a4a")

# ---- (b) share of the full-sharing gain that each price keeps
b = ax[1]; kap = np.geomspace(1.0, 12.5, 200); b.plot(kap, 1 - 1 / kap**2, color="#222222", linewidth=1.0, zorder=1)
b.fill_between(kap, np.clip(1 - 1 / kap**2 - 0.04, 0, None), 1 - 1 / kap**2 + 0.04, color="#e3e6ea", linewidth=0, zorder=0)
H12 = I["H12"]["alphas"]; off = {"A10|d1": 0.965, "A10|d2": 0.988, "A07|d1": 1.012, "A07|d2": 1.035}
for al, v in H12.items():
    k = v["price"]
    for c, w in v["per_condition"].items():
        arm, d = c.split("|"); b.errorbar(k * off[c], w[0], yerr=[[w[0] - w[1]], [w[2] - w[0]]], fmt=MK[d], color=C[d], markersize=3.0, markerfacecolor=C[d] if arm == "A10" else "white", markeredgewidth=0.7, elinewidth=0.5, capsize=0, zorder=3)
for r, w in I["arms"]["OL"]["od"]["kept"].items(): b.errorbar(px(r) * 1.07, w[0], yerr=[[w[0] - w[1]], [w[2] - w[0]]], fmt="^", color=C["od"], markersize=3.4, elinewidth=0.5, zorder=3)
for r, w in I["arms"]["ID"]["target"]["kept"].items(): b.errorbar(px(r), w[0], yerr=[[w[0] - w[1]], [w[2] - w[0]]], fmt="D", color=C["id"], markersize=3.0, markerfacecolor="white", markeredgewidth=0.8, elinewidth=0.5, zorder=3)
b.set_xscale("log"); b.set_xlim(1.0, 12.5); b.set_ylim(0, 1.06); b.set_xticks([1.25, 2, 5, 10]); b.set_xticklabels(["1.25", "2", "5", "10"]); b.minorticks_off()
b.set_xlabel(r"Price $\kappa$"); b.set_ylabel("Share of the full-sharing gain kept")
b.annotate(r"$1-1/\kappa^{2}$", xy=(1.62, 1 - 1 / 1.62**2), xytext=(1.10, 0.86), fontsize=8, arrowprops=dict(arrowstyle="-", linewidth=0.5, color="#222222"))
b.text(5.7, 0.42, "ideal drafter\n(target itself)", fontsize=7.4, color="#4a4a4a", ha="center", va="top")
b.text(12.0, 0.05, "other drafters: symbols as in (a)", fontsize=7.4, color="#4a4a4a", ha="right", va="bottom")

# ---- (c) observer's advantage: squared error with private sampling over squared error with the public part, median over contexts and gaps
c = ax[2]; COL = {"ssg_0.5": "#7FB2DD", "ssg_0.2": "#2F7FC1", "ssg_0.1": "#0A3F73", "gumbel": "#C2491D"}; LAB = {"ssg_0.5": r"$\kappa=2$", "ssg_0.2": r"$\kappa=5$", "ssg_0.1": r"$\kappa=10$", "gumbel": r"$\kappa=\infty$"}; TXT = {"ssg_0.5": "#3E78A8", "ssg_0.2": "#1F6299", "ssg_0.1": "#0A3F73", "gumbel": "#96370F"}
for m, k in (("ssg_0.5", 2), ("ssg_0.2", 5), ("ssg_0.1", 10)): c.axhline(k, color=COL[m], linewidth=0.6, linestyle=(0, (1, 1.6)), zorder=1)
X = R["extraction"]
for fam, ls, mk, dx in (("qwen", "-", "o", 1.10), ("olmo", (0, (4, 1.6)), "^", 1.30)):
    ck = np.array(X[fam]["checkpoints"], float); on = ck >= 256
    for m in COL:
        y = np.array(X[fam]["error_ratio_curve"][m]); c.plot(ck[on], y[on], color=COL[m], linewidth=1.1, linestyle=ls, zorder=3)
        v = X[fam]["error_ratio_at_max"][m]; c.errorbar([ck[-1] * dx], [v["value"]], yerr=[[v["value"] - v["ci95"][0]], [v["ci95"][1] - v["value"]]], fmt=mk, color=COL[m], markersize=2.8, elinewidth=0.6, capsize=1.0, zorder=4, clip_on=False)
c.set_xscale("log", base=2); c.set_yscale("log"); c.set_xlim(256, 65536 * 1.5); c.set_ylim(1, 4500)
c.set_xticks([256, 1024, 4096, 16384, 65536]); c.set_xticklabels(["256", "1k", "4k", "16k", "65k"]); c.set_yticks([1, 10, 100, 1000]); c.set_yticklabels(["1", "10", "100", "1000"]); c.minorticks_off()
c.set_xlabel("Draws seen by the observer"); c.set_ylabel(r"Observer's advantage ($\times$)")
for m, y in (("ssg_0.5", 2.05), ("ssg_0.2", 5.1), ("ssg_0.1", 11.5), ("gumbel", 1000)): c.text(65536 * 1.62, y, LAB[m], fontsize=7.8, color=TXT[m], va="center", ha="left", clip_on=False)
c.text(300, 2700, "full sharing", fontsize=7.8, color=TXT["gumbel"], va="center"); c.text(300, 1250, "solid: Qwen, dashed: OLMo-2", fontsize=7.4, color="#4a4a4a", va="center")
for x_, l in zip(ax, "abc"): panel_letter(x_, l, dx=-0.17, dy=0.985)
fig.savefig(OUTPDF)
