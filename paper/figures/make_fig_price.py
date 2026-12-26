"""Fig. 2 (v2.4): (a) what the drafter knows about the next token in one draw of the noise, at four prices; (b) price against acceptance.
usage: make_fig_price.py <price_example.json> <out.pdf>        (runs price_example.py's output, no model involved)"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fig_common import *
SRC, OUTPDF = sys.argv[1:3]; R = json.load(open(SRC)); plt = setup(); W, H = 3.5, 2.72
fig = plt.figure(figsize=(W, H)); Y = lambda pt: 1 - pt / (72 * H)                                     # points from the top edge
# ---- (a) four small bar charts
laws = R["one_draw"]; acc = {"1": R["ceiling"], "2": R["ssg_acceptance"]["2"], "5": R["ssg_acceptance"]["5"], "inf": 1.0}
x0, w, gap = 0.166, 0.176, 0.0325; top, bot = 21.0, 63.0                                                # bars between these two heights, in points from the top
for i, (k, name, sub) in enumerate((("1", r"$\kappa=1$", "nothing shared"), ("2", r"$\kappa=2$", "a part shared"), ("5", r"$\kappa=5$", "more shared"), ("inf", r"$\kappa=\infty$", "all shared"))):
    xl = x0 + i * (w + gap); xc = xl + w / 2; a = fig.add_axes([xl, Y(bot), w, (bot - top) / (72 * H)]); p = np.array(laws[k]); a.bar(range(4), np.maximum(p, 0.014), width=0.74, color=PRICE[k], linewidth=0)
    a.set_ylim(0, 1.12); a.set_xlim(-0.62, 3.62); a.set_xticks(range(4)); a.set_xticklabels(["1", "2", "3", "4"]); a.tick_params(axis="x", length=0, pad=1.2); a.set_yticks([]); a.spines["left"].set_visible(False); a.get_xticklabels()[1].set_fontweight("bold")
    if p[1] < 0.9: a.text(1, p[1] + 0.02, "★", ha="center", va="bottom", fontsize=7.0, color=INK, fontfamily="DejaVu Sans", clip_on=False)
    else: a.text(1, 0.5, "★", ha="center", va="center", fontsize=7.0, color="#FFFFFF" if k == "inf" else INK, fontfamily="DejaVu Sans")
    fig.text(xc, Y(1.5), name, ha="center", va="top", fontsize=8.8, color=PTEXT[k]); fig.text(xc, Y(12.2), sub, ha="center", va="top", fontsize=7.2, color=MUTE)
    fig.text(xc, Y(81), f"{100 * acc[k]:.0f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PTEXT[k])
fig.text(x0 - 0.012, Y(47), "next token,\nas seen by\nthe drafter", ha="right", va="center", fontsize=7.2, color=INK, linespacing=1.02)
fig.text(x0 - 0.012, Y(81), "best guess\nis right", ha="right", va="center", fontsize=7.2, color=INK, linespacing=1.0)
# ---- (b) price against acceptance
a = fig.add_axes([0.112, 0.117, 0.862, Y(97) - 0.117]); A, F = np.array(R["bound"]); S = np.array(R["ssg"]); T = np.array(R["standard"]); M = R["ceiling"]; Y1 = 100
a.set_yscale("log"); a.set_xlim(0.40, 1.0); a.set_ylim(1, Y1); a.set_axisbelow(True); a.grid(axis="y", color=GRID, linewidth=0.6)
xx, ff = np.concatenate([[0.40], A]), np.concatenate([[1.0], F]); a.fill_between(xx, 1, np.minimum(ff, Y1), color="#E4E8ED", linewidth=0, zorder=1); a.plot(A[F <= Y1], F[F <= Y1], color=INK, linewidth=1.1, zorder=4)
a.plot(T[0], T[1], linestyle="none", marker="o", markersize=2.0, markerfacecolor=VIOL, markeredgewidth=0, alpha=0.42, zorder=2)
a.plot(S[0], S[1], color=PRICE["10"], linewidth=1.6, zorder=5)
for k in ("2", "5", "10"): a.plot([R["ssg_acceptance"][k]], [float(k)], "o", color=PRICE[k], markeredgecolor="#FFFFFF", markeredgewidth=0.7, markersize=6.2, zorder=6)
a.plot([M, M], [1, Y1], color=MUTE, linewidth=0.8, linestyle=(0, (3, 2)), zorder=3)
a.set_yticks([1, 2, 5, 10, 20, 50, 100]); a.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"]); a.minorticks_off(); a.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
a.set_xlabel("Probability that a drafted token is accepted"); a.set_ylabel(r"Price $\kappa$"); box = dict(facecolor="#FFFFFF", edgecolor="none", pad=0.8, alpha=0.9)
a.text(M - 0.007, 78, "ceiling", ha="right", va="center", fontsize=7.6, color=INK); a.text(M - 0.007, 43, r"$\max P$", ha="right", va="center", fontsize=7.6, color=INK)
a.text(0.516, 78, "standard test,", ha="left", va="center", fontsize=7.6, color=VIOL_D, bbox=box, zorder=7); a.text(0.516, 43, "random drafters", ha="left", va="center", fontsize=7.6, color=VIOL_D, bbox=box, zorder=7)
a.annotate("SSG, ideal drafter", xy=(0.700, 1.64), xytext=(0.516, 17), fontsize=7.6, color=PTEXT["10"], ha="left", va="center", bbox=box, zorder=7, arrowprops=dict(arrowstyle="-", linewidth=0.7, color=PRICE["10"], shrinkA=0, shrinkB=1))
a.text(0.872, 1.42, "no exact protocol", ha="center", va="center", fontsize=7.6, color=INK)
letter(fig, 0.002, 0.998, "(a)"); letter(fig, 0.002, Y(91), "(b)")
fig.savefig(OUTPDF); print("saved")
if os.environ.get("CHECK_FIGURE") and "check_figure" in globals(): check_figure(fig, OUTPDF, final_width_in=W, min_pt=7, pictures=False)
