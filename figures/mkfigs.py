"""Figs. 2-4 of the paper, drawn from figures/fig/plot_data.json (written by analysis/recompute.py from the raw archives).

    python figures/mkfigs.py        # writes figures/fig/fig_{frontier,rates,seeded}.pdf

Fig. 2  acceptance gain retained against self-agreement (E6a)
Fig. 3  extraction error against rounds, by rule (E6b, Qwen2.5-7B)
Fig. 4  extraction error against draws with and without the client seed, and share of gaps not bracketed (E8, corrected)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "fig" / "plot_data.json"))
VERM, GREEN, LGREEN, INK, GRAY, BLUE = "#D55E00", "#00795A", "#4DB393", "#1A1A1A", "#6B6B6B", "#0072B2"
WIDTH = 3.49                                                     # one IEEE column, inches
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "Times"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42})


def arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def plain_log_ticks(ax, xt, xl, yt=None, yl=None):
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticks(xt); ax.set_xticklabels(xl)
    if yt is not None:
        ax.set_yscale("log"); ax.yaxis.set_minor_locator(NullLocator()); ax.set_yticks(yt); ax.set_yticklabels(yl)
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())


# ------------------------------------------------------------------ Fig. 2
def fig_frontier():
    A = D["acceptance"]; al = np.array(A["alphas"]); keep = al >= 0.05; g = 1 - al
    fig, ax = plt.subplots(figsize=(WIDTH, 2.55))
    x = np.linspace(0.45, 1, 2)
    ax.plot(x, x, color=GRAY, ls=(0, (4, 2)), lw=1.1, zorder=2)
    ax.text(0.68, 0.625, "time-sharing: retains $\\gamma$ exactly,\nbut its Fisher information is infinite", color=GRAY, fontsize=7, ha="left", va="top", linespacing=1.15)
    for d, mk, fc, dx in (("d1", "o", GREEN, -0.004), ("d2", "s", "white", 0.004)):
        v = np.array(A[d]["ssg"])[keep]
        ax.errorbar(g[keep] + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, ms=4.2, mfc=fc, mec=GREEN, mew=1.0,
                    ecolor=GREEN, elinewidth=0.9, capsize=1.6, zorder=5, label=f"SSG$_\\alpha$, {'0.5B' if d == 'd1' else '1.5B'} drafter")
        s = A[d]["standard"]
        ax.plot([0.45, 1.0], [s, s], color=BLUE, lw=0.9, ls="-" if d == "d1" else (0, (1.2, 1.2)), zorder=2)
    s1, s2 = A["d1"]["standard"], A["d2"]["standard"]
    ax.text(0.457, s1 + 0.010, f"standard verification: {s1:.2f} (0.5B, solid), {s2:.2f} (1.5B, dotted)", color=BLUE, fontsize=7, va="bottom")
    ax.plot([1.0], [1.0], marker="D", ms=4.6, color=VERM, zorder=6, clip_on=False, ls="none")
    ax.text(0.992, 1.038, r"full Gumbel draw, inflation $\infty$", color=VERM, fontsize=7, ha="right", va="bottom")
    ax.set_xlim(0.45, 1.012); ax.set_ylim(0.44, 1.30)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel(r"Self-agreement gain $\gamma$"); ax.set_ylabel("Share of the full draw's\nacceptance gain retained")
    top = ax.secondary_xaxis("top"); top.set_xticks([0.5, 0.8, 0.9, 0.95]); top.set_xticklabels(["2", "5", "10", "20"])
    top.set_xlabel(r"Leakage inflation of SSG, $1/(1-\gamma)$", labelpad=3); top.tick_params(labelsize=7); top.spines["top"].set_visible(True); top.spines["top"].set_linewidth(0.6)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    return fig


# ------------------------------------------------------------------ Fig. 3
def fig_rates():
    E = D["E6b"]; ck = np.array(E["ck"], float); M = E["median_err"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.55))
    sty = [("private", INK, (0, (4, 1.6)), "o", "white", "private"), ("ssg_0.5", LGREEN, "-", "^", LGREEN, r"SSG, $\alpha{=}0.5$"),
           ("ssg_0.2", GREEN, "-", "s", GREEN, r"SSG, $\alpha{=}0.2$"), ("ssg_0.05", LGREEN, "-", "v", "white", r"SSG, $\alpha{=}0.05$"),
           ("ts_0.8", GRAY, (0, (5, 1.5, 1, 1.5)), "P", GRAY, r"time-sharing, $\lambda{=}0.8$"), ("gumbel", VERM, "-", "D", VERM, "full Gumbel draw")]
    for k, c, ls, mk, mfc, lab in sty:
        v = arr(M[k]); ax.plot(ck, v, color=c, ls=ls, marker=mk, ms=3.2, mfc=mfc, mec=c, mew=0.8, markevery=(2, 4), zorder=4)
        ax.text(ck[-1] * 1.2, v[-1] * {"ts_0.8": 1.22, "gumbel": 0.80}.get(k, 1.0), lab, color=INK if k == "private" else (GREEN if k.startswith("ssg") else c), fontsize=7, va="center")
    n = np.array([256.0, 32768.0])
    for b, y0, lab, xy in ((-0.5, 2.35, "slope $-1/2$", (1500, 1.12)), (-1.0, 0.36, "slope $-1$", (105, 0.11))):
        ax.plot(n, y0 * (n / 256) ** b, color="#9A9A9A", lw=0.8, ls=(0, (1, 1.6)), zorder=1)
        ax.text(*xy, lab, color=GRAY, fontsize=7)
    plain_log_ticks(ax, [16, 64, 256, 1024, 4096, 16384], ["16", "64", "256", "1k", "4k", "16k"], [0.01, 0.1, 1], ["0.01", "0.1", "1"])
    ax.set_xlim(14, 36000); ax.set_ylim(0.0024, 6)
    ax.set_xlabel("Rounds observed at one context"); ax.set_ylabel("Median error on a logit gap")
    fig.subplots_adjust(left=0.135, right=0.70, bottom=0.155, top=0.985)
    return fig


# ------------------------------------------------------------------ Fig. 4
def fig_seeded():
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 3.15), sharex=True, gridspec_kw={"height_ratios": [3.1, 1], "hspace": 0.10})
    for m, mk, ls, name in (("target", "o", "-", "Qwen2.5-7B"), ("olmo", "s", (0, (4, 1.4)), "OLMo-2-7B")):
        E = D["E8"][m]; ck = np.array(E["ck"], float); un = arr(E["unbracketed"])
        for arm, c, lab in (("seeded", VERM, "seed known"), ("private", GRAY, "seed unknown")):
            v = arr(E[arm]); lo, hi = (arr(b) for b in E[arm + "_band"])
            ax.fill_between(ck, lo, hi, color=c, alpha=0.13, lw=0, zorder=1)
            ax.plot(ck, v, color=c, ls=ls, lw=1.2, zorder=3)
            hollow = (un > 0.5) if arm == "seeded" else np.zeros(len(ck), bool)
            for sel, mfc in ((~hollow, c), (hollow, "white")):
                ax.plot(ck[sel], v[sel], ls="none", marker=mk, ms=3.1, mfc=mfc, mec=c, mew=0.8, zorder=4)
            ax.plot([], [], color=c, ls=ls, marker=mk, ms=3.4, mfc=c, mec=c, label=f"{name}, {lab}")
        bx.plot(ck, 100 * un, color=VERM, ls=ls, marker=mk, ms=2.8, mfc=VERM, mec=VERM, mew=0.7, lw=1.0)
    ax.axhline(0.05, color=INK, lw=0.7, ls=(0, (1, 1.5)), zorder=1); ax.text(14.7, 0.0435, r"$\varepsilon=0.05$", fontsize=7, color=INK, va="top")
    plain_log_ticks(ax, [16, 64, 256, 1024, 4096, 16384], ["16", "64", "256", "1k", "4k", "16k"], [0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    ax.set_ylim(0.00075, 6); ax.set_xlim(14, 37500); ax.set_ylabel("Median error on a logit gap")
    ax.legend(loc="lower left", handlelength=2.6, labelspacing=0.25, borderaxespad=0.1)
    plain_log_ticks(bx, [16, 64, 256, 1024, 4096, 16384], ["16", "64", "256", "1k", "4k", "16k"])
    bx.set_ylim(0, 82); bx.set_yticks([0, 25, 50, 75]); bx.axhline(50, color="#9A9A9A", lw=0.6, ls=(0, (1, 1.6)))
    bx.set_ylabel("Gaps not\nbracketed (%)", labelpad=5); bx.set_xlabel("Draws at one fixed logit vector")
    fig.subplots_adjust(left=0.165, right=0.985, bottom=0.125, top=0.985)
    return fig


FIGS = {"fig_frontier": fig_frontier, "fig_rates": fig_rates, "fig_seeded": fig_seeded}

if __name__ == "__main__":
    for name, f in FIGS.items():
        fig = f(); fig.savefig(HERE / "fig" / f"{name}.pdf"); plt.close(fig); print("wrote", name + ".pdf")
