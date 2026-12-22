"""07: Figure 1 of THEORY_REPORT.md (plain matplotlib; reads 05_B3_estimation.out.txt for panel a).
Run from code/: python 07_figure.py  -> ../fig1_extraction_and_leakage.png"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import zipf, logit_pert, H2, gumbel_A, log_stable, ssg_rows

txt = open("05_B3_estimation.out.txt").read().split("### Zipf12")[1]
CHECK = np.array([300, 1000, 3000, 10000, 30000]); series_a = {}
for lab in ["private", "Gumbel closure", "SSG a=0.2", "SSG a=0.05"]:
    line = [l for l in txt.splitlines() if l.startswith("gap (2,6) "+lab)][0]
    series_a[lab] = np.array([float(x) for x in line.split("]:")[1].split("slope")[0].split()])

rng = np.random.default_rng(7)
P = zipf(50); deltas = np.logspace(-3, 0, 10); a = 0.2
lS = log_stable(a, (200000, 50), rng); R = ssg_rows(P, a, lS)
Lp, Lg, Ls, Lt = [], [], [], []
for d in deltas:
    Pp = logit_pert(P, 0, d); Lp.append(H2(P, Pp)); Lg.append(1-gumbel_A(P, Pp))
    Ls.append(np.mean(H2(R, ssg_rows(Pp, a, lS)))); Lt.append((1-a)*Lg[-1]+a*Lp[-1])
print("L_TS/L_SSG at smallest and largest delta:", round(Lt[0]/Ls[0], 1), round(Lt[-1]/Ls[-1], 2))
print("L_SSG/L_private at smallest delta (theory 1/alpha = 5):", round(Ls[0]/Lp[0], 3))

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
c = {"private": "#7A7A7A", "Gumbel": "#1B1B1B", "SSG": "#C0392B", "SSG2": "#E59866", "TS": "#2471A3"}
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 2.9))
for key, lab, col, mk, ls in [("private", "private", c["private"], "o", "-"), ("Gumbel closure", "Gumbel", c["Gumbel"], "s", "-"),
                              ("SSG a=0.2", "SSG, α=0.2", c["SSG"], "D", "-"), ("SSG a=0.05", "SSG, α=0.05", c["SSG2"], "^", "--")]:
    axa.plot(CHECK, series_a[key], color=col, marker=mk, ms=3.5, lw=1.3, ls=ls)
    axa.text(CHECK[-1]*1.1, series_a[key][-1], lab, color=col, va="center", fontsize=9)
axa.set(xscale="log", yscale="log", xlim=(200, 30000*4.5), xlabel="Rounds observed, m", ylabel="Median |error| of logit gap",
        title="Gumbel leaks at rate 1/m; SSG keeps 1/√m")
for y, lab, col, mk, ls in [(Lp, "private", c["private"], "o", "-"), (Ls, "SSG, α=0.2", c["SSG"], "D", "-"),
                            (Lt, "time-sharing, λ=0.8", c["TS"], "v", "--"), (Lg, "Gumbel", c["Gumbel"], "s", "-")]:
    axb.plot(deltas, y, color=col, marker=mk, ms=3.5, lw=1.3, ls=ls, label=lab)
axb.legend(loc="lower right", handlelength=2.2)
axb.set(xscale="log", yscale="log", xlabel="Logit perturbation δ of the top token", ylabel="Per-round leakage L (Hellinger²)",
        title="Equal self-agreement: SSG δ², time-sharing δ")
for ax, l in ((axa, "a"), (axb, "b")):
    ax.margins(0.04); ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.tight_layout(w_pad=1.5)
fig.savefig("../fig1_extraction_and_leakage_script.png")
