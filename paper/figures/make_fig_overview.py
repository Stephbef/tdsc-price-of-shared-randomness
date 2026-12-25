"""Fig. 1: overview in five panels, full IEEE text width.
A  System and threat model: provider, untrusted drafter, the four steps of a round, two adversaries
B  One round under Stable-Split Gumbel: the split of the noise, a worked example, a draft tree
C  Four protocols and what each gives: exactness for any drafter, acceptance above the ceiling, price of a token
D  Price against acceptance for one example law: the floor of Theorem 2, SSG, the standard test (frontier_example.json)
E  What the price buys, measured: share of the full-sharing gain, and the observer's advantage (values.json)
usage: make_fig_overview.py <values.json> <frontier_example.json> <out.pdf>"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Ellipse, Arc, Rectangle

VALS, FRONT, OUTPDF = sys.argv[1], sys.argv[2], sys.argv[3]
VV = json.load(open(VALS))["values"]; FR = json.load(open(FRONT))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})
BLUE, VERM, GREEN = "#0B5FA5", "#C2491D", "#0B7F63"
YELF, YELE = "#FDF0C4", "#9A6F00"
BLUEF, VERMF, GREENF, GRAYF = "#E6F0FA", "#FCEBE2", "#E1F3EB", "#ECECEC"
INK, GRAY, LGRAY = "#1A1A1A", "#505050", "#9A9A9A"
PANEL_FC, PANEL_EC = "#F7F8FA", "#A9AEB5"
W = 516 / 72.27; H = 57.4
fig, ax = plt.subplots(figsize=(W, W * H / 100)); ax.set_position([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

# ------------------------------ primitives ---------------------------------
def rbox(x, y, w, h, fc="white", ec=INK, lw=1.0, r=0.8, z=3, shadow=True, ls="-"):
    if shadow: ax.add_patch(FancyBboxPatch((x + 0.25, y - 0.25), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="#5A5F66", ec="none", alpha=0.35, zorder=z - 0.1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def panel(x, y, w, h, letter, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=PANEL_FC, ec=PANEL_EC, lw=0.9, zorder=0.5))
    ax.add_patch(FancyBboxPatch((x + 0.75, y + h - 2.55), 2.0, 2.0, boxstyle="round,pad=0,rounding_size=0.45", fc="#2F3A46", ec="none", zorder=6))
    ax.text(x + 1.75, y + h - 1.6, letter, ha="center", va="center", fontsize=8.6, color="white", fontweight="bold", zorder=7)
    ax.text(x + 3.5, y + h - 1.6, title, ha="left", va="center", fontsize=8.8, color="#2F3A46", fontweight="bold", zorder=7)
def txt(x, y, s, size=7.2, color=INK, w="normal", ha="center", va="center", it=False, z=7, rot=0, bg=None):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, fontweight=w, fontstyle="italic" if it else "normal", zorder=z, rotation=rot, rotation_mode="anchor",
                   bbox=dict(boxstyle="round,pad=0.12", fc=bg, ec="none", alpha=0.88) if bg else None)
def arr(p, q, c=INK, lw=1.1, rad=0.0, ls="-", ms=8, z=6, shrink=0.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=shrink, shrinkB=shrink, joinstyle="miter", capstyle="butt"))
def step(cx, cy, n, c=INK):
    ax.add_patch(Circle((cx, cy), 0.82, fc=c, ec="white", lw=0.6, zorder=9)); txt(cx, cy - 0.04, str(n), size=7.0, color="white", w="bold", z=10)
# -------------------------------- icons ------------------------------------
def i_laptop(cx, cy, s=1.0, c=INK):
    ax.add_patch(FancyBboxPatch((cx - 1.0 * s, cy - 0.35 * s), 2.0 * s, 1.35 * s, boxstyle=f"round,pad=0,rounding_size={0.15*s}", fc="white", ec=c, lw=0.9, zorder=8))
    ax.add_patch(Polygon([(cx - 1.3 * s, cy - 0.55 * s), (cx + 1.3 * s, cy - 0.55 * s), (cx + 1.05 * s, cy - 0.35 * s), (cx - 1.05 * s, cy - 0.35 * s)], closed=True, fc=c, ec=c, lw=0.6, zorder=8))
def i_server(cx, cy, s=1.0, c=INK):
    for k in range(3):
        yy = cy - 0.75 * s + k * 0.55 * s
        ax.add_patch(FancyBboxPatch((cx - 0.95 * s, yy), 1.9 * s, 0.42 * s, boxstyle=f"round,pad=0,rounding_size={0.08*s}", fc="white", ec=c, lw=0.8, zorder=8))
        ax.add_patch(Circle((cx + 0.6 * s, yy + 0.21 * s), 0.08 * s, fc=c, ec="none", zorder=9))
def i_lock(cx, cy, s=1.0, c=INK):
    ax.add_patch(Arc((cx, cy + 0.25 * s), 0.9 * s, 1.1 * s, theta1=0, theta2=180, color=c, lw=1.0, zorder=8))
    ax.add_patch(FancyBboxPatch((cx - 0.6 * s, cy - 0.6 * s), 1.2 * s, 0.9 * s, boxstyle=f"round,pad=0,rounding_size={0.12*s}", fc=c, ec=c, zorder=9))
def i_die(cx, cy, s=1.0, c=YELE):
    ax.add_patch(FancyBboxPatch((cx - 0.75 * s, cy - 0.75 * s), 1.5 * s, 1.5 * s, boxstyle=f"round,pad=0,rounding_size={0.25*s}", fc="white", ec=c, lw=1.0, zorder=8))
    for dx, dy in [(-0.35, 0.35), (0, 0), (0.35, -0.35)]: ax.add_patch(Circle((cx + dx * s, cy + dy * s), 0.12 * s, fc=c, ec="none", zorder=9))
def i_eye(cx, cy, s=1.0, c=VERM):
    ax.add_patch(Ellipse((cx, cy), 2.2 * s, 1.25 * s, fc="white", ec=c, lw=1.0, zorder=8)); ax.add_patch(Circle((cx, cy), 0.5 * s, fc=c, ec="none", zorder=9)); ax.add_patch(Circle((cx + 0.14 * s, cy + 0.14 * s), 0.14 * s, fc="white", ec="none", zorder=10))
def i_user(cx, cy, s=1.0, c=INK):
    ax.add_patch(Circle((cx, cy + 0.55 * s), 0.42 * s, fc="white", ec=c, lw=0.9, zorder=8)); ax.add_patch(Arc((cx, cy - 0.65 * s), 1.7 * s, 1.7 * s, theta1=0, theta2=180, color=c, lw=0.9, zorder=8)); ax.plot([cx - 0.85 * s, cx + 0.85 * s], [cy - 0.65 * s] * 2, color=c, lw=0.9, zorder=8)
def i_mask(cx, cy, s=1.0, c=VERM):
    ax.add_patch(Polygon([(cx, cy + 0.85 * s), (cx + 0.8 * s, cy + 0.5 * s), (cx + 0.8 * s, cy - 0.1 * s), (cx, cy - 0.9 * s), (cx - 0.8 * s, cy - 0.1 * s), (cx - 0.8 * s, cy + 0.5 * s)], closed=True, fc="white", ec=c, lw=1.0, zorder=8))
    txt(cx, cy - 0.05 * s, "!", size=7.4, color=c, w="bold", z=9)
def i_check(cx, cy, s=1.0, c=GREEN):
    ax.plot([cx - 0.45 * s, cx - 0.1 * s, cx + 0.5 * s], [cy, cy - 0.4 * s, cy + 0.45 * s], color=c, lw=1.7, zorder=9, solid_capstyle="round", solid_joinstyle="round")
def i_cross(cx, cy, s=1.0, c=VERM):
    for a in (1, -1): ax.plot([cx - 0.36 * s, cx + 0.36 * s], [cy - 0.36 * s * a, cy + 0.36 * s * a], color=c, lw=1.7, zorder=9, solid_capstyle="round")
def node(cx, cy, fc="white", ec=INK, r=0.72, lab=None):
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=0.9, zorder=8))
    if lab: txt(cx, cy - 0.03, lab, size=7.0, color="white" if fc not in ("white", YELF) else INK, w="bold", z=9)

# =============================== A: system and threat model ===================================
panel(0.6, 29.0, 42.6, 27.8, "A", "System and threat model")
rbox(1.8, 44.1, 13.6, 8.6, fc=VERMF, ec=VERM); i_laptop(4.1, 50.2, 0.85, VERM)
txt(6.2, 50.4, "Drafter", 8.0, w="bold", ha="left"); txt(2.7, 47.5, "untrusted device", 7.2, VERM, ha="left"); txt(2.7, 45.5, r"small model $q$", 7.2, GRAY, ha="left")
rbox(28.0, 44.1, 14.0, 8.6, fc=BLUEF, ec=BLUE); i_server(30.2, 50.4, 0.9, BLUE)
txt(32.2, 50.4, "Provider", 8.0, w="bold", ha="left"); txt(28.9, 47.5, r"target model $P$", 7.2, BLUE, ha="left"); i_lock(29.5, 45.6, 0.55, BLUE); txt(30.7, 45.5, r"logits $\theta$ secret", 7.2, GRAY, ha="left")
arr((28.0, 50.6), (15.4, 50.6), c=YELE, lw=1.6); step(26.6, 50.6, 1, YELE); i_die(17.3, 52.4, 0.55); txt(18.4, 52.4, r"public noise $S$", 7.0, ha="left")
arr((15.4, 46.4), (28.0, 46.4), c=INK, lw=1.4); step(16.8, 46.4, 2, INK); txt(21.9, 44.9, r"draft tree", 7.0)
arr((30.2, 44.1), (30.2, 36.2), c=INK, lw=1.4); step(30.2, 42.5, 3, BLUE); txt(31.7, 41.7, "one target pass:", 7.0, ha="left"); txt(31.7, 39.9, r"draws $Y$, accepts", 7.0, ha="left"); txt(31.7, 38.1, r"drafts equal to $Y$", 7.0, ha="left")
rbox(28.0, 30.7, 14.0, 5.3, fc="white", ec=GRAY); i_user(29.9, 33.4, 0.85, GRAY); step(28.4, 35.7, 4, GRAY); txt(31.8, 34.3, "User", 8.0, w="bold", ha="left"); txt(31.8, 32.2, r"text $\sim P$, exact", 7.0, GRAY, ha="left"); i_check(40.6, 34.3, 0.8)
arr((4.8, 44.1), (4.8, 41.6), c=VERM, lw=1.0, ls=(0, (3, 2)), ms=7); txt(5.8, 42.8, "may be", 7.0, VERM, ha="left", it=True)
rbox(1.8, 36.5, 24.6, 4.9, fc="white", ec=VERM, lw=0.9); i_mask(3.6, 38.9, 0.85); txt(5.3, 39.9, "Malicious", 7.4, VERM, w="bold", ha="left"); txt(5.3, 37.9, r"sends anything $\rightarrow$ G1 integrity", 7.0, ha="left")
rbox(1.8, 30.7, 24.6, 4.9, fc="white", ec=VERM, lw=0.9); i_eye(3.7, 33.2, 0.7); txt(5.3, 34.1, "Curious", 7.4, VERM, w="bold", ha="left"); txt(5.3, 32.1, r"records $(S,Y)$ $\rightarrow$ G2 confidentiality", 7.0, ha="left")

# =============================== B: one round under SSG ===================================
panel(44.0, 29.0, 30.0, 27.8, "B", "One round under SSG")
rbox(45.2, 48.8, 27.6, 4.0, fc="white", ec=INK, lw=1.0); txt(59.0, 50.8, r"$Y=\arg\max_v\,(\,\theta_v+\alpha\,\log S_v+\alpha\,G_v)$", 8.2)
rbox(45.2, 43.5, 13.4, 4.3, fc=YELF, ec=YELE, lw=0.9); i_die(46.7, 45.7, 0.6); txt(48.0, 46.5, "public part", 7.4, w="bold", ha="left"); txt(48.0, 44.6, r"$\alpha\,\log S_v$, from seed", 7.0, ha="left")
rbox(59.4, 43.5, 13.4, 4.3, fc=GRAYF, ec=GRAY, lw=0.9); i_lock(60.8, 45.6, 0.6, GRAY); txt(62.1, 46.5, "private part", 7.4, w="bold", ha="left"); txt(62.1, 44.6, r"$\alpha\,G_v$, never sent", 7.0, ha="left")
# worked example: four tokens, stacked logits + public + private (illustrative values)
toks = ["the", "a", "an", "one"]; th = np.array([4.2, 3.3, 1.8, 1.1]); pub = np.array([0.5, 2.3, 0.9, 0.4]); prv = np.array([0.6, 0.5, 1.0, 0.7]); x0, bw, y0, sc = 46.4, 2.0, 32.1, 1.18
for i, t in enumerate(toks):
    xx = x0 + i * 3.0
    ax.add_patch(Rectangle((xx, y0), bw, th[i] * sc, fc=BLUE, ec="none", zorder=5)); ax.add_patch(Rectangle((xx, y0 + th[i] * sc), bw, pub[i] * sc, fc="#E3B93C", ec="none", zorder=5)); ax.add_patch(Rectangle((xx, y0 + (th[i] + pub[i]) * sc), bw, prv[i] * sc, fc="#B5B5B5", ec="none", zorder=5))
    txt(xx + bw / 2, y0 - 1.05, t, 7.0, it=True)
ax.plot([45.7, 58.1], [y0, y0], color=INK, lw=0.8, zorder=6); k = int(np.argmax(th + pub + prv)); xm = x0 + k * 3.0 + bw / 2; top = y0 + (th + pub + prv)[k] * sc
arr((xm + 3.2, top + 1.0), (xm + 0.9, top + 0.15), c=GREEN, lw=1.0, ms=7); txt(xm + 3.4, top + 1.3, r"$Y$", 7.6, GREEN, w="bold", ha="left")
txt(x0 + bw / 2, y0 + 2.4, r"$\theta_v$", 7.2, "white", z=8)
T0 = (61.4, 37.4); nodes = {"a": (64.6, 40.5), "b": (64.6, 37.4), "c": (64.6, 34.3), "d": (68.0, 41.8), "e": (68.0, 39.1), "f": (71.4, 40.4)}
for p, q in (("r", "a"), ("r", "b"), ("r", "c"), ("a", "d"), ("a", "e"), ("e", "f")):
    P0 = T0 if p == "r" else nodes[p]; on = (p, q) in (("r", "a"), ("a", "e"))
    ax.plot([P0[0], nodes[q][0]], [P0[1], nodes[q][1]], color=GREEN if on else LGRAY, lw=1.7 if on else 0.9, zorder=6)
node(*T0, fc=INK, r=0.6)
for kk, (cx, cy) in nodes.items(): node(cx, cy, fc=GREEN if kk in ("a", "e") else "white", ec=GREEN if kk in ("a", "e") else GRAY, r=0.72)
txt(66.4, 31.8, "draft tree:", 7.0); txt(66.4, 30.1, r"path equal to $Y$ accepted", 7.0, GREEN)

# =============================== C: four protocols ===================================
panel(74.8, 29.0, 24.6, 27.8, "C", "Four protocols")
cx1, cx2, cx3 = 87.0, 91.7, 96.5
for cx, lines in ((cx1, ("exact", "for any", "drafter")), (cx2, ("", "passes", "ceiling")), (cx3, ("", "price", r"$\kappa$"))):
    for j, s in enumerate(lines): txt(cx, 52.75 - 1.5 * j, s, 7.0, GRAY, w="bold")
txt(76.2, 49.75, "protocol", 7.0, GRAY, w="bold", ha="left")
ax.plot([75.9, 98.4], [48.6, 48.6], color=GRAY, lw=0.8, zorder=5)
rows = (("Standard test", "trusts the drafter", 0, 1, "drafter's\nchoice", VERM), ("Token match", "nothing shared", 1, 0, "1", GREEN), ("Token match", "all noise shared", 1, 1, r"$\infty$", VERM), (r"SSG$_\alpha$", "this work", 1, 1, r"$1/\alpha$", BLUE))
for j, (a, b, e, u, pr, c) in enumerate(rows):
    yc = 46.15 - 4.5 * j
    if j == 3: rbox(75.7, yc - 2.05, 22.9, 4.1, fc=BLUEF, ec=BLUE, lw=1.2, r=0.7, z=2)
    elif j: ax.plot([75.9, 98.4], [yc + 2.28, yc + 2.28], color="#D5D8DC", lw=0.6, zorder=4)
    txt(76.2, yc + 0.95, a, 7.6, BLUE if j == 3 else INK, w="bold", ha="left"); txt(76.2, yc - 0.95, b, 7.0, BLUE if j == 3 else GRAY, ha="left")
    for cx, ok in ((cx1, e), (cx2, u)): (i_check if ok else i_cross)(cx, yc, 1.25)
    if "\n" in pr:
        for q, s in enumerate(pr.split("\n")): txt(cx3, yc + 0.85 - 1.7 * q, s, 7.0, c)
    else: txt(cx3, yc, pr, 8.8, c, w="bold")

# =============================== D: price against acceptance ===================================
panel(0.6, 5.7, 48.6, 22.5, "D", "Accepting more has a price in every exact protocol")
X0, X1, Y0, Y1 = 5.4, 31.8, 10.0, 24.4; amin, amax, kmax = 0.40, 1.0, 300.0
fx = lambda a: X0 + (np.asarray(a) - amin) / (amax - amin) * (X1 - X0); fy = lambda k: Y0 + np.log(np.asarray(k)) / np.log(kmax) * (Y1 - Y0)
ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc="white", ec="none", zorder=1))
A, B = np.array(FR["bound"][0]), np.array(FR["bound"][1]); keep = B <= kmax; Ab = np.concatenate([[amin], A[keep], [A[keep][-1]]]); Bb = np.concatenate([[1.0], B[keep], [kmax]])
ax.add_patch(Polygon(np.column_stack([np.concatenate([fx(Ab), [X1, X1]]), np.concatenate([fy(Bb), [Y1, Y0]])]), closed=True, fc="#DDE1E6", ec="none", zorder=2))
ax.plot(fx(Ab[1:]), fy(Bb[1:]), color=INK, lw=1.1, zorder=4)
S = np.array(FR["standard"]); on = (S[0] >= amin) & (S[1] <= kmax); idx = np.where(on)[0]
ax.scatter(fx(S[0][idx]), fy(S[1][idx]), s=2.2, c="#E08A64", alpha=0.75, linewidths=0, zorder=3, rasterized=True)
G = np.array(FR["ssg"]); g_on = G[1] <= kmax; ax.plot(fx(G[0][g_on]), fy(G[1][g_on]), color=BLUE, lw=2.0, zorder=5)
for kap in (2, 5, 10):
    a_ = float(np.interp(np.log(kap), np.log(G[1]), G[0])); ax.add_patch(Circle((float(fx(a_)), float(fy(kap))), 0.52, fc=BLUE, ec="white", lw=0.7, zorder=7))
ax.plot([fx(FR["ceiling"])] * 2, [Y0, Y1], color=GREEN, lw=0.9, ls=(0, (3, 2)), zorder=4); ax.add_patch(Circle((float(fx(FR["ceiling"])), Y0), 0.62, fc=GREEN, ec="white", lw=0.7, zorder=8))
ax.plot([X0, X0, X1], [Y1, Y0, Y0], color=INK, lw=0.8, zorder=6)
for a_ in (0.4, 0.6, 0.8, 1.0): ax.plot([fx(a_)] * 2, [Y0, Y0 - 0.35], color=INK, lw=0.7, zorder=6); txt(float(fx(a_)), Y0 - 1.25, f"{a_:.1f}", 7.0)
for k_ in (1, 10, 100): ax.plot([X0, X0 - 0.35], [fy(k_)] * 2, color=INK, lw=0.7, zorder=6); txt(X0 - 0.6, float(fy(k_)), str(k_), 7.0, ha="right")
txt((X0 + X1) / 2, 7.0, "acceptance of one drafted token", 7.0); txt(2.1, (Y0 + Y1) / 2, r"price $\kappa$", 7.0, rot=90)
txt(float(fx(0.45)), 22.9, "ceiling", 7.0, GREEN); txt(float(fx(0.45)), 21.2, r"$\max P$", 7.0, GREEN)
txt(float(fx(0.665)), 21.6, "standard test,\nrandom drafters", 7.0, VERM, bg="white")
txt(float(fx(0.915)), 11.2, "no protocol", 7.0, GRAY, it=True)
arr((float(fx(0.625)), 14.0), (float(fx(0.785)), float(fy(2.35))), c=BLUE, lw=0.9, ms=6); txt(float(fx(0.595)), 14.7, r"SSG$_\alpha$", 7.6, BLUE, w="bold", bg="white")
chips = ((19.65, "Floor (Theorem 2)", r"$\kappa\geq g_P/(1-A^2)$", "every exact protocol", GRAY, "white"), (13.2, "Exact price (Theorem 4)", r"$\kappa=1/\alpha$", "for every pair of models", BLUE, BLUEF), (6.75, "Budget (Theorem 3)", r"$\mathbb{E}\,\Sigma\,g_i\leq\kappa\,(2+\ln N)$", "any drafter, any tree", GRAY, "white"))
for y, a, b, c, ec, fc in chips:
    rbox(33.3, y, 14.9, 5.55, fc=fc, ec=ec, lw=0.9); txt(40.75, y + 4.4, a, 7.0, ec, w="bold"); txt(40.75, y + 2.75, b, 7.6); txt(40.75, y + 1.0, c, 7.0, GRAY)

# =============================== E: measured ===================================
panel(50.0, 5.7, 49.4, 22.5, "E", "Measured: most of the gain at a bounded leak")
labs = ["1", "2", "5", r"$\infty$"]; cols = [GREEN, BLUE, BLUE, VERM]; num = lambda s: float(s.replace("{,}", ""))
gains = [0.0, float(VV["h12.p2.pct"]), float(VV["h12.p5.pct"]), 100.0]; adv = [1.0, num(VV["xr.qwen.er.ssg_0.5"]), num(VV["xr.qwen.er.ssg_0.2"]), num(VV["xr.qwen.er.gumbel"])]
for bx, vals, head, sub, scale, ticks in ((56.0, gains, "Speed", "full-sharing gain kept (%)", lambda v: v / 100, ((0, "0"), (50, "50"), (100, "100"))), (81.2, adv, "Leak", r"observer's advantage ($\times$)", lambda v: np.log(v) / np.log(1000), ((1, "1"), (10, "10"), (100, "100"), (1000, "1000")))):
    by, bh = 10.6, 9.6; ax.add_patch(Rectangle((bx - 0.9, by), 16.6, bh + 2.0, fc="white", ec="none", zorder=1))
    ax.add_patch(Rectangle((bx + 0.15 + 2 * 3.9, by), 3.6, bh + 2.0, fc="#D9E8F6", ec="none", zorder=2))
    txt(bx - 2.6, 23.9, head, 7.8, INK, w="bold", ha="left"); txt(bx + (1.6 if head == "Speed" else 1.0), 23.9, sub, 7.0, GRAY, ha="left")
    ax.plot([bx - 0.9, bx - 0.9, bx + 15.7], [by + bh + 2.0, by, by], color=INK, lw=0.8, zorder=6)
    for v_, s in ticks: ax.plot([bx - 1.25, bx - 0.9], [by + bh * scale(v_)] * 2, color=INK, lw=0.7, zorder=6); txt(bx - 1.5, by + bh * scale(v_), s, 7.0, ha="right")
    for i, v in enumerate(vals):
        xx = bx + 0.75 + i * 3.9; h_ = max(bh * float(scale(v)), 0.2); ax.add_patch(Rectangle((xx, by), 2.4, h_, fc=cols[i], ec="none", zorder=5)); txt(xx + 1.2, by - 1.1, labs[i], 7.4)
        txt(xx + 1.2, by + h_ + 0.85, ("0" if i == 0 else f"{v:.0f}") if head == "Speed" else (f"{v:.1f}" if 1 < v < 100 else f"{v:.0f}"), 7.4, cols[i], w="bold")
    txt(bx + 7.4, by - 3.1, r"price $\kappa$", 7.0)

# =============================== legend ===================================
ax.add_patch(FancyBboxPatch((0.6, 0.6), 98.8, 4.0, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=PANEL_EC, lw=0.9, zorder=0.5))
i_server(3.0, 2.65, 0.62, BLUE); txt(4.6, 2.6, "provider", 7.0, ha="left"); i_laptop(12.2, 2.55, 0.6, VERM); txt(14.0, 2.6, "untrusted drafter", 7.0, ha="left")
i_die(26.2, 2.6, 0.52); txt(27.3, 2.6, "public noise", 7.0, ha="left"); i_lock(36.6, 2.55, 0.52, GRAY); txt(37.7, 2.6, "private noise", 7.0, ha="left"); i_eye(47.6, 2.6, 0.52); txt(49.2, 2.6, "observer", 7.0, ha="left")
step(57.4, 2.6, 1, YELE); txt(58.7, 2.6, "step of a round", 7.0, ha="left"); arr((70.2, 2.6), (73.8, 2.6), c=INK, lw=1.3, ms=7); txt(74.4, 2.6, "message", 7.0, ha="left")
ax.plot([82.0, 85.4], [2.6, 2.6], color=GREEN, lw=1.8, zorder=6); txt(86.1, 2.6, "accepted draft", 7.0, ha="left")
fig.savefig(OUTPDF)
