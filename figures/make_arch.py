"""Fig. 1: overview in five panels, full IEEE text width, Times, Wong palette.

Learned from strong systems figures: titled panels with the title inside the frame,
a concrete worked example threaded through (four tokens, their logits and noise),
each component showing its exact equation, numbered steps, crisp card shadows,
small embedded plots, and a legend strip fixing the glyph and edge vocabulary.

A  One speculative step at the provider (worked example; bar values illustrative)
B  What one round reveals: one-sided constraints -> Theta(1/eps) vs Theta(1/eps^2); SSG keeps the private slope
C  Who sees the randomness: a passive view (V1), two views that control the noise (V2a, V2b), and the theorems for each
D  Defense against a passive observer: Stable-Split Gumbel, on the scalar frontier 1/(1-gamma) (Thms 1-2)
E  Case study: reimplementation of vLLM's seeded sampler (numbers: analysis/out/numbers.json)
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Circle, Polygon,
                                Ellipse, Wedge, Arc, Rectangle)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "Times"],
    "mathtext.fontset": "stix", "font.size": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
})

BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
YELF, YELE = "#FDF0C4", "#B8860B"
BLUEF, VERMF, GREENF = "#EAF2FA", "#FDEEE6", "#E6F5EF"
INK, GRAY, LGRAY = "#1A1A1A", "#5F5F5F", "#A0A0A0"
PANEL_FC, PANEL_EC, TITLE = "#F6F6F6", "#9C9C9C", "#6B6B6B"

W = 516 / 72.27
fig, ax = plt.subplots(figsize=(W, W * 0.60))
ax.set_position([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.set_aspect("equal"); ax.axis("off")


# ------------------------------ primitives ---------------------------------
def rbox(x, y, w, h, fc="white", ec=INK, lw=1.0, r=0.9, z=3, shadow=True, ls="-"):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.32, y - 0.32), w, h,
                     boxstyle=f"round,pad=0,rounding_size={r}", fc="#4A4A4A", ec="none",
                     alpha=0.55, zorder=z - 0.1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                 fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

def panel(x, y, w, h, title, extra=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
                 fc=PANEL_FC, ec=PANEL_EC, lw=1.1, zorder=0.5))
    t = ax.text(x + 0.9, y + h - 1.45, title, ha="left", va="center", fontsize=9.2,
                color=TITLE, zorder=7)
    return t

def txt(x, y, s, size=7.4, color=INK, w="normal", ha="center", va="center", it=False, z=7, rot=0):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, fontweight=w,
                   fontstyle="italic" if it else "normal", zorder=z, rotation=rot)

def arr(p, q, c=INK, lw=1.1, rad=0.0, ls="-", ms=8, z=6, conn=None, shrink=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c,
                 linestyle=ls, connectionstyle=conn or f"arc3,rad={rad}", zorder=z,
                 shrinkA=shrink, shrinkB=shrink, joinstyle="miter", capstyle="butt"))

def step(cx, cy, n, c=INK):
    ax.add_patch(Circle((cx, cy), 0.78, fc=c, ec="white", lw=0.6, zorder=9))
    txt(cx, cy - 0.03, str(n), size=7.0, color="white", w="bold", z=10)


# -------------------------------- icons ------------------------------------
def i_laptop(cx, cy, s=1.0, c=INK):
    ax.add_patch(FancyBboxPatch((cx - 1.0 * s, cy - 0.35 * s), 2.0 * s, 1.35 * s,
                 boxstyle=f"round,pad=0,rounding_size={0.15*s}", fc="white", ec=c, lw=0.9, zorder=8))
    ax.add_patch(Polygon([(cx - 1.3 * s, cy - 0.55 * s), (cx + 1.3 * s, cy - 0.55 * s),
                          (cx + 1.05 * s, cy - 0.35 * s), (cx - 1.05 * s, cy - 0.35 * s)],
                         closed=True, fc=c, ec=c, lw=0.6, zorder=8))

def i_server(cx, cy, s=1.0, c=INK):
    for k in range(3):
        yy = cy - 0.75 * s + k * 0.55 * s
        ax.add_patch(FancyBboxPatch((cx - 0.95 * s, yy), 1.9 * s, 0.42 * s,
                     boxstyle=f"round,pad=0,rounding_size={0.08*s}", fc="white", ec=c, lw=0.8, zorder=8))
        ax.add_patch(Circle((cx + 0.6 * s, yy + 0.21 * s), 0.08 * s, fc=c, ec="none", zorder=9))

def i_chip(cx, cy, s=1.0, c=INK):
    ax.add_patch(Rectangle((cx - 0.7 * s, cy - 0.7 * s), 1.4 * s, 1.4 * s, fc="white", ec=c, lw=0.9, zorder=8))
    ax.add_patch(Rectangle((cx - 0.35 * s, cy - 0.35 * s), 0.7 * s, 0.7 * s, fc=c, ec="none", zorder=9))
    for t in np.linspace(-0.45, 0.45, 3):
        for (x0, y0, x1, y1) in [(cx + t * s, cy + 0.7 * s, cx + t * s, cy + 1.0 * s),
                                 (cx + t * s, cy - 0.7 * s, cx + t * s, cy - 1.0 * s),
                                 (cx + 0.7 * s, cy + t * s, cx + 1.0 * s, cy + t * s),
                                 (cx - 0.7 * s, cy + t * s, cx - 1.0 * s, cy + t * s)]:
            ax.plot([x0, x1], [y0, y1], color=c, lw=0.7, zorder=8)

def i_lock(cx, cy, s=1.0, c=INK):
    ax.add_patch(Arc((cx, cy + 0.25 * s), 0.9 * s, 1.1 * s, theta1=0, theta2=180, color=c, lw=1.0, zorder=8))
    ax.add_patch(FancyBboxPatch((cx - 0.6 * s, cy - 0.6 * s), 1.2 * s, 0.9 * s,
                 boxstyle=f"round,pad=0,rounding_size={0.12*s}", fc=c, ec=c, zorder=9))

def i_die(cx, cy, s=1.0, c=YELE):
    ax.add_patch(FancyBboxPatch((cx - 0.75 * s, cy - 0.75 * s), 1.5 * s, 1.5 * s,
                 boxstyle=f"round,pad=0,rounding_size={0.25*s}", fc="white", ec=c, lw=1.0, zorder=8))
    for dx, dy in [(-0.35, 0.35), (0, 0), (0.35, -0.35)]:
        ax.add_patch(Circle((cx + dx * s, cy + dy * s), 0.12 * s, fc=c, ec="none", zorder=9))

def i_eye(cx, cy, s=1.0, c=VERM):
    ax.add_patch(Ellipse((cx, cy), 2.2 * s, 1.25 * s, fc="white", ec=c, lw=1.0, zorder=8))
    ax.add_patch(Circle((cx, cy), 0.5 * s, fc=c, ec="none", zorder=9))
    ax.add_patch(Circle((cx + 0.14 * s, cy + 0.14 * s), 0.14 * s, fc="white", ec="none", zorder=10))

def i_key(cx, cy, s=1.0, c=GREEN):
    ax.add_patch(Circle((cx - 0.55 * s, cy), 0.42 * s, fc="none", ec=c, lw=1.1, zorder=8))
    ax.plot([cx - 0.13 * s, cx + 0.85 * s], [cy, cy], color=c, lw=1.1, zorder=8, solid_capstyle="round")
    for xx in (0.5, 0.75):
        ax.plot([cx + xx * s, cx + xx * s], [cy, cy - 0.3 * s], color=c, lw=1.1, zorder=8)

def i_check(cx, cy, s=1.0, c=GREEN):
    ax.plot([cx - 0.45 * s, cx - 0.1 * s, cx + 0.5 * s], [cy, cy - 0.4 * s, cy + 0.45 * s],
            color=c, lw=1.4, zorder=9, solid_capstyle="round", solid_joinstyle="round")


# =============================== panel A ===================================
panel(0.8, 32.5, 39.4, 26.3, "A. One speculative step at the provider")
# left column: drafter, target, seed
rbox(2.0, 49.4, 12.2, 6.0, fc=VERMF, ec=VERM)
step(2.35, 55.05, 1, VERM)
i_laptop(4.0, 52.6, 0.8, VERM)
txt(5.9, 53.35, "Drafter", 7.8, w="bold", ha="left")
txt(5.9, 51.2, r"drafts $\tilde x\sim Q$", 7.1, GRAY, ha="left")

rbox(2.0, 42.2, 12.2, 6.0, fc="white", ec=BLUE)
i_server(4.0, 45.2, 0.85, BLUE)
txt(5.9, 46.15, "Target", 7.8, w="bold", ha="left")
txt(5.9, 44.0, r"logits $\theta$", 7.1, GRAY, ha="left")
i_lock(11.8, 44.05, 0.75, GRAY)

rbox(2.0, 35.0, 12.2, 6.0, fc=YELF, ec=YELE)
step(2.35, 40.65, 2, YELE)
i_die(4.0, 38.0, 0.85)
txt(5.9, 38.95, r"Seed $r$", 7.8, w="bold", ha="left")
txt(5.9, 36.8, r"noise $g=g(r)$", 7.1, GRAY, ha="left")

# coupling title and worked-example bar chart
step(16.4, 54.6, 3, BLUE)
txt(17.5, 54.6, r"Coupling  $Y=\arg\max_v\,(\theta_v+g_v)$", 7.8, ha="left")
theta = np.array([2.0, 1.5, 0.6, 0.3]); g = np.array([0.3, 1.2, 0.5, 0.9])
toks = ["the", "a", "an", "one"]; xs = [17.0, 19.8, 22.6, 25.4]; bw, base, sc = 1.9, 37.4, 4.4
ax.plot([15.8, 26.6], [base, base], color=INK, lw=0.8, zorder=4)
for i, (xc, th, gg) in enumerate(zip(xs, theta, g)):
    win = i == int(np.argmax(theta + g))
    ax.add_patch(Rectangle((xc - bw / 2, base), bw, th * sc, fc=BLUE, ec="none", zorder=4))
    ax.add_patch(Rectangle((xc - bw / 2, base + th * sc), bw, gg * sc, fc="#F2C14E", ec="none", zorder=4))
    if win:
        ax.add_patch(Rectangle((xc - bw / 2, base), bw, (th + gg) * sc, fc="none", ec=INK, lw=1.3, zorder=5))
        txt(xc, base + (th + gg) * sc + 0.85, "max", 7.0, INK, w="bold")
    txt(xc, base - 1.05, toks[i], 7.0, INK if win else GRAY, w="bold" if win else "normal")
# inline key
ax.add_patch(Rectangle((21.2, 45.5), 1.0, 0.8, fc=BLUE, ec="none", zorder=6)); txt(22.5, 45.9, r"$\theta$ secret", 7.0, ha="left")
ax.add_patch(Rectangle((21.2, 44.0), 1.0, 0.8, fc="#F2C14E", ec="none", zorder=6)); txt(22.5, 44.4, r"$g$ shared", 7.0, ha="left")
arr((14.2, 45.2), (15.9, 45.2), BLUE, lw=1.0, ms=7)
arr((14.2, 38.3), (15.9, 39.5), YELE, lw=1.0, ms=7)

# right column: emitted token, agreement
rbox(28.4, 43.0, 10.8, 7.6, fc="white", ec=BLUE, lw=1.2)
txt(33.8, 48.75, "emits $Y=$ “a”", 7.8, w="bold")
txt(33.8, 46.6, r"$Y\sim P$ (lossless)", 7.1, GRAY)
txt(33.8, 44.5, r"accept if $\tilde x=Y$", 7.1, GRAY)
rbox(28.4, 35.0, 10.8, 6.6, fc=BLUEF, ec=BLUE)
txt(33.8, 39.25, r"self-agreement $\gamma$", 7.4, w="bold")
txt(33.8, 37.1, "caps the gain", 7.1, GRAY)
arr((26.6, 48.4), (28.4, 48.4), INK, lw=1.0, ms=7)
arr((14.2, 52.9), (31.5, 50.6), VERM, lw=1.0, ms=7, conn="angle,angleA=0,angleB=90,rad=0.8")


# =============================== panel B ===================================
panel(43.0, 32.5, 27.3, 26.3, "B. What one round reveals")
step(44.6, 54.4, 4, VERM)
i_eye(46.9, 54.4, 0.75)
txt(48.5, 54.4, r"Observer sees $g$ and $Y$", 7.8, w="bold", ha="left")
rbox(44.3, 49.0, 24.7, 3.9, fc="white", ec=VERM, lw=1.1)
txt(56.65, 50.95, r"$\theta_Y-\theta_k\ \geq\ g_k-g_Y$   for every $k$", 8.0)
txt(56.65, 47.6, "exact one-sided constraints, every round", 7.0, GRAY, it=True)
# bracketing illustration
txt(49.8, 45.4, r"gap $\Delta$ bracketed", 7.0, GRAY)
xstar = 51.4
for k, (n, hw) in enumerate([("1", 3.4), ("4", 2.1), ("16", 1.15), ("64", 0.55)]):
    yy = 43.6 - k * 1.75
    lo, hi = xstar - hw * 0.9, xstar + hw * 1.1
    ax.plot([lo, hi], [yy, yy], color=VERM, lw=1.6, zorder=5, solid_capstyle="butt")
    ax.plot([lo, lo], [yy - 0.35, yy + 0.35], color=VERM, lw=1.0, zorder=5)
    ax.plot([hi, hi], [yy - 0.35, yy + 0.35], color=VERM, lw=1.0, zorder=5)
    txt(47.4, yy, rf"$n{{=}}{n}$", 7.0, GRAY, ha="right")
ax.plot([xstar, xstar], [37.0, 44.4], color=INK, lw=0.8, ls=(0, (1.5, 1.2)), zorder=4)
txt(xstar, 36.05, r"$\Delta$", 7.6)
# mini log-log rate plot
ox, oy = 57.9, 36.7
arr((ox, oy), (ox, 45.4), INK, lw=0.8, ms=6, shrink=0)
arr((ox, oy), (65.3, oy), INK, lw=0.8, ms=6, shrink=0)
# schematic for the best attacker: shared r has slope -1; SSG first follows it, then keeps the private slope -1/2 (Thm 3)
xs_ = np.linspace(0, 6.2, 200); full = 6.8 / 6.2; bend = 1 / (1 + np.exp((xs_ - 3.0) / 0.35))
ssg_drop = np.concatenate([[0], np.cumsum(full * (0.5 + 0.5 * bend[1:]) * np.diff(xs_))])
for (drop, c, lab, w_, dy) in [(full / 2 * xs_, LGRAY, "private", 1.3, 0.25), (full * xs_, VERM, r"shared $r$", 1.8, -0.15),
                               (ssg_drop, GREEN, r"SSG$_\alpha$", 1.3, 0.05)]:
    ax.plot(58.4 + xs_, 44.2 - drop, color=c, lw=w_, zorder=5, solid_capstyle="round")
    txt(64.9, 44.2 - drop[-1] + dy, lab, 7.0, c if c != LGRAY else GRAY, ha="left")
txt(61.3, 35.7, r"rounds $n$ (log)", 7.0, GRAY)
txt(57.1, 41.0, "error (log)", 7.0, GRAY, rot=90)
step(44.6, 33.85, 5, VERM)
txt(45.7, 33.85, r"gap to $\varepsilon$:  $\Theta(\varepsilon^{-1})$ rounds, not $\Theta(\varepsilon^{-2})$",
    7.4, VERM, w="bold", ha="left")


# =============================== panel C ===================================
panel(72.5, 32.5, 26.7, 26.3, "C. Who sees the randomness")
for y0, y1, lab in ((49.2, 54.2, "passive"), (36.4, 47.8, "controls the noise")):   # V2a and V2b are not ordered here
    ax.plot([75.7, 75.1, 75.1, 75.7], [y1, y1, y0, y0], color=GRAY, lw=1.0, zorder=6)
    txt(74.0, (y0 + y1) / 2, lab, 7.0, GRAY, rot=90)
views = [("V1", r"observes $r$", "provider draws the noise", "#F9D9C7", INK, GREEN, 1.4),
         ("V2a", r"chooses $r$", "drafter drives the coupling", "#F0A57E", INK, "#BDBDBD", 1.0),
         ("V2b", "sets the seed", "client-seeded sampling", VERM, "white", VERM, 1.4)]
for k, (tag, l1, l2, pfc, ptc, cec, clw) in enumerate(views):
    y0 = 49.0 - k * 6.4
    rbox(76.8, y0, 21.6, 5.4, fc="white", ec=cec, lw=clw)
    ax.add_patch(FancyBboxPatch((77.5, y0 + 1.6), 3.0, 2.2, boxstyle="round,pad=0,rounding_size=0.6",
                 fc=pfc, ec="none", zorder=6))
    txt(79.0, y0 + 2.7, tag, 7.2, ptc, w="bold")
    txt(81.2, y0 + 3.75, l1, 7.6, w="bold", ha="left")
    txt(81.2, y0 + 1.65, l2, 7.0, GRAY, ha="left")
txt(97.9, 52.75, "Thms. 1–3", 7.0, GREEN, w="bold", ha="right")
txt(97.9, 46.35, "Thm. 1 only", 7.0, GRAY, ha="right")
txt(97.9, 39.95, "Thm. 1 only", 7.0, GRAY, ha="right")
txt(85.85, 34.1, r"declared $\tilde Q\neq Q$: integrity broken (Prop. 1)", 7.0, GRAY, it=True)


# =============================== panel D ===================================
panel(0.8, 6.5, 48.2, 23.0, "D. Defense: Stable-Split Gumbel")
txt(27.6, 28.05, "against a passive observer (V1)", 7.6, GREEN, w="bold", ha="left")
rbox(2.2, 20.6, 31.2, 4.6, fc="white", ec=GREEN, lw=1.3)
txt(17.8, 22.9, r"$Y=\arg\max_v\,(\theta_v/\alpha+\log S_v+G'_v)$", 8.2)
rbox(2.2, 13.8, 15.2, 5.4, fc=YELF, ec=YELE)
i_die(3.9, 16.5, 0.8)
txt(5.5, 17.55, r"$\log S_v$  public", 7.6, w="bold", ha="left")
txt(5.5, 15.45, r"$\alpha$-stable, revealed", 7.0, GRAY, ha="left")
rbox(18.2, 13.8, 15.2, 5.4, fc="#EEEEEE", ec="#7F7F7F")
i_lock(19.9, 16.4, 0.75, GRAY)
txt(21.5, 17.55, r"$G'_v$  private", 7.6, w="bold", ha="left")
txt(21.5, 15.45, "Gumbel, kept secret", 7.0, GRAY, ha="left")
arr((9.8, 19.2), (9.8, 20.6), YELE, lw=1.0, ms=6, shrink=0)
arr((25.8, 19.2), (25.8, 20.6), "#7F7F7F", lw=1.0, ms=6, shrink=0)
# alpha dial
gc, gr = (6.1, 8.3), 3.2
ax.add_patch(Wedge(gc, gr, 0, 180, width=0.85, fc="#DDDDDD", ec="none", zorder=5))
ax.add_patch(Wedge(gc, gr, 180 - 0.2 * 180, 180, width=0.85, fc=GREEN, ec="none", zorder=6))
ang = np.radians(180 - 0.2 * 180)
ax.add_patch(FancyArrowPatch(gc, (gc[0] + 2.5 * np.cos(ang), gc[1] + 2.5 * np.sin(ang)),
             arrowstyle="-|>", mutation_scale=6, lw=1.2, color=INK, zorder=7))
ax.add_patch(Circle(gc, 0.3, fc=INK, ec="none", zorder=8))
txt(3.65, 7.4, "Gumbel", 7.0, GRAY); txt(9.0, 7.4, "private", 7.0, GRAY)
txt(gc[0], 12.4, r"$\alpha=0.2$", 7.2, w="bold")
txt(11.9, 11.3, r"keeps $95\%$ of the acceptance gain", 7.4, GREEN, w="bold", ha="left")
txt(11.9, 9.5, r"attacker cost $\times3.0$ ($\varepsilon{=}0.1$), $\times5.4$ ($0.05$)", 7.2, GREEN, w="bold", ha="left")
txt(11.9, 7.65, r"lossless for every $\alpha$: $Y\sim P$", 7.0, GRAY, it=True, ha="left")
# mini frontier plot
x0, x1, y0, y1 = 37.0, 47.6, 10.0, 24.5
gam = np.linspace(0, 5 / 6, 120); infl = 1 / (1 - gam)
cx_ = x0 + gam * (x1 - x0); cy_ = y0 + (infl - 1) / 5 * (y1 - y0)
poly = np.vstack([np.c_[cx_, cy_], [[x1, y1], [x1, y0], [x0, y0]]])
ax.add_patch(Polygon(poly, closed=True, fc="#E6E6E6", ec="none", zorder=3, linewidth=0))
ax.plot(cx_, cy_, color=INK, lw=1.3, zorder=5)
arr((x0, y0), (x0, y1 + 0.9), INK, lw=0.8, ms=6, shrink=0)
arr((x0, y0), (x1 + 0.7, y0), INK, lw=0.8, ms=6, shrink=0)
gs = 0.8; sx = x0 + gs * (x1 - x0); sy = y0 + (1 / (1 - gs) - 1) / 5 * (y1 - y0)
ax.add_patch(Circle((sx, sy), 0.55, fc=GREEN, ec="white", lw=0.8, zorder=7))
txt(44.6, 22.2, r"SSG$_{0.2}$", 7.2, GREEN, w="bold", ha="right")
txt(44.6, 20.8, "(Thm. 2)", 7.0, GREEN, ha="right")
txt(44.2, 24.6, r"$1/(1-\gamma)$", 7.2, ha="right")
txt(44.9, 11.4, "infeasible", 7.0, GRAY, it=True)
txt(42.3, 8.75, r"self-agreement $\gamma$", 7.0, GRAY)
txt(35.8, 17.2, "worst-direction inflation", 7.0, GRAY, rot=90)


# =============================== panel E ===================================
panel(50.5, 6.5, 48.7, 23.0, "E. Case study: vLLM’s seeded sampler, reimplemented")
rbox(51.8, 18.6, 11.0, 7.0, fc=VERMF, ec=VERM)
i_laptop(53.7, 22.2, 0.8, VERM)
txt(55.6, 23.3, "Client", 7.8, w="bold", ha="left")
txt(55.6, 21.0, r"sets seed $s$", 7.1, GRAY, ha="left")
rbox(66.8, 17.8, 31.0, 8.4, fc="white", ec=BLUE, lw=1.2)
i_chip(68.6, 24.0, 0.75, BLUE)
txt(70.3, 24.1, "Reimplemented sampler (GPU)", 7.8, w="bold", ha="left")
txt(70.3, 21.85, r"$u_v=\mathrm{murmur3}(s,\,\mathrm{pos},\,v)$", 7.4, ha="left")
txt(68.0, 19.55, r"$g_v=-\log(-\log(1-u_v))$,  $Y=\arg\max_v(\theta_v+g_v)$", 7.4, ha="left")
arr((62.8, 24.3), (66.8, 24.3), VERM, lw=1.0, ms=7)
txt(64.8, 25.25, r"$s$", 7.4, VERM)
arr((66.8, 20.3), (62.8, 20.3), BLUE, lw=1.0, ms=7)
txt(64.8, 19.35, r"$Y$", 7.4, BLUE)
# attacker, offline
rbox(51.8, 7.4, 22.4, 8.6, fc=VERMF, ec=VERM, lw=1.2)
i_chip(53.6, 13.9, 0.75, VERM)
txt(55.3, 14.3, "Same client, offline CPU", 7.6, w="bold", ha="left")
txt(55.3, 12.2, r"recomputes $u_v$ and $g_v$ from $s$", 7.0, GRAY, ha="left")
i_check(53.4, 10.1, 0.8, GREEN)
txt(54.5, 10.05, r"same $u_v$, bit for bit", 7.2, INK, w="bold", ha="left")
txt(54.5, 8.35, r"$6.55\times10^{6}$ rounds/model, 2 models", 7.0, GRAY, ha="left")
arr((55.0, 18.6), (55.0, 16.0), GRAY, lw=1.0, ls=(0, (1, 1.2)), ms=7, shrink=0.2)
txt(55.8, 17.3, r"knows $s$", 7.0, GRAY, ha="left")
rbox(77.0, 11.9, 20.8, 4.4, fc="white", ec=VERM, lw=1.3)
txt(87.4, 14.95, r"$>\!17\times$ fewer draws ($\varepsilon{=}0.05$)", 7.4, VERM, w="bold")
txt(87.4, 13.05, r"$1.9\times10^{3}$ vs $>3.3\times10^{4}$ (Qwen2.5)", 7.0, GRAY)
arr((74.2, 12.6), (77.0, 13.6), VERM, lw=2.0, ms=9, shrink=0.1)
rbox(77.0, 7.2, 20.8, 4.0, fc=GREENF, ec=GREEN, lw=1.1)
i_key(79.0, 9.2, 0.85)
txt(80.6, 9.95, "Remedy: keyed PRF", 7.4, GREEN, w="bold", ha="left")
txt(80.6, 8.3, "server secret; not evaluated", 7.0, GRAY, ha="left")


# ========================= inter-panel connections ========================
arr((40.2, 46.2), (43.0, 46.2), VERM, lw=2.2, ms=10, shrink=0)
txt(41.6, 47.9, r"$(r,Y)$", 7.0, VERM, w="bold").set_bbox(dict(fc="white", ec="none", pad=0.4))
arr((86.5, 32.5), (86.5, 29.5), VERM, lw=2.2, ms=10, shrink=0)
txt(87.3, 31.0, "case study", 7.0, VERM, it=True, ha="left")
arr((16.0, 29.5), (16.0, 32.5), GREEN, lw=1.5, ls=(0, (3, 1.6)), ms=9, shrink=0)
txt(16.8, 31.0, r"replaces $g$ in step 3", 7.0, GREEN, it=True, ha="left")


# =============================== legend ===================================
ax.add_patch(FancyBboxPatch((0.8, 0.5), 98.4, 4.8, boxstyle="round,pad=0,rounding_size=0.9",
             fc="white", ec=PANEL_EC, lw=1.0, zorder=0.5))
txt(2.0, 3.9, "Glyphs", 7.4, w="bold", ha="left")
gx = 8.6
def sw(fc, ec, label, x):
    ax.add_patch(FancyBboxPatch((x, 3.45), 1.6, 0.95, boxstyle="round,pad=0,rounding_size=0.2",
                 fc=fc, ec=ec, lw=0.9, zorder=6))
    t = txt(x + 2.1, 3.9, label, 7.0, ha="left"); return x + 2.1 + 0.6 * len(label) + 1.9
gx = sw("white", BLUE, "provider", gx)
gx = sw(VERMF, VERM, "untrusted party", gx)
gx = sw(YELF, YELE, "public randomness", gx)
i_lock(gx + 0.7, 3.85, 0.6, GRAY); txt(gx + 1.9, 3.9, "private randomness", 7.0, ha="left"); gx += 1.9 + 0.6 * 18 + 1.9
i_eye(gx + 0.8, 3.9, 0.6); txt(gx + 2.1, 3.9, "observer", 7.0, ha="left"); gx += 2.1 + 0.6 * 8 + 1.9
step(gx + 0.6, 3.9, 1, INK); txt(gx + 1.8, 3.9, "step order", 7.0, ha="left"); gx += 1.8 + 0.6 * 10 + 1.9
gx = sw(GREENF, GREEN, "defense (this work)", gx)

txt(2.0, 1.75, "Edges", 7.4, w="bold", ha="left")
ex = 8.6
def ed(c, lw, ls, label, x):
    ax.plot([x, x + 3.2], [1.75, 1.75], color=c, lw=lw, ls=ls, zorder=6, solid_capstyle="butt")
    txt(x + 3.8, 1.75, label, 7.0, ha="left"); return x + 3.8 + 0.6 * len(label) + 2.4
ex = ed(INK, 1.0, "-", "honest flow", ex)
ex = ed(VERM, 2.2, "-", "leakage path", ex)
ex = ed(GREEN, 1.5, (0, (3, 1.6)), "defense replaces the rule", ex)
ex = ed(GRAY, 1.0, (0, (1, 1.2)), "offline recomputation", ex)
txt(98.6, 1.75, "A and B: values illustrative", 7.0, GRAY, it=True, ha="right")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "fig/fig_arch.pdf"
    fig.savefig(out)
    print("wrote", out)
