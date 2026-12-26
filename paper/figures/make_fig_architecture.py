#!/usr/bin/env python3
"""Fig. 1: robust speculative decoding with Stable-Split Gumbel (SSG).

Three framed columns (untrusted drafter, provider, user), black hairlines, serif type as in the paper,
four numbered steps. All icons are drawn here from basic shapes.
usage: make_fig_architecture.py OUT.svg      (1 unit = 1 pt; rsvg-convert -f pdf gives the vector PDF)
"""
import math, re, sys

OUT = sys.argv[1]
W, H = 516.0, 214.0
F = "TeX Gyre Termes"
K = "#111111"; MUTE = "#555555"
BLU, BLU_E = "#DDE8F6", "#4A72B0"
YEL, YEL_E = "#FFF1C4", "#B8901C"
RED, RED_E, RED_T = "#FADCDA", "#C0392B", "#B0281C"
GRY, GRY_E = "#ECECEC", "#8A8A8A"
GRN = "#2E7D4F"
S = []
def add(s): S.append(s)
def f(v): return f"{v:.2f}".rstrip("0").rstrip(".")
def rect(x, y, w, h, fill="none", stroke=K, sw=0.8, r=0, dash=None):
    add(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{f(sw)}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
def line(pts, c=K, sw=0.8, dash=None):
    add('<polyline points="' + " ".join(f"{f(x)},{f(y)}" for x, y in pts) + f'" fill="none" stroke="{c}" stroke-width="{f(sw)}" stroke-linejoin="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
def text(x, y, s, size=8, c=K, w="normal", a="start", st="normal"):
    add(f'<text x="{f(x)}" y="{f(y)}" font-family="{F}" font-size="{f(size)}" font-weight="{w}" font-style="{st}" fill="{c}" text-anchor="{a}">{s}</text>')
def it(s): return f'<tspan font-style="italic">{s}</tspan>'
def head(x, y, ang, c=K, L=5.0):
    a, b = ang + 2.75, ang - 2.75
    add(f'<polygon points="{f(x)},{f(y)} {f(x + L*math.cos(a))},{f(y + L*math.sin(a))} {f(x + L*math.cos(b))},{f(y + L*math.sin(b))}" fill="{c}"/>')
def arrow(pts, c=K, sw=0.9, dash=None):
    (x0, y0), (x1, y1) = pts[-2], pts[-1]; ang = math.atan2(y1 - y0, x1 - x0)
    line([*pts[:-1], (x1 - 4.2 * math.cos(ang), y1 - 4.2 * math.sin(ang))], c, sw, dash); head(x1, y1, ang, c)
def curve(p0, c1, c2, p1, c=K, sw=0.9):
    add(f'<path d="M{f(p0[0])},{f(p0[1])} C{f(c1[0])},{f(c1[1])} {f(c2[0])},{f(c2[1])} {f(p1[0] - 4.2*math.cos(math.atan2(p1[1]-c2[1], p1[0]-c2[0])))},{f(p1[1] - 4.2*math.sin(math.atan2(p1[1]-c2[1], p1[0]-c2[0])))}" fill="none" stroke="{c}" stroke-width="{f(sw)}"/>')
    head(p1[0], p1[1], math.atan2(p1[1] - c2[1], p1[0] - c2[0]), c)
def num(cx, cy, n, r=5.4):
    add(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fill="{K}"/>'); text(cx, cy + 2.7, str(n), 7.6, "#FFFFFF", "bold", "middle")


# ---------------------------------------------------------------- icons: drawn here, flat colours with a thin dark outline
O_ = "#2B2F36"
def G(x, y, k): add(f'<g transform="translate({f(x)},{f(y)}) scale({f(k)})">')
def E(): add("</g>")
def P(d, fill="none", stroke=O_, sw=0.9, extra=""): add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{f(sw)}" stroke-linecap="round" stroke-linejoin="round" {extra}/>')
def R(x, y, w, h, fill, stroke=O_, sw=0.9, r=1.0): add(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{f(sw)}"/>')
def Cc(cx, cy, r, fill, stroke="none", sw=0.8): add(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{f(sw)}"/>')
def ic_rack(x, y, s):                      # server rack, 20 x 24 units
    G(x, y, s / 24); R(2, 0.5, 20, 23, "#5B6675", O_, 1.0, 2.2)
    for i in range(3):
        yy = 2.6 + i * 6.8; R(4, yy, 16, 5.4, "#E8EDF3", O_, 0.7, 0.9)
        for j in range(3): R(5.6 + j * 2.0, yy + 1.3, 1.0, 2.8, "#9AA6B4", "none", 0, 0.3)
        Cc(15.2, yy + 2.7, 0.95, "#38B36B"); Cc(17.8, yy + 2.7, 0.95, "#3D7DDB")
    E()
def ic_phone2(x, y, s):                    # smartphone with a small network on screen, 14 x 24 units
    G(x, y, s / 24); R(1, 0.5, 14, 23, "#3A4150", O_, 1.0, 2.6); R(2.6, 3, 10.8, 16.4, "#E7EEF8", "none", 0, 0.8)
    R(6, 1.4, 4, 0.9, "#8C96A5", "none", 0, 0.45); Cc(8, 21.3, 1.0, "#8C96A5")
    for (a, b) in (((5, 8), (8, 11)), ((5, 14), (8, 11)), ((8, 11), (11, 8)), ((8, 11), (11, 14))): P(f"M{a[0]},{a[1]} L{b[0]},{b[1]}", stroke="#7A8CA8", sw=0.6)
    for (cx, cy, c) in ((5, 8, "#4A72B0"), (5, 14, "#4A72B0"), (8, 11, "#C0392B"), (11, 8, "#4A72B0"), (11, 14, "#4A72B0")): Cc(cx, cy, 1.2, c)
    E()
def ic_hood(x, y, s):                      # hooded figure, 24 x 24 units
    G(x, y, s / 24)
    P("M1.5,23.5 C1.7,19.8 3.8,17.7 5.6,16.9 C4,14.7 3.5,12.4 3.7,10 C4.1,4.6 7.6,0.8 12,0.8 C16.4,0.8 19.9,4.6 20.3,10 C20.5,12.4 20,14.7 18.4,16.9 C20.2,17.7 22.3,19.8 22.5,23.5 Z", "#D2412F", O_, 1.0)
    P("M12,4.4 C15.4,4.4 17.4,7.3 17.4,11 C17.4,14.7 15,17.6 12,17.6 C9,17.6 6.6,14.7 6.6,11 C6.6,7.3 8.6,4.4 12,4.4 Z", "#33201E", "none")
    P("M8.2,10.2 L11,11.6 C10.4,12.9 8.5,12.6 8.2,10.2 Z", "#FFFFFF", "none"); P("M15.8,10.2 L13,11.6 C13.6,12.9 15.5,12.6 15.8,10.2 Z", "#FFFFFF", "none")
    P("M9,20.5 L12,23.5 L15,20.5", "none", "#F3B4AB", 0.8); E()
def ic_person(x, y, s, c="#3E9B5F"):      # user, 24 x 24 units
    G(x, y, s / 24); Cc(12, 6.6, 5.2, c, O_, 1.0); P("M2.4,23.4 C2.4,16.4 6.4,13.4 12,13.4 C17.6,13.4 21.6,16.4 21.6,23.4 Z", c, O_, 1.0)
    P("M9,16.2 L12,19.6 L15,16.2", "none", "#FFFFFF", 1.0); E()
def ic_die3(cx, cy, s):                    # isometric die centred at (cx, cy), about s wide
    G(cx, cy, s / 14)
    add(f'<polygon points="0,-7.4 6.6,-3.7 0,0 -6.6,-3.7" fill="#FFE9A6" stroke="{O_}" stroke-width="0.8" stroke-linejoin="round"/>')
    add(f'<polygon points="-6.6,-3.7 0,0 0,7.4 -6.6,3.7" fill="#F4C443" stroke="{O_}" stroke-width="0.8" stroke-linejoin="round"/>')
    add(f'<polygon points="6.6,-3.7 0,0 0,7.4 6.6,3.7" fill="#DDA21A" stroke="{O_}" stroke-width="0.8" stroke-linejoin="round"/>')
    add(f'<ellipse cx="0" cy="-3.7" rx="1.3" ry="0.8" fill="{O_}"/>')
    for px_, py_ in ((-4.6, -0.2), (-2.0, 3.8)): add(f'<ellipse cx="{px_}" cy="{py_}" rx="0.8" ry="1.1" fill="{O_}"/>')
    for px_, py_ in ((1.8, -0.4), (3.3, 0.8), (4.9, 2.0)): add(f'<ellipse cx="{px_}" cy="{py_}" rx="0.75" ry="1.05" fill="{O_}"/>')
    E()
def ic_padlock(cx, cy, s):                 # padlock centred at (cx, cy), about s high
    G(cx, cy, s / 14); P("M-3.4,-1 V-3.6 A3.4,3.4 0 0 1 3.4,-3.6 V-1", "none", "#7C8794", 2.0); P("M-3.4,-1 V-3.6 A3.4,3.4 0 0 1 3.4,-3.6 V-1", "none", O_, 0.5)
    R(-5.2, -1.4, 10.4, 8.4, "#F2B92B", O_, 0.9, 1.6); Cc(0, 1.9, 1.3, O_); R(-0.55, 2.2, 1.1, 2.6, O_, "none", 0, 0.4); E()
def ic_shield2(x, y, s):                   # shield with a check, 24 x 24 units
    G(x, y, s / 24); P("M12,1 L21.4,4.6 V11.2 C21.4,17.4 17.4,21.4 12,23.4 C6.6,21.4 2.6,17.4 2.6,11.2 V4.6 Z", "#3E9B5F", O_, 1.0)
    P("M12,1 L12,23.4 C6.6,21.4 2.6,17.4 2.6,11.2 V4.6 Z", "#56B077", "none", 0); P("M7.4,12.2 L10.7,15.5 L16.8,8.8", "none", "#FFFFFF", 2.4); E()
def ic_net(x, y, s, c):                    # small neural network, 24 x 16 units
    G(x, y, s / 24); L = [[(2, 4), (2, 12)], [(12, 2), (12, 8), (12, 14)], [(22, 5), (22, 11)]]
    for a_, b_ in zip(L, L[1:]):
        for p_ in a_:
            for q_ in b_: P(f"M{p_[0]},{p_[1]} L{q_[0]},{q_[1]}", stroke="#9AA6B4", sw=0.7)
    for col in L:
        for p_ in col: Cc(p_[0], p_[1], 1.9, c, O_, 0.6)
    E()
def ic_doc(x, y, s):                       # prompt document, 18 x 24 units
    G(x, y, s / 24); P("M2,0.8 H12 L17,5.8 V23.2 H2 Z", "#FFFFFF", O_, 1.0); P("M12,0.8 V5.8 H17", "#E4E8EE", O_, 0.9)
    for i in range(4): P(f"M5,{10 + i * 3.4} H{14 - (i == 3) * 4}", stroke="#7C8794", sw=1.0)
    E()

def box(x, y, w, h, fill, edge, title=None, tc=K, size=8.2):
    rect(x, y, w, h, fill, edge, 0.8, 2.5)
    if title: text(x + w / 2, y + 10.5, title, size, tc, "bold", "middle")
def chip(x, y, s, fill, edge, w=None, c=K):
    w = w or len(s) * 3.6 + 7; rect(x, y, w, 10.5, fill, edge, 0.7, 1.5); text(x + w / 2, y + 7.6, s, 7.4, c, "normal", "middle"); return w

rect(0, 0, W, H, "#FFFFFF", "none", 0)
A, B, C = (4, 178), (212, 160), (402, 110)       # (x, width) of the three columns
TOP, BOT = 4, 210
for x, w in (A, B, C): rect(x, TOP, w, BOT - TOP, "none", K, 1.0)

# ================================================================ column A: the untrusted drafter
x0 = A[0]
ic_hood(x0 + 8, TOP + 2.5, 17); text(x0 + 28, TOP + 16, "Untrusted Drafter", 10.5, K, "bold")
# edge device and its pipeline (top-down)
rect(x0 + 6, 30, 82, 134, "none", K, 0.8)
ic_phone2(x0 + 10, 33, 13); text(x0 + 24, 43, "Edge Device", 8.6, K, "bold")
bx, bw = x0 + 12, 70
box(bx, 50, bw, 34, GRY, GRY_E); ic_net(bx + 2.5, 56.5, 10, "#6E5AA8"); text(bx + bw / 2 + 7.5, 61.5, "Small Model " + it("q"), 8, K, "bold", "middle")
text(bx + bw / 2, 71.5, "Qwen2.5-0.5B, 1.5B", 7.2, MUTE, "normal", "middle"); text(bx + bw / 2, 80, "OLMo-2-1B", 7.2, MUTE, "normal", "middle")
box(bx, 94, bw, 26, "#FFFFFF", K); text(bx + bw / 2, 104.5, "Guess Next Tokens", 8, K, "bold", "middle"); text(bx + bw / 2, 114.5, "from " + it("q") + " and " + it("S"), 7.4, MUTE, "normal", "middle")
box(bx, 130, bw, 26, "#FFFFFF", K); text(bx + bw / 2, 146, "Build Draft Tree", 8, K, "bold", "middle")
arrow([(bx + bw / 2, 84), (bx + bw / 2, 94)]); arrow([(bx + bw / 2, 120), (bx + bw / 2, 130)])
# what the drafter receives and sends
rect(x0 + 94, 30, 78, 134, "none", K, 0.8, dash="3,2")
px, pw = x0 + 98, 70
box(px, 35, pw, 34, YEL, YEL_E); ic_die3(px + 10, 43.5, 11); text(px + 18, 46, "Public Part " + it("S"), 8, K, "bold")
text(px + pw / 2, 56.5, "one per position,", 7.4, MUTE, "normal", "middle"); text(px + pw / 2, 65, "used once", 7.4, MUTE, "normal", "middle")
box(px, 98, pw, 61, BLU, BLU_E, "Draft Tree")
rx, ry = px + 9, 136; add(f'<circle cx="{f(rx)}" cy="{f(ry)}" r="1.8" fill="{K}"/>')
for (yy, s_) in ((ry - 7, "cat"), (ry + 7, "dog")):
    line([(rx + 1.8, ry), (rx + 7, yy), (rx + 9, yy)], K, 0.6); chip(rx + 9, yy - 5.25, s_, "#FFFFFF", BLU_E, 17)
for (y0_, yy, s_) in ((ry - 7, ry - 18, "sat"), (ry - 7, ry - 5, "ran"), (ry + 7, ry + 12, "is")):
    line([(rx + 26, y0_), (rx + 31, yy), (rx + 33, yy)], K, 0.6); chip(rx + 33, yy - 5.25, s_, "#FFFFFF", BLU_E, 17)
ic_shield2(px + 2, 74, 13); text(px + 17, 81, "Leak per token:", 7.4, GRN, "bold"); text(px + 17, 90.5, it("κ") + " = 1/" + it("α") + " samples", 7.4, GRN)
arrow([(px, 52), (x0 + 91, 52), (x0 + 91, 107), (bx + bw, 107)])            # S feeds the guess
arrow([(bx + bw, 143), (px, 143)])                                          # the tree goes out
rect(x0 + 6, 168, 166, 15, RED, RED_E, 0.8, 2.5)
text(x0 + 89, 178.6, '<tspan fill="%s" font-weight="bold">Malicious</tspan> (any tree) or <tspan fill="%s" font-weight="bold">curious</tspan> (records all)' % (RED_T, RED_T), 7.6, K, "normal", "middle")
num(x0 + 12, 197, 2); text(x0 + 21, 200, "Draft: a tree of at most " + it("N") + " nodes per round", 8, K, "bold")

# ================================================================ column B: the provider
x1 = B[0]
ic_rack(x1 + 7, TOP + 2.5, 17); text(x1 + 27, TOP + 16, "Provider", 10.5, K, "bold"); text(x1 + 70, TOP + 16, "(trusted)", 9, MUTE)
qx, qw = x1 + 8, B[1] - 16
box(qx, 30, qw, 44, "#FFFFFF", K, "Stable-Split Sampling Noise")
rect(qx + 6, 44, 64, 16, YEL, YEL_E, 0.8, 1.5); ic_die3(qx + 15, 52, 11); text(qx + 24, 55, "public " + it("S"), 8, K, "bold")
rect(qx + 76, 44, 62, 16, GRY, GRY_E, 0.8, 1.5); ic_padlock(qx + 85, 52, 11); text(qx + 94, 55, "private " + it("G"), 8, K, "bold")
text(qx + qw / 2, 69.5, it("α") + " log " + it("S") + " + " + it("αG") + " is the Gumbel noise", 7.4, MUTE, "normal", "middle")
box(qx, 84, qw, 34, GRY, GRY_E); ic_net(qx + 22, 89, 15, BLU_E); text(qx + qw / 2 + 2, 95.5, "Target LLM " + it("θ"), 8.2, K, "bold", "middle"); ic_padlock(qx + qw - 26, 92.5, 10)
text(qx + qw / 2, 106, "Qwen2.5-7B, OLMo-2-7B", 7.2, MUTE, "normal", "middle"); text(qx + qw / 2, 114.5, "logits stay secret", 7.2, MUTE, "normal", "middle")
box(qx, 130, qw, 46, BLU, BLU_E, "Sample, then Match")
xx = qx + 18
for s_, ok in (("cat", 1), ("sat", 1), ("on", 0)):
    w_ = chip(xx, 146, s_, "#FFFFFF" if ok else BLU_E, BLU_E, 22, K if ok else "#FFFFFF")
    xx += w_ + 4
text(xx + 2, 154, "…", 8, K)
text(qx + qw / 2, 168, "drafts kept while they match", 7.2, MUTE, "normal", "middle")
arrow([(x1 + B[1] / 2, 74), (x1 + B[1] / 2, 84)]); arrow([(x1 + B[1] / 2, 118), (x1 + B[1] / 2, 130)])
num(x1 + 12, 186, 1); text(x1 + 21, 189, "Share: prompt and one seed of " + it("S"), 8, K, "bold")
num(x1 + 12, 199.5, 3); text(x1 + 21, 202.5, "Sample, then match: one target pass", 8, K, "bold")

# ================================================================ column C: the user
x2 = C[0]
ic_person(x2 + 8, TOP + 3, 16); text(x2 + 26, TOP + 16, "User", 10.5, K, "bold")
rect(x2 + 6, 30, C[1] - 12, 146, "none", K, 0.8, dash="3,2")
ux, uw = x2 + 10, C[1] - 20
box(ux, 35, uw, 40, GRY, GRY_E); ic_doc(ux + 22, 37.2, 10.5); text(ux + uw / 2 + 6, 45.5, "Prompt", 8.2, K, "bold", "middle"); text(ux + uw / 2, 55, "“Write a short", 7.6, K, "normal", "middle", "italic"); text(ux + uw / 2, 65, "story.”", 7.6, K, "normal", "middle", "italic")
ic_shield2(ux + uw / 2 - 8.5, 82, 17)
for i, s_ in enumerate(("Same distribution", "as the target, for", "any drafter")): text(ux + uw / 2, 108 + i * 8.8, s_, 7.4, GRN, "bold" if i == 0 else "normal", "middle")
box(ux, 136, uw, 36, BLU, BLU_E, "Returned Text")
xx = ux + 6
for s_ in ("cat", "sat", "on"): xx += chip(xx, 152, s_, "#FFFFFF", BLU_E, 20) + 3
text(xx + 1, 160, "…", 8, K)
num(x2 + 12, 193, 4); text(x2 + 21, 196, "Return: new tokens", 8, K, "bold")

# ================================================================ between the columns
ax_ = (A[0] + A[1] + B[0]) / 2
arrow([(qx + 6, 52), (px + pw, 52)])                                      # (1) S to the drafter
num(ax_, 52, 1, 4.6)
curve((px + pw, 128), (ax_ + 2, 128), (ax_ - 2, 153), (qx, 153))          # (2) tree to the provider
num(ax_, 140.5, 2, 4.6)
cx_ = (B[0] + B[1] + C[0]) / 2
arrow([(ux, 55), (cx_, 55), (cx_, 101), (qx + qw, 101)])                  # prompt to the provider
text(cx_, 50.5, "prompt", 7.2, MUTE, "normal", "middle", "italic")
arrow([(qx + qw, 153), (ux, 153)])                                       # (4) text to the user
num(cx_, 153, 4, 4.6)
arrow([(qx, 169), (A[0] + A[1], 169)])                                    # (4) the new tokens go back to the drafter
num(ax_, 169, 4, 4.6)

open(OUT, "w", encoding="utf-8").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}">' + "".join(S) + "</svg>")
print("written", OUT)
