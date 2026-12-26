"""Shared look of Figs. 2 and 3: the Times-like font of the text (TeX Gyre Termes), sizes and colors. The color of a price says how much of the noise is public: gray for none, deeper gold for more, red for all."""
import os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "texgyretermes" in f.lower(): fm.fontManager.addfont(f)
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    # plain-matplotlib stand-in for the styling helper, so that the script runs anywhere with the same look
    def apply_figure_style(sizes=(9, 8, 7), **k):
        b, m_, s_ = sizes
        plt.rcParams.update({"font.size": b, "axes.labelsize": b, "axes.titlesize": b, "legend.fontsize": m_, "xtick.labelsize": s_, "ytick.labelsize": s_, "axes.spines.top": False, "axes.spines.right": False,
                             "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 400})
INK, MUTE, HAIR, GRID = "#1F2933", "#5B6673", "#C9D1DA", "#EEF1F4"
PRICE = {"1": "#7B8794", "2": "#F2C661", "5": "#D9940F", "10": "#94600A", "inf": "#CF3F36"}          # marks
PTEXT = {"1": "#5B6673", "2": "#8A6100", "5": "#8A5B00", "10": "#6B4500", "inf": "#99241D"}           # text on white, at least 4.5:1
VIOL, VIOL_D, BLUE, BLUE_D = "#8F6BC1", "#5A3A8E", "#2F6FB7", "#1B4B85"
def setup(sizes=(8.4, 7.6, 7.2)):
    apply_figure_style(sizes=sizes)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Termes", "mathtext.it": "TeX Gyre Termes:italic", "mathtext.bf": "TeX Gyre Termes:bold", "mathtext.fallback": "stix",
                         "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.major.pad": 2, "ytick.major.pad": 2, "savefig.bbox": "standard",
                         "axes.edgecolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.labelcolor": INK, "text.color": INK, "axes.labelpad": 2.5})
    return plt
def letter(fig, x, y, s): fig.text(x, y, s, fontsize=9.4, fontweight="bold", ha="left", va="top", color=INK)
