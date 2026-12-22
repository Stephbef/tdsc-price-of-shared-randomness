import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":8,"axes.labelsize":8,"legend.fontsize":7,"xtick.labelsize":7,
                     "ytick.labelsize":7,"axes.linewidth":0.6,"lines.linewidth":1.1,
                     "figure.dpi":300,"savefig.dpi":300,"font.family":"serif",
                     "mathtext.fontset":"dejavuserif","axes.grid":True,"grid.alpha":0.25,
                     "grid.linewidth":0.4,"legend.frameon":False})
C = {"private":"#2b2b2b","gumbel":"#c0392b","ssg":"#1f6fb2","ts":"#7f8c8d","seeded":"#c0392b"}
curves=json.load(open("fig/curves.json")); ret=json.load(open("fig/e6a_retained.json"))

# ---------- Fig. 2 : the frontier, measured ----------
fig,ax=plt.subplots(figsize=(3.4,2.5))
a=np.array([p[0] for p in ret["d1"]])
for d,mk,lab in [("d1","o","Drafter 0.5B"),("d2","s","Drafter 1.5B")]:
    m=np.array([p[1] for p in ret[d]]); lo=np.array([p[2] for p in ret[d]]); hi=np.array([p[3] for p in ret[d]])
    ax.errorbar(1/a, m, yerr=[m-lo,hi-m], fmt=mk, ms=3.4, capsize=1.6, lw=0.9,
                color=C["ssg"] if d=="d1" else "#4a90c2", label=f"SSG, {lab}")
ax.plot(1/a, 1-a, "--", color=C["ts"], label=r"Time-sharing, $\lambda=1-\alpha$")
ax.axhline(1.0, color=C["gumbel"], lw=0.8, ls=":")
ax.text(1.25, 1.012, "Gumbel (full leakage)", color=C["gumbel"], fontsize=7)
ax.set_xscale("log"); ax.set_xticks([2,5,10,20,50]); ax.set_xticklabels(["2","5","10","20","50"])
from matplotlib.ticker import NullFormatter, NullLocator; ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r"Leakage inflation $1/(1-\gamma)=1/\alpha$ (Fisher, theory)")
ax.set_ylabel("Fraction of Gumbel's\nacceptance gain retained")
ax.set_ylim(0.45,1.08); ax.legend(loc="lower right")
fig.tight_layout(pad=0.3); fig.savefig("fig/fig_frontier.pdf"); plt.close(fig)

# ---------- Fig. 3 : extraction rates under each strategy ----------
ck=np.array(curves["E6b"]["ck"],dtype=float); cu=curves["E6b"]["curves"]
fig,ax=plt.subplots(figsize=(3.4,2.6))
def arr(k): 
    v=np.array([np.nan if x is None else x for x in cu[k]],dtype=float); return v
sty=[("gumbel",C["gumbel"],"-","Gumbel (public noise)"),
     ("ts_0.8",C["ts"],"-.",r"Time-sharing $\lambda=0.8$"),
     ("ssg_0.2",C["ssg"],"-",r"SSG $\alpha=0.2$"),
     ("ssg_0.05","#7fb3d5","-",r"SSG $\alpha=0.05$"),
     ("private_mle",C["private"],"--","Private noise")]
for k,c,ls,lab in sty:
    v=arr(k); g=np.isfinite(v)&(v>0)
    ax.plot(ck[g],v[g],ls,color=c,label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Rounds observed at one context"); ax.set_ylabel(r"Median $|\hat\Delta-\Delta|$ (logit gap)")
ax.legend(loc="lower left"); fig.tight_layout(pad=0.3); fig.savefig("fig/fig_rates.pdf"); plt.close(fig)

# ---------- Fig. 4 : the deployed sampler, seed known vs unknown ----------
fig,ax=plt.subplots(figsize=(3.4,2.5))
ck8=np.array(curves["E8"]["ck"],dtype=float)
for tag,c,ls in [("qwen",C["seeded"],"-"),("olmo","#1f6fb2","-")]:
    s=np.array([np.nan if x is None else x for x in curves["E8"][tag]["seeded"]],dtype=float)
    p=np.array([np.nan if x is None else x for x in curves["E8"][tag]["private"]],dtype=float)
    g=np.isfinite(s)&(s>0); ax.plot(ck8[g],s[g],ls,color=c,label=f"{'Qwen2.5-7B' if tag=='qwen' else 'OLMo-2-7B'}, seed known")
    g=np.isfinite(p)&(p>0); ax.plot(ck8[g],p[g],"--",color=c,alpha=0.75,label=f"{'Qwen2.5-7B' if tag=='qwen' else 'OLMo-2-7B'}, seed unknown")
ax.axhline(0.05,color="#555",lw=0.7,ls=":"); ax.text(40,0.056,r"$\varepsilon=0.05$",fontsize=7,color="#555")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Queries at one context"); ax.set_ylabel(r"Median $|\hat\Delta-\Delta|$ (logit gap)")
ax.legend(loc="lower left",ncol=1); fig.tight_layout(pad=0.3); fig.savefig("fig/fig_deployed.pdf"); plt.close(fig)
print("figures written")
