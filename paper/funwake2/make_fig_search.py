"""Illustrative single-cell (DEI-50) search dynamics for two engines.
NOT the deployment decision -- the deployed it21 comes from a 5-cell farm-balanced
portfolio (see the paper). No 'best/deployed' star (it invited a single-cell reading)."""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
runs=[("Claude","funwake2/state/explore_claude150/summary.json","C1"),
      ("Antigravity (Gemini 3)","funwake2/state/explore_antigravity150/summary.json","C0")]
fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
for ax,(name,path,col) in zip(axes,runs):
    d=json.load(open(os.path.join(ROOT,path))); traj=[t for t in d.get("trajectory",[]) if "pct" in t]
    x=np.arange(1,len(traj)+1); pct=np.array([t["pct"] for t in traj],float)
    feas=np.array([bool(t.get("feasible")) for t in traj])
    lo=-1.0; below=int((pct<lo).sum()); pc=np.clip(pct,lo,None)
    ax.scatter(x[feas],pc[feas],s=10,c=col,label="feasible",zorder=3)
    ax.scatter(x[~feas],pc[~feas],s=12,facecolors="none",edgecolors=col,linewidths=0.6,label="infeasible",zorder=2)
    best=-np.inf; bs=[]
    for p,f in zip(pct,feas):
        if f and p>best: best=p
        bs.append(best)
    bs=np.array(bs); bs[bs==-np.inf]=np.nan
    ax.plot(x,np.clip(bs,lo,None),color=col,lw=1.8,label="best-so-far (feasible)",zorder=4)
    ax.axhline(0.0,ls="--",color="k",lw=1,label="native reference",zorder=1)
    ax.set_title(f"{name}  ({len(traj)} attempts)"); ax.set_xlabel("search attempt (in-budget)")
    if below: ax.text(0.98,0.02,f"{below} below axis",transform=ax.transAxes,ha="right",va="bottom",fontsize=7,color="gray")
    ax.grid(alpha=0.25); ax.legend(fontsize=7,loc="lower right")
axes[0].set_ylabel("fitness: % AEP over native reference (single DEI-50 cell)")
axes[0].set_ylim(-1.05,None)
fig.suptitle("Illustrative single-cell (DEI-50) search dynamics for two engines "
             "--- NOT the deployment decision (it21 is selected on a 5-cell farm-balanced portfolio)",fontsize=9.5)
plt.tight_layout(); plt.savefig(os.path.join(ROOT,"paper/funwake2/fig_search.pdf"),dpi=150)
plt.savefig(os.path.join(ROOT,"results/fig_search.png"),dpi=130)
print("wrote fig_search (no star, reframed as single-cell dynamics)")
