import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
with (root/"dollar_sweep_53_starts.csv").open() as f:
    static=list(csv.DictReader(f))
with (root/"benchmark-common39.csv").open() as f:
    risk=[r for r in csv.DictReader(f) if r["deadline_minutes"]=="30"]
assert [int(r["full_book_count"]) for r in static]==[53,53,53,53,0]
x=np.arange(5)
labels=["$1k","$10k","$100k","$1M","$10M"]
fig,axs=plt.subplots(1,2,figsize=(10.8,4.6))
a,b=axs
a.bar(x,[float(r["median_concession_bp_when_full"] or "nan") for r in static],color="#087a76")
a.set_ylim(0,.52)
a.text(4,.13,"0 of 53\nfit the book",ha="center",va="center",color="#476174",fontsize=10)
a.set_title("Immediate sweep at the arrival book",loc="left",fontweight="bold")
a.set_ylabel("Median concession (bp)")
for policy,color,label in [("fastest_feasible","#315a8c","Fastest feasible"),("twap","#b3651e","Time-paced")]:
    vals=[float(r["common_30min_cvar95_bp"] or "nan") for r in risk if r["policy"]==policy]
    b.plot(x,vals,"-o",label=label,color=color,linewidth=2.4)
b.text(4,5,"No eligible\nstarts",ha="center",color="#476174",fontsize=10)
b.set_title("30-minute benchmark replay",loc="left",fontweight="bold")
b.set_ylabel("95% marked CVaR (bp)")
b.legend(frameon=False,loc="center left",bbox_to_anchor=(0,.58))
b.set_ylim(0,12.8)
for ax in axs:
    ax.set_xticks(x,labels)
    ax.set_xlim(-.5,4.55)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.25)
    ax.set_axisbelow(True)
fig.suptitle("SPY/BATS sizing sensitivity",x=.075,y=.98,ha="left",weight="bold",fontsize=17)
fig.text(.075,.043,"Assumes one share per reported unit. Static panel: 53 starts. CVaR panel: 39 matched starts across 6 dates.",fontsize=9,color="#476174")
fig.subplots_adjust(left=.075,right=.98,bottom=.17,top=.83,wspace=.31)
fig.savefig(root/"dollar_sizing.png",dpi=150)
