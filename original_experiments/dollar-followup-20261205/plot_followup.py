"""Plot matched-cohort results for the SPY/BATS dollar-size replay."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

RESULTS = Path(__file__).resolve().parent / "comparison"
DEADLINES = [5, 10, 15, 30]
SIZE_LABELS = {500_000:"$500K", 750_000:"$750K", 1_000_000:"$1M", 1_250_000:"$1.25M"}
POLICIES = {
    "fastest_feasible":("Fastest feasible","#183548","-"),
    "twap":("Time-paced","#647385","--"),
    "power_no_slopes":("Power · base","#A24F28","-"),
    "power_slopes":("Power · slopes","#A24F28","--"),
    "power_slope_changes":("Power · slopes + changes","#A24F28",":"),
    "flex_no_slopes":("Monotone · base","#007B80","-"),
    "flex_slopes":("Monotone · slopes","#007B80","--"),
    "flex_slope_changes":("Monotone · slopes + changes","#007B80",":"),
}


def main():
    completed = pd.read_csv(RESULTS / "completion.csv").query("panel=='through_1250k_shared'")
    risk = pd.read_csv(RESULTS / "marked_risk.csv").query(
        "panel=='through_1250k_shared' and mark_cohort=='all_deadline_marks' and valuation=='own_deadline'"
    )
    n, = completed.cohort_starts.unique()
    n_mark, = risk.n_starts.unique()
    n_days, = risk.n_dates.unique()
    plt.rcParams.update({
        "font.size":12, "font.family":"DejaVu Sans", "axes.spines.top":False,
        "axes.spines.right":False, "axes.labelcolor":"#284558", "axes.edgecolor":"#BECAD1",
        "xtick.color":"#405D70", "ytick.color":"#405D70",
    })
    fig, axs=plt.subplots(2,len(SIZE_LABELS),figsize=(14,6.8),sharey="row")
    for col,(size,name) in enumerate(SIZE_LABELS.items()):
        for row,(frame,key) in enumerate(((completed,"completed"), (risk,"cvar95_bp"))):
            ax=axs[row,col]
            for policy, (_,color,style) in POLICIES.items():
                observations=frame[(frame.target_usd==size)&(frame.policy==policy)].set_index("deadline_min")
                assert set(observations.index)==set(DEADLINES)
                assert observations[key].notna().all()
                ax.plot(DEADLINES,observations.loc[DEADLINES,key],c=color,ls=style,
                        marker="o",markersize=4,lw=2.05,alpha=0.94)
            ax.set_xticks(DEADLINES)
            ax.grid(axis="y",alpha=.3)
            if row==0:
                ax.set_title(name,loc="left",weight="bold",color="#183548")
                ax.set_ylim(0,n+2)
            else:
                ax.set_xlabel("Deadline (min)")
    axs[0,0].set_ylabel(f"Completed out of {n}")
    axs[1,0].set_ylabel("95% CVaR (bp)")
    fig.suptitle("SPY purchasing on the same historical starts",x=.08,y=.955,ha="left",
                 fontsize=23,weight="bold",color="#183548")
    fig.text(.08,.89,f"Completion uses {n} shared starts. CVaR uses the same {n_mark} marked starts "
             f"on {n_days} equally weighted dates.",color="#405D70")
    handles=[Line2D([0],[0],label=name,color=color,ls=style,lw=2.4)
             for name,color,style in POLICIES.values()]
    fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.52,.045),fontsize=10.5)
    fig.text(.08,.028,"The $5M tier had two eligible starts and no qualified deadline marks. "
             "Its completion results appear in the companion tables.",color="#405D70",fontsize=10.5)
    fig.subplots_adjust(left=.08,right=.978,top=.82,bottom=.22,wspace=.18,hspace=.38)
    for suffix in ("png","pdf"):
        fig.savefig(RESULTS / f"matched_completion_and_cvar.{suffix}",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    main()

