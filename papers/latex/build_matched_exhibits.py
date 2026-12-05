"""Build the matched-start paper exhibits from the frozen acquisition replay."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from math import fsum, isclose

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "figures"
CUTS = (5, 10, 15, 30)
TIERS = ((500000,r"\$500K"), (750000,r"\$750K"), (1250000,r"\$1.25M"), (1000000,r"\$1M"))
POLICIES = {
    "fastest_feasible": ("Fastest feasible", "#17394E", "-"),
    "twap": ("Time-paced", "#657486", "--"),
    "power_no_slopes": ("Power, base", "#9A4C25", "-"),
    "power_slopes": ("Power, slopes", "#9A4C25", "--"),
    "power_slope_changes": ("Power, slopes + changes", "#9A4C25", ":"),
    "flex_no_slopes": ("Monotone, base", "#00787F", "-"),
    "flex_slopes": ("Monotone, slopes", "#00787F", "--"),
    "flex_slope_changes": ("Monotone, slopes + changes", "#00787F", ":"),
}
INK = "#17394E"
MUTED = "#475F70"


def load(name):
    with (DATA/name).open(newline="") as f:
        return list(csv.DictReader(f))


def matched_matrix():
    records = load("followup_completion_and_cvar.csv")
    grid = {}
    for row in records:
        if row["panel"] != "through_1250k_shared":
            continue
        key = (int(row["target_usd"]), int(row["deadline_min"]), row["policy"])
        assert key not in grid and (row["cohort_starts"],row["n_starts"],row["n_dates"]) == ("47","35","5")
        grid[key] = (int(row["completed_on_same_marked_starts"]),float(row["cvar95_bp"]))
    exact = [r for r in records if r["panel"]=="all_targets_shared" and r["target_usd"] in {"500000","750000","1250000","5000000"}]
    assert len(exact)==128
    assert all((r["cohort_starts"],r["completed"],r["n_starts"],r["cvar95_bp"])==("2","0","0","") for r in exact)
    assert len(grid)==128
    for size in (500000,750000,1250000):
        for cutoff in CUTS:
            results = {policy:grid[size,cutoff,policy] for policy in POLICIES}
            assert max(results,key=lambda k:results[k][0])=="fastest_feasible"
            expected="flex_slopes" if (size,cutoff)==(750000,15) else "fastest_feasible"
            assert min(results,key=lambda k:results[k][1])==expected
    return grid


def exception_figure(grid):
    ids = ("fastest_feasible","flex_slopes","flex_no_slopes")
    labels = ("Fastest feasible","Monotone + slopes","Monotone, base")
    vals = [grid[750000,15,policy] for policy in ids]
    assert [x[0] for x in vals]==[33,23,21]
    colors = (INK, "#00787F", "#758694")
    fig,axs=plt.subplots(1,2,figsize=(8.1,2.35),gridspec_kw={"width_ratios":[1.12,1]})
    for i,((done,risk),color) in enumerate(zip(vals,colors,strict=True)):
        axs[0].barh(i,done,color=color,height=.43)
        axs[0].text(done+.7,i,str(done),color=color,va="center",weight="bold")
        axs[1].plot(risk,i,"o",ms=6.5,color=color)
        axs[1].text(risk+.010,i,f"{risk:.3f}",color=color,va="center",weight="bold")
    for ax in axs:
        ax.set_ylim(2.63,-.67)
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",color="#DEE6EA",lw=.7)
        ax.set_axisbelow(True)
    axs[0].set_yticks(range(3),labels)
    axs[0].set_xlim(0,38)
    axs[0].set_xticks((0,10,20,30,35))
    axs[0].set_title("Completed out of 35",loc="left",weight="bold",color=INK)
    axs[1].set_yticks([])
    axs[1].set_xlim(6.79,7.145)
    axs[1].set_xticks((6.8,6.9,7.0,7.1))
    axs[1].set_title("95% CVaR (bp)",loc="left",weight="bold",color=INK)
    fig.subplots_adjust(left=.20,right=.985,top=.82,bottom=.16,wspace=.27)
    fig.savefig(OUT/"matched_750k_exception.pdf")
    plt.close(fig)


def all_deadline_figure(grid):
    fig,axs=plt.subplots(2,4,figsize=(13.5,6.55),sharey="row")
    for col,(size,label) in enumerate(TIERS):
        for i in (0,1):
            ax=axs[i,col]
            for p,(_,color,style) in POLICIES.items():
                ax.plot(CUTS,[grid[size,m,p][i] for m in CUTS],c=color,ls=style,lw=2,marker=".",ms=6)
            ax.set_xticks(CUTS)
            ax.grid(axis="y",color="#DEE6EA",lw=.7)
            if i==0:
                ax.set_ylim(0,36)
                ax.yaxis.set_major_locator(MultipleLocator(10))
                ax.set_title(label.replace("\\","")+(" reference" if size==1000000 else ""),loc="left",weight="bold",color=INK)
            else:
                ax.set_xlabel("Deadline (min)")
                ax.yaxis.set_major_locator(MultipleLocator(2))
    axs[0,0].set_ylabel("Completed out of 35")
    axs[1,0].set_ylabel("95% CVaR (bp)")
    fig.legend(handles=[Line2D([0],[0],label=name,color=color,ls=style,lw=2) for name,color,style in POLICIES.values()],
               loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.53,.006))
    fig.subplots_adjust(left=.077,right=.985,top=.91,bottom=.20,wspace=.22,hspace=.43)
    fig.savefig(OUT/"matched_35_across_deadlines.pdf")
    plt.close(fig)


def write_tex_rows(grid):
    for size,_ in TIERS:
        lines=[]
        for policy,(label,_,_) in POLICIES.items():
            cells=[]
            for cutoff in CUTS:
                completed,risk=grid[size,cutoff,policy]
                cell=f"{completed} / {risk:.3f}"
                if (size,cutoff,policy)==(750000,15,"flex_slopes"):
                    cell=r"\textbf{"+cell+"}"
                cells.append(cell)
            lines.append(" & ".join([label,*cells])+r" \\")
        (DATA/f"matched_{size}_rows.tex").write_text("\n".join([*lines,r"\bottomrule"])+"\n")


def date_drop(cohort_file, cases_file):
    members = {r["program_id"]:r["date"] for r in load(cohort_file)
               if r["target_usd"]=="750000" and r["same_starts_through_1250k"]=="True"
               and r["marked_all_deadlines"]=="True"}
    assert len(members)==35 and len(set(members.values()))==5
    cases = {(r["program_id"],r["policy"]):float(r["marked_loss_bp"]) for r in load(cases_file)}
    assert len(cases)==len(members)*2

    def risk(policy, kept):
        weights = Counter(members[pid] for pid in kept)
        mass = .05
        costs = []
        for pid in sorted(kept,key=lambda p:cases[p,policy],reverse=True):
            take=min(mass,1/(len(weights)*weights[members[pid]]))
            costs.append(take*cases[pid,policy])
            mass-=take
            if mass<=1e-15:
                break
        assert abs(mass)<=1e-15
        return fsum(costs)/.05

    rows=[]
    for day in ("none",*sorted(set(members.values()))):
        kept = {p for p,d in members.items() if d!=day}
        a,b = [risk(p, kept) for p in ("fastest_feasible","flex_slopes")]
        rows.append(dict(excluded_date=day,starts=len(kept),dates=len({members[p] for p in kept}),
                         fastest_cvar_bp=a,monotone_slopes_cvar_bp=b,delta_slopes_minus_fastest_bp=b-a))
    assert isclose(rows[0]["delta_slopes_minus_fastest_bp"],-.204655225657870,abs_tol=1e-9)
    assert [r["excluded_date"] for r in rows if r["delta_slopes_minus_fastest_bp"]>0]==["2026-10-16","2026-10-20"]
    with (DATA/"followup_750k_date_drop.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, help="Private cohort-membership CSV")
    parser.add_argument("--cases", type=Path, help="Private per-start marked-loss CSV")
    args = parser.parse_args()
    if (args.cohort is None) != (args.cases is None):
        parser.error("--cohort and --cases must be supplied together")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "ytick.color":MUTED,"xtick.color":MUTED,
                         "axes.edgecolor":"#A1B2BC","axes.labelcolor":INK,
                         "pdf.fonttype":42})
    grid=matched_matrix()
    exception_figure(grid)
    all_deadline_figure(grid)
    write_tex_rows(grid)
    if args.cohort is not None:
        date_drop(args.cohort.resolve(), args.cases.resolve())

