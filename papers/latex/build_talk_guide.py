"""Regenerate the two-page report speaking guide from the shared timing manifest."""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "data" / "talk.json").read_text(encoding="utf-8-sig"))
assert [row["slide"] for row in manifest] == list(range(1, 24))
assert manifest[0]["start"] == "00:00" and manifest[-1]["end"] == "15:00"
assert all(a["end"] == b["start"] for a,b in zip(manifest, manifest[1:]))
escapes = {
    "\\": r"\textbackslash{}", "&": r"\&", "$": r"\$", "%": r"\%", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "–":"--", "—":"---", "’":"'",
}
def tex(value):
    return "".join(escapes.get(char, char) for char in value)

def refs(value):
    result = []
    for part in value.split("; "):
        page = re.search(r"\bpp?\. (\d+)", part).group(1)
        result.append(r"\hyperlink{page."+page+"}{"+tex(part)+"}")
    return r"\enspace/\enspace ".join(result)

short_cues = (
    "Set up the fixed SPY purchase. Ask what to buy now and what to leave for later.",
    "Start with depth and its placement. Explain the impact--waiting trade-off and how flow matters more in a shallow book.",
    "State the shift from volatility to displayed buying costs. Compare model fits on the same books, then evaluate pacing on matched starts.",
    "Preview the cost-fit gains. Fastest led completion in all 12 comparisons and CVaR in 11. Flag the $750K exception.",
    "Show the 100-unit sweep at 1.50 bp. Divide extra dollars by the order's value at the midpoint to compare sizes. Kappa converts the fraction to bp.",
    "Point to the common half-spread term. Power adds a smooth curve and monotone sums rising interval costs. Divide by the size fraction to get 1.67 versus 1.50 bp.",
    "Name four static curve controls and three replay benchmarks. Fastest takes the cap, time pacing divides the residual and persistence repeats the current curve.",
    "In each pair, point to the estimate without and with slopes. RMSE falls 8.30 percent for power and 13.98 percent for monotone across all five test dates.",
    "Here u is a share of the parent order. Fit deeper-ask cost 1 to 10 seconds ahead. Explain the three feature sets and the zero directional forecast.",
    "Read the quota first. Then explain how immediate child cost plus future plan cost selects one request. Cash, depth and the next qualified book govern the fill.",
    "In Figure 3, trace the dark observed curve and the three forecasts per family. Small differences across adjacent slots can change the next request.",
    "The monotone base tied and bought early. With slope changes it waited one second. Point to the same $769.30 simulated fill price in both paths.",
    "By minute five, fastest had bought 183 units on average, monotone with changes 32 and time-paced 13. All three paths span the same 53 starts.",
    "Start from the arrival midpoint. Point to the timing, spread, walking and residual-mark terms. A verified mark values remaining units without creating fills.",
    "VaR gives the 95th-percentile loss. CVaR averages the weighted worst five percent. Each date gets equal total weight. Walk through the cutoff example if needed.",
    "Fastest finished 51 of 53 and had 3.58 bp of CVaR. Time-paced finished 12 and had 11.15 bp. Compare its favorable mean to its completion count and tail.",
    "Keep each original fill cutoff. Use the same verified 30-minute midpoint to value leftover units. Time-paced CVaR rises from 7.72 to 11.15 bp.",
    "Point to the 14 completed purchases and three dates. Learned fills stayed at the best ask. Paired mean differences mainly reflect timing, with Holm-adjusted p-values of one.",
    "Read completion above and tail cost below on the same 35 starts. Fastest led completion at all 12 combinations and CVaR at 11.",
    "At $750K/15 min, monotone with slopes had 6.851 versus 7.055 bp of CVaR and 23 versus 33 finishes. Show the ranking reversals after omitting Oct 16 or Oct 20.",
    "Only two starts had enough displayed depth at $5M. Neither finished or had a verified deadline midpoint. Explain why there are no marked losses for CVaR.",
    "The stress curves cross zero at 0.106 and 0.119 bp per 1 percent of top-three ask depth. The chart reprices fixed fills with assumed pressure and a 30-second half-life.",
    "Close with improved same-book cost estimates and limited replay cost evidence. Signed venue executions would be needed to estimate live buying pressure.",
)
pages = [
    (manifest[:12], "Cost estimates and buying decisions", "26", "27",
     "The numbered steps match the PowerPoint slides. Select a page reference to open the equation or exhibit. Use the footer to return here."),
    (manifest[12:], "Purchase results and risk", "27", "26",
     "Read each comparison on its stated sample. For questions, open the model index or the equations linked below."),
]
output = []
for rows, title, page, paired, intro in pages:
    output.extend([
        r"\newpage",
        (r"\phantomsection\label{sec:talk-guide}" if page == "26" else
         r"\phantomsection\label{sec:talk-guide-results}"),
        r"\pdfbookmark[1]{"+("15-minute talk guide. Cost and decisions" if page=="26" else
                             "15-minute talk guide. Results and risk")+"}{talk-guide-"+page+"}",
        r"\heading{15-MINUTE TALK GUIDE \quad "+("PART 1" if page=="26" else "PART 2")+"}{"+title+"}",
        intro+r"\par",
        (r"\hyperlink{page."+paired+"}{"+("Continue to results and risk" if page=="26" else
           "Return to cost and decisions")+"}"+r"\hfill\hyperref[sec:model-index]{Model index}\par"),
        r"\medskip",
        r"\begingroup\small\setlength{\tabcolsep}{0pt}\renewcommand{\arraystretch}{1.11}",
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{1.05in}@{\hspace{.14in}}X@{}}",
        r"\toprule",
        r"\textbf{Time} & \textbf{What to say \hfill Where to look} \\",
        r"\midrule",
    ])
    for row in rows:
        output.append(
            rf"{{\small\bfseries {row['start']}--{row['end']}}} & \textbf{{{row['slide']:02d} \enspace {tex(row['title'])}}}"
            + r"\hfill{\footnotesize "+refs(row["pdf"])+r"}\newline "+tex(short_cues[row["slide"]-1])+r"\\[.29em]")
    output.extend([r"\bottomrule", r"\end{tabularx}\endgroup"])
(ROOT / "talk_guide.tex").write_text("\n".join(output)+"\n", encoding="utf-8")