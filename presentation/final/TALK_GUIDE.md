# Earlier 23-slide talk notes

Michael Perez · AMS 520 and AMS 518

This document follows the earlier 23-slide talk. The current 25-slide deck has its own timed speaker notes and references to the 15-page course report.

| Slides | Time | Focus | Joint PDF |
| --- | --- | --- | --- |
| 1–4 | 0:00–1:40 | Research question, literature and main findings | pp. 1–2 |
| 5–8 | 1:40–4:25 | Sweep, two model families, benchmarks and held-out accuracy | pp. 3–7, 18–19 |
| 9–12 | 4:25–7:20 | Forward cost curves, decision rule and next eligible fill | pp. 6–15 |
| 13–17 | 7:20–11:12 | Paths, loss, CVaR and timing attribution | pp. 16–22 |
| 18–20 | 11:12–13:14 | Larger parents, the $750K result, and assumed pressure | pp. 23–26, 41 |
| 21–23 | 13:14–15:00 | Fresh-date trigger, worst-start trace and conclusion | pp. 38–40 |

## 1 · 0:00–0:16 · Set up the purchase

“Suppose we have cash and a fixed quantity of SPY to buy. How much should we buy now, and how much should we leave for later? We test whether the shape of the book helps answer that.”

## 2 · 0:16–0:47 · Connect the literature

“Depth tells us how much is on display. The slope work of Næs and Skjeltorp asks where that depth sits as price moves away from the touch. Almgren and Chriss frame the trade-off between paying to trade and staying exposed while we wait. Cont and colleagues connect order flow with short-run price changes. Our experiment uses those ideas to study a purchase against the quotes actually observed.”

## 3 · 0:47–1:17 · Separate the two course contributions

“For AMS 520, I compare two learned cost-curve families, each with the same nested feature sets. The label is the displayed cost of reaching different prices in the book. For AMS 518, I put those predictions into the same sequential buying problem and evaluate completion, cost and the worst five percent of weighted outcomes.”

## 4 · 1:17–1:40 · Preview the answer

“Slopes helped both cost-curve families, especially for larger sweeps that reach deeper quotes. Fastest feasible usually completed more buys and had lower tail cost. The November 18 holdout gives us a concrete test of a targeted exception.”

## 5 · 1:40–2:19 · Walk the ladder

“Start at the cheapest ask. The first fifty units cost one basis point above the midpoint and the next fifty cost two. The average concession for one hundred units is one and a half basis points. The observed sweep simply adds the actual levels available in this book. Dividing the extra cash cost by the order’s value at the midpoint lets us compare different sizes. Kappa converts that fraction to basis points.”

## 6 · 2:19–3:11 · Explain the fitted functions

“Here x is the fraction of displayed ask depth we buy. Both models start with the half-spread. The state-power model fits a smooth excess cost that grows like x to the power p. Validation picks p, and a booster estimates the amplitude from the book. The monotone model estimates the next increment on each size interval. The marginal predictions can only move up as size grows. Adding those increments makes the cumulative cost convex. In this example, they estimate 1.67 and 1.50 basis points at one hundred units.”

## 7 · 3:11–3:48 · Name the benchmarks

“The four static benchmarks hold the same half-spread and vary how extra cost grows with size. Spread-only adds zero walking cost. The linear-marginal, square-root-average and global-power versions impose a simple common shape. The replay uses three distinct benchmarks. Fastest requests the safe cap. Time pacing divides what remains by time left. Persistence feeds the current walking curve into the planner.”

## 8 · 3:48–4:25 · Interpret the fitted result

“Compare the two bars within each model family. Adding slope reduced held-out error by 8.30 percent for power and 13.98 percent for monotone across five dates. The paper shows why size matters. At one hundred units the change is small. At one thousand units in steep books, error falls by five and ten percent, respectively.”

## 9 · 4:25–5:06 · Move from current cost to future walking

“The target changes here. For pacing we predict the extra cost of going deeper into the asks one to ten seconds later. Here u is a fraction of the parent order. For each family we fit base, then slope levels, then levels and changes. The model sees only the information available at the decision. The expected midpoint move stays at zero.”

## 10 · 5:06–6:03 · Explain the decision equation

“The first expression sets a short-horizon buying milestone. It asks how many units we should have acquired by the end of the next planning block. The dynamic program compares the cost of one trial child plus the cheapest continuation from the residual. Starting at the terminal target, we work backward. We send only the first request to the simulator. It may fill one second later only if the exact native edge qualifies and cash and undepleted visible depth are sufficient. Then the policy replans.”

## 11 · 6:03–6:42 · Show what the forecast sees

“The dark line is the observed walking-cost curve. Each panel overlays three fitted variants at the same size and horizon. Some overlap closely. A small difference across adjacent slots can still change the next request. This is a one-book illustration. The broad comparison uses matched origins and forecasts available at those origins.”

## 12 · 6:42–7:20 · Show why curves can change decisions without changing price

“In this example all six policies had five units due. The monotone base predicted a tie and bought in the first slot. Adding slope changes made the next slot look cheaper, so the planner waited and replanned. Both simulated fills still paid $769.30 at the best ask. A model can change the timing of an action even when there is no walking premium to save.”

## 13 · 7:20–8:00 · Show inventory through time

“These are average cumulative purchases on the same fifty-three starts. At five minutes fastest had bought one hundred eighty-three units, the monotone model with slope changes thirty-two and time pacing thirteen. Each line shows how much remains exposed if SPY moves before the deadline.”

## 14 · 8:00–8:48 · Define shortfall

“I value every purchase against the arrival midpoint. The executed portion reflects how far the midpoint moved, the half-spread and the cost of going past the best ask. If units remain, I mark them at a verified deadline midpoint. Divide by parent arrival notional and convert to basis points. Marking the remaining units measures their exposure. Completion is still reported separately.”

## 15 · 8:48–9:46 · Define CVaR and explain waiting exposure

“VaR is the weighted cutoff for the worst five percent. CVaR is their average loss, taking only the weight needed at the cutoff. I give each date the same total weight to keep one data-rich session from dominating. The waiting-risk equation explains why a zero forecast can still matter. Its variance grows with the time spent holding the square of the fraction still unbought. An earlier finish trims that exposure.”

## 16 · 9:46–10:39 · Compare the main replay

“Fastest feasible finished fifty-one of fifty-three at thirty minutes. It had 3.58 basis points of CVaR on the thirty-nine common verified marks. The monotone model with slopes and changes finished forty-one and had 10.30 basis points of CVaR. Time pacing finished twelve and had 11.15 basis points. A favorable average mark can coexist with low completion and higher tail cost.”

## 17 · 10:39–11:12 · Attribute the tail

“Across the marked panel the learned variants had over nine thousand simulated fills at the best ask. Fastest crossed deeper levels on some fills, but timing still drove the tail. For the richer monotone model, timing alone accounted for about 10.13 of 10.30 basis points. Waiting was the larger exposure in these paths.”

## 18 · 11:12–11:55 · Compare larger parents on common starts

“The upper row shows completion and the lower row shows tail loss for the same thirty-five marked starts. Fastest completed the most purchases in all twelve comparisons and led on CVaR in eleven. A larger parent can expose more quantity to waiting. In a separate experiment we increased the child cap itself and preserved the five-percent depth limit. Fastest still led completion and CVaR in all twelve primary cap-and-deadline settings.”

## 19 · 11:55–12:38 · Explain the $750K exception

“At fifteen minutes, monotone with slope levels showed 6.851 basis points of CVaR versus 7.055 for fastest, with twenty-three completions versus thirty-three. The improvement from adding slopes to the same monotone model was only about 0.003 basis points. Removing either October sixteenth or October twentieth reversed the ranking. The five-million-dollar case had two eligible arrivals and no verified deadline marks, which leaves CVaR undefined.”

## 20 · 12:38–13:14 · Earlier fixed-fill price-pressure sensitivity

The earlier talk used the fixed-fill sensitivity. In the current deck, use slide 22 at 12:48–13:14. Its chart on page 12 of the 15-page course report shows the dynamic rerun. Each eligible buy raises later fill prices, and the learned schedules can respond. At the tested 0.12 bp per 1% of top-three ask depth, the alternatives first have lower CVaR. Fastest completes 47 of 53, time pacing 6 and power with slope levels and changes 9.

## 21 · 13:14–13:47 · Report the frozen holdout

“On November eighteenth, the rule activates only in a steep arrival book when the first feasible child would walk. Both policies completed twenty-nine of thirty-nine. On eight activations, mean shortfall fell by 0.32 basis points while CVaR rose from 0.95 to 5.62. Each activated tail comes from a single start on one date.”

## 22 · 13:47–14:27 · Read the worst-start trace

“Fastest finished at twenty-four seconds. At five minutes the challenger still needed ninety-five units. Its first request was canceled when the next one-second edge failed its checks. It filled at five minutes and two seconds, 7.76 basis points above arrival on that child. Across the parent, the timing cost increased by 4.79 basis points and deeper-ask plus spread cost fell by 0.08. Both finished. The same-start difference is 4.71 basis points. Fastest’s worst triggered loss was on a different start.”

## 23 · 14:27–15:00 · Close

“Order-book slope helped us estimate what a deeper buy would cost. The execution replay shows that better estimates alone did not make the remaining inventory safer to hold. On the one fresh date, the selective rule saved average cost but had a higher activated tail. The next empirical test needs more fresh dates. A separate trade-level study would be needed to estimate the market’s response to the order itself.”
