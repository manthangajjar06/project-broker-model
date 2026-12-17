# Needed things

Ideas that are not in `return_candidate.txt` yet.

Nothing in this file has been built. Do not train it, and do not change the chart, until this approach is approved.

## The gap

The return model decides when price comes back to the entry, not on the day the zone is drawn.

On that return day it already sees whether the stock is strong or weak on the daily, weekly, and monthly charts, and it sees the one candle that touches the entry.

It does not see the trip in between. It does not know if price fell in a clean slide, chopped for days, or dropped in one gap and jumped back. It only knows how many bars passed (`bars_since_zone`).

It also does not hold the zone-day picture next to the return-day picture. So it cannot tell “this stock was healthy when the zone was drawn, and it is tired now,” or the other way around.

## What to add

Three pictures, and then stop. No bar after the return close. No raw rupee prices.

### 1. How the stock looked on the day the zone was drawn

This is the daily chart at the close of the zone’s last 2-hour bar.

Use the same daily measures the model already understands, so the new columns match the old ones:

- close versus the 20-day average, in daily ATR
- gap between the 20-day and 50-day averages, in daily ATR
- that day’s range versus daily ATR
- that day’s volume versus the recent daily average
- the sign of the daily trend (up, flat, or down)

The clock is the zone’s decision time (`decided_at`). The daily bar may still be unfinished if the zone closed before the cash close. Use only the part of the day that is already closed at that clock. Do not fill the rest of the day in later.

### 2. How the stock looks on the day price comes back

The same five daily measures, taken at the return bar’s close (`return_close`).

If the fill is the 13:15 bar, the daily picture is the day so far, through that bar. The later 15:15 bar of the same day is not included.

Also store the change from picture 1 to picture 2, not only the two snapshots:

- return-day trend minus zone-day trend
- return-day range minus zone-day range
- return-day volume minus zone-day volume

A positive trend change means the daily picture improved on the way back. A negative change means it weakened.

### 3. The shape of the path from the zone back to the entry

The path is the 2-hour bars after the zone’s last bar, up to and including the bar that fills the entry. Those bars are already known. The return index is already saved in `return_bars.csv`.

Describe the path in ratios, never in rupees:

- how many 2-hour bars the trip took (already stored)
- how many calendar days the trip took
- the deepest drop below the entry, in ATR of the return bar, before the fill
- the highest push above the entry, in that same ATR, before the fill
- the share of those bars that closed down
- the share of those bars that were gaps (open far from the prior close, in ATR)
- whether the last three bars into the entry were falling, flat, or rising

The deepest drop and the highest push are measured on bars before the fill bar when possible. The fill bar itself can already contain the stop or the target. If the path stats are taken mostly from that one bar, the model can learn that the trade is already over. Keep the fill bar’s own wick and body as they are today (`touch_body_pct` and the wick columns). Do not add a second copy of “did this bar hit the target.”

## What is not added

- Any 2-hour bar after the return close.
- The later high that becomes the target, or the later low that becomes the stop.
- The win or loss of this trade.
- Raw prices, so one stock cannot be memorized by its rupee level.
- A new entry, stop, or target. The human prices stay as they are.

## Where it is written

Do not edit `dataset.csv` or `dataset_v2.csv`.

Write a new file beside the current features, for example `return_features_path.csv`. It keeps every column in `return_features.csv` and adds the columns above. `return_candidate.txt` is not overwritten.

Rows are the same 2,432 returns already used for that file: a return close in 2018 through 2023, with a normal session close. The one Muhurat bar stays out. Returns that fill in 2024 or later stay out of this build.

## How the test is judged

Same LightGBM settings as the frozen return model. Same label, `y_bounce_any`. The year of the fold is the year of the return close.

Train and score on 2019–2023 only. Do not open 2024–2026 while building or while choosing anything.

Compare three scores on those years:

1. The current return model, 114 features, already reported.
2. The current features plus the zone-day picture, the return-day picture, and the change between them.
3. That set plus the path-shape columns.

The path columns are kept only if set 3 beats set 2, and set 2 or 3 beats the current return model, on the same rule as before:

- On 2019–2023 out-of-fold trades, the taken group’s bounce rate sits entirely above that period’s base rate.
- Expected R on the plan, clipped at 20, sits entirely above zero.
- The taken group is the top slice of scores, using the 85th percentile of those out-of-fold scores, not a line chosen after seeing 2024.

If that gate fails, `return_candidate.txt` stays the model the chart reads, and these columns stay a report in the testing folder.

If the gate passes, stop. Do not retune. The one 2024–2026 test is a separate approval. It is not part of this build.

## What this does not promise

A tighter yes-or-no line still swaps mistakes: fewer bad takes, more missed winners. These columns are the attempt to shrink both, because the model can tell a calm return in a healthy tape from a choppy return in a weak tape.

It can also fail. The pictures may already be hiding inside the daily and weekly columns measured on the return day. If the new test does not beat the current model, the idea is finished and is not forced into the chart.
