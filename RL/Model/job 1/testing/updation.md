# Updation — score the bounce the chart actually shows

This file is the next change to the bounce model. It does not replace the frozen scorer. `job 1/frozen_candidate.txt` stays the live score until a new model beats it on 2019–2023, and only then gets one 2024–2026 test.

The chart today prints a percentage at the moment a zone is born. That percentage ranks zones. It cannot say “will bounce” or “will not bounce.” The reason is the question the model was taught, not a missing indicator.

---

## 1. What you see, and what the model was taught

You look at a zone and ask: did price bounce?

The model was taught a narrower question:

> Ignore anything that happens in the first five sessions. Starting on day 6, if the plan fills, does the target get hit before the stop?

Those are not the same event.

The labels in `manual_label.py` are:

| Label | What happened | What the model is told |
|---|---|---|
| `win` | Filled after day 6, then target before stop | Bounce (`y_bounce = 1`) |
| `premature_entry` | Filled, then target hit inside sessions 1–5 | Not a bounce (`y_bounce = 0`) |
| `loss` | Filled, then stop before target | Not a bounce |
| `no_fill`, `bad_entry`, `nothing`, `unresolved` | Not a completed trade | Dropped from training |

A premature row is a real bounce. Price took the entry and reached the target. It is marked a failure only because it happened before day 6.

On all 3,658 kept zones:

| Outcome | Rows | Share |
|---|---|---|
| Loss | 2,010 | 55% |
| Win (day-6 rule) | 893 | 24% |
| Premature entry (target hit early) | 755 | 21% |

The model’s bounce rate is **24%**, because only the 893 wins count. If an early target hit also counts as a bounce, the rate is **45%** (893 + 755). The model is being punished for 755 moves that the chart shows as bounces.

How long each outcome takes, from the zone’s decision to the result:

| Outcome | Typical time | Late cases (9 in 10 are faster than this) |
|---|---|---|
| Premature entry | 3 days | 6 days |
| Loss | 6 days | 69 days |
| Win | 20 days | 126 days |

The score is printed when the zone is born. The trade it is judged on often happens days or weeks later.

---

## 2. One picture: ABB, 23 Apr 2018

This is the zone on the chart with **model 27.3%**, entry 1,009.10, stop 999.96, target 1,046.29, marked loss, and tagged “in-sample, trained on this row.”

- The score is the close of the 23 Apr 09:15 bar. That bar had already traded from 1,003 to 1,055 and closed at 1,046.
- On 24–26 Apr price ran to 1,082. That is the bounce you can see. This plan was not filled yet.
- Price did not come back to the 1,009 entry until 4 May.
- On 7 May the high was 1,023 (about 1.6 times the risk) and the low was 995.55, through the stop at 999.96.
- The saved result is: open trade, then stop on 7 May. Label: loss.

The model had this loss in its training data and still scored it 27%. At the birth of the zone, this chart looks like zones that win and zones that lose. The rally the eye follows was not the trade the label describes.

---

## 3. What the live percentage means today

These bands are the frozen model on zones from 2024 through 2026, which it was not trained on. About 25% of all those zones are day-6 wins.

| Score on the chart | Zones | Actually won under the current label |
|---|---|---|
| under 20% | 478 | 15% |
| 20–25% | 259 | 26% |
| 25–27% | 69 | 23% |
| 27–30% | 110 | 35% |
| 30–35% | 134 | 33% |
| 35–40% | 62 | 31% |
| 40–50% | 61 | 46% |
| 50% and above | 11 | 9 of 11 |

The first place the win rate reaches about half is a chart score of **40% or higher**: 37 of 72 zones. Eleven trades at 50% and above is too small to treat as a rule. There is no band that means “will bounce.”

Training-year scores look much stronger because the model has already seen those rows. The “in-sample” tag is that warning. Do not read those higher rates as what a new zone will do.

---

## 4. The solution

Two changes, and they belong together.

### A. Count an early target hit as a bounce

If price fills and the target is hit before the stop, that row is a bounce. It does not matter whether that happens on day 2 or day 20.

- Today’s `win` stays a bounce.
- Today’s `premature_entry` becomes a bounce for this question.
- A `loss` stays a miss: the stop was hit before the target.
- `no_fill`, `bad_entry`, `nothing`, and `unresolved` stay out of the training rows.

Keep the old day-6 label in the file so the current frozen model can still be checked. Add a new column rather than overwriting `y_bounce`. A clear name is `y_bounce_any`: 1 when the target is reached before the stop, including the early window, and 0 otherwise.

Money questions that still care about “wait until day 6” can keep using `y_bounce`. The chart question “did it bounce?” uses `y_bounce_any`.

### B. Judge the zone when price comes back, not when the zone is born

The useful moment is the return: price trades back to the entry area, and you ask whether it turns up before the stop.

What is allowed in the features at that moment:

- The zone as it was drawn.
- Price, wicks, closes, and volume up to and including the bar that touches the zone.
- The higher-timeframe picture knowable at that same close.
- The entry, stop, and target, if they are already chosen and do not use later bars.

What is not allowed:

- Any bar after that touch.
- The later high that becomes the target.
- The later low that becomes the stop.
- The final win or loss.

The old features are taken at the zone’s birth. They describe the departure candle, not the market on the day price actually comes back. That later state is the one the eye uses. It has to be built at the touch, from bars that are already closed.

If price never comes back, there is no return to score. That row stays a no-fill. It is not a bounce and it is not a failed bounce.

---

## 5. How this helps

The model stops studying the wrong lesson. Today, a zone can rally, hit the target, and be stored as a failure. The next chart that looks like it gets no credit for that pattern.

After the change, the answer key matches the picture: target before stop is a bounce, whenever it happened. The score is taken when price is at the zone, which is when a take-or-skip decision is real.

Then a tag is allowed to be tested:

- Stronger group: “bounce is more likely than the base rate of returns.”
- Weaker group: “bounce is less common than that base rate.”

Those words are only honest if a held-out test shows them. They are not honest as “will bounce” and “will not bounce” until a group actually wins much more often than it loses, with the uncertainty band sitting entirely on that side.

---

## 6. How to tell whether it worked

Work on 2019–2023 only. Do not look at 2024–2026 while building the new label or the return features. Do not change `frozen_candidate.txt`.

1. Add `y_bounce_any` from the rows already saved. Check that every current `win` and every `premature_entry` is 1, and every `loss` is 0. The count of 1s on the full kept set should be 1,648 (893 + 755).
2. Define the return bar for each filled row: the first later bar that fills the entry under the same fill rules as `manual_label.py`. Features stop at that bar’s close.
3. Train the same LightGBM settings the frozen model uses. Compare against a simple baseline: the zone score alone, and the current frozen features with the new label but still measured at zone birth. The return-time features have to beat both.
4. Keep the new model only if, on 2019–2023 out-of-fold trades, the taken group’s win rate on `y_bounce_any` is above that period’s base rate, and the month-block interval sits entirely above the base rate. Expected R on the plan, clipped at 20, must sit entirely above zero.
5. Only after that: freeze the model and the cutoff, run one 2024–2026 test, and stop. No retune.

If the return-time model does not clear step 4, the frozen chart score stays the live one. The new label can still be reported so we can see the true bounce rate. It does not replace the live model by itself.

---

## 7. What this will not do

Published tests of mechanical supply-and-demand zones land near a 30% win rate at a 2R target, close to a random entry with the same stop and target. Support levels in a large study bounce about 28% of the time on average. Fixing the label makes the question match the chart. It does not create an 80–90% call.

Confidence in this write-up: about 85% that the missing piece is the early-bounce label together with the birth-of-zone clock. About 40% that the fix produces a clean will-bounce or will-not tag. The test in section 6 is how that second number gets replaced with a result.

---

## 8. What was already checked, so it is not the next build

- Eight path features measured at the zone’s birth (how price left the base, the approach, a flag for bouncing against the daily trend) lost to the frozen feature set on 2019–2023. They were not kept. That work was removed.
- A “worked / did not work” memory does not help. After a resolved loss, the next zone on that stock bounces 24.4% of the time. After a resolved win, 24.2%. That is 2,368 pairs, using only a result already known before the next decision.
- A hidden-state model on past wins and losses would be reading that same flat sequence. A stock has about 30 zones in the pre-2024 stretch. There is no run of wins for that model to follow.

---

## 9. Rules that stay

- No future bar in a feature.
- Both DBR and RBR stay long.
- The frozen file and the cutoff near 0.270 stay live until section 6 is passed.
- Month-block intervals. If an interval includes the base rate, or includes zero for expected R, say **not proven**.
- Plan 1, the zone accepter (`p` near 0.85 on the chart), stays a separate job. This file is only about the bounce question after a zone is accepted.
