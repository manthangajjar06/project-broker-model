# How return_candidate.txt was built

This note records the work in `job 1/testing` that produced the return-bar bounce model.

The live chart file `job 1/frozen_candidate.txt` was not deleted. A copy of it is `job 1/frozen_candidate_previous.txt`. The new model is `job 1/return_candidate.txt` (same file as `job 1/testing/return_candidate.txt`). Its cutoff is in `job 1/return_cutoff.json`.

`dataset.csv` and `dataset_v2.csv` were not edited. New columns and scores were written only as new files in this folder.

## What the model answers

The old chart score answered a narrow question: ignore the first five sessions, and after day 6, if the plan fills, does the target get hit before the stop? An early target hit was stored as a failure (`y_bounce = 0`).

The new model answers the chart question: if price comes back and fills the entry, is the target hit before the stop, whether that happens on day 2 or day 20?

On the saved rows that check produced:

| Outcome | Rows | New label `y_bounce_any` |
|---|---|---|
| Win (day-6 rule) | 893 | 1 |
| Premature entry (target hit early) | 755 | 1 |
| Loss (stop before target) | 2,009 | 0 |

That is **1,648** bounces. The old label is still in the data. Rows labeled `no_fill`, `bad_entry`, `nothing`, or `unresolved` stay out of training. The kept-row count on this copy is 3,657, one loss short of the 3,658 written in `updation.md`. The 1,648 count matches.

## The return bar

The score is not taken when the zone is born. It is taken at the first later 2-hour bar that fills the entry, using the same fill rule as `manual_label.py`: the bar’s range trades the entry, or the bar opens through the limit while still above the stop.

On zones decided before 2024:

- 2,473 filled zones, and every one had a return bar.
- 280 no-fill zones, and none of them filled.
- The zone clock matched `decided_at` on every row.
- ABB, 23 Apr 2018, entry 1,009.10, fills on 4 May 2018. That matches the example in `updation.md`.

One SOLARINDS fill was a Muhurat bar at 09:16 with no session close, so it was left out. Forty filled zones decided before 2024 did not return until 2024 or later, so they were kept for the held-out test and not used to fit the model.

## Features at that close

Features stop at the return bar’s close. Nothing after that bar is used. The zone drawing itself is kept. The market at the touch is new: the touch bar’s wicks, body, and volume, the entry, stop, and target measured in that bar’s ATR, and the daily, weekly, and monthly picture knowable at that same close. Symbol history uses only earlier outcomes of the new label, and it does not use a result that is not yet known.

The training file is `return_features.csv`: 2,432 rows, years 2018 through 2023, 114 features.

## The 2019–2023 gate

Three models were trained with the frozen LightGBM settings, all predicting `y_bounce_any`. The fold year is the year price actually returned. 2024–2026 was not used.

| Model | What it sees | AUC | Taken-slice bounce rate | Expected R |
|---|---|---|---|---|
| Zone score only | `p_accept` | 0.496 | 45.9% | 1.19 |
| Birth features | the old 111 features, at zone birth | 0.548 | 56.0% [49.9, 61.6] | 0.98 |
| Return features | the 114 features at the return | 0.752 | 73.3% [67.8, 78.8] | 2.19 [1.85, 2.57] |

The base rate on those 2,074 out-of-fold returns was **46.2%**. The return model beat both baselines. Its taken-slice bounce rate sat entirely above that base rate, and its expected R, with the plan’s reward clipped at 20, sat entirely above zero.

## The frozen file

Tree count was chosen by fitting on return years before 2023 and early-stopping on 2023. That locked **645** trees. The model was then refit on all 2,432 returns from 2018 through 2023 with that count, and no 2024 row.

The cutoff was not refit. It is the 85th percentile of the 2019–2023 out-of-fold scores: **0.537295**. A score at or above that is **taken**. A score below it is **skipped**.

## The one 2024–2026 test

1,223 returns whose fill was in 2024, 2025, or 2026. Base bounce rate **43.5%**.

The frozen cutoff took 477 trades. They bounced **72.7%** of the time, interval 67.9% to 77.7%. Expected R was **2.21**, interval 1.94 to 2.47. Both intervals cleared the gate. The result did not drop from the 2019–2023 taken slice.

353 of the 1,223 returns were already finished on the fill bar. Of the 870 still open after the fill, the same cutoff took 425 and those won **74.1%**, against a 57.0% base rate on that slice.

This is not a 10-out-of-10 call. About 3 of 10 taken trades still hit the stop. Skipped trades that are still open bounce about 41% of the time, so that side is not a “will not bounce” tag.

## What the chart shows

`Model/bounce_score.py` reads the saved return-model scores (`oof_scores.csv` for 2019–2023 and `holdout_scores.csv` for 2024–2026) and the chart prints that percentage. **53.7% and above** is labeled taken. Below that is labeled skipped. A zone with no return has no percentage. `frozen_candidate.txt` is not loaded for that number.

## Files

| File | Role |
|---|---|
| `check_label.py`, `label_check.txt`, `dataset_labeled.csv` | New bounce label on a copy of the rows |
| `return_bars.py`, `return_bars.csv` | First fill bar for zones decided before 2024 |
| `build_return_features.py`, `return_features.csv` | Features at the return close, 2018–2023 |
| `train_compare.py`, `compare_report.txt`, `oof_scores.csv` | Three-model comparison, 2019–2023 |
| `holdout_2024.py`, `holdout_report.txt`, `holdout_scores.csv` | One 2024–2026 test |
| `return_candidate.txt` | The frozen return model, 645 trees |
| `return_cutoff.json` | Cutoff 0.537295 |
