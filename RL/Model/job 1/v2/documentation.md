# V2 Return-Bar Bounce Model (`RL/Model/job 1/v2`)

This document records the design, feature engineering, training architecture, leak-free verification, and benchmark results of the **V2** return-bar bounce model.

**Checkpoint Preservation:**
- `RL/Model/job 1/testing/` (`return_candidate.txt`, `frozen_candidate.txt`, `oof_scores.csv`, `holdout_scores.csv`) and `RL/Model/job 1/testing/sub testing/` were **not modified** and remain the `7/10` checkpoint.
- `dataset.csv`, `dataset_v2.csv`, and `dataset_labeled.csv` were **not modified**.

---

## 1. Why V2 Was Needed (Diagnosed Gaps in `testing/`)

The `testing/` checkpoint (`return_candidate.txt`) achieved ~73% precision on its taken slice, but suffered from high false negatives (skipping winning trades) and inconsistent year-to-year behavior due to five structural issues:

1. **Same-Bar Resolution Distortion (`same_bar = 1`):**
   - ~29% of filled rows resolve on the fill bar itself (`resolved_at == return_close`), and ~87–90% of those are losses.
   - `return_candidate.txt` spent **44.1%** of its total tree gain on just two features (`touch_entry_gap_atr` at `31.4%` and `touch_risk_atr` at `12.7%`) largely detecting whether `bar.close <= stop` on the fill bar, rather than learning what makes an open trade (`same_bar = 0`) bounce.
2. **Early-Stopping Collapse on `metric="auc"`:**
   - Walk-forward early stopping against a single noisy year (`watch`) with `metric="auc"` halted at `1` tree in `2023` and `19` trees in `2021` (`[83, 220, 19, 126, 1]`), compressing all 2023 OOF scores into `0.4516–0.4643` (0 trades taken in 2023).
3. **Raw Probability Cutoff Ignored Risk-to-Reward (R:R):**
   - Ranking purely on uncalibrated `P(y_bounce_any = 1)` penalized wide-target setups and skipped high-R:R winners (e.g., 4R+ trades) while taking low-R:R setups.
4. **Discarded & Missing Features:**
   - `DAY_COLUMNS` (zone-day, return-day, and their delta) had already improved 2019–2023 OOF AUC (`0.7516 -> 0.7813`) in `sub testing/path_test.py` but were not kept in `testing/`.
   - Touch-bar footprint (`snapshot.footprint_summary`), time-of-day normalized volume (`rel_vol_tod` instead of 2-hour volume divided by daily `avg_volume_14d`), 2-hour approach sequence, structural swing obstacles, and NIFTY 100 cross-sectional market breadth were absent.
5. **Uncalibrated Probabilities:**
   - Pooled OOF scores across folds with wildly different tree counts (`1` to `220`) produced a distorted `0.537295` cutoff.

---

## 2. V2 Architecture & Decision Pipeline

V2 separates **touch-bar survival** from **open-trade bounce prediction**, calibrates probabilities, and applies an Expected-R + confusion-matrix gate:

1. **Hard Pre-Filter (`close_le_stop`):**
   - If the return bar closes at or below the stop (`bar.close <= stop`), `p_joint = 0.0` and `taken = 0` (historically `367 losses vs 2 wins` in pre-2024 data).
2. **Stage 1 — Same-Bar Survival Head (`p_surv`):**
   - LightGBM classifier (`150` trees) trained on all non-stopped rows (`close_le_stop == 0`) predicting `P(not (same_bar == 1 and y_bounce_any == 0))`.
3. **Stage 2 — Open-Trade Bounce Ensemble (`p_cal`):**
   - Trained strictly on actionable open trades (`same_bar == 0` and `close_le_stop == 0`).
   - **Ensemble:** `0.75 * p_lgb + 0.25 * p_lr`
     - `p_lgb`: average of **3 LightGBM seeds** (`23, 42, 77`), `num_leaves=7`, `min_child_samples=60`, `feature_fraction=0.35`, `bagging_fraction=0.75`, `lambda_l2=10.0`, `learning_rate=0.02`, optimizing `binary_logloss`.
     - `p_lr`: `SimpleImputer(strategy="median")` + `StandardScaler()` + `LogisticRegression(C=0.05, max_iter=2000)`.
   - **Tree Count & Calibration:** Within each expanding fold (`year < eval_year`), 3-fold `StratifiedKFold(shuffle=False)` selects the median `best_iteration` (clamped to `[80, 400]`) and generates inner OOF predictions to fit a **Platt calibrator** (`LogisticRegression(C=1.0)`), mapping `p_raw -> p_cal`.
4. **Joint Probability & Decision Gate (`taken`):**
   - Joint probability: `p_joint = p_cal * p_surv`
   - Expected R: `ev_r = p_joint * min(touch_rr, 15.0) - (1.0 - p_joint) - 0.10` (with `cost_r = 0.10` for slippage and charges)
   - **Locked OOF Gate** (chosen on `2019–2023` OOF to maximize MCC & balanced accuracy subject to precision >= 0.74):
     - `p_joint >= 0.5350` **AND** `ev_r >= 0.00` **AND** `close_le_stop == 0`

---

## 3. Feature Set (`170` Features, Strictly Knowable at `return_close`)

All features are scale-free ratios (ATR units, R-multiples, percentages, or cross-sectional shares). No raw rupee prices or future bars are used.

| Group | Count | Description |
|---|---:|---|
| Base Return Features (`testing/`) | 114 | Zone drawing `ctx_*`, HTF daily/weekly/monthly summaries, `bars_since_zone`, `touch_*`, `sym_winrate`, `sym_n` |
| `DAY_COLUMNS` (`sub testing/`) | 13 | Zone-day daily picture (`zone_*`), return-day daily picture (`ret_*`), and their change (`chg_trend`, `chg_range`, `chg_volume`) |
| `PATH_COLUMNS` (`sub testing/`) | 6 | `path_days`, `path_drop_atr`, `path_push_atr`, `path_down_share`, `path_gap_share`, `path_approach` |
| Birth Context (`dataset_labeled.csv`) | 7 | `p_accept`, `ctx_41`, `ctx_42`, `ctx_44`, `ctx_82`, `ctx_83`, `ctx_84` |
| Touch-Bar Footprint (`v2_features.py`) | 7 | `touch_delta_over_vol`, `touch_poc_loc`, `touch_lower_buy`, `touch_upper_buy`, `touch_imb_share`, `touch_delta_pos`, `touch_absorption` |
| Touch Geometry & TOD Volume (`v2_features.py`) | 7 | `penetration_r`, `close_pos_r`, `open_above_entry`, `is_bullish_touch`, `touch_rr`, `ret_hour`, `rel_vol_tod` (trailing 20-bar same-time-of-day volume ratio) |
| 2h Approach Sequence (`v2_features.py`) | 5 | `approach_ret3_atr`, `approach_down_3`, `approach_decel`, `approach_delta_3`, `max_exc_before_fill_r` |
| Structural Obstacles (`v2_features.py`) | 3 | `target_to_swing_high60_r`, `stop_to_swing_low60_r`, `close_to_20d_high_atr` |
| NIFTY 100 Breadth & Rel. Strength (`v2_features.py`) | 8 | `mkt_above_ema20`, `mkt_above_ema50`, `mkt_ret1_atr_med`, `mkt_ret4_atr_med`, `mkt_ret20_atr_med`, `mkt_vol_rel_med`, `stock_rel_ret4_atr`, `stock_rel_ret20_atr` |

*(Note: `close_le_stop` is in `ID_COLUMNS` and used as a hard skip rule, not as a tree feature. `same_bar`, `resolved_at`, `outcome_label`, and `y_bounce_any` are strictly excluded from `features`.)*

---

## 4. Leak-Free Verification & Audit

1. **Truncation Test (`test_v2_leakage.py`):** Verified `extract_return_row_features` produces identical values on full bar series vs. bars truncated at `fill_at` (`PASS: zero future-bar leakage on truncated vs full series`).
2. **Feature Audit:** Verified `set(v2_config["features"]) & forbidden == set()` across all 170 features.
3. **Temporal Split:** All feature engineering, fold calibration, and `(p_min, e_min)` gate selection were locked on `2018–2023` (`v2_features_pre2024.csv`, `2,432` rows) before running the single `2024–2026` holdout (`holdout_v2.py`, `1,223` rows) with zero retuning.
4. **Execution Timing Assumption:** Like `testing/return_candidate.txt`, V2 evaluates at `return_close` (the close of the 2-hour bar that filled the entry).

---

## 5. Benchmark Results vs. `testing/` Checkpoint

### A. Pre-2024 Walk-Forward OOF (`2019–2023`, `n = 2,074`)
Fold tree counts: `[173, 315, 400, 321, 399]`.

| Slice | Model | Taken | TP | TN | FP | FN | Acc | BalAcc | MCC | Prec | AUC | PR-AUC | Exp R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (`n=2,074`)** | Checkpoint (`testing/`) | 311 | 228 | 1,033 | 83 | 730 | 60.80% | 58.18% | 0.2285 | 73.31% | 0.7516 | 0.6842 | 2.192 |
| **ALL (`n=2,074`)** | **V2 Model** | **940** | **708** | **884** | **232** | **250** | **76.76%** | **76.56%** | **0.5319** | **75.32%** | **0.8532** | **0.8057** | **2.219** |
| **OPEN (`same_bar=0, n=1,465`)** | Checkpoint (`testing/`) | 261 | 196 | 523 | 65 | 681 | 49.08% | 55.65% | 0.1447 | 75.10% | 0.6650 | 0.7181 | 2.289 |
| **OPEN (`same_bar=0, n=1,465`)** | **V2 Model** | **868** | **641** | **361** | **227** | **236** | **68.40%** | **67.24%** | **0.3440** | **73.85%** | **0.7289** | **0.7882** | **2.162** |

**Year-by-Year V2 OOF Stability (ALL rows):**
- **2019** (`n=405`, taken `203`): `TP=149, TN=156, FP=54, FN=46` | `Acc=75.31%`, `MCC=0.5066`, `Prec=73.40%`, `AUC=0.8294`, `ExpR=2.055`
- **2020** (`n=437`, taken `175`): `TP=136, TN=201, FP=39, FN=61` | `Acc=77.12%`, `MCC=0.5360`, `Prec=77.71%`, `AUC=0.8680`, `ExpR=2.389`
- **2021** (`n=385`, taken `170`): `TP=131, TN=169, FP=39, FN=46` | `Acc=77.92%`, `MCC=0.5546`, `Prec=77.06%`, `AUC=0.8768`, `ExpR=2.658`
- **2022** (`n=435`, taken `205`): `TP=148, TN=185, FP=57, FN=45` | `Acc=76.55%`, `MCC=0.5288`, `Prec=72.20%`, `AUC=0.8669`, `ExpR=2.043`
- **2023** (`n=412`, taken `187`): `TP=144, TN=173, FP=43, FN=52` | `Acc=76.94%`, `MCC=0.5373`, `Prec=77.01%`, `AUC=0.8548`, `ExpR=2.034`

---

### B. Locked Unseen Holdout (`2024–2026`, `n = 1,223`, Zero Retuning)

| Slice | Model | Taken | TP | TN | FP | FN | Acc | BalAcc | MCC | Prec | AUC | PR-AUC | Exp R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (`n=1,223`)** | Checkpoint (`testing/`) | 477 | 347 | 561 | 130 | 185 | 74.24% | 73.21% | 0.4717 | 72.75% | 0.8297 | 0.7545 | 2.205 |
| **ALL (`n=1,223`)** | **V2 Model** | **541** | **411** | **561** | **130** | **121** | **79.48%** | **79.22%** | **0.5834** | **75.97%** | **0.8808** | **0.8290** | **2.398** |
| **OPEN (`same_bar=0, n=870`)** | Checkpoint (`testing/`) | 425 | 315 | 264 | 110 | 181 | 66.55% | 67.05% | 0.3377 | 74.12% | 0.7328 | 0.7609 | 2.223 |
| **OPEN (`same_bar=0, n=870`)** | **V2 Model** | **507** | **379** | **246** | **128** | **117** | **71.84%** | **71.09%** | **0.4235** | **74.75%** | **0.7825** | **0.8158** | **2.308** |

- 2024–2026 V2 Precision 95% month-block CI: `[0.7143, 0.8030]` (ALL), `[0.7055, 0.7913]` (OPEN).
- 2024–2026 V2 Expected R 95% month-block CI: `[2.146, 2.688]` (ALL), `[2.065, 2.591]` (OPEN).

---

## 6. Chart Integration & File Inventory

`RL/Model/bounce_score.py` has `USE_V2 = True` enabled so the local chart UI displays `v2_oof_scores.csv` (`2019–2023`) and `v2_holdout_scores.csv` (`2024–2026`) using `p_joint` and `taken`. Setting `USE_V2 = False` reverts immediately to `testing/`.

| File | Role |
|---|---|
| `v2_features.py` | Shared leak-free feature extraction (footprint, geometry, TOD volume, 2h approach, swing structure, day pictures, path shape, NIFTY 100 breadth) |
| `build_v2_features.py` | Builds `v2_features_pre2024.csv` (`2,432` rows, `185` columns) |
| `test_v2_leakage.py` | Verifies zero future-bar leakage on truncated vs. full bar series |
| `train_v2.py` | Walk-forward `2019–2023` training, Platt calibration, gate selection, and OOF comparison |
| `holdout_v2.py` | Single locked `2024–2026` holdout evaluation |
| `v2_config.json` | Locked `170` feature names, LightGBM parameters, seeds, fold trees, and gate (`p_min=0.535`, `e_min=0.0`, `cost_r=0.1`) |
| `v2_oof_scores.csv` | `2019–2023` out-of-fold predictions (`p_raw`, `p_cal`, `p_surv`, `p_joint`, `ev_r`, `taken`, `r_realized`) |
| `v2_holdout_scores.csv` | `2024–2026` holdout predictions |
| `v2_compare_report.txt` | `2019–2023` OOF comparison report vs. `testing/` |
| `v2_holdout_report.txt` | `2024–2026` holdout comparison report vs. `testing/` |
| `documentation.md` | This document |
