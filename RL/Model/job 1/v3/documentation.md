# V3 Return-Bar Bounceback Model (`RL/Model/job 1/v3`)

This document records **what V3 is**, **how it was created**, **which file/artifact does what**, its **verified OOF & holdout benchmarks vs. V2**, and its **honest live-execution audit**.

---

## 1. What V3 Is & Why We Built It

**V3** is the **Job 1 Bounceback Prediction Model** under Plan 2 (`RL/implementation plan 2.md`): given an accepted demand zone and its price/volume/market state at the **close of the 2-hour return (fill) bar (`return_close`)**, V3 predicts the calibrated probability that price will reach the locked **Target before Stop-Loss**, and classifies every trade into **`A+`** (high-conviction), **`STD`** (standard taken), or **`SKIP`**.

### Why V3 Upgraded V2
1. **100% Self-Contained Architecture:** V2 depended on 7 external files scattered across `job 1/testing/` and `job 1/testing/sub testing/`. V3 bundles all 9 required dependencies cleanly inside `v3/deps/`, so legacy folders (`testing/`, `v2/`, old V1 `.txt` files) can be deleted safely without breaking V3 or the chart UI.
2. **Real Deployable Model Weights on Disk:** V2 only saved score CSVs + `v2_config.json`. V3 serializes full, reload-verified model bundles (`artifacts/holdout_bundle/` and `artifacts/live_bundle/`) with a single inference API (`predict_v3.py`).
3. **Stronger Multi-Family Ensemble:** Upgraded from `LightGBM + LogisticRegression` to a **3-family calibrated ensemble** (**LightGBM** leaf-wise trees + **CatBoost** symmetric trees + **Quantile-normalized LogisticRegression / MLP**), where inner-CV automatically learns optimal log-loss blend weights (auto-shrinking MLP to `0%` when it doesn't help, while giving CatBoost `37–48%` weight!).
4. **Richer Leak-Free Features + Collinearity Pruning:** Expanded from `170` V2 features to `216` candidate features (adding prior-day/weekly NIFTY-100 breadth, overhead EMA20/50 target-cap geometry, touch-bar microstructure, and unused `dataset_v2.csv` HTF/visit columns), then pruned collinear pairs (`|r| > 0.98` strictly on training folds) down to **`190` locked features**.
5. **Two-Tier Confidence Gate:** Added an **`A+` High-Conviction tier** (`83.2%` OOF / **`84.6%` holdout** bounce rate across 8 straight years `2019–2026`, landing squarely in Plan 2's 80–90% target band) alongside the **`STD` Taken** tier (`77.9%` holdout precision).

---

## 2. How V3 Was Created (End-to-End Pipeline)

V3 was trained and verified end-to-end on **Google Colab (`CPU + High-RAM`)** via `v3_colab.ipynb` using the 100-stock `RL/data` archive (`data.rar`) and `RL_v3_code.zip`:

### Step-by-Step Build Order
1. **Dependency Isolation (`v3/deps/`):** Copied all 9 verified data & helper dependencies from `testing/` and `v2/` into `v3/deps/`, updated relative `RL` root paths (`HERE.parents[3]`), and proved zero external references via `test_v3_standalone.py`.
2. **Feature Engineering (`build_v3_features.py` + `v3_features.py`):**
   - Built `v3_features_pre2024.csv` (`2,432` filled rows, `231` total columns, strictly `< 2024-01-01`).
   - Verified zero future-bar leakage via `test_v3_leakage.py` (exact float equality on bars truncated at `return_close` vs. full series, plus explicit exclusion of `mfe_r`, `same_bar`, `resolved_at`, `outcome_label`, `y_bounce_any`, `close_le_stop`).
3. **Walk-Forward Training & Calibration (`train_v3.py`, `2019–2023` OOF only):**
   - **Stage 0 — Hard Pre-Filter:** If `bar.close <= stop` (`close_le_stop == 1`), force `p_joint = 0.0`, `tier = "SKIP"`, `taken = 0`.
   - **Stage 1 — Same-Bar Survival Head (`p_surv`):** `0.55 * LightGBM (160 trees) + 0.45 * CatBoost (240 trees)` trained on all `close_le_stop == 0` rows predicting `P(not same_bar_loss)`.
   - **Stage 2 — Open-Trade Bounce Ensemble (`p_cal`):** Trained strictly on open trades (`same_bar == 0` and `close_le_stop == 0`) for each expanding fold (`year < eval_year`):
     - Inside each fold, collinear features (`|r| > 0.98`) are pruned using training rows only.
     - Chronological 3-fold `StratifiedKFold(shuffle=False)` tunes tree counts (`n_lgb`, `n_cat`), learns non-negative simplex blend weights minimizing inner-OOF `binary_logloss`, and fits a **Platt calibrator** (`LogisticRegression(C=1.0)`).
     - Final fold models fit 3 seeds (`23, 42, 77`) of LightGBM + 3 seeds of CatBoost + Quantile-scaled LogisticRegression + 3 seeds of regularized MLP.
   - **Joint Probability & Expected R:**
     - `p_joint = p_cal * p_surv`
     - `ev_r = p_joint * min(touch_rr, 15.0) - (1.0 - p_joint) - 0.10` (`cost_r = 0.10`)
   - **Locked Two-Tier Gates (chosen strictly on `2019–2023` OOF):**
     - **`A+` Tier:** `p_joint >= 0.6743` AND `ev_r >= 0.25` AND `close_le_stop == 0`
     - **`STD` Tier:** `p_joint >= 0.5550` AND `ev_r >= 0.25` AND `close_le_stop == 0`
     - **`SKIP`:** All remaining setups
4. **Model Serialization & Reload Parity (`export_v3_model.py`):**
   - Trained `artifacts/holdout_bundle/` strictly on `<= 2023-12-31` (`190` locked features; learned weights: `LightGBM 48.3%`, `CatBoost 39.4%`, `Logistic 12.3%`, `MLP 0.0%`; `n_lgb=318`, `n_cat=404`).
   - Verified reloaded disk bundle matches in-memory predictions to `< 1e-6` max abs diff.
5. **Single Locked `2024–2026` Holdout & Live Export (`holdout_v3.py`):**
   - Scored all `1,223` unseen `2024–2026` return bars **once** using `artifacts/holdout_bundle/` with zero retuning.
   - After writing `v3_holdout_report.txt`, trained and saved `artifacts/live_bundle/` on full history through `2026-latest` (`190` features; learned weights: `LightGBM 41.8%`, `CatBoost 37.5%`, `Logistic 20.7%`, `MLP 0.0%`; `n_lgb=344`, `n_cat=420`).
6. **Chart UI Integration (`RL/Model/bounce_score.py`):**
   - Set `MODEL_VERSION = "v3"` so the local React chart (`http://localhost:5173`) displays `model XX.X% · A+ taken`, `STD taken`, or `skipped`.

---

## 3. Feature Set (`216` Candidate → `190` Locked Features)

All features are scale-free ratios, percentages, or cross-sectional shares strictly knowable at `return_close`:

| Group | Source | Count | What It Captures |
|---|---|---:|---|
| Base Return, Day & Path Features | `deps/return_features_path.csv` | 133 | Zone drawing `ctx_*`, HTF D/W/M summaries, touch bar metrics, `sym_winrate`/`sym_n`, zone-day vs. return-day delta, approach path shape |
| Birth Extra (V2) | `deps/dataset_labeled.csv` | 7 | `p_accept`, `ctx_41`, `ctx_42`, `ctx_44`, `ctx_82`, `ctx_83`, `ctx_84` |
| V2 Return-Bar Microstructure & 2h Breadth | `deps/v2_features.py` | 30 | Touch footprint (`delta`, `poc`, `absorption`), penetration/close geometry, TOD volume (`rel_vol_tod`), 2h approach sequence, 60-bar swings, 2h NIFTY-100 breadth & relative strength |
| **NEW — Prior-Day & Weekly NIFTY-100 Breadth** | `v3_features.py` | 5 | `mkt_d_above_ema20`, `mkt_d_above_ema50`, `mkt_d_ret5_med`, `mkt_d_breadth_chg5`, `mkt_w_above_ema20` (strictly shifted `< bar.date` — zero intraday leakage) |
| **NEW — Overhead Resistance & Target-Cap** | `v3_features.py` | 8 | `ema20_blocks_target`, `ema50_blocks_target`, `target_to_ema20_r`, `target_to_ema50_r`, `close_to_ema50_atr`, `ema20_slope5_atr`, `ema50_slope10_atr`, `target_to_swing_high20_r` |
| **NEW — Touch & Zone Microstructure** | `v3_features.py` | 10 | `touch_wick_rej_ratio`, `touch_close_loc`, `touch_vol_contraction`, `touch_open_gap_atr`, `touch_close_above_entry`, `close_vs_mid_zone_r`, `bars_since_zone_log`, `risk_pct_price`, `reward_pct_price`, `penetration_x_absorption` |
| **NEW — Unused Birth HTF & Visit Freshness** | `deps/dataset_labeled.csv` | 23 | `bars_since_touch`, `atr_pctile_100`, `volume_vs_avg`, `daily/weekly/monthly` ATR %, EMA20/50 dist, swing high/low ATR, `n_visits`, `bars_since_visit` |

*(26 redundant near-duplicate features with `|r| > 0.98` on pre-2024 open trades were pruned automatically, leaving `190` locked features in `v3_config.json`.)*

---

## 4. Which Thing Does What (Complete File Inventory)

### A. Core V3 Scripts (`RL/Model/job 1/v3/`)
| File | What It Does |
|---|---|
| `v3_features.py` | Computes all new V3 causal features: prior-day/weekly NIFTY-100 breadth (`build_htf_market_breadth`) and per-row resistance/microstructure features (`extract_v3_extra_features`). |
| `build_v3_features.py` | Builds the pre-2024 training feature matrix (`v3_features_pre2024.csv`) strictly from `deps/` + `RL/data`. |
| `test_v3_standalone.py` | Audits every V3 script to prove zero path references or imports pointing to legacy `v2/` or `testing/`. |
| `test_v3_leakage.py` | Truncates real stock bar series at `return_close` and verifies exact float equality (`full == truncated`), plus asserts `mfe_r` / label columns never leak in. |
| `train_v3.py` | Runs expanding walk-forward `2019–2023` OOF training, collinearity pruning, 3-family ensemble fitting, Platt calibration, two-tier gate selection, and writes `v3_oof_scores.csv`, `v3_config.json`, `v3_compare_report.txt`. |
| `export_v3_model.py` | Trains and serializes `artifacts/holdout_bundle/` (`<= 2023-12-31`) onto disk and verifies `< 1e-6` reload parity via `predict_v3.py`. |
| `predict_v3.py` | Clean inference class `V3BounceModel(bundle_dir)` that loads saved `.txt`, `.cbm`, `.joblib`, and `bundle_meta.json` artifacts and outputs `p_raw`, `p_cal`, `p_surv`, `p_joint`, `ev_r`, `taken`, `tier`. |
| `holdout_v3.py` | Runs the single locked `2024–2026` holdout test using `artifacts/holdout_bundle/`, writes `v3_holdout_scores.csv` & `v3_holdout_report.txt`, and then trains & saves `artifacts/live_bundle/` through 2026. |
| `v3_colab.ipynb` | Self-contained Google Colab notebook that mounts Drive / `/content`, extracts archives (`.zip` & `.rar`), writes & runs all V3 steps, and zips outputs to `v3_results.zip`. |

### B. Self-Contained Dependencies (`RL/Model/job 1/v3/deps/`)
| File | What It Does |
|---|---|
| `return_bars.py` | Exact first-fill return bar finder (`_first_fill`) matching Plan 1 / `manual_label.py` rules. |
| `build_return_features.py` | Touch-bar base feature helpers (`HTF_NAMES`, `ZONE_CTX`, `_touch`). |
| `holdout_2024.py` | 2024–2026 return-bar discovery (`_test_returns`) and causal per-symbol win-rate history (`_history`). |
| `v2_features.py` | V2 footprint, TOD volume, 2h approach, 60-bar swing, daily picture, path shape, and 2h NIFTY-100 breadth helpers. |
| `dataset_labeled.csv` | Master `4,203`-row manual zone dataset (`dataset_v2.csv` + `y_bounce_any`). |
| `return_bars.csv` | Pre-2024 `return_index` mapping for filled zones. |
| `return_features_path.csv` | Pre-2024 base 114 + 13 day + 6 path feature table. |
| `v2_oof_scores.csv` & `v2_holdout_scores.csv` | Frozen V2 baseline predictions used solely for side-by-side benchmarking. |

### C. Serialized Model Bundles (`RL/Model/job 1/v3/artifacts/`)
Both **`holdout_bundle/`** (trained `<= 2023-12-31`, for backtesting) and **`live_bundle/`** (trained through `2026-latest`, **your production model**) contain the same 13 files:

| File Inside Bundle | Role |
|---|---|
| `surv_lgb.txt` & `surv_cat.cbm` | Stage 1 survival models (`LightGBM` + `CatBoost`) predicting `p_surv`. |
| `open_lgb_seed{23,42,77}.txt` | Stage 2 LightGBM 3-seed boosters (`318` / `344` trees). |
| `open_cat_seed{23,42,77}.cbm` | Stage 2 CatBoost 3-seed symmetric-tree models (`404` / `420` trees). |
| `open_lr.joblib` | Stage 2 `SimpleImputer + QuantileTransformer + LogisticRegression` pipeline. |
| `open_mlp_seed{23,42,77}.joblib` | Stage 2 regularized MLP pipelines (weight auto-set to `0.0` by inner CV). |
| `calibrator.joblib` | Platt calibration logistic regressor (`p_raw -> p_cal`). |
| `bundle_meta.json` | Exact `190` feature names, learned blend weights, `p_std`, `p_a_plus`, `e_min`, `cost_r`, seeds, and training date cutoff. |

### D. Outputs & Chart Integration
| File | Role |
|---|---|
| `v3_config.json` | Locked V3 hyperparameters, `190` features, fold diagnostics, and frozen `STD`/`A+` gates. |
| `v3_oof_scores.csv` | `2019–2023` out-of-fold predictions (`2,074` rows). Read by `RL/Model/bounce_score.py` for pre-2024 chart badges. |
| `v3_holdout_scores.csv` | `2024–2026` locked holdout predictions (`1,223` rows). Read by `RL/Model/bounce_score.py` for 2024+ chart badges. |
| `v3_compare_report.txt` | Full `2019–2023` OOF benchmark table vs. V2. |
| `v3_holdout_report.txt` | Full `2024–2026` locked holdout benchmark table vs. V2. |
| `RL/Model/bounce_score.py` | Chart score loader (`MODEL_VERSION = "v3"`) powering the `model XX.X% · A+ taken / STD taken / skipped` badge on `http://localhost:5173`. |

---

## 5. Verified Benchmark Results (V3 vs. V2)

### A. Pre-2024 Walk-Forward OOF (`2019–2023`, `n = 2,074`)
| Slice | Model | Taken | TP | TN | FP | FN | Acc | BalAcc | MCC | Prec | AUC | Exp R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (`n=2,074`)** | V2 Baseline | 940 | 708 | 884 | 232 | 250 | 76.76% | 76.56% | 0.5319 | 75.32% | 0.8532 | 2.219 |
| **ALL (`n=2,074`)** | **V3 Standard (`STD+A+`)** | **901** | **685** | **900** | **216** | **273** | 76.42% | 76.07% | 0.5245 | **76.03%** | **0.8574** | **2.295** |
| **ALL (`n=2,074`)** | **V3 `A+` Tier** | **464** (`22.4%`) | — | — | — | — | — | — | — | **83.19%** | — | **2.585** |
| **OPEN (`same_bar=0, n=1,465`)** | V2 Baseline | 868 | 641 | 361 | 227 | 236 | 68.40% | 67.24% | 0.3440 | 73.85% | 0.7289 | 2.162 |
| **OPEN (`same_bar=0, n=1,465`)** | **V3 Standard (`STD+A+`)** | **828** | **613** | **373** | **215** | **264** | 67.30% | 66.67% | 0.3296 | **74.03%** | 0.7217 | **2.210** |
| **OPEN (`same_bar=0, n=1,465`)** | **V3 `A+` Tier** | **414** (`28.3%`) | — | — | — | — | — | — | — | **81.16%** | — | **2.541** |

### B. Locked Unseen Holdout (`2024–2026`, `n = 1,223`, Zero Retuning)
| Slice | Model | Taken | TP | TN | FP | FN | Acc | BalAcc | MCC | Prec | AUC | Exp R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (`n=1,223`)** | V2 Baseline | 541 | 411 | 561 | 130 | 121 | 79.48% | 79.22% | 0.5834 | 75.97% | 0.8808 | 2.398 |
| **ALL (`n=1,223`)** | **V3 Standard (`STD+A+`)** | **530** | **413** | **574** | **117** | **119** | **80.70%** | **80.35%** | **0.6073** | **77.92%** | **0.8869** | **2.503** |
| **ALL (`n=1,223`)** | **V3 `A+` Tier** | **363** (`29.7%`) | — | — | — | — | — | — | — | **84.57%** | — | **2.648** |
| **OPEN (`same_bar=0, n=870`)** | V2 Baseline | 507 | 379 | 246 | 128 | 117 | 71.84% | 71.09% | 0.4235 | 74.75% | 0.7825 | 2.308 |
| **OPEN (`same_bar=0, n=870`)** | **V3 Standard (`STD+A+`)** | **497** | **380** | **257** | **117** | **116** | **73.22%** | **72.66%** | **0.4534** | **76.46%** | **0.7848** | **2.404** |
| **OPEN (`same_bar=0, n=870`)** | **V3 `A+` Tier** | **332** (`38.2%`) | — | — | — | — | — | — | — | **83.13%** | — | **2.517** |

- 2024–2026 V3 Precision 95% month-block CI: `[0.7309, 0.8239]` (ALL), `[0.7176, 0.8101]` (OPEN).
- 2024–2026 V3 Expected R 95% month-block CI: `[2.251, 2.787]` (ALL), `[2.158, 2.690]` (OPEN).

### C. 8-Year Stability (`2019–2026`, `A+` Tier Above 80% Every Single Year)
| Year | Split | Total Rows | STD+A+ Taken | Acc (ALL) | Prec (STD+A+) | `A+` Count | **`A+` Win Rate** | Exp R (STD+A+) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 | OOF | 405 | 183 | 74.32% | 74.86% | 7 | **85.7%** | 2.150 |
| 2020 | OOF | 437 | 177 | 78.95% | 79.66% | 101 | **83.2%** | 2.658 |
| 2021 | OOF | 385 | 161 | 77.66% | 78.26% | 118 | **83.1%** | 2.697 |
| 2022 | OOF | 435 | 200 | 75.40% | 71.50% | 128 | **81.2%** | 1.994 |
| 2023 | OOF | 412 | 180 | 75.73% | 76.67% | 110 | **85.5%** | 2.062 |
| **2024** | **Holdout** | 432 | 184 | **80.79%** | **78.26%** | 123 | **86.2%** | 2.410 |
| **2025** | **Holdout** | 432 | 194 | **81.48%** | **79.38%** | 133 | **86.5%** | 2.654 |
| **2026** | **Holdout** | 359 | 152 | **79.67%** | **75.66%** | 107 | **80.4%** | 2.424 |

---

## 6. Forensic Anti-Cheating & Live-Execution Audit (`2024–2026`)

An adversarial live-execution audit was run on `v3_holdout_scores.csv` against raw 2-hour bars in `RL/data`:

1. **Zero Symbol Cherry-Picking:** V3 traded **93 of 94 symbols** (`same_bar=0`), with **90 of 93 (`96.8%`)** achieving `>= 50%` win rate and a **median per-symbol win rate of `80.0%`**.
2. **Calibration Check (Why `50–55.5%` Setups Are Skipped):**
   - `50.0%–55.5%` band (`SKIP`): actual win rate is **`49.3%`** (`2019–2023`) and **`34.4%`** (`2024–2026`: `22 wins / 42 losses`). Skipping this band prevents absorbing ~65% stop-outs.
   - `55.5%–67.4%` band (`STD`): actual win rate is **`68.3%`** (`OOF`) / **`63.5%`** (`Holdout`).
   - `67.4%+` band (`A+`): actual win rate is **`83.2%`** (`OOF`) / **`84.6%`** (`Holdout`).
3. **Brutal Next-Bar-Open Live Simulation (`same_bar=0`, entering at `next_bar.open` after `return_close`, conservative stop-first tie-break, `-0.10R` cost):**
   - **ALL OPEN `STD+A+` (`462` filled, `35` gapped):** **`74.5%` real win rate**, **`+0.86R` real Net Exp R** (median entry shift `+0.83R` above `plan.entry`).
   - **ALL OPEN `A+` (`300` filled, `32` gapped):** **`80.7%` real win rate**, **`+0.60R` real Net Exp R** (median entry shift `+1.05R`).
   - **Day-6+ Only (`win/loss`, excluding `premature_entry`) OPEN `A+` (`201` filled):** **`71.1%` real win rate**, **`+0.44R` real Net Exp R**.
4. **Key Takeaway for Job 2:** V3's bounce edge is genuine, but entering late at `next_bar.open` gives up `~0.83–1.05R` of slippage on fixed `1.0x T1`. **Job 2 (Step A5 Turnaround-Low/Entry + Step A5.5 Pre-Stop Upside/Runners)** directly targets that slippage and post-`T1` upside gap.

---

## 7. Quick Live Usage (`predict_v3.py`)

```python
from pathlib import Path
import sys

V3_DIR = Path(r"c:\Users\HP\Desktop\Project Broker Model\RL\Model\job 1\v3")
sys.path.insert(0, str(V3_DIR))

from predict_v3 import V3BounceModel

model = V3BounceModel(V3_DIR / "artifacts" / "live_bundle")
# `features_df` must contain the 190 columns listed in bundle_meta.json + `close_le_stop` + `touch_rr`
preds = model.predict_df(features_df)
# Columns returned: p_raw, p_cal, p_surv, p_joint, ev_r, taken, tier ("A+" | "STD" | "SKIP")
```
