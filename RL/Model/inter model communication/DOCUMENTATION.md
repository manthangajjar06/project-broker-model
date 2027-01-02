# Inter-Model Communication (IMC V2) — Complete Technical Documentation & Engineering Guide

> **Location:** `RL/Model/inter model communication/`
> **Universe:** NIFTY-100 Equities (`100` stocks, NSE 2-Hour OHLCV + Optional Footprint CSVs in `RL/data/`, spanning `2015-02-02` to `2026-11-13`)
> **Isolation Guarantee:** Completely standalone experimental & inference workspace. Never modifies frozen production folders (`RL/Model/job 1/`, `RL/Model/job 2/`, `RL/Model/dataset.csv`, `RL/Model/bounce_score.py`, `RL/Model/job2_score.py`).

---

## Table of Contents

1. [Executive Summary & Core Philosophy](#1-executive-summary--core-philosophy)
2. [End-to-End Architecture & How Every Model Communicates](#2-end-to-end-architecture--how-every-model-communicates)
3. [Complete Directory & File Inventory](#3-complete-directory--file-inventory)
4. [Standalone Frozen Models & Independent Harnesses (`job 1/`, `job 2/`, `v2_live_bundle/`)](#4-standalone-frozen-models--independent-harnesses)
5. [Deep-Dive into Every Pipeline Layer (Phases A–C + Optional Phase D & Stage 2)](#5-deep-dive-into-every-pipeline-layer)
6. [Exact Feature Dictionaries (Job 1 `34` Features & Job 2 / IMC `25` Features)](#6-exact-feature-dictionaries)
7. [Entry, Stop-Loss, Sweep-Floor Alert & Decoupled Exit Mechanics](#7-entry-stop-loss-sweep-floor-alert--decoupled-exit-mechanics)
8. [Anti-Leakage Contracts, Validation Math & Integrity Test Suites](#8-anti-leakage-contracts-validation-math--integrity-test-suites)
9. [Verified Empirical Benchmarks & Honest Scientific Diagnosis](#9-verified-empirical-benchmarks--honest-scientific-diagnosis)
10. [Human Feedback Loop & Blind Replay (`imc_feedback_loop.py`)](#10-human-feedback-loop--blind-replay)
11. [Chart UI Integration (`RL/RL/` React + Vite `V2 IMC` Strip)](#11-chart-ui-integration)
12. [Live Broker / Zerodha Kite Deployment Guide (Plain 2h OHLCV Compatible)](#12-live-broker--zerodha-kite-deployment-guide)
13. [Command Reference (Run, Export, Verify, Package)](#13-command-reference)

---

## 1. Executive Summary & Core Philosophy

The **`inter model communication/`** folder unifies a **multi-specialist, strictly causal, zero-leakage trading & probability engine** built on top of NSE NIFTY-100 2-hour demand zones (`DBR` — Drop-Base-Rally, and `RBR` — Rally-Base-Rally).

### Why This Workspace Exists
Before V2 IMC, two legacy production systems existed separately:
1. **Legacy Job 1 V3 (`RL/Model/job 1/v3/`):** Scored bounce-back probability on manually labeled Entry/SL/Target prices (`dataset.csv`). Forensic audit proved zero Python lookahead bugs, **but** severe **manual-price hindsight bias**:
   - A 1-line zero-ML random-walk barrier ratio $P_{\text{RW,close}} = (\text{touch\_close} - \text{stop}) / (\text{target} - \text{stop})$ scored `0.8145` AUC overall (`0.7095` on clean rows), beating V3's 191-feature model (`0.6964`).
   - `38.3%` (`148/386`) of V3 `A+` winners had already hit target on the touch bar itself.
   - `36.8%–39.9%` of V3 winners wicked `> 90%` toward the manually placed stop-loss (`19.4%` within `<= ₹0.10`).
   - Therefore, V3's `83.2%–84.6%` headline `A+` win rate was **not** honest live accuracy.
2. **Legacy Job 2 Run #6 (`RL/Model/job 2/`):** A 100% causal closed-loop swing engine (`A5-R` + `Mode L1` + `struct_clearance` + `P4_SWING_SAFE`) that served as the verified production champion (`+0.170R` pre-2024 OOF, `+0.1104R–+0.1116R` locked `2024–2026` holdout), **but** suffered from:
   - `40.9%` of pre-2024 local data (`2015–2018`) discarded by a 3-year company-age filter.
   - No Daily/Weekly demand/supply zone lifecycle awareness.
   - Unsigned 3:1 footprint imbalance bug (`snapshot.py#L233`).
   - `+0.50R` breakeven choke on `P4_SWING_SAFE` cutting off runners early.
   - No NIFTY-100 sector-weakness / peer-rollover portfolio cap.

### What V2 IMC Solves
- **True Specialist Separation:** Instead of stacking noisy predictions of the same 2h OHLCV candles (which caused V1 IMC to fail), V2 gives each specialist layer **strictly orthogonal information** (2h Structure → HTF Daily/Weekly Lifecycle → Signed Orderflow/VPIN → NIFTY-100 Sector Clustering → Weekly Sequence Factor → Decision/Exit Engine → Human Feedback).
- **100% Causal & Zero Hindsight:** Every calculation at bar `t` reads strictly `bars[:t + 1]` and strictly completed prior Daily/Weekly bars (`< bar.date`). Every outcome simulator scans strictly `j >= fill_index + 1` (never reading `bars[fill_index].high`).
- **Independent Models, Clean Communication:**
  - `job 1/` contains the standalone frozen **Job 1 Causal Bounce-Back Model** (`1R` and `2R`, `P_RW = 0.5000`, zero hindsight) with its own independent `predict_job1.py` harness.
  - `job 2/` contains the standalone frozen **Job 2 / V2 Smart Entry-Exit Model** (`P4_DECOUPLED` and `P3_25`, plus tight-SL sweep-floor alerts) with its own independent `predict_job2.py` harness.
  - Everything outside `job 1/` and `job 2/` handles **data extraction, feature generation, cross-model orchestration, portfolio risk caps, bandit routing, human feedback, verification suites, and Colab packaging**.

---

## 2. End-to-End Architecture & How Every Model Communicates

Communication between layers is **strictly one-way and causal** (no circular price-wiggling against Job 1 probability, which would only trade away Risk:Reward via barrier geometry without creating real expectancy).

```mermaid
flowchart TD
    RAW["RL/data: 100 NIFTY-100 2h CSVs (OHLCV + Optional Footprint)"] --> ZDET

    subgraph S0 ["Layer 0 — Frozen Zone Detection & Causal Anchors"]
        ZDET["zones.py + score.py + Frozen model.txt (p_accept >= 0.55)"]
        ZDET --> ANC["Causal Anchors: uoc_high, true_zone_low, fill_datr, Mode L1 Confirmation"]
    end

    ANC --> SP1
    ANC --> SP2
    ANC --> SP3
    ANC --> SP4

    subgraph SP ["Layer 1 — Strictly Orthogonal Specialist Engines"]
        SP1["HTF Lifecycle (v2_htf_zones.py): 46 Daily/Weekly Demand & Supply Features"]
        SP2["Orderflow & Sector (v2_footprint_sector.py): 14 Signed FP/VPIN + 7 NIFTY-100 Sector Features"]
        SP3["Multi-TF Sequences (v2_sequences.py): Slot-Norm 2h/Daily/Weekly + Weekly Rocket Factor"]
        SP4["Structural Clearance & A5-R: Daily>EMA200, 2h EMA50/20 Clear, q85 Sweep Floor"]
    end

    SP1 --> J1
    SP2 --> J1
    SP4 --> J1

    SP1 --> J2
    SP2 --> J2
    SP3 --> J2
    SP4 --> J2

    subgraph MODS ["Layer 2 — Independent Frozen Models (artifacts/v2_live_bundle/ & job 1/ + job 2/)"]
        J1["job 1/predict_job1.py: Causal Bounce 1R & 2R (LGBM .txt + Quantile-L2 + ExtraTrees + Calibrator)"]
        J2["job 2/predict_job2.py: V2 Smart Entry-Exit P4 & P3_25 (LGBM .txt + L2 + ET + Calibrator + Tight-SL Alert)"]
    end

    J1 --> DEC
    J2 --> DEC

    subgraph EXEC ["Layer 3 — Portfolio Risk Gate, Exit Routing & Human Loop"]
        DEC["Decision & Portfolio Gate: STD+A+ Tier + q25 ML Floor + Max-8 Open + Weak-Sector Cap (Max-1 if RS<0)"]
        DEC --> EXIT["Decoupled Exits (v2_decoupled_simulators.py) or K=4 LCB Exit Bandit (v2_exit_bandit.py)"]
        EXIT --> FB["Human Feedback Loop (imc_feedback_loop.py): Blind Replay + Live Override Ledger + Safe Retrain"]
    end
```

### Exact Step-by-Step Lifecycle of One Demand Zone
1. **Birth (`t_birth`):** Frozen `model.txt` detects a 2-hour `DBR` or `RBR` demand zone. If `p_accept >= 0.55`, the zone is tracked and its causal anchors (`uoc_high`, `true_zone_low`, `birth_datr`) are locked.
2. **Return / Touch (`fill_index`):** Price drops back and touches the zone on bar `fill_index`. **Mode L1** waits for bar `fill_index` to **close** before making any decision.
3. **Actionability Gate:** Must pass `same_bar == 0`, `close > stop_price`, and anti-chasing `close_above_entry <= 0.65R`.
4. **Structural Clearance Tier (`A+` / `STD` / `SKIP`):**
   - `STD`: Daily close `> 200 EMA` AND `2h EMA 50` does not block overhead.
   - `A+`: `STD` AND `2h EMA 20` is also clear overhead.
   - `SKIP`: Fails structural clearance.
5. **Specialist Feature Assembly (Strict `bars[:fill_index + 1]`):**
   - `v2_htf_zones.py` computes 46 scale-free Daily/Weekly zone-lifecycle & opposing supply features.
   - `v2_footprint_sector.py` computes 14 signed footprint/VPIN features (safely `0.0` on plain OHLCV) + 7 leave-one-out NIFTY-100 sector features.
   - `v2_sequences.py` computes the retained Weekly sequence log-odds factor (`seq_weekly_mr_logit_p3`).
6. **Independent Model Scoring:**
   - **Job 1 (`job 1/predict_job1.py`)** outputs calibrated causal `1R` and `2R` bounce-back probabilities.
   - **Job 2 (`job 2/predict_job2.py`)** outputs calibrated `P4_DECOUPLED` and `P3_25` win probabilities + flags a **`SL TOO TIGHT` / `q85 Sweep Floor` alert** if a manual SL is too close.
7. **Portfolio & Execution Gate:**
   - Applies `STD+A+` + `q25` ML floor + **`Max-8` concurrent cap** + **NIFTY-100 Weak-Sector Cap** (max `1` open trade in any sector with `sec_peer_rs_20d < 0`, max `2` otherwise).
   - Enters at the **open of bar `fill_index + 1`** (`live_entry`) with a `2.5× Daily ATR` zone-anchored stop-loss and manages the exit mechanically via **`P4_DECOUPLED`**, **`P3_25`**, or the **`K=4` LCB Exit Bandit**.

---

## 3. Complete Directory & File Inventory

### 3.1 Top-Level Core Infrastructure & Contracts
| File | Size | Exact Role |
|---|---:|---|
| `imc_paths.py` | 3.5 KB | Single source of truth for `IMC_DIR`, `RL_ROOT`, `DATA_DIR`, `JOB1_V3_DIR`, `JOB2_DIR`, `JOB2_DEPS_DIR`, `ARTIFACTS_DIR`, `FEEDBACK_DIR`, `COMPOSITE_KEY_COLS = ["symbol", "decided_at", "zone_start", "zone_end"]`, frozen Run #6 baseline constants, `ensure_sys_paths()`, and `resolve_csv_path()`. Supports `RL_ROOT` / `IMC_DATA_DIR` env overrides for Colab. |
| `imc_contracts.py` | 13.9 KB | Hard anti-leakage contract enforcement: defines banned feature sets (`MACRO_LEVEL_BAN_COLS`, `SWING_GEOMETRY_CHEAT_COLS`, `FORBIDDEN_CAUSAL_COLS`, manual/hindsight price cols) and exposes `assert_no_banned_features(cols, context)` called by every training and feature script. |
| `imc_simulators.py` | 33.0 KB | Exact Mode L1 baseline simulators (`P4_SWING_SAFE` & `P3_SWING_RUNNER`) with machine-precision parity (`2.22e-16`) against frozen Job 2 Run #6, stop-first conservative tie-breaking, `25 bps` / `0.10R` cost accounting, and strict `j >= fill_index + 1` scanning. |
| `imc_feedback_loop.py` | 50.3 KB | Standalone human-in-the-loop feedback engine: creates deterministic SHA-256 zero-future-bar blind-replay snapshots, logs pre-outcome human TAKE/SKIP overrides (rejecting hindsight overrides), grades both model and human sides post-resolution, and enforces `min_verified = 30` before safe retraining. Includes `--self-test` (`5/5` checks). |
| `build_colab_package.py` | 17.9 KB | Deterministic Google Colab packager (`inter_model_comm_code.zip`) with `--verify-extract` (extracts to temp dir, verifies `RL/data` exclusion, verifies `RL/RL/src/model/model.txt`, and runs isolated subprocess imports on every module). |

### 3.2 V2 Phase A — Causal Data Expansion, Validation Hygiene & Decoupled Exits
| File | Size | Exact Role |
|---|---:|---|
| `v2_validation_utils.py` | 79.0 KB | Complete anti-overfitting & validation library: `PurgedEmbargoedKFold`, `CombinatorialPurgedCV(n_groups=10, k_test_groups=2, embargo_calendar_days=28)` (`45` splits → `9` complete stitched OOS paths), `assert_zero_fold_overlap()`, `compute_cscv_pbo()`, `TrialLedger` (strict budget enforcement `<= 35`), `compute_honest_dsr()`, `compute_icc_uniqueness_weights()` ($u_i^{\text{ICC}} \cdot (0.25 + \min(|r_{\text{clean}}|, 2.5))$), `compute_full_ml_scorecard()`, and `format_scorecard_table()`. |
| `v2_decoupled_simulators.py` | 61.7 KB | Decoupled `fill_datr` exit simulators eliminating the `+0.50R` breakeven choke: `P4_DECOUPLED` (`1.5×/2.0×/2.5× dATR`), `P3_DECOUPLED` (fixed TP & chandelier trail), and causal Swing `Mode L2` pullback entry (`max_wait = 4` bars, bid `uoc_high + 0.15 * fill_datr`, runaway cancel `+1.10 * fill_datr`). Includes `_safe_clock_str()` handling NSE's `2017-07-10 12:30` glitch bar. |
| `v2_expand_pre2024_dataset.py` | 82.6 KB | Runs causal `zones.py` + `score.py` + frozen `model.txt` (`p_accept >= 0.55`) across all `100` `RL/data` CSVs strictly `< 2024-01-01` with 1-year warmup, unlocking `2016–2018` (`+1,298` accepted zones, `+67.7%` actionable trades `1,084 → 1,818`, `+72.6%` `STD+A+` `365 → 630`). Outputs `v2_causal_pre2024.csv` (`2,801 × 343`) and `v2_phase_a_report.txt`. |
| `test_v2_integrity.py` | 69.4 KB | **8-Check Hard-Fail Phase A Gate-0 & Gate-A Suite:** truncation (`<= 1e-12`), `bars[fill_idx].high=1e6` invariance (`0.0`), synthetic Mode L2 checks, fixed-cost `r10` vs `r25` tie-break check, CPCV zero-overlap, Run #6 parity, pre-2024 fence, and production isolation. |

### 3.3 V2 Phase B — Orthogonal Structural Alpha, Causal Job 1 Bounce & Payoff-Aware Targets
| File | Size | Exact Role |
|---|---:|---|
| `v2_htf_zones.py` | 103.1 KB | Daily & Weekly Demand/Supply Zone Lifecycle engine (`EnrichedPeriodBar` summing constituent orderflow, holiday-safe `< current_monday` Weekly clock, `1..3`-base `DBR/RBR/RBD/DBD` detector, `16` birth features + $Q_{\text{birth}}$, `17` hysteresis evolution features, Blue-Sky MNAR supply proximity, 3-channel Hawkes/DeepSets aggregator, read-only `htf_live_*`). Outputs `v2_htf_features_pre2024.csv` (`2,801 × 50`, `46` features). |
| `v2_footprint_sector.py` | 77.2 KB | Price-level footprint & NIFTY-100 sector engine: parses verified `<price>=<buy_vol>/<sell_vol>` footprint strings into `14` signed diagonal imbalance, CVD divergence, passive wick absorption, POC migration, and 10-bucket VPIN features; maps all `100/100` NIFTY-100 symbols to 10 sectors for leave-one-out `sec_peer_rs_20d`, `is_sec_rollover_1_2`, `is_washout_ge3`, and `simulate_sector_capped_concurrency()`. Outputs `v2_footprint_sector_pre2024.csv` (`2,801 × 26`). |
| `v2_feature_stability.py` | 36.8 KB | Merges Phase A + HTF + Footprint/Sector into `v2_features_pre2024.csv` (`2,801 × 411`) and executes the 4-stage pre-Optuna stability gate strictly on fixed-cost `r10` (Yearly Rank-IC `>= 75%` & `|ICIR| >= 0.50` → ONC Clustered MDA → within-year Boruta + L1 stability → `d <= 25`). Outputs `v2_selected_features.json` and `v2_feature_stability_report.txt`. |
| `v2_causal_bounce_dataset.py` | 32.0 KB | Read-only clone & causal re-labeling of `RL/Model/dataset.csv` (`4,203` rows) into `data/dataset_causal_bounce.csv` (`2,323 × 558` cols): strips all manual prices and hindsight labels, computes mechanical causal Entry/SL/Target (`P_RW_close_1r = 0.5000`, `0` touch-bar pre-hits), enriches with zone-evolution + HTF + footprint + sector features. |
| `v2_train_causal_bounce.py` | 30.3 KB | Trains the calibrated Causal Job 1 Bounce-Back probability models (`1R` and `2R`) via purged walk-forward OOF + reusable `CrossVennAbersCalibrator` (`monotone_llr=True`, `prior_shrink=0.20`). Outputs `v2_causal_bounce_oof.csv` and `v2_causal_bounce_report.txt`. |
| `v2_train_targets.py` | 43.3 KB | Payoff-aware targets benchmark on `CPCV(10, 2)` + expanding `2019–2023`: `|r10|`-weighted CS-BCE, 3-Class Ordinal Expected-R, 6-bin Discrete Competing-Risks Survival, Weekly `LGBMRanker`, and joint `P3_SWING_RUNNER` (`CORE_ORTHOGONAL_ANCHORS`, fold-centered Bayes-Factor LLR). Outputs `v2_phase_b_oof_scores.csv`, `v2_phase_b_targets_report.txt`, and `v2_phase_b_trial_ledger.json` (`10/15`). |
| `test_v2_phase_b_integrity.py` | 25.2 KB | **12-Check Hard-Fail Phase B Suite:** HTF multi-clock truncation (`0.0`), future mutation (`0.0`), intraday partial isolation, holiday week check, scale invariance `×7.31/×3.19`, zero NaN/Inf, `bars[fill_idx].high=1e6` (`0.0`), banned cols & 2024 fence, 100/100 sector map, causal bounce `P_RW=0.5000` & `ECE <= 0.030`, `r25` rejection, Gate B thresholds & isolation. |

### 3.4 V2 Phase C — Multi-TF Sequences, 6-Family Regime-Invariant Stack, Selective `A+`, Exit Bandit & Holdout
| File | Size | Exact Role |
|---|---:|---|
| `v2_sequences.py` | 63.1 KB | 4 causal sequence streams: Stream 1A trailing 2h `(N, 14, 64)` slot-normalized (fixing NSE's `15:15` 15-min sawtooth), Stream 1B full variable journey (`28` 3-Phase Pooling + `63` depth-2 Path Log-Signatures), Stream 2 Daily `(N, 11, 61)` (own `dATR_14`), Stream 3 Weekly `(N, 11, 53)` (own `wATR_14`) + fold-causal left-padded `CausalTS2VecEncoder` (`< val_year`). Retains only factors with OOF `AUC >= 0.525` & `>= 6/8` yrs+ (`seq_weekly_mr_logit_p3` retained at `0.5390`, `8/8` yrs+). |
| `v2_train_ensemble.py` | 54.2 KB | 6-family regime-invariant tabular stack (`TabPFN v2`, `TabICLv2`, PyTorch `TabMHybridNet` + `RealMLPResNet` with `_PLREmbedding`, `CatBoost` 2-stage GroupDRO, `LightGBM`/`XGBoost` analytic GroupDRO+V-REx custom `(grad, hess)`, and convex `Quantile-L2` GroupDRO+V-REx) with deterministic CPU fallbacks and uniform-shrunk simplex blending. Outputs `v2_phase_c_oof_scores.csv`, `v2_phase_c_ensemble_config.json`, `v2_phase_c_ensemble_report.txt`, and `v2_phase_c_trial_ledger.json` (`18/35`). |
| `v2_selective_aplus.py` | 21.2 KB | Honest `A+` selective classification gate: Purged Cross-Venn-ABERS `p0_rob` (worst-training-year prior shift), Conformal Selection (`FDR <= 0.18`, `w_VA <= 0.08`, `E[R] >= +0.15R`, `n_min = 40`), Online Adaptive Conformal Inference (ACI, `resolve_time < entry_time`), plus synthetic `AUC=0.65` self-test (`81.32%` precision verified). |
| `v2_exit_bandit.py` | 29.4 KB | Bounded `K=4` LCB-Pessimistic Contextual Exit/SL Bandit (`d <= 12`, `B = 50` monthly block-bootstrap, hard `cost_r_15 <= 0.065` action mask on `a_3`, `100%` OOD `12σ` fallback to safe `a_0` Run #6) + Offline Policy Evaluation (`SNIPS`, `DR`, `SWITCH-DR`, propensity floor `>= 0.05`). |
| `v2_holdout.py` | 91.9 KB | Single-shot locked `2024–2026` holdout evaluator (Stage 1 strict `<= 2023-12-31` freeze; Stage 2 causal `2024–2026` extraction with 10-row HTF prefix-slice parity `<= 1e-12` & Run #6 simulator parity; Stage 3 matched-cohort & full V2 scorecards + `5×` random-stock excess alpha). Supports `--dry-run-freeze` without opening `2024+` files. |
| `test_v2_phase_c_integrity.py` | 25.3 KB | **12-Check Hard-Fail Phase C Suite:** multi-clock seq truncation (`0.0`), future/partial mutation (`0.0`), scale invariance, SSL `< val_year` fence & AST BiGRU/TimesNet bans, retention rule, 6-family GroupDRO & `r25` reject, Venn-ABERS/ACI/AUC=0.65 proof, Bandit `d<=12` / cost gate / 100% OOD fallback, OPE accuracy, pre-2024 fence, Gate C thresholds, and production isolation. |

### 3.5 Frozen Export, Standalone Subfolders, Docs & Notebook
| Path | Contents | Exact Role |
|---|---|---|
| `v2_export_live_bundle.py` | 12.5 KB | Trains strictly `< 2024-01-01` and exports frozen LightGBM `.txt` + Quantile-L2 + ExtraTrees + calibrators for all 4 heads (`job1_bounce_1r`, `job1_bounce_2r`, `imc_p4`, `imc_p3`) into `artifacts/v2_live_bundle/` with `<= 1e-12` reload parity verification and `V2LiveBundle.load().predict_one(...)`. |
| `artifacts/v2_live_bundle/` | `17` files (`~1.4 MB`) | Complete frozen multi-model bundle (`4` `.txt` boosters, `12` `.joblib` models/calibrators, `bundle_meta.json`). |
| `job 1/` | `predict_job1.py` + `model/` (`9` files) | **Standalone independent Job 1 Causal Bounce harness & frozen models** (`job1_bounce_1r_*`, `job1_bounce_2r_*`, `job1_meta.json`). Zero external IMC imports. |
| `job 2/` | `predict_job2.py` + `model/` (`9` files) + `deps/` + shared `.py` helpers | **Standalone independent Job 2 / V2 Smart Entry-Exit harness & frozen models** (`imc_p4_*`, `imc_p3_*`, `job2_meta.json`), plus shared legacy-parity Python helpers (`anchors_sim.py`, `approach_features.py`, `quant_ml_utils.py`, `deps/v2_features.py`, etc.) imported by V2 pipelines. |
| `data/` | `dataset_causal_bounce.csv` (`19.2 MB`) | Causal zero-hindsight clone of `dataset.csv` (`2,323 × 558`). |
| `feedback/` | `sample_blind_replay_snapshot.json` | Deterministic SHA-256 blind-replay test fixture. |
| `inter_model_comm_colab.ipynb` | `168 KB` | Self-contained Google Colab GPU/CPU notebook running the entire pipeline end-to-end. |
| `implementation_plan.md`, `steps.md`, `investigation_report_v2.md`, `DOCUMENTATION.md` | Continuity & technical docs | Full project blueprint, execution log, 111-citation forensic investigation archive, and this complete engineering manual. |

---

## 4. Standalone Frozen Models & Independent Harnesses

All 4 exported heads use the exact same leak-free **3-family ensemble + prior-shrunk monotone calibration** (trained strictly `< 2024-01-01` on fixed-cost `r10`, verified reload parity **`1.256e-13 <= 1e-12`**):

1. **LightGBM Classifier** (`n_estimators=75, lr=0.03, max_depth=2, num_leaves=4, reg_lambda=30.0, colsample_bytree=0.60`) → saved as native human-readable **`.txt`** booster.
2. **QuantileTransformer + StandardScaler + L2 LogisticRegression** (`C=0.015`, `n_quantiles=80`, normal output) → saved as `_l2.joblib`.
3. **ExtraTreesClassifier** (`n_estimators=120, max_depth=4, min_samples_leaf=20..30, max_features=0.50`) → saved as `_et.joblib`.
4. **Bayes-Factor Log-Likelihood Ratio (LLR) Blend + Monotone Calibration:**
   $$\text{LLR}(x) = \frac{1}{3} \sum_{m \in \{\text{LGB}, \text{L2}, \text{ET}\}} \left(\operatorname{logit}(p_m(x)) - \operatorname{logit}(\pi_{\text{tr}})\right), \qquad \hat{p}_{\text{cal}}(x) = 0.80 \cdot f_{\text{iso}}(\text{LLR}(x)) + 0.20 \cdot \bar{y}_{\text{tr}}$$
   - Missing or NaN input features (e.g., footprint features when running on plain 2h broker OHLCV) automatically impute to the frozen training medians stored in `*_meta.json`.

### Exported Head Specifications
| Head Name | Folder(s) | Training Rows (`< 2024`) | Base Rate | Features | Target Definition |
|---|---|---:|---:|---:|---|
| `job1_bounce_1r` | `job 1/model/` & `artifacts/v2_live_bundle/` | `2,323` | `54.07%` | `34` | Causal mechanical `1:1` R:R bounce (`P_RW = 0.5000`) |
| `job1_bounce_2r` | `job 1/model/` & `artifacts/v2_live_bundle/` | `2,323` | `29.10%` | `34` | Causal mechanical `1:2` R:R bounce |
| `imc_p4` | `job 2/model/` & `artifacts/v2_live_bundle/` | `1,815` | `71.13%` | `25` | `r10_wide > 0` (`P4` zone-anchored swing bounce) |
| `imc_p3` | `job 2/model/` & `artifacts/v2_live_bundle/` | `1,815` | `51.35%` | `25` | `r10_p3_25 > 0` (`P3_25` `+1.5R` fixed runner target) |

### Independent Usage Examples (Python)
```python
# 1) Standalone Job 1 Causal Bounce (zero IMC dependency)
import sys
sys.path.insert(0, r"RL/Model/inter model communication/job 1")
from predict_job1 import Job1BounceModel

j1 = Job1BounceModel.load()
out1 = j1.predict({"cb_d_above_ema200": 1, "htf_d_anchor_is_mature_fresh": 1, "is_sec_rollover_1_2": 0})
# -> {'job1_bounce_1r_llr': ..., 'job1_bounce_1r_prob': 0.57..., 'job1_bounce_2r_llr': ..., 'job1_bounce_2r_prob': 0.29...}

# 2) Standalone Job 2 Smart Entry-Exit + Tight-SL Sweep Alert (zero IMC dependency)
sys.path.insert(0, r"RL/Model/inter model communication/job 2")
from predict_job2 import Job2SmartEntryExitModel

j2 = Job2SmartEntryExitModel.load()
out2 = j2.predict(
    features={"cb_d_above_ema200": 1, "cb_ema50_blocks_runner": 0, "sec_peer_rs_20d": 0.4},
    custom_entry=1080.0,
    custom_sl=1070.0,
    fill_datr=22.5,
    q85_sweep_floor=1062.0,
)
# -> {'imc_p4_prob': ..., 'imc_p3_prob': ..., 'sl_alert': True, 'sl_alert_msg': 'SL TOO TIGHT (<1.25x dATR): ...'}

# 3) Unified Bundle (both Job 1 & Job 2 in one call)
from v2_export_live_bundle import V2LiveBundle
bundle = V2LiveBundle.load()
all_scores = bundle.predict_one(features, custom_entry=1080.0, custom_sl=1070.0, fill_datr=22.5)
```

---

## 5. Deep-Dive into Every Pipeline Layer

### 5.1 Phase A — Causal Expansion (`2016–2023`) & Validation Hygiene
- Unlocks `314,534` previously dropped `2015–2018` local 2h bars (`769,668` strictly `< 2024-01-01` bars across `95` active symbols) with 1-year warmup (`higher.py#L105`), producing **`3,847` accepted zones**, **`2,801` filled rows**, **`1,818` Mode L1 actionable trades (`+67.7%` vs V1 `1,084`)**, **`630` `STD+A+` (`+72.6%`)**, and **`369` `A+`**.
- Eliminates Fold 2019 empty-training (`train_n: 0 → 612`).
- Replaces leaky shuffled inner CV with **`CPCV(10, 2)` (`28`-day calendar embargo, `45` splits → `9` complete 8-year OOS paths)** and correlation-adjusted uniqueness + return weighting (strictly fold-local on fixed-cost `r10`):
  $$u_i^{\text{ICC}} = \frac{1}{|\mathcal{T}_i|} \sum_{t \in \mathcal{T}_i} \frac{1}{1 + \hat{\rho}_{\text{tr}}(c_t - 1)}, \qquad \tilde{w}_i = u_i^{\text{ICC}} \cdot \left(0.25 + \min(|r_{\text{clean}, i}|,\, 2.50)\right)$$
  This reduces scratch `be_exit` weight share by `-55.3%` while amplifying real `stop_loss` (`+52.3%`) and `cap_target` (`+108.9%`) signals.

### 5.2 Phase B — HTF Zone Lifecycle, Signed Footprint, NIFTY-100 Sector Map & Payoff-Aware Targets
- **HTF Lifecycle (`v2_htf_zones.py`, `46` features):**
  - Holiday-safe NSE clocks: Daily completed `< bar.date` (or `>= 15:30`), Weekly completed `< current_monday`.
  - Generalized `1..3`-base Daily (`250`-bar active window) & Weekly (`150`-bar active window) Demand (`DBR/RBR`) & Supply (`RBD/DBD`) detector.
  - Timeframe-invariant birth quality score $Q_{\text{birth}} = \sigma(S_{\text{birth}}) \in (0, 1)$:
    $$S_{\text{birth}} = 0.30\,\text{clip}\!\left(\frac{\text{thrust\_atr}-1.0}{2.0},-1,2\right) + 0.25\,\left(\frac{\text{body\_ratio}-0.55}{0.35}\right) + 0.20\,\text{clip}\!\left(\log(1+\text{dep\_vol\_ratio})-0.7,-1,2\right) + 0.15\,\text{dep\_delta\_ratio} - 0.10\,\text{clip}\!\left(\text{base\_tightness\_atr}-0.8,-0.5,2\right)$$
  - Hysteresis retest state distinguishes **Mature Daily Fresh** (`age > 10d`, `exc >= 2.5 ATR`: **`77.8%` win / `+0.195R` P4 / `+0.360R` P3** actionable; **`87.5%` / `+0.295R` P4** in `STD+A+`) from **Co-formed Bull Traps** (`age <= 10d`: **`67.2%` / `-0.016R`**).
  - NaN-safe Blue-Sky opposing supply proximity: $\exp(-\max(0, S_{\text{near}} - P_{\text{now}}) / (\tau_{\text{tf}} A_{\text{tf}}))$ (`0.0` in Blue-Sky, zero median-imputation bug).
- **Signed Footprint & 10-Bucket VPIN (`v2_footprint_sector.py`, `14` features):**
  - Fixes `snapshot.py#L233`'s unsigned 3:1 bug on verified `<price>=<buy_vol>/<sell_vol>` footprint strings.
  - Computes `fp_cvd_leg_norm`, `fp_cvd_div_birth_to_touch`, `fp_cvd_approach_decel`, `fp_stacked_buy_imb_max`, `fp_stacked_sell_imb_max`, `fp_signed_diag_imb_net`, `fp_zone_band_mlofi`, `fp_passive_wick_absorb_eff`, `fp_upper_wick_trap_eff`, `fp_poc_migration_atr`, `fp_close_minus_poc_atr`, `fp_poc_delta_sign`, `fp_vpin_10b`, and `fp_signed_vpin_10b`.
- **NIFTY-100 10-Sector Map & Weak-Sector Portfolio Cap (`7` features):**
  - Covers `100/100` `RL/data` symbols (`FIN 23`, `IND_CAP 16`, `CONSUMER 13`, `POWER_ENERGY 12`, `AUTO 10`, `MAT_MET 9`, `HEALTH 8`, `IT 6`, `TELECOM 2`, `REALTY 1`).
  - Computes leave-one-out market-neutral `sec_peer_rs_20d`, `stock_vs_sec_pullback_5d`, `sec_peer_zone_touches_3d`, `is_sec_rollover_1_2` (`8/8` consistent negative years in `STD+A+`), and `is_washout_ge3`.
  - **Portfolio Rule (`simulate_sector_capped_concurrency`):** Global `Max-8` open positions; **Max-1 open per sector when `sec_peer_rs_20d < 0`**, Max-2 otherwise. Alone lifted `STD+A+` P4 `PF 1.473 → 1.617` and cut `P3` `MaxDD` by **`-35.4%`** (`23.80R → 15.38R`).

### 5.3 Phase C — Multi-TF Sequences, 6-Family Regime-Invariant Stack, Selective `A+` & `K=4` Bandit
- **Sequences (`v2_sequences.py`):** Slot-normalized 2h volume (eliminating NSE's `15:15` 15-min bar `3.4×` sawtooth), 3-Phase Causal Trajectory Pooling + exact depth-2 Path Log-Signatures, Daily/Weekly own-ATR tensors, and fold-causal left-padded `CausalTS2VecEncoder` (explicit AST bans against BiGRU and TimesNet FFT). Strict retention rule (`OOF AUC >= 0.525` & `>= 6/8` yrs+) retains **`seq_weekly_mr_logit_p3` (`AUC 0.5390`, `8/8` yrs+)**.
- **6-Family GroupDRO + V-REx Stack (`v2_train_ensemble.py`):** Minimizes worst-regime excess log-loss plus cross-year variance penalty:
  $$\Delta \mathcal{R}_e(\theta) = \mathcal{R}_e(\theta) - H(\pi_e), \qquad \mathcal{L}_{\text{inv}}(\theta) = \sum_{e} q_e \Delta \mathcal{R}_e(\theta) + \beta_{\text{rex}} \operatorname{Var}_e(\Delta \mathcal{R}_e(\theta)) + \lambda \|\theta\|_2^2$$
  Combines `TabPFN v2`, `TabICLv2`, `TabM/RealMLP-TD` (PyTorch CUDA/CPU with PLR embeddings), `CatBoost` (2-stage GroupDRO), `LightGBM`/`XGBoost` (analytic GroupDRO+V-REx), and convex `Quantile-L2` via uniform-shrunk simplex weights (`kappa=1.5`). Explicitly excludes retrieval models (`TabR`, `ModernNCA`) due to temporal drift. Cured V1's choppy-year inversion (`2020: 0.434 → 0.565`, `2022: 0.475 → 0.573`; `8/8` yrs `Excess LL <= 0` on CPU, `7/8` on Colab GPU).
- **Selective `A+` (`v2_selective_aplus.py`):** Declares `A+` only when `[p0_rob >= 1 - alpha_t] AND [s >= tau_FDR(alpha_t)] AND [p1 - p0 <= 0.08] AND [E[R] >= +0.15R]` with online causal ACI (`alpha_t` updated strictly when `resolve_time < entry_time`). Honestly abstains (`0` false claims) when real AUC `< 0.60`, and passes synthetic `AUC = 0.65` proof at `81.32%` precision (`n = 91`).
- **`K=4` LCB-Pessimistic Exit/SL Bandit (`v2_exit_bandit.py`):** Routes among 4 fixed arms (`a_0`: Run #6 `2.5× dATR P4_SWING_SAFE` safe fallback, `a_1`: `2.0× dATR P3_SWING_RUNNER`, `a_2`: `2.0× dATR P3_DECOUPLED` trail, `a_3`: `Mode L2 1.5× dATR P3_DECOUPLED` masked whenever `cost_r_15 > 0.065`) via $\arg\max_a (\hat{\mu}_{\Delta_a}(x) - \lambda_{\text{pess}} \hat{\sigma}_a(x))$ using `B = 50` monthly block-bootstraps and `100%` OOD fallback to `a_0`.

### 5.4 Phase D (External NSE Feeds) & Stage 2 (11-Trial ML Upgrades) — Verified Findings Archive
During full local CPU R&D (`64/64` integrity checks, `TrialLedger 35/35`), we also fetched and ablated external NSE data (`261,285` ISIN-stitched 3-era Bhavcopy delivery rows across `100/100` symbols, `4,346` point-in-time SEBI Reg-29 earnings meetings with `0.00%` missing timestamps, and `2,918` FII/DII FAO Participant OI proxy rows) plus 7 ML upgrades (`T1–T11`):
- **Phase D Gate D (`PASS`, `24/35` trials):** `B4_D5` lifted `P4_DECOUPLED` to `+0.2398R / PF 1.777`, and `B3_D2` (SEBI Reg-29 earnings blackout `<= 2` trading days + negative PEAD gap veto) lifted `P3_25` to `+0.3174R / PF 1.768`. Multi-year consistent features: `last_earnings_gap_datr` (`7/8` yrs+), `deliv_approach_asym_5d` (`7/8` yrs+ P4), `deliv_rupee_ratio_20d` (`ICIR -1.09/-1.04`), and `earn_days_to_next` (`ICIR +0.88` P3).
- **Stage 2 ML Upgrades (`35/35` trials):**
  - **`T9_rank_topk` (`LGBMRanker`, `truncation_level=3`):** Best single upgrade — `P4 AUC 0.5381`, `P3 AUC 0.5481`, and `ml_p3_25_sc_q25` **`+0.3253R (+0.2626R@0.10R), +126.85R, PF 1.796, 9/9 CPCV paths beating Phase C, ExpWF=Y`**.
  - **`T7_expectile` (`tau=0.35` on `r10`):** Highest `ml_p4_dec25_sc_q25` (`+0.2415R, +93.93R, PF 1.782`).
  - **`T10_tail_veto` (Fast-SL `<= 15` bars + exact `100%`-aligned bar-level `q80 MAE_R`) + `T11` Combo:** Cut `MaxDD` on both tracks (`P4: 7.40R → 6.64R [-10.3%]`, `P3_25: 13.15R → 11.21R [-14.8%]`) with `P3_25` at `+0.3217R / PF 1.774` (`A+` tier `AUC 0.5789`).
  - **Honest Ceiling Proof:** Even with external NSE data and all 7 ML upgrades, pooled actionable OOF ROC-AUC topped out at `~0.548–0.558` (below `0.60`), proving the primary repeatable trading edge comes from **structural clearance + decoupled exits + sector/tail-risk discipline + payoff ranking**.

---

## 6. Exact Feature Dictionaries

### 6.1 Job 1 Causal Bounce (`job1_bounce_1r` & `job1_bounce_2r` — `34` Features)
| Group | Exact Feature Columns |
|---|---|
| **Trend & Structural Clearance (5)** | `cb_d_above_ema200`, `cb_d_ema50_gt_ema200`, `cb_d_ema200_dist_atr`, `cb_ema50_blocks_runner`, `cb_ema20_blocks_runner` |
| **Zone Geometry & Birth/Evolution (10)** | `cb_close_above_entry_r`, `cb_uoc_lower_wick_datr`, `cb_uoc_upper_wick_datr`, `cb_zone_height_datr`, `cb_leg_out_thrust_datr`, `cb_max_exc_before_fill_r`, `cb_bars_since_zone_log`, `cb_bars_since_visit`, `cb_q_birth_2h`, `cb_delta_evol_touch_minus_birth` |
| **Touch Bar Anatomy & Momentum (7)** | `cb_touch_body_pct`, `cb_touch_upper_wick_pct`, `cb_touch_lower_wick_pct`, `cb_touch_close_loc`, `cb_vol_ratio_2h`, `cb_ret20_datr`, `cb_ret3_atr2h` |
| **HTF Daily/Weekly Lifecycle (7)** | `htf_d_anchor_is_mature_fresh`, `htf_d_anchor_is_coformed`, `htf_d_curve_pos`, `htf_ltf_inside_w_frac`, `htf_w_anchor_absorption`, `htf_live_penetration_pct`, `htf_d_supply_proximity` |
| **Orderflow / Footprint (3)** | `fp_vpin_10b`, `fp_stacked_buy_imb_max`, `fp_cvd_div_birth_to_touch` |
| **NIFTY-100 Sector Regime (2)** | `is_sec_rollover_1_2`, `sec_peer_rs_20d` |

### 6.2 Job 2 / V2 IMC Decision (`imc_p4` & `imc_p3` — `25` Core Orthogonal Anchors)
| Group | Exact Feature Columns |
|---|---|
| **Clearance (3)** | `cb_d_above_ema200`, `cb_ema50_blocks_runner`, `cb_ema20_blocks_runner` |
| **Zone, Path & Regime Bridge (11)** | `uoc_lower_wick_datr`, `uoc_upper_wick_datr`, `zone_height_datr`, `target_span_datr`, `max_exc_before_fill_r`, `weekly_ema20_dist_atr`, `stock_rel_ret20_atr`, `cb_touch_body_pct`, `cb_touch_upper_wick_pct`, `path_approach`, `has_near_swing` |
| **HTF Daily/Weekly Lifecycle (6)** | `htf_d_anchor_is_mature_fresh`, `htf_d_anchor_is_coformed`, `htf_ltf_inside_w_frac`, `htf_w_anchor_absorption`, `htf_live_penetration_pct`, `htf_d_supply_proximity` |
| **Orderflow / Footprint (3)** | `fp_vpin_10b`, `fp_stacked_buy_imb_max`, `fp_cvd_div_birth_to_touch` |
| **NIFTY-100 Sector Regime (2)** | `is_sec_rollover_1_2`, `sec_peer_rs_20d` |

*(In Phase C `v2_train_ensemble.py` & `v2_holdout.py`, `P3_25` adds the `1` retained weekly sequence factor `seq_weekly_mr_logit_p3` → `26` features.)*

---

## 7. Entry, Stop-Loss, Sweep-Floor Alert & Decoupled Exit Mechanics

| Component | Exact Rule / Formula |
|---|---|
| **Mode L1 Entry** | Wait for touch bar `fill_index` to close (`close > stop_price`, `close_above_entry <= 0.65R`). Enter at **open of bar `fill_index + 1`** (`live_entry`). |
| **Zone-Anchored Stop-Loss** | `stop_price = true_zone_low - k * fill_datr` (`k = 2.5` standard; hard floor `>= 1.25× dATR` to prevent `25 bps` friction drag & noise stop-outs). |
| **Tight-SL / Sweep-Floor Alert** | In `job 2/predict_job2.py` & `V2LiveBundle.predict_one()`: triggers `sl_alert = True` if `(custom_entry - custom_sl) < 1.25 * fill_datr` OR `custom_sl > q85_sweep_floor`, recommending the safer `2.5× dATR` or below-sweep-floor stop level. |
| **`P4_DECOUPLED` (Balanced)** | `2.5× dATR` SL → lock `50%` & move SL to breakeven at `e + max(1.00 * fill_datr, 0.75 * risk)` → Chandelier trail `max(1.50 * fill_datr, 0.75 * risk)` → cap `e + max(6.50 * fill_datr, 3.00 * risk)` → max hold `160` 2h bars. |
| **`P3_25` Runner (Max Total R)** | `2.5× dATR` SL → **zero breakeven choke** → hold `100%` to fixed **`+1.5R` target** or SL → max hold `160` 2h bars. |
| **Portfolio Caps** | `Max-8` concurrent open positions across NIFTY-100 + **Max-1 open per sector when `sec_peer_rs_20d < 0`** (Max-2 otherwise). |
| **Cost Modeling** | Always train/weight strictly on fixed-cost `r10` (`0.10R` flat friction — eliminates the `25 bps` volatility rank tie-break artifact). Always evaluate portfolios on **both** realistic **`25 bps` (`r25`)** and harsh **`0.10R` stress (`r10`)**. |

---

## 8. Anti-Leakage Contracts, Validation Math & Integrity Test Suites

Every module enforces 6 non-negotiable rules verified by automated hard-fail test suites:
1. **Prefix Truncation Equality (`<= 1e-12`):** Features computed on `bars[:fill_index + 1]` match features computed on the full multi-year series to machine precision (`0.000e+00` on HTF, Footprint, Sequences).
2. **Future-Bar & Touch-High Mutation Invariance (`== 0.0`):** Corrupting all bars `> fill_index` AND setting `bars[fill_index].high = 1e6` produces `0.000e+00` change in every entry feature and simulator outcome.
3. **Scale Invariance (`<= 1e-12`):** Multiplying all prices by `7.31` and volumes by `3.19` changes HTF features by `5.77e-15`, Footprint features by `2.67e-15`, and Sequence tensors by `8.88e-15`.
4. **Zero `r25` in Training:** `_check_clean_r_col` / `_assert_cost_clean_target` raises `ValueError` if any `r25*` column is passed for training, weighting, or feature screening.
5. **Purged-Embargoed Validation:** Zero overlapping `[entry_time, resolve_time]` trade intervals across train/test splits (`28`-day embargo), strict `outcome_known_year < eval_year` in expanding walk-forward, and `TrialLedger` hard-capped at `<= 35` trials.
6. **Temporal Pre-2024 Fence:** All development, stability screening, calibration, and freezing run strictly on `date < 2024-01-01`. `2024–2026` was evaluated **once** on a frozen bundle with zero retuning.

### Active Local Integrity Suites
- `test_v2_integrity.py` — **`8/8` PASS** (Phase A Gate-0 & Gate-A)
- `test_v2_phase_b_integrity.py` — **`12/12` PASS** (Phase B HTF, Footprint, Sector, Causal Bounce, Stability, Gate-B)
- `test_v2_phase_c_integrity.py` — **`12/12` PASS** (Phase C Sequences, SSL Fences, 6-Family Stack, Venn-ABERS/ACI, K=4 Bandit, OPE)
- `imc_feedback_loop.py --self-test` — **`5/5` PASS** (Blind snapshot SHA-256, anti-hindsight, grading parity, `min_verified=30` guard)
- `job 1/predict_job1.py --self-test` & `job 2/predict_job2.py --self-test` — **`2/2` PASS** (Standalone independent inference & tight-SL alert)

---

## 9. Verified Empirical Benchmarks & Honest Scientific Diagnosis

### 9.1 Single-Shot Locked `2024–2026` Holdout (Colab Tesla T4 GPU, Frozen `<= 2023-12-31`, ZERO Retuning)
*Gate-0 Parity: `HTF_prefix_parity = 0.000e+00 (n=10)`, `Run6_sim_parity = 4.441e-16 (n=693)`.*

| Strategy / Cohort (`2024–2026`) | `n` | Green % | ExpR (`25 bps`) | ExpR (`0.10R` Stress) | Total R (`25 bps`) | Profit Factor | MaxDD | Positive Yrs | `5×` Random Excess α |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Job 2 Run #6 (Recomp, Matched Cohort)** | `180` | `75.6%` | `+0.1104R` | `+0.0483R` | `+19.88R` | `1.443` | `4.47R` | `3/3` | `+0.1636R` |
| **`pc_p4_dec25_sc_q25` (Matched Cohort, SecCap)** | `130` | `67.7%` | **`+0.1712R` (`+55%`)** | **`+0.1096R` (`2.27×`)** | **`+22.25R`** | **`1.505`** | `7.79R` | **`3/3`** | **`+0.2134R`** |
| **`pc_p3_25_sc_q25` (Matched Cohort, SecCap)** | `130` | `50.8%` | **`+0.1771R` (`+60%`)** | **`+0.1151R` (`2.38×`)** | **`+23.02R`** | `1.353` | `7.68R` | **`3/3`** | **`+0.2571R`** |
| **`pc_p3_25_sc_q25` (Full V2 Universe, SecCap)** | `132` | `50.8%` | **`+0.1774R`** | **`+0.1156R`** | **`+23.42R`** | `1.353` | `7.69R` | **`3/3`** | **`+0.2571R`** |
| **`K=4` LCB Exit Bandit SC (`lam=0.5`, SecCap)** | `157` | `52.9%` | `+0.1460R` | `+0.0961R` | `+22.92R` | `1.305` | `8.41R` | `2/3` | — |

### 9.2 Pre-2024 Purged `CPCV(10, 2)` OOF Benchmarks (`2016–2023`, `n = 1,815` Actionable)
| Benchmark / Track | `n` | Green % | ExpR (`25 bps`) | ExpR (`0.10R`) | Total R | PF | MaxDD | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ref_run6_p4_max8` (Run #6 Baseline) | `592` | `73.6%` | `+0.128R` | `+0.066R` | `+76.1R` | `1.473` | `12.43R` | Baseline reference |
| `Phase C pc_p4_dec25_sc_q25` (CPU / Colab T4) | `392` | `69.4%` | `+0.226R / +0.227R` | `+0.163R` | `+88.5R / +90.3R` | `1.724` | `7.40R / 8.39R` | `9/9` CPCV paths, `ExpWF=Y`, `PBO 0.024–0.115` |
| `Phase C pc_p3_25_sc_q25` (CPU / Colab T4) | `386` | `57.3%` | `+0.302R / +0.317R` | `+0.239R` | `+116.6R / +122.3R` | `1.717 / 1.769` | `13.15R / 10.36R` | `9/9` CPCV paths, `ExpWF=Y` |
| `Phase C pc_p3_25_act_q50` (CPU) | `624` | `58.5%` | `+0.349R` | `+0.285R` | `+217.5R` | `1.880` | `14.74R` | `9/9` CPCV paths, `DSR 1.000` |
| `Phase C K=4 LCB Bandit` (`lam=1.0`, SC) | `494` | — | `+0.224R` | `+0.170R` | `+110.5R` | `1.536` | `12.26R` | `9/9` paths, `P(bandit > a0) = 94.8%–96.0%` |
| `Causal Job 1 2R` (`v2_train_causal_bounce.py`) | — | — | `+0.263R` (`+0.313R` WF) | — | `+181.7R` | `1.542` (`1.680` WF) | — | `AUC 0.5231`, `ECE 0.0004`, `P_RW=0.5000` |

### 9.3 Honest Scientific Diagnosis (Zero Inflation)
- **What Drives the Real Edge:** Decoupled `fill_datr` exits (`P4_DECOUPLED` / `P3_25`) + `STD+A+` structural clearance + NIFTY-100 weak-sector cap + HTF maturity awareness (`Mature Daily Fresh` `87.5%` / `Weekly Overlap` `78.3%`).
- **ML SNR Ceiling:** Across 10+ diverse model families (`TabPFN v2`, `TabICLv2`, `TabM/RealMLP`, `CatBoost`, `LightGBM`, `XGBoost`, `L2`, `LGBMRanker`, `Huber`, `Expectile`, `MiniRocket`, `CausalTS2Vec`), pooled actionable OOF AUC sits at `0.54–0.56` (`~0.50` on `2024–2026` holdout; `0.559` inside `STD` tier), with calibration error `ECE <= 0.009`. Constant-geometry 2h equity bounces (`P_RW = 0.500`) do **not** support a magical `85%` binary classifier across all zones — high precision comes from **strict structural confluence + risk discipline**, not chasing neural network complexity on `n = 1,815`.

---

## 10. Human Feedback Loop & Blind Replay (`imc_feedback_loop.py`)

Allows you to test your discretionary judgment honestly and safely fold verified live/paper outcomes into future retraining:
1. **Zero-Future-Bar Blind Snapshot (`create_blind_replay_snapshot`):** Serializes only `bars[:fill_index + 1]` + SHA-256 hash so future candles physically do not exist during review.
2. **Pre-Outcome Override Ledger (`log_human_override`):** Records `TAKE` / `SKIP` decisions strictly with timestamps prior to outcome resolution — automatically raises `ValueError` on any hindsight or post-resolution override.
3. **Dual-Side Auto-Grader (`grade_resolved_overrides`):** Once a trade resolves, computes exact `model_r25`, `user_r25`, and `delta_net_r_25bps = user_r25 - model_r25`.
4. **Safe Retrain Guard (`retrain_with_human_feedback`):** Refuses to retrain or promote until `n_verified >= 30` resolved overrides exist and the updated model passes purged out-of-sample checks.

---

## 11. Chart UI Integration (`RL/RL/` React + Vite `V2 IMC` Strip)

The local 2-hour chart viewer (`RL/RL/`, served at `http://localhost:5173`) is wired **read-only** to this workspace:
- **Backend Endpoint (`RL/RL/vite.config.js`):** `GET /api/imc-v2?symbol=SYM` lazily indexes `v2_features_phase_d_pre2024.csv` (falling back cleanly to `v2_features_pre2024.csv`) joined with `v2_ml_upgrades_oof.csv` if present, keyed by `(symbol, zone_start, zone_end)`. Never mutates `dataset.csv` or any model file.
- **UI Strip (`RL/RL/src/components/ImcV2Strip.jsx`) & Toggle (`RL/RL/src/App.jsx`):**
  - Controlled by the **`V2 IMC`** checkbox (default ON) right next to `Job 2 overlay`.
  - Displays for the active zone: `Return Year`, `Tier` (`A+` / `STD` / `SKIP` + Mode L1 blocked status), `HTF` badge (`Weekly Overlap` / `Mature Daily Fresh` / `Co-formed Trap` / `2h Only`), `Sector · Cap1/Cap2 · Rollover`, Phase D NSE status (when present), calibrated win probabilities (`P4` & `P3_25`), `TAKE`/`SKIP` decision, and realized `P4_DECOUPLED` vs `P3_25` R outcomes (with full entry/stop/exit/duration details on hover).

---

## 12. Live Broker / Zerodha Kite Deployment Guide

### Plain 2-Hour OHLCV Compatibility (Zero Footprint Required)
- All core components (`model.txt`, `Mode L1`, `STD+A+` clearance, `v2_htf_zones.py`, NIFTY-100 sector cap, `P4_DECOUPLED`/`P3_25`, and `job 1/` + `job 2/` frozen bundles) run **100% on plain 2-hour broker OHLCV candles (`open, high, low, close, volume`)**.
- Missing footprint columns safely default to `0.0` (or training medians inside `*_meta.json`) with zero crashes.

### Recommended Live Architecture for Zerodha Kite (`kite.zerodha.com/markets/ext/chart/*`)
1. **Daily EOD Refresh (Optional NSE Feeds, Once/Day After 3:30 PM):** Download yesterday's Bhavcopy delivery %, FAO participant OI, and SEBI board-meeting notices to local cache (~5 seconds/day; zero live NSE calls during market hours).
2. **Local Python Scoring Server (`localhost:8000`):** Loads `RL/RL/src/model/model.txt`, `job 1/predict_job1.py`, and `job 2/predict_job2.py` once at startup (`< 0.3s`), exposes `POST /score-zone` accepting `{symbol, bars_2h, custom_entry?, custom_sl?, custom_target?}`, and returns in `< 10 ms`:
   - Detected zones (`uoc_high`, `true_zone_low`, `p_accept`)
   - Job 1 Causal Bounce probability (`1R` & `2R`)
   - Job 2 V2 IMC probability (`P4_DECOUPLED` & `P3_25`), `A+`/`STD`/`SKIP`, HTF lifecycle, Sector Cap
   - **`sl_alert` & `sl_alert_msg`** warning immediately if `custom_sl` is tighter than `1.25× dATR` or above the `q85` sweep floor!
3. **Lightweight Brave/Chrome MV3 Extension:** Matches `https://kite.zerodha.com/markets/ext/chart/*`, reads the active NSE symbol from the URL + 2h candles, calls `localhost:8000/score-zone`, and pins a draggable floating indicator card onto the Kite chart with interactive Entry/SL/Target inputs.

---

## 13. Command Reference

Run all commands from `RL/Model/inter model communication/` (Windows PowerShell, Python `3.10.10`):

```powershell
# 1. Verify standalone frozen models (Job 1 & Job 2)
python "job 1\predict_job1.py" --self-test
python "job 2\predict_job2.py" --self-test

# 2. Re-export frozen V2 Live Bundle (LightGBM .txt + L2 + ET + calibrators + reload parity check)
python v2_export_live_bundle.py

# 3. Run all active anti-leakage & integrity suites
python test_v2_integrity.py
python test_v2_phase_b_integrity.py
python test_v2_phase_c_integrity.py
python imc_feedback_loop.py --self-test

# 4. Rebuild V2 Phases A -> B -> C from RL/data (strictly < 2024-01-01)
python v2_expand_pre2024_dataset.py
python v2_htf_zones.py
python v2_footprint_sector.py
python v2_feature_stability.py
python v2_causal_bounce_dataset.py
python v2_train_causal_bounce.py
python v2_train_targets.py
python v2_sequences.py --device cpu
python v2_train_ensemble.py --device cpu
python v2_selective_aplus.py
python v2_exit_bandit.py

# 5. Dry-run holdout freeze check (never opens 2024+ files)
python v2_holdout.py --dry-run-freeze --device cpu

# 6. Launch local 2h Chart UI with V2 IMC strip (from RL/RL/)
cd ..\..\RL
npm run dev
```
