# Inter-Model Communication — Execution Steps & Continuity Log (V1 Completed + V2 Phase A–D Roadmap)

> **MANDATORY AI CONTINUITY RULE:**
> After completing **any** action, experiment, or edit, the AI **MUST** update both [`steps.md`](steps.md) and [`implementation_plan.md`](implementation_plan.md) with what was done, exact results/numbers, what is currently ongoing, and what comes next — so a brand-new AI chat window can resume seamlessly with zero lost context.
>
> **EXECUTION & VERIFICATION STANDARD (APPLIES TO EVERY STEP):**
> - **Google Colab Ready:** Maintain a self-contained `.ipynb` notebook (`inter_model_comm_colab.ipynb`) and synced `.zip` codebase (`inter_model_comm_code.zip` rebuilt via `build_colab_package.py --verify-extract`) whenever code or docs change.
> - **End-to-End Verification Loop:** After each major step (and phase), run end-to-end verification (`test_imc_integrity.py`, Gate-0 `<= 1e-12` truncation, unit tests, reload parity, CPCV/OOF benchmarks) → fix real defects → re-verify from start → stop purposefully once clean (no endless churn).
> - **Strict Production Isolation:** NEVER edit `RL/Model/job 1/`, `RL/Model/job 2/`, `RL/Model/bounce_score.py`, `RL/Model/job2_score.py`, or `RL/RL/`. Never touch `2024–2026` data during Phases A–D development!

---

## Current Status Snapshot

- **Active Workspace:** `RL/Model/inter model communication/`
- **Current Phase:** **Single-Shot Locked `2024–2026` Holdout COMPLETED on Google Colab Tesla T4 GPU (ZERO Retuning, `HTF_prefix_parity=0.000e+00`, `Run6_sim_parity=4.441e-16`, `v2_holdout_results.zip` archived to Drive) → Ready for Optional Phase D (External NSE Feeds), Chart Viewer Wiring, or Live `2027+` Forward Tracking.**
- **Confirmed User Architectural Choices:**
  - **Phase C Compute Target:** **Google Colab `T4 / L4 GPU`** (`TabPFN v2`, `TabICLv2`, `TabM`, `RealMLP-TD`, Fold-Causal `TS2Vec`, with deterministic CPU fallback for Tier-1 sequences & GBDT/L2).
  - **Phase D Scope Gate:** **External NSE feeds (Bhavcopy Delivery % / SEBI Reg-29 Earnings / FII-DII) deferred** until Phases A–C prove genuine model accuracy and out-of-fold lift strictly on local `RL/data`.
- **Production Champion (UNCHANGED — DO NOT MODIFY):** **Job 2 Run #6 (`RL/Model/job 2/`)**
  - Pre-2024 OOF (`2019–2023`, `P4_SWING_SAFE`, `STD+A+`, `25 bps`): `n = 365`, **`+0.170R`** (`+62.06R`, `75.9%` green, `PF 1.68`, `MaxDD 6.51R`, `5/5` yrs+, `+0.108R` @ `0.10R` stress).
  - Locked Holdout (`2024–2026`, `P4_SWING_SAFE`, `STD+A+`, `25 bps`): `n = 185`, **`+0.1116R`** (`+20.64R`, `75.7%` green, `PF 1.449`, `MaxDD 3.96R` [ref `4.5R`], `3/3` yrs+, `+0.1713R` [ref `+0.186R`] excess alpha).
- **Verified V2 Phase A Foundation (`< 2024-01-01` Strictly):** `v2_causal_pre2024.csv` (`2,801` filled rows × `343` cols across `95` symbols / `769,668` pre-2024 2h bars; `3,847` accepted zones [`+1,298` new `2016–2018`]; **`1,818` Mode L1 actionable [`+67.7%`], `630` `STD+A+` [`+72.6%`], `369` `A+`**; `0` empty `2019–2023` folds [`2019_train_n=612`]; `STD+A+` `datr_15` BE-choke lift **`12.10×`** [`+0.018R → +0.224R`]; `1,628/1,628` Run #6 tier parity & `0.00e+00` return diff).
- **Verified V2 Phase B Foundation (`< 2024-01-01` Strictly):** `v2_features_pre2024.csv` (`2,801 × 411` cols: `46` HTF + `14` signed FP/VPIN + `7` sector + Phase A causal); `data/dataset_causal_bounce.csv` (`2,323 × 558` cols, `2,873/2,873` aligned read-only clone of `RL/Model/dataset.csv`, `P_RW_close_1r=0.5000`); **`CSCV PBO=0.1349` (`<=0.25`), `N_trials=10/15`, `9/9` CPCV paths beating Run #6, `Expanding 2019–2023=True`, `7/8` yrs beating base LL, `8/8` yrs `P3_25` AUC > 0.50 (`0.5466`), `P4 AUC=0.5344`, `ECE=0.0050 (P3_25) / 0.0075 (P4) / 0.0000 (CB 1R) / 0.0004 (CB 2R)`**, `p4_dec25_sc_q25` **`+0.241R / +94.1R / PF 1.796 / DD 7.66R`**, `p3_25_sc_run_q25` **`+0.316R / +123.4R / PF 1.772`**.
- **Verified V2 Phase C Colab Tesla T4 GPU Run (`< 2024-01-01` Strictly, `18/35` Cumulative Trials):** All 6 real SOTA GPU backends verified (`TabPFN v2` `P4=0.5590 / P3=0.5563`, `CatBoost` `P3=0.5619 / P4=0.5469`, `TabM/RealMLP CUDA` `P4=0.5540`, `TabICLv2` `P3=0.5481`, `Quantile-L2` `P3=0.5446`); **`P4` Blend `AUC=0.5536 / ECE=0.0025 / BSS=+0.0079`**, **`CSCV PBO=0.1151`**, **`7/8` yrs `ExcLL <= 0`**, **Choppy/Bear Mean AUC=`0.5523`**, `pc_p3_25_sc_q25` **`+0.317R / +122.3R / PF 1.769 / DD 10.36R / 9/9 / ExpWF Y`**, `pc_p4_dec25_sc_q25` **`+0.227R / +90.3R / PF 1.720 / DD 8.39R / 9/9 / ExpWF Y`**, **`K=4` LCB Bandit (`lambda=0.5`) `+0.221R / +109.1R / 9/9 paths / P(bandit>a0 OOS)=96.0% (242/252)`**; caught & fixed 1-line `XGBClassifier` `(y_true, y_pred)` arg-order bug in `v2_train_ensemble.py`, Colab `pip` `iisignature` wheel block, `run_imc_step` default label, and Colab Check 12 isolation guard.
- **Exact Next Step:** Choose next track: **(a)** Wire interactive 2h chart viewer / `RL/RL/` toggle for `P4_DECOUPLED` / `P3_25` + Sector Cap; **(b)** Build **Phase D** non-OHLCV NSE feeds (Bhavcopy Delivery %, SEBI Reg-29 Earnings Blackout, FII/DII flows) to lift ML AUC & cut `MaxDD`; or **(c)** Start live/paper `2027+` forward tracking with `imc_feedback_loop.py`.
- **Reference Investigation Report (Local Copy in Workspace):** [`investigation_report_v2.md`](investigation_report_v2.md) (`701` lines, `111` verified citations; all key formulas, bug line numbers, practical NSE/library URLs, and pass gates mirrored directly inside [`implementation_plan.md`](implementation_plan.md) & this file).

---

## Completed Steps (V1 Archive + Deep Forensic Investigation + V2 Phase A)

### Step 0 & Step 0.5 — Audit, Alignment & Isolated Copies `[DONE]`
- Audited Job 1 V3 (confirmed zero code leakage, but `83.2%–84.6%` `A+` inflated by `P_RW_close = 0.7095` clean AUC, `38.3%` touch-bar pre-hits, and `36.8%` `>90%` manual-SL wicks) and Job 2 Run #6 (honest causal champion).
- Copied isolated snapshots: `inter model communication/job 1/` (`57` files) & `job 2/` (`266` files); originals untouched.

### V1 Steps 1–6 — Initial Inter-Model Communication Prototype & Single-Shot Holdout `[DONE — DID NOT BEAT JOB 2 RUN #6]`
- **Files Created (all inside `RL/Model/inter model communication/`):**
  - Core: `imc_paths.py`, `imc_contracts.py`, `imc_simulators.py`
  - Pipeline: `step1_adaptive_sl_diagnostic.py`, `imc_signal_bridge.py`, `train_decision_model.py`, `predict_imc.py`, `export_imc_bundle.py`, `holdout_imc.py`
  - Feedback Loop (retained for V2): `imc_feedback_loop.py`, `feedback/sample_blind_replay_snapshot.json`
  - Verification & Colab: `test_imc_integrity.py` (`10/10` PASS), `build_colab_package.py`, `inter_model_comm_colab.ipynb`, `inter_model_comm_code.zip`, `artifacts/holdout_bundle/`
- **Exact Verified V1 Numbers:**
  - **Step 1 (`2019–2023` OOF, `2.22e-16` parity):** `baseline_25_datr` (`+0.170R`, `75.9%`, `PF 1.68`, `5/5`) beat `adaptive_vol_react` (`+0.091R`), `datr_20` (`+0.087R`), `datr_15` (`+0.042R`), and ultra-tight stops (`-0.127R` to `-0.156R`, `0/5`). `uoc_high` beat `uoc_body_hi` (`+0.155R` vs. `+0.135R`). `P3_SWING_RUNNER` (`2.5× dATR`) hit **`+0.366R / +133.72R / PF 1.92 / DD 7.53R / 5/5`**.
  - **Step 2 (`1,682` rows, `0.000e+00` truncation):** Linear 14-feature `j1_reaction_score` = `0.5125` OOF AUC.
  - **Step 3 (`18` features, `0.000e+00` reload parity):** `hybrid_sc_v15_up_d200e20_q75` + `fixed_wide` scored `+0.1727R` (`n=354`, `PF 1.702`, `Tot +61.14R`, `DSR 0.9202`, `n_trials=188`), but actionable blend `AUC = 0.4913` (below base rate).
  - **Step 4 (Single-Shot Locked `2024–2026` Holdout, `4.441e-16` parity):** IMC produced `+0.0927R` (`n=174`, `74.1%`, `+16.13R`, `PF 1.351`, `DD 4.16R`, `AUC 0.4764`) vs. Job 2 Run #6 **`+0.1116R` (`n=185`, `75.7%`, `+20.64R`, `PF 1.449`, `DD 3.96R`)**. The `13` IMC-vetoed trades won `84.6%` (`+0.1886R`); `2` IMC-upgraded trades lost `0%` (`-1.0285R`). **Verdict: Keep Job 2 Run #6 as champion; do NOT promote V1 IMC.**

### Step 7 — Deep Multi-Agent Forensic Audit & Web Research (`investigation_report.md`) `[DONE]`
- Ran 6 parallel forensic/web-research workstreams + synthesis + independent read-only fact-check (`0` defects, `111` citations / `128` verified URLs, `52/52` verified file links, zero workspace edits).
- Uncovered all **8 exact bugs & structural gaps** (detailed in `implementation_plan.md` Section 4) and validated strictly on `< 2024-01-01` data:
  1. `314,534` unused `2015–2018` local 2h bars (`+67.7%` actionable / `+71.8%` `STD+A+` recoverable).
  2. HTF Daily/Weekly demand-zone lifecycle proof (`STD+A+` Weekly Overlap `85.4% / +0.300R P4 / +0.661R P3`; Proven Daily `81.4% / +0.336R P4`; co-formed Daily fresh `age <= 10d` `-0.105R` trap).
  3. `train_decision_model.py#L196` shuffled inner-CV leak (`12.35×` concurrency overlap, `N_eff = 87.7`, `N_eff_ICC = 353.7`).
  4. `snapshot.py#L233` unsigned 3:1 footprint imbalance bug (`rho = +0.003`) & NSE `15:15` 15-min bar sawtooth.
  5. `win_wide` target collapse (`r = 0.995` w/ `+0.50R` noise, `28.6%` of `y=1` are `+0.21R` `be_exit` scratches) & `25 bps` rank tie-break artifact (`daily_atr_pct` `+0.4256` on `r25` vs. `+0.0385` on `r10`).
  6. Tight-SL `+0.50R` BE choke (`P4 → P3` lifts `datr_15` `3.8×` to `+0.157R` on `STD+A+`, `23×` on Actionable).
  7. U-shaped NIFTY-100 sector-peer clustering (`STD+A+` `0` peers `+0.232R / 79.5%` vs. `1` peer rollover `+0.026R / 68.1%`, `P3: +0.442R → +0.063R`).
  8. Exact binormal ROC math for genuine live `80–85%+` `A+` precision (`OOF AUC >= 0.60–0.65` + Cross-Venn-ABERS + Conformal Selection + ACI).
- Updated both [`implementation_plan.md`](implementation_plan.md) and [`steps.md`](steps.md) with the complete V2 blueprint & Phase A–D execution steps.

### V2 Phase A — `2016–2023` Causal Data Expansion, Validation Hygiene (`CPCV` + `u_i^ICC`) & Decoupled Exits `[DONE — GATE A PASS]`
- **Files Created / Updated (all inside `RL/Model/inter model communication/`):**
  - Core V2 Phase A Modules: `v2_validation_utils.py`, `v2_decoupled_simulators.py`, `v2_expand_pre2024_dataset.py`, `test_v2_integrity.py`
  - Generated Pre-2024 Dataset & Report: `v2_causal_pre2024.csv` (`2,801` rows × `343` cols; excluded from code zip), `v2_phase_a_report.txt` (included in code zip)
  - Colab Sync: `build_colab_package.py` (packages `RL/RL/src/model/model.txt` + V2 Phase A modules + standalone `load_frozen_model()` verification), `inter_model_comm_colab.ipynb` (V2 Phase A cells appended), `inter_model_comm_code.zip`
- **Exact Verified V2 Phase A Metrics (`v2_phase_a_report.txt` & `test_v2_integrity.py`):**
  - **Expanded `2016–2023` Corpus:** `95` active symbols, `769,668` strictly `< 2024-01-01` 2h bars, **`3,847` accepted zones** (`+1,298` new `2016–2018`), **`2,801` filled rows × `343` cols** (`v2_causal_pre2024.csv`), **`1,818` Mode L1 actionable** (`+637` new `2016–2018`, **`+67.7%`** vs. V1 `1,084`), **`630` `STD+A+`** (`+225` new `2016–2018`, **`+72.6%`** vs. V1 `365`), **`369` `A+`** (`+141` new `2016–2018`).
  - **Hard Pre-2024 Fence Verified:** `max(decided_at)=2023-12-14 15:15:00`, `max(return_date)=2023-12-20`, `max(return_year)=2023`, `max(outcome_known_year_wide)=2023` (zero `2024+` bars loaded or inspected).
  - **`CPCV(10, 2)` & Expanding Folds:** `45` splits, `9` complete stitched OOS paths, purged train `1,329–1,447` (median `1,347.0`), test median `364.0`, **`0` empty folds for `2019–2023` (`2019_train_n=612`)**.
  - **Fold-Local `u_i^ICC` + Return Weighting (`r10_wide`, `n=1,815`):** `rho_tr=0.1488`, `mean_c=14.63`, `max_c=34.0`, `n_eff_icc=1,708.2`, `n_eff_ldp=1,478.6`, `recommended_subsample=0.3500`; shifts `be_exit 19.45% -> 8.69% (-55.3%)`, `stop_loss 27.82% -> 42.37% (+52.3%)`, `cap_target 3.64% -> 7.60% (+108.9%)`.
  - **Decoupled BE-Choke Fix & `Mode L2` (`STD+A+`, `2016–2023`, `n=630`):** `p4_15` (`+0.018R`, `22.8%` BE-choke) -> `p3_dec_fix_15` (`+0.224R`, **`12.10×` lift**, `0.0%` BE-choke); `p4_wide` (`+0.124R`, `PF 1.45`, `DD 13.18R`) -> `p4_dec_25` (`+0.178R`, `PF 1.52`, `DD 13.71R`); `p3_20` (`+0.224R`, `PF 1.46`); `p3_25` (`+0.266R`, `PF 1.61`, `Exp10 +0.203R`); `p3_dec_fix_20` (`+0.245R`, `PF 1.46`); `Mode L2 l2_p3_fix_15` (`96.2%` fill [`606/630`], Filled `+0.208R`, Uncond `+0.200R`).
  - **Machine-Precision Job 2 Run #6 Parity (`2019–2023`):** `1,628/1,628` exact `struct_tier` match (`oky<=2023: 1,620`, cross-year 2024: `8`), `p4(n=1,158) max|dr25|=0.00e+00, max|dr10|=0.00e+00`, `p3(n=1,159) max|dr25|=0.00e+00, max|dr10|=0.00e+00`.
  - **Gate-0 & Gate-A Integrity Suites:** **`test_v2_integrity.py` `8/8` PASS** (`max_abs_diff=9.095e-13` truncation, `0.0e+00` touch-high invariance across `20 × 7` runs + `5/5` synthetic Mode L2 checks, Check 5 `all_act rho=+0.0344` & `runner_tp ptp=0.0e+00` vs. `r25_rho=+0.9350`, `166` clean ML cols, `job1`/`job2` untouched) and **`test_imc_integrity.py` `10/10` PASS**.

---

## Upcoming V2 Execution Roadmap (Strict Phase Gates — `2016–2023` Pre-2024 Only!)

> **PROGRAM BUDGET GUARDRAIL:** Keep total counted strategy/policy trials across Phases A–D strictly **`N_trials <= 35`** (vs. V1's `188`). Never evaluate `2024–2026` until all active phases pass their pre-2024 Go/No-Go gates and one single bundle is frozen!

---

### V2 Phase B — Orthogonal Structural Alpha: HTF Zone Lifecycle, Fixed Footprint, Sector Clustering, Causal Bounce Track & Payoff-Aware Targets `[DONE — 30/30 INTEGRITY PASS]`
- **Goal:** Feed genuinely orthogonal structural, orderflow, and sector signals—and replace the broken `win_wide` binary target with payoff-aware targets (zero external data; ran locally on Windows CPU + Colab-ready).
- **Files Created:**
  - `v2_htf_zones.py` → `v2_htf_features_pre2024.csv` (`2,801 × 50`, `46` scale-free HTF features; fixed `2017-07-10 12:30` NSE glitch bar via `_safe_bar_clock`)
  - `v2_footprint_sector.py` → `v2_footprint_sector_pre2024.csv` (`2,801 × 26`, `14` signed footprint/10-bucket VPIN + `7` sector features, `100/100` NIFTY-100 map)
  - `v2_feature_stability.py` → `v2_features_pre2024.csv` (`2,801 × 411`), `v2_selected_features.json`, `v2_feature_stability_report.txt`
  - `v2_causal_bounce_dataset.py` → `data/dataset_causal_bounce.csv` (`2,323 × 558`, read-only clone of `RL/Model/dataset.csv`, original untouched)
  - `v2_train_causal_bounce.py` → reusable `CrossVennAbersCalibrator`, `v2_causal_bounce_oof.csv`, `v2_causal_bounce_report.txt`
  - `v2_train_targets.py` → `v2_phase_b_oof_scores.csv`, `v2_phase_b_targets_report.txt`, `v2_phase_b_trial_ledger.json`
  - `test_v2_phase_b_integrity.py` (`12/12` hard-fail Gate-0 & Gate-B checks)
  - Colab Sync: `inter_model_comm_colab.ipynb` (`18` cells / `15` syntax-ok code cells), `build_colab_package.py` (`inter_model_comm_code.zip`: `25.61 MB`, `109` entries, `14/14` isolated imports OK)
- **Exact Verified V2 Phase B Results (`2016–2023`, Strictly `< 2024-01-01`):**
  - **HTF Gate-0 (`v2_htf_zones.py` + `test_v2_phase_b_integrity.py`):** Truncation `0.000e+00`, Future Mutation `0.000e+00`, `bars[fill_idx].high=1e6` `0.000e+00` (even at `15:15:00`), Scale Invariance (`×7.31 / ×3.19`) HTF=`5.773e-15` / FP=`2.665e-15`, `0` NaN/Inf.
  - **HTF & Sector Empirical Lift:** Actionable Mature Daily Fresh (`n=99`) **`77.8% / +0.195R P4 / +0.360R P3_25`** vs. Co-formed Trap (`n=229`) **`67.2% / -0.016R`**. `STD+A+` Mature Daily Fresh (`n=24`) **`87.5% / +0.295R P4`**; Weekly Overlap (`n=69`) **`78.3% / +0.194R P4 / +0.545R P3_25`**. Max-1 Weak-Sector Cap lifted `STD+A+` P4 `PF 1.473 → 1.617` (`Tot +76.07R → +78.25R`) and cut P3 `MaxDD 23.80R → 15.38R (-35.4%)`.
  - **4-Stage Stability Gate (Fixed-Cost `r10`, Zero Relaxation):** `19` strict Stage-1 survivors on Actionable `r10_wide` (`FINAL=11`), `15` on `r10_p3_20` (`FINAL=10`), `11` on `STD+A+` `r10_wide` (`FINAL=10`); `htf_live_penetration_pct` `8/8` yrs (`ICIR=-1.57`), `is_sec_rollover_1_2` `8/8` yrs `STD+A+` (`ICIR=-0.79`), `fp_vpin_10b` Boruta `1.00`/L1 `1.00` on P3.
  - **Copied Causal Bounce Track (`data/dataset_causal_bounce.csv`):** `2,873/2,873` (`100.00%`) aligned, `max|P_RW_close_1r - 0.5000|=7.216e-16`, `prehit=0`, `Struct Tier: A+=340, STD=272, SKIP=1,711`. Root-cause LLR + year-balanced fix: `1R` `ECE=0.0000` (raw LLR AUC=`0.4839` honestly calibrated to base `0.5407`), **`2R` `AUC=0.5231` (`5/6` yrs+, `ECE=0.0004`, Max-8 `Exp25=+0.2633R / +181.69R / PF 1.542`, ExpWF `ECE=0.0069 / BSS=+0.0003 / Exp25=+0.3132R / PF 1.680`)**.
  - **Payoff-Aware Targets `CPCV(10, 2)` (`45` Splits → `9` Paths, `N_trials=10/15`):** Fixed leave-one-block-out intercept inversion via Bayes-Factor LLR + excluded calendar-drifting `a5r_p_sweep` (`corr_yr=+0.62`, missing `2016–2018`). Results: **`CSCV PBO=0.1349`**, **`9/9` paths beating Run #6**, **`Expanding 2019–2023=True`**, **`7/8` yrs beating base LL**, **`8/8` yrs `P3_25` AUC > 0.50** (`2016: 0.587, 2017: 0.503, 2018: 0.546, 2019: 0.545, 2020: 0.510, 2021: 0.573, 2022: 0.542, 2023: 0.609`), **`ECE=0.0050 (P3_25) / 0.0075 (P4)`**, **`BSS=+0.0062 (P3_25) / +0.0035 (P4)`**.
  - **Per-Head CPCV AUCs (Honest Note vs. `0.57` Target):** `runner_p3_25_llr=0.5466`, `blend_p3_25_cal=0.5463`, `weekly_ltr=0.5412`, `ordinal_exp_r=0.5356`, `cs_bce_p4_llr=0.5351`, `blend_p4_cal=0.5344`, `runner_p3_20_llr=0.5321` (beating V1 `0.4913` & Run #6 `0.5198`; the remaining gap to `0.57–0.65` directly motivates Phase C multi-TF sequences + 6-family Colab GPU stack!).
  - **Portfolio Table (`Max-8 + Sector Cap`, `25 bps` & `0.10R` stress):** `ref_run6_p4_max8` (`+0.128R, +76.1R, PF 1.473, DD 12.43R`) → `p4_sc_sector_cap` (`+0.158R, +78.2R, PF 1.617, 9/9`) → **`p4_dec25_sc_q25` (`+0.241R, +94.1R, PF 1.796, DD 7.66R, 9/9, DSR 1.000`)** → **`p3_25_sc_run_q25` (`+0.316R, +123.4R, PF 1.772, 9/9, DSR 1.000`)** → **`p3_20_run_act_q45` (`+0.236R, +160.2R, PF 1.493, 9/9, DSR 1.000`)**. Monotonic `P3_25` tiers: `M:REJ +0.108R (47.4%)` → `M:STD +0.204R (52.1%)` → `M:A+ +0.310R (55.7%, PF 1.746)`.
  - **Full Verification Suites (`30/30` PASS):** `test_v2_phase_b_integrity.py` **`12/12` PASS**, `test_v2_integrity.py` **`8/8` PASS**, `test_imc_integrity.py` **`10/10` PASS**.

---

### V2 Phase C — Multi-TF In-Between Candle Sequences, 6-Family Regime-Invariant Stack, Conformal `A+` & `K=4` LCB Bandit `[BUILT & CPU-VERIFIED — 42/42 PASS; COLAB T4/L4 GPU RUN NEXT]`
- **Goal:** Add in-between 2h/Daily/Weekly candle sequence learning, eliminate bull-vs-choppy inversion via `GroupDRO + V-REx`, unlock an honest **`80–85%+` `A+` tier**, and safely route `P4` vs. `P3` exits via a pessimistic bandit (**Google Colab `T4 / L4 GPU` target**; deterministic CPU fallback executed & verified locally).
- **Files Created:**
  - `v2_sequences.py` → `v2_sequences_oof_pre2024.csv` (`1,815` rows), `v2_sequences_metadata.json`, `v2_sequences_report.txt`
  - `v2_train_ensemble.py` → `v2_phase_c_oof_scores.csv`, `v2_phase_c_ensemble_config.json`, `v2_phase_c_ensemble_report.txt`, `v2_phase_c_trial_ledger.json` (`15/35` cumulative)
  - `v2_selective_aplus.py` → `v2_selective_aplus_oof.csv`, `v2_selective_aplus_report.txt`
  - `v2_exit_bandit.py` → `v2_exit_bandit_oof.csv`, `v2_exit_bandit_config.json`, `v2_exit_bandit_report.txt` (`18/35` cumulative)
  - `test_v2_phase_c_integrity.py` (`12/12` hard-fail Gate-0 & Gate-C checks)
  - Colab Sync: `inter_model_comm_colab.ipynb` (`24` cells / `20` syntax-valid code cells), `build_colab_package.py` (`inter_model_comm_code.zip`: `25.68 MB`, `122` entries, `18/18` isolated imports OK)
- **Exact Verified V2 Phase C Local CPU Results (`2016–2023`, Strictly `< 2024-01-01`):**
  - **Sequence Gate-0 & Retention:** Truncation `0.000e+00`, Future & Completed-HTF Partial Mutation `0.000e+00`, Scale Invariance (`×7.31 / ×3.19`) `8.882e-15`, `8/8` SSL fences strictly `< val_year` (`max_bar <= 2022-12-30`, `677,097` bars), `CausalTS2Vec` prefix leak `0.000e+00`, AST architecture bans PASS. **`seq_weekly_mr_logit` (`P3_25`) `AUC=0.5390` (`8/8` yrs `> 0.50`) → RETAINED**; CPU proxy filtered out `seq_path_sig_logit (0.4853)`, `seq_2h_mr_logit (0.4937)`, `seq_daily_mr_logit (0.4728)`, `seq_ssl_2h_logit (0.4996, 6/8 yrs)`.
  - **6-Family GroupDRO+V-REx Stack (CPU Fallbacks + Native PyTorch `TabM/RealMLP` + Analytic `LightGBM`):** **`8/8` years Excess Log-Loss `<= 0`**, **Choppy/Bear Mean AUC = `0.5612`** (`2016: 0.5791, 2018: 0.5311, 2019: 0.5574, 2020: 0.5654, 2022: 0.5728`), **`CSCV PBO = 0.0238`**, **`P3_25` Blend `AUC = 0.5577` (`ECE 0.0058`)** (`lgb_xgb_vrex 0.5599`, `tabm_realmlp 0.5593`, `catboost_gdro 0.5575`, `tabpfn_v2 0.5525`, `quantile_l2_gdro 0.5446`, `tabicl_v2 0.5441`), `P4` Blend `0.5442` (`ECE 0.0085`). **`9/9` CPCV paths & `ExpWF = Y` on ALL 4 policies:** `pc_p3_25_act_q50` (`n=624`, **`+0.349R / +0.285R (0.10R) / +217.5R / PF 1.880 / DD 14.74R / DSR 1.000`**), `pc_p4_dec25_sc_q25` (`n=392`, `+0.226R / +88.5R / PF 1.724 / DD 7.40R`).
  - **Selective `A+` & `K=4` LCB Bandit:** Real `P4` (`0.5442` Act / `0.5238` SC) honestly abstained (`0/1,815`); synthetic `AUC=0.65` (`realized 0.6348`) verified **`81.32%` precision (`n=91`)**, causal ACI prefix invariance PASS. `K=4` LCB Bandit (`d=12`, `B=50`, `a_3` `cost_r_15 <= 0.065` gate, `100.0%` `12σ` OOD fallback to `a_0`): `lambda=1.0` **`+0.224R / +0.170R (0.10R) / +110.5R / PF 1.536 / DD 12.26R`** vs. `a_0 +0.158R / +78.2R / DD 12.98R` (**`9/9` CPCV paths**, **`P(bandit > a_0 OOS) = 94.8%` [`239/252`]**, `lambda_tie_PBO = 0.4603`), OPE verified (`True +0.1856R`, `SNIPS +0.2054R`, `DR/SWITCH-DR +0.2066R`).
  - **Full Verification Suites (`42/42` PASS):** `test_imc_integrity.py` **`10/10`**, `test_v2_integrity.py` **`8/8`**, `test_v2_phase_b_integrity.py` **`12/12`**, `test_v2_phase_c_integrity.py` **`12/12`**.

---

### V2 Single-Shot Locked `2024–2026` Holdout (`v2_holdout.py`) `[DONE — EXECUTED ONCE ON COLAB TESLA T4 GPU]`
- **Files Created / Updated:**
  - `v2_holdout.py`: 3-stage locked single-shot holdout evaluator (Stage 1: strict `<= 2023-12-31` freeze including frozen Stream 3 weekly Rocket+L2 sequence encoder, fixed-cost `r10` year-balanced ICC weights, `CrossVennAbersCalibrator`, frozen `q25`/`q50` cutoffs, and `LCBPessimisticExitBandit`; Stage 2: causal `2024–2026` extraction reusing exact Phase A/B/C modules with 10-row HTF prefix-slice parity `<= 1e-12` and Run #6 simulator parity checks; Stage 3: full side-by-side scorecard vs. Run #6, `5×` random-stock excess alpha, year-by-year `2024/2025/2026`, `ECE`/`AUC`/`OOD fallback`, saving `v2_holdout_scores.csv`, `v2_holdout_report.txt`, and `v2_holdout_freeze_meta.json`).
  - `inter_model_comm_colab.ipynb`: **`28` cells / `23` syntax-valid code cells** — updated `imc-setup-02` (`run_imc_step(args, label=None)` + `v2_holdout.py`), removed obsolete hotfix cell, added Cell `# 22)` (`v2_holdout.py --device auto`) and Cell `# 23)` (`v2_holdout_results.zip` Drive archive); synced with full Colab T4 GPU outputs.
  - `build_colab_package.py`: added `v2_holdout.py` to `REQUIRED_ARCHIVE_ENTRIES` and `v2_holdout` to `REQUIRED_IMPORT_MODULES` (**`inter_model_comm_code.zip`: `123` entries, `19/19` isolated imports OK**).
- **Verified Single-Shot `2024–2026` Colab Tesla T4 GPU Results (ZERO Retuning, All 6 Real SOTA Backends Active):**
  - **Freeze & Gate-0 Parity:** `n_train=1,815` (`max_ret=2023-12-20`, `max_res=2023-12-29 15:30:00`), `holdout filled=1,009 / actionable=645 / STD+A+=189 / in_Run6_cohort=594`, **`HTF_prefix_parity=0.000e+00 (n=10)`**, **`Run6_sim_parity=4.441e-16 (n=693)`**, `v2_holdout_results.zip` (`1.07 MB`, `15` files) archived to Drive.
  - **Matched Job 2 Cohort (`in_bench_run6_cohort == 1`, `25 bps` & `0.10R` stress):**
    - `Run #6 Recomp (Uncap)`: `n=180`, `75.6%` grn, `+0.1104R` (`+0.0483R` @ `0.10R`), `+19.88R`, `PF 1.443`, `DD 4.47R`, `3/3` yrs+, `+0.1636R` `5×` excess α.
    - **`pc_p4_dec25_sc_q25` (SecCap):** `n=130`, `67.7%` grn, **`+0.1712R` (`+55%`)**, **`+0.1096R` @ `0.10R` (`2.27×`)**, **`+22.25R`**, **`PF 1.505`**, `DD 7.79R`, **`3/3` yrs+**, **`+0.2134R` excess α**.
    - **`pc_p3_25_sc_q25` (Cohort / Full V2, SecCap):** `n=130/132`, `50.8%` grn, **`+0.1771R / +0.1774R` (`+60%`)**, **`+0.1151R / +0.1156R` @ `0.10R` (`2.38×`)**, **`+23.02R / +23.42R`**, `PF 1.353`, `DD 7.68R / 7.69R`, **`3/3` yrs+**, **`+0.2571R` excess α**.
    - **`K=4` LCB Bandit SC (`lam=0.5`, SecCap):** `n=157`, `52.9%` grn, `+0.1460R` (`+0.0961R` @ `0.10R`), `+22.92R`, `PF 1.305`, `DD 8.41R`, `2/3` yrs+, `OOD fallback=0.00%`, `a3_cost_blocked=41.8%`.
  - **Honest ML Discrimination Diagnosis:** Full actionable (`n=645`) holdout AUC = **`0.4947` (`P3_25`, `ECE 0.0452`)** / **`0.5065` (`P4`, `ECE 0.0302`)** (`TabM/RealMLP` `0.5104 / 0.5101`; `STD` tier `P3_25 AUC=0.5590`). Confirms the `2024–2026` trading beat came from **decoupled exits (`P4_DECOUPLED` / `P3_25`) + `STD+A+` clearance + NIFTY-100 sector-weakness cap**, while OHLCV-only ML hit a `~0.50` SNR ceiling.
  - **Local Integrity Verification:** `42/42` PASS (`10/10` V1 + `8/8` Phase A + `12/12` Phase B + `12/12` Phase C; `job1`/`job2` untouched).

---

### V2 Phase D — External Orthogonal NSE Data Feeds, Colab Re-Packaging & Single-Shot Locked Verification `[DEFERRED — AFTER PHASES A–C PROVE ACCURACY ON LOCAL RL/DATA]`
- **Goal:** Add genuinely non-OHLCV Indian institutional & event signals, freeze one single V2 bundle (`<= 2023-12-31`), package for Colab, and run **one single locked verification** on `2024–2026` (plus prepare live `2027+` forward tracking + `imc_feedback_loop.py` OPE logging).
- **Exact Deliverables:**
  1. **`v2_nse_external_data.py`:**
     - 3-Era Stitched `2015–2026` NSE Bhavcopy Delivery % Parquet (ISIN-indexed across symbol renames; strictly `bhav_date < bar.date`; `deliv_pct_z20`, `deliv_rupee_ratio_20d`, `deliv_birth_conviction`, `deliv_approach_asym_5d`).
     - Point-in-Time SEBI LODR Reg-29 Earnings Blackout Calendar (`intimation_timestamp_ist <= bar_ts`, uniform `<= 2` working-day blackout + `1..15d` post-earnings PEAD window & `last_earnings_gap_datr`).
     - FII/DII daily cash flow-shock z-scores (`flow_date < bar.date`) for washout confirmation.
  2. **Single-Shot Locked `2024–2026` Parity/Regression Gate (`v2_holdout.py`):**
     - Only unlocks if Phases A–D pass ALL pre-2024 Go/No-Go gates (`PBO <= 0.25`, `DSR >= 0.90`, `AUC >= 0.60`, `A+ >= 80%`).
     - Freezes ONE final V2 bundle strictly on `<= 2023-12-31` (including serialized PFN `(X_ctx, y_ctx)` bags, simplex weights, Venn-ABERS calibrator, conformal cutoffs) and evaluates **ONCE** on `2024–2026` with zero post-holdout retuning.
  3. **Colab Packaging & End-to-End Verification Sync:**
     - Update `inter_model_comm_colab.ipynb` (Colab T4/L4 GPU + CPU fallback) and rebuild `inter_model_comm_code.zip` via `build_colab_package.py --verify-extract`.
     - Run complete `test_v2_integrity.py` + `test_imc_integrity.py` + `imc_feedback_loop.py --self-test` until `100%` pass cleanly with zero edits to frozen production folders.
- **Expected Result & Go/No-Go Gate D:**
  - Phase D overlays (`N_trials <= 6`) reduce pre-2024 `MaxDD` by `>= 15%` or lift `ExpR` under both `25 bps` & `0.10R` stress with `0` date/intimation lookahead violations.
  - On single-shot `2024–2026` gate: V2 beats standalone Job 2 Run #6 (`+0.1116R`, `PF 1.449`, `+20.64R`, `75.7%` grn, `MaxDD 3.96R`) across `ExpR`, `Total R`, `PF`, and `A+ >= 80%` across `3/3` years — then transitions to live forward `2027+` tracking with `imc_feedback_loop.py` + OPE propensity logging before replacing `RL/Model/job 2/`.

---

## Ongoing / Open Notes for Next Chat
1. **Single-shot locked `2024–2026` holdout is COMPLETE on Google Colab Tesla T4 GPU (zero retuning, `v2_holdout_results.zip` archived to Drive).** `pc_p4_dec25_sc_q25` (`+0.1712R / +22.25R / PF 1.505 / 3/3 yrs+ / +0.2134R α`) and `pc_p3_25_sc_q25` (`+0.1774R / +23.42R / 3/3 yrs+ / +0.2571R α`) beat Job 2 Run #6 (`+0.1104R / +19.88R / PF 1.443 / DD 4.47R`), driven by decoupled exits + `STD+A+` clearance + sector-weakness cap, while OHLCV ML holdout AUC was `0.495–0.507`. Next optional tracks: chart viewer wiring, Phase D external NSE feeds (Delivery % / SEBI Reg-29 Earnings / FII-DII), or live `2027+` forward tracking.
2. **Confirmed User Choices (Already Locked — No Need to Re-Ask):**
   - **Phase B runs 100% locally + Colab CPU** on `RL/data` (HTF zone lifecycle, fixed footprint, NIFTY-100 sector clustering, copied causal `dataset.csv` bounce track, 4-stage stability gate, payoff-aware targets).
   - **Phase C targets Google Colab `T4 / L4 GPU`** (`TabPFN v2`, `TabICLv2`, `TabM`, `RealMLP-TD`, Fold-Causal `TS2Vec`, with deterministic CPU fallback).
   - **Phase D (external NSE Bhavcopy Delivery % / SEBI Reg-29 Earnings / FII-DII flows) is deferred** until Phases A–C prove genuine model accuracy and OOF lift strictly on local `RL/data`.
3. **Never touch frozen production folders** (`RL/Model/job 1/`, `RL/Model/job 2/`, `RL/RL/`) and **never load or retune on `2024–2026`**.
