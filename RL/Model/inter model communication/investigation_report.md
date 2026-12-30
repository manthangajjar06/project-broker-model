# Quantitative Deep-Dive Investigation Report: Breaking Past the Job 2 Run #6 & IMC Plateau on NIFTY-100 2-Hour Demand Zones

**Author:** Lead Quantitative Research Architect (Synthesizing 6 Specialist Investigation Workstreams)  
**Target Codebase:** `Project Broker Model` — [documentation.md](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/job%202/documentation.md) (Job 2 Run #6) & [implementation_plan.md](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/implementation_plan.md) (IMC)  
**Research & Temporal Integrity Contract:**  
- **Read-Only Audit:** Zero files inside `c:\Users\HP\Desktop\Project Broker Model` were modified, created, or deleted.  
- **Zero Holdout Peeking:** All empirical diagnostics, feature IC scans, HTF zone tests, sequence profiles, and sector-clustering audits were executed **strictly on pre-2024 data (`date < 2024-01-01`, `return_year < 2024`)**. Published `2024–2026` benchmark figures cited for context come exclusively from [imc_holdout_report.txt](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/imc_holdout_report.txt) and [documentation.md](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/job%202/documentation.md).  
- **Strict Causality Mandate:** Every proposed feature, tensor, target, sample weight, pretraining slice, and calibration rule obeys `bars[: t + 1]`, strictly prior completed higher-timeframe (HTF) bars (`< bar.date`) or leak-free live partial bars, and zero post-touch lookahead (`j >= fill_index + 1`).

---

## Executive Summary & Honest Reality Check

### 1. Why We Did NOT Hit an Absolute Ceiling

The failure of Inter-Model Communication (IMC) Steps 1–4 (`0.4913` OOF AUC / `0.4764` Holdout AUC; `-4.51R` degradation vs. Job 2 Run #6 on the locked `2024–2026` holdout; `PF 1.351` vs. `1.449`; `DSR 0.1379` vs. `0.2548`) does **not** mean 2-hour NSE NIFTY-100 demand zones have reached an absolute performance ceiling. Forensic codebase and pre-2024 empirical audits prove that IMC Steps 1–3 tried to squeeze alpha out of **zero new orthogonal information**, using **18 heavily collinear, mostly upstream-stacked features (`Effective Rank = 9.13 / 18`)**, trained on an **unweighted Brownian noise target (`win_wide`, `r = 0.995` with touching `+0.50R`)**, over a **starved `2019–2023` sample** that discarded **40.9% of local pre-2024 2-hour data (`2015–2018`, `314,534` bars)**, evaluated via **leaky shuffled inner-CV ([train_decision_model.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/train_decision_model.py#L185-L197))** and **188 policy trials** that fished upgrades out of a toxic **`n = 9` dead-cat pocket (`44.4%` win, `-0.354R`)**.

What was genuinely missing in IMC Steps 1–4 — and empirically verified strictly on `< 2024-01-01` NIFTY-100 data — spans **five orthogonal breakthrough dimensions**:

1. **Persistent Higher-Timeframe (Daily & Weekly) Demand/Supply Zone Lifecycle (`Birth → Evolution → Nesting`):** Existing code tracks only rolling EMA/ATR snapshots and is completely blind to persistent HTF structural zones. Pre-2024 empirical testing (`n = 1,208` filled trades) proves why lifecycle state matters: naive `Daily Fresh` overlap underperformed (`-0.042R`) because it conflated **co-formed bull traps** (`age <= 10d`: `60.2%` win, `-0.105R`) with **mature Daily Fresh zones** (`age > 10d`: `75.0%` win, `+0.173R`). Inside Job 2 Run #6 `STD+A+` (`n = 365`, baseline `75.9%`, `+0.170R` P4 / `+0.320R` Runner), **Weekly Demand Overlap (`n = 41`) hit `85.4%` win, `+0.300R` P4 / `+0.661R` Runner**, and **Proven Retested Daily Overlap (`n = 43`) hit `81.4%` win, `+0.336R` P4 / `+0.445R` Runner**.
2. **In-Between Multi-Timeframe Candle Sequences (`zone_end → fill_index`):** The journey between zone creation and zone retest spans **three orders of magnitude (`1` to `598` 2h bars; `1` to `150` trading days; `1` to `33` ISO weeks)** yet was collapsed into 6 coarse scalars. Encoding the full variable-length journey via **Causal 3-Phase Trajectory Pooling + Truncated Path Log-Signatures (`iisignature`)**, fixed-window **MultiRocket/MiniRocket (`aeon`)** across 2h/Daily/Weekly (fixing NSE's `15:15` 15-minute bar sawtooth), and fold-causal **Self-Supervised Pretraining (`TS2Vec` / `Masked PatchTST`)** on `769,668` strictly pre-2024 unlabeled 2h bars extracts rich temporal dynamics without end-to-end deep-net overfitting.
3. **Untapped `2016–2018` Local Causal Data (`+67.7%` Actionable Volume):** Running causal [zones.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/zones.py) + [score.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/score.py) directly on `RL/data` with a 1-year warmup unlocks **`+636` Mode L1 actionable trades (`+224` `STD+A+`)** across 2016 choppy/demonetization, 2017 bull, and 2018 NBFC bear markets—raising pre-2024 actionable volume from `1,084 → 1,818` (`STD+A+`: `365 → 627`) and completely eliminating the **`train_n = 0` 2019 warmup hole**.
4. **Payoff-Aware Targets, Regime-Invariant SOTA Ensembles & `P3_SWING_RUNNER` (`+0.366R` OOF):** Replacing unweighted binary `win_wide` with **`|net_r|`-weighted Meta-Labeling** (whose Bayes-optimal `0.50` boundary equals `Profit Factor(x) > 1.0`), **3-Class Ordinal Expected-R**, **Competing-Risks Survival (`dur_bars`)**, **Weekly-Bucket Learning-to-Rank (`Max-8` cap)**, and **Hybrid GroupDRO + V-REx Excess Log-Loss** across a 6-family Colab GPU stack (`TabPFN v2 + TabICLv2 + TabM/RealMLP + CatBoost + LightGBM/XGBoost + L2 Logistic`) directly cures bull-vs-choppy inversion.
5. **Decoupled Volatility Exits, True Orderflow Microstructure & Orthogonal NSE Feeds:** Removing the `+0.50R` BE choke quadruples `datr_15` OOF ExpR (`+0.042R → +0.160R`), fixing [snapshot.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/snapshot.py#L226-L235)'s unsigned 3:1 imbalance bug (`#L233`) unlocks price-level footprint alpha already stored in `RL/data`, pre-2024 **Sector-Peer Demand-Zone Clustering** uncovers a **`+0.205R` P4 / `+0.379R` P3 spread** separating isolated stock pullbacks (`+0.232R`, `79.5%` grn) from `1–2` peer sector rollovers (`+0.026R`, `68.1%` grn), and free NSE **Bhavcopy Delivery %** + **SEBI Reg-29 Earnings Blackout** add truly non-OHLCV institutional conviction and tail-gap protection.

### 2. Honest Scientific Clarification: Job 1 V3's `84.6%` Hindsight Artifact vs. Genuine Live `80–85%+` `A+` Precision

> [!IMPORTANT]
> Before designing any `80–85%+` `A+` tier, we must distinguish rigorously between **Job 1 V3's `83.2%` OOF (`~84.6%` top/holdout) manual-label accuracy** and **Job 2 Run #6's honest live `75.9%` `STD+A+` (`78.0%` `A+`) accuracy**: Job 1 V3's headline win rate was heavily inflated by three non-tradeable manual-labeling artifacts that vanish under honest post-close constant-geometry execution.

Forensic verification on [v3_oof_scores.csv](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/job%202/deps/v3_oof_scores.csv) (`n = 2,074`, strictly `< 2024-01-01`) quantifies all three non-tradeable inflators:

| Pre-2024 Cohort (`< 2024-01-01`) | `n` | Win % | Model AUC | Zero-ML `P_RW_close` AUC | Winners Wicked `> 90%` to Manual SL | Winners Surviving `<= ₹0.10` | Winners Already Hit Target on Touch Bar |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Job 1 V3 ALL OOF** | 2,074 | 46.19% | `0.8574` | **`0.8145`** | **36.8%** (`n=958`) | **19.4%** | **29.1%** |
| **Job 1 V3 Clean (`same_bar=0, close>SL`)** | 1,416 | 61.94% | **`0.6964`** | **`0.7095`** *(beats V3!)* | **37.4%** (`n=877`) | **18.8%** | **24.5%** |
| **Job 1 V3 `A+` Only** | 464 | **83.19%** | `0.6319` | **`0.6913`** | **30.3%** (`n=386`) | **11.4%** | **38.3%** |
| **Job 2 Run #6 `STD+A+` (`P4_SWING_SAFE`)** | **365** | **75.89%** (`A+`: **78.0%**) | `0.5198` (`0.5427` HO) | **`0.5000`** *(zero cheat)* | **0.0%** | **0.0%** | **0.0%** (`j >= fill+1`) |

- **Variable-Barrier Geometry Cheat (`P_RW_close`):** On V3 Clean rows (`n = 1,416`), the 1-line zero-ML random-walk barrier ratio $P_{\text{RW,close}} = (\text{touch\_close} - \text{stop}) / (\text{target} - \text{stop})$ scored **`0.7095` AUC — beating V3's entire 191-feature LightGBM+CatBoost ensemble (`0.6964` AUC)**!
- **Touch-Bar Pre-Hit Target Leakage ([manual_label.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/manual_label.py#L25-L29)):** **`38.3%` (`148/386`) of V3 `A+` winners had ALREADY hit target on the touch bar itself** before the candle closed.
- **Human Manual-Stop Hindsight:** **`36.8%` of all V3 winners wicked `> 90%` to the human-placed stop** (`19.4%` surviving by `<= ₹0.10`).

**Exact Mathematical Path to Genuine Live `80–85%+` `A+` Accuracy (Zero Hindsight):**  
On honest constant-geometry `P4_SWING_SAFE` (`P_RW_close = 0.5000`), exact binormal ROC–Precision–Coverage math proves:
- At `struct_clearance`'s current `AUC = 0.54`, under a choppy base rate (π = 0.697), **zero honest threshold can reach `80%` precision (`0.0%` coverage)**.
- To earn **`80%` precision at meaningful volume (`17%–42%` coverage, ~`35–90` `A+` trades/yr)** even in choppy markets, our orthogonal HTF + sequence + data-expanded + regime-invariant stack **must lift true purged OOS AUC to `>= 0.60–0.65`** (or **`>= 0.58` inside `struct_clearance`**, where π = 0.759 yields `50.5%` coverage at `80%` precision / `21.8%` at `82.5%`).
- Reaching **`85%` precision at `>= 15%` coverage** in choppy regimes requires **`OOS AUC >= 0.65`** paired with **Cross-Venn-ABERS lower-bound gating + Conformal Selection (`FDR <= 0.15–0.18`) + Adaptive Conformal Inference (ACI)**, which honestly abstains (`0` bogus upgrades) whenever signal quality dips!

### 3. One-Page Executive Summary Table: 8 Root-Cause Shortcomings → Breakthrough Fixes

| # | Forensic Shortcoming / Bug (Pre-2024 Proof) | Root Architectural Fix | Expected Impact (OOF & Live) | Overfitting Risk |
|---|---|---|---|---|
| **1** | **40.9% Local Pre-2024 Data Unused (`2015–2018`, `314,534` bars)** due to `MIN_COMPANY_YEARS=3` manual gate ([company_age.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/company_age.py#L17)); `2019` had `train_n = 0`. | Run causal [zones.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/zones.py) + [score.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/score.py) directly on `RL/data` with 1-yr warmup (`HigherBook.allows_decision`). | **`+67.7%` actionable trades (`1,084 → 1,818`)**, `+71.8%` `STD+A+` (`365 → 627`); adds 2016 chop, 2017 bull, 2018 bear; eliminates 2019 blind spot. | **Very Low** (pure sample expansion across 3 real regimes) |
| **2** | **Blindness to Daily/Weekly Zone Lifecycle:** [higher.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/higher.py#L222-L233) drops orderflow; [zones.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/zones.py#L117) `is_same_day` (`leg.date != base.date`) yields `0` HTF zones; raw Daily fresh conflates traps (`-0.105R`) with mature zones (`+0.173R`). | Build `htf_zones.py` (`EnrichedPeriodBar`, `1..3`-base Daily/Weekly `DBR/RBR/RBD/DBD`, Birth + Hysteresis Evolution state, Blue-Sky MNAR supply curve, 3-channel Hawkes/DeepSets pool). | Captures **2× Runner & P4 lift** (`STD+A+` Weekly Overlap `85.4% / +0.300R P4 / +0.661R P3`; Proven Daily `81.4% / +0.336R P4`; filters `-0.105R` co-formed traps). | **Low–Med** (deterministic scale-free physics + Gate 0 `<= 1e-12`) |
| **3** | **In-Between Candle Sequence Blindness, `15:15` Sawtooth & Footprint Bug:** `L ∈ [1, 598]` bars collapsed to 6 scalars; `15:15` 15-min bar creates 3.4× sawtooth; [snapshot.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/snapshot.py#L233) unsigned 3:1 imbalance (`rho=+0.003`). | Tier 1: **3-Phase Causal Trajectory Pooling (`t_apex`) + Path Log-Signatures (`iisignature`) + `aeon` MultiRocket/MiniRocket** (2h/D/W) with slot-conditional normalization; Tier 2: **Fold-Causal TS2Vec/PatchTST** on `769,668` pre-2024 bars; signed diagonal footprint + passive absorption + VPIN. | Extracts true journey orderflow, apex distribution, and pullback-vs-departure asymmetry into **4–5 scalar OOF factors** without deep-net overfitting. | **Low–Med** (fixed kernels / frozen SSL + nested purged OOF stacking) |
| **4** | **Payoff-Blind Binary `win_wide` Target (`r = 0.995` w/ `+0.50R` noise)** collapses `+0.21R` `be_exit` (`28.6%` of `y=1`) with `+1.71R` runners (`8.1×` spread) & ignores `5.0×` SL asymmetry; `P3_SWING_RUNNER` (`+0.366R`) unmodeled. | Replace unweighted BCE with **`|r_clean|`-weighted CS-BCE** (`p* > 0.5 ⇔ PF > 1`), **3-Class Ordinal Expected-R**, **Discrete Competing-Risks Survival (`dur_bars`)**, **Weekly `LGBMRanker` (`Max-8`)**, & joint **`P3_SWING_RUNNER`** modeling on fixed-cost `r10`. | Cuts `be_exit` noise weight `-49.7%`, boosts SL/runner focus `+41%–125%`, lifts oracle $R^2$ `+9.1%`, exploits `0.62× → 5.95×` Win/SL hazard swing, avoids `25 bps` tie-break artifact. | **Low** (re-aligns loss directly with PnL & Max-8 cap) |
| **5** | **Stacked Noise (`8/18` Cols), Multicollinearity (`Eff. Rank = 9.13/18`), Silent Fold-2020 Drop & `25 bps` IC Artifact:** `j1_reaction_score` (`0.5125` AUC) dropped in Fold 2020; `12/18` L2 coef flips; inverted `a5r_p_bad`/`mfe_q75` weights. | Drop noisy stacked classifiers; apply **4-Stage Pre-Optuna Stability Gate** (Yearly Rank-IC `>= 75%`, ONC Clustered MDA, within-year Boruta + Stability Selection, cap `d <= 15–25`) audited strictly on fixed-cost `r10` / gross R. | Unlocks genuine **`5/5`-year unused features** already in bridge (`uoc_lower_wick_datr` `-0.489R`, `target_span_datr` `+0.410R`, `stock_rel_ret20_atr` `ICIR=-7.16`, `weekly_ema20_dist_atr` `-0.274R`). | **Low** (strictly reduces dimensionality & noise) |
| **6** | **Shuffled Inner-CV Leakage ([train_decision_model.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/train_decision_model.py#L185-L197)), `12.35×` Concurrency Illusion (`N_eff=87.7`), & `n=9` Pocket Over-Search (`188` trials).** | Replace shuffled inner CV with **Purged-Embargoed CV (`20d` embargo)** + outer **`CPCV(N=10, k=2)` (`45` splits / `9` OOS paths)** + **ICC Sample Uniqueness (`u_i^ICC`)** + hard `PBO <= 0.25`, `N_trials <= 30`, `n_min >= 40` gates. | Eliminates inner-fold concurrent leakage and micro-pocket selection bias (which caused `100%` of IMC Step 4's `-4.51R` Holdout loss). | **Zero** (pure statistical hygiene & anti-overfit barrier) |
| **7** | **ERM Bull-vs-Choppy Regime Inversion (`18/18` flip sign `>=1` yr on `win_wide`; `16/18` fail `>=4/5` on all `n=1,674` purged rows & `16/18` fail full Gate 1 on Actionable `n=1,084`) & Base-Rate Shift (`74.6% → 69.7%`):** ERM learns bull shortcuts (`2021` `0.569` AUC → Holdout `0.476` AUC); fixed cutoffs break under prior shift. | Deploy **6-Family SOTA Stack (`TabPFN v2`, `TabICLv2`, `TabM`, `RealMLP-TD`, `CatBoost`, `LGB/XGB`, `L2`)** trained under **Hybrid GroupDRO + V-REx Excess Log-Loss** + **Cross-Venn-ABERS `p_0^rob` + Conformal Selection (`FDR <= 0.18`) + ACI**. | Eliminates bull-only feature shortcuts, cuts HPO variance via zero-shot PFNs & meta-tuned defaults, and guarantees honest calibrated `80–85%+` `A+` abstention in choppy regimes. | **Low–Med** (zero-HPO PFNs + variance penalty + formal conformal guarantees) |
| **8** | **Tight-SL `+0.50R` BE Choke (`4.3–5.0×` friction drag), `Mode L1` Bounce Chase, Unfiltered Sector Rollovers & Earnings Gaps:** `a5r_stop` lost `-0.191R` to friction; `datr_15` BE-choked `22.7%`; `1–2` peer sector touches drop `STD+A+` to `+0.026R`. | Decouple BE/trail to **`fill_datr`** (`P4_DECOUPLED`, `P3_DECOUPLED`), add causal **Swing `Mode L2`**, route `K=4` arms via **LCB-Pessimistic Contextual Bandit** (safe `a_0` fallback), add **U-shaped Sector Clustering + Leave-One-Out Sector RS**, plus free **NSE Delivery %** & **SEBI Reg-29 Earnings Blackout**. | Quadruples `datr_15` ExpR (`+0.042R → +0.160R`), exploits `+0.205R/+0.379R` isolated-vs-rollover sector spread, adds non-OHLCV institutional conviction, cuts `-2R/-3R` earnings gap tails. | **Low–Med** (`K=4` bounded arms with automatic OOD fallback to Run #6) |

---

## Part I — Forensic Root-Cause Audit: The 8 Concrete Bugs, Mistakes & Shortcomings

All quantitative findings below were verified strictly on `< 2024-01-01` data ([imc_bridge_pre2024.csv](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/imc_bridge_pre2024.csv), `max(return_date) = 2023-12-20`, `n = 1,682` filled / `1,084` Mode L1 actionable / `365` `STD+A+`; all 100 CSVs in `RL/data` filtered `< 2024-01-01`).

### Shortcoming #1: 40.9% of Pre-2024 Local 2-Hour Data (`2015–2018`, `314,534` Bars) Was Left Unused
Scanning all 100 `NSE_*_2hour.csv` files (`1,038,389` total bars; **`769,668` strictly `< 2024-01-01`**) reveals that **79 of 100 NIFTY-100 stocks begin on `2015-02-02`**, rising to `81` in 2016, `85` in 2017, and `88` in 2018. In `2016–2018` (`245,186` bars = `31.86%` of pre-2024 history), `footprint` is **`100.00%` non-empty**, `buy_volume > 0` and `sell_volume > 0` are **`100.00%` populated**, `delta != 0` is **`99.64%–99.77%`**, and `ema_20 / ema_50 / atr_14 / datr_14` are **`99.73%–99.97%` complete**.

This entire 3-year history was excluded solely because [company_age.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/company_age.py#L16-L46) enforced a 3-year manual-labeling gate (`MIN_COMPANY_YEARS = 3`) in [manual_label.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/manual_label.py#L172-L181) (`#L178`: `company_is_old_enough`), starting `deps/dataset_labeled.csv` on `2018-02-06`. Even though Job 2 Run #6 is 100% causal and never needs manual stops/targets, [approach_features.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/job%202/approach_features.py#L481-L489) read exclusively from `deps/dataset_labeled.csv`, leaving **`0` training rows with `return_year <= 2018`** in the IMC bridge and creating the **2019 `train_n = 0` warmup hole**.

### Shortcoming #2: Blindness to Persistent HTF Demand/Supply Zones & Unused Codebase Assets
[higher.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/higher.py#L129-L217) (`build_series` with leak-free completed vs. live partial Daily/Weekly/Monthly bars) and [htf_encode.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/htf_encode.py#L20-L105) (`Daily-20 / Weekly-12 / Monthly-12` scale-free windows) were **never used by IMC**. Neither module tracks persistent Daily/Weekly institutional demand (`DBR/RBR`) or opposing supply (`RBD/DBD`) zones, and `higher.py`'s `PeriodBar` silently discards `buy_volume`, `sell_volume`, and `delta` despite `100.0%` population across pre-2024 2h bars.

### Shortcoming #3: Variable-Length In-Between Sequences (`1–598` Bars), the `15:15` Sawtooth & the Unsigned Footprint Bug
- Across pre-2024 `imc_bridge_pre2024.csv` (`n = 1,682`), `L = fill_index - zone_end` spans **3 orders of magnitude**: `min = 1`, `median = 10` (`7` Actionable, `5` `STD+A+`), `p75 = 32` (`29` Act, `13` `STD+A+`), `p90 = 115` (`90` Act, `75.6` `STD+A+`), `max = 598` (`570` Act, `486` `STD+A+`). Meanwhile `fill_index - t_appr` is identically `1.0` everywhere. Existing `path_features()` collapses the entire multi-week journey into 6 coarse scalars.
- NSE's `15:15:00` bar is a **15-minute closing bar** (`8×` shorter than `09:15/11:15/13:15`, `~3.4×` lower median volume `176k` vs. `609k`, `~3.0×` lower median TR `2.58` vs. `6.40`), injecting a deterministic period-4 sawtooth into any naive temporal encoder.
- **Concrete Code Bug in [snapshot.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/snapshot.py#L226-L235) (`#L233`):** `_imbalance()` evaluates `if level.buy >= 3 * level.sell or level.sell >= 3 * level.buy: flagged += 1`, **merging 3:1 institutional buying and 3:1 institutional selling into one unsigned scalar**, reducing `touch_imb_share` to zero noise (`Spearman rho = +0.0032` on P4 Actionable, `-0.0320` on `STD+A+`). Simultaneously, `lower_third_buy_share` looks for aggressive buying in the lower wick rather than passive limit-bid absorption of aggressive market selling!

### Shortcoming #4: Payoff-Blind Binary `win_wide` Target Mismatch & Ignored `P3_SWING_RUNNER`
Under `P4_SWING_SAFE`, touching `+0.50R` (`~1.25× dATR`) immediately books `50%` and moves the stop to breakeven. Empirically on Pre-2024 Actionable trades (`n = 1,083`), **`Corr(win_wide, live_hit_050_sw) = 0.995`**. Under a zero-drift random walk, hitting `+0.50R` before `-1.00R` already has base probability $p_{\text{RW}} = 1.00 / (1.00 + 0.50) = 66.7\%$ (`73.5%` empirical Actionable; `75.9%` `STD+A+`). Worse, unweighted binary `win_wide` collapses **`8.1×` intra-class payoff heterogeneity** while ignoring **`5.0×` loss-to-BE asymmetry**:

| `exit_reason_wide` (`P4_SWING_SAFE`) | Actionable `n` (`%`) | Act Mean `r25` | `STD+A+` `n` (`%`) | `STD+A+` Mean `r25` | Med Hold: Act / `STD+A+` (2h Bars) | Binary `win_wide` Label |
|---|---:|---:|---:|---:|---:|---|
| **`cap_target`** *(full runner)* | `43` (`3.97%`) | **`+1.714R`** | `16` (`4.38%`) | **`+1.710R`** | `89.0 / 75.5` | `y = 1` *(weight 1.0)* |
| **`chandelier_trail`** | `496` (`45.80%`) | `+0.560R` | `176` (`48.22%`) | `+0.591R` | `52.0 / 52.5` | `y = 1` *(weight 1.0)* |
| **`max_hold_close`** | `35` (`3.23%`) | `+0.608R` | `10` (`2.74%`) | `+0.434R` | `160.0 / 160.0` | `y = 1` (`82.9%`) |
| **`be_exit`** *(28.6% of all `y=1`!)* | **`229` (`21.14%`)** | **`+0.211R`** | **`78` (`21.37%`)** | **`+0.207R`** | `30.0 / 30.0` | `y = 1` *(same weight as `+1.71R`!)* |
| **`stop_loss`** *(`5.0×` BE loss!)* | **`280` (`25.85%`)** | **`-1.050R`** | **`85` (`23.29%`)** | **`-1.056R`** | `34.0 / 36.0` | `y = 0` *(weight 1.0)* |
| **Ref: `P3_SWING_RUNNER` (`2.0× dATR`)** | `1,084` (`49.9%` win) | **`+0.178R`** (`+192.7R`) | `365` (`55.6%` win) | **`+0.321R`** (`PF 1.70`) | `48.0 / 48.0` | **NEVER modeled by IMC!** |
| **Ref: `P3_SWING_RUNNER` (`2.5× dATR`)** | — | — | `365` (`59.2%` win) | **`+0.366R`** (`+133.7R`, `PF 1.92`) | — | **NEVER modeled by IMC!** |

Furthermore, `139` of the `496` Actionable `chandelier_trail` trades ended barely above breakeven (`0 < r <= 0.35R`), meaning **`367 / 1,083` (`33.9%`) of all trades — and `46.1%` of all `y = 1` labels — are near-BE scratches averaging `+0.237R`**.

### Shortcoming #5: Stacked Noise, Multicollinearity (`Eff. Rank = 9.13/18`), Silent Fold-2020 Drop & the `25 bps` Tie-Break Artifact

#### A. Critical Methodological Catch: The `25 bps` Cost Tie-Break Artifact
Spearman rank correlation against `25 bps` net R mechanically **fabricates phantom volatility alpha**: because `P3_SWING_RUNNER` outcomes cluster tightly at `+1.50 - 0.0025/risk_pct` and `-1.00 - 0.0025/risk_pct`, `cost_r = 0.0025 / risk_pct` breaks all ties monotonically by `+daily_atr_pct` (`daily_atr_pct` prints **`+0.4256` Spearman IC on `P3 r25`** vs. **`+0.0385` on fixed-cost `P3 r10`**; `appr_atr2h_pct`: `+0.4077` vs. `+0.0286`; `live_mfe_q75`: `-0.1534` vs. `-0.0146`). **Every feature screen, regression, and LTR target MUST use fixed-cost (`r10`) or gross R**, reserving `25 bps` strictly for post-hoc PnL accounting!

#### B. Complete Pre-2024 Feature-Stability & Coefficient-Flip Audit of Step 3's `18` Features
In [imc_contracts.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/imc_contracts.py#L216-L236) (asserted at [train_decision_model.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/train_decision_model.py#L149)), `8/18` (`44%`) of `DECISION_FEATURE_COLS` were noisy upstream model outputs, collinearity collapsed effective rank to **`9.13 / 18`** (`touch_close_loc <-> touch_absorption r = +0.857`, `cb_d_above_ema200 <-> dist_atr r = +0.778`, `a5r_p_sweep <-> a5r_q85_sweep_atr r = +0.729`), `SimpleImputer(strategy="median")` inside `_make_l2_pipeline` ([train_decision_model.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/train_decision_model.py#L156-L163), `#L159`) **silently dropped `j1_reaction_score` in Fold 2020** (100% `NaN` in 2019, changing dimensionality `17 → 18` mid-CV!), and **`12/18` L2 coefficients flipped sign across `2020–2024`**:

| Step 3 Feature (`18` total) | Stacked? | Cost-Clean `r10` Sign/Yrs | `r10` Mean IC (ICIR) | `win_wide` `2019..2023` Yearly ICs | L2 Coef (`2020 → 2024`) | Flips? | Forensic Diagnosis |
|---|:---:|---:|---:|---|---|---:|---|
| `zone_height_datr` | No | **`-5/5`** | **`-0.099 (-1.61)`** | `+0.03, -0.09, -0.02, -0.15, -0.12` | `+0.093 → -0.053` | **Yes** | Only `-5/5` all-weather feature in the 18, yet given **wrong sign** in Fold 2020! |
| `a5r_p_sweep` | **Yes** | `+4/5` | `+0.079 (+0.76)` | `+0.08, +0.18, -0.04, +0.02, +0.23` | `-0.007 → +0.219` | **Yes** | #1 2024 weight (`+0.219`); collinear `r=+0.729` w/ `a5r_q85_sweep_atr`. |
| `cb_d_ema50_gt_ema200` | No | `-3/5` | `+0.005 (+0.06)` | `+0.14, -0.09, +0.04, -0.03, +0.01` | `+0.174 → +0.203` | No | **#2 weight despite `ICIR=+0.06`** (collinear artifact w/ `d200` `r=+0.708`). |
| `touch_close_loc` | No | `-4/5` | `-0.058 (-0.69)` | `-0.03, -0.10, -0.07, +0.06, -0.16` | `+0.005 → -0.176` | **Yes** | Collinear `r=+0.857` w/ `touch_absorption`; flips `+0.067` in 2022. |
| `live_mfe_q75` | **Yes** | `-3/5` | `-0.050 (-0.64)` | `+0.01, -0.09, -0.21, -0.05, +0.05` | `-0.109 → -0.171` | No | **Inverted sign (`-0.171`)!** Higher predicted upside MFE penalized trade. |
| `a5r_p_bad` | **Yes** | `-3/5` | `-0.003 (-0.06)` | `-0.02, +0.13, -0.01, +0.01, -0.05` | `-0.008 → +0.107` | **Yes** | **Inverted sign (`+0.107`)!** Worse anomaly score boosted win prob after `<0.20` cut. |
| `cb_d_ema200_dist_atr` | No | `-3/5` | `-0.027 (-0.37)` | `+0.09, -0.07, -0.03, -0.11, -0.03` | `-0.009 → -0.064` | **Yes** | Noisy unconditionally, but **strong `-5/5` inside `d200=1` (`STD+A+`)!** |
| `cb_p_bounce` | **Yes** | `-3/5` | `-0.039 (-0.59)` | `+0.06, -0.05, +0.09, +0.04, -0.13` | `+0.041 → +0.060` | **Yes** | Legacy tight-plan score; `r=+0.717` w/ `cb_close_above_entry_r`. |
| `cb_close_above_entry_r` | No | `-3/5` | `-0.028 (-0.47)` | `+0.05, -0.01, +0.03, +0.07, -0.16` | `+0.056 → +0.059` | No | Collinear tug-of-war (`r=+0.628` w/ `touch_close_loc`, opposite sign). |
| `cb_d_above_ema200` | No | `-4/5` | `-0.040 (-0.47)` | `+0.08, -0.07, -0.10, -0.05, -0.04` | `+0.062 → -0.052` | **Yes** | Works via **non-linear interaction** with `ema50_blocks`, not additive linear term. |
| `cb_ema50_blocks_runner` | No | `-4/5` | `-0.042 (-0.52)` | `-0.02, +0.03, -0.13, -0.05, +0.01` | `-0.007 → -0.039` | **Yes** | Core clearance gate drowned out by collinear stacked noise. |
| `cb_ema20_blocks_runner` | No | `+3/5` | `+0.010 (+0.11)` | `-0.09, +0.01, +0.07, -0.05, -0.02` | `-0.133 → -0.038` | **Yes** | Unstable unconditionally (`ICIR=-0.25` on `win_wide`). |
| `vol_ratio_2h` | No | `+3/5` | `-0.007 (-0.06)` | `+0.01, -0.09, -0.06, -0.13, +0.15` | `-0.005 → -0.036` | No | Wild sign swing (`-0.127` in 2022 → `+0.151` in 2023); non-linear exit-routing driver! |
| `live_mfe_q25` | **Yes** | `-3/5` | `-0.012 (-0.12)` | `+0.03, -0.12, +0.12, -0.00, -0.01` | `+0.040 → +0.018` | **Yes** | Collinear `r=+0.710` w/ `q50`; flips `-0.112 (2020)` → `+0.128 (2021)`. |
| `a5r_q85_sweep_atr` | **Yes** | `+3/5` | `+0.036 (+0.47)` | `+0.15, -0.05, -0.08, +0.07, +0.15` | **`+0.307 → +0.014`** | **Yes** | Given `+0.307` weight in Fold 2020, then flipped negative (`-0.05/-0.08`), causing Fold 2020 `AUC=0.4335`! |
| `touch_absorption` | No | `-4/5` | `-0.044 (-0.51)` | `-0.07, -0.09, -0.07, +0.09, -0.13` | `-0.158 → -0.011` | No | Redundant `r=+0.857` twin of `touch_close_loc`; shrunk to zero. |
| `live_mfe_q50` | **Yes** | `-3/5` | `-0.034 (-0.34)` | `+0.07, -0.07, -0.03, -0.11, -0.02` | `+0.090 → -0.009` | No | `exit_v2_oof_report.txt` confirms `Spearman = -0.0107` (pure noise). |
| `j1_reaction_score` | **Yes** | `+2/4` | `-0.015 (-0.18)` | `NaN, -0.01, +0.12, -0.11, +0.02` | **`NaN → -0.005`** | **Yes** | **Silently dropped in Fold 2020!** `0.5125` OOF AUC; positive only in bull `2021/2023`. |

#### C. Proof of Unused All-Weather (`5/5`-Year) Signals Already Sitting Inside `imc_bridge_pre2024.csv`
Auditing all `157` strictly causal, non-banned numeric columns in `imc_bridge_pre2024.csv` against cost-de-biased `r10_wide` and `swing_runner_net_r_010r` uncovered **strong `5/5`-year sign-consistent features completely ignored by Step 3**, especially *inside* `STD+A+` (`n = 365`):

| Unused Causal Feature | Universe & Target | Sign/Yrs | Mean Yr IC (ICIR) | Quintile Spread `Q5 − Q1` (`R`) | Economic Meaning |
|---|---|---:|---:|---:|---|
| `uoc_lower_wick_datr` | `STD+A+` `P3 r10` | **`-5/5`** | **`-0.1525 (-1.53)`** | **`-0.489R`** (`+0.52 → +0.03`) | Strictly monotonic across all 5 quintiles! Clean-bottomed bases crush sloppy wicked bases. Also `-5/5` on `P4 r10` (`-0.246R`). |
| `target_span_datr` | `STD+A+` `P3 r10` | **`+5/5`** | `+0.1270 (+1.25)` | **`+0.410R`** (`+0.09 → +0.50`) | Strong institutional departure span in dATR confirms genuine demand. |
| `max_exc_before_fill_r` | `STD+A+` `P3 r10` | **`+5/5`** | `+0.0800 (+1.30)` | **`+0.367R`** (`+0.11 → +0.48`) | Strong prior rally away from zone before returning (`+5/5` on `P4 r10`: `+0.301R`). |
| `leg_out_thrust_datr` | `STD+A+` `P3 r10` | **`+5/5`** | `+0.1255 (+1.15)` | **`+0.317R`** (`+0.20 → +0.52`) | Explosive institutional departure impulse drives swing runners. |
| `appr_d_ema200_dist_atr` | `STD+A+` `P3 r10` | **`-5/5`** | `-0.1169 (-1.38)` | **`-0.302R`** (`+0.50 → +0.20`) | Conditional on `d200=1`, pullbacks **near** Daily 200-EMA massively beat overextended chases! |
| `target_to_swing_high60_r` | `STD+A+` `P4 r10` | **`+5/5`** | `+0.1001 (+0.95)` | **`+0.299R`** (`-0.05 → +0.25`) | Unobstructed overhead headroom to 60-bar swing high. |
| `weekly_ema20_dist_atr` | `STD+A+` `P3 r10` | **`-5/5`** | `-0.0943 (-1.44)` | **`-0.274R`** (`+0.44 → +0.17`) | Strictly monotonic across all 5 quintiles! Value pullbacks to Weekly EMA20 crush stretched chases (`-5/5` on `P4 r10`, `ICIR=-1.96`). |
| `bars_since_visit` | `STD+A+` `P4 r10` | **`+5/5`** | `+0.0888 (+2.06)` | **`+0.247R`** | Zone freshness (longer time since prior visit = unconsumed resting demand). |
| `cb_touch_upper_wick_pct` | Actionable `P4 r10` | **`-5/5`** | `-0.0637 (-1.98)` | **`-0.175R`** | Large upper wick on touch bar = overhead sellers capping the bounce. |
| `stock_rel_ret20_atr` | Actionable `P4 r10` | **`-5/5`** | `-0.0473 (-7.16)` | **`-0.168R`** | Extraordinary stability (`ICIR = -7.16`!): pulled-back stocks vs. NIFTY-100 rebound better off demand zones. |

In addition, strong **non-linear (U-shaped / inverted-U)** signals exist that linear L2 completely missed: `approach_decel` (inverted-U: `Mid − Ends = +0.252R` on P3), `bars_since_visit` (U-shape: `-0.374R` on P3), `vol_ratio_d` (`-0.218R` on P3), and `cb_touch_range_atr` (`+0.219R` on P3).

### Shortcoming #6: Shuffled Inner-CV Leak, `12.35×` Concurrency Illusion & the `n = 9` Dead-Cat Pocket Trap
- **Confirmed Inner-CV Leakage Bug ([train_decision_model.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/train_decision_model.py#L185-L197)):** `fit_deterministic_bundle_models` (`#L185`) selected `C`, temperature `T`, and quantile veto/upgrade thresholds (`veto_q=0.15`, `upgrade_q=0.75`) using **`StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)` (`#L196`)** with **zero purging and zero embargo**!
- **Severe Concurrency Overlap:** Actionable `P4_SWING_SAFE` trades stay open a median of `43` 2h bars (`16` calendar days; `p90 = 41.8d`, `max = 63d`), creating average simultaneous open concurrency **`c_t = 12.58`** (`max = 29`; `78.7%` of days exceed our `Max-8` cap). Hard López de Prado uniqueness yields **`N_eff = 87.7`** (`12.35×` inflation vs. `1,083`), and even adjusting for empirical cross-stock overlap correlation (`rho = 0.1712` across `13,047` pairs; weekly ICC `0.2102`), Kish/ICC-adjusted effective sample size is only **`N_eff_ICC = 353.7`** (`3.06×` inflation). Shuffled CV leaked concurrent same-week trades directly across folds!
- **Anatomy of the `-4.51R` Holdout Blowup (`n_trials = 188`):** Step 3's winning policy `hybrid_sc_v15_up_d200e20_q75` upgraded setups from `(~sc) & (d200==1) & (e20_blk==0)`, which is algebraically identical to **`d200=1, e50_blk=1, e20_blk=0`** (price trapped immediately underneath 2h EMA50!). Across the entire 5-year pre-2024 bridge, that pocket had **`n = 9` trades with `44.4%` green and `-0.3538R` (`PF 0.39`)**. Searching `188` trials happened to grab `4/5` lucky rows on OOF (`+0.206R`), then went **`0/2` (`-1.0285R`, `-2.06R`)** on Holdout—while the `0.491`-AUC veto killed profitable trades on **both** OOF (`n = 16`, `+0.1221R`, `+1.95R`) and Holdout (`n = 13`, `84.6%` grn, `+0.1886R`, `+2.45R`), explaining **100% of the `-4.51R` Holdout regression**.

### Shortcoming #7: ERM Bull-vs-Choppy Regime Inversion & Base-Rate Shift
Under pooled Empirical Risk Minimization (ERM), IMC's `L2 + LightGBM` blend achieved positive AUC **exclusively in bull years** (`2021: 0.5690`, `2023: 0.5321`) while **inverting `< 0.50` in every non-bull year** (`2020: 0.4335`, `2022: 0.4750`, locked `2024–2026` Holdout: `0.4764`). Pre-2024 yearly Rank-IC scanning on `win_wide` confirms **zero features (`0/18`) hold a consistent sign across all `5/5` years (`2019–2023`)** (`18/18` flip sign at least once): across **all `n = 1,674` purged bridge rows** (`1,557` non-null, including non-actionable rows), **`16 of 18` fail `>= 4/5` yearly sign consistency** (leaving only `a5r_p_sweep` and `live_mfe_q75`); on the **Actionable cohort (`n = 1,084` / `1,083` non-null**, table above), `7 of 18` reach `4/5` same-sign years (`live_mfe_q75` is only `3/5`), yet **`16 of 18` still fail full Gate 1** (`>= 4/5` sign consistency, `|ICIR| >= 0.50`, worst opposite-sign `>= -0.05`), leaving only `zone_height_datr` and `a5r_p_sweep`. Simultaneously, base-rate shift from 74.6% to 69.7% mechanically drops any fixed `83.0%` calibrated cutoff to `79.3%` (`-3.7%`) even with zero AUC decay.

### Shortcoming #8: Tight-SL `+0.50R` BE Choke, `4.3–5.0×` Cost Amplification & Unfiltered Sector Rollovers
Pre-2024 causal decomposition of `simulate_mode_l1_with_custom_stop` ([imc_simulators.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/imc_simulators.py#L196-L327)) on `STD+A+` (`n = 365`, `< 2024-01-01` truncated bars) isolates every failure component:

| `STD+A+` SL Candidate (`Mode L1`) | Med SL % | Mean `25 bps` Cost in R | `P4` Gross R (`lock=0.5R`) | `P4` Net R (`25 bps`) | `P4` BE Choke % | `P4` Net R (`lock=1.0R`) | `P3` Gross R (No BE) | **`P3` Net R (`25 bps`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`a5r_stop`** *(~0.58 dATR)* | `1.57%` | **`0.191R`** (`5.0×`!) | **`+0.0356R`** | `-0.1558R` | 14.7% | `-0.1361R` | **`+0.0486R`** | `-0.1423R` |
| **`datr_15`** *(1.50 dATR)* | `4.06%` | `0.063R` | `+0.1038R` | **`+0.0412R`** | **`22.7%`** | `+0.1008R` | `+0.2194R` | **`+0.1569R`** (`3.8×`!) |
| **`datr_20`** *(2.00 dATR)* | `5.37%` | `0.048R` | `+0.1352R` | `+0.0877R` | `20.8%` | `+0.2086R` | `+0.3513R` | **`+0.3038R`** (`3.5×`!) |
| **`baseline_25_datr`** *(2.50 dATR)* | `6.71%` | **`0.038R`** | `+0.2062R` | `+0.1681R` | `21.1%` | `+0.2911R` | `+0.3974R` | **`+0.3593R`** |

1. **`a5r_stop` (`1.57%` SL) had positive Gross R**, but `25 bps` friction consumed `0.191R`/trade while 10-bar median MAE (`1.62%`) already exceeded `a5r_stop` and `Mode L1` touch-bar bounce ate `0.28R–0.45R` at p75–p90 (overnight gap median = `0.000%`).
2. **Removing `+0.50R` BE choke (`P4 → P3`) lifted `datr_15` by `3.8×` on `STD+A+` (`23×` on Actionable: `+0.0046R → +0.1069R`)** and `datr_20` by `3.5×`.
3. **Unfiltered Sector Rollover:** On Pre-2024 `STD+A+`, taking a stock when `1–2` sector peers touched demand in the prior 3 days slashed expectancy from **`+0.232R` (`79.5%` grn) → `+0.026R` (`68.1%` grn)** on `P4` and **`+0.442R → +0.063R`** on `P3`!

---

## Part II — Breakthrough Pillar 1: Daily & Weekly Demand-Zone Birth, Evolution & Multi-TF Nesting

### 1. Pre-2024 Empirical Proof: Why Birth + Evolution State Unlocks Massive HTF Alpha

Directly testing a strictly causal Daily & Weekly `DBR/RBR/RBD/DBD` detector across all 100 NIFTY-100 CSVs aligned to `imc_bridge_pre2024.csv` (`n = 1,682` touches, `1,208` filled, strictly `< 2024-01-01`) validates the user's core hypothesis—and exposes a crucial bull-trap regime that naive boolean zone overlap misses:

| Pre-2024 Cohort & Causal HTF Zone State (`< 2024-01-01`) | `n` | `P4_SWING_SAFE` Win % | `P4` ExpR (`25 bps`) | `P3_SWING_RUNNER` ExpR | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **All Filled Baseline (`2019–2023`)** | 1,208 | 74.2% | `+0.122R` | `+0.188R` | Unconditional baseline |
| Raw Daily Fresh Overlap *(naive boolean!)* | 107 | **63.6%** | **`-0.042R`** | — | **TRAP** if birth/evolution ignored! |
| ↳ **Co-Formed Daily Fresh (`age <= 10d`)** | 83 | **60.2%** | **`-0.105R`** | **`-0.110R`** | Immediate failed-breakout bull traps |
| ↳ **Weak-Departure Daily Fresh (`exc < 2.5 dATR`)** | 69 | **59.4%** | **`-0.132R`** | **`-0.160R`** | Insufficient institutional displacement |
| ↳ **Mature Daily Fresh (`age > 10d`)** | 24 | **75.0%** | **`+0.173R`** | **`+0.235R`** | **`+0.278R` P4 / `+0.345R` P3 jump!** |
| ↳ **Strong-Departure Daily Fresh (`exc >= 2.5 dATR`)** | 38 | **71.1%** | **`+0.120R`** | **`+0.198R`** | **`+0.252R` P4 / `+0.358R` P3 jump!** |
| **Proven Retested Daily Overlap (Unbroken)** | 243 | 74.9% | **`+0.159R`** | **`+0.211R`** | Defended institutional demand |
| **Weekly Fresh Overlap (All Filled)** | 43 | **`81.4%`** | **`+0.154R`** | **`+0.371R`** | **2.0× Runner ExpR** vs. baseline |
| **Blue-Sky Weekly (`0` Overhead Weekly Supply, `39.9%` of touches)** | 487 | — | — | **`+0.267R`** | vs. `+0.155R` when Weekly supply `< 1.5 wATR` overhead (George & Hwang 2004) |
| **`STD+A+` Baseline (`Job 2 Run #6`)** | 365 | 75.9% | `+0.170R` | `+0.320R` | Production Champion baseline |
| **`STD+A+` + Weekly Demand Overlap** | 41 | **`85.4%`** | **`+0.300R`** | **`+0.661R`** | **Nearly 2× ExpR & 85.4% Win!** |
| **`STD+A+` + Proven Retested Daily Overlap** | 43 | **`81.4%`** | **`+0.336R`** | **`+0.445R`** | **2.0× P4 ExpR & 81.4% Win!** |
| **`STD+A+` + Co-Formed Daily Fresh (`age <= 10d`)** | 29 | **69.0%** | **`+0.108R`** | — | Confirms co-formed penalty even inside `STD+A+` |

### 2. Five Codebase Traps Fixed by the New `htf_zones.py` Architecture

| Existing File & Trap | Why Naive Adaptation Fails on Daily/Weekly | Mandatory Engineering Fix |
|---|---|---|
| [DRBR.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/DRBR.py#L262) (`#L454` SUPER) / [zones.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/zones.py#L117) (`#L161` SUPER) (`is_same_day` / `leg.date != base.date`) | Returns **`0` Daily/Weekly zones** (consecutive Daily/Weekly bars never share a date). | Replace with calendar continuity guard (`<= 10` cal days Daily, `<= 21` cal days Weekly; open-gap guard `<= 4.0 * htf_atr`). |
| [higher.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/higher.py#L222-L233) (`_aggregate` / `PeriodBar`) | Discards `buy_volume`, `sell_volume`, `delta` even though `100.0%` of pre-2024 2h bars populate them. | Create immutable `EnrichedPeriodBar` summing exact constituent `buy_volume`, `sell_volume`, `delta` + Daily `ema_200` (`min_periods=120`), with BVC fallback if `buy+sell == 0`. |
| [higher.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/higher.py#L210-L219) (Weekly `_is_complete`) | Closing Thursday `15:30` on a Good Friday holiday week would require future holiday lookahead! | **Preserve `key < current_monday` as canonical Weekly completion**—100% holiday-safe causality without external holiday tables. |
| [zones.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/zones.py) (strict 1-candle base) | Yields only `~1.1` Weekly demand zones/yr per stock (`10` over 8.8 yrs). | Generalize HTF base length to **`1..3` boring candles** (`~20` Weekly demand & `~81` Daily demand per stock pre-2024), while keeping `htf_is_strict_1base` flag. |
| [score.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/score.py#L138-L186) (`model.txt`) & `_SERIES_CACHE` (`id(bars)`) | 2h `model.txt` uses 2h raw `%` ranges (OOD on Weekly); `id(bars)` aliases freed slice memory in truncation tests! | Replace 2h `model.txt` with scale-free `Q_birth`; key cache by `(symbol, len(bars), bars[-1].date, bars[-1].time, tf, clock)` + `use_cache=False` option. |

### 3. End-to-End Causal HTF Demand/Supply Lifecycle Architecture

```mermaid
flowchart TD
    B2H["2h Causal Prefix: bars[0..t] (Knowable <= decision_clock)"] --> AGG["EnrichedPeriodBar Aggregator (higher.py Clock Contract)"]
    AGG --> COMP["Strictly Completed Bars (Daily < day OR >= 15:30; Weekly < current_monday)"]
    AGG --> PART["Live Partial Bar (Read-Only Intraday State - Zero Zone Birth or Invalidation)"]

    COMP --> DET["Generalized 1..3 Base DBR/RBR Demand & RBD/DBD Supply Detector"]
    DET --> BIRTH["Immutable Birth Snapshot at t_birth (16 Scale-Free Features + Q_birth)"]
    BIRTH --> EVOL["Hysteresis Evolution State Machine (t_birth+1 .. t_comp - 17 Features)"]
    EVOL --> POOL["3-Channel Permutation-Invariant Aggregator (K = 0..19 Safe)"]

    subgraph CHANNELS ["Three Fixed-Size Aggregation Channels"]
        C1["Ch 1: Primary Anchor Slot Z* (Max Overlap or Nearest <= 1 ATR)"]
        C2["Ch 2: Nearest Mature Virgin Floor Below (n_touches == 0, exc >= 2.0 ATR)"]
        C3["Ch 3: Hawkes/DeepSets Kernel Pool (Spatial x Age x Freshness Mass M_tf)"]
    end

    POOL --> C1
    POOL --> C2
    POOL --> C3
    COMP --> SUP["Opposing RBD/DBD Supply Curve + Blue-Sky MNAR (blue_sky_flag + supply_proximity)"]
    PART --> LIVE["Live-Partial Sub-Block (in_zone, penetration, delta_ratio, vol_pace)"]

    C1 --> OUT["Curated ~36-40 Scale-Free HTF Zone Feature Vector + 8 Gate-0 Checks (<= 1e-12)"]
    C2 --> OUT
    C3 --> OUT
    SUP --> OUT
    LIVE --> OUT
```

### 4. Complete Engineering Feature Tables (100% Scale-Free, Strictly Causal)

#### (a) Daily & Weekly Birth State Schema (Frozen at `t_birth`, `16` Features per `{tf} ∈ {d, w}`)
Notation: $A_0 = \text{atr}_{14}(t_{\text{birth}})$, $V_0 = \text{avg\_volume}_{14}(t_{\text{birth}})$ (strictly prior 14 completed bars). Demand boundaries: `z_high = base_high`, `z_low = min(leg_in.low, base_low)` if `DBR` else `base_low` (exact mirror for Supply `RBD/DBD`). Active lookback: `MAX_HTF_AGE_DAILY = 250` trading days (~1 yr), `MAX_HTF_AGE_WEEKLY = 150` weeks (~3 yrs).

| # | Feature (`{tf} ∈ {d, w}`) | Exact Causal Formula at `t_birth` | Microstructure Rationale |
|---:|---|---|---|
| 1–3 | `{tf}_is_dbr`, `{tf}_is_super_legout`, `{tf}_is_strict_1base` | Binary structural origin flags (`1.0` / `0.0`) | Reversal vs. continuation, 3-bar SUPER impulse vs. SINGLE, strict 1-bar base |
| 4–5 | `{tf}_base_span`, `{tf}_base_tightness_atr` | `be - bs + 1` in `{1, 2, 3}`; `(base_high - base_low) / A_0` | Urgent bidding & volatility compression before institutional launch |
| 6–8 | `{tf}_leg_in_drop_atr`, `{tf}_leg_out_thrust_atr`, `{tf}_leg_out_body_ratio` | `|C - O|_in / A_0`; `(C_{t_birth} - eff_open) / A_0`; `sum(body) / total_range` | Incoming impulse vs. clean institutional displacement (`>= 0.85 A_0` SINGLE, `>= 1.25 A_0` SUPER) |
| 9–11 | `{tf}_departure_vol_ratio`, `{tf}_departure_delta_ratio`, `{tf}_base_delta_ratio` | `mean(vol_lo)/V_0`; `sum(delta_lo)/sum(buy+sell)` (BVC fallback); `sum(delta_base)/sum(buy+sell)` | Real institutional volume & orderflow imbalance aggregated from 2h CSVs (Cont et al. 2014; Easley et al. 2012) |
| 12–15 | `{tf}_zone_height_atr`, `{tf}_birth_ema20_dist`, `{tf}_birth_ema50_dist`, `{tf}_birth_trend_align` | `(z_high - z_low)/A_0`; `(C - ema20)/A_0`; `(C - ema50)/A_0`; `(ema20 - ema50)/A_0` (+ Daily `C > ema200`) | Structural thickness & macro trend alignment at birth |
| 16 | `{tf}_p_accept_or_quality` (`Q_birth`) | Deterministic scale-free structural quality $Q_{\text{birth}} = \sigma(S_{\text{birth}}) \in (0, 1)$ below | Replaces OOD 2h `model.txt` with timeframe-invariant quality |

$$S_{\text{birth}} = 0.30\,\text{clip}\!\left(\frac{\text{thrust\_atr} - 1.0}{2.0}, -1, 2\right) + 0.25\,\left(\frac{\text{leg\_out\_body\_ratio} - 0.55}{0.35}\right) + 0.20\,\text{clip}\!\left(\log(1 + \text{dep\_vol\_ratio}) - 0.7, -1, 2\right) + 0.15\,\text{dep\_delta\_ratio} - 0.10\,\text{clip}\!\left(\text{base\_tightness\_atr} - 0.8, -0.5, 2\right)$$

#### (b) Zone Evolution Trajectory (`t_birth → t_now`, Hysteresis Episode Machine, `17` Features per `{tf}`)
To defeat multi-bar touch inflation (where a 4-day consolidation inside a zone falsely counts as `n_touches = 4`), the state machine enforces **departure hysteresis**: a zone must clear `low > z_high + 0.25 * A_0` (or `close > z_high + 0.50 * A_0`) before any subsequent visit opens a new touch episode. Hard structural invalidation occurs **only on completed HTF closes `< z_low`** (never on intraday partial dips!).

| Group | Features (`17` Total per `{tf}`) | Exact Causal Definition & Edge Handling |
|---|---|---|
| **Age & Maturity (4)** | `{tf}_age_bars`, `log_{tf}_age`, `{tf}_max_excursion_since_birth_atr`, `{tf}_is_coformed_immature` | `t_comp - t_birth`; `max(H - z_high)/A_0`; `1` if `(tf=='d' & age<=10)` or `max_exc < 2.5` (directly isolates `-0.105R/-0.132R` bull traps!) |
| **Retest & Mitigation (8)** | `{tf}_n_touches_prior`, `{tf}_is_fresh_virgin`, `{tf}_is_mature_fresh`, `{tf}_max_penetration_pct_prior`, `{tf}_remaining_unmitigated_pct`, `{tf}_bars_since_last_touch`, `{tf}_last_touch_bounce_atr`, `{tf}_touch_decay_slope` | Hysteresis episode count; `is_fresh * (1 - is_coformed)`; deepest prior mitigation fraction `[0, 1.5]` & untouched liquidity slice `1 - pen`; OLS slope of consecutive episode bounces (`< 0` = liquidity exhaustion; `0.0` + indicator if `< 2` episodes) |
| **Orderflow Absorption (3)** | `{tf}_cum_vol_in_zone_ratio`, `{tf}_cum_delta_in_zone`, `{tf}_net_absorption_ratio` | Overlap-weighted or exact 2h-footprint cumulative volume & delta inside `[z_low, z_high]`; `log1p(vol_ratio) * 0.5*(1+delta) / (0.15 + min(pen, 1))` (high = massive positive-delta volume defending shallow penetration) |
| **Structural Integrity (2)** | `{tf}_ever_closed_below_low`, `{tf}_wick_sweep_count` | Pristine (`0`) vs. spring-reclaim mode (`1`); count of completed bars with `low < z_low` & `close >= z_low` (reclaimed stop-hunts, Osler 2003) |

#### (c) 2h-in-Daily / 2h-in-Weekly Nesting & Opposing-Supply Curve Position (Solving Blue-Sky MNAR)
- **Nesting Alignment:** `ltf_inside_daily_zone_frac`, `ltf_inside_weekly_zone_frac` (exact fraction of 2h `[L_2h, H_2h]` inside union of active HTF demand zones), `ltf_inside_{tf}_unmitigated_frac` (fraction nested inside the *untouched* deep slice `[z_low, min_prior_low]`), `ltf_to_{tf}_low_atr = (L_2h - z*_low) / A_tf`, `n_stacked_daily_below`, `n_stacked_weekly_below`, and `has_triple_tf_confluence`.
- **Blue-Sky MNAR Decomposition (NEVER Median-Impute Missing Overhead Supply!):** Because `30.0%` of touches have zero overhead Daily supply and `39.9%` have zero overhead Weekly supply (earning `+0.267R` Runner vs. `+0.155R` when blocked), encode opposing `RBD/DBD` supply via six NaN-safe features per timeframe:
  - `{tf}_blue_sky_flag` (`1.0` when active overhead supply is empty)
  - `{tf}_supply_proximity` $= \exp(-\max(0, S_{\text{near}} - P_{\text{now}}) / (\tau_{\text{tf}} A_{\text{tf}}))$ (`tau_d = 2.0, tau_w = 1.5`) — maps brick-wall resistance (`0 ATR`) to **`1.0`** and **Blue-Sky (`+inf`) cleanly to `0.0`** with zero `NaN`s!
  - `dist_to_nearest_{tf}_supply_atr`, `dist_to_nearest_{tf}_supply_r` (constant `2.5 * A_D` denominator so zero `P_RW` cheat!), `nearest_{tf}_supply_is_fresh`, and `{tf}_curve_pos = clip((P_now - D_near) / (S_near - D_near), -0.5, 1.5)` paired with `has_{tf}_curve`.

#### (d) 3-Channel Permutation-Invariant Multi-Zone Aggregation (`K = 0..19` Safe)
Active Daily demand counts range from `0` (`10.0%`) to `19` (median `3`), and Weekly demand from `0` (`12.2%`) to `15` (median `3`). Instead of sparse flattening (`570` cols), aggregate deterministically via **DeepSets** (Zaheer et al. 2017) + **Hawkes/Spatial Decay** (Mei & Eisner 2017; Che et al. 2018):
1. **Channel 1 — Primary Controlling Anchor (`Z*_tf`):** Highest-overlap active zone (tie-break: `is_mature_fresh`, `Q_birth`, `-age`), else nearest below within `1.0 HTF ATR`, paired with `has_{tf}_anchor`.
2. **Channel 2 — Nearest Mature Virgin Floor Below (`Z_virg`):** Nearest untouched zone (`n_i = 0`, `exc >= 2.0 ATR`, `z_low <= P_now`), exporting `has_{tf}_virgin_below`, `virgin_below_prox = exp(-dist/2.0)`, `quality`, and `log_age`.
3. **Channel 3 — Hawkes/Spatial-Decay Kernel Pool over ALL `0..K` Zones:** With fixed prior weights (zero holdout tuning):
   $$w_i = \exp\!\left(-\frac{d_i}{1.5}\right) \cdot \exp\!\left(-\frac{\text{age}_i}{\tau_t}\right) \cdot \frac{1}{1 + 0.50\, n_i} \cdot m_i$$
   (90 days Daily / 60 weeks Weekly; `m_i = 0.25` if co-formed immature else `1.0`), exporting `{tf}_support_mass` $= \sum w_i$ (`0.0` when `K = 0`), `{tf}_log_active_count`, `{tf}_attn_quality`, `{tf}_attn_absorption`, `{tf}_attn_unmitigated`, and `{tf}_max_weighted_strength`. Total production budget: **`~36–40` compact, scale-free features**.

#### (e) Strict Zero-Leakage Clock Contract ([higher.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/higher.py)) & 8 Gate-0 Assertions
- **NSE Clock Rules ([clock.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/clock.py)):** `09:15 → 11:15 (0.32)`, `11:15 → 13:15 (0.64)`, `13:15 → 15:15 (0.96)`, `15:15 → 15:30 (1.00)`.
- **Completed vs. Live-Partial Isolation:** Zone discovery, structural break invalidation, and prior touch episodes run **strictly on `completed` bars**. Intraday/intraweek state enters **only** through a separate read-only `htf_live_*` sub-block (`htf_live_in_anchor_zone`, `htf_live_penetration_pct`, `htf_live_below_zone_low`, `htf_live_delta_ratio`, `htf_live_vol_pace`).
- **8 Mandatory Automated Gate-0 Unit Tests:** (1) Multi-clock/multi-weekday real-bar truncation equality (`<= 1e-12` with `use_cache=False`), (2) Adversarial future-bar mutation (`0.0` bitwise diff), (3) Intraday partial-bar non-confirmation & non-invalidation test (defeating Sobreiro et al. 2026's `0.20`-AUC HTF lookahead trap), (4) 4-day holiday-week Weekly boundary safety test, (5) Exact price (`×7.31`) & volume (`×3.19`) scale-invariance proof (`<= 1e-12`), (6) Empty-set `K = 0` & Blue-Sky `n_sup = 0` zero-NaN test, (7) Hysteresis episode + `bars[fill_idx].high = 1e6` isolation test, and (8) `BANNED_FEATURE_COLS` contract audit.

---

## Part III — Breakthrough Pillar 2: Feeding In-Between 2h, Daily & Weekly Candle Sequences

### 1. Empirical Sequence Reality & Anti-Leakage Boundaries (`< 2024-01-01`)

- **Variable Journey Span (`L = fill_index - zone_end`):** In `imc_bridge_pre2024.csv` (`n = 1,682`), `20.4%` return in `1–3` bars, **`52.7%` in `<= 10` bars**, `75.3%` in `<= 32` bars, `84.2%` in `<= 64` bars, and **`15.8%` span `65–598` bars** (`3.9%` take `3–7.5` months!). Fixed trailing windows alone lose zone-birth context on long journeys; naive time-resampling (PAA) warps candle duration by `100×`.
- **Unlabeled SSL Corpus Boundary (Critical Anti-Leakage Fence):** `RL/data` holds `1,038,389` total 2h bars, of which **`769,668` are strictly `< 2024-01-01`** and **`268,721` are `2024+`**. Any Self-Supervised Pretraining MUST physically exclude `2024+` for Holdout AND truncate strictly to `< val_year` inside every expanding pre-2024 OOF fold (`~350k–680k` bars)!
- **Fixing NSE's `15:15:00` 15-Minute Sawtooth:** Normalize every 2h bar's volume strictly against the **rolling 20-observation causal median of the SAME intraday time slot** (`09:15` vs. prior 20 `09:15` bars; `15:15` vs. prior 20 `15:15` bars; Muhurat `>= 17:00` excluded), scale candle anatomy by Brownian slot-effective ATR $\text{atr\_eff}_k = \text{atr2h}_k \sqrt{\Delta_k / 120}$ ($\sqrt{15/120} = 0.354$, matching empirical `2.58 / 6.40 = 0.40`), and expose an explicit `bar_dur_frac` channel!

### 2. Head-to-Head Comparison of Sequence Encoder Families (`n = 1,000–2,500` Labeled, `769,668` Pre-2024 Unlabeled)

| Evaluation Criterion | **Path Log-Signatures (`iisignature`) + 3-Phase Pooling** | **MiniROCKET / MultiRocket / HYDRA (`aeon`)** | **Self-Supervised Pretraining (`Causal TS2Vec` / `Masked PatchTST` → Frozen Probe)** | **Multi-Scale 1D-CNN / TCN / BiGRU-Attention (End-to-End)** |
|---|---|---|---|---|
| **Handles Variable `L ∈ [1, 598]`?** | **Native & Exact.** Lyndon-basis log-sig maps any `L >= 1` to `21` (depth 2) / `91` (depth 3) terms; 3-Phase splits at causal `t_apex`. | Fixed windows (`2h: 64`, `Daily: 61`, `Weekly: 53`); pairs directly with Log-Signatures for `L > 64` memory. | **TS2Vec:** Native variable `L` (per-bar embeddings pooled across `[zone_end..t]`). **PatchTST:** Fixed `W=64` (`patch=4..8`). | Severe padding/masking distortion (`53%` have `L<=10`, `4%` `L>256`); BiGRU breaks prefix causality. |
| **Leverages `769,668` Pre-2024 Unlabeled Bars?** | No (exact rough-path geometric transform). | Unsupervised bias calibration strictly on inner-train. | **YES — Primary Unlock** (`350k–770k` strictly `< val_year` bars = `150×–500×` more steps than labeled trades!). | No (trains `50k–350k` weights directly on `n_eff ~ 150–300` market episodes!). |
| **Supervised Overfit Risk on `n ~ 1,300–1,800`** | **Very Low** (`~63–91` features → strong L2 Ridge/Logistic, effective DoF `5–15`). | **Low** (`4k–10k` fixed kernels + closed-form L2 RidgeCV; SOTA in Middlehurst et al. 2024 Bake Off Redux!). | **Very Low at Probe Stage** (encoder **100% frozen**; only `32–96` L2 linear probe weights trained on labels!). | **CRITICAL RISK** (rapidly memorizes `2021/2023` bull signatures; inflates DSR `N_trials`). |
| **Strict `bars[:t+1]` Causality** | Exact (`0.0` diff forward iterated integral). | Exact (`0.0` diff trailing slice `[t-W+1..t]`). | Exact when TS2Vec replaces symmetric convs with **left-only causal dilated convs** + `< val_year` fence. | Only causal TCN (never BiGRU); TimesNet FFT latches onto artificial period-4 `15:15` sawtooth! |
| **Colab Runtime** | **CPU `< 15s`** (C++ `iisignature`). | **CPU `~2–4 min`** (Numba `aeon`, all 3 TFs × 5 folds). | **Colab T4/L4 GPU `~15–25 min`** (5 fold-causal pretraining runs). | GPU `~20–40 min` + heavy HPO search penalty. |
| **Architectural Priority** | **TIER 1 — Ship First (Core)** | **TIER 1 — Ship First (Core)** | **TIER 2 — High-Value Unlock** | **TIER 3 ONLY** (bottlenecked `<8k`-param FiLM/TCN gated behind Tier 1/2 proof) |

### 3. Exact Scale-Free Multi-Timeframe Tensor Channels & Leak-Free Stacking Flow

```mermaid
flowchart LR
    RAW["Causal Prefix bars[0..t] + Causal NIFTY-100 Cross-Sectional Medians"] --> S1A
    RAW --> S1B
    RAW --> S2
    RAW --> S3

    S1A["Stream 1A: Trailing 2h Tensor (N, 14, 64) - Slot-Norm Vol + ATR + Zone Mask"] --> E1["Tier 1: MultiRocket-HYDRA -> Nested OOF Ridge | Tier 2: Frozen Causal TS2Vec Probe"]
    S1B["Stream 1B: Full Variable Journey bars[zone_end..t] (L = 1..598) - 3-Phase Pooling + 6-Ch Log-Sig"] --> E2["Nested Purged OOF L2 Logistic / Ridge Factor (seq_path_sig_logit)"]
    S2["Stream 2: Daily Tensor (N, 11, 61) - 60 Completed + 1 Live Partial (Own dATR_14)"] --> E3["Daily MiniRocket -> Nested OOF Factor (seq_daily_mr_logit)"]
    S3["Stream 3: Weekly Tensor (N, 11, 53) - 52 Completed + 1 Live Partial (Own wATR_14)"] --> E4["Weekly MiniRocket -> Nested OOF Factor (seq_weekly_mr_logit)"]

    E1 --> META["4-5 Scalar OOF Sequence Factors + Curated Tabular & HTF Features (Total d <= 25-30) -> Regime-Invariant Ensemble"]
    E2 --> META
    E3 --> META
    E4 --> META
```

#### Exact Channel Specifications (Zero Raw Prices, Zero Raw Macro Breadth Levels, ~21.5 MB Total RAM)
1. **Stream 1A — Trailing 2-Hour Tensor `(N, 14, 64)` (`bars[t-63 .. t]`):**
   - `ret1_atr`, `body_slot_atr`, `uwick_slot_atr`, `lwick_slot_atr` (slot-adjusted `atr_eff`), `dist_uoc_high_atr` (`asinh` compressed), `dist_true_low_atr`, `log_rel_vol_slot` (20-bar same-slot causal median), `fp_delta_ratio` (`delta/vol`), `fp_absorption`, `dist_ema20_atr`, `dist_ema50_atr`, `rel_ret_nifty_atr` (strictly beta-neutral `stock_ret_atr - nifty100_median_ret_atr`), `bar_dur_frac` (`1.0` vs. `0.125` for `15:15`), and `zone_phase_mask` (`0` pre-zone, `0.5` base, `1.0` post-zone). *(SSL pretraining uses the 11 zone-agnostic channels.)*
2. **Stream 1B — Full Variable-Length Journey (`bars[zone_end .. t]`, `L ∈ [1, 598]`):**
   - **Causal 3-Phase Trajectory Pooling (~28 features):** Anchored at causal apex $t_{\text{apex}} = \arg\max_{k \in [\text{zone\_end}+1..t]} H_k$, cleanly separating **(i) Departure Phase** (follow-through velocity, delta, slot-vol), **(ii) Apex/Excursion Phase** (`max_excursion_datr`, `apex_time_frac`, apex distribution wicks/delta, relative alpha at apex), and **(iii) Return/Approach Phase** (pullback velocity, return-vs-departure speed asymmetry, volume dry-up vs. panic climax, final-3-bar absorption, idiosyncratic vs. market dip).
   - **Truncated Path Log-Signatures (`iisignature`, Morrill et al. 2020):** Basepoint-zeroed, time-augmented **6-channel diffusive-scaled cumulative path** (`tau ∈ [0,1]`, zone-anchored `asinh` excursion, `1/sqrt(L)` cumulative `fp_delta_ratio`, `log_rel_vol_slot`, excess volatility `TR/atr_eff - 1`, and `rel_ret_nifty_atr`). Global depth-2 gives **`21` terms** (6 displacements + 15 signed **Lévy areas** capturing lead-lag between orderflow and price!), plus **2-Segment Apex-Split depth-2 (`2 × 21 = 42` terms)** on `[zone_end..t_apex]` and `[t_apex..t]`.
3. **Stream 2 — Daily Tensor `(N, 11, 61)` (`60` Completed `< bar.date` + `1` Live Partial):**
   - Uses **own Daily Wilder `dATR_14`** and exact causal elapsed session fraction `f_day ∈ {0.32, 0.64, 0.96, 1.00}` on the partial bar: `d_ret1_atr`, `d_body_atr`, `d_uwick_atr`, `d_lwick_atr`, `d_dist_uoc_high_atr`, `d_log_rel_vol`, `d_delta_ratio`, `d_dist_ema20_atr`, `d_dist_ema200_atr`, `d_rel_ret_nifty_atr`, `d_is_partial`.
4. **Stream 3 — Weekly Tensor `(N, 11, 53)` (`52` Completed `< current_monday` + `1` Live Partial):**
   - Fixes legacy [htf_encode.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/htf_encode.py#L68-L71) (`#L69`)'s cross-TF ATR bug by normalizing strictly with **own Weekly Wilder `wATR_14`** and elapsed weekly minutes / `1875` (`clipped >= 0.10`); identical 11-channel schema (`w_dist_ema20_atr`, `w_dist_ema50_atr`, etc.).

### 4. Strict Leak-Free OOF Embedding Stacking & Causal TS2Vec Protocol
- **Nested 5-Fold Purged Inner-CV:** Inside every outer purged training fold (`return_year < Y`, `outcome_known_year <= Y-1`, `160`-bar horizon purge + 5d embargo), fit scalers, MultiRocket/MiniRocket transforms, Log-Signature Ridge probes, and frozen SSL probes strictly on inner-train and emit **only `4–5` scalar OOF log-odds factors** (`seq_path_sig_logit`, `seq_2h_mr_logit`, `seq_daily_mr_logit`, `seq_weekly_mr_logit`, `seq_ssl_2h_logit`) into the meta-model. This prevents in-sample sequence scores from hijacking tree splits and keeps `n / p > 45`.
- **Strictly Causal TS2Vec (Tier 2):** Replace symmetric `Conv1d(padding='same')` with **left-only causal dilated convolutions** (Bai et al. 2018), pretrain strictly on `< Y` unlabeled 2h bars (`L_crop = 256`), freeze 100% of weights, and pool **`[h[t], mean(h[zone_end+1 : t+1]), h[t] - h[zone_end]]`** (`96` dims) into a strongly L2-regularized linear probe.
- **5 Gate-0 Sequence Checks:** Prefix truncation `<= 1e-12`, future-bar mutation `0.0`, same-day intraday partial-bar mutation `0.0`, SSL pretrain date fence `< fold_val_year` (`<= 2023-12-29` for Holdout), and zero macro-level channel audit. Also directly accelerates **Stage 1 (`t_appr`)** where ML already exhibits genuine signal (`0.843` Bad-Entry AUC, `0.628` Sweep AUC)!

---

## Part IV — Breakthrough Pillar 3: Unlocking Untapped `2015–2018` Local Data + CPCV & Sample Uniqueness

### 1. Exact Causal Data Recovery Audit (`2015–2023`, All 100 NIFTY-100 CSVs, `< 2024-01-01`)

Running the exact frozen zone detector ([zones.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/zones.py) + [score.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/score.py) at `ACCEPT_AT = 0.55`) and causal Stage 1 / Mode L1 / `struct_clearance` pipeline directly on `RL/data` with the **1-year causal warmup** (`HigherBook.allows_decision` in [higher.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/higher.py#L25-L121), already proven in [outcome_rows.csv](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/outcome/outcome_rows.csv) from `2016-06-02`; Daily 200-EMA `min_periods=120` is ready by Aug 2015!):

| Year | Active Syms | Accepted Zones (`1-Yr` Gate) | Accepted (`3-Yr` Old Gate) | Causal Fills (`1-Yr`, ret yr) | **Mode L1 Actionable (`1-Yr`)** | **`STD+A+` (`1-Yr`)** | Market Regime Added |
|---:|---:|---:|---:|---:|---:|---:|---|
| **2016** | 81 | **407** | 0 | **297** | **190** | **60** | Choppy / Demonetization consolidation |
| **2017** | 85 | **430** | 0 | **296** | **172** | **70** | Broad NSE bull melt-up |
| **2018** | 88 | **461** | 400 | **381** | **274** | **94** | NBFC / IL&FS midcap bear market |
| **`2016–2018` Untapped** | **81–88** | **+1,298** | *400* | **+974** | **+636 (+58.7%)** | **+224 (+61.4%)** | **3 Distinct New Regimes!** |
| **`2019–2023` (`1-Yr` Gate)** | 89–95 | 2,549 | 2,416 | 1,827 | 1,182 | 403 | Includes younger IPO listings post 1-yr |
| **`2016–2023` Total (`1-Yr`)** | **95** | **3,847** | *2,816* | **2,801** | **1,818** | **627** | **8 Full Pre-2024 Years!** |
| *Old IMC Bridge (`2019–2023`)* | *—* | *2,457 (`a5r`)* | *—* | *1,682* | *1,084* | *365* | *2019 had `train_n = 0`!* |
| **Net Pre-2024 Expansion** | — | **+56.6%** | — | **+66.5%** | **+67.7%** | **+71.8%** | **2020 `train_n`: `224 → ~870+` (`3.9×`)!** |

> [!TIP]
> **Decoupling `a5r_bad` From Human Labels:** Because `y_bad_entry` in `dataset_labeled.csv` is a human label only available from Feb 2018+, keep `a5r_bad` trained on `dataset_labeled.csv` (or replace it with causal sweep/trap structural models) while unlocking the full **`2016–2023` (`1,818` actionable / `627` `STD+A+`)** corpus for all Stage-2/3 Bounce, Exit, Sequence, HTF, and Bandit models!

### 2. Correlation-Adjusted Sample Uniqueness (`u_i^ICC`) & Return-Attributed Weights

Because concurrent NIFTY-100 trades overlap heavily (`mean c_t = 12.58`, `N_eff_LdP = 87.7`, empirical pairwise overlap correlation `rho = 0.1712`, `N_eff_ICC = 353.7`), we weight every training fold **strictly fold-locally** (`resolve_time < eval_start`, zero evaluation trades counted in concurrency):

1. **Kish / ICC-Adjusted Uniqueness Weight** (bridging López de Prado's single-asset `rho = 1` bound and multi-stock partial correlation):
   $$u_i^{\text{ICC}} = \frac{1}{|\mathcal{T}_i|} \sum_{t \in \mathcal{T}_i} \frac{1}{1 + \hat{\rho}_{\text{tr}}(c_t - 1)}$$
   Pair with tree bagging `subsample = clip(mean(u_i^ICC), 0.35, 0.70)` (or Sequential Bootstrap for Random Forests).
2. **Return-Attributed Sample Weight (on Cost-Clean `r10` / Gross R):**
   $$\tilde{w}_i = u_i^{\text{ICC}} \cdot \left(0.25 + \min(|r_{\text{clean}, i}|,\, 2.50)\right), \qquad w_i = |\mathcal{I}_{\text{tr}}| \cdot \frac{\tilde{w}_i}{\sum_j \tilde{w}_j}$$
   Verified on Pre-2024 `P4_SWING_SAFE` (`n = 1,083`), this single causal formula **cuts `be_exit` noise loss share by `-49.7%` (`21.1% → 10.6%`)**, **boosts `stop_loss` risk focus by `+41.4%` (`25.9% → 36.6%`)**, and **boosts `cap_target` runner focus by `+124.7%` (`4.0% → 8.9%`)**!

### 3. Combinatorial Purged Cross-Validation (`CPCV`), Embargoing & PBO Control

Fix BOTH validation flaws in [train_decision_model.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/train_decision_model.py#L185-L197):
1. **Patch Inner-CV Leakage Immediately:** Replace `StratifiedKFold(n_splits=3, shuffle=True)` with **5-Block Purged-Embargoed Time-Series K-Fold** for hyperparameter `C`, temperature `T`, and threshold calibration.
2. **Outer Evaluation via `CPCV(N = 10, k = 2)` (Bailey et al. 2017; Arian et al. 2024):** Partition chronologically sorted pre-2024 data (`2016–2023`, `n = 1,818`) into **`N = 10` contiguous blocks** (`~182` trades / `~9.6` months each) and choose `k = 2` test blocks — yielding **`45` train/test splits and `9` complete stitched 8-year OOS equity paths**:
   $$\phi(10, 2) = \frac{2}{10}\binom{10}{2} = 9 \text{ complete OOS paths}$$
3. **Exact Span Purge + `20`-Trading-Day Embargo:** Exclude any training trade overlapping any test block's full `[earliest_entry, latest_resolve]` span (`max` trade span `63` cal days), PLUS a **`20`-trading-day (`28`-cal-day)** post-test embargo to extinguish `EMA50` / `60`-bar swing / `200`-day EMA autocorrelation.
4. **Hard Overfitting Gate:** Compute **CSCV Probability of Backtest Overfitting (`PBO`)** and **Deflated Sharpe Ratio (`DSR`)** across all tested trials; require **`PBO <= 0.25`**, **`>= 7 / 9` complete CPCV paths beating Job 2 Run #6**, **`DSR >= 0.90`**, AND a **strict causal expanding walk-forward sanity check** (`2019–2023`) to confirm zero future-trained regime drift leakage.

---

## Part V — Breakthrough Pillar 4: Next-Generation ML Targets, SOTA Small-Tabular Ensembles & Regime-Invariant Generalization

### 1. Replacing Payoff-Blind `win_wide`: Five Economically Aligned Target Paradigms

Pre-2024 empirical SNR diagnostics prove `win_wide` had the **lowest mean `|Spearman IC|` (`0.0328`)** of all targets, rising `+17%` on `r10_wide` (`0.0384`), **`+37%`** on `live_hit_150_sw` (`0.0451`), and **`+45%`** on `live_mfe_pre_stop_r` (`0.0477`, Pearson `+52%`). We replace unweighted binary `win_wide` with five synergistic formulations (ALL computed on **fixed-cost `r10` / gross R** to defeat the `25 bps` tie-break bug):

1. **`|r_clean|`-Weighted Cost-Sensitive Meta-Labeling (Elkan 2001; Bahnsen et al. 2015):**
   Weighting BCE by $w_i = u_i^{\text{ICC}} \cdot |r_{\text{clean}, i}|$ gives a foundational mathematical identity:
   $$\frac{\hat{p}^*(x)}{1 - \hat{p}^*(x)} = \frac{P(y=1 \mid x)\,\mathbb{E}[r \mid y=1, x]}{P(y=0 \mid x)\,\mathbb{E}[|r| \mid y=0, x]} = \text{Conditional Profit Factor}(x)$$
   Thus the Bayes-optimal decision boundary **$\hat{p}^*(x) > 0.50$ is mathematically identical to $\mathbb{E}[R \mid x] > 0$ (`Profit Factor(x) > 1.0`)**!
2. **3-Class Ordinal Payoff Decomposition (`3cls_rband`):**
   Split outcomes into `C0` (`FULL_LOSS: r <= 0`, `26.5%`, mean `-1.034R`), `C1` (`SCRATCH_BE_OR_TINY: 0 < r <= 0.35R`, `33.9%`, mean `+0.237R`), and `C2` (`MEANINGFUL_WIN: r > 0.35R`, `39.6%`, mean `+0.786R`)—lifting oracle $R^2$ on `r25_wide` from `79.4% → 88.6%` (`+9.1%`). Train two nested cumulative heads ($q_1 = P(Y \ge 1 \mid x)$ and $q_{2|1} = P(Y = 2 \mid Y \ge 1, x)$) and decide strictly by **Bayes-optimal Expected-R and Trade Sharpe**:
   $$\widehat{\mathbb{E}}[R \mid x] = \hat{P}(C_2 \mid x)\,\hat{\mu}_2^{\text{tr}} + \hat{P}(C_1 \mid x)\,\hat{\mu}_1^{\text{tr}} - \hat{P}(C_0 \mid x)\,|\hat{\mu}_0^{\text{tr}}|$$
   This cleanly separates a `75%`-green trend candidate (`+0.249R`) from a `75%`-green BE-scratch trap (`+0.002R`) that binary `win_wide` scored identically!
3. **Discrete-Time Competing-Risks Survival Analysis (`dur_bars`):**
   Pre-2024 discrete-time cause-specific hazards prove severe **non-proportional time dynamics**: `h_Win / h_SL` starts at **`0.62×` in bars `[1, 20]`** (stop-losses dominate early), `be_exit` peaks in `[21, 40]` (`h_BE = 0.0967`), and trend winners surge to **`5.95×` in bars `[81, 120]`**! Expanding training trades across `6` bins (`[1..20], [21..40], [41..60], [61..80], [81..120], [121..160]`) with causes `{Win, SL, BE}` (`P4`) or `{TP1.5, SL}` (`P3`) and right-censoring `max_hold_close` reconstructs exact competing-risks Cumulative Incidence Functions (`CIF_k`) without Kaplan-Meier upward bias—enabling **Capital Velocity ranking** ($\widehat{\mathbb{E}}[R \mid x] / \widehat{\mathbb{E}}[T \mid x]$) under our Max-8 slot bottleneck!
4. **Weekly-Bucket Cross-Sectional Learning-to-Rank (`LGBMRanker` / `XGBRanker` `lambdarank`):**
   Because `c_t > 8` on **`78.7%` of trading days** and **`90.8%` of actionable trades fall in ISO weeks with `>= 3` candidates** (mean `4.4`, p90 `8.0`), framing each ISO week as an IR query (`qid`) with graded relevance `y_rel ∈ {0, 1, 2, 3}` on **fixed-cost `r10`**, group uniqueness weights, and **strictly causal trailing-5-trading-day cross-sectional rank features** (never using Friday to z-score Monday!) makes slot allocation invariant to additive market drift (Poh et al. 2021).
5. **Joint `P3_SWING_RUNNER` (`+0.366R` OOF, `PF 1.92`) + Multi-Task Excursion Regularization:**
   `P3_SWING_RUNNER` is a textbook symmetric double-barrier target (`49.95%` Actionable win rate, skewness `+0.029`, `+1.38R / -1.02R`, `r = 0.750` with `live_hit_150_sw`). Jointly training auxiliary high-SNR targets (`y_sl`, `live_hit_150_sw`, `log1p(live_mfe_pre_stop_r)`, `r10_P4`, `r10_P3`) via **Kendall homoscedastic uncertainty weighting** (tiny `<1,500`-param residual MLP) or deterministic **Purged-OOF Multi-Target GBDT Stacking** regularizes latent representations and drives dual-profile mean-variance routing between `P4` (`4.5R` MaxDD) and `P3` (`+0.366R` upside).

### 2. Diverse 6-Family SOTA Small-Tabular Ensemble Stack for Google Colab (`T4 / L4 GPU`)

Grounded in `TabReD` (ICLR 2025 Spotlight — temporal-shift benchmarks) and `TabArena` (NeurIPS 2025), **cross-family ensembling** dominates every single model family, while **retrieval architectures (`TabR`, `ModernNCA`) degrade under temporal drift** and must be **excluded**:

| # | Model Family | Package & Class | Inductive Bias & Temporal Resilience | Regime-Invariance Mechanism | Colab T4/L4 GPU Runtime (5 Folds) |
|---:|---|---|---|---|---|
| **1** | **Bayesian ICL Foundation A** | `tabpfn` (`TabPFNClassifier` v2, *Nature* 2025) | Pretrained SCM prior; amortized Bayesian marginalization; **0 HPO trials** (`n <= 10k`). | `B = 5` GroupDRO / year-balanced causal context bags (`(X_ctx, y_ctx)` serialized in live bundle!). | `~20–45s` *(20–40× faster than CPU)* |
| **2** | **Open Scalable ICL Foundation B** | `tabicl` (`TabICLClassifier` v2, ICML 2026) | Column-then-row attention + query-aware softmax + Muon; **0 HPO trials**; scales seamlessly to expanded data. | `B = 5` GroupDRO / year-balanced causal context bags. | `~10–25s` |
| **3** | **Parameter-Efficient Ensembled MLPs** | `tabm` + `pytabkit` (`TabM` ICLR 2025, `RealMLP-TD` NeurIPS 2024) | PLR numerical embeddings + `k = 32` rank-1 BatchEnsemble sub-models; **survived `TabReD` temporal drift**; meta-tuned defaults! | **Exact PyTorch autograd on Hybrid GroupDRO + V-REx Excess Log-Loss** (year-stratified minibatches). | `~45–90s` |
| **4** | **Oblivious/Symmetric GBDT** | `catboost` (`depth = 3..4`, `l2_leaf_reg = 15`) | Symmetric level-wide splits strongly resist local regime memorization. | Stage-wise GroupDRO environment reweighting across 5 boosting blocks + monotone constraints. | `~25–50s` |
| **5** | **Leaf-Wise + Depth-Wise GBDTs** | `lightgbm` + `xgboost` (`max_depth = 2..3`, `reg_lambda >= 15`) + `dro` | Axis-aligned interactions (`subsample = u_bar_ICC`, `colsample = 0.6`). | Analytic **V-REx + GroupDRO custom `(grad, hess)`** OR `dro` / `MixMax` (ICLR 2025) function-space DRO. | `~20–40s` |
| **6** | **Regularized Linear Anchor** | `scikit-learn` / PyTorch (`QuantileTransformer` + `L2 Logistic`) | Strictly monotonic global boundary; ultra-low variance anchor. | Direct convex **GroupDRO + V-REx Excess Log-Loss**. | `< 5s` |

- **Anti-Overfit HPO Discipline ("Better by Default"):** Evaluate the **Zero-HPO Tier (`TabPFN v2`, `TabICLv2`, `RealMLP-TD`, `TabM`, `pytabkit` TD GBDTs)** FIRST (`1` trial per family!). Only if needed, run tightly bounded **Multi-Objective Purged-CPCV Optuna (`<= 25–40` trials)** simultaneously minimizing (1) worst-year Excess Log-Loss and (2) cross-year Excess Log-Loss std, selecting the **Pareto centroid** (never a spiky argmax!).
- **Meta-Blending:** Combine calibrated logits via a **convex simplex blend shrunk toward uniform `1/6`** ($\min_w \mathcal{L}_{\text{inv}}^{\text{inner}}(w) + \kappa \sum (w_m - 1/6)^2$), preventing GBDTs from zeroing out stabilizing PFN/TabM/L2 weights.
- **Colab GPU Setup (~3–6 min total runtime vs. 25–45 min CPU):**
  ```bash
  !pip install -q tabpfn tabicl "pytabkit[models]" tabm lightgbm catboost xgboost dro venn-abers boruta optuna iisignature aeon scikit-learn scipy pandas numpy
  ```

### 3. Curing Bull-vs-Choppy Inversion: 4-Stage Feature Stability Gate + Hybrid GroupDRO / V-REx

1. **Pre-Optuna 4-Stage Strictly Causal Feature Gate (Fit Strictly Inside `< eval_yr`):**
   - **Gate 1 — Yearly Rank-IC Sign-Consistency:** Require `>= 75%` of training years with identical Rank-IC sign on fixed-cost `r10`, `|ICIR| >= 0.50`, and worst-year opposite-sign inversion bounded `>= -0.05`. *(On `win_wide`, `18/18` old IMC features flip sign at least once across `2019–2023`: `16/18` fail `>= 4/5` consistency on all `n = 1,674` purged bridge rows [leaving `a5r_p_sweep` & `live_mfe_q75`], and `16/18` fail full Gate 1 on Actionable `n = 1,084` [leaving only `zone_height_datr` & `a5r_p_sweep`]!)*
   - **Gate 2 — López de Prado ONC Clustered MDA:** Cluster surviving features by Spearman distance via Optimal Number of Clusters (ONC), permute entire clusters in purged inner CV, drop clusters with `Clustered MDA <= 0`, and keep top `1–2` highest-`|ICIR|` representatives per cluster.
   - **Gate 3 — Within-Year Block-Shuffled Boruta + GroupDRO-L1 Stability Selection (`Pi_j >= 0.65`).**
   - **Gate 4 — Hard Parsimony Cap (`d_final <= 15–25` features)** enforcing `>= 15–20` minority events per feature.
2. **Hybrid GroupDRO + V-REx on *Excess* Log-Loss (Never Passing Regime ID as Feature!):**
   Because base win rate shifts across years (`2021: 77.6%` vs. `2022: 70.7%`), raw V-REx wastes capacity equalizing irreducible Bayes entropy $H(\pi_e)$. Subtracting $H(\pi_e)$ yields **Environment Skill Risk** $\Delta \mathcal{R}_e(\theta) = \mathcal{R}_e(\theta) - H(\pi_e)$ (`< 0` beats base rate; `> 0` inverts!):
   $$\mathcal{L}_{\text{inv}}(\theta) = \sum_{e \in \mathcal{E}} q_e \, \Delta \mathcal{R}_e(\theta) + \beta_{\text{rex}} \operatorname{Var}_{e \in \mathcal{E}}\!\big(\Delta \mathcal{R}_e(\theta)\big) + \lambda \|\theta\|_2^2$$
   with environments spanning purged historical years (`2016..eval_yr-1`) and secondary 4 causal prior-day Volatility × Trend quadrants. For LightGBM/XGBoost, this maps cleanly to an exact analytic second-order custom `(grad, hess)` objective that dynamically amplifies gradients on whichever historical year is currently lagging!

### 4. Genuine `80–85%+` `A+` Precision via Cross-Venn-ABERS + Conformal Selection + ACI

To issue honest `A+` signals that hold up under regime shift without threshold curve-fitting:
1. **5-Fold Purged Cross-Venn-ABERS (`venn-abers`):** Outputs finite-sample valid probability interval `[p_0(x), p_1(x)]` and epistemic uncertainty width `w_VA(x) = p_1(x) - p_0(x)`, automatically exposing sparse out-of-distribution tails!
2. **Worst-Regime Prior Shift (Zero Holdout Peeking):** Shift lower bound `p_0(x)` via exact Bayes odds from pooled training base rate to the worst historical training year base rate (`p_0^rob`), proactively baking in a `-3%` to `-4%` regime buffer.
3. **Conformal Selection (`FDR <= alpha`, Jin & Candès 2023) + Causal Online ACI (Gibbs & Candès 2021):** Compute conformal threshold `tau_FDR(alpha)` (`alpha = 0.18`, Wilson 90% UCB, `n_min >= 40`) and declare `A+` strictly when:
   $$\Big[\, p_0^{\text{rob}}(x) \ge 1 - \alpha_t \,\Big] \;\land\; \Big[\, s(x) \ge \hat{\tau}_{\text{FDR}}(\alpha_t) \,\Big] \;\land\; \Big[\, p_1(x) - p_0(x) \le 0.08 \,\Big] \;\land\; \Big[\, \widehat{\mathbb{E}}[R \mid x] \ge +0.15R \,\Big]$$
   Whenever a previously issued `A+` trade resolves (`resolved_at < t`), update $\alpha_{t+1} = \operatorname{clip}(\alpha_t + 0.015(\alpha_{\text{target}} - \mathbb{I}\{Y_{\text{res}}=0\}), 0.08, 0.25)$—automatically tightening `A+` entry during drawdowns!

#### Realistic Trade-Volume Feasibility Table (Exact Binormal ROC Math on Constant-Geometry `P4_SWING_SAFE`)

| True Purged OOS AUC | **Pre-2024 Base (π = 0.746)**<br>Cov @ `80%` / `82.5%` / `85%` Prec | **Inside `struct_clearance` (π = 0.759)**<br>Cov @ `80%` / `82.5%` / `85%` Prec | **Choppy Shifted Base (π = 0.697)**<br>Cov @ `80%` / `82.5%` / `85%` Prec |
|---:|---:|---:|---:|
| **`0.54`** *(current `struct_clearance`)* | `4.1%` / `0.1%` / `0.0%` | `12.4%` / `0.7%` / `0.0%` | **`0.0%` / `0.0%` / `0.0%`** |
| **`0.58`** | `36.5%` / `13.9%` / `3.3%` | **`50.5%` / `21.8%` / `6.0%`** | `7.6%` / `1.9%` / `0.3%` |
| **`0.60`** *(Minimum Viable Bar)* | `49.6%` / `26.0%` / `10.1%` | **`62.0%` / `35.2%` / `15.0%`** | **`17.4%` / `6.9%` / `1.9%`** |
| **`0.65`** *(Target for 85% Choppy `A+`)* | `69.8%` / `51.2%` / `33.1%` | **`78.0%` / `59.2%` / `39.8%`** | **`41.9%` / `27.3%` / `15.4%`** |

---

## Part VI — Breakthrough Pillar 5: Tight-SL Decoupling, Adaptive Exits (Contextual Bandits/OPE), Footprint Orderflow & Orthogonal NSE Signals

### 1. Decoupled Volatility Exits & Swing `Mode L2` Pullback Re-Entry

> [!WARNING]
> **Hard Execution Law (Kaminski & Lo 2014; Lo & Remorov 2017):** Never scale BE lock distance or Chandelier trailing width purely as a multiple of tight `risk` when `SL < 2.25× dATR`, and never place swing delivery stops below `1.25× dATR` (`~3.3%`), where `25 bps` cost-in-R explodes past `0.075R` and 1-day normal noise guarantees whipsaw.

- **`P4_DECOUPLED` & `P3_DECOUPLED`:** Anchor all exit breathing room strictly to causal `fill_datr` (`bars[: fill_idx + 1]`):
  - **Initial SL:** `1.5×`, `2.0×`, or `2.5× dATR` (hard floor `>= 1.25× dATR`).
  - **BE Lock (`P4_DECOUPLED`):** `e + max(1.00 * fill_datr, 0.75 * risk)` — guarantees a full `1.0× dATR` (`~2.7%`) favorable swing before breakeven ever arms!
  - **Chandelier Trail:** `max(1.50 * fill_datr, 0.75 * risk)` (`P4_DECOUPLED`), or armed only at `+1.75 * fill_datr` (`P3_DECOUPLED`).
  - **Upside Target / Cap:** `e + max(6.50 * fill_datr, 3.00 * risk)` (`P4_DECOUPLED`) or fixed TP `e + {3.0, 3.75, 4.5} * fill_datr` (`P3_DECOUPLED` — giving a true **`2.5R`** target when `SL = 1.5 dATR` and `TP = 3.75 dATR`!).
- **Swing `Mode L2` Pullback Re-Entry (`max_wait = 4` bars = 1 NSE day):** Upgrading [train_causal_bounce.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/job%202/train_causal_bounce.py) for swing delivery: after touch-bar close confirms alive (`touch_close > a5r_stop`), if `touch_close > uoc_high + 0.15 * fill_datr`, rest a limit bid at `pb_limit = uoc_high + 0.15 * fill_datr` with runaway cancel at `pb_limit + 1.10 * fill_datr`. Enforce **conservative ambiguity resolution** (if a bar opens above `pb_limit` and hits both `cancel_up_p` and `pb_limit`, assume runaway cancel; never credit same-bar TP on a pullback fill bar!) and always audit **BOTH filled `ExpR` AND unconditional `fill_rate × ExpR_filled`** to measure adverse selection transparently.

### 2. Bounded `K = 4`-Arm LCB-Pessimistic Contextual Bandit (Routing `P4` vs. `P3` Safely)

Pre-2024 `STD+A+` exhibits strong regime-dependent exit optimality: in the lowest `vol_ratio_2h` tercile (`n = 122`), `datr_15` earns `+0.160R` and `P3_RUNNER_TRAIL100` reaches **`+0.442R`** vs. `P4_SWING_SAFE` `+0.204R`; in mid/high volatility, `datr_15` collapses to `-0.033R / -0.002R` while `P4` and `P3_FIXED` dominate. Across all `365` trades, `P3 > P4` on `52.6%` and `P4 > P3` on `47.4%` (`std(P3 - P4) = 0.899R`).

- **Bounded Action Space (`K = 4` Arms):**
  - `a_0` (`SAFE_ANCHOR`): `Mode L1` + `2.5× dATR` + `P4_SWING_SAFE` (Job 2 Run #6 verbatim fallback!)
  - `a_1` (`RUNNER_WIDE`): `Mode L1` + `2.0× dATR` + `P3_SWING_RUNNER` (`3.0× dATR` / `1.5R` TP, zero BE choke)
  - `a_2` (`RUNNER_TRAIL`): `Mode L1` + `2.0× dATR` + `P3_DECOUPLED` (arm trail `+1.75 dATR`, trail `1.50 dATR`)
  - `a_3` (`TIGHT_PULLBACK_RUNNER`): `Mode L2` + `1.5× dATR` + `P3_DECOUPLED` (`TP = 3.75 dATR` = `2.5R`, strictly gated to low-vol high-absorption regimes where `cost_r <= 0.065R`)
- **Offline Counterfactual Uplift + Pessimistic LCB Routing:** Because our simulator observes the complete counterfactual vector historically, train Ridge / depth-2 LightGBM regressors on compact orthogonal context (`d <= 12`, per Zhang et al. 2023 ORDC bound) predicting advantage $\Delta_{i, a} = r_{i, a} - r_{i, a_0}$, with `B = 50` monthly block-bootstrap uncertainty:
  $$\pi_{\text{LCB}}(x) = \arg\max_{a \in \{a_0..a_3\}} \Big(\hat{\mu}_{\Delta_a}(x) - \lambda_{\text{pess}} \cdot \hat{\sigma}_a(x)\Big), \qquad (\hat{\mu}_{\Delta_{a_0}} \equiv 0,\; \hat{\sigma}_{a_0} \equiv 0)$$
  When an OOD regime arrives, bootstrap uncertainty widens and the policy **automatically falls back to `a_0` (`Job 2 Run #6`)**!
- **Live Bandit Updates (OPE) & Offline RL Graduation Threshold:** Once live broker fills log single-arm bandit feedback (ε-greedy floored propensities `>= 0.05`), evaluate candidate policies offline using **Doubly Robust (Dudík et al. 2011)**, **SWITCH-DR (Wang et al. 2017)**, and **SNIPS (Swaminathan & Joachims 2015)** before promoting. Defer sequential bar-by-bar Offline RL (**IQL / CQL**) until we pool `>= 5,000` trajectories (using Weighted DR OPE per Thomas & Brunskill 2016).

### 3. Zero-New-Data Microstructure Upgrades Inside Existing `RL/data` CSVs

#### A. Price-Level Footprint Upgrade (`<price>=<buy_vol>/<sell_vol>` Verified in `RL/data` & [load.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/load.py#L167))
*(Orientation Warning: Unlike CME `Sell x Buy`, our files store **`buy/sell`** — verified bitwise against `buy_volume`/`sell_volume` on `NSE_ABB_2hour.csv`!)* Replace `snapshot.py`'s broken 5 scalars with **11 strictly causal microstructure features** (`bars[: fill_index + 1]`):
1. **Multi-Bar CVD Divergence (`zone_end → fill_index`):** `fp_cvd_leg_norm`, `fp_cvd_div_birth_to_touch = CVD_leg/Vol_leg - tanh((close_fill - close_zone_end) / (2 * fill_datr))` (price drops back to demand while cumulative delta holds positive!), and `fp_cvd_approach_decel` (selling exhaustion across final 3 bars vs. prior 3 bars).
2. **True Signed Diagonal & Stacked Imbalances (Fixes [snapshot.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/snapshot.py#L226-L235), `#L233`):** Compare `buy` at level `k` vs. `sell` at level `k - 1` (`>= 3.0×` & level volume `>= v_min`) to compute `fp_stacked_buy_imb_max` (contiguous institutional offer-sweep run), `fp_stacked_sell_imb_max` (liquidation risk), `fp_signed_diag_imb_net`, and zone-band multi-level OFI **`fp_zone_band_mlofi`** weighted exponentially inside `[true_zone_low, uoc_high]` (Xu et al. 2019; Kolm et al. 2023).
3. **Passive Lower-Wick Absorption Efficiency (Resolves Negative-Delta Paradox):**
   $$\text{fp\_passive\_wick\_absorb\_eff} = \frac{\max(0,\; S_{\text{wick}} - B_{\text{wick}})}{\max(\text{volume}_t, 1)} \times \text{lower\_wick\_ratio}_t \times \text{CloseLoc}_t$$
   Captures hidden passive iceberg buyers absorbing panic market sellers ($S_{\text{wick}} \gg B_{\text{wick}}$) while snapping the close high—paired with its bearish mirror `fp_upper_wick_trap_eff`.
4. **POC Migration & Trapped Cost-Basis Support:** `fp_poc_migration_atr = (POC_fill - POC_uoc) / touch_atr2h`, `fp_close_minus_poc_atr` (heaviest traded level sitting *underneath* close), and `fp_poc_delta_sign`.
5. **Bar-Reconstructed 10-Bucket VPIN (`fp_vpin_10b` & `fp_signed_vpin_10b`, Easley et al. 2012):** Group trailing volume backwards from `fill_index` into `10` equal-volume buckets of size `avg_volume_14d / 8.0`; high `fp_vpin_10b` with negative signed flow flags toxic informed liquidation approaching the zone!

#### B. Pre-2024 Empirical Discovery: U-Shaped NIFTY-100 Sector-Peer Clustering & Market-Neutral Sector RS
Mapping all 100 `RL/data` symbols to official NSE NIFTY-100 sectors (`FIN 23`, `IND_CAP 16`, `CONSUMER 13`, `POWER_ENERGY 12`, `AUTO 10`, `MAT_MET 9`, `HEALTH 8`, `IT 6`, `TELECOM 2`, `REALTY 1`) and counting strictly causal same-sector peer demand-zone touches (`[d-3d, d]` with `peer_ts <= self_ts`) on Pre-2024 data uncovered a **dramatic U-shaped structural regime**:

| Same-Sector Peer Touches (`[d-3d, d]`, `peer_ts <= self_ts`) | Actionable `P4` Exp25 / Grn% | Actionable `P3` Exp25 / Grn% | **`STD+A+` `P4` Exp25 / Grn%** | **`STD+A+` `P3` Exp25 / Grn%** | Microstructure Mechanism |
|---|---:|---:|---:|---:|---|
| **`0` peers (Isolated pullback)** | `n=657`: **`+0.148R`** / `75.3%` | **`+0.224R`** / `51.8%` | `n=234`: **`+0.232R` / `79.5%`** | **`+0.442R` / `61.1%`** | Healthy dip inside intact/leading sector (Moskowitz & Grinblatt 1999; Ali & Hirshleifer 2020) |
| **`1` peer** | `n=284`: `+0.064R` / `70.4%` | `+0.089R` / `46.5%` | `n=94`: **`+0.026R` / `68.1%`** | **`+0.063R` / `44.7%`** | **Active sector rollover / distribution!** (`-0.205R` P4 / `-0.379R` P3 drop!) |
| **`2` peers** | `n=91`: **`+0.020R`** / `67.0%` | **`+0.034R`** / `42.9%` | `n=29`: `+0.129R` / `72.4%` | `+0.213R` / `48.3%` | Ongoing sector sell-off; high cross-stock correlation risk |
| **`3+` peers (Capitulation)** | `n=51`: **`+0.203R`** / **`78.4%`** | **`+0.348R`** / **`56.9%`** | `n=8`: `+0.203R` / `75.0%` | `+0.198R` / `50.0%` | Capitulation washout (market-wide `13+` touches: `n=23`, **`+0.356R`**, **`91.3%` grn**, `P3 +0.774R`!) |

**Four Zero-Leakage, Market-Neutral Sector Features (Compliant with `MACRO_LEVEL_BAN_COLS`):**
- `sec_peer_rs_20d` (leave-one-out prior-day 20d median sector return minus NIFTY-100 median — zero mean in both bull & bear years!), `stock_vs_sec_pullback_5d`, `sec_peer_zone_touches_3d` paired with non-linear regime flags `is_sec_rollover_1_2` and `is_washout_ge3`, PLUS a zero-ML portfolio guardrail: **Max-1 open position per sector whenever `sec_peer_rs_20d < 0`** (Max-2 otherwise).

### 4. Genuinely Orthogonal External NSE Data Feeds (Zero-Leakage Acquisition & Alignment)

1. **NSE Bhavcopy Delivery % & Split-Invariant Delivery Turnover (`2015–2026` Three-Era Lossless Stitching):**
   - *Economic Edge (Llorente et al. 2002):* Decomposes volume into demat-settled institutional positional transfers (`DELIV_QTY`) vs. intraday retail/HFT churn—completely invisible in OHLCV and 2h footprints!
   - *3-Era Stitching:* Era 1 (`2015–2019`): join `cm{DDMONYYYY}bhav.csv.zip` + `MTO_{DDMMYYYY}.DAT` (`SERIES == 'EQ'`, `record_type == 20`); Era 2 (`2020–present`): `sec_bhavdata_full_{DDMMYYYY}.csv`; Era 3 (mid-2024+): cross-check UDiFF `BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip` for permanent **`ISIN`** mapping across renames (`ZOMATO→ETERNAL`, `LTI→LTM`, `ADANITRANS→ADANIENSOL`, `TATAMOTORS` split).
   - *Strict Causal Contract:* Lock **`bhav_date < bar.date`** universally (NSE publishes post-market ~18:00–19:00 IST). Compute 4 split-invariant stationary features: `deliv_pct_z20`, `deliv_rupee_ratio_20d` (using `DELIV_QTY × AVG_PRICE`!), `deliv_birth_conviction` (delivery z-score on zone creation date), and `deliv_approach_asym_5d`.
2. **Point-in-Time Quarterly Earnings Blackout & PEAD Regime Filter (SEBI LODR Regulation 29):**
   - *Economic Edge (Bernard & Thomas 1989; Harshita et al. 2018 on NSE):* Eliminates binary `-2R/-3R` overnight result-gap stop-outs and flags post-earnings positive-drift (`PEAD`) tailwinds!
   - *SEBI May 2024 Amendment Hygiene:* Prior notice under SEBI LODR Reg 29 changed from `5 calendar days` (pre-May 2024) to **`2 working days`** (post-May 2024). Store `(symbol_isin, intimation_timestamp_ist, board_meeting_date, result_release_timestamp_ist)` from official NSE Reg-29 RSS/API archives; make a meeting visible **strictly iff `intimation_timestamp_ist <= bar_ts`** and enforce a **uniform `<= 2` working-day blackout** across both historical backtest and live production! Add `is_post_earnings_pead_window` (`1..15` trading days post `result_release_timestamp_ist < bar_ts`) and price-based SUE proxy `last_earnings_gap_datr`.
3. **Secondary Signal — FII/DII Daily Cash Flow-Shock (`flow_date < bar.date`):** Strictly 5-day flow-shock z-scores (`fii_net_z20`, `dii_absorb_ratio` — never raw levels!) to confirm `>= 3`-peer capitulation washouts.

---

## Part VII — Prioritized, Falsifiable Implementation Roadmap (Phase A → Phase D)

Ordered strictly by **ROI / Overfitting-Risk Ratio**, keeping total counted strategy trials lean (`N_trials <= 35` across the entire program vs. Step 3's `188`!) so Deflated Sharpe Ratio (`DSR`) remains statistically meaningful.

```mermaid
flowchart LR
    PA["Phase A: Data Expansion 2016-2018 + Purged CPCV(10,2) + Uniqueness + Decoupled Exits"] --> GA["Gate A: 100% Gate-0 Pass (<=1e-12) + 1,818 Actionable + Zero Inner-CV Leak"]
    GA --> PB["Phase B: HTF Zone Lifecycle + Payoff-Aware Targets (3-Cls/Survival/LTR/P3) + Footprints + Sector Clustering"]
    PB --> GB["Gate B: Pre-2024 CPCV PBO <= 0.25 + >= 7/9 Paths Beat Run #6 + OOF AUC >= 0.57"]
    GB --> PC["Phase C: Multi-TF Sequences (Log-Sig/MultiRocket/Causal TS2Vec) + 6-Family GroupDRO/V-REx Stack + Venn-ABERS/CRC A+ + LCB Bandit"]
    PC --> GC["Gate C: Choppy-Year AUC >= 0.55 + Pooled AUC >= 0.60 + A+ >= 80% Every Year + DSR >= 0.90"]
    GC --> PD["Phase D: Stitched NSE Bhavcopy Delivery % + SEBI Reg-29 Earnings Blackout + FII/DII Washout"]
    PD --> GD["Final Single-Shot Verification: Frozen Bundle Tested ONCE on Untouched Forward / Holdout Split"]
```

### Phase A — Data Foundation, Validation Hygiene & Decoupled Execution (Highest ROI, Lowest Overfit Risk, Zero External Data)
- **Deliverables:**
  1. **Causal `2016–2023` Dataset Builder:** Run [zones.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/zones.py) + [score.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/score.py) directly on `RL/data` with 1-year warmup, expanding pre-2024 training data to **`1,818` actionable / `627` `STD+A+` trades** (`+67.7%`) and eliminating the `2019` `train_n = 0` hole.
  2. **Fix Inner-CV Leakage & Build `CPCV(N=10, k=2)` + `u_i^ICC` Engine:** Patch [train_decision_model.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/train_decision_model.py#L185-L197) (`#L196` shuffled `StratifiedKFold` → Purged-Embargoed 5-fold inner CV + `20d` embargo + `45`-split CPCV + CSCV `PBO` + `DSR` logger).
  3. **Decoupled Volatility Exits (`P4_DECOUPLED`, `P3_DECOUPLED`) & Swing `Mode L2` Simulator:** Anchor BE/trail/TP to `fill_datr`; fix cost-clean target columns (`r10_wide`, `swing_runner_net_r_010r`).
- **Go/No-Go Gate A:** `100%` Gate-0 assertions in [test_v2_leakage.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/job%202/test_v2_leakage.py) + [test_imc_integrity.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/inter%20model%20communication/test_imc_integrity.py) pass (`<= 1e-12` truncation, zero `bars[fill_idx].high` leakage, zero fold-weight overlap, zero `25 bps` tie-break correlation `|rho| < 0.05` within winners); `P3_SWING_RUNNER` (`2.0×–2.5× dATR`) & `P4_DECOUPLED` verified across all `8` pre-2024 years (`2016–2023`).

### Phase B — Orthogonal Structural Alpha Engine (Zero External Data, High-SNR Features & Payoff-Aware Targets)
- **Deliverables:**
  1. **`htf_zones.py` Engine:** `EnrichedPeriodBar`, `1..3`-base Daily/Weekly `DBR/RBR/RBD/DBD`, Birth + Hysteresis Evolution state, Blue-Sky MNAR supply curve, 3-channel Hawkes/DeepSets aggregator (`~36` features), passing all 8 HTF Gate-0 checks (including exact `×7.31` price & `×3.19` volume scale invariance).
  2. **Upgraded Footprint (`fp_*`) + Market-Neutral Sector Clustering (`sec_*`):** Fix [snapshot.py](file:///C:/Users/HP/Desktop/Project%20Broker%20Model/RL/Model/snapshot.py#L226-L235) (`#L233`) unsigned imbalance; implement CVD divergence, signed diagonal stacked imbalances, passive wick absorption, POC migration, 10-bucket VPIN, leave-one-out `sec_peer_rs_20d`, U-shaped `sec_peer_zone_touches_3d`, and Max-1/sector weak-sector cap.
  3. **Payoff-Aware Targets + 4-Stage Feature Stability Gate:** Train `|r_clean|`-weighted CS-BCE, `3cls_rband` Ordinal Expected-R, 6-bin Discrete Competing-Risks Survival (`CIF` → Capital Velocity), Weekly-Bucket `LGBMRanker` (`Max-8` cap), and `P3_SWING_RUNNER` continuation models—strictly after Gate 1–4 stability filtering (`>= 75%` yearly sign consistency, `|ICIR| >= 0.50`, ONC Clustered MDA, Boruta, `d <= 20`).
- **Go/No-Go Gate B (Strictly `2016–2023` Purged OOF & CPCV):**
  - `CPCV PBO <= 0.25` across all Phase B trials (`N_trials <= 15`).
  - Beats Job 2 Run #6 (`struct_clearance`) on **`>= 7 / 9` complete CPCV OOS paths** AND on causal expanding `2019–2023` OOF on **both `Exp25` AND `Total R` under `Max-8` concurrency cap and `0.10R` stress cost**.
  - Beats constant base-rate Log-Loss/Brier in `>= 6 / 8` pre-2024 years with pooled OOF `AUC >= 0.57`.

### Phase C — Multi-Timeframe Sequences, 6-Family Regime-Invariant Stack, Selective `A+` & LCB Exit Bandit (Colab T4/L4 GPU)
- **Deliverables:**
  1. **Tier 1 & Tier 2 Sequence Factors:** Add Stream 1B (3-Phase Causal Pooling + `iisignature` Depth-2 Global & Apex-Split Log-Signatures) and Streams 1A/2/3 (`aeon` MultiRocket/MiniRocket on 2h/Daily/Weekly) via nested 5-fold purged OOF (`4` scalar factors); then add **Fold-Causal Left-Padded `TS2Vec`** (pretrained strictly `< val_year` on `RL/data` pre-2024 bars, frozen weights → 1 OOF L2 probe). Keep only factors with standalone OOF `AUC >= 0.525` and `>= 6/8` positive years.
  2. **6-Family Regime-Invariant Colab GPU Stack:** `TabPFN v2` + `TabICLv2` (year-balanced context bags) + `TabM / RealMLP-TD` (PyTorch GroupDRO + V-REx Excess Log-Loss) + `CatBoost` + `LightGBM/XGBoost` (analytic V-REx/GroupDRO objective) + `Quantile-L2 Logistic`, blended via uniform-shrunk logit simplex (`~3–6 min` on T4/L4 GPU).
  3. **Honest Selective `A+` Gate + `K = 4` LCB Contextual Bandit:** 5-fold Purged Cross-Venn-ABERS `p_0^rob` + Conformal Selection (`FDR <= 0.18`, `w_VA <= 0.08`, `n_min >= 40`) + online causal ACI; `K = 4` LCB-pessimistic exit/SL bandit (`a_0` safe Run #6 fallback).
- **Go/No-Go Gate C (Strictly `2016–2023` Purged OOF & CPCV):**
  - **Cures Regime Inversion:** Excess Log-Loss `<= 0` in `>= 6 / 8` years AND **`AUC >= 0.55` in choppy/bear years (`2016`, `2018`, `2019`, `2020`, `2022`)**.
  - **Honest `A+` Bar:** Pooled OOF `AUC >= 0.60` (or `>= 0.58` inside `struct_clearance`); Venn-ABERS + Conformal `A+` tier achieves **`>= 80%` precision in every year with `n >= 15`**, `ECE <= 0.03`, `CSCV PBO <= 0.25`, and honest `DSR >= 0.90`.
  - **Bandit Guardrail:** `K = 4` LCB router beats `a_0` (`P4_SWING_SAFE`) on `>= 7 / 9` CPCV paths under `25 bps` + `0.10R` stress AND cleanly falls back to `a_0` under synthetic OOD feature perturbation.

### Phase D — External Orthogonal NSE Data Feeds & Final Single-Shot Locked Verification
- **Deliverables:**
  1. **Stitched `2015–2026` NSE Bhavcopy Delivery % Parquet** (ISIN-indexed, `bhav_date < bar.date`, 4 stationary features).
  2. **Point-in-Time SEBI Reg-29 Earnings Blackout Calendar** (`intimation_timestamp_ist <= bar_ts`, uniform `<= 2` working-day blackout + post-earnings PEAD gap) + FII/DII washout confirmation.
- **Go/No-Go Gate D & Final Untouched Forward/Holdout Verification Protocol:**
  - Phase D external overlays (`N_trials <= 6`) must cut pre-2024 `MaxDD` by `>= 15%` or lift `ExpR` under both `25 bps` and `0.10R` stress without violating Gate-0 `date < bar.date` and Reg-29 `intimation_ts <= bar_ts` unit checks.
  - **Single-Shot Locked Verification Rule:** Freeze **one** final architecture, feature list, serialized `(X_ctx, y_ctx)` PFN context, simplex weights, Venn-ABERS calibrator, and conformal cutoffs strictly on `<= 2023-12-31`. Evaluate **exactly ONCE** on `2024–2026` (and thereafter track strictly live forward out-of-sample paper/production fills in `2027+`!) with **zero post-holdout retuning**. Because `2024–2026` was previously scored once by Job 2 Run #6 and IMC Step 4, treat `2024–2026` as a **frozen parity/regression gate** and require **live forward walk-forward (`2027+`)** with logged OPE propensities as the ultimate unseen confirmation!

---

## Part VIII — Complete Web Research References & Verified Citations

All titles, authors, years, and URLs below are preserved verbatim from verified specialist web research.

### 1. Higher-Timeframe Support/Resistance, Demand Zones & Multi-Timeframe Anti-Leakage
1. Osler, C. L. (2000). *Support for Resistance: Technical Analysis and Intraday Exchange Rates*. FRBNY Economic Policy Review. [FRBNY](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEzOxtMHNmMfiKN7h51IsJKFzXXnX455Z1ZaChvLGDMSR02bP66bDFyu8ixSn0HYRMCRqvrS_ERjxLnD2Egh9xHj-xE22fYDL6pEItcRwN0gu8ILMlBF3M5XlxjzmfyIgoxRUGCtx-mwJTUkV_XJUpySAgA)
2. Osler, C. L. (2003). *Currency Orders and Exchange Rate Dynamics: An Explanation for the Predictive Success of Technical Analysis*. *The Journal of Finance*, 58(5), 1791–1819. [FRBNY](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFfEzloBIHcyzSmwMTyRT-bQKWUk0moIrsxvZ5NlkQnwnpHqMLo34HGJ-xCqSfYg_yhvApiClcXd51pBa3vGM794E45VwP9Hva9qvpdmKmHrKxtkf6aV7-z0iYwZ1dmepsxLDwxnKqbr-5_FtnFPBJI11w=)
3. Kavajecz, K. A., & Odders-White, E. R. (2004). *Technical Analysis and Liquidity Provision*. *The Review of Financial Studies*. [ResearchGate](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGraY-cT44f3DXTlAJh-jUoom1sIA1BV_ttH_XLy6gQmCBtWyO9Avnh5PLXtmVrRyEWkVmvtnk73b4eErlqzQg7vPupM6cZBcPOZ4f5r5lFw9zR6TeKTAr5FC7zEb3q4CbX26fu2irNw1NWj5labgrjRS2q8tV-DKn_Reuld0xrZgkU5ENrNKNxyz81z34ViY1f)
4. Lo, A. W., Mamaysky, H., & Wang, J. (2000). *Foundations of Technical Analysis: Computational Algorithms, Statistical Inference, and Empirical Implementation*. *The Journal of Finance*, 55(4), 1705–1765. [NBER](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFJH3dnsMxnsxk8nlDx9hWn3U4-aQfm4TvrBp8_7eDKJUjOS3_AmPKzJVpfuMRNGYJgQHTXq2kaxJLc4damuC7JZQemVVLDsjj5frTx92Hespoq2OGFxw==)
5. Zapranis, A., & Tsinaslanidis, P. E. (2012). *Identifying and evaluating horizontal support and resistance levels: an empirical study on US stock markets*. *Applied Financial Economics*, 22(19), 1571–1585. [RePEc](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEFig918sc2zZq6Q40dBF3p_UBTXyq33dppJCVYTHKnD2-KzbVuCQq1-ei_4Rv7jqwahulCXT9Uvyj62qAKLZggaqcLR9Z2qEzhq5mJZUFlcdDqo9AkF99D8cY24jmdhA-D3wfNB422p-tLWgvNdUst1a5XxjE=)
6. Chan, J. Y.-L., Phoong, S. W., Cheng, W. K., & Chen, Y.-L. (2022). *Support Resistance Levels towards Profitability in Intelligent Algorithmic Trading Models*. *Mathematics*, 10(20), 3888. [MDPI](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH4qHQd2P9r3QikdMpJMOWzxFzjn_dV4NRBXT8wxva8Mnm7Xh-ZLfZQeUkNWg4GLjFT93iZPHHJayyKrVueRO0TlvkgBCCCYC2yxBIiq86wbzCrD0WKEt4zLDDY9taRCA==)
7. Tran, V.-Q. (2023). *Combining Machine Learning with Support Resistance Method in a Trading Strategy*. *RIVF 2023*. [Semantic Scholar](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHEN72ZAeM88MVgcykqc0xEyI131YRv6u_IrNLK1lbni-kgiCcUB9sbvvektrxvzTImwB_7l-JXYEdt5hVpF_7fXNJFDU84EoAneKoPppFVhyfYWwvm3-g7CNZdq2jpHOm14bCED9b-WtX1HrGNMxZ47V_ToBWF7gqes-yZid9s2EjIvD3Hn5Hv9B_HiZuVslJr9M1kI9Vb4p7nqapzZfM8QzqvnNHT7XAKKTaE3OsTNir5RpPZnmMzIz4n-Q==)
8. George, T. J., & Hwang, C.-Y. (2004). *The 52-Week High and Momentum Investing*. *The Journal of Finance*. [AFA](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGZhvxWiVJyNrEMecL3BRHJxmxIgHLqMB-IGcefBm6pYWED0oYyiM8kMTPDth2kJLbKDP1a3_WyWz_ti4DwKjTCU5-CmGWsVhIXsqldbJ5iryoO49vWyEStIHHOIFs41izo)
9. Sobreiro, P., Martinho, D., Martins, R., & Vardasca, R. (2026). *Multi-Timeframe Feature Engineering for Bitcoin Market Prediction: A Price-Level-Agnostic Machine Learning Approach*. *Forecasting* (MDPI), 8(3), 40. [MDPI](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEm2_oi08ZyhFdrxcSYei_OLEl3XZAOJFR59lDy-AhpDEHmoGmPp3GQ2PJ8g6MdBReyVehG0ZktBSJaDKP91GPknIXj_EKUyaSnMqXsmP7AWNnUo1FMb9gbWUVC)
10. Zhang, X., et al. (2025). *Multi-period Learning for Financial Time Series Forecasting*. *ACM SIGKDD '25* (`arXiv:2511.08622`). [arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHP3DcSnTdoK7uAxaBHxadutmGVHqGQg63oadw6fFNuJLqPWFL4CN3zudLbKfKMxm3h_-vPzokF06u79AKx0tWJytfu0U0AhUjr7uy_yH-hxAWRV8ZPHYC-)
11. Zaheer, M., et al. (2017). *Deep Sets*. *NeurIPS 2017* (`arXiv:1703.06114`). [arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFkRTCQgLGhhTasjLkMqD4JZYEoXhHZqfDemqcES-OzRocsuJxAJPyHwCaxKoQlxFOSR2hDh2UdCuMl4y8hQOxLAiUCpEv9diihCe5qZUP0Y4zlhgfsLQ==)
12. Ilse, M., Tomczak, J. M., & Welling, M. (2018). *Attention-based Deep Multiple Instance Learning*. *ICML 2018* (`arXiv:1802.04712`). [arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFLrF7C0Dm57e-gthRyvNGaFsEluK_D7qAJgcaGB8xiPB9wWUgs6DQeOQa_htQ5STvBavELAE3YBljUM7iiY2Fd1fssHwflQoYxGPpEKGI8_wCaWGjbZA==)
13. Lee, J., et al. (2019). *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*. *ICML 2019* (`arXiv:1810.00825`). [arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHEfwgHNasiHA3G3__Oak2mcasjxbCzdCg_g-uRATSkf4VxKFKZ5B39uaLedj3skSHaQr3EmvID0QynL9nw_QPCQgxIyGwLQmI05-xgL9KUyfzbn9A8rA==)
14. Che, Z., et al. (2018). *Recurrent Neural Networks for Multivariate Time Series with Missing Values (GRU-D)*. *Scientific Reports* (`arXiv:1606.01865`). [arXiv](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGhLRfzxoB78QVVClHRMdSlrRJymNAMrAT1j-8NbowwUgCG7ky5A0oxchhrDAdXK-UhuMWONmbsXBZXC82CzUr4KPFahJjSwu8D-C6itqCMOvTPVdpZDQ==)
15. Mei, H., & Eisner, J. (2017). *The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process*. *NeurIPS 2017*. [NeurIPS](https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHtuwENj6w6yeeEWVnF68DiRV6Bszsv9cw9Uhquu_pJ5Zs74LO00GgnYrYE7feTFdrxOcRJzG9VkNXbRl1uQn4yxQiOq-Rj2AMnuxJhogdcwBiiL84b7uQFfsRVaTo29IELK1ozO-A94w49krKWPeuInVd-4KmHyQEd9x5XtvMA4COxF6-OLEjhlSWDHXMGsiEre8LAu-BIc9Z1-e-U4951742E5fC70X887PioDY8=)

### 2. Time-Series Kernels, Path Signatures, Self-Supervised Pretraining & Sequence Fusion
16. Dempster, A., Petitjean, F., & Webb, G. I. (2020). *ROCKET*. https://arxiv.org/abs/1910.13051
17. Dempster, A., Schmidt, D. F., & Webb, G. I. (2021). *MINIROCKET*. https://arxiv.org/abs/2012.08791
18. Tan, C. W., Dempster, A., Bergmeir, C., & Webb, G. I. (2022). *MultiRocket*. https://arxiv.org/abs/2102.00457
19. Dempster, A., Schmidt, D. F., & Webb, G. I. (2023). *HYDRA*. https://arxiv.org/abs/2203.13652
20. Middlehurst, M., Schäfer, P., & Bagnall, A. (2024). *Bake off redux: a review and experimental evaluation of recent time series classification algorithms*. *DMKD 2024*. https://arxiv.org/abs/2304.13029 · `aeon`: https://github.com/aeon-toolkit/aeon
21. Chevyrev, I., & Kormilitzin, A. (2016). *A Primer on the Signature Method in Machine Learning*. https://arxiv.org/abs/1603.03788
22. Reizenstein, J., & Graham, B. (2018). *The iisignature library*. https://arxiv.org/abs/1802.08252
23. Kidger, P., & Lyons, T. (2021). *Signatory*. *ICLR 2021*. https://arxiv.org/abs/2001.00706
24. Morrill, J., Fermanian, A., Kidger, P., & Lyons, T. (2020). *A Generalised Signature Method for Multivariate Time Series Feature Extraction*. https://arxiv.org/abs/2006.00873
25. Futter, O., Horvath, B., & Wiese, M. (2023). *Signature Trading*. https://arxiv.org/abs/2308.15135
26. Kidger, P., et al. (2020). *Neural Controlled Differential Equations for Irregular Time Series*. *NeurIPS 2020*. https://arxiv.org/abs/2005.08926
27. Nie, Y., et al. (2023). *PatchTST: A Time Series is Worth 64 Words*. *ICLR 2023*. https://arxiv.org/abs/2211.14730
28. Wu, H., et al. (2023). *TimesNet*. *ICLR 2023*. https://arxiv.org/abs/2210.02186
29. Ismail Fawaz, H., et al. (2020). *InceptionTime*. https://arxiv.org/abs/1909.04939
30. Bai, S., Kolter, J. Z., & Koltun, V. (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks (TCN)*. https://arxiv.org/abs/1803.01271
31. Yue, Z., et al. (2022). *TS2Vec: Towards Universal Representation of Time Series*. *AAAI 2022*. https://arxiv.org/abs/2106.10466
32. Woo, G., et al. (2022). *CoST: Contrastive Learning of Disentangled Seasonal-Trend Representations*. *ICLR 2022*. https://arxiv.org/abs/2202.01575
33. Hwang, Y., Zohren, S., & Lee, Y. (2024). *SimStock: Temporal Representation Learning for Stock Similarities*. https://arxiv.org/abs/2407.13751
34. Dong, J., et al. (2023). *SimMTM*. *NeurIPS 2023*. https://arxiv.org/abs/2302.00861
35. Shi, Y., et al. (2025 / AAAI 2026). *Kronos: A Foundation Model for the Language of Financial Markets*. https://arxiv.org/abs/2508.02739
36. Kim, T., et al. (2022). *RevIN*. *ICLR 2022*. https://arxiv.org/abs/2110.13971
37. Liu, Y., et al. (2022). *Non-stationary Transformers*. *NeurIPS 2022*. https://arxiv.org/abs/2205.14415
38. Zeng, Z., et al. (2023). *Financial Time Series Forecasting using CNN and Transformer*. J.P. Morgan AI Research. https://arxiv.org/abs/2304.04912
39. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on tabular data?* *NeurIPS 2022*. https://arxiv.org/abs/2207.08815
40. Perez, E., et al. (2018). *FiLM: Visual Reasoning with a General Conditioning Layer*. *AAAI 2018*. https://arxiv.org/abs/1709.07871
41. He, K., et al. (2014). *Spatial Pyramid Pooling*. https://arxiv.org/abs/1406.4729

### 3. Financial ML Targets, Meta-Labeling, Survival Analysis, Learning-to-Rank, Multi-Task & CPCV/PBO/DSR
42. López de Prado, M. (2018). *Advances in Financial Machine Learning* (Wiley) & (2020) *Machine Learning for Asset Managers* (Cambridge Univ. Press, https://doi.org/10.1017/9781108883658; *Clustered Feature Importance*: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3517595).
43. Joubert, J. F. (2022). *Meta-Labeling: Theory and Framework*. *JFDS*, 4(3), 31–44. https://doi.org/10.3905/jfds.2022.1.098
44. Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio*. *JPM*, 40(5), 94–107. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
45. Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). *The Probability of Backtest Overfitting*. *JCF*, 20(4). https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253
46. Arian, H., Norouzi Mobarekeh, D., & Seco, L. A. (2024). *Backtest Overfitting in the Machine Learning Era*. *Knowledge-Based Systems*, 305, 112477. https://doi.org/10.1016/j.knosys.2024.112477
47. Fine, J. P., & Gray, R. J. (1999). *A Proportional Hazards Model for the Subdistribution of a Competing Risk*. *JASA*, 94(446), 496–509. https://doi.org/10.1080/01621459.1999.10474144
48. Ishwaran, H., et al. (2014). *Random survival forests for competing risks*. *Biostatistics*, 15(4), 757–773. https://doi.org/10.1093/biostatistics/kxt039
49. Lee, C., et al. (2018). *DeepHit: A Deep Learning Approach to Survival Analysis With Competing Risks*. *AAAI 2018*. https://doi.org/10.1609/aaai.v32i1.11842
50. Nagpal, C., Li, X. R., & Dubrawski, A. (2020). *Deep Survival Machines*. https://arxiv.org/abs/2003.01176
51. Pölsterl, S. (2020). *scikit-survival*. *JMLR*, 21(212), 1–6. https://jmlr.org/papers/v21/20-729.html
52. Arroyo, Á., Cartea, Á., Moreno-Pino, F., & Zohren, S. (2023). *Deep Attentive Survival Analysis in Limit Order Books*. https://arxiv.org/abs/2306.05479
53. Hu, W., & Zhou, J. (2024). *Trading Signal Survival Analysis*. *Computational Economics*, 64, 3473–3507. https://doi.org/10.1007/s10614-024-10567-8
54. Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning*. *IJCAI 2001*. https://ijcai.org/proceedings/2001/fulltext/133.pdf
55. Bahnsen, A. C., Aouada, D., & Ottersten, B. (2015). *Example-Dependent Cost-Sensitive Decision Trees*. *ESWA*, 42(19), 6609–6619. https://doi.org/10.1016/j.eswa.2015.04.042
56. Newey, W. K., & Powell, J. L. (1987). *Asymmetric Least Squares Estimation and Testing*. *Econometrica*, 55(4), 819–847. https://doi.org/10.2307/1911031
57. Moody, J., & Saffell, M. (2001). *Learning to Trade via Direct Reinforcement*. *IEEE TNN*, 12(4), 875–889. https://doi.org/10.1109/72.935087
58. Zhang, Z., Zohren, S., & Roberts, S. J. (2020). *Deep Learning for Portfolio Optimization*. https://arxiv.org/abs/2005.13665
59. Khubiev, K., et al. (2025). *Finance-Grounded Optimization For Algorithmic Trading*. https://arxiv.org/abs/2509.04541
60. Poh, D., Lim, B., Zohren, S., & Roberts, S. (2021). *Building Cross-Sectional Systematic Strategies By Learning to Rank*. https://arxiv.org/abs/2012.07149
61. Song, Q., Liu, A., & Yang, S. Y. (2017). *Stock portfolio selection using learning-to-rank*. *Neurocomputing*, 264, 20–28. https://doi.org/10.1016/j.neucom.2017.02.097
62. Kendall, A., Gal, Y., & Cipolla, R. (2018). *Multi-Task Learning Using Uncertainty to Weigh Losses*. *CVPR 2018*. https://arxiv.org/abs/1705.07115
63. Ma, J., et al. (2018). *MMoE: Multi-gate Mixture-of-Experts*. *ACM SIGKDD 2018*. https://doi.org/10.1145/3219819.3220007
64. Yang, L., et al. (2022). *NumHTML: Numeric-Oriented Hierarchical Transformer Model for Multi-task Financial Forecasting*. *AAAI 2022*. https://arxiv.org/abs/2201.01770

### 4. SOTA Small-Tabular ML (2024–2026), OOD Generalization, Feature Stability & Conformal Selective Prediction
65. Hollmann, N., et al. (2025). *TabPFN v2: Accurate predictions on small data with a tabular foundation model*. *Nature*, 637, 319–326. https://doi.org/10.1038/s41586-024-08328-6
66. Helli, K., et al. (2024). *Drift-Resilient TabPFN*. https://arxiv.org/abs/2411.10634
67. Hoo, S. B., et al. (2025). *TabPFN-TS: From Tables to Time*. https://arxiv.org/abs/2501.02945
68. Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). *TabICL*. *ICML 2025*. https://arxiv.org/abs/2502.05564 · GitHub: https://github.com/soda-inria/tabicl.git
69. Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026). *TabICLv2*. *ICML 2026*. https://arxiv.org/abs/2602.11139
70. Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. *ICLR 2025*. https://arxiv.org/abs/2410.24210
71. Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). *RealMLP & PyTabKit: Better by Default*. *NeurIPS 2024*. https://arxiv.org/abs/2407.04491
72. Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). *PLR Numerical Embeddings*. *NeurIPS 2022*. https://arxiv.org/abs/2203.05556
73. Rubachev, I., et al. (2025). *TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks*. *ICLR 2025 Spotlight*. https://arxiv.org/abs/2406.19380
74. Erickson, N., et al. (2025). *TabArena: A Living Benchmark for Machine Learning on Tabular Data*. *NeurIPS 2025*. https://arxiv.org/abs/2506.16791 · https://tabarena.ai
75. Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). *GroupDRO*. *ICLR 2020*. https://arxiv.org/abs/1911.08731
76. Krueger, D., et al. (2021). *V-REx: Out-of-Distribution Generalization via Risk Extrapolation*. *ICML 2021*. https://arxiv.org/abs/2003.00688
77. Arjovsky, M., et al. (2019). *Invariant Risk Minimization (IRM)*. https://arxiv.org/abs/1907.02893
78. Thudi, A., & Maddison, C. J. (2025). *MixMax: Distributional Robustness in Function Space*. *ICLR 2025*. https://arxiv.org/abs/2406.01477
79. Wang, T., et al. (2025). *DRO: A Python Library for Distributionally Robust Optimization*. https://arxiv.org/abs/2505.23565
80. Meinshausen, N., & Bühlmann, P. (2010). *Stability Selection*. *JRSS-B*. https://arxiv.org/abs/0809.2932
81. Kursa, M. B., & Rudnicki, W. R. (2010). *Boruta Feature Selection*. *JStatSoft*, 36(11). https://www.jstatsoft.org/article/view/v036i11
82. Vovk, V., & Petej, I. (2014). *Venn–Abers Predictors*. *UAI 2014*. https://arxiv.org/abs/1211.0025
83. Angelopoulos, A. N., et al. (2024). *Conformal Risk Control*. *ICLR 2024*. https://arxiv.org/abs/2208.02814
84. Jin, Y., & Candès, E. J. (2023). *Selection by Prediction with Conformal p-values*. *JMLR*. https://arxiv.org/abs/2210.01408
85. Xu, Y., et al. (2025). *Selective Conformal Risk Control*. https://arxiv.org/abs/2512.12844
86. Geifman, Y., & El-Yaniv, R. (2017/2019). *Selective Classification* (https://arxiv.org/abs/1705.08500) & *SelectiveNet* (https://arxiv.org/abs/1901.09192).
87. Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). *Conformal prediction beyond exchangeability*. *Annals of Statistics*. https://arxiv.org/abs/2202.13415
88. Gibbs, I., & Candès, E. J. (2021). *Adaptive Conformal Inference Under Distribution Shift*. *NeurIPS 2021*. https://arxiv.org/abs/2106.00170
89. Cawley, G. C., & Talbot, N. L. C. (2010). *On Over-fitting in Model Selection*. *JMLR*, 11, 2079–2107. http://jmlr.csail.mit.edu/papers/v11/cawley10a.html
90. Akiba, T., et al. (2019). *Optuna*. *KDD 2019*. https://arxiv.org/abs/1907.10902

### 5. Execution, Stop-Loss Theory, Contextual Bandits/OPE, Orderflow Microstructure & Official NSE Endpoints
91. Kaminski, K. M., & Lo, A. W. (2014). *When Do Stop-Loss Rules Stop Losses?* *J. Financial Markets*, 18, 234–254. https://doi.org/10.1016/j.finmar.2013.07.001
92. Lo, A. W., & Remorov, A. (2017). *Stop-Loss Strategies with Serial Correlation, Regime Switching, and Transaction Costs*. *J. Financial Markets*, 34, 1–15. https://doi.org/10.1016/j.finmar.2017.02.003
93. Han, Y., Zhou, G., & Zhu, Y. (2016). *Taming Momentum Crashes: A Simple Stop-Loss Strategy*. https://ssrn.com/abstract=2407199
94. Fischbacher, U., Hoffmann, G., & Schudy, S. (2017). *Stop-Loss and Take-Gain Orders on the Disposition Effect*. *RFS*, 30(6), 2110–2129. https://doi.org/10.1093/rfs/hhx016
95. Dudík, M., Langford, J., & Li, L. (2011). *Doubly Robust Policy Evaluation and Learning*. *ICML 2011*. https://arxiv.org/abs/1103.4601
96. Swaminathan, A., & Joachims, T. (2015). *Counterfactual Risk Minimization (POEM / SNIPS)*. https://arxiv.org/abs/1502.02362
97. Thomas, P. S., & Brunskill, E. (2016). *Data-Efficient Off-Policy Policy Evaluation for RL (WDR/MAGIC)*. *ICML 2016*. https://arxiv.org/abs/1604.00923
98. Wang, Y.-X., Agarwal, A., & Dudík, M. (2017). *Optimal and Adaptive Off-Policy Evaluation (SWITCH)*. *ICML 2017*. https://arxiv.org/abs/1612.01205
99. Kumar, A., et al. (2020). *Conservative Q-Learning (CQL)*. *NeurIPS 2020*. https://arxiv.org/abs/2006.04779
100. Kostrikov, I., Nair, A., & Levine, S. (2022). *Implicit Q-Learning (IQL)*. *ICLR 2022*. https://arxiv.org/abs/2110.06169
101. Zhang, C., et al. (2023). *Towards Generalizable Reinforcement Learning for Trade Execution (ORDC)*. *IJCAI 2023*. https://arxiv.org/abs/2307.11685
102. Cont, R., Kukanov, A., & Stoikov, S. (2014). *The Price Impact of Order Book Events*. *J. Financial Econometrics*. https://arxiv.org/abs/1011.6402
103. Xu, K., Gould, M. D., & Howison, S. D. (2019). *Multi-Level Order-Flow Imbalance*. https://arxiv.org/abs/1907.06230
104. Kolm, P. N., Turiel, J., & Westray, N. (2023). *Deep Order Flow Imbalance*. *Mathematical Finance*, 33(4), 1044–1081. https://doi.org/10.1111/mafi.12413
105. Easley, D., López de Prado, M. M., & O'Hara, M. (2012). *Flow Toxicity and Liquidity in a High-Frequency World (VPIN)*. *RFS*. https://doi.org/10.1093/rfs/hhs053
106. Llorente, G., Michaely, R., Saar, G., & Wang, J. (2002). *Dynamic Volume-Return Relation of Individual Stocks*. *RFS*, 15(4), 1005–1047. https://doi.org/10.1093/rfs/15.4.1005
107. Bernard, V. L., & Thomas, J. K. (1989). *Post-Earnings-Announcement Drift*. *JAR*, 27, 1–36. https://doi.org/10.2307/2491062
108. Harshita, Singh, S., & Yadav, S. S. (2018). *Post-Earnings-Announcement Drift Anomaly in India (NSE)*. *TEL*, 8(14), 3178–3195. https://doi.org/10.4236/tel.2018.814197
109. Moskowitz, T. J., & Grinblatt, M. (1999). *Do Industries Explain Momentum?* *The Journal of Finance*, 54(4), 1249–1290. https://doi.org/10.1111/0022-1082.00146
110. Ali, U., & Hirshleifer, D. (2020). *Shared Analyst Coverage: Unifying Momentum Spillover Effects*. *JFE*, 136(3), 649–675. https://doi.org/10.1016/j.jfineco.2019.10.007
111. **Official NSE Data & Filing Endpoints:**
    - Full Bhavcopy + Delivery (2020+): https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_02012024.csv
    - UDiFF Common Bhavcopy (mid-2024+): https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20240912_F_0000.csv.zip
    - Legacy Delivery `MTO` (2015–2019): https://nsearchives.nseindia.com/archives/equities/mto/MTO_02012015.DAT
    - NIFTY-100 Constituents & Sector CSV: https://archives.nseindia.com/content/indices/ind_nifty100list.csv
    - Board Meetings (SEBI Reg 29): https://www.nseindia.com/companies-listing/corporate-filings-board-meetings
    - Corporate Announcements & Official RSS Feeds: https://www.nseindia.com/companies-listing/corporate-filings-announcements · https://www.nseindia.com/market-data/rss-feeds
    - Event Calendar & Quarterly Results APIs: https://www.nseindia.com/api/event-calendar · https://www.nseindia.com/api/corporates-financial-results?index=equities&period=Quarterly
    - Python Tooling: `jugaad-data` (https://pypi.org/project/jugaad-data/ · https://github.com/jugaad-py/jugaad-data), `nsepython` (https://pypi.org/project/nsepython/ · https://github.com/aeron7/nsepython)
