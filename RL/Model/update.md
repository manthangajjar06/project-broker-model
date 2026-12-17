# update.md: Plan to improve the bounce model (accuracy, precision, performance)

Based on `dataset.csv` (4,203 rows, 462 cols), `train_bounce.ipynb`, `bounce_model.txt`, `label_worker.py`, and your `ctx_*` column description.

**Golden rule:** `entry`, `stop`, `target` and your manual labels never change. Only feature columns and row filtering change.

---

## 1. What the data says (verified)

| Finding | Detail |
|---|---|
| Imbalance | ~22% bounces. Always predicting "no" gives ~78% accuracy, so accuracy is meaningless. |
| Dead columns | 15 `ctx` columns are constant: `ctx_45-53`, `ctx_64-68`, `ctx_81`. |
| Duplicate | `ctx_31` is identical to `p_accept`. |
| `mem_*` broken | All 8 columns are 0 in every row. |
| HTF block too wide | 352 per-bar columns (daily 20, weekly 12, monthly 12, x 8 features) for ~1,800 train rows. **Index 0 is the OLDEST bar. Latest is daily 19, weekly 11, monthly 11, and that latest bar is partial (in progress) at decision time.** |
| Direction | All zones (DBR and RBR) are long: entry > stop and target > entry on every row. |
| Existing model | Validation AUC is already ~0.61, so realistic gains are into the mid-0.60s, not a jump. |
| Label noise | 755 `premature_entry` rows labelled 0 though the target was hit later. 365 `no_fill` rows never became trades. |
| Weak baseline | `p_accept` alone: AUC ~0.54. |
| Payoff | Median reward:risk ~3.6R, so breakeven win rate is ~22%. Goal: find a subset winning 35%+. |
| Already good | `ctx_*` is solid engineered zone data (shape, wicks, ATR ratios, hour/weekday, footprint on every row, entry/stop/target in ATR). Keep it. |

---

## 2. Step 1: Decide the question the model answers (not a free accuracy gain)

`bad_entry` is already dropped by your training notebook. `no_fill` and `premature_entry` are a **definition choice**, not a cleanup:

- `premature_entry`: the target WAS hit, only before the allowed window (day 6 per your rules).
- `no_fill`: the trade never happened.

| Choice | Model answers |
|---|---|
| Keep both (as labelled) | "Will this plan fill in time and then hit target before stop?" |
| Drop both | "Among plans that waited and filled, did target come before stop?" (cleaner, but test it only on that population) |

Decide this first and keep train, val and test on the same rule. Check `manual_label.py` for the exact rule. Always compare metrics only within the same label definition.

```python
DROP = ["bad_entry", "unresolved", "nothing"]      # safe drops
df = raw[~raw["outcome_label"].isin(DROP)].copy()
# then, only if you choose the "filled plans" question:
# df = df[~df["outcome_label"].isin(["no_fill", "premature_entry"])]
```

---

## 3. Step 2: Remove junk columns, compress HTF

```python
DEAD = [f"ctx_{i}" for i in list(range(45, 54)) + list(range(64, 69)) + [81]]
DUP  = ["ctx_31"] + [f"ctx_{i}" for i in range(69, 81)]   # ctx_31 = p_accept; ctx_69-80 = latest daily/weekly/monthly bar already in htf_*
HTF  = [c for c in df.columns if c.startswith("htf_")]
MEM  = [c for c in df.columns if c.startswith("mem_")]   # re-add after rebuild
```

Replace the 352 raw HTF columns with ~36 summaries. **Index 0 is the oldest bar; latest is n-1.** The latest bar is partial, so also use recent *completed* bars (n-2, n-3):

```python
def htf_summary(df):
    out = {}
    for tf, n in [("daily", 20), ("weekly", 12), ("monthly", 12)]:
        for feat in ["close_ema20_over_atr", "ema_gap_over_atr",
                     "true_range_over_atr", "volume_over_average"]:
            cols = [f"htf_{tf}_{i}_{feat}" for i in range(n)]   # cols[-1] = latest (partial)
            out[f"{tf}_{feat}_last"]  = df[cols[-1]]             # in-progress bar
            out[f"{tf}_{feat}_prev"]  = df[cols[-2]]             # last completed bar
            out[f"{tf}_{feat}_mean5"] = df[cols[-6:-1]].mean(axis=1)   # 5 completed bars
            out[f"{tf}_{feat}_slope"] = df[cols[-2]] - df[cols[-6]]
    return pd.DataFrame(out, index=df.index)
```

---

## 4. Step 3: Derived features from existing columns (no new data)

```python
D = pd.DataFrame(index=df.index)
D["risk_atr"]   = df["ctx_83"]
D["rr"]         = (df["ctx_84"] / df["ctx_83"]).clip(upper=20)
D["entry_gap"]  = df["ctx_82"]
# HTF trend: all zones are LONG (DBR and RBR), so no direction flip.
# Use the last COMPLETED bar (index n-2); n-1 is the partial in-progress bar.
LAST_DONE = {"daily": 18, "weekly": 10, "monthly": 10}
for tf, i in LAST_DONE.items():
    D[f"{tf}_trend"] = df[f"htf_{tf}_{i}_ema_gap_over_atr"]
D["htf_agree"]  = np.sign(D[["daily_trend", "weekly_trend", "monthly_trend"]]).sum(axis=1)
```

**Leak-safe symbol history win rate** (only trades already resolved before this decision):

```python
df["decided_at"]  = pd.to_datetime(df["decided_at"])
df["resolved_at"] = pd.to_datetime(df["resolved_at"])
res = df.sort_values("resolved_at")[["symbol","resolved_at","y_bounce"]].copy()
res["cum_wins"] = res.groupby("symbol")["y_bounce"].cumsum()
res["cum_n"]    = res.groupby("symbol").cumcount() + 1
h = pd.merge_asof(df.sort_values("decided_at"), res,
                  left_on="decided_at", right_on="resolved_at", by="symbol",
                  allow_exact_matches=False, suffixes=("", "_h"))
K, PRIOR = 10, 0.22
h["sym_winrate"] = (h["cum_wins"].fillna(0) + PRIOR*K) / (h["cum_n"].fillna(0) + K)
h["sym_n"] = h["cum_n"].fillna(0)
```

---

## 5. Step 4: New features from OHLCV (the real upside)

Use ratios only (ATR %, ATR-unit distances), never raw rupee prices or raw ATR, so ~94 symbols can't be memorized by price level.

Build `dataset_v2.csv`: join OHLCV on `symbol` + zone bar index. **Compute everything from bars before `decided_at` only.** Confirm `zone_start/zone_end` match the OHLCV bar indices first.

| Feature | Why it helps |
|---|---|
| Prior touches of the zone, zone age (bars) | Fresh zones bounce more than tested ones |
| Distance to nearest daily, weekly and monthly swing high and low (in ATR) | Shows if target is blocked or stop is exposed |
| ATR as % of price on daily, weekly, monthly | Volatility level per timeframe, comparable across stocks (no raw rupee values) |
| Distance from entry to EMA 20 and EMA 50 on daily, weekly, monthly (in ATR) | Where the zone sits versus the bigger trend |
| EMA 20 above/below EMA 50 flag per timeframe | Simple trend direction per timeframe |
| Nearby opposing HTF supply/demand zone | "Where is this zone in the bigger structure" |
| Nifty trend (close vs EMA20/50) and volatility on trade date | Market regime drives bounce odds |
| Sector index trend | Stock bounces follow sector |
| Rebuilt `mem_*` (past outcomes of same symbol/zone, resolved before `decided_at`) | Currently zero, meant to be a strong signal |
| Gap/volume regime (ATR percentile over last 100 bars) | Filters unusual volatility |

---

## 6. Step 5: Training setup

```python
PARAMS = {
    "objective": "binary", "metric": "auc",
    "learning_rate": 0.02, "num_leaves": 7,
    "min_child_samples": 80, "feature_fraction": 0.3,
    "bagging_fraction": 0.7, "bagging_freq": 1,
    "lambda_l2": 10.0, "verbosity": -1,
}
```

- **Walk-forward by year** (expanding window), not one val split. Val has 19.9% positives vs 22.7% train, so it's noisy.
- **Group by symbol** (94 symbols) so the same stock doesn't leak across folds.
- **Average 5 seeds** to stabilize predictions.
- **Keep stable features only:** drop features whose importance is near zero in most folds.
- **Baselines:** logistic regression (standardized, `C=0.1`) and `p_accept` alone. If LightGBM doesn't beat both, the signal is weak, not the model.
- **Logistic regression baseline code** (run on the same folds as LightGBM):

```python
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

lr = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(C=0.1, penalty="l2", class_weight=None, max_iter=2000),
)
lr.fit(X_tr, y_tr)
p_lr = lr.predict_proba(X_va)[:, 1]
print(report(y_va.values, p_lr, rr_va.values))   # same report() as Step 6
```

  Use ~20-40 features here (ctx shape/ATR ratios, rr, HTF aligned, symbol history), not all 400+. Compare `p_lr` vs LightGBM vs `p_accept` on AUC, PR-AUC and top-15% precision. Blending the two (average of `p_lr` and LightGBM) often beats either alone on small noisy data.
- Optional: try CatBoost (handles small noisy data well) and compare.

```python
years = sorted(df["decided_at"].dt.year.unique())
dev_years = [y for y in years if y < 2024]          # 2024+ stays untouched until the final run
for ty in dev_years[3:]:
    tr, va = df[df.year < ty], df[df.year == ty]
    # fit on tr, early stop on the last slice of tr, score va
```

---

## 7. Step 6: Evaluation (accuracy, precision, performance)

Accuracy alone is misleading. Report all of these per fold and overall:

```python
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, confusion_matrix)
def report(y, p, rr, thr=None, top=0.15):
    thr = thr if thr is not None else np.quantile(p, 1 - top)
    pred = p >= thr
    prec = precision_score(y, pred); rec = recall_score(y, pred)
    exp_r = prec * rr[pred].mean() - (1 - prec)
    return dict(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                base=y.mean(), precision=prec, recall=rec,
                trades=int(pred.sum()), exp_R=exp_r,
                cm=confusion_matrix(y, pred).tolist())
```

- **Calibrate** probabilities (isotonic or Platt) on validation.
- **Choose the threshold by expected R**, not 0.5.
- **Success =** precision clearly above 22% **and** positive expected R **in most years**, not one lucky fold.
- **Keep 2024, 2025, 2026 out of every experiment.** Only score them once, on the final frozen model.

---

## 8. Two-model design: pick the trade, then suggest the target

Your goal ("almost always right, and tell me how far it will bounce") is split into two models. A model that is right 98 out of 100 times on all zones is not realistic on a noisy market target (current AUC ~0.61). What is realistic is **high precision on a small, selective set of picks**.

### Model A: selective "bounce" filter (0/1 with abstain)

- Train the binary model as in Steps 5-6, then output 1 only when confidence is high, otherwise 0 (no trade).
- Pick the threshold on walk-forward out-of-fold predictions, never on test years:

```python
def pick_threshold(y, p, min_precision=0.40, min_trades=30):
    best = None
    for t in np.unique(np.quantile(p, np.linspace(0.70, 0.995, 60))):
        sel = p >= t
        if sel.sum() < min_trades: continue
        prec = y[sel].mean()
        if prec >= min_precision:
            best = t          # lowest threshold that still meets precision
            break
    return best               # None => cannot reach that precision, lower the bar
```

- Report: trades taken per 100 zones, precision, recall, expected R. Expect a few calls per 100 zones, not 100 perfect calls.

### Model B: how far will it bounce (suggests the target)

New label column from OHLCV, `mfe_r` (entry, stop and your target stay frozen):

```python
# For each filled trade, scan bars AFTER entry until stop is hit or the allowed window ends
# (use the exact fill / stop / window rules from manual_label.py).
risk = entry - stop
mfe_r = (max(high[entry_bar:exit_bar]) - entry) / risk     # best move before stop, in R
```

Train quantile regressors (LightGBM) on filled trades:

```python
import lightgbm as lgb
q = {}
for a in (0.25, 0.50):
    q[a] = lgb.LGBMRegressor(objective="quantile", alpha=a, learning_rate=0.02,
                             num_leaves=7, min_child_samples=80, n_estimators=400)
    q[a].fit(X_tr, mfe_tr)
suggested_target_r = q[0.25].predict(X_new)     # "75% of similar zones reach at least this"
target_price = entry + suggested_target_r * (entry - stop)
```

- **Check calibration:** the share of rows where actual `mfe_r >= prediction` should be close to 1 - alpha (about 75% for alpha 0.25) on out-of-fold data. If it is far off, the quantile model is unreliable.
- Evaluate the **whole pipeline**: apply Model A, use Model B's target, and measure win rate and expected R per trade versus your manual target.
- `mfe_r` uses future bars as a **label only**. Features still use only bars before `decided_at`.
- Stay conservative: use alpha 0.25 or 0.30 for the target so it is hit more often, and compare against the median (0.50) for upside.

## 9. Order of work

| # | Task | New data? |
|---|---|---|
| 1 | Drop bad rows, decide `premature_entry` | No |
| 2 | Drop 15 dead cols + `ctx_31`, compress HTF to summaries | No |
| 3 | Add derived features (rr, HTF alignment, symbol history) | No |
| 4 | Regularized params, walk-forward by year, group by symbol | No |
| 5 | New metrics, baselines, threshold by expected R | No |
| 6 | OHLCV features (touches, age, HTF swings, Nifty, sector) | Yes (have it) |
| 7 | Rebuild `mem_*` | Yes (have it) |
| 8 | Model A: high-precision threshold with abstain | No |
| 9 | Build `mfe_r` label from OHLCV (matching manual_label.py rules) | Yes (have it) |
| 10 | Model B: quantile regression for suggested target, check calibration | No |
| 11 | Calibration, multi-seed ensemble, final one-time test on 2024+ | No |

Do 1-5 first and record the metrics. Then add 6-7 and compare. That shows which change helped.

## 10. Still needed from you

1. `Model/manual_label.py` (rules for `premature_entry`, `no_fill`, `gap_fill_v2`, fill and window rules; needed to build `mfe_r` correctly)
2. OHLCV sample (1-2 symbols, head of each file) to confirm timeframe and bar index alignment
3. Decision: should `premature_entry` count as a bounce?
4. (Resolved) HTF index 0 = oldest bar, latest = n-1 and partial. Confirm the partial bar uses only data up to `decided_at`.

## 11. Realistic expectation

Your current validation AUC is already ~0.61. Cleaning, HTF compression and stricter settings should mostly reduce memorization of the training years, and a lift into the mid-0.60s is a fair hope. On the selective picks from Model A, precision of 35-50% is a fair target (versus the 22% base rate), with only a few calls per 100 zones. Model B turns the target into a data-driven output instead of a guess. The real goal is a 35%+ win rate on the picks you keep (profitable at ~3.5R), not a 80-90% accuracy number. If AUC stays near 0.6 after steps 1-5, the OHLCV features (steps 6-7) are the main remaining path.
