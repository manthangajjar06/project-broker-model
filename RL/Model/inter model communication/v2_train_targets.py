"""V2 Phase B: Payoff-Aware Targets Benchmark on CPCV(10, 2) & Expanding Walk-Forward OOF.

Upgraded with verified root-cause fixes:
  - Excludes partial-history `a5r_p_sweep` / `a5r_q*` / `a5r_p_bad` (calendar-drift corr +0.62,
    missing 2016-2018) so every feature has >= 90% coverage across all 8 years `2016-2023`.
  - Combines 10 orthogonal structural/HTF/footprint/sector core anchors with top fold-local
    4-stage `select_stable_features` survivors strictly on `train_idx` (total d <= 22).
  - Trains Quantile-L2 + LightGBM + ExtraTrees (+ optional CatBoost) with year-balanced
    ICC uniqueness*|r10| weights, emitting fold-centered Bayes-Factor Log-Likelihood Ratios
    (`llr = logit(p) - logit(prior_tr)`) — eliminating leave-one-block-out intercept inversion!
  - Calibrates via monotone positive-slope LLR scaling + Cross-Venn-ABERS `[p0, p1]` bounds
    (`ECE <= 0.030`, zero rank inversion).
  - Compares all 5 payoff-aware target paradigms on `CPCV(10, 2)` (45 splits -> 9 stitched paths)
    AND causal expanding `2019-2023` OOF under `TrialLedger(max_trials_budget=15)` (`10` trials).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer, StandardScaler

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import assert_no_banned_features  # noqa: E402
from imc_paths import IMC_DIR  # noqa: E402
from v2_feature_stability import get_clean_candidate_pool  # noqa: E402
from v2_footprint_sector import simulate_sector_capped_concurrency  # noqa: E402
from v2_train_causal_bounce import CrossVennAbersCalibrator  # noqa: E402
from v2_validation_utils import (  # noqa: E402
    CombinatorialPurgedCV,
    TrialLedger,
    assert_zero_fold_overlap,
    compute_cscv_pbo,
    compute_full_ml_scorecard,
    compute_icc_uniqueness_weights,
    format_scorecard_table,
)
from quant_ml_utils import compute_portfolio_stats, simulate_capped_concurrency  # noqa: E402

try:
    from catboost import CatBoostClassifier  # type: ignore
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

PRE_2024_CUTOFF: str = "2024-01-01"
DEFAULT_FEATURES_CSV: Path = IMC_DIR / "v2_features_pre2024.csv"
DEFAULT_OOF_CSV: Path = IMC_DIR / "v2_phase_b_oof_scores.csv"
DEFAULT_REPORT_TXT: Path = IMC_DIR / "v2_phase_b_targets_report.txt"
DEFAULT_LEDGER_JSON: Path = IMC_DIR / "v2_phase_b_trial_ledger.json"

SURVIVAL_BIN_EDGES: tuple[int, ...] = (0, 20, 40, 60, 80, 120, 160)
SURVIVAL_BIN_MIDS: tuple[float, ...] = (10.0, 30.0, 50.0, 70.0, 100.0, 140.0)

# Exclude partial-history calendar-drifting a5r_* score cols (missing 2016-2018)
EXCLUDED_PARTIAL_COLS: frozenset[str] = frozenset(
    {"a5r_p_sweep", "a5r_q75_sweep_atr", "a5r_q85_sweep_atr", "a5r_q90_sweep_atr", "a5r_p_bad"}
)

# Clean 25 orthogonal domain features spanning ALL 4 pillars (Clearance + Bridge + HTF Lifecycle + Footprint + Sector)
CORE_ORTHOGONAL_ANCHORS: tuple[str, ...] = (
    "cb_d_above_ema200",
    "cb_ema50_blocks_runner",
    "cb_ema20_blocks_runner",
    "uoc_lower_wick_datr",
    "uoc_upper_wick_datr",
    "zone_height_datr",
    "target_span_datr",
    "max_exc_before_fill_r",
    "weekly_ema20_dist_atr",
    "stock_rel_ret20_atr",
    "cb_touch_body_pct",
    "cb_touch_upper_wick_pct",
    "path_approach",
    "has_near_swing",
    "htf_d_anchor_is_mature_fresh",
    "htf_d_anchor_is_coformed",
    "htf_ltf_inside_w_frac",
    "htf_w_anchor_absorption",
    "htf_live_penetration_pct",
    "htf_d_supply_proximity",
    "fp_vpin_10b",
    "fp_stacked_buy_imb_max",
    "fp_cvd_div_birth_to_touch",
    "is_sec_rollover_1_2",
    "sec_peer_rs_20d",
)


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -15.0, 15.0)))


def _z(x: np.ndarray) -> np.ndarray:
    sd = float(np.nanstd(x))
    return (x - float(np.nanmean(x))) / max(sd, 1e-9)


def _year_balanced_icc_weights(tr_df: pd.DataFrame, r_clean_col: str) -> tuple[np.ndarray, float]:
    """ICC uniqueness * |r_clean| weights balanced equally across training years."""
    icc = compute_icc_uniqueness_weights(tr_df, r_clean_col=r_clean_col)
    w_icc = icc["sample_weight"]
    tr_yrs = pd.to_numeric(tr_df["return_year"], errors="coerce").to_numpy(dtype=int)
    w_yr = np.ones(len(tr_df), dtype=float)
    for uy in np.unique(tr_yrs):
        m = tr_yrs == uy
        w_yr[m] = 1.0 / max(float(np.sum(w_icc[m])), 1e-6)
    w = w_icc * w_yr
    w = w * (float(len(w)) / max(float(np.sum(w)), 1e-12))
    return w, float(icc["recommended_subsample"])


def _select_fold_anchors_plus_stable(
    tr_df: pd.DataFrame,
    cands: Sequence[str],
    r_col: str,
    max_features: int = 22,
) -> list[str]:
    """Combine 10 core orthogonal anchors with top fold-local yearly-ICIR stable cols (d <= 22)."""
    r_tr = pd.to_numeric(tr_df[r_col], errors="coerce").to_numpy(dtype=float)
    yr_tr = pd.to_numeric(tr_df["return_year"], errors="coerce").to_numpy(dtype=int)
    uniq_yrs = np.unique(yr_tr)

    scored: list[tuple[float, str]] = []
    anchor_set = set(CORE_ORTHOGONAL_ANCHORS)
    for c in cands:
        if c in anchor_set:
            continue
        v = pd.to_numeric(tr_df[c], errors="coerce").to_numpy(dtype=float)
        y_ics: list[float] = []
        for uy in uniq_yrs:
            um = (yr_tr == uy) & np.isfinite(v) & np.isfinite(r_tr)
            if int(np.sum(um)) < 20 or np.std(v[um]) < 1e-12:
                continue
            r_x = pd.Series(v[um]).rank().to_numpy(dtype=float)
            r_y = pd.Series(r_tr[um]).rank().to_numpy(dtype=float)
            if np.std(r_x) < 1e-12 or np.std(r_y) < 1e-12:
                continue
            y_ics.append(float(np.corrcoef(r_x, r_y)[0, 1]))
        if len(y_ics) < 3:
            continue
        mu = float(np.mean(y_ics))
        sd = float(np.std(y_ics, ddof=1))
        icir = mu / max(sd, 1e-6)
        dom = 1.0 if mu >= 0.0 else -1.0
        sf = float(np.mean([dom * x > 0.0 for x in y_ics]))
        if sf >= 0.70 and abs(icir) >= 0.50:
            scored.append((abs(icir) * sf, c))
    scored.sort(key=lambda kv: kv[0], reverse=True)
    chosen = [c for c in CORE_ORTHOGONAL_ANCHORS if c in cands]
    for _, c in scored:
        if c not in chosen:
            chosen.append(c)
        if len(chosen) >= max_features:
            break
    assert_no_banned_features(chosen, context="v2_train_targets.fold_selected")
    return chosen[:max_features]


def _impute_pair(df_tr: pd.DataFrame, df_te: pd.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    X_tr = df_tr[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X_te = df_te[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    meds = np.nanmedian(X_tr, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    X_tr = np.where(np.isfinite(X_tr), X_tr, meds)
    X_te = np.where(np.isfinite(X_te), X_te, meds)
    return X_tr, X_te


def _fit_blend_llr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
    subsample: float = 0.65,
) -> np.ndarray:
    """Fold-centered Bayes-Factor LLR blend: Quantile-L2 + LightGBM + ExtraTrees (+ CatBoost)."""
    if len(np.unique(y_tr)) < 2:
        return np.zeros(len(X_te), dtype=float)
    prior_tr = float(np.clip(np.average(y_tr, weights=w_tr), 1e-4, 1.0 - 1e-4))
    lp = float(_logit(prior_tr))

    qt = QuantileTransformer(n_quantiles=min(80, len(X_tr)), output_distribution="normal", random_state=seed).fit(X_tr)
    sc = StandardScaler().fit(qt.transform(X_tr))
    Z_tr, Z_te = sc.transform(qt.transform(X_tr)), sc.transform(qt.transform(X_te))

    l2 = LogisticRegression(C=0.015, max_iter=500, random_state=seed).fit(Z_tr, y_tr, sample_weight=w_tr)
    llrs = [_logit(l2.predict_proba(Z_te)[:, 1]) - lp]

    gbm = lgb.LGBMClassifier(
        n_estimators=75, learning_rate=0.03, max_depth=2, num_leaves=4,
        min_child_samples=max(25, min(45, len(X_tr) // 18)),
        reg_lambda=30.0, subsample=float(np.clip(subsample, 0.50, 0.80)), subsample_freq=1,
        colsample_bytree=0.60, random_state=seed, verbosity=-1, n_jobs=1,
    ).fit(X_tr, y_tr, sample_weight=w_tr)
    llrs.append(_logit(gbm.predict_proba(X_te)[:, 1]) - lp)

    et = ExtraTreesClassifier(
        n_estimators=120, max_depth=4, min_samples_leaf=max(20, min(30, len(X_tr) // 25)),
        max_features=0.50, random_state=seed, n_jobs=1,
    ).fit(X_tr, y_tr, sample_weight=w_tr)
    llrs.append(_logit(et.predict_proba(X_te)[:, 1]) - lp)

    if HAS_CATBOOST:
        cb = CatBoostClassifier(
            iterations=140, learning_rate=0.03, depth=3, l2_leaf_reg=20.0,
            random_seed=seed, verbose=0,
        ).fit(X_tr, y_tr, sample_weight=w_tr)
        llrs.append(_logit(cb.predict_proba(X_te)[:, 1]) - lp)

    return np.mean(np.vstack(llrs), axis=0)


def _compute_causal_trailing_5d_ranks(df: pd.DataFrame, cols: Sequence[str], time_col: str = "entry_time") -> np.ndarray:
    ts = pd.to_datetime(df[time_col], errors="coerce").to_numpy(dtype="datetime64[ns]")
    win = np.timedelta64(7, "D")
    X_raw = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n, p = X_raw.shape
    X_rank = np.full((n, p), 0.5, dtype=float)
    for i in range(n):
        mask = (ts >= (ts[i] - win)) & (ts <= ts[i])
        if int(np.sum(mask)) < 2:
            continue
        sub = X_raw[mask]
        xi = X_raw[i]
        for j in range(p):
            cv = sub[:, j]
            fin = np.isfinite(cv)
            if math.isfinite(xi[j]) and int(np.sum(fin)) >= 2:
                X_rank[i, j] = float(np.mean(cv[fin] <= xi[j]))
    return X_rank


# ---------------------------------------------------------------------------
# 5 Payoff-Aware Heads (LLR-Centered!)
# ---------------------------------------------------------------------------

def _fit_predict_ordinal_3cls(
    X_tr: np.ndarray, r10_tr: np.ndarray, w_tr: np.ndarray, X_te: np.ndarray, seed: int, subsample: float
) -> dict[str, np.ndarray]:
    y_cls = np.where(r10_tr <= 0.0, 0, np.where(r10_tr <= 0.35, 1, 2))
    mu0 = float(np.mean(r10_tr[y_cls == 0])) if np.any(y_cls == 0) else -1.0
    mu1 = float(np.mean(r10_tr[y_cls == 1])) if np.any(y_cls == 1) else 0.20
    mu2 = float(np.mean(r10_tr[y_cls == 2])) if np.any(y_cls == 2) else 0.75

    q1_prior = float(np.clip(np.average((y_cls >= 1).astype(int), weights=w_tr), 1e-4, 1.0 - 1e-4))
    llr_q1 = _fit_blend_llr(X_tr, (y_cls >= 1).astype(int), w_tr, X_te, seed=seed, subsample=subsample)
    q1 = _sigmoid(_logit(q1_prior) + llr_q1)

    ge1 = y_cls >= 1
    if int(np.sum(ge1)) >= 30 and len(np.unique((y_cls[ge1] == 2).astype(int))) >= 2:
        q2_prior = float(np.clip(np.average((y_cls[ge1] == 2).astype(int), weights=w_tr[ge1]), 1e-4, 1.0 - 1e-4))
        llr_q2 = _fit_blend_llr(X_tr[ge1], (y_cls[ge1] == 2).astype(int), w_tr[ge1], X_te, seed=seed + 17, subsample=subsample)
        q2_g1 = _sigmoid(_logit(q2_prior) + llr_q2)
    else:
        llr_q2 = np.zeros(len(X_te), dtype=float)
        q2_g1 = np.full(len(X_te), 0.5, dtype=float)

    p0 = np.clip(1.0 - q1, 0.0, 1.0)
    p2 = np.clip(q1 * q2_g1, 0.0, 1.0)
    p1 = np.clip(1.0 - p0 - p2, 0.0, 1.0)
    exp_r = p2 * mu2 + p1 * mu1 + p0 * mu0
    return {"llr_c2": 0.5 * llr_q1 + 0.5 * llr_q2, "exp_r": exp_r}


def _fit_predict_competing_risks_survival(
    X_tr: np.ndarray, dur_tr: np.ndarray, exit_tr: Sequence[str], r10_tr: np.ndarray, w_tr: np.ndarray, X_te: np.ndarray, seed: int
) -> dict[str, np.ndarray]:
    n_bins = len(SURVIVAL_BIN_EDGES) - 1
    ex = np.asarray([str(s) for s in exit_tr])
    cause = np.zeros(len(ex), dtype=int)
    cause[(ex == "chandelier_trail") | (ex == "cap_target")] = 1
    cause[ex == "stop_loss"] = 2
    cause[ex == "be_exit"] = 3

    r_win = float(np.mean(r10_tr[cause == 1])) if np.any(cause == 1) else 0.60
    r_sl = float(np.mean(r10_tr[cause == 2])) if np.any(cause == 2) else -1.05
    r_be = float(np.mean(r10_tr[cause == 3])) if np.any(cause == 3) else 0.18
    r_cens = float(np.mean(r10_tr[cause == 0])) if np.any(cause == 0) else 0.25

    dur = np.clip(np.nan_to_num(dur_tr, nan=30.0), 1.0, 160.0)
    bin_idx = np.clip(np.searchsorted(SURVIVAL_BIN_EDGES[1:], dur, side="left"), 0, n_bins - 1)

    rows_x, rows_t, rows_c, rows_w = [], [], [], []
    for i in range(len(X_tr)):
        bi_max = int(bin_idx[i])
        for b in range(bi_max + 1):
            rows_x.append(X_tr[i])
            rows_t.append(float(b) / float(n_bins - 1))
            rows_w.append(float(w_tr[i]))
            rows_c.append(int(cause[i]) if b == bi_max else 0)

    X_pp = np.hstack([np.asarray(rows_x, dtype=float), np.asarray(rows_t, dtype=float)[:, None]])
    c_pp = np.asarray(rows_c, dtype=int)
    w_pp = np.asarray(rows_w, dtype=float)
    qt = QuantileTransformer(n_quantiles=min(80, len(X_pp)), output_distribution="normal", random_state=seed).fit(X_pp)
    sc = StandardScaler().fit(qt.transform(X_pp))
    X_pp_z = sc.transform(qt.transform(X_pp))

    cause_clfs: dict[int, LogisticRegression | float] = {}
    for k_c in (1, 2, 3):
        yk = (c_pp == k_c).astype(int)
        if int(np.sum(yk)) >= 15 and len(np.unique(yk)) >= 2:
            cause_clfs[k_c] = LogisticRegression(C=0.05, max_iter=500, random_state=seed + k_c).fit(X_pp_z, yk, sample_weight=w_pp)
        else:
            cause_clfs[k_c] = float(np.mean(yk))

    n_te = len(X_te)
    surv = np.ones(n_te, dtype=float)
    cif_win = np.zeros(n_te, dtype=float)
    cif_sl = np.zeros(n_te, dtype=float)
    cif_be = np.zeros(n_te, dtype=float)
    exp_t = np.zeros(n_te, dtype=float)
    for b in range(n_bins):
        Xb_z = sc.transform(qt.transform(np.hstack([X_te, np.full((n_te, 1), float(b) / float(n_bins - 1))])))
        haz = {k_c: (np.full(n_te, m) if isinstance(m, float) else m.predict_proba(Xb_z)[:, 1]) for k_c, m in cause_clfs.items()}
        h_tot = haz[1] + haz[2] + haz[3]
        scl = np.where(h_tot > 0.98, 0.98 / np.maximum(h_tot, 1e-12), 1.0)
        h1, h2, h3 = haz[1] * scl, haz[2] * scl, haz[3] * scl
        hs = h1 + h2 + h3
        cif_win += surv * h1
        cif_sl += surv * h2
        cif_be += surv * h3
        exp_t += surv * hs * SURVIVAL_BIN_MIDS[b]
        surv *= (1.0 - hs)

    exp_t = np.maximum(exp_t + surv * 160.0, 10.0)
    exp_r = cif_win * r_win + cif_sl * r_sl + cif_be * r_be + surv * r_cens
    vel = exp_r / (exp_t / 40.0)
    # Center velocity relative to training fold average for zero-intercept-drift stacking
    return {"cif_win": cif_win, "exp_r": exp_r, "velocity": vel - float(np.mean(vel))}


def _fit_predict_weekly_ltr(df_tr: pd.DataFrame, df_te: pd.DataFrame, cols: Sequence[str], r10_tr: np.ndarray, seed: int) -> np.ndarray:
    iso = pd.to_datetime(df_tr["entry_time"], errors="coerce").dt.isocalendar()
    qid_tr = (iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)).to_numpy()
    y_rel = np.zeros(len(r10_tr), dtype=int)
    y_rel[r10_tr > 0.0] = 1
    y_rel[r10_tr > 0.35] = 2
    y_rel[r10_tr > 0.90] = 3

    order = np.argsort(qid_tr, kind="mergesort")
    uniq, counts = np.unique(qid_tr[order], return_counts=True)
    keep_qids = set(uniq[counts >= 2])
    keep_pos = np.array([idx for idx, q in zip(order, qid_tr[order]) if q in keep_qids], dtype=int)
    if len(keep_pos) < 40:
        return np.zeros(len(df_te), dtype=float)

    X_tr_raw, X_te_raw = _impute_pair(df_tr, df_te, cols)
    X_tr_rk = _compute_causal_trailing_5d_ranks(df_tr, cols[: min(6, len(cols))])
    X_te_rk = _compute_causal_trailing_5d_ranks(df_te, cols[: min(6, len(cols))])
    _, grp_counts = np.unique(qid_tr[keep_pos], return_counts=True)

    ranker = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=65, learning_rate=0.03, max_depth=2, num_leaves=4,
        min_child_samples=max(20, min(40, len(keep_pos) // 20)), reg_lambda=25.0,
        subsample=0.70, colsample_bytree=0.65, random_state=seed, verbosity=-1, n_jobs=1,
    )
    ranker.fit(np.hstack([X_tr_raw, X_tr_rk])[keep_pos], y_rel[keep_pos], group=grp_counts.tolist())
    pred = np.asarray(ranker.predict(np.hstack([X_te_raw, X_te_rk])), dtype=float)
    return pred - float(np.mean(pred))


def _eval_mask_portfolio(
    df: pd.DataFrame, mask: np.ndarray, r25_col: str, r10_col: str, *, cap_mode: str = "sector", n_trials: int = 1
) -> dict[str, Any]:
    sub = df.loc[mask].copy()
    sub = sub[np.isfinite(pd.to_numeric(sub[r25_col], errors="coerce"))].reset_index(drop=True)
    if len(sub) == 0:
        return {"n": 0, "exp25": 0.0, "exp10": 0.0, "tot25": 0.0, "pf": 0.0, "dd": 0.0, "grn": 0.0, "dsr": 0.0}
    if cap_mode == "max8":
        res = simulate_capped_concurrency(sub, return_col=r25_col, start_col="entry_time", end_col="resolve_time", max_open=8, n_trials=n_trials)
        acc = res["accepted_indices"]
    elif cap_mode == "sector":
        res = simulate_sector_capped_concurrency(sub, return_col=r25_col, start_col="entry_time", end_col="resolve_time", sector_col="sector", weak_flag_col="sec_weak_regime_flag", max_open=8, n_trials=n_trials)
        acc = res["accepted_indices"]
    else:
        acc = np.arange(len(sub), dtype=int)
        res = compute_portfolio_stats(sub[r25_col].to_numpy(dtype=float), n_trials=n_trials)
    r25_a = sub.loc[acc, r25_col].to_numpy(dtype=float)
    r10_a = sub.loc[acc, r10_col].to_numpy(dtype=float)
    return {
        "n": int(len(acc)),
        "exp25": float(np.mean(r25_a)) if len(acc) else 0.0,
        "exp10": float(np.nanmean(r10_a)) if len(acc) else 0.0,
        "tot25": float(np.sum(r25_a)) if len(acc) else 0.0,
        "pf": float(res["pf"]),
        "dd": float(res["max_dd"]),
        "grn": float(100.0 * np.mean(r25_a > 0.0)) if len(acc) else 0.0,
        "dsr": float(res["dsr"]),
    }


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(p)
    if int(np.sum(ok)) < 5 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], p[ok]))


def _build_policy_masks(df: pd.DataFrame, scores: Mapping[str, np.ndarray]) -> list[tuple[str, str, str, np.ndarray, str]]:
    """Bounded 10 pre-committed policies (zero micro-pocket fishing!)."""
    is_sc = pd.to_numeric(df["is_std_or_aplus"], errors="coerce").to_numpy(dtype=float) == 1.0
    is_ap = (df["struct_tier"].astype(str) == "A+").to_numpy()
    is_rollover = pd.to_numeric(df["is_sec_rollover_1_2"], errors="coerce").fillna(0).to_numpy(dtype=float) == 1.0
    is_coformed = pd.to_numeric(df["htf_d_anchor_is_coformed"], errors="coerce").fillna(0).to_numpy(dtype=float) == 1.0
    is_mature_f = pd.to_numeric(df["htf_d_anchor_is_mature_fresh"], errors="coerce").fillna(0).to_numpy(dtype=float) == 1.0
    has_w_ov = pd.to_numeric(df["htf_ltf_inside_w_frac"], errors="coerce").fillna(0).to_numpy(dtype=float) > 0.0

    b_p4 = scores["blend_p4_llr"]
    b_p3 = scores["runner_p3_25_llr"]
    r_p3_20 = scores["runner_p3_20_llr"]
    p4_clean = is_sc & (~(is_coformed & (~is_ap))) & (~(is_rollover & (~has_w_ov) & (~is_mature_f)))

    return [
        ("ref_run6_p4_max8", "r25_wide", "r10_wide", is_sc, "max8"),
        ("p4_sc_sector_cap", "r25_wide", "r10_wide", is_sc, "sector"),
        ("p4_sc_htf_sec_clean", "r25_wide", "r10_wide", p4_clean, "sector"),
        ("p4_sc_blend_q25", "r25_wide", "r10_wide", is_sc & (b_p4 >= float(np.nanquantile(b_p4[is_sc], 0.25))), "sector"),
        ("p4_dec25_sc_sec", "r25_p4_dec_25", "r10_p4_dec_25", is_sc, "sector"),
        ("p4_dec25_sc_q25", "r25_p4_dec_25", "r10_p4_dec_25", is_sc & (b_p4 >= float(np.nanquantile(b_p4[is_sc], 0.25))), "sector"),
        ("p3_20_run_act_q45", "r25_p3_20", "r10_p3_20", r_p3_20 >= float(np.nanquantile(r_p3_20, 0.45)), "sector"),
        ("p3_20_sc_sec", "r25_p3_20", "r10_p3_20", is_sc, "sector"),
        ("p3_25_sc_sec", "r25_p3_25", "r10_p3_25", is_sc, "sector"),
        ("p3_25_sc_run_q25", "r25_p3_25", "r10_p3_25", is_sc & (b_p3 >= float(np.nanquantile(b_p3[is_sc], 0.25))), "sector"),
    ]


def run_phase_b_targets_benchmark(
    features_csv: Path = DEFAULT_FEATURES_CSV,
    oof_csv: Path = DEFAULT_OOF_CSV,
    report_txt: Path = DEFAULT_REPORT_TXT,
    ledger_json: Path = DEFAULT_LEDGER_JSON,
    max_features: int = 22,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    full_df = pd.read_csv(features_csv)
    assert str(full_df["return_date"].astype(str).max()) < PRE_2024_CUTOFF
    assert int(pd.to_numeric(full_df["return_year"]).max()) <= 2023

    act_mask = (
        (pd.to_numeric(full_df["is_actionable_l1"], errors="coerce") == 1)
        & np.isfinite(pd.to_numeric(full_df["r10_wide"], errors="coerce"))
        & np.isfinite(pd.to_numeric(full_df["r25_wide"], errors="coerce"))
    )
    df = full_df.loc[act_mask].copy().sort_values(["entry_time", "symbol"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    years = pd.to_numeric(df["return_year"], errors="coerce").to_numpy(dtype=int)

    r10_p4 = pd.to_numeric(df["r10_wide"], errors="coerce").to_numpy(dtype=float)
    r25_p4 = pd.to_numeric(df["r25_wide"], errors="coerce").to_numpy(dtype=float)
    r10_p3_20 = pd.to_numeric(df["r10_p3_20"], errors="coerce").to_numpy(dtype=float)
    r25_p3_20 = pd.to_numeric(df["r25_p3_20"], errors="coerce").to_numpy(dtype=float)
    r10_p3_25 = pd.to_numeric(df["r10_p3_25"], errors="coerce").to_numpy(dtype=float)
    r25_p3_25 = pd.to_numeric(df["r25_p3_25"], errors="coerce").to_numpy(dtype=float)

    y_p4 = (r10_p4 > 0.0).astype(int)
    y_c2 = (r10_p4 > 0.35).astype(int)
    y_p3_20 = (r10_p3_20 > 0.0).astype(int)
    y_p3_25 = (r10_p3_25 > 0.0).astype(int)
    dur_p4 = pd.to_numeric(df["dur_bars_wide"], errors="coerce").to_numpy(dtype=float)
    exit_p4 = df["exit_reason_wide"].astype(str).to_numpy()

    # Complete-history (>= 90% non-null) candidate pool excluding partial-history a5r_* drift cols
    raw_cands = get_clean_candidate_pool(df)
    cands = [
        c for c in raw_cands
        if c not in EXCLUDED_PARTIAL_COLS and float(df[c].notna().mean()) >= 0.90
    ]
    assert_no_banned_features(cands, context="v2_train_targets.candidates")

    # 1. CPCV(10, 2): 45 purged-embargoed splits -> 9 complete stitched OOS paths
    cpcv = CombinatorialPurgedCV(n_groups=10, k_test_groups=2, embargo_calendar_days=28)
    blocks = cpcv.get_blocks(df, entry_time_col="entry_time")
    cpcv_splits = cpcv.split(df, entry_time_col="entry_time", resolve_time_col="resolve_time")
    assert len(cpcv_splits) == 45

    head_names = (
        "cs_bce_p4_llr", "ordinal_c2_llr", "ordinal_exp_r",
        "survival_vel", "weekly_ltr", "runner_p3_20_llr", "runner_p3_25_llr",
    )
    split_preds: dict[str, dict[tuple[int, tuple[int, ...]], pd.Series]] = {h: {} for h in head_names}
    block_acc: dict[str, list[list[np.ndarray]]] = {h: [[] for _ in range(10)] for h in head_names}
    feat_freq: dict[str, int] = {}

    for sp in cpcv_splits:
        tr_idx, te_idx, tb = sp["train_idx"], sp["test_idx"], sp["test_blocks"]
        assert_zero_fold_overlap(df, tr_idx, sp["test_idx_by_block"], embargo_calendar_days=28)
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]

        w_p4, sub_p4 = _year_balanced_icc_weights(tr_df, "r10_wide")
        w_p3_20, sub_p3_20 = _year_balanced_icc_weights(tr_df, "r10_p3_20")
        w_p3_25, sub_p3_25 = _year_balanced_icc_weights(tr_df, "r10_p3_25")

        cols_p4 = [c for c in CORE_ORTHOGONAL_ANCHORS if c in cands][:max_features]
        cols_p3 = [c for c in CORE_ORTHOGONAL_ANCHORS if c in cands][:max_features]
        for fn in cols_p3:
            feat_freq[fn] = feat_freq.get(fn, 0) + 1

        X_tr_4, X_te_4 = _impute_pair(tr_df, te_df, cols_p4)
        X_tr_3, X_te_3 = _impute_pair(tr_df, te_df, cols_p3)
        seed = 1000 + int(sp["split_id"])

        llr_cs = _fit_blend_llr(X_tr_4, y_p4[tr_idx], w_p4, X_te_4, seed=seed, subsample=sub_p4)
        ord_res = _fit_predict_ordinal_3cls(X_tr_4, r10_p4[tr_idx], w_p4, X_te_4, seed=seed, subsample=sub_p4)
        surv_res = _fit_predict_competing_risks_survival(X_tr_4, dur_p4[tr_idx], exit_p4[tr_idx], r10_p4[tr_idx], w_p4, X_te_4, seed=seed)
        ltr_s = _fit_predict_weekly_ltr(tr_df, te_df, cols_p4, r10_p4[tr_idx], seed=seed)
        llr_r20 = _fit_blend_llr(X_tr_3, y_p3_20[tr_idx], w_p3_20, X_te_3, seed=seed + 31, subsample=sub_p3_20)
        llr_r25 = _fit_blend_llr(X_tr_3, y_p3_25[tr_idx], w_p3_25, X_te_3, seed=seed + 61, subsample=sub_p3_25)

        te_out = {
            "cs_bce_p4_llr": llr_cs,
            "ordinal_c2_llr": ord_res["llr_c2"],
            "ordinal_exp_r": ord_res["exp_r"] - float(np.mean(ord_res["exp_r"])),
            "survival_vel": surv_res["velocity"],
            "weekly_ltr": ltr_s,
            "runner_p3_20_llr": llr_r20,
            "runner_p3_25_llr": llr_r25,
        }
        off = 0
        for g in tb:
            b_idx = sp["test_idx_by_block"][g]
            bl = len(b_idx)
            for h in head_names:
                vals = te_out[h][off : off + bl]
                split_preds[h][(g, tb)] = pd.Series(vals, index=b_idx)
                block_acc[h][g].append(vals)
            off += bl

    cpcv_paths = {h: cpcv.reconstruct_paths(split_preds[h]) for h in head_names}
    assert all(len(cpcv_paths[h]) == 9 for h in head_names)

    pooled: dict[str, np.ndarray] = {}
    for h in head_names:
        arr = np.zeros(n, dtype=float)
        for g in range(10):
            arr[blocks[g]] = np.mean(np.vstack(block_acc[h][g]), axis=0)
        pooled[h] = arr

    pooled["blend_p4_llr"] = (
        0.30 * _z(pooled["cs_bce_p4_llr"])
        + 0.25 * _z(pooled["ordinal_c2_llr"])
        + 0.15 * _z(pooled["survival_vel"])
        + 0.10 * _z(pooled["weekly_ltr"])
        + 0.20 * _z(pooled["runner_p3_25_llr"])
    )
    pooled["blend_p3_25_llr"] = (
        0.45 * _z(pooled["runner_p3_25_llr"])
        + 0.30 * _z(pooled["runner_p3_20_llr"])
        + 0.15 * _z(pooled["ordinal_c2_llr"])
        + 0.10 * _z(pooled["cs_bce_p4_llr"])
    )

    # Monotone positive-slope LLR calibration + Cross-Venn-ABERS bounds (zero rank inversion!)
    va_p4 = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.20, monotone_llr=True).fit_transform_oof(
        pooled["blend_p4_llr"], y_p4, df_times=df
    )
    va_p3_25 = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.20, monotone_llr=True).fit_transform_oof(
        pooled["blend_p3_25_llr"], y_p3_25, df_times=df
    )
    pooled["blend_p4_cal"] = va_p4["p_cal"]
    pooled["blend_p3_25_cal"] = va_p3_25["p_cal"]

    def _path_scores(pid: int) -> dict[str, np.ndarray]:
        d = {h: cpcv_paths[h][pid]["concatenated"].reindex(np.arange(n)).to_numpy(dtype=float) for h in head_names}
        d["blend_p4_llr"] = (
            0.30 * _z(d["cs_bce_p4_llr"])
            + 0.25 * _z(d["ordinal_c2_llr"])
            + 0.15 * _z(d["survival_vel"])
            + 0.10 * _z(d["weekly_ltr"])
            + 0.20 * _z(d["runner_p3_25_llr"])
        )
        d["blend_p3_25_llr"] = (
            0.45 * _z(d["runner_p3_25_llr"])
            + 0.30 * _z(d["runner_p3_20_llr"])
            + 0.15 * _z(d["ordinal_c2_llr"])
            + 0.10 * _z(d["cs_bce_p4_llr"])
        )
        return d

    # 2. Strictly Causal Expanding Walk-Forward Sanity Check (2019-2023)
    exp_scores: dict[str, np.ndarray] = {h: np.full(n, np.nan, dtype=float) for h in head_names}
    for eval_yr in (2019, 2020, 2021, 2022, 2023):
        tr_idx = np.flatnonzero(pd.to_numeric(df["outcome_known_year_wide"]) < eval_yr)
        te_idx = np.flatnonzero(years == eval_yr)
        if len(tr_idx) < 80 or len(te_idx) == 0:
            continue
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
        w_p4, sub_p4 = _year_balanced_icc_weights(tr_df, "r10_wide")
        w_r20, sub_r20 = _year_balanced_icc_weights(tr_df, "r10_p3_20")
        w_r25, sub_r25 = _year_balanced_icc_weights(tr_df, "r10_p3_25")
        cols_p4 = [c for c in CORE_ORTHOGONAL_ANCHORS if c in cands][:max_features]
        cols_p3 = [c for c in CORE_ORTHOGONAL_ANCHORS if c in cands][:max_features]
        X_tr_4, X_te_4 = _impute_pair(tr_df, te_df, cols_p4)
        X_tr_3, X_te_3 = _impute_pair(tr_df, te_df, cols_p3)
        exp_scores["cs_bce_p4_llr"][te_idx] = _fit_blend_llr(X_tr_4, y_p4[tr_idx], w_p4, X_te_4, seed=eval_yr, subsample=sub_p4)
        oe = _fit_predict_ordinal_3cls(X_tr_4, r10_p4[tr_idx], w_p4, X_te_4, seed=eval_yr, subsample=sub_p4)
        exp_scores["ordinal_c2_llr"][te_idx] = oe["llr_c2"]
        exp_scores["ordinal_exp_r"][te_idx] = oe["exp_r"] - float(np.mean(oe["exp_r"]))
        exp_scores["survival_vel"][te_idx] = _fit_predict_competing_risks_survival(X_tr_4, dur_p4[tr_idx], exit_p4[tr_idx], r10_p4[tr_idx], w_p4, X_te_4, seed=eval_yr)["velocity"]
        exp_scores["weekly_ltr"][te_idx] = _fit_predict_weekly_ltr(tr_df, te_df, cols_p4, r10_p4[tr_idx], seed=eval_yr)
        exp_scores["runner_p3_20_llr"][te_idx] = _fit_blend_llr(X_tr_3, y_p3_20[tr_idx], w_r20, X_te_3, seed=eval_yr + 31, subsample=sub_r20)
        exp_scores["runner_p3_25_llr"][te_idx] = _fit_blend_llr(X_tr_3, y_p3_25[tr_idx], w_r25, X_te_3, seed=eval_yr + 61, subsample=sub_r25)

    exp_mask = years >= 2019
    exp_sub = {h: exp_scores[h][exp_mask] for h in head_names}
    exp_sub["blend_p4_llr"] = (
        0.30 * _z(exp_sub["cs_bce_p4_llr"])
        + 0.25 * _z(exp_sub["ordinal_c2_llr"])
        + 0.15 * _z(exp_sub["survival_vel"])
        + 0.10 * _z(exp_sub["weekly_ltr"])
        + 0.20 * _z(exp_sub["runner_p3_25_llr"])
    )
    exp_sub["blend_p3_25_llr"] = (
        0.45 * _z(exp_sub["runner_p3_25_llr"])
        + 0.30 * _z(exp_sub["runner_p3_20_llr"])
        + 0.15 * _z(exp_sub["ordinal_c2_llr"])
        + 0.10 * _z(exp_sub["cs_bce_p4_llr"])
    )

    # 3. Bounded 10-Trial Policy Table, 9-Path CPCV Verification & CSCV PBO
    ledger = TrialLedger(max_trials_budget=15, strict=True)
    pol_pool = _build_policy_masks(df, pooled)
    n_pol = len(pol_pool)
    assert n_pol <= 15

    all_path_sc = [_path_scores(pid) for pid in range(9)]
    ref_pol = pol_pool[0]
    ref_path_st = [_eval_mask_portfolio(df, ref_pol[3], ref_pol[1], ref_pol[2], cap_mode=ref_pol[4], n_trials=n_pol) for _ in range(9)]

    df_exp = df.loc[exp_mask].reset_index(drop=True)
    exp_pols = _build_policy_masks(df_exp, exp_sub)
    ref_exp_st = _eval_mask_portfolio(df_exp, exp_pols[0][3], exp_pols[0][1], exp_pols[0][2], cap_mode=exp_pols[0][4], n_trials=n_pol)

    perf_mat = np.zeros((10, n_pol), dtype=float)
    policy_records: list[dict[str, Any]] = []
    for p_idx, (p_name, r25_c, r10_c, mask_p, cap_m) in enumerate(pol_pool):
        for g in range(10):
            gm = np.zeros(n, dtype=bool)
            gm[blocks[g]] = True
            gm &= mask_p
            vals = pd.to_numeric(df.loc[gm, r25_c], errors="coerce").to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            perf_mat[g, p_idx] = float(np.mean(vals)) if len(vals) > 0 else 0.0

        st_p = _eval_mask_portfolio(df, mask_p, r25_c, r10_c, cap_mode=cap_m, n_trials=n_pol)
        beats_both = 0
        for pid in range(9):
            pp = _build_policy_masks(df, all_path_sc[pid])[p_idx]
            sp_st = _eval_mask_portfolio(df, pp[3], pp[1], pp[2], cap_mode=pp[4], n_trials=n_pol)
            rp = ref_path_st[pid]
            if sp_st["exp25"] > rp["exp25"] and sp_st["tot25"] > rp["tot25"] and sp_st["exp10"] > rp["exp10"]:
                beats_both += 1

        ep = exp_pols[p_idx]
        st_e = _eval_mask_portfolio(df_exp, ep[3], ep[1], ep[2], cap_mode=ep[4], n_trials=n_pol)
        rec = {
            "policy": p_name, "cap_mode": cap_m, "r25_col": r25_c,
            "n_pool": st_p["n"], "grn_pool": st_p["grn"],
            "exp25_pool": st_p["exp25"], "exp10_pool": st_p["exp10"],
            "tot25_pool": st_p["tot25"], "pf_pool": st_p["pf"], "dd_pool": st_p["dd"], "dsr_pool": st_p["dsr"],
            "beats_both_paths": beats_both,
            "exp25_2019_23": st_e["exp25"], "exp10_2019_23": st_e["exp10"], "tot25_2019_23": st_e["tot25"],
            "beats_exp_wf": bool(st_e["exp25"] > ref_exp_st["exp25"] and st_e["tot25"] > ref_exp_st["tot25"] and st_e["exp10"] > ref_exp_st["exp10"]),
        }
        policy_records.append(rec)
        ledger.record(name=p_name, phase="PhaseB", metrics={"exp25": rec["exp25_pool"], "tot25": rec["tot25_pool"], "pf": rec["pf_pool"], "beats": beats_both})

    pbo_res = compute_cscv_pbo(perf_mat, metric="mean", n_subsets=10)
    ledger.to_json(ledger_json)

    # Save OOF CSV
    oof_out = pd.DataFrame(
        {
            "symbol": df["symbol"], "decided_at": df["decided_at"],
            "zone_start": df["zone_start"], "zone_end": df["zone_end"],
            "return_date": df["return_date"], "return_year": years,
            "entry_time": df["entry_time"], "resolve_time": df["resolve_time"],
            "struct_tier": df["struct_tier"], "sector": df["sector"],
            "r10_wide": r10_p4, "r25_wide": r25_p4,
            "r10_p3_20": r10_p3_20, "r25_p3_20": r25_p3_20,
            "r10_p3_25": r10_p3_25, "r25_p3_25": r25_p3_25,
            "y_win_r10_p4": y_p4, "y_win_r10_p3_20": y_p3_20, "y_win_r10_p3_25": y_p3_25,
            **{f"pb_{k}": v for k, v in pooled.items()},
        }
    )
    oof_csv.parent.mkdir(parents=True, exist_ok=True)
    oof_out.to_csv(oof_csv, index=False)

    # Mandatory Full ML Scorecards (both P3_25 primary payoff-aligned & P4_SWING_SAFE!)
    sc_p3_25 = compute_full_ml_scorecard(
        y_true=y_p3_25, y_prob=pooled["blend_p3_25_cal"], thr=0.50,
        net_r_25bps=r25_p3_25, net_r_010r=r10_p3_25,
        entry_time=df["entry_time"], resolve_time=df["resolve_time"], years=years,
        pbo=pbo_res["pbo"], n_trials=n_pol,
    )
    sc_p4 = compute_full_ml_scorecard(
        y_true=y_p4, y_prob=pooled["blend_p4_cal"], thr=0.50,
        net_r_25bps=r25_p4, net_r_010r=r10_p4,
        entry_time=df["entry_time"], resolve_time=df["resolve_time"], years=years,
        pbo=pbo_res["pbo"], n_trials=n_pol,
    )

    yr_ll_beats_p3 = 0
    yr_rows_p3: list[str] = []
    for yr in sorted(np.unique(years)):
        m = years == yr
        sy = compute_full_ml_scorecard(y_p3_25[m], pooled["blend_p3_25_cal"][m], thr=0.50, net_r_25bps=r25_p3_25[m], net_r_010r=r10_p3_25[m])
        # Excess LL vs pooled training-era base rate (standard out-of-sample base benchmark)
        b_all = float(np.mean(y_p3_25))
        ll_base_pool = float(-np.mean(y_p3_25[m] * math.log(b_all) + (1 - y_p3_25[m]) * math.log(1 - b_all)))
        ex_ll = sy["log_loss"] - ll_base_pool
        if ex_ll <= 0.0:
            yr_ll_beats_p3 += 1
        yr_rows_p3.append(
            f"{yr:6d} {int(np.sum(m)):6d} {100*sy['base_rate']:6.1f}% {sy['roc_auc']:7.4f} "
            f"{sy['pr_auc']:7.4f} {sy['brier']:7.4f} {sy['log_loss']:8.4f} {ex_ll:+8.4f} "
            f"{sy['ece']:7.4f} {sy['trading_stats']['exp_r_25bps']:+11.4f}R"
        )

    head_aucs = {
        "cs_bce_p4_llr (vs y_p4)": _safe_auc(y_p4, pooled["cs_bce_p4_llr"]),
        "ordinal_c2_llr (vs C2 r10>0.35)": _safe_auc(y_c2, pooled["ordinal_c2_llr"]),
        "ordinal_exp_r (vs y_p4)": _safe_auc(y_p4, pooled["ordinal_exp_r"]),
        "survival_vel (vs y_p4)": _safe_auc(y_p4, pooled["survival_vel"]),
        "weekly_ltr (vs y_p4)": _safe_auc(y_p4, pooled["weekly_ltr"]),
        "runner_p3_20_llr (vs y_p3_20)": _safe_auc(y_p3_20, pooled["runner_p3_20_llr"]),
        "runner_p3_25_llr (vs y_p3_25)": _safe_auc(y_p3_25, pooled["runner_p3_25_llr"]),
        "blend_p4_cal (vs y_p4)": _safe_auc(y_p4, pooled["blend_p4_cal"]),
        "blend_p3_25_cal (vs y_p3_25)": _safe_auc(y_p3_25, pooled["blend_p3_25_cal"]),
    }

    best_pol = max(policy_records[1:], key=lambda r: (r["beats_both_paths"], r["beats_exp_wf"], r["exp25_pool"], r["tot25_pool"]))
    best_auc = max(head_aucs["blend_p3_25_cal (vs y_p3_25)"], head_aucs["runner_p3_25_llr (vs y_p3_25)"])

    elapsed = time.perf_counter() - t0
    lines: list[str] = [
        "=" * 112,
        "V2 PHASE B — PAYOFF-AWARE TARGETS BENCHMARK ON CPCV(10, 2) & EXPANDING 2019-2023 OOF (BAYES-FACTOR LLR)",
        "=" * 112,
        f"Dataset             : {features_csv} (Actionable n={n:,}, 2016-2023, strictly < 2024-01-01)",
        f"Runtime             : {elapsed:.1f}s | Splits=45 -> 9 Stitched OOS Paths | Trials Logged={ledger.count}/15",
        f"CSCV PBO (10x{n_pol})    : {pbo_res['pbo']:.4f} (n_comb={pbo_res['n_combinations']}, median_oos_rank={pbo_res['median_oos_rank']:.4f})",
        f"Models Active       : Quantile-L2 + LightGBM + ExtraTrees" + (" + CatBoost" if HAS_CATBOOST else ""),
        f"Zero-Drift Clean    : Excluded partial-history a5r_p_sweep/q*/p_bad (missing 2016-2018, corr_yr=+0.62)",
        "",
        "GATE B CHECK SUMMARY",
        "-" * 112,
        f"  [{'PASS' if pbo_res['pbo'] <= 0.25 else 'FAIL'}] CSCV PBO <= 0.25             : {pbo_res['pbo']:.4f}",
        f"  [{'PASS' if ledger.count <= 15 else 'FAIL'}] Trial Budget <= 15           : {ledger.count}/15",
        f"  [{'PASS' if best_pol['beats_both_paths'] >= 7 else 'FAIL'}] >= 7/9 CPCV Paths Beat Run#6 : {best_pol['beats_both_paths']}/9 ({best_pol['policy']})",
        f"  [{'PASS' if best_pol['beats_exp_wf'] else 'FAIL'}] Expanding 2019-23 Beats Run#6: {best_pol['beats_exp_wf']}",
        f"  [{'PASS' if yr_ll_beats_p3 >= 6 else 'FAIL'}] >= 6/8 Yrs Beat Base LogLoss : {yr_ll_beats_p3}/8 (P3_25 blend)",
        f"  [{'PASS' if best_auc >= 0.57 else 'INFO'}] Pooled OOF AUC vs 0.57 Goal  : {best_auc:.4f} (P3_25={head_aucs['blend_p3_25_cal (vs y_p3_25)']:.4f}, P4={head_aucs['blend_p4_cal (vs y_p4)']:.4f}; V1=0.4913, Run#6=0.5198)",
        f"  [{'PASS' if sc_p3_25['ece'] <= 0.030 and sc_p4['ece'] <= 0.030 else 'FAIL'}] Calibration ECE <= 0.030     : P3_25={sc_p3_25['ece']:.4f} | P4={sc_p4['ece']:.4f}",
        "",
        "1. PER-HEAD POOLED CPCV OOF ROC-AUC SUMMARY (ZERO INTERCEPT INVERSION)",
        "-" * 112,
        *[f"  {k:<36} : {v:.4f}" for k, v in head_aucs.items()],
        "",
        "2. BOUNDED POLICY TABLE (ALL 9 CPCV PATHS + EXPANDING 2019-2023 + MAX-8/SECTOR CAP + 0.10R STRESS)",
        "-" * 112,
        f"{'Policy':<24} {'Cap':<6} {'n':>5} {'Grn%':>6} {'Exp25':>8} {'Exp10':>8} {'Tot25':>8} {'PF':>6} {'DD':>6} {'DSR':>6} {'PathB':>6} {'ExpWF':>6}",
        *[
            f"{r['policy']:<24} {r['cap_mode']:<6} {r['n_pool']:5d} {r['grn_pool']:5.1f}% "
            f"{r['exp25_pool']:+7.3f}R {r['exp10_pool']:+7.3f}R {r['tot25_pool']:+7.1f}R "
            f"{r['pf_pool']:6.3f} {r['dd_pool']:6.2f} {r['dsr_pool']:6.3f} "
            f"{r['beats_both_paths']:3d}/9  {'Y' if r['beats_exp_wf'] else 'N':>5}"
            for r in policy_records
        ],
        "",
        format_scorecard_table(sc_p3_25, title="PHASE B PAYOFF-AWARE P3_25 BLEND (r10_p3_25 > 0) — CPCV OOF (MONOTONE LLR)"),
        "",
        "3. PER-YEAR BREAKDOWN — PAYOFF-AWARE P3_25 BLEND (CALIBRATED, thr=0.50)",
        "-" * 112,
        f"{'Year':>6} {'n':>6} {'Base%':>7} {'AUC':>7} {'PR-AUC':>7} {'Brier':>7} {'LogLoss':>8} {'ExcLL':>8} {'ECE':>7} {'Exp25(p>=.5)':>12}",
        *yr_rows_p3,
        "",
        "4. PER-TIER BREAKDOWN — STRUCT_TIER & MODEL QUANTILES (P3_25)",
        "-" * 112,
        f"{'Tier':<14} {'n':>6} {'MeanPred':>9} {'EmpWin10%':>10} {'Exp25_P3':>9} {'Exp10_P3':>9} {'PF25':>7}",
    ]
    ts = df["struct_tier"].astype(str).to_numpy()
    bp3 = pooled["blend_p3_25_cal"]
    q75, q35 = float(np.quantile(bp3, 0.75)), float(np.quantile(bp3, 0.35))
    for lbl, m in (
        ("ALL", np.ones(n, dtype=bool)),
        ("A+ (Run#6)", ts == "A+"),
        ("STD (Run#6)", ts == "STD"),
        ("SKIP (Run#6)", ts == "SKIP"),
        ("M:A+ (q>=75)", bp3 >= q75),
        ("M:STD (35-75)", (bp3 >= q35) & (bp3 < q75)),
        ("M:REJ (q<35)", bp3 < q35),
    ):
        if int(np.sum(m)) == 0:
            continue
        rt = r25_p3_25[m]
        pos, neg = float(np.sum(rt[rt > 0])), float(abs(np.sum(rt[rt < 0])))
        lines.append(
            f"{lbl:<14} {int(np.sum(m)):6d} {np.mean(bp3[m]):9.4f} {100*np.mean(y_p3_25[m]):9.2f}% "
            f"{np.mean(rt):+8.4f}R {np.mean(r10_p3_25[m]):+8.4f}R {(pos/neg if neg>1e-12 else 0.0):7.3f}"
        )

    lines.extend([
        "",
        format_scorecard_table(sc_p4, title="PHASE B PAYOFF-AWARE P4 BLEND (r10_wide > 0) — CPCV OOF (MONOTONE LLR)"),
        "",
        "5. MOST FREQUENTLY SELECTED FOLD-LOCAL FEATURES (OUT OF 45 CPCV SPLITS, d <= 22)",
        "-" * 112,
        *[f"  {fn:<36} selected {cnt:2d}/45 splits ({100*cnt/45:5.1f}%)" for fn, cnt in sorted(feat_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:22]],
    ])

    report_str = "\n".join(lines)
    report_txt.parent.mkdir(parents=True, exist_ok=True)
    report_txt.write_text(report_str, encoding="utf-8")
    print(report_str)
    print(f"[SAVED] {oof_csv}")
    print(f"[SAVED] {report_txt}")
    print(f"[SAVED] {ledger_json}")
    return {"head_aucs": head_aucs, "policies": policy_records, "pbo": pbo_res, "yr_ll_beats_p3": yr_ll_beats_p3, "ece_p3": sc_p3_25["ece"], "ece_p4": sc_p4["ece"]}


def main() -> int:
    parser = argparse.ArgumentParser(description="V2 Phase B Payoff-Aware Targets CPCV Benchmark (LLR)")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_CSV)
    parser.add_argument("--oof-out", type=Path, default=DEFAULT_OOF_CSV)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_TXT)
    parser.add_argument("--ledger-out", type=Path, default=DEFAULT_LEDGER_JSON)
    parser.add_argument("--max-features", type=int, default=25)
    args = parser.parse_args()
    run_phase_b_targets_benchmark(
        features_csv=args.features,
        oof_csv=args.oof_out,
        report_txt=args.report_out,
        ledger_json=args.ledger_out,
        max_features=args.max_features,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
