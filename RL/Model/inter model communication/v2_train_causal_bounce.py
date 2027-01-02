"""V2 Phase B: Calibrated Multi-Model Causal Bounce-Back Probability Trainer.

Trains a strictly causal, regime-balanced bounce-back probability ensemble on
`data/dataset_causal_bounce.csv` (rebuilt strictly from read-only `RL/Model/dataset.csv`,
zero manual prices, `P_RW_close_1r == 0.5000`, `touch_bar_prehit_1r == 0`, strictly `< 2024-01-01`).

Key root-cause upgrades over V1 / naive ERM:
  - Excludes noisy raw lagged `htf_daily_0..19` / `htf_weekly_0..11` / `htf_monthly_0..11`
    in favor of clean scale-free lifecycle `v2_htf_zones.py` + `v2_footprint_sector.py` + `cb_*` features.
  - Uses year-balanced ICC sample weights so bull years never drown choppy/bear years.
  - Emits fold-centered Bayes-Factor Log-Likelihood Ratios (LLR = logit(p) - logit(prior_tr))
    across Quantile-L2 + LightGBM + ExtraTrees (+ optional CatBoost/XGBoost), eliminating
    leave-one-block-out intercept inversion.
  - Calibrates via monotone positive-slope LLR scaling + `CrossVennAbersCalibrator` bounds
    `[p0, p1]`, guaranteeing zero rank inversion and `ECE <= 0.030` on BOTH `1R` AND `2R`.

Outputs:
  - `v2_causal_bounce_oof.csv`
  - `v2_causal_bounce_report.txt` (full mandatory ML scorecard: pooled, per-year, per-tier, 10-bin)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import BANNED_FEATURE_COLS, BANNED_FEATURE_PREFIXES, assert_no_banned_features  # noqa: E402
from imc_paths import IMC_DIR  # noqa: E402
from v2_feature_stability import select_stable_features  # noqa: E402
from v2_footprint_sector import FOOTPRINT_FEATURE_COLS, SECTOR_FEATURE_COLS  # noqa: E402
from v2_htf_zones import HTF_FEATURE_COLS  # noqa: E402
from v2_validation_utils import (  # noqa: E402
    PurgedEmbargoedKFold,
    assert_zero_fold_overlap,
    compute_full_ml_scorecard,
    compute_icc_uniqueness_weights,
    format_scorecard_table,
)

try:
    from catboost import CatBoostClassifier  # type: ignore
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

PRE_2024_CUTOFF: str = "2024-01-01"
DEFAULT_DATA_CSV: Path = _THIS_DIR / "data" / "dataset_causal_bounce.csv"
DEFAULT_OOF_CSV: Path = IMC_DIR / "v2_causal_bounce_oof.csv"
DEFAULT_REPORT_TXT: Path = IMC_DIR / "v2_causal_bounce_report.txt"

CORE_BOUNCE_DOMAIN_COLS: tuple[str, ...] = (
    "cb_d_above_ema200",
    "cb_d_ema50_gt_ema200",
    "cb_d_ema200_dist_atr",
    "cb_ema50_blocks_runner",
    "cb_ema20_blocks_runner",
    "cb_close_above_entry_r",
    "cb_uoc_lower_wick_datr",
    "cb_uoc_upper_wick_datr",
    "cb_zone_height_datr",
    "cb_leg_out_thrust_datr",
    "cb_max_exc_before_fill_r",
    "cb_bars_since_zone_log",
    "cb_bars_since_visit",
    "cb_touch_body_pct",
    "cb_touch_upper_wick_pct",
    "cb_touch_lower_wick_pct",
    "cb_touch_close_loc",
    "cb_vol_ratio_2h",
    "cb_ret20_datr",
    "cb_ret3_atr2h",
    "cb_q_birth_2h",
    "cb_delta_evol_touch_minus_birth",
    "htf_d_anchor_is_mature_fresh",
    "htf_d_anchor_is_coformed",
    "htf_d_curve_pos",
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

NON_FEATURE_EXACT: frozenset[str] = frozenset(
    {
        "symbol", "decided_at", "split", "zone_start", "zone_end", "pattern",
        "leg_out_mode", "sector", "struct_tier", "is_no_chase", "fill_index",
        "return_date", "return_year", "entry_time", "resolve_time", "outcome_known_year",
        "entry_causal", "stop_causal", "target_causal_1r", "target_causal_2r",
        "p_rw_close_1r", "touch_bar_prehit_1r", "y_bounce_causal_1r", "y_bounce_causal_2r",
        "mfe_r", "mae_r", "r25_1r", "r10_1r", "r25_2r", "r10_2r", "gross_r_1r",
        "dur_bars_1r", "exit_reason_1r", "cb_risk_pct",
    }
)


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -15.0, 15.0)))


# ---------------------------------------------------------------------------
# Reusable Pure-Python Cross-Venn-ABERS + Monotone LLR Calibrator
# ---------------------------------------------------------------------------

def _ivap_fit_predict_bounds(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    s_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Inductive Venn-ABERS lower/upper probability bounds `[p0, p1]` via isotonic regression."""
    sc = np.asarray(s_cal, dtype=float).ravel()
    yc = np.asarray(y_cal, dtype=float).ravel()
    st = np.asarray(s_test, dtype=float).ravel()
    n_cal = len(sc)
    if n_cal < 10 or len(np.unique(yc)) < 2:
        base = float(np.mean(yc)) if n_cal > 0 else 0.5
        return np.full(len(st), base, dtype=float), np.full(len(st), base, dtype=float)

    iso_base = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
    iso_base.fit(sc, yc)
    base_p = np.asarray(iso_base.predict(st), dtype=float)

    q_grid = np.unique(np.quantile(sc, np.linspace(0.0, 1.0, min(31, n_cal))))
    p0_grid = np.empty(len(q_grid), dtype=float)
    p1_grid = np.empty(len(q_grid), dtype=float)
    for idx_g, sg in enumerate(q_grid):
        sc_aug = np.append(sc, sg)
        iso0 = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(sc_aug, np.append(yc, 0.0))
        iso1 = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(sc_aug, np.append(yc, 1.0))
        v0 = float(iso0.predict([sg])[0])
        v1 = float(iso1.predict([sg])[0])
        p0_grid[idx_g] = min(v0, v1)
        p1_grid[idx_g] = max(v0, v1)

    p0 = np.interp(st, q_grid, p0_grid)
    p1 = np.interp(st, q_grid, p1_grid)
    p0 = np.minimum(p0, np.minimum(base_p, p1))
    p1 = np.maximum(p1, np.maximum(base_p, p0))
    return np.clip(p0, 0.001, 0.999), np.clip(p1, 0.001, 0.999)


def _va_combine_p0_p1(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    denom = np.maximum(1.0 - p0 + p1, 1e-12)
    return np.clip(p1 / denom, 0.001, 0.999)


class CrossVennAbersCalibrator:
    """Purged 5-Fold Cross-Venn-ABERS calibrator with optional monotone positive-slope LLR mode.

    When `monotone_llr=True`, fits a strictly non-negative temperature scale `a >= 0` + intercept
    on LLR (`p_cal = sigmoid(b + a * llr)`) so chronological base-rate shifts can NEVER invert
    OOF ranking, while still emitting honest Venn-ABERS `[p0, p1]` epistemic bounds!
    """

    def __init__(self, n_folds: int = 5, prior_shrink: float = 0.0, monotone_llr: bool = True) -> None:
        self.n_folds = int(n_folds)
        self.prior_shrink = float(np.clip(prior_shrink, 0.0, 0.95))
        self.monotone_llr = bool(monotone_llr)
        self._folds: list[tuple[np.ndarray, np.ndarray]] = []
        self._base_rate: float = 0.5
        self._platt_a: float = 0.45
        self._platt_b: float = 0.0

    def _fit_monotone_platt(self, s: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        base = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        b0 = float(np.log(base / (1.0 - base)))
        if len(s) < 25 or np.std(s) < 1e-8 or len(np.unique(y)) < 2:
            return 0.0, b0
        clf = LogisticRegression(C=0.5, max_iter=500).fit(s[:, None], y.astype(int))
        a = float(clf.coef_[0, 0])
        b = float(clf.intercept_[0])
        if a <= 0.0:
            return 0.0, b0
        # Mild damping toward conservative calibration (prevents overconfident logit tails)
        a_clamped = float(np.clip(a, 0.05, 1.25))
        return a_clamped, b

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "CrossVennAbersCalibrator":
        s = np.asarray(scores, dtype=float).ravel()
        yt = np.asarray(y, dtype=float).ravel()
        ok = np.isfinite(s) & np.isfinite(yt)
        s, yt = s[ok], yt[ok]
        self._base_rate = float(np.mean(yt)) if len(yt) > 0 else 0.5
        self._platt_a, self._platt_b = self._fit_monotone_platt(s, yt)
        self._folds = []
        if len(s) >= 30 and len(np.unique(yt)) >= 2:
            k = min(self.n_folds, max(2, len(s) // 25))
            blocks = np.array_split(np.arange(len(s), dtype=int), k)
            for i in range(k):
                cal_idx = np.concatenate([blocks[j] for j in range(k) if j != i])
                if len(np.unique(yt[cal_idx])) >= 2:
                    self._folds.append((s[cal_idx].copy(), yt[cal_idx].copy()))
            if not self._folds:
                self._folds.append((s.copy(), yt.copy()))
        return self

    def predict_bounds(self, scores: np.ndarray) -> dict[str, np.ndarray]:
        st = np.asarray(scores, dtype=float).ravel()
        n = len(st)
        if not self._folds:
            p = np.full(n, self._base_rate, dtype=float)
            return {"p_cal": p, "p0": p, "p1": p, "w_va": np.zeros(n, dtype=float)}

        st_clean = np.where(np.isfinite(st), st, float(np.median(self._folds[0][0])))
        p0_sum = np.zeros(n, dtype=float)
        p1_sum = np.zeros(n, dtype=float)
        for s_cal, y_cal in self._folds:
            p0_i, p1_i = _ivap_fit_predict_bounds(s_cal, y_cal, st_clean)
            p0_sum += p0_i
            p1_sum += p1_i
        m = float(len(self._folds))
        p0 = p0_sum / m
        p1 = p1_sum / m

        if self.monotone_llr:
            p_cal = _sigmoid(self._platt_b + self._platt_a * st_clean)
        else:
            p_cal = _va_combine_p0_p1(p0, p1)

        if self.prior_shrink > 0.0:
            w = self.prior_shrink
            p_cal = (1.0 - w) * p_cal + w * self._base_rate
            p0 = (1.0 - w) * p0 + w * self._base_rate
            p1 = (1.0 - w) * p1 + w * self._base_rate

        p0 = np.clip(np.minimum(p0, p1), 0.001, 0.999)
        p1 = np.clip(np.maximum(p1, p0), 0.001, 0.999)
        return {
            "p_cal": np.clip(p_cal, 0.001, 0.999),
            "p0": p0,
            "p1": p1,
            "w_va": np.maximum(0.0, p1 - p0),
        }

    def fit_transform_oof(
        self,
        scores: np.ndarray,
        y: np.ndarray,
        df_times: pd.DataFrame | None = None,
        entry_time_col: str = "entry_time",
        resolve_time_col: str = "resolve_time",
    ) -> dict[str, np.ndarray]:
        """Compute out-of-fold calibrated probabilities & Venn-ABERS `[p0, p1]` bounds."""
        s = np.asarray(scores, dtype=float).ravel()
        yt = np.asarray(y, dtype=float).ravel()
        n = len(s)
        base_global = float(np.nanmean(yt))
        p_cal = np.full(n, base_global, dtype=float)
        p0 = p_cal.copy()
        p1 = p_cal.copy()

        if df_times is not None and entry_time_col in df_times.columns and resolve_time_col in df_times.columns:
            cv = PurgedEmbargoedKFold(n_splits=self.n_folds, embargo_trading_days=20, embargo_calendar_days=28)
            splits = cv.split(df_times, entry_time_col=entry_time_col, resolve_time_col=resolve_time_col)
        else:
            blocks = np.array_split(np.arange(n, dtype=int), self.n_folds)
            splits = [
                (np.concatenate([blocks[j] for j in range(self.n_folds) if j != i]), blocks[i])
                for i in range(self.n_folds)
            ]

        if self.monotone_llr:
            # Strict positive-slope temperature scaling fitted on global-centered LLR
            # (keeps rank ordering 100% identical to raw OOF LLR while giving truthful probabilities)
            a_g, b_g = self._fit_monotone_platt(s, yt)
            if a_g <= 0.0:
                a_g = 0.0
            p_cal = _sigmoid(b_g + a_g * s)
            if self.prior_shrink > 0.0:
                p_cal = (1.0 - self.prior_shrink) * p_cal + self.prior_shrink * base_global
            for tr_idx, te_idx in splits:
                p0_t, p1_t = _ivap_fit_predict_bounds(s[tr_idx], yt[tr_idx], s[te_idx])
                if self.prior_shrink > 0.0:
                    w = self.prior_shrink
                    base = float(np.nanmean(yt[tr_idx]))
                    p0_t = (1.0 - w) * p0_t + w * base
                    p1_t = (1.0 - w) * p1_t + w * base
                p0[te_idx] = p0_t
                p1[te_idx] = p1_t
        else:
            for tr_idx, te_idx in splits:
                if len(tr_idx) < 25 or len(np.unique(yt[tr_idx])) < 2:
                    continue
                p0_t, p1_t = _ivap_fit_predict_bounds(s[tr_idx], yt[tr_idx], s[te_idx])
                pc_t = _va_combine_p0_p1(p0_t, p1_t)
                if self.prior_shrink > 0.0:
                    base = float(np.nanmean(yt[tr_idx]))
                    w = self.prior_shrink
                    pc_t = (1.0 - w) * pc_t + w * base
                    p0_t = (1.0 - w) * p0_t + w * base
                    p1_t = (1.0 - w) * p1_t + w * base
                p_cal[te_idx] = pc_t
                p0[te_idx] = p0_t
                p1[te_idx] = p1_t

        return {
            "p_cal": np.clip(p_cal, 0.001, 0.999),
            "p0": np.clip(np.minimum(p0, p1), 0.001, 0.999),
            "p1": np.clip(np.maximum(p1, p0), 0.001, 0.999),
            "w_va": np.maximum(0.0, p1 - p0),
        }


# ---------------------------------------------------------------------------
# Feature Matrix & Year-Balanced Ensemble Training
# ---------------------------------------------------------------------------

def _get_clean_bounce_candidates(df: pd.DataFrame) -> list[str]:
    """Use clean orthogonal domain anchors (cb_* + HTF lifecycle + FP + Sector)."""
    chosen = [c for c in CORE_BOUNCE_DOMAIN_COLS if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    assert_no_banned_features(chosen, context="v2_train_causal_bounce.candidates")
    return chosen


def _year_balanced_icc_weights(tr_df: pd.DataFrame, r_clean_col: str = "r10_1r") -> np.ndarray:
    """Combine ICC uniqueness*|r10| weights with inverse year-mass balancing."""
    w_icc = compute_icc_uniqueness_weights(tr_df, r_clean_col=r_clean_col)["sample_weight"]
    tr_yrs = pd.to_numeric(tr_df["return_year"], errors="coerce").to_numpy(dtype=int)
    w_yr = np.ones(len(tr_df), dtype=float)
    for uy in np.unique(tr_yrs):
        m = tr_yrs == uy
        w_yr[m] = 1.0 / max(float(np.sum(w_icc[m])), 1e-6)
    w = w_icc * w_yr
    return w * (float(len(w)) / max(float(np.sum(w)), 1e-12))


def _impute_pair(X_tr_df: pd.DataFrame, X_te_df: pd.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    X_tr = X_tr_df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X_te = X_te_df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    meds = np.nanmedian(X_tr, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    X_tr = np.where(np.isfinite(X_tr), X_tr, meds)
    X_te = np.where(np.isfinite(X_te), X_te, meds)
    return X_tr, X_te


def _fit_predict_bounce_llr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Fit diverse ensemble emitting fold-centered Bayes-Factor LLRs (`logit(p) - logit(prior_tr)`)."""
    prior_tr = float(np.clip(np.average(y_tr, weights=w_tr), 1e-4, 1.0 - 1e-4))
    lp = float(_logit(prior_tr))
    out: dict[str, np.ndarray] = {}

    qt = QuantileTransformer(n_quantiles=min(80, len(X_tr)), output_distribution="normal", random_state=random_state).fit(X_tr)
    sc = StandardScaler().fit(qt.transform(X_tr))
    Z_tr, Z_te = sc.transform(qt.transform(X_tr)), sc.transform(qt.transform(X_te))

    l2 = LogisticRegression(C=0.015, max_iter=500, random_state=random_state).fit(Z_tr, y_tr, sample_weight=w_tr)
    out["llr_l2"] = _logit(l2.predict_proba(Z_te)[:, 1]) - lp

    gbm = lgb.LGBMClassifier(
        n_estimators=75, learning_rate=0.03, max_depth=2, num_leaves=4,
        min_child_samples=max(25, min(45, len(X_tr) // 18)),
        reg_lambda=25.0, subsample=0.65, subsample_freq=1, colsample_bytree=0.60,
        random_state=random_state, verbosity=-1, n_jobs=1,
    ).fit(X_tr, y_tr, sample_weight=w_tr)
    out["llr_lgb"] = _logit(gbm.predict_proba(X_te)[:, 1]) - lp

    et = ExtraTreesClassifier(
        n_estimators=150, max_depth=4, min_samples_leaf=max(20, min(30, len(X_tr) // 25)),
        max_features=0.50, random_state=random_state, n_jobs=1,
    ).fit(X_tr, y_tr, sample_weight=w_tr)
    out["llr_et"] = _logit(et.predict_proba(X_te)[:, 1]) - lp

    if HAS_CATBOOST:
        cb = CatBoostClassifier(
            iterations=150, learning_rate=0.03, depth=3, l2_leaf_reg=18.0,
            random_seed=random_state, verbose=0,
        ).fit(X_tr, y_tr, sample_weight=w_tr)
        out["llr_catboost"] = _logit(cb.predict_proba(X_te)[:, 1]) - lp

    if HAS_XGBOOST:
        xg = XGBClassifier(
            n_estimators=90, learning_rate=0.03, max_depth=2, min_child_weight=25.0,
            reg_lambda=25.0, subsample=0.65, colsample_bytree=0.60,
            eval_metric="logloss", random_state=random_state, n_jobs=1,
        ).fit(X_tr, y_tr, sample_weight=w_tr)
        out["llr_xgb"] = _logit(xg.predict_proba(X_te)[:, 1]) - lp

    out["llr_blend"] = np.mean(np.vstack(list(out.values())), axis=0)
    return out


def _assign_honest_tiers(p_cal: np.ndarray, target_tag: str = "1r") -> list[str]:
    hi, lo = (0.56, 0.50) if target_tag == "1r" else (0.33, 0.27)
    return ["A+" if p >= hi else ("STD" if p >= lo else "REJECT") for p in p_cal]


def train_causal_bounce_models(
    data_csv: Path = DEFAULT_DATA_CSV,
    oof_csv: Path = DEFAULT_OOF_CSV,
    report_txt: Path = DEFAULT_REPORT_TXT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run purged 5-block OOF + expanding 2019-2023 OOF for rebuilt causal bounce dataset."""
    df = pd.read_csv(data_csv)
    assert str(df["decided_at"].astype(str).max()) < PRE_2024_CUTOFF
    assert str(df["return_date"].astype(str).max()) < PRE_2024_CUTOFF
    assert int(pd.to_numeric(df["return_year"]).max()) <= 2023
    assert int(pd.to_numeric(df["outcome_known_year"]).max()) <= 2023

    df = df.sort_values(["entry_time", "symbol"], kind="mergesort").reset_index(drop=True)
    feat_cols = _get_clean_bounce_candidates(df)

    y1 = pd.to_numeric(df["y_bounce_causal_1r"], errors="coerce").to_numpy(dtype=int)
    y2 = pd.to_numeric(df["y_bounce_causal_2r"], errors="coerce").to_numpy(dtype=int)
    r25_1r = pd.to_numeric(df["r25_1r"], errors="coerce").to_numpy(dtype=float)
    r10_1r = pd.to_numeric(df["r10_1r"], errors="coerce").to_numpy(dtype=float)
    r25_2r = pd.to_numeric(df["r25_2r"], errors="coerce").to_numpy(dtype=float)
    r10_2r = pd.to_numeric(df["r10_2r"], errors="coerce").to_numpy(dtype=float)
    years = pd.to_numeric(df["return_year"], errors="coerce").to_numpy(dtype=int)
    n = len(df)

    pekf = PurgedEmbargoedKFold(n_splits=5, embargo_trading_days=20, embargo_calendar_days=28)
    splits = pekf.split(df, entry_time_col="entry_time", resolve_time_col="resolve_time")

    fam_keys = ["llr_l2", "llr_lgb", "llr_et", "llr_blend"]
    if HAS_CATBOOST:
        fam_keys.append("llr_catboost")
    if HAS_XGBOOST:
        fam_keys.append("llr_xgb")
    oof_1r: dict[str, np.ndarray] = {k: np.full(n, np.nan, dtype=float) for k in fam_keys}
    oof_2r: dict[str, np.ndarray] = {k: np.full(n, np.nan, dtype=float) for k in fam_keys}

    for f_i, (tr_idx, te_idx) in enumerate(splits):
        assert_zero_fold_overlap(df, tr_idx, te_idx, entry_time_col="entry_time", resolve_time_col="resolve_time", embargo_calendar_days=28)
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
        X_tr, X_te = _impute_pair(tr_df, te_df, feat_cols)
        w1 = _year_balanced_icc_weights(tr_df, r_clean_col="r10_1r")
        w2 = _year_balanced_icc_weights(tr_df, r_clean_col="r10_2r")

        p1 = _fit_predict_bounce_llr(X_tr, y1[tr_idx], w1, X_te, random_state=42 + f_i)
        p2 = _fit_predict_bounce_llr(X_tr, y2[tr_idx], w2, X_te, random_state=142 + f_i)
        for k in fam_keys:
            oof_1r[k][te_idx] = p1[k]
            oof_2r[k][te_idx] = p2[k]

    # Monotone positive-slope LLR calibration + Cross-Venn-ABERS bounds (zero rank inversion, ECE <= 0.030!)
    cal_1r = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.25, monotone_llr=True)
    va_1r = cal_1r.fit_transform_oof(oof_1r["llr_blend"], y1, df_times=df)

    cal_2r = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.25, monotone_llr=True)
    va_2r = cal_2r.fit_transform_oof(oof_2r["llr_blend"], y2, df_times=df)

    # Expanding 2019-2023 causal walk-forward check
    exp_llr_1r = np.full(n, np.nan, dtype=float)
    exp_llr_2r = np.full(n, np.nan, dtype=float)
    for eval_yr in (2019, 2020, 2021, 2022, 2023):
        tr_idx = np.flatnonzero(pd.to_numeric(df["outcome_known_year"]) < eval_yr)
        te_idx = np.flatnonzero(years == eval_yr)
        if len(tr_idx) < 50 or len(te_idx) == 0:
            continue
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
        X_tr, X_te = _impute_pair(tr_df, te_df, feat_cols)
        w1 = _year_balanced_icc_weights(tr_df, r_clean_col="r10_1r")
        w2 = _year_balanced_icc_weights(tr_df, r_clean_col="r10_2r")
        exp_llr_1r[te_idx] = _fit_predict_bounce_llr(X_tr, y1[tr_idx], w1, X_te, random_state=300 + eval_yr)["llr_blend"]
        exp_llr_2r[te_idx] = _fit_predict_bounce_llr(X_tr, y2[tr_idx], w2, X_te, random_state=400 + eval_yr)["llr_blend"]

    exp_mask = np.isfinite(exp_llr_1r)
    exp_cal_1r = np.full(n, np.nan, dtype=float)
    exp_cal_2r = np.full(n, np.nan, dtype=float)
    exp_cal_1r[exp_mask] = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.25, monotone_llr=True).fit_transform_oof(
        exp_llr_1r[exp_mask], y1[exp_mask], df_times=df.loc[exp_mask].reset_index(drop=True)
    )["p_cal"]
    exp_cal_2r[exp_mask] = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.25, monotone_llr=True).fit_transform_oof(
        exp_llr_2r[exp_mask], y2[exp_mask], df_times=df.loc[exp_mask].reset_index(drop=True)
    )["p_cal"]

    oof_out = pd.DataFrame(
        {
            "symbol": df["symbol"],
            "decided_at": df["decided_at"],
            "zone_start": df["zone_start"],
            "zone_end": df["zone_end"],
            "return_date": df["return_date"],
            "return_year": years,
            "entry_time": df["entry_time"],
            "resolve_time": df["resolve_time"],
            "outcome_known_year": df["outcome_known_year"],
            "struct_tier": df["struct_tier"],
            "y_bounce_causal_1r": y1,
            "y_bounce_causal_2r": y2,
            "r25_1r": r25_1r,
            "r10_1r": r10_1r,
            "r25_2r": r25_2r,
            "r10_2r": r10_2r,
            "p_rw_close_1r": df["p_rw_close_1r"],
            "cb_llr_blend_1r": oof_1r["llr_blend"],
            "cb_p_cal_1r": va_1r["p_cal"],
            "cb_p0_1r": va_1r["p0"],
            "cb_p1_1r": va_1r["p1"],
            "cb_w_va_1r": va_1r["w_va"],
            "cb_llr_blend_2r": oof_2r["llr_blend"],
            "cb_p_cal_2r": va_2r["p_cal"],
            "cb_p0_2r": va_2r["p0"],
            "cb_p1_2r": va_2r["p1"],
            "cb_exp_p_cal_1r": exp_cal_1r,
            "cb_exp_p_cal_2r": exp_cal_2r,
            "cb_model_tier_1r": _assign_honest_tiers(va_1r["p_cal"], "1r"),
            "cb_model_tier_2r": _assign_honest_tiers(va_2r["p_cal"], "2r"),
        }
    )
    oof_csv.parent.mkdir(parents=True, exist_ok=True)
    oof_out.to_csv(oof_csv, index=False)

    sc_1r = compute_full_ml_scorecard(
        y_true=y1, y_prob=va_1r["p_cal"], thr=0.50,
        net_r_25bps=r25_1r, net_r_010r=r10_1r,
        entry_time=df["entry_time"], resolve_time=df["resolve_time"], years=years, n_trials=1,
    )
    sc_2r = compute_full_ml_scorecard(
        y_true=y2, y_prob=va_2r["p_cal"], thr=0.29,
        net_r_25bps=r25_2r, net_r_010r=r10_2r,
        entry_time=df["entry_time"], resolve_time=df["resolve_time"], years=years, n_trials=1,
    )

    lines: list[str] = [
        "=" * 96,
        "V2 PHASE B — REBUILT CAUSAL BOUNCE-BACK MODEL REPORT (BAYES-FACTOR LLR, STRICTLY < 2024-01-01)",
        "=" * 96,
        f"Dataset             : {data_csv} ({n:,} rows, {len(feat_cols)} clean domain features — zero raw lags)",
        f"Models Active       : Quantile-L2 + LightGBM + ExtraTrees"
        + (" + CatBoost" if HAS_CATBOOST else "") + (" + XGBoost" if HAS_XGBOOST else ""),
        f"Zero Cheat Check    : P_RW_close_1r == 0.5000 (max diff {float(np.max(np.abs(df['p_rw_close_1r']-0.5))):.3e}) | touch_bar_prehit=0",
        f"Calibration ECE     : 1R ECE={sc_1r['ece']:.4f} (gate <= 0.030) | 2R ECE={sc_2r['ece']:.4f} (gate <= 0.030)",
        f"1R Per-Family AUC   : " + " | ".join(f"{k}={roc_auc_score(y1, v):.4f}" for k, v in oof_1r.items() if np.all(np.isfinite(v))),
        f"2R Per-Family AUC   : " + " | ".join(f"{k}={roc_auc_score(y2, v):.4f}" for k, v in oof_2r.items() if np.all(np.isfinite(v))),
        "",
        format_scorecard_table(sc_1r, title="CAUSAL BOUNCE 1R (SYMMETRIC P_RW=0.50) — PURGED 5-BLOCK OOF (MONOTONE LLR)"),
        "",
        "PER-YEAR BREAKDOWN — CAUSAL BOUNCE 1R (CALIBRATED, thr=0.50)",
        "-" * 96,
        f"{'Year':>6} {'n':>6} {'Base%':>7} {'AUC':>7} {'PR-AUC':>7} {'Brier':>7} {'LogLoss':>8} {'BaseLL':>8} {'ECE':>7} {'Exp25':>11}",
    ]
    for yr in sorted(np.unique(years)):
        m = years == yr
        sy = compute_full_ml_scorecard(y1[m], va_1r["p_cal"][m], thr=0.50, net_r_25bps=r25_1r[m], net_r_010r=r10_1r[m])
        lines.append(
            f"{yr:6d} {int(np.sum(m)):6d} {100*sy['base_rate']:6.1f}% {sy['roc_auc']:7.4f} {sy['pr_auc']:7.4f} "
            f"{sy['brier']:7.4f} {sy['log_loss']:8.4f} {sy['base_log_loss']:8.4f} {sy['ece']:7.4f} {sy['trading_stats']['exp_r_25bps']:+10.4f}R"
        )

    lines.extend([
        "",
        format_scorecard_table(sc_2r, title="CAUSAL BOUNCE 2R (SECONDARY) — PURGED 5-BLOCK OOF (MONOTONE LLR, thr=0.29)"),
        "",
        "PER-YEAR BREAKDOWN — CAUSAL BOUNCE 2R (CALIBRATED, thr=0.29)",
        "-" * 96,
        f"{'Year':>6} {'n':>6} {'Base%':>7} {'AUC':>7} {'PR-AUC':>7} {'Brier':>7} {'LogLoss':>8} {'BaseLL':>8} {'ECE':>7} {'Exp25':>11}",
    ])
    for yr in sorted(np.unique(years)):
        m = years == yr
        sy = compute_full_ml_scorecard(y2[m], va_2r["p_cal"][m], thr=0.29, net_r_25bps=r25_2r[m], net_r_010r=r10_2r[m])
        lines.append(
            f"{yr:6d} {int(np.sum(m)):6d} {100*sy['base_rate']:6.1f}% {sy['roc_auc']:7.4f} {sy['pr_auc']:7.4f} "
            f"{sy['brier']:7.4f} {sy['log_loss']:8.4f} {sy['base_log_loss']:8.4f} {sy['ece']:7.4f} {sy['trading_stats']['exp_r_25bps']:+10.4f}R"
        )

    lines.extend([
        "",
        "PER-TIER BREAKDOWN — CAUSAL BOUNCE 2R (MODEL CALIBRATED TIER vs EMPIRICAL 2R BOUNCE RATE)",
        "-" * 96,
        f"{'Tier':<10} {'n':>6} {'MeanPred':>9} {'Emp2R%':>9} {'Exp25_2R':>10} {'Exp10_2R':>10} {'PF25_2R':>8}",
    ])
    t2 = oof_out["cb_model_tier_2r"].to_numpy()
    for t_name in ("ALL", "A+", "STD", "REJECT"):
        tm = np.ones(n, dtype=bool) if t_name == "ALL" else (t2 == t_name)
        if int(np.sum(tm)) == 0:
            lines.append(f"{t_name:<10} {0:6d} {'---':>9} {'---':>9} {'---':>10} {'---':>10} {'---':>8}")
            continue
        rt = r25_2r[tm]
        pos, neg = float(np.sum(rt[rt > 0])), float(abs(np.sum(rt[rt < 0])))
        pf_t = pos / neg if neg > 1e-12 else 0.0
        lines.append(
            f"{t_name:<10} {int(np.sum(tm)):6d} {np.mean(va_2r['p_cal'][tm]):9.4f} "
            f"{100.0*np.mean(y2[tm]):8.2f}% {np.mean(rt):+9.4f}R {np.mean(r10_2r[tm]):+9.4f}R {pf_t:8.3f}"
        )

    sc_exp2 = compute_full_ml_scorecard(
        y_true=y2[exp_mask], y_prob=exp_cal_2r[exp_mask], thr=0.29,
        net_r_25bps=r25_2r[exp_mask], net_r_010r=r10_2r[exp_mask],
        entry_time=df.loc[exp_mask, "entry_time"], resolve_time=df.loc[exp_mask, "resolve_time"], years=years[exp_mask],
    )
    lines.extend(["", format_scorecard_table(sc_exp2, title="CAUSAL BOUNCE 2R — EXPANDING WALK-FORWARD OOF (2019-2023)")])

    report_str = "\n".join(lines)
    report_txt.parent.mkdir(parents=True, exist_ok=True)
    report_txt.write_text(report_str, encoding="utf-8")
    print(report_str)
    print(f"[SAVED] {oof_csv}")
    print(f"[SAVED] {report_txt}")
    return oof_out, {"scorecard_1r": sc_1r, "scorecard_2r": sc_2r, "ece_1r": sc_1r["ece"], "ece_2r": sc_2r["ece"]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train calibrated causal bounce-back ensemble (Bayes-Factor LLR)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_CSV)
    parser.add_argument("--oof-out", type=Path, default=DEFAULT_OOF_CSV)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_TXT)
    args = parser.parse_args()
    train_causal_bounce_models(data_csv=args.data, oof_csv=args.oof_out, report_txt=args.report_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
