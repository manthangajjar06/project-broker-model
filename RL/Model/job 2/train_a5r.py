"""Phase 2: Pure-Candle Counterfactual Grid & Adaptive Approach-Time (`A5-R`) Trainer (Run #5).

Strict Pre-2024 Purged Walk-Forward OOF (2019-2023). ZERO 2024+ rows read or touched.

Run #5 Upgrades (Protecting 100% of Run #3/#4 Stage-1 Guardrail):
  1. Keeps `struct_adaptive` (`uoc_high`, `k=0.70/0.85/1.00`, swing tuck, `MAX_AGE_BARS = 600`)
     locked so `6.3%` `YouWon->ModelLost`, `74.5%` fill rate, and `5/5 RELIANCE` never regress.
  2. Fixes Mistake #6 (CQR Overshoot): calibrates `cqr_sweep_cfg` via full-sample `<= 2023`
     5-fold inner-CV residuals (`80%` fold size ~= `100%` `holdout_bundle` size) and logs
     year-by-year `2019-2023` raw vs CQR coverage.
  3. Fixes Mistake #8 (Blunt Bad-Entry Veto): raises hard veto `bad_entry_cutoff` to high-precision
     extreme anomaly (`>= 0.20` or OOF precision `>= 35%`), while passing continuous `a5r_p_bad`
     forward to Stage 2 as a smooth causal feature.
  4. Fixes Mistake #5 (Explicit Ensemble Verification): verifies Stage-1 `use_xgb`, `blend_space`,
     and `cal_strategy` on Purged OOF Log-Loss and records exact `n_trials_a5r` honestly.
  5. Provides clean shared lean regularized ensemble builders (`fit_lean_binary_ensemble`,
     `fit_lean_regressor_ensemble`) for Stage 2 Bounce V5, Stage 3 Exit V3, and export.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except ImportError:
    CatBoostClassifier = None  # type: ignore[assignment]
    CatBoostRegressor = None  # type: ignore[assignment]

try:
    import xgboost as xgb
except ImportError:
    xgb = None  # type: ignore[assignment]

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="Values in x were outside bounds", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
RL = HERE.parents[1]
if not (RL / "entry.py").exists():
    for parent in HERE.parents:
        if (parent / "entry.py").exists():
            RL = parent
            break
for p in (str(RL), str(HERE / "deps"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Model.load import csv_path, load_bars  # noqa: E402
from anchors_sim import (  # noqa: E402
    COST_R,
    ENTRY_MODES,
    MAX_AGE_BARS,
    MAX_RR_CAP,
    STOP_ATR_K_GRID,
    audit_label_hindsight,
    build_candidate_plan,
    generate_wide_candidate_grid,
    simulate_causal_plan,
)
from approach_features import (  # noqa: E402
    build_approach_dataset,
    build_nifty_regime_series,
    select_a5r_feature_cols,
)
from quant_ml_utils import (  # noqa: E402
    HMM_FEATURE_COLS,
    CausalMarketHMM,
    apply_calibrator,
    apply_cqr_offsets,
    attach_hmm_features_to_frame,
    blend_logit_probs,
    choose_best_calibrator,
    compute_recency_weights,
    fit_inner_cv_cqr_offsets,
    fit_l2_logistic_head,
    fit_logit_platt,
    fit_ridge_regressor_head,
    fit_temperature_scaling,
    optimize_simplex_logit_weights,
    predict_l2_logistic_head,
    predict_ridge_regressor_head,
    select_best_cqr_mode,
    shallow_lgb_bin_params,
    shallow_lgb_reg_params,
    to_logit,
)

APPROACH_PATH = HERE / "approach_dataset.csv"
OUT_OOF = HERE / "a5r_oof_scores.csv"
OUT_CONFIG = HERE / "a5r_config.json"
OUT_REPORT = HERE / "a5r_oof_report.txt"

CUTOFF_YEAR = 2024
SEEDS = (23, 42, 77)
SWEEP_QUANTILES = (0.75, 0.85, 0.90)

CAND_GEOM_COLS = [
    "cand_id",
    "stop_k_atr",
    "buf_atr2h",
    "buf_datr",
    "cand_risk_datr",
    "cand_risk_atr2h",
    "cand_reward_datr",
    "cand_rr",
    "cand_runner_rr",
    "cand_entry_offset_datr",
    "cand_wick_pos",
    "swing_tucked",
    "is_scale_in",
]

EV_KEEP_PREFIXES = (
    "appr_",
    "mkt_",
    "vol_",
    "uoc_",
    "leg_",
    "zone_",
    "target_span_",
    "swing_",
    "daily_",
    "weekly_",
    "monthly_",
    "cand_",
    "buf_",
    "hmm_",
)
EV_KEEP_EXACT = frozenset(
    {
        "is_dbr",
        "is_super",
        "p_accept",
        "base_span",
        "has_near_swing",
        "body_to_low_datr",
        "legacy_vs_true_low_datr",
        "ep_valid",
        "last_fp_delta",
        "bars_since_zone",
        "log_bars_since_zone",
        "days_since_zone",
        "prior_near_misses",
        "excursion_t1_mult",
        "min_between_to_entry_atr",
        "bars_since_touch",
        "atr_pctile_100",
        "volume_vs_avg",
        "n_visits",
        "bars_since_visit",
        "stop_k_atr",
        "is_scale_in",
    }
)


def apply_cal(cal, mode: str, raw_p: np.ndarray, temp_t: float = 1.0) -> np.ndarray:
    return apply_calibrator(cal, mode, raw_p, temp_t=temp_t)


def lgb_bin_params(seed: int, n_rows: int, override: dict[str, Any] | None = None) -> dict:
    min_child = max(15, min(50, n_rows // 40))
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 15 if n_rows < 3000 else 23,
        "max_depth": 4 if n_rows < 3000 else 5,
        "min_child_samples": min_child,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.70,
        "reg_alpha": 1.0,
        "reg_lambda": 4.0,
        "n_jobs": -1,
        "random_state": seed,
        "verbose": -1,
    }
    if override:
        for k, v in override.items():
            if k in params:
                params[k] = v
    return params


def _make_xgb_classifier(seed: int, n_estimators: int, shallow: bool = False) -> Any:
    if shallow:
        return xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            max_depth=3,
            learning_rate=0.025,
            subsample=0.80,
            colsample_bytree=0.70,
            min_child_weight=30,
            reg_alpha=2.0,
            reg_lambda=12.0,
            n_estimators=n_estimators,
            n_jobs=-1,
            random_state=seed,
            verbosity=0,
        )
    return xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        max_depth=4,
        learning_rate=0.03,
        subsample=0.80,
        colsample_bytree=0.70,
        min_child_weight=20,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_estimators=n_estimators,
        n_jobs=-1,
        random_state=seed,
        verbosity=0,
    )


def _make_xgb_quantile_regressor(seed: int, n_estimators: int, alpha: float) -> Any:
    return xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=float(alpha),
        tree_method="hist",
        max_depth=4,
        learning_rate=0.03,
        subsample=0.80,
        colsample_bytree=0.70,
        min_child_weight=20,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_estimators=n_estimators,
        n_jobs=-1,
        random_state=seed,
        verbosity=0,
    )


def _fit_one_cat_bin(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    seed: int,
    n_estimators: int,
    sample_weight: np.ndarray | None,
    shallow: bool = False,
) -> Any:
    m = CatBoostClassifier(
        iterations=n_estimators,
        learning_rate=0.03 if shallow else 0.035,
        depth=3 if shallow else 5,
        l2_leaf_reg=12.0 if shallow else 6.0,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    if sample_weight is not None:
        m.fit(X_tr, y_tr, sample_weight=sample_weight)
    else:
        m.fit(X_tr, y_tr)
    return m


def _combine_family_preds(
    preds_by_fam: dict[str, np.ndarray],
    weights: dict[str, float],
    blend_space: str = "logit",
) -> np.ndarray:
    if blend_space == "logit":
        return blend_logit_probs(preds_by_fam, weights)
    # Linear probability blend fallback (used for Run #3 baseline ablation comparison)
    active = [(k, float(weights.get(k, 0.0)), preds_by_fam[k]) for k in preds_by_fam if preds_by_fam[k] is not None]
    if not active:
        return np.zeros(0, dtype=float)
    tot = sum(max(w, 0.0) for _, w, _ in active)
    if tot <= 1e-12:
        tot = float(len(active))
        active = [(k, 1.0, p) for k, _, p in active]
    out = np.zeros_like(np.asarray(active[0][2], dtype=float), dtype=float)
    for _, w, p in active:
        out += (max(w, 0.0) / tot) * np.asarray(p, dtype=float)
    return np.clip(out, 1e-5, 1.0 - 1e-5)


def fit_binary_ensemble(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame | None = None,
    seeds: tuple[int, ...] = SEEDS,
    n_estimators: int = 350,
    inner_calibrate: bool = True,
    groups: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    use_xgb: bool = True,
    use_cat: bool = True,
    use_lr: bool = False,
    shallow_trees: bool = False,
    lr_c: float = 0.15,
    blend_space: str = "logit",
    cal_strategy: str = "auto",
    lgb_param_override: dict[str, Any] | None = None,
) -> dict:
    """Fit regularized multi-family binary ensemble (`L2 LR + LightGBM + CatBoost + XGBoost`) with calibration.

    Supports both Stage-1 full GBDT ensembles (`use_lr=False, shallow_trees=False`) and Run #5
    Stage-2/3 lean regularized swing ensembles (`use_lr=True, shallow_trees=True`).
    Gracefully falls back to available families locally on Windows when `catboost`/`xgboost`
    are not installed. Supports group-safe inner CV (`StratifiedGroupKFold`) and sample weights.
    """
    y_tr = np.asarray(y_tr, dtype=int)
    pos_rate = float(np.average(y_tr, weights=sample_weight)) if (sample_weight is not None and len(y_tr)) else float(np.mean(y_tr))
    if len(y_tr) < 40 or len(np.unique(y_tr)) < 2:
        p_va = np.full(len(X_va), pos_rate, dtype=float) if X_va is not None else np.zeros(0)
        return {
            "lgb": [],
            "cat": [],
            "xgb": [],
            "lr": None,
            "weights": {"lgb": 1.0},
            "w": 1.0,
            "blend_space": blend_space,
            "cal": None,
            "cal_mode": "identity",
            "temp_t": 1.0,
            "const": pos_rate,
            "pred": p_va,
        }

    sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
    has_cat = bool(use_cat and CatBoostClassifier is not None)
    has_xgb = bool(use_xgb and xgb is not None)
    has_lr = bool(use_lr)

    active_fams = ["lgb"] + (["lr"] if has_lr else []) + (["cat"] if has_cat else []) + (["xgb"] if has_xgb else [])
    weights = {f: round(1.0 / len(active_fams), 6) for f in active_fams}
    cal = None
    cal_mode = "identity"
    temp_t = 1.0

    def _lgb_params(seed_v: int, n_r: int) -> dict[str, Any]:
        if shallow_trees:
            return shallow_lgb_bin_params(seed_v, n_r, lgb_param_override)
        return lgb_bin_params(seed_v, n_r, lgb_param_override)

    n_splits = 3 if (inner_calibrate and np.sum(y_tr == 1) >= 15 and np.sum(y_tr == 0) >= 15) else 0
    if n_splits >= 2:
        if groups is not None:
            g_arr = np.asarray(groups)
            if len(np.unique(g_arr)) >= n_splits:
                splitter = StratifiedGroupKFold(n_splits=n_splits)
                splits = list(splitter.split(X_tr, y_tr, g_arr))
            else:
                splits = []
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            splits = list(splitter.split(X_tr, y_tr))

        if splits:
            oof_preds: dict[str, np.ndarray] = {f: np.zeros(len(y_tr), dtype=float) for f in active_fams}
            for tr_i, va_i in splits:
                sw_f = sw[tr_i] if sw is not None else None
                m_l = lgb.LGBMClassifier(**_lgb_params(23, len(tr_i)), n_estimators=n_estimators)
                m_l.fit(X_tr.iloc[tr_i], y_tr[tr_i], sample_weight=sw_f)
                oof_preds["lgb"][va_i] = m_l.predict_proba(X_tr.iloc[va_i])[:, 1]

                if has_lr:
                    m_lr = fit_l2_logistic_head(X_tr.iloc[tr_i], y_tr[tr_i], c_reg=lr_c, sample_weight=sw_f)
                    oof_preds["lr"][va_i] = predict_l2_logistic_head(m_lr, X_tr.iloc[va_i])

                if has_cat:
                    m_c = _fit_one_cat_bin(X_tr.iloc[tr_i], y_tr[tr_i], 23, n_estimators, sw_f, shallow=shallow_trees)
                    oof_preds["cat"][va_i] = m_c.predict_proba(X_tr.iloc[va_i])[:, 1]

                if has_xgb:
                    m_x = _make_xgb_classifier(23, n_estimators, shallow=shallow_trees)
                    m_x.fit(X_tr.iloc[tr_i], y_tr[tr_i], sample_weight=sw_f)
                    oof_preds["xgb"][va_i] = m_x.predict_proba(X_tr.iloc[va_i])[:, 1]

            if blend_space == "logit":
                weights = optimize_simplex_logit_weights(oof_preds, y_tr, sample_weight=sw)
            else:
                # Simplex probability-space optimization (supports 2, 3, or 4 families cleanly)
                if len(active_fams) >= 2:
                    from scipy.optimize import minimize

                    p_mat = np.column_stack([np.clip(oof_preds[f], 1e-5, 1.0 - 1e-5) for f in active_fams])
                    k_f = len(active_fams)
                    w0 = np.full(k_f, 1.0 / k_f, dtype=float)
                    lo_w = min(0.05, 0.5 / k_f)
                    bnds = [(lo_w, 1.0 - lo_w * (k_f - 1)) for _ in range(k_f)]
                    res = minimize(
                        lambda w: float(log_loss(y_tr, np.clip(p_mat @ w, 1e-5, 1.0 - 1e-5), sample_weight=sw))
                        + 1e-4 * float(np.sum((w - w0) ** 2)),
                        x0=w0,
                        method="SLSQP",
                        bounds=bnds,
                        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
                    )
                    w_opt = np.clip(res.x, 0.0, 1.0) if (res.success and np.all(np.isfinite(res.x))) else w0
                    w_opt = w_opt / max(float(np.sum(w_opt)), 1e-12)
                    weights = {f: round(float(w_opt[i]), 6) for i, f in enumerate(active_fams)}

            raw_oof = _combine_family_preds(oof_preds, weights, blend_space=blend_space)
            if cal_strategy == "platt":
                cal, cal_mode = fit_logit_platt(raw_oof, y_tr, sample_weight=sw)
                temp_t = 1.0
            elif cal_strategy == "temperature":
                cal, cal_mode, temp_t = None, "temperature", fit_temperature_scaling(raw_oof, y_tr, sample_weight=sw)
            elif cal_strategy == "identity":
                cal, cal_mode, temp_t = None, "identity", 1.0
            else:
                cal, cal_mode, temp_t = choose_best_calibrator(raw_oof, y_tr, sample_weight=sw, prefer_temp=True)

    lgb_models = []
    cat_models = []
    xgb_models = []
    lr_model = fit_l2_logistic_head(X_tr, y_tr, c_reg=lr_c, sample_weight=sw) if has_lr else None

    for s in seeds:
        m_l = lgb.LGBMClassifier(**_lgb_params(s, len(y_tr)), n_estimators=n_estimators)
        m_l.fit(X_tr, y_tr, sample_weight=sw)
        lgb_models.append(m_l)

        if has_cat:
            cat_models.append(_fit_one_cat_bin(X_tr, y_tr, s, n_estimators, sw, shallow=shallow_trees))

        if has_xgb:
            m_x = _make_xgb_classifier(s, n_estimators, shallow=shallow_trees)
            m_x.fit(X_tr, y_tr, sample_weight=sw)
            xgb_models.append(m_x)

    pred = np.zeros(0, dtype=float)
    if X_va is not None and len(X_va) > 0:
        va_preds: dict[str, np.ndarray] = {"lgb": np.mean([m.predict_proba(X_va)[:, 1] for m in lgb_models], axis=0)}
        if lr_model is not None:
            va_preds["lr"] = predict_l2_logistic_head(lr_model, X_va)
        if cat_models:
            va_preds["cat"] = np.mean([m.predict_proba(X_va)[:, 1] for m in cat_models], axis=0)
        if xgb_models:
            va_preds["xgb"] = np.mean([m.predict_proba(X_va)[:, 1] for m in xgb_models], axis=0)
        raw = _combine_family_preds(va_preds, weights, blend_space=blend_space)
        pred = apply_calibrator(cal, cal_mode, raw, temp_t=temp_t)

    return {
        "lgb": lgb_models,
        "cat": cat_models,
        "xgb": xgb_models,
        "lr": lr_model,
        "weights": weights,
        "w": float(weights.get("lgb", 0.5)),
        "blend_space": blend_space,
        "cal": cal,
        "cal_mode": cal_mode,
        "temp_t": float(temp_t),
        "const": None,
        "pred": pred,
    }


def predict_binary_ensemble(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    if bundle.get("const") is not None or not bundle.get("lgb"):
        return np.full(len(X), float(bundle.get("const", 0.5)), dtype=float)
    va_preds: dict[str, np.ndarray] = {"lgb": np.mean([m.predict_proba(X)[:, 1] for m in bundle["lgb"]], axis=0)}
    if bundle.get("lr") is not None:
        va_preds["lr"] = predict_l2_logistic_head(bundle["lr"], X)
    if bundle.get("cat"):
        va_preds["cat"] = np.mean([m.predict_proba(X)[:, 1] for m in bundle["cat"]], axis=0)
    if bundle.get("xgb"):
        va_preds["xgb"] = np.mean([m.predict_proba(X)[:, 1] for m in bundle["xgb"]], axis=0)
    weights = bundle.get("weights") or {"lgb": float(bundle.get("w", 0.5)), "cat": 1.0 - float(bundle.get("w", 0.5))}
    raw = _combine_family_preds(va_preds, weights, blend_space=str(bundle.get("blend_space", "logit")))
    return apply_calibrator(bundle.get("cal"), str(bundle.get("cal_mode", "identity")), raw, temp_t=float(bundle.get("temp_t", 1.0)))


def fit_lean_regressor_ensemble(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame | None = None,
    seeds: tuple[int, ...] = SEEDS,
    n_estimators: int = 240,
    ridge_alpha: float = 50.0,
    sample_weight: np.ndarray | None = None,
    clip_lo: float = -1.5,
    clip_hi: float = 3.0,
) -> dict[str, Any]:
    """Fit lean continuous Net-R regressor ensemble (`Ridge + Shallow Depth-3 LightGBM`).

    Optimizes convex blend weight `w_lgb in [0.15, 0.85]` strictly by 3-fold inner-CV RMSE.
    """
    y_arr = np.asarray(y_tr, dtype=float)
    ok = np.isfinite(y_arr)
    X_clean = X_tr.loc[ok]
    y_clean = y_arr[ok]
    sw = np.asarray(sample_weight, dtype=float)[ok] if sample_weight is not None else None

    if len(y_clean) < 40:
        c_val = float(np.mean(y_clean)) if len(y_clean) else 0.0
        pred = np.full(len(X_va), c_val, dtype=float) if X_va is not None else np.zeros(0)
        return {"lgb": [], "ridge": None, "weights": {"lgb": 0.5, "ridge": 0.5}, "const": c_val, "pred": pred}

    # 3-fold inner CV to select RMSE-optimal Ridge vs Shallow LGB weight
    w_lgb = 0.50
    kf = KFold(n_splits=3, shuffle=True, random_state=23)
    oof_lgb = np.zeros(len(y_clean), dtype=float)
    oof_rdg = np.zeros(len(y_clean), dtype=float)
    for tr_i, va_i in kf.split(X_clean):
        sw_f = sw[tr_i] if sw is not None else None
        m_l = lgb.LGBMRegressor(**shallow_lgb_reg_params(23, len(tr_i)), n_estimators=n_estimators)
        m_l.fit(X_clean.iloc[tr_i], y_clean[tr_i], sample_weight=sw_f)
        oof_lgb[va_i] = m_l.predict(X_clean.iloc[va_i])

        m_r = fit_ridge_regressor_head(X_clean.iloc[tr_i], y_clean[tr_i], alpha=ridge_alpha, sample_weight=sw_f)
        oof_rdg[va_i] = predict_ridge_regressor_head(m_r, X_clean.iloc[va_i])

    best_rmse = float("inf")
    for w_cand in np.linspace(0.15, 0.85, 15):
        blend = w_cand * oof_lgb + (1.0 - w_cand) * oof_rdg
        rmse = float(np.sqrt(mean_squared_error(y_clean, blend, sample_weight=sw)))
        if rmse < best_rmse:
            best_rmse = rmse
            w_lgb = float(w_cand)

    weights = {"lgb": round(w_lgb, 4), "ridge": round(1.0 - w_lgb, 4)}
    ridge_model = fit_ridge_regressor_head(X_clean, y_clean, alpha=ridge_alpha, sample_weight=sw)
    lgb_models = []
    for s in seeds:
        m_l = lgb.LGBMRegressor(**shallow_lgb_reg_params(s, len(y_clean)), n_estimators=n_estimators)
        m_l.fit(X_clean, y_clean, sample_weight=sw)
        lgb_models.append(m_l)

    pred = np.zeros(0, dtype=float)
    if X_va is not None and len(X_va) > 0:
        p_lgb = np.mean([m.predict(X_va) for m in lgb_models], axis=0)
        p_rdg = predict_ridge_regressor_head(ridge_model, X_va)
        pred = np.clip(weights["lgb"] * p_lgb + weights["ridge"] * p_rdg, clip_lo, clip_hi)

    return {
        "lgb": lgb_models,
        "ridge": ridge_model,
        "weights": weights,
        "const": None,
        "pred": pred,
    }


def predict_lean_regressor_ensemble(
    bundle: dict[str, Any],
    X: pd.DataFrame,
    clip_lo: float = -1.5,
    clip_hi: float = 3.0,
) -> np.ndarray:
    if bundle.get("const") is not None or not bundle.get("lgb"):
        return np.full(len(X), float(bundle.get("const", 0.0)), dtype=float)
    w = bundle.get("weights", {"lgb": 0.5, "ridge": 0.5})
    p_lgb = np.mean([m.predict(X) for m in bundle["lgb"]], axis=0)
    if bundle.get("ridge") is not None:
        p_rdg = predict_ridge_regressor_head(bundle["ridge"], X)
        out = float(w.get("lgb", 0.5)) * p_lgb + float(w.get("ridge", 0.5)) * p_rdg
    else:
        out = p_lgb
    return np.clip(out, clip_lo, clip_hi)


def fit_quantile_ensemble(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    alpha: float,
    X_va: pd.DataFrame | None = None,
    seeds: tuple[int, ...] = SEEDS,
    n_estimators: int = 320,
    sample_weight: np.ndarray | None = None,
    use_xgb: bool = True,
    use_cat: bool = True,
    clip_lo: float = 0.0,
    clip_hi: float = 2.5,
) -> dict:
    """Fit 3-way (`LightGBM + CatBoost + XGBoost`) Pinball-Loss quantile regressor."""
    y_tr = np.asarray(y_tr, dtype=float)
    if len(y_tr) < 40:
        q_val = float(np.quantile(y_tr, alpha)) if len(y_tr) else 0.60
        pred = np.full(len(X_va), q_val, dtype=float) if X_va is not None else np.zeros(0)
        return {"lgb": [], "cat": [], "xgb": [], "const": q_val, "pred": pred}

    sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
    has_cat = bool(use_cat and CatBoostRegressor is not None)
    has_xgb = bool(use_xgb and xgb is not None)

    lgb_models = []
    cat_models = []
    xgb_models = []
    for s in seeds:
        m_l = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(alpha),
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=max(15, len(y_tr) // 35),
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=1.0,
            reg_lambda=4.0,
            n_estimators=n_estimators,
            n_jobs=-1,
            random_state=s,
            verbose=-1,
        )
        m_l.fit(X_tr, y_tr, sample_weight=sw)
        lgb_models.append(m_l)

        if has_cat:
            m_c = CatBoostRegressor(
                loss_function=f"Quantile:alpha={alpha:.2f}",
                iterations=n_estimators,
                learning_rate=0.035,
                depth=5,
                l2_leaf_reg=6.0,
                random_seed=s,
                verbose=False,
                allow_writing_files=False,
            )
            if sw is not None:
                m_c.fit(X_tr, y_tr, sample_weight=sw)
            else:
                m_c.fit(X_tr, y_tr)
            cat_models.append(m_c)

        if has_xgb:
            try:
                m_x = _make_xgb_quantile_regressor(s, n_estimators, alpha)
                m_x.fit(X_tr, y_tr, sample_weight=sw)
                xgb_models.append(m_x)
            except Exception:
                pass

    pred = np.zeros(0, dtype=float)
    if X_va is not None and len(X_va) > 0:
        parts = [np.mean([m.predict(X_va) for m in lgb_models], axis=0)]
        if cat_models:
            parts.append(np.mean([m.predict(X_va) for m in cat_models], axis=0))
        if xgb_models:
            parts.append(np.mean([m.predict(X_va) for m in xgb_models], axis=0))
        pred = np.clip(np.mean(parts, axis=0), clip_lo, clip_hi)
    return {"lgb": lgb_models, "cat": cat_models, "xgb": xgb_models, "const": None, "pred": pred}


def predict_quantile_ensemble(bundle: dict, X: pd.DataFrame, clip_lo: float = 0.0, clip_hi: float = 2.5) -> np.ndarray:
    if bundle.get("const") is not None or not bundle.get("lgb"):
        return np.full(len(X), float(bundle.get("const", 0.6)), dtype=float)
    parts = [np.mean([m.predict(X) for m in bundle["lgb"]], axis=0)]
    if bundle.get("cat"):
        parts.append(np.mean([m.predict(X) for m in bundle["cat"]], axis=0))
    if bundle.get("xgb"):
        parts.append(np.mean([m.predict(X) for m in bundle["xgb"]], axis=0))
    return np.clip(np.mean(parts, axis=0), clip_lo, clip_hi)


def select_ev_feature_cols(base_cols: list[str]) -> list[str]:
    keep = [c for c in base_cols if c in EV_KEEP_EXACT or c.startswith(EV_KEEP_PREFIXES)]
    for c in CAND_GEOM_COLS:
        if c not in keep:
            keep.append(c)
    return keep


def _sim_quick_live_r(bars, fill_idx: int, stop: float, target: float, cost_r: float = COST_R) -> float:
    n = len(bars)
    if fill_idx < 0 or fill_idx + 1 >= n or float(bars[fill_idx].close) <= stop:
        return np.nan
    next_open = float(bars[fill_idx + 1].open)
    if not (stop < next_open < target):
        return np.nan
    risk = max(next_open - stop, 1e-6)
    for j in range(fill_idx + 1, n):
        bj = bars[j]
        if float(bj.low) <= stop:
            ep = min(stop, float(bj.open)) if (j > fill_idx + 1 and float(bj.open) < stop) else stop
            return float(np.clip((ep - next_open) / risk, -3.0, -1.0) - cost_r)
        if float(bj.high) >= target:
            return float(min((target - next_open) / risk, MAX_RR_CAP) - cost_r)
    return 0.0


def simulate_counterfactual_table(
    appr_df: pd.DataFrame,
    data_dir: Path | None = None,
    max_age_bars: int = MAX_AGE_BARS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate all 16 pure-candle causal candidates + manual baseline + sweep-depth target per zone."""
    bar_cache: dict[str, list] = {}
    zone_extra: list[dict] = []
    cand_rows: list[dict] = []

    for z_idx, r in appr_df.iterrows():
        sym = str(r["symbol"])
        if sym not in bar_cache:
            p = (data_dir / f"NSE_{sym}_2hour.csv") if data_dir is not None else csv_path(sym)
            bar_cache[sym] = load_bars(p)
        bars = bar_cache[sym]

        ze = int(r["zone_end"])
        t_appr = int(r["t_appr"])
        b_datr = float(r["birth_datr"])
        a_atr2h = float(r["appr_atr2h"])
        a_datr = float(r["appr_datr"])
        true_low = float(r["true_zone_low"])

        anchors = {
            "uoc_body_hi": float(r["uoc_body_hi"]),
            "uoc_high": float(r["uoc_high"]),
            "body_hi_03d": float(r["body_hi_03d"]),
            "true_zone_low": true_low,
            "near_swing_low": float(r["near_swing_low"]),
            "has_near_swing": float(r["has_near_swing"]) if "has_near_swing" in r and pd.notna(r["has_near_swing"]) else 0.0,
            "target_anchor": float(r["target_anchor"]),
            "birth_datr": b_datr,
        }

        m_e, m_s, m_t = float(r["manual_entry"]), float(r["manual_stop"]), float(r["manual_target"])
        if np.isfinite(m_e) and np.isfinite(m_s) and np.isfinite(m_t) and m_s < m_e < m_t:
            msim = simulate_causal_plan(
                bars, ze, ze, m_e, m_s, m_t, b_datr, max_age_bars=100000, enable_exhaustion=False
            )
        else:
            msim = {"filled": 0, "y_bounce": 0, "net_r": 0.0, "min_low_before_target": np.nan}

        wide_plan = build_candidate_plan(anchors, "uoc_high", max(STOP_ATR_K_GRID), a_atr2h, a_datr)
        wsim = simulate_causal_plan(
            bars, ze, t_appr, wide_plan["entry"], wide_plan["stop"], wide_plan["target"], b_datr, max_age_bars=max_age_bars
        )
        if wsim["y_bounce"] == 1 and np.isfinite(wsim["min_low_before_target"]):
            sweep_depth = max(0.0, (true_low - float(wsim["min_low_before_target"])) / max(a_atr2h, 1e-6))
            y_sweep = 1 if float(wsim["min_low_before_target"]) < true_low else 0
            sweep_obs = 1
        else:
            sweep_depth = np.nan
            y_sweep = np.nan
            sweep_obs = 0

        m_depth_r = np.nan
        if msim["y_bounce"] == 1 and np.isfinite(msim["min_low_before_target"]) and (m_e - m_s) > 1e-6:
            m_depth_r = float((m_e - float(msim["min_low_before_target"])) / (m_e - m_s))

        zone_extra.append(
            {
                "zone_idx": int(z_idx),
                "manual_sim_filled": int(msim["filled"]),
                "manual_sim_win": int(msim["y_bounce"]),
                "manual_sim_net_r": float(msim["net_r"]),
                "depth_r": m_depth_r,
                "sweep_obs": sweep_obs,
                "y_sweep": y_sweep,
                "sweep_depth_atr2h": sweep_depth,
                "zone_outcome_known_year": int(wsim["outcome_known_year"]),
            }
        )

        cands = generate_wide_candidate_grid(anchors, a_atr2h, a_datr)
        for c in cands:
            sim = simulate_causal_plan(
                bars,
                ze,
                t_appr,
                float(c["entry"]),
                float(c["stop"]),
                float(c["target"]),
                b_datr,
                entry_leg2=float(c["entry_leg2"]) if np.isfinite(c["entry_leg2"]) else np.nan,
                max_age_bars=max_age_bars,
                target_runner=float(c["target_runner"]),
            )
            live_net_r = (
                _sim_quick_live_r(bars, int(sim["fill_index"]), float(c["stop"]), float(c["target_runner"]))
                if (sim["filled"] == 1 and sim["same_bar"] == 0 and sim["close_le_stop"] == 0)
                else np.nan
            )
            cand_rows.append(
                {
                    "zone_idx": int(z_idx),
                    "decided_year": int(r["decided_year"]),
                    "y_bad_entry": int(r["y_bad_entry"]),
                    **c,
                    "cand_filled": int(sim["filled"]),
                    "cand_leg2_filled": int(sim["leg2_filled"]),
                    "cand_fill_index": int(sim["fill_index"]),
                    "cand_resolve_index": int(sim["resolve_index"]),
                    "cand_outcome_known_year": int(sim["outcome_known_year"]),
                    "cand_same_bar": int(sim["same_bar"]),
                    "cand_close_le_stop": int(sim["close_le_stop"]),
                    "cand_outcome": str(sim["outcome"]),
                    "cand_y_bounce": int(sim["y_bounce"]),
                    "cand_net_r": float(sim["net_r"]),
                    "cand_live_net_r": float(live_net_r) if np.isfinite(live_net_r) else np.nan,
                    "cand_stop_hunted": int(sim["stop_hunted"]),
                    "cand_expiry_reason": str(sim["expiry_reason"]),
                }
            )

    extra_df = pd.DataFrame(zone_extra).set_index("zone_idx")
    zone_aug = appr_df.join(extra_df)
    cand_df = pd.DataFrame(cand_rows)
    return zone_aug, cand_df


def pick_best_candidate_per_zone(
    cand_scored: pd.DataFrame,
    k_floor: float,
    rr_floor: float,
    allow_scale: bool,
    ev_mode: str = "live_ev",
    sh_penalty: float = 0.25,
    slip_atr: float = 0.30,
) -> pd.DataFrame:
    sub = cand_scored.copy()
    if not allow_scale:
        sub = sub[sub["entry_mode"] != "scale_50_50"].copy()

    p_fill = sub["pred_p_fill"].to_numpy(float)
    p_win = sub["pred_p_win"].to_numpy(float)
    rr = sub["cand_rr"].to_numpy(float)
    risk_atr = np.maximum(sub["cand_risk_atr2h"].to_numpy(float), 0.15)
    eff_rr = rr * (risk_atr / (risk_atr + float(slip_atr)))
    eff_rr = np.where(sub["entry_mode"] == "scale_50_50", 0.85 * eff_rr, eff_rr)
    p_sh = sub["pred_p_sh"].to_numpy(float) if "pred_p_sh" in sub.columns else np.zeros(len(sub), dtype=float)
    exp_r_adj = p_win * eff_rr - (1.0 - p_win) - COST_R - float(sh_penalty) * p_sh
    score = p_fill * exp_r_adj if ev_mode in ("full_ev", "live_ev") else exp_r_adj

    sub["pred_exp_r_fill"] = exp_r_adj
    sub["pred_ev_score"] = score

    ok_k = sub["stop_k_atr"] >= (k_floor - 1e-6)
    ok_rr = sub["cand_rr"] >= (rr_floor - 1e-6)
    sub["tier_rank"] = np.where(ok_k & ok_rr, 2, np.where(ok_k, 1, 0))

    sub = sub.sort_values(
        ["zone_idx", "tier_rank", "pred_ev_score", "stop_k_atr"],
        ascending=[True, False, False, False],
    )
    return sub.drop_duplicates("zone_idx", keep="first").set_index("zone_idx")


def pick_structural_adaptive_per_zone(
    cand_df: pd.DataFrame,
    zone_df: pd.DataFrame,
    base_k: float = 0.70,
    vol_slope: float = 0.30,
    wick_cut: float = 0.15,
    allow_scale: bool = False,
) -> pd.DataFrame:
    """Zero-ML volatility-adaptive structural rule (pure candle entry + regime-scaled ATR stop)."""
    k_grid = np.array(STOP_ATR_K_GRID, dtype=float)
    wick_arr = zone_df["uoc_upper_wick_datr"].to_numpy(float)
    vr_arr = zone_df["vol_ratio_2h"].to_numpy(float)
    z_idx_list = zone_df.index.to_numpy()

    target_map: dict[int, tuple[str, float]] = {}
    for z_i, wk, vr in zip(z_idx_list, wick_arr, vr_arr):
        wk_v = float(wk) if np.isfinite(wk) else 0.0
        vr_v = float(vr) if np.isfinite(vr) else 1.0
        if wk_v <= wick_cut:
            em = "uoc_high"
        else:
            em = "scale_50_50" if allow_scale else "uoc_wick_mid"
        k_tgt = float(np.clip(base_k + vol_slope * max(0.0, vr_v - 1.0), k_grid.min(), k_grid.max()))
        k_snap = float(k_grid[int(np.argmin(np.abs(k_grid - k_tgt)))])
        target_map[int(z_i)] = (em, k_snap)

    sub = cand_df.copy()
    sub["_em_tgt"] = sub["zone_idx"].map(lambda zi: target_map.get(int(zi), ("uoc_high", float(k_grid[0])))[0])
    sub["_k_tgt"] = sub["zone_idx"].map(lambda zi: target_map.get(int(zi), ("uoc_high", float(k_grid[0])))[1])
    sub["_exact_match"] = ((sub["entry_mode"] == sub["_em_tgt"]) & np.isclose(sub["stop_k_atr"], sub["_k_tgt"])).astype(int)
    sub["_k_dist"] = np.abs(sub["stop_k_atr"] - sub["_k_tgt"])
    if {"pred_p_fill", "pred_p_win"}.issubset(sub.columns):
        p_fill = sub["pred_p_fill"].to_numpy(float)
        p_win = sub["pred_p_win"].to_numpy(float)
        rr = sub["cand_rr"].to_numpy(float)
        risk_atr = np.maximum(sub["cand_risk_atr2h"].to_numpy(float), 0.15)
        eff_rr = rr * (risk_atr / (risk_atr + 0.30))
        eff_rr = np.where(sub["entry_mode"] == "scale_50_50", 0.85 * eff_rr, eff_rr)
        p_sh = sub["pred_p_sh"].to_numpy(float) if "pred_p_sh" in sub.columns else np.zeros(len(sub), dtype=float)
        exp_r_adj = p_win * eff_rr - (1.0 - p_win) - COST_R - 0.25 * p_sh
        sub["pred_exp_r_fill"] = exp_r_adj
        sub["pred_ev_score"] = p_fill * exp_r_adj
    else:
        sub["pred_exp_r_fill"] = np.nan
        sub["pred_ev_score"] = np.nan

    sub = sub.sort_values(
        ["zone_idx", "_exact_match", "_k_dist", "stop_k_atr"],
        ascending=[True, False, True, False],
    )
    out = sub.drop_duplicates("zone_idx", keep="first").set_index("zone_idx")
    return out.drop(columns=["_em_tgt", "_k_tgt", "_exact_match", "_k_dist"], errors="ignore")


def select_a5r_candidates(
    cand_scored: pd.DataFrame,
    zone_df: pd.DataFrame,
    policy_cfg: dict,
) -> pd.DataFrame:
    ptype = str(policy_cfg.get("policy_type", "ml_ev"))
    if ptype == "struct_adaptive":
        return pick_structural_adaptive_per_zone(
            cand_scored,
            zone_df,
            base_k=float(policy_cfg.get("base_k", 0.65)),
            vol_slope=float(policy_cfg.get("vol_slope", 0.25)),
            wick_cut=float(policy_cfg.get("wick_cut", 99.0)),
            allow_scale=bool(policy_cfg.get("allow_scale", False)),
        )
    return pick_best_candidate_per_zone(
        cand_scored,
        k_floor=float(policy_cfg.get("k_floor", 0.55)),
        rr_floor=float(policy_cfg.get("rr_floor", 1.00)),
        allow_scale=bool(policy_cfg.get("allow_scale", False)),
        ev_mode=str(policy_cfg.get("ev_mode", "live_ev")),
        sh_penalty=float(policy_cfg.get("sh_penalty", 0.25)),
        slip_atr=float(policy_cfg.get("slip_atr", 0.30)),
    )


def _eval_choice_metrics(chosen: pd.DataFrame, zone_eval: pd.DataFrame) -> dict[str, float]:
    cand_cols = [c for c in ("cand_filled", "cand_y_bounce", "cand_net_r", "cand_live_net_r", "cand_stop_hunted") if c in chosen.columns]
    j = zone_eval[["y_bad_entry", "manual_sim_win"]].join(chosen[cand_cols], how="inner")
    non_bad = j[j["y_bad_entry"] == 0]
    filled = non_bad[non_bad["cand_filled"] == 1]
    mw = non_bad[non_bad["manual_sim_win"] == 1]

    fill_rate = float(non_bad["cand_filled"].mean()) if len(non_bad) else 0.0
    win_rate = float(filled["cand_y_bounce"].mean()) if len(filled) else 0.0
    net_r_fill = float(filled["cand_net_r"].mean()) if len(filled) else 0.0
    net_r_all = float(non_bad["cand_net_r"].mean()) if len(non_bad) else 0.0
    live_net_r = float(filled["cand_live_net_r"].dropna().mean()) if ("cand_live_net_r" in filled.columns and filled["cand_live_net_r"].notna().any()) else 0.0
    sh_rate = float(filled["cand_stop_hunted"].mean()) if len(filled) else 0.0
    mw_lost = float(((mw["cand_filled"] == 1) & (mw["cand_y_bounce"] == 0)).mean()) if len(mw) else 0.0
    mw_won = float((mw["cand_y_bounce"] == 1).mean()) if len(mw) else 0.0
    return {
        "n_non_bad": int(len(non_bad)),
        "n_filled": int(len(filled)),
        "fill_rate": fill_rate,
        "win_rate": win_rate,
        "net_r_filled": net_r_fill,
        "net_r_all": net_r_all,
        "live_net_r": live_net_r,
        "stop_hunt_rate": sh_rate,
        "manual_won_model_lost": mw_lost,
        "manual_won_model_won": mw_won,
    }


def _tune_bad_entry_cutoff(p_bad: np.ndarray, y_bad: np.ndarray) -> tuple[float, dict[str, float]]:
    """Run #5 Fix #8: High-precision extreme-anomaly bad-entry hard veto (`cut >= 0.20`).

    Run #4's `cut = 0.047` only had 13%-15% precision and falsely blocked 363 OOF setups.
    In Run #5, continuous `a5r_p_bad` is fed into Stage 2 as a smooth causal feature, while
    the hard veto triggers ONLY on extreme anomalies (`cut >= 0.20` AND OOF precision `>= 35%`,
    or fallback `0.20` if no threshold achieves `>= 35%` precision with at least 5 flagged setups).
    """
    p = np.asarray(p_bad, dtype=float)
    y = np.asarray(y_bad, dtype=int)
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.20, 0.70, 51),
                np.quantile(p[np.isfinite(p)], np.linspace(0.85, 0.99, 15)) if np.any(np.isfinite(p)) else [],
            ]
        )
    )
    grid = grid[grid >= 0.20]

    best_cut = 0.20
    best_score = -1.0
    best_stats = {"precision": 0.0, "recall": 0.0, "flag_share": 0.0, "flagged": 0}

    for cut in grid:
        pred = (p >= cut).astype(int)
        n_flag = int(pred.sum())
        flag_share = float(pred.mean())
        if n_flag < 5 or flag_share > 0.15:
            continue
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        if prec < 0.35:
            continue
        # Maximize F0.5 (precision-weighted) among high-precision extreme-anomaly cuts
        b2 = 0.5 ** 2
        f05 = (1.0 + b2) * prec * rec / max(b2 * prec + rec, 1e-9)
        if f05 > best_score:
            best_score = f05
            best_cut = float(cut)
            best_stats = {
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "flag_share": round(flag_share, 4),
                "flagged": n_flag,
            }

    if best_score < 0.0:
        pred = (p >= 0.20).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        best_cut = 0.20
        best_stats = {
            "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(tp + fn, 1), 4),
            "flag_share": round(float(pred.mean()), 4),
            "flagged": int(pred.sum()),
        }

    return round(best_cut, 4), best_stats


def _verify_stage1_ensemble_oof(
    zone_aug: pd.DataFrame,
    regime_obs: pd.DataFrame,
    eval_years: list[int],
    feat_cols: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify Stage-1 ensemble settings (`use_xgb`, `blend_space`, `cal_strategy`) on Purged OOF Log-Loss."""
    candidates = [
        {"name": "2way_prob_platt", "use_xgb": False, "blend_space": "prob", "cal_strategy": "platt"},
        {"name": "2way_logit_auto", "use_xgb": False, "blend_space": "logit", "cal_strategy": "auto"},
        {"name": "3way_logit_auto", "use_xgb": True, "blend_space": "logit", "cal_strategy": "auto"},
    ]
    rows: list[dict[str, Any]] = []
    best_cfg = candidates[0]
    best_score = float("inf")

    # Pre-attach fold HMM frames once so all 3 ensemble settings compare on exact same inputs
    fold_frames: dict[int, pd.DataFrame] = {}
    for yr in eval_years:
        hmm_f = CausalMarketHMM.fit(regime_obs, max_date=f"{yr - 1}-12-31")
        hmm_map = hmm_f.filter_forward_only(regime_obs)
        fold_frames[yr] = attach_hmm_features_to_frame(zone_aug, hmm_map, date_col="appr_date")

    for cand in candidates:
        p_bad = np.full(len(zone_aug), np.nan, dtype=float)
        p_sw = np.full(len(zone_aug), np.nan, dtype=float)
        for yr in eval_years:
            zf = fold_frames[yr]
            tr_m = zf["decided_year"] < yr
            va_m = zf["decided_year"] == yr
            b_bad = fit_binary_ensemble(
                zf.loc[tr_m, feat_cols],
                zf.loc[tr_m, "y_bad_entry"].to_numpy(int),
                zf.loc[va_m, feat_cols],
                seeds=(23, 42),
                n_estimators=260,
                use_xgb=bool(cand["use_xgb"]),
                blend_space=str(cand["blend_space"]),
                cal_strategy=str(cand["cal_strategy"]),
            )
            p_bad[va_m.to_numpy()] = b_bad["pred"]

            sw_tr = (
                tr_m
                & (zf["zone_outcome_known_year"] < yr)
                & (zf["y_bad_entry"] == 0)
                & (zf["sweep_obs"] == 1)
            )
            b_sw = fit_binary_ensemble(
                zf.loc[sw_tr, feat_cols],
                zf.loc[sw_tr, "y_sweep"].to_numpy(int),
                zf.loc[va_m, feat_cols],
                seeds=(23, 42),
                n_estimators=260,
                use_xgb=bool(cand["use_xgb"]),
                blend_space=str(cand["blend_space"]),
                cal_strategy=str(cand["cal_strategy"]),
            )
            p_sw[va_m.to_numpy()] = b_sw["pred"]

        ev_bad = (zone_aug["decided_year"] >= 2019) & np.isfinite(p_bad)
        ev_sw = (
            (zone_aug["decided_year"] >= 2019)
            & (zone_aug["y_bad_entry"] == 0)
            & (zone_aug["sweep_obs"] == 1)
            & np.isfinite(p_sw)
        )
        ll_bad = float(log_loss(zone_aug.loc[ev_bad, "y_bad_entry"].to_numpy(int), np.clip(p_bad[ev_bad], 1e-5, 1.0 - 1e-5), labels=[0, 1]))
        ll_sw = float(log_loss(zone_aug.loc[ev_sw, "y_sweep"].to_numpy(int), np.clip(p_sw[ev_sw], 1e-5, 1.0 - 1e-5), labels=[0, 1])) if ev_sw.sum() >= 10 else 0.70
        comb_ll = 0.50 * ll_bad + 0.50 * ll_sw
        rows.append(
            {
                "name": cand["name"],
                "use_xgb": bool(cand["use_xgb"]),
                "blend_space": str(cand["blend_space"]),
                "cal_strategy": str(cand["cal_strategy"]),
                "ll_bad": round(ll_bad, 5),
                "ll_sweep": round(ll_sw, 5),
                "combined_ll": round(comb_ll, 5),
            }
        )
        if comb_ll < best_score - 1e-6:
            best_score = comb_ll
            best_cfg = cand

    return (
        {
            "name": str(best_cfg["name"]),
            "use_xgb": bool(best_cfg["use_xgb"]),
            "blend_space": str(best_cfg["blend_space"]),
            "cal_strategy": str(best_cfg["cal_strategy"]),
        },
        rows,
    )


def run_oof_training() -> None:
    if APPROACH_PATH.is_file():
        appr = pd.read_csv(APPROACH_PATH)
    else:
        appr = build_approach_dataset()
        appr.to_csv(APPROACH_PATH, index=False)

    pre = appr[appr["decided_year"] < CUTOFF_YEAR].copy().reset_index(drop=True)
    base_feat_cols = select_a5r_feature_cols(pre)
    feat_cols = list(base_feat_cols) + [c for c in HMM_FEATURE_COLS if c not in base_feat_cols]
    print(f"[A5-R Run#5] Pre-2024 zones={len(pre)} | causal features={len(feat_cols)} (incl. 4 fold-local HMM)")

    print("[A5-R Run#5] Building daily NIFTY-100 causal regime series & simulating 16-cand grid...")
    regime_obs = build_nifty_regime_series()
    zone_aug, cand_df = simulate_counterfactual_table(pre)

    eval_years = sorted(y for y in zone_aug["decided_year"].unique() if 2019 <= y < CUTOFF_YEAR)

    # 0. Explicitly verify Stage-1 ensemble settings on Purged OOF Log-Loss (Mistake #5 fix)
    s1_ens_cfg, s1_ens_ablation = _verify_stage1_ensemble_oof(zone_aug, regime_obs, eval_years, feat_cols)
    use_xgb_s1 = bool(s1_ens_cfg["use_xgb"])
    blend_s1 = str(s1_ens_cfg["blend_space"])
    cal_s1 = str(s1_ens_cfg["cal_strategy"])
    print(f"[A5-R Run#5] Selected Stage-1 ensemble config: {s1_ens_cfg}")

    # 1. Zone-level OOF: Bad-entry skip + Sweep-risk + Sweep-survival quantiles (q75, q85, q90)
    # HMM is fitted STRICTLY fold-locally on dates <= (yr - 1)-12-31 and forward-filtered!
    oof_p_bad = np.full(len(zone_aug), np.nan, dtype=float)
    oof_p_sweep = np.full(len(zone_aug), np.nan, dtype=float)
    oof_sweep_q_raw = {q: np.full(len(zone_aug), np.nan, dtype=float) for q in SWEEP_QUANTILES}
    oof_hmm_cols = {c: np.full(len(zone_aug), np.nan, dtype=float) for c in HMM_FEATURE_COLS}

    for yr in eval_years:
        hmm_fold = CausalMarketHMM.fit(regime_obs, max_date=f"{yr - 1}-12-31")
        hmm_map = hmm_fold.filter_forward_only(regime_obs)
        z_fold = attach_hmm_features_to_frame(zone_aug, hmm_map, date_col="appr_date")

        tr_m = z_fold["decided_year"] < yr
        va_m = z_fold["decided_year"] == yr
        for c in HMM_FEATURE_COLS:
            oof_hmm_cols[c][va_m.to_numpy()] = z_fold.loc[va_m, c].to_numpy(float)

        X_tr = z_fold.loc[tr_m, feat_cols]
        X_va = z_fold.loc[va_m, feat_cols]

        b_bad = fit_binary_ensemble(
            X_tr,
            z_fold.loc[tr_m, "y_bad_entry"].to_numpy(int),
            X_va,
            use_xgb=use_xgb_s1,
            blend_space=blend_s1,
            cal_strategy=cal_s1,
        )
        oof_p_bad[va_m.to_numpy()] = b_bad["pred"]

        sw_tr = (
            tr_m
            & (z_fold["zone_outcome_known_year"] < yr)
            & (z_fold["y_bad_entry"] == 0)
            & (z_fold["sweep_obs"] == 1)
        )
        b_sw = fit_binary_ensemble(
            z_fold.loc[sw_tr, feat_cols],
            z_fold.loc[sw_tr, "y_sweep"].to_numpy(int),
            X_va,
            use_xgb=use_xgb_s1,
            blend_space=blend_s1,
            cal_strategy=cal_s1,
        )
        oof_p_sweep[va_m.to_numpy()] = b_sw["pred"]

        q_mats = []
        for q in SWEEP_QUANTILES:
            bq = fit_quantile_ensemble(
                z_fold.loc[sw_tr, feat_cols],
                z_fold.loc[sw_tr, "sweep_depth_atr2h"].to_numpy(float),
                alpha=q,
                X_va=X_va,
                use_xgb=use_xgb_s1,
            )
            q_mats.append(bq["pred"])
        sorted_q = np.sort(np.column_stack(q_mats), axis=1)
        for idx_q, q in enumerate(SWEEP_QUANTILES):
            oof_sweep_q_raw[q][va_m.to_numpy()] = sorted_q[:, idx_q]

    for c in HMM_FEATURE_COLS:
        zone_aug[c] = oof_hmm_cols[c]

    prior_q = {0.75: 0.45, 0.85: 0.65, 0.90: 0.85}
    med_p_sw = 0.45
    med_q85 = prior_q[0.85]
    zone_aug["a5r_p_bad"] = oof_p_bad
    zone_aug["a5r_p_sweep"] = np.where(np.isfinite(oof_p_sweep), oof_p_sweep, med_p_sw)
    for q in SWEEP_QUANTILES:
        col = f"a5r_q{int(round(q * 100))}_sweep_atr_raw"
        zone_aug[col] = np.where(np.isfinite(oof_sweep_q_raw[q]), oof_sweep_q_raw[q], prior_q[q])

    # Run #5 Fix #6: Full-Sample 5-Fold Inner-CV Split-Conformalized Quantile Regression (CQR)
    # Strictly on purged <= 2023 sweep rows (80% fold size ~= 100% holdout_bundle size -> eliminates
    # Run #4's +0.2006 early-fold inflation that drove Holdout q85 coverage to 90.0%!).
    hmm_pre2024 = CausalMarketHMM.fit(regime_obs, max_date="2023-12-31")
    hmm_map_pre2024 = hmm_pre2024.filter_forward_only(regime_obs)
    z_pre_cqr = attach_hmm_features_to_frame(zone_aug, hmm_map_pre2024, date_col="appr_date")
    sw_cqr_mask = (
        (z_pre_cqr["decided_year"] < CUTOFF_YEAR)
        & (z_pre_cqr["zone_outcome_known_year"] <= CUTOFF_YEAR - 1)
        & (z_pre_cqr["y_bad_entry"] == 0)
        & (z_pre_cqr["sweep_obs"] == 1)
    )
    sw_cqr_df = z_pre_cqr.loc[sw_cqr_mask].reset_index(drop=True)
    print(f"[A5-R Run#5] Calibrating Sweep CQR via 5-fold inner CV on purged <=2023 rows (n={len(sw_cqr_df)})...")

    def _fit_pred_sweep_q(X_f_tr, y_f_tr, alpha_q, X_f_va, sw_f_tr):
        bq = fit_quantile_ensemble(
            X_f_tr,
            y_f_tr,
            alpha=alpha_q,
            X_va=X_f_va,
            seeds=(23, 42),
            n_estimators=320,
            sample_weight=sw_f_tr,
            use_xgb=use_xgb_s1,
            clip_lo=0.0,
            clip_hi=2.5,
        )
        return bq["pred"]

    cqr_sweep_cfg, cqr_sweep_diag = fit_inner_cv_cqr_offsets(
        X_cal=sw_cqr_df[feat_cols],
        y_cal=sw_cqr_df["sweep_depth_atr2h"].to_numpy(float),
        quantiles=SWEEP_QUANTILES,
        fit_predict_quantile_fn=_fit_pred_sweep_q,
        vol_scale=sw_cqr_df["vol_ratio_2h"].to_numpy(float),
        n_splits=5,
        lo=0.0,
        hi=2.5,
    )
    q_all_raw = {q: zone_aug[f"a5r_q{int(round(q * 100))}_sweep_atr_raw"].to_numpy(float) for q in SWEEP_QUANTILES}
    q_all_cqr = apply_cqr_offsets(
        q_all_raw,
        SWEEP_QUANTILES,
        cqr_sweep_cfg,
        vol_scale=zone_aug["vol_ratio_2h"].to_numpy(float),
        lo=0.0,
        hi=2.5,
    )
    for q in SWEEP_QUANTILES:
        zone_aug[f"a5r_q{int(round(q * 100))}_sweep_atr"] = q_all_cqr[q]

    # 2. Candidate-level Joint EV Models (fold-local HMM, strictly purged & zone-grouped)
    ev_feat_cols = select_ev_feature_cols(feat_cols)
    base_for_merge = [c for c in ev_feat_cols if c in zone_aug.columns and c not in cand_df.columns and c not in HMM_FEATURE_COLS]
    cand_full = cand_df.merge(
        zone_aug[base_for_merge + ["appr_date"]],
        left_on="zone_idx",
        right_index=True,
        how="left",
    )
    ev_feat_cols = [c for c in ev_feat_cols if (c in cand_full.columns or c in HMM_FEATURE_COLS)]
    print(f"[A5-R Run#5] Candidate EV stacked rows={len(cand_full)} | EV features={len(ev_feat_cols)}")

    oof_p_fill = np.full(len(cand_full), np.nan, dtype=float)
    oof_p_win = np.full(len(cand_full), np.nan, dtype=float)
    oof_p_sh = np.full(len(cand_full), np.nan, dtype=float)

    for yr in eval_years:
        hmm_fold = CausalMarketHMM.fit(regime_obs, max_date=f"{yr - 1}-12-31")
        hmm_map = hmm_fold.filter_forward_only(regime_obs)
        cf_fold = attach_hmm_features_to_frame(cand_full, hmm_map, date_col="appr_date")

        tr_all = (
            (cf_fold["decided_year"] < yr)
            & (cf_fold["cand_outcome_known_year"] < yr)
            & (cf_fold["y_bad_entry"] == 0)
        )
        va_all = cf_fold["decided_year"] == yr

        bf = fit_binary_ensemble(
            cf_fold.loc[tr_all, ev_feat_cols],
            cf_fold.loc[tr_all, "cand_filled"].to_numpy(int),
            cf_fold.loc[va_all, ev_feat_cols],
            seeds=(23, 42),
            n_estimators=300,
            groups=cf_fold.loc[tr_all, "zone_idx"].to_numpy(),
            use_xgb=use_xgb_s1,
            blend_space=blend_s1,
            cal_strategy=cal_s1,
        )
        oof_p_fill[va_all.to_numpy()] = bf["pred"]

        tr_fil = tr_all & (cf_fold["cand_filled"] == 1)
        bw = fit_binary_ensemble(
            cf_fold.loc[tr_fil, ev_feat_cols],
            cf_fold.loc[tr_fil, "cand_y_bounce"].to_numpy(int),
            cf_fold.loc[va_all, ev_feat_cols],
            seeds=(23, 42),
            n_estimators=350,
            groups=cf_fold.loc[tr_fil, "zone_idx"].to_numpy(),
            use_xgb=use_xgb_s1,
            blend_space=blend_s1,
            cal_strategy=cal_s1,
        )
        oof_p_win[va_all.to_numpy()] = bw["pred"]

        bsh = fit_binary_ensemble(
            cf_fold.loc[tr_fil, ev_feat_cols],
            cf_fold.loc[tr_fil, "cand_stop_hunted"].to_numpy(int),
            cf_fold.loc[va_all, ev_feat_cols],
            seeds=(23, 42),
            n_estimators=280,
            groups=cf_fold.loc[tr_fil, "zone_idx"].to_numpy(),
            use_xgb=use_xgb_s1,
            blend_space=blend_s1,
            cal_strategy=cal_s1,
        )
        oof_p_sh[va_all.to_numpy()] = bsh["pred"]

    cand_full["pred_p_fill"] = oof_p_fill
    cand_full["pred_p_win"] = oof_p_win
    cand_full["pred_p_sh"] = oof_p_sh

    # 3. Head-to-head OOF policy competition with Stage-1 Stability Guardrail
    eval_mask = zone_aug["decided_year"] >= 2019
    zone_eval = zone_aug.loc[eval_mask].copy()
    cand_eval = cand_full[cand_full["decided_year"] >= 2019].copy()

    def _obj_score(m: dict[str, float]) -> float:
        penalty = (
            max(0.0, m["manual_won_model_lost"] - 0.12) * 1.20
            + max(0.0, 0.66 - m["fill_rate"]) * 1.00
            + max(0.0, m["stop_hunt_rate"] - 0.22) * 0.60
        )
        return float(m["net_r_filled"] + 0.35 * m["live_net_r"] + 0.25 * m["win_rate"] - penalty)

    ml_results = []
    for allow_scale in (False, True):
        for k_floor in (0.55, 0.70):
            for rr_floor in (1.00, 1.25, 1.50):
                for sh_pen in (0.15, 0.35):
                    for ev_mode in ("live_ev", "fill_ev"):
                        pol = {
                            "policy_type": "ml_ev",
                            "allow_scale": allow_scale,
                            "k_floor": k_floor,
                            "rr_floor": rr_floor,
                            "sh_penalty": sh_pen,
                            "slip_atr": 0.30,
                            "ev_mode": ev_mode,
                        }
                        chosen = select_a5r_candidates(cand_eval, zone_eval, pol)
                        m = _eval_choice_metrics(chosen, zone_eval)
                        ml_results.append({**pol, "obj": _obj_score(m), **m})

    struct_results = []
    for base_k in (0.65, 0.70, 0.80):
        for vol_slope in (0.25, 0.40):
            for wick_cut in (0.15, 99.0):
                for allow_scale in (False, True):
                    if wick_cut >= 90.0 and allow_scale:
                        continue
                    pol = {
                        "policy_type": "struct_adaptive",
                        "base_k": base_k,
                        "vol_slope": vol_slope,
                        "wick_cut": wick_cut,
                        "allow_scale": allow_scale,
                    }
                    chosen = select_a5r_candidates(cand_eval, zone_eval, pol)
                    m = _eval_choice_metrics(chosen, zone_eval)
                    struct_results.append({**pol, "obj": _obj_score(m), **m})

    ml_df = pd.DataFrame(ml_results).sort_values("obj", ascending=False)
    st_df = pd.DataFrame(struct_results).sort_values("obj", ascending=False)
    best_ml_cfg = ml_df.iloc[0].to_dict()
    best_st_cfg = st_df.iloc[0].to_dict()

    # Stage-1 Stability Guardrail (Run #4 Pillar A1): ML challenger must STRICTLY beat struct_adaptive
    # on objective, fill_rate, AND win_rate while maintaining YouWon->ModelLost < 8.0%
    # (protects Run #3's 5/5 RELIANCE audit and 6.3% YouWon->ModelLost breakthrough).
    st_uoc = st_df[st_df["wick_cut"] >= 90.0]
    if not st_uoc.empty:
        best_uoc_st = st_uoc.iloc[0].to_dict()
        if float(best_st_cfg["obj"]) <= float(best_uoc_st["obj"]) + 0.015:
            best_st_cfg = best_uoc_st

    ml_strictly_better = (
        float(best_ml_cfg["obj"]) > float(best_st_cfg["obj"]) + 0.02
        and float(best_ml_cfg["fill_rate"]) > float(best_st_cfg["fill_rate"]) + 0.005
        and float(best_ml_cfg["win_rate"]) >= float(best_st_cfg["win_rate"])
        and float(best_ml_cfg["manual_won_model_lost"]) < 0.08
    )
    best_cfg = best_ml_cfg if ml_strictly_better else best_st_cfg

    def _clean_pol_dict(d: dict) -> dict:
        if d["policy_type"] == "struct_adaptive":
            return {
                "policy_type": "struct_adaptive",
                "base_k": float(d["base_k"]),
                "vol_slope": float(d["vol_slope"]),
                "wick_cut": float(d["wick_cut"]),
                "allow_scale": bool(d["allow_scale"]),
            }
        return {
            "policy_type": "ml_ev",
            "allow_scale": bool(d["allow_scale"]),
            "k_floor": float(d["k_floor"]),
            "rr_floor": float(d["rr_floor"]),
            "sh_penalty": float(d["sh_penalty"]),
            "slip_atr": float(d["slip_atr"]),
            "ev_mode": str(d["ev_mode"]),
        }

    sel_pol_clean = _clean_pol_dict(best_cfg)
    ml_pol_clean = _clean_pol_dict(best_ml_cfg)
    st_pol_clean = _clean_pol_dict(best_st_cfg)

    chosen_best = select_a5r_candidates(cand_eval, zone_eval, sel_pol_clean)
    fixed_ref = cand_eval[
        (cand_eval["entry_mode"] == "uoc_high") & (np.isclose(cand_eval["stop_k_atr"], 0.70))
    ].set_index("zone_idx")
    fixed_m = _eval_choice_metrics(fixed_ref, zone_eval)

    median_risk_datr = float(chosen_best.loc[chosen_best["cand_filled"] == 1, "cand_risk_datr"].median())
    if not np.isfinite(median_risk_datr) or median_risk_datr <= 0:
        median_risk_datr = 0.524815

    bad_cut, bad_cut_stats = _tune_bad_entry_cutoff(
        zone_eval["a5r_p_bad"].to_numpy(float),
        zone_eval["y_bad_entry"].to_numpy(int),
    )

    out = zone_eval.copy()
    out["a5r_skip_pred"] = (out["a5r_p_bad"] >= bad_cut).astype(int)
    join_cols = [
        "cand_name",
        "entry_mode",
        "stop_k_atr",
        "entry",
        "entry_leg2",
        "eff_entry",
        "stop",
        "target",
        "target_runner",
        "target_capped_by",
        "swing_tucked",
        "buf_atr2h",
        "buf_datr",
        "cand_risk_datr",
        "cand_rr",
        "cand_runner_rr",
        "pred_p_fill",
        "pred_p_win",
        "pred_p_sh",
        "pred_exp_r_fill",
        "pred_ev_score",
        "cand_filled",
        "cand_leg2_filled",
        "cand_fill_index",
        "cand_resolve_index",
        "cand_outcome_known_year",
        "cand_same_bar",
        "cand_close_le_stop",
        "cand_outcome",
        "cand_y_bounce",
        "cand_net_r",
        "cand_stop_hunted",
        "cand_expiry_reason",
    ]
    chosen_renamed = chosen_best[join_cols].rename(
        columns={
            "cand_name": "a5r_cand_name",
            "entry_mode": "a5r_entry_mode",
            "stop_k_atr": "a5r_stop_k_atr",
            "entry": "a5r_entry",
            "entry_leg2": "a5r_entry_leg2",
            "eff_entry": "a5r_eff_entry",
            "stop": "a5r_stop",
            "target": "a5r_target",
            "target_runner": "a5r_target_runner",
            "target_capped_by": "a5r_target_capped_by",
            "swing_tucked": "a5r_swing_tucked",
            "buf_atr2h": "a5r_buf_atr2h",
            "buf_datr": "a5r_buf_datr",
            "cand_risk_datr": "a5r_risk_datr",
            "cand_rr": "a5r_rr",
            "cand_runner_rr": "a5r_runner_rr",
            "pred_p_fill": "a5r_pred_p_fill",
            "pred_p_win": "a5r_pred_p_win",
            "pred_p_sh": "a5r_pred_p_sh",
            "pred_exp_r_fill": "a5r_pred_exp_r",
            "pred_ev_score": "a5r_pred_ev",
            "cand_filled": "a5r_filled",
            "cand_leg2_filled": "a5r_leg2_filled",
            "cand_fill_index": "a5r_fill_index",
            "cand_resolve_index": "a5r_resolve_index",
            "cand_outcome_known_year": "a5r_outcome_known_year",
            "cand_same_bar": "a5r_same_bar",
            "cand_close_le_stop": "a5r_close_le_stop",
            "cand_outcome": "a5r_outcome",
            "cand_y_bounce": "a5r_y_bounce",
            "cand_net_r": "a5r_net_r",
            "cand_stop_hunted": "a5r_stop_hunted",
            "cand_expiry_reason": "a5r_expiry_reason",
        }
    )
    out = out.join(chosen_renamed, how="inner")
    out["a5r_size_mult"] = np.clip(median_risk_datr / np.maximum(out["a5r_risk_datr"], 0.05), 0.35, 2.00)
    out.to_csv(OUT_OOF, index=False)

    # Honest trials recorded in Stage 1: 2 policy families (`struct_adaptive` vs `ml_ev`) + 3 ensemble configs = 5
    n_trials_a5r = int(2 + len(s1_ens_ablation))
    n_grid_evals_a5r = int(len(ml_results) + len(struct_results))
    config = {
        "max_age_bars": MAX_AGE_BARS,
        "entry_modes": list(ENTRY_MODES),
        "stop_atr_k_grid": list(STOP_ATR_K_GRID),
        "bad_entry_cutoff": bad_cut,
        "bad_entry_cutoff_stats": bad_cut_stats,
        "stage1_ensemble_cfg": s1_ens_cfg,
        "stage1_ensemble_ablation": s1_ens_ablation,
        "selected_policy": sel_pol_clean,
        "best_ml_ev_policy": ml_pol_clean,
        "best_struct_policy": st_pol_clean,
        "median_risk_datr": round(median_risk_datr, 6),
        "a5r_feature_cols": feat_cols,
        "ev_feature_cols": ev_feat_cols,
        "sweep_quantiles": list(SWEEP_QUANTILES),
        "cqr_sweep_cfg": cqr_sweep_cfg,
        "cqr_sweep_diag": cqr_sweep_diag,
        "med_p_sweep_fallback": round(med_p_sw, 6),
        "med_q85_sweep_fallback": round(med_q85, 6),
        "use_hmm_a5r": True,
        "n_trials_a5r": n_trials_a5r,
        "n_grid_evals_a5r": n_grid_evals_a5r,
    }
    OUT_CONFIG.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Metrics for report
    y_bad = zone_eval["y_bad_entry"].to_numpy(int)
    p_bad = zone_eval["a5r_p_bad"].to_numpy(float)
    bad_auc = roc_auc_score(y_bad, p_bad) if len(np.unique(y_bad)) > 1 else 0.5
    bad_pr = average_precision_score(y_bad, p_bad) if len(np.unique(y_bad)) > 1 else 0.0

    sw_eval = zone_eval[(zone_eval["y_bad_entry"] == 0) & (zone_eval["sweep_obs"] == 1)]
    sw_auc = roc_auc_score(sw_eval["y_sweep"].to_numpy(int), sw_eval["a5r_p_sweep"].to_numpy(float)) if len(sw_eval) > 5 and sw_eval["y_sweep"].nunique() > 1 else 0.5
    sw_brier = brier_score_loss(sw_eval["y_sweep"].to_numpy(int), sw_eval["a5r_p_sweep"].to_numpy(float)) if len(sw_eval) > 0 else 0.25
    cov75_raw = float((sw_eval["sweep_depth_atr2h"] <= sw_eval["a5r_q75_sweep_atr_raw"]).mean()) if len(sw_eval) else 0.0
    cov85_raw = float((sw_eval["sweep_depth_atr2h"] <= sw_eval["a5r_q85_sweep_atr_raw"]).mean()) if len(sw_eval) else 0.0
    cov90_raw = float((sw_eval["sweep_depth_atr2h"] <= sw_eval["a5r_q90_sweep_atr_raw"]).mean()) if len(sw_eval) else 0.0
    cov75_cqr = float((sw_eval["sweep_depth_atr2h"] <= sw_eval["a5r_q75_sweep_atr"]).mean()) if len(sw_eval) else 0.0
    cov85_cqr = float((sw_eval["sweep_depth_atr2h"] <= sw_eval["a5r_q85_sweep_atr"]).mean()) if len(sw_eval) else 0.0
    cov90_cqr = float((sw_eval["sweep_depth_atr2h"] <= sw_eval["a5r_q90_sweep_atr"]).mean()) if len(sw_eval) else 0.0

    cand_non_bad = cand_eval[cand_eval["y_bad_entry"] == 0]
    cand_fil = cand_non_bad[cand_non_bad["cand_filled"] == 1]
    fill_auc = roc_auc_score(cand_non_bad["cand_filled"], cand_non_bad["pred_p_fill"]) if len(cand_non_bad) > 5 and cand_non_bad["cand_filled"].nunique() > 1 else 0.5
    win_auc = roc_auc_score(cand_fil["cand_y_bounce"], cand_fil["pred_p_win"]) if len(cand_fil) > 5 and cand_fil["cand_y_bounce"].nunique() > 1 else 0.5
    sh_auc = roc_auc_score(cand_fil["cand_stop_hunted"], cand_fil["pred_p_sh"]) if len(cand_fil) > 5 and cand_fil["cand_stop_hunted"].nunique() > 1 else 0.5

    hindsight = audit_label_hindsight(zone_eval[zone_eval["y_bad_entry"] == 0])
    man_nb = zone_eval[zone_eval["y_bad_entry"] == 0]
    man_fil = man_nb[man_nb["manual_sim_filled"] == 1]

    lines = [
        f"Phase 2 (A5-R Run #5 — Locked Guardrail + Inner-CV CQR + High-Precision Veto) OOF Report (2019-2023) | zones={len(zone_eval)}",
        f"Causal features: zone+approach={len(feat_cols)} | candidate EV={len(ev_feat_cols)} | MAX_AGE_BARS={MAX_AGE_BARS}",
        "",
        "=== 0. Stage-1 Ensemble Purged OOF Verification (Mistake #5 Fix) ===",
    ]
    for erow in s1_ens_ablation:
        tag = " <-- SELECTED" if erow["name"] == s1_ens_cfg["name"] else ""
        lines.append(
            f"  {erow['name']:18s} | BadLL={erow['ll_bad']:.5f} | SweepLL={erow['ll_sweep']:.5f} | Combined={erow['combined_ll']:.5f}{tag}"
        )

    lines += [
        "",
        "=== 1. Bad-Entry Skip Classifier (High-Precision Extreme Anomaly Veto, OOF 2019-2023) ===",
        f"  Pos={int(y_bad.sum())}/{len(y_bad)} ({y_bad.mean()*100:.2f}%) | AUC={bad_auc:.4f} | PR-AUC={bad_pr:.4f} | cut={bad_cut:.4f} (prec={bad_cut_stats['precision']*100:.1f}%, rec={bad_cut_stats['recall']*100:.1f}%, flagged={bad_cut_stats['flagged']})",
        "",
        "=== 2. Sweep-Risk & Full-Sample 5-Fold Inner-CV CQR (Purged OOF 2019-2023) ===",
        f"  Sweep-Risk P(dip < true_zone_low): n={len(sw_eval)} base={sw_eval['y_sweep'].mean() if len(sw_eval) else 0:.3f} | AUC={sw_auc:.4f} | Brier={sw_brier:.4f}",
        f"  Inner-CV Calib (n={cqr_sweep_diag.get('n_cal', 0)}) Raw Cov: {cqr_sweep_diag.get('raw_inner_cv_cov')} -> CQR Cov: {cqr_sweep_diag.get('cqr_inner_cv_cov')}",
        f"  Expanding OOF Raw Coverage : q75={cov75_raw*100:.1f}% | q85={cov85_raw*100:.1f}% | q90={cov90_raw*100:.1f}%",
        f"  Expanding OOF CQR Coverage : q75={cov75_cqr*100:.1f}% | q85={cov85_cqr*100:.1f}% | q90={cov90_cqr*100:.1f}% | mode={cqr_sweep_cfg['mode']} offsets={cqr_sweep_cfg['offsets']}",
        "  Year-by-Year Sweep q85 Coverage (Raw -> Inner-CV CQR):",
    ]
    for yr in eval_years:
        sy = sw_eval[sw_eval["decided_year"] == yr]
        if len(sy) > 0:
            r85 = float((sy["sweep_depth_atr2h"] <= sy["a5r_q85_sweep_atr_raw"]).mean()) * 100.0
            c85 = float((sy["sweep_depth_atr2h"] <= sy["a5r_q85_sweep_atr"]).mean()) * 100.0
            lines.append(f"    {int(yr)} (n={len(sy):3d}): Raw q85={r85:5.1f}% -> CQR q85={c85:5.1f}%")

    lines += [
        "",
        "=== 3. Counterfactual Candidate EV Models (Purged OOF 2019-2023, 16 candidates/zone) ===",
        f"  P(fill | cand) AUC={fill_auc:.4f} | P(win | fill, cand) AUC={win_auc:.4f} | P(stop_hunt | fill, cand) AUC={sh_auc:.4f}",
        f"  Frozen OOF WINNER       : {sel_pol_clean}",
        f"  Best ML Live-EV Policy  : {ml_pol_clean}",
        f"  Best Struct Adaptive    : {st_pol_clean}",
        "",
        "=== 4. Outcome-Based OOF Benchmark (ALL Unfiltered Non-Bad Zones, cost=0.10R) ===",
        f"  Manual (ref, incl. hindsight): fill={man_nb['manual_sim_filled'].mean()*100:5.1f}% | win={man_fil['manual_sim_win'].mean()*100:5.1f}% | NetExpR(fill)={man_fil['manual_sim_net_r'].mean():+.3f}",
        f"  Fixed Causal (uoc_hi,0.70ATR): fill={fixed_m['fill_rate']*100:5.1f}% | win={fixed_m['win_rate']*100:5.1f}% | NetExpR(fill)={fixed_m['net_r_filled']:+.3f} | LiveR={fixed_m['live_net_r']:+.3f} | SH={fixed_m['stop_hunt_rate']*100:4.1f}% | YouWon->Lost={fixed_m['manual_won_model_lost']*100:4.1f}%",
        f"  Best Struct Adaptive (0-ML)  : fill={best_st_cfg['fill_rate']*100:5.1f}% | win={best_st_cfg['win_rate']*100:5.1f}% | NetExpR(fill)={best_st_cfg['net_r_filled']:+.3f} | LiveR={best_st_cfg['live_net_r']:+.3f} | SH={best_st_cfg['stop_hunt_rate']*100:4.1f}% | YouWon->Lost={best_st_cfg['manual_won_model_lost']*100:4.1f}%",
        f"  Best ML Live-EV              : fill={best_ml_cfg['fill_rate']*100:5.1f}% | win={best_ml_cfg['win_rate']*100:5.1f}% | NetExpR(fill)={best_ml_cfg['net_r_filled']:+.3f} | LiveR={best_ml_cfg['live_net_r']:+.3f} | SH={best_ml_cfg['stop_hunt_rate']*100:4.1f}% | YouWon->Lost={best_ml_cfg['manual_won_model_lost']*100:4.1f}%",
        f"  A5-R LOCKED WINNER           : fill={best_cfg['fill_rate']*100:5.1f}% | win={best_cfg['win_rate']*100:5.1f}% | NetExpR(fill)={best_cfg['net_r_filled']:+.3f} | LiveR={best_cfg['live_net_r']:+.3f} | SH={best_cfg['stop_hunt_rate']*100:4.1f}% | YouWon->Lost={best_cfg['manual_won_model_lost']*100:4.1f}%",
        f"  Selected Entry Mode Mix      : {out['a5r_entry_mode'].value_counts().to_dict()}",
        f"  Selected Stop k*ATR2h Mix    : {out['a5r_stop_k_atr'].value_counts().sort_index().to_dict()}",
        f"  Target Cap Breakdown         : {out['a5r_target_capped_by'].value_counts().to_dict()}",
        f"  Swing-Low Tucked Share       : {out['a5r_swing_tucked'].mean()*100:.1f}%",
        "",
        "=== 5. One-Tick Label Hindsight Audit (Pre-2024 Manual Winners) ===",
        f"  n={hindsight.get('n_winners',0)} | depth_r>0.90: {hindsight.get('pct_depth_gt_90',0):.1f}% | <=0.05 INR: {hindsight.get('pct_gap_le_005_inr',0):.1f}% | <=0.10 INR: {hindsight.get('pct_gap_le_010_inr',0):.1f}%",
    ]
    report_text = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    run_oof_training()
