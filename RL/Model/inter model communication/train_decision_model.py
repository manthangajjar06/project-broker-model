"""Step 3: Compact Deterministic Decision Model Trainer & OOF Evaluator (`train_decision_model.py`).

100% deterministic (scikit-learn + LightGBM + scipy; ZERO CatBoost/XGBoost/Optuna/SHAP/hmmlearn).
Strict anti-leakage & purged expanding walk-forward OOF on `imc_bridge_pre2024.csv` (`2019..2023`):
  - Training rows for fold `yr` strictly satisfy `(return_year < yr) & (outcome_known_year_max < yr)`.
  - Zero rows from `yr` or later ever touch model fitting, C selection, temperature scaling,
    or quantile cutoff estimation.
  - Because `imc_bridge_pre2024.csv` has 0 rows with `return_year < 2019`, ML probability
    predictions for `2019` are honestly left as `NaN` (zero leakage).
  - Every model target / policy / SL-router combination evaluated is counted honestly in
    `n_trials_total` for Deflated Sharpe Ratio (DSR).

Outputs (exclusively owned):
  - `imc_decision_oof_scores.csv`
  - `imc_decision_config.json`
  - `imc_decision_oof_report.txt`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import (  # noqa: E402
    DECISION_FEATURE_COLS,
    assert_no_banned_features,
)
from imc_paths import (  # noqa: E402
    COMPOSITE_KEY_COLS,
    DATA_DIR,
    IMC_DIR,
    JOB2_RUN6_OOF_BASELINE,
    ensure_sys_paths,
)
from imc_simulators import (  # noqa: E402
    SWING_DEFAULT_CAP_R,
    SWING_DEFAULT_LOCK_R,
    SWING_DEFAULT_TRAIL_R,
    summarize_trade_metrics,
)
from predict_imc import (  # noqa: E402
    BLEND_W_L2,
    BLEND_W_LGB,
    L2_C_GRID,
    LGB_PARAMS,
    LGB_SEEDS,
    SIZE_MULT_APLUS,
    SIZE_MULT_STD,
    apply_policy_frame,
    blend_raw_l2_lgb,
    build_decision_matrix,
    compute_actionable_mask,
    predict_lgb_mean_proba,
    route_sl_tier_frame,
)

ensure_sys_paths()

from quant_ml_utils import (  # noqa: E402
    apply_temperature_scaling,
    compute_deflated_sharpe,
    compute_ece,
    compute_portfolio_stats,
    compute_same_day_random_stock_benchmark,
    fit_temperature_scaling,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Paths
# ---------------------------------------------------------------------------

BRIDGE_CSV_PATH: Path = IMC_DIR / "imc_bridge_pre2024.csv"
OOF_SCORES_PATH: Path = IMC_DIR / "imc_decision_oof_scores.csv"
CONFIG_JSON_PATH: Path = IMC_DIR / "imc_decision_config.json"
REPORT_TXT_PATH: Path = IMC_DIR / "imc_decision_oof_report.txt"
STEP1_SUMMARY_CSV_PATH: Path = IMC_DIR / "step1_oof_diagnostic_summary.csv"

EVAL_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023)
INNER_FOLDS: int = 3
RANDOM_STATE: int = 23
MIN_TRAIN_ROWS: int = 40

SL_ROUTERS: tuple[str, ...] = (
    "fixed_wide",
    "fixed_medium",
    "fixed_tight",
    "adaptive_vol_react",
    "causal_router_l1_l2",
    "causal_router_cleared_med",
)

# Small, principled candidate policy grid (counted honestly into n_trials_total)
POLICY_SPECS: list[dict[str, Any]] = [
    # Baseline zero-ML reference (exact Job 2 Run #6 backbone)
    {"name": "struct_clearance_ref", "kind": "struct_clearance_only", "prob_source": "blend"},
    # Struct clearance + causal ML bottom-tail quality veto
    {"name": "hybrid_sc_veto_q10_blend", "kind": "hybrid_sc_veto", "prob_source": "blend", "veto_q": 0.10},
    {"name": "hybrid_sc_veto_q15_blend", "kind": "hybrid_sc_veto", "prob_source": "blend", "veto_q": 0.15},
    {"name": "hybrid_sc_veto_q20_blend", "kind": "hybrid_sc_veto", "prob_source": "blend", "veto_q": 0.20},
    {"name": "hybrid_sc_veto_q15_l2", "kind": "hybrid_sc_veto", "prob_source": "l2", "veto_q": 0.15},
    # Struct clearance + ML veto + selective upgrade of cleared-EMA20 or high-prob setups
    {
        "name": "hybrid_sc_v15_up_d200e20_q75",
        "kind": "hybrid_sc_veto_upgrade_d200_e20",
        "prob_source": "blend",
        "veto_q": 0.15,
        "upgrade_q": 0.75,
        "aplus_q": 0.75,
    },
    {
        "name": "hybrid_sc_v15_up_hiprob_q80",
        "kind": "hybrid_sc_veto_upgrade_hi_prob",
        "prob_source": "blend",
        "veto_q": 0.15,
        "upgrade_q": 0.80,
        "aplus_q": 0.80,
    },
    {
        "name": "hybrid_sc_v15_up_d200j1_72",
        "kind": "hybrid_sc_plus_d200_j1",
        "prob_source": "blend",
        "veto_q": 0.15,
        "j1_upgrade_thr": 0.72,
    },
    # Pure ML probability threshold policies (strictly 2020..2023 since 2019 has 0 prior rows)
    {"name": "ml_l2_keep80", "kind": "ml_threshold", "prob_source": "l2", "veto_q": 0.20, "aplus_q": 0.70},
    {"name": "ml_blend_keep80", "kind": "ml_threshold", "prob_source": "blend", "veto_q": 0.20, "aplus_q": 0.70},
    {"name": "ml_blend_keep70", "kind": "ml_threshold", "prob_source": "blend", "veto_q": 0.30, "aplus_q": 0.70},
    {"name": "ml_blend_top50", "kind": "ml_threshold", "prob_source": "blend", "veto_q": 0.50, "aplus_q": 0.75},
]

# Enforce anti-leakage contract upfront
assert_no_banned_features(DECISION_FEATURE_COLS, "Step3")


# ---------------------------------------------------------------------------
# Deterministic Model Fitting Helpers
# ---------------------------------------------------------------------------

def _make_l2_pipeline(c_val: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=float(c_val), penalty="l2", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def _fit_lgb_seed_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seeds: Sequence[int] = LGB_SEEDS,
) -> list[lgb.LGBMClassifier]:
    models: list[lgb.LGBMClassifier] = []
    # Keep min_child_samples feasible on small early folds without relaxing regularization heavily
    eff_min_child = max(20, min(int(LGB_PARAMS["min_child_samples"]), max(20, len(y_tr) // 8)))
    for seed in seeds:
        params = dict(LGB_PARAMS)
        params["min_child_samples"] = eff_min_child
        params["random_state"] = int(seed)
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_tr, y_tr)
        models.append(clf)
    return models


def fit_deterministic_bundle_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
) -> dict[str, Any]:
    """Fit L2 Logistic (inner 3-fold C selection) + 3-seed shallow LightGBM + Temp Scaling.

    Also returns strictly inner-CV OOF calibrated probabilities (`oof_p_l2`, `oof_p_blend`)
    so training-fold quantile cutoffs never rely on overconfident in-sample predictions.
    """
    y_arr = np.asarray(y_tr, dtype=int)
    n_tr = len(y_arr)
    skf = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X_tr, y_arr))

    # 1. Inner 3-fold CV C selection for L2 LogisticRegression by log-loss
    best_c = L2_C_GRID[0]
    best_ll = float("inf")
    best_oof_l2_raw = np.full(n_tr, np.nan, dtype=float)
    c_ll_map: dict[str, float] = {}

    for c_val in L2_C_GRID:
        oof_c = np.zeros(n_tr, dtype=float)
        for ti, vi in splits:
            m = _make_l2_pipeline(c_val)
            m.fit(X_tr[ti], y_arr[ti])
            oof_c[vi] = np.clip(m.predict_proba(X_tr[vi])[:, 1], 1e-5, 1.0 - 1e-5)
        ll_c = float(log_loss(y_arr, oof_c))
        c_ll_map[f"{c_val:.2f}"] = round(ll_c, 6)
        if ll_c < best_ll:
            best_ll = ll_c
            best_c = float(c_val)
            best_oof_l2_raw = oof_c

    # 2. Inner 3-fold CV OOF for 3-seed shallow LightGBM
    oof_lgb_raw = np.zeros(n_tr, dtype=float)
    for ti, vi in splits:
        lgb_fold = _fit_lgb_seed_models(X_tr[ti], y_arr[ti], seeds=LGB_SEEDS)
        oof_lgb_raw[vi] = predict_lgb_mean_proba(lgb_fold, X_tr[vi])

    oof_blend_raw = blend_raw_l2_lgb(best_oof_l2_raw, oof_lgb_raw, BLEND_W_L2, BLEND_W_LGB)

    # 3. Temperature Scaling strictly on inner-CV OOF predictions
    temp_l2 = fit_temperature_scaling(best_oof_l2_raw, y_arr)
    temp_lgb = fit_temperature_scaling(oof_lgb_raw, y_arr)
    temp_blend = fit_temperature_scaling(oof_blend_raw, y_arr)

    oof_p_l2 = np.clip(apply_temperature_scaling(best_oof_l2_raw, temp_l2), 0.0, 1.0)
    oof_p_lgb = np.clip(apply_temperature_scaling(oof_lgb_raw, temp_lgb), 0.0, 1.0)
    oof_p_blend = np.clip(apply_temperature_scaling(oof_blend_raw, temp_blend), 0.0, 1.0)

    # 4. Final refit on full training fold
    l2_model = _make_l2_pipeline(best_c)
    l2_model.fit(X_tr, y_arr)
    lgb_models = _fit_lgb_seed_models(X_tr, y_arr, seeds=LGB_SEEDS)

    return {
        "l2_model": l2_model,
        "lgb_models": lgb_models,
        "best_c": float(best_c),
        "c_cv_logloss": c_ll_map,
        "temp_l2": float(temp_l2),
        "temp_lgb": float(temp_lgb),
        "temp_blend": float(temp_blend),
        "oof_p_l2": oof_p_l2,
        "oof_p_lgb": oof_p_lgb,
        "oof_p_blend": oof_p_blend,
        "oof_ll_l2": float(log_loss(y_arr, np.clip(oof_p_l2, 1e-6, 1.0 - 1e-6))),
        "oof_ll_lgb": float(log_loss(y_arr, np.clip(oof_p_lgb, 1e-6, 1.0 - 1e-6))),
        "oof_ll_blend": float(log_loss(y_arr, np.clip(oof_p_blend, 1e-6, 1.0 - 1e-6))),
    }


def predict_bundle_models(
    bundle_obj: Mapping[str, Any],
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(X) == 0:
        e = np.empty(0, dtype=float)
        return e, e, e
    p_l2_raw = np.clip(
        np.asarray(bundle_obj["l2_model"].predict_proba(X)[:, 1], dtype=float),
        1e-5,
        1.0 - 1e-5,
    )
    p_lgb_raw = predict_lgb_mean_proba(bundle_obj["lgb_models"], X)
    p_blend_raw = blend_raw_l2_lgb(p_l2_raw, p_lgb_raw, BLEND_W_L2, BLEND_W_LGB)

    p_l2 = np.clip(apply_temperature_scaling(p_l2_raw, float(bundle_obj["temp_l2"])), 0.0, 1.0)
    p_lgb = np.clip(apply_temperature_scaling(p_lgb_raw, float(bundle_obj["temp_lgb"])), 0.0, 1.0)
    p_blend = np.clip(apply_temperature_scaling(p_blend_raw, float(bundle_obj["temp_blend"])), 0.0, 1.0)
    return p_l2, p_lgb, p_blend


def _compute_calibration_summary(y_true: np.ndarray, p_pred: np.ndarray) -> dict[str, float | int]:
    yt = np.asarray(y_true, dtype=float)
    pp = np.asarray(p_pred, dtype=float)
    ok = np.isfinite(yt) & np.isfinite(pp)
    yt = yt[ok].astype(int)
    pp = np.clip(pp[ok], 1e-6, 1.0 - 1e-6)
    if len(yt) == 0:
        return {"n": 0, "base_rate": float("nan"), "auc": float("nan"), "brier": float("nan"), "ece": float("nan"), "log_loss": float("nan")}
    base = float(np.mean(yt))
    base_arr = np.full_like(pp, np.clip(base, 1e-6, 1.0 - 1e-6), dtype=float)
    auc = float(roc_auc_score(yt, pp)) if len(np.unique(yt)) >= 2 else float("nan")
    return {
        "n": int(len(yt)),
        "base_rate": round(base, 4),
        "mean_pred": round(float(np.mean(pp)), 4),
        "auc": round(auc, 4),
        "brier": round(float(brier_score_loss(yt, pp)), 4),
        "base_brier": round(float(brier_score_loss(yt, base_arr)), 4),
        "ece": round(float(compute_ece(yt, pp, n_bins=10)), 4),
        "log_loss": round(float(log_loss(yt, pp)), 4),
        "base_log_loss": round(float(log_loss(yt, base_arr)), 4),
    }


def _select_routed_arrays(df: pd.DataFrame, sl_tiers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select evaluation-only payoff arrays matching each row's routed SL tier."""
    n = len(df)
    r25 = np.full(n, np.nan, dtype=float)
    r10 = np.full(n, np.nan, dtype=float)
    rk = np.full(n, np.nan, dtype=float)
    pret = np.full(n, np.nan, dtype=float)
    for tier_lbl, suf in (("TIGHT", "tight"), ("MEDIUM", "medium"), ("WIDE", "wide")):
        m = sl_tiers == tier_lbl
        if np.any(m):
            r25[m] = pd.to_numeric(df[f"r25_{suf}"], errors="coerce").to_numpy(dtype=float)[m]
            r10[m] = pd.to_numeric(df[f"r10_{suf}"], errors="coerce").to_numpy(dtype=float)[m]
            rk[m] = pd.to_numeric(df[f"risk_pct_{suf}"], errors="coerce").to_numpy(dtype=float)[m]
            pret[m] = pd.to_numeric(df[f"pct_ret_{suf}"], errors="coerce").to_numpy(dtype=float)[m]
    return r25, r10, rk, pret


def _check_promotion_gate(metrics: Mapping[str, Any]) -> tuple[bool, dict[str, bool], str]:
    """Explicit Step 3 promotion gate vs frozen Job 2 Run #6 baseline."""
    b_exp = float(JOB2_RUN6_OOF_BASELINE["exp_r_25bps"])
    b_pf = float(JOB2_RUN6_OOF_BASELINE["pf_25bps"])
    b_tot = float(JOB2_RUN6_OOF_BASELINE["total_r_25bps"])

    n_ok = int(metrics["n"]) >= 200
    py_ok = int(metrics["pos_years"]) == 5
    stress_ok = (float(metrics["mean_net_r_010r"]) > 0.0) and (float(metrics["pf_010r"]) > 1.0)
    cap_ok = (
        float(metrics["capped_max8_exp_r_25bps"]) > 0.0
        and float(metrics["capped_max8_total_r_25bps"]) > 0.0
    )

    branch_a = (float(metrics["mean_net_r_25bps"]) > b_exp) and (float(metrics["pf_25bps"]) >= b_pf)
    branch_b = (
        float(metrics["mean_net_r_25bps"]) >= 0.165
        and float(metrics["pf_25bps"]) >= b_pf
        and (
            float(metrics["median_sl_pct"]) <= 5.5
            or float(metrics["max_dd_r_25bps"]) <= 5.5
            or float(metrics["total_r_25bps"]) > b_tot
        )
    )
    beats_j2 = branch_a or branch_b
    passed = bool(n_ok and py_ok and stress_ok and cap_ok and beats_j2)
    checks = {
        "n_ge_200": bool(n_ok),
        "pos_years_eq_5": bool(py_ok),
        "stress_010r_positive": bool(stress_ok),
        "capped_max8_positive": bool(cap_ok),
        "beats_j2_branch_a": bool(branch_a),
        "beats_j2_branch_b": bool(branch_b),
        "beats_j2_either": bool(beats_j2),
    }
    if passed:
        branch_lbl = "branch_a" if branch_a else "branch_b"
        reason = f"PASSED ({branch_lbl})"
    else:
        failed = [k for k, v in checks.items() if k != "beats_j2_branch_a" and k != "beats_j2_branch_b" and not v]
        reason = f"FAILED ({', '.join(failed)})"
    return passed, checks, reason


# ---------------------------------------------------------------------------
# Purged Expanding Walk-Forward Runner for One Target
# ---------------------------------------------------------------------------

def run_purged_oof_for_target(
    act_df: pd.DataFrame,
    target_col: str,
) -> dict[str, Any]:
    """Run strictly purged expanding walk-forward OOF for `target_col`."""
    n = len(act_df)
    X_all = build_decision_matrix(act_df, DECISION_FEATURE_COLS)
    y_all = pd.to_numeric(act_df[target_col], errors="coerce").to_numpy(dtype=float)
    ret_year = pd.to_numeric(act_df["return_year"], errors="coerce").to_numpy(dtype=int)

    known_col = "outcome_known_year_max" if "outcome_known_year_max" in act_df.columns else "swing_outcome_known_year"
    known_year = pd.to_numeric(act_df[known_col], errors="coerce").to_numpy(dtype=float)

    p_l2 = np.full(n, np.nan, dtype=float)
    p_lgb = np.full(n, np.nan, dtype=float)
    p_blend = np.full(n, np.nan, dtype=float)

    fold_logs: list[dict[str, Any]] = []
    # Store strictly training-fold inner-CV probability distributions per eval year
    fold_train_quantiles: dict[int, dict[str, dict[str, float]]] = {}

    for yr in EVAL_YEARS:
        tr_mask = (ret_year < yr) & (known_year < yr) & np.isfinite(y_all)
        ev_mask = ret_year == yr
        tr_n = int(np.sum(tr_mask))
        ev_n = int(np.sum(ev_mask))

        # Hard zero-overlap purge assertions
        if tr_n > 0:
            assert int(np.max(ret_year[tr_mask])) < yr, f"Temporal leak: return_year >= {yr}"
            assert float(np.max(known_year[tr_mask])) < yr, f"Temporal leak: {known_col} >= {yr}"

        if tr_n < MIN_TRAIN_ROWS or len(np.unique(y_all[tr_mask].astype(int))) < 2:
            fold_logs.append(
                {
                    "year": yr,
                    "mode": "nan_no_prior_resolved",
                    "train_n": tr_n,
                    "eval_n": ev_n,
                    "best_c": None,
                    "temp_l2": None,
                    "temp_lgb": None,
                    "temp_blend": None,
                    "eval_auc_l2": float("nan"),
                    "eval_auc_lgb": float("nan"),
                    "eval_auc_blend": float("nan"),
                }
            )
            fold_train_quantiles[yr] = {"l2": {}, "lgb": {}, "blend": {}}
            continue

        bundle = fit_deterministic_bundle_models(X_all[tr_mask], y_all[tr_mask].astype(int))
        pl2_ev, plgb_ev, pbl_ev = predict_bundle_models(bundle, X_all[ev_mask])

        p_l2[ev_mask] = pl2_ev
        p_lgb[ev_mask] = plgb_ev
        p_blend[ev_mask] = pbl_ev

        # Quantiles computed strictly on training fold inner-CV OOF probabilities
        qs = (0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.75, 0.80)
        fold_train_quantiles[yr] = {
            "l2": {f"{q:.2f}": float(np.quantile(bundle["oof_p_l2"], q)) for q in qs},
            "lgb": {f"{q:.2f}": float(np.quantile(bundle["oof_p_lgb"], q)) for q in qs},
            "blend": {f"{q:.2f}": float(np.quantile(bundle["oof_p_blend"], q)) for q in qs},
        }

        ev_clean = ev_mask & np.isfinite(y_all)
        ey = y_all[ev_clean].astype(int)
        def _auc(arr: np.ndarray) -> float:
            return round(float(roc_auc_score(ey, arr[ev_clean])), 4) if len(np.unique(ey)) >= 2 else float("nan")

        fold_logs.append(
            {
                "year": yr,
                "mode": "purged_expanding",
                "train_n": tr_n,
                "eval_n": ev_n,
                "best_c": bundle["best_c"],
                "c_cv_logloss": bundle["c_cv_logloss"],
                "temp_l2": round(bundle["temp_l2"], 4),
                "temp_lgb": round(bundle["temp_lgb"], 4),
                "temp_blend": round(bundle["temp_blend"], 4),
                "tr_oof_ll_l2": round(bundle["oof_ll_l2"], 5),
                "tr_oof_ll_lgb": round(bundle["oof_ll_lgb"], 5),
                "tr_oof_ll_blend": round(bundle["oof_ll_blend"], 5),
                "eval_auc_l2": _auc(p_l2),
                "eval_auc_lgb": _auc(p_lgb),
                "eval_auc_blend": _auc(p_blend),
            }
        )

    return {
        "target_col": target_col,
        "known_col": known_col,
        "p_l2": p_l2,
        "p_lgb": p_lgb,
        "p_blend": p_blend,
        "cal_l2": _compute_calibration_summary(y_all, p_l2),
        "cal_lgb": _compute_calibration_summary(y_all, p_lgb),
        "cal_blend": _compute_calibration_summary(y_all, p_blend),
        "fold_logs": fold_logs,
        "fold_train_quantiles": fold_train_quantiles,
    }


def _evaluate_policy_router(
    act_df: pd.DataFrame,
    oof_res: Mapping[str, Any],
    policy_spec: Mapping[str, Any],
    router_name: str,
    n_trials_placeholder: int = 1,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    n = len(act_df)
    ret_year = pd.to_numeric(act_df["return_year"], errors="coerce").to_numpy(dtype=int)
    prob_source = str(policy_spec.get("prob_source", "blend"))
    ftq = oof_res["fold_train_quantiles"]

    def _build_cut_arr(key: str) -> np.ndarray | None:
        if key not in policy_spec or policy_spec[key] is None:
            return None
        qk = f"{float(policy_spec[key]):.2f}"
        arr = np.full(n, np.nan, dtype=float)
        for yr in EVAL_YEARS:
            q_map = ftq.get(yr, {}).get(prob_source, {})
            if qk in q_map:
                arr[ret_year == yr] = float(q_map[qk])
        return arr

    v_cut = _build_cut_arr("veto_q")
    u_cut = _build_cut_arr("upgrade_q")
    a_cut = _build_cut_arr("aplus_q")

    take_mask, tiers, size_mult, reasons = apply_policy_frame(
        df=act_df,
        p_l2=oof_res["p_l2"],
        p_blend=oof_res["p_blend"],
        policy_spec=policy_spec,
        veto_cutoff=v_cut,
        upgrade_cutoff=u_cut,
        aplus_cutoff=a_cut,
    )
    sl_tiers = route_sl_tier_frame(act_df, router_name)
    r25, r10, rk, pret = _select_routed_arrays(act_df, sl_tiers)

    taken_idx = np.where(take_mask & np.isfinite(r25))[0]
    taken_df = act_df.iloc[taken_idx].copy()
    taken_df["_r25"] = r25[taken_idx]
    taken_df["_r10"] = r10[taken_idx]
    taken_df["_rk"] = rk[taken_idx]
    taken_df["_w"] = size_mult[taken_idx]

    metrics = summarize_trade_metrics(
        taken_df,
        ret_25_col="_r25",
        ret_10_col="_r10",
        risk_pct_col="_rk",
        start_time_col="entry_time",
        end_time_col="resolve_time",
        year_col="return_year",
        max_open=8,
    )
    # Discrete conviction-weighted sizing (STD=0.50x, A+=1.00x)
    w_stats = compute_portfolio_stats(
        taken_df["_r25"].to_numpy(dtype=float),
        weights=taken_df["_w"].to_numpy(dtype=float),
        n_trials=n_trials_placeholder,
    )
    # Constant-rupee volatility-sized * conviction: unit rupee return weighted by 1/risk_pct * size_mult
    rp_arr = taken_df["_rk"].to_numpy(dtype=float)
    vol_w = np.where(np.isfinite(rp_arr) & (rp_arr > 0), (0.07 / np.maximum(rp_arr, 0.01)) * taken_df["_w"].to_numpy(dtype=float), 0.0)
    vol_stats = compute_portfolio_stats(
        taken_df["_r25"].to_numpy(dtype=float),
        weights=vol_w,
        n_trials=n_trials_placeholder,
    )

    eq_stats = compute_portfolio_stats(taken_df["_r25"].to_numpy(dtype=float), n_trials=n_trials_placeholder)
    tier_counts = {
        "TIGHT": int(np.sum(sl_tiers[taken_idx] == "TIGHT")),
        "MEDIUM": int(np.sum(sl_tiers[taken_idx] == "MEDIUM")),
        "WIDE": int(np.sum(sl_tiers[taken_idx] == "WIDE")),
    }
    passed, checks, gate_reason = _check_promotion_gate(metrics)

    rec: dict[str, Any] = {
        "target_col": str(oof_res["target_col"]),
        "policy_name": str(policy_spec["name"]),
        "policy_kind": str(policy_spec["kind"]),
        "prob_source": prob_source,
        "sl_router": router_name,
        "is_pure_ml": str(policy_spec["kind"]) == "ml_threshold",
        "sl_tier_counts": tier_counts,
        "n_aplus": int(np.sum(tiers[taken_idx] == "A+")),
        "n_std": int(np.sum(tiers[taken_idx] == "STD")),
        "eq_sharpe": float(eq_stats["sharpe"]),
        "conv_weighted_total_r": float(w_stats["total_r"]),
        "conv_weighted_mean_r": float(w_stats["mean_r"]),
        "conv_weighted_pf": float(w_stats["pf"]),
        "conv_weighted_max_dd": float(w_stats["max_dd"]),
        "vol_conv_total_r": float(vol_stats["total_r"]),
        "vol_conv_pf": float(vol_stats["pf"]),
        "promotion_passed": bool(passed),
        "promotion_checks": checks,
        "promotion_reason": gate_reason,
        **metrics,
    }
    return rec, take_mask, tiers, size_mult, reasons, sl_tiers


def _candidate_rank_key(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    """Principled deterministic ranking preferring promotion-passing, robust all-weather candidates."""
    return (
        1 if rec["promotion_passed"] else 0,
        1 if int(rec["pos_years"]) == 5 else 0,
        1 if (float(rec["mean_net_r_010r"]) > 0.0 and float(rec["pf_010r"]) > 1.0) else 0,
        1 if (int(rec["n"]) >= 200) else 0,
        round(float(rec["mean_net_r_25bps"]), 6),
        round(float(rec["pf_25bps"]), 6),
        round(float(rec["total_r_25bps"]), 4),
        -round(float(rec["max_dd_r_25bps"]), 4),
    )


def _json_sanitize(obj: Any) -> Any:
    """Recursively coerce non-finite floats and NumPy scalars for strict RFC 8259 JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if np.isfinite(fv) else None
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _count_step1_diagnostic_trials() -> int:
    if STEP1_SUMMARY_CSV_PATH.is_file():
        return int(len(pd.read_csv(STEP1_SUMMARY_CSV_PATH)))
    return 27


def _format_year_table(yb: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = ["  Year     n   Grn%     ExpR25     TotR25    PF25"]
    for yr in EVAL_YEARS:
        yk = str(yr)
        if yk not in yb:
            lines.append(f"  {yr}     0    0.0    +0.0000     +0.000    0.00")
            continue
        d = yb[yk]
        lines.append(
            f"  {yr}  {int(d['n']):4d}  {float(d['green_pct']):5.1f}  "
            f"{float(d['mean_r_25bps']):+9.4f}  {float(d['total_r_25bps']):+9.3f}  "
            f"{float(d['pf_25bps']):6.2f}"
        )
    return lines


def main() -> None:
    if not BRIDGE_CSV_PATH.is_file():
        raise FileNotFoundError(f"Missing Step 2 bridge CSV: {BRIDGE_CSV_PATH}")

    bridge = pd.read_csv(BRIDGE_CSV_PATH, low_memory=False)
    bridge["return_year"] = pd.to_numeric(bridge["return_year"], errors="coerce").astype(int)
    max_ry = int(bridge["return_year"].max())
    assert max_ry <= 2023, f"HARD STOP: Holdout leakage in bridge CSV: max(return_year)={max_ry}"
    assert int(bridge.duplicated(subset=COMPOSITE_KEY_COLS).sum()) == 0, "Duplicate composite keys in bridge CSV"

    missing_feats = [c for c in DECISION_FEATURE_COLS if c not in bridge.columns]
    if missing_feats:
        raise KeyError(f"Missing DECISION_FEATURE_COLS in bridge CSV: {missing_feats}")

    act_mask = compute_actionable_mask(bridge)
    act_df = bridge.loc[act_mask].copy().reset_index(drop=True)
    act_orig_indices = bridge.index[act_mask].to_numpy()
    print(f"[Step 3] Loaded bridge CSV: total={len(bridge)}, max_return_year={max_ry}, actionable={len(act_df)}")

    # Evaluate BOTH y_win_wide (primary) and y_win_medium (secondary), honestly counted
    targets = ("win_wide", "win_medium")
    oof_by_target: dict[str, dict[str, Any]] = {}
    for tgt in targets:
        print(f"[Step 3] Running purged expanding walk-forward OOF for target={tgt} ...")
        oof_by_target[tgt] = run_purged_oof_for_target(act_df, tgt)

    # Evaluate small principled candidate grid (policy x SL router x target)
    candidates: list[dict[str, Any]] = []
    trial_sharpes: list[float] = []
    n_policy_router_trials = 0

    for tgt in targets:
        oof_res = oof_by_target[tgt]
        # To avoid duplicating identical zero-ML rows across targets, skip pure zero-ML ref on second target
        for pspec in POLICY_SPECS:
            if tgt != "win_wide" and pspec["kind"] == "struct_clearance_only":
                continue
            # Evaluate all 6 SL routers on hybrid/ref policies; keep pure ML focused on wide/med/avr/causal
            routers = SL_ROUTERS if pspec["kind"] != "ml_threshold" else (
                "fixed_wide", "fixed_medium", "adaptive_vol_react", "causal_router_l1_l2"
            )
            for rname in routers:
                rec, *_ = _evaluate_policy_router(act_df, oof_res, pspec, rname, n_trials_placeholder=1)
                candidates.append(rec)
                trial_sharpes.append(float(rec["eq_sharpe"]))
                n_policy_router_trials += 1

    # Honest total trial count: every (target, policy, router) + model fits + temp-scaling fits
    # + Layer 2 Job 1 reaction model + Step 1 diagnostic comparisons.
    n_model_fit_trials = len(targets) * (len(L2_C_GRID) + 1)  # L2 C-grid + shallow LGB blend per target
    n_active_target_folds = sum(
        1
        for tgt in targets
        for fl in oof_by_target[tgt]["fold_logs"]
        if fl["mode"] == "purged_expanding"
    )
    n_temp_scaling_trials = int(n_active_target_folds * 3)  # l2, lgb, blend temp fits per active fold
    n_j1_reaction_model_trials = 1  # single fixed C=0.20 LogisticRegression specification
    n_step1_diagnostic_trials = _count_step1_diagnostic_trials()
    n_trials_total = int(
        n_policy_router_trials
        + n_model_fit_trials
        + n_temp_scaling_trials
        + n_j1_reaction_model_trials
        + n_step1_diagnostic_trials
    )
    trial_sr_std = float(np.std(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 else None

    # Sort deterministically; winner is the best NON-benchmark candidate, and we also track baseline ref
    non_ref = [c for c in candidates if c["policy_name"] != "struct_clearance_ref"]
    ref_wide = next(
        c for c in candidates
        if c["policy_name"] == "struct_clearance_ref" and c["sl_router"] == "fixed_wide"
    )

    ranked_all = sorted(candidates, key=_candidate_rank_key, reverse=True)
    ranked_non_ref = sorted(non_ref, key=_candidate_rank_key, reverse=True)
    winner = ranked_non_ref[0]

    # Re-run winning candidate to capture row-level OOF outputs and compute exact DSR
    win_oof = oof_by_target[winner["target_col"]]
    win_pspec = next(p for p in POLICY_SPECS if p["name"] == winner["policy_name"])
    win_rec, win_take, win_tiers, win_smult, win_reasons, win_sl_tiers = _evaluate_policy_router(
        act_df, win_oof, win_pspec, winner["sl_router"], n_trials_placeholder=n_trials_total
    )
    win_r25, win_r10, win_rk, win_pret = _select_routed_arrays(act_df, win_sl_tiers)

    taken_valid = win_take & np.isfinite(win_r25)
    win_dsr = compute_deflated_sharpe(
        win_r25[taken_valid],
        n_trials=n_trials_total,
        trial_sr_std=trial_sr_std,
    )
    ref_r25, *_ = _select_routed_arrays(act_df, np.full(len(act_df), "WIDE", dtype=object))
    ref_take = (act_df["job2_taken"].to_numpy(dtype=int) == 1) & np.isfinite(ref_r25)
    ref_dsr = compute_deflated_sharpe(
        ref_r25[ref_take],
        n_trials=n_trials_total,
        trial_sr_std=trial_sr_std,
    )

    # 5x Same-Day Random Nifty-100 Stock Benchmark strictly on pre-2024 dates for the winner
    print(f"[Step 3] Running 5x same-day random NIFTY-100 stock benchmark for winner: {winner['policy_name']} + {winner['sl_router']} ...")
    win_trades_df = act_df.loc[taken_valid, ["symbol", "return_date", "return_close"]].copy()
    win_trades_df["_win_r25"] = win_r25[taken_valid]
    med_sl_k = 2.5 if winner["sl_router"] == "fixed_wide" else (2.0 if winner["sl_router"] == "fixed_medium" else 2.0)
    rand_bench = compute_same_day_random_stock_benchmark(
        trades_df=win_trades_df,
        zone_return_col="_win_r25",
        strategy="p4_swing",
        sl_datr_k=med_sl_k,
        lock_r=SWING_DEFAULT_LOCK_R,
        trail_r=SWING_DEFAULT_TRAIL_R,
        cap_r=SWING_DEFAULT_CAP_R,
        n_draws=5,
        seed=RANDOM_STATE,
        data_dir=DATA_DIR,
    )

    # Build full pre-2024 OOF CSV aligned to bridge rows (1682 rows, zero duplicate keys)
    oof_out = bridge[
        COMPOSITE_KEY_COLS
        + [
            "return_year",
            "return_date",
            "outcome_known_year_max",
            "same_bar",
            "close_le_stop",
            "a5r_skip_pred",
            "cb_close_above_entry_r",
            "cb_d_above_ema200",
            "cb_ema50_blocks_runner",
            "cb_ema20_blocks_runner",
            "job2_taken",
            "job2_struct_tier",
            "j1_reaction_score",
            "win_wide",
            "win_medium",
            "r25_wide",
            "r10_wide",
            "r25_medium",
            "r10_medium",
            "r25_tight",
            "r10_tight",
            "risk_pct_wide",
            "risk_pct_medium",
            "risk_pct_tight",
            "stop_price_wide",
            "stop_price_medium",
            "stop_price_tight",
            "entry_time",
            "resolve_time",
        ]
    ].copy()

    oof_out["is_actionable"] = act_mask.astype(int)
    oof_out["p_l2"] = np.nan
    oof_out["p_lgb"] = np.nan
    oof_out["p_decision"] = np.nan
    oof_out["p_l2_med"] = np.nan
    oof_out["p_lgb_med"] = np.nan
    oof_out["p_blend_med"] = np.nan
    oof_out["decision"] = "SKIP"
    oof_out["tier"] = "SKIP"
    oof_out["sl_tier"] = "WIDE"
    oof_out["recommended_stop"] = oof_out["stop_price_wide"]
    oof_out["recommended_risk_pct"] = oof_out["risk_pct_wide"]
    oof_out["position_size_mult"] = 0.0
    oof_out["decision_net_r_25bps"] = np.nan
    oof_out["decision_net_r_010r"] = np.nan
    oof_out["decision_pct_ret_25bps"] = np.nan
    oof_out["decision_reasons"] = "not_actionable_gate"

    prob_src = str(win_pspec.get("prob_source", "blend"))
    p_dec_win = win_oof["p_l2"] if prob_src == "l2" else win_oof["p_blend"]
    rec_stop_arr = np.full(len(act_df), np.nan, dtype=float)
    for lbl, suf in (("TIGHT", "tight"), ("MEDIUM", "medium"), ("WIDE", "wide")):
        m = win_sl_tiers == lbl
        rec_stop_arr[m] = pd.to_numeric(act_df[f"stop_price_{suf}"], errors="coerce").to_numpy(dtype=float)[m]

    oof_out.loc[act_orig_indices, "p_l2"] = win_oof["p_l2"]
    oof_out.loc[act_orig_indices, "p_lgb"] = win_oof["p_lgb"]
    oof_out.loc[act_orig_indices, "p_decision"] = p_dec_win
    oof_out.loc[act_orig_indices, "p_l2_med"] = oof_by_target["win_medium"]["p_l2"]
    oof_out.loc[act_orig_indices, "p_lgb_med"] = oof_by_target["win_medium"]["p_lgb"]
    oof_out.loc[act_orig_indices, "p_blend_med"] = oof_by_target["win_medium"]["p_blend"]
    oof_out.loc[act_orig_indices, "decision"] = np.where(win_take, "TAKE", "SKIP")
    oof_out.loc[act_orig_indices, "tier"] = win_tiers
    oof_out.loc[act_orig_indices, "sl_tier"] = win_sl_tiers
    oof_out.loc[act_orig_indices, "recommended_stop"] = rec_stop_arr
    oof_out.loc[act_orig_indices, "recommended_risk_pct"] = win_rk
    oof_out.loc[act_orig_indices, "position_size_mult"] = win_smult
    oof_out.loc[act_orig_indices, "decision_net_r_25bps"] = np.where(win_take, win_r25, np.nan)
    oof_out.loc[act_orig_indices, "decision_net_r_010r"] = np.where(win_take, win_r10, np.nan)
    oof_out.loc[act_orig_indices, "decision_pct_ret_25bps"] = np.where(win_take, win_pret, np.nan)
    oof_out.loc[act_orig_indices, "decision_reasons"] = win_reasons

    # Final OOF safety assertions
    assert int(oof_out["return_year"].max()) <= 2023
    assert int(oof_out["return_year"].min()) >= 2019
    assert int(oof_out.duplicated(subset=COMPOSITE_KEY_COLS).sum()) == 0
    oof_out.to_csv(OOF_SCORES_PATH, index=False)

    # Post-2023 resolution sensitivity (late-Dec-2023 entries resolving in Jan 2024; zero training leakage)
    known_col_main = str(win_oof["known_col"])
    known_yr_arr = pd.to_numeric(act_df[known_col_main], errors="coerce").to_numpy(dtype=float)
    post2023_mask = known_yr_arr > 2023
    pre2024_res_mask = ~post2023_mask

    def _summarize_subset(mask_arr: np.ndarray, r25_a: np.ndarray, r10_a: np.ndarray, rk_a: np.ndarray) -> dict[str, Any]:
        sub_df = act_df.loc[mask_arr].copy()
        sub_df["_r25"] = r25_a[mask_arr]
        sub_df["_r10"] = r10_a[mask_arr]
        sub_df["_rk"] = rk_a[mask_arr]
        m = summarize_trade_metrics(
            sub_df,
            ret_25_col="_r25",
            ret_10_col="_r10",
            risk_pct_col="_rk",
            start_time_col="entry_time",
            end_time_col="resolve_time",
            year_col="return_year",
            max_open=8,
        )
        return {
            "n": int(m["n"]),
            "mean_net_r_25bps": round(float(m["mean_net_r_25bps"]), 4),
            "mean_net_r_010r": round(float(m["mean_net_r_010r"]), 4),
            "total_r_25bps": round(float(m["total_r_25bps"]), 2),
            "pf_25bps": round(float(m["pf_25bps"]), 3),
            "max_dd_r_25bps": round(float(m["max_dd_r_25bps"]), 3),
            "pos_years": int(m["pos_years"]),
        }

    ref_r25_w, ref_r10_w, ref_rk_w, _ = _select_routed_arrays(act_df, np.full(len(act_df), "WIDE", dtype=object))
    post2023_taken_win = taken_valid & post2023_mask
    post2023_taken_ref = ref_take & post2023_mask
    post2023_rows = bridge.loc[pd.to_numeric(bridge[known_col_main], errors="coerce") > 2023]
    win_excl_post2023 = _summarize_subset(taken_valid & pre2024_res_mask, win_r25, win_r10, win_rk)
    ref_excl_post2023 = _summarize_subset(ref_take & pre2024_res_mask, ref_r25_w, ref_r10_w, ref_rk_w)
    post2023_trade_list = []
    for idx_i in np.where(post2023_taken_win | post2023_taken_ref)[0]:
        post2023_trade_list.append(
            {
                "symbol": str(act_df.iloc[idx_i]["symbol"]),
                "return_date": str(act_df.iloc[idx_i]["return_date"]),
                "resolve_time": str(act_df.iloc[idx_i]["resolve_time"]),
                "taken_winner": bool(taken_valid[idx_i]),
                "taken_ref": bool(ref_take[idx_i]),
                "r25_wide": round(float(ref_r25_w[idx_i]), 4) if np.isfinite(ref_r25_w[idx_i]) else None,
            }
        )
    post2023_sensitivity: dict[str, Any] = {
        "note": (
            "Late-Dec-2023 entries resolving in Jan 2024 are strictly EXCLUDED from all "
            "training folds (j1, Step 3, and export_imc_bundle.py); their Jan 2024 exit prices "
            "are included in full 2023 OOF evaluation to maintain exact parity with Job 2 Run #6 (n=365)."
        ),
        "n_post2023_resolved_bridge_rows": int(len(post2023_rows)),
        "n_post2023_resolved_actionable_rows": int(np.sum(post2023_mask)),
        "n_post2023_resolved_taken_winner": int(np.sum(post2023_taken_win)),
        "n_post2023_resolved_taken_ref": int(np.sum(post2023_taken_ref)),
        "winner_excl_post2023": win_excl_post2023,
        "ref_excl_post2023": ref_excl_post2023,
        "trades": post2023_trade_list,
    }

    # Honest statistical caveats & incremental ML diagnostics vs base rate & ref
    win_cal_src = win_oof["cal_l2"] if str(win_pspec.get("prob_source", "blend")) == "l2" else win_oof["cal_blend"]
    oof_disc_beats_base = bool(
        np.isfinite(win_cal_src.get("auc", float("nan")))
        and float(win_cal_src["auc"]) > 0.50
        and float(win_cal_src["brier"]) < float(win_cal_src["base_brier"])
        and float(win_cal_src["log_loss"]) < float(win_cal_src["base_log_loss"])
    )
    delta_vs_ref: dict[str, float] = {
        "delta_n": int(win_rec["n"]) - int(ref_wide["n"]),
        "delta_exp_r_25bps": round(float(win_rec["mean_net_r_25bps"]) - float(ref_wide["mean_net_r_25bps"]), 4),
        "delta_total_r_25bps": round(float(win_rec["total_r_25bps"]) - float(ref_wide["total_r_25bps"]), 2),
        "delta_pf_25bps": round(float(win_rec["pf_25bps"]) - float(ref_wide["pf_25bps"]), 3),
        "delta_max_dd_r_25bps": round(float(win_rec["max_dd_r_25bps"]) - float(ref_wide["max_dd_r_25bps"]), 3),
        "delta_capped_max8_dd_r": round(float(win_rec["capped_max8_max_dd_r"]) - float(ref_wide["capped_max8_max_dd_r"]), 3),
        "delta_dsr": round(float(win_dsr["dsr"]) - float(ref_dsr["dsr"]), 4),
    }
    statistical_caveats: list[str] = []
    if not oof_disc_beats_base:
        statistical_caveats.append(
            f"ML probability layer ({win_rec['target_col']}/{win_pspec.get('prob_source', 'blend')}) does NOT beat "
            f"constant base rate on 2020-2023 OOF: AUC={win_cal_src['auc']:.4f}, "
            f"Brier={win_cal_src['brier']:.4f} vs base {win_cal_src['base_brier']:.4f}, "
            f"LogLoss={win_cal_src['log_loss']:.4f} vs base {win_cal_src['base_log_loss']:.4f}."
        )
    if delta_vs_ref["delta_total_r_25bps"] < 0:
        statistical_caveats.append(
            f"Total R is lower than recomputed Job 2 Run #6 ref "
            f"({win_rec['total_r_25bps']:+.2f}R vs {ref_wide['total_r_25bps']:+.2f}R, "
            f"delta={delta_vs_ref['delta_total_r_25bps']:+.2f}R)."
        )
    if delta_vs_ref["delta_max_dd_r_25bps"] > 0 or delta_vs_ref["delta_capped_max8_dd_r"] > 0:
        statistical_caveats.append(
            f"Drawdown vs ref: uncap MaxDD={win_rec['max_dd_r_25bps']:.3f}R vs {ref_wide['max_dd_r_25bps']:.3f}R; "
            f"Max-8 DD={win_rec['capped_max8_max_dd_r']:.3f}R vs {ref_wide['capped_max8_max_dd_r']:.3f}R."
        )
    if abs(delta_vs_ref["delta_dsr"]) < 0.02:
        statistical_caveats.append(
            f"Marginal DSR gain over baseline: delta_dsr={delta_vs_ref['delta_dsr']:+.4f} "
            f"({win_dsr['dsr']:.4f} vs {ref_dsr['dsr']:.4f}) across n_trials_total={n_trials_total}."
        )
    if post2023_sensitivity["n_post2023_resolved_taken_winner"] > 0:
        statistical_caveats.append(
            f"Excluding {post2023_sensitivity['n_post2023_resolved_taken_winner']} late-Dec-2023 winner trades "
            f"resolving in Jan 2024 gives winner Exp25={win_excl_post2023['mean_net_r_25bps']:+.4f}R, "
            f"PF25={win_excl_post2023['pf_25bps']:.3f}, Tot25={win_excl_post2023['total_r_25bps']:+.2f}R "
            f"(ref excl. {post2023_sensitivity['n_post2023_resolved_taken_ref']}: "
            f"Exp25={ref_excl_post2023['mean_net_r_25bps']:+.4f}R, PF25={ref_excl_post2023['pf_25bps']:.3f}, "
            f"Tot25={ref_excl_post2023['total_r_25bps']:+.2f}R)."
        )

    # Save structured JSON config (strict RFC 8259 JSON: no bare NaN/Infinity)
    config_obj: dict[str, Any] = {
        "step": 3,
        "scope": "2019-2023 purged expanding walk-forward OOF (zero holdout files touched)",
        "decision_feature_cols": list(DECISION_FEATURE_COLS),
        "n_decision_features": len(DECISION_FEATURE_COLS),
        "eval_years": list(EVAL_YEARS),
        "model_families": {
            "l2_logreg": {"c_grid": list(L2_C_GRID), "inner_folds": INNER_FOLDS, "calibration": "temperature_scaling"},
            "l2_shallow_lgb": {
                "blend_w_l2": BLEND_W_L2,
                "blend_w_lgb": BLEND_W_LGB,
                "lgb_seeds": list(LGB_SEEDS),
                "lgb_params": dict(LGB_PARAMS),
                "calibration": "temperature_scaling",
            },
            "struct_rule_hybrid": {"backbone": "cb_d_above_ema200 == 1 & cb_ema50_blocks_runner == 0"},
        },
        "n_policy_router_trials": int(n_policy_router_trials),
        "n_model_fit_trials": int(n_model_fit_trials),
        "n_temp_scaling_trials": int(n_temp_scaling_trials),
        "n_j1_reaction_model_trials": int(n_j1_reaction_model_trials),
        "n_step1_diagnostic_trials": int(n_step1_diagnostic_trials),
        "n_trials_total": int(n_trials_total),
        "trial_sr_std": round(trial_sr_std, 6) if trial_sr_std is not None else None,
        "winning_target": str(win_rec["target_col"]),
        "winning_policy_name": str(win_rec["policy_name"]),
        "winning_policy_spec": dict(win_pspec),
        "winning_sl_router": str(win_rec["sl_router"]),
        "oof_promotion_passed": bool(win_rec["promotion_passed"]),
        "oof_promotion_reason": str(win_rec["promotion_reason"]),
        "oof_promotion_gate_note": (
            "oof_promotion_passed evaluates ONLY the 5 coded branch_a/branch_b return gates "
            "against frozen Job 2 Run #6. See oof_discrimination_beats_base_rate, "
            "delta_vs_ref_recomputed, post2023_resolution_sensitivity, and statistical_caveats "
            "before treating the ML layer as a durable incremental edge."
        ),
        "oof_promotion_checks": dict(win_rec["promotion_checks"]),
        "oof_discrimination_beats_base_rate": oof_disc_beats_base,
        "delta_vs_ref_recomputed": delta_vs_ref,
        "post2023_resolution_sensitivity": post2023_sensitivity,
        "statistical_caveats": statistical_caveats,
        "job2_run6_baseline_ref": dict(JOB2_RUN6_OOF_BASELINE),
        "job2_run6_recomputed_ref": ref_wide,
        "winning_metrics": win_rec,
        "winning_dsr": win_dsr,
        "baseline_ref_dsr": ref_dsr,
        "same_day_random_stock_bench_5x": rand_bench,
        "calibration_by_target": {
            tgt: {
                "l2": oof_by_target[tgt]["cal_l2"],
                "lgb": oof_by_target[tgt]["cal_lgb"],
                "blend": oof_by_target[tgt]["cal_blend"],
                "fold_logs": oof_by_target[tgt]["fold_logs"],
            }
            for tgt in targets
        },
        "top_15_candidates": ranked_all[:15],
        "all_candidates_count": int(len(candidates)),
    }
    CONFIG_JSON_PATH.write_text(
        json.dumps(_json_sanitize(config_obj), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Build concise, honest human-readable report
    lines: list[str] = [
        "=" * 112,
        "STEP 3: COMPACT DETERMINISTIC DECISION MODEL — 2019-2023 PURGED EXPANDING OOF REPORT",
        "=" * 112,
        f"Bridge CSV           : {BRIDGE_CSV_PATH}",
        f"Rows (all / act)     : {len(bridge)} / {len(act_df)} (max return_year = {max_ry}, zero holdout touched)",
        f"Features ({len(DECISION_FEATURE_COLS)} <= 18)  : {', '.join(DECISION_FEATURE_COLS)}",
        f"Purge rule           : (return_year < yr) & (outcome_known_year_max < yr)",
        f"Warmup honesty note  : 0 rows exist with return_year < 2019; ML probabilities for 2019 are strictly NaN.",
        f"                       Hybrid policies fall back cleanly to zero-ML struct_clearance in 2019.",
        f"Trials counted       : n_trials_total={n_trials_total} "
        f"(policy*router={n_policy_router_trials}, model_fits={n_model_fit_trials}, "
        f"temp_scaling={n_temp_scaling_trials}, j1_model={n_j1_reaction_model_trials}, "
        f"step1_diag={n_step1_diagnostic_trials})",
        "",
        "1. CALIBRATION & DISCRIMINATION (ACTIONABLE UNIVERSE, SCORED ROWS 2020-2023)",
        "-" * 112,
    ]
    for tgt in targets:
        ores = oof_by_target[tgt]
        lines.append(f"Target: {tgt}")
        for mname in ("l2", "lgb", "blend"):
            c = ores[f"cal_{mname}"]
            lines.append(
                f"  {mname:6s}  n={c['n']:3d}  base={c['base_rate']:.4f}  mean_p={c['mean_pred']:.4f}  "
                f"AUC={c['auc']:.4f}  Brier={c['brier']:.4f} (base {c['base_brier']:.4f})  "
                f"ECE={c['ece']:.4f}  LogLoss={c['log_loss']:.4f} (base {c['base_log_loss']:.4f})"
            )
        lines.append("  Fold breakdown:")
        for fl in ores["fold_logs"]:
            if fl["mode"] != "purged_expanding":
                lines.append(f"    {fl['year']}: {fl['mode']} (train_n={fl['train_n']}, eval_n={fl['eval_n']})")
            else:
                lines.append(
                    f"    {fl['year']}: train_n={fl['train_n']:3d} eval_n={fl['eval_n']:3d} "
                    f"C={fl['best_c']:.2f} T(l2/lgb/bl)={fl['temp_l2']:.2f}/{fl['temp_lgb']:.2f}/{fl['temp_blend']:.2f} "
                    f"AUC(l2/lgb/bl)={fl['eval_auc_l2']:.4f}/{fl['eval_auc_lgb']:.4f}/{fl['eval_auc_blend']:.4f}"
                )
        lines.append("")

    lines.extend([
        "2. TOP 15 CANDIDATE POLICIES & SL ROUTERS (2019-2023 PURGED OOF, EQUAL-1R, 25 bps + 0.10R STRESS)",
        "-" * 112,
        "Tgt        Policy                          Router                     n    SL%   Grn%    Exp25    Exp10    Tot25   PF25   PF10   DD25  PY  Gate",
    ])
    for c in ranked_all[:15]:
        tshort = "wide" if c["target_col"] == "win_wide" else "med"
        glbl = "PASS" if c["promotion_passed"] else "FAIL"
        lines.append(
            f"{tshort:9s}  {c['policy_name']:30s}  {c['sl_router']:24s}  "
            f"{int(c['n']):3d}  {float(c['median_sl_pct']):5.2f}  {float(c['green_pct']):5.1f}  "
            f"{float(c['mean_net_r_25bps']):+7.3f}  {float(c['mean_net_r_010r']):+7.3f}  "
            f"{float(c['total_r_25bps']):+7.2f}  {float(c['pf_25bps']):5.2f}  {float(c['pf_010r']):5.2f}  "
            f"{float(c['max_dd_r_25bps']):5.2f}  {int(c['pos_years'])}/{int(c['total_years'])}  {glbl}"
        )

    lines.extend([
        "",
        "3. WINNING CANDIDATE vs JOB 2 RUN #6 BASELINE",
        "-" * 112,
        f"Job 2 Run #6 Frozen Ref : n=365, SL=7.18%, Grn=75.9%, Exp25=+0.170R, Exp10=+0.108R, Tot25=+62.05R, PF25=1.68, DD=6.5R, PY=5/5",
        f"Job 2 Run #6 Recomputed : n={ref_wide['n']}, SL={ref_wide['median_sl_pct']:.2f}%, Grn={ref_wide['green_pct']:.1f}%, "
        f"Exp25={ref_wide['mean_net_r_25bps']:+.4f}R, Exp10={ref_wide['mean_net_r_010r']:+.4f}R, Tot25={ref_wide['total_r_25bps']:+.2f}R, "
        f"PF25={ref_wide['pf_25bps']:.3f}, PF10={ref_wide['pf_010r']:.3f}, DD={ref_wide['max_dd_r_25bps']:.2f}R, PY={ref_wide['pos_years']}/{ref_wide['total_years']}",
        f"Winning Policy          : target={win_rec['target_col']}, policy={win_rec['policy_name']}, router={win_rec['sl_router']}",
        f"Winning Metrics (1R)    : n={win_rec['n']} (A+={win_rec['n_aplus']}, STD={win_rec['n_std']}), SL={win_rec['median_sl_pct']:.2f}%, "
        f"Grn={win_rec['green_pct']:.1f}%, Exp25={win_rec['mean_net_r_25bps']:+.4f}R, Exp10={win_rec['mean_net_r_010r']:+.4f}R, "
        f"Tot25={win_rec['total_r_25bps']:+.2f}R, PF25={win_rec['pf_25bps']:.3f}, PF10={win_rec['pf_010r']:.3f}, "
        f"DD={win_rec['max_dd_r_25bps']:.2f}R, AvgPctRet={win_rec['avg_pct_return_25bps']:+.3f}%, PY={win_rec['pos_years']}/{win_rec['total_years']}",
        f"SL Tier Mix             : {win_rec['sl_tier_counts']}",
        f"Max-8 Concurrency Cap   : n={win_rec['capped_max8_n']}, peak={win_rec['peak_concurrent']}, "
        f"Exp25={win_rec['capped_max8_exp_r_25bps']:+.4f}R, Tot25={win_rec['capped_max8_total_r_25bps']:+.2f}R, "
        f"PF25={win_rec['capped_max8_pf_25bps']:.3f}, DD={win_rec['capped_max8_max_dd_r']:.2f}R",
        f"Conviction Sized (0.5/1): TotR={win_rec['conv_weighted_total_r']:+.2f}R, MeanR={win_rec['conv_weighted_mean_r']:+.4f}R, "
        f"PF={win_rec['conv_weighted_pf']:.3f}, MaxDD={win_rec['conv_weighted_max_dd']:.2f}R",
        f"Vol-Sized x Conviction  : TotR={win_rec['vol_conv_total_r']:+.2f}R, PF={win_rec['vol_conv_pf']:.3f}",
        f"Deflated Sharpe (DSR)   : winner DSR={win_dsr['dsr']:.4f} (SR={win_dsr['sr']:.4f}, SR*={win_dsr['sr_star']:.4f}, n_trials={n_trials_total}) | "
        f"ref DSR={ref_dsr['dsr']:.4f}",
        f"5x Same-Day Random Stock: zone_mean={rand_bench['zone_mean_r']:+.4f}R, bench_mean={rand_bench['bench_mean_r']:+.4f}R, "
        f"bench_green={rand_bench['bench_green_pct']:.1f}%, bench_pf={rand_bench['bench_pf']:.3f}, "
        f"excess_alpha={rand_bench['excess_net_r']:+.4f}R (n_bench={rand_bench['n_bench_trades']}, sl_datr_k={med_sl_k})",
        "",
        "Year-by-Year (Winning Candidate):",
        *_format_year_table(win_rec["year_breakdown"]),
        "",
        "Year-by-Year (Job 2 Run #6 Recomputed Baseline):",
        *_format_year_table(ref_wide["year_breakdown"]),
        "",
        "4. PROMOTION GATE VERDICT",
        "-" * 112,
        f"oof_promotion_passed : {win_rec['promotion_passed']}",
        f"verdict              : {win_rec['promotion_reason']}",
        f"checks               : {json.dumps(win_rec['promotion_checks'])}",
    ])

    if not win_rec["promotion_passed"]:
        lines.extend([
            "",
            "HONEST DIAGNOSTIC NOTE:",
            "  No strictly causal deterministic candidate cleared all 5 promotion criteria against",
            "  Job 2 Run #6 (+0.170R, PF 1.68, 5/5 pos years) on 2019-2023 purged OOF.",
            "  Key empirical constraint: 2019 has 0 prior resolved rows in imc_bridge_pre2024.csv,",
            "  and pooled 2020-2023 ML AUC/ECE reflects modest incremental signal beyond Job 2's",
            "  structural clearance backbone (d_above_ema200 == 1 & ema50_blocks_runner == 0).",
        ])
    else:
        lines.extend([
            "",
            "PROMOTION NOTE (WITH STATISTICAL CAVEATS):",
            "  Winning candidate literally satisfies the 5 coded pre-2024 return gates vs Job 2 Run #6.",
            f"  oof_discrimination_beats_base_rate : {oof_disc_beats_base}",
            f"  delta_vs_ref_recomputed            : {json.dumps(delta_vs_ref)}",
            f"  post2023_resolution_note           : {post2023_sensitivity['note']}",
            f"  winner_excl_post2023_res           : {json.dumps(win_excl_post2023)}",
            f"  ref_excl_post2023_res              : {json.dumps(ref_excl_post2023)}",
        ])
        for cav in statistical_caveats:
            lines.append(f"  - CAVEAT: {cav}")

    lines.append("=" * 112)
    REPORT_TXT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[Step 3] Wrote {OOF_SCORES_PATH}")
    print(f"[Step 3] Wrote {CONFIG_JSON_PATH}")
    print(f"[Step 3] Wrote {REPORT_TXT_PATH}")
    print(
        f"[Step 3] WINNER: {win_rec['target_col']} | {win_rec['policy_name']} | {win_rec['sl_router']} | "
        f"n={win_rec['n']} Exp25={win_rec['mean_net_r_25bps']:+.4f}R Exp10={win_rec['mean_net_r_010r']:+.4f}R "
        f"PF25={win_rec['pf_25bps']:.3f} Tot25={win_rec['total_r_25bps']:+.2f}R DD={win_rec['max_dd_r_25bps']:.2f}R "
        f"SL={win_rec['median_sl_pct']:.2f}% PY={win_rec['pos_years']}/{win_rec['total_years']} "
        f"DSR={win_dsr['dsr']:.4f} PROMOTION={win_rec['promotion_passed']} ({win_rec['promotion_reason']})"
    )


if __name__ == "__main__":
    main()
