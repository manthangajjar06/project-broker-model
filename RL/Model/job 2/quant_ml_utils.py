"""Shared Strictly-Causal Quant ML Toolkit for ``RL/Model/testing 2.0 job 2/`` (Run #5).

Provides all Quant ML, Conformal, Concurrency, and Honesty Audit utilities with strict
zero-leakage guarantees and graceful fallback when Colab-only packages (`xgboost`, `catboost`,
`shap`, `hmmlearn`, `optuna`) are not installed locally on Windows:
  1. `CausalMarketHMM` — 3-state diagonal Gaussian HMM (`Bull / Chop / Crash`) with
     EXPLICIT FORWARD-ONLY FILTERING (zero backward smoothing; `<= 1e-12` truncation invariant).
  2. `compute_recency_weights()` — mild exponential time-decay sample weights.
  3. `optimize_simplex_logit_weights()` & `blend_logit_probs()` — logit-space convex blend.
  4. `fit_temperature_scaling()` & `choose_best_calibrator()` — 1-param Temperature Scaling vs Platt.
  5. `fit_cqr_offsets()`, `fit_inner_cv_cqr_offsets()` & `apply_cqr_offsets()` — Split-Conformalized
     Quantile Regression calibrated on full-sample 5-fold inner-CV residuals (Run #5 fix for
     expanding-fold sample-size mismatch!).
  6. Lean Regularized Model Helpers (`fit_l2_logistic_head`, `fit_ridge_regressor_head`,
     `shallow_lgb_bin_params`, `shallow_lgb_reg_params`).
  7. `rank_shap_features()` & `extract_lgb_top_reasons()` — exact fold-safe TreeSHAP via LightGBM
     native `pred_contrib=True`.
  8. `compute_deflated_sharpe()`, `compute_portfolio_stats()`, `simulate_capped_concurrency()`,
     `compute_random_walk_baseline()`, and `compute_same_day_random_stock_benchmark()`.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

warnings.filterwarnings("ignore", message="Values in x were outside bounds", category=RuntimeWarning)

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import kurtosis, norm, skew
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from hmmlearn.hmm import GaussianHMM as _HmmLearnGaussianHMM
except ImportError:
    _HmmLearnGaussianHMM = None  # type: ignore[assignment]

try:
    import optuna as _optuna

    _optuna.logging.set_verbosity(_optuna.logging.WARNING)
except ImportError:
    _optuna = None  # type: ignore[assignment]

EULER_GAMMA = 0.5772156649015329

HMM_FEATURE_COLS = (
    "hmm_p_bull",
    "hmm_p_chop",
    "hmm_p_crash",
    "hmm_regime_id",
)

HMM_OBS_COLS = (
    "nifty_daily_ret",
    "nifty_realized_vol_10d",
    "nifty_breadth_ema20_chg",
)

# Concise human-readable feature labels for per-trade SHAP explanations on live alerts & charts
FEATURE_HUMAN_LABELS: dict[str, str] = {
    "cb_live_rr_runner_proxy": "live runner R:R runway",
    "cb_live_rr_proxy": "live T1 R:R",
    "cb_pb_rr_proxy": "pullback R:R",
    "cb_remaining_t1_r": "remaining T1 room",
    "cb_remaining_runner_r": "remaining runner room",
    "cb_remaining_runner_frac": "runner runway left",
    "cb_live_lock_dist_r": "distance to live lock (R)",
    "cb_live_lock_dist_atr": "distance to live lock (ATR)",
    "cb_live_lock_dist_pct": "rally needed to live lock (%)",
    "cb_live_runner_dist_atr": "runner runway (ATR)",
    "cb_live_risk_atr": "live SL risk (ATR)",
    "cb_live_lock_vs_sh20_atr": "overhead 20b room to lock",
    "cb_close_above_entry_r": "2h bounce strength",
    "cb_dist_to_stop_atr": "cushion above SL",
    "cb_low_to_stop_atr": "wick cushion above SL",
    "cb_touch_range_atr": "touch candle range",
    "cb_touch_lower_wick_pct": "touch lower rejection wick",
    "cb_touch_body_pct": "touch bullish body",
    "cb_runner_to_sh60_r": "60-bar overhead room",
    "cb_runner_to_ema50_r": "overhead EMA50 room",
    "cb_ema20_blocks_runner": "EMA20 overhead resistance",
    "cb_ema50_blocks_runner": "EMA50 overhead resistance",
    "touch_absorption": "touch footprint absorption",
    "penetration_x_absorption": "zone penetration x absorption",
    "touch_delta_over_vol": "touch orderflow delta",
    "touch_close_loc": "touch close near high",
    "uoc_fp_abs": "UOC footprint absorption",
    "appr_fp_abs": "approach footprint absorption",
    "appr_fp_delta": "approach orderflow delta",
    "appr_dist_to_entry_atr": "approach distance to entry",
    "appr_drop_5b_atr": "5-bar drop velocity",
    "appr_red_streak": "red candle streak into zone",
    "ema20_blocks_target": "EMA20 blocking T1",
    "ema50_blocks_target": "EMA50 blocking T1",
    "daily_ema20_above": "daily EMA20 uptrend",
    "daily_ema20_dist_atr": "daily EMA20 trend",
    "weekly_ema20_above": "weekly EMA20 uptrend",
    "mkt_above_ema20": "NIFTY-100 2h breadth",
    "mkt_d_above_ema20": "NIFTY-100 daily breadth",
    "mkt_ret4_atr_med": "NIFTY-100 short momentum",
    "stock_rel_ret4_atr": "stock relative strength (4b)",
    "stock_rel_ret20_atr": "stock relative strength (20b)",
    "hmm_p_bull": "HMM Bull regime",
    "hmm_p_chop": "HMM Chop regime",
    "hmm_p_crash": "HMM Crash regime",
    "a5r_rr": "planned zone R:R",
    "a5r_buf_atr2h": "SL ATR cushion",
    "p_accept": "zone quality score",
    "vol_ratio_2h": "volatility expansion ratio",
}


# ---------------------------------------------------------------------------
# 1. Logit / Sigmoid / Temperature Scaling / Calibrator Selection
# ---------------------------------------------------------------------------

def to_logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(c / (1.0 - c))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_arr = np.clip(np.asarray(z, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_arr))


def compute_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=float)
    pp = np.clip(np.asarray(p_pred, dtype=float), 0.0, 1.0)
    ok = np.isfinite(yt) & np.isfinite(pp)
    yt, pp = yt[ok], pp[ok]
    if len(yt) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (pp >= lo) & (pp <= hi if i == n_bins - 1 else pp < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / len(yt)) * abs(float(np.mean(yt[m])) - float(np.mean(pp[m])))
    return float(ece)


def fit_temperature_scaling(
    raw_p: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Fit 1-parameter logit Temperature Scaling `p_cal = sigmoid(logit(p_raw) / T)`."""
    y_arr = np.asarray(y, dtype=int)
    if len(y_arr) < 30 or len(np.unique(y_arr)) < 2:
        return 1.0
    logits = to_logit(raw_p)

    def _obj(t_val: float) -> float:
        p = np.clip(sigmoid(logits / max(float(t_val), 1e-3)), 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_arr, p, sample_weight=sample_weight))

    res = minimize_scalar(_obj, bounds=(0.30, 5.00), method="bounded")
    t_opt = float(res.x) if res.success and np.isfinite(res.x) else 1.0
    return float(np.clip(t_opt, 0.30, 5.00))


def apply_temperature_scaling(raw_p: np.ndarray, temp_t: float) -> np.ndarray:
    t = max(float(temp_t), 1e-3)
    return np.clip(sigmoid(to_logit(raw_p) / t), 1e-5, 1.0 - 1e-5)


def fit_logit_platt(
    raw_p: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[LogisticRegression | None, str]:
    y_arr = np.asarray(y, dtype=int)
    if len(y_arr) < 30 or len(np.unique(y_arr)) < 2:
        return None, "identity"
    cal = LogisticRegression(C=2.0, max_iter=1000)
    cal.fit(to_logit(raw_p).reshape(-1, 1), y_arr, sample_weight=sample_weight)
    slope = float(cal.coef_[0, 0])
    if slope < 0.08 or slope > 2.20:
        return None, "identity"
    return cal, "logit_platt"


def choose_best_calibrator(
    raw_oof: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    prefer_temp: bool = True,
) -> tuple[LogisticRegression | None, str, float]:
    """Benchmark 1-param Temperature Scaling vs 2-param bounded Logit-Platt via 3-fold inner CV.

    Favors 1-param Temperature Scaling whenever it matches or beats Logit-Platt within
    `0.0005` log-loss (far lower calibration variance on 500-2,000 rows).
    Returns `(cal_obj, cal_mode, temp_T)`.
    """
    y_arr = np.asarray(y, dtype=int)
    p_raw = np.clip(np.asarray(raw_oof, dtype=float), 1e-5, 1.0 - 1e-5)
    if len(y_arr) < 60 or len(np.unique(y_arr)) < 2 or min(int(np.sum(y_arr == 0)), int(np.sum(y_arr == 1))) < 12:
        t_val = fit_temperature_scaling(p_raw, y_arr, sample_weight=sample_weight)
        return None, "temperature", t_val

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=23)
    oof_id = p_raw.copy()
    oof_temp = np.zeros(len(y_arr), dtype=float)
    oof_platt = np.zeros(len(y_arr), dtype=float)
    sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

    for tr_i, va_i in skf.split(p_raw.reshape(-1, 1), y_arr):
        sw_tr = sw[tr_i] if sw is not None else None
        t_f = fit_temperature_scaling(p_raw[tr_i], y_arr[tr_i], sample_weight=sw_tr)
        oof_temp[va_i] = apply_temperature_scaling(p_raw[va_i], t_f)
        cal_f, mode_f = fit_logit_platt(p_raw[tr_i], y_arr[tr_i], sample_weight=sw_tr)
        if cal_f is not None and mode_f == "logit_platt":
            oof_platt[va_i] = np.clip(cal_f.predict_proba(to_logit(p_raw[va_i]).reshape(-1, 1))[:, 1], 1e-5, 1.0 - 1e-5)
        else:
            oof_platt[va_i] = p_raw[va_i]

    ll_id = float(log_loss(y_arr, oof_id, sample_weight=sw))
    ll_temp = float(log_loss(y_arr, oof_temp, sample_weight=sw))
    ll_platt = float(log_loss(y_arr, oof_platt, sample_weight=sw))

    margin = 0.0005 if prefer_temp else 0.0
    if ll_temp <= ll_id + 1e-4 and ll_temp <= ll_platt + margin:
        t_full = fit_temperature_scaling(p_raw, y_arr, sample_weight=sw)
        return None, "temperature", t_full
    if ll_platt < ll_id - 0.0005:
        cal_full, mode_full = fit_logit_platt(p_raw, y_arr, sample_weight=sw)
        if cal_full is not None and mode_full == "logit_platt":
            return cal_full, "logit_platt", 1.0
    if ll_temp <= ll_id:
        t_full = fit_temperature_scaling(p_raw, y_arr, sample_weight=sw)
        return None, "temperature", t_full
    return None, "identity", 1.0


def apply_calibrator(
    cal: LogisticRegression | None,
    mode: str,
    raw_p: np.ndarray,
    temp_t: float = 1.0,
) -> np.ndarray:
    p = np.clip(np.asarray(raw_p, dtype=float), 1e-5, 1.0 - 1e-5)
    if mode == "temperature":
        return apply_temperature_scaling(p, temp_t)
    if mode == "logit_platt" and cal is not None:
        return np.clip(cal.predict_proba(to_logit(p).reshape(-1, 1))[:, 1], 0.0, 1.0)
    return p


# ---------------------------------------------------------------------------
# 2. 3-Way Logit-Space Simplex Ensemble Blending
# ---------------------------------------------------------------------------

def optimize_simplex_logit_weights(
    preds_by_family: dict[str, np.ndarray],
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    min_weight: float = 0.05,
) -> dict[str, float]:
    """Optimize non-negative simplex weights `sum(w_k) == 1` in logit space via SLSQP."""
    keys = [k for k, v in preds_by_family.items() if v is not None and len(v) == len(y)]
    k_cnt = len(keys)
    if k_cnt == 0:
        return {}
    if k_cnt == 1:
        return {keys[0]: 1.0}

    y_arr = np.asarray(y, dtype=int)
    logit_mat = np.column_stack([to_logit(preds_by_family[k]) for k in keys])
    sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
    w0 = np.full(k_cnt, 1.0 / k_cnt, dtype=float)
    lo = min(float(min_weight), 0.5 / k_cnt)
    bounds = [(lo, 1.0 - lo * (k_cnt - 1)) for _ in range(k_cnt)]

    def _obj(w: np.ndarray) -> float:
        p = np.clip(sigmoid(logit_mat @ w), 1e-6, 1.0 - 1e-6)
        reg = 1e-4 * float(np.sum((w - w0) ** 2))
        return float(log_loss(y_arr, p, sample_weight=sw)) + reg

    res = minimize(
        _obj,
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w_opt = np.clip(res.x, 0.0, 1.0) if (res.success and np.all(np.isfinite(res.x))) else w0
    w_sum = float(np.sum(w_opt))
    w_opt = (w_opt / w_sum) if w_sum > 1e-12 else w0
    return {k: round(float(w_opt[i]), 6) for i, k in enumerate(keys)}


def blend_logit_probs(
    preds_by_family: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Combine model family probabilities in logit space: `sigmoid(sum(w_k * logit(p_k)))`."""
    active = [(k, float(weights.get(k, 0.0)), preds_by_family[k]) for k in preds_by_family if preds_by_family[k] is not None]
    if not active:
        return np.zeros(0, dtype=float)
    tot_w = sum(max(w, 0.0) for _, w, _ in active)
    if tot_w <= 1e-12:
        tot_w = float(len(active))
        active = [(k, 1.0, p) for k, _, p in active]
    z = np.zeros_like(np.asarray(active[0][2], dtype=float), dtype=float)
    for _, w, p in active:
        z += (max(w, 0.0) / tot_w) * to_logit(p)
    return np.clip(sigmoid(z), 1e-5, 1.0 - 1e-5)


# ---------------------------------------------------------------------------
# 3. Mild Exponential Recency / Time-Decay Sample Weighting
# ---------------------------------------------------------------------------

def compute_recency_weights(years: np.ndarray | Sequence[int], lam: float) -> np.ndarray:
    """Compute normalized exponential decay weights `w_i = exp(-lam * max(0, y_max - y_i))`."""
    yr = np.asarray(years, dtype=float)
    if len(yr) == 0:
        return np.zeros(0, dtype=float)
    lam_v = max(float(lam), 0.0)
    if lam_v <= 1e-12:
        return np.ones(len(yr), dtype=float)
    y_max = float(np.nanmax(yr))
    age = np.maximum(0.0, y_max - np.nan_to_num(yr, nan=y_max))
    w = np.exp(-lam_v * age)
    mean_w = float(np.mean(w))
    return (w / mean_w) if mean_w > 1e-12 else np.ones(len(yr), dtype=float)


# ---------------------------------------------------------------------------
# 4. Exact Causal Split-Conformalized Quantile Regression (CQR)
# ---------------------------------------------------------------------------

def fit_cqr_offsets(
    y_cal: np.ndarray,
    q_preds: dict[float, np.ndarray],
    quantiles: Sequence[float],
    mode: str = "standard",
    vol_scale: np.ndarray | None = None,
    lower_quantiles: Sequence[float] = (),
) -> dict[str, Any]:
    """Fit exact Split-Conformalized Quantile Regression offsets strictly on pre-2024 OOF rows.

    For upper one-sided quantile `alpha`:
      `E_i = (y_i - q_hat(x_i)) / s_i`
      `delta_alpha = Quantile(E, min(1.0, ceil(alpha * (n + 1)) / n))`
      `q_cqr(x) = q_hat(x) + delta_alpha * s(x)`
    For lower quantiles (e.g. `q25` on MFE), adjusts symmetrically using `floor(alpha * (n + 1)) / n`.
    """
    y = np.asarray(y_cal, dtype=float)
    if mode == "vol_norm" and vol_scale is not None:
        s = np.maximum(np.nan_to_num(np.asarray(vol_scale, dtype=float), nan=1.0), 0.50)
    else:
        mode = "standard"
        s = np.ones(len(y), dtype=float)

    offsets: dict[str, float] = {}
    lower_set = {round(float(x), 4) for x in lower_quantiles}
    for q in quantiles:
        qf = float(q)
        qh = np.asarray(q_preds[q], dtype=float)
        ok = np.isfinite(y) & np.isfinite(qh) & np.isfinite(s)
        n = int(np.sum(ok))
        if n < 20:
            offsets[f"{qf:.2f}"] = 0.0
            continue
        resid = (y[ok] - qh[ok]) / s[ok]
        if round(qf, 4) in lower_set:
            # Lower tail: target P(y <= q_hat + delta) == qf
            lvl = max(0.0, min(1.0, math.floor(qf * (n + 1)) / n))
        else:
            # Upper one-sided finite-sample conformal level: P(y <= q_hat + delta) >= qf
            lvl = max(0.0, min(1.0, math.ceil(qf * (n + 1)) / n))
        delta = float(np.quantile(resid, lvl))
        offsets[f"{qf:.2f}"] = round(delta, 6)

    return {"mode": mode, "offsets": offsets}


def apply_cqr_offsets(
    q_preds: dict[float, np.ndarray],
    quantiles: Sequence[float],
    cqr_cfg: dict[str, Any] | None,
    vol_scale: np.ndarray | None = None,
    lo: float = 0.0,
    hi: float = 2.5,
) -> dict[float, np.ndarray]:
    """Apply frozen CQR offsets, clip to `[lo, hi]`, and enforce non-crossing monotonicity."""
    q_list = sorted(float(q) for q in quantiles)
    if not q_list:
        return {}
    n = len(next(iter(q_preds.values())))
    mode = str((cqr_cfg or {}).get("mode", "standard"))
    offsets = (cqr_cfg or {}).get("offsets", {})
    if mode == "vol_norm" and vol_scale is not None:
        s = np.maximum(np.nan_to_num(np.asarray(vol_scale, dtype=float), nan=1.0), 0.50)
    else:
        s = np.ones(n, dtype=float)

    cols = []
    for q in q_list:
        raw = np.asarray(q_preds[q], dtype=float)
        delta = float(offsets.get(f"{q:.2f}", 0.0))
        cols.append(np.clip(raw + delta * s, lo, hi))
    mat = np.sort(np.column_stack(cols), axis=1)
    return {q: mat[:, i] for i, q in enumerate(q_list)}


def select_best_cqr_mode(
    y_cal: np.ndarray,
    q_preds: dict[float, np.ndarray],
    quantiles: Sequence[float],
    vol_scale: np.ndarray | None = None,
    lo: float = 0.0,
    hi: float = 2.5,
    lower_quantiles: Sequence[float] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Cross-validate standard vs volatility-normalized CQR strictly on pre-2024 calibration rows."""
    y = np.asarray(y_cal, dtype=float)
    n = len(y)
    if n < 60:
        cfg = fit_cqr_offsets(y, q_preds, quantiles, mode="standard", lower_quantiles=lower_quantiles)
        return cfg, {"chosen": "standard", "reason": "small_n"}

    # 2-half chronological split inside pre-2024 OOF to evaluate calibration generalization cleanly
    mid = n // 2
    modes = ["standard"] + (["vol_norm"] if vol_scale is not None else [])
    scores: dict[str, dict[str, float]] = {}
    vs = np.asarray(vol_scale, dtype=float) if vol_scale is not None else None

    for m in modes:
        q_tr = {q: np.asarray(q_preds[q], dtype=float)[:mid] for q in quantiles}
        q_va = {q: np.asarray(q_preds[q], dtype=float)[mid:] for q in quantiles}
        cfg_half = fit_cqr_offsets(
            y[:mid], q_tr, quantiles, mode=m,
            vol_scale=vs[:mid] if vs is not None else None,
            lower_quantiles=lower_quantiles,
        )
        adj_va = apply_cqr_offsets(
            q_va, quantiles, cfg_half,
            vol_scale=vs[mid:] if vs is not None else None,
            lo=lo, hi=hi,
        )
        cov_errs = []
        mean_width = 0.0
        for q in quantiles:
            cov = float(np.mean(y[mid:] <= adj_va[float(q)]))
            cov_errs.append(abs(cov - float(q)))
            mean_width += float(np.mean(adj_va[float(q)])) / len(quantiles)
        scores[m] = {
            "mean_cov_err": round(float(np.mean(cov_errs)), 5),
            "mean_level": round(mean_width, 5),
        }

    # Pick lowest coverage error (preferring standard on ties)
    best_mode = "standard"
    if "vol_norm" in scores and scores["vol_norm"]["mean_cov_err"] + 0.005 < scores["standard"]["mean_cov_err"]:
        best_mode = "vol_norm"

    final_cfg = fit_cqr_offsets(
        y, q_preds, quantiles, mode=best_mode,
        vol_scale=vs,
        lower_quantiles=lower_quantiles,
    )
    return final_cfg, {"chosen": best_mode, "cv_scores": scores}


# ---------------------------------------------------------------------------
# 5. Strictly Forward-Only Causal Gaussian HMM Market Regime Detector
# ---------------------------------------------------------------------------

def build_nifty_regime_obs_df(data_dir: Path | None = None, rl_root: Path | None = None) -> pd.DataFrame:
    """Build strictly prior-day daily NIFTY-100 regime observables (`< bar.date`).

    Columns for trading date `D` (strictly computed from completed days `<= D - 1`):
      - `nifty_daily_ret`: cross-sectional median daily return at `D - 1`
      - `nifty_realized_vol_10d`: 10-day rolling std of `nifty_daily_ret`
      - `nifty_breadth_ema20_chg`: 5-day change in fraction of NIFTY-100 stocks above daily EMA20
    """
    if data_dir is not None:
        folder = Path(data_dir)
    elif rl_root is not None:
        folder = Path(rl_root) / "data"
    else:
        here = Path(__file__).resolve().parent
        folder = here.parents[1] / "data"

    files = sorted(folder.glob("NSE_*_2hour.csv"))
    frames = []
    for path in files:
        df = pd.read_csv(path, usecols=["date", "close"])
        df["date"] = df["date"].astype(str)
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        d = df.groupby("date", sort=True)["close"].last().reset_index()
        ema20 = d["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        d["ret_prev"] = (d["close"] / d["close"].shift(1) - 1.0).shift(1)
        d["above_ema20_prev"] = np.where(
            ema20.shift(1).notna(),
            (d["close"].shift(1) > ema20.shift(1)).astype(float),
            np.nan,
        )
        frames.append(d[["date", "ret_prev", "above_ema20_prev"]])

    if not frames:
        return pd.DataFrame(columns=list(HMM_OBS_COLS))

    all_d = pd.concat(frames, ignore_index=True)
    agg = (
        all_d.groupby("date", sort=True)
        .agg(
            nifty_daily_ret=("ret_prev", "median"),
            breadth_ema20=("above_ema20_prev", "mean"),
        )
        .sort_index()
    )
    agg["nifty_realized_vol_10d"] = agg["nifty_daily_ret"].rolling(10, min_periods=5).std(ddof=1)
    agg["nifty_breadth_ema20_chg"] = agg["breadth_ema20"] - agg["breadth_ema20"].shift(5)
    out = agg[list(HMM_OBS_COLS)].dropna().copy()
    out.index = out.index.astype(str)
    return out


class CausalMarketHMM:
    """3-state diagonal Gaussian HMM with EXPLICIT FORWARD-ONLY FILTERING (zero future leakage).

    States are deterministically ordered on training data only:
      - `0`: Bull Trend (higher return, lower vol)
      - `1`: Sideways Chop (lower return, moderate vol)
      - `2`: High-Vol Crash (highest realized volatility)
    """

    def __init__(
        self,
        startprob: np.ndarray | None = None,
        transmat: np.ndarray | None = None,
        means: np.ndarray | None = None,
        covars: np.ndarray | None = None,
        feat_mean: np.ndarray | None = None,
        feat_std: np.ndarray | None = None,
        max_fit_date: str | None = None,
        backend: str = "numpy_fallback",
    ) -> None:
        self.startprob = np.asarray(startprob, dtype=float) if startprob is not None else np.array([0.4, 0.4, 0.2])
        self.transmat = np.asarray(transmat, dtype=float) if transmat is not None else np.array(
            [[0.90, 0.08, 0.02], [0.08, 0.86, 0.06], [0.04, 0.12, 0.84]]
        )
        self.means = np.asarray(means, dtype=float) if means is not None else np.zeros((3, 3), dtype=float)
        self.covars = np.asarray(covars, dtype=float) if covars is not None else np.ones((3, 3), dtype=float)
        self.feat_mean = np.asarray(feat_mean, dtype=float) if feat_mean is not None else np.zeros(3, dtype=float)
        self.feat_std = np.asarray(feat_std, dtype=float) if feat_std is not None else np.ones(3, dtype=float)
        self.max_fit_date = max_fit_date
        self.backend = backend

    @staticmethod
    def _order_states(
        startprob: np.ndarray,
        transmat: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deterministically permute states to `[0=Bull, 1=Chop, 2=Crash]`."""
        # Crash = highest realized vol (col 1), tie-broken by lowest mean return (col 0)
        crash_idx = int(max(range(3), key=lambda i: (float(means[i, 1]), -float(means[i, 0]))))
        rem = [i for i in range(3) if i != crash_idx]
        # Bull = higher mean return (col 0) among remaining two
        bull_idx = int(max(rem, key=lambda i: (float(means[i, 0]), -float(means[i, 1]))))
        chop_idx = int([i for i in rem if i != bull_idx][0])
        order = [bull_idx, chop_idx, crash_idx]

        pi = np.asarray(startprob, dtype=float)[order]
        pi = np.clip(pi, 1e-6, 1.0)
        pi = pi / np.sum(pi)

        A = np.asarray(transmat, dtype=float)[np.ix_(order, order)]
        A = np.clip(A, 1e-6, 1.0)
        A = A / np.sum(A, axis=1, keepdims=True)

        mu = np.asarray(means, dtype=float)[order]
        cv = np.clip(np.asarray(covars, dtype=float)[order], 1e-4, 1e6)
        return pi, A, mu, cv

    @staticmethod
    def _fit_numpy_diag_hmm(X: np.ndarray, n_iter: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deterministic pure-NumPy 3-state diagonal Gaussian HMM fallback (when hmmlearn absent)."""
        n, d = X.shape
        # Deterministic quantile initialization on realized vol & return
        vol = X[:, 1]
        q75 = float(np.quantile(vol, 0.75))
        s = np.where(vol >= q75, 2, np.where(X[:, 0] >= np.median(X[:, 0]), 0, 1))

        pi = np.array([0.45, 0.40, 0.15], dtype=float)
        A = np.array([[0.90, 0.08, 0.02], [0.08, 0.86, 0.06], [0.03, 0.12, 0.85]], dtype=float)
        mu = np.zeros((3, d), dtype=float)
        cv = np.ones((3, d), dtype=float)
        for k in range(3):
            mk = s == k
            if np.sum(mk) >= 3:
                mu[k] = np.mean(X[mk], axis=0)
                cv[k] = np.maximum(np.var(X[mk], axis=0), 0.15)
            else:
                mu[k] = np.mean(X, axis=0)
                cv[k] = np.ones(d, dtype=float)

        # Light EM refinement (purely on training X)
        log_2pi = math.log(2.0 * math.pi)
        for _ in range(n_iter):
            log_emit = np.zeros((n, 3), dtype=float)
            for k in range(3):
                diff = X - mu[k]
                log_emit[:, k] = -0.5 * np.sum(log_2pi + np.log(cv[k]) + (diff ** 2) / cv[k], axis=1)
            log_resp = log_emit + np.log(np.clip(pi, 1e-6, 1.0))[None, :]
            log_resp -= logsumexp(log_resp, axis=1, keepdims=True)
            resp = np.exp(log_resp)
            nk = np.maximum(np.sum(resp, axis=0), 1e-6)
            pi = nk / np.sum(nk)
            for k in range(3):
                mu[k] = np.sum(resp[:, k : k + 1] * X, axis=0) / nk[k]
                diff = X - mu[k]
                cv[k] = np.maximum(np.sum(resp[:, k : k + 1] * (diff ** 2), axis=0) / nk[k], 0.10)
            # Estimate transition matrix from consecutive responsibilities (training data only)
            trans = resp[:-1].T @ resp[1:] + 0.5
            A = trans / np.sum(trans, axis=1, keepdims=True)

        return pi, A, mu, cv

    @classmethod
    def fit(cls, obs_df: pd.DataFrame, max_date: str | None = None) -> "CausalMarketHMM":
        """Fit strictly on dates `<= max_date` (or all rows in `obs_df` if `max_date is None`)."""
        sub = obs_df.copy()
        sub.index = sub.index.astype(str)
        sub = sub.sort_index()
        if max_date is not None:
            sub = sub[sub.index <= str(max_date)]
        sub = sub[list(HMM_OBS_COLS)].dropna()
        if len(sub) < 40:
            return cls(max_fit_date=str(max_date) if max_date else None, backend="default_prior")

        X_raw = np.ascontiguousarray(sub.to_numpy(dtype=np.float64))
        feat_mean = np.mean(X_raw, axis=0)
        feat_std = np.maximum(np.std(X_raw, axis=0, ddof=1), 1e-6)
        X = np.ascontiguousarray(np.clip((X_raw - feat_mean) / feat_std, -6.0, 6.0), dtype=np.float64)

        backend = "numpy_fallback"
        if _HmmLearnGaussianHMM is not None:
            try:
                model = _HmmLearnGaussianHMM(
                    n_components=3,
                    covariance_type="diag",
                    n_iter=200,
                    random_state=23,
                    min_covar=1e-2,
                )
                model.fit(X)
                raw_cov = model.covars_
                if raw_cov.ndim == 3:
                    raw_cov = np.diagonal(raw_cov, axis1=1, axis2=2)
                pi, A, mu, cv = cls._order_states(model.startprob_, model.transmat_, model.means_, raw_cov)
                backend = "hmmlearn"
            except Exception:
                pi_r, A_r, mu_r, cv_r = cls._fit_numpy_diag_hmm(X)
                pi, A, mu, cv = cls._order_states(pi_r, A_r, mu_r, cv_r)
        else:
            pi_r, A_r, mu_r, cv_r = cls._fit_numpy_diag_hmm(X)
            pi, A, mu, cv = cls._order_states(pi_r, A_r, mu_r, cv_r)

        return cls(
            startprob=pi,
            transmat=A,
            means=mu,
            covars=cv,
            feat_mean=feat_mean,
            feat_std=feat_std,
            max_fit_date=str(sub.index[-1]),
            backend=backend,
        )

    def _log_emission(self, x_std: np.ndarray) -> np.ndarray:
        """Diagonal Gaussian log-likelihood for one standardized 3-vector `x_std`."""
        log_2pi = math.log(2.0 * math.pi)
        diff = x_std[None, :] - self.means
        return -0.5 * np.sum(log_2pi + np.log(self.covars) + (diff ** 2) / self.covars, axis=1)

    def filter_forward_only(self, obs_df: pd.DataFrame) -> dict[str, dict[str, float]]:
        """EXPLICIT FORWARD-ONLY FILTERING: `P(state_t | obs_{1..t})` (ZERO backward smoothing!).

        Guarantees `<= 1e-12` truncation invariance: adding or removing any dates `> D`
        never changes the filtered posterior at date `D`.
        """
        sub = obs_df[list(HMM_OBS_COLS)].dropna().copy()
        sub.index = sub.index.astype(str)
        sub = sub.sort_index()
        if sub.empty:
            return {}

        X_raw = sub.to_numpy(dtype=float)
        X = np.clip((X_raw - self.feat_mean[None, :]) / self.feat_std[None, :], -6.0, 6.0)
        dates = list(sub.index)

        out: dict[str, dict[str, float]] = {}
        alpha: np.ndarray | None = None
        log_pi = np.log(np.clip(self.startprob, 1e-300, 1.0))

        for t, d_str in enumerate(dates):
            log_emit = self._log_emission(X[t])
            if alpha is None:
                log_alpha = log_pi + log_emit
            else:
                pred = np.clip(alpha @ self.transmat, 1e-300, 1.0)
                log_alpha = np.log(pred) + log_emit
            log_norm = float(logsumexp(log_alpha))
            alpha = np.exp(log_alpha - log_norm)
            alpha = alpha / float(np.sum(alpha))
            out[d_str] = {
                "hmm_p_bull": float(alpha[0]),
                "hmm_p_chop": float(alpha[1]),
                "hmm_p_crash": float(alpha[2]),
                "hmm_regime_id": float(int(np.argmax(alpha))),
            }
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "startprob": self.startprob.tolist(),
            "transmat": self.transmat.tolist(),
            "means": self.means.tolist(),
            "covars": self.covars.tolist(),
            "feat_mean": self.feat_mean.tolist(),
            "feat_std": self.feat_std.tolist(),
            "max_fit_date": self.max_fit_date,
            "backend": self.backend,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CausalMarketHMM":
        return cls(
            startprob=np.array(d["startprob"], dtype=float),
            transmat=np.array(d["transmat"], dtype=float),
            means=np.array(d["means"], dtype=float),
            covars=np.array(d["covars"], dtype=float),
            feat_mean=np.array(d["feat_mean"], dtype=float),
            feat_std=np.array(d["feat_std"], dtype=float),
            max_fit_date=d.get("max_fit_date"),
            backend=str(d.get("backend", "loaded")),
        )

    def save_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "CausalMarketHMM":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def attach_hmm_features_to_frame(
    df: pd.DataFrame,
    hmm_map: dict[str, dict[str, float]],
    date_col: str,
    prefix: str = "",
) -> pd.DataFrame:
    """Attach strictly causal forward-filtered HMM posteriors by date column."""
    out = df.copy()
    dates = out[date_col].astype(str).str.slice(0, 10).tolist()
    p_bull, p_chop, p_crash, reg_id = [], [], [], []
    for d in dates:
        rec = hmm_map.get(d)
        if rec is None:
            p_bull.append(np.nan)
            p_chop.append(np.nan)
            p_crash.append(np.nan)
            reg_id.append(np.nan)
        else:
            p_bull.append(rec["hmm_p_bull"])
            p_chop.append(rec["hmm_p_chop"])
            p_crash.append(rec["hmm_p_crash"])
            reg_id.append(rec["hmm_regime_id"])
    out[f"{prefix}hmm_p_bull"] = p_bull
    out[f"{prefix}hmm_p_chop"] = p_chop
    out[f"{prefix}hmm_p_crash"] = p_crash
    out[f"{prefix}hmm_regime_id"] = reg_id
    return out


# ---------------------------------------------------------------------------
# 6. Fold-Safe TreeSHAP Feature Pruning & Per-Trade Top-3 Explanations
# ---------------------------------------------------------------------------

def rank_shap_features(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    feature_cols: Sequence[str],
    sample_weight: np.ndarray | None = None,
    seeds: tuple[int, ...] = (23, 42),
) -> list[tuple[str, float]]:
    """Compute exact fold-safe mean |TreeSHAP| rankings via LightGBM native `pred_contrib=True`."""
    cols = list(feature_cols)
    y_arr = np.asarray(y_tr, dtype=int)
    if len(y_arr) < 40 or len(np.unique(y_arr)) < 2 or not cols:
        return [(c, 0.0) for c in cols]

    X = X_tr[cols]
    abs_shap_acc = np.zeros(len(cols), dtype=float)
    min_child = max(15, min(45, len(y_arr) // 35))
    for s in seeds:
        m = lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=min_child,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_estimators=260,
            n_jobs=-1,
            random_state=s,
            verbose=-1,
        )
        m.fit(X, y_arr, sample_weight=sample_weight)
        contrib = np.asarray(m.booster_.predict(X, pred_contrib=True), dtype=float)
        abs_shap_acc += np.mean(np.abs(contrib[:, : len(cols)]), axis=0) / len(seeds)

    ranked = sorted(zip(cols, abs_shap_acc.tolist()), key=lambda kv: kv[1], reverse=True)
    return [(c, round(float(v), 6)) for c, v in ranked]


def _human_label(col: str) -> str:
    if col in FEATURE_HUMAN_LABELS:
        return FEATURE_HUMAN_LABELS[col]
    return col.replace("cb_", "").replace("appr_", "").replace("_", " ")


def extract_lgb_top_reasons(
    lgb_models: Sequence[Any],
    X: pd.DataFrame,
    feature_names: Sequence[str] | None = None,
    top_pos: int = 3,
    top_neg: int = 2,
) -> list[str]:
    """Compute per-trade human-readable SHAP probability drivers using native LightGBM `pred_contrib=True`.

    Converts exact TreeSHAP log-odds contributions into percentage probability impacts:
      `dp_j = (sigmoid(z_row) - sigmoid(z_row - phi_j)) * 100`
    Works both on Colab and locally on Windows with zero extra runtime dependency.
    """
    n = len(X)
    if n == 0 or not lgb_models:
        return ["" for _ in range(n)]

    cols = list(feature_names) if feature_names is not None else list(X.columns)
    contrib_acc = np.zeros((n, len(cols) + 1), dtype=float)
    valid = 0
    for m in lgb_models:
        booster = m.booster_ if hasattr(m, "booster_") else m
        c = np.asarray(booster.predict(X[cols], pred_contrib=True), dtype=float)
        if c.shape == (n, len(cols) + 1):
            contrib_acc += c
            valid += 1
    if valid == 0:
        return ["" for _ in range(n)]

    contrib = contrib_acc / valid
    phis = contrib[:, : len(cols)]
    z_total = np.sum(contrib, axis=1)
    p_total = sigmoid(z_total)

    reasons: list[str] = []
    for i in range(n):
        dp = (p_total[i] - sigmoid(z_total[i] - phis[i])) * 100.0
        pos_idx = [j for j in np.argsort(-dp) if dp[j] >= 0.5][:top_pos]
        neg_idx = [j for j in np.argsort(dp) if dp[j] <= -0.5][:top_neg]
        parts = [f"+{dp[j]:.0f}% {_human_label(cols[j])}" for j in pos_idx]
        parts += [f"{dp[j]:.0f}% {_human_label(cols[j])}" for j in neg_idx]
        reasons.append(", ".join(parts) if parts else "neutral setup")
    return reasons


# ---------------------------------------------------------------------------
# 7. Mild Optuna Tuning (Strictly Purged OOF Binary Log-Loss, >= 0.002 Gate)
# ---------------------------------------------------------------------------

def run_mild_optuna_lgb(
    oof_eval_fn: Callable[[dict[str, Any]], float],
    base_params: dict[str, Any],
    n_trials: int = 25,
    min_gain: float = 0.002,
    seed: int = 23,
) -> dict[str, Any]:
    """Conservative Optuna hyperparameter tuning strictly minimizing Purged OOF Log-Loss.

    Accepts tuned params ONLY if Purged OOF Log-Loss improves by `>= min_gain` (`0.002`)
    over `base_params`. Always returns exact `n_trials` executed for DSR accounting.
    """
    base_ll = float(oof_eval_fn(dict(base_params)))
    if _optuna is None or int(n_trials) <= 0:
        return {
            "used_optuna": False,
            "accepted": False,
            "base_ll": round(base_ll, 6),
            "best_ll": round(base_ll, 6),
            "gain": 0.0,
            "n_trials": 0,
            "params": dict(base_params),
        }

    sampler = _optuna.samplers.TPESampler(seed=seed)
    study = _optuna.create_study(direction="minimize", sampler=sampler)

    def _objective(trial: Any) -> float:
        cand = {
            "max_depth": trial.suggest_int("max_depth", 3, 5),
            "num_leaves": trial.suggest_int("num_leaves", 8, 24),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 60),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.05),
            "subsample": trial.suggest_float("subsample", 0.65, 0.90),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.5, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 2.0, 20.0),
        }
        return float(oof_eval_fn(cand))

    study.optimize(_objective, n_trials=int(n_trials), show_progress_bar=False)
    best_ll = float(study.best_value)
    gain = base_ll - best_ll
    accepted = gain >= float(min_gain)
    out_params = {**base_params, **study.best_params} if accepted else dict(base_params)
    return {
        "used_optuna": True,
        "accepted": bool(accepted),
        "base_ll": round(base_ll, 6),
        "best_ll": round(best_ll, 6),
        "gain": round(gain, 6),
        "n_trials": int(len(study.trials)),
        "params": out_params,
    }


# ---------------------------------------------------------------------------
# 8. Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) & Portfolio Stats
# ---------------------------------------------------------------------------

def compute_deflated_sharpe(
    returns: np.ndarray,
    n_trials: int = 1,
    trial_sr_std: float | None = None,
) -> dict[str, float]:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (`DSR in [0, 1]`).

    Corrects trade-level Sharpe for non-normality (skewness, Pearson kurtosis) and
    multiple-testing selection bias across `n_trials` configurations tested.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = int(len(r))
    m_trials = max(1, int(n_trials))
    if n < 5:
        return {
            "n_trades": n,
            "n_trials": m_trials,
            "sr": 0.0,
            "sr_star": 0.0,
            "skew": 0.0,
            "kurt_pearson": 3.0,
            "dsr": 0.0,
        }

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    if std_r <= 1e-12:
        sr = 0.0
        g3 = 0.0
        k_pearson = 3.0
    else:
        sr = mean_r / std_r
        g3 = float(skew(r, bias=False)) if n >= 5 else 0.0
        # Pearson kurtosis (Normal = 3.0 -> (kurt - 1)/4 = 0.5)
        k_pearson = float(kurtosis(r, fisher=False, bias=False)) if n >= 5 else 3.0
    if not np.isfinite(g3):
        g3 = 0.0
    if not np.isfinite(k_pearson):
        k_pearson = 3.0

    # Expected max Sharpe under null across `m_trials`
    sigma_null = 1.0 / math.sqrt(max(n - 1, 1))
    sigma_trials = max(float(trial_sr_std), sigma_null) if (trial_sr_std is not None and np.isfinite(trial_sr_std)) else sigma_null
    if m_trials <= 1:
        sr_star = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / m_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (m_trials * math.e)))
        sr_star = sigma_trials * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    denom_inner = max(1.0 - g3 * sr + 0.25 * (k_pearson - 1.0) * (sr ** 2), 1e-6)
    z_stat = ((sr - sr_star) * math.sqrt(max(n - 1, 1))) / math.sqrt(denom_inner)
    dsr = float(norm.cdf(z_stat))
    return {
        "n_trades": n,
        "n_trials": m_trials,
        "sr": round(sr, 4),
        "sr_star": round(sr_star, 4),
        "skew": round(g3, 4),
        "kurt_pearson": round(k_pearson, 4),
        "dsr": round(dsr, 4),
    }


def compute_portfolio_stats(
    returns: np.ndarray,
    weights: np.ndarray | None = None,
    n_trials: int = 1,
) -> dict[str, float]:
    """Compute equal-1R or conviction-weighted portfolio risk scorecard + DSR."""
    r = np.asarray(returns, dtype=float)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        ok = np.isfinite(r) & np.isfinite(w) & (w > 0)
        eff = r[ok] * w[ok]
    else:
        ok = np.isfinite(r)
        eff = r[ok]

    if len(eff) == 0:
        return {
            "n": 0,
            "total_r": 0.0,
            "mean_r": 0.0,
            "green_pct": 0.0,
            "pf": 0.0,
            "max_dd": 0.0,
            "max_streak": 0,
            "sharpe": 0.0,
            "recovery": 0.0,
            "dsr": 0.0,
        }

    total_r = float(np.sum(eff))
    mean_r = float(np.mean(eff))
    green_pct = float(np.mean(eff > 0) * 100.0)
    gross_win = float(np.sum(eff[eff > 0]))
    gross_loss = float(abs(np.sum(eff[eff < 0])))
    pf = gross_win / gross_loss if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)

    eq = np.cumsum(eff)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = eq - peak
    max_dd = float(abs(np.min(dd))) if len(dd) else 0.0

    max_streak = 0
    cur = 0
    for x in eff:
        if x <= 0:
            cur += 1
            max_streak = max(max_streak, cur)
        else:
            cur = 0

    std_r = float(np.std(eff, ddof=1)) if len(eff) > 1 else 0.0
    sharpe = (mean_r / std_r) if std_r > 1e-9 else 0.0
    recovery = (total_r / max_dd) if max_dd > 1e-9 else (99.0 if total_r > 0 else 0.0)
    dsr_info = compute_deflated_sharpe(eff, n_trials=n_trials)
    return {
        "n": int(len(eff)),
        "total_r": round(total_r, 3),
        "mean_r": round(mean_r, 4),
        "green_pct": round(green_pct, 2),
        "pf": round(float(pf), 3),
        "max_dd": round(max_dd, 3),
        "max_streak": int(max_streak),
        "sharpe": round(float(sharpe), 4),
        "recovery": round(float(recovery), 3),
        "dsr": float(dsr_info["dsr"]),
    }


# ---------------------------------------------------------------------------
# 9. Run #5 Full-Sample 5-Fold Inner-CV CQR (Fixes Expanding-Fold Overshoot)
# ---------------------------------------------------------------------------

def fit_inner_cv_cqr_offsets(
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    quantiles: Sequence[float],
    fit_predict_quantile_fn: Callable[[pd.DataFrame, np.ndarray, float, pd.DataFrame, np.ndarray | None], np.ndarray],
    sample_weight: np.ndarray | None = None,
    vol_scale: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    n_splits: int = 5,
    lo: float = 0.0,
    hi: float = 2.5,
    lower_quantiles: Sequence[float] = (),
    seed: int = 23,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Split-Conformal CQR offsets from full-sample `<= 2023` 5-fold inner-CV residuals.

    Why this fixes Run #4 Mistake #6:
      In Run #4, calibrating CQR on early expanding-window folds (`2019-2021`, small train n)
      produced large conservative residuals (`+0.2006`) that overshot the full-sample `holdout_bundle`
      (trained on `100%` of `<= 2023`, driving Holdout `q85` coverage to `90.0%`).
      5-fold inner CV uses `80%` of `<= 2023` in every fold — closely matching the full `holdout_bundle`
      sample size — while keeping every residual 100% out-of-sample and strictly `<= 2023`.
    """
    y = np.asarray(y_cal, dtype=float)
    n = len(y)
    q_list = sorted(float(q) for q in quantiles)
    if n < 30 or not q_list:
        return {"mode": "standard", "offsets": {f"{q:.2f}": 0.0 for q in q_list}}, {"method": "inner_cv_skipped", "n": n}

    k_folds = max(2, min(int(n_splits), n // 15))
    sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
    vs = np.asarray(vol_scale, dtype=float) if vol_scale is not None else None

    if groups is not None and len(np.unique(groups)) >= k_folds:
        splitter = GroupKFold(n_splits=k_folds)
        splits = list(splitter.split(X_cal, y, groups))
    else:
        splitter = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X_cal, y))

    q_cv_preds: dict[float, np.ndarray] = {q: np.full(n, np.nan, dtype=float) for q in q_list}
    for tr_i, va_i in splits:
        sw_tr = sw[tr_i] if sw is not None else None
        fold_cols = []
        for q in q_list:
            pred_q = np.asarray(
                fit_predict_quantile_fn(X_cal.iloc[tr_i], y[tr_i], q, X_cal.iloc[va_i], sw_tr),
                dtype=float,
            )
            fold_cols.append(np.clip(pred_q, lo, hi))
        sorted_fold = np.sort(np.column_stack(fold_cols), axis=1)
        for idx_q, q in enumerate(q_list):
            q_cv_preds[q][va_i] = sorted_fold[:, idx_q]

    raw_cov = {f"{q:.2f}": round(float(np.mean(y <= q_cv_preds[q])), 4) for q in q_list}
    cqr_cfg, mode_diag = select_best_cqr_mode(
        y_cal=y,
        q_preds=q_cv_preds,
        quantiles=q_list,
        vol_scale=vs,
        lo=lo,
        hi=hi,
        lower_quantiles=lower_quantiles,
    )
    adj_cv = apply_cqr_offsets(q_cv_preds, q_list, cqr_cfg, vol_scale=vs, lo=lo, hi=hi)
    cqr_cov = {f"{q:.2f}": round(float(np.mean(y <= adj_cv[q])), 4) for q in q_list}

    diag = {
        "method": f"inner_{k_folds}fold_cv",
        "n_cal": int(n),
        "raw_inner_cv_cov": raw_cov,
        "cqr_inner_cv_cov": cqr_cov,
        **mode_diag,
    }
    return cqr_cfg, diag


# ---------------------------------------------------------------------------
# 10. Run #5 Lean Regularized Model Helpers (L2 Logistic, Ridge, Shallow LGB)
# ---------------------------------------------------------------------------

def shallow_lgb_bin_params(
    seed: int,
    n_rows: int,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Heavily regularized shallow depth-2/3 LightGBM binary params for ~600-1,500 trading rows."""
    min_child = max(25, min(50, max(1, n_rows) // 25))
    params: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.025,
        "max_depth": 3,
        "num_leaves": 6,
        "min_child_samples": min_child,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.70,
        "reg_alpha": 2.0,
        "reg_lambda": 12.0,
        "n_jobs": -1,
        "random_state": seed,
        "verbose": -1,
    }
    if override:
        for k, v in override.items():
            if k in params:
                params[k] = v
    return params


def shallow_lgb_reg_params(
    seed: int,
    n_rows: int,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Heavily regularized shallow depth-2/3 LightGBM regressor params for continuous Net-R prediction."""
    min_child = max(25, min(50, max(1, n_rows) // 25))
    params: dict[str, Any] = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.025,
        "max_depth": 3,
        "num_leaves": 6,
        "min_child_samples": min_child,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.70,
        "reg_alpha": 2.0,
        "reg_lambda": 12.0,
        "n_jobs": -1,
        "random_state": seed,
        "verbose": -1,
    }
    if override:
        for k, v in override.items():
            if k in params:
                params[k] = v
    return params


def _clean_numeric_frame(X: pd.DataFrame) -> np.ndarray:
    """Replace +/-inf with NaN and return float64 array safe for SimpleImputer + linear models."""
    arr = np.asarray(X.to_numpy(dtype=float, copy=True), dtype=float)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def fit_l2_logistic_head(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    c_reg: float = 0.15,
    sample_weight: np.ndarray | None = None,
) -> Pipeline:
    """Fit median-imputed, z-scored L2 LogisticRegression binary classifier."""
    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=float(c_reg), penalty="l2", max_iter=1000, random_state=23)),
        ]
    )
    X_arr = _clean_numeric_frame(X_tr)
    y_arr = np.asarray(y_tr, dtype=int)
    if sample_weight is not None:
        pipe.fit(X_arr, y_arr, clf__sample_weight=np.asarray(sample_weight, dtype=float))
    else:
        pipe.fit(X_arr, y_arr)
    return pipe


def predict_l2_logistic_head(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    X_arr = _clean_numeric_frame(X)
    return np.clip(pipe.predict_proba(X_arr)[:, 1], 1e-5, 1.0 - 1e-5)


def fit_ridge_regressor_head(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    alpha: float = 50.0,
    sample_weight: np.ndarray | None = None,
) -> Pipeline:
    """Fit median-imputed, z-scored Ridge continuous regressor for Net-R prediction."""
    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=float(alpha), random_state=23)),
        ]
    )
    X_arr = _clean_numeric_frame(X_tr)
    y_arr = np.asarray(y_tr, dtype=float)
    if sample_weight is not None:
        pipe.fit(X_arr, y_arr, reg__sample_weight=np.asarray(sample_weight, dtype=float))
    else:
        pipe.fit(X_arr, y_arr)
    return pipe


def predict_ridge_regressor_head(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    X_arr = _clean_numeric_frame(X)
    return np.asarray(pipe.predict(X_arr), dtype=float)


# ---------------------------------------------------------------------------
# 11. Run #5 Portfolio Concurrency Cap, Random-Walk & Same-Day Random-Stock Benchmarks
# ---------------------------------------------------------------------------

def simulate_capped_concurrency(
    trades_df: pd.DataFrame,
    return_col: str,
    start_col: str,
    end_col: str,
    max_open: int = 8,
    weight_col: str | None = None,
    n_trials: int = 1,
) -> dict[str, Any]:
    """Chronological portfolio simulator enforcing `concurrent_open_positions <= max_open`.

    Trades are processed strictly in chronological entry order (`start_col`). Before evaluating
    candidate trade `i`, any previously opened trade whose resolution timestamp `end_col <= start_i`
    is closed. If fewer than `max_open` trades remain open, trade `i` is accepted; otherwise it is
    skipped due to portfolio capacity.
    """
    if trades_df is None or len(trades_df) == 0 or return_col not in trades_df.columns:
        empty_stats = compute_portfolio_stats(np.zeros(0, dtype=float), n_trials=n_trials)
        return {
            **empty_stats,
            "max_open_limit": int(max_open),
            "peak_concurrent": 0,
            "peak_concurrent_uncapped": 0,
            "n_candidates": 0,
            "n_skipped_cap": 0,
            "accepted_indices": [],
        }

    df = trades_df.copy()
    valid = df[return_col].notna()
    if start_col in df.columns:
        valid = valid & df[start_col].notna()
    if end_col in df.columns:
        valid = valid & df[end_col].notna()
    df = df.loc[valid].copy()
    if len(df) == 0:
        empty_stats = compute_portfolio_stats(np.zeros(0, dtype=float), n_trials=n_trials)
        return {
            **empty_stats,
            "max_open_limit": int(max_open),
            "peak_concurrent": 0,
            "peak_concurrent_uncapped": 0,
            "n_candidates": 0,
            "n_skipped_cap": 0,
            "accepted_indices": [],
        }

    sort_cols = [start_col] + (["symbol"] if "symbol" in df.columns else [])
    df = df.sort_values(sort_cols, kind="mergesort")

    starts = pd.to_datetime(df[start_col], errors="coerce")
    ends = pd.to_datetime(df[end_col], errors="coerce")
    # Fallback to ordinal order if columns are numeric bar indices rather than datetime strings
    if starts.isna().any() or ends.isna().any():
        start_vals = pd.to_numeric(df[start_col], errors="coerce").to_numpy(dtype=float)
        end_vals = pd.to_numeric(df[end_col], errors="coerce").to_numpy(dtype=float)
    else:
        start_vals = starts.astype("int64").to_numpy()
        end_vals = ends.astype("int64").to_numpy()

    # Measure uncapped concurrency peak first
    active_uncapped: list[Any] = []
    peak_uncapped = 0
    for s_val, e_val in zip(start_vals, end_vals):
        active_uncapped = [ev for ev in active_uncapped if ev > s_val]
        active_uncapped.append(max(e_val, s_val))
        if len(active_uncapped) > peak_uncapped:
            peak_uncapped = len(active_uncapped)

    # Enforce strict max_open cap
    active_capped: list[Any] = []
    peak_capped = 0
    accepted_idx = []
    accepted_r = []
    accepted_w = []
    r_arr = df[return_col].to_numpy(dtype=float)
    w_arr = df[weight_col].to_numpy(dtype=float) if (weight_col and weight_col in df.columns) else None

    for pos, (orig_idx, s_val, e_val) in enumerate(zip(df.index.tolist(), start_vals, end_vals)):
        active_capped = [ev for ev in active_capped if ev > s_val]
        if len(active_capped) < int(max_open):
            active_capped.append(max(e_val, s_val))
            if len(active_capped) > peak_capped:
                peak_capped = len(active_capped)
            accepted_idx.append(orig_idx)
            accepted_r.append(float(r_arr[pos]))
            if w_arr is not None:
                accepted_w.append(float(w_arr[pos]))

    stats = compute_portfolio_stats(
        np.asarray(accepted_r, dtype=float),
        weights=np.asarray(accepted_w, dtype=float) if w_arr is not None else None,
        n_trials=n_trials,
    )
    return {
        **stats,
        "max_open_limit": int(max_open),
        "peak_concurrent": int(peak_capped),
        "peak_concurrent_uncapped": int(peak_uncapped),
        "n_candidates": int(len(df)),
        "n_skipped_cap": int(len(df) - len(accepted_idx)),
        "accepted_indices": accepted_idx,
    }


def compute_random_walk_baseline(
    y_true: np.ndarray,
    p_rw: np.ndarray,
) -> dict[str, float]:
    """Compute zero-ML driftless random-walk benchmark `P_RW = (price - stop) / (target - stop)`.

    Printed beside every classifier so variable-barrier geometry cheats are impossible to hide.
    """
    yt = np.asarray(y_true, dtype=float)
    prw = np.asarray(p_rw, dtype=float)
    ok = np.isfinite(yt) & np.isfinite(prw)
    yt = yt[ok].astype(int)
    prw = np.clip(prw[ok], 1e-5, 1.0 - 1e-5)
    n = int(len(yt))
    if n < 5:
        return {
            "n": n,
            "actual_win_rate": 0.0,
            "mean_p_rw": 0.0,
            "excess_win_rate": 0.0,
            "p_rw_auc": 0.5,
            "p_rw_logloss": 1.0,
            "p_rw_std": 0.0,
        }
    actual_wr = float(np.mean(yt))
    mean_prw = float(np.mean(prw))
    std_prw = float(np.std(prw))
    if len(np.unique(yt)) >= 2 and std_prw > 1e-12:
        auc_rw = float(roc_auc_score(yt, prw))
    else:
        auc_rw = 0.5
    ll_rw = float(log_loss(yt, prw, labels=[0, 1]))
    return {
        "n": n,
        "actual_win_rate": round(actual_wr, 4),
        "mean_p_rw": round(mean_prw, 4),
        "excess_win_rate": round(actual_wr - mean_prw, 4),
        "p_rw_auc": round(auc_rw, 4),
        "p_rw_logloss": round(ll_rw, 5),
        "p_rw_std": round(std_prw, 6),
    }


def compute_same_day_random_stock_benchmark(
    trades_df: pd.DataFrame,
    zone_return_col: str,
    strategy: str = "p4_swing",
    sl_datr_k: float = 2.0,
    lock_r: float = 0.45,
    trail_r: float = 0.75,
    cap_r: float = 2.50,
    runner_tp_r: float = 1.50,
    n_draws: int = 5,
    seed: int = 23,
    data_dir: Path | None = None,
    bar_cache: dict[str, list] | None = None,
    datr_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Matched-date, matched-`dATR`-stop Same-Day Random NIFTY-100 Stock Benchmark (5x draws).

    For every trade in `trades_df` occurring on date `D`, draws `n_draws` random OTHER NIFTY-100
    stocks that traded on date `D`, enters at the next 2h bar open after the matching bar on `D`,
    and simulates the EXACT same Daily-ATR swing stop & exit rules (`25 bps` NSE delivery cost).
    Separates true demand-zone timing alpha from general NIFTY-100 bull-market drift.
    """
    from anchors_sim import (
        compute_causal_atr2h_series,
        compute_causal_datr_series,
        simulate_live_swing_p4,
        simulate_live_swing_runner,
    )
    from Model.load import load_bars

    if trades_df is None or len(trades_df) == 0 or zone_return_col not in trades_df.columns:
        return {
            "n_zone": 0,
            "n_bench_trades": 0,
            "zone_mean_r": 0.0,
            "zone_green_pct": 0.0,
            "bench_mean_r": 0.0,
            "bench_green_pct": 0.0,
            "bench_pf": 0.0,
            "excess_net_r": 0.0,
            "excess_green_pct": 0.0,
        }

    sub = trades_df[trades_df[zone_return_col].notna()].copy()
    if len(sub) == 0:
        return {
            "n_zone": 0,
            "n_bench_trades": 0,
            "zone_mean_r": 0.0,
            "zone_green_pct": 0.0,
            "bench_mean_r": 0.0,
            "bench_green_pct": 0.0,
            "bench_pf": 0.0,
            "excess_net_r": 0.0,
            "excess_green_pct": 0.0,
        }

    # Resolve bar_cache & datr_cache across available symbols
    local_bars: dict[str, list] = bar_cache if bar_cache is not None else {}
    local_datr: dict[str, np.ndarray] = datr_cache if datr_cache is not None else {}

    if not local_bars:
        folder = Path(data_dir) if data_dir is not None else (Path(__file__).resolve().parents[2] / "data")
        for csv_f in sorted(folder.glob("NSE_*_2hour.csv")):
            sym = csv_f.name.replace("NSE_", "").replace("_2hour.csv", "").upper()
            b_list = load_bars(csv_f)
            if len(b_list) > 20:
                local_bars[sym] = b_list

    for sym, b_list in local_bars.items():
        if sym not in local_datr:
            a2h = compute_causal_atr2h_series(b_list)
            local_datr[sym] = compute_causal_datr_series(b_list, a2h)

    # Index date -> last bar index on that date for every stock (fast O(1) lookup per trade)
    date_to_syms: dict[str, list[tuple[str, int]]] = {}
    for sym, b_list in local_bars.items():
        last_by_d: dict[str, int] = {}
        for i, b in enumerate(b_list):
            last_by_d[str(b.date)] = i
        for d_str, idx in last_by_d.items():
            if idx + 2 < len(b_list):
                date_to_syms.setdefault(d_str, []).append((sym, idx))

    date_col = "return_date" if "return_date" in sub.columns else "return_close"
    rng = np.random.default_rng(int(seed))
    bench_returns: list[float] = []

    for row in sub.itertuples(index=False):
        z_sym = str(getattr(row, "symbol", "")).upper()
        d_raw = str(getattr(row, date_col, ""))[:10]
        pool = [item for item in date_to_syms.get(d_raw, []) if item[0] != z_sym]
        if not pool:
            continue
        pick_k = min(int(n_draws), len(pool))
        chosen_pos = rng.choice(len(pool), size=pick_k, replace=False)
        for p_idx in chosen_pos:
            r_sym, b_idx = pool[int(p_idx)]
            r_bars = local_bars[r_sym]
            r_datr = float(local_datr[r_sym][b_idx])
            r_close = float(r_bars[b_idx].close)
            # Match pure Daily-ATR stop anchored to the random stock's close on the same date
            synth_stop = r_close - float(sl_datr_k) * r_datr
            if strategy == "p3_runner":
                sim = simulate_live_swing_runner(
                    r_bars,
                    fill_at=b_idx,
                    a5r_stop=synth_stop,
                    true_zone_low=r_close,
                    datr_fill=r_datr,
                    sl_datr_k=sl_datr_k,
                    tp_r=runner_tp_r,
                )
            else:
                sim = simulate_live_swing_p4(
                    r_bars,
                    fill_at=b_idx,
                    a5r_stop=synth_stop,
                    true_zone_low=r_close,
                    datr_fill=r_datr,
                    sl_datr_k=sl_datr_k,
                    lock_r=lock_r,
                    trail_r=trail_r,
                    cap_r=cap_r,
                )
            if sim["filled"] == 1 and np.isfinite(sim["net_r_25bps"]):
                bench_returns.append(float(sim["net_r_25bps"]))

    z_arr = sub[zone_return_col].to_numpy(dtype=float)
    z_mean = float(np.mean(z_arr))
    z_green = float(np.mean(z_arr > 0.0) * 100.0)

    if not bench_returns:
        return {
            "n_zone": int(len(z_arr)),
            "n_bench_trades": 0,
            "zone_mean_r": round(z_mean, 4),
            "zone_green_pct": round(z_green, 2),
            "bench_mean_r": 0.0,
            "bench_green_pct": 0.0,
            "bench_pf": 0.0,
            "excess_net_r": round(z_mean, 4),
            "excess_green_pct": round(z_green, 2),
        }

    b_arr = np.asarray(bench_returns, dtype=float)
    b_mean = float(np.mean(b_arr))
    b_green = float(np.mean(b_arr > 0.0) * 100.0)
    b_win = float(np.sum(b_arr[b_arr > 0.0]))
    b_loss = float(abs(np.sum(b_arr[b_arr < 0.0])))
    b_pf = b_win / b_loss if b_loss > 1e-9 else 99.0

    return {
        "n_zone": int(len(z_arr)),
        "n_bench_trades": int(len(b_arr)),
        "zone_mean_r": round(z_mean, 4),
        "zone_green_pct": round(z_green, 2),
        "bench_mean_r": round(b_mean, 4),
        "bench_green_pct": round(b_green, 2),
        "bench_pf": round(b_pf, 3),
        "excess_net_r": round(z_mean - b_mean, 4),
        "excess_green_pct": round(z_green - b_green, 2),
    }
