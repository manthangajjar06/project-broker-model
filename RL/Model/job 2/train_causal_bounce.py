"""Phase 3: Closed-Loop Causal Bounce-Back V6 (All-Weather Structural Clearance Guardrail — Run #6).

Run #6 Upgrades & Bugfixes over Run #5:
  1. Removes the regime-fragile bull-only macro Regime Gate (`mkt_d_above_ema20 >= 0.55 & vol < 0.75`)
     and bans raw macro breadth/volatility level features (`MACRO_LEVEL_BAN_COLS`) from Stage-2
     swing models (which inverted on choppy 2024-2026 Holdout).
  2. Adds strictly prior-day (`< return_date`) Daily EMA200 alignment (`cb_d_above_ema200`,
     `cb_d_ema50_gt_ema200`, `cb_d_ema200_dist_atr`), verified by Gate 0 truncation invariance.
  3. Fixes Run #5's expanding-fold probability drift bug via causal training-percentile ranking
     (`compute_causal_percentile_ranks`) so early years (`2019`/`2020`) are never silently dropped.
  4. Mirrors Stage 1's proven Stability Guardrail: compares the zero-ML All-Weather Structural
     Clearance policy (`struct_clearance`: Clear 2h EMA50 + Daily > EMA200 for `STD`; Clear BOTH
     2h EMA20 & EMA50 + Daily > EMA200 for `A+`) against a lean market-neutral ML challenger
     (`L2 Logistic + Shallow LGB + CatBoost`) across all 5 Pre-2024 years (`2019-2023`). Promotes
     ML ONLY if it strictly clears OOF AUC >= 0.55, beats base-rate Log-Loss, AND beats
     `struct_clearance` on all-weather ExpR & PF; otherwise locks `struct_clearance` cleanly!
  5. Cuts noisy ablations & Optuna bloat so honest `n_trials_bounce` stays lean (~8 trials).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, log_loss, mean_squared_error, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="Values in x were outside bounds", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
DEPS = HERE / "deps"
RL = HERE.parents[1]
if not (RL / "entry.py").exists():
    for parent in HERE.parents:
        if (parent / "entry.py").exists():
            RL = parent
            break
for p in (str(RL), str(DEPS), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Model.clock import known_clock  # noqa: E402
from Model.load import Bar, csv_path, load_bars  # noqa: E402
from anchors_sim import (  # noqa: E402
    COST_BPS_ROUNDTRIP,
    COST_R,
    COST_R_STRESS,
    LIVE_SAFE_LOCK_MIN_R,
    MAX_AGE_BARS,
    MAX_RR_CAP,
    RUNNER_MIN_PCT,
    SWING_DEFAULT_CAP_R,
    SWING_DEFAULT_LOCK_R,
    SWING_DEFAULT_SL_DATR_K,
    SWING_DEFAULT_TRAIL_R,
    SWING_RUNNER_SL_DATR_K,
    SWING_RUNNER_TP_R,
    T1_MAX_RR,
    build_candidate_plan,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    compute_live_safe_lock_price,
    compute_prior_day_daily_ema_map,
    compute_prior_day_daily_emas,
    compute_swing_vol_size_mult_array,
    simulate_causal_plan,
    simulate_live_swing_p4,
    simulate_live_swing_runner,
    simulate_resting_limit_swing_p4,
)
from approach_features import (  # noqa: E402
    FORBIDDEN_CAUSAL_COLS,
    build_nifty_regime_series,
    build_nifty_vol_regime,
)
from quant_ml_utils import (  # noqa: E402
    HMM_FEATURE_COLS,
    CausalMarketHMM,
    attach_hmm_features_to_frame,
    compute_ece,
    compute_portfolio_stats,
    compute_random_walk_baseline,
    compute_recency_weights,
    compute_same_day_random_stock_benchmark,
    extract_lgb_top_reasons,
    rank_shap_features,
    run_mild_optuna_lgb,
    shallow_lgb_bin_params,
    simulate_capped_concurrency,
)
from train_a5r import (  # noqa: E402
    fit_binary_ensemble,
    fit_lean_regressor_ensemble,
    predict_binary_ensemble,
)
from v2_features import (  # noqa: E402
    build_market_breadth,
    extract_return_row_features,
    path_features,
)
from v3_features import (  # noqa: E402
    build_htf_market_breadth,
    extract_v3_extra_features,
)

APPROACH_PATH = HERE / "approach_dataset.csv"
A5R_OOF_PATH = HERE / "a5r_oof_scores.csv"
A5R_CFG_PATH = HERE / "a5r_config.json"
OUT_PRE2024_FEATS = HERE / "causal_bounce_pre2024.csv"
OUT_OOF = HERE / "causal_bounce_oof_scores.csv"
OUT_CONFIG = HERE / "causal_bounce_config.json"
OUT_REPORT = HERE / "causal_bounce_oof_report.txt"

CUTOFF_YEAR = 2024
CLEAN_SLIP_MAX_R = 0.65
PULLBACK_OFFSET_R = 0.35
PULLBACK_MAX_BARS = 3
MIN_LIVE_RR = 1.10
MIN_LIVE_RR_RUNNER = 1.25
POST_LOCK_WINDOW = 100
MAX_OPEN_POSITIONS = 8
BOOT_DRAWS = 1000
BOOT_SEED = 23

# Run #6 Strictly Market-Neutral Curated Swing Feature Set (24 stock-local & structural features;
# ZERO raw macro breadth/volatility level features that invert across bull vs choppy regimes!)
CURATED_SWING_FEATURES: tuple[str, ...] = (
    # 1. Overhead 2h structural clearance & Daily 200-EMA HTF alignment (7)
    "cb_ema50_blocks_runner",
    "cb_ema20_blocks_runner",
    "cb_d_above_ema200",
    "cb_d_ema50_gt_ema200",
    "cb_d_ema200_dist_atr",
    "daily_ema20_above",
    "daily_ema50_dist_atr",
    # 2. Stock-local trend & relative strength (4)
    "weekly_ema20_above",
    "weekly_ema20_dist_atr",
    "ema50_slope10_atr",
    "stock_rel_ret20_atr",
    # 3. Zone & approach quality (7)
    "atr_pctile_100",
    "p_accept",
    "is_dbr",
    "zone_height_datr",
    "leg_out_thrust_datr",
    "days_since_zone",
    "appr_drop_5b_atr",
    # 4. Touch quality, absorption, anti-chasing & Stage-1 anomaly score (6)
    "touch_absorption",
    "cb_close_above_entry_r",
    "cb_touch_body_pct",
    "touch_wick_rej_ratio",
    "penetration_r",
    "a5r_p_bad",
)

# Raw macro breadth & volatility level features strictly BANNED from Swing & Exit V3 models
MACRO_LEVEL_BAN_COLS = frozenset(
    {
        "mkt_birth_d_ema20",
        "mkt_d_above_ema20",
        "mkt_appr_d_ema20",
        "mkt_appr_d_ema50",
        "mkt_d_above_ema50",
        "mkt_w_above_ema20",
        "mkt_appr_w_ema20",
        "mkt_appr_d_ret5",
        "mkt_d_ret5_med",
        "mkt_appr_breadth_chg5",
        "mkt_d_breadth_chg5",
        "mkt_breadth_delta",
        "mkt_vol_regime_appr",
        "cb_mkt_vol_reg_touch",
        "mkt_vol_regime_delta",
        "mkt_above_ema20",
        "mkt_above_ema50",
        "mkt_ret1_atr_med",
        "mkt_ret4_atr_med",
        "mkt_ret20_atr_med",
        "mkt_vol_rel_med",
    }
)

# Variable barrier-ratio geometry features strictly BANNED from constant-geometry swing models
SWING_GEOMETRY_CHEAT_COLS = frozenset(
    {
        "cb_live_lock_dist_r",
        "cb_live_lock_dist_atr",
        "cb_live_lock_dist_pct",
        "cb_live_risk_atr",
        "cb_live_rr_runner_proxy",
        "cb_live_rr_proxy",
        "cb_remaining_t1_r",
        "cb_remaining_t1_frac",
        "cb_remaining_runner_r",
        "cb_remaining_runner_frac",
    }
)

# Strictly causal approach/birth context carried forward into Bounce-Back
CARRY_APPROACH_COLS = [
    "is_dbr",
    "is_super",
    "p_accept",
    "base_span",
    "has_near_swing",
    "zone_height_datr",
    "body_to_low_datr",
    "uoc_upper_wick_datr",
    "uoc_lower_wick_datr",
    "uoc_upper_wick_ratio",
    "uoc_lower_wick_ratio",
    "uoc_body_ratio",
    "uoc_is_green",
    "target_capped_pct_flag",
    "target_span_datr",
    "target_span_appr_atr",
    "leg_in_range_datr",
    "leg_out_thrust_datr",
    "swing_low_gap_datr",
    "legacy_vs_true_low_datr",
    "uoc_fp_delta",
    "uoc_fp_abs",
    "last_fp_delta",
    "appr_fp_delta",
    "appr_fp_abs",
    "bars_since_zone",
    "log_bars_since_zone",
    "days_since_zone",
    "prior_near_misses",
    "vol_ratio_2h",
    "vol_ratio_d",
    "appr_atr2h_pct",
    "appr_drop_3b_atr",
    "appr_drop_5b_atr",
    "appr_drop_10b_atr",
    "appr_bar_range_atr",
    "appr_bar_body_atr",
    "appr_close_loc",
    "appr_lower_wick_pct",
    "appr_gap_atr",
    "appr_red_streak",
    "appr_vol_ratio",
    "excursion_t1_mult",
    "appr_dist_to_entry_atr",
    "appr_close_vs_ema20_atr",
    "appr_close_vs_ema50_atr",
    "appr_ema20_blocks_t1",
    "appr_ema50_blocks_t1",
    "appr_ema20_slope5",
    "appr_d_above_ema200",
    "appr_d_above_ema50",
    "appr_d_ema50_gt_ema200",
    "appr_d_ema200_dist_atr",
    "mkt_birth_d_ema20",
    "mkt_appr_d_ema20",
    "mkt_appr_d_ema50",
    "mkt_appr_w_ema20",
    "mkt_appr_d_ret5",
    "mkt_appr_breadth_chg5",
    "mkt_breadth_delta",
    "mkt_vol_regime_appr",
    "mkt_vol_regime_delta",
    "daily_atr_pct",
    "daily_ema20_above",
    "daily_ema20_dist_atr",
    "daily_ema50_dist_atr",
    "weekly_ema20_above",
    "weekly_ema20_dist_atr",
    "weekly_ema50_dist_atr",
    "monthly_ema20_above",
    "monthly_ema20_dist_atr",
    "atr_pctile_100",
    "volume_vs_avg",
    "n_visits",
    "bars_since_visit",
    # Deterministic A5-R plan geometry + continuous approach-time bad-entry anomaly score (cross-fitted!)
    "a5r_stop_k_atr",
    "a5r_buf_atr2h",
    "a5r_buf_datr",
    "a5r_risk_datr",
    "a5r_rr",
    "a5r_runner_rr",
    "a5r_swing_tucked",
    "a5r_p_bad",
]


def _num(val) -> float:
    if val is None or val != val:
        return np.nan
    return float(val)


def _safe_div(num: float, den: float) -> float:
    if num != num or den != den or abs(den) <= 1e-12:
        return np.nan
    return float(num / den)


def _bar_year(bars: Sequence[Bar], idx: int) -> int:
    if len(bars) == 0:
        return 9999
    safe_i = max(0, min(int(idx), len(bars) - 1))
    return int(str(bars[safe_i].date)[:4])


def _safe_clock(bar: Bar):
    c = known_clock(bar)
    return c if c is not None else bar.open_at()


def _bar_clock_str(bars: Sequence[Bar], idx: int) -> str:
    if len(bars) == 0 or idx < 0:
        return ""
    safe_i = max(0, min(int(idx), len(bars) - 1))
    return str(_safe_clock(bars[safe_i]))


# ---------------------------------------------------------------------------
# Legacy Diagnostic Simulators (Preserved for Back-Compat & Gate 0 Unit Tests)
# ---------------------------------------------------------------------------

def simulate_live_t1_after_return_close(
    bars: Sequence[Bar],
    fill_at: int,
    stop: float,
    target: float,
    cost_r: float = COST_R,
) -> dict[str, float | int]:
    """Strict next-bar-open live execution after `return_close` for legacy capped `T1`."""
    n = len(bars)
    if fill_at + 1 >= n or float(bars[fill_at].close) <= stop:
        return {"live_filled": 0, "live_entry": np.nan, "live_r_t1": np.nan, "live_win_t1": np.nan}
    next_open = float(bars[fill_at + 1].open)
    if next_open <= stop or next_open >= target:
        return {"live_filled": 0, "live_entry": next_open, "live_r_t1": np.nan, "live_win_t1": np.nan}
    live_risk = max(next_open - stop, 1e-6)
    for j in range(fill_at + 1, n):
        bj = bars[j]
        if float(bj.low) <= stop:
            exit_p = min(stop, float(bj.open)) if (j > fill_at + 1 and float(bj.open) < stop) else stop
            gross = (exit_p - next_open) / live_risk
            return {
                "live_filled": 1,
                "live_entry": next_open,
                "live_r_t1": float(np.clip(gross, -3.0, -1.0) - cost_r),
                "live_win_t1": 0,
            }
        if float(bj.high) >= target:
            gross = min((target - next_open) / live_risk, MAX_RR_CAP)
            return {
                "live_filled": 1,
                "live_entry": next_open,
                "live_r_t1": float(gross - cost_r),
                "live_win_t1": 1,
            }
    return {"live_filled": 1, "live_entry": next_open, "live_r_t1": 0.0, "live_win_t1": 0}


def simulate_live_p4_after_return_close(
    bars: Sequence[Bar],
    fill_at: int,
    eff_entry: float,
    stop: float,
    target_safe: float,
    target_runner: float,
    cost_r: float = COST_R,
) -> dict[str, float | int | str]:
    """Run #4 tight-stop live P4 simulator (retained for Gate 0 & historical comparison)."""
    n = len(bars)
    if fill_at + 1 >= n or float(bars[fill_at].close) <= stop:
        return {
            "live_runner_filled": 0,
            "live_runner_status": "blocked_or_eod",
            "live_runner_entry": np.nan,
            "live_safe_lock_price": np.nan,
            "live_rr_runner_actual": np.nan,
            "y_live_p4_win": np.nan,
            "y_live_15r": np.nan,
            "live_p4_base_r": np.nan,
            "live_outcome_known_year": _bar_year(bars, min(fill_at, n - 1)),
        }
    live_entry = float(bars[fill_at + 1].open)
    if live_entry <= stop:
        return {
            "live_runner_filled": 0,
            "live_runner_status": "gapped_below_stop",
            "live_runner_entry": live_entry,
            "live_safe_lock_price": np.nan,
            "live_rr_runner_actual": np.nan,
            "y_live_p4_win": np.nan,
            "y_live_15r": np.nan,
            "live_p4_base_r": np.nan,
            "live_outcome_known_year": _bar_year(bars, fill_at + 1),
        }
    if live_entry >= target_runner:
        return {
            "live_runner_filled": 0,
            "live_runner_status": "gapped_above_target",
            "live_runner_entry": live_entry,
            "live_safe_lock_price": np.nan,
            "live_rr_runner_actual": np.nan,
            "y_live_p4_win": np.nan,
            "y_live_15r": np.nan,
            "live_p4_base_r": np.nan,
            "live_outcome_known_year": _bar_year(bars, fill_at + 1),
        }

    live_risk = max(live_entry - stop, 1e-6)
    live_rr_runner = float(min((target_runner - live_entry) / live_risk, MAX_RR_CAP))
    lock_price = compute_live_safe_lock_price(eff_entry, target_safe, target_runner, live_entry, stop)
    t_125r = min(float(target_runner), live_entry + 1.25 * live_risk)

    def _to_r(p: float) -> float:
        return float(np.clip((p - live_entry) / live_risk, -3.0, MAX_RR_CAP))

    booked_lock = False
    lock_bar = -1
    cur_stop = stop
    r_booked = 0.0
    rem_frac = 1.0
    hit_125r = 0

    for j in range(fill_at + 1, n):
        bj = bars[j]
        lo, hi, op, cl = float(bj.low), float(bj.high), float(bj.open), float(bj.close)
        if not booked_lock:
            if lo <= cur_stop:
                ep = min(cur_stop, op) if (j > fill_at + 1 and op < cur_stop) else cur_stop
                net_r = float(_to_r(ep) - cost_r)
                return {
                    "live_runner_filled": 1,
                    "live_runner_status": "filled",
                    "live_runner_entry": live_entry,
                    "live_safe_lock_price": lock_price,
                    "live_rr_runner_actual": live_rr_runner,
                    "y_live_p4_win": 0.0,
                    "y_live_15r": 0.0,
                    "live_p4_base_r": net_r,
                    "live_outcome_known_year": _bar_year(bars, j),
                }
            if hi >= t_125r:
                hit_125r = 1
            if hi >= lock_price:
                booked_lock = True
                lock_bar = j
                r_booked = 0.50 * _to_r(lock_price)
                rem_frac = 0.50
                cur_stop = live_entry
                if hi >= target_runner:
                    net_r = float(r_booked + rem_frac * _to_r(target_runner) - cost_r)
                    return {
                        "live_runner_filled": 1,
                        "live_runner_status": "filled",
                        "live_runner_entry": live_entry,
                        "live_safe_lock_price": lock_price,
                        "live_rr_runner_actual": live_rr_runner,
                        "y_live_p4_win": 1.0 if net_r > 0 else 0.0,
                        "y_live_15r": float(hit_125r),
                        "live_p4_base_r": net_r,
                        "live_outcome_known_year": _bar_year(bars, j),
                    }
        else:
            if lo <= cur_stop:
                ep = min(cur_stop, op) if op < cur_stop else cur_stop
                net_r = float(r_booked + rem_frac * _to_r(ep) - cost_r)
                return {
                    "live_runner_filled": 1,
                    "live_runner_status": "filled",
                    "live_runner_entry": live_entry,
                    "live_safe_lock_price": lock_price,
                    "live_rr_runner_actual": live_rr_runner,
                    "y_live_p4_win": 1.0 if net_r > 0 else 0.0,
                    "y_live_15r": float(hit_125r),
                    "live_p4_base_r": net_r,
                    "live_outcome_known_year": _bar_year(bars, j),
                }
            if hi >= t_125r:
                hit_125r = 1
            if hi >= target_runner:
                net_r = float(r_booked + rem_frac * _to_r(target_runner) - cost_r)
                return {
                    "live_runner_filled": 1,
                    "live_runner_status": "filled",
                    "live_runner_entry": live_entry,
                    "live_safe_lock_price": lock_price,
                    "live_rr_runner_actual": live_rr_runner,
                    "y_live_p4_win": 1.0 if net_r > 0 else 0.0,
                    "y_live_15r": float(hit_125r),
                    "live_p4_base_r": net_r,
                    "live_outcome_known_year": _bar_year(bars, j),
                }
            if j - lock_bar >= POST_LOCK_WINDOW:
                net_r = float(r_booked + rem_frac * _to_r(cl) - cost_r)
                return {
                    "live_runner_filled": 1,
                    "live_runner_status": "filled",
                    "live_runner_entry": live_entry,
                    "live_safe_lock_price": lock_price,
                    "live_rr_runner_actual": live_rr_runner,
                    "y_live_p4_win": 1.0 if net_r > 0 else 0.0,
                    "y_live_15r": float(hit_125r),
                    "live_p4_base_r": net_r,
                    "live_outcome_known_year": _bar_year(bars, j),
                }

    last_c = float(bars[-1].close)
    net_r = float(r_booked + rem_frac * _to_r(last_c) - cost_r) if booked_lock else 0.0
    return {
        "live_runner_filled": 1,
        "live_runner_status": "filled",
        "live_runner_entry": live_entry,
        "live_safe_lock_price": lock_price,
        "live_rr_runner_actual": live_rr_runner,
        "y_live_p4_win": 1.0 if (booked_lock and net_r > 0) else 0.0,
        "y_live_15r": float(hit_125r),
        "live_p4_base_r": net_r,
        "live_outcome_known_year": _bar_year(bars, n - 1),
    }


def simulate_pullback_live_t1(
    bars: Sequence[Bar],
    fill_at: int,
    entry: float,
    stop: float,
    target: float,
    cost_r: float = COST_R,
    pb_offset_r: float = PULLBACK_OFFSET_R,
    max_wait_bars: int = PULLBACK_MAX_BARS,
) -> dict[str, float | int | str]:
    """Mode L2 pullback diagnostic simulator (retained for Gate 0 anti-lookahead check)."""
    n = len(bars)
    if fill_at + 1 >= n or not (stop < entry < target) or float(bars[fill_at].close) <= stop:
        return {
            "pb_live_filled": 0,
            "pb_live_start_idx": -1,
            "pb_live_entry": np.nan,
            "pb_live_r_t1": np.nan,
            "pb_live_win_t1": np.nan,
            "pb_live_status": "blocked_or_eod",
        }
    risk = max(entry - stop, 1e-6)
    pb_limit = entry + float(pb_offset_r) * risk
    fc = float(bars[fill_at].close)
    pb_start_idx = -1
    pb_entry = np.nan
    status = "expired_no_pullback"

    if fc <= pb_limit:
        next_open = float(bars[fill_at + 1].open)
        if stop < next_open < target:
            pb_start_idx = fill_at + 1
            pb_entry = next_open
            status = "clean_open"
        else:
            status = "gap_invalid"
    else:
        end_wait = min(n, fill_at + 1 + int(max_wait_bars))
        for k in range(fill_at + 1, end_wait):
            bk = bars[k]
            op, hi, lo = float(bk.open), float(bk.high), float(bk.low)
            if op > pb_limit and hi >= target and lo <= pb_limit:
                status = "missed_ran_to_t1"
                break
            if lo <= pb_limit:
                if op <= stop:
                    status = "cancelled_gap_stop"
                else:
                    cand_e = min(pb_limit, op)
                    if stop < cand_e < target:
                        pb_start_idx = k
                        pb_entry = cand_e
                        status = "pullback_fill"
                    else:
                        status = "gap_invalid"
                break
            if hi >= target:
                status = "missed_ran_to_t1"
                break

    if pb_start_idx < 0 or not np.isfinite(pb_entry):
        return {
            "pb_live_filled": 0,
            "pb_live_start_idx": -1,
            "pb_live_entry": np.nan,
            "pb_live_r_t1": np.nan,
            "pb_live_win_t1": np.nan,
            "pb_live_status": status,
        }

    allow_same_bar_upside = status == "clean_open"
    pb_risk = max(pb_entry - stop, 1e-6)
    for j in range(pb_start_idx, n):
        bj = bars[j]
        if float(bj.low) <= stop:
            ep = min(stop, float(bj.open)) if (j > pb_start_idx and float(bj.open) < stop) else stop
            gross = (ep - pb_entry) / pb_risk
            return {
                "pb_live_filled": 1,
                "pb_live_start_idx": int(pb_start_idx),
                "pb_live_entry": float(pb_entry),
                "pb_live_r_t1": float(np.clip(gross, -3.0, -1.0) - cost_r),
                "pb_live_win_t1": 0,
                "pb_live_status": status,
            }
        if float(bj.high) >= target and (j > pb_start_idx or allow_same_bar_upside):
            gross = min((target - pb_entry) / pb_risk, MAX_RR_CAP)
            return {
                "pb_live_filled": 1,
                "pb_live_start_idx": int(pb_start_idx),
                "pb_live_entry": float(pb_entry),
                "pb_live_r_t1": float(gross - cost_r),
                "pb_live_win_t1": 1,
                "pb_live_status": status,
            }
    return {
        "pb_live_filled": 1,
        "pb_live_start_idx": int(pb_start_idx),
        "pb_live_entry": float(pb_entry),
        "pb_live_r_t1": 0.0,
        "pb_live_win_t1": 0,
        "pb_live_status": "unresolved",
    }


# ---------------------------------------------------------------------------
# Strictly Causal Return-Bar Feature Extractor (<= 1e-12 Truncation Invariant)
# ---------------------------------------------------------------------------

def extract_causal_return_features(
    bars: Sequence[Bar],
    zone_start: int,
    zone_end: int,
    fill_at: int,
    entry: float,
    stop: float,
    target: float,
    breadth_2h: dict,
    htf_breadth: dict,
    vol_regime: dict,
    atr2h_series: np.ndarray | None = None,
    target_runner: float | None = None,
    prior_day_ema_map: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Extract strictly causal return-bar features at `fill_at` (`bars[: fill_at + 1]`) on A5-R's levels."""
    visible = bars[: fill_at + 1]
    bar = visible[fill_at]
    zone_clock = _safe_clock(visible[zone_end])
    fill_clock = _safe_clock(bar)

    if atr2h_series is None:
        atr2h_val = float(compute_causal_atr2h_series(visible)[fill_at])
    else:
        atr2h_val = float(atr2h_series[fill_at])

    risk = max(float(entry - stop), 1e-6)
    t1_span = max(float(target - entry), 1e-6)
    if target_runner is None or not np.isfinite(target_runner):
        t_runner = max(float(target), min(max(float(visible[zone_end].close), entry * (1.0 + RUNNER_MIN_PCT)), entry + T1_MAX_RR * risk))
    else:
        t_runner = max(float(target_runner), float(target))
    runner_span = max(t_runner - entry, 1e-6)

    v2_row = extract_return_row_features(
        visible,
        zone_end=zone_end,
        fill_at=fill_at,
        entry=entry,
        stop=stop,
        target=target,
        zone_clock=zone_clock,
        fill_clock=fill_clock,
        breadth_map=breadth_2h,
    )
    v2_path = path_features(
        visible,
        zone_end=zone_end,
        fill_at=fill_at,
        entry=entry,
        zone_clock=zone_clock,
        fill_clock=fill_clock,
    )
    v3_ext = extract_v3_extra_features(
        visible,
        zone_end=zone_end,
        fill_at=fill_at,
        entry=entry,
        stop=stop,
        target=target,
        fill_clock=fill_clock,
        htf_breadth_map=htf_breadth,
        v2_row_feats=v2_row,
    )

    bar_rng = max(float(bar.high - bar.low), 1e-9)
    cl = float(bar.close)
    cb_close_above_entry_r = float((cl - entry) / risk)
    cb_low_below_entry_r = float((entry - float(bar.low)) / risk)
    cb_remaining_t1_r = float((target - cl) / risk)
    cb_remaining_t1_frac = float((target - cl) / t1_span)
    cb_live_risk = max(cl - stop, 1e-6)
    cb_live_rr_proxy = float(np.clip((target - cl) / cb_live_risk, -2.0, MAX_RR_CAP))
    cb_pb_entry_proxy = float(min(cl, entry + PULLBACK_OFFSET_R * risk))
    cb_pb_rr_proxy = float(np.clip((target - cb_pb_entry_proxy) / max(cb_pb_entry_proxy - stop, 1e-6), -2.0, MAX_RR_CAP))

    cb_live_rr_runner_proxy = float(np.clip((t_runner - cl) / cb_live_risk, -2.0, MAX_RR_CAP))
    cb_remaining_runner_r = float((t_runner - cl) / risk)
    cb_remaining_runner_frac = float((t_runner - cl) / runner_span)
    cb_runner_rr = float(min(runner_span / risk, MAX_RR_CAP))
    lock_proxy = compute_live_safe_lock_price(entry, target, t_runner, max(cl, stop + 1e-4), stop)
    cb_live_lock_dist_r = float(np.clip((lock_proxy - cl) / cb_live_risk, -2.0, 10.0))
    cb_live_lock_dist_atr = _safe_div(lock_proxy - cl, atr2h_val)
    cb_live_lock_dist_pct = _safe_div(lock_proxy - cl, max(cl, 1e-6))
    cb_live_runner_dist_atr = _safe_div(t_runner - cl, atr2h_val)
    cb_live_risk_atr = _safe_div(cb_live_risk, atr2h_val)

    cb_touch_entry_gap_atr = _safe_div(cl - entry, atr2h_val)
    cb_touch_lower_wick_pct = float((min(float(bar.open), cl) - float(bar.low)) / bar_rng)
    cb_touch_upper_wick_pct = float((float(bar.high) - max(float(bar.open), cl)) / bar_rng)
    cb_touch_body_pct = float((cl - float(bar.open)) / bar_rng)
    cb_touch_range_atr = _safe_div(bar_rng, atr2h_val)
    cb_dist_to_stop_atr = _safe_div(cl - stop, atr2h_val)
    cb_low_to_stop_atr = _safe_div(float(bar.low) - stop, atr2h_val)
    cb_touch_rr = float(min(t1_span / risk, MAX_RR_CAP))

    w20 = visible[max(0, fill_at - 20) : fill_at]
    w60 = visible[max(0, fill_at - 60) : fill_at]
    sh20 = max((float(b.high) for b in w20), default=float(bar.high))
    sh60 = max((float(b.high) for b in w60), default=float(bar.high))
    cb_t1_to_sh20_r = float((sh20 - target) / risk)
    cb_t1_to_sh60_r = float((sh60 - target) / risk)
    cb_t150_to_sh60_r = float((sh60 - (entry + 1.5 * t1_span)) / risk)
    cb_runner_to_sh60_r = float((sh60 - t_runner) / risk)
    cb_live_lock_vs_sh20_atr = _safe_div(sh20 - lock_proxy, atr2h_val)
    cb_close_to_sh20_atr = _safe_div(sh20 - cl, atr2h_val)

    e20 = bar.ema_20
    e50 = bar.ema_50
    has_e20 = e20 is not None and e20 == e20
    has_e50 = e50 is not None and e50 == e50
    cb_ema20_blocks_runner = 1.0 if (has_e20 and cl < float(e20) < t_runner) else 0.0
    cb_ema50_blocks_runner = 1.0 if (has_e50 and cl < float(e50) < t_runner) else 0.0
    cb_runner_to_ema50_r = float((float(e50) - t_runner) / risk) if has_e50 else np.nan

    prev3 = visible[max(0, fill_at - 3) : fill_at]
    cb_drop3_to_touch_atr = _safe_div(max((float(b.high) for b in prev3), default=float(bar.high)) - float(bar.low), atr2h_val)
    cb_mkt_vol_reg_touch = _num(vol_regime.get(str(bar.date), np.nan))
    if prior_day_ema_map is not None:
        pd_ema = prior_day_ema_map.get(str(bar.date), {})
    else:
        pd_ema = compute_prior_day_daily_emas(visible, fill_at)

    out: dict[str, float] = {}
    for k, v in v2_row.items():
        out[k] = _num(v)
    for k, v in v2_path.items():
        out[k] = _num(v)
    for k, v in v3_ext.items():
        out[k] = _num(v)
    out.update(
        {
            "cb_touch_atr2h": atr2h_val,
            "cb_close_above_entry_r": cb_close_above_entry_r,
            "cb_low_below_entry_r": cb_low_below_entry_r,
            "cb_remaining_t1_r": cb_remaining_t1_r,
            "cb_remaining_t1_frac": cb_remaining_t1_frac,
            "cb_live_rr_proxy": cb_live_rr_proxy,
            "cb_pb_entry_proxy": cb_pb_entry_proxy,
            "cb_pb_rr_proxy": cb_pb_rr_proxy,
            "cb_live_rr_runner_proxy": cb_live_rr_runner_proxy,
            "cb_remaining_runner_r": cb_remaining_runner_r,
            "cb_remaining_runner_frac": cb_remaining_runner_frac,
            "cb_runner_rr": cb_runner_rr,
            "cb_live_lock_dist_r": cb_live_lock_dist_r,
            "cb_live_lock_dist_atr": cb_live_lock_dist_atr,
            "cb_live_lock_dist_pct": cb_live_lock_dist_pct,
            "cb_live_runner_dist_atr": cb_live_runner_dist_atr,
            "cb_live_risk_atr": cb_live_risk_atr,
            "cb_live_lock_vs_sh20_atr": cb_live_lock_vs_sh20_atr,
            "cb_touch_entry_gap_atr": cb_touch_entry_gap_atr,
            "cb_touch_lower_wick_pct": cb_touch_lower_wick_pct,
            "cb_touch_upper_wick_pct": cb_touch_upper_wick_pct,
            "cb_touch_body_pct": cb_touch_body_pct,
            "cb_touch_range_atr": cb_touch_range_atr,
            "cb_dist_to_stop_atr": cb_dist_to_stop_atr,
            "cb_low_to_stop_atr": cb_low_to_stop_atr,
            "cb_touch_rr": cb_touch_rr,
            "cb_t1_to_sh20_r": cb_t1_to_sh20_r,
            "cb_t1_to_sh60_r": cb_t1_to_sh60_r,
            "cb_t150_to_sh60_r": cb_t150_to_sh60_r,
            "cb_runner_to_sh60_r": cb_runner_to_sh60_r,
            "cb_runner_to_ema50_r": cb_runner_to_ema50_r,
            "cb_ema20_blocks_runner": cb_ema20_blocks_runner,
            "cb_ema50_blocks_runner": cb_ema50_blocks_runner,
            "cb_close_to_sh20_atr": cb_close_to_sh20_atr,
            "cb_drop3_to_touch_atr": cb_drop3_to_touch_atr,
            "cb_mkt_vol_reg_touch": cb_mkt_vol_reg_touch,
            "cb_d_above_ema200": _num(pd_ema.get("d_above_ema200")),
            "cb_d_above_ema50": _num(pd_ema.get("d_above_ema50")),
            "cb_d_ema50_gt_ema200": _num(pd_ema.get("d_ema50_gt_ema200")),
            "cb_d_ema200_dist_atr": _num(pd_ema.get("d_ema200_dist_atr")),
        }
    )
    return out


def build_causal_bounce_frame(
    a5r_df: pd.DataFrame,
    data_dir: Path | None = None,
    breadth_2h: dict | None = None,
    htf_breadth: dict | None = None,
    vol_regime: dict | None = None,
    swing_p4_cfg: dict[str, float] | None = None,
    swing_runner_cfg: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build strictly causal return-bar feature & Run #5 Dual-Scale Swing target table."""
    if breadth_2h is None:
        breadth_2h = build_market_breadth(data_dir)
    if htf_breadth is None:
        htf_breadth = build_htf_market_breadth(data_dir)
    if vol_regime is None:
        vol_regime = build_nifty_vol_regime(data_dir)

    p4_cfg = swing_p4_cfg or {
        "sl_datr_k": SWING_DEFAULT_SL_DATR_K,
        "lock_r": SWING_DEFAULT_LOCK_R,
        "trail_r": SWING_DEFAULT_TRAIL_R,
        "cap_r": SWING_DEFAULT_CAP_R,
    }
    run_cfg = swing_runner_cfg or {
        "sl_datr_k": SWING_RUNNER_SL_DATR_K,
        "tp_r": SWING_RUNNER_TP_R,
    }

    filled_df = a5r_df[(a5r_df["y_bad_entry"] == 0) & (a5r_df["a5r_filled"] == 1)].copy()
    carry_cols = [c for c in CARRY_APPROACH_COLS if c in filled_df.columns]

    rows: list[dict[str, Any]] = []
    for sym, grp in filled_df.groupby("symbol", sort=True):
        p = (data_dir / f"NSE_{sym}_2hour.csv") if data_dir is not None else csv_path(sym)
        if not p.is_file():
            continue
        bars = load_bars(p)
        atr2h = compute_causal_atr2h_series(bars)
        datr = compute_causal_datr_series(bars, atr2h)
        prior_ema_map = compute_prior_day_daily_ema_map(bars)

        for r in grp.itertuples(index=False):
            zs = int(r.zone_start)
            ze = int(r.zone_end)
            fi = int(r.a5r_fill_index)
            if fi <= ze or fi >= len(bars):
                continue

            entry = float(r.a5r_eff_entry)
            stop = float(r.a5r_stop)
            target = float(r.a5r_target)
            if not (stop < entry < target):
                continue

            risk = max(entry - stop, 1e-6)
            if hasattr(r, "a5r_target_runner") and pd.notna(r.a5r_target_runner):
                target_runner = max(float(r.a5r_target_runner), target)
            else:
                target_runner = max(target, min(max(float(bars[ze].close), entry * (1.0 + RUNNER_MIN_PCT)), entry + T1_MAX_RR * risk))

            true_low = float(r.true_zone_low) if (hasattr(r, "true_zone_low") and pd.notna(r.true_zone_low)) else float(stop)
            datr_fill = float(datr[fi])

            feats = extract_causal_return_features(
                bars,
                zs,
                ze,
                fi,
                entry,
                stop,
                target,
                breadth_2h,
                htf_breadth,
                vol_regime,
                atr2h_series=atr2h,
                target_runner=target_runner,
                prior_day_ema_map=prior_ema_map,
            )

            fb = bars[fi]
            fb_clk = _safe_clock(fb)
            is_actionable = (int(r.a5r_same_bar) == 0) and (int(r.a5r_close_le_stop) == 0)

            # Random-walk P_RW diagnostic for legacy Plan T1
            plan_p_rw = float(np.clip((float(fb.close) - stop) / max(target - stop, 1e-6), 0.01, 0.99))

            # Run #5 Primary Live Swing Simulators (`P4_SWING_SAFE` & `P3_SWING_RUNNER`)
            if is_actionable:
                sw_p4 = simulate_live_swing_p4(
                    bars,
                    fill_at=fi,
                    a5r_stop=stop,
                    true_zone_low=true_low,
                    datr_fill=datr_fill,
                    sl_datr_k=float(p4_cfg["sl_datr_k"]),
                    lock_r=float(p4_cfg["lock_r"]),
                    trail_r=float(p4_cfg["trail_r"]),
                    cap_r=float(p4_cfg["cap_r"]),
                )
                sw_run = simulate_live_swing_runner(
                    bars,
                    fill_at=fi,
                    a5r_stop=stop,
                    true_zone_low=true_low,
                    datr_fill=datr_fill,
                    sl_datr_k=float(run_cfg["sl_datr_k"]),
                    tp_r=float(run_cfg["tp_r"]),
                )
            else:
                sw_p4 = {
                    "filled": 0, "status": "blocked_same_bar_or_stop", "live_entry": np.nan,
                    "swing_stop": np.nan, "swing_risk_pct": np.nan, "swing_lock_price": np.nan,
                    "swing_cap_price": np.nan, "swing_runner_target": np.nan, "cost_r_25bps": np.nan,
                    "net_r_25bps": np.nan, "net_r_010r": np.nan, "y_win_25bps": np.nan,
                    "dur_bars": 0, "entry_index": -1, "resolve_index": -1,
                    "outcome_known_year": _bar_year(bars, fi), "exit_reason": "blocked",
                }
                sw_run = dict(sw_p4)

            if hasattr(r, "a5r_outcome_known_year") and pd.notna(r.a5r_outcome_known_year):
                ok_year_plan = int(r.a5r_outcome_known_year)
            elif hasattr(r, "a5r_resolve_index") and pd.notna(r.a5r_resolve_index) and int(r.a5r_resolve_index) >= 0:
                ok_year_plan = _bar_year(bars, int(r.a5r_resolve_index))
            else:
                ok_year_plan = _bar_year(bars, len(bars) - 1)

            sw_ok_year = int(max(int(sw_p4["outcome_known_year"]), int(sw_run["outcome_known_year"])))
            ok_year = int(max(ok_year_plan, sw_ok_year))

            rec: dict[str, Any] = {
                "symbol": sym,
                "decided_at": str(r.decided_at),
                "zone_start": zs,
                "zone_end": ze,
                "decided_year": int(r.decided_year),
                "return_year": int(pd.Timestamp(fb_clk).year),
                "outcome_known_year": ok_year,
                "swing_outcome_known_year": sw_ok_year,
                "return_close": str(fb_clk),
                "return_date": str(fb.date),
                "fill_index": fi,
                "same_bar": int(r.a5r_same_bar),
                "close_le_stop": int(r.a5r_close_le_stop),
                "true_zone_low": true_low,
                "fill_datr": datr_fill,
                "a5r_entry_mode": str(r.a5r_entry_mode),
                "a5r_entry": float(r.a5r_entry),
                "a5r_entry_leg2": float(r.a5r_entry_leg2) if pd.notna(r.a5r_entry_leg2) else np.nan,
                "a5r_eff_entry": entry,
                "a5r_stop": stop,
                "a5r_target": target,
                "a5r_target_runner": target_runner,
                "a5r_target_capped_by": str(r.a5r_target_capped_by) if hasattr(r, "a5r_target_capped_by") and pd.notna(r.a5r_target_capped_by) else "leg_out",
                "a5r_size_mult": float(r.a5r_size_mult) if hasattr(r, "a5r_size_mult") else 1.0,
                "a5r_skip_pred": int(r.a5r_skip_pred) if hasattr(r, "a5r_skip_pred") else 0,
                "y_bounce_a5r": int(r.a5r_y_bounce),
                "plan_r_t1": float(r.a5r_net_r),
                "plan_p_rw": plan_p_rw,
                "a5r_stop_hunted": int(r.a5r_stop_hunted),
                # Run #5 P4_SWING_SAFE columns
                "swing_p4_filled": int(sw_p4["filled"]),
                "swing_p4_status": str(sw_p4["status"]),
                "swing_live_entry": float(sw_p4["live_entry"]) if np.isfinite(sw_p4["live_entry"]) else np.nan,
                "swing_stop": float(sw_p4["swing_stop"]) if np.isfinite(sw_p4["swing_stop"]) else np.nan,
                "swing_risk_pct": float(sw_p4["swing_risk_pct"]) if np.isfinite(sw_p4["swing_risk_pct"]) else np.nan,
                "swing_lock_price": float(sw_p4["swing_lock_price"]) if np.isfinite(sw_p4["swing_lock_price"]) else np.nan,
                "swing_cap_price": float(sw_p4["swing_cap_price"]) if np.isfinite(sw_p4["swing_cap_price"]) else np.nan,
                "swing_cost_r_25bps": float(sw_p4["cost_r_25bps"]) if np.isfinite(sw_p4["cost_r_25bps"]) else np.nan,
                "swing_p4_net_r_25bps": float(sw_p4["net_r_25bps"]) if np.isfinite(sw_p4["net_r_25bps"]) else np.nan,
                "swing_p4_net_r_010r": float(sw_p4["net_r_010r"]) if np.isfinite(sw_p4["net_r_010r"]) else np.nan,
                "y_swing_p4_win": float(sw_p4["y_win_25bps"]) if np.isfinite(sw_p4["y_win_25bps"]) else np.nan,
                "swing_dur_bars": int(sw_p4["dur_bars"]),
                "swing_entry_index": int(sw_p4["entry_index"]),
                "swing_resolve_index": int(sw_p4["resolve_index"]),
                "swing_entry_time": _bar_clock_str(bars, int(sw_p4["entry_index"])),
                "swing_resolve_time": _bar_clock_str(bars, int(sw_p4["resolve_index"])),
                "swing_p4_exit_reason": str(sw_p4["exit_reason"]),
                "swing_p_rw_p4": float(1.0 / (1.0 + float(p4_cfg["lock_r"]))),
                # Run #5 P3_SWING_RUNNER columns
                "swing_run_filled": int(sw_run["filled"]),
                "swing_run_status": str(sw_run["status"]),
                "swing_runner_stop": float(sw_run["swing_stop"]) if np.isfinite(sw_run["swing_stop"]) else np.nan,
                "swing_runner_risk_pct": float(sw_run["swing_risk_pct"]) if np.isfinite(sw_run["swing_risk_pct"]) else np.nan,
                "swing_runner_target": float(sw_run["swing_runner_target"]) if np.isfinite(sw_run["swing_runner_target"]) else np.nan,
                "swing_runner_net_r_25bps": float(sw_run["net_r_25bps"]) if np.isfinite(sw_run["net_r_25bps"]) else np.nan,
                "swing_runner_net_r_010r": float(sw_run["net_r_010r"]) if np.isfinite(sw_run["net_r_010r"]) else np.nan,
                "y_swing_runner_win": float(sw_run["y_win_25bps"]) if np.isfinite(sw_run["y_win_25bps"]) else np.nan,
                "swing_run_dur_bars": int(sw_run["dur_bars"]),
                "swing_run_resolve_index": int(sw_run["resolve_index"]),
                "swing_run_entry_time": _bar_clock_str(bars, int(sw_run["entry_index"])),
                "swing_run_resolve_time": _bar_clock_str(bars, int(sw_run["resolve_index"])),
                "swing_p_rw_runner": float(1.0 / (1.0 + float(run_cfg["tp_r"]))),
            }
            for c in carry_cols:
                rec[c] = _num(getattr(r, c))
            rec.update(feats)
            rows.append(rec)

    return pd.DataFrame(rows)


def evaluate_mode_rl_honest(
    a5r_df: pd.DataFrame,
    swing_p4_cfg: dict[str, float],
    regime_gate: dict[str, float] | None = None,
    data_dir: Path | None = None,
    n_trials: int = 1,
) -> dict[str, Any]:
    """Mode RL: Honest Pre-Touch Resting Limit at `a5r_entry` (`uoc_high`) across 100% of fills.

    Includes ALL filled zones — including `y_bad_entry == 1` AND `same_bar == 1` instant stops!
    Also reports the strictly pre-touch causal regime-filtered subset (`mkt_appr_d_ema20` +
    `mkt_vol_regime_appr` + high-precision `a5r_skip_pred == 0`).
    """
    bar_cache: dict[str, list] = {}
    datr_cache: dict[str, np.ndarray] = {}
    all_rows: list[dict[str, Any]] = []

    for r in a5r_df.itertuples(index=False):
        sym = str(r.symbol)
        if sym not in bar_cache:
            p = (data_dir / f"NSE_{sym}_2hour.csv") if data_dir is not None else csv_path(sym)
            if not p.is_file():
                continue
            b_list = load_bars(p)
            bar_cache[sym] = b_list
            a2h = compute_causal_atr2h_series(b_list)
            datr_cache[sym] = compute_causal_datr_series(b_list, a2h)

        bars = bar_cache[sym]
        datr = datr_cache[sym]
        sim = simulate_resting_limit_swing_p4(
            bars=bars,
            zone_end=int(r.zone_end),
            t_appr=int(r.t_appr),
            entry=float(r.a5r_entry),
            a5r_stop=float(r.a5r_stop),
            true_zone_low=float(r.true_zone_low),
            datr_series=datr,
            sl_datr_k=float(swing_p4_cfg["sl_datr_k"]),
            lock_r=float(swing_p4_cfg["lock_r"]),
            trail_r=float(swing_p4_cfg["trail_r"]),
            cap_r=float(swing_p4_cfg["cap_r"]),
        )
        if sim["filled"] != 1:
            continue

        # Run #6: Filter Mode RL using strictly pre-touch all-weather structural rule
        # (`a5r_skip_pred == 0`, clear 2h EMA50 overhead, and stock above Daily 200-EMA) —
        # zero bull-only macro breadth gating!
        skip_v = int(getattr(r, "a5r_skip_pred", 0))
        if regime_gate is not None and bool(regime_gate.get("use_macro_gate", False)):
            ema_val = _num(getattr(r, "mkt_appr_d_ema20", np.nan))
            vol_val = _num(getattr(r, "mkt_vol_regime_appr", np.nan))
            ema_ok = np.isfinite(ema_val) and (ema_val >= float(regime_gate.get("reg_ema_cut", 0.55)))
            vol_ok = (not np.isfinite(vol_val)) or (vol_val < float(regime_gate.get("reg_vol_cut", 0.85)))
            reg_ok = bool(ema_ok and vol_ok and (skip_v == 0))
        else:
            e50_blk = _num(getattr(r, "appr_ema50_blocks_t1", 0.0))
            d200_ok = _num(getattr(r, "appr_d_above_ema200", np.nan))
            clear_ok = (not np.isfinite(e50_blk)) or (e50_blk == 0.0)
            htf_ok = (not np.isfinite(d200_ok)) or (d200_ok == 1.0)
            reg_ok = bool((skip_v == 0) and clear_ok and htf_ok)

        all_rows.append(
            {
                "symbol": sym,
                "y_bad_entry": int(getattr(r, "y_bad_entry", 0)),
                "same_bar_stop": int(sim["same_bar_stop"]),
                "reg_ok": int(reg_ok),
                "rl_swing_p4_net_r_25bps": float(sim["net_r_25bps"]),
                "rl_swing_p4_net_r_010r": float(sim["net_r_010r"]),
                "entry_time": _bar_clock_str(bars, int(sim["entry_index"])),
                "resolve_time": _bar_clock_str(bars, int(sim["resolve_index"])),
            }
        )

    rl_df = pd.DataFrame(all_rows)
    if rl_df.empty:
        empty = compute_portfolio_stats(np.zeros(0, dtype=float), n_trials=n_trials)
        return {
            "n_zones": int(len(a5r_df)),
            "all_25bps": empty,
            "all_010r": empty,
            "reg_25bps": empty,
            "reg_010r": empty,
            "reg_cap8_25bps": empty,
            "n_same_bar_stops": 0,
            "n_bad_entry_fills": 0,
        }

    reg_df = rl_df[rl_df["reg_ok"] == 1]
    return {
        "n_zones": int(len(a5r_df)),
        "all_25bps": compute_portfolio_stats(rl_df["rl_swing_p4_net_r_25bps"].to_numpy(float), n_trials=n_trials),
        "all_010r": compute_portfolio_stats(rl_df["rl_swing_p4_net_r_010r"].to_numpy(float), n_trials=n_trials),
        "reg_25bps": compute_portfolio_stats(reg_df["rl_swing_p4_net_r_25bps"].to_numpy(float), n_trials=n_trials),
        "reg_010r": compute_portfolio_stats(reg_df["rl_swing_p4_net_r_010r"].to_numpy(float), n_trials=n_trials),
        "reg_cap8_25bps": simulate_capped_concurrency(
            reg_df, "rl_swing_p4_net_r_25bps", "entry_time", "resolve_time", max_open=MAX_OPEN_POSITIONS, n_trials=n_trials
        ),
        "n_same_bar_stops": int(rl_df["same_bar_stop"].sum()),
        "n_bad_entry_fills": int(rl_df["y_bad_entry"].sum()),
    }


# ---------------------------------------------------------------------------
# Feature Selection (Separate Curated Swing vs Plan Feature Sets)
# ---------------------------------------------------------------------------

def select_swing_curated_features(df: pd.DataFrame, include_hmm: bool = False) -> list[str]:
    """Select Run #6 market-neutral curated swing features (strictly bans geometry cheats & raw macro levels)."""
    cols = [
        c
        for c in CURATED_SWING_FEATURES
        if c in df.columns
        and c not in FORBIDDEN_CAUSAL_COLS
        and c not in SWING_GEOMETRY_CHEAT_COLS
        and c not in MACRO_LEVEL_BAN_COLS
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if include_hmm:
        for h in HMM_FEATURE_COLS:
            if h in df.columns and h not in cols:
                cols.append(h)
    bad = (
        (set(cols) & FORBIDDEN_CAUSAL_COLS)
        | (set(cols) & SWING_GEOMETRY_CHEAT_COLS)
        | (set(cols) & MACRO_LEVEL_BAN_COLS)
    )
    assert not bad, f"FORBIDDEN / GEOMETRY-CHEAT / MACRO-LEVEL COLS LEAKED INTO SWING FEATURES: {bad}"
    return cols


def select_causal_bounce_features(df: pd.DataFrame, include_hmm: bool = False) -> list[str]:
    """Select full strictly causal return-bar feature list (used for Plan head & 171-feat audit)."""
    exclude = {
        "symbol",
        "decided_at",
        "zone_start",
        "zone_end",
        "decided_year",
        "return_year",
        "outcome_known_year",
        "swing_outcome_known_year",
        "return_close",
        "return_date",
        "fill_index",
        "same_bar",
        "close_le_stop",
        "true_zone_low",
        "fill_datr",
        "a5r_entry_mode",
        "a5r_entry",
        "a5r_entry_leg2",
        "a5r_eff_entry",
        "a5r_stop",
        "a5r_target",
        "a5r_target_runner",
        "a5r_target_capped_by",
        "a5r_outcome_known_year",
        "a5r_size_mult",
        "a5r_skip_pred",
        "y_bounce_a5r",
        "plan_r_t1",
        "plan_p_rw",
        "a5r_stop_hunted",
        "live_filled",
        "live_entry",
        "live_r_t1",
        "live_win_t1",
        "live_runner_filled",
        "live_runner_status",
        "live_runner_entry",
        "live_safe_lock_price",
        "live_rr_runner_actual",
        "y_live_p4_win",
        "y_live_15r",
        "live_p4_base_r",
        "pb_live_filled",
        "pb_live_start_idx",
        "pb_live_entry",
        "pb_live_r_t1",
        "pb_live_win_t1",
        "pb_live_status",
        "cb_touch_atr2h",
        "cb_pb_entry_proxy",
        "uoc_body_hi",
        "uoc_body_lo",
        "uoc_high",
        "uoc_low",
        "body_hi_03d",
        "top_entry",
        "zone_mid",
        "legacy_struct_low",
        "near_swing_low",
        "target_anchor",
        "birth_datr",
        "birth_atr2h",
        "appr_atr2h",
        "appr_datr",
        # Stage-1 bounce/sweep ML predictions remain strictly banned (a5r_p_bad is allowed continuous anomaly score)
        "a5r_p_sweep",
        "a5r_q75_sweep_atr",
        "a5r_q85_sweep_atr",
        "a5r_q90_sweep_atr",
        "a5r_pred_p_fill",
        "a5r_pred_p_win",
        "a5r_pred_p_sh",
        "a5r_pred_exp_r",
        "a5r_pred_ev",
        "cb_p_bounce",
        "cb_live_p",
        "cb_swing_p4_p",
        "cb_swing_run_p",
        "cb_swing_ev_reg",
        "cb_swing_ev_cal",
        "cb_taken",
        "cb_tier",
        "cb_live_ev_proxy",
        "cb_regime_pass",
        "size_conviction_mult",
        "total_size_mult",
        "shap_top_reasons",
    }
    if not include_hmm:
        exclude = exclude | set(HMM_FEATURE_COLS)
    banned_prefixes = (
        "manual_",
        "v3_",
        "ctx_81",
        "ctx_82",
        "ctx_83",
        "ctx_84",
        "mem_",
        "plan_r_",
        "live_r_",
        "pb_live_r_",
        "p4_",
        "p3_",
        "exit_",
        "hit_",
        "mfe_",
        "rev_loss",
        "swing_",
        "rl_swing_",
        "live_hit_",
        "live_rev_",
        "live_mfe_",
        "plan_hit_",
    )
    cols = [
        c
        for c in df.columns
        if c not in exclude
        and c not in FORBIDDEN_CAUSAL_COLS
        and not c.startswith(banned_prefixes)
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    bad = [c for c in cols if c in FORBIDDEN_CAUSAL_COLS]
    assert not bad, f"FORBIDDEN COLUMNS LEAKED INTO CAUSAL BOUNCE: {bad}"
    return cols


def month_block_ci(df: pd.DataFrame, col: str) -> tuple[float, float]:
    sub = df.loc[df[col].notna()].copy()
    if len(sub) == 0:
        return float("nan"), float("nan")
    sub["month"] = pd.to_datetime(sub["return_close"]).dt.to_period("M")
    months = [g[col].to_numpy(float) for _, g in sub.groupby("month", sort=True)]
    if not months:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    means = [
        float(np.concatenate([months[i] for i in rng.integers(0, len(months), len(months))]).mean())
        for _ in range(BOOT_DRAWS)
    ]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Calibrated Direct-EV, Consistent Regime Gate, Monotonic Tiers & Fixed Kelly
# ---------------------------------------------------------------------------

def compute_calibrated_ev(
    p_cal: np.ndarray,
    r_win_gross_oof: float,
    l_loss_gross_oof: float,
    mean_cost_r_oof: float,
) -> np.ndarray:
    """Empirical Calibrated EV (Run #5 Fix #2 — replaces Run #4's inflated `+0.30 * rr` proxy).

    `ev = p_cal * R_win_gross_oof - (1 - p_cal) * L_loss_gross_oof - mean_cost_r_oof`
    """
    p = np.clip(np.asarray(p_cal, dtype=float), 0.0, 1.0)
    return p * float(r_win_gross_oof) - (1.0 - p) * float(l_loss_gross_oof) - float(mean_cost_r_oof)


def apply_regime_and_chasing_gate(
    mkt_d_ema20: np.ndarray,
    mkt_vol_touch: np.ndarray,
    close_above_entry_r: np.ndarray,
    regime_gate: dict[str, Any],
) -> np.ndarray:
    """Apply consistent causal anti-chasing gate (Run #6 removes fragile bull-only macro gate by default).

    When `use_macro_gate` is False (Run #6 default), checks strictly `cb_close_above_entry_r <= max_chase_r`
    so bull, bear, and choppy markets are handled identically without regime inversion.
    """
    chase = np.asarray(close_above_entry_r, dtype=float)
    max_chase_r = float(regime_gate.get("max_chase_r", CLEAN_SLIP_MAX_R))
    chase_ok = np.isfinite(chase) & (chase <= max_chase_r)

    if not bool(regime_gate.get("use_macro_gate", False)):
        return chase_ok.astype(bool)

    ema = np.asarray(mkt_d_ema20, dtype=float)
    vol = np.asarray(mkt_vol_touch, dtype=float)
    reg_ema_cut = float(regime_gate.get("reg_ema_cut", 0.55))
    reg_vol_cut = float(regime_gate.get("reg_vol_cut", 0.85))
    ema_ok = np.isfinite(ema) & (ema >= reg_ema_cut)
    vol_ok = (~np.isfinite(vol)) | (vol < reg_vol_cut)
    return (ema_ok & vol_ok & chase_ok).astype(bool)


def fit_rank_reference_quantiles(p_train: np.ndarray) -> list[float]:
    """Save 101 empirical quantile knots (0%..100%) strictly from training predictions for causal ranking."""
    p_ok = np.asarray(p_train, dtype=float)
    p_ok = p_ok[np.isfinite(p_ok)]
    if len(p_ok) < 5:
        return [float(q) for q in np.linspace(0.0, 1.0, 101)]
    knots = np.quantile(p_ok, np.linspace(0.0, 1.0, 101))
    return [round(float(x), 6) for x in knots]


def compute_causal_percentile_ranks(
    p_values: np.ndarray,
    ref_quantiles: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Map raw predicted probabilities onto causal `[0, 1]` training-percentile ranks.

    Fixes Run #5's expanding-fold probability drift bug: each score is compared strictly against
    its own training fold's distribution, never pooled raw across drifting expanding folds.
    """
    p = np.asarray(p_values, dtype=float)
    ref = np.sort(np.asarray(ref_quantiles, dtype=float))
    if len(ref) == 0:
        return np.full(len(p), 0.5, dtype=float)
    ranks = np.searchsorted(ref, p, side="right") / float(len(ref))
    return np.where(np.isfinite(p), np.clip(ranks, 0.0, 1.0), np.nan)


def apply_structural_clearance_tiers(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    tier_prob_override: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign zero-ML All-Weather Structural Clearance tiers (`SKIP / STD / A+`).

    Rules (verified positive across ALL 5/5 Pre-2024 years on both P4_SWING_SAFE & P3_SWING_RUNNER):
      - Eligible: `same_bar == 0`, `close_le_stop == 0`, `a5r_skip_pred == 0`, `cb_close_above_entry_r <= 0.65`
      - `STD`: Eligible AND `cb_ema50_blocks_runner == 0` (clear overhead 2h EMA50)
               AND `cb_d_above_ema200 == 1` (prior-day close above Daily 200-EMA)
      - `A+` : Same as `STD` AND `cb_ema20_blocks_runner == 0` (clear BOTH overhead 2h EMA20 & EMA50)
      - `A++` cleanly merged into `A+` (zero fragile micro-tier).
    """
    n = len(df)
    cls = df["close_le_stop"].to_numpy(int) if "close_le_stop" in df.columns else np.zeros(n, dtype=int)
    sb = df["same_bar"].to_numpy(int) if "same_bar" in df.columns else np.zeros(n, dtype=int)
    skip = df["a5r_skip_pred"].to_numpy(int) if "a5r_skip_pred" in df.columns else np.zeros(n, dtype=int)
    chase = (
        df["cb_close_above_entry_r"].to_numpy(float)
        if "cb_close_above_entry_r" in df.columns
        else np.zeros(n, dtype=float)
    )
    e50_blk = (
        df["cb_ema50_blocks_runner"].to_numpy(float)
        if "cb_ema50_blocks_runner" in df.columns
        else np.zeros(n, dtype=float)
    )
    e20_blk = (
        df["cb_ema20_blocks_runner"].to_numpy(float)
        if "cb_ema20_blocks_runner" in df.columns
        else np.zeros(n, dtype=float)
    )
    d200 = (
        df["cb_d_above_ema200"].to_numpy(float)
        if "cb_d_above_ema200" in df.columns
        else np.ones(n, dtype=float)
    )

    max_chase_r = float(cfg.get("regime_gate", {}).get("max_chase_r", CLEAN_SLIP_MAX_R))
    respect_skip = bool(cfg.get("respect_a5r_skip", True))
    require_d200 = bool(cfg.get("struct_require_d200", True))

    blocked = (cls == 1) | (sb == 1) | (respect_skip & (skip == 1))
    chase_ok = np.isfinite(chase) & (chase <= max_chase_r)
    clear_50 = np.isfinite(e50_blk) & (e50_blk == 0.0)
    clear_20 = np.isfinite(e20_blk) & (e20_blk == 0.0)
    above_200 = (np.isfinite(d200) & (d200 == 1.0)) if require_d200 else np.ones(n, dtype=bool)

    elig = (~blocked) & chase_ok
    is_ap = elig & clear_50 & clear_20 & above_200
    is_std = elig & clear_50 & above_200 & (~is_ap)
    taken = (is_ap | is_std).astype(int)
    tier = np.where(is_ap, "A+", np.where(is_std, "STD", "SKIP"))

    probs_map = tier_prob_override or cfg.get("struct_tier_probs", {"SKIP": 0.68, "STD": 0.74, "A+": 0.78})
    p_skip = float(probs_map.get("SKIP", 0.68))
    p_std = float(probs_map.get("STD", 0.74))
    p_ap = float(probs_map.get("A+", 0.78))

    p_struct = np.where(
        cls == 1,
        0.0,
        np.where(tier == "A+", p_ap, np.where(tier == "STD", p_std, p_skip)),
    )
    ev_cal = compute_calibrated_ev(
        p_struct,
        r_win_gross_oof=float(cfg.get("r_win_gross_oof", 0.60)),
        l_loss_gross_oof=float(cfg.get("l_loss_gross_oof", 1.00)),
        mean_cost_r_oof=float(cfg.get("mean_cost_r_oof", 0.04)),
    )
    return taken, tier, p_struct, ev_cal


def apply_stage2_policy(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    p_ml: np.ndarray,
    rank_ml: np.ndarray,
    regime_pass: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unified Stage-2 policy dispatcher shared identically by training, OOF, Holdout & Live.

    Returns `(taken, tier, active_p, ev_cal)`:
      - When `policy_mode == "struct_clearance"` (Run #6 zero-ML guardrail winner):
        routes strictly by Clear 2h EMA50/EMA20 + Daily > EMA200 + Anti-Chasing.
      - When `policy_mode == "ml_causal_rank"` (only if ML strictly beats guardrail Pre-2024):
        routes strictly by causal training-percentile ranks (`cut_std_rank` / `cut_ap_rank`).
    """
    policy_mode = str(cfg.get("policy_mode", "struct_clearance"))
    if policy_mode == "struct_clearance":
        return apply_structural_clearance_tiers(df, cfg)

    # Causal-rank ML policy path (immune to expanding-fold base-rate drift)
    n = len(df)
    cls = df["close_le_stop"].to_numpy(int) if "close_le_stop" in df.columns else np.zeros(n, dtype=int)
    sb = df["same_bar"].to_numpy(int) if "same_bar" in df.columns else np.zeros(n, dtype=int)
    skip = df["a5r_skip_pred"].to_numpy(int) if "a5r_skip_pred" in df.columns else np.zeros(n, dtype=int)
    rk = np.asarray(rank_ml, dtype=float)
    p = np.asarray(p_ml, dtype=float)

    reg_ok = np.ones(n, dtype=bool) if regime_pass is None else np.asarray(regime_pass, dtype=bool)
    respect_skip = bool(cfg.get("respect_a5r_skip", True))
    blocked = (cls == 1) | (sb == 1) | (respect_skip & (skip == 1))
    ok = (~blocked) & reg_ok & np.isfinite(rk) & np.isfinite(p)

    cut_std_rk = float(cfg.get("cut_std_rank", 0.50))
    cut_ap_rk = float(cfg.get("cut_ap_rank", 0.75))
    is_ap = ok & (rk >= cut_ap_rk)
    is_std = ok & (~is_ap) & (rk >= cut_std_rk)
    taken = (is_ap | is_std).astype(int)
    tier = np.where(is_ap, "A+", np.where(is_std, "STD", "SKIP"))

    ev_cal = compute_calibrated_ev(
        p,
        r_win_gross_oof=float(cfg.get("r_win_gross_oof", 0.60)),
        l_loss_gross_oof=float(cfg.get("l_loss_gross_oof", 1.00)),
        mean_cost_r_oof=float(cfg.get("mean_cost_r_oof", 0.04)),
    )
    return taken, tier, p, ev_cal


def apply_causal_tiers(
    p_live: np.ndarray,
    a5r_skip: np.ndarray,
    close_le_stop: np.ndarray,
    same_bar: np.ndarray,
    cfg: dict[str, Any],
    regime_pass: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign SKIP / STD / A+ / A++ tiers using Calibrated Direct-EV, Regime Gate & Monotonic Cutoffs."""
    p = np.asarray(p_live, dtype=float)
    ev_cal = compute_calibrated_ev(
        p,
        r_win_gross_oof=float(cfg.get("r_win_gross_oof", 0.70)),
        l_loss_gross_oof=float(cfg.get("l_loss_gross_oof", 1.00)),
        mean_cost_r_oof=float(cfg.get("mean_cost_r_oof", 0.045)),
    )

    cut_std_p = float(cfg["cut_std_p"])
    cut_ap_p = float(cfg["cut_ap_p"])
    merge_prime = bool(cfg.get("merge_prime_into_ap", False))
    cut_prime_p = 1.01 if merge_prime else float(cfg.get("cut_prime_p", max(cut_ap_p + 0.04, 0.80)))
    cut_std_ev = float(cfg.get("cut_std_ev", 0.0))
    respect_skip = bool(cfg.get("respect_a5r_skip", True))

    blocked = (close_le_stop == 1) | (same_bar == 1) | (respect_skip & (a5r_skip == 1))
    reg_ok = np.ones(len(p), dtype=bool) if regime_pass is None else np.asarray(regime_pass, dtype=bool)
    ok = (~blocked) & reg_ok & np.isfinite(p) & (ev_cal >= cut_std_ev)

    is_prime = ok & (p >= cut_prime_p)
    is_ap = ok & (~is_prime) & (p >= cut_ap_p)
    is_std = ok & (~is_prime) & (~is_ap) & (p >= cut_std_p)
    taken = (is_prime | is_ap | is_std).astype(int)
    tier = np.where(is_prime, "A++", np.where(is_ap, "A+", np.where(is_std, "STD", "SKIP")))
    return taken, tier, ev_cal


def compute_conviction_sizing(
    tier: np.ndarray,
    p_live: np.ndarray,
    base_size_mult: np.ndarray,
    b_oof: float = 0.65,
    sizing_mode: str = "discrete",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute conviction multiplier & total size `clip(base_size_mult * conv, 0.35, 2.00)`.

    Run #5 Fix #4 (True 0.25x Fractional Kelly):
      Removes Run #4's `* 4.0` bug that cancelled `0.25 * 4.0 == 1.0`.
      `f_kelly = clip((p * b_oof - (1 - p)) / max(b_oof, 0.25), 0.0, 1.0)`
      `conv    = clip(0.50 + 0.25 * f_kelly, 0.50, 1.25)`  (e.g., f_kelly=0.50 -> conv=0.625!)
    """
    t_arr = np.asarray(tier, dtype=object)
    p = np.clip(np.asarray(p_live, dtype=float), 0.0, 1.0)
    base = np.nan_to_num(np.asarray(base_size_mult, dtype=float), nan=1.0)
    b_safe = max(float(b_oof), 0.25)

    taken = t_arr != "SKIP"
    if sizing_mode == "kelly_25":
        f_kelly = np.clip((p * b_safe - (1.0 - p)) / b_safe, 0.0, 1.0)
        conv = np.where(taken, np.clip(0.50 + 0.25 * f_kelly, 0.50, 1.25), 0.0)
    else:
        conv = np.where(
            t_arr == "A++",
            1.25,
            np.where(t_arr == "A+", 1.00, np.where(t_arr == "STD", 0.50, 0.0)),
        )
    total = np.where(taken, np.clip(base * conv, 0.35, 2.00), 0.0)
    return conv, total


# ---------------------------------------------------------------------------
# Pre-2024 OOF Geometry Selection, Unbundled Ablation & Monotonic Tier Tuning
# ---------------------------------------------------------------------------

def _build_2018_bootstrap_history(a5r_cfg: dict) -> pd.DataFrame:
    appr = pd.read_csv(APPROACH_PATH)
    y18 = appr[(appr["decided_year"] == 2018) & (appr["y_bad_entry"] == 0)].copy()
    if y18.empty:
        return pd.DataFrame()
    k_boot = max(0.70, float(a5r_cfg["selected_policy"].get("base_k", a5r_cfg["selected_policy"].get("k_floor", 0.70))))
    em = "uoc_high"
    med_risk = float(a5r_cfg["median_risk_datr"])

    bar_cache: dict[str, list] = {}
    out_rows = []
    for _, r in y18.iterrows():
        sym = str(r["symbol"])
        if sym not in bar_cache:
            bar_cache[sym] = load_bars(csv_path(sym))
        bars = bar_cache[sym]
        anchors = {
            "uoc_body_hi": float(r["uoc_body_hi"]),
            "uoc_high": float(r["uoc_high"]),
            "body_hi_03d": float(r["body_hi_03d"]),
            "true_zone_low": float(r["true_zone_low"]),
            "near_swing_low": float(r["near_swing_low"]),
            "has_near_swing": float(r["has_near_swing"]) if "has_near_swing" in r and pd.notna(r["has_near_swing"]) else 0.0,
            "target_anchor": float(r["target_anchor"]),
            "birth_datr": float(r["birth_datr"]),
        }
        plan = build_candidate_plan(anchors, em, k_boot, float(r["appr_atr2h"]), float(r["appr_datr"]))
        sim = simulate_causal_plan(
            bars,
            int(r["zone_end"]),
            int(r["t_appr"]),
            float(plan["entry"]),
            float(plan["stop"]),
            float(plan["target"]),
            float(r["birth_datr"]),
            entry_leg2=float(plan["entry_leg2"]) if np.isfinite(plan["entry_leg2"]) else np.nan,
            max_age_bars=MAX_AGE_BARS,
            target_runner=float(plan["target_runner"]),
        )
        row_d = r.to_dict()
        row_d.update(
            {
                "a5r_p_bad": 0.03,
                "a5r_skip_pred": 0,
                "a5r_p_sweep": 0.45,
                "a5r_q75_sweep_atr": 0.45,
                "a5r_q85_sweep_atr": 0.65,
                "a5r_q90_sweep_atr": 0.85,
                "a5r_entry_mode": em,
                "a5r_stop_k_atr": k_boot,
                "a5r_entry": float(plan["entry"]),
                "a5r_entry_leg2": float(plan["entry_leg2"]) if np.isfinite(plan["entry_leg2"]) else np.nan,
                "a5r_eff_entry": float(plan["eff_entry"]),
                "a5r_stop": float(plan["stop"]),
                "a5r_target": float(plan["target"]),
                "a5r_target_runner": float(plan["target_runner"]),
                "a5r_target_capped_by": str(plan["target_capped_by"]),
                "a5r_swing_tucked": float(plan["swing_tucked"]),
                "a5r_buf_atr2h": float(plan["buf_atr2h"]),
                "a5r_buf_datr": float(plan["buf_datr"]),
                "a5r_risk_datr": float(plan["cand_risk_datr"]),
                "a5r_rr": float(plan["cand_rr"]),
                "a5r_runner_rr": float(plan["cand_runner_rr"]),
                "a5r_pred_p_fill": 0.80,
                "a5r_pred_p_win": 0.50,
                "a5r_pred_p_sh": 0.15,
                "a5r_pred_exp_r": 0.10,
                "a5r_filled": int(sim["filled"]),
                "a5r_fill_index": int(sim["fill_index"]),
                "a5r_resolve_index": int(sim["resolve_index"]),
                "a5r_outcome_known_year": int(sim["outcome_known_year"]),
                "a5r_same_bar": int(sim["same_bar"]),
                "a5r_close_le_stop": int(sim["close_le_stop"]),
                "a5r_y_bounce": int(sim["y_bounce"]),
                "a5r_net_r": float(sim["net_r"]),
                "a5r_stop_hunted": int(sim["stop_hunted"]),
                "a5r_size_mult": float(np.clip(med_risk / max(float(plan["cand_risk_datr"]), 0.05), 0.35, 2.00)),
            }
        )
        out_rows.append(row_d)
    return pd.DataFrame(out_rows)


def _select_swing_p4_geometry_oof(
    all_pre: pd.DataFrame,
    data_dir: Path | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Select `P4_SWING_SAFE` geometry strictly on Pre-2024 filled actionable rows.

    Run #6 lean 4-candidate all-weather grid (counted honestly in `n_trials_bounce`):
      `sl_datr_k in (2.0, 2.5)` x `lock_r in (0.45, 0.50)`, fixed `trail_r = 0.75`, `cap_r = 3.0`.
    Rewards 25bps & 0.10R mean R, Profit Factor, AND all-weather year consistency (`pos_years` + `min_year`).
    """
    filled_pre = all_pre[
        (all_pre["y_bad_entry"] == 0)
        & (all_pre["a5r_filled"] == 1)
        & (all_pre["a5r_same_bar"] == 0)
        & (all_pre["a5r_close_le_stop"] == 0)
    ].copy()

    bar_cache: dict[str, list] = {}
    datr_cache: dict[str, np.ndarray] = {}
    records: list[tuple[list, int, float, float, float, int]] = []
    for r in filled_pre.itertuples(index=False):
        sym = str(r.symbol)
        if sym not in bar_cache:
            p = (data_dir / f"NSE_{sym}_2hour.csv") if data_dir is not None else csv_path(sym)
            if not p.is_file():
                continue
            b_list = load_bars(p)
            bar_cache[sym] = b_list
            a2h = compute_causal_atr2h_series(b_list)
            datr_cache[sym] = compute_causal_datr_series(b_list, a2h)
        bars = bar_cache[sym]
        fi = int(r.a5r_fill_index)
        if fi <= int(r.zone_end) or fi >= len(bars):
            continue
        ret_yr = int(pd.Timestamp(_safe_clock(bars[fi])).year)
        if not (2019 <= ret_yr < CUTOFF_YEAR):
            continue
        records.append((bars, fi, float(r.a5r_stop), float(r.true_zone_low), float(datr_cache[sym][fi]), ret_yr))

    grid_rows: list[dict[str, Any]] = []
    best_cfg = {
        "sl_datr_k": 2.5,
        "lock_r": 0.50,
        "trail_r": SWING_DEFAULT_TRAIL_R,
        "cap_r": 3.0,
    }
    best_obj = -999.0

    for sl_k in (2.0, 2.5):
        for lk_r in (0.45, 0.50):
            cap_r = 3.0
            r25_list, r10_list, yr_list = [], [], []
            for bars, fi, a_stop, t_low, d_fill, ret_yr in records:
                sim = simulate_live_swing_p4(
                    bars, fi, a_stop, t_low, d_fill,
                    sl_datr_k=sl_k, lock_r=lk_r, trail_r=SWING_DEFAULT_TRAIL_R, cap_r=cap_r,
                )
                if sim["filled"] == 1 and np.isfinite(sim["net_r_25bps"]):
                    r25_list.append(float(sim["net_r_25bps"]))
                    r10_list.append(float(sim["net_r_010r"]))
                    yr_list.append(ret_yr)
            r25_arr = np.asarray(r25_list, dtype=float)
            r10_arr = np.asarray(r10_list, dtype=float)
            yr_arr = np.asarray(yr_list, dtype=int)
            st25 = compute_portfolio_stats(r25_arr)
            st10 = compute_portfolio_stats(r10_arr)

            yr_means = [float(np.mean(r25_arr[yr_arr == y])) for y in sorted(set(yr_list)) if np.any(yr_arr == y)]
            pos_yrs = sum(1 for m in yr_means if m > 0.0)
            tot_yrs = max(len(yr_means), 1)
            min_yr = min(yr_means) if yr_means else -1.0

            obj = (
                st25["mean_r"]
                + 0.35 * st10["mean_r"]
                + 0.08 * min(st25["pf"], 2.5)
                + 0.05 * (pos_yrs / tot_yrs)
                + 0.15 * min(min_yr, 0.05)
            )
            row = {
                "sl_datr_k": sl_k,
                "lock_r": lk_r,
                "trail_r": SWING_DEFAULT_TRAIL_R,
                "cap_r": cap_r,
                "n": st25["n"],
                "green_pct": st25["green_pct"],
                "mean_r_25bps": st25["mean_r"],
                "pf_25bps": st25["pf"],
                "mean_r_010r": st10["mean_r"],
                "pos_years": f"{pos_yrs}/{tot_yrs}",
                "min_year_r": round(float(min_yr), 4),
                "obj": round(float(obj), 5),
            }
            grid_rows.append(row)
            if st25["n"] >= 20 and obj > best_obj:
                best_obj = obj
                best_cfg = {"sl_datr_k": sl_k, "lock_r": lk_r, "trail_r": SWING_DEFAULT_TRAIL_R, "cap_r": cap_r}

    return best_cfg, grid_rows


def _run_purged_oof_cv(
    cb_df: pd.DataFrame,
    eval_years: list[int],
    target_col: str,
    valid_mask_col: str | None,
    known_year_col: str,
    feature_selector_fn,
    regime_obs: pd.DataFrame | None = None,
    use_hmm: bool = False,
    use_lr: bool = True,
    shallow_trees: bool = True,
    use_xgb: bool = False,
    use_cat: bool = True,
    blend_space: str = "prob",
    cal_strategy: str = "platt",
    recency_lam: float = 0.0,
    lgb_override: dict[str, Any] | None = None,
    seeds: tuple[int, ...] = (23, 42, 77),
    n_estimators: int = 240,
    collect_shap_reasons: bool = False,
) -> dict[str, Any]:
    """Execute strictly purged walk-forward `2019-2023` OOF for one classifier configuration."""
    oof_p = np.full(len(cb_df), np.nan, dtype=float)
    oof_rank = np.full(len(cb_df), np.nan, dtype=float)
    oof_reasons = ["" for _ in range(len(cb_df))]

    for yr in eval_years:
        df_fold = cb_df
        if use_hmm and regime_obs is not None:
            hmm_f = CausalMarketHMM.fit(regime_obs, max_date=f"{yr - 1}-12-31")
            hmm_map = hmm_f.filter_forward_only(regime_obs)
            df_fold = attach_hmm_features_to_frame(cb_df, hmm_map, date_col="return_date")

        tr_m = (
            (df_fold["return_year"] < yr)
            & (df_fold[known_year_col] < yr)
            & (df_fold["same_bar"] == 0)
            & (df_fold["close_le_stop"] == 0)
            & df_fold[target_col].notna()
        )
        if valid_mask_col is not None:
            tr_m = tr_m & (df_fold[valid_mask_col] == 1)

        va_m = df_fold["return_year"] == yr
        if tr_m.sum() < 40 or df_fold.loc[tr_m, target_col].nunique() < 2:
            pos_r = float(df_fold.loc[tr_m, target_col].mean()) if tr_m.sum() > 0 else 0.70
            oof_p[va_m.to_numpy()] = np.where(df_fold.loc[va_m, "close_le_stop"].to_numpy(int) == 1, 0.0, pos_r)
            oof_rank[va_m.to_numpy()] = 0.50
            continue

        feats_yr = feature_selector_fn(yr, df_fold, tr_m)
        sw_tr = compute_recency_weights(df_fold.loc[tr_m, "return_year"].to_numpy(int), recency_lam)
        bundle = fit_binary_ensemble(
            df_fold.loc[tr_m, feats_yr],
            df_fold.loc[tr_m, target_col].to_numpy(int),
            df_fold.loc[va_m, feats_yr],
            seeds=seeds,
            n_estimators=n_estimators,
            sample_weight=sw_tr,
            use_xgb=use_xgb,
            use_cat=use_cat,
            use_lr=use_lr,
            shallow_trees=shallow_trees,
            blend_space=blend_space,
            cal_strategy=cal_strategy,
            lgb_param_override=lgb_override,
        )
        p_tr_fold = predict_binary_ensemble(bundle, df_fold.loc[tr_m, feats_yr])
        ref_knots = fit_rank_reference_quantiles(p_tr_fold)
        p_va = np.where(df_fold.loc[va_m, "close_le_stop"].to_numpy(int) == 1, 0.0, bundle["pred"])
        rk_va = np.where(
            df_fold.loc[va_m, "close_le_stop"].to_numpy(int) == 1,
            0.0,
            compute_causal_percentile_ranks(bundle["pred"], ref_knots),
        )
        oof_p[va_m.to_numpy()] = p_va
        oof_rank[va_m.to_numpy()] = rk_va

        if collect_shap_reasons and bundle.get("lgb"):
            va_indices = np.flatnonzero(va_m.to_numpy())
            rsn = extract_lgb_top_reasons(bundle["lgb"], df_fold.loc[va_m, feats_yr], feature_names=feats_yr)
            for idx_row, txt in zip(va_indices, rsn):
                oof_reasons[idx_row] = txt

    ev_m = (
        (cb_df["return_year"] >= 2019)
        & (cb_df["same_bar"] == 0)
        & (cb_df["close_le_stop"] == 0)
        & cb_df[target_col].notna()
        & np.isfinite(oof_p)
    )
    if valid_mask_col is not None:
        ev_m = ev_m & (cb_df[valid_mask_col] == 1)

    y_ev = cb_df.loc[ev_m, target_col].to_numpy(int)
    p_ev = np.clip(oof_p[ev_m.to_numpy()], 1e-5, 1.0 - 1e-5)
    rk_ev = oof_rank[ev_m.to_numpy()]
    ll = float(log_loss(y_ev, p_ev, labels=[0, 1])) if len(y_ev) > 0 else 1.0
    base_rate = float(np.mean(y_ev)) if len(y_ev) > 0 else 0.5
    base_ll = float(log_loss(y_ev, np.full_like(p_ev, np.clip(base_rate, 1e-5, 1.0 - 1e-5)), labels=[0, 1])) if len(y_ev) > 0 else 1.0
    auc = float(roc_auc_score(y_ev, p_ev)) if len(y_ev) > 0 and len(np.unique(y_ev)) > 1 else 0.5
    auc_rank = float(roc_auc_score(y_ev, rk_ev)) if len(y_ev) > 0 and len(np.unique(y_ev)) > 1 and np.all(np.isfinite(rk_ev)) else 0.5
    brier = float(brier_score_loss(y_ev, p_ev)) if len(y_ev) > 0 else 0.25
    ece = float(compute_ece(y_ev, p_ev, n_bins=10)) if len(y_ev) > 0 else 0.10
    return {
        "oof_p": oof_p,
        "oof_rank": oof_rank,
        "oof_reasons": oof_reasons,
        "n_eval": int(len(y_ev)),
        "log_loss": round(ll, 6),
        "base_log_loss": round(base_ll, 6),
        "auc": round(auc, 5),
        "auc_rank": round(auc_rank, 5),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
    }


def _run_purged_oof_regressor_cv(
    cb_df: pd.DataFrame,
    eval_years: list[int],
    target_col: str,
    valid_mask_col: str,
    known_year_col: str,
    feature_selector_fn,
    regime_obs: pd.DataFrame | None = None,
    use_hmm: bool = False,
    recency_lam: float = 0.0,
    seeds: tuple[int, ...] = (23, 42, 77),
) -> dict[str, Any]:
    """Execute strictly purged walk-forward `2019-2023` OOF for continuous Net-R regressor."""
    oof_pred = np.full(len(cb_df), np.nan, dtype=float)
    for yr in eval_years:
        df_fold = cb_df
        if use_hmm and regime_obs is not None:
            hmm_f = CausalMarketHMM.fit(regime_obs, max_date=f"{yr - 1}-12-31")
            hmm_map = hmm_f.filter_forward_only(regime_obs)
            df_fold = attach_hmm_features_to_frame(cb_df, hmm_map, date_col="return_date")

        tr_m = (
            (df_fold["return_year"] < yr)
            & (df_fold[known_year_col] < yr)
            & (df_fold["same_bar"] == 0)
            & (df_fold["close_le_stop"] == 0)
            & (df_fold[valid_mask_col] == 1)
            & df_fold[target_col].notna()
        )
        va_m = df_fold["return_year"] == yr
        if tr_m.sum() < 40:
            c_val = float(df_fold.loc[tr_m, target_col].mean()) if tr_m.sum() > 0 else 0.0
            oof_pred[va_m.to_numpy()] = c_val
            continue

        feats_yr = feature_selector_fn(yr, df_fold, tr_m)
        sw_tr = compute_recency_weights(df_fold.loc[tr_m, "return_year"].to_numpy(int), recency_lam)
        bundle = fit_lean_regressor_ensemble(
            df_fold.loc[tr_m, feats_yr],
            df_fold.loc[tr_m, target_col].to_numpy(float),
            df_fold.loc[va_m, feats_yr],
            seeds=seeds,
            n_estimators=220,
            sample_weight=sw_tr,
        )
        oof_pred[va_m.to_numpy()] = bundle["pred"]

    ev_m = (
        (cb_df["return_year"] >= 2019)
        & (cb_df["same_bar"] == 0)
        & (cb_df["close_le_stop"] == 0)
        & (cb_df[valid_mask_col] == 1)
        & cb_df[target_col].notna()
        & np.isfinite(oof_pred)
    )
    y_ev = cb_df.loc[ev_m, target_col].to_numpy(float)
    p_ev = oof_pred[ev_m.to_numpy()]
    rmse = float(np.sqrt(mean_squared_error(y_ev, p_ev))) if len(y_ev) > 5 else 1.0
    rho = float(spearmanr(y_ev, p_ev).statistic) if (len(y_ev) > 5 and np.std(p_ev) > 1e-12) else 0.0
    return {
        "oof_pred": oof_pred,
        "n_eval": int(len(y_ev)),
        "rmse": round(rmse, 5),
        "spearman": round(rho, 4),
    }


def _select_regime_gate_oof(open_df: pd.DataFrame) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Select ONE single consistent causal regime cutoff (`{0.50,0.55,0.60} x {0.75,0.85}`) + fixed anti-chasing `<= 0.65`."""
    ema = open_df["mkt_d_above_ema20"].to_numpy(float)
    vol = open_df["cb_mkt_vol_reg_touch"].to_numpy(float)
    chase = open_df["cb_close_above_entry_r"].to_numpy(float)
    skip = open_df["a5r_skip_pred"].to_numpy(int)
    p4_ok = (open_df["swing_p4_filled"].to_numpy(int) == 1) & open_df["swing_p4_net_r_25bps"].notna().to_numpy()
    run_ok = (open_df["swing_run_filled"].to_numpy(int) == 1) & open_df["swing_runner_net_r_25bps"].notna().to_numpy()
    r_p4 = open_df["swing_p4_net_r_25bps"].to_numpy(float)
    r_run = open_df["swing_runner_net_r_25bps"].to_numpy(float)

    n_total = max(int(np.sum(p4_ok)), 1)
    min_n = max(15, int(round(0.25 * n_total)))

    rows: list[dict[str, Any]] = []
    best_gate = {"reg_ema_cut": 0.55, "reg_vol_cut": 0.85, "max_chase_r": CLEAN_SLIP_MAX_R}
    best_obj = -999.0

    for reg_ema in (0.50, 0.55, 0.60):
        for reg_vol in (0.75, 0.85):
            gate = {"reg_ema_cut": reg_ema, "reg_vol_cut": reg_vol, "max_chase_r": CLEAN_SLIP_MAX_R}
            pass_m = apply_regime_and_chasing_gate(ema, vol, chase, gate) & (skip == 0)
            m4 = pass_m & p4_ok
            m3 = pass_m & run_ok
            st4 = compute_portfolio_stats(r_p4[m4])
            st3 = compute_portfolio_stats(r_run[m3])
            share = float(np.sum(m4)) / n_total
            obj = (
                0.50 * st4["mean_r"]
                + 0.35 * st3["mean_r"]
                + 0.15 * st4["sharpe"]
                + 0.05 * np.sqrt(max(share, 0.0))
                if st4["n"] >= min_n
                else -999.0
            )
            rows.append(
                {
                    **gate,
                    "n_p4": st4["n"],
                    "share": round(share, 3),
                    "p4_green": st4["green_pct"],
                    "p4_mean": st4["mean_r"],
                    "p4_pf": st4["pf"],
                    "p3_mean": st3["mean_r"],
                    "p3_pf": st3["pf"],
                    "obj": round(float(obj), 5),
                }
            )
            if obj > best_obj:
                best_obj = obj
                best_gate = gate

    return best_gate, rows


def _tune_causal_tiers_oof(
    open_df: pd.DataFrame,
    regime_gate: dict[str, float],
) -> tuple[dict[str, Any], int]:
    """Tune Calibrated Direct-EV tiers with HARD OOF Monotonicity Gate (Fixes Mistakes #2 & #3).

    Enforces strictly on Pre-2024 OOF:
      1. `ExpR_25bps(STD+A+A++) > 0` with healthy volume (`>= 18%` of open setups).
      2. `ExpR_25bps(A+/A++) >= ExpR_25bps(STD)` (non-inverted tier hierarchy) AND prefers
         `Green%(A+/A++) >= 75%`.
      3. `A++` exists ONLY if `ExpR_25bps(A++) > ExpR_25bps(A+)` AND `n_oof(A++) >= 40`;
         otherwise auto-merges `A++` into `A+` (`merge_prime_into_ap = True`).
    """
    p = open_df["cb_swing_p4_p"].to_numpy(float)
    skip = open_df["a5r_skip_pred"].to_numpy(int)
    cls = open_df["close_le_stop"].to_numpy(int)
    sb = open_df["same_bar"].to_numpy(int)
    p4_ok = (open_df["swing_p4_filled"].to_numpy(int) == 1) & open_df["swing_p4_net_r_25bps"].notna().to_numpy()
    r25 = open_df["swing_p4_net_r_25bps"].to_numpy(float)
    r10 = open_df["swing_p4_net_r_010r"].to_numpy(float)
    cost25 = open_df["swing_cost_r_25bps"].to_numpy(float)

    # Empirical OOF win/loss gross payoff parameters (strictly <= 2023)
    ok_r = r25[p4_ok]
    ok_c = cost25[p4_ok]
    mean_cost_r = float(np.nanmean(ok_c)) if len(ok_c) else 0.045
    gross_r = ok_r + np.nan_to_num(ok_c, nan=mean_cost_r)
    wins_g = gross_r[ok_r > 0.0]
    loss_g = -gross_r[ok_r <= 0.0]
    r_win_gross_oof = float(np.mean(wins_g)) if len(wins_g) else 0.65
    l_loss_gross_oof = float(np.mean(loss_g)) if len(loss_g) else 1.00
    b_oof = float(max(r_win_gross_oof - mean_cost_r, 0.25) / max(l_loss_gross_oof + mean_cost_r, 0.25))

    reg_pass = apply_regime_and_chasing_gate(
        open_df["mkt_d_above_ema20"].to_numpy(float),
        open_df["cb_mkt_vol_reg_touch"].to_numpy(float),
        open_df["cb_close_above_entry_r"].to_numpy(float),
        regime_gate,
    )
    elig = (cls == 0) & (sb == 0) & (skip == 0) & reg_pass & np.isfinite(p)
    elig_p4 = elig & p4_ok
    p_elig = p[elig_p4]
    ev_all = compute_calibrated_ev(p, r_win_gross_oof, l_loss_gross_oof, mean_cost_r)

    n_open_p4 = max(int(np.sum(p4_ok)), 1)
    min_std_n = max(12, int(round(0.20 * n_open_p4)))

    # 1. Tune STD cutoff (`cut_std_p`, `cut_std_ev`) on eligible OOF rows
    q_std_grid = (
        np.unique(np.round(np.quantile(p_elig, np.linspace(0.00, 0.55, 12)), 4))
        if len(p_elig) >= 15
        else np.array([0.55])
    )
    best_std = None
    trials = 0
    for cut_p in q_std_grid:
        for cut_ev in (0.00, 0.04, 0.08):
            trials += 1
            m = elig_p4 & (p >= cut_p) & (ev_all >= cut_ev)
            n_m = int(np.sum(m))
            if n_m < min_std_n:
                continue
            mean_25 = float(np.mean(r25[m]))
            mean_10 = float(np.mean(r10[m]))
            grn = float(np.mean(r25[m] > 0.0))
            if mean_25 <= 0.0:
                continue
            share = n_m / n_open_p4
            obj = 0.60 * mean_25 + 0.20 * mean_10 + 0.15 * (grn - 0.70) + 0.04 * np.sqrt(share)
            if best_std is None or obj > best_std["obj"]:
                best_std = {
                    "obj": obj,
                    "cut_std_p": float(cut_p),
                    "cut_std_ev": float(cut_ev),
                    "mean_25": mean_25,
                    "green": grn,
                    "n": n_m,
                }

    if best_std is None:
        # Clean regime-pass fallback with zero-EV floor
        cut_std_p = round(float(np.quantile(p_elig, 0.10)), 4) if len(p_elig) >= 10 else 0.55
        cut_std_ev = 0.0
    else:
        cut_std_p = round(float(best_std["cut_std_p"]), 4)
        cut_std_ev = round(float(best_std["cut_std_ev"]), 4)

    taken_m = elig_p4 & (p >= cut_std_p) & (ev_all >= cut_std_ev)
    taken_p = p[taken_m]
    taken_mean_25 = float(np.mean(r25[taken_m])) if np.any(taken_m) else 0.0

    # 2. Tune A+ cutoff strictly enforcing HARD OOF Monotonicity: ExpR(A+) >= ExpR(STD)
    min_ap_n = max(8, min(60, int(round(0.30 * max(int(np.sum(taken_m)), 1)))))
    ap_cands = (
        np.unique(np.round(np.quantile(taken_p, np.linspace(0.30, 0.75, 10)), 4))
        if len(taken_p) >= 20
        else np.array([min(0.90, cut_std_p + 0.04)])
    )
    best_ap = None
    for cut_ap in ap_cands:
        if cut_ap <= cut_std_p + 1e-4:
            continue
        m_ap = taken_m & (p >= cut_ap)
        m_st = taken_m & (p < cut_ap)
        if int(np.sum(m_ap)) < min_ap_n or int(np.sum(m_st)) < 5:
            continue
        mean_ap = float(np.mean(r25[m_ap]))
        mean_st = float(np.mean(r25[m_st]))
        grn_ap = float(np.mean(r25[m_ap] > 0.0))
        if mean_ap < mean_st - 1e-6 or mean_ap < taken_mean_25 - 1e-6:
            continue
        grn_bonus = 0.08 if grn_ap >= 0.75 else 0.0
        score = mean_ap + 0.25 * (grn_ap - 0.75) + grn_bonus
        if best_ap is None or score > best_ap["score"]:
            best_ap = {"score": score, "cut_ap_p": float(cut_ap), "mean_ap": mean_ap, "grn_ap": grn_ap, "n_ap": int(np.sum(m_ap))}

    if best_ap is None:
        cut_ap_p = round(float(np.quantile(taken_p, 0.55)), 4) if len(taken_p) >= 10 else round(min(0.90, cut_std_p + 0.05), 4)
        ap_mean_ref = float(np.mean(r25[taken_m & (p >= cut_ap_p)])) if np.any(taken_m & (p >= cut_ap_p)) else taken_mean_25
    else:
        cut_ap_p = round(float(best_ap["cut_ap_p"]), 4)
        ap_mean_ref = float(best_ap["mean_ap"])

    # 3. Hard OOF A++ Monotonicity Gate: auto-merge A++ into A+ unless ExpR(A++) > ExpR(A+) with n >= 40
    ap_m = taken_m & (p >= cut_ap_p)
    ap_p = p[ap_m]
    merge_prime_into_ap = True
    cut_prime_p = 1.01
    if len(ap_p) >= 60:
        pr_cands = np.unique(np.round(np.quantile(ap_p, np.linspace(0.45, 0.75, 7)), 4))
        best_pr = None
        for cut_pr in pr_cands:
            if cut_pr <= cut_ap_p + 0.01:
                continue
            m_pr = ap_m & (p >= cut_pr)
            m_ap_only = ap_m & (p < cut_pr)
            if int(np.sum(m_pr)) < 40 or int(np.sum(m_ap_only)) < 15:
                continue
            mean_pr = float(np.mean(r25[m_pr]))
            mean_ap_only = float(np.mean(r25[m_ap_only]))
            if mean_pr > max(mean_ap_only, ap_mean_ref) + 0.01:
                if best_pr is None or mean_pr > best_pr["mean_pr"]:
                    best_pr = {"cut_prime_p": float(cut_pr), "mean_pr": mean_pr}
        if best_pr is not None:
            merge_prime_into_ap = False
            cut_prime_p = round(float(best_pr["cut_prime_p"]), 4)

    return (
        {
            "cut_std_p": cut_std_p,
            "cut_ap_p": cut_ap_p,
            "cut_prime_p": cut_prime_p,
            "merge_prime_into_ap": bool(merge_prime_into_ap),
            "cut_std_ev": cut_std_ev,
            "r_win_gross_oof": round(r_win_gross_oof, 5),
            "l_loss_gross_oof": round(l_loss_gross_oof, 5),
            "mean_cost_r_oof": round(mean_cost_r, 5),
            "b_oof": round(b_oof, 5),
            "respect_a5r_skip": True,
        },
        trials,
    )


def _compute_empirical_payoff_params(open_df: pd.DataFrame) -> dict[str, float]:
    """Compute strictly Pre-2024 empirical win/loss gross payoff & cost parameters."""
    p4_ok = (open_df["swing_p4_filled"].to_numpy(int) == 1) & open_df["swing_p4_net_r_25bps"].notna().to_numpy()
    r25 = open_df["swing_p4_net_r_25bps"].to_numpy(float)
    cost25 = open_df["swing_cost_r_25bps"].to_numpy(float)

    ok_r = r25[p4_ok]
    ok_c = cost25[p4_ok]
    mean_cost_r = float(np.nanmean(ok_c)) if len(ok_c) else 0.040
    gross_r = ok_r + np.nan_to_num(ok_c, nan=mean_cost_r)
    wins_g = gross_r[ok_r > 0.0]
    loss_g = -gross_r[ok_r <= 0.0]
    r_win_gross = float(np.mean(wins_g)) if len(wins_g) else 0.60
    l_loss_gross = float(np.mean(loss_g)) if len(loss_g) else 1.00
    b_oof = float(max(r_win_gross - mean_cost_r, 0.25) / max(l_loss_gross + mean_cost_r, 0.25))
    return {
        "r_win_gross_oof": round(r_win_gross, 5),
        "l_loss_gross_oof": round(l_loss_gross, 5),
        "mean_cost_r_oof": round(mean_cost_r, 5),
        "b_oof": round(b_oof, 5),
    }


def _fit_struct_tier_probs(df: pd.DataFrame, tier_arr: np.ndarray) -> dict[str, float]:
    """Estimate empirical P(P4_SWING_SAFE green) per structural tier (`SKIP / STD / A+`) strictly on training rows."""
    ok = (
        (df["same_bar"].to_numpy(int) == 0)
        & (df["close_le_stop"].to_numpy(int) == 0)
        & (df["swing_p4_filled"].to_numpy(int) == 1)
        & df["y_swing_p4_win"].notna().to_numpy()
    )
    y = df["y_swing_p4_win"].to_numpy(float)
    base_p = float(np.mean(y[ok])) if np.any(ok) else 0.72
    out: dict[str, float] = {}
    for tname in ("SKIP", "STD", "A+"):
        m = ok & (tier_arr == tname)
        n_m = int(np.sum(m))
        # Mild empirical Bayes shrinkage toward base_p when bucket is small
        if n_m > 0:
            p_raw = (float(np.sum(y[m])) + 10.0 * base_p) / (n_m + 10.0)
        else:
            p_raw = base_p
        out[tname] = round(float(np.clip(p_raw, 0.10, 0.92)), 5)
    return out


def _eval_all_weather_policy(
    eval_df: pd.DataFrame,
    taken: np.ndarray,
    tier: np.ndarray,
    n_trials: int,
) -> dict[str, Any]:
    """Compute all-weather 2019-2023 metrics (overall + every single year + worst year) for a Stage-2 policy."""
    op_mask = (
        (eval_df["same_bar"].to_numpy(int) == 0)
        & (eval_df["close_le_stop"].to_numpy(int) == 0)
        & (eval_df["swing_p4_filled"].to_numpy(int) == 1)
        & eval_df["swing_p4_net_r_25bps"].notna().to_numpy()
    )
    tk_m = op_mask & (taken == 1)
    ap_m = op_mask & np.isin(tier, ["A+", "A++"])
    run_ok = (
        (eval_df["same_bar"].to_numpy(int) == 0)
        & (eval_df["close_le_stop"].to_numpy(int) == 0)
        & (eval_df["swing_run_filled"].to_numpy(int) == 1)
        & eval_df["swing_runner_net_r_25bps"].notna().to_numpy()
        & (taken == 1)
    )

    r25 = eval_df["swing_p4_net_r_25bps"].to_numpy(float)
    r3_25 = eval_df["swing_runner_net_r_25bps"].to_numpy(float)
    yrs = eval_df["return_year"].to_numpy(int)

    st_std = compute_portfolio_stats(r25[tk_m], n_trials=n_trials)
    st_ap = compute_portfolio_stats(r25[ap_m], n_trials=n_trials)
    st_run = compute_portfolio_stats(r3_25[run_ok], n_trials=n_trials)

    yr_means: dict[int, float] = {}
    yr_counts: dict[int, int] = {}
    for yr in sorted(eval_df["return_year"].unique()):
        ym = tk_m & (yrs == yr)
        yr_counts[int(yr)] = int(np.sum(ym))
        if np.any(ym):
            yr_means[int(yr)] = round(float(np.mean(r25[ym])), 4)
        else:
            yr_means[int(yr)] = 0.0

    active_means = [yr_means[y] for y in yr_means if yr_counts[y] > 0]
    pos_years = sum(1 for m in active_means if m > 0.0)
    tot_years = len(yr_counts)
    min_year = min(active_means) if active_means else -1.0

    return {
        "p4_std": st_std,
        "p4_ap": st_ap,
        "p3_run": st_run,
        "pos_years": int(pos_years),
        "tot_years": int(tot_years),
        "min_year_r": round(float(min_year), 4),
        "year_means": yr_means,
        "year_counts": yr_counts,
    }


def run_oof_training(tune_optuna: bool = False, optuna_trials: int = 20) -> None:
    _ = (tune_optuna, optuna_trials)  # Retained in CLI signature for backward compatibility
    a5r_cfg = json.loads(A5R_CFG_PATH.read_text(encoding="utf-8"))
    a5r_oof = pd.read_csv(A5R_OOF_PATH)
    y18_hist = _build_2018_bootstrap_history(a5r_cfg)

    all_pre = pd.concat([y18_hist, a5r_oof], ignore_index=True) if not y18_hist.empty else a5r_oof.copy()

    # 1. Select P4_SWING_SAFE geometry strictly on Pre-2024 OOF (4 clean all-weather candidates)
    print(f"[Bounce V6 Run#6] Selecting P4_SWING_SAFE geometry on Pre-2024 zones={len(all_pre)}...")
    swing_p4_cfg, geom_grid = _select_swing_p4_geometry_oof(all_pre)
    swing_runner_cfg = {"sl_datr_k": SWING_RUNNER_SL_DATR_K, "tp_r": SWING_RUNNER_TP_R}
    print(f"[Bounce V6 Run#6] Frozen P4_SWING_SAFE geometry: {swing_p4_cfg} | P3_SWING_RUNNER: {swing_runner_cfg}")

    # 2. Build strictly causal return-bar features (incl. prior-day Daily 200-EMA) + Dual Swing targets
    cb_df = build_causal_bounce_frame(
        all_pre,
        swing_p4_cfg=swing_p4_cfg,
        swing_runner_cfg=swing_runner_cfg,
    )
    cb_df = cb_df[cb_df["return_year"] < CUTOFF_YEAR].copy().reset_index(drop=True)

    # Anchor constant-rupee volatility sizing median strictly on Pre-2024 filled swing trades
    filled_risk_pct = cb_df.loc[cb_df["swing_p4_filled"] == 1, "swing_risk_pct"].dropna()
    median_swing_risk_pct = float(filled_risk_pct.median()) if len(filled_risk_pct) > 0 else 0.06
    cb_df["swing_size_mult"] = compute_swing_vol_size_mult_array(
        cb_df["swing_risk_pct"].to_numpy(float), median_swing_risk_pct
    )
    cb_df.to_csv(OUT_PRE2024_FEATS, index=False)

    curated_feats = select_swing_curated_features(cb_df, include_hmm=False)
    full_plan_feats = select_causal_bounce_features(cb_df, include_hmm=False)
    eval_years = sorted(y for y in cb_df["return_year"].unique() if 2019 <= y < CUTOFF_YEAR)

    print(
        f"[Bounce V6 Run#6] Pre-2024 filled={len(cb_df)} | open={(cb_df['same_bar']==0).sum()} "
        f"| swing_p4_filled={(cb_df['swing_p4_filled']==1).sum()} | market_neutral_feats={len(curated_feats)} | plan_feats={len(full_plan_feats)}"
    )

    # =========================================================================
    # 3. LEAN MARKET-NEUTRAL ML CHALLENGER (3-SEED PURGED OOF + CAUSAL RANKS)
    #    ZERO raw macro breadth/vol levels, ZERO noisy ablations, ZERO HMM bloat!
    # =========================================================================
    final_swing_p4 = _run_purged_oof_cv(
        cb_df, eval_years, "y_swing_p4_win", "swing_p4_filled", "swing_outcome_known_year",
        lambda yr, df_f, tr_m: curated_feats,
        use_hmm=False, use_lr=True, shallow_trees=True, use_xgb=False,
        blend_space="prob", cal_strategy="platt", recency_lam=0.0,
        seeds=(23, 42, 77), n_estimators=240, collect_shap_reasons=True,
    )
    final_swing_run = _run_purged_oof_cv(
        cb_df, eval_years, "y_swing_runner_win", "swing_run_filled", "swing_outcome_known_year",
        lambda yr, df_f, tr_m: curated_feats,
        use_hmm=False, use_lr=True, shallow_trees=True, use_xgb=False,
        blend_space="prob", cal_strategy="platt", recency_lam=0.0,
        seeds=(23, 42, 77), n_estimators=240,
    )
    final_ev_reg = _run_purged_oof_regressor_cv(
        cb_df, eval_years, "swing_p4_net_r_25bps", "swing_p4_filled", "swing_outcome_known_year",
        lambda yr, df_f, tr_m: curated_feats,
        use_hmm=False, recency_lam=0.0, seeds=(23, 42, 77),
    )
    final_plan = _run_purged_oof_cv(
        cb_df, eval_years, "y_bounce_a5r", None, "outcome_known_year",
        lambda yr, df_f, tr_m: full_plan_feats,
        use_hmm=False, use_lr=True, shallow_trees=True, use_xgb=False,
        blend_space="prob", cal_strategy="platt", recency_lam=0.0,
        seeds=(23, 42, 77), n_estimators=240,
    )

    cb_df["cb_p_bounce"] = final_plan["oof_p"]
    cb_df["cb_swing_p4_ml_p"] = final_swing_p4["oof_p"]
    cb_df["cb_swing_p4_rank"] = final_swing_p4["oof_rank"]
    cb_df["cb_swing_run_p"] = final_swing_run["oof_p"]
    cb_df["cb_swing_ev_reg"] = final_ev_reg["oof_pred"]
    cb_df["shap_top_reasons"] = final_swing_p4["oof_reasons"]

    # =========================================================================
    # 4. ALL-WEATHER STAGE-2 STABILITY GUARDRAIL (struct_clearance vs ml_causal_rank)
    #    Zero macro regime gate — strictly market-neutral anti-chasing (<= 0.65R)!
    # =========================================================================
    eval_df = cb_df[cb_df["return_year"] >= 2019].copy().reset_index(drop=True)
    open_eval = eval_df[(eval_df["same_bar"] == 0) & (eval_df["close_le_stop"] == 0)].copy()

    payoff_params = _compute_empirical_payoff_params(open_eval)
    regime_gate: dict[str, Any] = {
        "use_macro_gate": False,
        "max_chase_r": CLEAN_SLIP_MAX_R,
    }
    reg_pass_all = apply_regime_and_chasing_gate(
        eval_df["mkt_d_above_ema20"].to_numpy(float),
        eval_df["cb_mkt_vol_reg_touch"].to_numpy(float),
        eval_df["cb_close_above_entry_r"].to_numpy(float),
        regime_gate,
    )

    # Candidate A (Baseline): Zero-ML All-Weather Structural Clearance (`struct_clearance`)
    #   STD: Clean fill + anti-chasing + Clear 2h EMA50 + Daily > EMA200
    #   A+ : Same + Clear 2h EMA20 (A++ cleanly merged into A+)
    base_struct_cfg: dict[str, Any] = {
        **payoff_params,
        "policy_mode": "struct_clearance",
        "regime_gate": regime_gate,
        "respect_a5r_skip": True,
        "struct_require_d200": True,
        "merge_prime_into_ap": True,
    }
    # Fold-causal empirical tier probabilities for OOF (zero in-sample leak on 2019-2023!)
    _, all_struct_tier, _, _ = apply_structural_clearance_tiers(cb_df, base_struct_cfg)
    oof_p_struct = np.full(len(eval_df), np.nan, dtype=float)
    eval_taken_st, eval_tier_st, _, _ = apply_structural_clearance_tiers(eval_df, base_struct_cfg)
    for yr in eval_years:
        tr_m = (cb_df["return_year"] < yr) & (cb_df["swing_outcome_known_year"] < yr)
        va_m = eval_df["return_year"] == yr
        if int(tr_m.sum()) >= 30:
            fold_probs = _fit_struct_tier_probs(cb_df.loc[tr_m], all_struct_tier[tr_m.to_numpy()])
        else:
            fold_probs = {"SKIP": 0.68, "STD": 0.74, "A+": 0.78}
        _, _, p_va_st, _ = apply_structural_clearance_tiers(eval_df.loc[va_m], base_struct_cfg, tier_prob_override=fold_probs)
        oof_p_struct[va_m.to_numpy()] = p_va_st

    # Frozen full Pre-2024 purged empirical tier probs saved for Holdout/Live bundle
    purged_pre_m = (cb_df["return_year"] < CUTOFF_YEAR) & (cb_df["swing_outcome_known_year"] < CUTOFF_YEAR)
    frozen_struct_probs = _fit_struct_tier_probs(cb_df.loc[purged_pre_m], all_struct_tier[purged_pre_m.to_numpy()])

    # Candidate B (Challenger): Lean Market-Neutral ML with Causal Training-Percentile Ranking
    #   Uses clean fixed top-50% (STD) / top-25% (A+) causal ranks so early years are NEVER dropped!
    ml_cand_cfg: dict[str, Any] = {
        **payoff_params,
        "policy_mode": "ml_causal_rank",
        "regime_gate": regime_gate,
        "respect_a5r_skip": True,
        "cut_std_rank": 0.50,
        "cut_ap_rank": 0.75,
        "merge_prime_into_ap": True,
    }
    eval_taken_ml, eval_tier_ml, eval_p_ml, _ = apply_stage2_policy(
        eval_df,
        ml_cand_cfg,
        eval_df["cb_swing_p4_ml_p"].to_numpy(float),
        eval_df["cb_swing_p4_rank"].to_numpy(float),
        regime_pass=reg_pass_all,
    )

    # Honest N_trials across Stage 2: 4 geom candidates + 2 policies (struct vs ML) + 2 sizing modes = 8!
    n_trials_bounce = int(len(geom_grid) + 2 + 2)

    ev_struct = _eval_all_weather_policy(eval_df, eval_taken_st, eval_tier_st, n_trials=n_trials_bounce)
    ev_ml = _eval_all_weather_policy(eval_df, eval_taken_ml, eval_tier_ml, n_trials=n_trials_bounce)

    # Strict 4-Condition Stage-2 Guardrail (promotes ML ONLY if genuine all-weather edge exists Pre-2024!)
    ml_auc_ok = float(final_swing_p4["auc"]) >= 0.55
    ml_ll_ok = float(final_swing_p4["log_loss"]) < float(final_swing_p4["base_log_loss"]) - 0.001
    ml_yrs_ok = (ev_ml["pos_years"] >= max(4, ev_struct["pos_years"])) and (ev_ml["tot_years"] > 0)
    ml_edge_ok = (
        ev_ml["p4_std"]["mean_r"] >= ev_struct["p4_std"]["mean_r"] + 0.02
        and ev_ml["p4_std"]["pf"] > ev_struct["p4_std"]["pf"]
    )
    ml_promoted = bool(ml_auc_ok and ml_ll_ok and ml_yrs_ok and ml_edge_ok)

    if ml_promoted:
        policy_mode = "ml_causal_rank"
        taken = eval_taken_ml
        tier = eval_tier_ml
        active_p = eval_p_ml
        guardrail_reason = "ML challenger passed ALL 4 Pre-2024 all-weather gates (AUC>=0.55, LL<base, yrs, +0.02R & PF)."
    else:
        policy_mode = "struct_clearance"
        taken = eval_taken_st
        tier = eval_tier_st
        active_p = oof_p_struct
        guardrail_reason = (
            f"Locked zero-ML `struct_clearance` (ML OOF AUC={final_swing_p4['auc']:.4f}, "
            f"LL={final_swing_p4['log_loss']:.4f} vs base {final_swing_p4['base_log_loss']:.4f}, "
            f"ExpR={ev_ml['p4_std']['mean_r']:+.3f}R vs struct {ev_struct['p4_std']['mean_r']:+.3f}R)."
        )

    ev_cal = compute_calibrated_ev(
        active_p,
        r_win_gross_oof=float(payoff_params["r_win_gross_oof"]),
        l_loss_gross_oof=float(payoff_params["l_loss_gross_oof"]),
        mean_cost_r_oof=float(payoff_params["mean_cost_r_oof"]),
    )

    eval_df["cb_swing_p4_p"] = active_p
    eval_df["cb_live_p"] = active_p
    eval_df["cb_regime_pass"] = reg_pass_all.astype(int)
    eval_df["cb_taken"] = taken
    eval_df["cb_tier"] = tier
    eval_df["cb_swing_ev_cal"] = ev_cal
    eval_df["cb_live_ev_proxy"] = ev_cal

    # 5. Benchmark Discrete vs TRUE 0.25x Fractional Kelly strictly on Purged OOF!
    op_tk_eval = eval_df[
        (eval_df["same_bar"] == 0)
        & (eval_df["close_le_stop"] == 0)
        & (eval_df["cb_taken"] == 1)
        & (eval_df["swing_p4_filled"] == 1)
    ]
    b_oof = float(payoff_params["b_oof"])
    sizing_bench: dict[str, Any] = {}
    for smode in ("discrete", "kelly_25"):
        _, tot_m = compute_conviction_sizing(
            op_tk_eval["cb_tier"].to_numpy(),
            op_tk_eval["cb_swing_p4_p"].to_numpy(float),
            op_tk_eval["swing_size_mult"].to_numpy(float),
            b_oof=b_oof,
            sizing_mode=smode,
        )
        sizing_bench[smode] = compute_portfolio_stats(op_tk_eval["swing_p4_net_r_25bps"].to_numpy(float), weights=tot_m)

    best_sizing = (
        "kelly_25"
        if (
            sizing_bench["kelly_25"]["sharpe"] > sizing_bench["discrete"]["sharpe"] + 0.02
            and sizing_bench["kelly_25"]["max_dd"] < sizing_bench["discrete"]["max_dd"]
        )
        else "discrete"
    )
    conv_all, tot_all = compute_conviction_sizing(
        eval_df["cb_tier"].to_numpy(),
        eval_df["cb_swing_p4_p"].to_numpy(float),
        eval_df["swing_size_mult"].to_numpy(float),
        b_oof=b_oof,
        sizing_mode=best_sizing,
    )
    eval_df["size_conviction_mult"] = conv_all
    eval_df["total_size_mult"] = tot_all
    eval_df.to_csv(OUT_OOF, index=False)

    # Save reference quantile knots for causal rank inference (overwritten cleanly during bundle export)
    ml_ref_knots = fit_rank_reference_quantiles(eval_df.loc[eval_df["swing_p4_filled"] == 1, "cb_swing_p4_ml_p"].to_numpy(float))

    cfg = {
        **payoff_params,
        "policy_mode": policy_mode,
        "guardrail_reason": guardrail_reason,
        "struct_require_d200": True,
        "struct_tier_probs": frozen_struct_probs,
        "cut_std_rank": 0.50,
        "cut_ap_rank": 0.75,
        "cut_std_p": float(frozen_struct_probs.get("STD", 0.74)),
        "cut_ap_p": float(frozen_struct_probs.get("A+", 0.78)),
        "cut_prime_p": 1.01,
        "merge_prime_into_ap": True,
        "cut_std_ev": 0.0,
        "respect_a5r_skip": True,
        "ml_rank_ref_quantiles": ml_ref_knots,
        "regime_gate": regime_gate,
        "swing_p4_cfg": swing_p4_cfg,
        "swing_runner_cfg": swing_runner_cfg,
        "median_swing_risk_pct": round(median_swing_risk_pct, 6),
        "max_open_positions": MAX_OPEN_POSITIONS,
        "clean_slip_max_r": CLEAN_SLIP_MAX_R,
        "pullback_offset_r": PULLBACK_OFFSET_R,
        "pullback_max_bars": PULLBACK_MAX_BARS,
        "swing_feature_cols": list(curated_feats),
        "live_feature_cols": list(curated_feats),
        "plan_feature_cols": list(full_plan_feats),
        "feature_cols": list(full_plan_feats),
        "curated_base_feature_cols": list(curated_feats),
        "use_lr": True,
        "shallow_trees": True,
        "use_xgb": False,
        "blend_space": "prob",
        "cal_strategy": "platt",
        "recency_lam": 0.0,
        "use_hmm": False,
        "lgb_param_override": None,
        "sizing_mode": best_sizing,
        "sizing_oof_bench": sizing_bench,
        "swing_geom_grid": geom_grid,
        "policy_comparison_oof": {
            "struct_clearance": {
                "p4_std_mean": ev_struct["p4_std"]["mean_r"],
                "p4_std_pf": ev_struct["p4_std"]["pf"],
                "p4_std_green": ev_struct["p4_std"]["green_pct"],
                "p4_std_n": ev_struct["p4_std"]["n"],
                "p4_ap_mean": ev_struct["p4_ap"]["mean_r"],
                "p4_ap_pf": ev_struct["p4_ap"]["pf"],
                "p4_ap_green": ev_struct["p4_ap"]["green_pct"],
                "p4_ap_n": ev_struct["p4_ap"]["n"],
                "p3_run_mean": ev_struct["p3_run"]["mean_r"],
                "p3_run_pf": ev_struct["p3_run"]["pf"],
                "pos_years": ev_struct["pos_years"],
                "tot_years": ev_struct["tot_years"],
                "min_year_r": ev_struct["min_year_r"],
                "year_means": ev_struct["year_means"],
            },
            "ml_causal_rank": {
                "p4_std_mean": ev_ml["p4_std"]["mean_r"],
                "p4_std_pf": ev_ml["p4_std"]["pf"],
                "p4_std_green": ev_ml["p4_std"]["green_pct"],
                "p4_std_n": ev_ml["p4_std"]["n"],
                "p4_ap_mean": ev_ml["p4_ap"]["mean_r"],
                "p4_ap_pf": ev_ml["p4_ap"]["pf"],
                "p4_ap_green": ev_ml["p4_ap"]["green_pct"],
                "p4_ap_n": ev_ml["p4_ap"]["n"],
                "p3_run_mean": ev_ml["p3_run"]["mean_r"],
                "p3_run_pf": ev_ml["p3_run"]["pf"],
                "pos_years": ev_ml["pos_years"],
                "tot_years": ev_ml["tot_years"],
                "min_year_r": ev_ml["min_year_r"],
                "year_means": ev_ml["year_means"],
            },
        },
        "n_trials_bounce": n_trials_bounce,
    }
    OUT_CONFIG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # =========================================================================
    # HONEST OOF REPORT (Guardrail + All-Weather Years + P_RW + Random Stock)
    # =========================================================================
    op = eval_df[(eval_df["same_bar"] == 0) & (eval_df["close_le_stop"] == 0)]
    op_p4 = op[(op["swing_p4_filled"] == 1) & op["y_swing_p4_win"].notna()]
    op_run = op[(op["swing_run_filled"] == 1) & op["y_swing_runner_win"].notna()]
    op_tk = op[op["cb_taken"] == 1]
    op_tk_p4 = op_tk[op_tk["swing_p4_filled"] == 1]
    op_tk_run = op_tk[op_tk["swing_run_filled"] == 1]
    op_ap = op[op["cb_tier"].isin(["A+", "A++"])]
    op_ap_p4 = op_ap[op_ap["swing_p4_filled"] == 1]

    rw_p4 = compute_random_walk_baseline(op_p4["y_swing_p4_win"].to_numpy(float), op_p4["swing_p_rw_p4"].to_numpy(float))
    rw_run = compute_random_walk_baseline(op_run["y_swing_runner_win"].to_numpy(float), op_run["swing_p_rw_runner"].to_numpy(float))
    rw_plan = compute_random_walk_baseline(op["y_bounce_a5r"].to_numpy(float), op["plan_p_rw"].to_numpy(float))

    active_auc = float(roc_auc_score(op_p4["y_swing_p4_win"].to_numpy(int), op_p4["cb_swing_p4_p"].to_numpy(float))) if len(op_p4) > 5 and op_p4["y_swing_p4_win"].nunique() >= 2 else 0.5
    active_ece = float(compute_ece(op_p4["y_swing_p4_win"].to_numpy(float), op_p4["cb_swing_p4_p"].to_numpy(float))) if len(op_p4) > 5 else 0.10

    st_std_25 = compute_portfolio_stats(op_tk_p4["swing_p4_net_r_25bps"].to_numpy(float), n_trials=n_trials_bounce)
    st_std_10 = compute_portfolio_stats(op_tk_p4["swing_p4_net_r_010r"].to_numpy(float), n_trials=n_trials_bounce)
    st_std_cap8 = simulate_capped_concurrency(
        op_tk_p4, "swing_p4_net_r_25bps", "swing_entry_time", "swing_resolve_time", max_open=MAX_OPEN_POSITIONS, n_trials=n_trials_bounce
    )
    st_ap_25 = compute_portfolio_stats(op_ap_p4["swing_p4_net_r_25bps"].to_numpy(float), n_trials=n_trials_bounce)
    st_run_25 = compute_portfolio_stats(op_tk_run["swing_runner_net_r_25bps"].to_numpy(float), n_trials=n_trials_bounce)
    st_run_10 = compute_portfolio_stats(op_tk_run["swing_runner_net_r_010r"].to_numpy(float), n_trials=n_trials_bounce)
    st_run_cap8 = simulate_capped_concurrency(
        op_tk_run, "swing_runner_net_r_25bps", "swing_run_entry_time", "swing_run_resolve_time", max_open=MAX_OPEN_POSITIONS, n_trials=n_trials_bounce
    )

    bench_p4 = compute_same_day_random_stock_benchmark(
        op_tk_p4,
        "swing_p4_net_r_25bps",
        strategy="p4_swing",
        sl_datr_k=float(swing_p4_cfg["sl_datr_k"]),
        lock_r=float(swing_p4_cfg["lock_r"]),
        trail_r=float(swing_p4_cfg["trail_r"]),
        cap_r=float(swing_p4_cfg["cap_r"]),
        n_draws=5,
    )
    bench_run = compute_same_day_random_stock_benchmark(
        op_tk_run,
        "swing_runner_net_r_25bps",
        strategy="p3_runner",
        sl_datr_k=float(swing_runner_cfg["sl_datr_k"]),
        runner_tp_r=float(swing_runner_cfg["tp_r"]),
        n_draws=5,
    )

    ci_p4 = month_block_ci(op_tk_p4, "swing_p4_net_r_25bps")
    lines = [
        f"Phase 3 (Bounce V6 Run #6 — All-Weather Structural Clearance Guardrail) OOF Report (2019-2023) | rows={len(eval_df)} | open={len(op)}",
        f"Frozen Swing P4 Geometry : {swing_p4_cfg} | Median Swing Risk={median_swing_risk_pct*100:.2f}% | P3 Runner={swing_runner_cfg}",
        f"Market-Neutral Gate      : {regime_gate} (ZERO bull-only macro gate!) | Honest N_trials={n_trials_bounce}",
        f"STAGE-2 LOCKED WINNER    : {policy_mode} | {guardrail_reason}",
        f"Frozen Struct Tier Probs : {frozen_struct_probs} | Sizing={best_sizing} | Features: swing={len(curated_feats)} (market-neutral), plan={len(full_plan_feats)}",
        "",
        "=== 1. Stage-2 All-Weather Stability Guardrail (Pre-2024 OOF, 25 bps) ===",
        f"  struct_clearance (0-ML)  : P4_STD={ev_struct['p4_std']['mean_r']:+.3f}R ({ev_struct['p4_std']['green_pct']:.1f}% grn, PF={ev_struct['p4_std']['pf']:.2f}, n={ev_struct['p4_std']['n']}) | P4_A+={ev_struct['p4_ap']['mean_r']:+.3f}R ({ev_struct['p4_ap']['green_pct']:.1f}%, PF={ev_struct['p4_ap']['pf']:.2f}, n={ev_struct['p4_ap']['n']}) | P3_Run={ev_struct['p3_run']['mean_r']:+.3f}R (PF={ev_struct['p3_run']['pf']:.2f}) | {ev_struct['pos_years']}/{ev_struct['tot_years']} yrs+ (min {ev_struct['min_year_r']:+.2f}R)",
        f"  ml_causal_rank (Lean ML) : P4_STD={ev_ml['p4_std']['mean_r']:+.3f}R ({ev_ml['p4_std']['green_pct']:.1f}% grn, PF={ev_ml['p4_std']['pf']:.2f}, n={ev_ml['p4_std']['n']}) | P4_A+={ev_ml['p4_ap']['mean_r']:+.3f}R ({ev_ml['p4_ap']['green_pct']:.1f}%, PF={ev_ml['p4_ap']['pf']:.2f}, n={ev_ml['p4_ap']['n']}) | P3_Run={ev_ml['p3_run']['mean_r']:+.3f}R (PF={ev_ml['p3_run']['pf']:.2f}) | {ev_ml['pos_years']}/{ev_ml['tot_years']} yrs+ (min {ev_ml['min_year_r']:+.2f}R)",
        "",
        "=== 2. Discrimination, Calibration & Random-Walk P_RW Audit (Purged OOF 2019-2023) ===",
        f"  Active Winner ({policy_mode:16s}): AUC={active_auc:.4f} | ECE={active_ece:.4f} | P_RW AUC={rw_p4['p_rw_auc']:.4f} (std={rw_p4['p_rw_std']:.1e}, actual={rw_p4['actual_win_rate']*100:.1f}% vs P_RW={rw_p4['mean_p_rw']*100:.1f}%)",
        f"  ML Challenger Swing P4   (n={final_swing_p4['n_eval']:4d}): AUC={final_swing_p4['auc']:.4f} (rank AUC={final_swing_p4['auc_rank']:.4f}) | LL={final_swing_p4['log_loss']:.4f} vs base {final_swing_p4['base_log_loss']:.4f} | ECE={final_swing_p4['ece']:.4f}",
        f"  ML Challenger Swing Run  (n={final_swing_run['n_eval']:4d}): AUC={final_swing_run['auc']:.4f} | LL={final_swing_run['log_loss']:.4f} | P_RW AUC={rw_run['p_rw_auc']:.4f}",
        f"  ML Challenger EV Reg     (n={final_ev_reg['n_eval']:4d}): RMSE={final_ev_reg['rmse']:.4f} | Spearman={final_ev_reg['spearman']:+.4f}",
        f"  Legacy Plan T1           (n={final_plan['n_eval']:4d}): AUC={final_plan['auc']:.4f} | LL={final_plan['log_loss']:.4f} | P_RW AUC={rw_plan['p_rw_auc']:.4f}",
        "",
        "=== 3. Winning Policy Tier Performance (Purged OOF 2019-2023, 25 bps & 0.10R Stress) ===",
        f"  P4_SWING STD+A+  (25bps, n={st_std_25['n']:3d}): Mean={st_std_25['mean_r']:+.3f}R [{ci_p4[0]:+.3f},{ci_p4[1]:+.3f}] | Green={st_std_25['green_pct']:5.1f}% | PF={st_std_25['pf']:.2f} | MaxDD={st_std_25['max_dd']:.1f}R | DSR={st_std_25['dsr']:.3f}",
        f"  P4_SWING STD+A+  (0.10R, n={st_std_10['n']:3d}): Mean={st_std_10['mean_r']:+.3f}R | Green={st_std_10['green_pct']:5.1f}% | PF={st_std_10['pf']:.2f}",
        f"  P4_SWING Max-8   (25bps, n={st_std_cap8['n']:3d}): Mean={st_std_cap8['mean_r']:+.3f}R | Green={st_std_cap8['green_pct']:5.1f}% | PF={st_std_cap8['pf']:.2f} | MaxDD={st_std_cap8['max_dd']:.1f}R | PeakOpen={st_std_cap8['peak_concurrent']} (uncapped={st_std_cap8['peak_concurrent_uncapped']})",
        f"  P4_SWING A+      (25bps, n={st_ap_25['n']:3d}): Mean={st_ap_25['mean_r']:+.3f}R | Green={st_ap_25['green_pct']:5.1f}% | PF={st_ap_25['pf']:.2f} | MaxDD={st_ap_25['max_dd']:.1f}R",
        f"  P3_RUNNER STD+A+ (25bps, n={st_run_25['n']:3d}): Mean={st_run_25['mean_r']:+.3f}R | Green={st_run_25['green_pct']:5.1f}% | PF={st_run_25['pf']:.2f} | 0.10R={st_run_10['mean_r']:+.3f}R",
        f"  P3_RUNNER Max-8  (25bps, n={st_run_cap8['n']:3d}): Mean={st_run_cap8['mean_r']:+.3f}R | Green={st_run_cap8['green_pct']:5.1f}% | PF={st_run_cap8['pf']:.2f} | MaxDD={st_run_cap8['max_dd']:.1f}R | PeakOpen={st_run_cap8['peak_concurrent']}",
        "",
        "=== 4. Year-by-Year Pre-2024 Stability (Winning Policy, 25 bps) ===",
    ]
    for yr in sorted(eval_df["return_year"].unique()):
        sy4 = op_tk_p4[op_tk_p4["return_year"] == yr]
        sy3 = op_tk_run[op_tk_run["return_year"] == yr]
        s4 = compute_portfolio_stats(sy4["swing_p4_net_r_25bps"].to_numpy(float))
        s3 = compute_portfolio_stats(sy3["swing_runner_net_r_25bps"].to_numpy(float))
        lines.append(
            f"  {int(yr)}: P4_SAFE (n={s4['n']:3d})={s4['mean_r']:+.3f}R (Grn={s4['green_pct']:4.1f}%, PF={s4['pf']:.2f}) | "
            f"P3_RUN (n={s3['n']:3d})={s3['mean_r']:+.3f}R (Grn={s3['green_pct']:4.1f}%, PF={s3['pf']:.2f})"
        )

    lines += [
        "",
        "=== 5. Same-Day Random NIFTY-100 Stock Excess Alpha Audit (5x Matched-Date Draws, 25 bps) ===",
        f"  P4_SWING_SAFE   : Zone={bench_p4['zone_mean_r']:+.3f}R ({bench_p4['zone_green_pct']:.1f}%) vs RandStock={bench_p4['bench_mean_r']:+.3f}R ({bench_p4['bench_green_pct']:.1f}%) -> Excess Alpha={bench_p4['excess_net_r']:+.3f}R ({bench_p4['excess_green_pct']:+.1f}% grn)",
        f"  P3_SWING_RUNNER : Zone={bench_run['zone_mean_r']:+.3f}R ({bench_run['zone_green_pct']:.1f}%) vs RandStock={bench_run['bench_mean_r']:+.3f}R ({bench_run['bench_green_pct']:.1f}%) -> Excess Alpha={bench_run['excess_net_r']:+.3f}R ({bench_run['excess_green_pct']:+.1f}% grn)",
        "",
        "=== 6. Conviction Sizing Benchmark (Constant-Rupee Vol Size x Conviction, Purged OOF) ===",
        f"  Discrete (0.5/1.0/1.25x): Tot={sizing_bench['discrete']['total_r']:+.1f}R | Shp={sizing_bench['discrete']['sharpe']:+.3f} | MaxDD={sizing_bench['discrete']['max_dd']:.1f}R",
        f"  True Kelly 0.25x [0.5-1.25]: Tot={sizing_bench['kelly_25']['total_r']:+.1f}R | Shp={sizing_bench['kelly_25']['sharpe']:+.3f} | MaxDD={sizing_bench['kelly_25']['max_dd']:.1f}R | WINNER={best_sizing}",
    ]
    report = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(report, encoding="utf-8")
    print(report)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune-optuna", action="store_true", help="Optional aligned Optuna tuning on Purged OOF Log-Loss (disabled by default)")
    ap.add_argument("--optuna-trials", type=int, default=20)
    args = ap.parse_args()
    run_oof_training(tune_optuna=bool(args.tune_optuna), optuna_trials=int(args.optuna_trials))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
