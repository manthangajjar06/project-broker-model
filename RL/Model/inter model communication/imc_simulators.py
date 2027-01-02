"""Strictly causal Mode L1 execution simulators, bounded SL candidates, and metrics.

Maintains bit-exact execution parity with `job 2/anchors_sim.py` (`simulate_live_swing_p4`,
`simulate_live_swing_runner`) while allowing pluggable bounded structural stop-loss rules
and entry-mode re-simulation (`uoc_high`, `uoc_body_hi`, `uoc_wick_75`, `uoc_wick_mid`,
`scale_50_50`).
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from imc_paths import ensure_sys_paths

ensure_sys_paths()

from Model.clock import known_clock  # noqa: E402
from Model.load import Bar  # noqa: E402
from anchors_sim import (  # noqa: E402
    COST_BPS_ROUNDTRIP,
    COST_R_STRESS,
    MAX_AGE_BARS,
    MAX_RR_CAP,
    MIN_BUF_DATR_FLOOR,
    MIN_RISK_DATR_FLOOR,
    RUNNER_MIN_PCT,
    SWING_MAX_HOLD_BARS,
    SWING_RUNNER_TP_R,
    SWING_TUCK_BUF_ATR,
    SWING_TUCK_MAX_EXTRA_ATR,
    SWING_ZONE_LOW_DATR,
    T1_MAX_PCT,
    T1_MAX_RR,
    build_candidate_plan,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    compute_prior_day_daily_emas,
    compute_trade_cost_r,
    find_approach_bar,
    simulate_causal_plan,
)
from quant_ml_utils import (  # noqa: E402
    compute_portfolio_stats,
    simulate_capped_concurrency,
)

# Run #6 winning Mode L1 P4 defaults (matches `causal_bounce_config.json`)
SWING_DEFAULT_LOCK_R = 0.50
SWING_DEFAULT_TRAIL_R = 0.75
SWING_DEFAULT_CAP_R = 3.00
SWING_DEFAULT_SL_DATR_K = 2.50

StopSpec = float | Callable[[float], float]


def _finite_or(val: float | int | None, fallback: float) -> float:
    """Return `float(val)` when finite, otherwise `fallback`."""
    if val is None:
        return float(fallback)
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(fallback)
    return fv if np.isfinite(fv) else float(fallback)


def _bar_year(bars: Sequence[Bar], idx: int) -> int:
    if len(bars) == 0:
        return 9999
    safe_i = max(0, min(int(idx), len(bars) - 1))
    return int(str(bars[safe_i].date)[:4])


def _safe_clock_str(bar: Bar) -> str:
    """Return bar close clock string matching `known_clock(bar)` with safe Muhurat fallback."""
    clk = known_clock(bar)
    if clk is not None:
        return str(clk)
    return f"{bar.date} {bar.time}"


def _eval_stop(stop_fn_or_price: StopSpec, live_entry_ref: float) -> float:
    if callable(stop_fn_or_price):
        return float(stop_fn_or_price(float(live_entry_ref)))
    return float(stop_fn_or_price)


def compute_bounded_sl_price(
    candidate_name: str,
    live_entry_ref: float,
    a5r_stop: float,
    true_zone_low: float,
    fill_datr: float,
    touch_atr2h: float,
    touch_low: float,
    a5r_q85_sweep_atr: float = np.nan,
    vol_ratio_2h: float = np.nan,
    a5r_p_sweep: float = np.nan,
    touch_wick_rej_ratio: float = np.nan,  # reserved for future audit/extension
    touch_close_loc: float = np.nan,
    touch_absorption: float = np.nan,  # reserved for future audit/extension
) -> tuple[float, str]:
    """Compute bounded structural stop-loss price and tier label `(stop_price, tier)`.

    Preserves `stop_price` even when `stop_price >= live_entry_ref` so the caller's
    blocked/gap checks handle invalid geometry honestly without silent clipping.
    """
    _ = (touch_wick_rej_ratio, touch_absorption)
    name = str(candidate_name).strip()
    entry_r = float(live_entry_ref)
    a5_s = float(a5r_stop)
    tzl = float(true_zone_low)
    datr = max(_finite_or(fill_datr, 1e-6), 1e-6)
    a2h = max(_finite_or(touch_atr2h, datr * 0.5), 1e-6)
    tlo = _finite_or(touch_low, tzl)

    if name == "baseline_25_datr":
        return float(min(a5_s, tzl - SWING_ZONE_LOW_DATR * datr, entry_r - 2.50 * datr)), "WIDE"

    if name == "a5r_stop":
        return float(a5_s), "TIGHT"

    if name == "cqr_q85_floor":
        q85 = max(_finite_or(a5r_q85_sweep_atr, 0.75), 0.50)
        return float(min(a5_s, tzl - q85 * a2h)), "TIGHT"

    if name == "touch_low_05atr":
        return float(min(a5_s, tlo - 0.50 * a2h)), "TIGHT"

    if name == "datr_15":
        return float(min(a5_s, tzl - 1.00 * datr, entry_r - 1.50 * datr)), "TIGHT"

    if name == "datr_20":
        return float(min(a5_s, tzl - 1.25 * datr, entry_r - 2.00 * datr)), "MEDIUM"

    if name == "adaptive_vol_react":
        vol_ok = np.isfinite(vol_ratio_2h)
        sweep_ok = np.isfinite(a5r_p_sweep)
        cloc_ok = np.isfinite(touch_close_loc)

        calm_confirmed = (
            vol_ok
            and float(vol_ratio_2h) <= 1.05
            and sweep_ok
            and float(a5r_p_sweep) <= 0.45
            and cloc_ok
            and float(touch_close_loc) >= 0.55
        )
        elevated_risk = (
            (vol_ok and float(vol_ratio_2h) >= 1.35)
            or (sweep_ok and float(a5r_p_sweep) >= 0.65)
        )
        if calm_confirmed:
            return float(min(a5_s, tzl - 1.00 * datr, entry_r - 1.50 * datr)), "TIGHT"
        if elevated_risk:
            return float(min(a5_s, tzl - SWING_ZONE_LOW_DATR * datr, entry_r - 2.50 * datr)), "WIDE"
        return float(min(a5_s, tzl - 1.25 * datr, entry_r - 2.00 * datr)), "MEDIUM"

    raise ValueError(f"Unknown SL candidate name: {candidate_name!r}")


def _empty_mode_l1_result(
    status: str,
    bars: Sequence[Bar],
    ref_idx: int,
    p_rw: float,
) -> dict[str, int | float | str]:
    return {
        "filled": 0,
        "status": status,
        "live_entry": np.nan,
        "stop_price": np.nan,
        "lock_price": np.nan,
        "cap_price": np.nan,
        "risk_pct": np.nan,
        "cost_r_25bps": np.nan,
        "net_r_25bps": np.nan,
        "net_r_010r": np.nan,
        "pct_return_25bps": np.nan,
        "pct_return_010r": np.nan,
        "y_win_25bps": np.nan,
        "dur_bars": 0,
        "entry_index": -1,
        "resolve_index": -1,
        "entry_time": "",
        "resolve_time": "",
        "outcome_known_year": _bar_year(bars, ref_idx),
        "exit_reason": status,
        "p_rw": float(p_rw),
    }


def simulate_mode_l1_with_custom_stop(
    bars: Sequence[Bar],
    fill_at: int,
    a5r_stop: float,
    stop_fn_or_price: StopSpec,
    lock_r: float = SWING_DEFAULT_LOCK_R,
    trail_r: float = SWING_DEFAULT_TRAIL_R,
    cap_r: float = SWING_DEFAULT_CAP_R,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Zero-optimism post-close Mode L1 P4 simulator with pluggable stop rule.

    Achieves exact numerical parity with `anchors_sim.simulate_live_swing_p4` when
    called with the `baseline_25_datr` stop function and matching `(lock_r, trail_r, cap_r)`.
    Never reads `bars[fill_at].high`.
    """
    p_rw = float(1.0 / (1.0 + float(lock_r)))
    n = len(bars)
    if fill_at < 0 or fill_at + 1 >= n:
        return _empty_mode_l1_result("eod_no_next_bar", bars, max(0, min(fill_at, n - 1)), p_rw)

    touch_close = float(bars[fill_at].close)
    if not np.isfinite(touch_close) or not np.isfinite(float(a5r_stop)) or touch_close <= float(a5r_stop):
        return _empty_mode_l1_result("blocked_close_le_stop", bars, fill_at, p_rw)

    planned_stop = _eval_stop(stop_fn_or_price, touch_close)
    if not np.isfinite(planned_stop) or touch_close <= planned_stop:
        return _empty_mode_l1_result("blocked_close_le_stop", bars, fill_at, p_rw)

    planned_risk = max(touch_close - planned_stop, 1e-6)
    planned_lock = touch_close + float(lock_r) * planned_risk

    entry_idx = fill_at + 1
    live_entry = float(bars[entry_idx].open)

    if live_entry <= planned_stop:
        return _empty_mode_l1_result("gapped_below_stop", bars, entry_idx, p_rw)
    if live_entry >= planned_lock:
        return _empty_mode_l1_result("gapped_above_lock", bars, entry_idx, p_rw)

    stop_p = _eval_stop(stop_fn_or_price, live_entry)
    if not np.isfinite(stop_p) or live_entry <= stop_p:
        return _empty_mode_l1_result("gapped_below_stop", bars, entry_idx, p_rw)

    risk = max(live_entry - stop_p, 1e-6)
    risk_pct = float(risk / max(live_entry, 1e-6))
    lock_p = float(live_entry + float(lock_r) * risk)
    cap_p = float(live_entry + float(cap_r) * risk)
    trail_dist = float(float(trail_r) * risk)
    cost_r_25 = compute_trade_cost_r(live_entry, stop_p, cost_bps)
    entry_time = _safe_clock_str(bars[entry_idx])

    def _to_r(price: float) -> float:
        return float(np.clip((float(price) - live_entry) / risk, -3.0, MAX_RR_CAP))

    def _finish(gross_r: float, res_idx: int, reason: str) -> dict[str, int | float | str]:
        net_25 = float(gross_r - cost_r_25)
        net_10 = float(gross_r - float(cost_r_stress))
        return {
            "filled": 1,
            "status": "filled",
            "live_entry": live_entry,
            "stop_price": stop_p,
            "lock_price": lock_p,
            "cap_price": cap_p,
            "risk_pct": risk_pct,
            "cost_r_25bps": cost_r_25,
            "net_r_25bps": net_25,
            "net_r_010r": net_10,
            "pct_return_25bps": float(net_25 * risk_pct * 100.0),
            "pct_return_010r": float(net_10 * risk_pct * 100.0),
            "y_win_25bps": 1.0 if net_25 > 0.0 else 0.0,
            "dur_bars": int(res_idx - entry_idx + 1),
            "entry_index": int(entry_idx),
            "resolve_index": int(res_idx),
            "entry_time": entry_time,
            "resolve_time": _safe_clock_str(bars[res_idx]),
            "outcome_known_year": _bar_year(bars, res_idx),
            "exit_reason": reason,
            "p_rw": p_rw,
        }

    end_j = min(n, entry_idx + int(max_hold_bars))
    booked_lock = False
    cur_stop = stop_p
    r_booked = 0.0
    rem_frac = 1.0
    peak_high = live_entry

    for j in range(entry_idx, end_j):
        bj = bars[j]
        lo, hi, op = float(bj.low), float(bj.high), float(bj.open)

        if not booked_lock:
            # Conservative stop-first tie-breaking
            if lo <= cur_stop:
                exit_p = min(cur_stop, op) if (j > entry_idx and op < cur_stop) else cur_stop
                return _finish(_to_r(exit_p), j, "stop_loss")

            if hi >= lock_p:
                booked_lock = True
                r_booked = 0.50 * float(lock_r)
                rem_frac = 0.50
                peak_high = max(peak_high, hi)
                if hi >= cap_p:
                    gross = r_booked + rem_frac * float(cap_r)
                    return _finish(gross, j, "lock_and_cap_same_bar")
                # True live BE + chandelier stop takes effect strictly from bar j + 1 onward
                cur_stop = max(live_entry, peak_high - trail_dist)
        else:
            # Conservative stop-first tie-breaking against stop armed at end of bar j - 1
            if lo <= cur_stop:
                exit_p = min(cur_stop, op) if op < cur_stop else cur_stop
                gross = r_booked + rem_frac * _to_r(exit_p)
                reason = "be_exit" if abs(cur_stop - live_entry) <= 1e-6 else "chandelier_trail"
                return _finish(gross, j, reason)

            if hi >= cap_p:
                gross = r_booked + rem_frac * float(cap_r)
                return _finish(gross, j, "cap_target")

            if hi > peak_high:
                peak_high = hi
            cur_stop = max(cur_stop, live_entry, peak_high - trail_dist)

    last_idx = max(entry_idx, end_j - 1)
    last_close = float(bars[last_idx].close)
    gross = (r_booked + rem_frac * _to_r(last_close)) if booked_lock else _to_r(last_close)
    reason = "max_hold_close" if end_j < n else "eod_close"
    return _finish(gross, last_idx, reason)


def simulate_mode_l1_runner_with_custom_stop(
    bars: Sequence[Bar],
    fill_at: int,
    a5r_stop: float,
    stop_fn_or_price: StopSpec,
    tp_r: float = SWING_RUNNER_TP_R,
    trail_r: float | None = None,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Zero-optimism post-close Mode L1 Runner simulator with pluggable stop rule.

    Matches `anchors_sim.simulate_live_swing_runner` identically when using the
    `baseline_25_datr` stop function. Constant `p_rw = 1 / (1 + tp_r)`.
    Never reads `bars[fill_at].high`.
    """
    p_rw = float(1.0 / (1.0 + float(tp_r)))
    n = len(bars)
    if fill_at < 0 or fill_at + 1 >= n:
        return _empty_mode_l1_result("eod_no_next_bar", bars, max(0, min(fill_at, n - 1)), p_rw)

    touch_close = float(bars[fill_at].close)
    if not np.isfinite(touch_close) or not np.isfinite(float(a5r_stop)) or touch_close <= float(a5r_stop):
        return _empty_mode_l1_result("blocked_close_le_stop", bars, fill_at, p_rw)

    planned_stop = _eval_stop(stop_fn_or_price, touch_close)
    if not np.isfinite(planned_stop) or touch_close <= planned_stop:
        return _empty_mode_l1_result("blocked_close_le_stop", bars, fill_at, p_rw)

    planned_risk = max(touch_close - planned_stop, 1e-6)
    planned_tp = touch_close + float(tp_r) * planned_risk

    entry_idx = fill_at + 1
    live_entry = float(bars[entry_idx].open)

    if live_entry <= planned_stop:
        return _empty_mode_l1_result("gapped_below_stop", bars, entry_idx, p_rw)
    if live_entry >= planned_tp:
        return _empty_mode_l1_result("gapped_above_target", bars, entry_idx, p_rw)

    stop_p = _eval_stop(stop_fn_or_price, live_entry)
    if not np.isfinite(stop_p) or live_entry <= stop_p:
        return _empty_mode_l1_result("gapped_below_stop", bars, entry_idx, p_rw)

    risk = max(live_entry - stop_p, 1e-6)
    risk_pct = float(risk / max(live_entry, 1e-6))
    tp_p = float(live_entry + float(tp_r) * risk)
    cost_r_25 = compute_trade_cost_r(live_entry, stop_p, cost_bps)
    entry_time = _safe_clock_str(bars[entry_idx])

    def _to_r(price: float) -> float:
        return float(np.clip((float(price) - live_entry) / risk, -3.0, MAX_RR_CAP))

    def _finish(gross_r: float, res_idx: int, reason: str) -> dict[str, int | float | str]:
        net_25 = float(gross_r - cost_r_25)
        net_10 = float(gross_r - float(cost_r_stress))
        return {
            "filled": 1,
            "status": "filled",
            "live_entry": live_entry,
            "stop_price": stop_p,
            "lock_price": np.nan,
            "cap_price": tp_p,
            "risk_pct": risk_pct,
            "cost_r_25bps": cost_r_25,
            "net_r_25bps": net_25,
            "net_r_010r": net_10,
            "pct_return_25bps": float(net_25 * risk_pct * 100.0),
            "pct_return_010r": float(net_10 * risk_pct * 100.0),
            "y_win_25bps": 1.0 if net_25 > 0.0 else 0.0,
            "dur_bars": int(res_idx - entry_idx + 1),
            "entry_index": int(entry_idx),
            "resolve_index": int(res_idx),
            "entry_time": entry_time,
            "resolve_time": _safe_clock_str(bars[res_idx]),
            "outcome_known_year": _bar_year(bars, res_idx),
            "exit_reason": reason,
            "p_rw": p_rw,
        }

    end_j = min(n, entry_idx + int(max_hold_bars))
    cur_stop = stop_p
    trail_armed = False
    peak_high = live_entry
    arm_price = live_entry + 1.0 * risk
    trail_dist = float(trail_r) * risk if trail_r is not None else 0.0

    for j in range(entry_idx, end_j):
        bj = bars[j]
        lo, hi, op = float(bj.low), float(bj.high), float(bj.open)

        if lo <= cur_stop:
            exit_p = min(cur_stop, op) if (j > entry_idx and op < cur_stop) else cur_stop
            reason = "trail_stop" if trail_armed else "stop_loss"
            return _finish(_to_r(exit_p), j, reason)

        if hi >= tp_p:
            return _finish(float(tp_r), j, "runner_tp")

        if trail_r is not None:
            if hi > peak_high:
                peak_high = hi
            if not trail_armed and hi >= arm_price:
                trail_armed = True
            if trail_armed:
                cur_stop = max(cur_stop, live_entry, peak_high - trail_dist)

    last_idx = max(entry_idx, end_j - 1)
    last_close = float(bars[last_idx].close)
    reason = "max_hold_close" if end_j < n else "eod_close"
    return _finish(_to_r(last_close), last_idx, reason)


def _build_entry_plan_any_mode(
    anchors: dict[str, float],
    entry_mode: str,
    stop_k_atr: float,
    appr_atr2h: float,
    appr_datr: float,
) -> dict[str, float | str]:
    """Wrap `anchors_sim.build_candidate_plan` with native support for `uoc_body_hi`."""
    em = str(entry_mode).strip()
    if em != "uoc_body_hi":
        return build_candidate_plan(anchors, em, stop_k_atr, appr_atr2h, appr_datr)

    d_birth = max(float(anchors["birth_datr"]), 1e-6)
    d_eff = max(float(appr_datr), d_birth, 1e-6)
    a2h = max(float(appr_atr2h), 1e-6)
    raw_target = float(anchors["target_anchor"])
    base_low = float(anchors["true_zone_low"])
    uoc_high = float(anchors["uoc_high"])
    uoc_body_hi = float(anchors["uoc_body_hi"])
    upper_wick = max(uoc_high - uoc_body_hi, 0.0)

    max_e = raw_target - max(0.05 * d_birth, 1e-4)
    e1 = float(min(uoc_body_hi, max_e))

    buf = max(MIN_BUF_DATR_FLOOR * d_birth, float(stop_k_atr) * a2h)
    stop = float(base_low - buf)

    swing_tucked = 0.0
    near_sw = float(anchors.get("near_swing_low", base_low))
    has_sw = float(anchors.get("has_near_swing", 0.0)) == 1.0
    if has_sw and near_sw < base_low:
        tuck_stop = near_sw - SWING_TUCK_BUF_ATR * a2h
        if stop > tuck_stop and (stop - tuck_stop) <= SWING_TUCK_MAX_EXTRA_ATR * a2h:
            stop = float(tuck_stop)
            swing_tucked = 1.0

    min_risk = MIN_RISK_DATR_FLOOR * d_birth
    if e1 - stop < min_risk:
        stop = float(e1 - min_risk)

    eff_entry = e1
    risk = max(eff_entry - stop, 1e-6)

    cap_pct = eff_entry * (1.0 + T1_MAX_PCT)
    cap_rr = eff_entry + T1_MAX_RR * risk
    target = float(min(raw_target, cap_pct, cap_rr))
    if target <= eff_entry + 0.25 * risk:
        target = raw_target
        target_capped_by = "leg_out"
    elif abs(target - raw_target) <= 1e-9:
        target_capped_by = "leg_out"
    elif cap_pct <= cap_rr:
        target_capped_by = "pct_2_5"
    else:
        target_capped_by = "rr_5_0"

    raw_runner = max(raw_target, eff_entry * (1.0 + RUNNER_MIN_PCT))
    target_runner = float(max(min(raw_runner, cap_rr), target))
    reward = max(target - eff_entry, 0.0)
    rr = float(min(reward / risk, MAX_RR_CAP))
    runner_rr = float(min(max(target_runner - eff_entry, 0.0) / risk, MAX_RR_CAP))
    cand_wick_pos = float(np.clip((e1 - uoc_body_hi) / upper_wick, 0.0, 1.0)) if upper_wick > 1e-9 else 0.0

    return {
        "cand_name": f"uoc_body_hi_k{int(round(stop_k_atr * 100)):03d}",
        "entry_mode": "uoc_body_hi",
        "stop_k_atr": float(stop_k_atr),
        "entry": e1,
        "entry_leg2": np.nan,
        "eff_entry": eff_entry,
        "stop": stop,
        "target": target,
        "target_safe": target,
        "target_runner": target_runner,
        "target_capped_by": target_capped_by,
        "swing_tucked": swing_tucked,
        "cand_wick_pos": cand_wick_pos,
        "buf_atr2h": float((base_low - stop) / a2h),
        "buf_datr": float((base_low - stop) / d_eff),
        "cand_risk_datr": float(risk / d_eff),
        "cand_risk_atr2h": float(risk / a2h),
        "cand_reward_datr": float(reward / d_eff),
        "cand_rr": rr,
        "cand_runner_rr": runner_rr,
        "cand_entry_offset_datr": float((e1 - uoc_body_hi) / d_birth),
        "is_scale_in": 0.0,
    }


def simulate_entry_mode_from_bars(
    bars: Sequence[Bar],
    zone_end: int,
    t_appr: int,
    anchors: dict[str, float],
    entry_mode: str,
    stop_k_atr: float,
    appr_atr2h: float,
    appr_datr: float,
    sl_candidate_name: str = "baseline_25_datr",
    a5r_q85_sweep_atr: float = np.nan,
    vol_ratio_2h: float = np.nan,
    a5r_p_sweep: float = np.nan,
    max_age_bars: int = MAX_AGE_BARS,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    lock_r: float = SWING_DEFAULT_LOCK_R,
    trail_r: float = SWING_DEFAULT_TRAIL_R,
    cap_r: float = SWING_DEFAULT_CAP_R,
    atr2h_series: np.ndarray | None = None,
    datr_series: np.ndarray | None = None,
    prior_day_ema_map: dict[str, dict[str, float]] | None = None,
    touch_absorption: float = np.nan,
) -> dict[str, Any]:
    """Re-simulate an entry mode from `t_appr + 1`, compute touch features, and run Mode L1 P4."""
    plan = _build_entry_plan_any_mode(anchors, entry_mode, stop_k_atr, appr_atr2h, appr_datr)
    entry_1 = float(plan["entry"])
    entry_2 = float(plan["entry_leg2"]) if np.isfinite(float(plan["entry_leg2"])) else np.nan
    eff_entry = float(plan["eff_entry"])
    plan_stop = float(plan["stop"])
    plan_target = float(plan["target"])
    plan_target_runner = float(plan["target_runner"])
    birth_datr = float(anchors["birth_datr"])
    true_zone_low = float(anchors["true_zone_low"])

    sim_plan = simulate_causal_plan(
        bars=bars,
        zone_end=int(zone_end),
        t_appr=int(t_appr),
        entry=entry_1,
        stop=plan_stop,
        target=plan_target,
        birth_datr=birth_datr,
        entry_leg2=entry_2,
        max_age_bars=int(max_age_bars),
        target_runner=plan_target_runner,
    )

    p_rw = float(1.0 / (1.0 + float(lock_r)))
    out: dict[str, Any] = {
        "entry_mode": str(entry_mode),
        "sl_candidate_name": str(sl_candidate_name),
        "plan_entry": entry_1,
        "plan_eff_entry": eff_entry,
        "plan_stop": plan_stop,
        "plan_target": plan_target,
        "plan_target_runner": plan_target_runner,
        "plan_filled": int(sim_plan["filled"]),
        "expiry_reason": str(sim_plan["expiry_reason"]),
        "fill_index": int(sim_plan["fill_index"]),
        "same_bar": int(sim_plan["same_bar"]),
        "close_le_stop": int(sim_plan["close_le_stop"]),
        "touch_low": np.nan,
        "touch_atr2h": np.nan,
        "fill_datr": np.nan,
        "touch_close_loc": np.nan,
        "touch_wick_rej_ratio": np.nan,
        "cb_close_above_entry_r": np.nan,
        "cb_ema20_blocks_runner": np.nan,
        "cb_ema50_blocks_runner": np.nan,
        "cb_d_above_ema200": np.nan,
        "cb_d_ema50_gt_ema200": np.nan,
        "cb_d_ema200_dist_atr": np.nan,
        "struct_tier": "SKIP",
        "sl_tier": "",
    }
    out.update(_empty_mode_l1_result("not_triggered", bars, max(0, min(int(t_appr), len(bars) - 1)), p_rw))

    if (
        int(sim_plan["filled"]) != 1
        or int(sim_plan["same_bar"]) != 0
        or int(sim_plan["close_le_stop"]) != 0
    ):
        if int(sim_plan["filled"]) == 1:
            out["status"] = "blocked_same_bar_or_close_le_stop"
            out["exit_reason"] = out["status"]
        else:
            out["status"] = str(sim_plan["expiry_reason"])
            out["exit_reason"] = out["status"]
        return out

    fill_idx = int(sim_plan["fill_index"])
    vis = bars[: fill_idx + 1]
    a2h_arr = atr2h_series[: fill_idx + 1] if atr2h_series is not None else compute_causal_atr2h_series(vis)
    datr_arr = datr_series[: fill_idx + 1] if datr_series is not None else compute_causal_datr_series(vis, a2h_arr)

    tb = vis[fill_idx]
    t_open = float(tb.open)
    t_high = float(tb.high)
    t_low = float(tb.low)
    t_close = float(tb.close)
    t_rng = max(t_high - t_low, 1e-9)
    t_atr2h = float(a2h_arr[fill_idx])
    f_datr = float(datr_arr[fill_idx])

    touch_close_loc = float((t_close - t_low) / t_rng)
    lower_wick = max(min(t_open, t_close) - t_low, 0.0)
    touch_wick_rej_ratio = float(lower_wick / t_rng)
    plan_risk = max(eff_entry - plan_stop, 1e-6)
    cb_close_above_entry_r = float((t_close - eff_entry) / plan_risk)

    e20 = tb.ema_20
    e50 = tb.ema_50
    has_e20 = e20 is not None and e20 == e20
    has_e50 = e50 is not None and e50 == e50
    cb_ema20_blocks_runner = 1.0 if (has_e20 and t_close < float(e20) < plan_target_runner) else 0.0
    cb_ema50_blocks_runner = 1.0 if (has_e50 and t_close < float(e50) < plan_target_runner) else 0.0

    if prior_day_ema_map is not None:
        pd_ema = prior_day_ema_map.get(str(tb.date), {})
    else:
        pd_ema = compute_prior_day_daily_emas(vis, fill_idx)
    cb_d_above_ema200 = _finite_or(pd_ema.get("d_above_ema200"), np.nan)
    cb_d_ema50_gt_ema200 = _finite_or(pd_ema.get("d_ema50_gt_ema200"), np.nan)
    cb_d_ema200_dist_atr = _finite_or(pd_ema.get("d_ema200_dist_atr"), np.nan)

    d200_ok = np.isfinite(cb_d_above_ema200) and cb_d_above_ema200 == 1.0
    if d200_ok and cb_ema50_blocks_runner == 0.0 and cb_ema20_blocks_runner == 0.0:
        struct_tier = "A+"
    elif d200_ok and cb_ema50_blocks_runner == 0.0:
        struct_tier = "STD"
    else:
        struct_tier = "SKIP"

    _, sl_tier = compute_bounded_sl_price(
        candidate_name=sl_candidate_name,
        live_entry_ref=t_close,
        a5r_stop=plan_stop,
        true_zone_low=true_zone_low,
        fill_datr=f_datr,
        touch_atr2h=t_atr2h,
        touch_low=t_low,
        a5r_q85_sweep_atr=a5r_q85_sweep_atr,
        vol_ratio_2h=vol_ratio_2h,
        a5r_p_sweep=a5r_p_sweep,
        touch_wick_rej_ratio=touch_wick_rej_ratio,
        touch_close_loc=touch_close_loc,
        touch_absorption=touch_absorption,
    )

    def _stop_fn(ref_entry: float) -> float:
        sp, _ = compute_bounded_sl_price(
            candidate_name=sl_candidate_name,
            live_entry_ref=ref_entry,
            a5r_stop=plan_stop,
            true_zone_low=true_zone_low,
            fill_datr=f_datr,
            touch_atr2h=t_atr2h,
            touch_low=t_low,
            a5r_q85_sweep_atr=a5r_q85_sweep_atr,
            vol_ratio_2h=vol_ratio_2h,
            a5r_p_sweep=a5r_p_sweep,
            touch_wick_rej_ratio=touch_wick_rej_ratio,
            touch_close_loc=touch_close_loc,
            touch_absorption=touch_absorption,
        )
        return sp

    sim_l1 = simulate_mode_l1_with_custom_stop(
        bars=bars,
        fill_at=fill_idx,
        a5r_stop=plan_stop,
        stop_fn_or_price=_stop_fn,
        lock_r=lock_r,
        trail_r=trail_r,
        cap_r=cap_r,
        max_hold_bars=max_hold_bars,
    )

    out.update(
        {
            "touch_low": t_low,
            "touch_atr2h": t_atr2h,
            "fill_datr": f_datr,
            "touch_close_loc": touch_close_loc,
            "touch_wick_rej_ratio": touch_wick_rej_ratio,
            "cb_close_above_entry_r": cb_close_above_entry_r,
            "cb_ema20_blocks_runner": cb_ema20_blocks_runner,
            "cb_ema50_blocks_runner": cb_ema50_blocks_runner,
            "cb_d_above_ema200": cb_d_above_ema200,
            "cb_d_ema50_gt_ema200": cb_d_ema50_gt_ema200,
            "cb_d_ema200_dist_atr": cb_d_ema200_dist_atr,
            "struct_tier": struct_tier,
            "sl_tier": sl_tier,
        }
    )
    out.update(sim_l1)
    return out


def summarize_trade_metrics(
    df: pd.DataFrame,
    ret_25_col: str,
    ret_10_col: str,
    risk_pct_col: str,
    start_time_col: str,
    end_time_col: str,
    year_col: str,
    max_open: int = 8,
) -> dict[str, Any]:
    """Summarize dual-cost trade metrics, yearly breakdown, and max-concurrency cap stats.

    `risk_pct_col` is expected as a fraction (`(entry - stop) / entry`, e.g. `0.0718` for `7.18%`).
    """
    if df is None or len(df) == 0 or ret_25_col not in df.columns:
        return {
            "n": 0,
            "median_sl_pct": 0.0,
            "green_pct": 0.0,
            "mean_net_r_25bps": 0.0,
            "mean_net_r_010r": 0.0,
            "total_r_25bps": 0.0,
            "total_r_010r": 0.0,
            "pf_25bps": 0.0,
            "pf_010r": 0.0,
            "max_dd_r_25bps": 0.0,
            "max_dd_r_010r": 0.0,
            "avg_pct_return_25bps": 0.0,
            "pos_years": 0,
            "total_years": 0,
            "year_breakdown": {},
            "capped_max8_n": 0,
            "capped_max8_exp_r_25bps": 0.0,
            "capped_max8_total_r_25bps": 0.0,
            "capped_max8_pf_25bps": 0.0,
            "capped_max8_max_dd_r": 0.0,
            "peak_concurrent": 0,
        }

    sub = df[pd.to_numeric(df[ret_25_col], errors="coerce").notna()].copy()
    if len(sub) == 0:
        return summarize_trade_metrics(
            sub, ret_25_col, ret_10_col, risk_pct_col, start_time_col, end_time_col, year_col, max_open=max_open
        )

    r25 = pd.to_numeric(sub[ret_25_col], errors="coerce").to_numpy(dtype=float)
    r10 = (
        pd.to_numeric(sub[ret_10_col], errors="coerce").to_numpy(dtype=float)
        if ret_10_col in sub.columns
        else np.full(len(sub), np.nan, dtype=float)
    )
    rp = (
        pd.to_numeric(sub[risk_pct_col], errors="coerce").to_numpy(dtype=float)
        if risk_pct_col in sub.columns
        else np.full(len(sub), np.nan, dtype=float)
    )

    stats_25 = compute_portfolio_stats(r25)
    stats_10 = compute_portfolio_stats(r10)

    rp_ok = np.isfinite(rp) & (rp > 0)
    median_sl_pct = float(np.median(rp[rp_ok]) * 100.0) if np.any(rp_ok) else 0.0
    both_ok = np.isfinite(r25) & np.isfinite(rp)
    avg_pct_ret_25 = float(np.mean(r25[both_ok] * rp[both_ok] * 100.0)) if np.any(both_ok) else 0.0

    year_breakdown: dict[str, dict[str, float | int]] = {}
    pos_years = 0
    total_years = 0
    if year_col in sub.columns:
        for yr, grp in sub.groupby(year_col, sort=True):
            yr_vals = pd.to_numeric(grp[ret_25_col], errors="coerce").to_numpy(dtype=float)
            yr_stats = compute_portfolio_stats(yr_vals)
            if yr_stats["n"] > 0:
                total_years += 1
                if yr_stats["mean_r"] > 0.0:
                    pos_years += 1
                year_key = str(int(yr)) if pd.notna(yr) and str(yr).replace(".", "", 1).isdigit() else str(yr)
                year_breakdown[year_key] = {
                    "n": int(yr_stats["n"]),
                    "mean_r_25bps": float(yr_stats["mean_r"]),
                    "total_r_25bps": float(yr_stats["total_r"]),
                    "green_pct": float(yr_stats["green_pct"]),
                    "pf_25bps": float(yr_stats["pf"]),
                }

    capped = simulate_capped_concurrency(
        sub,
        return_col=ret_25_col,
        start_col=start_time_col,
        end_col=end_time_col,
        max_open=int(max_open),
    )

    return {
        "n": int(stats_25["n"]),
        "median_sl_pct": round(median_sl_pct, 3),
        "green_pct": float(stats_25["green_pct"]),
        "mean_net_r_25bps": float(stats_25["mean_r"]),
        "mean_net_r_010r": float(stats_10["mean_r"]),
        "total_r_25bps": float(stats_25["total_r"]),
        "total_r_010r": float(stats_10["total_r"]),
        "pf_25bps": float(stats_25["pf"]),
        "pf_010r": float(stats_10["pf"]),
        "max_dd_r_25bps": float(stats_25["max_dd"]),
        "max_dd_r_010r": float(stats_10["max_dd"]),
        "avg_pct_return_25bps": round(avg_pct_ret_25, 4),
        "pos_years": int(pos_years),
        "total_years": int(total_years),
        "year_breakdown": year_breakdown,
        "capped_max8_n": int(capped["n"]),
        "capped_max8_exp_r_25bps": float(capped["mean_r"]),
        "capped_max8_total_r_25bps": float(capped["total_r"]),
        "capped_max8_pf_25bps": float(capped["pf"]),
        "capped_max8_max_dd_r": float(capped["max_dd"]),
        "peak_concurrent": int(capped["peak_concurrent"]),
    }


__all__ = [
    "COST_BPS_ROUNDTRIP",
    "COST_R_STRESS",
    "MAX_AGE_BARS",
    "MAX_RR_CAP",
    "SWING_DEFAULT_CAP_R",
    "SWING_DEFAULT_LOCK_R",
    "SWING_DEFAULT_SL_DATR_K",
    "SWING_DEFAULT_TRAIL_R",
    "SWING_MAX_HOLD_BARS",
    "SWING_RUNNER_TP_R",
    "build_candidate_plan",
    "compute_bounded_sl_price",
    "compute_causal_atr2h_series",
    "compute_causal_datr_series",
    "compute_trade_cost_r",
    "find_approach_bar",
    "simulate_entry_mode_from_bars",
    "simulate_mode_l1_runner_with_custom_stop",
    "simulate_mode_l1_with_custom_stop",
    "summarize_trade_metrics",
]
