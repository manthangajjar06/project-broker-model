"""V2 Phase A: Decoupled `fill_datr` Swing Simulators & Causal Swing Mode L2 Engine.

Eliminates V1's tight-SL `+0.50R` breakeven choke and friction drag while preserving
100% post-close causality (zero `bars[fill_at].high` reads anywhere) and machine-precision
parity with Job 2 Run #6 (`P4_SWING_SAFE` at `2.50x dATR` and `P3_SWING_RUNNER` at `2.00x dATR`).

Provides:
  1. `make_zone_anchored_stop_fn`: Hard-floored (`>= 1.25x dATR`) zone-anchored Daily-ATR stop
     rule matching `1.50 -> 1.00`, `2.00 -> 1.25`, `2.50 -> 1.50` zone buffers identically.
  2. `simulate_p4_swing_safe`: Run #6 safe baseline wrapper (`sl_datr_k=2.50` parity `0.0`).
  3. `simulate_p3_swing_runner`: Constant-R runner wrapper (`sl_datr_k=2.00` parity `0.0`).
  4. `simulate_p4_decoupled`: Partial-lock + BE + Chandelier swing exit decoupled to `fill_datr`.
  5. `simulate_p3_decoupled`: Zero-BE-choke `fixed_tp` (`3.00 / 3.75 / 4.50x dATR`) or `trail`
     (`+1.75x dATR` arm, `1.50x dATR` Chandelier trail, `6.50x dATR` cap) decoupled swing exit.
  6. `simulate_swing_mode_l2`: 1-day (`4`-bar) post-touch limit pullback engine (`uoc_high + 0.15x dATR`)
     with runaway cancel (`+1.10x dATR`), conservative ambiguity rejection, and anti-optimism
     suppression of same-bar upside on pullback fill bars.
  7. `summarize_mode_l2_metrics`: Dual audit of conditional (`filled`) and unconditional
     (`fill_rate * filled_exp_r`) expectancy across `25 bps` and `0.10R` stress costs.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from imc_paths import ensure_sys_paths

ensure_sys_paths()

from Model.load import Bar  # noqa: E402
from anchors_sim import SWING_ZONE_LOW_DATR  # noqa: E402
from imc_simulators import (  # noqa: E402
    COST_BPS_ROUNDTRIP,
    COST_R_STRESS,
    MAX_RR_CAP,
    SWING_MAX_HOLD_BARS,
    _bar_year,
    _safe_clock_str,
    compute_trade_cost_r,
    simulate_mode_l1_runner_with_custom_stop,
    simulate_mode_l1_with_custom_stop,
)

# ---------------------------------------------------------------------------
# V2 Phase A Constants
# ---------------------------------------------------------------------------

MIN_SWING_SL_DATR: float = 1.25

P4_DECOUPLED_LOCK_DATR: float = 1.00
P4_DECOUPLED_LOCK_MIN_R: float = 0.75
P4_DECOUPLED_TRAIL_DATR: float = 1.50
P4_DECOUPLED_TRAIL_MIN_R: float = 0.75
P4_DECOUPLED_CAP_DATR: float = 6.50
P4_DECOUPLED_CAP_MIN_R: float = 3.00

P3_DECOUPLED_TP_DATR_GRID: tuple[float, ...] = (3.00, 3.75, 4.50)
P3_DECOUPLED_ARM_DATR: float = 1.75
P3_DECOUPLED_TRAIL_DATR: float = 1.50
P3_DECOUPLED_CAP_DATR: float = 6.50

MODE_L2_MAX_WAIT_BARS: int = 4
MODE_L2_PB_OFFSET_DATR: float = 0.15
MODE_L2_CANCEL_UP_DATR: float = 1.10

STANDARD_RESULT_KEYS: tuple[str, ...] = (
    "filled",
    "status",
    "live_entry",
    "stop_price",
    "lock_price",
    "cap_price",
    "risk_pct",
    "cost_r_25bps",
    "gross_r",
    "net_r_25bps",
    "net_r_010r",
    "pct_return_25bps",
    "pct_return_010r",
    "y_win_25bps",
    "y_win_010r",
    "dur_bars",
    "entry_index",
    "resolve_index",
    "entry_time",
    "resolve_time",
    "outcome_known_year",
    "exit_reason",
    "p_rw",
)

MODE_L2_RESULT_KEYS: tuple[str, ...] = STANDARD_RESULT_KEYS + (
    "l2_entry_status",
    "l2_wait_bars",
)

_VALID_P3_DECOUPLED_MODES: tuple[str, ...] = ("fixed_tp", "trail")
_VALID_L2_EXIT_KINDS: tuple[str, ...] = (
    "p3_decoupled_fixed",
    "p3_decoupled_trail",
    "p4_decoupled",
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _safe_datr(fill_datr: float) -> float:
    """Return finite positive `fill_datr` floored at `1e-6`."""
    try:
        fv = float(fill_datr)
    except (TypeError, ValueError):
        return 1e-6
    if not np.isfinite(fv):
        return 1e-6
    return max(fv, 1e-6)


def _empty_standard_result(
    status: str,
    bars: Sequence[Bar],
    ref_idx: int,
    p_rw: float,
) -> dict[str, int | float | str]:
    """Construct canonical unfilled simulator result dictionary with all 23 standard keys."""
    safe_idx = max(0, min(int(ref_idx), len(bars) - 1)) if len(bars) > 0 else 0
    return {
        "filled": 0,
        "status": str(status),
        "live_entry": np.nan,
        "stop_price": np.nan,
        "lock_price": np.nan,
        "cap_price": np.nan,
        "risk_pct": np.nan,
        "cost_r_25bps": np.nan,
        "gross_r": np.nan,
        "net_r_25bps": np.nan,
        "net_r_010r": np.nan,
        "pct_return_25bps": np.nan,
        "pct_return_010r": np.nan,
        "y_win_25bps": np.nan,
        "y_win_010r": np.nan,
        "dur_bars": 0,
        "entry_index": -1,
        "resolve_index": -1,
        "entry_time": "",
        "resolve_time": "",
        "outcome_known_year": _bar_year(bars, safe_idx),
        "exit_reason": str(status),
        "p_rw": float(p_rw),
    }


def _empty_mode_l2_result(
    status: str,
    bars: Sequence[Bar],
    ref_idx: int,
    p_rw: float,
    l2_entry_status: str | None = None,
    l2_wait_bars: int = 0,
) -> dict[str, int | float | str]:
    """Construct canonical unfilled Mode L2 result dictionary with all 25 Mode L2 keys."""
    res = _empty_standard_result(status=status, bars=bars, ref_idx=ref_idx, p_rw=p_rw)
    res["l2_entry_status"] = str(l2_entry_status if l2_entry_status is not None else status)
    res["l2_wait_bars"] = int(l2_wait_bars)
    return res


def _attach_gross_and_win010_from_l1(
    res: dict[str, int | float | str],
    cost_r_stress: float,
) -> dict[str, int | float | str]:
    """Upgrade a V1 Mode L1 simulator result dict to the canonical 23-key V2 schema."""
    is_filled = int(res["filled"]) == 1
    if is_filled:
        net_10 = float(res["net_r_010r"])
        gross_r = float(net_10 + float(cost_r_stress))
        y_win_10 = 1.0 if net_10 > 0.0 else 0.0
    else:
        gross_r = np.nan
        y_win_10 = np.nan

    return {
        "filled": int(res["filled"]),
        "status": str(res["status"]),
        "live_entry": float(res["live_entry"]),
        "stop_price": float(res["stop_price"]),
        "lock_price": float(res["lock_price"]),
        "cap_price": float(res["cap_price"]),
        "risk_pct": float(res["risk_pct"]),
        "cost_r_25bps": float(res["cost_r_25bps"]),
        "gross_r": gross_r,
        "net_r_25bps": float(res["net_r_25bps"]),
        "net_r_010r": float(res["net_r_010r"]),
        "pct_return_25bps": float(res["pct_return_25bps"]),
        "pct_return_010r": float(res["pct_return_010r"]),
        "y_win_25bps": float(res["y_win_25bps"]),
        "y_win_010r": y_win_10,
        "dur_bars": int(res["dur_bars"]),
        "entry_index": int(res["entry_index"]),
        "resolve_index": int(res["resolve_index"]),
        "entry_time": str(res["entry_time"]),
        "resolve_time": str(res["resolve_time"]),
        "outcome_known_year": int(res["outcome_known_year"]),
        "exit_reason": str(res["exit_reason"]),
        "p_rw": float(res["p_rw"]),
    }


def _fallback_decoupled_p_rw(
    exit_kind: str,
    sl_datr_k: float,
    tp_datr: float,
    arm_datr: float,
    lock_datr: float,
    lock_min_r: float,
) -> float:
    """Compute a finite nominal random-walk barrier probability for early unfilled exits."""
    k_f = max(float(sl_datr_k), 1e-6)
    if exit_kind == "p3_decoupled_fixed":
        up = max(float(tp_datr), 1e-6)
    elif exit_kind == "p3_decoupled_trail":
        up = max(float(arm_datr), 1e-6)
    elif exit_kind == "p4_decoupled":
        up = max(float(lock_datr), float(lock_min_r) * k_f, 1e-6)
    else:
        raise ValueError(f"Unsupported exit_kind: {exit_kind!r}")
    return float(k_f / (k_f + up))


def _run_decoupled_exit_loop(
    bars: Sequence[Bar],
    entry_idx: int,
    live_entry: float,
    stop_p: float,
    datr: float,
    exit_kind: str,
    allow_same_bar_upside: bool,
    tp_datr: float = 3.75,
    arm_datr: float = P3_DECOUPLED_ARM_DATR,
    trail_datr: float = P3_DECOUPLED_TRAIL_DATR,
    cap_datr: float = P3_DECOUPLED_CAP_DATR,
    lock_datr: float = P4_DECOUPLED_LOCK_DATR,
    lock_min_r: float = P4_DECOUPLED_LOCK_MIN_R,
    trail_min_r: float = P4_DECOUPLED_TRAIL_MIN_R,
    cap_min_r: float = P4_DECOUPLED_CAP_MIN_R,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Shared zero-optimism bar-by-bar exit engine for all decoupled P3/P4 & Mode L2 trades.

    Rules enforced identically across Mode L1 and Mode L2:
      - Conservative stop-first tie-breaking on every bar (`lo <= cur_stop` checked first).
      - Overnight/inter-bar gap slippage below `cur_stop` (`op < cur_stop` on `j > entry_idx`)
        fills at `min(cur_stop, op)`.
      - When `allow_same_bar_upside` is `False` (Mode L2 `pullback_fill` on bar `entry_idx`),
        bar `entry_idx` still checks `lo <= stop_p` for same-bar stop-outs, while strictly
        suppressing same-bar TP, lock, cap, peak-high update, and trail arming until `j + 1`.
      - Newly armed BE or Chandelier stops take effect strictly from bar `j + 1` onward.
    """
    if int(max_hold_bars) < 1:
        raise ValueError(f"max_hold_bars must be >= 1, got {max_hold_bars!r}")

    n = len(bars)
    entry_f = float(live_entry)
    stop_f = float(stop_p)
    risk = max(entry_f - stop_f, 1e-6)
    risk_pct = float(risk / max(entry_f, 1e-6))
    cost_r_25 = compute_trade_cost_r(entry_f, stop_f, cost_bps)
    entry_time = _safe_clock_str(bars[entry_idx])

    if exit_kind == "p4_decoupled":
        lock_dist = float(max(float(lock_datr) * datr, float(lock_min_r) * risk))
        trail_dist = float(max(float(trail_datr) * datr, float(trail_min_r) * risk))
        cap_dist = float(max(float(cap_datr) * datr, float(cap_min_r) * risk))
        lock_p = float(entry_f + lock_dist)
        cap_p = float(entry_f + cap_dist)
        arm_p = np.nan
        p_rw = float(risk / (risk + lock_dist))
    elif exit_kind == "p3_decoupled_fixed":
        tp_dist = float(float(tp_datr) * datr)
        lock_p = np.nan
        cap_p = float(entry_f + tp_dist)
        trail_dist = 0.0
        arm_p = np.nan
        p_rw = float(risk / (risk + tp_dist))
    elif exit_kind == "p3_decoupled_trail":
        arm_dist = float(float(arm_datr) * datr)
        trail_dist = float(float(trail_datr) * datr)
        cap_dist = float(float(cap_datr) * datr)
        lock_p = np.nan
        cap_p = float(entry_f + cap_dist)
        arm_p = float(entry_f + arm_dist)
        p_rw = float(risk / (risk + arm_dist))
    else:
        raise ValueError(
            f"Unknown exit_kind {exit_kind!r}; expected one of {_VALID_L2_EXIT_KINDS}."
        )

    def _to_r(price: float) -> float:
        return float(np.clip((float(price) - entry_f) / risk, -3.0, MAX_RR_CAP))

    def _finish(gross_r_val: float, res_idx: int, reason: str) -> dict[str, int | float | str]:
        gross_f = float(gross_r_val)
        net_25 = float(gross_f - cost_r_25)
        net_10 = float(gross_f - float(cost_r_stress))
        return {
            "filled": 1,
            "status": "filled",
            "live_entry": entry_f,
            "stop_price": stop_f,
            "lock_price": float(lock_p) if np.isfinite(lock_p) else np.nan,
            "cap_price": float(cap_p) if np.isfinite(cap_p) else np.nan,
            "risk_pct": risk_pct,
            "cost_r_25bps": cost_r_25,
            "gross_r": gross_f,
            "net_r_25bps": net_25,
            "net_r_010r": net_10,
            "pct_return_25bps": float(net_25 * risk_pct * 100.0),
            "pct_return_010r": float(net_10 * risk_pct * 100.0),
            "y_win_25bps": 1.0 if net_25 > 0.0 else 0.0,
            "y_win_010r": 1.0 if net_10 > 0.0 else 0.0,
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
    cur_stop = stop_f
    peak_high = entry_f

    if exit_kind == "p4_decoupled":
        booked_lock = False
        r_booked = 0.0
        rem_frac = 1.0
        lock_r_equiv = _to_r(lock_p)
        cap_r_equiv = _to_r(cap_p)

        for j in range(entry_idx, end_j):
            bj = bars[j]
            lo, hi, op = float(bj.low), float(bj.high), float(bj.open)
            can_upside = bool(allow_same_bar_upside) or (j > entry_idx)

            if not booked_lock:
                if lo <= cur_stop:
                    exit_p = min(cur_stop, op) if (j > entry_idx and op < cur_stop) else cur_stop
                    return _finish(_to_r(exit_p), j, "stop_loss")

                if can_upside and hi >= lock_p:
                    booked_lock = True
                    r_booked = 0.50 * lock_r_equiv
                    rem_frac = 0.50
                    peak_high = max(peak_high, hi)
                    if hi >= cap_p:
                        gross = r_booked + rem_frac * cap_r_equiv
                        return _finish(gross, j, "lock_and_cap_same_bar")
                    # BE + Chandelier stop takes effect strictly from bar j + 1 onward
                    cur_stop = max(entry_f, peak_high - trail_dist)
            else:
                if lo <= cur_stop:
                    exit_p = min(cur_stop, op) if op < cur_stop else cur_stop
                    gross = r_booked + rem_frac * _to_r(exit_p)
                    reason = "be_exit" if abs(cur_stop - entry_f) <= 1e-6 else "chandelier_trail"
                    return _finish(gross, j, reason)

                if hi >= cap_p:
                    gross = r_booked + rem_frac * cap_r_equiv
                    return _finish(gross, j, "cap_target")

                if hi > peak_high:
                    peak_high = hi
                cur_stop = max(cur_stop, entry_f, peak_high - trail_dist)

        last_idx = max(entry_idx, end_j - 1)
        last_close = float(bars[last_idx].close)
        gross = (r_booked + rem_frac * _to_r(last_close)) if booked_lock else _to_r(last_close)
        reason = "max_hold_close" if end_j < n else "eod_close"
        return _finish(gross, last_idx, reason)

    if exit_kind == "p3_decoupled_fixed":
        tp_r_equiv = _to_r(cap_p)
        for j in range(entry_idx, end_j):
            bj = bars[j]
            lo, hi, op = float(bj.low), float(bj.high), float(bj.open)
            can_upside = bool(allow_same_bar_upside) or (j > entry_idx)

            if lo <= cur_stop:
                exit_p = min(cur_stop, op) if (j > entry_idx and op < cur_stop) else cur_stop
                return _finish(_to_r(exit_p), j, "stop_loss")

            if can_upside and hi >= cap_p:
                return _finish(tp_r_equiv, j, "runner_tp")

        last_idx = max(entry_idx, end_j - 1)
        last_close = float(bars[last_idx].close)
        reason = "max_hold_close" if end_j < n else "eod_close"
        return _finish(_to_r(last_close), last_idx, reason)

    # exit_kind == "p3_decoupled_trail"
    trail_armed = False
    cap_r_equiv = _to_r(cap_p)
    for j in range(entry_idx, end_j):
        bj = bars[j]
        lo, hi, op = float(bj.low), float(bj.high), float(bj.open)
        can_upside = bool(allow_same_bar_upside) or (j > entry_idx)

        if lo <= cur_stop:
            exit_p = min(cur_stop, op) if (j > entry_idx and op < cur_stop) else cur_stop
            reason = "trail_stop" if trail_armed else "stop_loss"
            return _finish(_to_r(exit_p), j, reason)

        if can_upside:
            if hi >= cap_p:
                return _finish(cap_r_equiv, j, "cap_target")

            if hi > peak_high:
                peak_high = hi
            if not trail_armed and hi >= arm_p:
                trail_armed = True
            if trail_armed:
                # Armed Chandelier stop takes effect strictly from bar j + 1 onward
                cur_stop = max(cur_stop, entry_f, peak_high - trail_dist)

    last_idx = max(entry_idx, end_j - 1)
    last_close = float(bars[last_idx].close)
    reason = "max_hold_close" if end_j < n else "eod_close"
    return _finish(_to_r(last_close), last_idx, reason)


# ---------------------------------------------------------------------------
# Public V2 Phase A Simulators & Metrics
# ---------------------------------------------------------------------------


def make_zone_anchored_stop_fn(
    sl_datr_k: float,
    a5r_stop: float,
    true_zone_low: float,
    fill_datr: float,
    enforce_min_floor: bool = True,
    zone_low_datr: float | None = None,
) -> Callable[[float], float]:
    """Create a strictly causal zone-anchored Daily-ATR swing stop function `stop_fn(ref_entry)`.

    Enforces `sl_datr_k >= MIN_SWING_SL_DATR` (`1.25`) when `enforce_min_floor=True` so ultra-tight
    high-friction stops (`~1.5%`, `25 bps` = `0.19R` drag) cannot enter V2 swing arms.

    Zone buffer mapping (when `zone_low_datr is None`):
      `zone_buf = clip(0.50 * sl_datr_k + 0.25, 0.75, 1.50)`
    which reproduces V1/Run #6 P4 tier buffers identically at `1.50 -> 1.00`, `2.00 -> 1.25`, `2.50 -> 1.50`.
    Pass `zone_low_datr=SWING_ZONE_LOW_DATR` (`1.50`) to match `anchors_sim.compute_swing_levels` bit-for-bit.
    """
    k = float(sl_datr_k)
    if not np.isfinite(k) or k <= 0.0:
        raise ValueError(f"sl_datr_k must be finite and positive, got {sl_datr_k!r}")
    if enforce_min_floor and k < MIN_SWING_SL_DATR - 1e-9:
        raise ValueError(
            f"sl_datr_k={k:.4f} violates hard swing floor MIN_SWING_SL_DATR={MIN_SWING_SL_DATR:.2f}."
        )

    zone_buf = (
        float(zone_low_datr)
        if zone_low_datr is not None
        else float(np.clip(0.50 * k + 0.25, 0.75, 1.50))
    )
    a5_s = float(a5r_stop)
    tzl = float(true_zone_low)
    datr = _safe_datr(fill_datr)

    return lambda ref_entry: float(min(a5_s, tzl - zone_buf * datr, float(ref_entry) - k * datr))


def simulate_p4_swing_safe(
    bars: Sequence[Bar],
    fill_at: int,
    a5r_stop: float,
    true_zone_low: float,
    fill_datr: float,
    sl_datr_k: float = 2.50,
    lock_r: float = 0.50,
    trail_r: float = 0.75,
    cap_r: float = 3.00,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Simulate Mode L1 `P4_SWING_SAFE` (Job 2 Run #6 safe fallback arm `a_0` at `sl_datr_k=2.50`).

    Delegates directly to `imc_simulators.simulate_mode_l1_with_custom_stop` with
    `make_zone_anchored_stop_fn` for bit-exact (`0.0` diff) parity with Run #6 `baseline_25_datr`,
    and attaches `gross_r` and `y_win_010r`. Never reads touch-bar high.
    """
    stop_fn = make_zone_anchored_stop_fn(
        sl_datr_k=sl_datr_k,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        enforce_min_floor=True,
    )
    res = simulate_mode_l1_with_custom_stop(
        bars=bars,
        fill_at=fill_at,
        a5r_stop=a5r_stop,
        stop_fn_or_price=stop_fn,
        lock_r=lock_r,
        trail_r=trail_r,
        cap_r=cap_r,
        max_hold_bars=max_hold_bars,
        cost_bps=cost_bps,
        cost_r_stress=cost_r_stress,
    )
    return _attach_gross_and_win010_from_l1(res, cost_r_stress=cost_r_stress)


def simulate_p3_swing_runner(
    bars: Sequence[Bar],
    fill_at: int,
    a5r_stop: float,
    true_zone_low: float,
    fill_datr: float,
    sl_datr_k: float = 2.00,
    tp_r: float = 1.50,
    trail_r: float | None = None,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Simulate Mode L1 `P3_SWING_RUNNER` (Bandit arm `a_1` at `sl_datr_k=2.00, tp_r=1.50`).

    Delegates directly to `imc_simulators.simulate_mode_l1_runner_with_custom_stop` with
    `make_zone_anchored_stop_fn` and attaches `gross_r` and `y_win_010r`.
    Never reads touch-bar high.
    """
    stop_fn = make_zone_anchored_stop_fn(
        sl_datr_k=sl_datr_k,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        enforce_min_floor=True,
        zone_low_datr=SWING_ZONE_LOW_DATR,
    )
    res = simulate_mode_l1_runner_with_custom_stop(
        bars=bars,
        fill_at=fill_at,
        a5r_stop=a5r_stop,
        stop_fn_or_price=stop_fn,
        tp_r=tp_r,
        trail_r=trail_r,
        max_hold_bars=max_hold_bars,
        cost_bps=cost_bps,
        cost_r_stress=cost_r_stress,
    )
    return _attach_gross_and_win010_from_l1(res, cost_r_stress=cost_r_stress)


def simulate_p4_decoupled(
    bars: Sequence[Bar],
    fill_at: int,
    a5r_stop: float,
    true_zone_low: float,
    fill_datr: float,
    sl_datr_k: float = 2.00,
    lock_datr: float = P4_DECOUPLED_LOCK_DATR,
    lock_min_r: float = P4_DECOUPLED_LOCK_MIN_R,
    trail_datr: float = P4_DECOUPLED_TRAIL_DATR,
    trail_min_r: float = P4_DECOUPLED_TRAIL_MIN_R,
    cap_datr: float = P4_DECOUPLED_CAP_DATR,
    cap_min_r: float = P4_DECOUPLED_CAP_MIN_R,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Simulate Mode L1 `P4_DECOUPLED` partial-lock + BE + Chandelier swing exit.

    Decouples partial lock, Chandelier trail distance, and upper cap to `fill_datr`
    (with live-`R` minimum floors) so tightening `sl_datr_k` from `2.50` to `1.50–2.00`
    does not prematurely pull the breakeven trigger into normal `2h` noise.
    Never reads touch-bar high.
    """
    stop_fn = make_zone_anchored_stop_fn(
        sl_datr_k=sl_datr_k,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        enforce_min_floor=True,
    )
    datr = _safe_datr(fill_datr)
    fallback_p_rw = _fallback_decoupled_p_rw(
        exit_kind="p4_decoupled",
        sl_datr_k=sl_datr_k,
        tp_datr=0.0,
        arm_datr=0.0,
        lock_datr=lock_datr,
        lock_min_r=lock_min_r,
    )

    n = len(bars)
    if fill_at < 0 or fill_at + 1 >= n:
        return _empty_standard_result(
            status="eod_no_next_bar",
            bars=bars,
            ref_idx=max(0, min(fill_at, n - 1)),
            p_rw=fallback_p_rw,
        )

    touch_close = float(bars[fill_at].close)
    if not np.isfinite(touch_close) or not np.isfinite(float(a5r_stop)) or touch_close <= float(a5r_stop):
        return _empty_standard_result("blocked_close_le_stop", bars, fill_at, fallback_p_rw)

    planned_stop = stop_fn(touch_close)
    if not np.isfinite(planned_stop) or touch_close <= planned_stop:
        return _empty_standard_result("blocked_close_le_stop", bars, fill_at, fallback_p_rw)

    planned_risk = max(touch_close - planned_stop, 1e-6)
    planned_lock_dist = max(float(lock_datr) * datr, float(lock_min_r) * planned_risk)
    planned_lock = touch_close + planned_lock_dist
    planned_p_rw = float(planned_risk / (planned_risk + planned_lock_dist))

    entry_idx = fill_at + 1
    live_entry = float(bars[entry_idx].open)
    if not np.isfinite(live_entry) or live_entry <= planned_stop:
        return _empty_standard_result("gapped_below_stop", bars, entry_idx, planned_p_rw)
    if live_entry >= planned_lock:
        return _empty_standard_result("gapped_above_lock", bars, entry_idx, planned_p_rw)

    stop_p = stop_fn(live_entry)
    if not np.isfinite(stop_p) or live_entry <= stop_p:
        return _empty_standard_result("gapped_below_stop", bars, entry_idx, planned_p_rw)

    return _run_decoupled_exit_loop(
        bars=bars,
        entry_idx=entry_idx,
        live_entry=live_entry,
        stop_p=stop_p,
        datr=datr,
        exit_kind="p4_decoupled",
        allow_same_bar_upside=True,
        trail_datr=trail_datr,
        cap_datr=cap_datr,
        lock_datr=lock_datr,
        lock_min_r=lock_min_r,
        trail_min_r=trail_min_r,
        cap_min_r=cap_min_r,
        max_hold_bars=max_hold_bars,
        cost_bps=cost_bps,
        cost_r_stress=cost_r_stress,
    )


def simulate_p3_decoupled(
    bars: Sequence[Bar],
    fill_at: int,
    a5r_stop: float,
    true_zone_low: float,
    fill_datr: float,
    sl_datr_k: float = 2.00,
    mode: str = "fixed_tp",
    tp_datr: float = 3.75,
    arm_datr: float = P3_DECOUPLED_ARM_DATR,
    trail_datr: float = P3_DECOUPLED_TRAIL_DATR,
    cap_datr: float = P3_DECOUPLED_CAP_DATR,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Simulate Mode L1 `P3_DECOUPLED` swing exit with zero `+0.50R` breakeven choke.

    Modes:
      - `"fixed_tp"`: 100% position held to `live_entry + tp_datr * fill_datr` or `stop_loss`.
      - `"trail"` (Bandit arm `a_2`): zero early BE move; once price reaches
        `live_entry + arm_datr * fill_datr`, arms Chandelier stop
        `max(cur_stop, live_entry, peak_high - trail_datr * fill_datr)` effective strictly
        from bar `j + 1` onward, capped at `live_entry + cap_datr * fill_datr`.
    Never reads touch-bar high.
    """
    mode_norm = str(mode).strip()
    if mode_norm not in _VALID_P3_DECOUPLED_MODES:
        raise ValueError(
            f"mode must be one of {_VALID_P3_DECOUPLED_MODES}, got {mode!r}"
        )
    if mode_norm == "fixed_tp" and (not np.isfinite(float(tp_datr)) or float(tp_datr) <= 0.0):
        raise ValueError(f"tp_datr must be finite and positive, got {tp_datr!r}")
    if mode_norm == "trail":
        for pname, pval in (("arm_datr", arm_datr), ("trail_datr", trail_datr), ("cap_datr", cap_datr)):
            if not np.isfinite(float(pval)) or float(pval) <= 0.0:
                raise ValueError(f"{pname} must be finite and positive, got {pval!r}")

    stop_fn = make_zone_anchored_stop_fn(
        sl_datr_k=sl_datr_k,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        enforce_min_floor=True,
    )
    datr = _safe_datr(fill_datr)
    exit_kind = "p3_decoupled_fixed" if mode_norm == "fixed_tp" else "p3_decoupled_trail"
    fallback_p_rw = _fallback_decoupled_p_rw(
        exit_kind=exit_kind,
        sl_datr_k=sl_datr_k,
        tp_datr=tp_datr,
        arm_datr=arm_datr,
        lock_datr=0.0,
        lock_min_r=0.0,
    )

    n = len(bars)
    if fill_at < 0 or fill_at + 1 >= n:
        return _empty_standard_result(
            status="eod_no_next_bar",
            bars=bars,
            ref_idx=max(0, min(fill_at, n - 1)),
            p_rw=fallback_p_rw,
        )

    touch_close = float(bars[fill_at].close)
    if not np.isfinite(touch_close) or not np.isfinite(float(a5r_stop)) or touch_close <= float(a5r_stop):
        return _empty_standard_result("blocked_close_le_stop", bars, fill_at, fallback_p_rw)

    planned_stop = stop_fn(touch_close)
    if not np.isfinite(planned_stop) or touch_close <= planned_stop:
        return _empty_standard_result("blocked_close_le_stop", bars, fill_at, fallback_p_rw)

    planned_risk = max(touch_close - planned_stop, 1e-6)
    if mode_norm == "fixed_tp":
        planned_ceiling = touch_close + float(tp_datr) * datr
        planned_p_rw = float(planned_risk / (planned_risk + float(tp_datr) * datr))
    else:
        planned_ceiling = touch_close + float(cap_datr) * datr
        planned_p_rw = float(planned_risk / (planned_risk + float(arm_datr) * datr))

    entry_idx = fill_at + 1
    live_entry = float(bars[entry_idx].open)
    if not np.isfinite(live_entry) or live_entry <= planned_stop:
        return _empty_standard_result("gapped_below_stop", bars, entry_idx, planned_p_rw)
    if live_entry >= planned_ceiling:
        return _empty_standard_result("gapped_above_target", bars, entry_idx, planned_p_rw)

    stop_p = stop_fn(live_entry)
    if not np.isfinite(stop_p) or live_entry <= stop_p:
        return _empty_standard_result("gapped_below_stop", bars, entry_idx, planned_p_rw)

    return _run_decoupled_exit_loop(
        bars=bars,
        entry_idx=entry_idx,
        live_entry=live_entry,
        stop_p=stop_p,
        datr=datr,
        exit_kind=exit_kind,
        allow_same_bar_upside=True,
        tp_datr=tp_datr,
        arm_datr=arm_datr,
        trail_datr=trail_datr,
        cap_datr=cap_datr,
        max_hold_bars=max_hold_bars,
        cost_bps=cost_bps,
        cost_r_stress=cost_r_stress,
    )


def simulate_swing_mode_l2(
    bars: Sequence[Bar],
    fill_at: int,
    uoc_high: float,
    a5r_stop: float,
    true_zone_low: float,
    fill_datr: float,
    sl_datr_k: float = 1.50,
    exit_kind: str = "p3_decoupled_fixed",
    tp_datr: float = 3.75,
    arm_datr: float = P3_DECOUPLED_ARM_DATR,
    trail_datr: float = P3_DECOUPLED_TRAIL_DATR,
    cap_datr: float = P3_DECOUPLED_CAP_DATR,
    lock_datr: float = P4_DECOUPLED_LOCK_DATR,
    lock_min_r: float = P4_DECOUPLED_LOCK_MIN_R,
    trail_min_r: float = P4_DECOUPLED_TRAIL_MIN_R,
    cap_min_r: float = P4_DECOUPLED_CAP_MIN_R,
    max_wait_bars: int = MODE_L2_MAX_WAIT_BARS,
    pb_offset_datr: float = MODE_L2_PB_OFFSET_DATR,
    cancel_up_datr: float = MODE_L2_CANCEL_UP_DATR,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Simulate post-touch causal Swing `Mode L2` pullback entry + decoupled exit (Bandit arm `a_3`).

    Entry rules (strictly post-`fill_at` close, never reading `bars[fill_at].high`):
      - `pb_limit = uoc_high + pb_offset_datr * fill_datr`
      - `cancel_up_p = pb_limit + cancel_up_datr * fill_datr`
      - Case A (`touch_close <= pb_limit`): enters at `bars[fill_at + 1].open` (`clean_open`,
        `l2_wait_bars = 0`) subject to gap checks; same-bar upside allowed.
      - Case B (`touch_close > pb_limit`): rests limit bid at `pb_limit` for up to `max_wait_bars`:
          1. Conservative ambiguity check: if `op > pb_limit and hi >= cancel_up_p and lo <= pb_limit`,
             cancels as `missed_runaway_ambiguous` (never assumes pullback preceded runaway).
          2. Pullback fill: else if `lo <= pb_limit`, checks `op > stop_fn(op)` (else
             `cancelled_gap_stop`), fills at `live_entry = min(pb_limit, op)` (`pullback_fill`,
             `l2_wait_bars = k - fill_at`), checks `lo <= stop_p` on bar `k` itself, and suppresses
             all same-bar upside (TP / lock / cap / trail-arm) on bar `k`.
          3. Runaway cancel: else if `hi >= cancel_up_p`, cancels as `missed_runaway`.
    """
    ek = str(exit_kind).strip()
    if ek not in _VALID_L2_EXIT_KINDS:
        raise ValueError(
            f"exit_kind must be one of {_VALID_L2_EXIT_KINDS}, got {exit_kind!r}"
        )
    if int(max_wait_bars) < 1:
        raise ValueError(f"max_wait_bars must be >= 1, got {max_wait_bars!r}")

    stop_fn = make_zone_anchored_stop_fn(
        sl_datr_k=sl_datr_k,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        enforce_min_floor=True,
    )
    datr = _safe_datr(fill_datr)
    fallback_p_rw = _fallback_decoupled_p_rw(
        exit_kind=ek,
        sl_datr_k=sl_datr_k,
        tp_datr=tp_datr,
        arm_datr=arm_datr,
        lock_datr=lock_datr,
        lock_min_r=lock_min_r,
    )

    n = len(bars)
    if fill_at < 0 or fill_at + 1 >= n:
        return _empty_mode_l2_result(
            status="eod_no_next_bar",
            bars=bars,
            ref_idx=max(0, min(fill_at, n - 1)),
            p_rw=fallback_p_rw,
            l2_entry_status="eod_no_next_bar",
            l2_wait_bars=0,
        )

    if not np.isfinite(float(uoc_high)):
        return _empty_mode_l2_result(
            status="invalid_uoc_high",
            bars=bars,
            ref_idx=fill_at,
            p_rw=fallback_p_rw,
            l2_entry_status="invalid_uoc_high",
            l2_wait_bars=0,
        )

    touch_close = float(bars[fill_at].close)
    if not np.isfinite(touch_close) or not np.isfinite(float(a5r_stop)) or touch_close <= float(a5r_stop):
        return _empty_mode_l2_result(
            status="blocked_close_le_stop",
            bars=bars,
            ref_idx=fill_at,
            p_rw=fallback_p_rw,
            l2_entry_status="blocked_close_le_stop",
            l2_wait_bars=0,
        )

    planned_stop = stop_fn(touch_close)
    if not np.isfinite(planned_stop) or touch_close <= planned_stop:
        return _empty_mode_l2_result(
            status="blocked_close_le_stop",
            bars=bars,
            ref_idx=fill_at,
            p_rw=fallback_p_rw,
            l2_entry_status="blocked_close_le_stop",
            l2_wait_bars=0,
        )

    planned_risk = max(touch_close - planned_stop, 1e-6)
    if ek == "p3_decoupled_fixed":
        planned_up_dist = float(tp_datr) * datr
        planned_target_ceiling = touch_close + planned_up_dist
        planned_p_rw = float(planned_risk / (planned_risk + planned_up_dist))
        gap_target_status = "gapped_above_target"
    elif ek == "p3_decoupled_trail":
        planned_target_ceiling = touch_close + float(cap_datr) * datr
        planned_p_rw = float(planned_risk / (planned_risk + float(arm_datr) * datr))
        gap_target_status = "gapped_above_target"
    else:
        planned_lock_dist = max(float(lock_datr) * datr, float(lock_min_r) * planned_risk)
        planned_target_ceiling = touch_close + planned_lock_dist
        planned_p_rw = float(planned_risk / (planned_risk + planned_lock_dist))
        gap_target_status = "gapped_above_lock"

    pb_limit = float(uoc_high) + float(pb_offset_datr) * datr
    cancel_up_p = float(pb_limit + float(cancel_up_datr) * datr)

    entry_idx = -1
    live_entry = np.nan
    stop_p = np.nan
    l2_entry_status = ""
    l2_wait_bars = 0

    if touch_close <= pb_limit:
        # Case A: Touch bar closed inside pullback zone -> enter immediately at next bar open
        entry_idx = fill_at + 1
        live_entry = float(bars[entry_idx].open)
        if not np.isfinite(live_entry) or live_entry <= planned_stop:
            return _empty_mode_l2_result(
                status="gapped_below_stop",
                bars=bars,
                ref_idx=entry_idx,
                p_rw=planned_p_rw,
                l2_entry_status="gapped_below_stop",
                l2_wait_bars=0,
            )
        if live_entry >= cancel_up_p:
            return _empty_mode_l2_result(
                status="gapped_above_cancel",
                bars=bars,
                ref_idx=entry_idx,
                p_rw=planned_p_rw,
                l2_entry_status="gapped_above_cancel",
                l2_wait_bars=0,
            )
        if live_entry >= planned_target_ceiling:
            return _empty_mode_l2_result(
                status=gap_target_status,
                bars=bars,
                ref_idx=entry_idx,
                p_rw=planned_p_rw,
                l2_entry_status=gap_target_status,
                l2_wait_bars=0,
            )
        stop_p = stop_fn(live_entry)
        if not np.isfinite(stop_p) or live_entry <= stop_p:
            return _empty_mode_l2_result(
                status="gapped_below_stop",
                bars=bars,
                ref_idx=entry_idx,
                p_rw=planned_p_rw,
                l2_entry_status="gapped_below_stop",
                l2_wait_bars=0,
            )
        l2_entry_status = "clean_open"
        l2_wait_bars = 0
    else:
        # Case B: Touch bar closed extended above pb_limit -> rest limit bid for up to max_wait_bars
        wait_end = min(n, fill_at + 1 + int(max_wait_bars))
        for k in range(fill_at + 1, wait_end):
            bk = bars[k]
            op, hi, lo = float(bk.open), float(bk.high), float(bk.low)
            waited = int(k - fill_at)

            if op > pb_limit and hi >= cancel_up_p and lo <= pb_limit:
                return _empty_mode_l2_result(
                    status="missed_runaway_ambiguous",
                    bars=bars,
                    ref_idx=k,
                    p_rw=planned_p_rw,
                    l2_entry_status="missed_runaway_ambiguous",
                    l2_wait_bars=waited,
                )

            if lo <= pb_limit:
                stop_at_open = stop_fn(op)
                if not np.isfinite(stop_at_open) or op <= stop_at_open:
                    return _empty_mode_l2_result(
                        status="cancelled_gap_stop",
                        bars=bars,
                        ref_idx=k,
                        p_rw=planned_p_rw,
                        l2_entry_status="cancelled_gap_stop",
                        l2_wait_bars=waited,
                    )
                cand_entry = float(min(pb_limit, op))
                cand_stop = stop_fn(cand_entry)
                if not np.isfinite(cand_stop) or cand_entry <= cand_stop:
                    return _empty_mode_l2_result(
                        status="cancelled_gap_stop",
                        bars=bars,
                        ref_idx=k,
                        p_rw=planned_p_rw,
                        l2_entry_status="cancelled_gap_stop",
                        l2_wait_bars=waited,
                    )
                live_entry = cand_entry
                stop_p = cand_stop
                entry_idx = k
                l2_entry_status = "pullback_fill"
                l2_wait_bars = waited
                break

            if hi >= cancel_up_p:
                return _empty_mode_l2_result(
                    status="missed_runaway",
                    bars=bars,
                    ref_idx=k,
                    p_rw=planned_p_rw,
                    l2_entry_status="missed_runaway",
                    l2_wait_bars=waited,
                )

        if entry_idx < 0:
            last_wait_idx = max(fill_at, wait_end - 1)
            waited_total = int(max(0, last_wait_idx - fill_at))
            timeout_status = (
                "expired_wait_bars"
                if (fill_at + 1 + int(max_wait_bars) <= n)
                else "eod_wait_unfilled"
            )
            return _empty_mode_l2_result(
                status=timeout_status,
                bars=bars,
                ref_idx=last_wait_idx,
                p_rw=planned_p_rw,
                l2_entry_status=timeout_status,
                l2_wait_bars=waited_total,
            )

    res = _run_decoupled_exit_loop(
        bars=bars,
        entry_idx=entry_idx,
        live_entry=live_entry,
        stop_p=stop_p,
        datr=datr,
        exit_kind=ek,
        allow_same_bar_upside=(l2_entry_status == "clean_open"),
        tp_datr=tp_datr,
        arm_datr=arm_datr,
        trail_datr=trail_datr,
        cap_datr=cap_datr,
        lock_datr=lock_datr,
        lock_min_r=lock_min_r,
        trail_min_r=trail_min_r,
        cap_min_r=cap_min_r,
        max_hold_bars=max_hold_bars,
        cost_bps=cost_bps,
        cost_r_stress=cost_r_stress,
    )
    res["l2_entry_status"] = l2_entry_status
    res["l2_wait_bars"] = int(l2_wait_bars)
    return res


def summarize_mode_l2_metrics(
    df: pd.DataFrame,
    filled_col: str,
    r25_col: str,
    r10_col: str,
    gross_col: str | None = None,
    status_col: str | None = None,
) -> dict[str, Any]:
    """Summarize conditional (`filled == 1`) and unconditional (`fill_rate * filled_exp_r`) Mode L2 stats.

    Audits both filled expectancy and opportunity-adjusted unconditional expectancy across all
    candidate touches so tight limit bids cannot inflate apparent edge by cherry-picking fills.
    """
    status_counts: dict[str, int] = {}
    if df is not None and len(df) > 0:
        resolved_status_col: str | None = None
        if status_col is not None and status_col in df.columns:
            resolved_status_col = status_col
        elif status_col is None:
            for cand_col in ("l2_entry_status", "status"):
                if cand_col in df.columns:
                    resolved_status_col = cand_col
                    break
        if resolved_status_col is not None:
            vc = df[resolved_status_col].fillna("missing").astype(str).value_counts()
            status_counts = {str(k): int(v) for k, v in vc.items()}

    if df is None or len(df) == 0 or filled_col not in df.columns or r25_col not in df.columns:
        return {
            "n_total": 0 if df is None else int(len(df)),
            "n_filled": 0,
            "fill_rate": 0.0,
            "filled_exp_r_25bps": 0.0,
            "unconditional_exp_r_25bps": 0.0,
            "filled_exp_r_010r": 0.0,
            "unconditional_exp_r_010r": 0.0,
            "filled_exp_r_gross": 0.0 if (gross_col is not None) else np.nan,
            "filled_green_pct": 0.0,
            "filled_pf_25bps": 0.0,
            "status_counts": status_counts,
        }

    n_total = int(len(df))
    filled_num = pd.to_numeric(df[filled_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    r25_num = pd.to_numeric(df[r25_col], errors="coerce").to_numpy(dtype=float)
    r10_num = (
        pd.to_numeric(df[r10_col], errors="coerce").to_numpy(dtype=float)
        if r10_col in df.columns
        else np.full(n_total, np.nan, dtype=float)
    )

    filled_mask = (filled_num == 1.0) & np.isfinite(r25_num)
    n_filled = int(np.sum(filled_mask))
    fill_rate = float(n_filled / n_total) if n_total > 0 else 0.0

    if n_filled == 0:
        has_gross_col = gross_col is not None and gross_col in df.columns
        return {
            "n_total": n_total,
            "n_filled": 0,
            "fill_rate": 0.0,
            "filled_exp_r_25bps": 0.0,
            "unconditional_exp_r_25bps": 0.0,
            "filled_exp_r_010r": 0.0,
            "unconditional_exp_r_010r": 0.0,
            "filled_exp_r_gross": 0.0 if has_gross_col else np.nan,
            "filled_green_pct": 0.0,
            "filled_pf_25bps": 0.0,
            "status_counts": status_counts,
        }

    r25_f = r25_num[filled_mask]
    filled_exp_25 = float(np.mean(r25_f))
    uncond_exp_25 = float(fill_rate * filled_exp_25)

    r10_f = r10_num[filled_mask]
    r10_f = r10_f[np.isfinite(r10_f)]
    filled_exp_10 = float(np.mean(r10_f)) if len(r10_f) > 0 else 0.0
    uncond_exp_10 = float(fill_rate * filled_exp_10)

    if gross_col is not None and gross_col in df.columns:
        gross_num = pd.to_numeric(df[gross_col], errors="coerce").to_numpy(dtype=float)
        gross_f = gross_num[filled_mask]
        gross_f = gross_f[np.isfinite(gross_f)]
        filled_exp_gross = float(np.mean(gross_f)) if len(gross_f) > 0 else np.nan
    else:
        filled_exp_gross = np.nan

    filled_green_pct = float(np.mean(r25_f > 0.0) * 100.0)
    gross_win = float(np.sum(r25_f[r25_f > 0.0]))
    gross_loss = float(abs(np.sum(r25_f[r25_f < 0.0])))
    if gross_loss > 1e-9:
        filled_pf_25 = float(gross_win / gross_loss)
    else:
        filled_pf_25 = 99.0 if gross_win > 0.0 else 0.0

    return {
        "n_total": n_total,
        "n_filled": n_filled,
        "fill_rate": fill_rate,
        "filled_exp_r_25bps": filled_exp_25,
        "unconditional_exp_r_25bps": uncond_exp_25,
        "filled_exp_r_010r": filled_exp_10,
        "unconditional_exp_r_010r": uncond_exp_10,
        "filled_exp_r_gross": filled_exp_gross,
        "filled_green_pct": filled_green_pct,
        "filled_pf_25bps": filled_pf_25,
        "status_counts": status_counts,
    }


__all__ = [
    "COST_BPS_ROUNDTRIP",
    "COST_R_STRESS",
    "MAX_RR_CAP",
    "MIN_SWING_SL_DATR",
    "MODE_L2_CANCEL_UP_DATR",
    "MODE_L2_MAX_WAIT_BARS",
    "MODE_L2_PB_OFFSET_DATR",
    "MODE_L2_RESULT_KEYS",
    "P3_DECOUPLED_ARM_DATR",
    "P3_DECOUPLED_CAP_DATR",
    "P3_DECOUPLED_TP_DATR_GRID",
    "P3_DECOUPLED_TRAIL_DATR",
    "P4_DECOUPLED_CAP_DATR",
    "P4_DECOUPLED_CAP_MIN_R",
    "P4_DECOUPLED_LOCK_DATR",
    "P4_DECOUPLED_LOCK_MIN_R",
    "P4_DECOUPLED_TRAIL_DATR",
    "P4_DECOUPLED_TRAIL_MIN_R",
    "STANDARD_RESULT_KEYS",
    "SWING_MAX_HOLD_BARS",
    "make_zone_anchored_stop_fn",
    "simulate_p3_decoupled",
    "simulate_p3_swing_runner",
    "simulate_p4_decoupled",
    "simulate_p4_swing_safe",
    "simulate_swing_mode_l2",
    "summarize_mode_l2_metrics",
]


# ---------------------------------------------------------------------------
# Self-Test Suite (Strictly Pre-2024 Real Bars + Deterministic Synthetic Bars)
# ---------------------------------------------------------------------------


def _run_self_tests() -> None:
    """Verify touch-high invariance, Run #6 / V1 0.0 parity, and Mode L2 anti-optimism gates."""
    import csv
    import dataclasses
    import math
    from pathlib import Path

    from Model.load import COLUMNS, _bar_from_row
    from anchors_sim import (
        compute_causal_atr2h_series,
        compute_causal_datr_series,
        simulate_live_swing_p4,
        simulate_live_swing_runner,
    )
    from imc_paths import DATA_DIR, resolve_csv_path
    from imc_simulators import compute_bounded_sl_price

    def _load_strictly_pre2024_bars(path: Path) -> list[Bar]:
        """Read CSV strictly skipping any row with `date >= '2024-01-01'` prior to Bar creation."""
        out_bars: list[Bar] = []
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            header = tuple(cell.strip() for cell in next(reader))
            assert header == COLUMNS, f"Unexpected columns in {path.name}: {header}"
            date_idx = COLUMNS.index("date")
            for line_num, cells in enumerate(reader, start=2):
                if not any(cell.strip() for cell in cells):
                    continue
                if cells[date_idx].strip() >= "2024-01-01":
                    continue
                raw = {name: cells[idx] for idx, name in enumerate(COLUMNS)}
                out_bars.append(_bar_from_row(raw, f"{path.name} line {line_num}"))
        return out_bars

    def _make_synth_bar(
        idx: int,
        o: float,
        h: float,
        l: float,
        c: float,
        atr: float = 1.0,
        datr: float = 2.0,
    ) -> Bar:
        day = (idx // 4) + 1
        month = 1 + (day - 1) // 28
        dom = ((day - 1) % 28) + 1
        slots = ("09:15:00", "11:15:00", "13:15:00", "15:15:00")
        return Bar(
            interval="2hour",
            date=f"2023-{month:02d}-{dom:02d}",
            time=slots[idx % 4],
            open=float(o),
            high=float(h),
            low=float(l),
            close=float(c),
            volume=10000.0,
            upper_wick_pct=15.0,
            lower_wick_pct=20.0,
            body_pct=65.0,
            tr=float(h - l),
            atr_14=float(atr),
            datr_14=float(datr),
            avg_volume_14d=10000.0,
            ema_20=float(c),
            ema_50=float(c),
            buy_volume=5500.0,
            sell_volume=4500.0,
            delta=1000.0,
            footprint=(),
        )

    def _max_dict_diff(d1: dict[str, Any], d2: dict[str, Any], keys: Sequence[str]) -> float:
        max_diff = 0.0
        for k in keys:
            assert k in d1 and k in d2, f"Missing key {k!r}"
            v1, v2 = d1[k], d2[k]
            if isinstance(v1, str) or isinstance(v2, str):
                assert str(v1) == str(v2), f"String mismatch on {k!r}: {v1!r} != {v2!r}"
                continue
            f1, f2 = float(v1), float(v2)
            if math.isnan(f1) or math.isnan(f2):
                assert math.isnan(f1) and math.isnan(f2), f"NaN mismatch on {k!r}: {v1!r} vs {v2!r}"
                continue
            diff = abs(f1 - f2)
            if diff > max_diff:
                max_diff = diff
        return max_diff

    # 0. Verify stop-floor enforcement & zone_buf exact interpolation
    try:
        make_zone_anchored_stop_fn(1.20, 95.0, 96.0, 2.0, enforce_min_floor=True)
        raise AssertionError("Expected ValueError for sl_datr_k < MIN_SWING_SL_DATR")
    except ValueError:
        pass

    for k_test, cand_name in ((1.50, "datr_15"), (2.00, "datr_20"), (2.50, "baseline_25_datr")):
        s_fn = make_zone_anchored_stop_fn(k_test, 98.5, 99.0, 3.2)
        s_ref, _ = compute_bounded_sl_price(cand_name, 104.0, 98.5, 99.0, 3.2, 1.6, 98.8)
        assert abs(s_fn(104.0) - s_ref) == 0.0, f"Stop mismatch on {cand_name}: {s_fn(104.0)} vs {s_ref}"

    # 1. Load strictly pre-2024 ABB 2-hour bars (< "2024-01-01")
    abb_path = resolve_csv_path("ABB", DATA_DIR)
    bars_abb = _load_strictly_pre2024_bars(abb_path)
    assert len(bars_abb) > 1000, f"Expected > 1000 pre-2024 ABB bars, got {len(bars_abb)}"
    assert all(str(b.date) < "2024-01-01" for b in bars_abb), "Holdout date leaked into bars_abb!"

    atr2h_abb = compute_causal_atr2h_series(bars_abb)
    datr_abb = compute_causal_datr_series(bars_abb, atr2h_abb)

    # Sample 40 evenly spaced pre-2024 fill indices across multi-year regimes
    sample_indices = [
        int(idx)
        for idx in np.linspace(300, len(bars_abb) - 200, 40, dtype=int)
    ]

    max_high_mut_diff = 0.0
    max_p4_v1_diff = 0.0
    max_p4_run6_diff = 0.0
    max_p3_v1_diff = 0.0
    n_filled_seen = 0

    for fi in sample_indices:
        tb = bars_abb[fi]
        f_datr = float(datr_abb[fi])
        t_atr2h = float(atr2h_abb[fi])
        tzl = float(min(b.low for b in bars_abb[fi - 5 : fi + 1]))
        a5r_stop = float(tzl - 0.70 * t_atr2h)
        # Alternate uoc_high around touch_close so both Case A (clean_open) & Case B (pullback) are tested
        uoc_hi_a = float(tb.close) + 0.05 * f_datr
        uoc_hi_b = float(tb.close) - 0.40 * f_datr

        mut_bars = list(bars_abb)
        mut_bars[fi] = dataclasses.replace(bars_abb[fi], high=1e6)

        # Run all 5 simulators (including both P3 modes & all 3 Mode L2 exit kinds x Case A/B)
        runs = [
            (
                simulate_p4_swing_safe(bars_abb, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.50),
                simulate_p4_swing_safe(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.50),
                STANDARD_RESULT_KEYS,
            ),
            (
                simulate_p3_swing_runner(bars_abb, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00),
                simulate_p3_swing_runner(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00),
                STANDARD_RESULT_KEYS,
            ),
            (
                simulate_p4_decoupled(bars_abb, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00),
                simulate_p4_decoupled(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00),
                STANDARD_RESULT_KEYS,
            ),
            (
                simulate_p3_decoupled(bars_abb, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00, mode="fixed_tp", tp_datr=3.75),
                simulate_p3_decoupled(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00, mode="fixed_tp", tp_datr=3.75),
                STANDARD_RESULT_KEYS,
            ),
            (
                simulate_p3_decoupled(bars_abb, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00, mode="trail"),
                simulate_p3_decoupled(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00, mode="trail"),
                STANDARD_RESULT_KEYS,
            ),
            (
                simulate_swing_mode_l2(bars_abb, fi, uoc_hi_a, a5r_stop, tzl, f_datr, sl_datr_k=1.50, exit_kind="p3_decoupled_fixed"),
                simulate_swing_mode_l2(mut_bars, fi, uoc_hi_a, a5r_stop, tzl, f_datr, sl_datr_k=1.50, exit_kind="p3_decoupled_fixed"),
                MODE_L2_RESULT_KEYS,
            ),
            (
                simulate_swing_mode_l2(bars_abb, fi, uoc_hi_b, a5r_stop, tzl, f_datr, sl_datr_k=1.50, exit_kind="p3_decoupled_trail"),
                simulate_swing_mode_l2(mut_bars, fi, uoc_hi_b, a5r_stop, tzl, f_datr, sl_datr_k=1.50, exit_kind="p3_decoupled_trail"),
                MODE_L2_RESULT_KEYS,
            ),
            (
                simulate_swing_mode_l2(bars_abb, fi, uoc_hi_b, a5r_stop, tzl, f_datr, sl_datr_k=1.50, exit_kind="p4_decoupled"),
                simulate_swing_mode_l2(mut_bars, fi, uoc_hi_b, a5r_stop, tzl, f_datr, sl_datr_k=1.50, exit_kind="p4_decoupled"),
                MODE_L2_RESULT_KEYS,
            ),
        ]
        for r_base, r_mut, key_tup in runs:
            assert tuple(r_base.keys()) == key_tup, f"Unexpected keys: {tuple(r_base.keys())}"
            d = _max_dict_diff(r_base, r_mut, key_tup)
            max_high_mut_diff = max(max_high_mut_diff, d)

        # Exact 0.0 parity: simulate_p4_swing_safe(2.50) vs imc_simulators & anchors_sim Run #6
        p4_v2 = runs[0][0]
        if int(p4_v2["filled"]) == 1:
            n_filled_seen += 1

        stop_fn_25 = lambda ref_e, _a5=a5r_stop, _tzl=tzl, _fd=f_datr, _a2=t_atr2h, _tl=float(tb.low): (
            compute_bounded_sl_price("baseline_25_datr", ref_e, _a5, _tzl, _fd, _a2, _tl)[0]
        )
        p4_v1 = simulate_mode_l1_with_custom_stop(
            bars_abb, fi, a5r_stop, stop_fn_25, lock_r=0.50, trail_r=0.75, cap_r=3.00
        )
        v1_shared_keys = [k for k in p4_v1.keys() if k in p4_v2]
        max_p4_v1_diff = max(max_p4_v1_diff, _max_dict_diff(p4_v2, p4_v1, v1_shared_keys))

        p4_run6 = simulate_live_swing_p4(
            bars_abb, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.50, lock_r=0.50, trail_r=0.75, cap_r=3.00
        )
        for k_v2, k_r6 in (
            ("filled", "filled"),
            ("status", "status"),
            ("live_entry", "live_entry"),
            ("stop_price", "swing_stop"),
            ("lock_price", "swing_lock_price"),
            ("cap_price", "swing_cap_price"),
            ("risk_pct", "swing_risk_pct"),
            ("cost_r_25bps", "cost_r_25bps"),
            ("net_r_25bps", "net_r_25bps"),
            ("net_r_010r", "net_r_010r"),
            ("y_win_25bps", "y_win_25bps"),
            ("dur_bars", "dur_bars"),
            ("entry_index", "entry_index"),
            ("resolve_index", "resolve_index"),
            ("exit_reason", "exit_reason"),
        ):
            max_p4_run6_diff = max(
                max_p4_run6_diff,
                _max_dict_diff({k_v2: p4_v2[k_v2]}, {k_v2: p4_run6[k_r6]}, (k_v2,)),
            )

        # Exact 0.0 parity: simulate_p3_swing_runner(2.00) vs Job 2 Run #6 anchors_sim
        p3_v2 = runs[1][0]
        p3_run6 = simulate_live_swing_runner(
            bars_abb,
            fill_at=fi,
            a5r_stop=a5r_stop,
            true_zone_low=tzl,
            datr_fill=f_datr,
            sl_datr_k=2.00,
            tp_r=1.50,
            trail_r=None,
        )
        for k_v2, k_r6 in (
            ("filled", "filled"),
            ("status", "status"),
            ("live_entry", "live_entry"),
            ("stop_price", "swing_stop"),
            ("cap_price", "swing_runner_target"),
            ("risk_pct", "swing_risk_pct"),
            ("cost_r_25bps", "cost_r_25bps"),
            ("net_r_25bps", "net_r_25bps"),
            ("net_r_010r", "net_r_010r"),
            ("y_win_25bps", "y_win_25bps"),
            ("dur_bars", "dur_bars"),
            ("entry_index", "entry_index"),
            ("resolve_index", "resolve_index"),
            ("exit_reason", "exit_reason"),
        ):
            max_p3_v1_diff = max(
                max_p3_v1_diff,
                _max_dict_diff({k_v2: p3_v2[k_v2]}, {k_v2: p3_run6[k_r6]}, (k_v2,)),
            )

    assert n_filled_seen >= 25, f"Expected >= 25 filled ABB test trades, got {n_filled_seen}"
    assert max_high_mut_diff == 0.0, f"Touch-bar high mutation leaked: {max_high_mut_diff}"
    assert max_p4_v1_diff == 0.0, f"P4 V1 parity non-zero diff: {max_p4_v1_diff}"
    assert max_p4_run6_diff <= 1e-15, f"P4 Run #6 parity exceeded 1e-15: {max_p4_run6_diff}"
    assert max_p3_v1_diff == 0.0, f"P3 V1 parity non-zero diff: {max_p3_v1_diff}"

    # 2. Synthetic Mode L2 Unit Tests:
    # Setup: uoc_high = 100.0, fill_datr = 2.0 -> pb_limit = 100.30, cancel_up_p = 102.50.
    # Touch bar close = 101.00 (> pb_limit -> Case B).
    # stop_fn(x) at sl_datr_k=1.50 (zone_buf=1.00), a5r_stop=97.0, tzl=97.5:
    #   min(97.0, 97.5 - 2.0, x - 3.0) = min(95.5, x - 3.0).

    # (a) Conservative ambiguity cancel: op=101.0 > pb_limit, hi=102.60 >= cancel_up_p, lo=100.10 <= pb_limit
    bars_ambig = [
        _make_synth_bar(0, 100.0, 101.5, 99.5, 101.0),
        _make_synth_bar(1, 101.0, 102.6, 100.1, 101.8),
        _make_synth_bar(2, 101.8, 109.0, 101.5, 108.5),
    ]
    res_ambig = simulate_swing_mode_l2(
        bars_ambig, 0, uoc_high=100.0, a5r_stop=97.0, true_zone_low=97.5, fill_datr=2.0
    )
    assert res_ambig["filled"] == 0, res_ambig
    assert res_ambig["status"] == "missed_runaway_ambiguous", res_ambig
    assert res_ambig["l2_entry_status"] == "missed_runaway_ambiguous", res_ambig
    assert res_ambig["l2_wait_bars"] == 1, res_ambig

    # (b) Pullback fill with same-bar stop-out: fills at pb_limit=100.30, stop_p=95.50, bar 1 lo=95.00
    bars_pb_sl = [
        _make_synth_bar(0, 100.0, 101.5, 99.5, 101.0),
        _make_synth_bar(1, 101.0, 101.4, 95.0, 95.4),
        _make_synth_bar(2, 95.4, 110.0, 95.2, 109.0),
    ]
    res_pb_sl = simulate_swing_mode_l2(
        bars_pb_sl, 0, uoc_high=100.0, a5r_stop=97.0, true_zone_low=97.5, fill_datr=2.0
    )
    assert res_pb_sl["filled"] == 1, res_pb_sl
    assert res_pb_sl["l2_entry_status"] == "pullback_fill", res_pb_sl
    assert res_pb_sl["l2_wait_bars"] == 1, res_pb_sl
    assert math.isclose(float(res_pb_sl["live_entry"]), 100.30, abs_tol=1e-12), res_pb_sl
    assert res_pb_sl["entry_index"] == 1 and res_pb_sl["resolve_index"] == 1, res_pb_sl
    assert res_pb_sl["exit_reason"] == "stop_loss", res_pb_sl
    assert math.isclose(float(res_pb_sl["gross_r"]), -1.0, abs_tol=1e-12), res_pb_sl

    # (c) Pullback fill suppresses same-bar TP on bar k (bar 1 opens at 100.20 <= pb_limit=100.30,
    # spikes to hi=108.50 >= tp_p=107.70 on bar 1, then closes flat at 101.0 on bar 2 EOD)
    bars_no_samebar_tp = [
        _make_synth_bar(0, 100.0, 101.5, 99.5, 101.0),
        _make_synth_bar(1, 100.2, 108.5, 99.8, 101.2),  # fills at 100.20, hi >= tp_p (107.70), suppressed!
        _make_synth_bar(2, 101.2, 102.0, 100.5, 101.0),  # resolves at EOD close 101.0, NOT runner_tp!
    ]
    res_no_tp = simulate_swing_mode_l2(
        bars_no_samebar_tp,
        0,
        uoc_high=100.0,
        a5r_stop=97.0,
        true_zone_low=97.5,
        fill_datr=2.0,
        sl_datr_k=1.50,
        exit_kind="p3_decoupled_fixed",
        tp_datr=3.75,
    )
    assert res_no_tp["filled"] == 1, res_no_tp
    assert res_no_tp["l2_entry_status"] == "pullback_fill", res_no_tp
    assert res_no_tp["exit_reason"] == "eod_close", f"Same-bar TP leaked on pullback bar: {res_no_tp}"
    assert res_no_tp["resolve_index"] == 2, res_no_tp

    # Verify summarize_mode_l2_metrics conditional vs unconditional identity
    l2_df = pd.DataFrame([res_ambig, res_pb_sl, res_no_tp])
    l2_summary = summarize_mode_l2_metrics(
        l2_df,
        filled_col="filled",
        r25_col="net_r_25bps",
        r10_col="net_r_010r",
        gross_col="gross_r",
    )
    assert l2_summary["n_total"] == 3 and l2_summary["n_filled"] == 2, l2_summary
    assert math.isclose(
        l2_summary["unconditional_exp_r_25bps"],
        l2_summary["fill_rate"] * l2_summary["filled_exp_r_25bps"],
        abs_tol=1e-15,
    ), l2_summary

    print(
        "[PASS] v2_decoupled_simulators self-test passed | "
        f"ABB pre-2024 bars={len(bars_abb)} (filled_checked={n_filled_seen}/40) | "
        f"touch_high_invariance={max_high_mut_diff:.1e} | "
        f"P4_Run6_parity={max_p4_run6_diff:.1e} | "
        f"P4_V1_parity={max_p4_v1_diff:.1e} | "
        f"P3_V1_parity={max_p3_v1_diff:.1e} | "
        "Mode_L2 synthetic unit tests (ambiguity, same-bar SL, suppressed same-bar TP) = OK"
    )


if __name__ == "__main__":
    _run_self_tests()
