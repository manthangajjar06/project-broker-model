"""Phase 0: Strictly Causal Structural Anchors, Approach Trigger, Order Expiry & Swing Simulator.

Built for standalone ``RL/Model/testing 2.0 job 2/`` (Run #5 — strictly isolated from all prior directories).

Preserves 100% of Run #3/#4 Stage-1 `A5-R` geometry (`uoc_high` + `0.70x 2h ATR` + swing tuck +
`MAX_AGE_BARS = 600` + `target_safe` / `target_runner`), and adds Run #5 Dual-Scale Live Swing
execution helpers:
  1. Dual Cost Accounting: realistic `25 bps` NSE delivery round-trip (`COST_BPS_ROUNDTRIP = 0.0025`)
     alongside `0.10R` stress (`COST_R_STRESS = 0.10`).
  2. Zone-Anchored Daily-ATR Swing Geometry (`compute_swing_levels`) with constant-R targets
     (`P4_SWING_SAFE` and `P3_SWING_RUNNER`) so zero `P_RW` geometry cheating is possible.
  3. Zero-Optimism Causal Swing Simulators:
     - `simulate_live_swing_p4(...)` (post-close next-bar-open `P4_SWING_SAFE` with 50% lock + BE + chandelier trail)
     - `simulate_live_swing_runner(...)` (post-close next-bar-open `P3_SWING_RUNNER` constant-R target / optional trail)
     - `simulate_resting_limit_swing_p4(...)` (Mode RL: honest pre-touch resting limit across 100% of fills)
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import pandas as pd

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

from Model.load import Bar  # noqa: E402
from entry import required_plan  # noqa: E402

COST_R = 0.10
COST_BPS_ROUNDTRIP = 0.0025  # 25 bps realistic NSE delivery / swing round-trip cost
COST_R_STRESS = 0.10         # Conservative fixed-R stress test cost
SWING_MAX_HOLD_BARS = 160    # ~40 trading days (~2 months) max swing hold window
SWING_ZONE_LOW_DATR = 1.50   # Zone-anchor floor below true_zone_low
SWING_DEFAULT_SL_DATR_K = 2.0
SWING_DEFAULT_LOCK_R = 0.45
SWING_DEFAULT_TRAIL_R = 0.75
SWING_DEFAULT_CAP_R = 2.50
SWING_RUNNER_SL_DATR_K = 2.0
SWING_RUNNER_TP_R = 1.50     # 2.0x dATR SL -> 3.0x dATR TP (constant 1.5R_swing)

MAX_RR_CAP = 20.0
MAX_AGE_BARS = 600  # ~150 trading days / ~7.5 calendar months (keeps untouched fresh zones alive)
NEAR_MISS_DATR = 0.15
EXHAUST_REBOUND_FRAC = 1.00
APPROACH_BAND_DATR = 1.50
STOP_HUNT_WINDOW = 15

# Decoupled T1_safe vs T_live_runner target rules (Run #4 Pillar A1)
T1_MAX_PCT = 0.025
T1_MAX_RR = 5.0
RUNNER_MIN_PCT = 0.045
LIVE_SAFE_LOCK_MIN_R = 0.65

# Prior swing-low liquidity tuck guardrails
SWING_TUCK_BUF_ATR = 0.25
SWING_TUCK_MAX_EXTRA_ATR = 0.50

# Pure candle-driven counterfactual grid (4 pure UOC candle modes x 4 breathing ATR buffers = 16 candidates)
ENTRY_MODES = ("uoc_high", "uoc_wick_75", "uoc_wick_mid", "scale_50_50")
STOP_ATR_K_GRID = (0.55, 0.70, 0.85, 1.00)
MIN_BUF_DATR_FLOOR = 0.06
MIN_RISK_DATR_FLOOR = 0.14


def compute_causal_atr2h_series(bars: Sequence[Bar]) -> np.ndarray:
    """Strictly causal Wilder 14-bar 2h ATR for `bars` (never reads future bars)."""
    n = len(bars)
    if n == 0:
        return np.zeros(0, dtype=float)
    h = np.array([float(b.high) for b in bars], dtype=float)
    l = np.array([float(b.low) for b in bars], dtype=float)
    c = np.array([float(b.close) for b in bars], dtype=float)
    pc = np.empty(n, dtype=float)
    pc[0] = c[0]
    pc[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = np.empty(n, dtype=float)
    alpha = 1.0 / 14.0
    atr[0] = max(tr[0], 1e-6)
    for i in range(1, n):
        atr[i] = max((1.0 - alpha) * atr[i - 1] + alpha * tr[i], 1e-6)
    out = np.empty(n, dtype=float)
    for i, b in enumerate(bars):
        v = b.atr_14
        if v is not None and v == v and v > 0:
            out[i] = float(v)
        else:
            out[i] = atr[i]
    return out


def compute_causal_datr_series(bars: Sequence[Bar], atr2h: np.ndarray | None = None) -> np.ndarray:
    """Strictly causal daily ATR series (from bar.datr_14 with causal 2h fallback)."""
    n = len(bars)
    if atr2h is None:
        atr2h = compute_causal_atr2h_series(bars)
    out = np.empty(n, dtype=float)
    last_good = float(atr2h[0]) * 2.0 if n > 0 else 1.0
    for i, b in enumerate(bars):
        v = b.datr_14
        if v is not None and v == v and v > 0:
            last_good = float(v)
        else:
            last_good = max(last_good, float(atr2h[i]) * 1.8)
        out[i] = max(last_good, 1e-6)
    return out


def compute_prior_day_daily_emas(
    bars: Sequence[Bar],
    bar_idx: int,
) -> dict[str, float]:
    """Compute strictly prior-day (`< bars[bar_idx].date`) Daily EMA50 & EMA200 flags.

    Reads ONLY `bars[: bar_idx + 1]` and aggregates ONLY trading dates strictly earlier than
    `bars[bar_idx].date`, guaranteeing exact `0.0` truncation difference (zero intraday or
    future lookahead).
    """
    if bar_idx < 0 or bar_idx >= len(bars):
        return {
            "d_above_ema200": np.nan,
            "d_above_ema50": np.nan,
            "d_ema50_gt_ema200": np.nan,
            "d_ema200_dist_atr": np.nan,
        }

    cur_date = str(bars[bar_idx].date)
    # Build ordered daily OHLC strictly for completed trading days before cur_date
    day_high: dict[str, float] = {}
    day_low: dict[str, float] = {}
    day_close: dict[str, float] = {}
    day_order: list[str] = []

    for i in range(bar_idx + 1):
        b = bars[i]
        d = str(b.date)
        if d >= cur_date:
            break
        hi = float(b.high)
        lo = float(b.low)
        cl = float(b.close)
        if d not in day_close:
            day_order.append(d)
            day_high[d] = hi
            day_low[d] = lo
            day_close[d] = cl
        else:
            if hi > day_high[d]:
                day_high[d] = hi
            if lo < day_low[d]:
                day_low[d] = lo
            day_close[d] = cl

    n_days = len(day_order)
    if n_days < 20:
        return {
            "d_above_ema200": np.nan,
            "d_above_ema50": np.nan,
            "d_ema50_gt_ema200": np.nan,
            "d_ema200_dist_atr": np.nan,
        }

    closes = pd.Series([day_close[d] for d in day_order], dtype=float)
    highs = pd.Series([day_high[d] for d in day_order], dtype=float)
    lows = pd.Series([day_low[d] for d in day_order], dtype=float)

    ema50_s = closes.ewm(span=50, adjust=False, min_periods=50).mean()
    ema200_s = closes.ewm(span=200, adjust=False, min_periods=120).mean()

    prev_c = closes.shift(1)
    tr = np.maximum(highs - lows, np.maximum((highs - prev_c).abs(), (lows - prev_c).abs()))
    datr_s = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    last_cl = float(closes.iloc[-1])
    last_e50 = float(ema50_s.iloc[-1]) if pd.notna(ema50_s.iloc[-1]) else np.nan
    last_e200 = float(ema200_s.iloc[-1]) if pd.notna(ema200_s.iloc[-1]) else np.nan
    last_datr = float(datr_s.iloc[-1]) if pd.notna(datr_s.iloc[-1]) else np.nan

    d_above_ema50 = (1.0 if last_cl > last_e50 else 0.0) if np.isfinite(last_e50) else np.nan
    d_above_ema200 = (1.0 if last_cl > last_e200 else 0.0) if np.isfinite(last_e200) else np.nan
    d_ema50_gt_ema200 = (
        (1.0 if last_e50 > last_e200 else 0.0)
        if (np.isfinite(last_e50) and np.isfinite(last_e200))
        else np.nan
    )
    d_ema200_dist_atr = (
        float((last_cl - last_e200) / last_datr)
        if (np.isfinite(last_e200) and np.isfinite(last_datr) and last_datr > 1e-9)
        else np.nan
    )
    return {
        "d_above_ema200": d_above_ema200,
        "d_above_ema50": d_above_ema50,
        "d_ema50_gt_ema200": d_ema50_gt_ema200,
        "d_ema200_dist_atr": d_ema200_dist_atr,
    }


def compute_prior_day_daily_ema_map(bars: Sequence[Bar]) -> dict[str, dict[str, float]]:
    """Precompute strictly prior-day (`< date`) Daily EMA50/EMA200 map for every bar date in O(N).

    Produces values bit-identical to `compute_prior_day_daily_emas(bars, idx)` at every bar `idx`.
    """
    if not bars:
        return {}
    day_high: dict[str, float] = {}
    day_low: dict[str, float] = {}
    day_close: dict[str, float] = {}
    day_order: list[str] = []

    for b in bars:
        d = str(b.date)
        hi, lo, cl = float(b.high), float(b.low), float(b.close)
        if d not in day_close:
            day_order.append(d)
            day_high[d] = hi
            day_low[d] = lo
            day_close[d] = cl
        else:
            if hi > day_high[d]:
                day_high[d] = hi
            if lo < day_low[d]:
                day_low[d] = lo
            day_close[d] = cl

    closes = pd.Series([day_close[d] for d in day_order], dtype=float)
    highs = pd.Series([day_high[d] for d in day_order], dtype=float)
    lows = pd.Series([day_low[d] for d in day_order], dtype=float)

    ema50_s = closes.ewm(span=50, adjust=False, min_periods=50).mean()
    ema200_s = closes.ewm(span=200, adjust=False, min_periods=120).mean()
    prev_c = closes.shift(1)
    tr = np.maximum(highs - lows, np.maximum((highs - prev_c).abs(), (lows - prev_c).abs()))
    datr_s = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    empty_rec = {
        "d_above_ema200": np.nan,
        "d_above_ema50": np.nan,
        "d_ema50_gt_ema200": np.nan,
        "d_ema200_dist_atr": np.nan,
    }
    out: dict[str, dict[str, float]] = {}
    for pos, d in enumerate(day_order):
        # Strictly prior trading day = pos - 1 (must have >= 20 completed prior days)
        if pos < 20:
            out[d] = dict(empty_rec)
            continue
        p_idx = pos - 1
        last_cl = float(closes.iloc[p_idx])
        last_e50 = float(ema50_s.iloc[p_idx]) if pd.notna(ema50_s.iloc[p_idx]) else np.nan
        last_e200 = float(ema200_s.iloc[p_idx]) if pd.notna(ema200_s.iloc[p_idx]) else np.nan
        last_datr = float(datr_s.iloc[p_idx]) if pd.notna(datr_s.iloc[p_idx]) else np.nan

        out[d] = {
            "d_above_ema200": (1.0 if last_cl > last_e200 else 0.0) if np.isfinite(last_e200) else np.nan,
            "d_above_ema50": (1.0 if last_cl > last_e50 else 0.0) if np.isfinite(last_e50) else np.nan,
            "d_ema50_gt_ema200": (
                (1.0 if last_e50 > last_e200 else 0.0)
                if (np.isfinite(last_e50) and np.isfinite(last_e200))
                else np.nan
            ),
            "d_ema200_dist_atr": (
                float((last_cl - last_e200) / last_datr)
                if (np.isfinite(last_e200) and np.isfinite(last_datr) and last_datr > 1e-9)
                else np.nan
            ),
        }
    return out


def compute_live_safe_lock_price(
    eff_entry: float,
    target_safe: float,
    target_runner: float,
    live_entry: float,
    stop: float,
    min_lock_r: float = LIVE_SAFE_LOCK_MIN_R,
) -> float:
    """Strictly causal live `50%` partial-lock price above `next_bar_open` before SL -> BE.

    `live_safe_lock_price = max(eff_entry + 0.75 * (target_safe - eff_entry), live_entry + 0.65 * live_risk)`
    bounded above by `target_runner`. Guarantees positive net profit (`>= +0.225R_live` after 0.10R cost)
    whenever the safe lock is hit before SL, even if the remaining 50% stops at live breakeven.
    """
    live_risk = max(float(live_entry) - float(stop), 1e-6)
    plan_75 = float(eff_entry) + 0.75 * max(float(target_safe) - float(eff_entry), 0.0)
    live_min = float(live_entry) + float(min_lock_r) * live_risk
    lock_p = max(plan_75, live_min)
    return float(min(lock_p, max(float(target_runner), float(live_entry) + 1e-6)))


def zone_structural_anchors(
    bars: Sequence[Bar],
    zone_start: int,
    zone_end: int,
    pattern: str,
    leg_out_mode: str,
    p_accept: float,
    atr2h: np.ndarray | None = None,
    datr_arr: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute strictly causal structural price anchors at `zone_end` (`bars[: zone_end + 1]`)."""
    visible = bars[: zone_end + 1]
    leg_in = visible[zone_start]
    uoc = visible[zone_start + 1]
    last = visible[zone_end]

    if atr2h is None:
        atr2h_val = float(compute_causal_atr2h_series(visible)[zone_end])
    else:
        atr2h_val = float(atr2h[zone_end])

    if datr_arr is None:
        datr_val = float(compute_causal_datr_series(visible)[zone_end])
    else:
        datr_val = float(datr_arr[zone_end])

    pat = str(pattern).strip().upper()
    base_and_out_low = float(min(b.low for b in visible[zone_start + 1 : zone_end + 1]))
    full_span_low = float(min(b.low for b in visible[zone_start : zone_end + 1]))
    true_zone_low = full_span_low if pat == "DBR" else base_and_out_low
    base_low = float(min(b.low for b in visible[zone_start + 1 : zone_end])) if zone_end > zone_start + 1 else float(uoc.low)

    leg_out = visible[min(zone_start + 2, zone_end)]
    legacy_struct_low = float(min(leg_in.low, uoc.low)) if pat == "DBR" else float(min(uoc.low, leg_out.low))

    sw_start = max(0, zone_start - 5)
    sw_end = zone_start if pat == "DBR" else (zone_start + 1)
    swing_low_5 = float(min(b.low for b in visible[sw_start:sw_end])) if sw_end > sw_start else true_zone_low
    has_near_swing = 1.0 if (0.0 < (true_zone_low - swing_low_5) <= 0.35 * datr_val) else 0.0
    near_swing_low = swing_low_5 if has_near_swing == 1.0 else true_zone_low

    uoc_body_hi = float(max(uoc.open, uoc.close))
    uoc_body_lo = float(min(uoc.open, uoc.close))
    uoc_high = float(uoc.high)
    uoc_low = float(uoc.low)
    zone_mid = float(0.5 * (uoc_body_hi + true_zone_low))
    target_anchor = float(last.close)

    uoc_upper_wick = float(max(uoc_high - uoc_body_hi, 0.0))
    body_hi_03d = float(uoc_body_hi + 0.03 * datr_val)
    top_entry = float(min(uoc_high, target_anchor - max(0.05 * datr_val, 1e-4)))

    zone_stub = SimpleNamespace(
        start=int(zone_start),
        end=int(zone_end),
        pattern=pat,
        leg_out_mode=str(leg_out_mode).strip().upper(),
        uoc_low=uoc_low,
        uoc_high=uoc_high,
    )
    ep = required_plan(visible, zone_stub, float(p_accept))
    ep_valid = 1.0 if (ep is not None and ep.stop < ep.entry < ep.target) else 0.0
    ep_entry = float(ep.entry) if ep is not None else np.nan
    ep_stop = float(ep.stop) if ep is not None else np.nan

    return {
        "uoc_body_hi": uoc_body_hi,
        "uoc_body_lo": uoc_body_lo,
        "uoc_high": uoc_high,
        "uoc_low": uoc_low,
        "uoc_upper_wick": uoc_upper_wick,
        "body_hi_03d": body_hi_03d,
        "top_entry": top_entry,
        "zone_mid": zone_mid,
        "base_low": base_low,
        "true_zone_low": true_zone_low,
        "legacy_struct_low": legacy_struct_low,
        "swing_low_5": swing_low_5,
        "near_swing_low": near_swing_low,
        "has_near_swing": has_near_swing,
        "target_anchor": target_anchor,
        "birth_datr": datr_val,
        "birth_atr2h": atr2h_val,
        "ep_valid": ep_valid,
        "ep_entry": ep_entry,
        "ep_stop": ep_stop,
    }


def find_approach_bar(
    bars: Sequence[Bar],
    zone_end: int,
    top_entry: float,
    target_anchor: float,
    birth_datr: float,
    max_age_bars: int = MAX_AGE_BARS,
) -> dict[str, int | float | str]:
    """Find the strictly causal approach decision bar `t_appr` (always `zone_end <= t_appr < t_touch`)."""
    n = len(bars)
    end_i = min(n, zone_end + 1 + max_age_bars)
    eff_tgt = min(target_anchor, top_entry * (1.0 + T1_MAX_PCT))
    if eff_tgt <= top_entry + 0.05 * birth_datr:
        eff_tgt = target_anchor
    t1_span = max(eff_tgt - top_entry, 1e-6)
    near_band = top_entry + NEAR_MISS_DATR * birth_datr
    appr_band = top_entry + APPROACH_BAND_DATR * birth_datr

    left_zone = False
    near_miss_bar = -1
    near_miss_count = 0
    in_near_zone = False
    closest_dist = float("inf")
    closest_bar = zone_end
    last_appr = zone_end
    expiry_reason = "active"

    for i in range(zone_end + 1, end_i):
        prev = i - 1
        if prev > zone_end:
            pl = float(bars[prev].low)
            ph = float(bars[prev].high)
            dist = pl - top_entry
            if dist < closest_dist:
                closest_dist = dist
                closest_bar = prev
            if pl <= appr_band:
                last_appr = prev
            if pl > near_band:
                left_zone = True
                in_near_zone = False
                if near_miss_bar >= 0 and prev > near_miss_bar and ph >= top_entry + EXHAUST_REBOUND_FRAC * t1_span:
                    expiry_reason = "expired_near_miss_exhaustion"
                    return {
                        "t_appr": int(last_appr if last_appr > zone_end else closest_bar),
                        "top_touched": 0,
                        "top_touch_bar": -1,
                        "expired_before_top": 1,
                        "expiry_reason": expiry_reason,
                        "prior_near_misses": int(near_miss_count),
                    }
            elif left_zone and pl <= near_band:
                if not in_near_zone:
                    near_miss_count += 1
                    in_near_zone = True
                near_miss_bar = prev

        if float(bars[i].low) <= top_entry:
            return {
                "t_appr": int(i - 1),
                "top_touched": 1,
                "top_touch_bar": int(i),
                "expired_before_top": 0,
                "expiry_reason": "touched",
                "prior_near_misses": int(near_miss_count),
            }

    expiry_reason = "expired_age" if end_i < n else "unfilled_end_of_data"
    return {
        "t_appr": int(last_appr if last_appr > zone_end else closest_bar),
        "top_touched": 0,
        "top_touch_bar": -1,
        "expired_before_top": 1 if end_i < n else 0,
        "expiry_reason": expiry_reason,
        "prior_near_misses": int(near_miss_count),
    }


def build_candidate_plan(
    anchors: dict[str, float],
    entry_mode: str,
    stop_k_atr: float,
    appr_atr2h: float,
    appr_datr: float,
    use_swing_anchor: bool = False,
    overhead_sh60: float | None = None,
) -> dict[str, float | str]:
    """Construct one strictly causal pure-candle candidate plan at `t_appr` with decoupled `target_safe` & `target_runner`."""
    d_birth = max(float(anchors["birth_datr"]), 1e-6)
    d_eff = max(float(appr_datr), d_birth, 1e-6)
    a2h = max(float(appr_atr2h), 1e-6)
    raw_target = float(anchors["target_anchor"])
    base_low = float(anchors["near_swing_low"] if use_swing_anchor else anchors["true_zone_low"])

    uoc_high = float(anchors["uoc_high"])
    uoc_body_hi = float(anchors["uoc_body_hi"])
    upper_wick = max(uoc_high - uoc_body_hi, 0.0)

    if entry_mode == "uoc_high":
        e1 = uoc_high
        e2 = np.nan
    elif entry_mode == "uoc_wick_75":
        e1 = uoc_body_hi + 0.75 * upper_wick
        e2 = np.nan
    elif entry_mode == "uoc_wick_mid":
        e1 = uoc_body_hi + 0.50 * upper_wick
        e2 = np.nan
    elif entry_mode == "scale_50_50":
        e1 = uoc_high
        e2 = min(uoc_body_hi, e1 - 0.005 * d_birth)
        if e2 <= base_low:
            e2 = 0.5 * (e1 + base_low)
    else:
        raise ValueError(f"Unknown entry_mode: {entry_mode}")

    max_e = raw_target - max(0.05 * d_birth, 1e-4)
    e1 = float(min(e1, max_e))
    if np.isfinite(e2):
        e2 = float(min(e2, e1 - 1e-4))

    buf = max(MIN_BUF_DATR_FLOOR * d_birth, float(stop_k_atr) * a2h)
    stop = float(base_low - buf)

    swing_tucked = 0.0
    near_sw = float(anchors.get("near_swing_low", base_low))
    has_sw = float(anchors.get("has_near_swing", 0.0)) == 1.0
    if not use_swing_anchor and has_sw and near_sw < base_low:
        tuck_stop = near_sw - SWING_TUCK_BUF_ATR * a2h
        if stop > tuck_stop and (stop - tuck_stop) <= SWING_TUCK_MAX_EXTRA_ATR * a2h:
            stop = float(tuck_stop)
            swing_tucked = 1.0

    min_risk = MIN_RISK_DATR_FLOOR * d_birth
    if e1 - stop < min_risk:
        stop = float(e1 - min_risk)

    eff_entry = float(0.5 * (e1 + e2)) if np.isfinite(e2) else float(e1)
    risk = max(eff_entry - stop, 1e-6)

    # 1. target_safe (`target`): Run #3 exact T1 cap (strictly for early 50% partial lock + BE)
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

    # 2. target_runner (Run #4 Pillar A1): Uncapped live runway target (strictly causal)
    raw_runner = max(raw_target, eff_entry * (1.0 + RUNNER_MIN_PCT))
    target_runner = float(min(raw_runner, cap_rr))
    if overhead_sh60 is not None and np.isfinite(overhead_sh60):
        if target + 0.50 * risk < float(overhead_sh60) < target_runner:
            target_runner = float(overhead_sh60)
    if target_runner < target:
        target_runner = target

    reward = max(target - eff_entry, 0.0)
    rr = float(min(reward / risk, MAX_RR_CAP))
    runner_reward = max(target_runner - eff_entry, 0.0)
    runner_rr = float(min(runner_reward / risk, MAX_RR_CAP))
    cand_wick_pos = float(np.clip((e1 - uoc_body_hi) / upper_wick, 0.0, 1.0)) if upper_wick > 1e-9 else 1.0

    return {
        "cand_name": f"{entry_mode}_k{int(round(stop_k_atr * 100)):03d}",
        "entry_mode": entry_mode,
        "stop_k_atr": float(stop_k_atr),
        "entry": float(e1),
        "entry_leg2": float(e2) if np.isfinite(e2) else np.nan,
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
        "is_scale_in": 1.0 if entry_mode == "scale_50_50" else 0.0,
    }


def generate_wide_candidate_grid(
    anchors: dict[str, float],
    appr_atr2h: float,
    appr_datr: float,
) -> list[dict[str, float | str]]:
    """Build the 16-candidate counterfactual grid (4 pure candle modes x 4 breathing ATR buffers)."""
    out: list[dict[str, float | str]] = []
    cid = 0
    for em in ENTRY_MODES:
        for k in STOP_ATR_K_GRID:
            plan = build_candidate_plan(anchors, em, k, appr_atr2h, appr_datr)
            plan["cand_id"] = float(cid)
            cid += 1
            out.append(plan)
    return out


def _bar_year(bars: Sequence[Bar], idx: int) -> int:
    if len(bars) == 0:
        return 9999
    safe_i = max(0, min(int(idx), len(bars) - 1))
    return int(str(bars[safe_i].date)[:4])


def simulate_causal_plan(
    bars: Sequence[Bar],
    zone_end: int,
    t_appr: int,
    entry: float,
    stop: float,
    target: float,
    birth_datr: float,
    entry_leg2: float = np.nan,
    max_age_bars: int = MAX_AGE_BARS,
    cost_r: float = COST_R,
    enable_exhaustion: bool = True,
    target_runner: float | None = None,
) -> dict[str, int | float | str]:
    """Exact bar-by-bar causal simulation starting from `t_appr + 1` with order expiry enforced.

    Preserves 100% of Run #3 `target` (`target_safe`) outcome fields and optionally evaluates
    `runner_hit` against decoupled `target_runner` (strictly pre-stop) without altering
    Stage-1 `y_bounce` or `net_r`.
    """
    n = len(bars)
    if not (stop < entry < target) or t_appr + 1 >= n:
        ob = max(0, min(t_appr, n - 1)) if n > 0 else 0
        return {
            "filled": 0,
            "leg2_filled": 0,
            "fill_index": -1,
            "resolve_index": -1,
            "outcome_bar_index": int(ob),
            "outcome_known_year": _bar_year(bars, ob),
            "same_bar": 0,
            "close_le_stop": 0,
            "outcome": "invalid",
            "y_bounce": 0,
            "net_r": 0.0,
            "stop_hunted": 0,
            "min_low_before_target": np.nan,
            "expiry_reason": "invalid",
            "runner_hit": 0,
        }

    end_fill = min(n, zone_end + 1 + max_age_bars)
    t1_span = max(target - entry, 1e-6)
    near_band = entry + NEAR_MISS_DATR * birth_datr

    left_zone = False
    near_miss_bar = -1
    if enable_exhaustion:
        for prev in range(zone_end + 1, min(t_appr + 1, end_fill)):
            pl = float(bars[prev].low)
            ph = float(bars[prev].high)
            if pl > near_band:
                left_zone = True
                if near_miss_bar >= 0 and prev > near_miss_bar and ph >= entry + EXHAUST_REBOUND_FRAC * t1_span:
                    return {
                        "filled": 0,
                        "leg2_filled": 0,
                        "fill_index": -1,
                        "resolve_index": -1,
                        "outcome_bar_index": int(prev),
                        "outcome_known_year": _bar_year(bars, prev),
                        "same_bar": 0,
                        "close_le_stop": 0,
                        "outcome": "no_fill",
                        "y_bounce": 0,
                        "net_r": 0.0,
                        "stop_hunted": 0,
                        "min_low_before_target": np.nan,
                        "expiry_reason": "expired_near_miss_exhaustion",
                        "runner_hit": 0,
                    }
            elif left_zone and entry < pl <= near_band:
                near_miss_bar = prev

    fill_idx = -1
    expiry_reason = "active"
    for i in range(t_appr + 1, end_fill):
        if enable_exhaustion and i > t_appr + 1:
            prev = i - 1
            pl = float(bars[prev].low)
            ph = float(bars[prev].high)
            if pl > near_band:
                left_zone = True
                if near_miss_bar >= 0 and prev > near_miss_bar and ph >= entry + EXHAUST_REBOUND_FRAC * t1_span:
                    expiry_reason = "expired_near_miss_exhaustion"
                    return {
                        "filled": 0,
                        "leg2_filled": 0,
                        "fill_index": -1,
                        "resolve_index": -1,
                        "outcome_bar_index": int(prev),
                        "outcome_known_year": _bar_year(bars, prev),
                        "same_bar": 0,
                        "close_le_stop": 0,
                        "outcome": "no_fill",
                        "y_bounce": 0,
                        "net_r": 0.0,
                        "stop_hunted": 0,
                        "min_low_before_target": np.nan,
                        "expiry_reason": expiry_reason,
                        "runner_hit": 0,
                    }
            elif left_zone and entry < pl <= near_band:
                near_miss_bar = prev
        if float(bars[i].low) <= entry:
            fill_idx = i
            break

    if fill_idx < 0:
        expiry_reason = "expired_age" if end_fill < n else "unfilled_end_of_data"
        ob = max(0, end_fill - 1) if end_fill < n else (n - 1)
        return {
            "filled": 0,
            "leg2_filled": 0,
            "fill_index": -1,
            "resolve_index": -1,
            "outcome_bar_index": int(ob),
            "outcome_known_year": _bar_year(bars, ob),
            "same_bar": 0,
            "close_le_stop": 0,
            "outcome": "no_fill",
            "y_bounce": 0,
            "net_r": 0.0,
            "stop_hunted": 0,
            "min_low_before_target": np.nan,
            "expiry_reason": expiry_reason,
            "runner_hit": 0,
        }

    is_scale = np.isfinite(entry_leg2) and (stop < entry_leg2 < entry)
    fb = bars[fill_idx]
    fill1_p = min(entry, float(fb.open)) if float(fb.open) < entry else entry
    leg2_filled = 0
    fill2_p = np.nan

    if is_scale:
        planned_avg = 0.5 * (entry + entry_leg2)
        unit_risk = max(planned_avg - stop, 1e-6)
        if float(fb.low) <= entry_leg2:
            leg2_filled = 1
            fill2_p = min(entry_leg2, float(fb.open)) if float(fb.open) < entry_leg2 else entry_leg2
    else:
        unit_risk = max(entry - stop, 1e-6)

    close_le_stop = 1 if float(fb.close) <= stop else 0
    min_low = float(fb.low)

    def _check_runner_hit() -> int:
        if target_runner is None or not np.isfinite(target_runner) or float(target_runner) <= entry:
            return 0
        tr_p = float(target_runner)
        for k in range(fill_idx, n):
            bk = bars[k]
            if float(bk.low) <= stop:
                return 0
            if float(bk.high) >= tr_p and (k > fill_idx or float(bk.open) < tr_p):
                return 1
        return 0

    if float(fb.low) <= stop:
        fut_hi = max((float(b.high) for b in bars[fill_idx : min(n, fill_idx + STOP_HUNT_WINDOW + 1)]), default=0.0)
        sh = 1 if fut_hi >= target else 0
        exit_p = min(stop, float(fb.open)) if float(fb.open) < stop else stop
        if is_scale:
            avg_f = 0.5 * (fill1_p + (fill2_p if leg2_filled else fill1_p))
            gross_r = (exit_p - avg_f) / unit_risk
        else:
            gross_r = (exit_p - fill1_p) / unit_risk
        net_r = float(np.clip(gross_r, -3.0, -1.0) - cost_r)
        return {
            "filled": 1,
            "leg2_filled": leg2_filled,
            "fill_index": int(fill_idx),
            "resolve_index": int(fill_idx),
            "outcome_bar_index": int(fill_idx),
            "outcome_known_year": _bar_year(bars, fill_idx),
            "same_bar": 1,
            "close_le_stop": close_le_stop,
            "outcome": "loss",
            "y_bounce": 0,
            "net_r": net_r,
            "stop_hunted": sh,
            "min_low_before_target": np.nan,
            "expiry_reason": "filled",
            "runner_hit": 0,
        }

    if float(fb.high) >= target and float(fb.open) < target:
        if is_scale:
            if leg2_filled:
                avg_f = 0.5 * (fill1_p + fill2_p)
                gross_r = min((target - avg_f) / unit_risk, MAX_RR_CAP)
                net_r = float(gross_r - cost_r)
            else:
                gross_r = min(0.5 * (target - fill1_p) / unit_risk, MAX_RR_CAP)
                net_r = float(gross_r - 0.5 * cost_r)
        else:
            gross_r = min((target - fill1_p) / unit_risk, MAX_RR_CAP)
            net_r = float(gross_r - cost_r)
        return {
            "filled": 1,
            "leg2_filled": leg2_filled,
            "fill_index": int(fill_idx),
            "resolve_index": int(fill_idx),
            "outcome_bar_index": int(fill_idx),
            "outcome_known_year": _bar_year(bars, fill_idx),
            "same_bar": 1,
            "close_le_stop": close_le_stop,
            "outcome": "win",
            "y_bounce": 1,
            "net_r": net_r,
            "stop_hunted": 0,
            "min_low_before_target": float(min_low),
            "expiry_reason": "filled",
            "runner_hit": _check_runner_hit(),
        }

    for j in range(fill_idx + 1, n):
        bj = bars[j]
        lo = float(bj.low)
        hi = float(bj.high)
        op = float(bj.open)
        if lo < min_low:
            min_low = lo

        if is_scale and not leg2_filled and lo <= entry_leg2:
            leg2_filled = 1
            fill2_p = min(entry_leg2, op) if op < entry_leg2 else entry_leg2

        if lo <= stop:
            fut_hi = max((float(b.high) for b in bars[j : min(n, j + STOP_HUNT_WINDOW + 1)]), default=0.0)
            sh = 1 if fut_hi >= target else 0
            exit_p = min(stop, op) if op < stop else stop
            if is_scale:
                if leg2_filled:
                    avg_f = 0.5 * (fill1_p + fill2_p)
                    gross_r = (exit_p - avg_f) / unit_risk
                    net_r = float(np.clip(gross_r, -3.0, -1.0) - cost_r)
                else:
                    gross_r = 0.5 * (exit_p - fill1_p) / unit_risk
                    net_r = float(np.clip(gross_r, -3.0, -0.4) - 0.5 * cost_r)
            else:
                gross_r = (exit_p - fill1_p) / unit_risk
                net_r = float(np.clip(gross_r, -3.0, -1.0) - cost_r)
            return {
                "filled": 1,
                "leg2_filled": leg2_filled,
                "fill_index": int(fill_idx),
                "resolve_index": int(j),
                "outcome_bar_index": int(j),
                "outcome_known_year": _bar_year(bars, j),
                "same_bar": 0,
                "close_le_stop": close_le_stop,
                "outcome": "loss",
                "y_bounce": 0,
                "net_r": net_r,
                "stop_hunted": sh,
                "min_low_before_target": np.nan,
                "expiry_reason": "filled",
                "runner_hit": 0,
            }

        if hi >= target:
            if is_scale:
                if leg2_filled:
                    avg_f = 0.5 * (fill1_p + fill2_p)
                    gross_r = min((target - avg_f) / unit_risk, MAX_RR_CAP)
                    net_r = float(gross_r - cost_r)
                else:
                    gross_r = min(0.5 * (target - fill1_p) / unit_risk, MAX_RR_CAP)
                    net_r = float(gross_r - 0.5 * cost_r)
            else:
                gross_r = min((target - fill1_p) / unit_risk, MAX_RR_CAP)
                net_r = float(gross_r - cost_r)
            return {
                "filled": 1,
                "leg2_filled": leg2_filled,
                "fill_index": int(fill_idx),
                "resolve_index": int(j),
                "outcome_bar_index": int(j),
                "outcome_known_year": _bar_year(bars, j),
                "same_bar": 0,
                "close_le_stop": close_le_stop,
                "outcome": "win",
                "y_bounce": 1,
                "net_r": net_r,
                "stop_hunted": 0,
                "min_low_before_target": float(min_low),
                "expiry_reason": "filled",
                "runner_hit": _check_runner_hit(),
            }

    return {
        "filled": 1,
        "leg2_filled": leg2_filled,
        "fill_index": int(fill_idx),
        "resolve_index": -1,
        "outcome_bar_index": int(n - 1),
        "outcome_known_year": _bar_year(bars, n - 1),
        "same_bar": 0,
        "close_le_stop": close_le_stop,
        "outcome": "unresolved",
        "y_bounce": 0,
        "net_r": 0.0,
        "stop_hunted": 0,
        "min_low_before_target": np.nan,
        "expiry_reason": "filled",
        "runner_hit": 0,
    }


def audit_label_hindsight(df: pd.DataFrame) -> dict[str, float]:
    """One-tick & bottom-decile label-hindsight diagnostic."""
    sub = df.copy()
    if "y_bounce_any" in sub.columns:
        sub = sub[sub["y_bounce_any"] == 1]
    if "depth_r" not in sub.columns or len(sub) == 0:
        return {"n_winners": 0}
    d = pd.to_numeric(sub["depth_r"], errors="coerce")
    risk = pd.to_numeric(sub["manual_entry"], errors="coerce") - pd.to_numeric(sub["manual_stop"], errors="coerce")
    gap_pts = (1.0 - d) * risk
    ok = d.notna() & gap_pts.notna()
    return {
        "n_winners": int(ok.sum()),
        "pct_depth_gt_90": float((d[ok] > 0.90).mean() * 100.0),
        "pct_gap_le_005_inr": float((gap_pts[ok] <= 0.05).mean() * 100.0),
        "pct_gap_le_010_inr": float((gap_pts[ok] <= 0.10).mean() * 100.0),
        "pct_gap_le_050_inr": float((gap_pts[ok] <= 0.50).mean() * 100.0),
        "pct_entry_within_5pct_low": float((d[ok] < 0.05).mean() * 100.0),
    }


# ---------------------------------------------------------------------------
# Run #5 Dual-Scale Live Swing Execution Geometry, Cost & Simulators
# ---------------------------------------------------------------------------

def compute_trade_cost_r(
    entry: float,
    stop: float,
    cost_bps: float = COST_BPS_ROUNDTRIP,
) -> float:
    """Convert round-trip percentage transaction cost (`cost_bps`) into trade risk `R` units.

    Example: on a `5.65%` swing stop with `25 bps` (`0.0025`) round-trip NSE delivery cost,
    `cost_r = 0.0025 / 0.0565 = 0.0442R`.
    """
    entry_f = float(entry)
    stop_f = float(stop)
    if not (np.isfinite(entry_f) and np.isfinite(stop_f)) or entry_f <= 0.0:
        return float(COST_R_STRESS)
    risk = max(entry_f - stop_f, 1e-6)
    return float((entry_f * float(cost_bps)) / risk)


def compute_swing_vol_size_mult(
    live_swing_risk_pct: float,
    median_swing_risk_pct: float,
    lo: float = 0.40,
    hi: float = 2.00,
) -> float:
    """Constant-rupee volatility sizing multiplier (`size proportional to 1 / live_risk_pct`)."""
    if not np.isfinite(live_swing_risk_pct) or live_swing_risk_pct <= 1e-6:
        return 1.0
    if not np.isfinite(median_swing_risk_pct) or median_swing_risk_pct <= 1e-6:
        return 1.0
    return float(np.clip(float(median_swing_risk_pct) / float(live_swing_risk_pct), lo, hi))


def compute_swing_vol_size_mult_array(
    live_swing_risk_pct: np.ndarray,
    median_swing_risk_pct: float,
    lo: float = 0.40,
    hi: float = 2.00,
) -> np.ndarray:
    """Vectorized constant-rupee volatility sizing multiplier anchored to Pre-2024 median risk %."""
    arr = np.asarray(live_swing_risk_pct, dtype=float)
    med = float(median_swing_risk_pct) if (np.isfinite(median_swing_risk_pct) and median_swing_risk_pct > 1e-6) else 0.06
    safe_r = np.where(np.isfinite(arr) & (arr > 1e-6), arr, med)
    return np.clip(med / safe_r, lo, hi)


def compute_swing_levels(
    live_entry: float,
    a5r_stop: float,
    true_zone_low: float,
    datr_fill: float,
    sl_datr_k: float = SWING_DEFAULT_SL_DATR_K,
    lock_r: float = SWING_DEFAULT_LOCK_R,
    trail_r: float = SWING_DEFAULT_TRAIL_R,
    cap_r: float = SWING_DEFAULT_CAP_R,
    runner_tp_r: float = SWING_RUNNER_TP_R,
) -> dict[str, float]:
    """Compute strictly causal Zone-Anchored Daily-ATR swing stop and constant-geometry R levels.

    Stop formula:
      `swing_stop = min(a5r_stop, true_zone_low - 1.5 * datr_fill, live_entry - sl_datr_k * datr_fill)`

    Because every target is defined as a fixed multiple of `swing_risk = live_entry - swing_stop`,
    the zero-ML random-walk probability `P_RW = (live_entry - swing_stop) / (target - swing_stop)`
    equals `1 / (1 + target_r)` (strictly constant across all setups -> zero geometry cheat!).
    """
    entry_f = float(live_entry)
    datr_f = max(float(datr_fill), 1e-6)
    stop_candidates = [
        float(a5r_stop),
        float(true_zone_low) - SWING_ZONE_LOW_DATR * datr_f,
        entry_f - float(sl_datr_k) * datr_f,
    ]
    swing_stop = float(min(stop_candidates))
    swing_risk = max(entry_f - swing_stop, 1e-6)
    swing_risk_pct = float(swing_risk / max(entry_f, 1e-6))

    swing_lock_price = float(entry_f + float(lock_r) * swing_risk)
    swing_cap_price = float(entry_f + float(cap_r) * swing_risk)
    swing_trail_dist = float(float(trail_r) * swing_risk)
    swing_runner_target = float(entry_f + float(runner_tp_r) * swing_risk)
    cost_r_25bps = compute_trade_cost_r(entry_f, swing_stop, COST_BPS_ROUNDTRIP)

    return {
        "swing_stop": swing_stop,
        "swing_risk": swing_risk,
        "swing_risk_pct": swing_risk_pct,
        "swing_lock_price": swing_lock_price,
        "swing_cap_price": swing_cap_price,
        "swing_trail_dist": swing_trail_dist,
        "swing_runner_target": swing_runner_target,
        "swing_cost_r_25bps": cost_r_25bps,
        "p_rw_lock": float(1.0 / (1.0 + float(lock_r))),
        "p_rw_runner": float(1.0 / (1.0 + float(runner_tp_r))),
    }


def _empty_swing_result(status: str, bars: Sequence[Bar], ref_idx: int) -> dict[str, int | float | str]:
    return {
        "filled": 0,
        "status": status,
        "live_entry": np.nan,
        "swing_stop": np.nan,
        "swing_risk_pct": np.nan,
        "swing_lock_price": np.nan,
        "swing_cap_price": np.nan,
        "swing_runner_target": np.nan,
        "cost_r_25bps": np.nan,
        "net_r_25bps": np.nan,
        "net_r_010r": np.nan,
        "y_win_25bps": np.nan,
        "dur_bars": 0,
        "entry_index": -1,
        "resolve_index": -1,
        "outcome_known_year": _bar_year(bars, ref_idx),
        "exit_reason": status,
    }


def simulate_live_swing_p4(
    bars: Sequence[Bar],
    fill_at: int,
    a5r_stop: float,
    true_zone_low: float,
    datr_fill: float,
    sl_datr_k: float = SWING_DEFAULT_SL_DATR_K,
    lock_r: float = SWING_DEFAULT_LOCK_R,
    trail_r: float = SWING_DEFAULT_TRAIL_R,
    cap_r: float = SWING_DEFAULT_CAP_R,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Zero-optimism post-close causal simulator for `P4_SWING_SAFE`.

    Execution rules:
      1. Decision is made at touch-bar close (`fill_at`); order enters at `bars[fill_at + 1].open`.
      2. Planned stop/lock levels are checked at `fill_at` close: if `open <= planned_stop` ->
         `gapped_below_stop` skip; if `open >= planned_lock` -> `gapped_above_lock` skip.
      3. Once filled at `live_entry = open`, computes exact constant-R levels via `compute_swing_levels`.
      4. Stop-first tie-breaking on every bar: if a bar touches BOTH `cur_stop` and `lock_price` /
         `cap_price`, ALWAYS assumes `cur_stop` hit first.
      5. On hitting `lock_price`: books `50%` at `+lock_r`, moves stop to `live_entry` (true BE)
         effective from the NEXT bar (`j + 1`), and trails remaining `50%` via `trail_r * swing_risk`
         chandelier from peak high up to `cap_r * swing_risk`.
    """
    n = len(bars)
    if fill_at < 0 or fill_at + 1 >= n:
        return _empty_swing_result("eod_no_next_bar", bars, max(0, min(fill_at, n - 1)))

    touch_close = float(bars[fill_at].close)
    if touch_close <= float(a5r_stop):
        return _empty_swing_result("blocked_close_le_stop", bars, fill_at)

    planned = compute_swing_levels(
        live_entry=touch_close,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        datr_fill=datr_fill,
        sl_datr_k=sl_datr_k,
        lock_r=lock_r,
        trail_r=trail_r,
        cap_r=cap_r,
    )
    entry_idx = fill_at + 1
    live_entry = float(bars[entry_idx].open)

    if live_entry <= planned["swing_stop"]:
        return _empty_swing_result("gapped_below_stop", bars, entry_idx)
    if live_entry >= planned["swing_lock_price"]:
        return _empty_swing_result("gapped_above_lock", bars, entry_idx)

    lvl = compute_swing_levels(
        live_entry=live_entry,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        datr_fill=datr_fill,
        sl_datr_k=sl_datr_k,
        lock_r=lock_r,
        trail_r=trail_r,
        cap_r=cap_r,
    )
    stop_p = lvl["swing_stop"]
    risk = lvl["swing_risk"]
    lock_p = lvl["swing_lock_price"]
    cap_p = lvl["swing_cap_price"]
    trail_dist = lvl["swing_trail_dist"]
    cost_r_25 = compute_trade_cost_r(live_entry, stop_p, cost_bps)

    def _to_r(price: float) -> float:
        return float(np.clip((float(price) - live_entry) / risk, -3.0, MAX_RR_CAP))

    def _finish(gross_r: float, res_idx: int, reason: str) -> dict[str, int | float | str]:
        net_25 = float(gross_r - cost_r_25)
        net_10 = float(gross_r - float(cost_r_stress))
        return {
            "filled": 1,
            "status": "filled",
            "live_entry": live_entry,
            "swing_stop": stop_p,
            "swing_risk_pct": lvl["swing_risk_pct"],
            "swing_lock_price": lock_p,
            "swing_cap_price": cap_p,
            "swing_runner_target": lvl["swing_runner_target"],
            "cost_r_25bps": cost_r_25,
            "net_r_25bps": net_25,
            "net_r_010r": net_10,
            "y_win_25bps": 1.0 if net_25 > 0.0 else 0.0,
            "dur_bars": int(res_idx - entry_idx + 1),
            "entry_index": int(entry_idx),
            "resolve_index": int(res_idx),
            "outcome_known_year": _bar_year(bars, res_idx),
            "exit_reason": reason,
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
                # True live BE + chandelier stop takes effect from bar j + 1 onward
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

    # Max hold window or end-of-data mark-to-market exit at close
    last_idx = max(entry_idx, end_j - 1)
    last_close = float(bars[last_idx].close)
    gross = (r_booked + rem_frac * _to_r(last_close)) if booked_lock else _to_r(last_close)
    reason = "max_hold_close" if end_j < n else "eod_close"
    return _finish(gross, last_idx, reason)


def simulate_live_swing_runner(
    bars: Sequence[Bar],
    fill_at: int,
    a5r_stop: float,
    true_zone_low: float,
    datr_fill: float,
    sl_datr_k: float = SWING_RUNNER_SL_DATR_K,
    tp_r: float = SWING_RUNNER_TP_R,
    trail_r: float | None = None,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Zero-optimism post-close causal simulator for `P3_SWING_RUNNER`.

    Default (`trail_r=None`): constant-geometry `2.0x dATR` SL / `1.5R_swing` (`~3.0x dATR`) TP
    with zero premature breakeven choking.
    Optional (`trail_r` set, e.g. `1.0`): once price reaches `+1.0R_swing`, trails `100%` position
    using `trail_r * swing_risk` chandelier up to `tp_r * swing_risk`.
    """
    n = len(bars)
    if fill_at < 0 or fill_at + 1 >= n:
        return _empty_swing_result("eod_no_next_bar", bars, max(0, min(fill_at, n - 1)))

    touch_close = float(bars[fill_at].close)
    if touch_close <= float(a5r_stop):
        return _empty_swing_result("blocked_close_le_stop", bars, fill_at)

    planned = compute_swing_levels(
        live_entry=touch_close,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        datr_fill=datr_fill,
        sl_datr_k=sl_datr_k,
        runner_tp_r=tp_r,
    )
    entry_idx = fill_at + 1
    live_entry = float(bars[entry_idx].open)

    if live_entry <= planned["swing_stop"]:
        return _empty_swing_result("gapped_below_stop", bars, entry_idx)
    if live_entry >= planned["swing_runner_target"]:
        return _empty_swing_result("gapped_above_target", bars, entry_idx)

    lvl = compute_swing_levels(
        live_entry=live_entry,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        datr_fill=datr_fill,
        sl_datr_k=sl_datr_k,
        runner_tp_r=tp_r,
    )
    stop_p = lvl["swing_stop"]
    risk = lvl["swing_risk"]
    tp_p = lvl["swing_runner_target"]
    cost_r_25 = compute_trade_cost_r(live_entry, stop_p, cost_bps)

    def _to_r(price: float) -> float:
        return float(np.clip((float(price) - live_entry) / risk, -3.0, MAX_RR_CAP))

    def _finish(gross_r: float, res_idx: int, reason: str) -> dict[str, int | float | str]:
        net_25 = float(gross_r - cost_r_25)
        net_10 = float(gross_r - float(cost_r_stress))
        return {
            "filled": 1,
            "status": "filled",
            "live_entry": live_entry,
            "swing_stop": stop_p,
            "swing_risk_pct": lvl["swing_risk_pct"],
            "swing_lock_price": lvl["swing_lock_price"],
            "swing_cap_price": tp_p,
            "swing_runner_target": tp_p,
            "cost_r_25bps": cost_r_25,
            "net_r_25bps": net_25,
            "net_r_010r": net_10,
            "y_win_25bps": 1.0 if net_25 > 0.0 else 0.0,
            "dur_bars": int(res_idx - entry_idx + 1),
            "entry_index": int(entry_idx),
            "resolve_index": int(res_idx),
            "outcome_known_year": _bar_year(bars, res_idx),
            "exit_reason": reason,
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

        # Conservative stop-first tie-breaking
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


def simulate_resting_limit_swing_p4(
    bars: Sequence[Bar],
    zone_end: int,
    t_appr: int,
    entry: float,
    a5r_stop: float,
    true_zone_low: float,
    datr_series: np.ndarray,
    sl_datr_k: float = SWING_DEFAULT_SL_DATR_K,
    lock_r: float = SWING_DEFAULT_LOCK_R,
    trail_r: float = SWING_DEFAULT_TRAIL_R,
    cap_r: float = SWING_DEFAULT_CAP_R,
    max_age_bars: int = MAX_AGE_BARS,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, int | float | str]:
    """Mode RL: Honest pre-touch resting limit order at `entry` (`uoc_high`) with Daily-ATR swing stop.

    Evaluated honestly across 100% of fills including `same_bar == 1` instant stops and `bad_entry`
    fills:
      - Uses strictly pre-touch `datr_appr = datr_series[t_appr]` known BEFORE the fill bar opens.
      - Conservative gap fill: if bar opens below `entry`, fills at `open`.
      - On the fill bar itself (`fill_idx`): checks stop FIRST (`low <= rl_stop -> instant same_bar loss
        of -1.0R - cost`, worse if gapped below stop). Never assumes intraday low-before-high upside on
        the fill bar (`lock_price` and `cap_price` are checked strictly from `j = fill_idx + 1` onward).
    """
    n = len(bars)
    if t_appr < 0 or t_appr + 1 >= n:
        out = _empty_swing_result("invalid_index", bars, max(0, min(t_appr, n - 1)))
        out["same_bar_stop"] = 0
        return out

    datr_appr = max(float(datr_series[t_appr]), 1e-6)
    entry_f = float(entry)
    rl_stop = float(
        min(
            float(a5r_stop),
            float(true_zone_low) - SWING_ZONE_LOW_DATR * datr_appr,
            entry_f - float(sl_datr_k) * datr_appr,
        )
    )
    planned_risk = max(entry_f - rl_stop, 1e-6)
    end_fill = min(n, int(zone_end) + 1 + int(max_age_bars))

    fill_idx = -1
    for i in range(t_appr + 1, end_fill):
        if float(bars[i].low) <= entry_f:
            fill_idx = i
            break

    if fill_idx < 0:
        reason = "expired_age" if end_fill < n else "unfilled_eod"
        out = _empty_swing_result(reason, bars, max(0, min(end_fill - 1, n - 1)))
        out["same_bar_stop"] = 0
        return out

    fb = bars[fill_idx]
    op_fill = float(fb.open)
    fill_p = min(entry_f, op_fill) if op_fill < entry_f else entry_f
    risk = max(planned_risk, 1e-6)
    # Run #6 Bugfix: compute cost in R using planned risk (`entry_f - rl_stop`), NEVER `fill_p - rl_stop`.
    # When a stock gaps below `rl_stop` (`op_fill <= rl_stop`), `fill_p - rl_stop` would collapse to `1e-6`
    # and divide by 1e-6 (causing a bogus -842,501R spike on TATAPOWER 2025-03-19).
    cost_r_25 = compute_trade_cost_r(entry_f, rl_stop, cost_bps)
    lock_p = float(fill_p + float(lock_r) * risk)
    cap_p = float(fill_p + float(cap_r) * risk)
    trail_dist = float(float(trail_r) * risk)
    risk_pct = float(risk / max(fill_p, 1e-6))

    def _to_r(price: float) -> float:
        return float(np.clip((float(price) - fill_p) / risk, -3.0, MAX_RR_CAP))

    def _finish(gross_r: float, res_idx: int, reason: str, same_bar_stop: int) -> dict[str, int | float | str]:
        net_25 = float(gross_r - cost_r_25)
        net_10 = float(gross_r - float(cost_r_stress))
        return {
            "filled": 1,
            "status": "filled",
            "live_entry": fill_p,
            "swing_stop": rl_stop,
            "swing_risk_pct": risk_pct,
            "swing_lock_price": lock_p,
            "swing_cap_price": cap_p,
            "swing_runner_target": float(fill_p + SWING_RUNNER_TP_R * risk),
            "cost_r_25bps": cost_r_25,
            "net_r_25bps": net_25,
            "net_r_010r": net_10,
            "y_win_25bps": 1.0 if net_25 > 0.0 else 0.0,
            "dur_bars": int(res_idx - fill_idx + 1),
            "entry_index": int(fill_idx),
            "resolve_index": int(res_idx),
            "outcome_known_year": _bar_year(bars, res_idx),
            "exit_reason": reason,
            "same_bar_stop": int(same_bar_stop),
        }

    # Instant same-bar stop check on fill bar (100% honest accounting: -1.0R - cost, or worse on gap!)
    if float(fb.low) <= rl_stop:
        if op_fill <= rl_stop:
            # Gapped below stop -> instant stop-out at open (bounded below by -3.0R, at most -1.0R)
            gross_loss = float(np.clip((op_fill - entry_f) / risk, -3.0, -1.0))
        else:
            gross_loss = float(np.clip((rl_stop - fill_p) / risk, -3.0, -1.0))
        return _finish(gross_loss, fill_idx, "same_bar_stop_loss", same_bar_stop=1)

    # Zero-optimism: do NOT assume intraday low-before-high lock on fill_idx; scan from fill_idx + 1
    end_j = min(n, fill_idx + 1 + int(max_hold_bars))
    booked_lock = False
    cur_stop = rl_stop
    r_booked = 0.0
    rem_frac = 1.0
    peak_high = fill_p

    for j in range(fill_idx + 1, end_j):
        bj = bars[j]
        lo, hi, op = float(bj.low), float(bj.high), float(bj.open)

        if not booked_lock:
            if lo <= cur_stop:
                exit_p = min(cur_stop, op) if op < cur_stop else cur_stop
                return _finish(_to_r(exit_p), j, "stop_loss", same_bar_stop=0)
            if hi >= lock_p:
                booked_lock = True
                r_booked = 0.50 * float(lock_r)
                rem_frac = 0.50
                peak_high = max(peak_high, hi)
                if hi >= cap_p:
                    gross = r_booked + rem_frac * float(cap_r)
                    return _finish(gross, j, "lock_and_cap_same_bar", same_bar_stop=0)
                cur_stop = max(fill_p, peak_high - trail_dist)
        else:
            if lo <= cur_stop:
                exit_p = min(cur_stop, op) if op < cur_stop else cur_stop
                gross = r_booked + rem_frac * _to_r(exit_p)
                reason = "be_exit" if abs(cur_stop - fill_p) <= 1e-6 else "chandelier_trail"
                return _finish(gross, j, reason, same_bar_stop=0)
            if hi >= cap_p:
                gross = r_booked + rem_frac * float(cap_r)
                return _finish(gross, j, "cap_target", same_bar_stop=0)
            if hi > peak_high:
                peak_high = hi
            cur_stop = max(cur_stop, fill_p, peak_high - trail_dist)

    last_idx = max(fill_idx, end_j - 1)
    last_close = float(bars[last_idx].close)
    gross = (r_booked + rem_frac * _to_r(last_close)) if booked_lock else _to_r(last_close)
    reason = "max_hold_close" if end_j < n else "eod_close"
    return _finish(gross, last_idx, reason, same_bar_stop=0)
