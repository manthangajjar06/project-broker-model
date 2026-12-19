"""Shared, leak-free feature extraction for the v2 return-bar bounce model.

Used for both 2018-2023 development and the final 2024-2026 holdout test.
Every feature is strictly knowable at or before `fill_clock` (the return bar close).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from Model.higher import build_series
from Model.load import Bar, DATA_DIR, csv_path, load_bars
from Model.snapshot import footprint_summary

GAP_ATR = 0.5
FLAT_ATR = 0.1

DAY_COLUMNS = (
    "zone_close_ema20_atr",
    "zone_ema_gap_atr",
    "zone_range_atr",
    "zone_volume_avg",
    "zone_trend_sign",
    "ret_close_ema20_atr",
    "ret_ema_gap_atr",
    "ret_range_atr",
    "ret_volume_avg",
    "ret_trend_sign",
    "chg_trend",
    "chg_range",
    "chg_volume",
)

PATH_COLUMNS = (
    "path_days",
    "path_drop_atr",
    "path_push_atr",
    "path_down_share",
    "path_gap_share",
    "path_approach",
)


def _num(value) -> float:
    if value is None or value != value:
        return np.nan
    return float(value)


def build_market_breadth(data_dir: Path | None = None) -> dict[tuple[str, str], dict[str, float]]:
    """Compute cross-sectional NIFTY 100 breadth per (date, time) bar.

    Reads only OHLCV + precomputed EMA/ATR/avg_volume on each bar at that exact
    timestamp (no future bars). Returns a dict keyed by (date, time).
    """
    folder = data_dir or DATA_DIR
    files = sorted(folder.glob("NSE_*_2hour.csv"))
    frames = []
    usecols = ["date", "time", "close", "volume", "atr_14", "avg_volume_14d", "ema_20", "ema_50"]
    for path in files:
        df = pd.read_csv(path, usecols=usecols)
        close = pd.to_numeric(df["close"], errors="coerce")
        atr = pd.to_numeric(df["atr_14"], errors="coerce").replace(0, np.nan)
        ema20 = pd.to_numeric(df["ema_20"], errors="coerce")
        ema50 = pd.to_numeric(df["ema_50"], errors="coerce")
        vol = pd.to_numeric(df["volume"], errors="coerce")
        avg_vol = pd.to_numeric(df["avg_volume_14d"], errors="coerce").replace(0, np.nan)

        part = pd.DataFrame(
            {
                "date": df["date"].astype(str),
                "time": df["time"].astype(str),
                "above_ema20": np.where(ema20.notna(), (close > ema20).astype(float), np.nan),
                "above_ema50": np.where(ema50.notna(), (close > ema50).astype(float), np.nan),
                "ret1_atr": (close - close.shift(1)) / atr,
                "ret4_atr": (close - close.shift(4)) / atr,
                "ret20_atr": (close - close.shift(20)) / atr,
                "vol_rel": vol / avg_vol,
            }
        )
        frames.append(part)

    all_bars = pd.concat(frames, ignore_index=True)
    grouped = all_bars.groupby(["date", "time"], sort=False).agg(
        mkt_above_ema20=("above_ema20", "mean"),
        mkt_above_ema50=("above_ema50", "mean"),
        mkt_ret1_atr_med=("ret1_atr", "median"),
        mkt_ret4_atr_med=("ret4_atr", "median"),
        mkt_ret20_atr_med=("ret20_atr", "median"),
        mkt_vol_rel_med=("vol_rel", "median"),
    )
    breadth: dict[tuple[str, str], dict[str, float]] = {}
    for (d, t), row in grouped.iterrows():
        breadth[(str(d), str(t))] = {
            "mkt_above_ema20": _num(row["mkt_above_ema20"]),
            "mkt_above_ema50": _num(row["mkt_above_ema50"]),
            "mkt_ret1_atr_med": _num(row["mkt_ret1_atr_med"]),
            "mkt_ret4_atr_med": _num(row["mkt_ret4_atr_med"]),
            "mkt_ret20_atr_med": _num(row["mkt_ret20_atr_med"]),
            "mkt_vol_rel_med": _num(row["mkt_vol_rel_med"]),
        }
    return breadth


def day_picture(bars: Sequence[Bar], clock: datetime) -> tuple[float, float, float, float, float]:
    """Daily EMA/range/volume snapshot knowable at `clock`."""
    series = build_series(bars, "daily", clock)
    if not series:
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    bar = series[-1]
    atr = bar.atr
    if atr is None or atr != atr or atr <= 0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    close_ema = np.nan if bar.ema_20 is None else (bar.close - bar.ema_20) / atr
    gap = np.nan if bar.ema_20 is None or bar.ema_50 is None else (bar.ema_20 - bar.ema_50) / atr
    span = bar.true_range / atr if bar.true_range == bar.true_range else np.nan
    volume = np.nan
    if bar.average_volume not in (None, 0) and bar.average_volume == bar.average_volume:
        volume = bar.volume / bar.average_volume
    sign = 0.0 if gap != gap else float(np.sign(gap))
    return (_num(close_ema), _num(gap), _num(span), _num(volume), sign)


def path_features(
    bars: Sequence[Bar],
    zone_end: int,
    fill_at: int,
    entry: float,
    zone_clock: datetime,
    fill_clock: datetime,
) -> dict[str, float]:
    """Path-shape features between `zone_end` and `fill_at`."""
    atr = bars[fill_at].atr_14
    usable = atr is not None and atr == atr and atr > 0
    prior = list(range(zone_end + 1, fill_at))
    out: dict[str, float] = {
        "path_days": float((fill_clock.date() - zone_clock.date()).days),
        "path_drop_atr": np.nan,
        "path_push_atr": np.nan,
        "path_down_share": np.nan,
        "path_gap_share": np.nan,
        "path_approach": np.nan,
    }
    if prior and usable:
        lows = [bars[i].low for i in prior]
        highs = [bars[i].high for i in prior]
        out["path_drop_atr"] = max(0.0, (entry - min(lows)) / atr)
        out["path_push_atr"] = max(0.0, (max(highs) - entry) / atr)
        out["path_down_share"] = float(np.mean([bars[i].close < bars[i].open for i in prior]))
        gaps = [abs(bars[i].open - bars[i - 1].close) / atr > GAP_ATR for i in prior]
        out["path_gap_share"] = float(np.mean(gaps))
    if usable and fill_at - 3 > zone_end:
        slope = (bars[fill_at - 1].close - bars[fill_at - 3].close) / atr
        if slope > FLAT_ATR:
            out["path_approach"] = 1.0
        elif slope < -FLAT_ATR:
            out["path_approach"] = -1.0
        else:
            out["path_approach"] = 0.0
    return out


def extract_return_row_features(
    bars: Sequence[Bar],
    zone_end: int,
    fill_at: int,
    entry: float,
    stop: float,
    target: float,
    zone_clock: datetime,
    fill_clock: datetime,
    breadth_map: dict[tuple[str, str], dict[str, float]],
) -> dict[str, float]:
    """Extract all v2 features knowable at the return-bar close."""
    bar = bars[fill_at]
    atr = bar.atr_14
    usable_atr = atr is not None and atr == atr and atr > 0
    risk = entry - stop
    usable_risk = risk > 0

    # 1. Touch-bar footprint & order flow
    fp = footprint_summary(bar)
    delta_over_vol = _num(fp.delta_over_volume)
    lower_buy = _num(fp.lower_third_buy_share)
    touch_absorption = (
        lower_buy * (bar.lower_wick_pct / 100.0)
        if not np.isnan(lower_buy)
        else np.nan
    )

    # 2. Touch geometry & entry state
    penetration_r = (entry - bar.low) / risk if usable_risk else np.nan
    close_pos_r = (bar.close - stop) / risk if usable_risk else np.nan
    open_above_entry = 1.0 if bar.open >= entry else 0.0
    is_bullish_touch = 1.0 if bar.close > bar.open else 0.0
    close_le_stop = 1.0 if bar.close <= stop else 0.0
    touch_rr = min((target - entry) / risk, 20.0) if usable_risk else np.nan
    ret_hour = fill_clock.hour + fill_clock.minute / 60.0

    # 3. Time-of-day normalized volume
    same_time_vols = [
        bars[j].volume
        for j in range(max(0, fill_at - 80), fill_at)
        if bars[j].time == bar.time and bars[j].volume > 0
    ]
    rel_vol_tod = (
        bar.volume / float(np.mean(same_time_vols))
        if len(same_time_vols) >= 5 and np.mean(same_time_vols) > 0
        else np.nan
    )

    # 4. 2-hour approach sequence (bars strictly before fill_at)
    if fill_at - 1 > zone_end and usable_atr:
        ref_idx = max(zone_end, fill_at - 4)
        approach_ret3_atr = (bars[fill_at - 1].close - bars[ref_idx].close) / atr
    else:
        approach_ret3_atr = np.nan

    app_start = max(zone_end + 1, fill_at - 3)
    app_bars = bars[app_start:fill_at]
    if app_bars:
        approach_down_3 = float(np.mean([b.close < b.open for b in app_bars]))
        prior_trs = [b.tr for b in app_bars if b.tr > 0]
        approach_decel = (bar.tr / float(np.mean(prior_trs))) if prior_trs else np.nan
        deltas = [b.delta / b.volume for b in app_bars if b.volume > 0]
        approach_delta_3 = float(np.mean(deltas)) if deltas else np.nan
    else:
        approach_down_3 = np.nan
        approach_decel = np.nan
        approach_delta_3 = np.nan

    prior_since_zone = bars[zone_end + 1 : fill_at]
    if prior_since_zone and usable_risk:
        max_exc_before_fill_r = max(0.0, (max(b.high for b in prior_since_zone) - entry) / risk)
    else:
        max_exc_before_fill_r = 0.0

    # 5. Structural obstacles (strictly up to fill_at)
    win60 = bars[max(0, fill_at - 60) : fill_at]
    if win60 and usable_risk:
        target_to_swing_high60_r = (max(b.high for b in win60) - target) / risk
        stop_to_swing_low60_r = (stop - min(b.low for b in win60)) / risk
    else:
        target_to_swing_high60_r = np.nan
        stop_to_swing_low60_r = np.nan

    win80 = bars[max(0, fill_at - 80) : fill_at + 1]
    close_to_20d_high_atr = (
        (bar.close - max(b.high for b in win80)) / atr
        if (win80 and usable_atr)
        else np.nan
    )

    # 6. Market breadth & relative strength vs NIFTY 100
    mkt = breadth_map.get((bar.date, bar.time), {})
    mkt_above_ema20 = mkt.get("mkt_above_ema20", np.nan)
    mkt_above_ema50 = mkt.get("mkt_above_ema50", np.nan)
    mkt_ret1 = mkt.get("mkt_ret1_atr_med", np.nan)
    mkt_ret4 = mkt.get("mkt_ret4_atr_med", np.nan)
    mkt_ret20 = mkt.get("mkt_ret20_atr_med", np.nan)
    mkt_vol_rel = mkt.get("mkt_vol_rel_med", np.nan)

    stock_ret4_atr = (
        (bar.close - bars[fill_at - 4].close) / atr
        if (fill_at >= 4 and usable_atr)
        else np.nan
    )
    stock_ret20_atr = (
        (bar.close - bars[fill_at - 20].close) / atr
        if (fill_at >= 20 and usable_atr)
        else np.nan
    )
    stock_rel_ret4_atr = stock_ret4_atr - mkt_ret4 if (not np.isnan(stock_ret4_atr) and not np.isnan(mkt_ret4)) else np.nan
    stock_rel_ret20_atr = stock_ret20_atr - mkt_ret20 if (not np.isnan(stock_ret20_atr) and not np.isnan(mkt_ret20)) else np.nan

    return {
        "touch_delta_over_vol": delta_over_vol,
        "touch_poc_loc": _num(fp.poc_location),
        "touch_lower_buy": lower_buy,
        "touch_upper_buy": _num(fp.upper_third_buy_share),
        "touch_imb_share": _num(fp.imbalance_share),
        "touch_delta_pos": 1.0 if (not np.isnan(delta_over_vol) and delta_over_vol > 0) else 0.0,
        "touch_absorption": touch_absorption,
        "penetration_r": penetration_r,
        "close_pos_r": close_pos_r,
        "open_above_entry": open_above_entry,
        "is_bullish_touch": is_bullish_touch,
        "close_le_stop": close_le_stop,
        "touch_rr": touch_rr,
        "ret_hour": ret_hour,
        "rel_vol_tod": rel_vol_tod,
        "approach_ret3_atr": approach_ret3_atr,
        "approach_down_3": approach_down_3,
        "approach_decel": approach_decel,
        "approach_delta_3": approach_delta_3,
        "max_exc_before_fill_r": max_exc_before_fill_r,
        "target_to_swing_high60_r": target_to_swing_high60_r,
        "stop_to_swing_low60_r": stop_to_swing_low60_r,
        "close_to_20d_high_atr": close_to_20d_high_atr,
        "mkt_above_ema20": mkt_above_ema20,
        "mkt_above_ema50": mkt_above_ema50,
        "mkt_ret1_atr_med": mkt_ret1,
        "mkt_ret4_atr_med": mkt_ret4,
        "mkt_ret20_atr_med": mkt_ret20,
        "mkt_vol_rel_med": mkt_vol_rel,
        "stock_rel_ret4_atr": stock_rel_ret4_atr,
        "stock_rel_ret20_atr": stock_rel_ret20_atr,
    }
