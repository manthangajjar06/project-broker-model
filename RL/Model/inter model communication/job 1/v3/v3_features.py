"""Leak-free V3 feature extensions strictly knowable at `return_close`.

Extends deps/v2_features.py (170 V2 features) with:
  1. Prior-completed-day & prior-completed-week NIFTY-100 breadth (strictly < bar.date)
  2. Overhead EMA20/EMA50 & short swing resistance / target-cap features
  3. Touch-bar & zone micro-structure (wick rejection, close location, vol contraction, gap)
  4. Unused birth-time HTF swing & visit freshness columns from deps/dataset_labeled.csv
     (strictly excluding future columns such as `mfe_r`, `resolved_at`, `y_bounce_any`).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from Model.load import Bar, DATA_DIR

BIRTH_V3_EXTRA = [
    "bars_since_touch",
    "atr_pctile_100",
    "volume_vs_avg",
    "daily_atr_pct",
    "daily_ema20_above",
    "daily_ema20_dist_atr",
    "daily_ema50_dist_atr",
    "daily_swing_high_atr",
    "daily_swing_low_atr",
    "weekly_atr_pct",
    "weekly_ema20_above",
    "weekly_ema20_dist_atr",
    "weekly_ema50_dist_atr",
    "weekly_swing_high_atr",
    "weekly_swing_low_atr",
    "monthly_atr_pct",
    "monthly_ema20_above",
    "monthly_ema20_dist_atr",
    "monthly_ema50_dist_atr",
    "monthly_swing_high_atr",
    "monthly_swing_low_atr",
    "n_visits",
    "bars_since_visit",
]


def _num(val) -> float:
    if val is None or val != val:
        return np.nan
    return float(val)


def build_htf_market_breadth(
    data_dir: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Compute strictly-prior-day Daily & Weekly NIFTY-100 breadth keyed by `date` (YYYY-MM-DD).

    For any trading date D, values are computed strictly from completed daily bars on
    dates < D (shifted by 1 trading day) and completed prior calendar weeks (< iso_week(D)).
    Zero intraday or future-bar leakage is possible.
    """
    folder = data_dir or DATA_DIR
    files = sorted(folder.glob("NSE_*_2hour.csv"))
    daily_frames = []

    usecols = ["date", "high", "low", "close"]
    for path in files:
        df = pd.read_csv(path, usecols=usecols)
        df["date"] = df["date"].astype(str)
        for col in ("high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        d = (
            df.groupby("date", sort=True)
            .agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
            .reset_index()
        )
        prev_c = d["close"].shift(1)
        tr = np.maximum(
            d["high"] - d["low"],
            np.maximum((d["high"] - prev_c).abs(), (d["low"] - prev_c).abs()),
        )
        datr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().replace(0, np.nan)
        ema20 = d["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        ema50 = d["close"].ewm(span=50, adjust=False, min_periods=50).mean()

        # Weekly close EMA20 on completed prior weeks
        dt = pd.to_datetime(d["date"])
        iso = dt.dt.isocalendar()
        d["yw"] = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
        w = d.groupby("yw", sort=True)["close"].last().reset_index()
        w["w_ema20"] = w["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        w["w_above_ema20_prev"] = np.where(
            w["w_ema20"].shift(1).notna(),
            (w["close"].shift(1) > w["w_ema20"].shift(1)).astype(float),
            np.nan,
        )
        d = d.merge(w[["yw", "w_above_ema20_prev"]], on="yw", how="left")

        # Shift daily indicators by 1 trading day so date D sees strictly completed bars <= D-1
        part = pd.DataFrame(
            {
                "date": d["date"],
                "d_above_ema20": np.where(
                    ema20.shift(1).notna(), (d["close"].shift(1) > ema20.shift(1)).astype(float), np.nan
                ),
                "d_above_ema50": np.where(
                    ema50.shift(1).notna(), (d["close"].shift(1) > ema50.shift(1)).astype(float), np.nan
                ),
                "d_ret5_atr": (d["close"].shift(1) - d["close"].shift(6)) / datr.shift(1),
                "w_above_ema20": d["w_above_ema20_prev"],
            }
        )
        daily_frames.append(part)

    all_d = pd.concat(daily_frames, ignore_index=True)
    agg = (
        all_d.groupby("date", sort=True)
        .agg(
            mkt_d_above_ema20=("d_above_ema20", "mean"),
            mkt_d_above_ema50=("d_above_ema50", "mean"),
            mkt_d_ret5_med=("d_ret5_atr", "median"),
            mkt_w_above_ema20=("w_above_ema20", "mean"),
        )
        .sort_index()
    )
    agg["mkt_d_breadth_chg5"] = agg["mkt_d_above_ema20"] - agg["mkt_d_above_ema20"].shift(5)

    out: dict[str, dict[str, float]] = {}
    for date_str, row in agg.iterrows():
        out[str(date_str)] = {
            "mkt_d_above_ema20": _num(row["mkt_d_above_ema20"]),
            "mkt_d_above_ema50": _num(row["mkt_d_above_ema50"]),
            "mkt_d_ret5_med": _num(row["mkt_d_ret5_med"]),
            "mkt_d_breadth_chg5": _num(row["mkt_d_breadth_chg5"]),
            "mkt_w_above_ema20": _num(row["mkt_w_above_ema20"]),
        }
    return out


def extract_v3_extra_features(
    bars: Sequence[Bar],
    zone_end: int,
    fill_at: int,
    entry: float,
    stop: float,
    target: float,
    fill_clock: datetime,
    htf_breadth_map: dict[str, dict[str, float]],
    v2_row_feats: dict[str, float] | None = None,
) -> dict[str, float]:
    """Extract new V3 causal features strictly at `fill_at` (`return_close`)."""
    bar = bars[fill_at]
    atr = bar.atr_14
    usable_atr = atr is not None and atr == atr and atr > 0
    risk = entry - stop
    usable_risk = risk > 0

    ema20 = bar.ema_20
    ema50 = bar.ema_50
    has_ema20 = ema20 is not None and ema20 == ema20
    has_ema50 = ema50 is not None and ema50 == ema50

    # 1. Overhead resistance / target-cap geometry
    ema20_blocks_target = 1.0 if (has_ema20 and entry < ema20 < target) else 0.0
    ema50_blocks_target = 1.0 if (has_ema50 and entry < ema50 < target) else 0.0
    target_to_ema20_r = ((ema20 - target) / risk) if (has_ema20 and usable_risk) else np.nan
    target_to_ema50_r = ((ema50 - target) / risk) if (has_ema50 and usable_risk) else np.nan
    close_to_ema50_atr = ((bar.close - ema50) / atr) if (has_ema50 and usable_atr) else np.nan

    ema20_slope5_atr = np.nan
    if has_ema20 and usable_atr and fill_at >= 5:
        prev_e20 = bars[fill_at - 5].ema_20
        if prev_e20 is not None and prev_e20 == prev_e20:
            ema20_slope5_atr = (ema20 - prev_e20) / atr

    ema50_slope10_atr = np.nan
    if has_ema50 and usable_atr and fill_at >= 10:
        prev_e50 = bars[fill_at - 10].ema_50
        if prev_e50 is not None and prev_e50 == prev_e50:
            ema50_slope10_atr = (ema50 - prev_e50) / atr

    win20 = bars[max(0, fill_at - 20) : fill_at]
    target_to_swing_high20_r = (
        (max(b.high for b in win20) - target) / risk if (win20 and usable_risk) else np.nan
    )

    # 2. Touch-bar & zone micro-structure
    bar_rng = bar.high - bar.low
    if bar_rng > 1e-9:
        touch_wick_rej_ratio = (min(bar.open, bar.close) - bar.low) / bar_rng
        touch_close_loc = (bar.close - bar.low) / bar_rng
    else:
        touch_wick_rej_ratio = np.nan
        touch_close_loc = np.nan

    zone_atr = bars[zone_end].atr_14
    touch_vol_contraction = (
        atr / zone_atr
        if (usable_atr and zone_atr is not None and zone_atr == zone_atr and zone_atr > 0)
        else np.nan
    )
    touch_open_gap_atr = (
        (bar.open - bars[fill_at - 1].close) / atr if (fill_at >= 1 and usable_atr) else np.nan
    )
    touch_close_above_entry = 1.0 if bar.close >= entry else 0.0
    close_vs_mid_zone_r = (bar.close - 0.5 * (entry + stop)) / risk if usable_risk else np.nan
    bars_since_zone_log = float(np.log1p(max(0, fill_at - zone_end)))
    risk_pct_price = (risk / entry) if (usable_risk and entry > 0) else np.nan
    reward_pct_price = ((target - entry) / entry) if (entry > 0) else np.nan

    pen_x_abs = np.nan
    if v2_row_feats is not None:
        pr = v2_row_feats.get("penetration_r", np.nan)
        ta = v2_row_feats.get("touch_absorption", np.nan)
        if not np.isnan(pr) and not np.isnan(ta):
            pen_x_abs = float(pr * ta)

    # 3. Prior-day Daily & Weekly NIFTY-100 breadth
    hb = htf_breadth_map.get(str(bar.date), {})

    return {
        "ema20_blocks_target": ema20_blocks_target,
        "ema50_blocks_target": ema50_blocks_target,
        "target_to_ema20_r": _num(target_to_ema20_r),
        "target_to_ema50_r": _num(target_to_ema50_r),
        "close_to_ema50_atr": _num(close_to_ema50_atr),
        "ema20_slope5_atr": _num(ema20_slope5_atr),
        "ema50_slope10_atr": _num(ema50_slope10_atr),
        "target_to_swing_high20_r": _num(target_to_swing_high20_r),
        "touch_wick_rej_ratio": _num(touch_wick_rej_ratio),
        "touch_close_loc": _num(touch_close_loc),
        "touch_vol_contraction": _num(touch_vol_contraction),
        "touch_open_gap_atr": _num(touch_open_gap_atr),
        "touch_close_above_entry": touch_close_above_entry,
        "close_vs_mid_zone_r": _num(close_vs_mid_zone_r),
        "bars_since_zone_log": bars_since_zone_log,
        "risk_pct_price": _num(risk_pct_price),
        "reward_pct_price": _num(reward_pct_price),
        "penetration_x_absorption": _num(pen_x_abs),
        "mkt_d_above_ema20": hb.get("mkt_d_above_ema20", np.nan),
        "mkt_d_above_ema50": hb.get("mkt_d_above_ema50", np.nan),
        "mkt_d_ret5_med": hb.get("mkt_d_ret5_med", np.nan),
        "mkt_d_breadth_chg5": hb.get("mkt_d_breadth_chg5", np.nan),
        "mkt_w_above_ema20": hb.get("mkt_w_above_ema20", np.nan),
    }
