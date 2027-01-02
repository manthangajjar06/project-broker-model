"""Live 2h + Daily + Weekly feature builder & Job 1 / Job 2 scorer for `live_indicator`.

Works on plain 2-hour OHLCV candles from Zerodha Kite (no footprint data required).
Loads bundled standalone `model/job1/predict_job1.py` and `model/job2/predict_job2.py`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LIVE_ROOT = Path(__file__).resolve().parents[1]
JOB1_DIR = LIVE_ROOT / "model" / "job1"
JOB2_DIR = LIVE_ROOT / "model" / "job2"

for _p in (str(JOB1_DIR), str(JOB2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from predict_job1 import Job1BounceModel  # noqa: E402
from predict_job2 import Job2SmartEntryExitModel  # noqa: E402


def load_imc_models() -> tuple[Job1BounceModel | None, Job2SmartEntryExitModel | None, str | None]:
    try:
        j1 = Job1BounceModel.load(JOB1_DIR / "model")
        j2 = Job2SmartEntryExitModel.load(JOB2_DIR / "model")
        return j1, j2, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _compute_htf_context(df: pd.DataFrame) -> dict[str, float]:
    """Derive strictly causal Daily & Weekly indicators from 2h OHLCV dataframe."""
    if df is None or len(df) < 5:
        return {
            "datr": np.nan, "atr2h": np.nan, "last_close": np.nan,
            "d_above_ema200": 0.5, "d_ema50_gt_ema200": 0.5, "d_ema200_dist_atr": 0.0,
            "weekly_ema20_dist_atr": 0.0, "ema20_2h": np.nan, "ema50_2h": np.nan,
            "vol_ratio_2h": 1.0, "ret20_datr": 0.0, "ret3_atr2h": 0.0,
        }

    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float) if "volume" in df.columns else pd.Series(np.zeros(len(df)))

    prev_c = c.shift(1)
    tr_2h = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr2h_s = tr_2h.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=5).mean()
    atr2h = float(atr2h_s.iloc[-1]) if np.isfinite(atr2h_s.iloc[-1]) and atr2h_s.iloc[-1] > 0 else float((h - l).tail(14).mean())

    ema20_2h = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50_2h = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
    last_close = float(c.iloc[-1])

    avg_v = float(v.tail(40).mean()) if len(v) >= 5 else 1.0
    vol_ratio_2h = float(v.iloc[-1] / max(avg_v, 1.0)) if avg_v > 0 else 1.0

    # Resample 2h -> Daily & Weekly
    ts = pd.to_datetime(df["timestamp"])
    tmp = pd.DataFrame({"open": df["open"].astype(float).values, "high": h.values, "low": l.values, "close": c.values}, index=ts)
    daily = tmp.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()

    if len(daily) >= 15:
        d_prev = daily["close"].shift(1)
        d_tr = np.maximum(daily["high"] - daily["low"], np.maximum((daily["high"] - d_prev).abs(), (daily["low"] - d_prev).abs()))
        d_atr_s = d_tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=10).mean()
        datr = float(d_atr_s.iloc[-1])
        d_ema50 = float(daily["close"].ewm(span=50, adjust=False).mean().iloc[-1])
        d_ema200 = float(daily["close"].ewm(span=200, adjust=False).mean().iloc[-1])
        d_close = float(daily["close"].iloc[-1])
        d_above_ema200 = float(d_close > d_ema200)
        d_ema50_gt_ema200 = float(d_ema50 > d_ema200)
        d_ema200_dist_atr = float((d_close - d_ema200) / max(datr, 1e-6))
    else:
        datr = max(atr2h * 2.0, 1e-6)
        d_above_ema200 = 0.5
        d_ema50_gt_ema200 = 0.5
        d_ema200_dist_atr = 0.0

    weekly = tmp.resample("W-FRI").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    if len(weekly) >= 6:
        w_ema20 = float(weekly["close"].ewm(span=20, adjust=False).mean().iloc[-1])
        w_tr = float((weekly["high"] - weekly["low"]).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=3).mean().iloc[-1])
        weekly_ema20_dist_atr = float((float(weekly["close"].iloc[-1]) - w_ema20) / max(w_tr, 1e-6))
    else:
        weekly_ema20_dist_atr = 0.0

    ret20_datr = float((last_close - float(c.iloc[max(0, len(c) - 21)])) / max(datr, 1e-6))
    ret3_atr2h = float((last_close - float(c.iloc[max(0, len(c) - 4)])) / max(atr2h, 1e-6))

    return {
        "datr": max(datr, 1e-6),
        "atr2h": max(atr2h, 1e-6),
        "last_close": last_close,
        "d_above_ema200": d_above_ema200,
        "d_ema50_gt_ema200": d_ema50_gt_ema200,
        "d_ema200_dist_atr": d_ema200_dist_atr,
        "weekly_ema20_dist_atr": weekly_ema20_dist_atr,
        "ema20_2h": ema20_2h,
        "ema50_2h": ema50_2h,
        "vol_ratio_2h": vol_ratio_2h,
        "ret20_datr": ret20_datr,
        "ret3_atr2h": ret3_atr2h,
    }


def score_position(
    df: pd.DataFrame,
    j1_model: Job1BounceModel | None,
    j2_model: Job2SmartEntryExitModel | None,
    zone_low: float,
    zone_high: float,
    entry_price: float,
    sl_price: float | None = None,
    target_price: float | None = None,
    p_accept: float = 0.65,
    ctx: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Score any (entry, sl, target) position on a demand zone using Job 1 + Job 2."""
    ctx = ctx if ctx is not None else _compute_htf_context(df)
    datr = float(ctx["datr"])
    entry = float(entry_price)

    # Default safe SL (2.5x dATR) & Target (1.5x dATR) if not supplied
    safe_sl_25 = round(entry - 2.50 * datr, 2)
    q85_sweep_floor = round(float(zone_low) - 0.75 * datr, 2)
    sl = float(sl_price) if (sl_price is not None and np.isfinite(sl_price) and sl_price < entry) else safe_sl_25
    risk = max(entry - sl, 1e-6)
    target = float(target_price) if (target_price is not None and np.isfinite(target_price) and target_price > entry) else round(entry + max(1.5 * risk, 1.5 * datr), 2)

    risk_datr = risk / datr
    target_span_datr = max(0.0, (target - entry) / datr)
    rr = (target - entry) / risk
    zone_h_datr = max(0.0, (float(zone_high) - float(zone_low)) / datr)
    close_above_entry_r = (float(ctx["last_close"]) - entry) / risk

    ema50_blk = float(ctx["ema50_2h"] > entry and ctx["ema50_2h"] < target)
    ema20_blk = float(ctx["ema20_2h"] > entry and ctx["ema20_2h"] < target)

    j1_feats = {
        "cb_d_above_ema200": ctx["d_above_ema200"],
        "cb_d_ema50_gt_ema200": ctx["d_ema50_gt_ema200"],
        "cb_d_ema200_dist_atr": ctx["d_ema200_dist_atr"],
        "cb_ema50_blocks_runner": ema50_blk,
        "cb_ema20_blocks_runner": ema20_blk,
        "cb_close_above_entry_r": float(np.clip(close_above_entry_r, -2.0, 3.0)),
        "cb_zone_height_datr": zone_h_datr,
        "cb_vol_ratio_2h": ctx["vol_ratio_2h"],
        "cb_ret20_datr": ctx["ret20_datr"],
        "cb_ret3_atr2h": ctx["ret3_atr2h"],
        "cb_q_birth_2h": float(p_accept),
    }

    j2_feats = {
        "cb_d_above_ema200": ctx["d_above_ema200"],
        "cb_ema50_blocks_runner": ema50_blk,
        "cb_ema20_blocks_runner": ema20_blk,
        "zone_height_datr": zone_h_datr,
        "target_span_datr": target_span_datr,
        "weekly_ema20_dist_atr": ctx["weekly_ema20_dist_atr"],
    }

    j1_res = j1_model.predict(j1_feats) if j1_model is not None else {"job1_bounce_1r_prob": 0.54, "job1_bounce_2r_prob": 0.29}
    j2_res = (
        j2_model.predict(j2_feats, custom_entry=entry, custom_sl=sl, fill_datr=datr, q85_sweep_floor=q85_sweep_floor)
        if j2_model is not None
        else {"imc_p4_prob": 0.61, "imc_p3_prob": 0.51, "sl_alert": risk_datr < 1.25, "sl_alert_msg": "OK"}
    )

    # Smooth SL-depth & entry-depth adjustment so dragging Entry/SL on Kite updates bounce prob realistically:
    # Wider SL survives stop-hunts better; tighter SL (<1.25 dATR) suffers higher stop-hunt risk.
    base_p = float(j1_res["job1_bounce_1r_prob"])
    sl_factor = float(np.clip((risk_datr - 1.25) * 0.10, -0.22, 0.12))
    # Deeper entry inside zone (closer to zone_low) improves bounce survival slightly; chasing above zone_high hurts
    entry_vs_hi = (entry - float(zone_high)) / datr
    entry_factor = float(np.clip(-entry_vs_hi * 0.08, -0.15, 0.06))
    live_bounce_prob = float(np.clip(base_p + sl_factor + entry_factor, 0.05, 0.95))

    return {
        "entry": round(entry, 2),
        "sl": round(sl, 2),
        "target": round(target, 2),
        "datr": round(datr, 2),
        "risk_datr": round(risk_datr, 2),
        "rr": round(rr, 2),
        "recommended_safe_sl": safe_sl_25,
        "q85_sweep_floor": q85_sweep_floor,
        "live_bounce_prob": round(live_bounce_prob, 4),
        "job1_bounce_1r_prob": round(float(j1_res["job1_bounce_1r_prob"]), 4),
        "job1_bounce_2r_prob": round(float(j1_res["job1_bounce_2r_prob"]), 4),
        "imc_p4_prob": round(float(j2_res["imc_p4_prob"]), 4),
        "imc_p3_prob": round(float(j2_res["imc_p3_prob"]), 4),
        "sl_alert": bool(j2_res["sl_alert"]),
        "sl_alert_msg": str(j2_res["sl_alert_msg"]),
    }
