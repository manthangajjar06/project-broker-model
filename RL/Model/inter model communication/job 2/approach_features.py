"""Phase 1: Strictly Causal Zone-Birth + Approach-Time (`A5-R`) Feature Builder (Run #5).

Reads ONLY:
  - `bars[: zone_end + 1]` for zone-birth structural features
  - `bars[: t_appr + 1]` for approach-time volatility, crash speed, age & overhead resistance
  - Strictly prior-day / prior-week NIFTY-100 breadth & daily regime observables (`< bar.date`)

CRITICAL ANTI-LEAKAGE CONTRACT:
  - `t_appr` is strictly `< fill_bar` (`bars[t_appr]` is already closed before any fill bar opens).
  - NEVER fits HMM across all years here — HMM parameters are fitted strictly fold-locally
    inside trainers / `export_v2_models.py` (`<= max_train_date`) and forward-filtered only!
  - STRICTLY EXCLUDES `manual_entry`, `manual_stop`, `manual_target`, `ctx_81..84`, `mem_*`,
    raw prices, Stage-1 ML predictions, and all future outcome columns from every feature vector.
"""

from __future__ import annotations

import sys
from pathlib import Path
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

from Model.load import Bar, csv_path, load_bars  # noqa: E402
from Model.snapshot import footprint_summary  # noqa: E402
from anchors_sim import (  # noqa: E402
    MAX_AGE_BARS,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    compute_prior_day_daily_ema_map,
    compute_prior_day_daily_emas,
    find_approach_bar,
    zone_structural_anchors,
)
from quant_ml_utils import build_nifty_regime_obs_df  # noqa: E402
from v3_features import BIRTH_V3_EXTRA, build_htf_market_breadth  # noqa: E402

KEYS = ["symbol", "decided_at", "zone_start", "zone_end"]

SAFE_BIRTH_CTX = (
    [f"ctx_{i}" for i in range(0, 45)]
    + [f"ctx_{i}" for i in range(54, 64)]
    + [f"ctx_{i}" for i in range(69, 81)]
)
SAFE_BIRTH_EXTRA = list(BIRTH_V3_EXTRA)

FORBIDDEN_CAUSAL_COLS = frozenset(
    {
        "ctx_81",
        "ctx_82",
        "ctx_83",
        "ctx_84",
        "mem_complete_stop_share",
        "mem_complete_stop_avg_r",
        "mem_slight_breach_share",
        "mem_slight_breach_avg_r",
        "mem_uoc_touch_share",
        "mem_uoc_touch_avg_r",
        "mem_base_never_touched_share",
        "mem_base_never_touched_avg_r",
        "entry",
        "stop",
        "target",
        "target_safe",
        "target_runner",
        "live_safe_lock_price",
        "manual_entry",
        "manual_stop",
        "manual_target",
        "outcome_label",
        "y_bounce",
        "y_bounce_any",
        "y_bad_entry",
        "y_sweep",
        "y_live_p4_win",
        "y_live_15r",
        "sweep_depth_atr2h",
        "mfe_r",
        "resolved_at",
        "behavior",
        "path_notes",
        "source",
        "split",
        "depth_r",
        "top_touched",
        "top_touch_bar",
        "expired_before_top",
        "expiry_reason",
        "t_appr",
        "manual_sim_win",
        "manual_sim_net_r",
        "outcome_known_year",
        "outcome_bar_index",
        "shap_top_reasons",
        "size_conviction_mult",
        "total_size_mult",
        # Run #5 swing target, payoff, resolution-year, and raw rupee swing level guards
        "y_swing_p4_win",
        "y_swing_runner_win",
        "swing_p4_net_r_25bps",
        "swing_p4_net_r_010r",
        "swing_runner_net_r_25bps",
        "swing_runner_net_r_010r",
        "rl_swing_p4_net_r_25bps",
        "rl_swing_p4_net_r_010r",
        "swing_stop",
        "swing_lock_price",
        "swing_cap_price",
        "swing_runner_target",
        "swing_outcome_known_year",
        "swing_resolve_index",
        "swing_entry_index",
        "swing_dur_bars",
        "swing_cost_r_25bps",
        "swing_size_mult",
        "live_hit_050_sw",
        "live_hit_100_sw",
        "live_hit_150_sw",
        "live_hit_200_sw",
        "live_hit_100_given_050",
        "live_hit_150_given_050",
        "live_hit_200_given_100",
        "live_rev_given_050",
        "live_mfe_pre_stop_r",
        "plan_hit_075_t1",
    }
)


def _num(val) -> float:
    if val is None or val != val:
        return np.nan
    return float(val)


def _safe_div(num: float, den: float) -> float:
    if num != num or den != den or abs(den) <= 1e-12:
        return np.nan
    return float(num / den)


def build_nifty_regime_series(data_dir: Path | None = None) -> pd.DataFrame:
    """Build strictly prior-day NIFTY-100 daily regime observables (`< bar.date`) for fold-local HMM."""
    return build_nifty_regime_obs_df(data_dir=data_dir, rl_root=RL)


def build_nifty_vol_regime(data_dir: Path | None = None) -> dict[str, float]:
    """Strictly prior-day NIFTY-100 median daily ATR% (crash / vol-regime detector)."""
    folder = data_dir or (RL / "data")
    files = sorted(folder.glob("NSE_*_2hour.csv"))
    frames = []
    for path in files:
        df = pd.read_csv(path, usecols=["date", "high", "low", "close"])
        df["date"] = df["date"].astype(str)
        for col in ("high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        d = df.groupby("date", sort=True).agg(high=("high", "max"), low=("low", "min"), close=("close", "last")).reset_index()
        pc = d["close"].shift(1)
        tr = np.maximum(d["high"] - d["low"], np.maximum((d["high"] - pc).abs(), (d["low"] - pc).abs()))
        datr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        d["atr_pct_prev"] = (datr / d["close"].replace(0, np.nan)).shift(1)
        frames.append(d[["date", "atr_pct_prev"]])
    if not frames:
        return {}
    all_d = pd.concat(frames, ignore_index=True)
    agg = all_d.groupby("date", sort=True)["atr_pct_prev"].median().sort_index()
    pct_rank = agg.rolling(60, min_periods=10).apply(lambda x: float(np.mean(x <= x[-1])), raw=True)
    return {str(k): _num(v) for k, v in pct_rank.items()}


def extract_approach_features(
    bars: Sequence[Bar],
    zone_start: int,
    zone_end: int,
    t_appr: int,
    pattern: str,
    leg_out_mode: str,
    p_accept: float,
    prior_near_misses: int,
    htf_breadth_map: dict[str, dict[str, float]],
    vol_regime_map: dict[str, float],
    atr2h_series: np.ndarray | None = None,
    datr_series: np.ndarray | None = None,
    prior_day_ema_map: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Extract strictly causal birth + approach-time (`t_appr`) features (`bars[: t_appr + 1]`)."""
    assert zone_start < zone_end <= t_appr < len(bars), (
        f"Invalid indices: zone_start={zone_start}, zone_end={zone_end}, t_appr={t_appr}, len={len(bars)}"
    )
    visible = bars[: t_appr + 1]
    if atr2h_series is None:
        atr2h_vis = compute_causal_atr2h_series(visible)
    else:
        atr2h_vis = atr2h_series[: t_appr + 1]
    if datr_series is None:
        datr_vis = compute_causal_datr_series(visible, atr2h_vis)
    else:
        datr_vis = datr_series[: t_appr + 1]

    anchors = zone_structural_anchors(
        visible,
        zone_start,
        zone_end,
        pattern,
        leg_out_mode,
        p_accept,
        atr2h=atr2h_vis,
        datr_arr=datr_vis,
    )

    birth_datr = anchors["birth_datr"]
    birth_atr2h = anchors["birth_atr2h"]
    appr_atr2h = float(atr2h_vis[t_appr])
    appr_datr = float(datr_vis[t_appr])

    leg_in = visible[zone_start]
    uoc = visible[zone_start + 1]
    last_zone = visible[zone_end]
    appr_bar = visible[t_appr]

    base_span = max(zone_end - zone_start - 1, 1)
    true_low = anchors["true_zone_low"]
    uoc_body_hi = anchors["uoc_body_hi"]
    uoc_high = anchors["uoc_high"]
    target = anchors["target_anchor"]

    zone_height_datr = _safe_div(uoc_high - true_low, birth_datr)
    body_to_low_datr = _safe_div(uoc_body_hi - true_low, birth_datr)
    uoc_upper_wick_datr = _safe_div(uoc_high - uoc_body_hi, birth_datr)
    uoc_lower_wick_datr = _safe_div(anchors["uoc_body_lo"] - uoc.low, birth_datr)
    uoc_range = max(uoc_high - float(uoc.low), 1e-9)
    uoc_upper_wick_ratio = _safe_div(uoc_high - uoc_body_hi, uoc_range)
    uoc_lower_wick_ratio = _safe_div(anchors["uoc_body_lo"] - float(uoc.low), uoc_range)
    uoc_body_ratio = _safe_div(uoc_body_hi - anchors["uoc_body_lo"], uoc_range)
    uoc_is_green = 1.0 if float(uoc.close) >= float(uoc.open) else 0.0
    target_capped_pct_flag = 1.0 if target > uoc_high * 1.025 else 0.0
    target_span_datr = _safe_div(target - uoc_high, birth_datr)
    target_span_appr_atr = _safe_div(target - uoc_high, appr_atr2h)
    leg_in_range_datr = _safe_div(leg_in.high - leg_in.low, birth_datr)
    leg_out_thrust_datr = _safe_div(last_zone.close - uoc_body_hi, birth_datr)
    swing_low_gap_datr = _safe_div(true_low - anchors["swing_low_5"], birth_datr)
    legacy_vs_true_low_datr = _safe_div(anchors["legacy_struct_low"] - true_low, birth_datr)

    fp_uoc = footprint_summary(uoc)
    fp_last = footprint_summary(last_zone)
    fp_appr = footprint_summary(appr_bar)

    bars_since_zone = int(t_appr - zone_end)
    days_since_zone = float(bars_since_zone / 4.0)
    vol_ratio_2h = _safe_div(appr_atr2h, birth_atr2h)
    vol_ratio_d = _safe_div(appr_datr, birth_datr)
    appr_atr2h_pct = _safe_div(appr_atr2h, appr_bar.close)

    w3 = visible[max(0, t_appr - 3) : t_appr + 1]
    w5 = visible[max(0, t_appr - 5) : t_appr + 1]
    w10 = visible[max(0, t_appr - 10) : t_appr + 1]
    appr_drop_3b_atr = _safe_div(max(b.high for b in w3) - appr_bar.close, appr_atr2h)
    appr_drop_5b_atr = _safe_div(max(b.high for b in w5) - appr_bar.close, appr_atr2h)
    appr_drop_10b_atr = _safe_div(max(b.high for b in w10) - appr_bar.close, appr_atr2h)
    appr_bar_range_atr = _safe_div(appr_bar.high - appr_bar.low, appr_atr2h)
    appr_bar_body_atr = _safe_div(appr_bar.close - appr_bar.open, appr_atr2h)
    appr_close_loc = _safe_div(appr_bar.close - appr_bar.low, max(appr_bar.high - appr_bar.low, 1e-9))
    appr_lower_wick_pct = _safe_div(min(appr_bar.open, appr_bar.close) - appr_bar.low, max(appr_bar.high - appr_bar.low, 1e-9))

    appr_gap_atr = (
        _safe_div(appr_bar.open - visible[t_appr - 1].close, appr_atr2h)
        if t_appr >= 1
        else 0.0
    )

    red_streak = 0
    for k in range(t_appr, max(-1, t_appr - 10), -1):
        if visible[k].close < visible[k].open:
            red_streak += 1
        else:
            break

    vols20 = [float(b.volume) for b in visible[max(0, t_appr - 20) : t_appr] if b.volume > 0]
    appr_vol_ratio = _safe_div(float(appr_bar.volume), float(np.mean(vols20))) if vols20 else 1.0

    if t_appr > zone_end:
        between = visible[zone_end + 1 : t_appr + 1]
        max_high_between = max(float(b.high) for b in between)
        min_low_between = min(float(b.low) for b in between)
    else:
        max_high_between = float(last_zone.high)
        min_low_between = float(last_zone.low)
    excursion_t1_mult = _safe_div(max_high_between - uoc_high, max(target - uoc_high, 1e-6))
    appr_dist_to_entry_atr = _safe_div(appr_bar.close - uoc_high, appr_atr2h)
    appr_low_to_entry_atr = _safe_div(appr_bar.low - uoc_high, appr_atr2h)
    min_between_to_entry_atr = _safe_div(min_low_between - uoc_high, appr_atr2h)

    e20 = appr_bar.ema_20
    e50 = appr_bar.ema_50
    has_e20 = e20 is not None and e20 == e20
    has_e50 = e50 is not None and e50 == e50
    appr_close_vs_ema20_atr = _safe_div(appr_bar.close - float(e20), appr_atr2h) if has_e20 else np.nan
    appr_close_vs_ema50_atr = _safe_div(appr_bar.close - float(e50), appr_atr2h) if has_e50 else np.nan
    appr_ema20_blocks_t1 = 1.0 if (has_e20 and uoc_high < float(e20) < target) else 0.0
    appr_ema50_blocks_t1 = 1.0 if (has_e50 and uoc_high < float(e50) < target) else 0.0
    appr_ema20_slope5 = (
        _safe_div(float(e20) - float(visible[t_appr - 5].ema_20), appr_atr2h)
        if (has_e20 and t_appr >= 5 and visible[t_appr - 5].ema_20 is not None and visible[t_appr - 5].ema_20 == visible[t_appr - 5].ema_20)
        else np.nan
    )

    hb_birth = htf_breadth_map.get(str(last_zone.date), {})
    hb_appr = htf_breadth_map.get(str(appr_bar.date), {})
    vol_reg_appr = vol_regime_map.get(str(appr_bar.date), np.nan)
    vol_reg_birth = vol_regime_map.get(str(last_zone.date), np.nan)
    if prior_day_ema_map is not None:
        pd_ema = prior_day_ema_map.get(str(appr_bar.date), {})
    else:
        pd_ema = compute_prior_day_daily_emas(visible, t_appr)

    return {
        "uoc_body_hi": uoc_body_hi,
        "uoc_body_lo": anchors["uoc_body_lo"],
        "uoc_high": uoc_high,
        "uoc_low": anchors["uoc_low"],
        "body_hi_03d": anchors["body_hi_03d"],
        "top_entry": anchors["top_entry"],
        "zone_mid": anchors["zone_mid"],
        "true_zone_low": true_low,
        "legacy_struct_low": anchors["legacy_struct_low"],
        "near_swing_low": anchors["near_swing_low"],
        "target_anchor": target,
        "birth_datr": birth_datr,
        "birth_atr2h": birth_atr2h,
        "appr_atr2h": appr_atr2h,
        "appr_datr": appr_datr,
        "is_dbr": 1.0 if str(pattern).strip().upper() == "DBR" else 0.0,
        "is_super": 1.0 if "SUPER" in str(leg_out_mode).strip().upper() else 0.0,
        "p_accept": float(p_accept),
        "base_span": float(base_span),
        "has_near_swing": anchors["has_near_swing"],
        "zone_height_datr": zone_height_datr,
        "body_to_low_datr": body_to_low_datr,
        "uoc_upper_wick_datr": uoc_upper_wick_datr,
        "uoc_lower_wick_datr": uoc_lower_wick_datr,
        "uoc_upper_wick_ratio": uoc_upper_wick_ratio,
        "uoc_lower_wick_ratio": uoc_lower_wick_ratio,
        "uoc_body_ratio": uoc_body_ratio,
        "uoc_is_green": uoc_is_green,
        "target_capped_pct_flag": target_capped_pct_flag,
        "target_span_datr": target_span_datr,
        "target_span_appr_atr": target_span_appr_atr,
        "leg_in_range_datr": leg_in_range_datr,
        "leg_out_thrust_datr": leg_out_thrust_datr,
        "swing_low_gap_datr": swing_low_gap_datr,
        "legacy_vs_true_low_datr": legacy_vs_true_low_datr,
        "ep_valid": anchors["ep_valid"],
        "uoc_fp_delta": _num(fp_uoc.delta_over_volume),
        "uoc_fp_abs": _num(fp_uoc.lower_third_buy_share),
        "last_fp_delta": _num(fp_last.delta_over_volume),
        "appr_fp_delta": _num(fp_appr.delta_over_volume),
        "appr_fp_abs": _num(fp_appr.lower_third_buy_share),
        "bars_since_zone": float(bars_since_zone),
        "log_bars_since_zone": float(np.log1p(max(0, bars_since_zone))),
        "days_since_zone": days_since_zone,
        "prior_near_misses": float(prior_near_misses),
        "vol_ratio_2h": vol_ratio_2h,
        "vol_ratio_d": vol_ratio_d,
        "appr_atr2h_pct": appr_atr2h_pct,
        "appr_drop_3b_atr": appr_drop_3b_atr,
        "appr_drop_5b_atr": appr_drop_5b_atr,
        "appr_drop_10b_atr": appr_drop_10b_atr,
        "appr_bar_range_atr": appr_bar_range_atr,
        "appr_bar_body_atr": appr_bar_body_atr,
        "appr_close_loc": appr_close_loc,
        "appr_lower_wick_pct": appr_lower_wick_pct,
        "appr_gap_atr": appr_gap_atr,
        "appr_red_streak": float(red_streak),
        "appr_vol_ratio": appr_vol_ratio,
        "excursion_t1_mult": excursion_t1_mult,
        "appr_dist_to_entry_atr": appr_dist_to_entry_atr,
        "appr_low_to_entry_atr": appr_low_to_entry_atr,
        "min_between_to_entry_atr": min_between_to_entry_atr,
        "appr_close_vs_ema20_atr": appr_close_vs_ema20_atr,
        "appr_close_vs_ema50_atr": appr_close_vs_ema50_atr,
        "appr_ema20_blocks_t1": appr_ema20_blocks_t1,
        "appr_ema50_blocks_t1": appr_ema50_blocks_t1,
        "appr_ema20_slope5": appr_ema20_slope5,
        "mkt_birth_d_ema20": _num(hb_birth.get("mkt_d_above_ema20")),
        "mkt_appr_d_ema20": _num(hb_appr.get("mkt_d_above_ema20")),
        "mkt_appr_d_ema50": _num(hb_appr.get("mkt_d_above_ema50")),
        "mkt_appr_w_ema20": _num(hb_appr.get("mkt_w_above_ema20")),
        "mkt_appr_d_ret5": _num(hb_appr.get("mkt_d_ret5_med")),
        "mkt_appr_breadth_chg5": _num(hb_appr.get("mkt_d_breadth_chg5")),
        "mkt_breadth_delta": _num(hb_appr.get("mkt_d_above_ema20")) - _num(hb_birth.get("mkt_d_above_ema20")),
        "mkt_vol_regime_appr": _num(vol_reg_appr),
        "mkt_vol_regime_delta": _num(vol_reg_appr) - _num(vol_reg_birth),
        "appr_d_above_ema200": _num(pd_ema.get("d_above_ema200")),
        "appr_d_above_ema50": _num(pd_ema.get("d_above_ema50")),
        "appr_d_ema50_gt_ema200": _num(pd_ema.get("d_ema50_gt_ema200")),
        "appr_d_ema200_dist_atr": _num(pd_ema.get("d_ema200_dist_atr")),
    }


def select_a5r_feature_cols(df: pd.DataFrame) -> list[str]:
    """Select strictly causal zone-birth + approach-time feature columns (zero raw prices / leakage)."""
    raw_price_cols = {
        "uoc_body_hi",
        "uoc_body_lo",
        "uoc_high",
        "uoc_low",
        "body_hi_03d",
        "top_entry",
        "zone_mid",
        "true_zone_low",
        "legacy_struct_low",
        "near_swing_low",
        "target_anchor",
        "birth_datr",
        "birth_atr2h",
        "appr_atr2h",
        "appr_datr",
        "symbol",
        "decided_at",
        "zone_start",
        "zone_end",
        "decided_year",
        "pattern",
        "leg_out_mode",
        "appr_date",
        # Keep Stage-1 A5-R feature list bit-identical to Run #5 proven Bad-Entry & CQR heads;
        # prior-day Daily EMA200 flags are used structurally in Mode RL & Stage 2.
        "appr_d_above_ema200",
        "appr_d_above_ema50",
        "appr_d_ema50_gt_ema200",
        "appr_d_ema200_dist_atr",
    }
    cols: list[str] = []
    for c in df.columns:
        if c in FORBIDDEN_CAUSAL_COLS or c in raw_price_cols:
            continue
        if c.startswith(
            (
                "manual_",
                "sim_",
                "a5_",
                "a5r_",
                "v3_",
                "cand_",
                "ep_entry",
                "ep_stop",
                "outcome_known_",
                "cb_",
                "live_p4_",
                "p4_",
                "swing_",
                "rl_swing_",
                "live_hit_",
                "live_rev_",
                "live_mfe_",
                "plan_hit_",
            )
        ):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    bad = [c for c in cols if c in FORBIDDEN_CAUSAL_COLS or c in ("ctx_81", "ctx_82", "ctx_83", "ctx_84")]
    assert not bad, f"FORBIDDEN COLUMNS LEAKED INTO A5-R FEATURES: {bad}"
    return cols


def build_approach_dataset(
    dataset_path: Path | None = None,
    data_dir: Path | None = None,
    max_age_bars: int = MAX_AGE_BARS,
) -> pd.DataFrame:
    """Build full causal approach-time table across all labeled zones (2018-2026)."""
    ds_path = dataset_path or (DEPS / "dataset_labeled.csv")
    ds = pd.read_csv(ds_path)
    ds["symbol"] = ds["symbol"].astype(str).str.upper().str.strip()
    ds["decided_year"] = pd.to_datetime(ds["decided_at"]).dt.year.astype(int)

    htf_breadth = build_htf_market_breadth(data_dir)
    vol_regime = build_nifty_vol_regime(data_dir)

    rows_out: list[dict] = []
    safe_extra_keep = [c for c in (SAFE_BIRTH_CTX + SAFE_BIRTH_EXTRA) if c in ds.columns]

    for sym, grp in ds.groupby("symbol", sort=True):
        path = (data_dir / f"NSE_{sym}_2hour.csv") if data_dir is not None else csv_path(sym)
        if not path.is_file():
            continue
        bars = load_bars(path)
        atr2h = compute_causal_atr2h_series(bars)
        datr = compute_causal_datr_series(bars, atr2h)
        prior_ema_map = compute_prior_day_daily_ema_map(bars)

        for r in grp.itertuples(index=False):
            zs = int(r.zone_start)
            ze = int(r.zone_end)
            if zs < 0 or ze <= zs or ze >= len(bars):
                continue

            pat = str(r.pattern)
            lom = str(r.leg_out_mode)
            p_acc = float(r.p_accept)

            birth_anc = zone_structural_anchors(bars, zs, ze, pat, lom, p_acc, atr2h=atr2h, datr_arr=datr)
            appr_info = find_approach_bar(
                bars,
                ze,
                birth_anc["top_entry"],
                birth_anc["target_anchor"],
                birth_anc["birth_datr"],
                max_age_bars=max_age_bars,
            )
            t_appr = int(appr_info["t_appr"])

            feats = extract_approach_features(
                bars,
                zs,
                ze,
                t_appr,
                pat,
                lom,
                p_acc,
                int(appr_info["prior_near_misses"]),
                htf_breadth,
                vol_regime,
                atr2h_series=atr2h,
                datr_series=datr,
                prior_day_ema_map=prior_ema_map,
            )

            rec: dict = {
                "symbol": sym,
                "decided_at": str(r.decided_at),
                "zone_start": zs,
                "zone_end": ze,
                "decided_year": int(r.decided_year),
                "pattern": pat,
                "leg_out_mode": lom,
                "outcome_label": str(r.outcome_label),
                "y_bad_entry": 1 if str(r.outcome_label).strip().lower() == "bad_entry" else 0,
                "y_bounce_any": int(r.y_bounce_any) if pd.notna(r.y_bounce_any) else 0,
                "manual_entry": float(r.entry) if pd.notna(r.entry) else np.nan,
                "manual_stop": float(r.stop) if pd.notna(r.stop) else np.nan,
                "manual_target": float(r.target) if pd.notna(r.target) else np.nan,
                "t_appr": t_appr,
                "appr_date": str(bars[t_appr].date),
                "top_touched": int(appr_info["top_touched"]),
                "top_touch_bar": int(appr_info["top_touch_bar"]),
                "expired_before_top": int(appr_info["expired_before_top"]),
                "expiry_reason": str(appr_info["expiry_reason"]),
            }
            rec.update(feats)
            for c in safe_extra_keep:
                rec[c] = _num(getattr(r, c))
            rows_out.append(rec)

    return pd.DataFrame(rows_out)


def main() -> int:
    out_path = HERE / "approach_dataset.csv"
    df = build_approach_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} approach rows ({len(select_a5r_feature_cols(df))} causal features) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
