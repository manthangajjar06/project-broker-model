"""V2 Phase A: Strictly Pre-2024 (`2016-2023`) Causal Dataset Expansion & Exit Matrix Builder.

Expands the pre-2024 causal training and evaluation corpus across all 8 years `2016-2023`
(`date < "2024-01-01"`) by replacing `company_age.py`'s 3-year manual-labeling gate with
`Model.higher.HigherBook.allows_decision` (1-year causal warmup + 50-bar EMA warmup).

Hard anti-leakage & isolation guarantees:
  - Strict `< "2024-01-01"` date fence on every 2h bar list, breadth map, vol regime map,
    zone discovery clock, approach bar, touch bar, and forward exit simulation.
  - Explicit upstream `id(bars)` cache clearing (`_TR_ATR_CACHE`, `_DAILY_ATR_CACHE`,
    `_SERIES_CACHE`) before each symbol and around every truncated prefix slice.
  - Zero manual prices, zero `v3_oof_scores.csv`, zero `*holdout*` files ever read.
  - Left-joins ONLY pre-touch `a5r_p_bad`, `a5r_skip_pred`, `a5r_p_sweep`,
    `a5r_q75_sweep_atr`, `a5r_q85_sweep_atr`, `a5r_q90_sweep_atr` from `a5r_oof_scores.csv`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime
import inspect
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_paths import (  # noqa: E402
    COMPOSITE_KEY_COLS,
    DATA_DIR,
    IMC_DIR,
    JOB2_DIR,
    ensure_sys_paths,
)

ensure_sys_paths()

from Model.clock import known_clock  # noqa: E402
import Model.higher as _model_higher  # noqa: E402
from Model.higher import HigherBook, build_series  # noqa: E402
from Model.load import Bar, load_bars  # noqa: E402
from Model.predict import load_frozen_model  # noqa: E402
import Model.score as _model_score  # noqa: E402
from Model.score import accepted_zones, score_zones  # noqa: E402
from anchors_sim import (  # noqa: E402
    MAX_AGE_BARS,
    STOP_ATR_K_GRID,
    build_candidate_plan,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    compute_prior_day_daily_ema_map,
    find_approach_bar,
    simulate_causal_plan,
    zone_structural_anchors,
)
from approach_features import extract_approach_features  # noqa: E402
from quant_ml_utils import compute_portfolio_stats  # noqa: E402
from train_causal_bounce import (  # noqa: E402
    CARRY_APPROACH_COLS,
    extract_causal_return_features,
)
from v2_decoupled_simulators import (  # noqa: E402
    simulate_p3_decoupled,
    simulate_p3_swing_runner,
    simulate_p4_decoupled,
    simulate_p4_swing_safe,
    simulate_swing_mode_l2,
    summarize_mode_l2_metrics,
)
from v2_validation_utils import (  # noqa: E402
    CombinatorialPurgedCV,
    compute_icc_uniqueness_weights,
)

# ---------------------------------------------------------------------------
# Canonical Constants & Defaults
# ---------------------------------------------------------------------------

PRE_2024_CUTOFF: str = "2024-01-01"
ALL_PRE2024_YEARS: tuple[int, ...] = (2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023)
UNTAPPED_YEARS: tuple[int, ...] = (2016, 2017, 2018)
LEGACY_OOF_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023)

CHASE_MAX_R: float = 0.65
PRIOR_VISIT_LOOKBACK_BARS: int = 600

# Locked Run #6 Stage-1 `struct_adaptive` rule parameters
STRUCT_ADAPTIVE_BASE_K: float = 0.65
STRUCT_ADAPTIVE_VOL_SLOPE: float = 0.25
STRUCT_ADAPTIVE_WICK_CUT: float = 99.0

A5R_PRE_TOUCH_JOIN_COLS: tuple[str, ...] = (
    "a5r_p_bad",
    "a5r_skip_pred",
    "a5r_p_sweep",
    "a5r_q75_sweep_atr",
    "a5r_q85_sweep_atr",
    "a5r_q90_sweep_atr",
)

CARRY_APPROACH_NON_A5R_COLS: tuple[str, ...] = tuple(
    c for c in CARRY_APPROACH_COLS if not str(c).startswith("a5r_")
)

EXTRA_APPROACH_CONTEXT_COLS: tuple[str, ...] = (
    "ep_valid",
    "appr_low_to_entry_atr",
    "min_between_to_entry_atr",
    "appr_atr2h",
    "appr_datr",
    "birth_atr2h",
    "near_swing_low",
    "target_anchor",
    "uoc_body_lo",
)

BIRTH_EXTRA_COLS: tuple[str, ...] = (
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
)

DEFAULT_OUTPUT_PATH: Path = IMC_DIR / "v2_causal_pre2024.csv"
DEFAULT_REPORT_PATH: Path = IMC_DIR / "v2_phase_a_report.txt"


# ---------------------------------------------------------------------------
# Numeric, Path & Cache Hygiene Helpers
# ---------------------------------------------------------------------------


def _num(val: Any) -> float:
    """Coerce `val` to finite float or `np.nan`."""
    if val is None:
        return float("nan")
    try:
        if pd.isna(val):
            return float("nan")
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if np.isfinite(fv) else float("nan")


def _bar_year(bars: Sequence[Bar], idx: int) -> int:
    if len(bars) == 0:
        return 9999
    safe_i = max(0, min(int(idx), len(bars) - 1))
    return int(str(bars[safe_i].date)[:4])


def _symbol_from_csv_path(csv_p: Path) -> str:
    """Extract canonical uppercase symbol from `NSE_{SYM}_2hour.csv`."""
    name = csv_p.name
    if not (name.startswith("NSE_") and name.lower().endswith("_2hour.csv")):
        raise ValueError(f"Unexpected 2h CSV filename format: {name!r}")
    sym = name[4:-10].strip().upper()
    if not sym:
        raise ValueError(f"Empty symbol parsed from CSV filename: {name!r}")
    return sym


def _assert_not_holdout_path(path: Path) -> None:
    if "holdout" in path.name.lower():
        raise RuntimeError(f"Holdout file access is strictly prohibited in Phase A: {path}")


def _assert_unique_keys(df: pd.DataFrame, label: str) -> None:
    if len(df) == 0:
        return
    dups = int(df.duplicated(subset=COMPOSITE_KEY_COLS).sum())
    if dups != 0:
        raise AssertionError(
            f"Duplicate composite keys found in {label}: {dups} duplicates on {COMPOSITE_KEY_COLS}"
        )


def clear_upstream_id_caches() -> None:
    """Clear upstream caches keyed by `id(bars)` to prevent slice memory-address aliasing."""
    _model_score._TR_ATR_CACHE.clear()
    _model_score._DAILY_ATR_CACHE.clear()
    _model_higher._SERIES_CACHE.clear()


# ---------------------------------------------------------------------------
# 1. Strict `< 2024-01-01` Market Breadth & Volatility Regime Builders
# ---------------------------------------------------------------------------


def build_pre2024_market_breadth(
    data_dir: Path = DATA_DIR,
) -> dict[tuple[str, str], dict[str, float]]:
    """Compute cross-sectional NIFTY-100 2h breadth strictly on `date < "2024-01-01"`.

    Applies the exact formula from `v2_features.build_market_breadth` after immediately
    filtering every symbol CSV to `< PRE_2024_CUTOFF` so zero `2024+` bars ever enter RAM.
    """
    folder = Path(data_dir) if data_dir is not None else DATA_DIR
    files = sorted(folder.glob("NSE_*_2hour.csv"))
    frames: list[pd.DataFrame] = []
    usecols = ["date", "time", "close", "volume", "atr_14", "avg_volume_14d", "ema_20", "ema_50"]

    for path in files:
        df = pd.read_csv(path, usecols=usecols)
        df["date"] = df["date"].astype(str)
        df = df[df["date"] < PRE_2024_CUTOFF].reset_index(drop=True)
        if df.empty:
            continue
        assert str(df["date"].max()) < PRE_2024_CUTOFF

        close = pd.to_numeric(df["close"], errors="coerce")
        atr = pd.to_numeric(df["atr_14"], errors="coerce").replace(0, np.nan)
        ema20 = pd.to_numeric(df["ema_20"], errors="coerce")
        ema50 = pd.to_numeric(df["ema_50"], errors="coerce")
        vol = pd.to_numeric(df["volume"], errors="coerce")
        avg_vol = pd.to_numeric(df["avg_volume_14d"], errors="coerce").replace(0, np.nan)

        part = pd.DataFrame(
            {
                "date": df["date"],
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

    if not frames:
        return {}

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
        d_str = str(d)
        assert d_str < PRE_2024_CUTOFF, f"Post-2023 date leaked into breadth_2h: {d_str}"
        breadth[(d_str, str(t))] = {
            "mkt_above_ema20": _num(row["mkt_above_ema20"]),
            "mkt_above_ema50": _num(row["mkt_above_ema50"]),
            "mkt_ret1_atr_med": _num(row["mkt_ret1_atr_med"]),
            "mkt_ret4_atr_med": _num(row["mkt_ret4_atr_med"]),
            "mkt_ret20_atr_med": _num(row["mkt_ret20_atr_med"]),
            "mkt_vol_rel_med": _num(row["mkt_vol_rel_med"]),
        }
    return breadth


def build_pre2024_htf_market_breadth(
    data_dir: Path = DATA_DIR,
) -> dict[str, dict[str, float]]:
    """Compute strictly-prior-day Daily & Weekly NIFTY-100 breadth on `date < "2024-01-01"`.

    Applies the exact formula from `v3_features.build_htf_market_breadth` after immediately
    filtering every symbol CSV to `< PRE_2024_CUTOFF`.
    """
    folder = Path(data_dir) if data_dir is not None else DATA_DIR
    files = sorted(folder.glob("NSE_*_2hour.csv"))
    daily_frames: list[pd.DataFrame] = []
    usecols = ["date", "high", "low", "close"]

    for path in files:
        df = pd.read_csv(path, usecols=usecols)
        df["date"] = df["date"].astype(str)
        df = df[df["date"] < PRE_2024_CUTOFF].reset_index(drop=True)
        if df.empty:
            continue
        assert str(df["date"].max()) < PRE_2024_CUTOFF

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

        part = pd.DataFrame(
            {
                "date": d["date"],
                "d_above_ema20": np.where(
                    ema20.shift(1).notna(),
                    (d["close"].shift(1) > ema20.shift(1)).astype(float),
                    np.nan,
                ),
                "d_above_ema50": np.where(
                    ema50.shift(1).notna(),
                    (d["close"].shift(1) > ema50.shift(1)).astype(float),
                    np.nan,
                ),
                "d_ret5_atr": (d["close"].shift(1) - d["close"].shift(6)) / datr.shift(1),
                "w_above_ema20": d["w_above_ema20_prev"],
            }
        )
        daily_frames.append(part)

    if not daily_frames:
        return {}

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
        d_str = str(date_str)
        assert d_str < PRE_2024_CUTOFF, f"Post-2023 date leaked into htf_breadth: {d_str}"
        out[d_str] = {
            "mkt_d_above_ema20": _num(row["mkt_d_above_ema20"]),
            "mkt_d_above_ema50": _num(row["mkt_d_above_ema50"]),
            "mkt_d_ret5_med": _num(row["mkt_d_ret5_med"]),
            "mkt_d_breadth_chg5": _num(row["mkt_d_breadth_chg5"]),
            "mkt_w_above_ema20": _num(row["mkt_w_above_ema20"]),
        }
    return out


def build_pre2024_nifty_vol_regime(
    data_dir: Path = DATA_DIR,
) -> dict[str, float]:
    """Compute strictly prior-day NIFTY-100 median daily ATR% rank on `date < "2024-01-01"`.

    Applies the exact formula from `approach_features.build_nifty_vol_regime` after immediately
    filtering every symbol CSV to `< PRE_2024_CUTOFF`.
    """
    folder = Path(data_dir) if data_dir is not None else DATA_DIR
    files = sorted(folder.glob("NSE_*_2hour.csv"))
    frames: list[pd.DataFrame] = []

    for path in files:
        df = pd.read_csv(path, usecols=["date", "high", "low", "close"])
        df["date"] = df["date"].astype(str)
        df = df[df["date"] < PRE_2024_CUTOFF].reset_index(drop=True)
        if df.empty:
            continue
        assert str(df["date"].max()) < PRE_2024_CUTOFF

        for col in ("high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        d = (
            df.groupby("date", sort=True)
            .agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
            .reset_index()
        )
        pc = d["close"].shift(1)
        tr = np.maximum(
            d["high"] - d["low"],
            np.maximum((d["high"] - pc).abs(), (d["low"] - pc).abs()),
        )
        datr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        d["atr_pct_prev"] = (datr / d["close"].replace(0, np.nan)).shift(1)
        frames.append(d[["date", "atr_pct_prev"]])

    if not frames:
        return {}

    all_d = pd.concat(frames, ignore_index=True)
    agg = all_d.groupby("date", sort=True)["atr_pct_prev"].median().sort_index()
    pct_rank = agg.rolling(60, min_periods=10).apply(
        lambda x: float(np.mean(x <= x[-1])),
        raw=True,
    )
    out: dict[str, float] = {}
    for k, v in pct_rank.items():
        d_str = str(k)
        assert d_str < PRE_2024_CUTOFF, f"Post-2023 date leaked into vol_regime: {d_str}"
        out[d_str] = _num(v)
    return out


# ---------------------------------------------------------------------------
# 2. Causal Birth-Time HTF & Prior-Visit Extra Features
# ---------------------------------------------------------------------------


def compute_causal_birth_extra_features(
    bars: Sequence[Bar],
    zone_start: int,
    zone_end: int,
    clock: datetime,
) -> dict[str, float]:
    """Compute strictly causal birth-time HTF & prior-visit features from `bars[: zone_end + 1]`.

    Reads ONLY `visible = bars[: zone_end + 1]` and completed HTF period bars (`not pb.partial`),
    producing identical causal definitions across `2016-2018` and `2019-2023`.
    Clears `Model.higher._SERIES_CACHE` before and after `build_series` so `id(visible)` can
    never alias freed prefix slices across zones or symbols.
    """
    if zone_start < 0 or zone_end <= zone_start or zone_end >= len(bars):
        raise ValueError(
            f"Invalid zone indices: zone_start={zone_start}, zone_end={zone_end}, len={len(bars)}"
        )

    out: dict[str, float] = {col: float("nan") for col in BIRTH_EXTRA_COLS}
    visible = list(bars[: zone_end + 1])
    zb = visible[zone_end]

    # 1. Trailing 100-bar 2h ATR percentile rank
    cur_atr = zb.atr_14
    if cur_atr is not None and cur_atr == cur_atr and cur_atr > 0:
        cur_atr_f = float(cur_atr)
        win100 = [
            float(b.atr_14)
            for b in visible[max(0, zone_end - 99) : zone_end + 1]
            if b.atr_14 is not None and b.atr_14 == b.atr_14 and b.atr_14 > 0
        ]
        if win100:
            out["atr_pctile_100"] = float(np.mean([x <= cur_atr_f for x in win100]))

    # 2. Zone-end volume vs trailing 14d average volume
    avg_vol = zb.avg_volume_14d
    if (
        avg_vol is not None
        and avg_vol == avg_vol
        and avg_vol > 0
        and zb.volume is not None
        and zb.volume == zb.volume
    ):
        out["volume_vs_avg"] = float(zb.volume) / float(avg_vol)

    # 3. Prior visits to base [base.low, base.high] strictly in [max(0, zone_start - 600), zone_start - 1]
    base = visible[zone_start + 1]
    base_lo = float(base.low)
    base_hi = float(base.high)
    scan_start = max(0, int(zone_start) - PRIOR_VISIT_LOOKBACK_BARS)
    hits = [
        k
        for k in range(scan_start, int(zone_start))
        if float(visible[k].low) <= base_hi and float(visible[k].high) >= base_lo
    ]
    out["n_visits"] = float(len(hits))
    if hits:
        gap = float(int(zone_start) - hits[-1])
        out["bars_since_visit"] = gap
        out["bars_since_touch"] = gap

    # 4. Completed prior HTF snapshots (daily, weekly, monthly)
    _model_higher._SERIES_CACHE.clear()
    try:
        for tf in ("daily", "weekly", "monthly"):
            series = build_series(visible, tf, clock)
            completed = [pb for pb in series if not pb.partial]
            if not completed:
                continue
            last = completed[-1]
            tail20 = completed[-20:]

            last_close = float(last.close)
            atr_ok = last.atr is not None and last.atr == last.atr and float(last.atr) > 0.0
            e20_ok = last.ema_20 is not None and last.ema_20 == last.ema_20
            e50_ok = last.ema_50 is not None and last.ema_50 == last.ema_50

            if atr_ok and last_close > 0.0:
                out[f"{tf}_atr_pct"] = 100.0 * float(last.atr) / last_close
            if e20_ok:
                out[f"{tf}_ema20_above"] = 1.0 if last_close > float(last.ema_20) else 0.0
            if e20_ok and atr_ok:
                out[f"{tf}_ema20_dist_atr"] = (last_close - float(last.ema_20)) / float(last.atr)
            if e50_ok and atr_ok:
                out[f"{tf}_ema50_dist_atr"] = (last_close - float(last.ema_50)) / float(last.atr)
            if tail20 and atr_ok:
                max_hi = max(float(p.high) for p in tail20)
                min_lo = min(float(p.low) for p in tail20)
                out[f"{tf}_swing_high_atr"] = (max_hi - last_close) / float(last.atr)
                out[f"{tf}_swing_low_atr"] = (last_close - min_lo) / float(last.atr)
    finally:
        _model_higher._SERIES_CACHE.clear()

    return out


# ---------------------------------------------------------------------------
# 3. Stage-1 `struct_adaptive` Rule & Simulation Matrix Extraction
# ---------------------------------------------------------------------------


def select_struct_adaptive_mode_and_k(appr_feats: Mapping[str, Any]) -> tuple[str, float]:
    """Apply exact Run #6 `struct_adaptive` rule (`base_k=0.65, vol_slope=0.25, wick_cut=99.0`)."""
    k_grid = np.asarray(STOP_ATR_K_GRID, dtype=float)
    raw_wk = _num(appr_feats.get("uoc_upper_wick_datr", 0.0))
    raw_vr = _num(appr_feats.get("vol_ratio_2h", 1.0))
    wk_v = raw_wk if np.isfinite(raw_wk) else 0.0
    vr_v = raw_vr if np.isfinite(raw_vr) else 1.0

    em = "uoc_high" if wk_v <= STRUCT_ADAPTIVE_WICK_CUT else "uoc_wick_mid"
    k_tgt = float(
        np.clip(
            STRUCT_ADAPTIVE_BASE_K + STRUCT_ADAPTIVE_VOL_SLOPE * max(0.0, vr_v - 1.0),
            0.55,
            1.00,
        )
    )
    k_snap = float(k_grid[int(np.argmin(np.abs(k_grid - k_tgt)))])
    return em, k_snap


def _blocked_simulation_matrix_columns(ref_year: int) -> dict[str, Any]:
    """Return canonical blocked columns when `same_bar != 0 or close_le_stop != 0`."""
    blocked = "blocked_same_bar_or_close_le_stop"
    cols: dict[str, Any] = {
        # p4_25 (`wide`)
        "filled_wide": 0,
        "status_wide": blocked,
        "r25_wide": float("nan"),
        "r10_wide": float("nan"),
        "gross_r_wide": float("nan"),
        "win_wide": float("nan"),
        "y_win_010r_wide": float("nan"),
        "dur_bars_wide": 0,
        "exit_reason_wide": blocked,
        "risk_pct_wide": float("nan"),
        "cost_r_25bps_wide": float("nan"),
        "stop_price_wide": float("nan"),
        "live_entry_wide": float("nan"),
        "entry_time": "",
        "resolve_time": "",
        "outcome_known_year_wide": int(ref_year),
        # p4_15
        "filled_p4_15": 0,
        "r25_p4_15": float("nan"),
        "r10_p4_15": float("nan"),
        "gross_r_p4_15": float("nan"),
        "dur_bars_p4_15": 0,
        "exit_reason_p4_15": blocked,
        "risk_pct_p4_15": float("nan"),
        # p3_20
        "filled_p3_20": 0,
        "r25_p3_20": float("nan"),
        "r10_p3_20": float("nan"),
        "gross_r_p3_20": float("nan"),
        "win_p3_20": float("nan"),
        "dur_bars_p3_20": 0,
        "exit_reason_p3_20": blocked,
        "risk_pct_p3_20": float("nan"),
        "outcome_known_year_p3_20": int(ref_year),
        # p3_25
        "filled_p3_25": 0,
        "r25_p3_25": float("nan"),
        "r10_p3_25": float("nan"),
        "gross_r_p3_25": float("nan"),
        "win_p3_25": float("nan"),
        "dur_bars_p3_25": 0,
        "exit_reason_p3_25": blocked,
        "risk_pct_p3_25": float("nan"),
        "outcome_known_year_p3_25": int(ref_year),
    }

    for tag in ("15", "20", "25"):
        cols[f"filled_p4_dec_{tag}"] = 0
        cols[f"r25_p4_dec_{tag}"] = float("nan")
        cols[f"r10_p4_dec_{tag}"] = float("nan")
        cols[f"gross_r_p4_dec_{tag}"] = float("nan")
        cols[f"dur_bars_p4_dec_{tag}"] = 0
        cols[f"exit_reason_p4_dec_{tag}"] = blocked
        cols[f"risk_pct_p4_dec_{tag}"] = float("nan")

    for name in ("p3_dec_fix_15", "p3_dec_fix_20", "p3_dec_trail_20"):
        cols[f"filled_{name}"] = 0
        cols[f"r25_{name}"] = float("nan")
        cols[f"r10_{name}"] = float("nan")
        cols[f"gross_r_{name}"] = float("nan")
        cols[f"dur_bars_{name}"] = 0
        cols[f"exit_reason_{name}"] = blocked
        cols[f"risk_pct_{name}"] = float("nan")

    for l2_tag in ("p3_fix_15", "p3_trail_20"):
        cols[f"filled_l2_{l2_tag}"] = 0
        cols[f"status_l2_{l2_tag}"] = blocked
        cols[f"l2_entry_status_{l2_tag}"] = blocked
        cols[f"l2_wait_bars_{l2_tag}"] = 0
        cols[f"r25_l2_{l2_tag}"] = float("nan")
        cols[f"r10_l2_{l2_tag}"] = float("nan")
        cols[f"gross_r_l2_{l2_tag}"] = float("nan")
        cols[f"dur_bars_l2_{l2_tag}"] = 0
        cols[f"exit_reason_l2_{l2_tag}"] = blocked

    return cols


def _run_clean_touch_simulation_matrix(
    bars: Sequence[Bar],
    fill_idx: int,
    uoc_high: float,
    a5r_stop: float,
    true_zone_low: float,
    fill_datr: float,
) -> dict[str, Any]:
    """Run the full decoupled & Mode L2 simulation matrix on a clean touch (`same_bar==0 & close_le_stop==0`)."""
    p4_25 = simulate_p4_swing_safe(
        bars=bars,
        fill_at=fill_idx,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        sl_datr_k=2.50,
        lock_r=0.50,
        trail_r=0.75,
        cap_r=3.00,
    )
    p4_15 = simulate_p4_swing_safe(
        bars=bars,
        fill_at=fill_idx,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        sl_datr_k=1.50,
        lock_r=0.50,
        trail_r=0.75,
        cap_r=3.00,
    )
    p3_20 = simulate_p3_swing_runner(
        bars=bars,
        fill_at=fill_idx,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        sl_datr_k=2.00,
        tp_r=1.50,
    )
    p3_25 = simulate_p3_swing_runner(
        bars=bars,
        fill_at=fill_idx,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        fill_datr=fill_datr,
        sl_datr_k=2.50,
        tp_r=1.50,
    )

    cols: dict[str, Any] = {
        # p4_25 (`wide`)
        "filled_wide": int(p4_25["filled"]),
        "status_wide": str(p4_25["status"]),
        "r25_wide": _num(p4_25["net_r_25bps"]),
        "r10_wide": _num(p4_25["net_r_010r"]),
        "gross_r_wide": _num(p4_25["gross_r"]),
        "win_wide": _num(p4_25["y_win_25bps"]),
        "y_win_010r_wide": _num(p4_25["y_win_010r"]),
        "dur_bars_wide": int(p4_25["dur_bars"]),
        "exit_reason_wide": str(p4_25["exit_reason"]),
        "risk_pct_wide": _num(p4_25["risk_pct"]),
        "cost_r_25bps_wide": _num(p4_25["cost_r_25bps"]),
        "stop_price_wide": _num(p4_25["stop_price"]),
        "live_entry_wide": _num(p4_25["live_entry"]),
        "entry_time": str(p4_25["entry_time"]),
        "resolve_time": str(p4_25["resolve_time"]),
        "outcome_known_year_wide": int(p4_25["outcome_known_year"]),
        # p4_15
        "filled_p4_15": int(p4_15["filled"]),
        "r25_p4_15": _num(p4_15["net_r_25bps"]),
        "r10_p4_15": _num(p4_15["net_r_010r"]),
        "gross_r_p4_15": _num(p4_15["gross_r"]),
        "dur_bars_p4_15": int(p4_15["dur_bars"]),
        "exit_reason_p4_15": str(p4_15["exit_reason"]),
        "risk_pct_p4_15": _num(p4_15["risk_pct"]),
        # p3_20
        "filled_p3_20": int(p3_20["filled"]),
        "r25_p3_20": _num(p3_20["net_r_25bps"]),
        "r10_p3_20": _num(p3_20["net_r_010r"]),
        "gross_r_p3_20": _num(p3_20["gross_r"]),
        "win_p3_20": _num(p3_20["y_win_25bps"]),
        "dur_bars_p3_20": int(p3_20["dur_bars"]),
        "exit_reason_p3_20": str(p3_20["exit_reason"]),
        "risk_pct_p3_20": _num(p3_20["risk_pct"]),
        "outcome_known_year_p3_20": int(p3_20["outcome_known_year"]),
        # p3_25
        "filled_p3_25": int(p3_25["filled"]),
        "r25_p3_25": _num(p3_25["net_r_25bps"]),
        "r10_p3_25": _num(p3_25["net_r_010r"]),
        "gross_r_p3_25": _num(p3_25["gross_r"]),
        "win_p3_25": _num(p3_25["y_win_25bps"]),
        "dur_bars_p3_25": int(p3_25["dur_bars"]),
        "exit_reason_p3_25": str(p3_25["exit_reason"]),
        "risk_pct_p3_25": _num(p3_25["risk_pct"]),
        "outcome_known_year_p3_25": int(p3_25["outcome_known_year"]),
    }

    for tag, sl_k in (("15", 1.50), ("20", 2.00), ("25", 2.50)):
        sim_p4_dec = simulate_p4_decoupled(
            bars=bars,
            fill_at=fill_idx,
            a5r_stop=a5r_stop,
            true_zone_low=true_zone_low,
            fill_datr=fill_datr,
            sl_datr_k=sl_k,
        )
        cols[f"filled_p4_dec_{tag}"] = int(sim_p4_dec["filled"])
        cols[f"r25_p4_dec_{tag}"] = _num(sim_p4_dec["net_r_25bps"])
        cols[f"r10_p4_dec_{tag}"] = _num(sim_p4_dec["net_r_010r"])
        cols[f"gross_r_p4_dec_{tag}"] = _num(sim_p4_dec["gross_r"])
        cols[f"dur_bars_p4_dec_{tag}"] = int(sim_p4_dec["dur_bars"])
        cols[f"exit_reason_p4_dec_{tag}"] = str(sim_p4_dec["exit_reason"])
        cols[f"risk_pct_p4_dec_{tag}"] = _num(sim_p4_dec["risk_pct"])

    p3_dec_specs: tuple[tuple[str, dict[str, Any]], ...] = (
        ("p3_dec_fix_15", {"sl_datr_k": 1.50, "mode": "fixed_tp", "tp_datr": 3.75}),
        ("p3_dec_fix_20", {"sl_datr_k": 2.00, "mode": "fixed_tp", "tp_datr": 3.75}),
        (
            "p3_dec_trail_20",
            {"sl_datr_k": 2.00, "mode": "trail", "arm_datr": 1.75, "trail_datr": 1.50},
        ),
    )
    for name, kwargs in p3_dec_specs:
        sim_p3_dec = simulate_p3_decoupled(
            bars=bars,
            fill_at=fill_idx,
            a5r_stop=a5r_stop,
            true_zone_low=true_zone_low,
            fill_datr=fill_datr,
            **kwargs,
        )
        cols[f"filled_{name}"] = int(sim_p3_dec["filled"])
        cols[f"r25_{name}"] = _num(sim_p3_dec["net_r_25bps"])
        cols[f"r10_{name}"] = _num(sim_p3_dec["net_r_010r"])
        cols[f"gross_r_{name}"] = _num(sim_p3_dec["gross_r"])
        cols[f"dur_bars_{name}"] = int(sim_p3_dec["dur_bars"])
        cols[f"exit_reason_{name}"] = str(sim_p3_dec["exit_reason"])
        cols[f"risk_pct_{name}"] = _num(sim_p3_dec["risk_pct"])

    l2_specs: tuple[tuple[str, dict[str, Any]], ...] = (
        (
            "p3_fix_15",
            {"sl_datr_k": 1.50, "exit_kind": "p3_decoupled_fixed", "tp_datr": 3.75},
        ),
        (
            "p3_trail_20",
            {
                "sl_datr_k": 2.00,
                "exit_kind": "p3_decoupled_trail",
                "arm_datr": 1.75,
                "trail_datr": 1.50,
            },
        ),
    )
    for l2_tag, kwargs in l2_specs:
        sim_l2 = simulate_swing_mode_l2(
            bars=bars,
            fill_at=fill_idx,
            uoc_high=uoc_high,
            a5r_stop=a5r_stop,
            true_zone_low=true_zone_low,
            fill_datr=fill_datr,
            **kwargs,
        )
        cols[f"filled_l2_{l2_tag}"] = int(sim_l2["filled"])
        cols[f"status_l2_{l2_tag}"] = str(sim_l2["status"])
        cols[f"l2_entry_status_{l2_tag}"] = str(sim_l2["l2_entry_status"])
        cols[f"l2_wait_bars_{l2_tag}"] = int(sim_l2["l2_wait_bars"])
        cols[f"r25_l2_{l2_tag}"] = _num(sim_l2["net_r_25bps"])
        cols[f"r10_l2_{l2_tag}"] = _num(sim_l2["net_r_010r"])
        cols[f"gross_r_l2_{l2_tag}"] = _num(sim_l2["gross_r"])
        cols[f"dur_bars_l2_{l2_tag}"] = int(sim_l2["dur_bars"])
        cols[f"exit_reason_l2_{l2_tag}"] = str(sim_l2["exit_reason"])

    return cols


# ---------------------------------------------------------------------------
# 4. Left-Join of Pre-Touch `a5r_oof_scores.csv` & Structural Tiers
# ---------------------------------------------------------------------------


def _left_join_pre_touch_a5r_oof(df: pd.DataFrame, job2_dir: Path = JOB2_DIR) -> pd.DataFrame:
    """Left-join ONLY the 6 pre-touch Stage-1 OOF scores from `a5r_oof_scores.csv`.

    Zero manual prices or outcome columns are read from disk (`usecols` restricted).
    Sets `in_job2_oof = 1` where matched else `0`, and `a5r_skip_pred = 0` where missing.
    """
    a5r_path = Path(job2_dir) / "a5r_oof_scores.csv"
    _assert_not_holdout_path(a5r_path)
    if not a5r_path.is_file():
        raise FileNotFoundError(f"Required Stage-1 OOF CSV missing: {a5r_path}")

    usecols = list(COMPOSITE_KEY_COLS) + list(A5R_PRE_TOUCH_JOIN_COLS)
    a5r_sub = pd.read_csv(a5r_path, usecols=usecols)
    a5r_sub["symbol"] = a5r_sub["symbol"].astype(str).str.strip().str.upper()
    a5r_sub["decided_at"] = a5r_sub["decided_at"].astype(str)
    a5r_sub = a5r_sub[a5r_sub["decided_at"] < PRE_2024_CUTOFF].copy()
    a5r_sub["zone_start"] = pd.to_numeric(a5r_sub["zone_start"], errors="coerce").astype(int)
    a5r_sub["zone_end"] = pd.to_numeric(a5r_sub["zone_end"], errors="coerce").astype(int)
    _assert_unique_keys(a5r_sub, "a5r_oof_scores.csv (pre-touch subset)")

    if len(df) == 0:
        out_empty = df.copy()
        for col in A5R_PRE_TOUCH_JOIN_COLS:
            out_empty[col] = pd.Series(dtype=int if col == "a5r_skip_pred" else float)
        out_empty["in_job2_oof"] = pd.Series(dtype=int)
        return out_empty

    a5r_sub["_in_a5r_oof"] = 1
    merged = df.merge(
        a5r_sub,
        on=COMPOSITE_KEY_COLS,
        how="left",
        validate="one_to_one",
    )
    merged["in_job2_oof"] = merged["_in_a5r_oof"].fillna(0).astype(int)
    merged = merged.drop(columns=["_in_a5r_oof"])
    merged["a5r_skip_pred"] = (
        pd.to_numeric(merged["a5r_skip_pred"], errors="coerce").fillna(0).astype(int)
    )
    return merged


def _attach_actionable_and_struct_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """Attach `is_clean_touch`, `is_no_chase`, `is_actionable_l1`, `struct_tier`, `is_std_or_aplus`, and `swing_outcome_known_year`."""
    out = df.copy()
    if len(out) == 0:
        for col in (
            "is_clean_touch",
            "is_no_chase",
            "is_actionable_l1",
            "is_std_or_aplus",
            "swing_outcome_known_year",
        ):
            out[col] = pd.Series(dtype=int)
        out["struct_tier"] = pd.Series(dtype=str)
        return out

    same_bar = pd.to_numeric(out["same_bar"], errors="coerce").fillna(1).astype(int)
    close_le_stop = pd.to_numeric(out["close_le_stop"], errors="coerce").fillna(1).astype(int)
    skip_pred = pd.to_numeric(out["a5r_skip_pred"], errors="coerce").fillna(0).astype(int)
    chase = pd.to_numeric(out["cb_close_above_entry_r"], errors="coerce").to_numpy(dtype=float)

    clean_mask = (same_bar.to_numpy(dtype=int) == 0) & (close_le_stop.to_numpy(dtype=int) == 0)
    no_chase_mask = np.isfinite(chase) & (chase <= CHASE_MAX_R)
    actionable_mask = clean_mask & no_chase_mask & (skip_pred.to_numpy(dtype=int) == 0)

    d200 = pd.to_numeric(out["cb_d_above_ema200"], errors="coerce").to_numpy(dtype=float)
    e50_blk = pd.to_numeric(out["cb_ema50_blocks_runner"], errors="coerce").to_numpy(dtype=float)
    e20_blk = pd.to_numeric(out["cb_ema20_blocks_runner"], errors="coerce").to_numpy(dtype=float)

    above_200 = np.isfinite(d200) & (d200 == 1.0)
    clear_50 = np.isfinite(e50_blk) & (e50_blk == 0.0)
    clear_20 = np.isfinite(e20_blk) & (e20_blk == 0.0)

    is_ap = actionable_mask & above_200 & clear_50 & clear_20
    is_std = actionable_mask & above_200 & clear_50 & (~is_ap)

    out["is_clean_touch"] = clean_mask.astype(int)
    out["is_no_chase"] = no_chase_mask.astype(int)
    out["is_actionable_l1"] = actionable_mask.astype(int)
    out["struct_tier"] = np.where(is_ap, "A+", np.where(is_std, "STD", "SKIP"))
    out["is_std_or_aplus"] = (is_ap | is_std).astype(int)

    oky_wide = pd.to_numeric(out["outcome_known_year_wide"], errors="coerce").astype(int)
    oky_p3_20 = pd.to_numeric(out["outcome_known_year_p3_20"], errors="coerce").astype(int)
    out["swing_outcome_known_year"] = np.maximum(oky_wide, oky_p3_20).astype(int)
    return out


def _assert_hard_pre2024_date_fence(df: pd.DataFrame) -> None:
    """Enforce zero post-2023 date or resolution-year leakage across the expanded dataset."""
    if len(df) == 0:
        return
    max_decided_at = str(df["decided_at"].astype(str).max())
    max_appr_date = str(df["appr_date"].astype(str).max())
    max_return_date = str(df["return_date"].astype(str).max())
    max_return_close = str(df["return_close"].astype(str).max())
    max_return_year = int(pd.to_numeric(df["return_year"], errors="coerce").max())
    max_oky_wide = int(pd.to_numeric(df["outcome_known_year_wide"], errors="coerce").max())
    max_sw_oky = int(pd.to_numeric(df["swing_outcome_known_year"], errors="coerce").max())

    assert max_decided_at < PRE_2024_CUTOFF, f"decided_at violated < {PRE_2024_CUTOFF}: {max_decided_at}"
    assert max_appr_date < PRE_2024_CUTOFF, f"appr_date violated < {PRE_2024_CUTOFF}: {max_appr_date}"
    assert max_return_date < PRE_2024_CUTOFF, f"return_date violated < {PRE_2024_CUTOFF}: {max_return_date}"
    assert max_return_close < PRE_2024_CUTOFF, f"return_close violated < {PRE_2024_CUTOFF}: {max_return_close}"
    assert max_return_year <= 2023, f"return_year violated <= 2023: {max_return_year}"
    assert max_oky_wide <= 2023, f"outcome_known_year_wide violated <= 2023: {max_oky_wide}"
    assert max_sw_oky <= 2023, f"swing_outcome_known_year violated <= 2023: {max_sw_oky}"


# ---------------------------------------------------------------------------
# 5. Main Pre-2024 Dataset Builder
# ---------------------------------------------------------------------------


def build_expanded_pre2024_dataset(
    data_dir: Path = DATA_DIR,
    symbols: Sequence[str] | None = None,
    job2_dir: Path = JOB2_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the strictly `< 2024-01-01` (`2016-2023`) causal dataset and discovery metadata."""
    folder = Path(data_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Data directory not found: {folder}")

    all_csvs = sorted(folder.glob("NSE_*_2hour.csv"))
    if not all_csvs:
        raise FileNotFoundError(f"No NSE_*_2hour.csv files found in {folder}")

    csv_by_sym = {_symbol_from_csv_path(p): p for p in all_csvs}
    if symbols is not None:
        wanted = [str(s).strip().upper() for s in symbols if str(s).strip()]
        missing_syms = [s for s in wanted if s not in csv_by_sym]
        if missing_syms:
            raise FileNotFoundError(
                f"Requested symbols missing from {folder}: {missing_syms}"
            )
        selected_items = [(s, csv_by_sym[s]) for s in sorted(dict.fromkeys(wanted))]
    else:
        selected_items = sorted(csv_by_sym.items(), key=lambda kv: kv[0])

    # Cross-sectional NIFTY-100 breadth & vol maps built strictly on `< 2024-01-01`
    breadth_2h = build_pre2024_market_breadth(folder)
    htf_breadth = build_pre2024_htf_market_breadth(folder)
    vol_regime = build_pre2024_nifty_vol_regime(folder)

    model = load_frozen_model()
    accepted_zones_by_year: dict[int, int] = {yr: 0 for yr in ALL_PRE2024_YEARS}
    filled_zones_by_year: dict[int, int] = {yr: 0 for yr in ALL_PRE2024_YEARS}
    filled_zones_by_decided_year: dict[int, int] = {yr: 0 for yr in ALL_PRE2024_YEARS}
    active_symbols_by_year: dict[int, set[str]] = {yr: set() for yr in ALL_PRE2024_YEARS}

    rows: list[dict[str, Any]] = []
    total_symbols_processed = 0
    total_pre2024_bars = 0

    for sym, csv_p in selected_items:
        clear_upstream_id_caches()
        bars = [b for b in load_bars(str(csv_p)) if str(b.date) < PRE_2024_CUTOFF]
        if not bars:
            continue

        assert max(str(b.date) for b in bars) < PRE_2024_CUTOFF
        total_symbols_processed += 1
        total_pre2024_bars += len(bars)

        for b in bars:
            b_yr = int(str(b.date)[:4])
            if b_yr in active_symbols_by_year:
                active_symbols_by_year[b_yr].add(sym)

        atr2h = compute_causal_atr2h_series(bars)
        datr = compute_causal_datr_series(bars, atr2h)
        prior_ema_map = compute_prior_day_daily_ema_map(bars)

        higher = HigherBook()
        higher.run_model(sym, bars)
        try:
            scored = accepted_zones(score_zones(bars, model))
            for item in scored:
                zone = item.zone
                zs = int(zone.start)
                ze = int(zone.end)
                if zs < 0 or ze <= zs or ze >= len(bars):
                    continue

                z_end_bar = bars[ze]
                if str(z_end_bar.date) >= PRE_2024_CUTOFF:
                    continue

                clock = known_clock(z_end_bar)
                if clock is None:
                    continue
                if not higher.allows_decision(clock):
                    continue

                decided_at = clock.strftime("%Y-%m-%d %H:%M:%S")
                if decided_at >= PRE_2024_CUTOFF:
                    continue
                decided_year = int(clock.year)
                accepted_zones_by_year[decided_year] = (
                    accepted_zones_by_year.get(decided_year, 0) + 1
                )

                pat = str(zone.pattern).strip().upper()
                lom = str(zone.leg_out_mode).strip().upper()
                p_acc = float(item.probability)

                birth_anc = zone_structural_anchors(
                    bars=bars,
                    zone_start=zs,
                    zone_end=ze,
                    pattern=pat,
                    leg_out_mode=lom,
                    p_accept=p_acc,
                    atr2h=atr2h,
                    datr_arr=datr,
                )
                appr_info = find_approach_bar(
                    bars=bars,
                    zone_end=ze,
                    top_entry=float(birth_anc["top_entry"]),
                    target_anchor=float(birth_anc["target_anchor"]),
                    birth_datr=float(birth_anc["birth_datr"]),
                    max_age_bars=MAX_AGE_BARS,
                )
                t_appr = int(appr_info["t_appr"])
                if t_appr < ze or t_appr >= len(bars):
                    continue
                if str(bars[t_appr].date) >= PRE_2024_CUTOFF:
                    continue

                appr_feats = extract_approach_features(
                    bars=bars,
                    zone_start=zs,
                    zone_end=ze,
                    t_appr=t_appr,
                    pattern=pat,
                    leg_out_mode=lom,
                    p_accept=p_acc,
                    prior_near_misses=int(appr_info["prior_near_misses"]),
                    htf_breadth_map=htf_breadth,
                    vol_regime_map=vol_regime,
                    atr2h_series=atr2h,
                    datr_series=datr,
                    prior_day_ema_map=prior_ema_map,
                )

                em, k_snap = select_struct_adaptive_mode_and_k(appr_feats)
                plan = build_candidate_plan(
                    anchors=birth_anc,
                    entry_mode=em,
                    stop_k_atr=k_snap,
                    appr_atr2h=float(appr_feats["appr_atr2h"]),
                    appr_datr=float(appr_feats["appr_datr"]),
                )
                sim_plan = simulate_causal_plan(
                    bars=bars,
                    zone_end=ze,
                    t_appr=t_appr,
                    entry=float(plan["entry"]),
                    stop=float(plan["stop"]),
                    target=float(plan["target"]),
                    birth_datr=float(birth_anc["birth_datr"]),
                    entry_leg2=float(plan["entry_leg2"]),
                    max_age_bars=MAX_AGE_BARS,
                    target_runner=float(plan["target_runner"]),
                )

                if int(sim_plan["filled"]) != 1:
                    continue

                fill_idx = int(sim_plan["fill_index"])
                if fill_idx <= ze or fill_idx >= len(bars):
                    continue
                fb = bars[fill_idx]
                if str(fb.date) >= PRE_2024_CUTOFF:
                    continue

                fb_clk_obj = known_clock(fb)
                if fb_clk_obj is not None:
                    return_close = fb_clk_obj.strftime("%Y-%m-%d %H:%M:%S")
                    return_year = int(fb_clk_obj.year)
                else:
                    return_close = f"{fb.date} {fb.time}"
                    return_year = int(str(fb.date)[:4])
                if return_close >= PRE_2024_CUTOFF or return_year >= 2024:
                    continue

                filled_zones_by_year[return_year] = (
                    filled_zones_by_year.get(return_year, 0) + 1
                )
                filled_zones_by_decided_year[decided_year] = (
                    filled_zones_by_decided_year.get(decided_year, 0) + 1
                )

                birth_extra = compute_causal_birth_extra_features(
                    bars=bars,
                    zone_start=zs,
                    zone_end=ze,
                    clock=clock,
                )

                clear_upstream_id_caches()
                try:
                    ret_feats = extract_causal_return_features(
                        bars=bars[: fill_idx + 1],
                        zone_start=zs,
                        zone_end=ze,
                        fill_at=fill_idx,
                        entry=float(plan["eff_entry"]),
                        stop=float(plan["stop"]),
                        target=float(plan["target"]),
                        breadth_2h=breadth_2h,
                        htf_breadth=htf_breadth,
                        vol_regime=vol_regime,
                        atr2h_series=atr2h[: fill_idx + 1],
                        target_runner=float(plan["target_runner"]),
                        prior_day_ema_map=prior_ema_map,
                    )
                finally:
                    clear_upstream_id_caches()

                same_bar = int(sim_plan["same_bar"])
                close_le_stop = int(sim_plan["close_le_stop"])
                fill_datr = float(datr[fill_idx])
                true_zone_low = float(birth_anc["true_zone_low"])
                uoc_high = float(birth_anc["uoc_high"])

                rec: dict[str, Any] = {
                    "symbol": sym,
                    "decided_at": decided_at,
                    "zone_start": zs,
                    "zone_end": ze,
                    "decided_year": decided_year,
                    "pattern": pat,
                    "leg_out_mode": lom,
                    "t_appr": t_appr,
                    "appr_date": str(bars[t_appr].date),
                    "return_year": return_year,
                    "return_close": return_close,
                    "return_date": str(fb.date),
                    "fill_index": fill_idx,
                    "same_bar": same_bar,
                    "close_le_stop": close_le_stop,
                    "true_zone_low": true_zone_low,
                    "uoc_high": uoc_high,
                    "uoc_body_hi": float(birth_anc["uoc_body_hi"]),
                    "uoc_low": float(birth_anc["uoc_low"]),
                    "fill_datr": fill_datr,
                    "birth_datr": float(birth_anc["birth_datr"]),
                    # Deterministic Stage-1 `struct_adaptive` plan fields
                    "a5r_entry_mode": str(plan["entry_mode"]),
                    "a5r_stop_k_atr": float(plan["stop_k_atr"]),
                    "a5r_buf_atr2h": float(plan["buf_atr2h"]),
                    "a5r_buf_datr": float(plan["buf_datr"]),
                    "a5r_risk_datr": float(plan["cand_risk_datr"]),
                    "a5r_rr": float(plan["cand_rr"]),
                    "a5r_runner_rr": float(plan["cand_runner_rr"]),
                    "a5r_swing_tucked": float(plan["swing_tucked"]),
                    "a5r_entry": float(plan["entry"]),
                    "a5r_entry_leg2": _num(plan["entry_leg2"]),
                    "a5r_eff_entry": float(plan["eff_entry"]),
                    "a5r_stop": float(plan["stop"]),
                    "a5r_target": float(plan["target"]),
                    "a5r_target_runner": float(plan["target_runner"]),
                    "a5r_target_capped_by": str(plan["target_capped_by"]),
                }

                # Carry birth & approach features without overwriting any return-bar feature key
                ret_key_set = set(ret_feats.keys())
                for col in CARRY_APPROACH_NON_A5R_COLS:
                    if col in ret_key_set:
                        raise AssertionError(
                            f"Approach carry column {col!r} collided with return feature key!"
                        )
                    if col in appr_feats:
                        rec[col] = _num(appr_feats[col])
                    elif col in birth_extra:
                        rec[col] = _num(birth_extra[col])
                    else:
                        rec[col] = float("nan")

                for col, val in birth_extra.items():
                    if col in ret_key_set:
                        raise AssertionError(
                            f"Birth extra column {col!r} collided with return feature key!"
                        )
                    rec[col] = _num(val)

                for col in EXTRA_APPROACH_CONTEXT_COLS:
                    if col in appr_feats and col not in ret_key_set and col not in rec:
                        rec[col] = _num(appr_feats[col])

                # Attach all return-bar features cleanly, preserving integer `close_le_stop`
                for k, v in ret_feats.items():
                    if k == "close_le_stop":
                        continue
                    rec[str(k)] = _num(v)
                rec["same_bar"] = same_bar
                rec["close_le_stop"] = close_le_stop

                # Full Decoupled & Mode L2 Simulation Matrix (strictly on clean post-close touches)
                if same_bar == 0 and close_le_stop == 0:
                    sim_cols = _run_clean_touch_simulation_matrix(
                        bars=bars,
                        fill_idx=fill_idx,
                        uoc_high=uoc_high,
                        a5r_stop=float(plan["stop"]),
                        true_zone_low=true_zone_low,
                        fill_datr=fill_datr,
                    )
                else:
                    sim_cols = _blocked_simulation_matrix_columns(ref_year=return_year)
                rec.update(sim_cols)
                rows.append(rec)
        finally:
            higher.close_stock()
            clear_upstream_id_caches()

    df = pd.DataFrame(rows)
    df = _left_join_pre_touch_a5r_oof(df, job2_dir=job2_dir)
    df = _attach_actionable_and_struct_tiers(df)

    if len(df) > 0:
        df = (
            df.sort_values(
                by=["return_close", "symbol", "zone_start"],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )

    _assert_unique_keys(df, "v2_causal_pre2024")
    _assert_hard_pre2024_date_fence(df)

    meta: dict[str, Any] = {
        "n_symbols": total_symbols_processed,
        "n_pre2024_bars": total_pre2024_bars,
        "accepted_zones_by_year": accepted_zones_by_year,
        "filled_zones_by_year": filled_zones_by_year,
        "filled_zones_by_decided_year": filled_zones_by_decided_year,
        "active_symbols_by_year": {
            yr: len(syms) for yr, syms in active_symbols_by_year.items()
        },
        "symbols_filter": list(symbols) if symbols is not None else None,
    }
    return df, meta


# ---------------------------------------------------------------------------
# 6. Validation & Report Helpers (`v2_phase_a_report.txt`)
# ---------------------------------------------------------------------------


def _fmt(val: float | int | None, spec: str = ".3f") -> str:
    if val is None:
        return "NaN"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "NaN"
    if not np.isfinite(fv):
        return "NaN"
    return format(fv, spec)


def _summarize_exit_arm(
    df: pd.DataFrame,
    r25_col: str,
    r10_col: str,
    gross_col: str,
    exit_reason_col: str,
) -> dict[str, float | int]:
    """Summarize `n, green%, Exp25, Exp10, GrossR, PF25, BE-choke%, MaxDD` on filled rows."""
    if len(df) == 0 or r25_col not in df.columns:
        return {
            "n": 0,
            "green_pct": 0.0,
            "exp25": 0.0,
            "exp10": 0.0,
            "gross_r": 0.0,
            "pf25": 0.0,
            "be_choke_pct": 0.0,
            "max_dd25": 0.0,
        }

    r25_s = pd.to_numeric(df[r25_col], errors="coerce")
    valid = r25_s.notna() & np.isfinite(r25_s)
    sub = df.loc[valid]
    n = int(len(sub))
    if n == 0:
        return {
            "n": 0,
            "green_pct": 0.0,
            "exp25": 0.0,
            "exp10": 0.0,
            "gross_r": 0.0,
            "pf25": 0.0,
            "be_choke_pct": 0.0,
            "max_dd25": 0.0,
        }

    r25 = pd.to_numeric(sub[r25_col], errors="coerce").to_numpy(dtype=float)
    r10 = pd.to_numeric(sub[r10_col], errors="coerce").to_numpy(dtype=float)
    gross = pd.to_numeric(sub[gross_col], errors="coerce").to_numpy(dtype=float)
    reasons = sub[exit_reason_col].astype(str).to_numpy()

    st25 = compute_portfolio_stats(r25)
    be_pct = float(np.mean(reasons == "be_exit") * 100.0)

    return {
        "n": n,
        "green_pct": float(st25["green_pct"]),
        "exp25": float(st25["mean_r"]),
        "exp10": float(np.nanmean(r10)),
        "gross_r": float(np.nanmean(gross)),
        "pf25": float(st25["pf"]),
        "be_choke_pct": be_pct,
        "max_dd25": float(st25["max_dd"]),
    }


def _evaluate_cpcv_summary(act_df: pd.DataFrame) -> dict[str, Any]:
    """Run `CombinatorialPurgedCV(10, 2)` on chronologically sorted Actionable trades."""
    n_act = int(len(act_df))
    if n_act < 20:
        return {
            "available": False,
            "reason": f"Actionable sample n={n_act} < 20 (symbol subset smoke run)",
        }

    work = act_df.copy().reset_index(drop=True)
    # Fallback empty entry_time/resolve_time on rare unfilled gap/eod actionable rows to return_close
    e_str = work["entry_time"].fillna("").astype(str)
    r_str = work["resolve_time"].fillna("").astype(str)
    rc_str = work["return_close"].astype(str)
    work["entry_time"] = np.where(e_str.str.len() > 0, e_str, rc_str)
    work["resolve_time"] = np.where(r_str.str.len() > 0, r_str, work["entry_time"])
    work = work.sort_values(
        by=["entry_time", "symbol", "zone_start"],
        kind="mergesort",
    ).reset_index(drop=True)

    cpcv = CombinatorialPurgedCV(n_groups=10, k_test_groups=2, embargo_calendar_days=28)
    raw_splits = cpcv.split(work, entry_time_col="entry_time", resolve_time_col="resolve_time")
    train_sizes: list[int] = [int(len(sp["train_idx"])) for sp in raw_splits]
    test_sizes: list[int] = [int(len(sp["test_idx"])) for sp in raw_splits]
    n_splits = len(train_sizes)
    n_paths = int(getattr(cpcv, "n_paths", round((2.0 / 10.0) * n_splits)))

    blocks = cpcv.get_blocks(work, entry_time_col="entry_time")
    block_rows: list[dict[str, Any]] = []
    for b_id, b_idx in enumerate(blocks):
        part = work.iloc[b_idx]
        block_rows.append(
            {
                "block": int(b_id),
                "n": int(len(part)),
                "start": str(part["entry_time"].min())[:10],
                "end_entry": str(part["entry_time"].max())[:10],
                "max_resolve": str(part["resolve_time"].max())[:10],
            }
        )

    return {
        "available": True,
        "n_actionable": int(len(work)),
        "n_splits": int(n_splits),
        "n_paths": int(n_paths),
        "train_min": int(np.min(train_sizes)) if train_sizes else 0,
        "train_median": float(np.median(train_sizes)) if train_sizes else 0.0,
        "train_max": int(np.max(train_sizes)) if train_sizes else 0,
        "test_median": float(np.median(test_sizes)) if test_sizes else 0.0,
        "blocks": block_rows,
    }


def _evaluate_icc_uniqueness_summary(act_df: pd.DataFrame) -> dict[str, Any]:
    """Compute fold-local `u_i^ICC` uniqueness & return weights on filled Actionable (`r10_wide`)."""
    sub = act_df[
        (act_df["filled_wide"] == 1)
        & pd.to_numeric(act_df["r10_wide"], errors="coerce").notna()
    ].copy().reset_index(drop=True)

    if len(sub) < 5:
        return {
            "available": False,
            "reason": f"Filled actionable sample n={len(sub)} < 5 (symbol subset smoke run)",
        }

    stats_dict = compute_icc_uniqueness_weights(
        df_train=sub,
        r_clean_col="r10_wide",
        entry_time_col="entry_time",
        resolve_time_col="resolve_time",
        eval_start=PRE_2024_CUTOFF,
    )

    w_arr = np.asarray(
        stats_dict.get(
            "w_norm",
            stats_dict.get("weights", stats_dict.get("sample_weight", np.ones(len(sub)))),
        ),
        dtype=float,
    )
    if len(w_arr) != len(sub) or float(np.sum(w_arr)) <= 0.0:
        raise AssertionError(
            f"Invalid w_norm returned by compute_icc_uniqueness_weights: len={len(w_arr)} vs {len(sub)}"
        )

    w_sum = float(np.sum(w_arr))
    reasons = sub["exit_reason_wide"].astype(str).to_numpy()
    share_rows: list[dict[str, Any]] = []
    for reason in ("be_exit", "stop_loss", "cap_target", "chandelier_trail", "max_hold_close", "eod_close"):
        mask = reasons == reason
        cnt = int(np.sum(mask))
        if cnt == 0 and reason not in ("be_exit", "stop_loss", "cap_target"):
            continue
        unw_pct = float(cnt / len(sub) * 100.0)
        w_pct = float(np.sum(w_arr[mask]) / w_sum * 100.0)
        rel_chg = float(((w_pct / unw_pct) - 1.0) * 100.0) if unw_pct > 1e-9 else 0.0
        share_rows.append(
            {
                "exit_reason": reason,
                "n": cnt,
                "unweighted_pct": unw_pct,
                "w_norm_pct": w_pct,
                "rel_change_pct": rel_chg,
            }
        )

    return {
        "available": True,
        "n": int(len(sub)),
        "rho_tr": _num(stats_dict.get("rho_tr", stats_dict.get("rho"))),
        "mean_c": _num(stats_dict.get("mean_c", stats_dict.get("mean_concurrency"))),
        "max_c": _num(stats_dict.get("max_c", stats_dict.get("max_concurrency"))),
        "n_eff_icc": _num(stats_dict.get("n_eff_icc")),
        "n_eff_ldp": _num(stats_dict.get("n_eff_ldp")),
        "recommended_subsample": _num(
            stats_dict.get("recommended_subsample", stats_dict.get("subsample"))
        ),
        "mean_u_icc": float(np.mean(stats_dict["u_icc"])) if "u_icc" in stats_dict else float("nan"),
        "shares": share_rows,
    }


def _evaluate_2019_2023_parity(
    df: pd.DataFrame,
    job2_dir: Path = JOB2_DIR,
    symbols_filter: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify machine-precision parity on `2019-2023` against `causal_bounce_oof_scores.csv`."""
    cb_path = Path(job2_dir) / "causal_bounce_oof_scores.csv"
    _assert_not_holdout_path(cb_path)
    if not cb_path.is_file():
        return {"available": False, "reason": f"Missing reference OOF CSV: {cb_path}"}

    ref_cols = [
        *COMPOSITE_KEY_COLS,
        "return_date",
        "return_year",
        "swing_outcome_known_year",
        "fill_index",
        "same_bar",
        "close_le_stop",
        "a5r_entry",
        "a5r_stop",
        "a5r_target",
        "cb_close_above_entry_r",
        "cb_d_above_ema200",
        "cb_ema50_blocks_runner",
        "cb_ema20_blocks_runner",
        "zone_height_datr",
        "vol_ratio_2h",
        "cb_tier",
        "cb_taken",
        "swing_p4_filled",
        "swing_live_entry",
        "swing_stop",
        "swing_p4_net_r_25bps",
        "swing_p4_net_r_010r",
        "swing_run_filled",
        "swing_runner_net_r_25bps",
        "swing_runner_net_r_010r",
    ]
    cb_ref = pd.read_csv(cb_path, usecols=ref_cols)
    cb_ref["symbol"] = cb_ref["symbol"].astype(str).str.strip().str.upper()
    cb_ref["decided_at"] = cb_ref["decided_at"].astype(str)
    cb_ref["return_date"] = cb_ref["return_date"].astype(str)
    cb_ref = cb_ref[
        (cb_ref["decided_at"] < PRE_2024_CUTOFF) & (cb_ref["return_date"] < PRE_2024_CUTOFF)
    ].copy()
    if symbols_filter is not None:
        wanted = {str(s).strip().upper() for s in symbols_filter if str(s).strip()}
        cb_ref = cb_ref[cb_ref["symbol"].isin(wanted)].copy()

    _assert_unique_keys(cb_ref, "causal_bounce_oof_scores.csv (pre-2024 reference)")

    if len(df) == 0 or len(cb_ref) == 0:
        return {
            "available": False,
            "reason": f"Empty comparison set (df={len(df)}, cb_ref={len(cb_ref)})",
        }

    matched = df.merge(
        cb_ref,
        on=COMPOSITE_KEY_COLS,
        how="inner",
        suffixes=("", "_ref"),
        validate="one_to_one",
    )

    ref_oky = pd.to_numeric(matched["swing_outcome_known_year_ref"], errors="coerce")
    pre2024_res = matched[ref_oky <= 2023].copy()
    cross_2024 = matched[ref_oky >= 2024].copy()

    def _max_abs_diff(frame: pd.DataFrame, col_a: str, col_b: str) -> float:
        if len(frame) == 0:
            return 0.0
        a = pd.to_numeric(frame[col_a], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(frame[col_b], errors="coerce").to_numpy(dtype=float)
        both_nan = np.isnan(a) & np.isnan(b)
        if np.all(both_nan):
            return 0.0
        if np.any(np.isnan(a) != np.isnan(b)):
            return float("inf")
        valid = ~both_nan
        return float(np.max(np.abs(a[valid] - b[valid])))

    p4_both_filled = pre2024_res[
        (pre2024_res["filled_wide"] == 1) & (pre2024_res["swing_p4_filled"] == 1)
    ]
    p3_both_filled = pre2024_res[
        (pre2024_res["filled_p3_20"] == 1) & (pre2024_res["swing_run_filled"] == 1)
    ]

    tier_matches = int(
        (matched["struct_tier"].astype(str) == matched["cb_tier"].astype(str)).sum()
    )

    stats = {
        "available": True,
        "n_cb_ref": int(len(cb_ref)),
        "n_matched": int(len(matched)),
        "n_unmatched_cb_ref": int(len(cb_ref) - len(matched)),
        "n_new_2019_2023_rows": int(
            len(df[df["return_year"] >= 2019]) - len(matched)
        ),
        "n_resolved_pre2024": int(len(pre2024_res)),
        "n_cross_year_2024": int(len(cross_2024)),
        "tier_exact_matches": tier_matches,
        "max_diff_a5r_entry": _max_abs_diff(pre2024_res, "a5r_entry", "a5r_entry_ref"),
        "max_diff_a5r_stop": _max_abs_diff(pre2024_res, "a5r_stop", "a5r_stop_ref"),
        "max_diff_a5r_target": _max_abs_diff(pre2024_res, "a5r_target", "a5r_target_ref"),
        "max_diff_fill_index": _max_abs_diff(pre2024_res, "fill_index", "fill_index_ref"),
        "max_diff_cb_close_above_entry_r": _max_abs_diff(
            pre2024_res, "cb_close_above_entry_r", "cb_close_above_entry_r_ref"
        ),
        "max_diff_cb_d_above_ema200": _max_abs_diff(
            pre2024_res, "cb_d_above_ema200", "cb_d_above_ema200_ref"
        ),
        "max_diff_zone_height_datr": _max_abs_diff(
            pre2024_res, "zone_height_datr", "zone_height_datr_ref"
        ),
        "max_diff_vol_ratio_2h": _max_abs_diff(
            pre2024_res, "vol_ratio_2h", "vol_ratio_2h_ref"
        ),
        "n_p4_filled_compared": int(len(p4_both_filled)),
        "max_diff_live_entry_wide": _max_abs_diff(
            p4_both_filled, "live_entry_wide", "swing_live_entry"
        ),
        "max_diff_stop_price_wide": _max_abs_diff(
            p4_both_filled, "stop_price_wide", "swing_stop"
        ),
        "max_diff_r25_wide": _max_abs_diff(
            p4_both_filled, "r25_wide", "swing_p4_net_r_25bps"
        ),
        "max_diff_r10_wide": _max_abs_diff(
            p4_both_filled, "r10_wide", "swing_p4_net_r_010r"
        ),
        "n_p3_filled_compared": int(len(p3_both_filled)),
        "max_diff_r25_p3_20": _max_abs_diff(
            p3_both_filled, "r25_p3_20", "swing_runner_net_r_25bps"
        ),
        "max_diff_r10_p3_20": _max_abs_diff(
            p3_both_filled, "r10_p3_20", "swing_runner_net_r_010r"
        ),
        "cross_2024_max_diff_a5r_stop": _max_abs_diff(
            cross_2024, "a5r_stop", "a5r_stop_ref"
        ),
        "cross_2024_max_diff_close_above_entry_r": _max_abs_diff(
            cross_2024, "cb_close_above_entry_r", "cb_close_above_entry_r_ref"
        ),
    }

    # Hard machine-precision parity assertions on strictly pre-2024 resolved rows
    for check_key in (
        "max_diff_a5r_entry",
        "max_diff_a5r_stop",
        "max_diff_a5r_target",
        "max_diff_fill_index",
        "max_diff_cb_close_above_entry_r",
        "max_diff_live_entry_wide",
        "max_diff_stop_price_wide",
        "max_diff_r25_wide",
        "max_diff_r10_wide",
        "max_diff_r25_p3_20",
        "max_diff_r10_p3_20",
    ):
        val = float(stats[check_key])
        if val > 1e-10:
            raise AssertionError(
                f"2019-2023 parity check failed on {check_key}: {val:.3e} (> 1e-10)"
            )
    if tier_matches != len(matched):
        raise AssertionError(
            f"struct_tier mismatch against Run #6 cb_tier: matched {tier_matches}/{len(matched)}"
        )

    return stats


def build_phase_a_report(
    df: pd.DataFrame,
    meta: dict[str, Any],
    output_path: Path = DEFAULT_OUTPUT_PATH,
    job2_dir: Path = JOB2_DIR,
) -> str:
    """Format the comprehensive V2 Phase A text report (`v2_phase_a_report.txt`)."""
    act_df = df[df["is_actionable_l1"] == 1].copy() if len(df) > 0 else df.copy()
    std_ap_df = df[df["is_std_or_aplus"] == 1].copy() if len(df) > 0 else df.copy()

    cpcv_stats = _evaluate_cpcv_summary(act_df)
    icc_stats = _evaluate_icc_uniqueness_summary(act_df)
    parity_stats = _evaluate_2019_2023_parity(
        df=df,
        job2_dir=job2_dir,
        symbols_filter=meta.get("symbols_filter"),
    )

    lines: list[str] = []
    lines.append("=" * 114)
    lines.append("V2 PHASE A REPORT: 2016-2023 CAUSAL DATA EXPANSION, CPCV(10,2), ICC UNIQUENESS & DECOUPLED EXITS")
    lines.append("=" * 114)
    lines.append(f"Date Fence           : Strictly < {PRE_2024_CUTOFF} (zero 2024+ bars loaded or inspected anywhere)")
    lines.append(f"Warmup Gate          : 1-year causal HigherBook.allows_decision (365d + >=50 closed 2h bars)")
    lines.append(f"Symbols Processed    : {meta['n_symbols']} ({meta['n_pre2024_bars']:,} strictly pre-2024 2h bars)")
    lines.append(f"Output Dataset       : {output_path} ({len(df):,} filled rows x {len(df.columns)} cols)")
    if len(df) > 0:
        lines.append(
            f"Hard Fence Verified  : max(decided_at)={df['decided_at'].max()}, "
            f"max(return_date)={df['return_date'].max()}, "
            f"max(return_year)={int(df['return_year'].max())}, "
            f"max(outcome_known_year_wide)={int(df['outcome_known_year_wide'].max())}"
        )
    lines.append("")

    # 1. Year-by-year 2016-2023 expansion table
    lines.append("1. YEAR-BY-YEAR 2016-2023 CAUSAL ZONE & COHORT EXPANSION")
    lines.append("-" * 114)
    lines.append(
        f"{'Year / Span':<16s} {'Syms':>5s} {'Accepted(dec)':>14s} {'Filled(ret)':>12s} "
        f"{'CleanTouch':>11s} {'ActionableL1':>13s} {'STD+A+':>9s} {'A+':>8s} {'InJob2OOF':>10s}"
    )

    acc_by_yr: dict[int, int] = meta["accepted_zones_by_year"]
    act_syms_by_yr: dict[int, int] = meta["active_symbols_by_year"]

    def _cohort_counts_for_years(yrs: Sequence[int]) -> tuple[int, int, int, int, int, int, int]:
        acc_n = sum(int(acc_by_yr.get(y, 0)) for y in yrs)
        if len(df) == 0:
            return acc_n, 0, 0, 0, 0, 0, 0
        sub = df[df["return_year"].isin(yrs)]
        fil_n = int(len(sub))
        cln_n = int(sub["is_clean_touch"].sum())
        act_n = int(sub["is_actionable_l1"].sum())
        sap_n = int(sub["is_std_or_aplus"].sum())
        ap_n = int((sub["struct_tier"] == "A+").sum())
        oof_n = int(sub["in_job2_oof"].sum())
        return acc_n, fil_n, cln_n, act_n, sap_n, ap_n, oof_n

    for yr in ALL_PRE2024_YEARS:
        acc_n, fil_n, cln_n, act_n, sap_n, ap_n, oof_n = _cohort_counts_for_years((yr,))
        lines.append(
            f"{str(yr):<16s} {act_syms_by_yr.get(yr, 0):5d} {acc_n:14d} {fil_n:12d} "
            f"{cln_n:11d} {act_n:13d} {sap_n:9d} {ap_n:8d} {oof_n:10d}"
        )

    lines.append("-" * 114)
    for label, span_yrs in (
        ("2016-2018 New", UNTAPPED_YEARS),
        ("2019-2023 Era", LEGACY_OOF_YEARS),
        ("2016-2023 Total", ALL_PRE2024_YEARS),
    ):
        acc_n, fil_n, cln_n, act_n, sap_n, ap_n, oof_n = _cohort_counts_for_years(span_yrs)
        max_s = max((act_syms_by_yr.get(y, 0) for y in span_yrs), default=0)
        lines.append(
            f"{label:<16s} {max_s:5d} {acc_n:14d} {fil_n:12d} "
            f"{cln_n:11d} {act_n:13d} {sap_n:9d} {ap_n:8d} {oof_n:10d}"
        )
    lines.append("")

    # 2. CPCV(10, 2) summary
    lines.append("2. COMBINATORIAL PURGED CROSS-VALIDATION — CPCV(N=10, k=2) SUMMARY (ACTIONABLE L1)")
    lines.append("-" * 114)
    if not cpcv_stats.get("available", False):
        lines.append(f"Skipped: {cpcv_stats.get('reason', 'N/A')}")
    else:
        lines.append(
            f"Actionable N={cpcv_stats['n_actionable']} | Splits={cpcv_stats['n_splits']} (expected 45) | "
            f"Stitched OOS Paths={cpcv_stats['n_paths']} (expected 9) | "
            f"Purged Train Size min/median/max = "
            f"{cpcv_stats['train_min']} / {cpcv_stats['train_median']:.1f} / {cpcv_stats['train_max']} "
            f"(median test={cpcv_stats['test_median']:.1f})"
        )
        lines.append(f"{'Block':>5s} {'Rows':>6s} {'Start Entry':>14s} {'End Entry':>14s} {'Max Resolve':>14s}")
        for b in cpcv_stats["blocks"]:
            b_id = int(b.get("block", b.get("block_id", 0)))
            b_n = int(b.get("n", b.get("n_rows", b.get("count", 0))))
            b_st = str(b.get("start", b.get("min_entry", b.get("entry_start", ""))))[:19]
            b_ee = str(b.get("end_entry", b.get("max_entry", b.get("entry_end", ""))))[:19]
            b_mr = str(b.get("max_resolve", b.get("resolve_end", b_ee)))[:19]
            lines.append(f"{b_id:5d} {b_n:6d} {b_st:>14s} {b_ee:>14s} {b_mr:>14s}")
    lines.append("")

    # 3. Fold-local ICC uniqueness & return-attributed weight stats
    lines.append("3. FOLD-LOCAL CORRELATION-ADJUSTED UNIQUENESS (u_i^ICC) & RETURN WEIGHTS (ACTIONABLE, r10_wide)")
    lines.append("-" * 114)
    if not icc_stats.get("available", False):
        lines.append(f"Skipped: {icc_stats.get('reason', 'N/A')}")
    else:
        lines.append(
            f"n={icc_stats['n']} | rho_tr={_fmt(icc_stats['rho_tr'], '.4f')} | "
            f"mean_c={_fmt(icc_stats['mean_c'], '.2f')} | max_c={_fmt(icc_stats['max_c'], '.1f')} | "
            f"n_eff_icc={_fmt(icc_stats['n_eff_icc'], '.1f')} | "
            f"n_eff_ldp={_fmt(icc_stats['n_eff_ldp'], '.1f')} | "
            f"recommended_subsample={_fmt(icc_stats['recommended_subsample'], '.4f')}"
        )
        lines.append(
            f"{'Exit Reason (P4 Wide)':<24s} {'Count':>7s} {'Unweighted %':>14s} "
            f"{'w_norm %':>12s} {'Rel Shift %':>13s}"
        )
        for sr in icc_stats["shares"]:
            lines.append(
                f"{sr['exit_reason']:<24s} {sr['n']:7d} {sr['unweighted_pct']:13.2f}% "
                f"{sr['w_norm_pct']:11.2f}% {sr['rel_change_pct']:+12.1f}%"
            )
    lines.append("")

    # 4. Full Simulator & Exit Matrix table on 2016-2023 Actionable & STD+A+
    lines.append("4. FULL DECOUPLED & MODE L2 SIMULATOR MATRIX (2016-2023 ACTIONABLE & STD+A+)")
    lines.append("-" * 114)

    arm_specs: tuple[tuple[str, str, str, str, str], ...] = (
        ("p4_wide (2.5x dATR, Run#6 a0)", "r25_wide", "r10_wide", "gross_r_wide", "exit_reason_wide"),
        ("p4_15 (1.5x dATR, coupled BE)", "r25_p4_15", "r10_p4_15", "gross_r_p4_15", "exit_reason_p4_15"),
        ("p3_20 (2.0x dATR, 1.5R TP a1)", "r25_p3_20", "r10_p3_20", "gross_r_p3_20", "exit_reason_p3_20"),
        ("p3_25 (2.5x dATR, 1.5R TP)", "r25_p3_25", "r10_p3_25", "gross_r_p3_25", "exit_reason_p3_25"),
        ("p4_dec_15 (1.5x dATR, dec BE)", "r25_p4_dec_15", "r10_p4_dec_15", "gross_r_p4_dec_15", "exit_reason_p4_dec_15"),
        ("p4_dec_20 (2.0x dATR, dec BE)", "r25_p4_dec_20", "r10_p4_dec_20", "gross_r_p4_dec_20", "exit_reason_p4_dec_20"),
        ("p4_dec_25 (2.5x dATR, dec BE)", "r25_p4_dec_25", "r10_p4_dec_25", "gross_r_p4_dec_25", "exit_reason_p4_dec_25"),
        ("p3_dec_fix_15 (1.5x, TP=3.75d)", "r25_p3_dec_fix_15", "r10_p3_dec_fix_15", "gross_r_p3_dec_fix_15", "exit_reason_p3_dec_fix_15"),
        ("p3_dec_fix_20 (2.0x, TP=3.75d)", "r25_p3_dec_fix_20", "r10_p3_dec_fix_20", "gross_r_p3_dec_fix_20", "exit_reason_p3_dec_fix_20"),
        ("p3_dec_trail_20 (2.0x, trl a2)", "r25_p3_dec_trail_20", "r10_p3_dec_trail_20", "gross_r_p3_dec_trail_20", "exit_reason_p3_dec_trail_20"),
    )

    for cohort_label, cohort_df in (
        ("Actionable Mode L1 (2016-2023)", act_df),
        ("STD+A+ Structural Clearance (2016-2023)", std_ap_df),
    ):
        lines.append(f"[{cohort_label}] (candidate rows={len(cohort_df)})")
        lines.append(
            f"{'Simulator / Exit Arm':<32s} {'n':>5s} {'Grn%':>6s} {'Exp25':>8s} "
            f"{'Exp10':>8s} {'GrossR':>8s} {'PF25':>6s} {'BE-Chk%':>8s} {'MaxDD':>7s}"
        )
        arm_cache: dict[str, dict[str, float | int]] = {}
        for label, c25, c10, cgr, cer in arm_specs:
            m = _summarize_exit_arm(cohort_df, c25, c10, cgr, cer)
            arm_cache[c25] = m
            lines.append(
                f"{label:<32s} {int(m['n']):5d} {float(m['green_pct']):6.1f} "
                f"{float(m['exp25']):+8.3f} {float(m['exp10']):+8.3f} {float(m['gross_r']):+8.3f} "
                f"{float(m['pf25']):6.2f} {float(m['be_choke_pct']):7.1f}% {float(m['max_dd25']):7.2f}"
            )

        # datr_15 BE-choke lift check (`p3_dec_fix_15` vs `p4_15`)
        m_p4_15 = arm_cache["r25_p4_15"]
        m_p3_15 = arm_cache["r25_p3_dec_fix_15"]
        delta_25 = float(m_p3_15["exp25"]) - float(m_p4_15["exp25"])
        delta_10 = float(m_p3_15["exp10"]) - float(m_p4_15["exp10"])
        ratio_str = (
            f"{float(m_p3_15['exp25']) / float(m_p4_15['exp25']):.2f}x"
            if float(m_p4_15["exp25"]) > 1e-4
            else "from<=0->pos"
        )
        lines.append(
            f"  -> datr_15 BE-Choke Lift (p3_dec_fix_15 vs p4_15): "
            f"Exp25 {float(m_p4_15['exp25']):+.3f}R -> {float(m_p3_15['exp25']):+.3f}R "
            f"(delta={delta_25:+.3f}R, mult={ratio_str}), "
            f"Exp10 delta={delta_10:+.3f}R, "
            f"BE-choke {float(m_p4_15['be_choke_pct']):.1f}% -> {float(m_p3_15['be_choke_pct']):.1f}%"
        )

        # Mode L2 dual audit (filled vs unconditional fill_rate * ExpR)
        for l2_label, l2_tag in (
            ("l2_p3_fix_15 (1.5x, TP=3.75d a3)", "p3_fix_15"),
            ("l2_p3_trail_20 (2.0x, trail)", "p3_trail_20"),
        ):
            l2_m = summarize_mode_l2_metrics(
                df=cohort_df,
                filled_col=f"filled_l2_{l2_tag}",
                r25_col=f"r25_l2_{l2_tag}",
                r10_col=f"r10_l2_{l2_tag}",
                gross_col=f"gross_r_l2_{l2_tag}",
            )
            lines.append(
                f"  -> Mode L2 {l2_label:<30s}: "
                f"filled={l2_m['n_filled']}/{l2_m['n_total']} ({l2_m['fill_rate']*100.0:5.1f}%) | "
                f"Filled Exp25={l2_m['filled_exp_r_25bps']:+.3f}R (Grn={l2_m['filled_green_pct']:.1f}%, "
                f"PF={l2_m['filled_pf_25bps']:.2f}, Exp10={l2_m['filled_exp_r_010r']:+.3f}R, "
                f"Gross={_fmt(l2_m['filled_exp_r_gross'], '+.3f')}R) | "
                f"Uncond(fill_rate*ExpR) Exp25={l2_m['unconditional_exp_r_25bps']:+.3f}R, "
                f"Exp10={l2_m['unconditional_exp_r_010r']:+.3f}R"
            )
        lines.append("")

    # 5. 2019-2023 machine-precision parity check against Run #6 `causal_bounce_oof_scores.csv`
    lines.append("5. 2019-2023 MACHINE-PRECISION PARITY CHECK VS JOB 2 RUN #6 (causal_bounce_oof_scores.csv)")
    lines.append("-" * 114)
    if not parity_stats.get("available", False):
        lines.append(f"Skipped: {parity_stats.get('reason', 'N/A')}")
    else:
        lines.append(
            f"Reference rows (<2024): {parity_stats['n_cb_ref']} | "
            f"Matched on COMPOSITE_KEY_COLS: {parity_stats['n_matched']} "
            f"(unmatched ref={parity_stats['n_unmatched_cb_ref']}, "
            f"additional 1yr-gate / non-manual-filtered 2019-2023 rows={parity_stats['n_new_2019_2023_rows']})"
        )
        lines.append(
            f"Matched split by resolution year: "
            f"swing_outcome_known_year <= 2023: n={parity_stats['n_resolved_pre2024']} | "
            f"cross-year 2024 rows (truncated at 2023-12-29 by <2024-01-01 bar fence): "
            f"n={parity_stats['n_cross_year_2024']}"
        )
        lines.append(
            f"struct_tier exact match vs Run #6 cb_tier: "
            f"{parity_stats['tier_exact_matches']}/{parity_stats['n_matched']}"
        )
        lines.append(
            f"Pre-2024 resolved parity (n={parity_stats['n_resolved_pre2024']}): "
            f"max|d_entry|={parity_stats['max_diff_a5r_entry']:.3e}, "
            f"max|d_stop|={parity_stats['max_diff_a5r_stop']:.3e}, "
            f"max|d_target|={parity_stats['max_diff_a5r_target']:.3e}, "
            f"max|d_fill_idx|={parity_stats['max_diff_fill_index']:.3e}, "
            f"max|d_chase_r|={parity_stats['max_diff_cb_close_above_entry_r']:.3e}, "
            f"max|d_d200|={parity_stats['max_diff_cb_d_above_ema200']:.3e}"
        )
        lines.append(
            f"P4_SWING_SAFE parity (n={parity_stats['n_p4_filled_compared']}): "
            f"max|d_live_entry|={parity_stats['max_diff_live_entry_wide']:.3e}, "
            f"max|d_swing_stop|={parity_stats['max_diff_stop_price_wide']:.3e}, "
            f"max|d_r25_wide|={parity_stats['max_diff_r25_wide']:.3e}, "
            f"max|d_r10_wide|={parity_stats['max_diff_r10_wide']:.3e}"
        )
        lines.append(
            f"P3_SWING_RUNNER parity (n={parity_stats['n_p3_filled_compared']}): "
            f"max|d_r25_p3_20|={parity_stats['max_diff_r25_p3_20']:.3e}, "
            f"max|d_r10_p3_20|={parity_stats['max_diff_r10_p3_20']:.3e}"
        )
        lines.append(
            f"Cross-year 2024 pre-touch/touch feature parity (n={parity_stats['n_cross_year_2024']}): "
            f"max|d_a5r_stop|={parity_stats['cross_2024_max_diff_a5r_stop']:.3e}, "
            f"max|d_chase_r|={parity_stats['cross_2024_max_diff_close_above_entry_r']:.3e}"
        )
    lines.append("=" * 114)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build strictly pre-2024 (2016-2023) V2 causal dataset and Phase A report."
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Optional comma-separated symbol subset for fast smoke testing (e.g. ABB,RELIANCE).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Output Phase A report path (default: {DEFAULT_REPORT_PATH}).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Directory containing NSE_*_2hour.csv files (default: {DATA_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    symbols_list: list[str] | None = None
    if args.symbols is not None and str(args.symbols).strip():
        symbols_list = [
            s.strip().upper() for s in str(args.symbols).split(",") if s.strip()
        ]

    out_csv = Path(args.output).resolve()
    out_rep = Path(args.report).resolve()
    _assert_not_holdout_path(out_csv)
    _assert_not_holdout_path(out_rep)

    df, meta = build_expanded_pre2024_dataset(
        data_dir=Path(args.data_dir),
        symbols=symbols_list,
    )
    report_text = build_phase_a_report(
        df=df,
        meta=meta,
        output_path=out_csv,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    out_rep.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Saved dataset : {out_csv} ({len(df)} rows, {len(df.columns)} columns)")
    print(f"Saved report  : {out_rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
