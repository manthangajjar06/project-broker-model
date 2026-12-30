"""V2 Phase B: Upgraded Signed Price-Level Footprint, 10-Bucket VPIN & NIFTY-100 Sector Clustering.

Implements Pillar 2B / 2C & Pillar 5 microstructure and cross-sectional sector upgrades inside
the isolated workspace ``RL/Model/inter model communication/`` strictly on pre-2024 data
(``date < "2024-01-01"``):

  1. ``extract_footprint_features`` — 14 strictly causal, zero-NaN-safe, price- and volume-scale-
     invariant microstructure features computed on ``bars[: fill_idx + 1]`` using the verified
     ``RL/data`` footprint orientation ``<price>=<buy_vol>/<sell_vol>``:
       - Multi-bar CVD leg & approach dynamics (``fp_cvd_leg_norm``,
         ``fp_cvd_div_birth_to_touch``, ``fp_cvd_approach_decel``)
       - True signed 3:1 diagonal & contiguous stacked imbalances (``fp_stacked_buy_imb_max``,
         ``fp_stacked_sell_imb_max``, ``fp_signed_diag_imb_net``, ``fp_zone_band_mlofi``)
       - Passive lower-wick absorption & upper-wick buyer-trap efficiency
         (``fp_passive_wick_absorb_eff``, ``fp_upper_wick_trap_eff``)
       - Point-of-Control (POC) cost-basis migration & support (``fp_poc_migration_atr``,
         ``fp_close_minus_poc_atr``, ``fp_poc_delta_sign``)
       - 10-bucket bar-reconstructed VPIN & signed VPIN (``fp_vpin_10b``, ``fp_signed_vpin_10b``)

  2. ``NIFTY100_SECTOR_MAP`` & ``compute_sector_features`` — Official 10-sector map covering all
     100 ``RL/data/NSE_*_2hour.csv`` symbols and 7 strictly causal, market-neutral sector features
     using strictly prior-day completed daily closes (``date < touch_date``, leave-one-out) and
     exact intraday timestamp ordering (``peer_ts <= self_ts`` within ``[self_ts - 3d, self_ts]``).

  3. ``simulate_sector_capped_concurrency`` — Chronological ``Max-8`` portfolio concurrency
     simulator enforcing ``open_in_sector <= 1`` when ``sec_weak_regime_flag == 1``
     (``sec_peer_rs_20d < 0``) and ``<= 2`` otherwise.

Hard Isolation & Anti-Leakage Guarantees:
  - Never modifies frozen production model directories, source dataset files,
    or the chart viewer outside this isolated workspace.
  - Skips ``date >= "2024-01-01"`` while streaming CSV rows BEFORE instantiating ``Bar``.
  - Every exported feature passes ``imc_contracts.assert_no_banned_features``.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
import csv
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, spearmanr

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_paths import (  # noqa: E402
    COMPOSITE_KEY_COLS,
    DATA_DIR,
    IMC_DIR,
    ensure_sys_paths,
    resolve_csv_path,
)

ensure_sys_paths()

from Model.load import Bar, COLUMNS, FootprintLevel, _bar_from_row  # noqa: E402
from imc_contracts import assert_no_banned_features  # noqa: E402
from quant_ml_utils import compute_portfolio_stats  # noqa: E402

# ---------------------------------------------------------------------------
# Constants, Feature Lists & Official 10-Sector NIFTY-100 Map
# ---------------------------------------------------------------------------

PRE_2024_CUTOFF: str = "2024-01-01"

DEFAULT_INPUT_PATH: Path = IMC_DIR / "v2_causal_pre2024.csv"
DEFAULT_OUTPUT_PATH: Path = IMC_DIR / "v2_footprint_sector_pre2024.csv"

# Relative floating-point tie-guard (`1e-12`): eliminates 1-ULP IEEE-754 flips under
# arbitrary positive price/volume rescaling while staying orders of magnitude smaller
# than 1 share on a 10^8-share bar (`1e-8`) or 1 tick on a ₹10^5 stock (`1e-7`).
_REL_TIE_TOL: float = 1e-12

FOOTPRINT_FEATURE_COLS: list[str] = [
    "fp_cvd_leg_norm",
    "fp_cvd_div_birth_to_touch",
    "fp_cvd_approach_decel",
    "fp_stacked_buy_imb_max",
    "fp_stacked_sell_imb_max",
    "fp_signed_diag_imb_net",
    "fp_zone_band_mlofi",
    "fp_passive_wick_absorb_eff",
    "fp_upper_wick_trap_eff",
    "fp_poc_migration_atr",
    "fp_close_minus_poc_atr",
    "fp_poc_delta_sign",
    "fp_vpin_10b",
    "fp_signed_vpin_10b",
]

SECTOR_FEATURE_COLS: list[str] = [
    "sec_peer_rs_20d",
    "stock_vs_sec_pullback_5d",
    "sec_peer_zone_touches_3d",
    "sec_peer_touch_share_3d",
    "is_sec_rollover_1_2",
    "is_washout_ge3",
    "sec_weak_regime_flag",
]

ALL_FP_SECTOR_FEATURE_COLS: list[str] = FOOTPRINT_FEATURE_COLS + SECTOR_FEATURE_COLS

CANONICAL_SECTORS: tuple[str, ...] = (
    "FIN",
    "IND_CAP",
    "CONSUMER",
    "POWER_ENERGY",
    "AUTO",
    "MAT_MET",
    "HEALTH",
    "IT",
    "TELECOM",
    "REALTY",
)

EXPECTED_SECTOR_COUNTS: dict[str, int] = {
    "FIN": 23,
    "IND_CAP": 16,
    "CONSUMER": 13,
    "POWER_ENERGY": 12,
    "AUTO": 10,
    "MAT_MET": 9,
    "HEALTH": 8,
    "IT": 6,
    "TELECOM": 2,
    "REALTY": 1,
}

_SECTOR_MEMBERS: dict[str, tuple[str, ...]] = {
    "FIN": (
        "AXISBANK",
        "BAJAJFINSV",
        "BAJAJHLDNG",
        "BAJFINANCE",
        "BANKBARODA",
        "BSE",
        "CANBK",
        "CHOLAFIN",
        "HDFCAMC",
        "HDFCBANK",
        "HDFCLIFE",
        "ICICIBANK",
        "IRFC",
        "JIOFIN",
        "KOTAKBANK",
        "MUTHOOTFIN",
        "PFC",
        "PNB",
        "SBILIFE",
        "SBIN",
        "SHRIRAMFIN",
        "TATACAP",
        "UNIONBANK",
    ),
    "IND_CAP": (
        "ABB",
        "ADANIENT",
        "ADANIPORTS",
        "BEL",
        "CGPOWER",
        "CUMMINSIND",
        "ENRIN",
        "HAL",
        "INDIGO",
        "LT",
        "MAZDOCK",
        "POLYCAB",
        "POWERINDIA",
        "SIEMENS",
        "SOLARINDS",
        "VAML",
    ),
    "CONSUMER": (
        "ASIANPAINT",
        "BRITANNIA",
        "DMART",
        "ETERNAL",
        "GODREJCP",
        "HINDUNILVR",
        "ITC",
        "NESTLEIND",
        "PIDILITIND",
        "TATACONSUM",
        "TITAN",
        "TRENT",
        "VBL",
    ),
    "POWER_ENERGY": (
        "ADANIENSOL",
        "ADANIGREEN",
        "ADANIPOWER",
        "BPCL",
        "COALINDIA",
        "GAIL",
        "IOC",
        "NTPC",
        "ONGC",
        "POWERGRID",
        "RELIANCE",
        "TATAPOWER",
    ),
    "AUTO": (
        "BAJAJ-AUTO",
        "BOSCHLTD",
        "EICHERMOT",
        "HYUNDAI",
        "M&M",
        "MARUTI",
        "MOTHERSON",
        "TMCV",
        "TMPV",
        "TVSMOTOR",
    ),
    "MAT_MET": (
        "AMBUJACEM",
        "GRASIM",
        "HINDALCO",
        "HINDZINC",
        "JINDALSTEL",
        "JSWSTEEL",
        "TATASTEEL",
        "ULTRACEMCO",
        "VEDL",
    ),
    "HEALTH": (
        "APOLLOHOSP",
        "CIPLA",
        "DIVISLAB",
        "DRREDDY",
        "MAXHEALTH",
        "SUNPHARMA",
        "TORNTPHARM",
        "ZYDUSLIFE",
    ),
    "IT": (
        "HCLTECH",
        "INFY",
        "LTM",
        "TCS",
        "TECHM",
        "WIPRO",
    ),
    "TELECOM": (
        "BHARTIARTL",
        "IDEA",
    ),
    "REALTY": (
        "DLF",
    ),
}

NIFTY100_SECTOR_MAP: dict[str, str] = {
    sym: sector
    for sector, members in _SECTOR_MEMBERS.items()
    for sym in members
}

# Reverse map from regular-session `known_clock` close time back to 2h bar open time.
_OPEN_TIME_BY_CLOSE_TIME: dict[str, str] = {
    "11:15:00": "09:15:00",
    "13:15:00": "11:15:00",
    "15:15:00": "13:15:00",
    "15:30:00": "15:15:00",
}


def validate_sector_map_contract(data_dir: Path | None = None) -> None:
    """Assert 100-symbol NIFTY-100 sector map integrity and optional `RL/data` 100/100 parity."""
    assert len(FOOTPRINT_FEATURE_COLS) == 14, (
        f"Expected 14 footprint features, got {len(FOOTPRINT_FEATURE_COLS)}"
    )
    assert len(SECTOR_FEATURE_COLS) == 7, (
        f"Expected 7 sector features, got {len(SECTOR_FEATURE_COLS)}"
    )
    assert len(NIFTY100_SECTOR_MAP) == 100, (
        f"NIFTY100_SECTOR_MAP must cover exactly 100 symbols, got {len(NIFTY100_SECTOR_MAP)}"
    )
    invalid_sectors = set(NIFTY100_SECTOR_MAP.values()) - set(CANONICAL_SECTORS)
    assert not invalid_sectors, f"Non-canonical sector labels found: {sorted(invalid_sectors)}"

    for sec in CANONICAL_SECTORS:
        actual_cnt = sum(1 for v in NIFTY100_SECTOR_MAP.values() if v == sec)
        exp_cnt = EXPECTED_SECTOR_COUNTS[sec]
        assert actual_cnt == exp_cnt, (
            f"Sector {sec} count mismatch: expected {exp_cnt}, got {actual_cnt}"
        )

    assert_no_banned_features(ALL_FP_SECTOR_FEATURE_COLS, "v2_footprint_sector")

    if data_dir is not None and Path(data_dir).is_dir():
        csv_files = sorted(Path(data_dir).glob("NSE_*_2hour.csv"))
        if csv_files:
            disk_syms = {_symbol_from_csv_path(p) for p in csv_files}
            missing_in_map = sorted(disk_syms - set(NIFTY100_SECTOR_MAP.keys()))
            extra_in_map = sorted(set(NIFTY100_SECTOR_MAP.keys()) - disk_syms)
            assert not missing_in_map and not extra_in_map, (
                f"RL/data vs NIFTY100_SECTOR_MAP mismatch: "
                f"missing_in_map={missing_in_map}, extra_in_map={extra_in_map}"
            )


# Programmatic module-load contract assertions
validate_sector_map_contract()


# ---------------------------------------------------------------------------
# Strictly Pre-2024 CSV Loaders (Never Instantiates `Bar` for `date >= 2024-01-01`)
# ---------------------------------------------------------------------------


def _symbol_from_csv_path(csv_p: Path) -> str:
    name = csv_p.name
    if not (name.startswith("NSE_") and name.lower().endswith("_2hour.csv")):
        raise ValueError(f"Unexpected 2h CSV filename format: {name!r}")
    sym = name[4:-10].strip().upper()
    if not sym:
        raise ValueError(f"Empty symbol parsed from CSV filename: {name!r}")
    return sym


def _safe_pos_float(val: Any) -> float:
    """Return finite positive float or `0.0`."""
    if val is None:
        return 0.0
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return 0.0
    return fv if (math.isfinite(fv) and fv > 0.0) else 0.0


def _safe_finite_float(val: Any, default: float = 0.0) -> float:
    """Return finite float or `default`."""
    if val is None:
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def load_pre2024_bars_for_symbol(
    symbol: str,
    data_dir: Path = DATA_DIR,
    bar_cache: dict[str, list[Bar]] | None = None,
) -> list[Bar]:
    """Stream `NSE_{SYMBOL}_2hour.csv` skipping `date >= '2024-01-01'` BEFORE `Bar` instantiation."""
    sym = str(symbol).strip().upper()
    if bar_cache is not None and sym in bar_cache:
        return bar_cache[sym]

    csv_p = resolve_csv_path(sym, data_dir)
    if not csv_p.is_file():
        raise FileNotFoundError(f"Missing 2h CSV for {sym}: {csv_p}")

    bars: list[Bar] = []
    date_idx = COLUMNS.index("date")
    with csv_p.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            header = tuple(cell.strip() for cell in next(reader))
        except StopIteration as err:
            raise ValueError(f"Empty 2h CSV file: {csv_p}") from err
        if header != COLUMNS:
            raise ValueError(f"Unexpected columns in {csv_p.name}: {header}")
        for line_num, cells in enumerate(reader, start=2):
            if not any(cell.strip() for cell in cells):
                continue
            if len(cells) != len(COLUMNS):
                raise ValueError(
                    f"{csv_p.name} line {line_num}: expected {len(COLUMNS)} cols, got {len(cells)}"
                )
            d_str = cells[date_idx].strip()
            if d_str >= PRE_2024_CUTOFF:
                continue
            raw = {name: cells[idx] for idx, name in enumerate(COLUMNS)}
            bars.append(_bar_from_row(raw, f"{csv_p.name} line {line_num}"))

    if bars:
        max_bar_date = max(str(b.date) for b in bars)
        assert max_bar_date < PRE_2024_CUTOFF, (
            f"Post-2023 date leaked into {sym}: max_bar_date={max_bar_date}"
        )

    if bar_cache is not None:
        bar_cache[sym] = bars
    return bars


def build_pre2024_daily_close_panel(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Build strictly `< '2024-01-01'` daily close panel `(date x symbol)` across `RL/data`.

    Filters `date < '2024-01-01'` immediately upon reading each CSV before any return math.
    Forward-fills up to 10 consecutive internal missing trading days AFTER a stock's initial
    listing date (`ffill(limit=10)`), never backward-filling prior to listing.
    """
    folder = Path(data_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Data directory not found: {folder}")

    validate_sector_map_contract(folder)
    csv_files = sorted(folder.glob("NSE_*_2hour.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No NSE_*_2hour.csv files found in {folder}")

    series_by_sym: dict[str, pd.Series] = {}
    for csv_p in csv_files:
        sym = _symbol_from_csv_path(csv_p)
        df_sym = pd.read_csv(csv_p, usecols=["date", "close"])
        df_sym["date"] = df_sym["date"].astype(str).str.strip()
        df_sym = df_sym[df_sym["date"] < PRE_2024_CUTOFF]
        if df_sym.empty:
            continue
        max_d = str(df_sym["date"].max())
        assert max_d < PRE_2024_CUTOFF, f"Post-2023 date leaked in {sym}: {max_d}"
        df_sym["close"] = pd.to_numeric(df_sym["close"], errors="coerce")
        df_sym = df_sym[df_sym["close"].notna() & (df_sym["close"] > 0.0)]
        if df_sym.empty:
            continue
        daily_close = df_sym.groupby("date", sort=True)["close"].last()
        series_by_sym[sym] = daily_close

    if not series_by_sym:
        return pd.DataFrame()

    panel = pd.DataFrame(series_by_sym).sort_index()
    panel.index = panel.index.astype(str)
    assert str(panel.index.max()) < PRE_2024_CUTOFF, (
        f"Post-2023 index leaked into daily_close_panel: {panel.index.max()}"
    )
    # Forward-fill internal 1..10 day trading halts strictly after first valid listing date.
    panel = panel.ffill(limit=10)
    return panel


# ---------------------------------------------------------------------------
# 1. Upgraded Price-Level Footprint (`14` Strictly Causal Scale-Invariant Features)
# ---------------------------------------------------------------------------


def _zero_footprint_dict() -> dict[str, float]:
    return {col: 0.0 for col in FOOTPRINT_FEATURE_COLS}


def _bar_buy_sell_delta_vol(bar: Bar) -> tuple[float, float, float, float]:
    """Return `(buy_vol, sell_vol, delta_vol, total_vol)` safely for a single `Bar`."""
    bv = _safe_pos_float(bar.buy_volume)
    sv = _safe_pos_float(bar.sell_volume)
    vol = _safe_pos_float(bar.volume)
    if bv + sv > 0.0:
        return bv, sv, bv - sv, (vol if vol > 0.0 else bv + sv)

    if bar.footprint:
        fb = 0.0
        fs = 0.0
        for lv in bar.footprint:
            fb += _safe_pos_float(lv.buy)
            fs += _safe_pos_float(lv.sell)
        if fb + fs > 0.0:
            return fb, fs, fb - fs, (vol if vol > 0.0 else fb + fs)

    dv = _safe_finite_float(bar.delta, 0.0)
    return 0.0, 0.0, dv, vol


def _window_delta_ratio(window: Sequence[Bar]) -> float:
    """Cumulative delta over `window` divided by cumulative `(buy + sell)` (fallback `volume`)."""
    if not window:
        return 0.0
    cum_delta = 0.0
    cum_bs = 0.0
    cum_vol = 0.0
    for b in window:
        bv, sv, dv, tv = _bar_buy_sell_delta_vol(b)
        cum_delta += dv
        cum_bs += bv + sv
        cum_vol += tv

    denom = cum_bs if cum_bs > 0.0 else cum_vol
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float(np.clip(cum_delta / denom, -1.0, 1.0))


def _clean_sorted_levels(levels: Sequence[FootprintLevel]) -> list[FootprintLevel]:
    """Filter non-empty levels (`buy + sell > 0`), merge exact duplicate prices, sort ascending."""
    if not levels:
        return []
    by_price: dict[float, tuple[float, float]] = {}
    for lv in levels:
        p = _safe_finite_float(lv.price, float("nan"))
        if not math.isfinite(p):
            continue
        b = _safe_pos_float(lv.buy)
        s = _safe_pos_float(lv.sell)
        if b + s <= 0.0:
            continue
        if p in by_price:
            prev_b, prev_s = by_price[p]
            by_price[p] = (prev_b + b, prev_s + s)
        else:
            by_price[p] = (b, s)

    if not by_price:
        return []
    return [FootprintLevel(price=p, buy=bs[0], sell=bs[1]) for p, bs in sorted(by_price.items())]


def _find_poc_level(levels_sorted: Sequence[FootprintLevel]) -> FootprintLevel | None:
    """Return max `buy + sell` level, tie-breaking to lowest price (ULP-safe under rescaling)."""
    if not levels_sorted:
        return None
    best_lv = levels_sorted[0]
    best_vol = best_lv.buy + best_lv.sell
    for lv in levels_sorted[1:]:
        tot = lv.buy + lv.sell
        if tot > best_vol * (1.0 + _REL_TIE_TOL):
            best_vol = tot
            best_lv = lv
    return best_lv if best_vol > 0.0 else None


def _compute_10bucket_vpin(visible: Sequence[Bar], fill_idx: int) -> tuple[float, float]:
    """Compute `(fp_vpin_10b, fp_signed_vpin_10b)` walking backwards from `fill_idx`."""
    bar = visible[fill_idx]
    avg14 = _safe_pos_float(bar.avg_volume_14d)
    if avg14 > 0.0:
        v_b = avg14 / 8.0
    else:
        start_56 = max(0, fill_idx - 55)
        vols = [_safe_pos_float(b.volume) for b in visible[start_56 : fill_idx + 1]]
        vols = [v for v in vols if v > 0.0]
        v_b = (float(np.mean(vols)) / 8.0) if vols else 0.0

    if not (math.isfinite(v_b) and v_b > 0.0):
        return 0.0, 0.0

    completed_signed: list[float] = []
    cur_fill = 0.0  # fraction of current bucket filled in [0.0, 1.0)
    cur_signed = 0.0  # accumulated `(B_m - S_m) / V_b` for current bucket

    for idx in range(fill_idx, -1, -1):
        if len(completed_signed) >= 10:
            break
        b = visible[idx]
        bv, sv, _, tv = _bar_buy_sell_delta_vol(b)
        if bv + sv > 0.0:
            bar_tot = bv + sv
            signed_rate = (bv - sv) / bar_tot
        elif tv > 0.0:
            # Scale-invariant Bulk Volume Classification (BVC) fallback when `buy + sell == 0`
            span_b = _safe_finite_float(b.high) - _safe_finite_float(b.low)
            if span_b > 0.0:
                buy_frac = float(
                    np.clip((_safe_finite_float(b.close) - _safe_finite_float(b.low)) / span_b, 0.0, 1.0)
                )
            else:
                buy_frac = 0.5
            bar_tot = tv
            signed_rate = 2.0 * buy_frac - 1.0
        else:
            continue

        rem_units = bar_tot / v_b
        if not (math.isfinite(rem_units) and rem_units > 0.0):
            continue

        while rem_units > _REL_TIE_TOL and len(completed_signed) < 10:
            need_units = 1.0 - cur_fill
            if rem_units + _REL_TIE_TOL >= need_units:
                cur_signed += need_units * signed_rate
                completed_signed.append(float(np.clip(cur_signed, -1.0, 1.0)))
                rem_units = max(0.0, rem_units - need_units)
                cur_fill = 0.0
                cur_signed = 0.0
            else:
                cur_signed += rem_units * signed_rate
                cur_fill += rem_units
                rem_units = 0.0

    if not completed_signed:
        return 0.0, 0.0

    vpin = float(np.clip(np.mean([abs(x) for x in completed_signed]), 0.0, 1.0))
    signed_vpin = float(np.clip(np.mean(completed_signed), -1.0, 1.0))
    return vpin, signed_vpin


def extract_footprint_features(
    bars: Sequence[Bar],
    zone_start: int,
    zone_end: int,
    fill_idx: int,
    true_zone_low: float,
    uoc_high: float,
    fill_datr: float,
    touch_atr2h: float,
) -> dict[str, float]:
    """Extract all 14 strictly causal, scale-invariant footprint features on `bars[: fill_idx + 1]`.

    Scale-invariant within `<= 1e-12` to arbitrary positive rescalings `(price * 7.31, vol * 3.19)`
    and guaranteed zero-NaN / zero-inf on empty footprint cells or degenerate zero-range bars.
    """
    n_total = len(bars)
    fi = int(fill_idx)
    zs = int(zone_start)
    ze = int(zone_end)
    if n_total == 0 or fi < 0 or fi >= n_total:
        return _zero_footprint_dict()

    # Hard prefix causality fence: never reference `bars` beyond `fill_idx`
    visible: Sequence[Bar] = bars[: fi + 1]
    bar = visible[fi]

    datr_eff = _safe_pos_float(fill_datr)
    if datr_eff <= 0.0:
        datr_eff = _safe_pos_float(bar.datr_14)

    atr2h_eff = _safe_pos_float(touch_atr2h)
    if atr2h_eff <= 0.0:
        atr2h_eff = _safe_pos_float(bar.atr_14)

    # 1. `fp_cvd_leg_norm`: cumulative delta over `[zone_end + 1 .. fill_idx]`
    if 0 <= ze < fi:
        fp_cvd_leg_norm = _window_delta_ratio(visible[ze + 1 : fi + 1])
    else:
        fp_cvd_leg_norm = 0.0

    # 2. `fp_cvd_div_birth_to_touch`
    if 0 <= ze <= fi and datr_eff > 0.0:
        close_fill = _safe_finite_float(bar.close)
        close_ze = _safe_finite_float(visible[ze].close)
        fp_cvd_div_birth_to_touch = fp_cvd_leg_norm - math.tanh(
            (close_fill - close_ze) / (2.0 * datr_eff)
        )
    else:
        fp_cvd_div_birth_to_touch = 0.0

    # 3. `fp_cvd_approach_decel`: `[fill_idx-2..fill_idx]` vs `[fill_idx-5..fill_idx-3]`
    if fi >= 5:
        dr_last3 = _window_delta_ratio(visible[fi - 2 : fi + 1])
        dr_prev3 = _window_delta_ratio(visible[fi - 5 : fi - 2])
        fp_cvd_approach_decel = dr_last3 - dr_prev3
    else:
        fp_cvd_approach_decel = 0.0

    # Sort non-empty price levels (`buy + sell > 0`) ascending on `bars[fill_idx]`
    levels_sorted = _clean_sorted_levels(bar.footprint)
    n_lv = len(levels_sorted)

    bar_vol = _safe_pos_float(bar.volume)
    if bar_vol <= 0.0 and levels_sorted:
        bar_vol = sum(lv.buy + lv.sell for lv in levels_sorted)

    # 4, 5, 6. Diagonal 3:1 stacked buy/sell runs & net signed diagonal imbalance
    if n_lv >= 2:
        v_min = 0.02 * bar_vol
        ratio_thresh = 3.0 * (1.0 - _REL_TIE_TOL)
        vmin_thresh = v_min * (1.0 - _REL_TIE_TOL)

        max_buy_run = 0
        cur_buy_run = 0
        n_diag_buy = 0

        max_sell_run = 0
        cur_sell_run = 0
        n_diag_sell = 0

        for k in range(1, n_lv):
            b_k = levels_sorted[k].buy
            s_km1 = levels_sorted[k - 1].sell
            if b_k >= ratio_thresh * s_km1 and (b_k + s_km1) >= vmin_thresh:
                cur_buy_run += 1
                n_diag_buy += 1
                if cur_buy_run > max_buy_run:
                    max_buy_run = cur_buy_run
            else:
                cur_buy_run = 0

            s_prev = levels_sorted[k - 1].sell
            b_cur = levels_sorted[k].buy
            if s_prev >= ratio_thresh * b_cur and (s_prev + b_cur) >= vmin_thresh:
                cur_sell_run += 1
                n_diag_sell += 1
                if cur_sell_run > max_sell_run:
                    max_sell_run = cur_sell_run
            else:
                cur_sell_run = 0

        fp_stacked_buy_imb_max = float(max_buy_run)
        fp_stacked_sell_imb_max = float(max_sell_run)
        fp_signed_diag_imb_net = float(n_diag_buy - n_diag_sell) / float(max(n_lv - 1, 1))
    else:
        fp_stacked_buy_imb_max = 0.0
        fp_stacked_sell_imb_max = 0.0
        fp_signed_diag_imb_net = 0.0

    # 7. `fp_zone_band_mlofi`: multi-level OFI weighted exponentially around `[true_zone_low, uoc_high]`
    tzl_f = _safe_finite_float(true_zone_low, float("nan"))
    uh_f = _safe_finite_float(uoc_high, float("nan"))
    if levels_sorted and atr2h_eff > 0.0 and math.isfinite(tzl_f) and math.isfinite(uh_f):
        z_lo = min(tzl_f, uh_f)
        z_hi = max(tzl_f, uh_f)
        num_ofi = 0.0
        den_ofi = 0.0
        for lv in levels_sorted:
            dist_raw = max(0.0, max(z_lo - lv.price, lv.price - z_hi))
            dist_atr = dist_raw / atr2h_eff
            w = math.exp(-dist_atr / 0.5)
            num_ofi += w * (lv.buy - lv.sell)
            den_ofi += w * (lv.buy + lv.sell)
        fp_zone_band_mlofi = (
            float(np.clip(num_ofi / den_ofi, -1.0, 1.0)) if den_ofi > 0.0 else 0.0
        )
    else:
        fp_zone_band_mlofi = 0.0

    # 8 & 9. `fp_passive_wick_absorb_eff` & `fp_upper_wick_trap_eff`
    o_f = _safe_finite_float(bar.open)
    h_f = _safe_finite_float(bar.high)
    l_f = _safe_finite_float(bar.low)
    c_f = _safe_finite_float(bar.close)
    span = h_f - l_f
    if levels_sorted and span > 0.0 and bar_vol > 0.0:
        body_lo = min(o_f, c_f)
        body_hi = max(o_f, c_f)
        lower_wick_ratio = float(np.clip((body_lo - l_f) / span, 0.0, 1.0))
        upper_wick_ratio = float(np.clip((h_f - body_hi) / span, 0.0, 1.0))
        close_loc = float(np.clip((c_f - l_f) / span, 0.0, 1.0))

        lo_cut = body_lo - _REL_TIE_TOL * max(abs(body_lo), span)
        hi_cut = body_hi + _REL_TIE_TOL * max(abs(body_hi), span)

        s_lwick = 0.0
        b_lwick = 0.0
        b_uwick = 0.0
        s_uwick = 0.0
        for lv in levels_sorted:
            if lv.price < lo_cut:
                s_lwick += lv.sell
                b_lwick += lv.buy
            elif lv.price > hi_cut:
                b_uwick += lv.buy
                s_uwick += lv.sell

        fp_passive_wick_absorb_eff = (
            (max(0.0, s_lwick - b_lwick) / bar_vol) * lower_wick_ratio * close_loc
        )
        fp_upper_wick_trap_eff = (
            (max(0.0, b_uwick - s_uwick) / bar_vol) * upper_wick_ratio * (1.0 - close_loc)
        )
    else:
        fp_passive_wick_absorb_eff = 0.0
        fp_upper_wick_trap_eff = 0.0

    # 10, 11, 12. POC migration from UOC (`bars[zone_start + 1]`), close minus POC, POC delta sign
    poc_fill = _find_poc_level(levels_sorted)
    if poc_fill is not None:
        poc_tot = poc_fill.buy + poc_fill.sell
        fp_poc_delta_sign = (
            float(np.clip((poc_fill.buy - poc_fill.sell) / poc_tot, -1.0, 1.0))
            if poc_tot > 0.0
            else 0.0
        )
        if atr2h_eff > 0.0:
            fp_close_minus_poc_atr = float(
                np.clip((c_f - poc_fill.price) / atr2h_eff, -10.0, 10.0)
            )
        else:
            fp_close_minus_poc_atr = 0.0

        uoc_idx = zs + 1
        if 0 <= uoc_idx <= fi and atr2h_eff > 0.0:
            uoc_levels = _clean_sorted_levels(visible[uoc_idx].footprint)
            poc_uoc = _find_poc_level(uoc_levels)
            if poc_uoc is not None:
                fp_poc_migration_atr = float(
                    np.clip((poc_fill.price - poc_uoc.price) / atr2h_eff, -10.0, 10.0)
                )
            else:
                fp_poc_migration_atr = 0.0
        else:
            fp_poc_migration_atr = 0.0
    else:
        fp_poc_migration_atr = 0.0
        fp_close_minus_poc_atr = 0.0
        fp_poc_delta_sign = 0.0

    # 13 & 14. 10-bucket bar-reconstructed VPIN & signed VPIN
    fp_vpin_10b, fp_signed_vpin_10b = _compute_10bucket_vpin(visible, fi)

    raw_out: dict[str, float] = {
        "fp_cvd_leg_norm": fp_cvd_leg_norm,
        "fp_cvd_div_birth_to_touch": fp_cvd_div_birth_to_touch,
        "fp_cvd_approach_decel": fp_cvd_approach_decel,
        "fp_stacked_buy_imb_max": fp_stacked_buy_imb_max,
        "fp_stacked_sell_imb_max": fp_stacked_sell_imb_max,
        "fp_signed_diag_imb_net": fp_signed_diag_imb_net,
        "fp_zone_band_mlofi": fp_zone_band_mlofi,
        "fp_passive_wick_absorb_eff": fp_passive_wick_absorb_eff,
        "fp_upper_wick_trap_eff": fp_upper_wick_trap_eff,
        "fp_poc_migration_atr": fp_poc_migration_atr,
        "fp_close_minus_poc_atr": fp_close_minus_poc_atr,
        "fp_poc_delta_sign": fp_poc_delta_sign,
        "fp_vpin_10b": fp_vpin_10b,
        "fp_signed_vpin_10b": fp_signed_vpin_10b,
    }

    # Final defensive finite-float sanitization
    return {
        col: (float(val) if math.isfinite(float(val)) else 0.0)
        for col, val in raw_out.items()
    }


# ---------------------------------------------------------------------------
# 2. Strictly Causal NIFTY-100 Sector Clustering & Prior-Day Sector RS Engine
# ---------------------------------------------------------------------------


def _resolve_causal_touch_timestamps(
    df: pd.DataFrame,
    bars_by_symbol: Mapping[str, Sequence[Bar]] | None = None,
) -> pd.Series:
    """Resolve exact causal intraday touch timestamps (`return_date + ' ' + bar_time`).

    Priority per row:
      1. Exact `bars_by_symbol[symbol][fill_index]` (`f"{bar.date} {bar.time}"`).
      2. Explicit `bar_time` column (`return_date + " " + bar_time`).
      3. `return_close` column mapped back via `_OPEN_TIME_BY_CLOSE_TIME` (1-to-1 bijection on
         all 4 NSE 2-hour slots, populated on 100% of rows including `same_bar == 1`).
      4. `entry_time` fallback to `return_date + " 15:30:00"` (end-of-day guard so a row missing
         intraday time never masquerades as `00:00:00` ahead of `09:15:00` touches on that date).
    """
    if len(df) == 0:
        return pd.Series(dtype="datetime64[ns]")

    has_fill_idx = "fill_index" in df.columns
    has_bar_time = "bar_time" in df.columns
    has_ret_close = "return_close" in df.columns
    has_entry_time = "entry_time" in df.columns
    has_ret_date = "return_date" in df.columns

    ts_strings: list[str] = []
    for row_pos in range(len(df)):
        sym = str(df["symbol"].iloc[row_pos]).strip().upper()
        ret_d = (
            str(df["return_date"].iloc[row_pos]).strip()[:10]
            if has_ret_date and pd.notna(df["return_date"].iloc[row_pos])
            else ""
        )

        resolved: str | None = None
        if bars_by_symbol is not None and has_fill_idx and sym in bars_by_symbol:
            fi_raw = df["fill_index"].iloc[row_pos]
            if pd.notna(fi_raw):
                fi = int(fi_raw)
                sym_bars = bars_by_symbol[sym]
                if 0 <= fi < len(sym_bars):
                    fb = sym_bars[fi]
                    resolved = f"{fb.date} {fb.time}"

        if resolved is None and has_bar_time:
            bt_raw = df["bar_time"].iloc[row_pos]
            if pd.notna(bt_raw) and str(bt_raw).strip() and ret_d:
                resolved = f"{ret_d} {str(bt_raw).strip()}"

        if resolved is None and has_ret_close:
            rc_raw = df["return_close"].iloc[row_pos]
            if pd.notna(rc_raw):
                rc_str = str(rc_raw).strip()
                if len(rc_str) >= 19:
                    d_part = rc_str[:10]
                    t_part = rc_str[11:19]
                    open_t = _OPEN_TIME_BY_CLOSE_TIME.get(t_part, t_part)
                    resolved = f"{d_part} {open_t}"

        if resolved is None and has_entry_time:
            et_raw = df["entry_time"].iloc[row_pos]
            if pd.notna(et_raw) and str(et_raw).strip():
                resolved = str(et_raw).strip()

        if resolved is None:
            if not ret_d:
                raise ValueError(f"Row {row_pos} ({sym}) missing all touch date/timestamp fields.")
            resolved = f"{ret_d} 15:30:00"

        ts_strings.append(resolved)

    parsed = pd.to_datetime(pd.Series(ts_strings, index=df.index), errors="coerce")
    if parsed.isna().any():
        bad_i = int(np.flatnonzero(parsed.isna().to_numpy(dtype=bool))[0])
        raise ValueError(
            f"Failed to parse touch timestamp at positional row {bad_i}: {ts_strings[bad_i]!r}"
        )
    return parsed


def compute_sector_features(
    df: pd.DataFrame,
    daily_close_panel: pd.DataFrame | None = None,
    bars_by_symbol: Mapping[str, Sequence[Bar]] | None = None,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Compute `sector` metadata + all 7 strictly causal `SECTOR_FEATURE_COLS` on `df`.

    Guarantees:
      - Prior-day 20d & 5d returns read strictly `date < touch_date` and exclude `self_sym`.
      - Same-sector 3-day peer zone touches count distinct `peer_sym != self_sym` strictly in
        `[self_ts - 3 days, self_ts]` (`peer_ts <= self_ts`), never counting later same-day touches.
    """
    if "symbol" not in df.columns:
        raise ValueError("Input DataFrame must contain 'symbol' column.")

    panel = (
        daily_close_panel
        if daily_close_panel is not None
        else build_pre2024_daily_close_panel(data_dir=data_dir)
    )

    n_rows = len(df)
    if n_rows == 0:
        empty = pd.DataFrame(index=df.index)
        empty["sector"] = pd.Series(dtype=str)
        for col in SECTOR_FEATURE_COLS:
            empty[col] = pd.Series(dtype=float)
        return empty

    if not panel.empty:
        panel_dates = [str(d) for d in panel.index.tolist()]
        assert panel_dates == sorted(panel_dates), "daily_close_panel index must be sorted ascending"
        assert panel_dates[-1] < PRE_2024_CUTOFF, (
            f"Post-2023 date in daily_close_panel: {panel_dates[-1]}"
        )
        panel_syms = [str(c).strip().upper() for c in panel.columns.tolist()]
        close_mat = panel.to_numpy(dtype=float)
        sym_to_col = {s: j for j, s in enumerate(panel_syms)}

        # Precompute first valid date index per symbol to count active listed peers causally
        first_valid_pos: dict[str, int] = {}
        for j, s in enumerate(panel_syms):
            valid_rows = np.flatnonzero(np.isfinite(close_mat[:, j]) & (close_mat[:, j] > 0.0))
            if len(valid_rows) > 0:
                first_valid_pos[s] = int(valid_rows[0])
    else:
        panel_dates = []
        panel_syms = []
        close_mat = np.empty((0, 0), dtype=float)
        sym_to_col = {}
        first_valid_pos = {}

    syms = df["symbol"].astype(str).str.strip().str.upper().to_numpy()
    unknown_syms = sorted({str(s) for s in syms if str(s) not in NIFTY100_SECTOR_MAP})
    if unknown_syms:
        raise KeyError(f"Symbols missing from NIFTY100_SECTOR_MAP: {unknown_syms}")

    sectors = np.array([NIFTY100_SECTOR_MAP[str(s)] for s in syms], dtype=object)
    touch_ts = _resolve_causal_touch_timestamps(df, bars_by_symbol=bars_by_symbol)
    touch_ns = touch_ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    touch_dates = touch_ts.dt.strftime("%Y-%m-%d").to_numpy()
    assert str(np.max(touch_dates)) < PRE_2024_CUTOFF, (
        f"Post-2023 touch date detected: {np.max(touch_dates)}"
    )

    # Precompute column index lists per sector in `close_mat`
    sec_to_panel_cols: dict[str, np.ndarray] = {}
    for sec in CANONICAL_SECTORS:
        cols_idx = [sym_to_col[m] for m in _SECTOR_MEMBERS[sec] if m in sym_to_col]
        sec_to_panel_cols[sec] = np.asarray(cols_idx, dtype=int)

    sec_peer_rs_20d = np.zeros(n_rows, dtype=float)
    stock_vs_sec_pullback_5d = np.zeros(n_rows, dtype=float)
    active_peer_counts = np.zeros(n_rows, dtype=int)

    # Cache per `(prior_idx)` cross-sectional 20d & 5d return vectors to avoid redundant math
    ret20_cache: dict[int, np.ndarray] = {}
    ret5_cache: dict[int, np.ndarray] = {}

    def _get_ret_vec(prior_idx: int, lag: int, cache: dict[int, np.ndarray]) -> np.ndarray:
        if prior_idx in cache:
            return cache[prior_idx]
        c_now = close_mat[prior_idx]
        c_lag = close_mat[prior_idx - lag]
        ok = np.isfinite(c_now) & np.isfinite(c_lag) & (c_now > 0.0) & (c_lag > 0.0)
        vec = np.full(len(panel_syms), np.nan, dtype=float)
        vec[ok] = c_now[ok] / c_lag[ok] - 1.0
        cache[prior_idx] = vec
        return vec

    for i in range(n_rows):
        s_sym = str(syms[i])
        sec = str(sectors[i])
        t_date = str(touch_dates[i])
        self_col = sym_to_col.get(s_sym, -1)

        # Strictly prior completed trading day: `panel_dates[p_idx] < t_date`
        p_idx = bisect_left(panel_dates, t_date) - 1
        if p_idx >= 0:
            assert panel_dates[p_idx] < t_date, (
                f"Prior-day date fence violated: {panel_dates[p_idx]} >= {t_date}"
            )
            n_act = sum(
                1
                for m in _SECTOR_MEMBERS[sec]
                if m != s_sym and m in first_valid_pos and first_valid_pos[m] <= p_idx
            )
            active_peer_counts[i] = n_act
        else:
            active_peer_counts[i] = max(0, len(_SECTOR_MEMBERS[sec]) - 1)

        sec_cols = sec_to_panel_cols[sec]
        peer_cols = sec_cols[sec_cols != self_col]

        # 1. `sec_peer_rs_20d` (leave-one-out sector peers minus leave-one-out NIFTY-100)
        if p_idx >= 20 and len(peer_cols) > 0:
            r20 = _get_ret_vec(p_idx, 20, ret20_cache)
            peer_r20 = r20[peer_cols]
            peer_r20 = peer_r20[np.isfinite(peer_r20)]
            if len(peer_r20) > 0:
                mkt_mask = np.isfinite(r20)
                if self_col >= 0:
                    mkt_mask[self_col] = False
                mkt_r20 = r20[mkt_mask]
                if len(mkt_r20) > 0:
                    sec_peer_rs_20d[i] = float(np.median(peer_r20) - np.median(mkt_r20))

        # 2. `stock_vs_sec_pullback_5d` (`self_prior_5d_ret - sec_peer_prior_5d_med_ret`)
        if p_idx >= 5 and self_col >= 0 and len(peer_cols) > 0:
            r5 = _get_ret_vec(p_idx, 5, ret5_cache)
            self_r5 = r5[self_col]
            if np.isfinite(self_r5):
                peer_r5 = r5[peer_cols]
                peer_r5 = peer_r5[np.isfinite(peer_r5)]
                if len(peer_r5) > 0:
                    stock_vs_sec_pullback_5d[i] = float(self_r5 - np.median(peer_r5))

    # 3. `sec_peer_zone_touches_3d`: distinct same-sector peers in `[self_ts - 3d, self_ts]`
    three_days_ns = int(pd.Timedelta(days=3).value)
    sec_peer_zone_touches_3d = np.zeros(n_rows, dtype=float)

    # Group indices by sector and sort chronologically by `touch_ns` for fast exact window scan
    for sec in CANONICAL_SECTORS:
        sec_idx = np.flatnonzero(sectors == sec)
        if len(sec_idx) <= 1:
            continue
        order = np.argsort(touch_ns[sec_idx], kind="mergesort")
        sorted_idx = sec_idx[order]
        sorted_ns = touch_ns[sorted_idx]
        sorted_syms = syms[sorted_idx]

        left = 0
        right = 0
        m_sec = len(sorted_idx)
        for pos in range(m_sec):
            cur_ns = sorted_ns[pos]
            min_ns = cur_ns - three_days_ns
            # Advance `right` to include all events with timestamp `<= cur_ns` (including same-timestamp ties)
            while right < m_sec and sorted_ns[right] <= cur_ns:
                right += 1
            while left < right and sorted_ns[left] < min_ns:
                left += 1

            self_sym_here = sorted_syms[pos]
            distinct_peers = {
                sorted_syms[k]
                for k in range(left, right)
                if sorted_syms[k] != self_sym_here
            }
            sec_peer_zone_touches_3d[sorted_idx[pos]] = float(len(distinct_peers))

    denom_peers = np.maximum(
        np.maximum(active_peer_counts.astype(float), sec_peer_zone_touches_3d),
        1.0,
    )
    sec_peer_touch_share_3d = sec_peer_zone_touches_3d / denom_peers
    is_sec_rollover_1_2 = np.where(
        (sec_peer_zone_touches_3d >= 1.0) & (sec_peer_zone_touches_3d <= 2.0),
        1.0,
        0.0,
    )
    is_washout_ge3 = np.where(sec_peer_zone_touches_3d >= 3.0, 1.0, 0.0)
    sec_weak_regime_flag = np.where(sec_peer_rs_20d < 0.0, 1.0, 0.0)

    out = pd.DataFrame(index=df.index)
    out["sector"] = sectors.astype(str)
    out["sec_peer_rs_20d"] = np.nan_to_num(sec_peer_rs_20d, nan=0.0, posinf=0.0, neginf=0.0)
    out["stock_vs_sec_pullback_5d"] = np.nan_to_num(
        stock_vs_sec_pullback_5d, nan=0.0, posinf=0.0, neginf=0.0
    )
    out["sec_peer_zone_touches_3d"] = sec_peer_zone_touches_3d
    out["sec_peer_touch_share_3d"] = np.clip(sec_peer_touch_share_3d, 0.0, 1.0)
    out["is_sec_rollover_1_2"] = is_sec_rollover_1_2
    out["is_washout_ge3"] = is_washout_ge3
    out["sec_weak_regime_flag"] = sec_weak_regime_flag
    return out


# ---------------------------------------------------------------------------
# 3. Portfolio Simulator with Sector-Weakness Concurrency Guardrail
# ---------------------------------------------------------------------------


def simulate_sector_capped_concurrency(
    df: pd.DataFrame,
    return_col: str,
    start_col: str,
    end_col: str,
    sector_col: str = "sector",
    weak_flag_col: str = "sec_weak_regime_flag",
    max_open: int = 8,
    n_trials: int = 1,
    weight_col: str | None = None,
) -> dict[str, Any]:
    """Chronological simulator enforcing `open <= max_open` AND `open_in_sector <= 1` (weak) / `<= 2` (normal).

    Matches all `quant_ml_utils.simulate_capped_concurrency` keys while adding `n_skipped_sector`.
    """
    if df is None or len(df) == 0 or return_col not in df.columns:
        empty_stats = compute_portfolio_stats(np.zeros(0, dtype=float), n_trials=n_trials)
        return {
            **empty_stats,
            "max_open_limit": int(max_open),
            "peak_concurrent": 0,
            "peak_concurrent_uncapped": 0,
            "n_candidates": 0,
            "n_skipped_cap": 0,
            "n_skipped_sector": 0,
            "accepted_indices": [],
        }

    sub = df.copy()
    valid = pd.to_numeric(sub[return_col], errors="coerce").notna()
    if start_col in sub.columns:
        valid = valid & sub[start_col].notna() & (sub[start_col].astype(str).str.strip() != "")
    if end_col in sub.columns:
        valid = valid & sub[end_col].notna() & (sub[end_col].astype(str).str.strip() != "")
    sub = sub.loc[valid].copy()
    if len(sub) == 0:
        empty_stats = compute_portfolio_stats(np.zeros(0, dtype=float), n_trials=n_trials)
        return {
            **empty_stats,
            "max_open_limit": int(max_open),
            "peak_concurrent": 0,
            "peak_concurrent_uncapped": 0,
            "n_candidates": 0,
            "n_skipped_cap": 0,
            "n_skipped_sector": 0,
            "accepted_indices": [],
        }

    starts_parsed = pd.to_datetime(sub[start_col], errors="coerce")
    ends_parsed = pd.to_datetime(sub[end_col], errors="coerce")
    if starts_parsed.isna().any() or ends_parsed.isna().any():
        sub["_sim_start_ord"] = pd.to_numeric(sub[start_col], errors="coerce").to_numpy(dtype=float)
        sub["_sim_end_ord"] = pd.to_numeric(sub[end_col], errors="coerce").to_numpy(dtype=float)
    else:
        sub["_sim_start_ord"] = starts_parsed.astype("int64").to_numpy()
        sub["_sim_end_ord"] = ends_parsed.astype("int64").to_numpy()

    sort_cols = ["_sim_start_ord"] + (["symbol"] if "symbol" in sub.columns else [])
    sub = sub.sort_values(sort_cols, kind="mergesort")

    start_vals = sub["_sim_start_ord"].to_numpy()
    end_vals = sub["_sim_end_ord"].to_numpy()

    if sector_col in sub.columns:
        sec_vals = sub[sector_col].astype(str).str.strip().to_numpy()
    elif "symbol" in sub.columns:
        sec_vals = np.array(
            [
                NIFTY100_SECTOR_MAP.get(str(s).strip().upper(), "UNKNOWN")
                for s in sub["symbol"].tolist()
            ],
            dtype=object,
        )
    else:
        sec_vals = np.full(len(sub), "UNKNOWN", dtype=object)

    if weak_flag_col in sub.columns:
        weak_vals = (
            pd.to_numeric(sub[weak_flag_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            >= 0.5
        )
    elif "sec_peer_rs_20d" in sub.columns:
        weak_vals = (
            pd.to_numeric(sub["sec_peer_rs_20d"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            < 0.0
        )
    else:
        weak_vals = np.zeros(len(sub), dtype=bool)

    # Uncapped concurrency peak
    active_uncapped: list[Any] = []
    peak_uncapped = 0
    for s_val, e_val in zip(start_vals, end_vals):
        active_uncapped = [ev for ev in active_uncapped if ev > s_val]
        active_uncapped.append(max(e_val, s_val))
        if len(active_uncapped) > peak_uncapped:
            peak_uncapped = len(active_uncapped)

    # Enforced `Max-8` + sector-weakness cap (`<= 1` weak, `<= 2` normal)
    active_open: list[tuple[Any, str]] = []
    peak_capped = 0
    n_skipped_cap = 0
    n_skipped_sector = 0
    accepted_indices: list[Any] = []
    accepted_r: list[float] = []
    accepted_w: list[float] = []

    r_arr = pd.to_numeric(sub[return_col], errors="coerce").to_numpy(dtype=float)
    w_arr = (
        pd.to_numeric(sub[weight_col], errors="coerce").to_numpy(dtype=float)
        if (weight_col is not None and weight_col in sub.columns)
        else None
    )

    for pos, (orig_idx, s_val, e_val) in enumerate(
        zip(sub.index.tolist(), start_vals, end_vals)
    ):
        active_open = [(ev, o_sec) for (ev, o_sec) in active_open if ev > s_val]
        if len(active_open) >= int(max_open):
            n_skipped_cap += 1
            continue

        sec_here = str(sec_vals[pos])
        sec_cap = 1 if bool(weak_vals[pos]) else 2
        cur_sec_open = sum(1 for (_, o_sec) in active_open if o_sec == sec_here)
        if cur_sec_open >= sec_cap:
            n_skipped_sector += 1
            continue

        active_open.append((max(e_val, s_val), sec_here))
        if len(active_open) > peak_capped:
            peak_capped = len(active_open)
        accepted_indices.append(orig_idx)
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
        "n_candidates": int(len(sub)),
        "n_skipped_cap": int(n_skipped_cap),
        "n_skipped_sector": int(n_skipped_sector),
        "accepted_indices": accepted_indices,
    }


# ---------------------------------------------------------------------------
# 4. Full Pre-2024 Dataset Builder & Self-Check Verification Suite
# ---------------------------------------------------------------------------


def _assert_base_pre2024_contract(base_df: pd.DataFrame) -> None:
    required = set(COMPOSITE_KEY_COLS) | {
        "fill_index",
        "return_date",
        "true_zone_low",
        "uoc_high",
        "fill_datr",
        "cb_touch_atr2h",
    }
    missing = sorted(required - set(base_df.columns))
    if missing:
        raise ValueError(f"Base dataset missing required columns: {missing}")

    dups = int(base_df.duplicated(subset=COMPOSITE_KEY_COLS).sum())
    assert dups == 0, f"Duplicate COMPOSITE_KEY_COLS in base dataset: {dups}"

    for col in ("decided_at", "return_date", "return_close", "appr_date"):
        if col in base_df.columns:
            max_v = str(base_df[col].astype(str).max())
            assert max_v < PRE_2024_CUTOFF, (
                f"Base dataset violated pre-2024 fence on {col}: {max_v}"
            )


def build_footprint_sector_dataset(
    base_df: pd.DataFrame,
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, dict[str, list[Bar]], pd.DataFrame]:
    """Compute all 14 footprint features + 7 sector features + `sector` keyed by `COMPOSITE_KEY_COLS`."""
    _assert_base_pre2024_contract(base_df)
    validate_sector_map_contract(data_dir)

    bar_cache: dict[str, list[Bar]] = {}
    unique_syms = sorted(base_df["symbol"].astype(str).str.strip().str.upper().unique().tolist())
    for sym in unique_syms:
        bars = load_pre2024_bars_for_symbol(sym, data_dir=data_dir, bar_cache=bar_cache)
        assert len(bars) > 0, f"Zero pre-2024 bars loaded for {sym}"

    fp_rows: list[dict[str, float]] = []
    syms = base_df["symbol"].astype(str).str.strip().str.upper().to_numpy()
    z_starts = pd.to_numeric(base_df["zone_start"], errors="raise").to_numpy(dtype=int)
    z_ends = pd.to_numeric(base_df["zone_end"], errors="raise").to_numpy(dtype=int)
    fill_idxs = pd.to_numeric(base_df["fill_index"], errors="raise").to_numpy(dtype=int)
    tzls = pd.to_numeric(base_df["true_zone_low"], errors="coerce").to_numpy(dtype=float)
    uhs = pd.to_numeric(base_df["uoc_high"], errors="coerce").to_numpy(dtype=float)
    fdatrs = pd.to_numeric(base_df["fill_datr"], errors="coerce").to_numpy(dtype=float)
    tatrs = pd.to_numeric(base_df["cb_touch_atr2h"], errors="coerce").to_numpy(dtype=float)

    for i in range(len(base_df)):
        sym_bars = bar_cache[str(syms[i])]
        fi = int(fill_idxs[i])
        assert 0 <= fi < len(sym_bars), (
            f"Row {i} ({syms[i]}): fill_index={fi} out of pre-2024 bar bounds ({len(sym_bars)})"
        )
        assert str(sym_bars[fi].date) < PRE_2024_CUTOFF, (
            f"Row {i} ({syms[i]}): fill bar date {sym_bars[fi].date} >= {PRE_2024_CUTOFF}"
        )
        fp_feats = extract_footprint_features(
            bars=sym_bars,
            zone_start=int(z_starts[i]),
            zone_end=int(z_ends[i]),
            fill_idx=fi,
            true_zone_low=float(tzls[i]),
            uoc_high=float(uhs[i]),
            fill_datr=float(fdatrs[i]),
            touch_atr2h=float(tatrs[i]),
        )
        fp_rows.append(fp_feats)

    fp_df = pd.DataFrame(fp_rows, index=base_df.index)[FOOTPRINT_FEATURE_COLS]
    daily_panel = build_pre2024_daily_close_panel(data_dir=data_dir)
    sec_df = compute_sector_features(
        df=base_df,
        daily_close_panel=daily_panel,
        bars_by_symbol=bar_cache,
        data_dir=data_dir,
    )

    out_cols = list(COMPOSITE_KEY_COLS) + ["sector"] + FOOTPRINT_FEATURE_COLS + SECTOR_FEATURE_COLS
    out = pd.concat(
        [
            base_df[COMPOSITE_KEY_COLS].copy(),
            sec_df[["sector"]],
            fp_df[FOOTPRINT_FEATURE_COLS],
            sec_df[SECTOR_FEATURE_COLS],
        ],
        axis=1,
    )[out_cols]
    return out, bar_cache, daily_panel


def _scale_bar(bar: Bar, price_mult: float, vol_mult: float) -> Bar:
    """Return a rescaled copy of `bar` multiplying all prices by `price_mult` and volumes by `vol_mult`."""
    scaled_fp = tuple(
        FootprintLevel(
            price=float(lv.price) * price_mult,
            buy=float(lv.buy) * vol_mult,
            sell=float(lv.sell) * vol_mult,
        )
        for lv in bar.footprint
    )
    return Bar(
        interval=bar.interval,
        date=bar.date,
        time=bar.time,
        open=float(bar.open) * price_mult,
        high=float(bar.high) * price_mult,
        low=float(bar.low) * price_mult,
        close=float(bar.close) * price_mult,
        volume=float(bar.volume) * vol_mult,
        upper_wick_pct=bar.upper_wick_pct,
        lower_wick_pct=bar.lower_wick_pct,
        body_pct=bar.body_pct,
        tr=float(bar.tr) * price_mult,
        atr_14=(float(bar.atr_14) * price_mult) if bar.atr_14 is not None else None,
        datr_14=(float(bar.datr_14) * price_mult) if bar.datr_14 is not None else None,
        avg_volume_14d=(
            (float(bar.avg_volume_14d) * vol_mult) if bar.avg_volume_14d is not None else None
        ),
        ema_20=(float(bar.ema_20) * price_mult) if bar.ema_20 is not None else None,
        ema_50=(float(bar.ema_50) * price_mult) if bar.ema_50 is not None else None,
        buy_volume=float(bar.buy_volume) * vol_mult,
        sell_volume=float(bar.sell_volume) * vol_mult,
        delta=float(bar.delta) * vol_mult,
        footprint=scaled_fp,
    )


def _corrupt_future_bar(bar: Bar) -> Bar:
    """Create an extreme corrupted bar to prove `bars[fill_idx + 1:]` is never read."""
    return _scale_bar(bar, price_mult=999.9, vol_mult=777.7)


def run_internal_self_checks(
    base_df: pd.DataFrame,
    out_df: pd.DataFrame,
    bar_cache: Mapping[str, Sequence[Bar]],
    daily_panel: pd.DataFrame,
    data_dir: Path = DATA_DIR,
    price_scale: float = 7.31,
    vol_scale: float = 3.19,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Run all mandatory Gate-0 self-checks on `v2_footprint_sector.py`."""
    validate_sector_map_contract(data_dir)
    assert len(out_df) == len(base_df), f"Row count mismatch: {len(out_df)} != {len(base_df)}"
    assert int(out_df.duplicated(subset=COMPOSITE_KEY_COLS).sum()) == 0

    # 1. Zero NaN/inf & strict mathematical bounds across all 2,801 x 21 cells
    feat_mat = out_df[ALL_FP_SECTOR_FEATURE_COLS].to_numpy(dtype=float)
    n_nan = int(np.isnan(feat_mat).sum())
    n_inf = int(np.isinf(feat_mat).sum())
    assert n_nan == 0 and n_inf == 0, f"Found NaN={n_nan} or inf={n_inf} in output features!"
    assert int(out_df["sector"].isna().sum()) == 0
    assert set(out_df["sector"].unique()).issubset(set(CANONICAL_SECTORS))

    for unit_col in (
        "fp_cvd_leg_norm",
        "fp_signed_diag_imb_net",
        "fp_zone_band_mlofi",
        "fp_poc_delta_sign",
        "fp_signed_vpin_10b",
    ):
        arr = out_df[unit_col].to_numpy(dtype=float)
        assert float(np.min(arr)) >= -1.0 - tol and float(np.max(arr)) <= 1.0 + tol, (
            f"{unit_col} out of [-1, 1]: [{np.min(arr)}, {np.max(arr)}]"
        )
    for unit01_col in ("fp_vpin_10b", "sec_peer_touch_share_3d"):
        arr = out_df[unit01_col].to_numpy(dtype=float)
        assert float(np.min(arr)) >= -tol and float(np.max(arr)) <= 1.0 + tol, (
            f"{unit01_col} out of [0, 1]: [{np.min(arr)}, {np.max(arr)}]"
        )

    # Single-stock sector (`REALTY: DLF`) must have 0.0 peer metrics
    dlf_mask = out_df["symbol"].astype(str).str.upper() == "DLF"
    if bool(dlf_mask.any()):
        for p_col in ("sec_peer_rs_20d", "stock_vs_sec_pullback_5d", "sec_peer_zone_touches_3d"):
            assert float(np.max(np.abs(out_df.loc[dlf_mask, p_col].to_numpy(dtype=float)))) == 0.0

    # 2. Scale invariance (`price * 7.31` & `volume * 3.19` <= 1e-12) + Prefix truncation (`<= 1e-12`)
    sample_positions = np.linspace(0, len(base_df) - 1, min(32, len(base_df)), dtype=int)
    max_scale_diff = 0.0
    max_trunc_diff = 0.0

    for pos in sample_positions:
        row = base_df.iloc[int(pos)]
        sym = str(row["symbol"]).strip().upper()
        zs = int(row["zone_start"])
        ze = int(row["zone_end"])
        fi = int(row["fill_index"])
        tzl = float(row["true_zone_low"])
        uh = float(row["uoc_high"])
        fdatr = float(row["fill_datr"])
        tatr = float(row["cb_touch_atr2h"])
        full_bars = bar_cache[sym]

        f_full = extract_footprint_features(full_bars, zs, ze, fi, tzl, uh, fdatr, tatr)

        # Prefix truncation + future bar corruption check
        prefix_bars = list(full_bars[: fi + 1])
        f_trunc = extract_footprint_features(prefix_bars, zs, ze, fi, tzl, uh, fdatr, tatr)
        corrupted_bars = prefix_bars + [_corrupt_future_bar(b) for b in full_bars[fi + 1 : fi + 6]]
        f_corrupt = extract_footprint_features(corrupted_bars, zs, ze, fi, tzl, uh, fdatr, tatr)

        for col in FOOTPRINT_FEATURE_COLS:
            d_tr = max(abs(f_full[col] - f_trunc[col]), abs(f_full[col] - f_corrupt[col]))
            if d_tr > max_trunc_diff:
                max_trunc_diff = d_tr

        # Price * 7.31 and Volume * 3.19 scale invariance on prefix slice
        scaled_bars = [_scale_bar(b, price_scale, vol_scale) for b in prefix_bars]
        f_scaled = extract_footprint_features(
            scaled_bars,
            zs,
            ze,
            fi,
            tzl * price_scale,
            uh * price_scale,
            fdatr * price_scale,
            tatr * price_scale,
        )
        for col in FOOTPRINT_FEATURE_COLS:
            d_sc = abs(f_full[col] - f_scaled[col])
            if d_sc > max_scale_diff:
                max_scale_diff = d_sc

    # Synthetic edge-case footprint tests: empty footprint, BVC fallback, exact 3:1 & POC ties, tiny vol
    synth_bars = [
        Bar(
            interval="2hour",
            date="2022-05-10",
            time="09:15:00",
            open=100.0,
            high=102.0,
            low=98.0,
            close=101.0,
            volume=1e-4,
            upper_wick_pct=25.0,
            lower_wick_pct=50.0,
            body_pct=25.0,
            tr=4.0,
            atr_14=2.0,
            datr_14=4.0,
            avg_volume_14d=4e-4,
            ema_20=100.0,
            ema_50=99.0,
            buy_volume=0.0,
            sell_volume=0.0,
            delta=0.0,
            footprint=(),  # Empty footprint + zero buy/sell -> triggers BVC fallback cleanly
        ),
        Bar(
            interval="2hour",
            date="2022-05-10",
            time="11:15:00",
            open=100.0,
            high=103.0,
            low=97.0,
            close=102.0,
            volume=1e-3,
            upper_wick_pct=16.67,
            lower_wick_pct=50.0,
            body_pct=33.33,
            tr=6.0,
            atr_14=2.0,
            datr_14=4.0,
            avg_volume_14d=4e-4,
            ema_20=100.5,
            ema_50=99.5,
            buy_volume=6e-4,
            sell_volume=4e-4,
            delta=2e-4,
            footprint=(
                FootprintLevel(98.0, 1e-4, 3e-4),   # total 4e-4 (tied POC -> lowest price 98.0 wins!)
                FootprintLevel(99.0, 9e-4, 1e-4),   # exact 3:1 buy imb vs 98.0 sell (9e-4 == 3 * 3e-4)
                FootprintLevel(101.0, 2.4e-4, 1.6e-4),  # total 4e-4
            ),
        ),
        Bar(
            interval="2hour",
            date="2022-05-10",
            time="13:15:00",
            open=100.5,
            high=101.5,
            low=98.0,
            close=101.0,
            volume=1e-3,
            upper_wick_pct=14.29,
            lower_wick_pct=71.43,
            body_pct=14.29,
            tr=3.5,
            atr_14=2.0,
            datr_14=4.0,
            avg_volume_14d=4e-4,
            ema_20=100.6,
            ema_50=99.6,
            buy_volume=4e-4,
            sell_volume=6e-4,
            delta=-2e-4,
            footprint=(
                FootprintLevel(98.5, 0.5e-4, 3.5e-4),  # lower wick passive absorption + tied 4e-4 POC
                FootprintLevel(99.5, 1.5e-4, 0.5e-4),  # exact 3:1 buy imb vs 98.5 sell? 1.5 < 10.5
                FootprintLevel(100.5, 1.5e-4, 0.5e-4),  # exact 3:1 buy imb vs 99.5 sell (1.5 == 3 * 0.5)!
                FootprintLevel(101.2, 1.8e-4, 2.2e-4),  # tied 4e-4 POC at higher price
            ),
        ),
    ]
    f_syn = extract_footprint_features(synth_bars, 0, 1, 2, 98.0, 100.5, 4.0, 2.0)
    f_syn_sc = extract_footprint_features(
        [_scale_bar(b, price_scale, vol_scale) for b in synth_bars],
        0,
        1,
        2,
        98.0 * price_scale,
        100.5 * price_scale,
        4.0 * price_scale,
        2.0 * price_scale,
    )
    for col in FOOTPRINT_FEATURE_COLS:
        assert math.isfinite(f_syn[col]) and math.isfinite(f_syn_sc[col])
        max_scale_diff = max(max_scale_diff, abs(f_syn[col] - f_syn_sc[col]))

    assert max_scale_diff <= tol, (
        f"Footprint scale invariance violated ({price_scale}x / {vol_scale}x): "
        f"max_abs_diff={max_scale_diff:.3e} > {tol:.1e}"
    )
    assert max_trunc_diff <= tol, (
        f"Footprint prefix truncation violated: max_abs_diff={max_trunc_diff:.3e} > {tol:.1e}"
    )

    # 3. Strict same-day intraday `peer_ts <= self_ts` & prior-day daily return causality check
    synth_sec_df = pd.DataFrame(
        [
            # Intentional reverse row order to verify timestamp sorting rather than DataFrame order
            {
                "symbol": "ICICIBANK",
                "return_date": "2021-06-15",
                "return_close": "2021-06-15 15:30:00",  # bar open 15:15:00 (latest)
            },
            {
                "symbol": "AXISBANK",
                "return_date": "2021-06-15",
                "return_close": "2021-06-15 13:15:00",  # bar open 11:15:00 (middle, entry_time NaN)
            },
            {
                "symbol": "SBIN",
                "return_date": "2021-06-15",
                "return_close": "2021-06-15 11:15:00",  # bar open 09:15:00 (earliest)
            },
        ]
    )
    sec_syn_out = compute_sector_features(synth_sec_df, daily_close_panel=daily_panel)
    # SBIN (09:15) must see 0 peers; AXISBANK (11:15) must see 1 (SBIN); ICICIBANK (15:15) must see 2
    assert float(sec_syn_out.iloc[2]["sec_peer_zone_touches_3d"]) == 0.0, (
        f"Same-day future peer leaked into 09:15 touch: {sec_syn_out.iloc[2]['sec_peer_zone_touches_3d']}"
    )
    assert float(sec_syn_out.iloc[1]["sec_peer_zone_touches_3d"]) == 1.0, (
        f"11:15 touch expected 1 earlier peer, got {sec_syn_out.iloc[1]['sec_peer_zone_touches_3d']}"
    )
    assert float(sec_syn_out.iloc[0]["sec_peer_zone_touches_3d"]) == 2.0, (
        f"15:15 touch expected 2 earlier peers, got {sec_syn_out.iloc[0]['sec_peer_zone_touches_3d']}"
    )

    # Corrupt daily_panel on `date >= '2021-06-15'` and verify zero change in `sec_peer_rs_20d` / `5d`
    panel_mut = daily_panel.copy()
    panel_mut.loc[panel_mut.index >= "2021-06-15"] = panel_mut.loc[panel_mut.index >= "2021-06-15"] * 50.0
    sec_syn_mut = compute_sector_features(synth_sec_df, daily_close_panel=panel_mut)
    max_sec_future_diff = float(
        np.max(
            np.abs(
                sec_syn_out[SECTOR_FEATURE_COLS].to_numpy(dtype=float)
                - sec_syn_mut[SECTOR_FEATURE_COLS].to_numpy(dtype=float)
            )
        )
    )
    assert max_sec_future_diff == 0.0, (
        f"Same/future-day close leaked into sector features: diff={max_sec_future_diff:.3e}"
    )

    # Timestamp-prefix truncation check on real dataset at midpoint timestamp
    all_ts = _resolve_causal_touch_timestamps(base_df, bars_by_symbol=bar_cache)
    mid_ts = all_ts.sort_values().iloc[len(all_ts) // 2]
    keep_mask = (all_ts <= mid_ts).to_numpy(dtype=bool)
    sub_base = base_df.loc[keep_mask].copy()
    sub_sec = compute_sector_features(
        sub_base, daily_close_panel=daily_panel, bars_by_symbol=bar_cache
    )
    max_sec_trunc_diff = float(
        np.max(
            np.abs(
                out_df.loc[keep_mask, SECTOR_FEATURE_COLS].to_numpy(dtype=float)
                - sub_sec[SECTOR_FEATURE_COLS].to_numpy(dtype=float)
            )
        )
    )
    assert max_sec_trunc_diff <= tol, (
        f"Sector timestamp truncation invariance violated: max_abs_diff={max_sec_trunc_diff:.3e}"
    )

    # 4. Sector-capped concurrency simulator check
    synth_port = pd.DataFrame(
        [
            {"symbol": "SBIN", "sector": "FIN", "sec_weak_regime_flag": 1.0, "s": "2021-01-04 09:15:00", "e": "2021-01-10 15:15:00", "r": 1.0},
            {"symbol": "AXISBANK", "sector": "FIN", "sec_weak_regime_flag": 1.0, "s": "2021-01-05 09:15:00", "e": "2021-01-10 15:15:00", "r": -1.0},
            {"symbol": "INFY", "sector": "IT", "sec_weak_regime_flag": 0.0, "s": "2021-01-05 09:15:00", "e": "2021-01-10 15:15:00", "r": 0.5},
            {"symbol": "TCS", "sector": "IT", "sec_weak_regime_flag": 0.0, "s": "2021-01-06 09:15:00", "e": "2021-01-10 15:15:00", "r": 0.8},
            {"symbol": "WIPRO", "sector": "IT", "sec_weak_regime_flag": 0.0, "s": "2021-01-07 09:15:00", "e": "2021-01-10 15:15:00", "r": -0.5},
        ]
    )
    sim_res = simulate_sector_capped_concurrency(
        synth_port, return_col="r", start_col="s", end_col="e", max_open=8
    )
    # AXISBANK skipped (weak FIN cap=1) and WIPRO skipped (normal IT cap=2) -> n=3 accepted, n_skipped_sector=2
    assert sim_res["n"] == 3 and sim_res["n_skipped_sector"] == 2 and sim_res["n_skipped_cap"] == 0

    return {
        "n_rows": int(len(out_df)),
        "sector_map_len": int(len(NIFTY100_SECTOR_MAP)),
        "n_nan": n_nan,
        "n_inf": n_inf,
        "max_scale_diff": float(max_scale_diff),
        "max_trunc_diff": float(max_trunc_diff),
        "max_sec_trunc_diff": float(max_sec_trunc_diff),
        "max_sec_future_diff": float(max_sec_future_diff),
    }


# ---------------------------------------------------------------------------
# 5. Diagnostic Tables (U-Shaped Sector Touch Clustering & Cost-Clean ICs)
# ---------------------------------------------------------------------------


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < 15:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        res = spearmanr(x[ok], y[ok])
        rho = float(res.statistic)
    return rho if math.isfinite(rho) else 0.0


def format_diagnostic_report(
    base_df: pd.DataFrame,
    fp_sec_df: pd.DataFrame,
    checks: Mapping[str, Any],
    elapsed_sec: float,
    output_path: Path,
) -> str:
    """Format clean diagnostic summary tables for CLI stdout."""
    merged = pd.concat(
        [
            base_df.reset_index(drop=True),
            fp_sec_df.drop(columns=COMPOSITE_KEY_COLS).reset_index(drop=True),
        ],
        axis=1,
    )

    act_mask = pd.to_numeric(merged["is_actionable_l1"], errors="coerce").fillna(0).astype(int) == 1
    std_mask = act_mask & (
        pd.to_numeric(merged["is_std_or_aplus"], errors="coerce").fillna(0).astype(int) == 1
    )

    lines: list[str] = []
    sep = "=" * 112
    sub_sep = "-" * 112
    lines.append(sep)
    lines.append(
        "V2 PHASE B — UPGRADED SIGNED FOOTPRINT (14), 10-BUCKET VPIN & NIFTY-100 SECTOR CLUSTERING (7)"
    )
    lines.append(sep)
    lines.append(
        f"Output File         : {output_path} ({checks['n_rows']} rows x {len(fp_sec_df.columns)} cols)"
    )
    lines.append(
        f"Runtime             : {elapsed_sec:.2f}s | Date Fence: Strictly < {PRE_2024_CUTOFF}"
    )
    lines.append(
        f"Self-Checks [PASS]  : SectorMap={checks['sector_map_len']}/100 | NaN/Inf={checks['n_nan']}/{checks['n_inf']} | "
        f"Scale(7.31x/3.19x)={checks['max_scale_diff']:.3e} | FP_Trunc={checks['max_trunc_diff']:.3e} | "
        f"Sec_Trunc={checks['max_sec_trunc_diff']:.3e} | PriorDayFence={checks['max_sec_future_diff']:.1e}"
    )
    lines.append("")

    # Table 1: U-Shaped Sector Touch Clustering (`0`, `1`, `2`, `3+` peers in [self_ts - 3d, self_ts])
    lines.append(
        "1. U-SHAPED NIFTY-100 SAME-SECTOR PEER TOUCH CLUSTERING ([self_ts - 3d, self_ts], peer_ts <= self_ts)"
    )
    lines.append(sub_sep)
    lines.append(
        f"{'Peer Bucket':<22} | {'Act n':>6} {'P4 Exp25':>9} {'P4 Grn%':>8} {'P3 Exp25':>9} {'P3 Grn%':>8} | "
        f"{'STD+A+ n':>8} {'P4 Exp25':>9} {'P4 Grn%':>8} {'P3 Exp25':>9} {'P3 Grn%':>8}"
    )
    lines.append(sub_sep)

    touches = merged["sec_peer_zone_touches_3d"].to_numpy(dtype=float)
    buckets: list[tuple[str, np.ndarray]] = [
        ("0 peers (Isolated)", touches == 0.0),
        ("1 peer (Rollover)", touches == 1.0),
        ("2 peers (Sell-off)", touches == 2.0),
        ("3+ peers (Washout)", touches >= 3.0),
        ("ALL (2016-2023)", np.ones(len(merged), dtype=bool)),
    ]

    def _cohort_cell(mask: np.ndarray) -> tuple[int, float, float, float, float]:
        sub = merged.loc[mask]
        r_p4 = pd.to_numeric(sub["r25_wide"], errors="coerce").dropna().to_numpy(dtype=float)
        r_p3 = pd.to_numeric(sub["r25_p3_20"], errors="coerce").dropna().to_numpy(dtype=float)
        n_c = int(len(r_p4))
        p4_exp = float(np.mean(r_p4)) if len(r_p4) else 0.0
        p4_grn = float(np.mean(r_p4 > 0.0) * 100.0) if len(r_p4) else 0.0
        p3_exp = float(np.mean(r_p3)) if len(r_p3) else 0.0
        p3_grn = float(np.mean(r_p3 > 0.0) * 100.0) if len(r_p3) else 0.0
        return n_c, p4_exp, p4_grn, p3_exp, p3_grn

    for label, b_mask in buckets:
        if label.startswith("ALL"):
            lines.append(sub_sep)
        an, ap4, ag4, ap3, ag3 = _cohort_cell(act_mask.to_numpy(dtype=bool) & b_mask)
        sn, sp4, sg4, sp3, sg3 = _cohort_cell(std_mask.to_numpy(dtype=bool) & b_mask)
        lines.append(
            f"{label:<22} | {an:6d} {ap4:+8.3f}R {ag4:7.1f}% {ap3:+8.3f}R {ag3:7.1f}% | "
            f"{sn:8d} {sp4:+8.3f}R {sg4:7.1f}% {sp3:+8.3f}R {sg3:7.1f}%"
        )
    lines.append("")

    # Table 2: Portfolio Concurrency Comparison (`STD+A+` P4 Wide & P3 20, Max-8 vs Sector-Weakness Cap)
    lines.append(
        "2. PORTFOLIO CONCURRENCY GUARDRAIL ON STD+A+ (2016-2023, Max-8 Open + Max-1 Weak Sector / Max-2 Normal)"
    )
    lines.append(sub_sep)
    std_df = merged.loc[std_mask].copy()
    for arm_label, r_col in (
        ("P4_SWING_SAFE (r25_wide)", "r25_wide"),
        ("P3_SWING_RUNNER (r25_p3_20)", "r25_p3_20"),
    ):
        base_cap = simulate_sector_capped_concurrency(
            std_df.assign(_no_sec=np.arange(len(std_df)).astype(str)),
            return_col=r_col,
            start_col="entry_time",
            end_col="resolve_time",
            sector_col="_no_sec",
            max_open=8,
        )
        sec_cap = simulate_sector_capped_concurrency(
            std_df,
            return_col=r_col,
            start_col="entry_time",
            end_col="resolve_time",
            sector_col="sector",
            weak_flag_col="sec_weak_regime_flag",
            max_open=8,
        )
        lines.append(
            f"{arm_label:<28} | Max-8 Only : n={base_cap['n']:3d}, Exp25={base_cap['mean_r']:+.4f}R, "
            f"Tot={base_cap['total_r']:+6.2f}R, PF={base_cap['pf']:.3f}, DD={base_cap['max_dd']:5.2f}R, "
            f"SkipCap={base_cap['n_skipped_cap']:2d}"
        )
        lines.append(
            f"{'':<28} | +SectorCap : n={sec_cap['n']:3d}, Exp25={sec_cap['mean_r']:+.4f}R, "
            f"Tot={sec_cap['total_r']:+6.2f}R, PF={sec_cap['pf']:.3f}, DD={sec_cap['max_dd']:5.2f}R, "
            f"SkipCap={sec_cap['n_skipped_cap']:2d}, SkipSec={sec_cap['n_skipped_sector']:2d}"
        )
    lines.append("")

    # Table 3: Cost-Clean Spearman Rank-ICs (`r10_wide` and `r10_p3_20`, Pooled + Yearly Sign Consistency)
    lines.append(
        "3. COST-CLEAN SPEARMAN RANK-ICs ON r10_wide & r10_p3_20 (2016-2023 ACTIONABLE & STD+A+)"
    )
    lines.append(sub_sep)
    lines.append(
        f"{'Feature':<28} | {'Kind':<6} | {'Act IC(r10_w)':>13} {'Yr+':>5} {'Act IC(r10_p3)':>14} | "
        f"{'STD+ IC(r10_w)':>14} {'STD+ IC(r10_p3)':>15}"
    )
    lines.append(sub_sep)

    act_sub = merged.loc[act_mask].copy()
    std_sub = merged.loc[std_mask].copy()
    act_years = pd.to_numeric(act_sub["return_year"], errors="coerce").to_numpy(dtype=int)
    uniq_yrs = sorted(int(y) for y in np.unique(act_years) if 2016 <= int(y) <= 2023)

    r10w_act = pd.to_numeric(act_sub["r10_wide"], errors="coerce").to_numpy(dtype=float)
    r10p3_act = pd.to_numeric(act_sub["r10_p3_20"], errors="coerce").to_numpy(dtype=float)
    r10w_std = pd.to_numeric(std_sub["r10_wide"], errors="coerce").to_numpy(dtype=float)
    r10p3_std = pd.to_numeric(std_sub["r10_p3_20"], errors="coerce").to_numpy(dtype=float)

    ic_records: list[tuple[float, str]] = []
    for col in ALL_FP_SECTOR_FEATURE_COLS:
        kind = "FP" if col in FOOTPRINT_FEATURE_COLS else "SECTOR"
        x_act = act_sub[col].to_numpy(dtype=float)
        x_std = std_sub[col].to_numpy(dtype=float)

        ic_w_act = _safe_spearman(x_act, r10w_act)
        ic_p3_act = _safe_spearman(x_act, r10p3_act)
        ic_w_std = _safe_spearman(x_std, r10w_std)
        ic_p3_std = _safe_spearman(x_std, r10p3_std)

        yr_ics = [
            _safe_spearman(x_act[act_years == yr], r10w_act[act_years == yr])
            for yr in uniq_yrs
        ]
        ref_sign = 1.0 if ic_w_act >= 0.0 else -1.0
        same_cnt = sum(1 for v in yr_ics if v * ref_sign > 0.0)

        score_sort = max(abs(ic_w_act), abs(ic_p3_act), abs(ic_w_std), abs(ic_p3_std))
        row_str = (
            f"{col:<28} | {kind:<6} | {ic_w_act:+13.4f} {same_cnt:>2d}/{len(uniq_yrs):<2d} "
            f"{ic_p3_act:+14.4f} | {ic_w_std:+14.4f} {ic_p3_std:+15.4f}"
        )
        ic_records.append((score_sort, row_str))

    for _, line_s in sorted(ic_records, key=lambda kv: kv[0], reverse=True):
        lines.append(line_s)
    lines.append(sep)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build V2 Phase B pre-2024 signed footprint, 10-bucket VPIN & NIFTY-100 sector features."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Path to pre-2024 causal base CSV (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Path to RL/data directory containing NSE_*_2hour.csv (default: {DATA_DIR})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    data_dir = Path(args.data_dir).resolve()

    if "holdout" in input_path.name.lower() or "holdout" in output_path.name.lower():
        raise RuntimeError("Holdout file access is strictly prohibited in V2 Phase B.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing Phase A base dataset: {input_path}")

    base_df = pd.read_csv(input_path, low_memory=False)
    assert len(base_df) == 2801, f"Expected 2,801 pre-2024 rows, got {len(base_df)}"
    _assert_base_pre2024_contract(base_df)

    out_df, bar_cache, daily_panel = build_footprint_sector_dataset(
        base_df=base_df,
        data_dir=data_dir,
    )
    checks = run_internal_self_checks(
        base_df=base_df,
        out_df=out_df,
        bar_cache=bar_cache,
        daily_panel=daily_panel,
        data_dir=data_dir,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    # Reload verification
    reloaded = pd.read_csv(output_path, low_memory=False)
    assert len(reloaded) == len(base_df)
    max_reload_diff = float(
        np.max(
            np.abs(
                out_df[ALL_FP_SECTOR_FEATURE_COLS].to_numpy(dtype=float)
                - reloaded[ALL_FP_SECTOR_FEATURE_COLS].to_numpy(dtype=float)
            )
        )
    )
    assert max_reload_diff <= 1e-12, f"CSV reload parity failed: {max_reload_diff:.3e}"

    elapsed = time.perf_counter() - t0
    report = format_diagnostic_report(
        base_df=base_df,
        fp_sec_df=out_df,
        checks=checks,
        elapsed_sec=elapsed,
        output_path=output_path,
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
