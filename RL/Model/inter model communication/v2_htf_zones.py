"""V2 Phase B: Strictly Causal Daily & Weekly Demand/Supply Zone Lifecycle Engine.

Implements Pillar 1 of the V2 Inter-Model Communication architecture inside the
isolated workspace (`RL/Model/inter model communication/v2_htf_zones.py`):
  1. `EnrichedPeriodBar` & `build_enriched_series` extending `RL/Model/higher.py`
     with constituent `buy_volume`, `sell_volume`, `delta`, `ema_200`, BVC fallback,
     holiday-safe Weekly `< current_monday`, `strict_prior_day` Daily fence, and a
     bounded value-keyed cache (never keyed by `id(bars)`).
  2. Generalized `1..3`-base HTF Demand (`DBR`/`RBR`) & Supply (`RBD`/`DBD`)
     detector strictly on completed HTF bars with calendar-continuity and open-gap
     guards, `SINGLE` (1-bar) & `SUPER` (3-bar) leg-out modes, and `SUPER`-first /
     `Q_birth` deduplication per `(side, leg_in_index)`.
  3. Immutable 16-feature scale-free Birth State snapshot including the exact
     5-term timeframe-invariant structural quality score `Q_birth = sigmoid(S_birth)`.
  4. Departure-Hysteresis Evolution State Machine (`t_birth + 1 .. t_comp`) tracking
     17 scale-free maturity, mitigation, bounce-decay, absorption, and wick-sweep
     fields, with hard structural invalidation strictly on completed HTF closes.
  5. 3-Channel Permutation-Invariant Aggregator (`Z*_tf` primary anchor, `Z_virg`
     nearest mature virgin floor below, Hawkes/DeepSets spatial-temporal-freshness
     kernel pool) + Blue-Sky MNAR opposing supply curve + 2h-in-HTF nesting +
     isolated read-only `htf_live_*` partial-bar sub-block (`46` scale-free,
     zero-NaN features, zero `bars[fill_idx].high` access).
  6. Fast chronological symbol-batched extractor `build_htf_features_for_dataset`
     with built-in 10-row single-row prefix-slice parity verification (`<= 1e-12`)
     and 8 automated Gate-0 anti-leakage & scale-invariance checks.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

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

from Model.clock import ClockError, decision_clock, known_clock  # noqa: E402
from Model.load import Bar, COLUMNS, FootprintLevel, _bar_from_row  # noqa: E402
from Model.snapshot import session_fraction  # noqa: E402
from imc_contracts import assert_no_banned_features  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Canonical Paths
# ---------------------------------------------------------------------------

PRE_2024_CUTOFF: str = "2024-01-01"
TIMEFRAMES: tuple[str, ...] = ("daily", "weekly", "monthly")

MAX_HTF_AGE_DAILY: int = 250
MAX_HTF_AGE_WEEKLY: int = 150
MAX_HTF_AGE_MONTHLY: int = 60

CALENDAR_GAP_LIMIT_DAYS: dict[str, int] = {
    "daily": 10,
    "weekly": 21,
    "monthly": 45,
}

OPEN_GAP_MAX_ATR: float = 4.0
LEG_IN_MIN_BODY_RATIO: float = 0.50
BASE_MAX_BODY_FRAC: float = 0.50
STRICT_1BASE_BODY_FRAC: float = 0.45
STRICT_1BASE_LEGIN_RATIO: float = 0.55
LEG_OUT_MIN_BODY_RATIO: float = 0.50
SINGLE_MIN_THRUST_ATR: float = 0.85
SUPER_MIN_THRUST_ATR: float = 1.25

HAWKES_DIST_TAU: float = 1.5
HAWKES_AGE_TAU: dict[str, float] = {"d": 90.0, "w": 60.0}
SUPPLY_PROX_TAU: dict[str, float] = {"d": 2.0, "w": 1.5}

DEFAULT_INPUT_CSV: Path = IMC_DIR / "v2_causal_pre2024.csv"
DEFAULT_OUTPUT_CSV: Path = IMC_DIR / "v2_htf_features_pre2024.csv"

# ---------------------------------------------------------------------------
# Exported Curated Feature Contract (46 Scale-Free, Zero-NaN Features)
# ---------------------------------------------------------------------------

def _build_htf_feature_cols() -> list[str]:
    cols: list[str] = []
    for tf in ("d", "w"):
        # Channel 1: Primary Controlling Anchor Z*_tf (6 per TF)
        cols.extend(
            [
                f"htf_{tf}_has_anchor",
                f"htf_{tf}_anchor_q_birth",
                f"htf_{tf}_anchor_is_coformed",
                f"htf_{tf}_anchor_is_mature_fresh",
                f"htf_{tf}_anchor_n_touches",
                f"htf_{tf}_anchor_absorption",
            ]
        )
        # Channel 2: Nearest Mature Virgin Floor Below Z_virg (2 per TF)
        cols.extend(
            [
                f"htf_{tf}_has_virgin_below",
                f"htf_{tf}_virgin_below_prox",
            ]
        )
        # Channel 3: Hawkes / DeepSets Kernel Pool over All Active Demand (2 per TF)
        cols.extend(
            [
                f"htf_{tf}_support_mass",
                f"htf_{tf}_attn_quality",
            ]
        )
        # Blue-Sky MNAR Opposing Supply Curve (7 per TF)
        cols.extend(
            [
                f"htf_{tf}_blue_sky_flag",
                f"htf_{tf}_supply_proximity",
                f"htf_{tf}_dist_to_supply_atr",
                f"htf_{tf}_dist_to_supply_r",
                f"htf_{tf}_nearest_supply_is_fresh",
                f"htf_{tf}_curve_pos",
                f"htf_{tf}_has_curve",
            ]
        )

    # 2h-in-HTF Multi-Timeframe Nesting & Stacking (9 features)
    cols.extend(
        [
            "htf_ltf_inside_d_frac",
            "htf_ltf_inside_w_frac",
            "htf_ltf_inside_d_unmit_frac",
            "htf_ltf_inside_w_unmit_frac",
            "htf_ltf_to_d_low_atr",
            "htf_ltf_to_w_low_atr",
            "htf_n_stacked_d_below",
            "htf_n_stacked_w_below",
            "htf_has_triple_tf_confluence",
        ]
    )

    # Read-Only Intraday Partial-Bar Sub-Block (3 features, zero fill_idx.high access)
    cols.extend(
        [
            "htf_live_penetration_pct",
            "htf_live_delta_ratio",
            "htf_live_vol_pace",
        ]
    )
    return cols


HTF_FEATURE_COLS: list[str] = _build_htf_feature_cols()
assert len(HTF_FEATURE_COLS) == 46, f"Expected 46 HTF features, got {len(HTF_FEATURE_COLS)}"
assert_no_banned_features(HTF_FEATURE_COLS, "HTF_FEATURE_COLS")


# ---------------------------------------------------------------------------
# Numeric & Orderflow Helpers (100% Scale-Invariant — Zero Raw Epsilons)
# ---------------------------------------------------------------------------


def _clip(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def compute_delta_ratio_bvc(
    buy_volume: float,
    sell_volume: float,
    delta: float,
    low: float,
    high: float,
    close: float,
) -> float:
    """Orderflow delta ratio in `[-1, 1]` with scale-free BVC close-location fallback."""
    total_bs = buy_volume + sell_volume
    if total_bs <= 0.0:
        span = high - low
        if span > 0.0:
            return _clip(2.0 * (close - low) / span - 1.0, -1.0, 1.0)
        return 0.0
    return _clip(delta / total_bs, -1.0, 1.0)


def _assert_not_holdout_path(path: Path) -> None:
    if "holdout" in path.name.lower():
        raise RuntimeError(f"Holdout file access is strictly prohibited in Phase B: {path}")


# ---------------------------------------------------------------------------
# Strictly Pre-2024 CSV Loader (Skips `date >= 2024-01-01` Before `Bar`)
# ---------------------------------------------------------------------------

_PRE2024_BARS_CACHE: OrderedDict[str, list[Bar]] = OrderedDict()
_PRE2024_BARS_CACHE_LIMIT: int = 128


def load_strictly_pre2024_bars(
    symbol: str,
    data_dir: Path = DATA_DIR,
    *,
    use_cache: bool = True,
) -> list[Bar]:
    """Load `NSE_{SYMBOL}_2hour.csv` skipping `date >= '2024-01-01'` prior to `Bar` creation."""
    sym = str(symbol).strip().upper()
    csv_p = resolve_csv_path(sym, data_dir).resolve()
    _assert_not_holdout_path(csv_p)
    if not csv_p.is_file():
        raise FileNotFoundError(f"Missing 2h CSV for {sym}: {csv_p}")

    cache_key = str(csv_p)
    if use_cache and cache_key in _PRE2024_BARS_CACHE:
        _PRE2024_BARS_CACHE.move_to_end(cache_key)
        return _PRE2024_BARS_CACHE[cache_key]

    bars: list[Bar] = []
    date_idx = COLUMNS.index("date")
    with csv_p.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            header = tuple(cell.strip() for cell in next(reader))
        except StopIteration as exc:
            raise ValueError(f"{csv_p.name} is empty") from exc
        if header != COLUMNS:
            raise ValueError(f"Unexpected columns in {csv_p.name}: {header}")
        for line_num, cells in enumerate(reader, start=2):
            if not any(cell.strip() for cell in cells):
                continue
            d_str = cells[date_idx].strip()
            if d_str >= PRE_2024_CUTOFF:
                continue
            raw = {name: cells[idx] for idx, name in enumerate(COLUMNS)}
            bars.append(_bar_from_row(raw, f"{csv_p.name} line {line_num}"))

    if not bars:
        raise ValueError(f"Zero pre-2024 bars loaded for {sym} from {csv_p}")
    max_date = max(b.date for b in bars)
    if max_date >= PRE_2024_CUTOFF:
        raise AssertionError(f"Pre-2024 fence violated for {sym}: max_date={max_date}")

    if use_cache:
        _PRE2024_BARS_CACHE[cache_key] = bars
        while len(_PRE2024_BARS_CACHE) > _PRE2024_BARS_CACHE_LIMIT:
            _PRE2024_BARS_CACHE.popitem(last=False)
    return bars


# ---------------------------------------------------------------------------
# 1. `EnrichedPeriodBar` & `build_enriched_series`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnrichedPeriodBar:
    """Higher-timeframe period bar preserving orderflow (`buy`, `sell`, `delta`) & `ema_200`."""

    timeframe: str
    period: str
    period_start_date: str
    partial: bool
    open: float
    high: float
    low: float
    close: float
    volume: float
    buy_volume: float
    sell_volume: float
    delta: float
    true_range: float
    ema_20: float | None
    ema_50: float | None
    ema_200: float | None
    atr: float | None
    average_volume: float | None
    last_date: str
    last_time: str
    source_count: int


_ENRICHED_SERIES_CACHE: OrderedDict[tuple[Any, ...], list[EnrichedPeriodBar]] = OrderedDict()
_ENRICHED_SERIES_CACHE_LIMIT: int = 256


def clear_htf_caches() -> None:
    """Clear all module-level caches (for truncation/mutation unit tests)."""
    _ENRICHED_SERIES_CACHE.clear()
    _PRE2024_BARS_CACHE.clear()


def _safe_bar_clock(bar: Bar) -> datetime:
    """Return regular session close clock, falling back cleanly on non-standard bars (e.g. 2017-07-10 12:30 glitch)."""
    kc = known_clock(bar)
    if kc is not None:
        return kc
    return datetime.strptime(f"{bar.date} {bar.time}", "%Y-%m-%d %H:%M:%S")


def _knowable_bars(bars: Sequence[Bar], clock: datetime) -> list[Bar]:
    chosen: list[Bar] = []
    for bar in bars:
        try:
            closed = decision_clock(bar)
        except ClockError:
            continue
        if closed > clock:
            break
        chosen.append(bar)
    return chosen


def _period_key(timeframe: str, day_str: str) -> str:
    if timeframe == "daily":
        return day_str
    if timeframe == "monthly":
        return day_str[:7]
    d_obj = date.fromisoformat(day_str)
    monday = d_obj - timedelta(days=d_obj.weekday())
    return monday.isoformat()


def _is_period_complete(
    timeframe: str,
    key: str,
    clock: datetime,
    strict_prior_day: bool,
) -> bool:
    day = clock.date()
    if timeframe == "daily":
        period_date = date.fromisoformat(key)
        if period_date < day:
            return True
        if strict_prior_day:
            return False
        return (clock.hour, clock.minute, clock.second) >= (15, 30, 0)
    if timeframe == "weekly":
        current_monday = day - timedelta(days=day.weekday())
        return date.fromisoformat(key) < current_monday
    return key < f"{day.year:04d}-{day.month:02d}"


def _aggregate_enriched(group_bars: Sequence[Bar]) -> dict[str, Any]:
    return {
        "period_start_date": group_bars[0].date,
        "open": float(group_bars[0].open),
        "high": max(float(b.high) for b in group_bars),
        "low": min(float(b.low) for b in group_bars),
        "close": float(group_bars[-1].close),
        "volume": sum(float(b.volume) for b in group_bars),
        "buy_volume": sum(float(b.buy_volume) for b in group_bars),
        "sell_volume": sum(float(b.sell_volume) for b in group_bars),
        "delta": sum(float(b.delta) for b in group_bars),
        "last_date": group_bars[-1].date,
        "last_time": group_bars[-1].time,
        "source_count": len(group_bars),
    }


def _true_range(agg: dict[str, Any], previous_close: float | None) -> float:
    span = float(agg["high"]) - float(agg["low"])
    if previous_close is None:
        return span
    return max(
        span,
        abs(float(agg["high"]) - previous_close),
        abs(float(agg["low"]) - previous_close),
    )


def _true_ranges(aggs: Sequence[dict[str, Any]]) -> list[float]:
    ranges: list[float] = []
    prev_close: float | None = None
    for agg in aggs:
        ranges.append(_true_range(agg, prev_close))
        prev_close = float(agg["close"])
    return ranges


def _ema_sma_seed(closes: Sequence[float], length: int) -> list[float | None]:
    """SMA-seeded causal EMA matching `RL/Model/higher.py::_ema`."""
    n = len(closes)
    values: list[float | None] = [None] * n
    if n < length:
        return values
    prev = sum(closes[:length]) / float(length)
    values[length - 1] = prev
    weight = 2.0 / float(length + 1)
    one_minus = 1.0 - weight
    for idx in range(length, n):
        prev = closes[idx] * weight + prev * one_minus
        values[idx] = prev
    return values


def _ema_ewm_min_periods(
    closes: Sequence[float],
    span: int,
    min_periods: int,
) -> list[float | None]:
    """Recursive causal EMA (`ewm(span=span, adjust=False, min_periods=min_periods)`)."""
    n = len(closes)
    values: list[float | None] = [None] * n
    if n == 0 or n < min_periods:
        return values
    weight = 2.0 / float(span + 1)
    one_minus = 1.0 - weight
    prev = closes[0]
    if min_periods <= 1:
        values[0] = prev
    for idx in range(1, n):
        prev = closes[idx] * weight + prev * one_minus
        if idx >= min_periods - 1:
            values[idx] = prev
    return values


def _wilder_atr_14(true_ranges: Sequence[float]) -> list[float | None]:
    """Wilder 14-period causal ATR matching `RL/Model/higher.py::_atr`."""
    n = len(true_ranges)
    values: list[float | None] = [None] * n
    if n < 14:
        return values
    prev = sum(true_ranges[:14]) / 14.0
    values[13] = prev
    for idx in range(14, n):
        prev = (prev * 13.0 + true_ranges[idx]) / 14.0
        values[idx] = prev
    return values


def _prior_average_14(volumes: Sequence[float]) -> list[float | None]:
    """Strictly prior 14-completed-bar mean volume matching `RL/Model/higher.py`."""
    averages: list[float | None] = []
    for idx in range(len(volumes)):
        if idx < 14:
            averages.append(None)
        else:
            averages.append(sum(volumes[idx - 14 : idx]) / 14.0)
    return averages


def _partial_average_14(completed_aggs: Sequence[dict[str, Any]]) -> float | None:
    if len(completed_aggs) < 14:
        return None
    return sum(float(agg["volume"]) for agg in completed_aggs[-14:]) / 14.0


def _live_ema(
    completed_ema: Sequence[float | None],
    close: float,
    span: int,
) -> float | None:
    if not completed_ema or completed_ema[-1] is None:
        return None
    weight = 2.0 / float(span + 1)
    return close * weight + float(completed_ema[-1]) * (1.0 - weight)


def _live_atr(completed_atr: Sequence[float | None], true_range: float) -> float | None:
    if not completed_atr or completed_atr[-1] is None:
        return None
    return (float(completed_atr[-1]) * 13.0 + true_range) / 14.0


def _ema200_min_periods(timeframe: str) -> int:
    if timeframe == "daily":
        return 120
    return 50


def _make_enriched_bar(
    timeframe: str,
    key: str,
    partial: bool,
    agg: dict[str, Any],
    true_range: float,
    ema_20: float | None,
    ema_50: float | None,
    ema_200: float | None,
    atr: float | None,
    avg_vol: float | None,
) -> EnrichedPeriodBar:
    return EnrichedPeriodBar(
        timeframe=timeframe,
        period=key,
        period_start_date=str(agg["period_start_date"]),
        partial=partial,
        open=float(agg["open"]),
        high=float(agg["high"]),
        low=float(agg["low"]),
        close=float(agg["close"]),
        volume=float(agg["volume"]),
        buy_volume=float(agg["buy_volume"]),
        sell_volume=float(agg["sell_volume"]),
        delta=float(agg["delta"]),
        true_range=float(true_range),
        ema_20=ema_20,
        ema_50=ema_50,
        ema_200=ema_200,
        atr=atr,
        average_volume=avg_vol,
        last_date=str(agg["last_date"]),
        last_time=str(agg["last_time"]),
        source_count=int(agg["source_count"]),
    )


def _build_completed_enriched_from_ordered_aggs(
    timeframe: str,
    completed: Sequence[tuple[str, dict[str, Any]]],
) -> list[EnrichedPeriodBar]:
    """Build completed `EnrichedPeriodBar` sequence from ordered `(period_key, agg)` pairs."""
    if not completed:
        return []
    completed_aggs = [agg for _, agg in completed]
    closes = [float(agg["close"]) for agg in completed_aggs]
    volumes = [float(agg["volume"]) for agg in completed_aggs]
    ranges = _true_ranges(completed_aggs)
    ema_20 = _ema_sma_seed(closes, 20)
    ema_50 = _ema_sma_seed(closes, 50)
    ema_200 = _ema_ewm_min_periods(closes, 200, _ema200_min_periods(timeframe))
    atr = _wilder_atr_14(ranges)
    avg_vol = _prior_average_14(volumes)
    return [
        _make_enriched_bar(
            timeframe=timeframe,
            key=key,
            partial=False,
            agg=agg,
            true_range=ranges[idx],
            ema_20=ema_20[idx],
            ema_50=ema_50[idx],
            ema_200=ema_200[idx],
            atr=atr[idx],
            avg_vol=avg_vol[idx],
        )
        for idx, (key, agg) in enumerate(completed)
    ]


def build_enriched_series(
    bars: Sequence[Bar],
    timeframe: str,
    clock: datetime,
    *,
    symbol: str = "",
    use_cache: bool = True,
    strict_prior_day: bool = False,
) -> list[EnrichedPeriodBar]:
    """Build causal Daily, Weekly, or Monthly `EnrichedPeriodBar` series knowable at `clock`.

    Cache key uses `(symbol, len(bars), bars[-1].date, bars[-1].time, timeframe, clock,
    strict_prior_day)` plus immutable first/last bar scalar fingerprints (NEVER `id(bars)`).
    When `use_cache=False`, bypasses both cache lookup and cache insertion.
    """
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"{timeframe!r} is not one of {TIMEFRAMES}")
    if not bars:
        return []

    b0 = bars[0]
    b_last = bars[-1]
    cache_key = (
        str(symbol),
        len(bars),
        b_last.date,
        b_last.time,
        timeframe,
        clock,
        bool(strict_prior_day),
        b0.date,
        float(b0.open),
        float(b0.volume),
        float(b_last.open),
        float(b_last.high),
        float(b_last.low),
        float(b_last.close),
        float(b_last.volume),
    )
    if use_cache:
        cached = _ENRICHED_SERIES_CACHE.get(cache_key)
        if cached is not None:
            _ENRICHED_SERIES_CACHE.move_to_end(cache_key)
            return cached

    grouped: dict[str, list[Bar]] = {}
    for bar in _knowable_bars(bars, clock):
        grouped.setdefault(_period_key(timeframe, bar.date), []).append(bar)

    ordered: list[tuple[str, dict[str, Any], bool]] = []
    for key in sorted(grouped):
        ordered.append(
            (
                key,
                _aggregate_enriched(grouped[key]),
                _is_period_complete(timeframe, key, clock, strict_prior_day),
            )
        )

    completed = [(key, agg) for key, agg, done in ordered if done]
    partials = [(key, agg) for key, agg, done in ordered if not done]
    partial = partials[-1] if partials else None

    built = _build_completed_enriched_from_ordered_aggs(timeframe, completed)
    if partial is not None:
        key, agg = partial
        completed_aggs = [a for _, a in completed]
        prev_close = float(completed_aggs[-1]["close"]) if completed_aggs else None
        tr = _true_range(agg, prev_close)
        comp_e20 = [b.ema_20 for b in built]
        comp_e50 = [b.ema_50 for b in built]
        comp_e200 = [b.ema_200 for b in built]
        comp_atr = [b.atr for b in built]
        built.append(
            _make_enriched_bar(
                timeframe=timeframe,
                key=key,
                partial=True,
                agg=agg,
                true_range=tr,
                ema_20=_live_ema(comp_e20, float(agg["close"]), 20),
                ema_50=_live_ema(comp_e50, float(agg["close"]), 50),
                ema_200=_live_ema(comp_e200, float(agg["close"]), 200),
                atr=_live_atr(comp_atr, tr),
                avg_vol=_partial_average_14(completed_aggs),
            )
        )

    if use_cache:
        _ENRICHED_SERIES_CACHE[cache_key] = built
        while len(_ENRICHED_SERIES_CACHE) > _ENRICHED_SERIES_CACHE_LIMIT:
            _ENRICHED_SERIES_CACHE.popitem(last=False)
    return built


# ---------------------------------------------------------------------------
# 2 & 3. Generalized `1..3`-Base HTF Detector & 16-Feature Immutable Birth State
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HTFZoneBirth:
    """Immutable HTF Demand (`DBR`/`RBR`) or Supply (`RBD`/`DBD`) zone birth snapshot."""

    timeframe: str  # "daily" or "weekly"
    tf_tag: str  # "d" or "w"
    side: str  # "demand" or "supply"
    pattern: str  # "DBR", "RBR", "RBD", "DBD"
    leg_out_mode: str  # "SINGLE" or "SUPER"
    start_idx: int
    base_end_idx: int
    t_birth: int
    z_low: float
    z_high: float
    a_0: float
    v_0: float | None
    # 16 Scale-Free Birth Features
    is_dbr: float
    is_super_legout: float
    is_strict_1base: float
    base_span: float
    base_tightness_atr: float
    leg_in_drop_atr: float
    leg_out_thrust_atr: float
    leg_out_body_ratio: float
    departure_vol_ratio: float
    departure_delta_ratio: float
    base_delta_ratio: float
    zone_height_atr: float
    birth_ema20_dist: float
    birth_ema50_dist: float
    birth_trend_align: float
    q_birth: float
    # Optional causal fast-rejection index on full symbol history (first t > t_birth broken)
    broken_at_idx: int | None = None


@dataclass(frozen=True)
class EvolvedHTFZone:
    """Active (unbroken) HTF zone paired with its 17 causal evolution fields at `t_comp`."""

    birth: HTFZoneBirth
    age_bars: float
    log_age: float
    max_excursion_since_birth_atr: float
    is_coformed_immature: float
    n_touches_prior: float
    is_fresh_virgin: float
    is_mature_fresh: float
    max_penetration_pct_prior: float
    remaining_unmitigated_pct: float
    bars_since_last_touch: float
    last_touch_bounce_atr: float
    touch_decay_slope: float
    cum_vol_in_zone_ratio: float
    cum_delta_in_zone: float
    net_absorption_ratio: float
    ever_closed_below_low: float
    wick_sweep_count: float


def _preceding_positive_series(values: Sequence[float | None]) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    last_good: float | None = None
    for idx, val in enumerate(values):
        if val is not None and math.isfinite(val) and val > 0.0:
            last_good = float(val)
        out[idx] = last_good
    return out


def _compute_q_birth(
    leg_out_thrust_atr: float,
    leg_out_body_ratio: float,
    departure_vol_ratio: float,
    directional_dep_delta: float,
    base_tightness_atr: float,
) -> float:
    """Exact 5-term scale-free HTF birth quality `Q_birth = sigmoid(S_birth)`."""
    s_birth = (
        0.30 * _clip((leg_out_thrust_atr - 1.0) / 2.0, -1.0, 2.0)
        + 0.25 * ((leg_out_body_ratio - 0.55) / 0.35)
        + 0.20 * _clip(math.log1p(max(departure_vol_ratio, 0.0)) - 0.7, -1.0, 2.0)
        + 0.15 * directional_dep_delta
        - 0.10 * _clip(base_tightness_atr - 0.8, -0.5, 2.0)
    )
    return 1.0 / (1.0 + math.exp(-s_birth))


def _first_invalidation_index(
    comp: Sequence[EnrichedPeriodBar],
    side: str,
    t_birth: int,
    z_low: float,
    z_high: float,
) -> int | None:
    """Find first completed bar `t > t_birth` breaking `z_low` (demand) or `z_high` (supply)."""
    if side == "demand":
        for t in range(t_birth + 1, len(comp)):
            if comp[t].close < z_low:
                return t
    else:
        for t in range(t_birth + 1, len(comp)):
            if comp[t].close > z_high:
                return t
    return None


def _detect_raw_htf_candidates(
    comp: Sequence[EnrichedPeriodBar],
    timeframe: str,
    *,
    annotate_broken_idx: bool = False,
) -> list[HTFZoneBirth]:
    """Detect all raw `1..3`-base Demand (`DBR`/`RBR`) & Supply (`RBD`/`DBD`) candidates.

    Strictly operates on completed `EnrichedPeriodBar`s (`not b.partial`).
    Every candidate's existence and 16 birth features depend strictly on `comp[:t_birth + 1]`.
    """
    n_c = len(comp)
    if n_c < 3:
        return []

    tf_tag = "d" if timeframe == "daily" else ("w" if timeframe == "weekly" else "m")
    max_gap_days = CALENDAR_GAP_LIMIT_DAYS.get(timeframe, 21)

    avail_atr = _preceding_positive_series([b.atr for b in comp])
    avail_vol = _preceding_positive_series([b.average_volume for b in comp])
    start_dates = [date.fromisoformat(b.period_start_date) for b in comp]
    end_dates = [date.fromisoformat(b.last_date) for b in comp]

    # Adjacent calendar gap in days between bar k-1 and bar k
    adj_cal_gap: list[int] = [0] * n_c
    adj_open_jump: list[float] = [0.0] * n_c
    for k in range(1, n_c):
        adj_cal_gap[k] = (start_dates[k] - end_dates[k - 1]).days
        adj_open_jump[k] = abs(comp[k].open - comp[k - 1].close)

    candidates: list[HTFZoneBirth] = []

    for i in range(n_c - 2):
        leg_in = comp[i]
        leg_range = leg_in.high - leg_in.low
        if leg_range <= 0.0:
            continue
        leg_in_body = abs(leg_in.close - leg_in.open)
        leg_in_ratio = leg_in_body / leg_range
        if leg_in_ratio < LEG_IN_MIN_BODY_RATIO or leg_in_body <= 0.0:
            continue

        leg_is_red = leg_in.close < leg_in.open
        leg_is_green = leg_in.close > leg_in.open
        if not (leg_is_red or leg_is_green):
            continue

        for b_span in (1, 2, 3):
            lo_start = i + 1 + b_span
            if lo_start >= n_c:
                break

            base_bars = comp[i + 1 : lo_start]
            if not all(abs(b.close - b.open) <= BASE_MAX_BODY_FRAC * leg_in_body for b in base_bars):
                continue

            # Calendar continuity up to lo_start
            if any(
                adj_cal_gap[k] < 0 or adj_cal_gap[k] > max_gap_days
                for k in range(i + 1, lo_start + 1)
            ):
                continue

            base_high = max(b.high for b in base_bars)
            base_low = min(b.low for b in base_bars)
            base_body_top = max(max(b.open, b.close) for b in base_bars)
            base_body_bot = min(min(b.open, b.close) for b in base_bars)

            is_strict_1b = (
                1.0
                if (
                    b_span == 1
                    and abs(base_bars[0].close - base_bars[0].open)
                    < STRICT_1BASE_BODY_FRAC * leg_in_body
                    and leg_in_ratio >= STRICT_1BASE_LEGIN_RATIO
                )
                else 0.0
            )

            base_buy = sum(b.buy_volume for b in base_bars)
            base_sell = sum(b.sell_volume for b in base_bars)
            base_dlt = sum(b.delta for b in base_bars)
            base_delta_ratio = compute_delta_ratio_bvc(
                base_buy,
                base_sell,
                base_dlt,
                base_low,
                base_high,
                base_bars[-1].close,
            )

            lo0 = comp[lo_start]

            # Evaluate both SINGLE (lo_len=1) and SUPER (lo_len=3) leg-out modes
            for lo_mode, lo_len in (("SINGLE", 1), ("SUPER", 3)):
                t_birth = lo_start + lo_len - 1
                if t_birth >= n_c:
                    continue

                a_0 = avail_atr[t_birth]
                if a_0 is None or a_0 <= 0.0:
                    continue

                if lo_len == 3:
                    if any(
                        adj_cal_gap[k] < 0 or adj_cal_gap[k] > max_gap_days
                        for k in range(lo_start + 1, t_birth + 1)
                    ):
                        continue

                # Open-gap guard across every consecutive transition inside [i .. t_birth]
                max_open_gap = OPEN_GAP_MAX_ATR * a_0
                if any(adj_open_jump[k] > max_open_gap for k in range(i + 1, t_birth + 1)):
                    continue

                lo_bars = comp[lo_start : t_birth + 1]
                v_0 = avail_vol[t_birth]
                mean_lo_vol = sum(b.volume for b in lo_bars) / float(lo_len)
                dep_vol_ratio = (
                    mean_lo_vol / v_0 if (v_0 is not None and v_0 > 0.0) else 1.0
                )

                lo_buy = sum(b.buy_volume for b in lo_bars)
                lo_sell = sum(b.sell_volume for b in lo_bars)
                lo_dlt = sum(b.delta for b in lo_bars)
                lo_min_low = min(b.low for b in lo_bars)
                lo_max_high = max(b.high for b in lo_bars)
                raw_dep_delta = compute_delta_ratio_bvc(
                    lo_buy,
                    lo_sell,
                    lo_dlt,
                    lo_min_low,
                    lo_max_high,
                    lo_bars[-1].close,
                )

                b_birth = comp[t_birth]
                e20 = b_birth.ema_20
                e50 = b_birth.ema_50
                birth_ema20_dist = (b_birth.close - e20) / a_0 if e20 is not None else 0.0
                birth_ema50_dist = (b_birth.close - e50) / a_0 if e50 is not None else 0.0
                birth_trend_align = (
                    (e20 - e50) / a_0 if (e20 is not None and e50 is not None) else 0.0
                )
                base_tightness_atr = (base_high - base_low) / a_0
                leg_in_drop_atr = leg_in_body / a_0

                # --- Branch A: DEMAND (`DBR` if red leg-in else `RBR`) ---
                if lo0.close > lo0.open and lo0.open >= base_low:
                    eff_open_d = base_body_top if lo0.open > base_body_top else lo0.open
                    valid_d = False
                    thrust_atr_d = 0.0
                    body_ratio_d = 0.0

                    if lo_mode == "SINGLE":
                        r0 = lo0.high - lo0.low
                        b0 = lo0.close - lo0.open
                        thrust_d = lo0.close - eff_open_d
                        if (
                            r0 > 0.0
                            and (b0 / r0) >= LEG_OUT_MIN_BODY_RATIO
                            and (thrust_d / a_0) >= SINGLE_MIN_THRUST_ATR
                        ):
                            adj_r = max(lo0.high, eff_open_d) - min(lo0.low, eff_open_d)
                            if adj_r > 0.0:
                                valid_d = True
                                thrust_atr_d = thrust_d / a_0
                                body_ratio_d = _clip(thrust_d / adj_r, 0.0, 1.0)
                    else:
                        lo1, lo2 = lo_bars[1], lo_bars[2]
                        if (
                            lo1.close >= lo1.open
                            and lo2.close >= lo2.open
                            and (lo1.close > lo1.open or lo2.close > lo2.open)
                        ):
                            thrust_d = lo2.close - eff_open_d
                            sup_range = lo_max_high - min(lo_min_low, eff_open_d)
                            if (
                                sup_range > 0.0
                                and (thrust_d / a_0) >= SUPER_MIN_THRUST_ATR
                                and (thrust_d / sup_range) >= LEG_OUT_MIN_BODY_RATIO
                            ):
                                valid_d = True
                                thrust_atr_d = thrust_d / a_0
                                body_ratio_d = _clip(thrust_d / sup_range, 0.0, 1.0)

                    if valid_d:
                        pat_d = "DBR" if leg_is_red else "RBR"
                        z_high_d = base_high
                        z_low_d = min(leg_in.low, base_low) if pat_d == "DBR" else base_low
                        if z_high_d > z_low_d:
                            q_d = _compute_q_birth(
                                leg_out_thrust_atr=thrust_atr_d,
                                leg_out_body_ratio=body_ratio_d,
                                departure_vol_ratio=dep_vol_ratio,
                                directional_dep_delta=raw_dep_delta,
                                base_tightness_atr=base_tightness_atr,
                            )
                            brk_d = (
                                _first_invalidation_index(comp, "demand", t_birth, z_low_d, z_high_d)
                                if annotate_broken_idx
                                else None
                            )
                            candidates.append(
                                HTFZoneBirth(
                                    timeframe=timeframe,
                                    tf_tag=tf_tag,
                                    side="demand",
                                    pattern=pat_d,
                                    leg_out_mode=lo_mode,
                                    start_idx=i,
                                    base_end_idx=lo_start - 1,
                                    t_birth=t_birth,
                                    z_low=z_low_d,
                                    z_high=z_high_d,
                                    a_0=a_0,
                                    v_0=v_0,
                                    is_dbr=1.0 if pat_d == "DBR" else 0.0,
                                    is_super_legout=1.0 if lo_mode == "SUPER" else 0.0,
                                    is_strict_1base=is_strict_1b,
                                    base_span=float(b_span),
                                    base_tightness_atr=base_tightness_atr,
                                    leg_in_drop_atr=leg_in_drop_atr,
                                    leg_out_thrust_atr=thrust_atr_d,
                                    leg_out_body_ratio=body_ratio_d,
                                    departure_vol_ratio=dep_vol_ratio,
                                    departure_delta_ratio=raw_dep_delta,
                                    base_delta_ratio=base_delta_ratio,
                                    zone_height_atr=(z_high_d - z_low_d) / a_0,
                                    birth_ema20_dist=birth_ema20_dist,
                                    birth_ema50_dist=birth_ema50_dist,
                                    birth_trend_align=birth_trend_align,
                                    q_birth=q_d,
                                    broken_at_idx=brk_d,
                                )
                            )

                # --- Branch B: SUPPLY (`RBD` if green leg-in else `DBD`) ---
                if lo0.close < lo0.open and lo0.open <= base_high:
                    eff_open_s = base_body_bot if lo0.open < base_body_bot else lo0.open
                    valid_s = False
                    thrust_atr_s = 0.0
                    body_ratio_s = 0.0

                    if lo_mode == "SINGLE":
                        r0 = lo0.high - lo0.low
                        b0 = lo0.open - lo0.close
                        thrust_s = eff_open_s - lo0.close
                        if (
                            r0 > 0.0
                            and (b0 / r0) >= LEG_OUT_MIN_BODY_RATIO
                            and (thrust_s / a_0) >= SINGLE_MIN_THRUST_ATR
                        ):
                            adj_r = max(lo0.high, eff_open_s) - min(lo0.low, eff_open_s)
                            if adj_r > 0.0:
                                valid_s = True
                                thrust_atr_s = thrust_s / a_0
                                body_ratio_s = _clip(thrust_s / adj_r, 0.0, 1.0)
                    else:
                        lo1, lo2 = lo_bars[1], lo_bars[2]
                        if (
                            lo1.close <= lo1.open
                            and lo2.close <= lo2.open
                            and (lo1.close < lo1.open or lo2.close < lo2.open)
                        ):
                            thrust_s = eff_open_s - lo2.close
                            sup_range = max(lo_max_high, eff_open_s) - lo_min_low
                            if (
                                sup_range > 0.0
                                and (thrust_s / a_0) >= SUPER_MIN_THRUST_ATR
                                and (thrust_s / sup_range) >= LEG_OUT_MIN_BODY_RATIO
                            ):
                                valid_s = True
                                thrust_atr_s = thrust_s / a_0
                                body_ratio_s = _clip(thrust_s / sup_range, 0.0, 1.0)

                    if valid_s:
                        pat_s = "RBD" if leg_is_green else "DBD"
                        z_low_s = base_low
                        z_high_s = max(leg_in.high, base_high) if pat_s == "RBD" else base_high
                        if z_high_s > z_low_s:
                            q_s = _compute_q_birth(
                                leg_out_thrust_atr=thrust_atr_s,
                                leg_out_body_ratio=body_ratio_s,
                                departure_vol_ratio=dep_vol_ratio,
                                directional_dep_delta=-raw_dep_delta,
                                base_tightness_atr=base_tightness_atr,
                            )
                            brk_s = (
                                _first_invalidation_index(comp, "supply", t_birth, z_low_s, z_high_s)
                                if annotate_broken_idx
                                else None
                            )
                            candidates.append(
                                HTFZoneBirth(
                                    timeframe=timeframe,
                                    tf_tag=tf_tag,
                                    side="supply",
                                    pattern=pat_s,
                                    leg_out_mode=lo_mode,
                                    start_idx=i,
                                    base_end_idx=lo_start - 1,
                                    t_birth=t_birth,
                                    z_low=z_low_s,
                                    z_high=z_high_s,
                                    a_0=a_0,
                                    v_0=v_0,
                                    is_dbr=1.0 if pat_s == "RBD" else 0.0,
                                    is_super_legout=1.0 if lo_mode == "SUPER" else 0.0,
                                    is_strict_1base=is_strict_1b,
                                    base_span=float(b_span),
                                    base_tightness_atr=base_tightness_atr,
                                    leg_in_drop_atr=leg_in_drop_atr,
                                    leg_out_thrust_atr=thrust_atr_s,
                                    leg_out_body_ratio=body_ratio_s,
                                    departure_vol_ratio=dep_vol_ratio,
                                    departure_delta_ratio=raw_dep_delta,
                                    base_delta_ratio=base_delta_ratio,
                                    zone_height_atr=(z_high_s - z_low_s) / a_0,
                                    birth_ema20_dist=birth_ema20_dist,
                                    birth_ema50_dist=birth_ema50_dist,
                                    birth_trend_align=birth_trend_align,
                                    q_birth=q_s,
                                    broken_at_idx=brk_s,
                                )
                            )

    return candidates


def _deduplicate_candidates_at_cutoff(
    raw_candidates: Sequence[HTFZoneBirth],
    m_comp: int,
) -> list[HTFZoneBirth]:
    """Keep one zone per `(side, start_idx)` among candidates born strictly `< m_comp`.

    Prefers `SUPER` over `SINGLE`, then higher `q_birth`, then tighter `base_span`.
    """
    best: dict[tuple[str, int], HTFZoneBirth] = {}
    order: list[tuple[str, int]] = []
    for cand in raw_candidates:
        if cand.t_birth >= m_comp:
            continue
        key = (cand.side, cand.start_idx)
        cur = best.get(key)
        if cur is None:
            best[key] = cand
            order.append(key)
            continue
        cand_rank = (cand.is_super_legout, cand.q_birth, -cand.base_span)
        cur_rank = (cur.is_super_legout, cur.q_birth, -cur.base_span)
        if cand_rank > cur_rank:
            best[key] = cand
    return [best[k] for k in order]


def detect_htf_zones(
    comp: Sequence[EnrichedPeriodBar],
    timeframe: str,
) -> list[HTFZoneBirth]:
    """Public helper returning all deduplicated completed HTF zones on `comp`."""
    completed_only = [b for b in comp if not b.partial]
    raw = _detect_raw_htf_candidates(completed_only, timeframe, annotate_broken_idx=False)
    return _deduplicate_candidates_at_cutoff(raw, len(completed_only))


# ---------------------------------------------------------------------------
# 4. Departure-Hysteresis Evolution State Machine (`t_birth + 1 .. t_comp`)
# ---------------------------------------------------------------------------


def _ols_slope(values: Sequence[float]) -> float:
    k = len(values)
    if k < 2:
        return 0.0
    x_mean = 0.5 * float(k - 1)
    y_mean = sum(values) / float(k)
    num = 0.0
    den = 0.0
    for idx, val in enumerate(values):
        dx = float(idx) - x_mean
        num += dx * (val - y_mean)
        den += dx * dx
    return num / den if den > 0.0 else 0.0


def _evolve_zone_to_cutoff(
    birth: HTFZoneBirth,
    comp: Sequence[EnrichedPeriodBar],
    t_comp: int,
    max_htf_age: int,
) -> EvolvedHTFZone | None:
    """Evolve `birth` across `t_birth + 1 .. t_comp`; return `None` if broken or expired."""
    age = t_comp - birth.t_birth
    if age < 0 or age > max_htf_age:
        return None
    if birth.broken_at_idx is not None and birth.broken_at_idx <= t_comp:
        return None

    z_low = birth.z_low
    z_high = birth.z_high
    z_span = z_high - z_low
    a_0 = birth.a_0
    v_0 = birth.v_0

    if birth.side == "demand":
        max_high_seen = max(comp[birth.t_birth].high, z_high)
        in_episode = False
        n_episodes = 0
        last_touch_idx: int | None = None
        max_pen_pct = 0.0
        n_touch_bars = 0
        cum_vol = 0.0
        cum_buy = 0.0
        cum_sell = 0.0
        cum_delta = 0.0
        touch_min_low = float("inf")
        touch_max_high = float("-inf")
        touch_last_close = 0.0
        wick_sweeps = 0
        episode_bounces: list[float] = []

        for t in range(birth.t_birth + 1, t_comp + 1):
            bar = comp[t]
            # Hard structural invalidation ONLY on completed HTF close < z_low
            if bar.close < z_low:
                return None

            if bar.high > max_high_seen:
                max_high_seen = bar.high

            if bar.low < z_low and bar.close >= z_low:
                wick_sweeps += 1

            if bar.low <= z_high:
                pen = _clip((z_high - bar.low) / z_span, 0.0, 1.5)
                if pen > max_pen_pct:
                    max_pen_pct = pen
                last_touch_idx = t
                n_touch_bars += 1
                cum_vol += bar.volume
                cum_buy += bar.buy_volume
                cum_sell += bar.sell_volume
                cum_delta += bar.delta
                if bar.low < touch_min_low:
                    touch_min_low = bar.low
                if bar.high > touch_max_high:
                    touch_max_high = bar.high
                touch_last_close = bar.close

                if not in_episode:
                    in_episode = True
                    n_episodes += 1
                    episode_bounces.append(0.0)

                post_touch_ref = bar.high if bar.close >= bar.open else bar.close
                b_atr = max(0.0, (post_touch_ref - z_high) / a_0)
                if b_atr > episode_bounces[-1]:
                    episode_bounces[-1] = b_atr
            else:
                if episode_bounces:
                    b_atr = max(0.0, (bar.high - z_high) / a_0)
                    if b_atr > episode_bounces[-1]:
                        episode_bounces[-1] = b_atr
                if bar.low > z_high + 0.25 * a_0 or bar.close > z_high + 0.50 * a_0:
                    in_episode = False

        age_f = float(age)
        log_age = math.log1p(age_f)
        max_exc_atr = max(0.0, (max_high_seen - z_high) / a_0)
        is_coformed = (
            1.0
            if ((birth.tf_tag == "d" and age <= 10) or max_exc_atr < 2.5)
            else 0.0
        )
        is_fresh = 1.0 if n_episodes == 0 else 0.0
        is_mature_fresh = is_fresh * (1.0 - is_coformed)
        rem_unmit = _clip(1.0 - max_pen_pct, 0.0, 1.0)
        bars_since_touch = (
            min(age_f, float(max_htf_age))
            if last_touch_idx is None
            else min(float(t_comp - last_touch_idx), float(max_htf_age))
        )
        last_bounce = episode_bounces[-1] if episode_bounces else 0.0
        decay_slope = _ols_slope(episode_bounces)

        if n_touch_bars == 0:
            cum_vol_ratio = 0.0
            cum_delta_ratio = 0.0
        else:
            cum_vol_ratio = (
                cum_vol / (float(n_touch_bars) * v_0)
                if (v_0 is not None and v_0 > 0.0)
                else 1.0
            )
            cum_delta_ratio = compute_delta_ratio_bvc(
                cum_buy,
                cum_sell,
                cum_delta,
                touch_min_low,
                touch_max_high,
                touch_last_close,
            )

        net_abs = (
            math.log1p(max(cum_vol_ratio, 0.0))
            * 0.5
            * (1.0 + cum_delta_ratio)
            / (0.15 + min(max_pen_pct, 1.0))
        )

        return EvolvedHTFZone(
            birth=birth,
            age_bars=age_f,
            log_age=log_age,
            max_excursion_since_birth_atr=max_exc_atr,
            is_coformed_immature=is_coformed,
            n_touches_prior=float(n_episodes),
            is_fresh_virgin=is_fresh,
            is_mature_fresh=is_mature_fresh,
            max_penetration_pct_prior=max_pen_pct,
            remaining_unmitigated_pct=rem_unmit,
            bars_since_last_touch=bars_since_touch,
            last_touch_bounce_atr=last_bounce,
            touch_decay_slope=decay_slope,
            cum_vol_in_zone_ratio=cum_vol_ratio,
            cum_delta_in_zone=cum_delta_ratio,
            net_absorption_ratio=net_abs,
            ever_closed_below_low=0.0,
            wick_sweep_count=float(wick_sweeps),
        )

    # Mirror evolution for Supply (`RBD`/`DBD`)
    min_low_seen = min(comp[birth.t_birth].low, z_low)
    in_episode_s = False
    n_episodes_s = 0
    last_touch_s: int | None = None
    max_pen_s = 0.0
    n_touch_bars_s = 0
    cum_vol_s = 0.0
    cum_buy_s = 0.0
    cum_sell_s = 0.0
    cum_delta_s = 0.0
    touch_min_low_s = float("inf")
    touch_max_high_s = float("-inf")
    touch_last_close_s = 0.0
    wick_sweeps_s = 0
    episode_bounces_s: list[float] = []

    for t in range(birth.t_birth + 1, t_comp + 1):
        bar = comp[t]
        if bar.close > z_high:
            return None

        if bar.low < min_low_seen:
            min_low_seen = bar.low

        if bar.high > z_high and bar.close <= z_high:
            wick_sweeps_s += 1

        if bar.high >= z_low:
            pen = _clip((bar.high - z_low) / z_span, 0.0, 1.5)
            if pen > max_pen_s:
                max_pen_s = pen
            last_touch_s = t
            n_touch_bars_s += 1
            cum_vol_s += bar.volume
            cum_buy_s += bar.buy_volume
            cum_sell_s += bar.sell_volume
            cum_delta_s += bar.delta
            if bar.low < touch_min_low_s:
                touch_min_low_s = bar.low
            if bar.high > touch_max_high_s:
                touch_max_high_s = bar.high
            touch_last_close_s = bar.close

            if not in_episode_s:
                in_episode_s = True
                n_episodes_s += 1
                episode_bounces_s.append(0.0)

            post_touch_ref = bar.low if bar.close <= bar.open else bar.close
            b_atr = max(0.0, (z_low - post_touch_ref) / a_0)
            if b_atr > episode_bounces_s[-1]:
                episode_bounces_s[-1] = b_atr
        else:
            if episode_bounces_s:
                b_atr = max(0.0, (z_low - bar.low) / a_0)
                if b_atr > episode_bounces_s[-1]:
                    episode_bounces_s[-1] = b_atr
            if bar.high < z_low - 0.25 * a_0 or bar.close < z_low - 0.50 * a_0:
                in_episode_s = False

    age_f = float(age)
    max_exc_s = max(0.0, (z_low - min_low_seen) / a_0)
    is_coformed_s = (
        1.0
        if ((birth.tf_tag == "d" and age <= 10) or max_exc_s < 2.5)
        else 0.0
    )
    is_fresh_s = 1.0 if n_episodes_s == 0 else 0.0
    is_mature_fresh_s = is_fresh_s * (1.0 - is_coformed_s)
    rem_unmit_s = _clip(1.0 - max_pen_s, 0.0, 1.0)
    bars_since_s = (
        min(age_f, float(max_htf_age))
        if last_touch_s is None
        else min(float(t_comp - last_touch_s), float(max_htf_age))
    )
    if n_touch_bars_s == 0:
        cum_vol_ratio_s = 0.0
        cum_delta_ratio_s = 0.0
    else:
        cum_vol_ratio_s = (
            cum_vol_s / (float(n_touch_bars_s) * v_0)
            if (v_0 is not None and v_0 > 0.0)
            else 1.0
        )
        cum_delta_ratio_s = compute_delta_ratio_bvc(
            cum_buy_s,
            cum_sell_s,
            cum_delta_s,
            touch_min_low_s,
            touch_max_high_s,
            touch_last_close_s,
        )
    net_abs_s = (
        math.log1p(max(cum_vol_ratio_s, 0.0))
        * 0.5
        * (1.0 - cum_delta_ratio_s)
        / (0.15 + min(max_pen_s, 1.0))
    )
    return EvolvedHTFZone(
        birth=birth,
        age_bars=age_f,
        log_age=math.log1p(age_f),
        max_excursion_since_birth_atr=max_exc_s,
        is_coformed_immature=is_coformed_s,
        n_touches_prior=float(n_episodes_s),
        is_fresh_virgin=is_fresh_s,
        is_mature_fresh=is_mature_fresh_s,
        max_penetration_pct_prior=max_pen_s,
        remaining_unmitigated_pct=rem_unmit_s,
        bars_since_last_touch=bars_since_s,
        last_touch_bounce_atr=episode_bounces_s[-1] if episode_bounces_s else 0.0,
        touch_decay_slope=_ols_slope(episode_bounces_s),
        cum_vol_in_zone_ratio=cum_vol_ratio_s,
        cum_delta_in_zone=cum_delta_ratio_s,
        net_absorption_ratio=net_abs_s,
        ever_closed_below_low=0.0,
        wick_sweep_count=float(wick_sweeps_s),
    )


def _active_zones_at_cutoff(
    raw_candidates: Sequence[HTFZoneBirth],
    comp: Sequence[EnrichedPeriodBar],
    m_comp: int,
    max_htf_age: int,
) -> tuple[list[EvolvedHTFZone], list[EvolvedHTFZone]]:
    """Return `(active_demand, active_supply)` evolved strictly through `t_comp = m_comp - 1`."""
    if m_comp <= 0:
        return [], []
    t_comp = m_comp - 1
    deduped = _deduplicate_candidates_at_cutoff(raw_candidates, m_comp)
    demand: list[EvolvedHTFZone] = []
    supply: list[EvolvedHTFZone] = []
    for birth in deduped:
        evolved = _evolve_zone_to_cutoff(birth, comp, t_comp, max_htf_age)
        if evolved is None:
            continue
        if birth.side == "demand":
            demand.append(evolved)
        else:
            supply.append(evolved)
    return demand, supply


# ---------------------------------------------------------------------------
# 5. 3-Channel Aggregator, Blue-Sky Supply Curve, Nesting & Live Sub-Block
# ---------------------------------------------------------------------------


def _interval_union_coverage_frac(
    target_lo: float,
    target_hi: float,
    intervals: Sequence[tuple[float, float]],
) -> float:
    """Fraction of `[target_lo, target_hi]` covered by the union of `intervals`."""
    if not intervals:
        return 0.0
    span = target_hi - target_lo
    if span <= 0.0:
        for lo, hi in intervals:
            if lo <= target_lo <= hi:
                return 1.0
        return 0.0

    clipped: list[tuple[float, float]] = []
    for lo, hi in intervals:
        c_lo = max(target_lo, lo)
        c_hi = min(target_hi, hi)
        if c_hi > c_lo:
            clipped.append((c_lo, c_hi))
    if not clipped:
        return 0.0

    clipped.sort(key=lambda pair: (pair[0], pair[1]))
    cur_lo, cur_hi = clipped[0]
    covered = 0.0
    for nxt_lo, nxt_hi in clipped[1:]:
        if nxt_lo <= cur_hi:
            if nxt_hi > cur_hi:
                cur_hi = nxt_hi
        else:
            covered += cur_hi - cur_lo
            cur_lo, cur_hi = nxt_lo, nxt_hi
    covered += cur_hi - cur_lo
    return _clip(covered / span, 0.0, 1.0)


def _select_primary_anchor(
    active_demand: Sequence[EvolvedHTFZone],
    ltf_lo: float,
    ltf_hi: float,
    p_now: float,
    a_tf: float,
) -> EvolvedHTFZone | None:
    """Channel 1: Highest overlap with `[ltf_lo, ltf_hi]`, else nearest below `P_now <= 1 ATR`."""
    if not active_demand:
        return None

    ltf_span = ltf_hi - ltf_lo
    best_ov_zone: EvolvedHTFZone | None = None
    best_ov_key: tuple[float, float, float, float, int] | None = None

    for ez in active_demand:
        zb = ez.birth
        if ltf_span > 0.0:
            ov = min(ltf_hi, zb.z_high) - max(ltf_lo, zb.z_low)
            if ov <= 0.0:
                continue
            ov_norm = ov / a_tf
        else:
            if not (zb.z_low <= ltf_lo <= zb.z_high):
                continue
            ov_norm = 1.0

        rank_key = (
            ov_norm,
            ez.is_mature_fresh,
            zb.q_birth,
            -ez.age_bars,
            zb.start_idx,
        )
        if best_ov_key is None or rank_key > best_ov_key:
            best_ov_key = rank_key
            best_ov_zone = ez

    if best_ov_zone is not None:
        return best_ov_zone

    # Fallback: nearest active demand below P_now within 1.0 * A_tf
    best_near_zone: EvolvedHTFZone | None = None
    best_near_key: tuple[float, float, float, float, int] | None = None
    for ez in active_demand:
        zb = ez.birth
        if zb.z_low > p_now:
            continue
        dist_atr = max(0.0, p_now - zb.z_high) / a_tf
        if dist_atr > 1.0:
            continue
        rank_key = (
            -dist_atr,
            ez.is_mature_fresh,
            zb.q_birth,
            -ez.age_bars,
            zb.start_idx,
        )
        if best_near_key is None or rank_key > best_near_key:
            best_near_key = rank_key
            best_near_zone = ez

    return best_near_zone


def _resolve_scale_safe_atr(
    comp: Sequence[EnrichedPeriodBar],
    m_comp: int,
    fallback_datr: float,
    tf_mult: float,
    ltf_lo: float,
    ltf_hi: float,
    p_now: float,
) -> float:
    """Resolve strictly completed `A_tf > 0` homogeneously degree-1 in price."""
    for idx in range(m_comp - 1, -1, -1):
        val = comp[idx].atr
        if val is not None and math.isfinite(val) and val > 0.0:
            return float(val)
    if math.isfinite(fallback_datr) and fallback_datr > 0.0:
        return float(fallback_datr) * tf_mult
    for idx in range(m_comp - 1, -1, -1):
        tr = comp[idx].true_range
        if math.isfinite(tr) and tr > 0.0:
            return float(tr)
    span_fallback = abs(ltf_hi - ltf_lo)
    if span_fallback > 0.0:
        return span_fallback * tf_mult
    p_scale = abs(p_now) * 0.02 * tf_mult
    return p_scale if p_scale > 0.0 else 1.0


def _resolve_completed_avg_vol(
    comp: Sequence[EnrichedPeriodBar],
    m_comp: int,
) -> float | None:
    if m_comp <= 0:
        return None
    if m_comp >= 14:
        v = sum(comp[k].volume for k in range(m_comp - 14, m_comp)) / 14.0
        if v > 0.0:
            return v
    v_mean = sum(comp[k].volume for k in range(m_comp)) / float(m_comp)
    return v_mean if v_mean > 0.0 else None


def _encode_single_tf_block(
    tf_tag: str,
    active_demand: Sequence[EvolvedHTFZone],
    active_supply: Sequence[EvolvedHTFZone],
    ltf_lo: float,
    ltf_hi: float,
    p_now: float,
    a_tf: float,
    a_d_fill: float,
    out: dict[str, float],
) -> EvolvedHTFZone | None:
    """Populate the 17 scale-free features for `tf_tag in ('d', 'w')` and return `Z*_tf`."""
    # Channel 1: Primary Controlling Anchor Z*_tf
    anchor = _select_primary_anchor(active_demand, ltf_lo, ltf_hi, p_now, a_tf)
    if anchor is not None:
        out[f"htf_{tf_tag}_has_anchor"] = 1.0
        out[f"htf_{tf_tag}_anchor_q_birth"] = anchor.birth.q_birth
        out[f"htf_{tf_tag}_anchor_is_coformed"] = anchor.is_coformed_immature
        out[f"htf_{tf_tag}_anchor_is_mature_fresh"] = anchor.is_mature_fresh
        out[f"htf_{tf_tag}_anchor_n_touches"] = anchor.n_touches_prior
        out[f"htf_{tf_tag}_anchor_absorption"] = anchor.net_absorption_ratio
    else:
        out[f"htf_{tf_tag}_has_anchor"] = 0.0
        out[f"htf_{tf_tag}_anchor_q_birth"] = 0.0
        out[f"htf_{tf_tag}_anchor_is_coformed"] = 0.0
        out[f"htf_{tf_tag}_anchor_is_mature_fresh"] = 0.0
        out[f"htf_{tf_tag}_anchor_n_touches"] = 0.0
        out[f"htf_{tf_tag}_anchor_absorption"] = 0.0

    # Channel 2: Nearest Mature Virgin Floor Below Z_virg
    best_virg_dist: float | None = None
    for ez in active_demand:
        if (
            ez.n_touches_prior == 0.0
            and ez.max_excursion_since_birth_atr >= 2.0
            and ez.birth.z_low <= p_now
        ):
            d_atr = max(0.0, p_now - ez.birth.z_high) / a_tf
            if best_virg_dist is None or d_atr < best_virg_dist:
                best_virg_dist = d_atr

    if best_virg_dist is not None:
        out[f"htf_{tf_tag}_has_virgin_below"] = 1.0
        out[f"htf_{tf_tag}_virgin_below_prox"] = math.exp(-best_virg_dist / 2.0)
    else:
        out[f"htf_{tf_tag}_has_virgin_below"] = 0.0
        out[f"htf_{tf_tag}_virgin_below_prox"] = 0.0

    # Channel 3: Hawkes / DeepSets Kernel Pool over All Active Demand Zones
    tau_age = HAWKES_AGE_TAU[tf_tag]
    w_sum = 0.0
    wq_sum = 0.0
    for ez in active_demand:
        zb = ez.birth
        d_i = max(0.0, max(zb.z_low - p_now, p_now - zb.z_high)) / a_tf
        m_i = 0.25 if ez.is_coformed_immature > 0.5 else 1.0
        w_i = (
            math.exp(-d_i / HAWKES_DIST_TAU)
            * math.exp(-ez.age_bars / tau_age)
            * (1.0 / (1.0 + 0.50 * ez.n_touches_prior))
            * m_i
        )
        w_sum += w_i
        wq_sum += w_i * zb.q_birth

    out[f"htf_{tf_tag}_support_mass"] = w_sum
    out[f"htf_{tf_tag}_attn_quality"] = (wq_sum / w_sum) if w_sum > 0.0 else 0.0

    # Opposing RBD/DBD Supply Curve & Blue-Sky MNAR Decomposition
    opposing_sup = [ez for ez in active_supply if ez.birth.z_high > p_now]
    nearest_sup: EvolvedHTFZone | None = None
    nearest_sup_key: tuple[float, float, float, int] | None = None
    for ez in opposing_sup:
        zb = ez.birth
        dist_atr = max(0.0, zb.z_low - p_now) / a_tf
        s_key = (dist_atr, (zb.z_low - p_now) / a_tf, -zb.q_birth, -zb.start_idx)
        if nearest_sup_key is None or s_key < nearest_sup_key:
            nearest_sup_key = s_key
            nearest_sup = ez

    if nearest_sup is None:
        out[f"htf_{tf_tag}_blue_sky_flag"] = 1.0
        out[f"htf_{tf_tag}_supply_proximity"] = 0.0
        out[f"htf_{tf_tag}_dist_to_supply_atr"] = 10.0
        out[f"htf_{tf_tag}_dist_to_supply_r"] = 10.0
        out[f"htf_{tf_tag}_nearest_supply_is_fresh"] = 0.0
    else:
        s_near = nearest_sup.birth.z_low
        dist_price = max(0.0, s_near - p_now)
        tau_sup = SUPPLY_PROX_TAU[tf_tag]
        r_denom = 2.5 * a_d_fill
        out[f"htf_{tf_tag}_blue_sky_flag"] = 0.0
        out[f"htf_{tf_tag}_supply_proximity"] = math.exp(-dist_price / (tau_sup * a_tf))
        out[f"htf_{tf_tag}_dist_to_supply_atr"] = min(dist_price / a_tf, 10.0)
        out[f"htf_{tf_tag}_dist_to_supply_r"] = (
            min(dist_price / r_denom, 10.0) if r_denom > 0.0 else 10.0
        )
        out[f"htf_{tf_tag}_nearest_supply_is_fresh"] = nearest_sup.is_fresh_virgin

    # Demand-to-Supply Curve Position
    nearest_dem_below: EvolvedHTFZone | None = None
    nearest_dem_key: tuple[float, float, float, int] | None = None
    for ez in active_demand:
        zb = ez.birth
        if zb.z_low > p_now:
            continue
        d_gap = max(0.0, p_now - zb.z_high) / a_tf
        d_key = (d_gap, (p_now - zb.z_low) / a_tf, -zb.q_birth, -zb.start_idx)
        if nearest_dem_key is None or d_key < nearest_dem_key:
            nearest_dem_key = d_key
            nearest_dem_below = ez

    if nearest_sup is not None and nearest_dem_below is not None:
        d_near = nearest_dem_below.birth.z_low
        s_near = nearest_sup.birth.z_low
        curve_span = s_near - d_near
        if curve_span > 0.10 * a_tf:
            out[f"htf_{tf_tag}_curve_pos"] = _clip(
                (p_now - d_near) / curve_span, -0.5, 1.5
            )
            out[f"htf_{tf_tag}_has_curve"] = 1.0
        else:
            out[f"htf_{tf_tag}_curve_pos"] = 0.5
            out[f"htf_{tf_tag}_has_curve"] = 0.0
    else:
        out[f"htf_{tf_tag}_curve_pos"] = 0.5
        out[f"htf_{tf_tag}_has_curve"] = 0.0

    return anchor


def _assemble_htf_feature_dict(
    active_d_demand: Sequence[EvolvedHTFZone],
    active_d_supply: Sequence[EvolvedHTFZone],
    active_w_demand: Sequence[EvolvedHTFZone],
    active_w_supply: Sequence[EvolvedHTFZone],
    a_d: float,
    a_w: float,
    a_d_fill: float,
    v_d_ref: float | None,
    ltf_lo: float,
    ltf_hi: float,
    p_now: float,
    l_2h: float,
    clock: datetime,
    today_bars: Sequence[Bar],
) -> dict[str, float]:
    """Assemble the complete 46-feature scale-free dictionary with zero NaNs."""
    out: dict[str, float] = {}

    anchor_d = _encode_single_tf_block(
        "d",
        active_d_demand,
        active_d_supply,
        ltf_lo,
        ltf_hi,
        p_now,
        a_d,
        a_d_fill,
        out,
    )
    anchor_w = _encode_single_tf_block(
        "w",
        active_w_demand,
        active_w_supply,
        ltf_lo,
        ltf_hi,
        p_now,
        a_w,
        a_d_fill,
        out,
    )

    # 2h-in-HTF Multi-Timeframe Nesting & Stacking
    d_intervals = [(ez.birth.z_low, ez.birth.z_high) for ez in active_d_demand]
    w_intervals = [(ez.birth.z_low, ez.birth.z_high) for ez in active_w_demand]

    d_unmit_intervals = [
        (
            ez.birth.z_low,
            ez.birth.z_low
            + ez.remaining_unmitigated_pct * (ez.birth.z_high - ez.birth.z_low),
        )
        for ez in active_d_demand
        if ez.remaining_unmitigated_pct > 0.0
    ]
    w_unmit_intervals = [
        (
            ez.birth.z_low,
            ez.birth.z_low
            + ez.remaining_unmitigated_pct * (ez.birth.z_high - ez.birth.z_low),
        )
        for ez in active_w_demand
        if ez.remaining_unmitigated_pct > 0.0
    ]

    inside_d = _interval_union_coverage_frac(ltf_lo, ltf_hi, d_intervals)
    inside_w = _interval_union_coverage_frac(ltf_lo, ltf_hi, w_intervals)
    out["htf_ltf_inside_d_frac"] = inside_d
    out["htf_ltf_inside_w_frac"] = inside_w
    out["htf_ltf_inside_d_unmit_frac"] = _interval_union_coverage_frac(
        ltf_lo, ltf_hi, d_unmit_intervals
    )
    out["htf_ltf_inside_w_unmit_frac"] = _interval_union_coverage_frac(
        ltf_lo, ltf_hi, w_unmit_intervals
    )

    out["htf_ltf_to_d_low_atr"] = (
        _clip((l_2h - anchor_d.birth.z_low) / a_d, -10.0, 10.0)
        if anchor_d is not None
        else 0.0
    )
    out["htf_ltf_to_w_low_atr"] = (
        _clip((l_2h - anchor_w.birth.z_low) / a_w, -10.0, 10.0)
        if anchor_w is not None
        else 0.0
    )

    ref_ceiling = max(p_now, ltf_hi)
    out["htf_n_stacked_d_below"] = float(
        sum(1 for ez in active_d_demand if ez.birth.z_low <= ref_ceiling)
    )
    out["htf_n_stacked_w_below"] = float(
        sum(1 for ez in active_w_demand if ez.birth.z_low <= ref_ceiling)
    )
    out["htf_has_triple_tf_confluence"] = (
        1.0 if (inside_d > 0.0 and inside_w > 0.0) else 0.0
    )

    # Read-Only Intraday Partial-Bar Sub-Block (NEVER reads `today_bars[-1].high`!)
    if today_bars:
        live_d_open = float(today_bars[0].open)
        live_d_low = min(float(b.low) for b in today_bars)
        live_d_close = float(today_bars[-1].close)
        live_d_vol = sum(float(b.volume) for b in today_bars)
        live_d_buy = sum(float(b.buy_volume) for b in today_bars)
        live_d_sell = sum(float(b.sell_volume) for b in today_bars)
        live_d_delta = sum(float(b.delta) for b in today_bars)
        prior_today_highs = [float(b.high) for b in today_bars[:-1]]
        safe_live_high = max([live_d_open, live_d_close, *prior_today_highs])
        safe_live_low = min(live_d_low, safe_live_high)
    else:
        live_d_low = l_2h
        live_d_close = p_now
        live_d_vol = 0.0
        live_d_buy = 0.0
        live_d_sell = 0.0
        live_d_delta = 0.0
        safe_live_high = max(p_now, l_2h)
        safe_live_low = l_2h

    if anchor_d is not None and live_d_low <= anchor_d.birth.z_high:
        z_span_d = anchor_d.birth.z_high - anchor_d.birth.z_low
        out["htf_live_penetration_pct"] = _clip(
            (anchor_d.birth.z_high - live_d_low) / z_span_d, 0.0, 1.5
        )
    else:
        out["htf_live_penetration_pct"] = 0.0

    out["htf_live_delta_ratio"] = compute_delta_ratio_bvc(
        live_d_buy,
        live_d_sell,
        live_d_delta,
        safe_live_low,
        safe_live_high,
        live_d_close,
    )

    frac = max(session_fraction(clock), 0.10)
    if v_d_ref is not None and v_d_ref > 0.0 and today_bars:
        out["htf_live_vol_pace"] = _clip((live_d_vol / frac) / v_d_ref, 0.0, 10.0)
    else:
        out["htf_live_vol_pace"] = 1.0

    # Strict canonical ordering and finite-float guarantee
    ordered_out: dict[str, float] = {}
    for col in HTF_FEATURE_COLS:
        val = float(out[col])
        if not math.isfinite(val):
            raise AssertionError(f"Non-finite HTF feature {col}={val}")
        ordered_out[col] = val
    return ordered_out


def extract_htf_zone_features(
    bars: Sequence[Bar],
    fill_idx: int,
    true_zone_low: float,
    uoc_high: float,
    fill_datr: float,
    *,
    symbol: str = "",
    use_cache: bool = True,
) -> dict[str, float]:
    """Extract all 46 strictly causal, scale-free HTF zone features at `fill_idx`.

    Guarantees:
      - Prefix-safe: slices `bars[: fill_idx + 1]` immediately.
      - Completed Daily (`< fill_date`) & Weekly (`< current_monday`) isolation via
        `strict_prior_day=True`.
      - Zero `bars[fill_idx].high` access anywhere (`0.0` bitwise diff if `high=1e6`).
      - Zero `NaN`s even when `K=0` or `n_sup=0`.
    """
    if fill_idx < 0 or fill_idx >= len(bars):
        raise IndexError(f"fill_idx={fill_idx} out of range for len(bars)={len(bars)}")

    prefix = bars[: fill_idx + 1]
    touch_bar = prefix[fill_idx]
    clock = _safe_bar_clock(touch_bar)
    p_now = float(touch_bar.close)
    l_2h = float(touch_bar.low)
    ltf_lo = min(float(true_zone_low), float(uoc_high))
    ltf_hi = max(float(true_zone_low), float(uoc_high))

    daily_series = build_enriched_series(
        prefix,
        "daily",
        clock,
        symbol=symbol,
        use_cache=use_cache,
        strict_prior_day=True,
    )
    weekly_series = build_enriched_series(
        prefix,
        "weekly",
        clock,
        symbol=symbol,
        use_cache=use_cache,
        strict_prior_day=True,
    )

    comp_d = [b for b in daily_series if not b.partial]
    comp_w = [b for b in weekly_series if not b.partial]

    raw_d = _detect_raw_htf_candidates(comp_d, "daily", annotate_broken_idx=False)
    raw_w = _detect_raw_htf_candidates(comp_w, "weekly", annotate_broken_idx=False)

    active_d_dem, active_d_sup = _active_zones_at_cutoff(
        raw_d, comp_d, len(comp_d), MAX_HTF_AGE_DAILY
    )
    active_w_dem, active_w_sup = _active_zones_at_cutoff(
        raw_w, comp_w, len(comp_w), MAX_HTF_AGE_WEEKLY
    )

    a_d = _resolve_scale_safe_atr(
        comp_d, len(comp_d), float(fill_datr), 1.0, ltf_lo, ltf_hi, p_now
    )
    a_w = _resolve_scale_safe_atr(
        comp_w, len(comp_w), float(fill_datr), math.sqrt(5.0), ltf_lo, ltf_hi, p_now
    )
    a_d_fill = (
        float(fill_datr)
        if (math.isfinite(float(fill_datr)) and float(fill_datr) > 0.0)
        else a_d
    )
    v_d_ref = _resolve_completed_avg_vol(comp_d, len(comp_d))

    # Collect today's knowable bars up to fill_idx without touching bars[fill_idx].high
    fill_date = touch_bar.date
    today_rev: list[Bar] = []
    k = fill_idx
    while k >= 0 and prefix[k].date == fill_date:
        bk = prefix[k]
        kc = known_clock(bk)
        if kc is not None and kc <= clock:
            today_rev.append(bk)
        k -= 1
    today_bars = list(reversed(today_rev))

    return _assemble_htf_feature_dict(
        active_d_demand=active_d_dem,
        active_d_supply=active_d_sup,
        active_w_demand=active_w_dem,
        active_w_supply=active_w_sup,
        a_d=a_d,
        a_w=a_w,
        a_d_fill=a_d_fill,
        v_d_ref=v_d_ref,
        ltf_lo=ltf_lo,
        ltf_hi=ltf_hi,
        p_now=p_now,
        l_2h=l_2h,
        clock=clock,
        today_bars=today_bars,
    )


# ---------------------------------------------------------------------------
# Symbol-Batched Fast Extractor (`~5-20s` for 2,801 Rows + 10-Row Parity Check)
# ---------------------------------------------------------------------------


def _build_full_symbol_completed_htf(
    bars: Sequence[Bar],
    timeframe: str,
) -> tuple[list[str], list[EnrichedPeriodBar]]:
    """Build full symbol pre-2024 completed HTF series for fast chronological prefix slicing."""
    grouped: dict[str, list[Bar]] = {}
    for bar in bars:
        if known_clock(bar) is None:
            continue
        grouped.setdefault(_period_key(timeframe, bar.date), []).append(bar)
    ordered_keys = sorted(grouped)
    completed_pairs = [(key, _aggregate_enriched(grouped[key])) for key in ordered_keys]
    built = _build_completed_enriched_from_ordered_aggs(timeframe, completed_pairs)
    return ordered_keys, built


def _select_stratified_indices(df: pd.DataFrame, n_samples: int = 12) -> list[int]:
    """Deterministically select stratified row positions across years & intraday slots."""
    if len(df) <= n_samples:
        return list(range(len(df)))
    work = df.reset_index(drop=True)
    chosen: list[int] = []
    if "return_year" in work.columns:
        for _, grp in work.groupby("return_year", sort=True):
            mid_pos = int(grp.index[len(grp) // 2])
            chosen.append(mid_pos)
    step = max(1, len(work) // n_samples)
    for pos in range(0, len(work), step):
        if pos not in chosen:
            chosen.append(pos)
        if len(chosen) >= n_samples:
            break
    return sorted(chosen[:n_samples])


def build_htf_features_for_dataset(
    df: pd.DataFrame,
    data_dir: Path = DATA_DIR,
    out_path: Path | None = DEFAULT_OUTPUT_CSV,
    *,
    verify_parity_rows: int = 10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Batch-extract 46 strictly causal HTF features across `df` symbol-by-symbol.

    Verifies exact parity (`<= 1e-12`) against single-row prefix-sliced
    `extract_htf_zone_features(bars[:fill_idx + 1], ..., use_cache=False)` on
    `verify_parity_rows` stratified rows before returning/writing `out_path`.
    """
    required_cols = [*COMPOSITE_KEY_COLS, "fill_index", "true_zone_low", "uoc_high", "fill_datr"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in input DataFrame: {missing}")

    if int(df.duplicated(subset=COMPOSITE_KEY_COLS).sum()) != 0:
        raise AssertionError("Duplicate COMPOSITE_KEY_COLS in input DataFrame")

    # Strict pre-2024 date fence assertion on input DataFrame
    max_decided = str(df["decided_at"].astype(str).max())
    if max_decided >= PRE_2024_CUTOFF:
        raise AssertionError(f"Input df violates pre-2024 fence: max decided_at={max_decided}")
    if "return_date" in df.columns:
        max_ret_date = str(df["return_date"].astype(str).max())
        if max_ret_date >= PRE_2024_CUTOFF:
            raise AssertionError(f"Input df violates pre-2024 fence: max return_date={max_ret_date}")

    from bisect import bisect_left

    n_rows = len(df)
    feat_matrix = np.zeros((n_rows, len(HTF_FEATURE_COLS)), dtype=np.float64)
    col_to_j = {col: j for j, col in enumerate(HTF_FEATURE_COLS)}

    symbol_zone_stats: list[dict[str, Any]] = []
    work = df.reset_index(drop=True)

    for sym_raw, grp in work.groupby("symbol", sort=True):
        sym = str(sym_raw).strip().upper()
        bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)

        d_keys, all_comp_d = _build_full_symbol_completed_htf(bars, "daily")
        w_keys, all_comp_w = _build_full_symbol_completed_htf(bars, "weekly")

        raw_d = _detect_raw_htf_candidates(all_comp_d, "daily", annotate_broken_idx=True)
        raw_w = _detect_raw_htf_candidates(all_comp_w, "weekly", annotate_broken_idx=True)

        dedup_d_full = _deduplicate_candidates_at_cutoff(raw_d, len(all_comp_d))
        dedup_w_full = _deduplicate_candidates_at_cutoff(raw_w, len(all_comp_w))
        symbol_zone_stats.append(
            {
                "symbol": sym,
                "n_daily_bars": len(all_comp_d),
                "n_weekly_bars": len(all_comp_w),
                "d_demand_total": sum(1 for z in dedup_d_full if z.side == "demand"),
                "d_supply_total": sum(1 for z in dedup_d_full if z.side == "supply"),
                "w_demand_total": sum(1 for z in dedup_w_full if z.side == "demand"),
                "w_supply_total": sum(1 for z in dedup_w_full if z.side == "supply"),
            }
        )

        # Process rows in chronological order of fill_index
        grp_sorted = grp.sort_values("fill_index", kind="mergesort")
        for row_pos, row in grp_sorted.iterrows():
            fill_idx = int(row["fill_index"])
            if fill_idx < 0 or fill_idx >= len(bars):
                raise IndexError(
                    f"{sym}: fill_index={fill_idx} out of bounds for {len(bars)} pre-2024 bars"
                )
            touch_bar = bars[fill_idx]
            clock = _safe_bar_clock(touch_bar)
            fill_date = touch_bar.date
            fill_monday = _period_key("weekly", fill_date)

            m_d = bisect_left(d_keys, fill_date)
            m_w = bisect_left(w_keys, fill_monday)

            active_d_dem, active_d_sup = _active_zones_at_cutoff(
                raw_d, all_comp_d, m_d, MAX_HTF_AGE_DAILY
            )
            active_w_dem, active_w_sup = _active_zones_at_cutoff(
                raw_w, all_comp_w, m_w, MAX_HTF_AGE_WEEKLY
            )

            p_now = float(touch_bar.close)
            l_2h = float(touch_bar.low)
            tz_low = float(row["true_zone_low"])
            u_hi = float(row["uoc_high"])
            f_datr = float(row["fill_datr"])
            ltf_lo = min(tz_low, u_hi)
            ltf_hi = max(tz_low, u_hi)

            a_d = _resolve_scale_safe_atr(
                all_comp_d, m_d, f_datr, 1.0, ltf_lo, ltf_hi, p_now
            )
            a_w = _resolve_scale_safe_atr(
                all_comp_w, m_w, f_datr, math.sqrt(5.0), ltf_lo, ltf_hi, p_now
            )
            a_d_fill = f_datr if (math.isfinite(f_datr) and f_datr > 0.0) else a_d
            v_d_ref = _resolve_completed_avg_vol(all_comp_d, m_d)

            today_rev: list[Bar] = []
            k = fill_idx
            while k >= 0 and bars[k].date == fill_date:
                bk = bars[k]
                kc = known_clock(bk)
                if kc is not None and kc <= clock:
                    today_rev.append(bk)
                k -= 1
            today_bars = list(reversed(today_rev))

            feats = _assemble_htf_feature_dict(
                active_d_demand=active_d_dem,
                active_d_supply=active_d_sup,
                active_w_demand=active_w_dem,
                active_w_supply=active_w_sup,
                a_d=a_d,
                a_w=a_w,
                a_d_fill=a_d_fill,
                v_d_ref=v_d_ref,
                ltf_lo=ltf_lo,
                ltf_hi=ltf_hi,
                p_now=p_now,
                l_2h=l_2h,
                clock=clock,
                today_bars=today_bars,
            )

            pos_int = int(row_pos)
            for col, val in feats.items():
                feat_matrix[pos_int, col_to_j[col]] = val

    out_df = work[COMPOSITE_KEY_COLS].copy()
    feat_df = pd.DataFrame(feat_matrix, columns=HTF_FEATURE_COLS)
    out_df = pd.concat([out_df, feat_df], axis=1)

    if int(out_df[HTF_FEATURE_COLS].isna().sum().sum()) != 0:
        raise AssertionError("NaN detected in batch-extracted HTF features")
    if not np.all(np.isfinite(out_df[HTF_FEATURE_COLS].to_numpy(dtype=np.float64))):
        raise AssertionError("Inf detected in batch-extracted HTF features")

    # Mandatory stratified parity check vs prefix-sliced single-row API (use_cache=False)
    max_parity_diff = 0.0
    parity_indices = _select_stratified_indices(work, max(verify_parity_rows, 1))
    for pos in parity_indices:
        row = work.iloc[pos]
        sym = str(row["symbol"]).strip().upper()
        bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        fill_idx = int(row["fill_index"])
        single_feats = extract_htf_zone_features(
            bars[: fill_idx + 1],
            fill_idx,
            float(row["true_zone_low"]),
            float(row["uoc_high"]),
            float(row["fill_datr"]),
            symbol=sym,
            use_cache=False,
        )
        for col in HTF_FEATURE_COLS:
            diff = abs(float(out_df.iloc[pos][col]) - float(single_feats[col]))
            if diff > max_parity_diff:
                max_parity_diff = diff
            if diff > 1e-12:
                raise AssertionError(
                    f"Batch vs prefix-slice parity failed at row {pos} ({sym} idx={fill_idx}) "
                    f"col={col}: batch={out_df.iloc[pos][col]} vs single={single_feats[col]} "
                    f"(diff={diff:.3e})"
                )

    if out_path is not None:
        out_p = Path(out_path)
        _assert_not_holdout_path(out_p)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_p, index=False)

    diagnostics = {
        "n_rows": len(out_df),
        "n_symbols": len(symbol_zone_stats),
        "n_features": len(HTF_FEATURE_COLS),
        "parity_rows_checked": len(parity_indices),
        "max_batch_vs_prefix_diff": max_parity_diff,
        "symbol_zone_stats": symbol_zone_stats,
    }
    return out_df, diagnostics


# ---------------------------------------------------------------------------
# 6. Built-In Gate-0 Anti-Leakage, Scale-Invariance & Zero-NaN Checks
# ---------------------------------------------------------------------------


def _scale_bar_for_test(bar: Bar, price_scale: float, vol_scale: float) -> Bar:
    """Scale every price/ATR/EMA field by `price_scale` and volume/orderflow by `vol_scale`."""
    scaled_fp = tuple(
        FootprintLevel(
            price=lvl.price * price_scale,
            buy=lvl.buy * vol_scale,
            sell=lvl.sell * vol_scale,
        )
        for lvl in bar.footprint
    )
    return Bar(
        interval=bar.interval,
        date=bar.date,
        time=bar.time,
        open=bar.open * price_scale,
        high=bar.high * price_scale,
        low=bar.low * price_scale,
        close=bar.close * price_scale,
        volume=bar.volume * vol_scale,
        upper_wick_pct=bar.upper_wick_pct,
        lower_wick_pct=bar.lower_wick_pct,
        body_pct=bar.body_pct,
        tr=bar.tr * price_scale,
        atr_14=(None if bar.atr_14 is None else bar.atr_14 * price_scale),
        datr_14=(None if bar.datr_14 is None else bar.datr_14 * price_scale),
        avg_volume_14d=(
            None if bar.avg_volume_14d is None else bar.avg_volume_14d * vol_scale
        ),
        ema_20=(None if bar.ema_20 is None else bar.ema_20 * price_scale),
        ema_50=(None if bar.ema_50 is None else bar.ema_50 * price_scale),
        buy_volume=bar.buy_volume * vol_scale,
        sell_volume=bar.sell_volume * vol_scale,
        delta=bar.delta * vol_scale,
        footprint=scaled_fp,
    )


def run_htf_gate0_checks(
    base_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Run all 8 mandatory HTF Gate-0 anti-leakage, invariance, and schema checks."""
    work = base_df.reset_index(drop=True)
    sample_indices = _select_stratified_indices(work, 12)

    # Ensure at least two 15:15:00 daily-close touch bars are explicitly included
    close_1515_indices: list[int] = []
    for pos in range(len(work)):
        row = work.iloc[pos]
        sym = str(row["symbol"]).strip().upper()
        bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        f_idx = int(row["fill_index"])
        if bars[f_idx].time == "15:15:00":
            close_1515_indices.append(pos)
            if len(close_1515_indices) >= 3:
                break
    for c_pos in close_1515_indices:
        if c_pos not in sample_indices:
            sample_indices.append(c_pos)

    # 1. Pre-2024 Fence & Schema Contract
    assert len(htf_df) == len(work) == 2801, f"Expected 2801 rows, got {len(htf_df)}"
    assert list(htf_df.columns) == [*COMPOSITE_KEY_COLS, *HTF_FEATURE_COLS]
    assert int(htf_df.duplicated(subset=COMPOSITE_KEY_COLS).sum()) == 0
    for k_col in COMPOSITE_KEY_COLS:
        assert (htf_df[k_col].values == work[k_col].values).all(), f"Key mismatch on {k_col}"
    assert_no_banned_features(HTF_FEATURE_COLS, "Gate0 HTF_FEATURE_COLS")

    # 2. Multi-Clock / Multi-Weekday Real-Bar Truncation Invariance (<= 1e-12, use_cache=False)
    max_trunc_diff = 0.0
    for pos in sample_indices:
        row = work.iloc[pos]
        sym = str(row["symbol"]).strip().upper()
        bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        f_idx = int(row["fill_index"])
        tz_lo = float(row["true_zone_low"])
        u_hi = float(row["uoc_high"])
        f_datr = float(row["fill_datr"])

        f_full = extract_htf_zone_features(
            bars, f_idx, tz_lo, u_hi, f_datr, symbol=sym, use_cache=False
        )
        f_trunc = extract_htf_zone_features(
            bars[: f_idx + 1], f_idx, tz_lo, u_hi, f_datr, symbol=sym, use_cache=False
        )
        for col in HTF_FEATURE_COLS:
            d = abs(f_full[col] - f_trunc[col])
            if d > max_trunc_diff:
                max_trunc_diff = d
            assert d <= 1e-12, f"Truncation diff {d:.3e} on {col} at row {pos}"

    # 3. Adversarial Future-Bar Mutation (0.0 bitwise diff)
    max_future_mut_diff = 0.0
    for pos in sample_indices[:6]:
        row = work.iloc[pos]
        sym = str(row["symbol"]).strip().upper()
        bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        f_idx = int(row["fill_index"])
        tz_lo = float(row["true_zone_low"])
        u_hi = float(row["uoc_high"])
        f_datr = float(row["fill_datr"])

        f_orig = extract_htf_zone_features(
            bars, f_idx, tz_lo, u_hi, f_datr, symbol=sym, use_cache=False
        )
        mut_bars = list(bars)
        for j in range(f_idx + 1, min(len(mut_bars), f_idx + 120)):
            b = mut_bars[j]
            mut_bars[j] = replace(
                b,
                open=b.open * 40.0,
                high=1e6,
                low=0.01,
                close=0.02,
                volume=b.volume * 100.0,
                delta=-1e8,
            )
        f_mut = extract_htf_zone_features(
            mut_bars, f_idx, tz_lo, u_hi, f_datr, symbol=sym, use_cache=False
        )
        for col in HTF_FEATURE_COLS:
            d = abs(f_orig[col] - f_mut[col])
            if d > max_future_mut_diff:
                max_future_mut_diff = d
            assert d == 0.0, f"Future mutation diff {d:.3e} on {col} at row {pos}"

    # 4. Touch-Bar High Isolation (`bars[fill_idx].high = 1e6` -> 0.0 diff incl. 15:15:00!)
    max_high_leak_diff = 0.0
    assert len(close_1515_indices) >= 1, "Expected at least one 15:15:00 touch bar"
    for pos in sample_indices:
        row = work.iloc[pos]
        sym = str(row["symbol"]).strip().upper()
        bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        f_idx = int(row["fill_index"])
        tz_lo = float(row["true_zone_low"])
        u_hi = float(row["uoc_high"])
        f_datr = float(row["fill_datr"])

        f_orig = extract_htf_zone_features(
            bars[: f_idx + 1], f_idx, tz_lo, u_hi, f_datr, symbol=sym, use_cache=False
        )
        mut_prefix = list(bars[: f_idx + 1])
        mut_prefix[f_idx] = replace(mut_prefix[f_idx], high=1e6)
        f_hi = extract_htf_zone_features(
            mut_prefix, f_idx, tz_lo, u_hi, f_datr, symbol=sym, use_cache=False
        )
        for col in HTF_FEATURE_COLS:
            d = abs(f_orig[col] - f_hi[col])
            if d > max_high_leak_diff:
                max_high_leak_diff = d
            assert d == 0.0, (
                f"bars[fill_idx].high=1e6 leaked into {col} at row {pos} "
                f"(time={bars[f_idx].time}): diff={d:.3e}"
            )

    # 5. Intraday Partial Non-Confirmation & Non-Invalidation of Completed Zones
    pos0 = close_1515_indices[0]
    row0 = work.iloc[pos0]
    sym0 = str(row0["symbol"]).strip().upper()
    bars0 = load_strictly_pre2024_bars(sym0, data_dir=data_dir, use_cache=True)
    f_idx0 = int(row0["fill_index"])
    clock0 = decision_clock(bars0[f_idx0])
    d_ser_orig = build_enriched_series(
        bars0[: f_idx0 + 1], "daily", clock0, symbol=sym0, use_cache=False, strict_prior_day=True
    )
    mut_intraday = list(bars0[: f_idx0 + 1])
    fill_d0 = mut_intraday[f_idx0].date
    for k in range(len(mut_intraday) - 1, -1, -1):
        if mut_intraday[k].date != fill_d0:
            break
        mut_intraday[k] = replace(mut_intraday[k], low=0.01, close=0.02, high=1e5)
    d_ser_mut = build_enriched_series(
        mut_intraday, "daily", clock0, symbol=sym0, use_cache=False, strict_prior_day=True
    )
    comp_orig = [b for b in d_ser_orig if not b.partial]
    comp_mut = [b for b in d_ser_mut if not b.partial]
    assert comp_orig == comp_mut, "Intraday mutation leaked into completed Daily series!"

    # 6. 4-Day Holiday-Week (Good Friday / Thursday Close) Weekly Boundary Safety
    holiday_checked = False
    by_week: dict[str, list[Bar]] = {}
    for b in bars0:
        if known_clock(b) is not None:
            by_week.setdefault(_period_key("weekly", b.date), []).append(b)
    for wk_key in sorted(by_week):
        wk_bars = by_week[wk_key]
        last_d = date.fromisoformat(wk_bars[-1].date)
        if last_d.weekday() == 3:  # Thursday final trading day of a 4-day holiday week
            thu_bar = wk_bars[-1]
            thu_idx = bars0.index(thu_bar)
            thu_clock = decision_clock(thu_bar)
            w_at_thu = build_enriched_series(
                bars0[: thu_idx + 1], "weekly", thu_clock, use_cache=False
            )
            assert w_at_thu[-1].period == wk_key and w_at_thu[-1].partial is True, (
                "4-day holiday week prematurely marked complete on Thursday!"
            )
            if thu_idx + 1 < len(bars0):
                nxt_bar = bars0[thu_idx + 1]
                nxt_clock = decision_clock(nxt_bar)
                if _period_key("weekly", nxt_bar.date) > wk_key:
                    w_at_mon = build_enriched_series(
                        bars0[: thu_idx + 2], "weekly", nxt_clock, use_cache=False
                    )
                    prev_wk_bars = [wb for wb in w_at_mon if wb.period == wk_key]
                    assert len(prev_wk_bars) == 1 and prev_wk_bars[0].partial is False
                    holiday_checked = True
                    break
    assert holiday_checked, "Could not locate a 4-day Thursday-ending holiday week for test"

    # 7. Exact Price (x 7.31) & Volume (x 3.19) Scale Invariance (<= 1e-12)
    p_scale = 7.31
    v_scale = 3.19
    max_scale_diff = 0.0
    for pos in sample_indices[:8]:
        row = work.iloc[pos]
        sym = str(row["symbol"]).strip().upper()
        bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        f_idx = int(row["fill_index"])
        tz_lo = float(row["true_zone_low"])
        u_hi = float(row["uoc_high"])
        f_datr = float(row["fill_datr"])

        prefix = bars[: f_idx + 1]
        scaled_prefix = [_scale_bar_for_test(b, p_scale, v_scale) for b in prefix]

        f_unscaled = extract_htf_zone_features(
            prefix, f_idx, tz_lo, u_hi, f_datr, symbol=sym, use_cache=False
        )
        f_scaled = extract_htf_zone_features(
            scaled_prefix,
            f_idx,
            tz_lo * p_scale,
            u_hi * p_scale,
            f_datr * p_scale,
            symbol=sym,
            use_cache=False,
        )
        for col in HTF_FEATURE_COLS:
            d = abs(f_unscaled[col] - f_scaled[col])
            if d > max_scale_diff:
                max_scale_diff = d
            assert d <= 1e-12, (
                f"Scale invariance failed on {col} at row {pos}: "
                f"unscaled={f_unscaled[col]} vs scaled={f_scaled[col]} (diff={d:.3e})"
            )

    # 8. Empty-Set (K=0), Blue-Sky (n_sup=0), BVC Zero-Volume Fallback & Zero-NaN Test
    tiny_prefix = [
        replace(b, buy_volume=0.0, sell_volume=0.0, delta=0.0) for b in bars0[:8]
    ]
    f_empty = extract_htf_zone_features(
        tiny_prefix,
        len(tiny_prefix) - 1,
        float(tiny_prefix[-1].low),
        float(tiny_prefix[-1].high),
        max(float(tiny_prefix[-1].high - tiny_prefix[-1].low), 1.0),
        symbol="EMPTY_TEST",
        use_cache=False,
    )
    assert len(f_empty) == len(HTF_FEATURE_COLS)
    assert all(math.isfinite(v) for v in f_empty.values())
    assert f_empty["htf_d_has_anchor"] == 0.0 and f_empty["htf_w_has_anchor"] == 0.0
    assert f_empty["htf_d_blue_sky_flag"] == 1.0 and f_empty["htf_w_blue_sky_flag"] == 1.0
    assert f_empty["htf_d_supply_proximity"] == 0.0 and f_empty["htf_w_supply_proximity"] == 0.0

    total_nans = int(htf_df[HTF_FEATURE_COLS].isna().sum().sum())
    assert total_nans == 0, f"Found {total_nans} NaNs in htf_df"

    return {
        "gate0_passed": True,
        "n_sample_rows": len(sample_indices),
        "n_1515_rows": len(close_1515_indices),
        "max_trunc_diff": max_trunc_diff,
        "max_future_mut_diff": max_future_mut_diff,
        "max_high_leak_diff": max_high_leak_diff,
        "max_scale_diff": max_scale_diff,
        "holiday_4day_week_verified": holiday_checked,
        "total_nans": total_nans,
    }


# ---------------------------------------------------------------------------
# CLI Summary Diagnostics & Empirical Pre-2024 Lift Report
# ---------------------------------------------------------------------------


def _fmt_cohort_row(label: str, sub: pd.DataFrame) -> str:
    n = len(sub)
    if n == 0:
        return f"  {label:<44s} | n=   0 | P4 Win=  n/a  | P4 r25=    n/a | P4 r10=    n/a | P3_25 r25=    n/a"
    p4_win = 100.0 * float(sub["win_wide"].mean()) if "win_wide" in sub.columns else float("nan")
    p4_r25 = float(sub["r25_wide"].mean()) if "r25_wide" in sub.columns else float("nan")
    p4_r10 = float(sub["r10_wide"].mean()) if "r10_wide" in sub.columns else float("nan")
    p3_col = "r25_p3_25" if "r25_p3_25" in sub.columns else "r25_p3_20"
    p3_r25 = float(sub[p3_col].mean()) if p3_col in sub.columns else float("nan")
    return (
        f"  {label:<44s} | n={n:4d} | P4 Win={p4_win:5.1f}% | "
        f"P4 r25={p4_r25:+7.3f}R | P4 r10={p4_r10:+7.3f}R | P3_25 r25={p3_r25:+7.3f}R"
    )


def print_htf_summary_report(
    base_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    batch_diag: dict[str, Any],
    gate0_diag: dict[str, Any],
    elapsed_s: float,
    out_path: Path,
) -> None:
    """Print clean HTF zone counts, Gate-0 verification metrics, and empirical pre-2024 lift."""
    z_stats = pd.DataFrame(batch_diag["symbol_zone_stats"])
    merged = pd.concat(
        [base_df.reset_index(drop=True), htf_df[HTF_FEATURE_COLS].reset_index(drop=True)],
        axis=1,
    )

    print("=" * 102)
    print("V2 PHASE B — DAILY & WEEKLY HTF DEMAND/SUPPLY LIFECYCLE ENGINE (`v2_htf_zones.py`)")
    print("=" * 102)
    print(f"Output CSV         : {out_path}")
    print(
        f"Dataset Shape      : {len(htf_df):,} rows x {len(htf_df.columns)} cols "
        f"({len(COMPOSITE_KEY_COLS)} keys + {len(HTF_FEATURE_COLS)} scale-free HTF features)"
    )
    print(f"Active Symbols     : {batch_diag['n_symbols']} (strictly < {PRE_2024_CUTOFF})")
    print(f"Batch Runtime      : {elapsed_s:.2f}s")
    print("-" * 102)
    print("1. PER-STOCK COMPLETED HTF ZONE COUNTS (2015-2023 PRE-2024 CORPUS)")
    for col, label in (
        ("d_demand_total", "Daily Demand  (DBR/RBR)"),
        ("d_supply_total", "Daily Supply  (RBD/DBD)"),
        ("w_demand_total", "Weekly Demand (DBR/RBR)"),
        ("w_supply_total", "Weekly Supply (RBD/DBD)"),
    ):
        s = z_stats[col]
        print(
            f"  {label}: mean={s.mean():6.1f} | median={s.median():5.1f} | "
            f"min={int(s.min()):3d} | max={int(s.max()):3d} | total={int(s.sum()):5d}"
        )

    print("-" * 102)
    print("2. GATE-0 ANTI-LEAKAGE, SCALE-INVARIANCE & ZERO-NAN CHECKS (8/8 PASS)")
    print(
        f"  [PASS] Batch vs Prefix-Slice Parity ({batch_diag['parity_rows_checked']} rows) : "
        f"max_abs_diff = {batch_diag['max_batch_vs_prefix_diff']:.3e} (<= 1e-12)"
    )
    print(
        f"  [PASS] Multi-Clock Real-Bar Truncation ({gate0_diag['n_sample_rows']} rows)    : "
        f"max_abs_diff = {gate0_diag['max_trunc_diff']:.3e} (<= 1e-12)"
    )
    print(
        f"  [PASS] Adversarial Future-Bar Mutation                       : "
        f"max_abs_diff = {gate0_diag['max_future_mut_diff']:.3e} (== 0.0)"
    )
    print(
        f"  [PASS] bars[fill_idx].high = 1e6 ({gate0_diag['n_1515_rows']} at 15:15:00)        : "
        f"max_abs_diff = {gate0_diag['max_high_leak_diff']:.3e} (== 0.0)"
    )
    print(
        f"  [PASS] Price (x7.31) & Volume (x3.19) Scale Invariance       : "
        f"max_abs_diff = {gate0_diag['max_scale_diff']:.3e} (<= 1e-12)"
    )
    print(
        f"  [PASS] 4-Day Holiday Week + Intraday Isolation + Zero-NaN    : "
        f"holiday_ok={gate0_diag['holiday_4day_week_verified']}, total_nans={gate0_diag['total_nans']}"
    )

    for cohort_title, mask in (
        ("3A. EMPIRICAL LIFT ON MODE L1 ACTIONABLE COHORT (2016-2023)", merged["is_actionable_l1"] == 1),
        ("3B. EMPIRICAL LIFT ON STD+A+ COHORT (2016-2023)", merged["is_std_or_aplus"] == 1),
    ):
        sub = merged[mask].copy()
        print("-" * 102)
        print(f"{cohort_title} (n={len(sub):,})")
        d_has = sub["htf_d_has_anchor"] > 0.5
        d_fresh_raw = d_has & (sub["htf_d_anchor_n_touches"] == 0.0)
        d_coformed_fresh = d_fresh_raw & (sub["htf_d_anchor_is_coformed"] > 0.5)
        d_mature_fresh = sub["htf_d_anchor_is_mature_fresh"] > 0.5
        d_retested = d_has & (sub["htf_d_anchor_n_touches"] >= 1.0)
        w_overlap = sub["htf_ltf_inside_w_frac"] > 0.0
        w_anchor = sub["htf_w_has_anchor"] > 0.5
        triple_conf = sub["htf_has_triple_tf_confluence"] > 0.5
        w_bluesky = sub["htf_w_blue_sky_flag"] > 0.5
        w_sup_near = (sub["htf_w_blue_sky_flag"] < 0.5) & (sub["htf_w_dist_to_supply_atr"] <= 1.5)

        print(_fmt_cohort_row("All Cohort Baseline", sub))
        print(_fmt_cohort_row("Daily Anchor Present (htf_d_has_anchor=1)", sub[d_has]))
        print(_fmt_cohort_row("  -> Co-Formed Immature Daily Fresh (Trap)", sub[d_coformed_fresh]))
        print(_fmt_cohort_row("  -> Mature Daily Fresh (is_mature_fresh=1)", sub[d_mature_fresh]))
        print(_fmt_cohort_row("  -> Proven Retested Unbroken Daily (n>=1)", sub[d_retested]))
        print(_fmt_cohort_row("Weekly Demand Overlap (inside_w_frac > 0)", sub[w_overlap]))
        print(_fmt_cohort_row("Weekly Anchor Present (htf_w_has_anchor=1)", sub[w_anchor]))
        print(_fmt_cohort_row("Triple-TF Confluence (2h + Daily + Weekly)", sub[triple_conf]))
        print(_fmt_cohort_row("Weekly Blue-Sky (0 Overhead Weekly Supply)", sub[w_bluesky]))
        print(_fmt_cohort_row("Weekly Supply Overhead <= 1.5 wATR", sub[w_sup_near]))
    print("=" * 102)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build strictly causal V2 Phase B Daily & Weekly HTF zone features (< 2024-01-01)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Path to v2_causal_pre2024.csv (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV path for v2_htf_features_pre2024.csv (default: %(default)s)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Path to RL/data folder containing NSE_*_2hour.csv files.",
    )
    args = parser.parse_args(argv)

    in_path = Path(args.input).resolve()
    out_path = Path(args.output).resolve()
    data_dir = Path(args.data_dir).resolve()
    _assert_not_holdout_path(in_path)
    _assert_not_holdout_path(out_path)

    if not in_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {in_path}")

    base_df = pd.read_csv(in_path)
    if len(base_df) != 2801:
        raise AssertionError(f"Expected 2,801 rows in {in_path.name}, got {len(base_df)}")
    max_dec = str(base_df["decided_at"].astype(str).max())
    if max_dec >= PRE_2024_CUTOFF:
        raise AssertionError(f"Pre-2024 fence violated in {in_path.name}: max decided_at={max_dec}")

    t0 = time.perf_counter()
    htf_df, batch_diag = build_htf_features_for_dataset(
        base_df,
        data_dir=data_dir,
        out_path=out_path,
        verify_parity_rows=10,
    )
    elapsed_build = time.perf_counter() - t0

    gate0_diag = run_htf_gate0_checks(base_df, htf_df, data_dir=data_dir)
    print_htf_summary_report(
        base_df=base_df,
        htf_df=htf_df,
        batch_diag=batch_diag,
        gate0_diag=gate0_diag,
        elapsed_s=elapsed_build,
        out_path=out_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
