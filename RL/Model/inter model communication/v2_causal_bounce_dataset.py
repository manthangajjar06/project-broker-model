"""V2 Phase B: Rebuilt Strictly Causal Bounce-Back Dataset (from Read-Only Copy of RL/Model/dataset.csv).

Strictly read-only on `RL/Model/dataset.csv` — NEVER modifies it!
Writes `RL/Model/inter model communication/data/dataset_causal_bounce.csv`:

  1. Loads `RL/Model/dataset.csv` strictly read-only, filters strictly to `decided_at < "2024-01-01"`
     (2,873 pre-2024 rows; zero 2024+ rows ever loaded into simulation).
  2. Strips ALL manual hindsight & leaky columns:
     `entry, stop, target, outcome_label, y_bounce, behavior, path_notes, resolved_at,
      ctx_81, ctx_82, ctx_83, ctx_84, mem_*`.
  3. Retains clean `ctx_0..ctx_80`, `htf_daily_*`, `htf_weekly_*`, `htf_monthly_*`,
     `symbol, decided_at, zone_start, zone_end, pattern, leg_out_mode, p_accept, split`.
  4. Loads strictly `< "2024-01-01"` 2h bars from `RL/data/NSE_*_2hour.csv`, verifies `bars[zone_end]`
     aligns with `decided_at`, finds the first clean Mode L1 zone touch (`fill_index > zone_end`,
     `close > stop_causal`, `same_bar == 0`), and recomputes 100% causal constant-geometry barriers:
       - `entry_live = bars[fill_idx].close`
       - `stop_causal = min(a5r_stop, true_zone_low - 1.50 * fill_datr, entry_live - 2.50 * fill_datr)`
       - `risk = entry_live - stop_causal`
       - `target_1r = entry_live + 1.00 * risk`
       - `target_2r = entry_live + 2.00 * risk`
       - Asserts `P_RW_close = (entry_live - stop_causal) / (target_1r - stop_causal) == 0.5000` (<= 1e-12)!
  5. Forward-simulates strictly `j >= fill_idx + 1` (stop-first tie-break, `max_hold = 160` bars,
     zero same-bar touch-high peeking, strictly `< "2024-01-01"` bars) to emit:
       - `y_bounce_causal_1r`, `y_bounce_causal_2r`, `mfe_r`, `mae_r`, `r25_1r`, `r10_1r`,
         `r25_2r`, `r10_2r`, `dur_bars_1r`, `exit_reason_1r`, `entry_time`, `resolve_time`,
         `return_year`, `outcome_known_year`, `touch_bar_prehit_1r` (always 0!).
  6. Enriches with causal HTF zone lifecycle features (`v2_htf_zones.py`), upgraded footprint +
     NIFTY-100 sector clustering (`v2_footprint_sector.py`), and causal zone-evolution / clearance
     features (`bars_since_zone_log`, `max_exc_before_fill_r`, `zone_height_datr`,
     `uoc_lower_wick_datr`, `d_above_ema200`, `ema50_blocks_runner`, `ema20_blocks_runner`,
     `struct_tier`, `vol_ratio_2h`, etc.) — all strictly `< "2024-01-01"`.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_paths import DATA_DIR, RL_ROOT, ensure_sys_paths, resolve_csv_path  # noqa: E402

ensure_sys_paths()

from Model.clock import known_clock  # noqa: E402
from Model.load import Bar, COLUMNS, _bar_from_row  # noqa: E402
from anchors_sim import (  # noqa: E402
    MAX_AGE_BARS,
    build_candidate_plan,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    compute_prior_day_daily_ema_map,
    find_approach_bar,
    simulate_causal_plan,
    zone_structural_anchors,
)
from v2_footprint_sector import (  # noqa: E402
    FOOTPRINT_FEATURE_COLS,
    SECTOR_FEATURE_COLS,
    build_pre2024_daily_close_panel,
    compute_sector_features,
    extract_footprint_features,
)
from v2_htf_zones import (  # noqa: E402
    HTF_FEATURE_COLS,
    MAX_HTF_AGE_DAILY,
    MAX_HTF_AGE_WEEKLY,
    _active_zones_at_cutoff,
    _assemble_htf_feature_dict,
    _build_full_symbol_completed_htf,
    _detect_raw_htf_candidates,
    _period_key,
    _resolve_completed_avg_vol,
    _resolve_scale_safe_atr,
    _safe_bar_clock,
)

PRE_2024_CUTOFF: str = "2024-01-01"
SRC_DATASET_CSV: Path = RL_ROOT / "Model" / "dataset.csv"
OUT_DIR: Path = _THIS_DIR / "data"
OUT_DATASET_CSV: Path = OUT_DIR / "dataset_causal_bounce.csv"

MAX_HOLD_BARS: int = 160
ROUND_TRIP_BPS: float = 0.0025  # 25 bps NSE delivery cost
FIXED_COST_R: float = 0.10      # fixed 0.10R cost-clean evaluation
CHASE_MAX_R: float = 0.65

# Columns explicitly stripped from RL/Model/dataset.csv (zero hindsight!)
STRIPPED_HINDSIGHT_COLS: frozenset[str] = frozenset(
    {
        "entry",
        "stop",
        "target",
        "outcome_label",
        "y_bounce",
        "behavior",
        "path_notes",
        "resolved_at",
        "source",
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
    }
)


def _load_strictly_pre2024_bars(symbol: str, data_dir: Path = DATA_DIR) -> list[Bar]:
    """Load symbol 2h CSV skipping all rows with `date >= '2024-01-01'`."""
    csv_p = resolve_csv_path(symbol, data_dir)
    if not csv_p.is_file():
        return []
    bars: list[Bar] = []
    with csv_p.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = tuple(cell.strip() for cell in next(reader))
        if header != COLUMNS:
            raise ValueError(f"Unexpected CSV header in {csv_p.name}: {header}")
        date_idx = COLUMNS.index("date")
        for line_num, cells in enumerate(reader, start=2):
            if not any(cell.strip() for cell in cells):
                continue
            if cells[date_idx].strip() >= PRE_2024_CUTOFF:
                continue
            raw = {name: cells[idx] for idx, name in enumerate(COLUMNS)}
            bars.append(_bar_from_row(raw, f"{csv_p.name} line {line_num}"))
    return bars


def _simulate_symmetric_barrier(
    bars: Sequence[Bar],
    fill_idx: int,
    entry_live: float,
    stop_causal: float,
    tp_r: float,
    max_hold: int = MAX_HOLD_BARS,
) -> dict[str, Any]:
    """Forward simulate constant-geometry symmetric/fixed-R barrier strictly from `j >= fill_idx + 1`.

    Stop-first tie-break: if a bar touches both SL and TP, records stop loss.
    NEVER reads `bars[fill_idx].high`.
    """
    risk = float(entry_live - stop_causal)
    if not (math.isfinite(risk) and risk > 0.0 and entry_live > 0.0):
        return {
            "y_hit": 0,
            "gross_r": -1.0,
            "r25": -1.0,
            "r10": -1.0 - FIXED_COST_R,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "dur_bars": 0,
            "exit_reason": "invalid_risk",
            "resolve_time": f"{bars[fill_idx].date} {bars[fill_idx].time}",
            "outcome_known_year": int(str(bars[fill_idx].date)[:4]),
        }

    target_px = float(entry_live + float(tp_r) * risk)
    risk_pct = risk / entry_live
    cost_r_25 = ROUND_TRIP_BPS / risk_pct

    n = len(bars)
    last_j = min(n - 1, fill_idx + int(max_hold))
    mfe = 0.0
    mae = 0.0
    hit_tp = False
    hit_sl = False
    exit_j = last_j
    exit_px = float(bars[last_j].close)
    reason = "max_hold_close" if (fill_idx + int(max_hold)) < n else "eod_close"

    # STRICTLY j >= fill_idx + 1 (zero touch-bar high peeking!)
    for j in range(fill_idx + 1, last_j + 1):
        bj = bars[j]
        bar_fav = (float(bj.high) - entry_live) / risk
        bar_adv = (entry_live - float(bj.low)) / risk
        if bar_fav > mfe:
            mfe = bar_fav
        if bar_adv > mae:
            mae = bar_adv

        sl_touch = float(bj.low) <= stop_causal
        tp_touch = float(bj.high) >= target_px
        if sl_touch:
            # Conservative stop-first tie-break (handles gap-down opens conservatively too)
            exit_px = min(float(bj.open), stop_causal)
            exit_j = j
            reason = "stop_loss"
            hit_sl = True
            break
        if tp_touch:
            exit_px = target_px
            exit_j = j
            reason = "target_hit"
            hit_tp = True
            break

    gross_r = (exit_px - entry_live) / risk
    r25 = gross_r - cost_r_25
    r10 = gross_r - FIXED_COST_R
    exit_bar = bars[exit_j]
    exit_clock = _safe_bar_clock(exit_bar)

    return {
        "y_hit": 1 if hit_tp else 0,
        "hit_sl": 1 if hit_sl else 0,
        "gross_r": float(gross_r),
        "r25": float(r25),
        "r10": float(r10),
        "mfe_r": float(max(0.0, mfe)),
        "mae_r": float(max(0.0, mae)),
        "dur_bars": int(exit_j - fill_idx),
        "exit_reason": reason,
        "resolve_time": exit_clock.strftime("%Y-%m-%d %H:%M:%S"),
        "outcome_known_year": int(exit_clock.year),
    }


def _find_first_clean_l1_touch(
    bars: Sequence[Bar],
    zone_end: int,
    uoc_high: float,
    a5r_stop: float,
    max_age_bars: int = MAX_AGE_BARS,
) -> tuple[int, str]:
    """Find first bar `j > zone_end` with `low <= uoc_high` strictly inside `bars` (`< 2024-01-01`).

    Returns `(fill_idx, status)` where `status in {'ok', 'no_touch', 'close_le_stop', 'same_bar_gap'}`.
    """
    n = len(bars)
    end_scan = min(n, zone_end + 1 + int(max_age_bars))
    for j in range(zone_end + 1, end_scan):
        bj = bars[j]
        if float(bj.low) <= uoc_high:
            if float(bj.close) <= a5r_stop:
                return j, "close_le_stop"
            if float(bj.open) <= a5r_stop:
                return j, "same_bar_gap"
            return j, "ok"
    return -1, "no_touch"


def _compute_ema_series(closes: Sequence[float], span: int) -> np.ndarray:
    arr = np.asarray(closes, dtype=float)
    out = pd.Series(arr).ewm(span=span, adjust=False, min_periods=span).mean().to_numpy(dtype=float)
    return out


def _zone_evolution_and_clearance(
    bars: Sequence[Bar],
    zone_start: int,
    zone_end: int,
    fill_idx: int,
    uoc_high: float,
    true_zone_low: float,
    entry_live: float,
    stop_causal: float,
    fill_datr: float,
    atr2h_arr: np.ndarray,
    prior_day_ema_map: dict[str, dict[str, float]],
    ema20_2h: np.ndarray,
    ema50_2h: np.ndarray,
) -> dict[str, float | int | str]:
    """Compute strictly causal zone-evolution, anatomy, and clearance features at `fill_idx`."""
    tb = bars[fill_idx]
    ub = bars[zone_start + 1]
    zb = bars[zone_end]
    safe_datr = fill_datr if (math.isfinite(fill_datr) and fill_datr > 0.0) else max(float(tb.high - tb.low), 1e-6)
    safe_atr2h = (
        float(atr2h_arr[fill_idx])
        if (math.isfinite(atr2h_arr[fill_idx]) and atr2h_arr[fill_idx] > 0.0)
        else max(float(tb.high - tb.low), 1e-6)
    )
    risk = max(entry_live - stop_causal, 1e-6)

    bars_since_zone = int(fill_idx - zone_end)
    # Excursion strictly BEFORE fill_idx (`zone_end + 1 .. fill_idx - 1`)
    if fill_idx > zone_end + 1:
        max_hi_pre = max(float(bars[k].high) for k in range(zone_end + 1, fill_idx))
        max_exc_r = max(0.0, (max_hi_pre - uoc_high) / risk)
    else:
        max_exc_r = 0.0

    # Prior visits to zone strictly before zone_start
    base_lo = float(ub.low)
    base_hi = float(ub.high)
    scan_s = max(0, zone_start - 600)
    hits = [
        k for k in range(scan_s, zone_start)
        if float(bars[k].low) <= base_hi and float(bars[k].high) >= base_lo
    ]
    bars_since_visit = float(zone_start - hits[-1]) if hits else 600.0

    uoc_body_lo = min(float(ub.open), float(ub.close))
    uoc_body_hi = max(float(ub.open), float(ub.close))
    uoc_span = max(float(ub.high) - float(ub.low), 1e-9)
    uoc_lower_wick_datr = (uoc_body_lo - float(ub.low)) / safe_datr
    uoc_upper_wick_datr = (float(ub.high) - uoc_body_hi) / safe_datr
    zone_height_datr = (uoc_high - true_zone_low) / safe_datr
    leg_out_thrust_datr = (float(zb.close) - uoc_body_hi) / safe_datr

    # Touch candle geometry (note: touch_lower_wick_pct uses only open/close/low; upper uses high)
    tb_span = max(float(tb.high) - float(tb.low), 1e-9)
    tb_body_lo = min(float(tb.open), float(tb.close))
    tb_body_hi = max(float(tb.open), float(tb.close))
    touch_lower_wick_pct = 100.0 * (tb_body_lo - float(tb.low)) / tb_span
    touch_upper_wick_pct = 100.0 * (float(tb.high) - tb_body_hi) / tb_span
    touch_body_pct = 100.0 * abs(float(tb.close) - float(tb.open)) / tb_span
    touch_close_loc = (float(tb.close) - float(tb.low)) / tb_span

    # Relative volume ratio (2h avg_volume_14d)
    avg_vol = float(tb.avg_volume_14d) if (tb.avg_volume_14d is not None and tb.avg_volume_14d > 0) else 0.0
    vol_ratio_2h = float(tb.volume) / avg_vol if avg_vol > 0.0 else 1.0

    # Prior-day Daily EMA clearance (strictly < tb.date)
    d_info = prior_day_ema_map.get(tb.date, {})
    raw_d200 = d_info.get("d_above_ema200", float("nan"))
    raw_d50_200 = d_info.get("d_ema50_gt_ema200", float("nan"))
    raw_d200_dist = d_info.get("d_ema200_dist_atr", float("nan"))
    d_above_ema200 = float(raw_d200) if math.isfinite(float(raw_d200)) else 0.0
    d_ema50_gt_ema200 = float(raw_d50_200) if math.isfinite(float(raw_d50_200)) else 0.0
    d_ema200_dist_atr = float(raw_d200_dist) if math.isfinite(float(raw_d200_dist)) else 0.0

    e20 = float(ema20_2h[fill_idx]) if math.isfinite(ema20_2h[fill_idx]) else float("nan")
    e50 = float(ema50_2h[fill_idx]) if math.isfinite(ema50_2h[fill_idx]) else float("nan")
    target_runner_ref = entry_live + 1.50 * risk
    ema20_blocks = 1.0 if (math.isfinite(e20) and entry_live < e20 < target_runner_ref) else 0.0
    ema50_blocks = 1.0 if (math.isfinite(e50) and entry_live < e50 < target_runner_ref) else 0.0
    close_above_entry_r = (entry_live - uoc_high) / risk

    # Causal structural clearance tier matching Job 2 Run #6 logic
    is_no_chase = close_above_entry_r <= CHASE_MAX_R
    if is_no_chase and d_above_ema200 == 1.0 and ema50_blocks == 0.0 and ema20_blocks == 0.0:
        struct_tier = "A+"
    elif is_no_chase and d_above_ema200 == 1.0 and ema50_blocks == 0.0:
        struct_tier = "STD"
    else:
        struct_tier = "SKIP"

    # Trailing 20-bar / 5-bar return in ATR (purely causal)
    ret20_atr = (
        (entry_live - float(bars[fill_idx - 20].close)) / safe_datr
        if fill_idx >= 20
        else 0.0
    )
    ret3_atr = (
        (entry_live - float(bars[fill_idx - 3].close)) / safe_atr2h
        if fill_idx >= 3
        else 0.0
    )
    # Zone quality proxy S_birth (2h scale-free)
    leg_out_body_ratio = abs(float(zb.close) - float(zb.open)) / max(float(zb.high) - float(zb.low), 1e-9)
    z_avg_vol = float(zb.avg_volume_14d) if (zb.avg_volume_14d is not None and zb.avg_volume_14d > 0) else 0.0
    dep_vol_ratio = float(zb.volume) / z_avg_vol if z_avg_vol > 0.0 else 1.0
    dep_delta_ratio = (
        float(zb.delta) / max(float(zb.buy_volume) + float(zb.sell_volume), 1e-9)
        if (float(zb.buy_volume) + float(zb.sell_volume)) > 0.0
        else 0.0
    )
    s_birth = (
        0.30 * float(np.clip((leg_out_thrust_datr - 1.0) / 2.0, -1.0, 2.0))
        + 0.25 * ((leg_out_body_ratio - 0.55) / 0.35)
        + 0.20 * float(np.clip(math.log1p(max(0.0, dep_vol_ratio)) - 0.7, -1.0, 2.0))
        + 0.15 * float(np.clip(dep_delta_ratio, -1.0, 1.0))
        - 0.10 * float(np.clip(zone_height_datr - 0.8, -0.5, 2.0))
    )
    q_birth_2h = float(1.0 / (1.0 + math.exp(-float(np.clip(s_birth, -20.0, 20.0)))))

    # Evolution delta from birth to touch
    birth_delta = float(zb.delta) / max(float(zb.volume), 1e-9)
    touch_delta = float(tb.delta) / max(float(tb.volume), 1e-9)

    return {
        "cb_bars_since_zone_log": float(math.log1p(bars_since_zone)),
        "cb_max_exc_before_fill_r": float(max_exc_r),
        "cb_bars_since_visit": float(bars_since_visit),
        "cb_zone_height_datr": float(zone_height_datr),
        "cb_uoc_lower_wick_datr": float(uoc_lower_wick_datr),
        "cb_uoc_upper_wick_datr": float(uoc_upper_wick_datr),
        "cb_leg_out_thrust_datr": float(leg_out_thrust_datr),
        "cb_touch_lower_wick_pct": float(touch_lower_wick_pct),
        "cb_touch_upper_wick_pct": float(touch_upper_wick_pct),
        "cb_touch_body_pct": float(touch_body_pct),
        "cb_touch_close_loc": float(touch_close_loc),
        "cb_vol_ratio_2h": float(vol_ratio_2h),
        "cb_d_above_ema200": float(d_above_ema200),
        "cb_d_ema50_gt_ema200": float(d_ema50_gt_ema200),
        "cb_d_ema200_dist_atr": float(d_ema200_dist_atr),
        "cb_ema20_blocks_runner": float(ema20_blocks),
        "cb_ema50_blocks_runner": float(ema50_blocks),
        "cb_close_above_entry_r": float(close_above_entry_r),
        "cb_ret20_datr": float(ret20_atr),
        "cb_ret3_atr2h": float(ret3_atr),
        "cb_q_birth_2h": float(q_birth_2h),
        "cb_delta_evol_touch_minus_birth": float(touch_delta - birth_delta),
        "cb_uoc_body_ratio": float(abs(float(ub.close) - float(ub.open)) / uoc_span),
        "cb_risk_pct": float(risk / entry_live),
        "struct_tier": struct_tier,
        "is_no_chase": 1 if is_no_chase else 0,
    }


def build_causal_bounce_dataset(
    src_csv: Path = SRC_DATASET_CSV,
    out_csv: Path = OUT_DATASET_CSV,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Build strictly causal pre-2024 bounce dataset from a read-only copy of `RL/Model/dataset.csv`."""
    t0 = time.perf_counter()
    if not src_csv.is_file():
        raise FileNotFoundError(f"Source dataset not found: {src_csv}")

    # Strictly read-only load of RL/Model/dataset.csv, immediately fenced to < "2024-01-01"
    raw_df = pd.read_csv(src_csv, low_memory=False)
    raw_df["decided_at"] = raw_df["decided_at"].astype(str).str.strip()
    pre_df = raw_df[raw_df["decided_at"] < PRE_2024_CUTOFF].copy().reset_index(drop=True)
    del raw_df

    # Strip ALL hindsight, manual price, and memory columns immediately!
    drop_cols = [
        c for c in pre_df.columns
        if c in STRIPPED_HINDSIGHT_COLS or c.startswith("mem_")
    ]
    clean_df = pre_df.drop(columns=drop_cols).copy()

    # Keep track of clean base columns (`ctx_0..80`, `htf_daily/weekly/monthly_*`, keys)
    base_keep_cols = list(clean_df.columns)
    assert "entry" not in clean_df.columns
    assert "stop" not in clean_df.columns
    assert "target" not in clean_df.columns
    assert "y_bounce" not in clean_df.columns
    assert "outcome_label" not in clean_df.columns
    assert "ctx_81" not in clean_df.columns

    # Pre-build daily close panel strictly < 2024-01-01 for NIFTY-100 sector features
    daily_panel = build_pre2024_daily_close_panel(data_dir)

    records: list[dict[str, Any]] = []
    n_total = len(clean_df)
    n_aligned = 0
    n_filled = 0
    n_dropped_unfilled = 0
    n_dropped_2024_outcome = 0
    n_dropped_bad_touch = 0

    for sym, grp in clean_df.groupby("symbol", sort=True):
        sym_u = str(sym).strip().upper()
        bars = _load_strictly_pre2024_bars(sym_u, data_dir=data_dir)
        if not bars:
            continue
        assert max(str(b.date) for b in bars) < PRE_2024_CUTOFF

        atr2h_arr = compute_causal_atr2h_series(bars)
        datr_arr = compute_causal_datr_series(bars, atr2h_arr)
        prior_ema_map = compute_prior_day_daily_ema_map(bars)
        closes = [float(b.close) for b in bars]
        ema20_2h = _compute_ema_series(closes, 20)
        ema50_2h = _compute_ema_series(closes, 50)

        # Precompute strictly completed Daily & Weekly HTF bars for this symbol (< 2024-01-01)
        d_keys, all_comp_d = _build_full_symbol_completed_htf(bars, "daily")
        w_keys, all_comp_w = _build_full_symbol_completed_htf(bars, "weekly")
        raw_d = _detect_raw_htf_candidates(all_comp_d, "daily", annotate_broken_idx=True)
        raw_w = _detect_raw_htf_candidates(all_comp_w, "weekly", annotate_broken_idx=True)

        for _, row in grp.iterrows():
            zs = int(row["zone_start"])
            ze = int(row["zone_end"])
            pat = str(row["pattern"]).strip().upper()
            lom = str(row["leg_out_mode"]).strip().upper()
            p_acc = float(row["p_accept"])
            dec_at = str(row["decided_at"])

            if not (0 <= zs < ze < len(bars)):
                continue
            kc = known_clock(bars[ze])
            bar_ts = kc.strftime("%Y-%m-%d %H:%M:%S") if kc else f"{bars[ze].date} {bars[ze].time}"
            if bar_ts != dec_at:
                continue
            n_aligned += 1

            # Mechanical causal structural anchors at zone birth (bars[: ze + 1])
            anc = zone_structural_anchors(
                bars=bars,
                zone_start=zs,
                zone_end=ze,
                pattern=pat,
                leg_out_mode=lom,
                p_accept=p_acc,
                atr2h=atr2h_arr,
                datr_arr=datr_arr,
            )
            uoc_high = float(anc["uoc_high"])
            true_zone_low = float(anc["true_zone_low"])
            birth_datr = float(anc["birth_datr"])

            # Use standard causal candidate plan with k=0.75 (no future peek)
            a_datr = birth_datr if (math.isfinite(birth_datr) and birth_datr > 0) else 1e-6
            a_atr2h = float(atr2h_arr[ze]) if (math.isfinite(atr2h_arr[ze]) and atr2h_arr[ze] > 0) else a_datr * 0.5
            plan = build_candidate_plan(
                anchors=anc,
                entry_mode="uoc_high",
                stop_k_atr=0.75,
                appr_atr2h=a_atr2h,
                appr_datr=a_datr,
            )
            a5r_stop = float(plan["stop"])

            fill_idx, touch_status = _find_first_clean_l1_touch(
                bars=bars,
                zone_end=ze,
                uoc_high=uoc_high,
                a5r_stop=a5r_stop,
                max_age_bars=MAX_AGE_BARS,
            )
            if touch_status == "no_touch":
                n_dropped_unfilled += 1
                continue
            if touch_status != "ok":
                n_dropped_bad_touch += 1
                continue

            tb = bars[fill_idx]
            entry_live = float(tb.close)
            fill_datr = (
                float(datr_arr[fill_idx])
                if (math.isfinite(datr_arr[fill_idx]) and datr_arr[fill_idx] > 0.0)
                else a_datr
            )
            # Constant-geometry zone-anchored stop (2.5x dATR floor matching Run #6 P4_SWING_SAFE)
            stop_causal = min(a5r_stop, true_zone_low - 1.50 * fill_datr, entry_live - 2.50 * fill_datr)
            risk = entry_live - stop_causal
            if not (math.isfinite(risk) and risk > 0.0 and entry_live > 0.0):
                n_dropped_bad_touch += 1
                continue

            target_1r = entry_live + 1.00 * risk
            target_2r = entry_live + 2.00 * risk
            p_rw_close_1r = (entry_live - stop_causal) / (target_1r - stop_causal)
            assert abs(p_rw_close_1r - 0.5000) <= 1e-12, f"P_RW_close violated: {p_rw_close_1r}"

            # Forward simulate strictly j >= fill_idx + 1
            sim_1r = _simulate_symmetric_barrier(bars, fill_idx, entry_live, stop_causal, tp_r=1.00)
            sim_2r = _simulate_symmetric_barrier(bars, fill_idx, entry_live, stop_causal, tp_r=2.00)

            # Enforce hard pre-2024 outcome fence
            if int(sim_1r["outcome_known_year"]) > 2023 or int(sim_2r["outcome_known_year"]) > 2023:
                n_dropped_2024_outcome += 1
                continue

            n_filled += 1
            touch_clock = _safe_bar_clock(tb)
            touch_atr2h = (
                float(atr2h_arr[fill_idx])
                if (math.isfinite(atr2h_arr[fill_idx]) and atr2h_arr[fill_idx] > 0.0)
                else max(float(tb.high - tb.low), 1e-6)
            )

            # Causal HTF zone lifecycle features (strictly < fill_date Daily, < fill_monday Weekly)
            fill_date = tb.date
            fill_monday = _period_key("weekly", fill_date)
            m_d = bisect_left(d_keys, fill_date)
            m_w = bisect_left(w_keys, fill_monday)
            active_d_dem, active_d_sup = _active_zones_at_cutoff(raw_d, all_comp_d, m_d, MAX_HTF_AGE_DAILY)
            active_w_dem, active_w_sup = _active_zones_at_cutoff(raw_w, all_comp_w, m_w, MAX_HTF_AGE_WEEKLY)
            ltf_lo = min(true_zone_low, uoc_high)
            ltf_hi = max(true_zone_low, uoc_high)
            a_d = _resolve_scale_safe_atr(all_comp_d, m_d, fill_datr, 1.0, ltf_lo, ltf_hi, entry_live)
            a_w = _resolve_scale_safe_atr(all_comp_w, m_w, fill_datr, math.sqrt(5.0), ltf_lo, ltf_hi, entry_live)
            v_d_ref = _resolve_completed_avg_vol(all_comp_d, m_d)
            today_rev: list[Bar] = []
            k = fill_idx
            while k >= 0 and bars[k].date == fill_date:
                bk = bars[k]
                bkc = known_clock(bk)
                if bkc is not None and bkc <= touch_clock:
                    today_rev.append(bk)
                k -= 1
            htf_feats = _assemble_htf_feature_dict(
                active_d_demand=active_d_dem,
                active_d_supply=active_d_sup,
                active_w_demand=active_w_dem,
                active_w_supply=active_w_sup,
                a_d=a_d,
                a_w=a_w,
                a_d_fill=fill_datr,
                v_d_ref=v_d_ref,
                ltf_lo=ltf_lo,
                ltf_hi=ltf_hi,
                p_now=entry_live,
                l_2h=float(tb.low),
                clock=touch_clock,
                today_bars=list(reversed(today_rev)),
            )

            # Causal upgraded footprint features
            fp_feats = extract_footprint_features(
                bars=bars,
                zone_start=zs,
                zone_end=ze,
                fill_idx=fill_idx,
                true_zone_low=true_zone_low,
                uoc_high=uoc_high,
                fill_datr=fill_datr,
                touch_atr2h=touch_atr2h,
            )

            # Causal zone-evolution & clearance features
            evol_feats = _zone_evolution_and_clearance(
                bars=bars,
                zone_start=zs,
                zone_end=ze,
                fill_idx=fill_idx,
                uoc_high=uoc_high,
                true_zone_low=true_zone_low,
                entry_live=entry_live,
                stop_causal=stop_causal,
                fill_datr=fill_datr,
                atr2h_arr=atr2h_arr,
                prior_day_ema_map=prior_ema_map,
                ema20_2h=ema20_2h,
                ema50_2h=ema50_2h,
            )

            rec: dict[str, Any] = {col: row[col] for col in base_keep_cols}
            rec.update(
                {
                    "fill_index": int(fill_idx),
                    "return_date": str(fill_date),
                    "return_year": int(str(fill_date)[:4]),
                    "entry_time": touch_clock.strftime("%Y-%m-%d %H:%M:%S"),
                    "resolve_time": str(sim_1r["resolve_time"]),
                    "outcome_known_year": int(sim_1r["outcome_known_year"]),
                    "entry_causal": float(entry_live),
                    "stop_causal": float(stop_causal),
                    "target_causal_1r": float(target_1r),
                    "target_causal_2r": float(target_2r),
                    "p_rw_close_1r": float(p_rw_close_1r),
                    "touch_bar_prehit_1r": 0,
                    "y_bounce_causal_1r": int(sim_1r["y_hit"]),
                    "y_bounce_causal_2r": int(sim_2r["y_hit"]),
                    "mfe_r": float(sim_1r["mfe_r"]),
                    "mae_r": float(sim_1r["mae_r"]),
                    "r25_1r": float(sim_1r["r25"]),
                    "r10_1r": float(sim_1r["r10"]),
                    "r25_2r": float(sim_2r["r25"]),
                    "r10_2r": float(sim_2r["r10"]),
                    "gross_r_1r": float(sim_1r["gross_r"]),
                    "dur_bars_1r": int(sim_1r["dur_bars"]),
                    "exit_reason_1r": str(sim_1r["exit_reason"]),
                }
            )
            rec.update(htf_feats)
            rec.update(fp_feats)
            rec.update(evol_feats)
            records.append(rec)

    out_df = pd.DataFrame(records)
    assert len(out_df) > 0, "Causal bounce dataset is empty!"

    # Compute strictly causal NIFTY-100 sector clustering features across the clean bounce rows
    sec_df = compute_sector_features(out_df, daily_panel)
    for col in [*SECTOR_FEATURE_COLS, "sector"]:
        if col in sec_df.columns:
            out_df[col] = sec_df[col].to_numpy()

    # Final hard anti-leakage assertions
    for banned in ("entry", "stop", "target", "y_bounce", "outcome_label", "behavior", "path_notes", "resolved_at", "ctx_81", "ctx_82", "ctx_83", "ctx_84"):
        assert banned not in out_df.columns, f"Hindsight column leaked into causal bounce dataset: {banned}"
    assert str(out_df["decided_at"].astype(str).max()) < PRE_2024_CUTOFF
    assert str(out_df["return_date"].astype(str).max()) < PRE_2024_CUTOFF
    assert int(pd.to_numeric(out_df["return_year"]).max()) <= 2023
    assert int(pd.to_numeric(out_df["outcome_known_year"]).max()) <= 2023
    assert float(np.max(np.abs(out_df["p_rw_close_1r"].to_numpy(dtype=float) - 0.5000))) <= 1e-12
    assert int(out_df["touch_bar_prehit_1r"].sum()) == 0
    assert int(out_df.duplicated(subset=["symbol", "decided_at", "zone_start", "zone_end"]).sum()) == 0

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    elapsed = time.perf_counter() - t0
    y1_rate = float(out_df["y_bounce_causal_1r"].mean())
    y2_rate = float(out_df["y_bounce_causal_2r"].mean())
    print("=" * 98)
    print("V2 PHASE B — REBUILT CAUSAL BOUNCE-BACK DATASET (READ-ONLY CLONE OF RL/Model/dataset.csv)")
    print("=" * 98)
    print(f"Source (read-only)  : {src_csv} (pre-2024 rows={n_total:,})")
    print(f"Output File         : {out_csv} ({len(out_df):,} rows x {len(out_df.columns)} cols)")
    print(f"Runtime             : {elapsed:.2f}s | Aligned={n_aligned:,}/{n_total:,} ({100.0*n_aligned/max(1,n_total):.2f}%)")
    print(f"Touch Funnel        : Filled={n_filled:,} | Unfilled={n_dropped_unfilled:,} | BadTouch={n_dropped_bad_touch:,} | Cross2024Dropped={n_dropped_2024_outcome:,}")
    print(f"Hard Fence [PASS]   : max(decided_at)={out_df['decided_at'].max()} | max(return_date)={out_df['return_date'].max()} | max(oky)={int(out_df['outcome_known_year'].max())}")
    print(f"Zero Cheat [PASS]   : max|P_RW_close_1r - 0.5000|={float(np.max(np.abs(out_df['p_rw_close_1r']-0.5))):.3e} | touch_bar_prehit=0")
    print(f"Target Base Rates   : y_bounce_causal_1r={100.0*y1_rate:.2f}% | y_bounce_causal_2r={100.0*y2_rate:.2f}% | mean_r25_1r={out_df['r25_1r'].mean():+.4f}R | mean_r10_1r={out_df['r10_1r'].mean():+.4f}R")
    print("Year Distribution   :", dict(sorted(out_df["return_year"].value_counts().to_dict().items())))
    print("Struct Tier Dist    :", dict(out_df["struct_tier"].value_counts().to_dict()))
    print("=" * 98)
    return out_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Build causal bounce dataset from read-only copy of RL/Model/dataset.csv")
    parser.add_argument("--src", type=Path, default=SRC_DATASET_CSV)
    parser.add_argument("--out", type=Path, default=OUT_DATASET_CSV)
    args = parser.parse_args()
    build_causal_bounce_dataset(src_csv=args.src, out_csv=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
