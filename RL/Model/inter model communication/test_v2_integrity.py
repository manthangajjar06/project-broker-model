"""V2 Phase A Gate-0 & Gate-A Hard-Fail Integrity & Anti-Leakage Test Suite.

Implements all 8 mandatory hard-fail checks for V2 Phase A inside the isolated
workspace `RL/Model/inter model communication/`:
  1. Check 1 — Pre-2024 Date Fence & Key Integrity
  2. Check 2 — Truncation Invariance (<= 1e-12) across 15 stratified 2016-2023 rows
  3. Check 3 — Zero `bars[fill_idx].high` Leakage (0.0 diff) + Synthetic Mode L2 Anti-Optimism
  4. Check 4 — `PurgedEmbargoedKFold`, `CPCV(10, 2)` & `u_i^ICC` Sample Weight Hygiene
  5. Check 5 — Zero `25 bps` Tie-Break Artifact on Cost-Clean Targets (`|rho| < 0.05`)
  6. Check 6 — Machine-Precision Job 2 Run #6 Parity (`2019-2023`, <= 1e-12 & 100% tier match)
  7. Check 7 — Go/No-Go Gate A Empirical Thresholds & `datr_15` BE-Choke Lift
  8. Check 8 — Anti-Leakage Contract & Read-Only Production Isolation

Prints `[PASS]` / `[FAIL]` per check with exact measured numbers and returns exit
code `0` if and only if all 8 checks pass.
"""

from __future__ import annotations

import argparse
import ast
import csv
import dataclasses
import math
import re
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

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
    JOB2_DIR,
    RL_ROOT,
    ensure_sys_paths,
    resolve_csv_path,
)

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
from approach_features import extract_approach_features  # noqa: E402
from imc_contracts import (  # noqa: E402
    BANNED_FEATURE_COLS,
    DECISION_FEATURE_COLS,
    LAYER1_ML_COLS,
    LAYER2_JOB1_MICRO_COLS,
    LAYER2_JOB2_COLS,
    MACRO_LEVEL_BAN_COLS,
    MANUAL_AND_V3_HINDSIGHT_BAN_COLS,
    SWING_GEOMETRY_CHEAT_COLS,
    assert_no_banned_features,
)
from train_causal_bounce import extract_causal_return_features  # noqa: E402
from v2_decoupled_simulators import (  # noqa: E402
    MODE_L2_RESULT_KEYS,
    STANDARD_RESULT_KEYS,
    simulate_p3_decoupled,
    simulate_p3_swing_runner,
    simulate_p4_decoupled,
    simulate_p4_swing_safe,
    simulate_swing_mode_l2,
)
from v2_expand_pre2024_dataset import (  # noqa: E402
    ALL_PRE2024_YEARS,
    CARRY_APPROACH_NON_A5R_COLS,
    CHASE_MAX_R,
    DEFAULT_OUTPUT_PATH,
    EXTRA_APPROACH_CONTEXT_COLS,
    PRE_2024_CUTOFF,
    _blocked_simulation_matrix_columns,
    build_pre2024_htf_market_breadth,
    build_pre2024_market_breadth,
    build_pre2024_nifty_vol_regime,
    clear_upstream_id_caches,
    compute_causal_birth_extra_features,
    select_struct_adaptive_mode_and_k,
)
from v2_validation_utils import (  # noqa: E402
    CombinatorialPurgedCV,
    PurgedEmbargoedKFold,
    assert_zero_fold_overlap,
    compute_icc_uniqueness_weights,
)

# ---------------------------------------------------------------------------
# Documented Non-ML Schema Exclusions for Check 8
# (Explicitly categorized by schema role; never subtracts BANNED_FEATURE_COLS
# blindly so any stray manual/v3/outcome/hindsight leak still triggers a fail.)
# ---------------------------------------------------------------------------

DOCUMENTED_KEY_AND_METADATA_COLS: frozenset[str] = frozenset(
    {
        *COMPOSITE_KEY_COLS,
        "decided_year",
        "pattern",
        "leg_out_mode",
        "t_appr",
        "appr_date",
        "return_year",
        "return_close",
        "return_date",
        "fill_index",
        "same_bar",
        "close_le_stop",
        "a5r_entry_mode",
        "a5r_target_capped_by",
        "a5r_skip_pred",
        "in_job2_oof",
        "is_clean_touch",
        "is_no_chase",
        "is_actionable_l1",
        "struct_tier",
        "is_std_or_aplus",
        "swing_outcome_known_year",
        "entry_time",
        "resolve_time",
    }
)

DOCUMENTED_RAW_PRICE_AND_ATR_COLS: frozenset[str] = frozenset(
    {
        "true_zone_low",
        "uoc_high",
        "uoc_body_hi",
        "uoc_low",
        "uoc_body_lo",
        "near_swing_low",
        "target_anchor",
        "a5r_entry",
        "a5r_entry_leg2",
        "a5r_eff_entry",
        "a5r_stop",
        "a5r_target",
        "a5r_target_runner",
        "cb_pb_entry_proxy",
        "fill_datr",
        "birth_datr",
        "appr_atr2h",
        "appr_datr",
        "birth_atr2h",
        "cb_touch_atr2h",
    }
)

DOCUMENTED_SIMULATOR_MATRIX_COLS: frozenset[str] = frozenset(
    _blocked_simulation_matrix_columns(2023).keys()
)


# ---------------------------------------------------------------------------
# Shared Caches & Defensive Helpers
# ---------------------------------------------------------------------------


def _num(val: Any) -> float:
    """Coerce scalar to finite float or `nan`."""
    if val is None:
        return float("nan")
    try:
        if pd.isna(val):
            return float("nan")
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if math.isfinite(fv) else float("nan")


def _load_strictly_pre2024_bars(
    symbol: str,
    bar_cache: dict[str, list[Bar]],
    data_dir: Path = DATA_DIR,
) -> list[Bar]:
    """Load symbol 2h CSV skipping `date >= '2024-01-01'` prior to `Bar` instantiation."""
    sym = str(symbol).strip().upper()
    if sym in bar_cache:
        return bar_cache[sym]

    csv_p = resolve_csv_path(sym, data_dir)
    if not csv_p.is_file():
        raise FileNotFoundError(f"Missing 2h CSV for {sym}: {csv_p}")

    bars: list[Bar] = []
    with csv_p.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = tuple(cell.strip() for cell in next(reader))
        assert header == COLUMNS, f"Unexpected columns in {csv_p.name}: {header}"
        date_idx = COLUMNS.index("date")
        for line_num, cells in enumerate(reader, start=2):
            if not any(cell.strip() for cell in cells):
                continue
            d_str = cells[date_idx].strip()
            if d_str >= PRE_2024_CUTOFF:
                continue
            raw = {name: cells[idx] for idx, name in enumerate(COLUMNS)}
            bars.append(_bar_from_row(raw, f"{csv_p.name} line {line_num}"))

    assert len(bars) > 0, f"Zero pre-2024 bars found for {sym}"
    max_bar_date = max(str(b.date) for b in bars)
    assert max_bar_date < PRE_2024_CUTOFF, (
        f"Holdout bar leaked into {sym}: max_bar_date={max_bar_date}"
    )
    bar_cache[sym] = bars
    return bars


def _get_pre2024_market_maps(
    map_cache: dict[str, Any],
    data_dir: Path = DATA_DIR,
) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, dict[str, float]], dict[str, float]]:
    """Build and cache strictly `< '2024-01-01'` breadth & volatility regime maps once per run."""
    if "maps" not in map_cache:
        breadth_2h = build_pre2024_market_breadth(data_dir)
        htf_breadth = build_pre2024_htf_market_breadth(data_dir)
        vol_regime = build_pre2024_nifty_vol_regime(data_dir)

        assert len(breadth_2h) > 0, "Empty pre-2024 2h breadth map"
        assert len(htf_breadth) > 0, "Empty pre-2024 HTF breadth map"
        assert len(vol_regime) > 0, "Empty pre-2024 vol regime map"
        assert max(d for (d, _) in breadth_2h.keys()) < PRE_2024_CUTOFF
        assert max(htf_breadth.keys()) < PRE_2024_CUTOFF
        assert max(vol_regime.keys()) < PRE_2024_CUTOFF

        map_cache["maps"] = (breadth_2h, htf_breadth, vol_regime)
    return map_cache["maps"]


def _sample_stratified_rows(
    df: pd.DataFrame,
    year_quotas: dict[int, int],
    prefer_actionable: bool = True,
) -> pd.DataFrame:
    """Deterministically sample stratified rows across `2016-2023` matching exact total quota."""
    target_total = sum(int(q) for q in year_quotas.values())
    chosen_indices: list[int] = []

    for yr in sorted(year_quotas.keys()):
        quota = int(year_quotas[yr])
        if quota <= 0:
            continue
        yr_pool = df[pd.to_numeric(df["return_year"], errors="coerce") == yr]
        assert len(yr_pool) > 0, f"No rows available in return_year={yr} for stratified sampling"

        if prefer_actionable and "is_actionable_l1" in yr_pool.columns:
            pref = yr_pool[pd.to_numeric(yr_pool["is_actionable_l1"], errors="coerce") == 1]
            rest = yr_pool[pd.to_numeric(yr_pool["is_actionable_l1"], errors="coerce") != 1]
        else:
            pref = yr_pool
            rest = yr_pool.iloc[0:0]

        picks: list[int] = []
        if len(pref) >= quota:
            pos = np.linspace(0, len(pref) - 1, quota, dtype=int)
            # Ensure distinct positional picks when quota <= len(pref)
            seen_pos: set[int] = set()
            for p in pos:
                p_i = int(p)
                while p_i in seen_pos and p_i + 1 < len(pref):
                    p_i += 1
                seen_pos.add(p_i)
                picks.append(int(pref.index[p_i]))
        else:
            picks.extend(int(idx) for idx in pref.index.tolist())
            need = quota - len(picks)
            if need > 0 and len(rest) > 0:
                take_n = min(need, len(rest))
                pos = np.linspace(0, len(rest) - 1, take_n, dtype=int)
                seen_pos = set()
                for p in pos:
                    p_i = int(p)
                    while p_i in seen_pos and p_i + 1 < len(rest):
                        p_i += 1
                    seen_pos.add(p_i)
                    picks.append(int(rest.index[p_i]))

        chosen_indices.extend(picks)

    # Top up deterministically if any year had fewer rows than its quota
    if len(chosen_indices) < target_total:
        chosen_set = set(chosen_indices)
        rem = df.loc[~df.index.isin(chosen_set)]
        if prefer_actionable and "is_actionable_l1" in rem.columns:
            rem = rem.sort_values(by="is_actionable_l1", ascending=False, kind="mergesort")
        need = target_total - len(chosen_indices)
        assert len(rem) >= need, (
            f"Insufficient rows ({len(df)}) to sample {target_total} rows"
        )
        chosen_indices.extend(int(idx) for idx in rem.index[:need].tolist())

    assert len(chosen_indices) == target_total and len(set(chosen_indices)) == target_total
    return df.loc[chosen_indices].copy()


def _make_synth_bar(
    idx: int,
    o: float,
    h: float,
    l: float,
    c: float,
    atr: float = 1.0,
    datr: float = 2.0,
) -> Bar:
    """Construct a deterministic pre-2024 synthetic 2-hour `Bar` for Mode L2 unit tests."""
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


def _assert_bitwise_result_equal(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    expected_keys: Sequence[str],
    context: str,
) -> float:
    """Assert exact `0.0` bitwise equality across all simulator result keys (`NaN == NaN` allowed)."""
    assert tuple(res_a.keys()) == tuple(expected_keys), (
        f"{context}: unexpected keys {tuple(res_a.keys())} != {tuple(expected_keys)}"
    )
    assert tuple(res_b.keys()) == tuple(expected_keys), (
        f"{context}: unexpected mutated keys {tuple(res_b.keys())} != {tuple(expected_keys)}"
    )
    max_diff = 0.0
    for k in expected_keys:
        va = res_a[k]
        vb = res_b[k]
        if isinstance(va, str) or isinstance(vb, str):
            assert str(va) == str(vb), f"{context}.{k} string mismatch: {va!r} != {vb!r}"
            continue
        fa = float(va)
        fb = float(vb)
        if math.isnan(fa) or math.isnan(fb):
            assert math.isnan(fa) and math.isnan(fb), (
                f"{context}.{k} NaN mismatch: {va!r} vs {vb!r}"
            )
            continue
        diff = abs(fa - fb)
        if diff > max_diff:
            max_diff = diff
        assert fa - fb == 0.0, (
            f"{context}.{k} non-zero touch-high diff: {fa!r} vs {fb!r} (diff={diff:.3e})"
        )
    return max_diff


def _strip_docstrings_and_comments(source: str) -> list[tuple[int, str]]:
    """Return `(lineno, code_line)` pairs excluding docstrings and pure comment lines."""
    tree = ast.parse(source)
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    end_ln = getattr(val, "end_lineno", val.lineno)
                    for ln in range(val.lineno, end_ln + 1):
                        doc_lines.add(ln)

    cleaned: list[tuple[int, str]] = []
    for idx, line in enumerate(source.splitlines(), start=1):
        if idx in doc_lines:
            continue
        if line.lstrip().startswith("#"):
            continue
        code_part = line.split(" #", 1)[0]
        cleaned.append((idx, code_part))
    return cleaned


# ---------------------------------------------------------------------------
# Check 1 — Pre-2024 Date Fence & Key Integrity
# ---------------------------------------------------------------------------


def check_1_date_fence_and_keys(df: pd.DataFrame, csv_path: Path) -> str:
    assert len(df) > 0, f"{csv_path} is empty (0 rows)"

    required_cols = [
        *COMPOSITE_KEY_COLS,
        "return_date",
        "return_year",
        "outcome_known_year_wide",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    assert not missing, f"Missing required columns in {csv_path.name}: {missing}"

    for col in required_cols:
        assert df[col].notna().all(), f"Null/NaN detected in required column {col!r}"

    max_decided_at = str(df["decided_at"].astype(str).max())
    max_return_date = str(df["return_date"].astype(str).max())
    ret_years = pd.to_numeric(df["return_year"], errors="coerce")
    oky_wide = pd.to_numeric(df["outcome_known_year_wide"], errors="coerce")
    assert ret_years.notna().all(), "Non-numeric return_year detected"
    assert oky_wide.notna().all(), "Non-numeric outcome_known_year_wide detected"

    max_return_year = int(ret_years.max())
    max_oky_wide = int(oky_wide.max())

    assert max_decided_at < PRE_2024_CUTOFF, (
        f"max(decided_at)={max_decided_at!r} violated < {PRE_2024_CUTOFF!r}"
    )
    assert max_return_date < PRE_2024_CUTOFF, (
        f"max(return_date)={max_return_date!r} violated < {PRE_2024_CUTOFF!r}"
    )
    assert max_return_year <= 2023, (
        f"max(return_year)={max_return_year} violated <= 2023"
    )
    assert max_oky_wide <= 2023, (
        f"max(outcome_known_year_wide)={max_oky_wide} violated <= 2023"
    )

    if "return_close" in df.columns:
        max_rc = str(df["return_close"].astype(str).max())
        assert max_rc < PRE_2024_CUTOFF, (
            f"max(return_close)={max_rc!r} violated < {PRE_2024_CUTOFF!r}"
        )
    if "swing_outcome_known_year" in df.columns:
        max_sw_oky = int(pd.to_numeric(df["swing_outcome_known_year"], errors="coerce").max())
        assert max_sw_oky <= 2023, (
            f"max(swing_outcome_known_year)={max_sw_oky} violated <= 2023"
        )

    dup_count = int(df.duplicated(subset=COMPOSITE_KEY_COLS).sum())
    assert dup_count == 0, (
        f"Found {dup_count} duplicate COMPOSITE_KEY_COLS rows in {csv_path.name}"
    )

    years_present = sorted(int(y) for y in ret_years.astype(int).unique().tolist())
    expected_years = list(ALL_PRE2024_YEARS)
    missing_years = [y for y in expected_years if y not in years_present]
    assert not missing_years, (
        f"Missing expected pre-2024 years in return_year: {missing_years} (present={years_present})"
    )
    assert years_present == expected_years, (
        f"Unexpected return_year set: got {years_present}, expected {expected_years}"
    )

    return (
        f"rows={len(df):,}, cols={len(df.columns)} | "
        f"max(decided_at)={max_decided_at}, max(return_date)={max_return_date}, "
        f"max(return_year)={max_return_year}, max(outcome_known_year_wide)={max_oky_wide} | "
        f"dup_keys={dup_count} | years={years_present[0]}..{years_present[-1]} ({len(years_present)}/8)"
    )


# ---------------------------------------------------------------------------
# Check 2 — Truncation Invariance (`<= 1e-12`)
# ---------------------------------------------------------------------------


def check_2_truncation_invariance(
    df: pd.DataFrame,
    bar_cache: dict[str, list[Bar]],
    map_cache: dict[str, Any],
    data_dir: Path = DATA_DIR,
) -> str:
    # 15 stratified rows across 2016-2023 (6 from 2016-2018 expanded + 9 from 2019-2023)
    quotas = {
        2016: 2,
        2017: 2,
        2018: 2,
        2019: 2,
        2020: 2,
        2021: 2,
        2022: 2,
        2023: 1,
    }
    sampled = _sample_stratified_rows(df, quotas, prefer_actionable=True)
    assert len(sampled) == 15, f"Expected 15 sampled rows, got {len(sampled)}"

    n_2016_2018 = int((pd.to_numeric(sampled["return_year"], errors="coerce") <= 2018).sum())
    n_2019_2023 = int((pd.to_numeric(sampled["return_year"], errors="coerce") >= 2019).sum())
    n_act_sampled = int((pd.to_numeric(sampled["is_actionable_l1"], errors="coerce") == 1).sum())
    assert n_2016_2018 >= 3 and n_2019_2023 >= 5, (
        f"Insufficient era stratification: 2016-2018={n_2016_2018}, 2019-2023={n_2019_2023}"
    )

    breadth_2h, htf_breadth, vol_regime = _get_pre2024_market_maps(map_cache, data_dir=data_dir)

    max_abs_diff = 0.0
    worst_detail = "none"
    total_numeric_comparisons = 0
    tier_matches = 0

    for _, row in sampled.iterrows():
        sym = str(row["symbol"]).strip().upper()
        zs = int(row["zone_start"])
        ze = int(row["zone_end"])
        fill_idx = int(row["fill_index"])
        pat = str(row["pattern"]).strip().upper()
        lom = str(row["leg_out_mode"]).strip().upper()
        p_acc = float(row["p_accept"])

        bars = _load_strictly_pre2024_bars(sym, bar_cache, data_dir=data_dir)
        assert 0 <= zs < ze < fill_idx < len(bars), (
            f"Invalid indices for {sym}: zs={zs}, ze={ze}, fill_idx={fill_idx}, len={len(bars)}"
        )

        # Strict prefix slice strictly up to fill_index (zero post-fill bars exist in `vis`)
        vis = list(bars[: fill_idx + 1])
        assert len(vis) == fill_idx + 1

        clear_upstream_id_caches()
        try:
            atr2h_vis = compute_causal_atr2h_series(vis)
            datr_vis = compute_causal_datr_series(vis, atr2h_vis)
            prior_ema_vis = compute_prior_day_daily_ema_map(vis)
            fill_datr_recomp = float(datr_vis[fill_idx])

            clock = known_clock(vis[ze])
            assert clock is not None, f"known_clock(vis[{ze}]) returned None for {sym}"

            birth_extra = compute_causal_birth_extra_features(
                bars=vis,
                zone_start=zs,
                zone_end=ze,
                clock=clock,
            )
            birth_anc = zone_structural_anchors(
                bars=vis,
                zone_start=zs,
                zone_end=ze,
                pattern=pat,
                leg_out_mode=lom,
                p_accept=p_acc,
                atr2h=atr2h_vis,
                datr_arr=datr_vis,
            )
            appr_info = find_approach_bar(
                bars=vis,
                zone_end=ze,
                top_entry=float(birth_anc["top_entry"]),
                target_anchor=float(birth_anc["target_anchor"]),
                birth_datr=float(birth_anc["birth_datr"]),
                max_age_bars=MAX_AGE_BARS,
            )
            t_appr = int(appr_info["t_appr"])
            assert t_appr == int(row["t_appr"]), (
                f"{sym} fill_idx={fill_idx} t_appr mismatch on truncated bars: "
                f"{t_appr} != {int(row['t_appr'])}"
            )

            appr_feats = extract_approach_features(
                bars=vis,
                zone_start=zs,
                zone_end=ze,
                t_appr=t_appr,
                pattern=pat,
                leg_out_mode=lom,
                p_accept=p_acc,
                prior_near_misses=int(appr_info["prior_near_misses"]),
                htf_breadth_map=htf_breadth,
                vol_regime_map=vol_regime,
                atr2h_series=atr2h_vis,
                datr_series=datr_vis,
                prior_day_ema_map=prior_ema_vis,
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
                bars=vis,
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
            assert int(sim_plan["filled"]) == 1 and int(sim_plan["fill_index"]) == fill_idx, (
                f"{sym} truncated simulate_causal_plan fill mismatch: {sim_plan}"
            )

            clear_upstream_id_caches()
            ret_feats = extract_causal_return_features(
                bars=vis,
                zone_start=zs,
                zone_end=ze,
                fill_at=fill_idx,
                entry=float(plan["eff_entry"]),
                stop=float(plan["stop"]),
                target=float(plan["target"]),
                breadth_2h=breadth_2h,
                htf_breadth=htf_breadth,
                vol_regime=vol_regime,
                atr2h_series=atr2h_vis,
                target_runner=float(plan["target_runner"]),
                prior_day_ema_map=prior_ema_vis,
            )
        finally:
            clear_upstream_id_caches()

        same_bar_recomp = int(sim_plan["same_bar"])
        close_le_stop_recomp = int(sim_plan["close_le_stop"])

        recomp_numeric: dict[str, float] = {
            "t_appr": float(t_appr),
            "same_bar": float(same_bar_recomp),
            "close_le_stop": float(close_le_stop_recomp),
            "true_zone_low": _num(birth_anc["true_zone_low"]),
            "uoc_high": _num(birth_anc["uoc_high"]),
            "uoc_body_hi": _num(birth_anc["uoc_body_hi"]),
            "uoc_low": _num(birth_anc["uoc_low"]),
            "fill_datr": _num(fill_datr_recomp),
            "birth_datr": _num(birth_anc["birth_datr"]),
            "a5r_stop_k_atr": _num(plan["stop_k_atr"]),
            "a5r_buf_atr2h": _num(plan["buf_atr2h"]),
            "a5r_buf_datr": _num(plan["buf_datr"]),
            "a5r_risk_datr": _num(plan["cand_risk_datr"]),
            "a5r_rr": _num(plan["cand_rr"]),
            "a5r_runner_rr": _num(plan["cand_runner_rr"]),
            "a5r_swing_tucked": _num(plan["swing_tucked"]),
            "a5r_entry": _num(plan["entry"]),
            "a5r_entry_leg2": _num(plan["entry_leg2"]),
            "a5r_eff_entry": _num(plan["eff_entry"]),
            "a5r_stop": _num(plan["stop"]),
            "a5r_target": _num(plan["target"]),
            "a5r_target_runner": _num(plan["target_runner"]),
        }

        ret_key_set = set(ret_feats.keys())
        for col in CARRY_APPROACH_NON_A5R_COLS:
            if col in appr_feats:
                recomp_numeric[col] = _num(appr_feats[col])
            elif col in birth_extra:
                recomp_numeric[col] = _num(birth_extra[col])
            else:
                recomp_numeric[col] = float("nan")

        for col, val in birth_extra.items():
            recomp_numeric[col] = _num(val)

        for col in EXTRA_APPROACH_CONTEXT_COLS:
            if col in appr_feats and col not in ret_key_set and col not in recomp_numeric:
                recomp_numeric[col] = _num(appr_feats[col])

        for k, v in ret_feats.items():
            if k == "close_le_stop":
                continue
            recomp_numeric[str(k)] = _num(v)

        for col, val_rec in recomp_numeric.items():
            if col not in df.columns:
                continue
            val_csv = _num(row[col])
            total_numeric_comparisons += 1
            rec_nan = math.isnan(val_rec)
            csv_nan = math.isnan(val_csv)
            if rec_nan and csv_nan:
                continue
            assert rec_nan == csv_nan, (
                f"Truncation NaN mismatch on {sym} fill_idx={fill_idx} col={col!r}: "
                f"recomputed={val_rec} vs csv={row[col]!r}"
            )
            diff = abs(val_rec - val_csv)
            if diff > max_abs_diff:
                max_abs_diff = diff
                worst_detail = f"{sym}[{fill_idx}].{col}"
            assert diff <= 1e-12, (
                f"Truncation invariance breached (> 1e-12) on {sym} fill_idx={fill_idx} "
                f"col={col!r}: recomputed={val_rec!r} vs csv={val_csv!r} (diff={diff:.3e})"
            )

        # Recompute exact struct_tier clearance formula
        skip_pred = int(pd.to_numeric(pd.Series([row["a5r_skip_pred"]]), errors="coerce").fillna(0).iloc[0])
        chase_r = _num(ret_feats["cb_close_above_entry_r"])
        d200 = _num(ret_feats["cb_d_above_ema200"])
        e50_blk = _num(ret_feats["cb_ema50_blocks_runner"])
        e20_blk = _num(ret_feats["cb_ema20_blocks_runner"])

        is_clean = (same_bar_recomp == 0) and (close_le_stop_recomp == 0)
        is_no_chase = math.isfinite(chase_r) and (chase_r <= CHASE_MAX_R)
        is_act = is_clean and is_no_chase and (skip_pred == 0)
        above_200 = math.isfinite(d200) and (d200 == 1.0)
        clear_50 = math.isfinite(e50_blk) and (e50_blk == 0.0)
        clear_20 = math.isfinite(e20_blk) and (e20_blk == 0.0)

        is_ap = is_act and above_200 and clear_50 and clear_20
        is_std = is_act and above_200 and clear_50 and (not is_ap)
        tier_recomp = "A+" if is_ap else ("STD" if is_std else "SKIP")

        assert int(is_act) == int(row["is_actionable_l1"]), (
            f"is_actionable_l1 mismatch on {sym} fill_idx={fill_idx}: "
            f"recomputed={int(is_act)} vs csv={int(row['is_actionable_l1'])}"
        )
        assert tier_recomp == str(row["struct_tier"]), (
            f"struct_tier mismatch on {sym} fill_idx={fill_idx}: "
            f"recomputed={tier_recomp!r} vs csv={row['struct_tier']!r}"
        )
        tier_matches += 1

    assert tier_matches == 15, f"Expected 15/15 struct_tier matches, got {tier_matches}/15"
    return (
        f"rows=15 (2016-2018={n_2016_2018}, 2019-2023={n_2019_2023}, actionable={n_act_sampled}/15) | "
        f"numeric_cells_checked={total_numeric_comparisons:,} | "
        f"max_abs_diff={max_abs_diff:.3e} (<= 1e-12, worst={worst_detail}) | "
        f"struct_tier_match={tier_matches}/15"
    )


# ---------------------------------------------------------------------------
# Check 3 — Zero `bars[fill_idx].high` Leakage + Synthetic Mode L2 Anti-Optimism
# ---------------------------------------------------------------------------


def check_3_touch_high_and_mode_l2(
    df: pd.DataFrame,
    bar_cache: dict[str, list[Bar]],
    data_dir: Path = DATA_DIR,
) -> str:
    clean_pool = df[
        (pd.to_numeric(df["same_bar"], errors="coerce") == 0)
        & (pd.to_numeric(df["close_le_stop"], errors="coerce") == 0)
    ]
    assert len(clean_pool) >= 20, f"Need >= 20 clean-touch rows, found {len(clean_pool)}"

    # 20 rows stratified across all 8 years 2016-2023 (3+2+3+2+3+2+3+2 = 20)
    quotas_20 = {
        2016: 3,
        2017: 2,
        2018: 3,
        2019: 2,
        2020: 3,
        2021: 2,
        2022: 3,
        2023: 2,
    }
    sampled = _sample_stratified_rows(clean_pool, quotas_20, prefer_actionable=True)
    assert len(sampled) == 20, f"Expected 20 sampled rows, got {len(sampled)}"

    max_diff_seen = 0.0
    sim_runs_checked = 0

    for _, row in sampled.iterrows():
        sym = str(row["symbol"]).strip().upper()
        fi = int(row["fill_index"])
        a5r_stop = float(row["a5r_stop"])
        tzl = float(row["true_zone_low"])
        f_datr = float(row["fill_datr"])
        uoc_hi = float(row["uoc_high"])

        bars = _load_strictly_pre2024_bars(sym, bar_cache, data_dir=data_dir)
        assert 0 <= fi < len(bars), f"Invalid fill_index={fi} for {sym} (len={len(bars)})"

        mut_bars = list(bars)
        mut_bars[fi] = dataclasses.replace(bars[fi], high=1e6)

        cases: tuple[tuple[str, dict[str, Any], dict[str, Any], Sequence[str]], ...] = (
            (
                "p4_swing_safe_25",
                simulate_p4_swing_safe(bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.50),
                simulate_p4_swing_safe(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.50),
                STANDARD_RESULT_KEYS,
            ),
            (
                "p3_swing_runner_20",
                simulate_p3_swing_runner(bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00),
                simulate_p3_swing_runner(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00),
                STANDARD_RESULT_KEYS,
            ),
            (
                "p4_decoupled_20",
                simulate_p4_decoupled(bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00),
                simulate_p4_decoupled(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00),
                STANDARD_RESULT_KEYS,
            ),
            (
                "p3_decoupled_fixed_20",
                simulate_p3_decoupled(bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00, mode="fixed_tp", tp_datr=3.75),
                simulate_p3_decoupled(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00, mode="fixed_tp", tp_datr=3.75),
                STANDARD_RESULT_KEYS,
            ),
            (
                "p3_decoupled_trail_20",
                simulate_p3_decoupled(bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00, mode="trail"),
                simulate_p3_decoupled(mut_bars, fi, a5r_stop, tzl, f_datr, sl_datr_k=2.00, mode="trail"),
                STANDARD_RESULT_KEYS,
            ),
            (
                "mode_l2_p3_fixed_15",
                simulate_swing_mode_l2(
                    bars, fi, uoc_hi, a5r_stop, tzl, f_datr,
                    sl_datr_k=1.50, exit_kind="p3_decoupled_fixed", tp_datr=3.75,
                ),
                simulate_swing_mode_l2(
                    mut_bars, fi, uoc_hi, a5r_stop, tzl, f_datr,
                    sl_datr_k=1.50, exit_kind="p3_decoupled_fixed", tp_datr=3.75,
                ),
                MODE_L2_RESULT_KEYS,
            ),
            (
                "mode_l2_p3_trail_15",
                simulate_swing_mode_l2(
                    bars, fi, uoc_hi, a5r_stop, tzl, f_datr,
                    sl_datr_k=1.50, exit_kind="p3_decoupled_trail",
                ),
                simulate_swing_mode_l2(
                    mut_bars, fi, uoc_hi, a5r_stop, tzl, f_datr,
                    sl_datr_k=1.50, exit_kind="p3_decoupled_trail",
                ),
                MODE_L2_RESULT_KEYS,
            ),
        )

        for sim_name, r_base, r_mut, key_schema in cases:
            d = _assert_bitwise_result_equal(
                r_base,
                r_mut,
                key_schema,
                context=f"{sym}[{fi}].{sim_name}",
            )
            max_diff_seen = max(max_diff_seen, d)
            sim_runs_checked += 1

    assert max_diff_seen == 0.0, f"Expected exact 0.0 touch-high diff, got {max_diff_seen}"

    # Synthetic Mode L2 Anti-Optimism Unit Assertions
    # Setup: uoc_high=100.0, fill_datr=2.0 -> pb_limit=100.30, cancel_up_p=102.50.
    # Touch bar (idx 0) closes at 101.00 (> pb_limit -> Case B resting pullback limit).
    # stop_fn(x) at sl_datr_k=1.50 (zone_buf=1.00), a5r_stop=97.0, tzl=97.5 -> min(95.50, x - 3.0).

    # (a) Conservative ambiguity cancel: op > pb_limit and hi >= cancel_up_p and lo <= pb_limit
    bars_ambig = [
        _make_synth_bar(0, 100.0, 101.5, 99.5, 101.0),
        _make_synth_bar(1, 101.0, 102.6, 100.1, 101.8),
        _make_synth_bar(2, 101.8, 109.0, 101.5, 108.5),
    ]
    res_ambig = simulate_swing_mode_l2(
        bars_ambig, 0, uoc_high=100.0, a5r_stop=97.0, true_zone_low=97.5, fill_datr=2.0,
        sl_datr_k=1.50, exit_kind="p3_decoupled_fixed", tp_datr=3.75,
    )
    assert res_ambig["filled"] == 0, f"Ambiguous bar must not fill: {res_ambig}"
    assert res_ambig["status"] == "missed_runaway_ambiguous", res_ambig
    assert res_ambig["l2_entry_status"] == "missed_runaway_ambiguous", res_ambig
    assert res_ambig["l2_wait_bars"] == 1, res_ambig

    # (b) Pullback fill same-bar stop-out: fills at pb_limit=100.30, stop_p=95.50, bar 1 lo=95.00
    bars_pb_sl = [
        _make_synth_bar(0, 100.0, 101.5, 99.5, 101.0),
        _make_synth_bar(1, 101.0, 101.4, 95.0, 95.4),
        _make_synth_bar(2, 95.4, 110.0, 95.2, 109.0),
    ]
    res_pb_sl = simulate_swing_mode_l2(
        bars_pb_sl, 0, uoc_high=100.0, a5r_stop=97.0, true_zone_low=97.5, fill_datr=2.0,
        sl_datr_k=1.50, exit_kind="p3_decoupled_fixed", tp_datr=3.75,
    )
    assert res_pb_sl["filled"] == 1 and res_pb_sl["l2_entry_status"] == "pullback_fill", res_pb_sl
    assert res_pb_sl["entry_index"] == 1 and res_pb_sl["resolve_index"] == 1, res_pb_sl
    assert res_pb_sl["exit_reason"] == "stop_loss", res_pb_sl
    assert math.isclose(float(res_pb_sl["gross_r"]), -1.0, abs_tol=1e-12), res_pb_sl

    # (c1) Pullback fill strictly suppresses same-bar TP (`p3_decoupled_fixed`)
    bars_no_tp = [
        _make_synth_bar(0, 100.0, 101.5, 99.5, 101.0),
        _make_synth_bar(1, 100.2, 109.0, 99.8, 101.2),  # fills at 100.20, hi >= tp_p (107.70) suppressed
        _make_synth_bar(2, 101.2, 102.0, 100.5, 101.0),
    ]
    res_no_tp = simulate_swing_mode_l2(
        bars_no_tp, 0, uoc_high=100.0, a5r_stop=97.0, true_zone_low=97.5, fill_datr=2.0,
        sl_datr_k=1.50, exit_kind="p3_decoupled_fixed", tp_datr=3.75,
    )
    assert res_no_tp["filled"] == 1 and res_no_tp["l2_entry_status"] == "pullback_fill", res_no_tp
    assert res_no_tp["exit_reason"] == "eod_close" and res_no_tp["resolve_index"] == 2, (
        f"Same-bar TP leaked on pullback fill bar: {res_no_tp}"
    )

    # (c2) Pullback fill strictly suppresses same-bar partial lock & BE arming (`p4_decoupled`)
    bars_no_lock = [
        _make_synth_bar(0, 100.0, 101.5, 99.5, 101.0),
        _make_synth_bar(1, 100.2, 115.0, 99.8, 101.2),  # hi >= lock_p & cap_p suppressed on bar 1
        _make_synth_bar(2, 101.2, 101.5, 95.0, 95.4),   # drops to initial stop_p=95.50 -> full -1.0R stop_loss
    ]
    res_no_lock = simulate_swing_mode_l2(
        bars_no_lock, 0, uoc_high=100.0, a5r_stop=97.0, true_zone_low=97.5, fill_datr=2.0,
        sl_datr_k=1.50, exit_kind="p4_decoupled",
    )
    assert res_no_lock["filled"] == 1 and res_no_lock["l2_entry_status"] == "pullback_fill", res_no_lock
    assert res_no_lock["exit_reason"] == "stop_loss" and res_no_lock["resolve_index"] == 2, (
        f"Same-bar lock/BE leaked on pullback fill bar: {res_no_lock}"
    )
    assert math.isclose(float(res_no_lock["gross_r"]), -1.0, abs_tol=1e-12), res_no_lock

    # (c3) Pullback fill strictly suppresses same-bar trail-arm (`p3_decoupled_trail`)
    bars_no_trail = [
        _make_synth_bar(0, 100.0, 101.5, 99.5, 101.0),
        _make_synth_bar(1, 100.2, 106.0, 99.8, 101.2),  # hi=106.0 >= arm_p=103.70 suppressed on bar 1
        _make_synth_bar(2, 101.2, 102.0, 99.0, 101.0),  # lo=99.0 (<103.0 trail) does NOT trigger trail_stop
    ]
    res_no_trail = simulate_swing_mode_l2(
        bars_no_trail, 0, uoc_high=100.0, a5r_stop=97.0, true_zone_low=97.5, fill_datr=2.0,
        sl_datr_k=1.50, exit_kind="p3_decoupled_trail",
    )
    assert res_no_trail["filled"] == 1 and res_no_trail["l2_entry_status"] == "pullback_fill", res_no_trail
    assert res_no_trail["exit_reason"] == "eod_close" and res_no_trail["resolve_index"] == 2, (
        f"Same-bar trail-arm leaked on pullback fill bar: {res_no_trail}"
    )

    return (
        f"rows=20 x 7 sims ({sim_runs_checked} runs) | "
        f"touch_high=1e6 max_bitwise_diff={max_diff_seen:.1e} | "
        "Mode_L2 synthetic (ambiguity_cancel, same_bar_SL, suppressed_TP/lock/trail_arm) = 5/5 OK"
    )


# ---------------------------------------------------------------------------
# Check 4 — `PurgedEmbargoedKFold`, `CPCV(10, 2)` & `u_i^ICC` Hygiene
# ---------------------------------------------------------------------------


def check_4_cv_and_icc_hygiene(df: pd.DataFrame) -> str:
    act_filled = df[
        (pd.to_numeric(df["is_actionable_l1"], errors="coerce") == 1)
        & (pd.to_numeric(df["filled_wide"], errors="coerce") == 1)
    ].copy().reset_index(drop=True)
    assert len(act_filled) >= 50, (
        f"Expected >= 50 actionable filled_wide rows, got {len(act_filled)}"
    )

    # 1. PurgedEmbargoedKFold(n_splits=5, embargo_calendar_days=28)
    pekf = PurgedEmbargoedKFold(n_splits=5, embargo_calendar_days=28)
    kf_splits = pekf.split(
        act_filled,
        entry_time_col="entry_time",
        resolve_time_col="resolve_time",
    )
    assert len(kf_splits) == 5, f"Expected 5 PurgedEmbargoedKFold splits, got {len(kf_splits)}"
    for fold_id, (tr_idx, te_idx) in enumerate(kf_splits):
        assert len(tr_idx) > 0 and len(te_idx) > 0, f"Empty fold {fold_id} in PurgedEmbargoedKFold"
        assert_zero_fold_overlap(
            act_filled,
            train_idx=tr_idx,
            test_idx=te_idx,
            entry_time_col="entry_time",
            resolve_time_col="resolve_time",
            embargo_calendar_days=28,
        )

    # 2. CombinatorialPurgedCV(n_groups=10, k_test_groups=2, embargo_calendar_days=28)
    cpcv = CombinatorialPurgedCV(n_groups=10, k_test_groups=2, embargo_calendar_days=28)
    cpcv_splits = cpcv.split(
        act_filled,
        entry_time_col="entry_time",
        resolve_time_col="resolve_time",
    )
    assert len(cpcv_splits) == 45, f"Expected 45 CPCV(10,2) splits, got {len(cpcv_splits)}"

    entry_ts = pd.to_datetime(act_filled["entry_time"], errors="raise")
    resolve_ts = pd.to_datetime(act_filled["resolve_time"], errors="raise")
    embargo_delta = pd.Timedelta(days=28)

    split_preds_by_block: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    checked_block_pairs = 0

    for sp in cpcv_splits:
        tr_idx = np.asarray(sp["train_idx"], dtype=int)
        tb_tuple = tuple(int(g) for g in sp["test_blocks"])
        assert len(tb_tuple) == 2 and len(tr_idx) > 0

        assert_zero_fold_overlap(
            act_filled,
            train_idx=tr_idx,
            test_idx=sp["test_idx_by_block"],
            entry_time_col="entry_time",
            resolve_time_col="resolve_time",
            embargo_calendar_days=28,
        )

        tr_e = entry_ts.iloc[tr_idx]
        tr_r = resolve_ts.iloc[tr_idx]

        for b_id in tb_tuple:
            b_idx = np.asarray(sp["test_idx_by_block"][b_id], dtype=int)
            assert len(b_idx) > 0
            assert_zero_fold_overlap(
                act_filled,
                train_idx=tr_idx,
                test_idx=b_idx,
                entry_time_col="entry_time",
                resolve_time_col="resolve_time",
                embargo_calendar_days=28,
            )
            t_start = entry_ts.iloc[b_idx].min()
            t_end = resolve_ts.iloc[b_idx].max()
            t_emb = t_end + embargo_delta

            n_ov = int(((tr_e <= t_end) & (tr_r >= t_start)).sum())
            n_eb = int(((tr_e > t_end) & (tr_e <= t_emb)).sum())
            assert n_ov == 0, f"CPCV split {sp['split_id']} block {b_id} span overlap: {n_ov}"
            assert n_eb == 0, f"CPCV split {sp['split_id']} block {b_id} 28d embargo breach: {n_eb}"

            split_preds_by_block[(b_id, tb_tuple)] = b_idx
            checked_block_pairs += 1

    paths = cpcv.reconstruct_paths(split_preds_by_block)
    assert len(paths) == 9, f"Expected 9 stitched CPCV OOS paths, got {len(paths)}"
    expected_blocks = list(range(10))
    expected_all_rows = set(range(len(act_filled)))
    for p in paths:
        b_keys = list(p["block_to_split"].keys())
        assert b_keys == expected_blocks, (
            f"Path {p['path_id']} blocks {b_keys} != {expected_blocks}"
        )
        assert len(p["values"]) == 10
        stitched = np.asarray(p["concatenated"], dtype=int)
        assert len(stitched) == len(act_filled) and set(stitched.tolist()) == expected_all_rows, (
            f"Path {p['path_id']} did not cover every trade index exactly once"
        )

    # 3. compute_icc_uniqueness_weights anti-leakage guards & weight shifts
    raised_r25 = False
    try:
        compute_icc_uniqueness_weights(
            df_train=act_filled,
            r_clean_col="r25_wide",
            entry_time_col="entry_time",
            resolve_time_col="resolve_time",
            eval_start=PRE_2024_CUTOFF,
        )
    except ValueError:
        raised_r25 = True
    assert raised_r25, "compute_icc_uniqueness_weights failed to raise ValueError on 'r25_wide'"

    max_resolve_ts = resolve_ts.max()
    violating_eval_start = (max_resolve_ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    raised_eval = False
    try:
        compute_icc_uniqueness_weights(
            df_train=act_filled,
            r_clean_col="r10_wide",
            entry_time_col="entry_time",
            resolve_time_col="resolve_time",
            eval_start=violating_eval_start,
        )
    except ValueError:
        raised_eval = True
    assert raised_eval, (
        f"compute_icc_uniqueness_weights failed to raise ValueError when "
        f"eval_start={violating_eval_start} <= max(resolve_time)={max_resolve_ts}"
    )

    icc_res = compute_icc_uniqueness_weights(
        df_train=act_filled,
        r_clean_col="r10_wide",
        entry_time_col="entry_time",
        resolve_time_col="resolve_time",
        eval_start=PRE_2024_CUTOFF,
    )
    w = np.asarray(icc_res["sample_weight"], dtype=float)
    assert len(w) == len(act_filled) and np.all(np.isfinite(w)) and float(np.sum(w)) > 0.0
    w_total = float(np.sum(w))
    n_total = float(len(act_filled))
    reasons = act_filled["exit_reason_wide"].astype(str).to_numpy()

    def _shares(reason: str) -> tuple[float, float, int]:
        m = reasons == reason
        cnt = int(np.sum(m))
        unw = float(cnt / n_total * 100.0)
        wgt = float(np.sum(w[m]) / w_total * 100.0)
        return unw, wgt, cnt

    unw_be, w_be, cnt_be = _shares("be_exit")
    unw_sl, w_sl, cnt_sl = _shares("stop_loss")
    unw_cap, w_cap, cnt_cap = _shares("cap_target")

    assert cnt_be > 0 and cnt_sl > 0 and cnt_cap > 0, (
        f"Expected non-zero exit counts (be={cnt_be}, sl={cnt_sl}, cap={cnt_cap})"
    )
    assert w_be < unw_be, (
        f"Expected be_exit weight share ({w_be:.2f}%) < unweighted ({unw_be:.2f}%)"
    )
    assert w_sl > unw_sl, (
        f"Expected stop_loss weight share ({w_sl:.2f}%) > unweighted ({unw_sl:.2f}%)"
    )
    assert w_cap > unw_cap, (
        f"Expected cap_target weight share ({w_cap:.2f}%) > unweighted ({unw_cap:.2f}%)"
    )

    return (
        f"n_act_filled={len(act_filled):,} | KFold=5/5 clean | "
        f"CPCV=45 splits ({checked_block_pairs} test-block checks, 9 paths x blocks 0..9) | "
        f"ICC guards=(r25_wide:ValueError, eval_start:ValueError) | "
        f"shares unw->w: BE {unw_be:.1f}%->{w_be:.1f}%, "
        f"SL {unw_sl:.1f}%->{w_sl:.1f}%, CAP {unw_cap:.1f}%->{w_cap:.1f}%"
    )


# ---------------------------------------------------------------------------
# Check 5 — Zero `25 bps` Tie-Break Artifact on Cost-Clean Targets
# ---------------------------------------------------------------------------


def check_5_zero_25bps_tie_break_artifact(df: pd.DataFrame) -> str:
    r10_s = pd.to_numeric(df["r10_p3_20"], errors="coerce")
    gross_s = pd.to_numeric(df["gross_r_p3_20"], errors="coerce")
    r25_s = pd.to_numeric(df["r25_p3_20"], errors="coerce")
    datr_pct_s = pd.to_numeric(df["daily_atr_pct"], errors="coerce")
    act_s = pd.to_numeric(df["is_actionable_l1"], errors="coerce")
    reason_s = df["exit_reason_p3_20"].astype(str)

    all_mask = (
        (act_s == 1)
        & datr_pct_s.notna()
        & np.isfinite(datr_pct_s)
        & r10_s.notna()
        & np.isfinite(r10_s)
        & gross_s.notna()
        & np.isfinite(gross_s)
        & r25_s.notna()
        & np.isfinite(r25_s)
    )
    sub_all = df.loc[all_mask].copy()
    assert len(sub_all) >= 100, f"Expected >= 100 actionable P3 rows, got {len(sub_all)}"

    x_all = pd.to_numeric(sub_all["daily_atr_pct"], errors="coerce").to_numpy(dtype=float)
    y_all_r10 = pd.to_numeric(sub_all["r10_p3_20"], errors="coerce").to_numpy(dtype=float)
    y_all_gross = pd.to_numeric(sub_all["gross_r_p3_20"], errors="coerce").to_numpy(dtype=float)
    y_all_r25 = pd.to_numeric(sub_all["r25_p3_20"], errors="coerce").to_numpy(dtype=float)

    def _safe_spearman(vec_x: np.ndarray, vec_y: np.ndarray) -> tuple[float, bool]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConstantInputWarning)
            res = spearmanr(vec_x, vec_y)
        stat = float(res.statistic)
        if np.ptp(vec_y) == 0.0 and math.isnan(stat):
            return 0.0, True
        assert math.isfinite(stat), f"Unexpected NaN Spearman correlation (ptp={np.ptp(vec_y)})"
        return stat, False

    rho_all_r10, _ = _safe_spearman(x_all, y_all_r10)
    rho_all_gross, _ = _safe_spearman(x_all, y_all_gross)
    rho_all_r25, _ = _safe_spearman(x_all, y_all_r25)

    assert abs(rho_all_r10) < 0.05, (
        f"All-actionable |rho(daily_atr_pct, r10_p3_20)| = {abs(rho_all_r10):.4f} violated < 0.05"
    )
    assert abs(rho_all_gross) < 0.05, (
        f"All-actionable |rho(daily_atr_pct, gross_r_p3_20)| = {abs(rho_all_gross):.4f} violated < 0.05"
    )

    tp_mask = all_mask & (reason_s == "runner_tp")
    sub_tp = df.loc[tp_mask].copy()
    assert len(sub_tp) >= 30, f"Expected >= 30 runner_tp winners, got {len(sub_tp)}"

    x_tp = pd.to_numeric(sub_tp["daily_atr_pct"], errors="coerce").to_numpy(dtype=float)
    y_tp_r10 = pd.to_numeric(sub_tp["r10_p3_20"], errors="coerce").to_numpy(dtype=float)
    y_tp_gross = pd.to_numeric(sub_tp["gross_r_p3_20"], errors="coerce").to_numpy(dtype=float)
    y_tp_r25 = pd.to_numeric(sub_tp["r25_p3_20"], errors="coerce").to_numpy(dtype=float)

    ptp_tp_r10 = float(np.ptp(y_tp_r10))
    ptp_tp_gross = float(np.ptp(y_tp_gross))
    rho_tp_r25, _ = _safe_spearman(x_tp, y_tp_r25)

    assert ptp_tp_r10 <= 1e-12, (
        f"runner_tp r10_p3_20 ptp={ptp_tp_r10:.3e} violated <= 1e-12 (expected exact constant)"
    )
    assert ptp_tp_gross <= 1e-12, (
        f"runner_tp gross_r_p3_20 ptp={ptp_tp_gross:.3e} violated <= 1e-12 (expected exact constant)"
    )
    assert rho_tp_r25 > 0.80, (
        f"Expected strong 25bps tie-break artifact on runner_tp (>0.80), got {rho_tp_r25:+.4f}"
    )

    return (
        f"all_act(n={len(sub_all):,}) rho(r10={rho_all_r10:+.4f}, gross={rho_all_gross:+.4f} <0.05 vs r25={rho_all_r25:+.4f}) | "
        f"runner_tp(n={len(sub_tp):,}) ptp(r10={ptp_tp_r10:.1e}, gross={ptp_tp_gross:.1e} vs r25_rho={rho_tp_r25:+.4f})"
    )


# ---------------------------------------------------------------------------
# Check 6 — Machine-Precision Job 2 Run #6 Parity (`2019–2023`)
# ---------------------------------------------------------------------------


def check_6_job2_run6_parity(df: pd.DataFrame, job2_dir: Path = JOB2_DIR) -> str:
    cb_path = Path(job2_dir) / "causal_bounce_oof_scores.csv"
    assert cb_path.is_file(), f"Missing Job 2 Run #6 OOF reference CSV: {cb_path}"
    assert "holdout" not in cb_path.name.lower()

    usecols = [
        *COMPOSITE_KEY_COLS,
        "return_date",
        "return_year",
        "swing_outcome_known_year",
        "cb_tier",
        "swing_p4_filled",
        "swing_p4_net_r_25bps",
        "swing_p4_net_r_010r",
        "swing_run_filled",
        "swing_runner_net_r_25bps",
        "swing_runner_net_r_010r",
    ]
    cb_ref = pd.read_csv(cb_path, usecols=usecols)
    cb_ref["symbol"] = cb_ref["symbol"].astype(str).str.strip().str.upper()
    cb_ref["decided_at"] = cb_ref["decided_at"].astype(str)
    cb_ref["return_date"] = cb_ref["return_date"].astype(str)
    cb_ref["return_year"] = pd.to_numeric(cb_ref["return_year"], errors="coerce")
    cb_ref = cb_ref[
        (cb_ref["return_year"] < 2024)
        & (cb_ref["decided_at"] < PRE_2024_CUTOFF)
        & (cb_ref["return_date"] < PRE_2024_CUTOFF)
    ].copy()
    assert len(cb_ref) > 0, "Filtered causal_bounce_oof_scores.csv (<2024) is empty"
    assert int(cb_ref.duplicated(subset=COMPOSITE_KEY_COLS).sum()) == 0

    work_df = df.copy()
    work_df["symbol"] = work_df["symbol"].astype(str).str.strip().str.upper()
    work_df["decided_at"] = work_df["decided_at"].astype(str)

    matched = work_df.merge(
        cb_ref,
        on=COMPOSITE_KEY_COLS,
        how="inner",
        suffixes=("", "_ref"),
        validate="one_to_one",
    )
    assert len(matched) > 0, "Zero matched rows between v2_causal_pre2024.csv and Run #6 OOF"

    ref_oky_col = (
        "swing_outcome_known_year_ref"
        if "swing_outcome_known_year_ref" in matched.columns
        else "swing_outcome_known_year"
    )
    ref_oky = pd.to_numeric(matched[ref_oky_col], errors="coerce")
    assert ref_oky.notna().all(), f"NaN found in {ref_oky_col}"

    pre2024_res = matched[ref_oky <= 2023].copy()
    cross_2024 = matched[ref_oky >= 2024].copy()
    assert len(pre2024_res) > 0, "Zero matched rows with swing_outcome_known_year <= 2023"

    p4_both = pre2024_res[
        (pd.to_numeric(pre2024_res["filled_wide"], errors="coerce") == 1)
        & (pd.to_numeric(pre2024_res["swing_p4_filled"], errors="coerce") == 1)
    ]
    p3_both = pre2024_res[
        (pd.to_numeric(pre2024_res["filled_p3_20"], errors="coerce") == 1)
        & (pd.to_numeric(pre2024_res["swing_run_filled"], errors="coerce") == 1)
    ]
    assert len(p4_both) > 0 and len(p3_both) > 0, (
        f"Empty filled comparison set: p4={len(p4_both)}, p3={len(p3_both)}"
    )

    def _max_abs_col_diff(frame: pd.DataFrame, col_a: str, col_b: str) -> float:
        a = pd.to_numeric(frame[col_a], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(frame[col_b], errors="coerce").to_numpy(dtype=float)
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), (
            f"Non-finite values in parity comparison {col_a} vs {col_b}"
        )
        return float(np.max(np.abs(a - b)))

    diff_r25_wide = _max_abs_col_diff(p4_both, "r25_wide", "swing_p4_net_r_25bps")
    diff_r10_wide = _max_abs_col_diff(p4_both, "r10_wide", "swing_p4_net_r_010r")
    diff_r25_p3 = _max_abs_col_diff(p3_both, "r25_p3_20", "swing_runner_net_r_25bps")
    diff_r10_p3 = _max_abs_col_diff(p3_both, "r10_p3_20", "swing_runner_net_r_010r")

    assert diff_r25_wide <= 1e-12, f"max|r25_wide - swing_p4_net_r_25bps|={diff_r25_wide:.3e} > 1e-12"
    assert diff_r10_wide <= 1e-12, f"max|r10_wide - swing_p4_net_r_010r|={diff_r10_wide:.3e} > 1e-12"
    assert diff_r25_p3 <= 1e-12, f"max|r25_p3_20 - swing_runner_net_r_25bps|={diff_r25_p3:.3e} > 1e-12"
    assert diff_r10_p3 <= 1e-12, f"max|r10_p3_20 - swing_runner_net_r_010r|={diff_r10_p3:.3e} > 1e-12"

    tier_eq = matched["struct_tier"].astype(str) == matched["cb_tier"].astype(str)
    n_tier_eq = int(tier_eq.sum())
    assert n_tier_eq == len(matched), (
        f"struct_tier != cb_tier on {len(matched) - n_tier_eq}/{len(matched)} matched rows"
    )

    return (
        f"matched={len(matched):,}/{len(cb_ref):,} (oky<=2023:{len(pre2024_res):,}, oky>=2024:{len(cross_2024):,}) | "
        f"p4(n={len(p4_both):,}) max|dr25|={diff_r25_wide:.2e}, max|dr10|={diff_r10_wide:.2e} | "
        f"p3(n={len(p3_both):,}) max|dr25|={diff_r25_p3:.2e}, max|dr10|={diff_r10_p3:.2e} | "
        f"tier_match={n_tier_eq:,}/{len(matched):,} (100.0%)"
    )


# ---------------------------------------------------------------------------
# Check 7 — Go/No-Go Gate A Empirical Thresholds
# ---------------------------------------------------------------------------


def check_7_gate_a_empirical_thresholds(df: pd.DataFrame) -> str:
    act_mask = pd.to_numeric(df["is_actionable_l1"], errors="coerce") == 1
    sap_mask = pd.to_numeric(df["is_std_or_aplus"], errors="coerce") == 1

    act_df = df.loc[act_mask].copy()
    sap_df = df.loc[sap_mask].copy()

    n_actionable = int(len(act_df))
    n_std_aplus = int(len(sap_df))
    assert n_actionable >= 1700, f"n_actionable={n_actionable} violated >= 1700"
    assert n_std_aplus >= 580, f"n_std_aplus={n_std_aplus} violated >= 580"

    act_ry = pd.to_numeric(act_df["return_year"], errors="coerce").astype(int)
    years_with_act = [yr for yr in ALL_PRE2024_YEARS if int((act_ry == yr).sum()) > 0]
    assert len(years_with_act) == 8, (
        f"Expected 8/8 years 2016..2023 with actionable rows, got {len(years_with_act)}/8 ({years_with_act})"
    )

    act_oky = pd.to_numeric(act_df["swing_outcome_known_year"], errors="coerce").astype(int)
    act_filled = pd.to_numeric(act_df["filled_wide"], errors="coerce") == 1
    fold_train_counts: dict[int, int] = {}
    empty_expanding_folds = 0
    for eval_yr in range(2019, 2024):
        tr_n = int(((act_ry < eval_yr) & (act_oky < eval_yr) & act_filled).sum())
        fold_train_counts[eval_yr] = tr_n
        if tr_n == 0:
            empty_expanding_folds += 1
    assert empty_expanding_folds == 0, (
        f"Found {empty_expanding_folds} empty expanding folds in 2019..2023: {fold_train_counts}"
    )

    def _mean_col(frame: pd.DataFrame, col: str) -> float:
        vals = pd.to_numeric(frame[col], errors="coerce").dropna().to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        assert len(vals) > 0, f"No finite values in STD+A+ column {col!r}"
        return float(np.mean(vals))

    m25_p3_20 = _mean_col(sap_df, "r25_p3_20")
    m25_p3_25 = _mean_col(sap_df, "r25_p3_25")
    m25_p4_dec_20 = _mean_col(sap_df, "r25_p4_dec_20")
    m25_p4_dec_25 = _mean_col(sap_df, "r25_p4_dec_25")

    assert m25_p3_20 > 0.0, f"STD+A+ mean(r25_p3_20)={m25_p3_20:+.4f} violated > 0"
    assert m25_p3_25 > 0.0, f"STD+A+ mean(r25_p3_25)={m25_p3_25:+.4f} violated > 0"
    assert m25_p4_dec_20 > 0.0, f"STD+A+ mean(r25_p4_dec_20)={m25_p4_dec_20:+.4f} violated > 0"
    assert m25_p4_dec_25 > 0.0, f"STD+A+ mean(r25_p4_dec_25)={m25_p4_dec_25:+.4f} violated > 0"

    m25_p4_15 = _mean_col(sap_df, "r25_p4_15")
    m25_p3_dec_fix_15 = _mean_col(sap_df, "r25_p3_dec_fix_15")
    m10_p4_15 = _mean_col(sap_df, "r10_p4_15")
    m10_p3_dec_fix_15 = _mean_col(sap_df, "r10_p3_dec_fix_15")

    delta_25 = m25_p3_dec_fix_15 - m25_p4_15
    delta_10 = m10_p3_dec_fix_15 - m10_p4_15

    if m25_p4_15 > 0.0:
        mult_25 = m25_p3_dec_fix_15 / m25_p4_15
        assert m25_p3_dec_fix_15 >= 2.5 * m25_p4_15, (
            f"datr_15 BE-choke lift insufficient: Exp25 p3_dec_fix_15={m25_p3_dec_fix_15:+.4f}R "
            f"< 2.5 * p4_15={m25_p4_15:+.4f}R (mult={mult_25:.2f}x)"
        )
        lift_tag = f"{mult_25:.2f}x (>=2.5x)"
    else:
        assert m25_p3_dec_fix_15 > 0.0 and delta_25 >= 0.10, (
            f"datr_15 BE-choke lift from <=0 insufficient: Exp25 p4_15={m25_p4_15:+.4f}R -> "
            f"p3_dec_fix_15={m25_p3_dec_fix_15:+.4f}R (delta={delta_25:+.4f}R, need >0 & >=+0.10R)"
        )
        lift_tag = f"<=0->pos (delta={delta_25:+.3f}R >= +0.10R)"

    return (
        f"n_act={n_actionable:,} (>=1700), n_std_ap={n_std_aplus:,} (>=580) | "
        f"act_years={len(years_with_act)}/8, empty_folds_19_23={empty_expanding_folds} "
        f"(2019_train_n={fold_train_counts[2019]}) | "
        f"STD+A+ Exp25: p3_20={m25_p3_20:+.3f}R, p3_25={m25_p3_25:+.3f}R, "
        f"p4_dec_20={m25_p4_dec_20:+.3f}R, p4_dec_25={m25_p4_dec_25:+.3f}R | "
        f"datr_15 lift Exp25: {m25_p4_15:+.3f}R->{m25_p3_dec_fix_15:+.3f}R ({lift_tag}), "
        f"Exp10: {m10_p4_15:+.3f}R->{m10_p3_dec_fix_15:+.3f}R (delta={delta_10:+.3f}R)"
    )


# ---------------------------------------------------------------------------
# Check 8 — Anti-Leakage Contract & Production Isolation
# ---------------------------------------------------------------------------


def check_8_anti_leakage_and_isolation(df: pd.DataFrame) -> str:
    # 1. Zero manual/V3 hindsight columns anywhere in the raw dataset
    leaked_hindsight = sorted(set(df.columns) & set(MANUAL_AND_V3_HINDSIGHT_BAN_COLS))
    assert not leaked_hindsight, (
        f"Manual/V3 hindsight columns present in v2_causal_pre2024.csv: {leaked_hindsight}"
    )

    # 2. Identify candidate ML columns excluding documented non-ML schema categories
    documented_non_ml: frozenset[str] = (
        DOCUMENTED_KEY_AND_METADATA_COLS
        | DOCUMENTED_RAW_PRICE_AND_ATR_COLS
        | DOCUMENTED_SIMULATOR_MATRIX_COLS
        | SWING_GEOMETRY_CHEAT_COLS
        | MACRO_LEVEL_BAN_COLS
    )
    ml_cols = [str(c) for c in df.columns if str(c) not in documented_non_ml]
    assert len(ml_cols) >= 100, (
        f"Unexpectedly small candidate ML column set: len(ml_cols)={len(ml_cols)}"
    )

    assert_no_banned_features(ml_cols, "v2_causal_pre2024")
    banned_overlap = sorted(set(ml_cols) & set(BANNED_FEATURE_COLS))
    assert not banned_overlap, f"BANNED_FEATURE_COLS leaked into ml_cols: {banned_overlap}"

    # 3. Contract assertions on all canonical IMC feature sets
    assert_no_banned_features(DECISION_FEATURE_COLS, "DECISION_FEATURE_COLS")
    assert_no_banned_features(LAYER1_ML_COLS, "LAYER1_ML_COLS")
    assert_no_banned_features(LAYER2_JOB2_COLS, "LAYER2_JOB2_COLS")
    assert_no_banned_features(LAYER2_JOB1_MICRO_COLS, "LAYER2_JOB1_MICRO_COLS")

    # 4. Verify V2 Phase A modules exist & AST/source scan confirms zero frozen writes/imports
    required_v2_scripts = (
        IMC_DIR / "v2_decoupled_simulators.py",
        IMC_DIR / "v2_validation_utils.py",
        IMC_DIR / "v2_expand_pre2024_dataset.py",
    )
    for sp in required_v2_scripts:
        assert sp.is_file(), f"Missing required V2 Phase A module: {sp}"
    all_v2_py = sorted(IMC_DIR.glob("v2_*.py"))

    bad_imports = {"bounce_score", "job2_score"}
    frozen_patterns = (
        re.compile(r"Model[/\\]+job\s*1\b", re.IGNORECASE),
        re.compile(r"Model[/\\]+job\s*2\b", re.IGNORECASE),
        re.compile(r"\bbounce_score\.py\b", re.IGNORECASE),
        re.compile(r"\bjob2_score\.py\b", re.IGNORECASE),
        re.compile(r"\bRL[/\\]+RL\b", re.IGNORECASE),
    )
    write_call_re = re.compile(
        r"\b(write_text|write_bytes|to_csv|to_parquet|to_json|unlink|rmtree|rmdir|remove|move|copytree|copy2)\s*\(",
        re.IGNORECASE,
    )
    job_ref_re = re.compile(r"(JOB1_V3_DIR|JOB2_DIR|JOB2_DEPS_DIR|job\s*1|job\s*2)", re.IGNORECASE)

    offenses: list[str] = []
    for py in all_v2_py:
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in bad_imports:
                        offenses.append(f"{py.name}:{node.lineno} forbidden import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in bad_imports:
                    offenses.append(f"{py.name}:{node.lineno} forbidden from-import {node.module!r}")
        for lineno, code_line in _strip_docstrings_and_comments(src):
            for pat in frozen_patterns:
                if pat.search(code_line):
                    offenses.append(f"{py.name}:{lineno} frozen path reference: {code_line.strip()}")
            if write_call_re.search(code_line) and job_ref_re.search(code_line):
                offenses.append(f"{py.name}:{lineno} write targeting job 1/job 2: {code_line.strip()}")
    assert not offenses, "Production isolation violations in v2_*.py:\n  " + "\n  ".join(offenses)

    # 5. Read-only inspection of frozen RL/Model/job 2 & RL/Model/job 1 (zero writes outside IMC_DIR)
    prod_job2 = RL_ROOT / "Model" / "job 2"
    prod_job1_v3 = RL_ROOT / "Model" / "job 1" / "v3"
    prod_notes: list[str] = []

    if prod_job2.is_dir():
        j2_champs = [prod_job2 / "train_causal_bounce.py", prod_job2 / "causal_bounce_config.json"]
        for cp in j2_champs:
            assert cp.is_file(), f"Missing frozen Job 2 champion file: {cp}"
        foreign_j2 = list(prod_job2.glob("v2_causal_*")) + list(prod_job2.glob("imc_*"))
        assert not foreign_j2, f"Foreign V2/IMC files found in frozen {prod_job2.name} dir: {foreign_j2}"
        j2_mtime = datetime.fromtimestamp(max(p.stat().st_mtime for p in j2_champs)).strftime("%Y-%m-%d")
        prod_notes.append(f"job2_untouched(champ_mtime={j2_mtime})")
    else:
        prod_notes.append("job2_dir=not_mounted")

    if prod_job1_v3.is_dir():
        j1_champs = [prod_job1_v3 / "train_v3.py", prod_job1_v3 / "v3_config.json"]
        for cp in j1_champs:
            assert cp.is_file(), f"Missing frozen Job 1 champion file: {cp}"
        foreign_j1 = list(prod_job1_v3.glob("v2_causal_*")) + list(prod_job1_v3.glob("imc_*"))
        assert not foreign_j1, f"Foreign V2/IMC files found in frozen {prod_job1_v3.parent.name}/{prod_job1_v3.name} dir: {foreign_j1}"
        j1_mtime = datetime.fromtimestamp(max(p.stat().st_mtime for p in j1_champs)).strftime("%Y-%m-%d")
        prod_notes.append(f"job1_untouched(champ_mtime={j1_mtime})")
    else:
        prod_notes.append("job1_dir=not_mounted")

    return (
        f"ml_cols={len(ml_cols)} clean (0 banned, 0 manual/v3) | "
        f"contracts=(DECISION:{len(DECISION_FEATURE_COLS)}, L1:{len(LAYER1_ML_COLS)}, "
        f"L2_J2:{len(LAYER2_JOB2_COLS)}, L2_J1:{len(LAYER2_JOB1_MICRO_COLS)}) OK | "
        f"v2_scripts={len(all_v2_py)} AST-clean | {', '.join(prod_notes)}"
    )


# ---------------------------------------------------------------------------
# Main Suite Runner
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all 8 hard-fail Gate-0 & Gate-A integrity checks on v2_causal_pre2024.csv."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to v2_causal_pre2024.csv (default: {DEFAULT_OUTPUT_PATH}).",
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
    csv_path = Path(args.csv).resolve()
    data_dir = Path(args.data_dir).resolve()

    print("=" * 110)
    print("V2 PHASE A GATE-0 & GATE-A INTEGRITY SUITE (8 HARD-FAIL CHECKS)")
    print(f"Dataset : {csv_path}")
    print(f"DataDir : {data_dir}")
    print("=" * 110)

    df: pd.DataFrame | None = None
    load_error: str | None = None
    if not csv_path.is_file():
        load_error = f"Dataset CSV does not exist: {csv_path}"
    elif "holdout" in csv_path.name.lower():
        load_error = f"Holdout CSV access is strictly prohibited: {csv_path}"
    else:
        try:
            df = pd.read_csv(csv_path, low_memory=False)
        except Exception as exc:  # pragma: no cover
            load_error = f"Failed to load {csv_path}: {exc}"

    bar_cache: dict[str, list[Bar]] = {}
    map_cache: dict[str, Any] = {}

    def _require_df() -> pd.DataFrame:
        if df is None:
            raise FileNotFoundError(load_error or f"Dataset unavailable: {csv_path}")
        return df

    checks: tuple[tuple[int, str, Callable[[], str]], ...] = (
        (
            1,
            "Pre-2024 Date Fence & Key Integrity",
            lambda: check_1_date_fence_and_keys(_require_df(), csv_path),
        ),
        (
            2,
            "Truncation Invariance (<= 1e-12)",
            lambda: check_2_truncation_invariance(_require_df(), bar_cache, map_cache, data_dir),
        ),
        (
            3,
            "Zero bars[fill_idx].high Leakage + Mode L2 Anti-Optimism",
            lambda: check_3_touch_high_and_mode_l2(_require_df(), bar_cache, data_dir),
        ),
        (
            4,
            "PurgedEmbargoedKFold, CPCV(10, 2) & u_i^ICC Hygiene",
            lambda: check_4_cv_and_icc_hygiene(_require_df()),
        ),
        (
            5,
            "Zero 25 bps Tie-Break Artifact on Cost-Clean Targets",
            lambda: check_5_zero_25bps_tie_break_artifact(_require_df()),
        ),
        (
            6,
            "Machine-Precision Job 2 Run #6 Parity (2019-2023)",
            lambda: check_6_job2_run6_parity(_require_df(), JOB2_DIR),
        ),
        (
            7,
            "Go/No-Go Gate A Empirical Thresholds",
            lambda: check_7_gate_a_empirical_thresholds(_require_df()),
        ),
        (
            8,
            "Anti-Leakage Contract & Production Isolation",
            lambda: check_8_anti_leakage_and_isolation(_require_df()),
        ),
    )

    n_passed = 0
    failed_ids: list[int] = []

    for chk_id, chk_title, fn in checks:
        try:
            summary = fn()
            n_passed += 1
            print(f"[PASS] Check {chk_id}/8 ({chk_title}): {summary}")
        except Exception as exc:
            failed_ids.append(chk_id)
            print(f"[FAIL] Check {chk_id}/8 ({chk_title}): {type(exc).__name__}: {exc}")
            tb_lines = traceback.format_exc().strip().splitlines()
            for ln in tb_lines[-4:]:
                print(f"       {ln}")

    print("-" * 110)
    if n_passed == len(checks):
        print(f"RESULT: [PASS] ALL {n_passed}/{len(checks)} V2 PHASE A GATE-0 & GATE-A CHECKS PASSED.")
        print("=" * 110)
        return 0

    print(
        f"RESULT: [FAIL] {n_passed}/{len(checks)} PASSED | "
        f"FAILED CHECKS: {failed_ids}"
    )
    print("=" * 110)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
