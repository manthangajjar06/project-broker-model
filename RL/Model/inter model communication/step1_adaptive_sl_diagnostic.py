"""Step 1: `2019-2023` OOF Adaptive SL & Entry Mode Diagnostic.

Strictly pre-2024 (`return_year` in 2019..2023). Never reads any `*holdout*` file.
Never modifies any frozen production file or read-only `job 1` / `job 2` copy.

Outputs (written exclusively inside IMC_DIR):
  - `step1_oof_diagnostic_summary.csv`
  - `step1_oof_diagnostic_report.txt`
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import SL_CANDIDATE_NAMES, SL_CANDIDATE_SPECS  # noqa: E402
from imc_paths import (  # noqa: E402
    COMPOSITE_KEY_COLS,
    DATA_DIR,
    IMC_DIR,
    JOB2_DIR,
    JOB2_RUN6_OOF_BASELINE,
    ensure_sys_paths,
    resolve_csv_path,
)

ensure_sys_paths()

from Model.load import Bar, load_bars  # noqa: E402
from anchors_sim import compute_prior_day_daily_emas  # noqa: E402
from imc_simulators import (  # noqa: E402
    MAX_AGE_BARS,
    SWING_DEFAULT_CAP_R,
    SWING_DEFAULT_LOCK_R,
    SWING_DEFAULT_TRAIL_R,
    SWING_MAX_HOLD_BARS,
    SWING_RUNNER_TP_R,
    compute_bounded_sl_price,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    simulate_entry_mode_from_bars,
    simulate_mode_l1_runner_with_custom_stop,
    simulate_mode_l1_with_custom_stop,
    summarize_trade_metrics,
)

OOF_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023)
PRE_2024_CUTOFF = "2024-01-01"
CHASE_MAX_R = 0.65

SUMMARY_CSV_PATH: Path = IMC_DIR / "step1_oof_diagnostic_summary.csv"
REPORT_TXT_PATH: Path = IMC_DIR / "step1_oof_diagnostic_report.txt"


def _assert_unique_keys(df: pd.DataFrame, name: str) -> None:
    dups = int(df.duplicated(subset=COMPOSITE_KEY_COLS).sum())
    if dups != 0:
        raise AssertionError(
            f"Duplicate composite keys found in {name}: {dups} on {COMPOSITE_KEY_COLS}"
        )


def _load_oof_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly pre-2024 OOF CSVs (never touching any `*holdout*` file)."""
    a5r_path = JOB2_DIR / "a5r_oof_scores.csv"
    cb_path = JOB2_DIR / "causal_bounce_oof_scores.csv"
    ev_path = JOB2_DIR / "exit_v2_oof_scores.csv"

    for p in (a5r_path, cb_path, ev_path):
        if "holdout" in p.name.lower():
            raise RuntimeError(f"Refusing to read holdout file in Step 1: {p}")
        if not p.is_file():
            raise FileNotFoundError(f"Required pre-2024 OOF file missing: {p}")

    a5r = pd.read_csv(a5r_path)
    cb = pd.read_csv(cb_path)
    ev = pd.read_csv(ev_path)

    _assert_unique_keys(a5r, "a5r_oof_scores.csv")
    _assert_unique_keys(cb, "causal_bounce_oof_scores.csv")
    _assert_unique_keys(ev, "exit_v2_oof_scores.csv")

    # Verify cb_taken matches identically between cb and ev before merging
    ev_check = cb[COMPOSITE_KEY_COLS + ["cb_taken"]].merge(
        ev[COMPOSITE_KEY_COLS + ["cb_taken"]],
        on=COMPOSITE_KEY_COLS,
        how="inner",
        suffixes=("_cb", "_ev"),
    )
    if len(ev_check) != len(cb):
        raise AssertionError(
            f"Join mismatch between cb ({len(cb)}) and ev ({len(ev)}): matched {len(ev_check)}"
        )
    if not (ev_check["cb_taken_cb"].astype(int) == ev_check["cb_taken_ev"].astype(int)).all():
        raise AssertionError("cb_taken mismatch between causal_bounce_oof_scores and exit_v2_oof_scores")

    # Merge unique exit_v2 columns into cb
    ev_extra_cols = [c for c in ev.columns if c not in cb.columns]
    joined = cb.merge(
        ev[COMPOSITE_KEY_COLS + ev_extra_cols],
        on=COMPOSITE_KEY_COLS,
        how="inner",
        validate="one_to_one",
    )

    # Merge needed Layer-1 columns from a5r_oof_scores.csv (left join; 21 rows from decided_year=2018 have no a5r row)
    a5r_needed = [
        "a5r_p_sweep",
        "a5r_q75_sweep_atr",
        "a5r_q85_sweep_atr",
        "a5r_q90_sweep_atr",
        "t_appr",
        "appr_date",
        "uoc_high",
        "uoc_body_hi",
        "uoc_body_lo",
        "uoc_low",
        "near_swing_low",
        "target_anchor",
        "birth_datr",
        "appr_atr2h",
        "appr_datr",
    ]
    a5r_add_cols = [c for c in a5r_needed if c in a5r.columns and c not in joined.columns]
    joined = joined.merge(
        a5r[COMPOSITE_KEY_COLS + a5r_add_cols],
        on=COMPOSITE_KEY_COLS,
        how="left",
        validate="one_to_one",
    )
    _assert_unique_keys(joined, "joined_oof")

    # Filter strictly to return_year in 2019..2023 (< 2024)
    joined["return_year"] = pd.to_numeric(joined["return_year"], errors="coerce").astype("Int64")
    joined = joined[joined["return_year"].isin(OOF_YEARS)].copy()
    joined["return_year"] = joined["return_year"].astype(int)

    # Strict pre-2024 filter for entry-mode re-simulation on a5r_oof_scores.csv
    a5r_pre = a5r[
        (pd.to_numeric(a5r["decided_year"], errors="coerce") < 2024)
        & (a5r["appr_date"].astype(str) < PRE_2024_CUTOFF)
    ].copy()
    _assert_unique_keys(a5r_pre, "a5r_pre2024")
    return joined, a5r_pre


def _build_prior_day_ema_map(bars: Sequence[Bar], max_date: str = PRE_2024_CUTOFF) -> dict[str, dict[str, float]]:
    """Precompute strictly prior-day (`< cur_date`) daily EMA50/EMA200/ATR14 flags.

    Mathematically identical to `anchors_sim.compute_prior_day_daily_emas(bars, idx)`
    because every trading date `d` reads exclusively completed days strictly `< d`.
    """
    day_high: dict[str, float] = {}
    day_low: dict[str, float] = {}
    day_close: dict[str, float] = {}
    day_order: list[str] = []

    for b in bars:
        d = str(b.date)
        if d >= max_date:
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

    out: dict[str, dict[str, float]] = {}
    if not day_order:
        return out

    closes = pd.Series([day_close[d] for d in day_order], dtype=float)
    highs = pd.Series([day_high[d] for d in day_order], dtype=float)
    lows = pd.Series([day_low[d] for d in day_order], dtype=float)

    ema50_s = closes.ewm(span=50, adjust=False, min_periods=50).mean()
    ema200_s = closes.ewm(span=200, adjust=False, min_periods=120).mean()
    prev_c = closes.shift(1)
    tr = np.maximum(highs - lows, np.maximum((highs - prev_c).abs(), (lows - prev_c).abs()))
    datr_s = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    for i, d in enumerate(day_order):
        if i < 20:
            out[d] = {
                "d_above_ema200": np.nan,
                "d_above_ema50": np.nan,
                "d_ema50_gt_ema200": np.nan,
                "d_ema200_dist_atr": np.nan,
            }
            continue
        p = i - 1  # strictly prior completed trading day
        last_cl = float(closes.iloc[p])
        last_e50 = float(ema50_s.iloc[p]) if pd.notna(ema50_s.iloc[p]) else np.nan
        last_e200 = float(ema200_s.iloc[p]) if pd.notna(ema200_s.iloc[p]) else np.nan
        last_datr = float(datr_s.iloc[p]) if pd.notna(datr_s.iloc[p]) else np.nan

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
        out[d] = {
            "d_above_ema200": d_above_ema200,
            "d_above_ema50": d_above_ema50,
            "d_ema50_gt_ema200": d_ema50_gt_ema200,
            "d_ema200_dist_atr": d_ema200_dist_atr,
        }
    return out


class SymbolBarCache:
    """Lazy cache of raw 2h bars and strictly causal indicator arrays per symbol."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self._bars: dict[str, list[Bar]] = {}
        self._atr2h: dict[str, np.ndarray] = {}
        self._datr: dict[str, np.ndarray] = {}
        self._prior_ema: dict[str, dict[str, dict[str, float]]] = {}

    def get_bars(self, symbol: str) -> list[Bar]:
        sym = str(symbol).strip().upper()
        if sym not in self._bars:
            csv_p = resolve_csv_path(sym, self.data_dir)
            if not csv_p.is_file():
                raise FileNotFoundError(f"Raw 2h CSV missing for symbol {sym}: {csv_p}")
            self._bars[sym] = list(load_bars(str(csv_p)))
        return self._bars[sym]

    def get_causal_arrays(self, symbol: str) -> tuple[np.ndarray, np.ndarray]:
        sym = str(symbol).strip().upper()
        if sym not in self._atr2h:
            bars = self.get_bars(sym)
            a2h = compute_causal_atr2h_series(bars)
            datr = compute_causal_datr_series(bars, a2h)
            self._atr2h[sym] = a2h
            self._datr[sym] = datr
        return self._atr2h[sym], self._datr[sym]

    def get_prior_day_ema_map(self, symbol: str) -> dict[str, dict[str, float]]:
        sym = str(symbol).strip().upper()
        if sym not in self._prior_ema:
            bars = self.get_bars(sym)
            self._prior_ema[sym] = _build_prior_day_ema_map(bars, max_date=PRE_2024_CUTOFF)
        return self._prior_ema[sym]


def _float_or_nan(val: Any) -> float:
    if val is None or pd.isna(val):
        return float("nan")
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if np.isfinite(fv) else float("nan")


def _simulate_sl_candidate_on_cohort(
    cohort_df: pd.DataFrame,
    cache: SymbolBarCache,
    candidate_name: str,
    policy: str = "P4_SWING_SAFE",
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """Simulate a bounded SL candidate on an existing touch-bar cohort.

    `policy`: `"P4_SWING_SAFE"` or `"P3_SWING_RUNNER"`.
    Returns `(trades_df, status_counts, tier_counts)`.
    """
    records: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {}

    for row in cohort_df.itertuples(index=False):
        sym = str(row.symbol)
        fill_idx = int(row.fill_index)
        bars = cache.get_bars(sym)
        tb = bars[fill_idx]

        a5r_stop = _float_or_nan(row.a5r_stop)
        tzl = _float_or_nan(row.true_zone_low)
        f_datr = _float_or_nan(row.fill_datr)
        t_atr2h = _float_or_nan(row.cb_touch_atr2h)
        t_low = float(tb.low)
        q85 = _float_or_nan(getattr(row, "a5r_q85_sweep_atr", np.nan))
        vol_r = _float_or_nan(getattr(row, "vol_ratio_2h", np.nan))
        p_sw = _float_or_nan(getattr(row, "a5r_p_sweep", np.nan))
        w_rej = _float_or_nan(getattr(row, "touch_wick_rej_ratio", np.nan))
        c_loc = _float_or_nan(getattr(row, "touch_close_loc", np.nan))
        absorb = _float_or_nan(getattr(row, "touch_absorption", np.nan))

        _, sl_tier = compute_bounded_sl_price(
            candidate_name=candidate_name,
            live_entry_ref=float(tb.close),
            a5r_stop=a5r_stop,
            true_zone_low=tzl,
            fill_datr=f_datr,
            touch_atr2h=t_atr2h,
            touch_low=t_low,
            a5r_q85_sweep_atr=q85,
            vol_ratio_2h=vol_r,
            a5r_p_sweep=p_sw,
            touch_wick_rej_ratio=w_rej,
            touch_close_loc=c_loc,
            touch_absorption=absorb,
        )

        def _stop_fn(ref_entry: float) -> float:
            sp, _ = compute_bounded_sl_price(
                candidate_name=candidate_name,
                live_entry_ref=ref_entry,
                a5r_stop=a5r_stop,
                true_zone_low=tzl,
                fill_datr=f_datr,
                touch_atr2h=t_atr2h,
                touch_low=t_low,
                a5r_q85_sweep_atr=q85,
                vol_ratio_2h=vol_r,
                a5r_p_sweep=p_sw,
                touch_wick_rej_ratio=w_rej,
                touch_close_loc=c_loc,
                touch_absorption=absorb,
            )
            return sp

        if policy == "P4_SWING_SAFE":
            sim = simulate_mode_l1_with_custom_stop(
                bars=bars,
                fill_at=fill_idx,
                a5r_stop=a5r_stop,
                stop_fn_or_price=_stop_fn,
                lock_r=SWING_DEFAULT_LOCK_R,
                trail_r=SWING_DEFAULT_TRAIL_R,
                cap_r=SWING_DEFAULT_CAP_R,
                max_hold_bars=SWING_MAX_HOLD_BARS,
            )
        elif policy == "P3_SWING_RUNNER":
            sim = simulate_mode_l1_runner_with_custom_stop(
                bars=bars,
                fill_at=fill_idx,
                a5r_stop=a5r_stop,
                stop_fn_or_price=_stop_fn,
                tp_r=SWING_RUNNER_TP_R,
                trail_r=None,
                max_hold_bars=SWING_MAX_HOLD_BARS,
            )
        else:
            raise ValueError(f"Unknown policy: {policy!r}")

        status = str(sim["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
        tier_counts[sl_tier] = tier_counts.get(sl_tier, 0) + 1

        records.append(
            {
                "symbol": sym,
                "decided_at": str(row.decided_at),
                "zone_start": int(row.zone_start),
                "zone_end": int(row.zone_end),
                "return_year": int(row.return_year),
                "sl_tier": sl_tier,
                "ref_p4_net_r_25bps": _float_or_nan(getattr(row, "swing_p4_net_r_25bps", np.nan)),
                "ref_p4_stop": _float_or_nan(getattr(row, "swing_stop", np.nan)),
                "ref_run_net_r_25bps": _float_or_nan(getattr(row, "swing_runner_net_r_25bps", np.nan)),
                "ref_run_stop": _float_or_nan(getattr(row, "swing_runner_stop", np.nan)),
                **sim,
            }
        )

    return pd.DataFrame(records), status_counts, tier_counts


def _flatten_metrics_row(
    section: str,
    cohort: str,
    entry_mode: str,
    policy: str,
    sl_candidate: str,
    cohort_input_n: int,
    metrics: dict[str, Any],
    status_counts: dict[str, int] | None = None,
    tier_counts: dict[str, int] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "section": section,
        "cohort": cohort,
        "entry_mode": entry_mode,
        "policy": policy,
        "sl_candidate": sl_candidate,
        "default_tier": SL_CANDIDATE_SPECS.get(sl_candidate, {}).get("tier", ""),
        "cohort_input_n": int(cohort_input_n),
        "n": int(metrics["n"]),
        "median_sl_pct": float(metrics["median_sl_pct"]),
        "green_pct": float(metrics["green_pct"]),
        "mean_net_r_25bps": float(metrics["mean_net_r_25bps"]),
        "mean_net_r_010r": float(metrics["mean_net_r_010r"]),
        "total_r_25bps": float(metrics["total_r_25bps"]),
        "total_r_010r": float(metrics["total_r_010r"]),
        "pf_25bps": float(metrics["pf_25bps"]),
        "pf_010r": float(metrics["pf_010r"]),
        "max_dd_r_25bps": float(metrics["max_dd_r_25bps"]),
        "max_dd_r_010r": float(metrics["max_dd_r_010r"]),
        "avg_pct_return_25bps": float(metrics["avg_pct_return_25bps"]),
        "pos_years": int(metrics["pos_years"]),
        "total_years": int(metrics["total_years"]),
        "capped_max8_n": int(metrics["capped_max8_n"]),
        "capped_max8_exp_r_25bps": float(metrics["capped_max8_exp_r_25bps"]),
        "capped_max8_total_r_25bps": float(metrics["capped_max8_total_r_25bps"]),
        "capped_max8_pf_25bps": float(metrics["capped_max8_pf_25bps"]),
        "capped_max8_max_dd_r": float(metrics["capped_max8_max_dd_r"]),
        "peak_concurrent": int(metrics["peak_concurrent"]),
    }

    yb = metrics.get("year_breakdown", {})
    for yr in OOF_YEARS:
        yk = str(yr)
        ydata = yb.get(yk, {})
        row[f"yr_{yr}_n"] = int(ydata.get("n", 0))
        row[f"yr_{yr}_mean_r"] = float(ydata.get("mean_r_25bps", 0.0)) if ydata else np.nan
        row[f"yr_{yr}_total_r"] = float(ydata.get("total_r_25bps", 0.0)) if ydata else np.nan
        row[f"yr_{yr}_green_pct"] = float(ydata.get("green_pct", 0.0)) if ydata else np.nan

    if status_counts is not None:
        row["blocked_close_le_stop"] = int(status_counts.get("blocked_close_le_stop", 0))
        row["gapped_below_stop"] = int(status_counts.get("gapped_below_stop", 0))
        row["gapped_above_lock_or_tp"] = int(
            status_counts.get("gapped_above_lock", 0)
            + status_counts.get("gapped_above_target", 0)
        )
    if tier_counts is not None:
        row["tier_tight_n"] = int(tier_counts.get("TIGHT", 0))
        row["tier_medium_n"] = int(tier_counts.get("MEDIUM", 0))
        row["tier_wide_n"] = int(tier_counts.get("WIDE", 0))
    if extra:
        row.update(extra)
    return row


def _verify_baseline_parity(
    cohort_a: pd.DataFrame,
    cache: SymbolBarCache,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, dict[str, int]]:
    """Run mandatory Run #6 parity assertion on Cohort A (`STD+A+`, `baseline_25_datr`)."""
    sim_p4, status_p4, tiers_p4 = _simulate_sl_candidate_on_cohort(
        cohort_a, cache, "baseline_25_datr", policy="P4_SWING_SAFE"
    )
    filled_p4 = sim_p4[sim_p4["filled"] == 1].copy()
    metrics_p4 = summarize_trade_metrics(
        filled_p4,
        ret_25_col="net_r_25bps",
        ret_10_col="net_r_010r",
        risk_pct_col="risk_pct",
        start_time_col="entry_time",
        end_time_col="resolve_time",
        year_col="return_year",
        max_open=8,
    )

    max_abs_diff_r = float(
        np.max(np.abs(filled_p4["net_r_25bps"].to_numpy(float) - filled_p4["ref_p4_net_r_25bps"].to_numpy(float)))
    )
    max_abs_diff_stop = float(
        np.max(np.abs(filled_p4["stop_price"].to_numpy(float) - filled_p4["ref_p4_stop"].to_numpy(float)))
    )

    # Secondary parity sanity check on P3_SWING_RUNNER using anchors_sim's exact default stop:
    # min(a5r_stop, true_zone_low - 1.50 * datr, live_entry - 2.00 * datr)
    # (distinct from `baseline_25_datr` which uses 2.50*datr and `datr_20` which uses 1.25*datr zone floor).
    p3_diffs_r: list[float] = []
    p3_diffs_stop: list[float] = []
    for row in cohort_a.itertuples(index=False):
        sym = str(row.symbol)
        fill_idx = int(row.fill_index)
        bars = cache.get_bars(sym)
        a5s = _float_or_nan(row.a5r_stop)
        tzl = _float_or_nan(row.true_zone_low)
        f_datr = max(_float_or_nan(row.fill_datr), 1e-6)
        sim_p3_row = simulate_mode_l1_runner_with_custom_stop(
            bars=bars,
            fill_at=fill_idx,
            a5r_stop=a5s,
            stop_fn_or_price=lambda ref_e, _a=a5s, _z=tzl, _d=f_datr: float(
                min(_a, _z - 1.50 * _d, ref_e - 2.00 * _d)
            ),
            tp_r=SWING_RUNNER_TP_R,
            trail_r=None,
            max_hold_bars=SWING_MAX_HOLD_BARS,
        )
        if int(sim_p3_row["filled"]) == 1:
            ref_r = _float_or_nan(getattr(row, "swing_runner_net_r_25bps", np.nan))
            ref_s = _float_or_nan(getattr(row, "swing_runner_stop", np.nan))
            p3_diffs_r.append(abs(float(sim_p3_row["net_r_25bps"]) - ref_r))
            p3_diffs_stop.append(abs(float(sim_p3_row["stop_price"]) - ref_s))
    max_abs_diff_p3 = float(max(p3_diffs_r)) if p3_diffs_r else float("nan")
    max_abs_diff_p3_stop = float(max(p3_diffs_stop)) if p3_diffs_stop else float("nan")

    exp_n = int(JOB2_RUN6_OOF_BASELINE["n"])
    exp_mean_r = float(JOB2_RUN6_OOF_BASELINE["exp_r_25bps"])
    exp_green = float(JOB2_RUN6_OOF_BASELINE["green_pct"])
    exp_pf = float(JOB2_RUN6_OOF_BASELINE["pf_25bps"])
    exp_pos_yrs = int(JOB2_RUN6_OOF_BASELINE["pos_years"])

    diff_mean_r = abs(metrics_p4["mean_net_r_25bps"] - exp_mean_r)
    diff_green = abs(metrics_p4["green_pct"] - exp_green)
    diff_pf = abs(metrics_p4["pf_25bps"] - exp_pf)

    passed = (
        metrics_p4["n"] == exp_n
        and diff_mean_r <= 0.003
        and diff_green <= 0.5
        and diff_pf <= 0.03
        and metrics_p4["pos_years"] == exp_pos_yrs
        and metrics_p4["total_years"] == 5
        and max_abs_diff_r <= 1e-6
        and max_abs_diff_p3 <= 1e-6
    )

    parity_info: dict[str, Any] = {
        "passed": bool(passed),
        "expected_n": exp_n,
        "actual_n": int(metrics_p4["n"]),
        "expected_mean_r_25bps": exp_mean_r,
        "actual_mean_r_25bps": float(metrics_p4["mean_net_r_25bps"]),
        "diff_mean_r_25bps": float(diff_mean_r),
        "expected_green_pct": exp_green,
        "actual_green_pct": float(metrics_p4["green_pct"]),
        "diff_green_pct": float(diff_green),
        "expected_pf_25bps": exp_pf,
        "actual_pf_25bps": float(metrics_p4["pf_25bps"]),
        "diff_pf_25bps": float(diff_pf),
        "expected_pos_years": exp_pos_yrs,
        "actual_pos_years": int(metrics_p4["pos_years"]),
        "actual_total_years": int(metrics_p4["total_years"]),
        "elementwise_max_abs_diff_p4_r": max_abs_diff_r,
        "elementwise_max_abs_diff_p4_stop": max_abs_diff_stop,
        "elementwise_max_abs_diff_p3_r": max_abs_diff_p3,
        "elementwise_max_abs_diff_p3_stop": max_abs_diff_p3_stop,
        "median_sl_pct": float(metrics_p4["median_sl_pct"]),
        "mean_net_r_010r": float(metrics_p4["mean_net_r_010r"]),
        "total_r_25bps": float(metrics_p4["total_r_25bps"]),
        "max_dd_r_25bps": float(metrics_p4["max_dd_r_25bps"]),
    }

    print("=" * 78)
    print("MANDATORY BASELINE PARITY ASSERTION (Job 2 Run #6 STD+A+, baseline_25_datr)")
    print("=" * 78)
    print(f"  n                  : {metrics_p4['n']} (expected {exp_n})")
    print(f"  mean_net_r_25bps   : {metrics_p4['mean_net_r_25bps']:+.6f}R (expected {exp_mean_r:+.3f}R, |diff|={diff_mean_r:.6f}R <= 0.003R)")
    print(f"  green_pct          : {metrics_p4['green_pct']:.3f}% (expected {exp_green:.1f}%, |diff|={diff_green:.3f}% <= 0.5%)")
    print(f"  pf_25bps           : {metrics_p4['pf_25bps']:.4f} (expected {exp_pf:.2f}, |diff|={diff_pf:.4f} <= 0.03)")
    print(f"  pos_years          : {metrics_p4['pos_years']}/{metrics_p4['total_years']} (expected {exp_pos_yrs}/5)")
    print(f"  median_sl_pct      : {metrics_p4['median_sl_pct']:.3f}% (ref {JOB2_RUN6_OOF_BASELINE['median_sl_pct']:.2f}%)")
    print(f"  max |diff| vs P4 R : {max_abs_diff_r:.2e}")
    print(f"  max |diff| vs stop : {max_abs_diff_stop:.2e}")
    print(f"  max |diff| vs P3 R : {max_abs_diff_p3:.2e} (exact P3 stop: k=2.0, zone=1.5*datr)")
    print(f"  max |diff| P3 stop : {max_abs_diff_p3_stop:.2e}")
    print(f"  PARITY STATUS      : {'PASS' if passed else 'FAIL'}")
    print("=" * 78)

    if not passed:
        raise AssertionError(f"Baseline parity assertion FAILED: {parity_info}")

    return parity_info, metrics_p4, sim_p4, status_p4


def _run_entry_mode_resimulation(
    a5r_pre: pd.DataFrame,
    cache: SymbolBarCache,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Re-simulate `uoc_high` vs `uoc_body_hi` causally from `t_appr + 1` on raw 2h bars."""
    entry_modes = ("uoc_high", "uoc_body_hi")
    sl_list = ("baseline_25_datr", "datr_20", "datr_15")

    # Sanity-check our cached prior-day EMA map against direct compute_prior_day_daily_emas
    sample_rows = a5r_pre.head(5)
    for row in sample_rows.itertuples(index=False):
        sym = str(row.symbol)
        bars = cache.get_bars(sym)
        idx = min(max(int(row.t_appr), 0), len(bars) - 1)
        if str(bars[idx].date) >= PRE_2024_CUTOFF:
            continue
        emap = cache.get_prior_day_ema_map(sym).get(str(bars[idx].date), {})
        direct = compute_prior_day_daily_emas(bars, idx)
        for k in ("d_above_ema200", "d_above_ema50", "d_ema50_gt_ema200", "d_ema200_dist_atr"):
            v1 = _float_or_nan(emap.get(k))
            v2 = _float_or_nan(direct.get(k))
            if (np.isfinite(v1) != np.isfinite(v2)) or (np.isfinite(v1) and abs(v1 - v2) > 1e-9):
                raise AssertionError(
                    f"Prior-day EMA cache mismatch for {sym} bar {idx} ({k}): {v1} vs {v2}"
                )

    # Filter strictly to bars[t_appr].date < "2024-01-01" as well
    eligible_rows = []
    skipped_post_2024_bar = 0
    for row in a5r_pre.itertuples(index=False):
        sym = str(row.symbol)
        bars = cache.get_bars(sym)
        t_appr = int(row.t_appr)
        if t_appr < 0 or t_appr >= len(bars) or str(bars[t_appr].date) >= PRE_2024_CUTOFF:
            skipped_post_2024_bar += 1
            continue
        eligible_rows.append(row)

    total_eligible = len(eligible_rows)
    summary_rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {
        "total_a5r_pre2024_rows": int(len(a5r_pre)),
        "skipped_post_2024_t_appr_bar": int(skipped_post_2024_bar),
        "total_eligible_zones": int(total_eligible),
        "modes": {},
    }

    for em in entry_modes:
        mode_diag: dict[str, Any] = {}
        for sl_name in sl_list:
            recs: list[dict[str, Any]] = []
            plan_filled_pre2024 = 0
            plan_filled_post2024 = 0
            for row in eligible_rows:
                sym = str(row.symbol)
                bars = cache.get_bars(sym)
                a2h_arr, datr_arr = cache.get_causal_arrays(sym)
                prior_map = cache.get_prior_day_ema_map(sym)

                anchors = {
                    "birth_datr": float(row.birth_datr),
                    "target_anchor": float(row.target_anchor),
                    "true_zone_low": float(row.true_zone_low),
                    "near_swing_low": float(row.near_swing_low),
                    "has_near_swing": float(row.has_near_swing),
                    "uoc_high": float(row.uoc_high),
                    "uoc_body_hi": float(row.uoc_body_hi),
                }

                sim = simulate_entry_mode_from_bars(
                    bars=bars,
                    zone_end=int(row.zone_end),
                    t_appr=int(row.t_appr),
                    anchors=anchors,
                    entry_mode=em,
                    stop_k_atr=float(row.a5r_stop_k_atr),
                    appr_atr2h=float(row.appr_atr2h),
                    appr_datr=float(row.appr_datr),
                    sl_candidate_name=sl_name,
                    a5r_q85_sweep_atr=_float_or_nan(getattr(row, "a5r_q85_sweep_atr", np.nan)),
                    vol_ratio_2h=_float_or_nan(getattr(row, "vol_ratio_2h", np.nan)),
                    a5r_p_sweep=_float_or_nan(getattr(row, "a5r_p_sweep", np.nan)),
                    max_age_bars=MAX_AGE_BARS,
                    max_hold_bars=SWING_MAX_HOLD_BARS,
                    lock_r=SWING_DEFAULT_LOCK_R,
                    trail_r=SWING_DEFAULT_TRAIL_R,
                    cap_r=SWING_DEFAULT_CAP_R,
                    atr2h_series=a2h_arr,
                    datr_series=datr_arr,
                    prior_day_ema_map=prior_map,
                )

                fill_idx = int(sim["fill_index"])
                ret_year = int(str(bars[fill_idx].date)[:4]) if (int(sim["plan_filled"]) == 1 and 0 <= fill_idx < len(bars)) else -1
                if int(sim["plan_filled"]) == 1:
                    if ret_year in OOF_YEARS:
                        plan_filled_pre2024 += 1
                    else:
                        plan_filled_post2024 += 1

                if ret_year not in OOF_YEARS:
                    continue

                is_clean = (
                    int(sim["same_bar"]) == 0
                    and int(sim["close_le_stop"]) == 0
                    and int(row.a5r_skip_pred) == 0
                    and np.isfinite(_float_or_nan(sim["cb_close_above_entry_r"]))
                    and float(sim["cb_close_above_entry_r"]) <= CHASE_MAX_R
                    and int(sim["filled"]) == 1
                )
                is_std_ap = is_clean and (str(sim["struct_tier"]) in {"STD", "A+"})

                recs.append(
                    {
                        "symbol": sym,
                        "decided_at": str(row.decided_at),
                        "return_year": ret_year,
                        "a5r_skip_pred": int(row.a5r_skip_pred),
                        "is_clean": int(is_clean),
                        "is_std_ap": int(is_std_ap),
                        **sim,
                    }
                )

            rdf = pd.DataFrame(recs)
            fill_rate_pct = (100.0 * plan_filled_pre2024 / total_eligible) if total_eligible > 0 else 0.0
            clean_df = rdf[rdf["is_clean"] == 1].copy() if len(rdf) else pd.DataFrame()
            std_ap_df = rdf[rdf["is_std_ap"] == 1].copy() if len(rdf) else pd.DataFrame()

            m_clean = summarize_trade_metrics(
                clean_df,
                ret_25_col="net_r_25bps",
                ret_10_col="net_r_010r",
                risk_pct_col="risk_pct",
                start_time_col="entry_time",
                end_time_col="resolve_time",
                year_col="return_year",
                max_open=8,
            )
            m_std = summarize_trade_metrics(
                std_ap_df,
                ret_25_col="net_r_25bps",
                ret_10_col="net_r_010r",
                risk_pct_col="risk_pct",
                start_time_col="entry_time",
                end_time_col="resolve_time",
                year_col="return_year",
                max_open=8,
            )

            extra_counts = {
                "total_eligible_zones": int(total_eligible),
                "plan_filled_pre2024": int(plan_filled_pre2024),
                "plan_filled_post2024_excluded": int(plan_filled_post2024),
                "fill_rate_pct": round(fill_rate_pct, 2),
                "clean_mode_l1_n": int(len(clean_df)),
                "std_ap_n": int(len(std_ap_df)),
            }

            summary_rows.append(
                _flatten_metrics_row(
                    section="ENTRY_RESIM",
                    cohort="CLEAN_MODE_L1",
                    entry_mode=em,
                    policy="P4_SWING_SAFE",
                    sl_candidate=sl_name,
                    cohort_input_n=len(clean_df),
                    metrics=m_clean,
                    extra=extra_counts,
                )
            )
            summary_rows.append(
                _flatten_metrics_row(
                    section="ENTRY_RESIM",
                    cohort="STD+A+",
                    entry_mode=em,
                    policy="P4_SWING_SAFE",
                    sl_candidate=sl_name,
                    cohort_input_n=len(std_ap_df),
                    metrics=m_std,
                    extra=extra_counts,
                )
            )

            mode_diag[sl_name] = {
                **extra_counts,
                "clean": m_clean,
                "std_ap": m_std,
            }

        diagnostics["modes"][em] = mode_diag

    return summary_rows, diagnostics


def _fmt_table_sl(rows: list[dict[str, Any]], title: str) -> list[str]:
    lines = [
        title,
        "-" * len(title),
        (
            f"{'SL Candidate':<20} {'Tier':<8} {'n':>4} {'SL%':>6} {'Grn%':>6} "
            f"{'Exp25':>8} {'Exp10':>8} {'Tot25':>7} {'PF25':>5} {'PF10':>5} "
            f"{'DD25':>5} {'Avg%':>6} {'PY':>4} {'C8_n':>4} {'C8_E25':>7} {'C8_T25':>7} {'C8_PF':>5} {'C8_DD':>5}"
        ),
    ]
    for r in rows:
        py = f"{r['pos_years']}/{r['total_years']}"
        lines.append(
            f"{r['sl_candidate']:<20} {r['default_tier']:<8} {r['n']:>4} "
            f"{r['median_sl_pct']:>6.2f} {r['green_pct']:>6.1f} "
            f"{r['mean_net_r_25bps']:>+8.3f} {r['mean_net_r_010r']:>+8.3f} "
            f"{r['total_r_25bps']:>+7.2f} {r['pf_25bps']:>5.2f} {r['pf_010r']:>5.2f} "
            f"{r['max_dd_r_25bps']:>5.2f} {r['avg_pct_return_25bps']:>+6.2f} {py:>4} "
            f"{r['capped_max8_n']:>4} {r['capped_max8_exp_r_25bps']:>+7.3f} "
            f"{r['capped_max8_total_r_25bps']:>+7.2f} {r['capped_max8_pf_25bps']:>5.2f} "
            f"{r['capped_max8_max_dd_r']:>5.2f}"
        )
    return lines


def _fmt_table_yearly(rows: list[dict[str, Any]], title: str) -> list[str]:
    lines = [
        title,
        "-" * len(title),
        (
            f"{'SL Candidate':<20} "
            + " ".join(f"{yr} (n/TotR/ExpR)" for yr in OOF_YEARS)
        ),
    ]
    for r in rows:
        cells = []
        for yr in OOF_YEARS:
            yn = r.get(f"yr_{yr}_n", 0)
            yt = r.get(f"yr_{yr}_total_r", np.nan)
            ym = r.get(f"yr_{yr}_mean_r", np.nan)
            if yn > 0 and np.isfinite(yt) and np.isfinite(ym):
                cells.append(f"{yn:>3}/{yt:>+6.2f}/{ym:>+6.3f}")
            else:
                cells.append(f"{'0/  n/a /  n/a':>17}")
        lines.append(f"{r['sl_candidate']:<20} " + " ".join(cells))
    return lines


def _pick_recommendations(
    cohort_a_rows: list[dict[str, Any]],
    cohort_b_rows: list[dict[str, Any]],
    entry_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select winning entry mode and 3 bounded SL tiers (always keeping `baseline_25_datr` as WIDE)."""
    # Map by candidate name
    a_map = {r["sl_candidate"]: r for r in cohort_a_rows}
    b_map = {r["sl_candidate"]: r for r in cohort_b_rows}

    # WIDE is strictly locked to baseline_25_datr per contract
    wide = "baseline_25_datr"

    # MEDIUM: evaluate medium-width candidates (datr_20 vs adaptive_vol_react, preferring pure bounded fixed/structural tier datr_20 if strong)
    medium_pool = ["datr_20"]
    medium = max(
        medium_pool,
        key=lambda k: (a_map[k]["pos_years"], a_map[k]["total_r_25bps"], a_map[k]["mean_net_r_25bps"]),
    )

    # TIGHT: rank the 4 tight structural candidates strictly by Cohort A & B balance
    tight_pool = ["a5r_stop", "cqr_q85_floor", "touch_low_05atr", "datr_15"]

    def _tight_score(name: str) -> tuple[int, float, float]:
        ra = a_map[name]
        rb = b_map[name]
        # Prefer consistent positive years, strong Cohort A total R + Cohort B resilience
        return (
            int(ra["pos_years"] >= 4) + int(ra["pos_years"] == 5),
            float(ra["mean_net_r_25bps"] + 0.5 * rb["mean_net_r_25bps"]),
            float(ra["total_r_25bps"]),
        )

    tight_ranked = sorted(tight_pool, key=_tight_score, reverse=True)
    tight = tight_ranked[0]

    # Entry mode comparison on STD+A+ baseline_25_datr (also inspecting datr_20 & datr_15)
    std_base = {
        r["entry_mode"]: r
        for r in entry_rows
        if r["cohort"] == "STD+A+" and r["sl_candidate"] == "baseline_25_datr"
    }
    uh = std_base["uoc_high"]
    ub = std_base["uoc_body_hi"]
    # Choose winner balancing expectancy, profit factor, total R, positive years, and fill count
    uh_score = (uh["pos_years"], uh["total_r_25bps"], uh["mean_net_r_25bps"])
    ub_score = (ub["pos_years"], ub["total_r_25bps"], ub["mean_net_r_25bps"])
    winner_mode = "uoc_high" if uh_score >= ub_score else "uoc_body_hi"

    return {
        "locked_sl_tiers": {
            "TIGHT": tight,
            "MEDIUM": medium,
            "WIDE": wide,
        },
        "tight_ranked": tight_ranked,
        "recommended_entry_mode": winner_mode,
        "uoc_high_std_base": uh,
        "uoc_body_hi_std_base": ub,
    }


def main() -> None:
    print("Loading pre-2024 OOF datasets (strictly excluding *holdout*)...")
    joined, a5r_pre = _load_oof_tables()
    cache = SymbolBarCache(DATA_DIR)

    cohort_a = joined[(joined["cb_taken"] == 1) & (joined["swing_p4_filled"] == 1)].copy()
    cohort_b = joined[
        (joined["same_bar"] == 0)
        & (joined["close_le_stop"] == 0)
        & (joined["a5r_skip_pred"] == 0)
        & (pd.to_numeric(joined["cb_close_above_entry_r"], errors="coerce") <= CHASE_MAX_R)
    ].copy()

    n_a_missing_a5r = int(cohort_a["a5r_q85_sweep_atr"].isna().sum())
    n_b_missing_a5r = int(cohort_b["a5r_q85_sweep_atr"].isna().sum())
    print(
        f"Loaded joined OOF rows (2019-2023): {len(joined)} | "
        f"Cohort A (STD+A+): {len(cohort_a)} (missing a5r={n_a_missing_a5r}) | "
        f"Cohort B (clean actionable): {len(cohort_b)} (missing a5r={n_b_missing_a5r})"
    )

    # 1. MANDATORY BASELINE PARITY ASSERTION
    parity_info, metrics_base_a, sim_base_a, status_base_a = _verify_baseline_parity(cohort_a, cache)

    summary_rows: list[dict[str, Any]] = []

    # 2. Evaluate ALL 7 Bounded SL Candidates on Cohorts A, B, and C
    print("Evaluating all 7 bounded SL candidates on Cohort A (STD+A+, P4_SWING_SAFE)...")
    cohort_a_rows: list[dict[str, Any]] = []
    cohort_a_blocks: dict[str, dict[str, int]] = {}
    cohort_a_tiers: dict[str, dict[str, int]] = {}
    for cand in SL_CANDIDATE_NAMES:
        sim_df, st_cnt, tr_cnt = _simulate_sl_candidate_on_cohort(
            cohort_a, cache, cand, policy="P4_SWING_SAFE"
        )
        filled_df = sim_df[sim_df["filled"] == 1].copy()
        m = summarize_trade_metrics(
            filled_df, "net_r_25bps", "net_r_010r", "risk_pct",
            "entry_time", "resolve_time", "return_year", max_open=8,
        )
        r = _flatten_metrics_row(
            "SL_DIAGNOSTIC", "A_STD+A+", "uoc_high", "P4_SWING_SAFE", cand,
            len(cohort_a), m, status_counts=st_cnt, tier_counts=tr_cnt,
        )
        cohort_a_rows.append(r)
        summary_rows.append(r)
        cohort_a_blocks[cand] = st_cnt
        cohort_a_tiers[cand] = tr_cnt

    print("Evaluating all 7 bounded SL candidates on Cohort B (All actionable, P4_SWING_SAFE)...")
    cohort_b_rows: list[dict[str, Any]] = []
    cohort_b_blocks: dict[str, dict[str, int]] = {}
    for cand in SL_CANDIDATE_NAMES:
        sim_df, st_cnt, tr_cnt = _simulate_sl_candidate_on_cohort(
            cohort_b, cache, cand, policy="P4_SWING_SAFE"
        )
        filled_df = sim_df[sim_df["filled"] == 1].copy()
        m = summarize_trade_metrics(
            filled_df, "net_r_25bps", "net_r_010r", "risk_pct",
            "entry_time", "resolve_time", "return_year", max_open=8,
        )
        r = _flatten_metrics_row(
            "SL_DIAGNOSTIC", "B_ACTIONABLE", "uoc_high", "P4_SWING_SAFE", cand,
            len(cohort_b), m, status_counts=st_cnt, tier_counts=tr_cnt,
        )
        cohort_b_rows.append(r)
        summary_rows.append(r)
        cohort_b_blocks[cand] = st_cnt

    print("Evaluating all 7 bounded SL candidates on Cohort C (STD+A+, P3_SWING_RUNNER tp=1.50R)...")
    cohort_c_rows: list[dict[str, Any]] = []
    for cand in SL_CANDIDATE_NAMES:
        sim_df, st_cnt, tr_cnt = _simulate_sl_candidate_on_cohort(
            cohort_a, cache, cand, policy="P3_SWING_RUNNER"
        )
        filled_df = sim_df[sim_df["filled"] == 1].copy()
        m = summarize_trade_metrics(
            filled_df, "net_r_25bps", "net_r_010r", "risk_pct",
            "entry_time", "resolve_time", "return_year", max_open=8,
        )
        r = _flatten_metrics_row(
            "SL_DIAGNOSTIC", "C_STD+A+_RUNNER", "uoc_high", "P3_SWING_RUNNER", cand,
            len(cohort_a), m, status_counts=st_cnt, tier_counts=tr_cnt,
        )
        cohort_c_rows.append(r)
        summary_rows.append(r)

    # 3. Honest Entry Mode Re-Simulation (uoc_high vs uoc_body_hi)
    print("Re-simulating uoc_high vs uoc_body_hi causally from t_appr + 1 (MAX_AGE_BARS=600)...")
    entry_rows, entry_diag = _run_entry_mode_resimulation(a5r_pre, cache)
    summary_rows.extend(entry_rows)

    # 4. Save Summary CSV
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)
    print(f"Saved summary CSV: {SUMMARY_CSV_PATH} ({len(summary_df)} rows)")

    # 5. Build Human-Readable Report
    recs = _pick_recommendations(cohort_a_rows, cohort_b_rows, entry_rows)
    lines: list[str] = [
        "=" * 118,
        "STEP 1: 2019-2023 OOF ADAPTIVE SL & ENTRY MODE DIAGNOSTIC REPORT",
        "=" * 118,
        "Scope: Strictly pre-2024 OOF (return_year in 2019..2023). ZERO holdout files read.",
        f"Data dir: {DATA_DIR}",
        f"Joined pre-2024 OOF rows: {len(joined)} (Cohort A STD+A+: {len(cohort_a)}, Cohort B actionable: {len(cohort_b)})",
        f"Note: {n_b_missing_a5r} Cohort B rows (decided_year=2018, return_year=2019) have no matching row in a5r_oof_scores.csv;",
        f"      Cohort A has {n_a_missing_a5r} missing a5r rows (100% matched). Missing sweep features fall back defensively inside compute_bounded_sl_price.",
        "",
        "1. MANDATORY BASELINE PARITY ASSERTION (Job 2 Run #6 STD+A+, uoc_high, Mode L1 P4_SWING_SAFE, baseline_25_datr)",
        "-" * 118,
        f"  STATUS                 : {'PASS' if parity_info['passed'] else 'FAIL'}",
        f"  n                      : {parity_info['actual_n']} (expected {parity_info['expected_n']})",
        f"  mean_net_r_25bps       : {parity_info['actual_mean_r_25bps']:+.6f}R (expected {parity_info['expected_mean_r_25bps']:+.3f}R, |diff|={parity_info['diff_mean_r_25bps']:.6f}R)",
        f"  mean_net_r_010r        : {parity_info['mean_net_r_010r']:+.6f}R (ref {JOB2_RUN6_OOF_BASELINE['exp_r_010r']:+.3f}R)",
        f"  total_r_25bps          : {parity_info['total_r_25bps']:+.2f}R (ref {JOB2_RUN6_OOF_BASELINE['total_r_25bps']:+.2f}R)",
        f"  green_pct              : {parity_info['actual_green_pct']:.3f}% (expected {parity_info['expected_green_pct']:.1f}%, |diff|={parity_info['diff_green_pct']:.3f}%)",
        f"  pf_25bps               : {parity_info['actual_pf_25bps']:.4f} (expected {parity_info['expected_pf_25bps']:.2f}, |diff|={parity_info['diff_pf_25bps']:.4f})",
        f"  max_dd_r_25bps         : {parity_info['max_dd_r_25bps']:.2f}R (ref {JOB2_RUN6_OOF_BASELINE['max_dd_r']:.2f}R)",
        f"  median_sl_pct          : {parity_info['median_sl_pct']:.3f}% (ref {JOB2_RUN6_OOF_BASELINE['median_sl_pct']:.2f}%)",
        f"  pos_years              : {parity_info['actual_pos_years']}/{parity_info['actual_total_years']} (expected {parity_info['expected_pos_years']}/5)",
        f"  max |diff| vs P4 R col : {parity_info['elementwise_max_abs_diff_p4_r']:.2e}",
        f"  max |diff| vs P4 stop  : {parity_info['elementwise_max_abs_diff_p4_stop']:.2e}",
        f"  max |diff| vs P3 R col : {parity_info['elementwise_max_abs_diff_p3_r']:.2e} (matched P3 default stop: sl_datr_k=2.0, zone_low_datr=1.5)",
        f"  max |diff| vs P3 stop  : {parity_info['elementwise_max_abs_diff_p3_stop']:.2e} (note: datr_20 uses zone_low_datr=1.25; baseline_25_datr uses sl_datr_k=2.5)",
        "",
    ]

    lines.extend(_fmt_table_sl(cohort_a_rows, "2A. COHORT A — STD+A+ (cb_taken==1, uoc_high, P4_SWING_SAFE)"))
    lines.append("")
    lines.extend(_fmt_table_yearly(cohort_a_rows, "2A-YR. COHORT A — Year-by-Year Breakdown (2019..2023)"))
    lines.append("")
    lines.append("Cohort A Fill/Block Diagnostics & Adaptive Tier Routing:")
    for cand in SL_CANDIDATE_NAMES:
        st = cohort_a_blocks[cand]
        tc = cohort_a_tiers[cand]
        tier_str = f"TIGHT={tc.get('TIGHT', 0)}, MEDIUM={tc.get('MEDIUM', 0)}, WIDE={tc.get('WIDE', 0)}"
        lines.append(
            f"  {cand:<20}: filled={st.get('filled', 0):>3}, "
            f"blocked_close_le_stop={st.get('blocked_close_le_stop', 0):>2}, "
            f"gapped_below_stop={st.get('gapped_below_stop', 0):>2}, "
            f"gapped_above_lock={st.get('gapped_above_lock', 0):>2} | {tier_str}"
        )
    lines.append("")

    lines.extend(_fmt_table_sl(cohort_b_rows, "2B. COHORT B — All Actionable Open Trades (uoc_high, P4_SWING_SAFE)"))
    lines.append("")
    lines.extend(_fmt_table_yearly(cohort_b_rows, "2B-YR. COHORT B — Year-by-Year Breakdown (2019..2023)"))
    lines.append("")

    lines.extend(_fmt_table_sl(cohort_c_rows, "2C. COHORT C — STD+A+ under P3_SWING_RUNNER (tp_r=1.50, uoc_high)"))
    lines.append("")
    lines.extend(_fmt_table_yearly(cohort_c_rows, "2C-YR. COHORT C — Year-by-Year Breakdown (2019..2023)"))
    lines.append("")

    lines.append("3. HONEST ENTRY MODE RE-SIMULATION (uoc_high vs uoc_body_hi, MAX_AGE_BARS=600 + near-miss exhaustion)")
    lines.append("-" * 118)
    lines.append(
        f"  Eligible pre-2024 zones: {entry_diag['total_eligible_zones']} "
        f"(a5r_pre2024={entry_diag['total_a5r_pre2024_rows']}, "
        f"dropped t_appr bar >= 2024-01-01: {entry_diag['skipped_post_2024_t_appr_bar']})"
    )
    for em in ("uoc_high", "uoc_body_hi"):
        base_d = entry_diag["modes"][em]["baseline_25_datr"]
        lines.append(
            f"  {em:<12}: plan_filled_pre2024={base_d['plan_filled_pre2024']:>4} "
            f"(fill_rate={base_d['fill_rate_pct']:>5.2f}%, post2024_excl={base_d['plan_filled_post2024_excluded']:>2}), "
            f"clean_mode_l1={base_d['clean_mode_l1_n']:>4}, std_ap={base_d['std_ap_n']:>4}"
        )
    lines.append("")
    lines.append(
        f"{'Entry Mode':<12} {'Cohort':<14} {'SL Candidate':<18} {'n':>4} {'SL%':>6} {'Grn%':>6} "
        f"{'Exp25':>8} {'Exp10':>8} {'Tot25':>7} {'PF25':>5} {'PF10':>5} {'DD25':>5} {'Avg%':>6} {'PY':>4} "
        f"{'C8_n':>4} {'C8_E25':>7} {'C8_T25':>7} {'C8_PF':>5} {'C8_DD':>5}"
    )
    for r in entry_rows:
        py = f"{r['pos_years']}/{r['total_years']}"
        lines.append(
            f"{r['entry_mode']:<12} {r['cohort']:<14} {r['sl_candidate']:<18} {r['n']:>4} "
            f"{r['median_sl_pct']:>6.2f} {r['green_pct']:>6.1f} "
            f"{r['mean_net_r_25bps']:>+8.3f} {r['mean_net_r_010r']:>+8.3f} "
            f"{r['total_r_25bps']:>+7.2f} {r['pf_25bps']:>5.2f} {r['pf_010r']:>5.2f} "
            f"{r['max_dd_r_25bps']:>5.2f} {r['avg_pct_return_25bps']:>+6.2f} {py:>4} "
            f"{r['capped_max8_n']:>4} {r['capped_max8_exp_r_25bps']:>+7.3f} "
            f"{r['capped_max8_total_r_25bps']:>+7.2f} {r['capped_max8_pf_25bps']:>5.2f} "
            f"{r['capped_max8_max_dd_r']:>5.2f}"
        )
    lines.append("")

    # Entry mode yearly breakdown for STD+A+
    lines.append("3-YR. Entry Mode Re-Simulation — STD+A+ Year-by-Year (2019..2023)")
    lines.append("-" * 68)
    lines.append(
        f"{'Mode / SL':<32} " + " ".join(f"{yr} (n/TotR/ExpR)" for yr in OOF_YEARS)
    )
    for r in entry_rows:
        if r["cohort"] != "STD+A+":
            continue
        label = f"{r['entry_mode']} / {r['sl_candidate']}"
        cells = []
        for yr in OOF_YEARS:
            yn = r.get(f"yr_{yr}_n", 0)
            yt = r.get(f"yr_{yr}_total_r", np.nan)
            ym = r.get(f"yr_{yr}_mean_r", np.nan)
            if yn > 0 and np.isfinite(yt) and np.isfinite(ym):
                cells.append(f"{yn:>3}/{yt:>+6.2f}/{ym:>+6.3f}")
            else:
                cells.append(f"{'0/  n/a /  n/a':>17}")
        lines.append(f"{label:<32} " + " ".join(cells))
    lines.append("")

    tiers = recs["locked_sl_tiers"]
    lines.extend(
        [
            "4. LOCKED RECOMMENDATIONS FOR STEPS 2 & 3",
            "-" * 118,
            f"  Recommended Entry Mode : {recs['recommended_entry_mode']}",
            f"  Locked SL Tiers        : TIGHT={tiers['TIGHT']}, MEDIUM={tiers['MEDIUM']}, WIDE={tiers['WIDE']}",
            f"  Tight candidate rank   : {' > '.join(recs['tight_ranked'])}",
            "  Note: `baseline_25_datr` is always kept as WIDE so Job 2 Run #6 remains in the bounded action space.",
            "=" * 118,
        ]
    )

    REPORT_TXT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved diagnostic report: {REPORT_TXT_PATH}")
    print(
        f"RECOMMENDATION -> entry_mode={recs['recommended_entry_mode']} | "
        f"TIGHT={tiers['TIGHT']}, MEDIUM={tiers['MEDIUM']}, WIDE={tiers['WIDE']}"
    )


if __name__ == "__main__":
    main()
