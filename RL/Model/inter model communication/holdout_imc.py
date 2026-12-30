"""Step 4: Gated Single-Shot Locked 2024-2026 Holdout Evaluator (`holdout_imc.py`).

Enforces a hard promotion guard against `imc_decision_config.json` before touching
ANY 2024-2026 holdout file:
  - If `not cfg.get("oof_promotion_passed", False)`:
      Prints a clear locked message and exits with code 2 (or 0 when `--dry-run-guard`).
  - With `--dry-run-guard`: verifies the guard and frozen bundle metadata WITHOUT
      reading ANY 2024-2026 holdout CSV files.

When unlocked and executed normally (single-shot, ZERO retuning / ZERO refitting):
  1. Loads frozen `artifacts/holdout_bundle/` via `InterModelDecisionEngine`.
  2. Loads frozen Layer 1 & Layer 2 causal features from
     `job 2/a5r_holdout_scores.csv` and `job 2/exit_v2_holdout_scores.csv`
     (joined one-to-one on `COMPOSITE_KEY_COLS`).
  3. Strictly strips ALL outcome, manual, v3 hindsight, macro-level, swing-cheat,
     and raw-price columns into a whitelisted causal DataFrame before calling
     `engine.score_frame(..., use_precomputed_j1=False)`.
  4. Independently simulates `Mode L1` outcomes on raw 2h bars (`RL/data`) via
     `imc_simulators.simulate_mode_l1_with_custom_stop`.
  5. Writes `imc_holdout_scores.csv` and `imc_holdout_report.txt` with a full
     side-by-side scorecard against Job 2 Run #6 (`25 bps`, `0.10R` stress,
     `Max-8` cap, `2024/2025/2026` breakdown, `Median SL %`, `Avg % Return`,
     `DSR`, `5x` same-day random NIFTY-100 stock excess alpha, ML calibration,
     and exact veto/upgrade attribution).

Zero CatBoost / XGBoost / Optuna / SHAP / hmmlearn hard imports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import (  # noqa: E402
    BANNED_FEATURE_COLS,
    BANNED_FEATURE_PREFIXES,
    assert_no_banned_features,
)
from imc_paths import (  # noqa: E402
    ARTIFACTS_DIR,
    COMPOSITE_KEY_COLS,
    DATA_DIR,
    IMC_DIR,
    JOB2_DIR,
    JOB2_RUN6_HOLDOUT_BASELINE,
    ensure_sys_paths,
    resolve_csv_path,
)
from imc_simulators import (  # noqa: E402
    SWING_DEFAULT_CAP_R,
    SWING_DEFAULT_LOCK_R,
    SWING_DEFAULT_TRAIL_R,
    SWING_MAX_HOLD_BARS,
    compute_bounded_sl_price,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    simulate_mode_l1_with_custom_stop,
    summarize_trade_metrics,
)
from predict_imc import (  # noqa: E402
    SL_TIER_TO_CANDIDATE,
    InterModelDecisionEngine,
    compute_actionable_mask,
    compute_struct_clearance_mask,
)

ensure_sys_paths()

from Model.load import Bar, load_bars  # noqa: E402
from quant_ml_utils import (  # noqa: E402
    compute_deflated_sharpe,
    compute_ece,
    compute_portfolio_stats,
    compute_same_day_random_stock_benchmark,
)

# ---------------------------------------------------------------------------
# Canonical Paths & Constants
# ---------------------------------------------------------------------------

CONFIG_JSON_PATH: Path = IMC_DIR / "imc_decision_config.json"
BUNDLE_DIR: Path = ARTIFACTS_DIR / "holdout_bundle"
A5R_HOLDOUT_PATH: Path = JOB2_DIR / "a5r_holdout_scores.csv"
EXIT_V2_HOLDOUT_PATH: Path = JOB2_DIR / "exit_v2_holdout_scores.csv"

HOLDOUT_SCORES_PATH: Path = IMC_DIR / "imc_holdout_scores.csv"
HOLDOUT_REPORT_PATH: Path = IMC_DIR / "imc_holdout_report.txt"

HOLDOUT_YEARS: tuple[int, ...] = (2024, 2025, 2026)
GATE_FLAG_COLS: tuple[str, ...] = ("same_bar", "close_le_stop", "a5r_skip_pred")
RANDOM_SEED: int = 23


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _float_or_nan(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        if pd.isna(val):
            return float("nan")
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if np.isfinite(fv) else float("nan")


def _assert_unique_keys(df: pd.DataFrame, label: str) -> None:
    dups = int(df.duplicated(subset=COMPOSITE_KEY_COLS).sum())
    if dups != 0:
        raise AssertionError(
            f"Duplicate composite keys found in {label}: {dups} on {COMPOSITE_KEY_COLS}"
        )


def _compute_binary_cal(y_true: np.ndarray, p_pred: np.ndarray) -> dict[str, float | int]:
    yt = np.asarray(y_true, dtype=float)
    pp = np.asarray(p_pred, dtype=float)
    ok = np.isfinite(yt) & np.isfinite(pp)
    yt = yt[ok].astype(int)
    pp = np.clip(pp[ok], 1e-6, 1.0 - 1e-6)
    if len(yt) == 0:
        return {
            "n": 0,
            "base_rate": float("nan"),
            "mean_pred": float("nan"),
            "auc": float("nan"),
            "brier": float("nan"),
            "base_brier": float("nan"),
            "ece": float("nan"),
            "log_loss": float("nan"),
            "base_log_loss": float("nan"),
        }
    base = float(np.mean(yt))
    base_arr = np.full_like(pp, np.clip(base, 1e-6, 1.0 - 1e-6), dtype=float)
    auc = float(roc_auc_score(yt, pp)) if len(np.unique(yt)) >= 2 else float("nan")
    return {
        "n": int(len(yt)),
        "base_rate": round(base, 4),
        "mean_pred": round(float(np.mean(pp)), 4),
        "auc": round(auc, 4),
        "brier": round(float(brier_score_loss(yt, pp)), 4),
        "base_brier": round(float(brier_score_loss(yt, base_arr)), 4),
        "ece": round(float(compute_ece(yt, pp, n_bins=10)), 4),
        "log_loss": round(float(log_loss(yt, pp)), 4),
        "base_log_loss": round(float(log_loss(yt, base_arr)), 4),
    }


def _load_and_check_guard(dry_run_guard: bool) -> dict[str, Any]:
    """Read `imc_decision_config.json` and enforce the Step 3 OOF promotion guard."""
    if not CONFIG_JSON_PATH.is_file():
        print(f"[Step 4] ERROR: Missing decision config: {CONFIG_JSON_PATH}")
        raise SystemExit(2)

    cfg: dict[str, Any] = json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
    promoted = bool(cfg.get("oof_promotion_passed", False))
    reason = str(cfg.get("oof_promotion_reason", "unknown"))

    if not promoted:
        print("=" * 88)
        print("STEP 4 HOLDOUT EVALUATOR IS LOCKED")
        print(
            f"Reason: 2019-2023 OOF promotion did NOT pass "
            f"(oof_promotion_passed={promoted}, oof_promotion_reason={reason!r})."
        )
        print("Zero 2024-2026 holdout files were read or touched.")
        print("=" * 88)
        if dry_run_guard:
            print("[Step 4] --dry-run-guard confirmed: promotion guard is active and locked.")
            raise SystemExit(0)
        raise SystemExit(2)

    if dry_run_guard:
        meta_path = BUNDLE_DIR / "decision_meta.json"
        if not meta_path.is_file():
            print(f"[Step 4] ERROR: Bundle metadata missing: {meta_path}")
            raise SystemExit(2)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print("=" * 88)
        print("STEP 4 PROMOTION GUARD CHECK (--dry-run-guard)")
        print(f"oof_promotion_passed : {promoted} ({reason})")
        print(f"Bundle directory     : {BUNDLE_DIR}")
        print(f"Trained through date : {meta.get('trained_through_date')}")
        print(f"Winning policy       : {meta.get('winning_policy_name')} | router={meta.get('winning_sl_router')}")
        print("Zero 2024-2026 holdout files were read or touched.")
        print("=" * 88)
        raise SystemExit(0)

    return cfg


def _build_whitelisted_causal_frame(
    joined: pd.DataFrame,
    engine: InterModelDecisionEngine,
) -> pd.DataFrame:
    """Strictly whitelist causal features, stripping ALL outcome/manual/v3/banned/raw-price cols."""
    required_ml_cols = sorted(
        set(engine.j1_feature_cols)
        | {c for c in engine.feature_cols if c != "j1_reaction_score"}
    )
    missing_ml = [c for c in required_ml_cols if c not in joined.columns]
    if missing_ml:
        raise KeyError(f"Holdout joined frame missing required causal ML features: {missing_ml}")

    missing_gates = [c for c in GATE_FLAG_COLS if c not in joined.columns]
    if missing_gates:
        raise KeyError(f"Holdout joined frame missing required gate flags: {missing_gates}")

    whitelist_cols = list(COMPOSITE_KEY_COLS) + list(GATE_FLAG_COLS) + required_ml_cols
    # Deduplicate preserving order
    seen: set[str] = set()
    ordered_cols: list[str] = []
    for c in whitelist_cols:
        if c not in seen:
            seen.add(c)
            ordered_cols.append(c)

    causal_df = joined[ordered_cols].copy()

    # Hard anti-leakage verification on every non-key column passed to Layer 3 inference.
    non_key_cols = [c for c in causal_df.columns if c not in COMPOSITE_KEY_COLS]
    assert_no_banned_features(non_key_cols, "holdout_imc:causal_input_df")
    assert "j1_reaction_score" not in causal_df.columns, (
        "j1_reaction_score must be computed fresh from frozen j1_reaction_model.joblib"
    )
    offending = [
        c for c in non_key_cols
        if c in BANNED_FEATURE_COLS or c.startswith(BANNED_FEATURE_PREFIXES)
    ]
    if offending:
        raise AssertionError(f"Banned columns leaked into causal_input_df: {offending}")

    return causal_df


def _load_all_bars(data_dir: Path) -> tuple[dict[str, list[Bar]], dict[str, np.ndarray]]:
    """Load all NSE_*_2hour.csv bars once and precompute causal dATR arrays."""
    bar_cache: dict[str, list[Bar]] = {}
    datr_cache: dict[str, np.ndarray] = {}
    csv_files = sorted(data_dir.glob("NSE_*_2hour.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No NSE_*_2hour.csv files found in {data_dir}")
    for path in csv_files:
        sym = path.name.replace("NSE_", "").replace("_2hour.csv", "").upper()
        bars = list(load_bars(str(path)))
        if len(bars) > 20:
            bar_cache[sym] = bars
            a2h = compute_causal_atr2h_series(bars)
            datr_cache[sym] = compute_causal_datr_series(bars, a2h)
    return bar_cache, datr_cache


def _simulate_holdout_rows(
    joined: pd.DataFrame,
    sl_tiers: np.ndarray,
    bar_cache: dict[str, list[Bar]],
) -> pd.DataFrame:
    """Independently simulate Mode L1 outcomes on raw 2h bars for every holdout row."""
    records: list[dict[str, Any]] = []
    for i, row in enumerate(joined.itertuples(index=False)):
        sym = str(row.symbol).strip().upper()
        if sym not in bar_cache:
            csv_p = resolve_csv_path(sym, DATA_DIR)
            if not csv_p.is_file():
                raise FileNotFoundError(f"Raw 2h CSV missing for {sym}: {csv_p}")
            bar_cache[sym] = list(load_bars(str(csv_p)))
        bars = bar_cache[sym]

        fill_idx = int(row.fill_index)
        if fill_idx < 0 or fill_idx >= len(bars):
            raise IndexError(f"Invalid fill_index={fill_idx} for {sym} (len={len(bars)})")
        tb = bars[fill_idx]

        # Sanity check raw bar alignment with frozen CSV touch date
        row_date = str(getattr(row, "return_date", ""))[:10]
        if row_date and str(tb.date)[:10] != row_date:
            raise AssertionError(
                f"Bar date mismatch for {sym} fill_index={fill_idx}: bar={tb.date} vs csv={row_date}"
            )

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

        routed_tier = str(sl_tiers[i])
        routed_cand = SL_TIER_TO_CANDIDATE[routed_tier]

        def _make_stop_fn(cand_name: str):
            def _stop_fn(ref_entry: float) -> float:
                sp, _ = compute_bounded_sl_price(
                    candidate_name=cand_name,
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

            return _stop_fn

        sim_routed = simulate_mode_l1_with_custom_stop(
            bars=bars,
            fill_at=fill_idx,
            a5r_stop=a5r_stop,
            stop_fn_or_price=_make_stop_fn(routed_cand),
            lock_r=SWING_DEFAULT_LOCK_R,
            trail_r=SWING_DEFAULT_TRAIL_R,
            cap_r=SWING_DEFAULT_CAP_R,
            max_hold_bars=SWING_MAX_HOLD_BARS,
        )

        # Always compute baseline_25_datr as well for exact apples-to-apples Run #6 comparison
        if routed_cand == "baseline_25_datr":
            sim_wide = sim_routed
        else:
            sim_wide = simulate_mode_l1_with_custom_stop(
                bars=bars,
                fill_at=fill_idx,
                a5r_stop=a5r_stop,
                stop_fn_or_price=_make_stop_fn("baseline_25_datr"),
                lock_r=SWING_DEFAULT_LOCK_R,
                trail_r=SWING_DEFAULT_TRAIL_R,
                cap_r=SWING_DEFAULT_CAP_R,
                max_hold_bars=SWING_MAX_HOLD_BARS,
            )

        records.append(
            {
                "sim_filled": int(sim_routed["filled"]),
                "sim_status": str(sim_routed["status"]),
                "sim_live_entry": _float_or_nan(sim_routed["live_entry"]),
                "sim_stop_price": _float_or_nan(sim_routed["stop_price"]),
                "sim_risk_pct": _float_or_nan(sim_routed["risk_pct"]),
                "sim_cost_r_25bps": _float_or_nan(sim_routed["cost_r_25bps"]),
                "sim_net_r_25bps": _float_or_nan(sim_routed["net_r_25bps"]),
                "sim_net_r_010r": _float_or_nan(sim_routed["net_r_010r"]),
                "sim_pct_ret_25bps": _float_or_nan(sim_routed["pct_return_25bps"]),
                "sim_y_win_25bps": _float_or_nan(sim_routed["y_win_25bps"]),
                "sim_dur_bars": int(sim_routed["dur_bars"]),
                "sim_entry_time": str(sim_routed["entry_time"]),
                "sim_resolve_time": str(sim_routed["resolve_time"]),
                "sim_outcome_known_year": int(sim_routed["outcome_known_year"]),
                "sim_exit_reason": str(sim_routed["exit_reason"]),
                "wide_filled": int(sim_wide["filled"]),
                "wide_stop_price": _float_or_nan(sim_wide["stop_price"]),
                "wide_risk_pct": _float_or_nan(sim_wide["risk_pct"]),
                "wide_net_r_25bps": _float_or_nan(sim_wide["net_r_25bps"]),
                "wide_net_r_010r": _float_or_nan(sim_wide["net_r_010r"]),
                "wide_pct_ret_25bps": _float_or_nan(sim_wide["pct_return_25bps"]),
                "wide_y_win_25bps": _float_or_nan(sim_wide["y_win_25bps"]),
                "wide_entry_time": str(sim_wide["entry_time"]),
                "wide_resolve_time": str(sim_wide["resolve_time"]),
                "wide_exit_reason": str(sim_wide["exit_reason"]),
            }
        )
    return pd.DataFrame(records, index=joined.index)


def _format_year_table(yb: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = ["  Year     n   Grn%     ExpR25     TotR25    PF25"]
    for yr in HOLDOUT_YEARS:
        yk = str(yr)
        if yk not in yb:
            lines.append(f"  {yr}     0    0.0    +0.0000     +0.000    0.00")
            continue
        d = yb[yk]
        lines.append(
            f"  {yr}  {int(d['n']):4d}  {float(d['green_pct']):5.1f}  "
            f"{float(d['mean_r_25bps']):+9.4f}  {float(d['total_r_25bps']):+9.3f}  "
            f"{float(d['pf_25bps']):6.2f}"
        )
    return lines


def _safe_subset_summary(df: pd.DataFrame, r25_col: str, r10_col: str, rk_col: str) -> str:
    if len(df) == 0:
        return "n=0"
    r25 = pd.to_numeric(df[r25_col], errors="coerce").to_numpy(dtype=float)
    r10 = pd.to_numeric(df[r10_col], errors="coerce").to_numpy(dtype=float)
    rk = pd.to_numeric(df[rk_col], errors="coerce").to_numpy(dtype=float)
    s25 = compute_portfolio_stats(r25)
    s10 = compute_portfolio_stats(r10)
    rk_ok = np.isfinite(rk) & (rk > 0)
    med_sl = float(np.median(rk[rk_ok]) * 100.0) if np.any(rk_ok) else 0.0
    return (
        f"n={s25['n']}, Grn={s25['green_pct']:.1f}%, Exp25={s25['mean_r']:+.4f}R, "
        f"Exp10={s10['mean_r']:+.4f}R, Tot25={s25['total_r']:+.2f}R, "
        f"PF25={s25['pf']:.3f}, SL={med_sl:.2f}%"
    )


# ---------------------------------------------------------------------------
# Main Single-Shot Holdout Execution
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 4: Gated Single-Shot Locked 2024-2026 Holdout Evaluator."
    )
    parser.add_argument(
        "--dry-run-guard",
        action="store_true",
        help="Verify promotion guard and bundle metadata without reading any 2024-2026 files.",
    )
    args = parser.parse_args()

    # 1. Hard promotion guard (exits before touching any holdout file)
    cfg = _load_and_check_guard(dry_run_guard=bool(args.dry_run_guard))

    # 2. Load frozen holdout bundle strictly (zero refitting, zero threshold changes)
    engine = InterModelDecisionEngine(BUNDLE_DIR)
    meta = engine.meta
    trained_through = str(meta.get("trained_through_date", ""))
    if not trained_through or trained_through > "2023-12-31":
        raise AssertionError(
            f"Bundle trained_through_date violates <= 2023-12-31 lock: {trained_through!r}"
        )

    # Verify config and bundle policy match identically (zero drift / zero retuning)
    assert str(meta["winning_policy_name"]) == str(cfg["winning_policy_name"]), (
        f"Policy mismatch between bundle ({meta['winning_policy_name']}) and config ({cfg['winning_policy_name']})"
    )
    assert str(meta["winning_sl_router"]) == str(cfg["winning_sl_router"]), (
        f"Router mismatch between bundle ({meta['winning_sl_router']}) and config ({cfg['winning_sl_router']})"
    )

    # 3. Load frozen Job 2 holdout feature CSVs (joining strictly on COMPOSITE_KEY_COLS)
    for p in (A5R_HOLDOUT_PATH, EXIT_V2_HOLDOUT_PATH):
        if not p.is_file():
            raise FileNotFoundError(f"Required frozen holdout feature CSV missing: {p}")

    a5r_h = pd.read_csv(A5R_HOLDOUT_PATH, low_memory=False)
    ev_h = pd.read_csv(EXIT_V2_HOLDOUT_PATH, low_memory=False)
    _assert_unique_keys(a5r_h, "a5r_holdout_scores.csv")
    _assert_unique_keys(ev_h, "exit_v2_holdout_scores.csv")

    a5r_needed = [
        "a5r_p_sweep",
        "a5r_q75_sweep_atr",
        "a5r_q85_sweep_atr",
        "a5r_q90_sweep_atr",
        "t_appr",
        "appr_date",
    ]
    a5r_add_cols = [c for c in a5r_needed if c in a5r_h.columns and c not in ev_h.columns]
    joined = ev_h.merge(
        a5r_h[COMPOSITE_KEY_COLS + a5r_add_cols],
        on=COMPOSITE_KEY_COLS,
        how="left",
        validate="one_to_one",
    )
    _assert_unique_keys(joined, "joined_holdout")

    joined["return_year"] = pd.to_numeric(joined["return_year"], errors="coerce")
    if joined["return_year"].isna().any():
        raise AssertionError("Found NaN return_year in joined holdout frame")
    joined["return_year"] = joined["return_year"].astype(int)

    min_ry = int(joined["return_year"].min())
    max_ry = int(joined["return_year"].max())
    n_pre2024_dropped = int((joined["return_year"] < 2024).sum())
    if n_pre2024_dropped > 0:
        joined = joined[joined["return_year"] >= 2024].copy().reset_index(drop=True)
    assert int(joined["return_year"].min()) >= 2024, "Pre-2024 rows leaked into holdout set"

    # 4. Strip ALL outcome/manual/v3/banned/raw-price columns before inference
    causal_input_df = _build_whitelisted_causal_frame(joined, engine)
    n_missing_a5r_sweep = int(causal_input_df["a5r_p_sweep"].isna().sum()) if "a5r_p_sweep" in causal_input_df.columns else 0

    print(
        f"[Step 4] Scoring locked holdout: rows={len(joined)} (years {int(joined['return_year'].min())}..{max_ry}), "
        f"whitelisted_cols={len(causal_input_df.columns)}, missing_a5r_p_sweep={n_missing_a5r_sweep}"
    )

    scored = engine.score_frame(causal_input_df, use_precomputed_j1=False)

    # 5. Independently simulate Mode L1 outcomes on raw 2h bars (`RL/data`)
    print(f"[Step 4] Loading raw 2h bars from {DATA_DIR} and simulating Mode L1 ...")
    bar_cache, datr_cache = _load_all_bars(DATA_DIR)
    sim_df = _simulate_holdout_rows(
        joined=joined,
        sl_tiers=scored["sl_tier"].to_numpy(dtype=object),
        bar_cache=bar_cache,
    )

    # Parity check between our independent Mode L1 simulation and Job 2's swing_p4_net_r_25bps
    j2_r25_col = pd.to_numeric(joined["swing_p4_net_r_25bps"], errors="coerce").to_numpy(dtype=float)
    our_wide_r25 = sim_df["wide_net_r_25bps"].to_numpy(dtype=float)
    parity_mask = np.isfinite(j2_r25_col) & np.isfinite(our_wide_r25)
    parity_max_diff = float(np.max(np.abs(j2_r25_col[parity_mask] - our_wide_r25[parity_mask]))) if np.any(parity_mask) else float("nan")
    parity_n = int(np.sum(parity_mask))

    # Build combined holdout scores CSV
    act_mask = compute_actionable_mask(causal_input_df)
    sc_mask = compute_struct_clearance_mask(causal_input_df)
    j2_taken = (pd.to_numeric(joined["cb_taken"], errors="coerce").fillna(0).astype(int) == 1).to_numpy()
    imc_taken = (scored["decision"].to_numpy(dtype=object) == "TAKE") & (sim_df["sim_filled"].to_numpy(dtype=int) == 1)
    j2_taken_filled = j2_taken & (sim_df["wide_filled"].to_numpy(dtype=int) == 1)

    out_df = joined[
        COMPOSITE_KEY_COLS
        + [
            "return_year",
            "return_date",
            "fill_index",
            "same_bar",
            "close_le_stop",
            "a5r_skip_pred",
            "cb_close_above_entry_r",
            "cb_d_above_ema200",
            "cb_ema50_blocks_runner",
            "cb_ema20_blocks_runner",
            "cb_taken",
            "cb_tier",
            "cb_p_bounce",
            "a5r_p_bad",
            "a5r_p_sweep",
            "a5r_q85_sweep_atr",
        ]
    ].copy()
    out_df = out_df.rename(columns={"cb_taken": "job2_taken", "cb_tier": "job2_struct_tier"})
    out_df["is_actionable"] = act_mask.astype(int)
    out_df["struct_cleared"] = sc_mask.astype(int)

    for col in (
        "j1_reaction_score",
        "p_l2",
        "p_lgb",
        "p_decision",
        "decision",
        "tier",
        "sl_tier",
        "position_size_mult",
        "decision_reasons",
    ):
        out_df[col] = scored[col].values

    out_df["recommended_stop"] = sim_df["sim_stop_price"].values
    out_df["recommended_risk_pct"] = sim_df["sim_risk_pct"].values
    out_df["sim_filled"] = sim_df["sim_filled"].values
    out_df["sim_status"] = sim_df["sim_status"].values
    out_df["sim_live_entry"] = sim_df["sim_live_entry"].values
    out_df["decision_net_r_25bps"] = np.where(imc_taken, sim_df["sim_net_r_25bps"], np.nan)
    out_df["decision_net_r_010r"] = np.where(imc_taken, sim_df["sim_net_r_010r"], np.nan)
    out_df["decision_pct_ret_25bps"] = np.where(imc_taken, sim_df["sim_pct_ret_25bps"], np.nan)
    out_df["win_routed"] = sim_df["sim_y_win_25bps"].values
    out_df["win_wide"] = sim_df["wide_y_win_25bps"].values
    out_df["r25_wide"] = sim_df["wide_net_r_25bps"].values
    out_df["r10_wide"] = sim_df["wide_net_r_010r"].values
    out_df["risk_pct_wide"] = sim_df["wide_risk_pct"].values
    out_df["entry_time"] = sim_df["sim_entry_time"].values
    out_df["resolve_time"] = sim_df["sim_resolve_time"].values
    out_df["exit_reason"] = sim_df["sim_exit_reason"].values
    out_df["dur_bars"] = sim_df["sim_dur_bars"].values
    out_df["outcome_known_year"] = sim_df["sim_outcome_known_year"].values
    out_df["job2_net_r_25bps"] = np.where(j2_taken_filled, sim_df["wide_net_r_25bps"], np.nan)
    out_df["job2_net_r_010r"] = np.where(j2_taken_filled, sim_df["wide_net_r_010r"], np.nan)

    _assert_unique_keys(out_df, "imc_holdout_scores.csv")
    out_df.to_csv(HOLDOUT_SCORES_PATH, index=False)

    # 6. Full Scorecard Metrics (IMC Winner vs Recomputed Job 2 Run #6 vs Frozen Ref)
    imc_trades = out_df.loc[imc_taken].copy()
    j2_trades = out_df.loc[j2_taken_filled].copy()

    imc_metrics = summarize_trade_metrics(
        imc_trades,
        ret_25_col="decision_net_r_25bps",
        ret_10_col="decision_net_r_010r",
        risk_pct_col="recommended_risk_pct",
        start_time_col="entry_time",
        end_time_col="resolve_time",
        year_col="return_year",
        max_open=8,
    )
    j2_metrics = summarize_trade_metrics(
        j2_trades,
        ret_25_col="job2_net_r_25bps",
        ret_10_col="job2_net_r_010r",
        risk_pct_col="risk_pct_wide",
        start_time_col="entry_time",
        end_time_col="resolve_time",
        year_col="return_year",
        max_open=8,
    )

    # Conviction-weighted stats (0.5 STD / 1.0 A+)
    imc_r25 = imc_trades["decision_net_r_25bps"].to_numpy(dtype=float)
    imc_w = imc_trades["position_size_mult"].to_numpy(dtype=float)
    imc_conv = compute_portfolio_stats(imc_r25, weights=imc_w)

    # Deflated Sharpe Ratio using exact Step 3 n_trials_total & trial_sr_std
    n_trials_total = int(cfg.get("n_trials_total", 1))
    trial_sr_std_raw = cfg.get("trial_sr_std")
    trial_sr_std = float(trial_sr_std_raw) if trial_sr_std_raw is not None else None
    imc_dsr = compute_deflated_sharpe(imc_r25, n_trials=n_trials_total, trial_sr_std=trial_sr_std)
    j2_dsr = compute_deflated_sharpe(
        j2_trades["job2_net_r_25bps"].to_numpy(dtype=float),
        n_trials=n_trials_total,
        trial_sr_std=trial_sr_std,
    )

    # 5x Same-Day Random NIFTY-100 Stock Benchmark (shared bar_cache & datr_cache)
    sl_router_name = str(engine.sl_router_name)
    sl_datr_k = 2.5 if sl_router_name == "fixed_wide" else (2.0 if sl_router_name == "fixed_medium" else 2.0)
    print("[Step 4] Computing 5x same-day random NIFTY-100 stock benchmark ...")
    imc_bench_in = imc_trades[["symbol", "return_date"]].copy()
    imc_bench_in["_r25"] = imc_trades["decision_net_r_25bps"].values
    imc_rand_bench = compute_same_day_random_stock_benchmark(
        trades_df=imc_bench_in,
        zone_return_col="_r25",
        strategy="p4_swing",
        sl_datr_k=sl_datr_k,
        lock_r=SWING_DEFAULT_LOCK_R,
        trail_r=SWING_DEFAULT_TRAIL_R,
        cap_r=SWING_DEFAULT_CAP_R,
        n_draws=5,
        seed=RANDOM_SEED,
        data_dir=DATA_DIR,
        bar_cache=bar_cache,
        datr_cache=datr_cache,
    )
    j2_bench_in = j2_trades[["symbol", "return_date"]].copy()
    j2_bench_in["_r25"] = j2_trades["job2_net_r_25bps"].values
    j2_rand_bench = compute_same_day_random_stock_benchmark(
        trades_df=j2_bench_in,
        zone_return_col="_r25",
        strategy="p4_swing",
        sl_datr_k=2.5,
        lock_r=SWING_DEFAULT_LOCK_R,
        trail_r=SWING_DEFAULT_TRAIL_R,
        cap_r=SWING_DEFAULT_CAP_R,
        n_draws=5,
        seed=RANDOM_SEED,
        data_dir=DATA_DIR,
        bar_cache=bar_cache,
        datr_cache=datr_cache,
    )

    # Exact Veto & Upgrade Attribution vs Job 2 Run #6
    vetoed_mask = j2_taken_filled & (~imc_taken)
    upgraded_mask = (~j2_taken_filled) & imc_taken
    kept_mask = j2_taken_filled & imc_taken
    vetoed_df = out_df.loc[vetoed_mask]
    upgraded_df = out_df.loc[upgraded_mask]
    kept_df = out_df.loc[kept_mask]

    # Holdout ML Calibration & Discrimination on Actionable Universe
    act_df = out_df.loc[act_mask].copy()
    y_act_wide = act_df["win_wide"].to_numpy(dtype=float)
    cal_l2 = _compute_binary_cal(y_act_wide, act_df["p_l2"].to_numpy(dtype=float))
    cal_lgb = _compute_binary_cal(y_act_wide, act_df["p_lgb"].to_numpy(dtype=float))
    cal_dec = _compute_binary_cal(y_act_wide, act_df["p_decision"].to_numpy(dtype=float))
    y_j1_act = pd.to_numeric(joined.loc[act_mask, "live_hit_050_sw"], errors="coerce").to_numpy(dtype=float)
    cal_j1 = _compute_binary_cal(y_j1_act, act_df["j1_reaction_score"].to_numpy(dtype=float))

    # Tier breakdown on IMC taken trades
    n_aplus = int((imc_trades["tier"] == "A+").sum())
    n_std = int((imc_trades["tier"] == "STD").sum())
    sl_tier_counts = {
        t: int((imc_trades["sl_tier"] == t).sum())
        for t in ("TIGHT", "MEDIUM", "WIDE")
    }
    n_skipped_unfilled = int(((scored["decision"].to_numpy(dtype=object) == "TAKE") & (sim_df["sim_filled"].to_numpy(dtype=int) == 0)).sum())

    # 7. Honest Deltas & Report
    d_n = int(imc_metrics["n"]) - int(j2_metrics["n"])
    d_exp25 = float(imc_metrics["mean_net_r_25bps"]) - float(j2_metrics["mean_net_r_25bps"])
    d_exp10 = float(imc_metrics["mean_net_r_010r"]) - float(j2_metrics["mean_net_r_010r"])
    d_tot25 = float(imc_metrics["total_r_25bps"]) - float(j2_metrics["total_r_25bps"])
    d_pf25 = float(imc_metrics["pf_25bps"]) - float(j2_metrics["pf_25bps"])
    d_dd25 = float(imc_metrics["max_dd_r_25bps"]) - float(j2_metrics["max_dd_r_25bps"])
    d_grn = float(imc_metrics["green_pct"]) - float(j2_metrics["green_pct"])
    d_alpha = float(imc_rand_bench["excess_net_r"]) - float(j2_rand_bench["excess_net_r"])

    lines: list[str] = [
        "=" * 112,
        "STEP 4: LOCKED 2024-2026 HOLDOUT EVALUATION REPORT (SINGLE-SHOT, ZERO RETUNING)",
        "=" * 112,
        f"Bundle dir           : {BUNDLE_DIR}",
        f"Trained through      : {trained_through} (purge: {meta.get('purge_rule')})",
        f"Policy (frozen)      : target={meta.get('target_col')} | policy={meta.get('winning_policy_name')} | router={sl_router_name}",
        f"Policy spec          : {json.dumps(meta.get('winning_policy_spec'))}",
        f"Frozen cutoffs       : veto={meta.get('veto_cutoff')} | upgrade={meta.get('upgrade_cutoff')} | aplus={meta.get('aplus_cutoff')}",
        f"Frozen blend/temps   : w_l2={meta.get('blend_w_l2')} w_lgb={meta.get('blend_w_lgb')} | "
        f"T_l2={meta.get('temp_l2'):.4f} T_lgb={meta.get('temp_lgb'):.4f} T_blend={meta.get('temp_blend'):.4f}",
        f"Holdout inputs       : {A5R_HOLDOUT_PATH.name} + {EXIT_V2_HOLDOUT_PATH.name} (joined on {COMPOSITE_KEY_COLS})",
        f"Holdout rows         : total={len(joined)} (raw min_ry={min_ry}, pre2024_dropped={n_pre2024_dropped}, years={int(joined['return_year'].min())}..{max_ry}), actionable={int(act_mask.sum())}",
        f"Causal whitelist     : {len(causal_input_df.columns)} cols (0 outcome/manual/v3/banned/raw-price cols; j1 computed fresh)",
        f"Missing a5r_p_sweep  : {n_missing_a5r_sweep}",
        f"Unfilled TAKE rows   : {n_skipped_unfilled}",
        f"Raw-bar parity check : n={parity_n}, max|our_wide_r25 - j2_swing_p4_net_r_25bps| = {parity_max_diff:.3e}",
        "",
        "1. SIDE-BY-SIDE HOLDOUT SCORECARD (2024-2026, EQUAL-1R, 25 bps + 0.10R STRESS)",
        "-" * 112,
        f"Metric                     Job 2 Run #6 (Frozen Ref)    Job 2 Run #6 (Recomputed)   IMC Step 4 (Holdout)      Delta (IMC - Recomp)",
        f"Trades (n)                 {int(JOB2_RUN6_HOLDOUT_BASELINE['n']):25d}    {int(j2_metrics['n']):25d}   {int(imc_metrics['n']):20d}      {d_n:+d}",
        f"Green %                    {float(JOB2_RUN6_HOLDOUT_BASELINE['green_pct']):24.1f}%    {float(j2_metrics['green_pct']):24.1f}%   {float(imc_metrics['green_pct']):19.1f}%      {d_grn:+.2f}%",
        f"Exp Net R (25 bps)         {float(JOB2_RUN6_HOLDOUT_BASELINE['exp_r_25bps']):+24.4f}R    {float(j2_metrics['mean_net_r_25bps']):+24.4f}R   {float(imc_metrics['mean_net_r_25bps']):+19.4f}R      {d_exp25:+.4f}R",
        f"Exp Net R (0.10R stress)   {'n/a':>25s}    {float(j2_metrics['mean_net_r_010r']):+24.4f}R   {float(imc_metrics['mean_net_r_010r']):+19.4f}R      {d_exp10:+.4f}R",
        f"Total R (25 bps)           {float(JOB2_RUN6_HOLDOUT_BASELINE['total_r_25bps']):+24.2f}R    {float(j2_metrics['total_r_25bps']):+24.2f}R   {float(imc_metrics['total_r_25bps']):+19.2f}R      {d_tot25:+.2f}R",
        f"Total R (0.10R stress)     {'n/a':>25s}    {float(j2_metrics['total_r_010r']):+24.2f}R   {float(imc_metrics['total_r_010r']):+19.2f}R      {float(imc_metrics['total_r_010r']) - float(j2_metrics['total_r_010r']):+.2f}R",
        f"Profit Factor (25 bps)     {float(JOB2_RUN6_HOLDOUT_BASELINE['pf_25bps']):25.3f}    {float(j2_metrics['pf_25bps']):25.3f}   {float(imc_metrics['pf_25bps']):20.3f}      {d_pf25:+.3f}",
        f"Profit Factor (0.10R)      {'n/a':>25s}    {float(j2_metrics['pf_010r']):25.3f}   {float(imc_metrics['pf_010r']):20.3f}      {float(imc_metrics['pf_010r']) - float(j2_metrics['pf_010r']):+.3f}",
        f"Max Drawdown (25 bps)      {float(JOB2_RUN6_HOLDOUT_BASELINE['max_dd_r']):24.2f}R    {float(j2_metrics['max_dd_r_25bps']):24.2f}R   {float(imc_metrics['max_dd_r_25bps']):19.2f}R      {d_dd25:+.2f}R",
        f"Max Drawdown (0.10R)       {'n/a':>25s}    {float(j2_metrics['max_dd_r_010r']):24.2f}R   {float(imc_metrics['max_dd_r_010r']):19.2f}R      {float(imc_metrics['max_dd_r_010r']) - float(j2_metrics['max_dd_r_010r']):+.2f}R",
        f"Median SL %                {'n/a':>25s}    {float(j2_metrics['median_sl_pct']):24.2f}%   {float(imc_metrics['median_sl_pct']):19.2f}%      {float(imc_metrics['median_sl_pct']) - float(j2_metrics['median_sl_pct']):+.2f}%",
        f"Avg % Return (25 bps)      {'n/a':>25s}    {float(j2_metrics['avg_pct_return_25bps']):+24.3f}%   {float(imc_metrics['avg_pct_return_25bps']):+19.3f}%      {float(imc_metrics['avg_pct_return_25bps']) - float(j2_metrics['avg_pct_return_25bps']):+.3f}%",
        f"Positive Years             {int(JOB2_RUN6_HOLDOUT_BASELINE['pos_years']):22d}/3    {int(j2_metrics['pos_years']):22d}/{int(j2_metrics['total_years'])}   {int(imc_metrics['pos_years']):18d}/{int(imc_metrics['total_years'])}",
        f"Max-8 Cap n / peak         {'n/a':>25s}    {int(j2_metrics['capped_max8_n']):19d} / {int(j2_metrics['peak_concurrent'])}   {int(imc_metrics['capped_max8_n']):15d} / {int(imc_metrics['peak_concurrent'])}",
        f"Max-8 Cap Exp25 / Tot25    {'n/a':>25s}    {float(j2_metrics['capped_max8_exp_r_25bps']):+9.4f}R / {float(j2_metrics['capped_max8_total_r_25bps']):+6.2f}R   {float(imc_metrics['capped_max8_exp_r_25bps']):+9.4f}R / {float(imc_metrics['capped_max8_total_r_25bps']):+6.2f}R",
        f"Max-8 Cap PF25 / MaxDD     {'n/a':>25s}    {float(j2_metrics['capped_max8_pf_25bps']):12.3f} / {float(j2_metrics['capped_max8_max_dd_r']):6.2f}R   {float(imc_metrics['capped_max8_pf_25bps']):10.3f} / {float(imc_metrics['capped_max8_max_dd_r']):6.2f}R",
        f"5x Rand Stock Bench MeanR  {'n/a':>25s}    {float(j2_rand_bench['bench_mean_r']):+24.4f}R   {float(imc_rand_bench['bench_mean_r']):+19.4f}R",
        f"5x Rand Stock Excess Alpha {float(JOB2_RUN6_HOLDOUT_BASELINE['excess_alpha_r']):+24.4f}R    {float(j2_rand_bench['excess_net_r']):+24.4f}R   {float(imc_rand_bench['excess_net_r']):+19.4f}R      {d_alpha:+.4f}R",
        f"DSR (n_trials={n_trials_total:3d})         {'n/a':>25s}    {float(j2_dsr['dsr']):25.4f}   {float(imc_dsr['dsr']):20.4f}      {float(imc_dsr['dsr']) - float(j2_dsr['dsr']):+.4f}",
        "",
        f"IMC Tier & SL Mix          : A+={n_aplus}, STD={n_std} | SL tiers={sl_tier_counts}",
        f"IMC Conviction Sized (0.5/1): TotR={imc_conv['total_r']:+.2f}R, MeanR={imc_conv['mean_r']:+.4f}R, "
        f"PF={imc_conv['pf']:.3f}, MaxDD={imc_conv['max_dd']:.2f}R",
        f"5x Rand Bench Details (IMC): n_zone={imc_rand_bench['n_zone']}, n_bench={imc_rand_bench['n_bench_trades']}, "
        f"bench_green={imc_rand_bench['bench_green_pct']:.1f}%, bench_pf={imc_rand_bench['bench_pf']:.3f}, "
        f"excess_green={imc_rand_bench['excess_green_pct']:+.2f}%, sl_datr_k={sl_datr_k}",
        "",
        "2. YEAR-BY-YEAR BREAKDOWN (2024 / 2025 / 2026)",
        "-" * 112,
        "IMC Step 4 (Holdout):",
        *_format_year_table(imc_metrics["year_breakdown"]),
        "",
        "Job 2 Run #6 (Recomputed on identical holdout frame & raw 2h bars):",
        *_format_year_table(j2_metrics["year_breakdown"]),
        "",
        "3. EXACT OVERRIDE ATTRIBUTION (IMC vs JOB 2 RUN #6)",
        "-" * 112,
        f"Kept by BOTH         : {_safe_subset_summary(kept_df, 'r25_wide', 'r10_wide', 'risk_pct_wide')}",
        f"Vetoed by IMC        : {_safe_subset_summary(vetoed_df, 'r25_wide', 'r10_wide', 'risk_pct_wide')}",
        f"Upgraded by IMC      : {_safe_subset_summary(upgraded_df, 'decision_net_r_25bps', 'decision_net_r_010r', 'recommended_risk_pct')}",
        "",
        "4. HOLDOUT CALIBRATION & DISCRIMINATION (ACTIONABLE UNIVERSE, ZERO RETRAINING)",
        "-" * 112,
        f"  Target win_wide | l2    : n={cal_l2['n']:3d} base={cal_l2['base_rate']:.4f} mean_p={cal_l2['mean_pred']:.4f} "
        f"AUC={cal_l2['auc']:.4f} Brier={cal_l2['brier']:.4f} (base {cal_l2['base_brier']:.4f}) "
        f"ECE={cal_l2['ece']:.4f} LL={cal_l2['log_loss']:.4f} (base {cal_l2['base_log_loss']:.4f})",
        f"  Target win_wide | lgb   : n={cal_lgb['n']:3d} base={cal_lgb['base_rate']:.4f} mean_p={cal_lgb['mean_pred']:.4f} "
        f"AUC={cal_lgb['auc']:.4f} Brier={cal_lgb['brier']:.4f} (base {cal_lgb['base_brier']:.4f}) "
        f"ECE={cal_lgb['ece']:.4f} LL={cal_lgb['log_loss']:.4f} (base {cal_lgb['base_log_loss']:.4f})",
        f"  Target win_wide | blend : n={cal_dec['n']:3d} base={cal_dec['base_rate']:.4f} mean_p={cal_dec['mean_pred']:.4f} "
        f"AUC={cal_dec['auc']:.4f} Brier={cal_dec['brier']:.4f} (base {cal_dec['base_brier']:.4f}) "
        f"ECE={cal_dec['ece']:.4f} LL={cal_dec['log_loss']:.4f} (base {cal_dec['base_log_loss']:.4f})",
        f"  Target hit_050  | j1    : n={cal_j1['n']:3d} base={cal_j1['base_rate']:.4f} mean_p={cal_j1['mean_pred']:.4f} "
        f"AUC={cal_j1['auc']:.4f} Brier={cal_j1['brier']:.4f} (base {cal_j1['base_brier']:.4f}) "
        f"ECE={cal_j1['ece']:.4f} LL={cal_j1['log_loss']:.4f} (base {cal_j1['base_log_loss']:.4f})",
        "",
        "5. HONEST VERDICT vs JOB 2 RUN #6",
        "-" * 112,
        f"Beats Job 2 Run #6 Frozen ExpR25 (+0.112R) : {float(imc_metrics['mean_net_r_25bps']) > float(JOB2_RUN6_HOLDOUT_BASELINE['exp_r_25bps'])}",
        f"Beats Job 2 Run #6 Frozen PF25 (1.45)      : {float(imc_metrics['pf_25bps']) > float(JOB2_RUN6_HOLDOUT_BASELINE['pf_25bps'])}",
        f"Beats Job 2 Run #6 Recomp ExpR25           : {d_exp25 > 0.0} (delta={d_exp25:+.4f}R)",
        f"Beats Job 2 Run #6 Recomp PF25             : {d_pf25 > 0.0} (delta={d_pf25:+.3f})",
        f"Beats Job 2 Run #6 Recomp Total R          : {d_tot25 > 0.0} (delta={d_tot25:+.2f}R)",
        f"All 3 holdout years positive (2024-2026)   : {int(imc_metrics['pos_years']) == 3} ({int(imc_metrics['pos_years'])}/{int(imc_metrics['total_years'])})",
        f"0.10R stress positive                      : {float(imc_metrics['mean_net_r_010r']) > 0.0 and float(imc_metrics['pf_010r']) > 1.0}",
        f"Max-8 concurrency cap positive             : {float(imc_metrics['capped_max8_exp_r_25bps']) > 0.0 and float(imc_metrics['capped_max8_total_r_25bps']) > 0.0}",
        f"ML blend beats base rate (AUC>0.5,Brier<b) : {bool(np.isfinite(cal_dec['auc']) and cal_dec['auc'] > 0.50 and cal_dec['brier'] < cal_dec['base_brier'] and cal_dec['log_loss'] < cal_dec['base_log_loss'])}",
        "=" * 112,
    ]
    report_text = "\n".join(lines) + "\n"
    HOLDOUT_REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"[Step 4] Wrote {HOLDOUT_SCORES_PATH}")
    print(f"[Step 4] Wrote {HOLDOUT_REPORT_PATH}")
    print(report_text)


if __name__ == "__main__":
    main()
