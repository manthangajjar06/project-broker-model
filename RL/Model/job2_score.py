"""Read-only Permanent Job 2 (Run #6 Production) score loader for the 2-hour chart overlay.

Primary production source:
  - ``testing_v2`` / ``auto``: ``RL/Model/job 2/`` (Run #6 Permanent Job 2 — A5-R + Bounce V6
    All-Weather Structural Clearance + Mechanical Exit V4 + Inner-CV CQR Live MFE)
  - ``v1`` (archived fallback): ``backup/job 2_v1_archive/`` (archived baseline Step A5 + Step A5.5)

Pure pandas + stdlib (zero catboost import). Never modifies job 1/v3/, job 2/, or dataset.csv.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parents[1]
JOB2_V2_DIR = MODEL_DIR / "job 2"
JOB2_V1_DIR = PROJECT_ROOT / "backup" / "job 2_v1_archive"

CLEAN_LIVE_SLIP_MAX_R = 0.65

_cache: dict[str, tuple[tuple[int, ...], dict[str, list[dict[str, Any]]]]] = {}


def _clean_float(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, digits)


def _clean_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return int(round(num))


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def _read_concat(oof_path: Path, holdout_path: Path, split_col: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if oof_path.is_file():
        df = pd.read_csv(oof_path)
        df[split_col] = "oof"
        frames.append(df)
    if holdout_path.is_file():
        df = pd.read_csv(holdout_path)
        df[split_col] = "holdout"
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    both = pd.concat(frames, ignore_index=True)
    both["symbol"] = both["symbol"].astype(str).str.upper().str.strip()
    both["zone_start"] = both["zone_start"].astype(int)
    both["zone_end"] = both["zone_end"].astype(int)
    return both.drop_duplicates(["symbol", "zone_start", "zone_end"], keep="last")


def _compute_exit_ladder(entry: float | None, target: float | None) -> dict[str, float | None]:
    if entry is None or target is None or not (target > entry):
        return {"t075": None, "t150": None, "t200": None, "t250": None, "t300": None}
    span = target - entry
    return {
        "t075": round(entry + 0.75 * span, 4),
        "t150": round(entry + 1.50 * span, 4),
        "t200": round(entry + 2.00 * span, 4),
        "t250": round(entry + 2.50 * span, 4),
        "t300": round(entry + 3.00 * span, 4),
    }


def _runner_cap_mult(exit_action: str | None) -> float | None:
    if not exit_action:
        return None
    action = exit_action.strip().lower()
    if action.endswith("_300"):
        return 3.0
    if action.endswith("_250"):
        return 2.5
    if action.endswith("_200"):
        return 2.0
    if action.endswith("_150"):
        return 1.5
    return None


def has_testing_v2_scores() -> bool:
    return (JOB2_V2_DIR / "a5r_oof_scores.csv").is_file() or (JOB2_V2_DIR / "a5r_holdout_scores.csv").is_file()


def resolve_source(requested: str | None = None) -> str:
    req = str(requested or "auto").strip().lower()
    if req in ("v1", "baseline"):
        return "v1"
    if req in ("testing_v2", "v2", "testing", "job2", "prod"):
        return "testing_v2" if has_testing_v2_scores() else "v1"
    return "testing_v2" if has_testing_v2_scores() else "v1"


def _load_v1() -> dict[str, list[dict[str, Any]]]:
    paths = (
        JOB2_V1_DIR / "a5_oof_scores.csv",
        JOB2_V1_DIR / "a5_holdout_scores.csv",
        JOB2_V1_DIR / "job2_exit_oof_scores.csv",
        JOB2_V1_DIR / "job2_exit_holdout_scores.csv",
    )
    stamp = tuple(p.stat().st_mtime_ns if p.is_file() else -1 for p in paths)
    cached = _cache.get("v1")
    if cached is not None and cached[0] == stamp:
        return cached[1]

    a5 = _read_concat(paths[0], paths[1], "a5_split")
    ex = _read_concat(paths[2], paths[3], "exit_split")
    a5_by_key = {(str(r["symbol"]), int(r["zone_start"]), int(r["zone_end"])): r for r in a5.to_dict(orient="records")} if not a5.empty else {}
    ex_by_key = {(str(r["symbol"]), int(r["zone_start"]), int(r["zone_end"])): r for r in ex.to_dict(orient="records")} if not ex.empty else {}

    grouped: dict[str, list[dict[str, Any]]] = {}
    for key in sorted(set(a5_by_key) | set(ex_by_key)):
        symbol, zone_start, zone_end = key
        a5_row = a5_by_key.get(key)
        ex_row = ex_by_key.get(key)
        split = (_clean_str(ex_row.get("exit_split")) if ex_row else None) or (_clean_str(a5_row.get("a5_split")) if a5_row else None) or "oof"
        has_exit = ex_row is not None
        exit_entry = _clean_float(ex_row.get("entry"), 4) if ex_row else None
        exit_target = _clean_float(ex_row.get("target"), 4) if ex_row else None
        ladder = _compute_exit_ladder(exit_entry, exit_target) if has_exit else _compute_exit_ladder(None, None)
        exit_action = _clean_str(ex_row.get("exit_action")) if ex_row else None
        runner_cap_mult = _runner_cap_mult(exit_action) if has_exit else None
        runner_cap_price = ladder.get(f"t{int(round(runner_cap_mult * 100))}") if runner_cap_mult is not None else None
        close_le_stop = bool(_clean_int(ex_row.get("close_le_stop")) == 1) if (ex_row and ex_row.get("close_le_stop") is not None) else False
        touch_slip_r = _clean_float(ex_row.get("up_close_above_entry_r"), 4) if ex_row else None
        clean_live = None if (not has_exit or touch_slip_r is None) else (False if close_le_stop else touch_slip_r <= CLEAN_LIVE_SLIP_MAX_R)

        grouped.setdefault(symbol, []).append(
            {
                "version": "v1",
                "zone_start": zone_start,
                "zone_end": zone_end,
                "split": split,
                "has_a5": a5_row is not None,
                "a5_p_bad": _clean_float(a5_row.get("a5_p_bad")) if a5_row else (_clean_float(ex_row.get("a5_p_bad")) if ex_row else None),
                "a5_skip_pred": _clean_int(a5_row.get("a5_skip_pred")) if a5_row else None,
                "a5_ml_entry": _clean_float(a5_row.get("a5_ml_entry"), 4) if a5_row else None,
                "a5_ml_entry_leg2": None,
                "a5_ml_stop": _clean_float(a5_row.get("a5_ml_stop"), 4) if a5_row else None,
                "a5_ml_target": _clean_float(a5_row.get("a5_ml_target"), 4) if a5_row else None,
                "a5_entry_mode": "v1_ml_pred",
                "a5_stop_k_atr": None,
                "a5_size_mult": None,
                "a5_p_sweep": None,
                "a5_expiry_reason": None,
                "a5_filled": _clean_int(a5_row.get("a5_ml_filled")) if a5_row else None,
                # Closed-loop causal bounce fields (None in v1)
                "cb_p_bounce": None,
                "cb_taken": None,
                "cb_tier": None,
                # Step A5.5 / Exit fields
                "has_exit": has_exit,
                "return_close": _clean_str(ex_row.get("return_close")) if ex_row else None,
                "v3_p_joint": _clean_float(ex_row.get("v3_p_joint")) if ex_row else None,
                "v3_taken": _clean_int(ex_row.get("v3_taken")) if ex_row else None,
                "v3_tier": _clean_str(ex_row.get("v3_tier")) if ex_row else None,
                "p_075_t1": _clean_float(ex_row.get("p_075_t1")) if ex_row else None,
                "p_100_t1": _clean_float(ex_row.get("p_100_t1")) if ex_row else None,
                "p_150_t1": _clean_float(ex_row.get("p_150_t1")) if ex_row else None,
                "p_200_t1": _clean_float(ex_row.get("p_200_t1")) if ex_row else None,
                "p_250_t1": _clean_float(ex_row.get("p_250_t1")) if ex_row else None,
                "p_150_given_t1": _clean_float(ex_row.get("p_150_given_t1")) if ex_row else None,
                "p_200_given_t1": _clean_float(ex_row.get("p_200_given_t1")) if ex_row else None,
                "p_250_given_t1": _clean_float(ex_row.get("p_250_given_t1")) if ex_row else None,
                "runner_score": _clean_float(ex_row.get("runner_score")) if ex_row else None,
                "p_rev_given_be1r": _clean_float(ex_row.get("p_rev_given_be1r")) if ex_row else None,
                "rev_risk_band": _clean_str(ex_row.get("rev_risk_band")) if ex_row else None,
                "mfe_r_q25": _clean_float(ex_row.get("mfe_r_q25"), 3) if ex_row else None,
                "mfe_r_q50": _clean_float(ex_row.get("mfe_r_q50"), 3) if ex_row else None,
                "mfe_r_q75": _clean_float(ex_row.get("mfe_r_q75"), 3) if ex_row else None,
                "exit_policy": _clean_str(ex_row.get("exit_policy")) if ex_row else None,
                "exit_action": exit_action,
                "exit_label": _clean_str(ex_row.get("exit_label")) if ex_row else None,
                "is_runner": runner_cap_mult is not None,
                "runner_cap_mult": runner_cap_mult,
                "runner_cap_price": runner_cap_price,
                **ladder,
                "touch_slip_r": touch_slip_r,
                "close_le_stop": close_le_stop,
                "clean_live_entry": clean_live,
                "exit_plan_r": _clean_float(ex_row.get("exit_plan_r"), 3) if ex_row else None,
                "exit_live_r": _clean_float(ex_row.get("exit_live_r"), 3) if ex_row else None,
                "plan_r_fixed_100": _clean_float(ex_row.get("plan_r_fixed_100"), 3) if ex_row else None,
                "live_r_fixed_100": _clean_float(ex_row.get("live_r_fixed_100"), 3) if ex_row else None,
            }
        )
    _cache["v1"] = (stamp, grouped)
    return grouped


def _load_testing_v2() -> dict[str, list[dict[str, Any]]]:
    paths = (
        JOB2_V2_DIR / "a5r_oof_scores.csv",
        JOB2_V2_DIR / "a5r_holdout_scores.csv",
        JOB2_V2_DIR / "exit_v2_oof_scores.csv",
        JOB2_V2_DIR / "exit_v2_holdout_scores.csv",
    )
    stamp = tuple(p.stat().st_mtime_ns if p.is_file() else -1 for p in paths)
    cached = _cache.get("testing_v2")
    if cached is not None and cached[0] == stamp:
        return cached[1]

    a5r = _read_concat(paths[0], paths[1], "a5_split")
    ex = _read_concat(paths[2], paths[3], "exit_split")
    a5_by_key = {(str(r["symbol"]), int(r["zone_start"]), int(r["zone_end"])): r for r in a5r.to_dict(orient="records")} if not a5r.empty else {}
    ex_by_key = {(str(r["symbol"]), int(r["zone_start"]), int(r["zone_end"])): r for r in ex.to_dict(orient="records")} if not ex.empty else {}

    grouped: dict[str, list[dict[str, Any]]] = {}
    for key in sorted(set(a5_by_key) | set(ex_by_key)):
        symbol, zone_start, zone_end = key
        a5_row = a5_by_key.get(key)
        ex_row = ex_by_key.get(key)
        split = (_clean_str(ex_row.get("exit_split")) if ex_row else None) or (_clean_str(a5_row.get("a5_split")) if a5_row else None) or "oof"
        has_exit = ex_row is not None

        # Exit ladder built strictly on A5-R's ACTUAL causal entry & target (fixes section 2.5!)
        eff_entry = _clean_float(ex_row.get("a5r_eff_entry"), 4) if ex_row else (_clean_float(a5_row.get("a5r_eff_entry"), 4) if a5_row else None)
        tgt = _clean_float(ex_row.get("a5r_target"), 4) if ex_row else (_clean_float(a5_row.get("a5r_target"), 4) if a5_row else None)
        ladder = _compute_exit_ladder(eff_entry, tgt) if has_exit else _compute_exit_ladder(None, None)

        exit_action = _clean_str(ex_row.get("exit_action")) if ex_row else None
        runner_cap_mult = _runner_cap_mult(exit_action) if has_exit else None
        runner_cap_price = ladder.get(f"t{int(round(runner_cap_mult * 100))}") if runner_cap_mult is not None else None
        close_le_stop = bool(_clean_int(ex_row.get("close_le_stop")) == 1) if (ex_row and ex_row.get("close_le_stop") is not None) else False
        touch_slip_r = _clean_float(ex_row.get("cb_close_above_entry_r"), 4) if ex_row else None
        clean_live = None if (not has_exit or touch_slip_r is None) else (False if close_le_stop else touch_slip_r <= CLEAN_LIVE_SLIP_MAX_R)

        # Closed-loop Run #6 Permanent Job 2 fields (backward-compatible + live swing fields!)
        tgt_runner = _clean_float(ex_row.get("a5r_target_runner"), 4) if ex_row else (_clean_float(a5_row.get("a5r_target_runner"), 4) if a5_row else None)
        p4_p = _clean_float(ex_row.get("cb_swing_p4_p")) if ex_row else None
        p_plan = _clean_float(ex_row.get("cb_p_bounce")) if ex_row else None
        mfe_q25 = _clean_float(ex_row.get("live_mfe_q25"), 3) if (ex_row and ex_row.get("live_mfe_q25") is not None) else (_clean_float(ex_row.get("mfe_r_q25"), 3) if ex_row else None)
        mfe_q50 = _clean_float(ex_row.get("live_mfe_q50"), 3) if (ex_row and ex_row.get("live_mfe_q50") is not None) else (_clean_float(ex_row.get("mfe_r_q50"), 3) if ex_row else None)
        mfe_q75 = _clean_float(ex_row.get("live_mfe_q75"), 3) if (ex_row and ex_row.get("live_mfe_q75") is not None) else (_clean_float(ex_row.get("mfe_r_q75"), 3) if ex_row else None)
        p4_r25 = _clean_float(ex_row.get("p4_swing_r25"), 3) if ex_row else None
        p3_r25 = _clean_float(ex_row.get("p3_runner_r25"), 3) if ex_row else None

        grouped.setdefault(symbol, []).append(
            {
                "version": "testing_v2",
                "model_run": "job2_run6",
                "zone_start": zone_start,
                "zone_end": zone_end,
                "split": split,
                "has_a5": a5_row is not None,
                "a5_p_bad": _clean_float(a5_row.get("a5r_p_bad")) if a5_row else (_clean_float(ex_row.get("a5r_p_bad")) if ex_row else None),
                "a5_skip_pred": _clean_int(a5_row.get("a5r_skip_pred")) if a5_row else (_clean_int(ex_row.get("a5r_skip_pred")) if ex_row else None),
                "a5_ml_entry": _clean_float(a5_row.get("a5r_entry"), 4) if a5_row else (_clean_float(ex_row.get("a5r_entry"), 4) if ex_row else None),
                "a5_ml_entry_leg2": _clean_float(a5_row.get("a5r_entry_leg2"), 4) if a5_row else (_clean_float(ex_row.get("a5r_entry_leg2"), 4) if ex_row else None),
                "a5_ml_stop": _clean_float(a5_row.get("a5r_stop"), 4) if a5_row else (_clean_float(ex_row.get("a5r_stop"), 4) if ex_row else None),
                "a5_ml_target": tgt,
                "a5_ml_target_runner": tgt_runner,
                "a5_entry_mode": _clean_str(a5_row.get("a5r_entry_mode")) if a5_row else (_clean_str(ex_row.get("a5r_entry_mode")) if ex_row else None),
                "a5_stop_k_atr": _clean_float(a5_row.get("a5r_stop_k_atr"), 2) if a5_row else (_clean_float(ex_row.get("a5r_stop_k_atr"), 2) if ex_row else None),
                "a5_size_mult": _clean_float(a5_row.get("a5r_size_mult"), 2) if a5_row else (_clean_float(ex_row.get("a5r_size_mult"), 2) if ex_row else None),
                "a5_p_sweep": _clean_float(a5_row.get("a5r_p_sweep")) if a5_row else (_clean_float(ex_row.get("a5r_p_sweep")) if ex_row else None),
                "a5_q85_sweep_atr": _clean_float(a5_row.get("a5r_q85_sweep_atr"), 3) if a5_row else None,
                "a5_expiry_reason": _clean_str(a5_row.get("a5r_expiry_reason")) if a5_row else None,
                "a5_filled": _clean_int(a5_row.get("a5r_filled")) if a5_row else (1 if has_exit else None),
                # Stage 2: Bounce V6 All-Weather Structural Clearance + Plan Bounce
                "cb_p_bounce": p_plan,
                "cb_swing_p4_p": p4_p,
                "cb_taken": _clean_int(ex_row.get("cb_taken")) if ex_row else None,
                "cb_tier": _clean_str(ex_row.get("cb_tier")) if ex_row else None,
                "total_size_mult": _clean_float(ex_row.get("total_size_mult"), 2) if ex_row else None,
                # Stage 3: Dual Mechanical Swing Exits + Inner-CV CQR Live MFE
                "has_exit": has_exit,
                "return_close": _clean_str(ex_row.get("return_close")) if ex_row else None,
                "v3_p_joint": p4_p if p4_p is not None else p_plan,
                "v3_taken": _clean_int(ex_row.get("cb_taken")) if ex_row else None,
                "v3_tier": _clean_str(ex_row.get("cb_tier")) if ex_row else None,
                "p_075_t1": _clean_float(ex_row.get("p_live_050_sw")) if ex_row else None,
                "p_100_t1": _clean_float(ex_row.get("p_live_100_sw")) if ex_row else None,
                "p_150_t1": _clean_float(ex_row.get("p_live_150_sw")) if ex_row else None,
                "p_200_t1": _clean_float(ex_row.get("p_live_200_sw")) if ex_row else None,
                "p_250_t1": None,
                "p_live_050_sw": _clean_float(ex_row.get("p_live_050_sw")) if ex_row else None,
                "p_live_100_sw": _clean_float(ex_row.get("p_live_100_sw")) if ex_row else None,
                "p_live_150_sw": _clean_float(ex_row.get("p_live_150_sw")) if ex_row else None,
                "p_live_200_sw": _clean_float(ex_row.get("p_live_200_sw")) if ex_row else None,
                "p_150_given_t1": _clean_float(ex_row.get("p_live_150_given_050")) if ex_row else None,
                "p_200_given_t1": _clean_float(ex_row.get("p_live_200_given_100")) if ex_row else None,
                "p_250_given_t1": None,
                "runner_score": _clean_float(ex_row.get("runner_score")) if ex_row else None,
                "p_rev_given_be1r": _clean_float(ex_row.get("p_live_rev_given_050")) if ex_row else None,
                "rev_risk_band": _clean_str(ex_row.get("rev_risk_band")) if ex_row else None,
                "mfe_r_q25": mfe_q25,
                "mfe_r_q50": mfe_q50,
                "mfe_r_q75": mfe_q75,
                "live_mfe_q25": mfe_q25,
                "live_mfe_q50": mfe_q50,
                "live_mfe_q75": mfe_q75,
                "swing_stop": _clean_float(ex_row.get("swing_stop"), 4) if ex_row else None,
                "swing_lock_price": _clean_float(ex_row.get("swing_lock_price"), 4) if ex_row else None,
                "swing_cap_price": _clean_float(ex_row.get("swing_cap_price"), 4) if ex_row else None,
                "swing_runner_target": _clean_float(ex_row.get("swing_runner_target"), 4) if ex_row else None,
                "exit_policy": _clean_str(ex_row.get("exit_policy")) if ex_row else None,
                "exit_action": exit_action,
                "exit_label": _clean_str(ex_row.get("exit_label")) if ex_row else None,
                "p4_swing_action": _clean_str(ex_row.get("p4_swing_action")) if ex_row else None,
                "p4_swing_r25": p4_r25,
                "p3_runner_r25": p3_r25,
                "is_runner": runner_cap_mult is not None,
                "runner_cap_mult": runner_cap_mult,
                "runner_cap_price": runner_cap_price,
                **ladder,
                "touch_slip_r": touch_slip_r,
                "close_le_stop": close_le_stop,
                "clean_live_entry": clean_live,
                "exit_plan_r": _clean_float(ex_row.get("plan_r_t1"), 3) if ex_row else None,
                "exit_live_r": p4_r25,
                "plan_r_fixed_100": _clean_float(ex_row.get("plan_r_t1"), 3) if ex_row else None,
                "live_r_fixed_100": p4_r25,
            }
        )
    _cache["testing_v2"] = (stamp, grouped)
    return grouped


def job2_scores_for_symbol(symbol: str, source: str = "auto") -> tuple[str, list[dict[str, Any]]]:
    """Return `(resolved_source, rows)` for one symbol."""
    sym = symbol.upper().strip()
    resolved = resolve_source(source)
    grouped = _load_testing_v2() if resolved == "testing_v2" else _load_v1()
    return resolved, list(grouped.get(sym, []))
