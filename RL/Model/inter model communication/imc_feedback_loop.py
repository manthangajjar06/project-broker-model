"""Step 5: Honest Live/Paper & Blind-Replay Human Feedback Loop.

Provides:
1. `create_blind_replay_snapshot`: strictly causal, SHA-256 hashed replay packet
   with zero future candles (`bars[: fill_index + 1]`).
2. `log_human_override`: append-only JSONL ledger with strict anti-hindsight
   validation rejecting any post-hoc outcome keys or missing pre-resolution metadata.
3. `grade_resolved_overrides`: dual-side zero-optimism Mode L1 grading using
   `imc_simulators.simulate_mode_l1_with_custom_stop` (`25 bps` and `0.10R` stress).
4. `retrain_with_human_feedback`: safe no-op below `min_verified`; otherwise
   strictly chronological L2-regularized residual logistic adjustment promoted
   only on genuine out-of-sample ExpR gain without win-rate degradation.
5. CLI `--self-test`: end-to-end verification on real pre-2024 `RELIANCE` bars.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Ensure local IMC imports work regardless of invocation cwd
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import (  # noqa: E402
    DECISION_FEATURE_COLS,
    Layer3Decision,
    OverrideRecord,
    assert_no_banned_features,
)
from imc_paths import (  # noqa: E402
    DATA_DIR,
    FEEDBACK_DIR,
    JOB2_DIR,
    ensure_sys_paths,
    resolve_csv_path,
)

ensure_sys_paths()

from Model.clock import known_clock  # noqa: E402
from Model.load import Bar, load_bars  # noqa: E402
from imc_simulators import (  # noqa: E402
    COST_BPS_ROUNDTRIP,
    COST_R_STRESS,
    SWING_DEFAULT_CAP_R,
    SWING_DEFAULT_LOCK_R,
    SWING_DEFAULT_TRAIL_R,
    SWING_MAX_HOLD_BARS,
    simulate_mode_l1_with_custom_stop,
)

# ---------------------------------------------------------------------------
# Constants & Anti-Hindsight Contracts
# ---------------------------------------------------------------------------

VALID_SOURCES: frozenset[str] = frozenset({"live_paper", "blind_replay"})
VALID_DECISIONS: frozenset[str] = frozenset({"TAKE", "SKIP"})

POST_HOC_OUTCOME_KEYS: frozenset[str] = frozenset(
    {
        "net_r",
        "r25",
        "r10",
        "delta_net_r",
        "y_win",
        "resolved_at",
        "outcome",
        "user_beat_model",
        # Extended graded/realized outcome guards
        "model_net_r_25bps",
        "user_net_r_25bps",
        "delta_net_r_25bps",
        "model_net_r_010r",
        "user_net_r_010r",
        "delta_net_r_010r",
        "net_r_25bps",
        "net_r_010r",
        "y_win_25bps",
        "graded_utc_ts",
    }
)

_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")

_TAKE_ALIASES: frozenset[str] = frozenset({"TAKE", "A+", "STD", "BUY", "LONG", "ACCEPT"})
_SKIP_ALIASES: frozenset[str] = frozenset({"SKIP", "PASS", "VETO", "NONE", "REJECT", "NO_TRADE"})

GRADED_COLUMNS: list[str] = [
    "source",
    "symbol",
    "cutoff_bar_index",
    "decision_clock",
    "clock_match",
    "snapshot_hash",
    "logged_utc_ts",
    "model_decision",
    "model_stop",
    "model_entry_price",
    "user_decision",
    "user_entry",
    "user_stop",
    "model_filled",
    "model_status",
    "model_exit_reason",
    "model_net_r_25bps",
    "model_net_r_010r",
    "model_resolve_index",
    "model_resolve_time",
    "user_filled",
    "user_status",
    "user_exit_reason",
    "user_live_entry",
    "user_net_r_25bps",
    "user_net_r_010r",
    "user_resolve_index",
    "user_resolve_time",
    "delta_net_r_25bps",
    "delta_net_r_010r",
    "user_beat_model",
    "reason",
    "graded_utc_ts",
]

DEFAULT_REPLAY_WINDOW_BARS = 200
NON_FILLED_ZERO_R_STATUSES: frozenset[str] = frozenset(
    {
        "skipped",
        "blocked_close_le_stop",
        "gapped_below_stop",
        "gapped_above_lock",
    }
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_symbol(symbol: Any) -> str:
    s = str(symbol).strip().upper() if symbol is not None else ""
    if s.startswith("NSE_"):
        s = s[4:]
    if s.endswith("_2HOUR.CSV"):
        s = s[:-10]
    elif s.endswith("_2HOUR"):
        s = s[:-6]
    return s


def _safe_clock_str(bar: Bar) -> str:
    clk = known_clock(bar)
    if clk is not None:
        return str(clk)
    return f"{bar.date} {bar.time}"


def _is_finite_real(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(fv))


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert Python/NumPy/Pandas/dataclass objects into strict JSON types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(x) for x in obj.tolist()]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    # Check pandas NA/NaT scalars safely
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def _canonical_json(obj: Any) -> str:
    return json.dumps(
        _to_json_safe(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _compute_snapshot_hash(
    serialized_bars: list[dict[str, Any]],
    zone_meta: dict[str, Any],
    cutoff_bar_index: int,
) -> str:
    canonical_payload = {
        "bars": serialized_bars,
        "zone_meta": zone_meta,
        "cutoff_bar_index": int(cutoff_bar_index),
    }
    digest = hashlib.sha256(_canonical_json(canonical_payload).encode("utf-8")).hexdigest()
    return digest


def _is_valid_sha256(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    return len(s) == 64 and all(ch in _HEX_CHARS for ch in s)


def _serialize_bar(bar: Bar, bar_index: int) -> dict[str, Any]:
    return _to_json_safe(
        {
            "bar_index": int(bar_index),
            "date": str(bar.date),
            "time": str(bar.time),
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(bar.volume),
            "ema_20": getattr(bar, "ema_20", None),
            "ema_50": getattr(bar, "ema_50", None),
            "delta": getattr(bar, "delta", None),
        }
    )


def _coerce_model_suggestion(model_decision: Layer3Decision | dict[str, Any] | Any) -> dict[str, Any]:
    if hasattr(model_decision, "to_dict") and callable(model_decision.to_dict):
        raw = model_decision.to_dict()
    elif dataclasses.is_dataclass(model_decision) and not isinstance(model_decision, type):
        raw = dataclasses.asdict(model_decision)
    elif isinstance(model_decision, dict):
        raw = dict(model_decision)
    else:
        raise TypeError(
            f"model_decision must be a Layer3Decision, dataclass, or dict; got {type(model_decision).__name__}"
        )
    return _to_json_safe(raw)


def _normalize_binary_action(raw_action: Any) -> str | None:
    if raw_action is None:
        return None
    s = str(raw_action).strip().upper()
    if s in _TAKE_ALIASES:
        return "TAKE"
    if s in _SKIP_ALIASES:
        return "SKIP"
    return None


def _extract_model_spec(rec: dict[str, Any]) -> tuple[str, float, float]:
    """Extract `(model_decision_take_or_skip, model_stop, model_entry)` from a ledger record."""
    ms = rec.get("model_suggestion")
    ms_dict = ms if isinstance(ms, dict) else {}

    raw_action = (
        rec.get("model_decision")
        if rec.get("model_decision") is not None
        else ms_dict.get("action", ms_dict.get("decision"))
    )
    action = _normalize_binary_action(raw_action)
    if action is None:
        action = "SKIP"

    raw_stop = rec.get("model_stop")
    if not _is_finite_real(raw_stop):
        raw_stop = ms_dict.get("stop_price")
    if not _is_finite_real(raw_stop):
        raw_stop = ms_dict.get("a5r_stop")
    model_stop = float(raw_stop) if _is_finite_real(raw_stop) else float("nan")

    raw_entry = rec.get("model_entry")
    if not _is_finite_real(raw_entry):
        raw_entry = ms_dict.get("live_entry_ref", ms_dict.get("entry_price", ms_dict.get("a5r_entry")))
    model_entry = float(raw_entry) if _is_finite_real(raw_entry) else float("nan")

    return action, model_stop, model_entry


def _check_no_post_hoc_keys(d: dict[str, Any], context: str) -> None:
    offending = sorted(k for k in d.keys() if str(k) in POST_HOC_OUTCOME_KEYS)
    if offending:
        raise ValueError(
            f"Anti-hindsight violation in {context}: forbidden post-hoc outcome key(s) present: {offending}"
        )


def _eval_side(
    bars: Sequence[Bar],
    fill_index: int,
    decision: str,
    stop_price: float,
    lock_r: float = SWING_DEFAULT_LOCK_R,
    trail_r: float = SWING_DEFAULT_TRAIL_R,
    cap_r: float = SWING_DEFAULT_CAP_R,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
    cost_bps: float = COST_BPS_ROUNDTRIP,
    cost_r_stress: float = COST_R_STRESS,
) -> dict[str, Any]:
    """Evaluate one side (`TAKE` or `SKIP`) honestly with zero-optimism Mode L1 simulation."""
    if decision == "SKIP":
        return {
            "filled": 0,
            "status": "skipped",
            "exit_reason": "skipped",
            "live_entry": np.nan,
            "net_r_25bps": 0.0,
            "net_r_010r": 0.0,
            "resolve_index": -1,
            "resolve_time": "",
        }

    if not math.isfinite(stop_price):
        return {
            "filled": 0,
            "status": "missing_stop",
            "exit_reason": "missing_stop",
            "live_entry": np.nan,
            "net_r_25bps": np.nan,
            "net_r_010r": np.nan,
            "resolve_index": -1,
            "resolve_time": "",
        }

    sim = simulate_mode_l1_with_custom_stop(
        bars=bars,
        fill_at=int(fill_index),
        a5r_stop=float(stop_price),
        stop_fn_or_price=float(stop_price),
        lock_r=float(lock_r),
        trail_r=float(trail_r),
        cap_r=float(cap_r),
        max_hold_bars=int(max_hold_bars),
        cost_bps=float(cost_bps),
        cost_r_stress=float(cost_r_stress),
    )

    status = str(sim["status"])
    filled = int(sim["filled"])
    if filled == 1:
        r25 = float(sim["net_r_25bps"])
        r10 = float(sim["net_r_010r"])
    elif status in NON_FILLED_ZERO_R_STATUSES:
        r25 = 0.0
        r10 = 0.0
    else:
        r25 = np.nan
        r10 = np.nan

    return {
        "filled": filled,
        "status": status,
        "exit_reason": str(sim["exit_reason"]),
        "live_entry": float(sim["live_entry"]) if _is_finite_real(sim["live_entry"]) else np.nan,
        "net_r_25bps": r25,
        "net_r_010r": r10,
        "resolve_index": int(sim["resolve_index"]),
        "resolve_time": str(sim["resolve_time"]),
    }


# ---------------------------------------------------------------------------
# 1. Blind Replay Snapshot Exporter
# ---------------------------------------------------------------------------


def create_blind_replay_snapshot(
    symbol: str,
    bars: Sequence[Bar],
    zone_meta: dict[str, Any],
    fill_index: int,
    model_decision: Layer3Decision | dict[str, Any],
    out_dir: Path | str = FEEDBACK_DIR / "snapshots",
    max_bars: int | None = DEFAULT_REPLAY_WINDOW_BARS,
) -> dict[str, Any]:
    """Create a strictly causal, SHA-256 hashed blind-replay JSON snapshot.

    Slices strictly `visible = bars[: fill_index + 1]` so zero future candles can
    ever enter the packet. Computes SHA-256 over the canonical JSON of
    `bars` + `zone_meta` + `cutoff_bar_index`.
    """
    sym = _normalize_symbol(symbol)
    if not sym:
        raise ValueError(f"Invalid empty symbol: {symbol!r}")
    if isinstance(fill_index, bool) or not isinstance(fill_index, (int, np.integer)):
        raise ValueError(f"fill_index must be an integer, got {fill_index!r}")
    cutoff_idx = int(fill_index)
    if cutoff_idx < 0 or cutoff_idx >= len(bars):
        raise ValueError(
            f"fill_index {cutoff_idx} out of bounds for bars of length {len(bars)}"
        )
    if not isinstance(zone_meta, dict):
        raise TypeError(f"zone_meta must be a dict, got {type(zone_meta).__name__}")
    _check_no_post_hoc_keys(zone_meta, "create_blind_replay_snapshot.zone_meta")

    # Strict causal slice — NEVER read bars[cutoff_idx + 1:]
    visible = bars[: cutoff_idx + 1]
    full_max_idx = len(visible) - 1
    assert full_max_idx == cutoff_idx, (
        f"Causal slice invariant violated: max_bar_index={full_max_idx} != fill_index={cutoff_idx}"
    )

    if max_bars is not None:
        if int(max_bars) <= 0:
            raise ValueError(f"max_bars must be positive or None, got {max_bars!r}")
        start_idx = max(0, len(visible) - int(max_bars))
    else:
        start_idx = 0

    serialized_bars = [
        _serialize_bar(visible[i], i) for i in range(start_idx, len(visible))
    ]
    clean_zone_meta = _to_json_safe(zone_meta)
    model_suggestion = _coerce_model_suggestion(model_decision)
    decision_clock = _safe_clock_str(visible[-1])
    snapshot_hash = _compute_snapshot_hash(serialized_bars, clean_zone_meta, cutoff_idx)

    payload: dict[str, Any] = {
        "symbol": sym,
        "zone_meta": clean_zone_meta,
        "cutoff_bar_index": cutoff_idx,
        "max_bar_index": full_max_idx,
        "window_start_bar_index": int(start_idx),
        "n_bars_in_snapshot": int(len(serialized_bars)),
        "decision_clock": decision_clock,
        "bars": serialized_bars,
        "model_suggestion": model_suggestion,
        "created_utc_ts": _utc_now_iso(),
        "snapshot_hash": snapshot_hash,
    }

    # Hard anti-leakage assertions
    assert payload["max_bar_index"] == cutoff_idx
    assert all(b["bar_index"] <= cutoff_idx for b in payload["bars"])
    assert len(payload["bars"]) > 0 and payload["bars"][-1]["bar_index"] == cutoff_idx

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    snap_filename = f"{sym}_{cutoff_idx}_{snapshot_hash[:12]}.json"
    snap_path = out_path_dir / snap_filename

    with snap_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=True, allow_nan=False)

    payload["snapshot_path"] = str(snap_path)
    return payload


def verify_blind_replay_snapshot(snapshot: dict[str, Any]) -> bool:
    """Recompute and verify SHA-256 hash and causal bar-index invariants of a snapshot."""
    cutoff_idx = int(snapshot["cutoff_bar_index"])
    if int(snapshot["max_bar_index"]) != cutoff_idx:
        return False
    bars_list = snapshot.get("bars", [])
    if not bars_list or not all(int(b["bar_index"]) <= cutoff_idx for b in bars_list):
        return False
    expected = _compute_snapshot_hash(bars_list, snapshot["zone_meta"], cutoff_idx)
    return expected == str(snapshot.get("snapshot_hash", ""))


# ---------------------------------------------------------------------------
# 2. Append-Only Anti-Hindsight Override Logger
# ---------------------------------------------------------------------------


def _validate_human_override_record(record: OverrideRecord | dict[str, Any]) -> dict[str, Any]:
    if isinstance(record, OverrideRecord):
        raw = record.to_dict()
    elif dataclasses.is_dataclass(record) and not isinstance(record, type):
        raw = dataclasses.asdict(record)
    elif isinstance(record, dict):
        raw = dict(record)
    else:
        raise TypeError(
            f"record must be OverrideRecord or dict, got {type(record).__name__}"
        )

    # Anti-hindsight rejection FIRST
    _check_no_post_hoc_keys(raw, "log_human_override")

    # Required pre-resolution fields
    source = str(raw.get("source", "")).strip()
    if source not in VALID_SOURCES:
        raise ValueError(
            f"Invalid or missing 'source': {raw.get('source')!r}. Must be one of {sorted(VALID_SOURCES)}."
        )

    symbol = _normalize_symbol(raw.get("symbol"))
    if not symbol:
        raise ValueError(f"Invalid or missing 'symbol': {raw.get('symbol')!r}")

    if "cutoff_bar_index" not in raw or raw["cutoff_bar_index"] is None:
        raise ValueError("Missing required pre-resolution field 'cutoff_bar_index'.")
    raw_cutoff = raw["cutoff_bar_index"]
    if isinstance(raw_cutoff, bool) or not isinstance(raw_cutoff, (int, np.integer)):
        raise ValueError(f"'cutoff_bar_index' must be an integer >= 0, got {raw_cutoff!r}")
    cutoff_bar_index = int(raw_cutoff)
    if cutoff_bar_index < 0:
        raise ValueError(f"'cutoff_bar_index' must be >= 0, got {cutoff_bar_index}")

    decision_clock = raw.get("decision_clock")
    if not isinstance(decision_clock, str) or not decision_clock.strip():
        raise ValueError("Missing or empty required pre-resolution field 'decision_clock'.")
    decision_clock = decision_clock.strip()

    logged_utc_ts = raw.get("logged_utc_ts")
    if not isinstance(logged_utc_ts, str) or not logged_utc_ts.strip():
        raise ValueError("Missing or empty required pre-resolution field 'logged_utc_ts'.")
    logged_utc_ts = logged_utc_ts.strip()

    snapshot_hash = raw.get("snapshot_hash")
    if not isinstance(snapshot_hash, str) or not snapshot_hash.strip():
        raise ValueError("Missing or empty required field 'snapshot_hash'.")
    snapshot_hash = snapshot_hash.strip().lower()
    if source == "blind_replay" and not _is_valid_sha256(snapshot_hash):
        raise ValueError(
            f"'blind_replay' requires a valid 64-character hex sha256 'snapshot_hash', got {raw.get('snapshot_hash')!r}"
        )

    raw_user_dec = raw.get("user_decision")
    if not isinstance(raw_user_dec, str) or raw_user_dec.strip().upper() not in VALID_DECISIONS:
        raise ValueError(
            f"Invalid or missing 'user_decision': {raw_user_dec!r}. Must be one of {sorted(VALID_DECISIONS)}."
        )
    user_decision = raw_user_dec.strip().upper()

    user_entry_val: float | None = None
    user_stop_val: float | None = None
    if user_decision == "TAKE":
        if not _is_finite_real(raw.get("user_entry")):
            raise ValueError(
                f"When user_decision=='TAKE', 'user_entry' must be finite; got {raw.get('user_entry')!r}"
            )
        if not _is_finite_real(raw.get("user_stop")):
            raise ValueError(
                f"When user_decision=='TAKE', 'user_stop' must be finite; got {raw.get('user_stop')!r}"
            )
        user_entry_val = float(raw["user_entry"])
        user_stop_val = float(raw["user_stop"])
        if not (user_stop_val < user_entry_val):
            raise ValueError(
                f"When user_decision=='TAKE', must have user_stop < user_entry; "
                f"got user_stop={user_stop_val}, user_entry={user_entry_val}"
            )
    else:
        if _is_finite_real(raw.get("user_entry")):
            user_entry_val = float(raw["user_entry"])
        if _is_finite_real(raw.get("user_stop")):
            user_stop_val = float(raw["user_stop"])

    clean = _to_json_safe(raw)
    clean["source"] = source
    clean["symbol"] = symbol
    clean["cutoff_bar_index"] = cutoff_bar_index
    clean["decision_clock"] = decision_clock
    clean["logged_utc_ts"] = logged_utc_ts
    clean["snapshot_hash"] = snapshot_hash
    clean["user_decision"] = user_decision
    clean["user_entry"] = user_entry_val
    clean["user_stop"] = user_stop_val
    return clean


def log_human_override(
    ledger_path: Path | str,
    record: OverrideRecord | dict[str, Any],
) -> dict[str, Any]:
    """Validate and append one human override record to an append-only JSONL ledger."""
    validated = _validate_human_override_record(record)
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(validated, sort_keys=True, ensure_ascii=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return validated


# ---------------------------------------------------------------------------
# 3. Zero-Optimism Dual-Side Override Grader
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}, got {type(obj).__name__}")
            records.append(obj)
    return records


def grade_resolved_overrides(
    ledger_path: Path | str,
    data_dir: Path | str = DATA_DIR,
    graded_csv_path: Path | str | None = None,
) -> pd.DataFrame:
    """Grade all resolved overrides in `ledger_path` using identical Mode L1 execution.

    Evaluates `model_suggestion` and `user_override` independently on their own SL
    prices via `simulate_mode_l1_with_custom_stop(lock_r=0.50, trail_r=0.75, cap_r=3.00)`.
    """
    records = _read_jsonl(Path(ledger_path))
    data_root = Path(data_dir)
    bars_cache: dict[str, list[Bar]] = {}
    graded_rows: list[dict[str, Any]] = []
    graded_ts = _utc_now_iso()

    for rec in records:
        sym = _normalize_symbol(rec.get("symbol"))
        if not sym or rec.get("cutoff_bar_index") is None:
            continue
        fill_idx = int(rec["cutoff_bar_index"])

        if sym not in bars_cache:
            csv_p = resolve_csv_path(sym, data_root)
            if not csv_p.is_file():
                continue
            bars_cache[sym] = list(load_bars(csv_p))

        bars = bars_cache[sym]
        if fill_idx < 0 or fill_idx + 1 >= len(bars):
            # Unresolved (no next bar open yet)
            continue

        bar_clock = _safe_clock_str(bars[fill_idx])
        rec_clock = str(rec.get("decision_clock", "")).strip()
        clock_match = 1 if bar_clock == rec_clock else 0

        model_action, model_stop, model_entry = _extract_model_spec(rec)
        user_action = str(rec.get("user_decision", "SKIP")).strip().upper()
        user_stop = float(rec["user_stop"]) if _is_finite_real(rec.get("user_stop")) else float("nan")
        user_entry = float(rec["user_entry"]) if _is_finite_real(rec.get("user_entry")) else float("nan")

        model_res = _eval_side(
            bars=bars,
            fill_index=fill_idx,
            decision=model_action,
            stop_price=model_stop,
            lock_r=SWING_DEFAULT_LOCK_R,
            trail_r=SWING_DEFAULT_TRAIL_R,
            cap_r=SWING_DEFAULT_CAP_R,
        )
        user_res = _eval_side(
            bars=bars,
            fill_index=fill_idx,
            decision=user_action,
            stop_price=user_stop,
            lock_r=SWING_DEFAULT_LOCK_R,
            trail_r=SWING_DEFAULT_TRAIL_R,
            cap_r=SWING_DEFAULT_CAP_R,
        )

        m25 = model_res["net_r_25bps"]
        u25 = user_res["net_r_25bps"]
        m10 = model_res["net_r_010r"]
        u10 = user_res["net_r_010r"]

        d25 = float(u25 - m25) if (np.isfinite(m25) and np.isfinite(u25)) else np.nan
        d10 = float(u10 - m10) if (np.isfinite(m10) and np.isfinite(u10)) else np.nan
        beat = int(d25 > 1e-6) if np.isfinite(d25) else np.nan

        graded_rows.append(
            {
                "source": str(rec.get("source", "")),
                "symbol": sym,
                "cutoff_bar_index": fill_idx,
                "decision_clock": rec_clock,
                "clock_match": clock_match,
                "snapshot_hash": str(rec.get("snapshot_hash", "")),
                "logged_utc_ts": str(rec.get("logged_utc_ts", "")),
                "model_decision": model_action,
                "model_stop": model_stop,
                "model_entry_price": model_entry,
                "user_decision": user_action,
                "user_entry": user_entry,
                "user_stop": user_stop,
                "model_filled": model_res["filled"],
                "model_status": model_res["status"],
                "model_exit_reason": model_res["exit_reason"],
                "model_net_r_25bps": m25,
                "model_net_r_010r": m10,
                "model_resolve_index": model_res["resolve_index"],
                "model_resolve_time": model_res["resolve_time"],
                "user_filled": user_res["filled"],
                "user_status": user_res["status"],
                "user_exit_reason": user_res["exit_reason"],
                "user_live_entry": user_res["live_entry"],
                "user_net_r_25bps": u25,
                "user_net_r_010r": u10,
                "user_resolve_index": user_res["resolve_index"],
                "user_resolve_time": user_res["resolve_time"],
                "delta_net_r_25bps": d25,
                "delta_net_r_010r": d10,
                "user_beat_model": beat,
                "reason": str(rec.get("reason", "")),
                "graded_utc_ts": graded_ts,
            }
        )

    df = pd.DataFrame(graded_rows, columns=GRADED_COLUMNS)
    if graded_csv_path is not None:
        out_csv = Path(graded_csv_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


# ---------------------------------------------------------------------------
# 4. Safe Residual Retraining Gate
# ---------------------------------------------------------------------------


def _win_rate(returns: np.ndarray) -> float:
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr > 0.0))


def _build_residual_features(
    verified_df: pd.DataFrame,
    base_bridge_df: pd.DataFrame | None,
) -> tuple[np.ndarray, list[str]]:
    """Build strictly causal pre-resolution feature matrix for residual adjustment."""
    work = verified_df.copy().reset_index(drop=True)
    feat_df = pd.DataFrame(index=work.index)

    feat_df["model_is_take"] = (work["model_decision"].astype(str).str.upper() == "TAKE").astype(float)
    feat_df["user_is_take"] = (work["user_decision"].astype(str).str.upper() == "TAKE").astype(float)
    feat_df["is_disagree"] = (feat_df["model_is_take"] != feat_df["user_is_take"]).astype(float)

    if "model_stop" in work.columns and "user_stop" in work.columns and "model_entry_price" in work.columns:
        ms = pd.to_numeric(work["model_stop"], errors="coerce")
        us = pd.to_numeric(work["user_stop"], errors="coerce")
        me = pd.to_numeric(work["model_entry_price"], errors="coerce")
        denom = me.where(me.abs() > 1e-6, np.nan)
        feat_df["stop_diff_pct"] = ((us - ms) / denom).fillna(0.0)

    if base_bridge_df is not None and len(base_bridge_df) > 0:
        bridge_cols = [c for c in DECISION_FEATURE_COLS if c in base_bridge_df.columns]
        if bridge_cols:
            assert_no_banned_features(bridge_cols, "retrain_with_human_feedback")
            join_key: list[str] | None = None
            left_df = work
            right_df = base_bridge_df.copy()

            if "cutoff_bar_index" in right_df.columns and "symbol" in right_df.columns:
                join_key = ["symbol", "cutoff_bar_index"]
                right_df["symbol"] = right_df["symbol"].map(_normalize_symbol)
                right_df["cutoff_bar_index"] = pd.to_numeric(right_df["cutoff_bar_index"], errors="coerce")
            elif "fill_index" in right_df.columns and "symbol" in right_df.columns:
                right_df = right_df.rename(columns={"fill_index": "cutoff_bar_index"})
                join_key = ["symbol", "cutoff_bar_index"]
                right_df["symbol"] = right_df["symbol"].map(_normalize_symbol)
                right_df["cutoff_bar_index"] = pd.to_numeric(right_df["cutoff_bar_index"], errors="coerce")

            if join_key is not None:
                right_sub = right_df[join_key + bridge_cols].drop_duplicates(subset=join_key, keep="last")
                merged = left_df[join_key].merge(right_sub, on=join_key, how="left")
                for c in bridge_cols:
                    feat_df[c] = pd.to_numeric(merged[c], errors="coerce")

    feat_names = list(feat_df.columns)
    assert_no_banned_features(feat_names, "retrain_with_human_feedback.feat_names")
    X = feat_df.to_numpy(dtype=float)
    return X, feat_names


def retrain_with_human_feedback(
    base_bridge_df: pd.DataFrame | None,
    graded_df: pd.DataFrame | None,
    output_bundle_dir: Path | str | None = None,
    min_verified: int = 30,
) -> dict[str, Any]:
    """Fit a gated L2 residual logistic adjustment when enough verified overrides exist.

    Returns a safe no-op dict without modifying any bundle whenever `n_verified < min_verified`.
    """
    if graded_df is None or len(graded_df) == 0 or "delta_net_r_25bps" not in graded_df.columns:
        return {
            "status": "noop_insufficient_verified",
            "n_verified": 0,
            "min_verified": int(min_verified),
            "promoted": False,
        }

    work = graded_df.copy()
    d25 = pd.to_numeric(work["delta_net_r_25bps"], errors="coerce")
    m25 = (
        pd.to_numeric(work["model_net_r_25bps"], errors="coerce")
        if "model_net_r_25bps" in work.columns
        else pd.Series(np.nan, index=work.index)
    )
    u25 = (
        pd.to_numeric(work["user_net_r_25bps"], errors="coerce")
        if "user_net_r_25bps" in work.columns
        else pd.Series(np.nan, index=work.index)
    )
    user_dec = (
        work["user_decision"].astype(str).str.strip().str.upper()
        if "user_decision" in work.columns
        else pd.Series("", index=work.index)
    )

    valid_mask = (
        np.isfinite(d25.to_numpy(dtype=float))
        & user_dec.isin(VALID_DECISIONS).to_numpy()
    )
    if "model_net_r_25bps" in work.columns and "user_net_r_25bps" in work.columns:
        valid_mask &= np.isfinite(m25.to_numpy(dtype=float)) & np.isfinite(u25.to_numpy(dtype=float))

    verified = work.loc[valid_mask].copy()
    n_verified = int(len(verified))

    if n_verified < int(min_verified):
        return {
            "status": "noop_insufficient_verified",
            "n_verified": n_verified,
            "min_verified": int(min_verified),
            "promoted": False,
        }

    # Strictly chronological sort before 70/30 walk-forward split
    sort_cols = [c for c in ("decision_clock", "cutoff_bar_index", "logged_utc_ts") if c in verified.columns]
    if sort_cols:
        verified = verified.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
    else:
        verified = verified.reset_index(drop=True)

    split_idx = int(math.floor(0.70 * n_verified))
    split_idx = max(1, min(split_idx, n_verified - 1))

    X_raw, feat_names = _build_residual_features(verified, base_bridge_df)
    y_all = (pd.to_numeric(verified["delta_net_r_25bps"], errors="coerce").to_numpy(dtype=float) > 1e-6).astype(int)
    model_r_all = pd.to_numeric(verified["model_net_r_25bps"], errors="coerce").to_numpy(dtype=float)
    user_r_all = pd.to_numeric(verified["user_net_r_25bps"], errors="coerce").to_numpy(dtype=float)

    X_tr, X_va = X_raw[:split_idx], X_raw[split_idx:]
    y_tr = y_all[:split_idx]
    model_r_va = model_r_all[split_idx:]
    user_r_va = user_r_all[split_idx:]

    # Train-only imputation & standardization (zero validation leakage)
    col_medians = np.where(np.all(~np.isfinite(X_tr), axis=0), 0.0, np.nanmedian(X_tr, axis=0))
    X_tr_imp = np.where(np.isfinite(X_tr), X_tr, col_medians)
    X_va_imp = np.where(np.isfinite(X_va), X_va, col_medians)

    means = X_tr_imp.mean(axis=0)
    stds = X_tr_imp.std(axis=0)
    safe_stds = np.where(stds > 1e-8, stds, 1.0)
    X_tr_s = (X_tr_imp - means) / safe_stds
    X_va_s = (X_va_imp - means) / safe_stds

    base_exp_r = float(np.mean(model_r_va))
    base_wr = _win_rate(model_r_va)

    if len(np.unique(y_tr)) < 2:
        return {
            "status": "rejected_no_oof_gain",
            "reason": "single_class_in_train_split",
            "n_verified": n_verified,
            "n_train": int(split_idx),
            "n_val": int(n_verified - split_idx),
            "base_val_exp_r": base_exp_r,
            "base_val_win_rate": base_wr,
            "cand_val_exp_r": base_exp_r,
            "cand_val_win_rate": base_wr,
            "promoted": False,
        }

    clf = LogisticRegression(C=0.5, max_iter=500, random_state=42)
    clf.fit(X_tr_s, y_tr)
    p_prefer_user = clf.predict_proba(X_va_s)[:, 1]
    use_user = p_prefer_user >= 0.50

    cand_r_va = np.where(use_user, user_r_va, model_r_va)
    cand_exp_r = float(np.mean(cand_r_va))
    cand_wr = _win_rate(cand_r_va)

    beats_base = (cand_exp_r > base_exp_r + 1e-9) and (cand_wr >= base_wr - 1e-9)

    result: dict[str, Any] = {
        "status": "promoted" if beats_base else "rejected_no_oof_gain",
        "n_verified": n_verified,
        "min_verified": int(min_verified),
        "n_train": int(split_idx),
        "n_val": int(n_verified - split_idx),
        "base_val_exp_r": base_exp_r,
        "base_val_win_rate": base_wr,
        "cand_val_exp_r": cand_exp_r,
        "cand_val_win_rate": cand_wr,
        "delta_val_exp_r": float(cand_exp_r - base_exp_r),
        "delta_val_win_rate": float(cand_wr - base_wr),
        "val_override_rate": float(np.mean(use_user)),
        "promoted": bool(beats_base),
    }

    if beats_base and output_bundle_dir is not None:
        out_dir = Path(output_bundle_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = out_dir / "human_feedback_adjustment.json"
        bundle = {
            "model_type": "l2_residual_logistic_adjustment",
            "threshold": 0.50,
            "c_reg": 0.5,
            "feature_names": feat_names,
            "impute_medians": _to_json_safe(col_medians),
            "scaler_means": _to_json_safe(means),
            "scaler_stds": _to_json_safe(safe_stds),
            "coefficients": _to_json_safe(clf.coef_[0]),
            "intercept": float(clf.intercept_[0]),
            "metrics": _to_json_safe(result),
            "promoted_utc_ts": _utc_now_iso(),
        }
        with bundle_path.open("w", encoding="utf-8") as fh:
            json.dump(bundle, fh, indent=2, ensure_ascii=True, allow_nan=False)
        result["bundle_path"] = str(bundle_path)

    return result


# ---------------------------------------------------------------------------
# 5. CLI Self-Test
# ---------------------------------------------------------------------------


def _run_self_test() -> int:
    print("=== Running imc_feedback_loop.py --self-test ===")
    oof_path = JOB2_DIR / "causal_bounce_oof_scores.csv"
    if not oof_path.is_file():
        raise FileNotFoundError(f"Missing reference OOF file: {oof_path}")

    oof_df = pd.read_csv(oof_path)
    candidates = oof_df[
        (oof_df["symbol"].astype(str).str.upper() == "RELIANCE")
        & (oof_df["decided_at"].astype(str).str.startswith("2021"))
        & (pd.to_numeric(oof_df["swing_p4_filled"], errors="coerce") == 1)
    ].copy()
    if candidates.empty:
        raise RuntimeError("No filled 2021 RELIANCE zones found in causal_bounce_oof_scores.csv")

    taken_cands = candidates[pd.to_numeric(candidates["cb_taken"], errors="coerce") == 1]
    row = taken_cands.iloc[0] if len(taken_cands) > 0 else candidates.iloc[0]

    symbol = _normalize_symbol(row["symbol"])
    fill_index = int(row["fill_index"])
    a5r_entry = float(row["a5r_entry"])
    a5r_stop = float(row["a5r_stop"])
    swing_stop = float(row["swing_stop"])
    swing_live_entry = float(row["swing_live_entry"])
    ref_net_r_25 = float(row["swing_p4_net_r_25bps"])
    ref_net_r_10 = float(row["swing_p4_net_r_010r"])

    bars = list(load_bars(resolve_csv_path(symbol, DATA_DIR)))
    assert 0 <= fill_index < len(bars), f"Invalid fill_index={fill_index} for {len(bars)} bars"

    zone_meta = {
        "symbol": symbol,
        "decided_at": str(row["decided_at"]),
        "zone_start": int(row["zone_start"]),
        "zone_end": int(row["zone_end"]),
        "true_zone_low": float(row["true_zone_low"]),
        "a5r_entry": a5r_entry,
        "a5r_stop": a5r_stop,
        "fill_datr": float(row["fill_datr"]),
    }

    model_decision = Layer3Decision(
        symbol=symbol,
        decided_at=str(row["decided_at"]),
        zone_start=int(row["zone_start"]),
        zone_end=int(row["zone_end"]),
        action=str(row["cb_tier"]) if pd.notna(row["cb_tier"]) else "A+",
        entry_mode=str(row.get("a5r_entry_mode", "uoc_high")),
        sl_candidate="baseline_25_datr",
        sl_tier="WIDE",
        stop_price=swing_stop,
        live_entry_ref=swing_live_entry,
        decision_score=float(row["cb_swing_p4_p"]) if pd.notna(row.get("cb_swing_p4_p")) else float("nan"),
        override_applied=False,
        reason="job2_run6_selftest_reference",
    )

    tmp_dir = FEEDBACK_DIR / "_selftest_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1) Blind replay snapshot
        snap = create_blind_replay_snapshot(
            symbol=symbol,
            bars=bars,
            zone_meta=zone_meta,
            fill_index=fill_index,
            model_decision=model_decision,
            out_dir=tmp_dir / "snapshots",
        )
        assert snap["max_bar_index"] == fill_index
        assert all(b["bar_index"] <= fill_index for b in snap["bars"])
        assert _is_valid_sha256(snap["snapshot_hash"])
        assert verify_blind_replay_snapshot(snap)
        snap_file = Path(snap["snapshot_path"])
        assert snap_file.is_file()

        # Reload from disk and verify round-trip SHA-256
        reloaded = json.loads(snap_file.read_text(encoding="utf-8"))
        assert verify_blind_replay_snapshot(reloaded)

        # Save one clean sample snapshot for user visual inspection
        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        sample_path = FEEDBACK_DIR / "sample_blind_replay_snapshot.json"
        shutil.copyfile(snap_file, sample_path)
        print(
            f"[PASS 1/5] create_blind_replay_snapshot: {symbol}@{fill_index} "
            f"clock={snap['decision_clock']} sha256={snap['snapshot_hash'][:16]}... "
            f"(saved sample to {sample_path.name})"
        )

        # 2) Valid human overrides (blind_replay + live_paper)
        ledger_path = tmp_dir / "overrides.jsonl"
        now_ts = _utc_now_iso()
        # Blind replay: human TAKES with a tighter stop (midpoint between swing_stop and a5r_stop)
        user_tight_stop = round(0.5 * (swing_stop + a5r_stop), 2)
        user_entry_ref = float(bars[fill_index].close)
        rec_replay = log_human_override(
            ledger_path,
            {
                "source": "blind_replay",
                "symbol": symbol,
                "cutoff_bar_index": fill_index,
                "decision_clock": snap["decision_clock"],
                "logged_utc_ts": now_ts,
                "snapshot_hash": snap["snapshot_hash"],
                "user_decision": "TAKE",
                "user_entry": user_entry_ref,
                "user_stop": user_tight_stop,
                "model_suggestion": snap["model_suggestion"],
                "reason": "selftest_tighter_stop_take",
            },
        )
        # Live paper: human SKIPS
        rec_paper = log_human_override(
            ledger_path,
            {
                "source": "live_paper",
                "symbol": symbol,
                "cutoff_bar_index": fill_index,
                "decision_clock": snap["decision_clock"],
                "logged_utc_ts": now_ts,
                "snapshot_hash": "live_paper_no_snapshot",
                "user_decision": "SKIP",
                "model_suggestion": snap["model_suggestion"],
                "reason": "selftest_skip_override",
            },
        )
        lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2
        assert rec_replay["user_decision"] == "TAKE"
        assert rec_paper["user_decision"] == "SKIP"
        print("[PASS 2/5] log_human_override: logged valid blind_replay TAKE and live_paper SKIP")

        # 3) Anti-hindsight & validation rejections
        bad_cases: list[tuple[str, dict[str, Any]]] = [
            (
                "post_hoc_net_r",
                {
                    "source": "blind_replay",
                    "symbol": symbol,
                    "cutoff_bar_index": fill_index,
                    "decision_clock": snap["decision_clock"],
                    "logged_utc_ts": now_ts,
                    "snapshot_hash": snap["snapshot_hash"],
                    "user_decision": "SKIP",
                    "net_r": 1.25,
                },
            ),
            (
                "post_hoc_user_beat_model",
                {
                    "source": "live_paper",
                    "symbol": symbol,
                    "cutoff_bar_index": fill_index,
                    "decision_clock": snap["decision_clock"],
                    "logged_utc_ts": now_ts,
                    "snapshot_hash": "abc",
                    "user_decision": "SKIP",
                    "user_beat_model": 1,
                },
            ),
            (
                "missing_logged_utc_ts",
                {
                    "source": "live_paper",
                    "symbol": symbol,
                    "cutoff_bar_index": fill_index,
                    "decision_clock": snap["decision_clock"],
                    "snapshot_hash": "abc",
                    "user_decision": "SKIP",
                },
            ),
            (
                "invalid_blind_replay_hash",
                {
                    "source": "blind_replay",
                    "symbol": symbol,
                    "cutoff_bar_index": fill_index,
                    "decision_clock": snap["decision_clock"],
                    "logged_utc_ts": now_ts,
                    "snapshot_hash": "not_a_sha256",
                    "user_decision": "SKIP",
                },
            ),
            (
                "invalid_stop_ge_entry",
                {
                    "source": "live_paper",
                    "symbol": symbol,
                    "cutoff_bar_index": fill_index,
                    "decision_clock": snap["decision_clock"],
                    "logged_utc_ts": now_ts,
                    "snapshot_hash": "abc",
                    "user_decision": "TAKE",
                    "user_entry": 100.0,
                    "user_stop": 101.0,
                },
            ),
        ]
        for label, bad_rec in bad_cases:
            try:
                log_human_override(ledger_path, bad_rec)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for invalid override case '{label}'")
        # Confirm ledger stayed untouched at 2 lines
        assert len([ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) == 2
        print(f"[PASS 3/5] Anti-hindsight rejection: all {len(bad_cases)} invalid records raised ValueError")

        # 4) Grade resolved overrides & verify exact simulator parity
        graded_csv = tmp_dir / "graded.csv"
        graded_df = grade_resolved_overrides(
            ledger_path=ledger_path,
            data_dir=DATA_DIR,
            graded_csv_path=graded_csv,
        )
        assert graded_csv.is_file()
        assert len(graded_df) == 2

        direct_model = simulate_mode_l1_with_custom_stop(
            bars=bars,
            fill_at=fill_index,
            a5r_stop=swing_stop,
            stop_fn_or_price=swing_stop,
            lock_r=SWING_DEFAULT_LOCK_R,
            trail_r=SWING_DEFAULT_TRAIL_R,
            cap_r=SWING_DEFAULT_CAP_R,
        )
        direct_user = simulate_mode_l1_with_custom_stop(
            bars=bars,
            fill_at=fill_index,
            a5r_stop=user_tight_stop,
            stop_fn_or_price=user_tight_stop,
            lock_r=SWING_DEFAULT_LOCK_R,
            trail_r=SWING_DEFAULT_TRAIL_R,
            cap_r=SWING_DEFAULT_CAP_R,
        )

        g0 = graded_df.iloc[0]  # blind_replay TAKE
        g1 = graded_df.iloc[1]  # live_paper SKIP
        assert int(g0["clock_match"]) == 1
        assert abs(float(g0["model_net_r_25bps"]) - float(direct_model["net_r_25bps"])) < 1e-12
        assert abs(float(g0["model_net_r_010r"]) - float(direct_model["net_r_010r"])) < 1e-12
        assert abs(float(g0["user_net_r_25bps"]) - float(direct_user["net_r_25bps"])) < 1e-12
        assert abs(float(g0["user_net_r_010r"]) - float(direct_user["net_r_010r"])) < 1e-12
        assert abs(float(g0["delta_net_r_25bps"]) - (float(g0["user_net_r_25bps"]) - float(g0["model_net_r_25bps"]))) < 1e-12
        assert int(g0["user_beat_model"]) == (1 if float(g0["delta_net_r_25bps"]) > 1e-6 else 0)

        # Verify SKIP side = 0.0 realized net R
        assert int(g1["user_filled"]) == 0
        assert str(g1["user_status"]) == "skipped"
        assert float(g1["user_net_r_25bps"]) == 0.0
        assert float(g1["user_net_r_010r"]) == 0.0
        assert abs(float(g1["delta_net_r_25bps"]) - (0.0 - float(g1["model_net_r_25bps"]))) < 1e-12

        # Check parity against Job 2 OOF reference (informative tolerance check)
        oof_diff_25 = abs(float(g0["model_net_r_25bps"]) - ref_net_r_25)
        oof_diff_10 = abs(float(g0["model_net_r_010r"]) - ref_net_r_10)
        assert oof_diff_25 < 1e-4, f"OOF parity mismatch 25bps: {oof_diff_25}"
        assert oof_diff_10 < 1e-4, f"OOF parity mismatch 010r: {oof_diff_10}"
        print(
            f"[PASS 4/5] grade_resolved_overrides: "
            f"model_r25={g0['model_net_r_25bps']:.4f} (oof={ref_net_r_25:.4f}, diff={oof_diff_25:.2e}), "
            f"user_take_r25={g0['user_net_r_25bps']:.4f} (delta={g0['delta_net_r_25bps']:+.4f}), "
            f"user_skip_r25={g1['user_net_r_25bps']:.4f} (delta={g1['delta_net_r_25bps']:+.4f})"
        )

        # 5) Retrain gate safe no-op with n < 30
        bundle_dir = tmp_dir / "candidate_bundle"
        retrain_res = retrain_with_human_feedback(
            base_bridge_df=None,
            graded_df=graded_df,
            output_bundle_dir=bundle_dir,
            min_verified=30,
        )
        assert retrain_res == {
            "status": "noop_insufficient_verified",
            "n_verified": 2,
            "min_verified": 30,
            "promoted": False,
        }
        assert not bundle_dir.exists()
        print(f"[PASS 5/5] retrain_with_human_feedback: safe no-op ({retrain_res})")
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    print("=== ALL SELF-TESTS PASSED ===")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="IMC Step 5: Honest Live/Paper & Blind-Replay Human Feedback Loop."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end verification on real pre-2024 RELIANCE bars.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
