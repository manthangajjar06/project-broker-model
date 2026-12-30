"""Canonical paths, `sys.path` wiring, composite keys, and frozen Run #6 baselines.

Single source of truth for the isolated inter-model communication workspace
(`RL/Model/inter model communication/`). Works unchanged on both local Windows
and Google Colab (override `RL_ROOT` or `IMC_DATA_DIR` via environment variables).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

IMC_DIR: Path = Path(__file__).resolve().parent
JOB1_V3_DIR: Path = IMC_DIR / "job 1" / "v3"
JOB2_DIR: Path = IMC_DIR / "job 2"
JOB2_DEPS_DIR: Path = JOB2_DIR / "deps"
FEEDBACK_DIR: Path = IMC_DIR / "feedback"
ARTIFACTS_DIR: Path = IMC_DIR / "artifacts"


def _resolve_rl_root() -> Path:
    """Locate the `RL` root containing `entry.py`, failing loudly if missing."""
    env_root = os.environ.get("RL_ROOT")
    if env_root:
        candidate = Path(env_root).resolve()
        if not (candidate / "entry.py").is_file():
            raise FileNotFoundError(
                f"RL_ROOT environment variable '{env_root}' does not contain entry.py "
                f"(resolved path: {candidate})."
            )
        return candidate

    for parent in IMC_DIR.parents:
        if (parent / "entry.py").is_file():
            return parent

    raise FileNotFoundError(
        f"Could not locate RL_ROOT containing entry.py by walking parents of {IMC_DIR}. "
        "Set the RL_ROOT environment variable explicitly."
    )


RL_ROOT: Path = _resolve_rl_root()
DATA_DIR: Path = Path(os.environ.get("IMC_DATA_DIR", str(RL_ROOT / "data")))

COMPOSITE_KEY_COLS: list[str] = ["symbol", "decided_at", "zone_start", "zone_end"]

# Frozen Run #6 (Job 2) benchmark constants (read-only reference targets)
JOB2_RUN6_OOF_BASELINE: dict[str, int | float] = {
    "n": 365,
    "exp_r_25bps": 0.170,
    "green_pct": 75.9,
    "pf_25bps": 1.68,
    "max_dd_r": 6.5,
    "pos_years": 5,
    "total_r_25bps": 62.05,
    "exp_r_010r": 0.108,
    "median_sl_pct": 7.18,
}

JOB2_RUN6_HOLDOUT_BASELINE: dict[str, int | float] = {
    "n": 185,
    "exp_r_25bps": 0.112,
    "total_r_25bps": 20.6,
    "green_pct": 75.7,
    "pf_25bps": 1.45,
    "max_dd_r": 4.5,
    "pos_years": 3,
    "excess_alpha_r": 0.186,
}


def ensure_sys_paths() -> tuple[str, ...]:
    """Idempotently place RL_ROOT, JOB2_DIR, JOB2_DEPS_DIR, and IMC_DIR at the front of `sys.path`.

    Ensures imports like `from Model.load import Bar, load_bars, csv_path`,
    `from anchors_sim import ...`, and `from v2_features import ...` always
    resolve cleanly regardless of extra directory nesting on Windows or Colab.
    """
    ordered = (str(RL_ROOT), str(JOB2_DIR), str(JOB2_DEPS_DIR), str(IMC_DIR))
    for p in ordered:
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    return ordered


def resolve_csv_path(symbol: str, data_dir: Path | None = None) -> Path:
    """Resolve `NSE_{SYMBOL}_2hour.csv` path inside `data_dir` (defaults to `DATA_DIR`)."""
    sym = str(symbol).strip().upper()
    if sym.startswith("NSE_"):
        sym = sym[4:]
    if sym.endswith("_2HOUR.CSV"):
        sym = sym[:-10]
    elif sym.endswith("_2HOUR"):
        sym = sym[:-6]
    if not sym:
        raise ValueError(f"Invalid symbol for CSV resolution: {symbol!r}")
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    return base / f"NSE_{sym}_2hour.csv"
