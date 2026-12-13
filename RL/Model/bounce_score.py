"""Score saved dataset rows with the Job 1 LightGBM bounce model.

The chart calls this for one symbol. Features are the columns already stored
on the row, so the chance matches the model that was trained on Colab.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "job 1" / "output" / "bounce_model.txt"
DATASET_PATH = MODEL_DIR / "dataset.csv"

_booster: lgb.Booster | None = None
_mtime_ns: int | None = None
_by_symbol: dict[str, list[dict]] | None = None


def scores_for_symbol(symbol: str) -> list[dict]:
    """Return zone keys and P(bounce) for one symbol's saved rows."""
    symbol = symbol.upper().strip()
    _ensure_loaded()
    assert _by_symbol is not None
    return list(_by_symbol.get(symbol, []))


def _ensure_loaded() -> None:
    global _booster, _mtime_ns, _by_symbol
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Bounce model not found: {MODEL_PATH}")
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    mtime = DATASET_PATH.stat().st_mtime_ns
    if _by_symbol is not None and _mtime_ns == mtime and _booster is not None:
        return

    booster = _booster or lgb.Booster(model_file=str(MODEL_PATH))
    frame = pd.read_csv(DATASET_PATH)
    names = list(booster.feature_name())
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing {len(missing)} model features")

    probabilities = booster.predict(frame[names])
    grouped: dict[str, list[dict]] = {}
    symbols = frame["symbol"].astype(str).str.upper()
    starts = frame["zone_start"].astype(int)
    ends = frame["zone_end"].astype(int)
    for row_symbol, start, end, probability in zip(symbols, starts, ends, probabilities, strict=True):
        grouped.setdefault(str(row_symbol), []).append(
            {
                "zone_start": int(start),
                "zone_end": int(end),
                "p_bounce": round(float(probability), 6),
            }
        )

    _booster = booster
    _mtime_ns = mtime
    _by_symbol = grouped
