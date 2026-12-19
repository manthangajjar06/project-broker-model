"""Scores the chart shows for each saved zone.

The number is the return model's chance that the target is hit before the stop,
taken when price comes back to the zone. 2019–2023 uses the out-of-fold scores.
2024–2026 uses the one held-out test. frozen_candidate.txt stays on disk and is
not the chart score.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
V3_DIR = MODEL_DIR / "job 1" / "v3"
MODEL_VERSION = "v3"

OOF_PATH = V3_DIR / "v3_oof_scores.csv"
HOLDOUT_PATH = V3_DIR / "v3_holdout_scores.csv"
RETURN_MODEL_PATH = V3_DIR / "v3_config.json"
LOG_PATH = V3_DIR / "shadow_log.csv"
CUTOFF = 0.5550

_mtime_ns: tuple[int, int] | None = None
_by_symbol: dict[str, list[dict]] | None = None


def scores_for_symbol(symbol: str) -> list[dict]:
    """Return zone keys and the return model's P(bounce) for one symbol."""
    symbol = symbol.upper().strip()
    _ensure_loaded()
    assert _by_symbol is not None
    return list(_by_symbol.get(symbol, []))


def _write_log(rows: list[dict]) -> None:
    temporary = LOG_PATH.with_suffix(".csv.tmp")
    fields = [
        "symbol",
        "decided_at",
        "zone_start",
        "zone_end",
        "year",
        "outcome_label",
        "p_primary",
        "p_shadow",
        "primary_in_sample",
        "shadow_in_sample",
    ]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(LOG_PATH)


def _return_scores() -> pd.DataFrame:
    oof = pd.read_csv(OOF_PATH)
    holdout = pd.read_csv(HOLDOUT_PATH)
    oof["outcome_label"] = ""
    oof["p"] = oof["p_joint"].astype(float)
    holdout["p"] = holdout["p_joint"].astype(float)
    oof["tier"] = oof["tier"].astype(str)
    holdout["tier"] = holdout["tier"].astype(str)
    columns = ["symbol", "decided_at", "zone_start", "zone_end", "year", "outcome_label", "p", "taken", "tier"]
    both = pd.concat([oof[columns], holdout[columns]], ignore_index=True)
    both["symbol"] = both["symbol"].astype(str).str.upper()
    both["zone_start"] = both["zone_start"].astype(int)
    both["zone_end"] = both["zone_end"].astype(int)
    both["year"] = both["year"].astype(int)
    both["p"] = both["p"].astype(float)
    both["taken"] = both["taken"].astype(int)
    both["tier"] = both["tier"].astype(str)
    return both.drop_duplicates(["symbol", "zone_start", "zone_end"], keep="last")


def _ensure_loaded() -> None:
    global _mtime_ns, _by_symbol
    for path in (OOF_PATH, HOLDOUT_PATH, RETURN_MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Return model score file not found: {path}")

    stamp = (OOF_PATH.stat().st_mtime_ns, HOLDOUT_PATH.stat().st_mtime_ns)
    if _by_symbol is not None and _mtime_ns == stamp:
        return

    scores = _return_scores()
    grouped: dict[str, list[dict]] = {}
    logged: list[dict] = []
    for row in scores.itertuples(index=False):
        symbol = str(row.symbol)
        taken = int(row.taken) == 1
        tier = str(row.tier).strip()
        note = f"{tier} taken" if tier in ("A+", "STD") else ("taken" if taken else "skipped")
        grouped.setdefault(symbol, []).append(
            {
                "zone_start": int(row.zone_start),
                "zone_end": int(row.zone_end),
                "p_bounce": round(float(row.p), 6),
                "in_sample": False,
                "score_note": note,
            }
        )
        logged.append(
            {
                "symbol": symbol,
                "decided_at": pd.Timestamp(row.decided_at).isoformat(),
                "zone_start": int(row.zone_start),
                "zone_end": int(row.zone_end),
                "year": int(row.year),
                "outcome_label": str(row.outcome_label),
                "p_primary": round(float(row.p), 6),
                "p_shadow": "",
                "primary_in_sample": 0,
                "shadow_in_sample": 0,
            }
        )

    _write_log(logged)
    _mtime_ns = stamp
    _by_symbol = grouped
