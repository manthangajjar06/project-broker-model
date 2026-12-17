"""Leakage and sanity checks for v2 feature extraction."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RL = HERE.parents[2]
sys.path.insert(0, str(RL))
sys.path.insert(0, str(HERE))

from Model.load import csv_path, load_bars  # noqa: E402
from v2_features import extract_return_row_features  # noqa: E402


def test_no_future_bar_leakage() -> None:
    """Mutating bars after `fill_at` must not change extracted features."""
    bars = load_bars(csv_path("ABB"), use_cache=False)
    pre = pd.read_csv(HERE / "v2_features_pre2024.csv")
    row = pre.loc[pre["symbol"] == "ABB"].iloc[0]
    fill_at = int(row["return_index"])
    zone_end = int(row["zone_end"])
    zone_clock = pd.Timestamp(row["decided_at"]).to_pydatetime()
    fill_clock = pd.Timestamp(row["return_close"]).to_pydatetime()

    breadth = {}
    f_full = extract_return_row_features(
        bars, zone_end, fill_at, float(row["entry"]), float(row["stop"]), float(row["target"]),
        zone_clock, fill_clock, breadth,
    )
    f_trunc = extract_return_row_features(
        bars[: fill_at + 1], zone_end, fill_at, float(row["entry"]), float(row["stop"]), float(row["target"]),
        zone_clock, fill_clock, breadth,
    )
    for k in f_full:
        v1, v2 = f_full[k], f_trunc[k]
        if v1 != v1 and v2 != v2:
            continue
        assert abs(v1 - v2) < 1e-12, f"Future leakage detected in {k}: {v1} != {v2}"
    print("PASS: zero future-bar leakage on truncated vs full series")


if __name__ == "__main__":
    test_no_future_bar_leakage()
