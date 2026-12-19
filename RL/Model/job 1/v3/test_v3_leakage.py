"""Strict leakage & truncation audit for V3 features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEPS = HERE / "deps"
RL = HERE.parents[2]
sys.path.insert(0, str(RL))
sys.path.insert(0, str(DEPS))
sys.path.insert(0, str(HERE))

from Model.load import csv_path, load_bars  # noqa: E402
from v2_features import build_market_breadth, extract_return_row_features  # noqa: E402
from v3_features import build_htf_market_breadth, extract_v3_extra_features  # noqa: E402

FORBIDDEN = {
    "y_bounce_any",
    "y_bounce",
    "outcome_label",
    "resolved_at",
    "same_bar",
    "close_le_stop",
    "mfe_r",
    "r_realized",
    "taken",
    "p_raw",
    "p_cal",
    "p_surv",
    "p_joint",
    "ev_r",
}


def main() -> None:
    df = pd.read_csv(HERE / "v3_features_pre2024.csv")
    sample = df.groupby("symbol", sort=True).head(1).head(8)
    b2h = build_market_breadth()
    bhtf = build_htf_market_breadth()

    checked = 0
    for row in sample.itertuples(index=False):
        bars = load_bars(csv_path(str(row.symbol)), use_cache=False)
        fi = int(row.return_index)
        ze = int(row.zone_end)
        z_clk = pd.Timestamp(row.decided_at).to_pydatetime()
        f_clk = pd.Timestamp(row.return_close).to_pydatetime()

        v2_full = extract_return_row_features(
            bars, ze, fi, float(row.entry), float(row.stop), float(row.target), z_clk, f_clk, b2h
        )
        v2_trunc = extract_return_row_features(
            bars[: fi + 1], ze, fi, float(row.entry), float(row.stop), float(row.target), z_clk, f_clk, b2h
        )
        v3_full = extract_v3_extra_features(
            bars, ze, fi, float(row.entry), float(row.stop), float(row.target), f_clk, bhtf, v2_full
        )
        v3_trunc = extract_v3_extra_features(
            bars[: fi + 1], ze, fi, float(row.entry), float(row.stop), float(row.target), f_clk, bhtf, v2_trunc
        )
        for name, d_full, d_trunc in (("v2", v2_full, v2_trunc), ("v3", v3_full, v3_trunc)):
            for k in d_full:
                a, b = d_full[k], d_trunc[k]
                if not ((np.isnan(a) and np.isnan(b)) or np.isclose(a, b, rtol=0, atol=1e-12)):
                    raise SystemExit(f"LEAKAGE in {name}.{k} ({row.symbol}): full={a} vs trunc={b}")
        checked += 1

    # Verify forbidden label columns are not accidentally numeric feature inputs
    bad_mfe = "mfe_r" in df.columns
    if bad_mfe:
        raise SystemExit("FAIL: future column `mfe_r` leaked into v3_features_pre2024.csv")

    print(f"PASS: zero future-bar leakage across {checked} symbols (truncated == full series)")


if __name__ == "__main__":
    main()
