"""Build self-contained V3 pre-2024 feature matrix strictly from v3/deps/ and RL/data.

Reads ONLY:
  - v3/deps/return_features_path.csv
  - v3/deps/return_bars.csv
  - v3/deps/dataset_labeled.csv
  - RL/data/NSE_*_2hour.csv

Writes:
  - v3/v3_features_pre2024.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEPS = HERE / "deps"
RL = HERE.parents[2]
sys.path.insert(0, str(RL))
sys.path.insert(0, str(DEPS))
sys.path.insert(0, str(HERE))

from Model.load import csv_path, load_bars  # noqa: E402
from v2_features import build_market_breadth, extract_return_row_features  # noqa: E402
from v3_features import BIRTH_V3_EXTRA, build_htf_market_breadth, extract_v3_extra_features  # noqa: E402

BASE_PATH = DEPS / "return_features_path.csv"
BARS_PATH = DEPS / "return_bars.csv"
DATASET_PATH = DEPS / "dataset_labeled.csv"
OUT_PATH = HERE / "v3_features_pre2024.csv"

CUTOFF = pd.Timestamp("2024-01-01")
KEYS = ["symbol", "decided_at", "zone_start", "zone_end"]
BIRTH_V2_EXTRA = ["p_accept", "ctx_41", "ctx_42", "ctx_44", "ctx_82", "ctx_83", "ctx_84"]


def main() -> None:
    base = pd.read_csv(BASE_PATH)
    base["decided_at"] = pd.to_datetime(base["decided_at"])
    base["return_close"] = pd.to_datetime(base["return_close"])
    base["y_bounce_any"] = base["y_bounce_any"].astype(int)
    if int(base["year"].max()) > 2023 or base["return_close"].max() >= CUTOFF:
        raise SystemExit("Refusing 2024+ rows in V3 pre-2024 build")

    bars_csv = pd.read_csv(BARS_PATH, usecols=KEYS + ["return_index"])
    bars_csv["decided_at"] = pd.to_datetime(bars_csv["decided_at"])
    bars_csv["return_index"] = pd.to_numeric(bars_csv["return_index"], errors="coerce")

    ds_cols = KEYS + ["resolved_at", *BIRTH_V2_EXTRA, *BIRTH_V3_EXTRA]
    ds = pd.read_csv(DATASET_PATH, usecols=ds_cols)
    ds["decided_at"] = pd.to_datetime(ds["decided_at"])
    ds["resolved_at"] = pd.to_datetime(ds["resolved_at"])

    merged = base.merge(bars_csv, on=KEYS, how="inner", validate="one_to_one")
    merged = merged.merge(ds, on=KEYS, how="inner", validate="one_to_one")
    if len(merged) != len(base):
        raise SystemExit(f"Merge row count mismatch: {len(merged)} vs {len(base)}")

    merged["same_bar"] = merged["resolved_at"].eq(merged["return_close"]).astype(int)

    print("Building 2h NIFTY-100 breadth map...", flush=True)
    breadth_2h = build_market_breadth()
    print(f"  2h breadth timestamps: {len(breadth_2h)}", flush=True)

    print("Building Daily & Weekly prior-day NIFTY-100 breadth map...", flush=True)
    breadth_htf = build_htf_market_breadth()
    print(f"  HTF breadth dates: {len(breadth_htf)}", flush=True)

    extra_rows = []
    symbols = sorted(merged["symbol"].astype(str).unique())
    for idx, symbol in enumerate(symbols, start=1):
        bars = load_bars(csv_path(symbol), use_cache=False)
        part = merged.loc[merged["symbol"] == symbol]
        if idx == 1 or idx % 20 == 0 or idx == len(symbols):
            print(f"  features {idx}/{len(symbols)} {symbol} ({len(part)} rows)", flush=True)
        for row in part.itertuples(index=False):
            z_clk = pd.Timestamp(row.decided_at).to_pydatetime()
            f_clk = pd.Timestamp(row.return_close).to_pydatetime()
            f_v2 = extract_return_row_features(
                bars=bars,
                zone_end=int(row.zone_end),
                fill_at=int(row.return_index),
                entry=float(row.entry),
                stop=float(row.stop),
                target=float(row.target),
                zone_clock=z_clk,
                fill_clock=f_clk,
                breadth_map=breadth_2h,
            )
            f_v3 = extract_v3_extra_features(
                bars=bars,
                zone_end=int(row.zone_end),
                fill_at=int(row.return_index),
                entry=float(row.entry),
                stop=float(row.stop),
                target=float(row.target),
                fill_clock=f_clk,
                htf_breadth_map=breadth_htf,
                v2_row_feats=f_v2,
            )
            comb = dict(f_v2)
            comb.update(f_v3)
            comb["symbol"] = symbol
            comb["decided_at"] = pd.Timestamp(row.decided_at)
            comb["zone_start"] = int(row.zone_start)
            comb["zone_end"] = int(row.zone_end)
            extra_rows.append(comb)

    extra_df = pd.DataFrame(extra_rows)
    out = merged.merge(extra_df, on=KEYS, how="inner", validate="one_to_one")
    if len(out) != len(merged):
        raise SystemExit("Extra feature merge mismatch")
    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH.name}: rows={len(out)}, cols={out.shape[1]}", flush=True)
    print("same_bar counts:", out["same_bar"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
