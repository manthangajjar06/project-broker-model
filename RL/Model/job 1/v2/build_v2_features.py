"""Build the 2018-2023 v2 feature matrix without touching 2024-2026 or testing/.

Reads:
  - testing/sub testing/return_features_path.csv (114 base + 13 day + 6 path cols)
  - testing/return_bars.csv (return_index)
  - testing/dataset_labeled.csv (resolved_at, p_accept, birth ctx_41/42/44/82/83/84)
  - RL/data/NSE_*_2hour.csv (footprint, TOD volume, approach, structure, NIFTY breadth)

Writes:
  - v2/v2_features_pre2024.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
JOB_DIR = HERE.parent
TESTING = JOB_DIR / "testing"
RL = JOB_DIR.parents[1]
sys.path.insert(0, str(RL))
sys.path.insert(0, str(HERE))

from Model.load import csv_path, load_bars  # noqa: E402
from v2_features import build_market_breadth, extract_return_row_features  # noqa: E402

BASE_PATH = TESTING / "sub testing" / "return_features_path.csv"
BARS_PATH = TESTING / "return_bars.csv"
DATASET_PATH = TESTING / "dataset_labeled.csv"
OUT_PATH = HERE / "v2_features_pre2024.csv"

CUTOFF = pd.Timestamp("2024-01-01")
KEYS = ["symbol", "decided_at", "zone_start", "zone_end"]
BIRTH_EXTRA = ["p_accept", "ctx_41", "ctx_42", "ctx_44", "ctx_82", "ctx_83", "ctx_84"]


def main() -> None:
    base = pd.read_csv(BASE_PATH)
    base["decided_at"] = pd.to_datetime(base["decided_at"])
    base["return_close"] = pd.to_datetime(base["return_close"])
    base["y_bounce_any"] = base["y_bounce_any"].astype(int)
    if int(base["year"].max()) > 2023 or base["return_close"].max() >= CUTOFF:
        raise SystemExit("Refusing 2024+ rows in pre-2024 build")

    bars_csv = pd.read_csv(BARS_PATH, usecols=KEYS + ["return_index"])
    bars_csv["decided_at"] = pd.to_datetime(bars_csv["decided_at"])
    bars_csv["return_index"] = pd.to_numeric(bars_csv["return_index"], errors="coerce")

    ds = pd.read_csv(DATASET_PATH, usecols=KEYS + ["resolved_at", *BIRTH_EXTRA])
    ds["decided_at"] = pd.to_datetime(ds["decided_at"])
    ds["resolved_at"] = pd.to_datetime(ds["resolved_at"])

    merged = base.merge(bars_csv, on=KEYS, how="inner", validate="one_to_one")
    merged = merged.merge(ds, on=KEYS, how="inner", validate="one_to_one")
    if len(merged) != len(base):
        raise SystemExit(f"Merge row count mismatch: {len(merged)} vs {len(base)}")

    merged["same_bar"] = merged["resolved_at"].eq(merged["return_close"]).astype(int)

    print("Building NIFTY 100 cross-sectional breadth map...", flush=True)
    breadth_map = build_market_breadth()
    print(f"Breadth timestamps: {len(breadth_map)}", flush=True)

    extra_rows = []
    symbols = sorted(merged["symbol"].astype(str).unique())
    for idx, symbol in enumerate(symbols, start=1):
        bars = load_bars(csv_path(symbol), use_cache=False)
        part = merged.loc[merged["symbol"] == symbol]
        print(f"  {idx}/{len(symbols)} {symbol} ({len(part)} rows)", flush=True)
        for row in part.itertuples(index=False):
            feats = extract_return_row_features(
                bars=bars,
                zone_end=int(row.zone_end),
                fill_at=int(row.return_index),
                entry=float(row.entry),
                stop=float(row.stop),
                target=float(row.target),
                zone_clock=pd.Timestamp(row.decided_at).to_pydatetime(),
                fill_clock=pd.Timestamp(row.return_close).to_pydatetime(),
                breadth_map=breadth_map,
            )
            feats["symbol"] = symbol
            feats["decided_at"] = pd.Timestamp(row.decided_at)
            feats["zone_start"] = int(row.zone_start)
            feats["zone_end"] = int(row.zone_end)
            extra_rows.append(feats)

    extra_df = pd.DataFrame(extra_rows)
    out = merged.merge(extra_df, on=KEYS, how="inner", validate="one_to_one")
    if len(out) != len(merged):
        raise SystemExit("Extra feature merge mismatch")
    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH.name}: rows={len(out)}, cols={out.shape[1]}", flush=True)
    print("same_bar counts:", out["same_bar"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
