"""Features knowable at the return-bar close. Writes a new file.

Reads dataset_v2.csv and return_bars.csv. Does not write either one.
Does not read a bar after the return close, and does not use a 2024 return.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RL = HERE.parents[3]
sys.path.insert(0, str(RL))

from Model.bounce_features import htf_summary  # noqa: E402
from Model.clock import known_clock  # noqa: E402
from Model.htf_encode import encode_htf, htf_feature_names  # noqa: E402
from Model.load import csv_path, load_bars  # noqa: E402

SOURCE = HERE / "dataset_v2.csv"
RETURNS = HERE / "return_bars.csv"
OUT = HERE / "return_features.csv"
CONFIG = HERE / "frozen_config.json"
CUTOFF = pd.Timestamp("2024-01-01")
FILLED = {"win", "loss", "premature_entry"}
# Zone drawing only. Departure-candle ema and the birth plan distances stay out.
ZONE_CTX = [f"ctx_{i}" for i in list(range(0, 31)) + list(range(32, 41)) + [43] + list(range(54, 64))]
PRIOR_WINS = 4.5
PRIOR_COUNT = 10
HTF_NAMES = list(htf_feature_names())


def _touch(bar, entry: float, stop: float, target: float, bars_since: int) -> dict:
    atr = bar.atr_14
    usable = atr is not None and atr == atr and atr > 0
    average = bar.avg_volume_14d
    return {
        "bars_since_zone": bars_since,
        "touch_body_pct": bar.body_pct,
        "touch_upper_wick_pct": bar.upper_wick_pct,
        "touch_lower_wick_pct": bar.lower_wick_pct,
        "touch_volume_over_avg": (bar.volume / average) if average not in (None, 0) else np.nan,
        "touch_close_ema_atr": ((bar.close - bar.ema_20) / atr) if usable and bar.ema_20 is not None else np.nan,
        "touch_entry_gap_atr": ((entry - bar.close) / atr) if usable else np.nan,
        "touch_risk_atr": ((entry - stop) / atr) if usable else np.nan,
        "touch_reward_atr": ((target - entry) / atr) if usable else np.nan,
    }


def _history(frame: pd.DataFrame) -> pd.DataFrame:
    left = pd.DataFrame(
        {
            "symbol": frame["symbol"].to_numpy(),
            "return_close": pd.to_datetime(frame["return_close"]),
            "row_id": np.arange(len(frame)),
        }
    )
    resolved = pd.DataFrame(
        {
            "symbol": frame["symbol"].to_numpy(),
            "resolved_at": pd.to_datetime(frame["resolved_at"]),
            "y_bounce_any": frame["y_bounce_any"].to_numpy(dtype=float),
        }
    )
    resolved = resolved.dropna(subset=["resolved_at"])
    resolved = resolved.loc[resolved["resolved_at"] < CUTOFF]
    resolved = resolved.sort_values(["symbol", "resolved_at"], kind="mergesort")
    resolved["cum_wins"] = resolved.groupby("symbol", sort=False)["y_bounce_any"].cumsum()
    resolved["cum_n"] = resolved.groupby("symbol", sort=False).cumcount() + 1
    merged = pd.merge_asof(
        left.sort_values(["return_close", "symbol"], kind="mergesort"),
        resolved.sort_values(["resolved_at", "symbol"], kind="mergesort"),
        left_on="return_close",
        right_on="resolved_at",
        by="symbol",
        allow_exact_matches=False,
    ).sort_values("row_id")
    count = merged["cum_n"].fillna(0.0).to_numpy()
    wins = merged["cum_wins"].fillna(0.0).to_numpy()
    return pd.DataFrame(
        {
            "sym_winrate": (wins + PRIOR_WINS) / (count + PRIOR_COUNT),
            "sym_n": count,
        }
    )


def main() -> None:
    frozen = json.loads(CONFIG.read_text(encoding="utf-8"))
    frozen_ctx = [name for name in frozen["features"] if name.startswith("ctx_")]
    missing = [name for name in ZONE_CTX if name not in frozen_ctx]
    if missing:
        raise SystemExit(f"zone columns are not in the frozen list: {missing}")

    returns = pd.read_csv(RETURNS)
    returns["decided_at"] = pd.to_datetime(returns["decided_at"])
    returns["return_close"] = pd.to_datetime(returns["return_close"])
    returns = returns.loc[returns["outcome_label"].isin(FILLED)].copy()
    returns["return_index"] = pd.to_numeric(returns["return_index"], errors="coerce")
    returns = returns.loc[returns["return_index"].notna()].copy()
    late = returns["return_close"] >= CUTOFF
    print(f"filled returns {len(returns)}  return close in 2024+ left out {int(late.sum())}", flush=True)
    returns = returns.loc[~late].copy()
    if returns["decided_at"].max() >= CUTOFF or returns["return_close"].max() >= CUTOFF:
        raise SystemExit("a 2024 row is still in the return frame")

    usecols = [
        "symbol",
        "decided_at",
        "resolved_at",
        "zone_start",
        "zone_end",
        *ZONE_CTX,
    ]
    saved = pd.read_csv(SOURCE, usecols=usecols)
    saved["decided_at"] = pd.to_datetime(saved["decided_at"])
    saved["resolved_at"] = pd.to_datetime(saved["resolved_at"])
    saved = saved.loc[saved["decided_at"] < CUTOFF].copy()
    merged = returns.merge(
        saved,
        on=["symbol", "decided_at", "zone_start", "zone_end"],
        how="left",
        validate="one_to_one",
    )
    if merged[ZONE_CTX[0]].isna().any():
        raise SystemExit("a return row did not match the saved zone columns")
    own_early = merged["resolved_at"] < merged["return_close"]
    if own_early.any():
        raise SystemExit(f"{int(own_early.sum())} rows resolve before their own return close")

    htf_rows = []
    touch_rows = []
    kept_index = []
    skipped_clock = 0
    symbols = sorted(merged["symbol"].astype(str).unique())
    print(f"building {len(merged)} rows on {len(symbols)} symbols", flush=True)
    for number, symbol in enumerate(symbols, start=1):
        bars = load_bars(csv_path(symbol), use_cache=False)
        part = merged.loc[merged["symbol"] == symbol]
        print(f"{number}/{len(symbols)} {symbol} {len(part)}", flush=True)
        for idx, row in part.iterrows():
            index = int(row.return_index)
            visible = bars[: index + 1]
            clock = known_clock(visible[-1])
            if clock is None:
                skipped_clock += 1
                continue
            if clock != pd.Timestamp(row.return_close).to_pydatetime():
                raise SystemExit(f"{symbol} return close does not match bar {index}")
            encoded = encode_htf(visible, clock)
            if len(encoded) != len(HTF_NAMES):
                raise SystemExit("HTF width changed")
            kept_index.append(idx)
            htf_rows.append({name: value for name, value in zip(HTF_NAMES, encoded)})
            touch_rows.append(
                _touch(
                    visible[-1],
                    float(row.entry),
                    float(row.stop),
                    float(row.target),
                    index - int(row.zone_end),
                )
            )
    print(f"skipped {skipped_clock} return bars with no session close", flush=True)
    merged = merged.loc[kept_index].reset_index(drop=True)

    htf = htf_summary(pd.DataFrame(htf_rows))
    touch = pd.DataFrame(touch_rows)
    history = _history(merged)
    keep = [
        "symbol",
        "decided_at",
        "zone_start",
        "zone_end",
        "outcome_label",
        "y_bounce_any",
        "entry",
        "stop",
        "target",
        "return_close",
        *ZONE_CTX,
    ]
    frame = pd.concat(
        [
            merged[keep].reset_index(drop=True),
            htf.reset_index(drop=True),
            touch.reset_index(drop=True),
            history.reset_index(drop=True),
        ],
        axis=1,
    )
    frame["year"] = pd.to_datetime(frame["return_close"]).dt.year.astype(int)
    if int(frame["year"].max()) > 2023:
        raise SystemExit("return feature year went past 2023")
    frame.to_csv(OUT, index=False)
    print(f"wrote {OUT.name} rows {len(frame)} cols {frame.shape[1]}", flush=True)
    print(frame["year"].value_counts().sort_index().to_string(), flush=True)


if __name__ == "__main__":
    main()
