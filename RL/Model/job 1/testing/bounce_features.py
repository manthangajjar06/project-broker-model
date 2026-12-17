"""Feature columns for the step-2 bounce model.

Higher-timeframe summaries are read off the row's own stored bars.
Symbol history uses only kept outcomes whose resolution is already in the past.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DROP = {"no_fill", "bad_entry", "nothing", "unresolved"}
WINDOWS = (("daily", 20), ("weekly", 12), ("monthly", 12))
HTF_FEATS = ("close_ema20_over_atr", "ema_gap_over_atr", "true_range_over_atr", "volume_over_average")
DEAD_CTX = {f"ctx_{i}" for i in list(range(45, 54)) + list(range(64, 69)) + [81]}
DUP_CTX = {"ctx_31", *[f"ctx_{i}" for i in range(69, 81)]}


def htf_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for timeframe, width in WINDOWS:
        partial = df[f"htf_{timeframe}_{width - 1}_is_partial"].to_numpy() == 1.0
        for feat in HTF_FEATS:
            cols = [df[f"htf_{timeframe}_{i}_{feat}"].to_numpy(dtype=float) for i in range(width)]
            done = np.vstack([np.where(partial, cols[-1 - shift], cols[-shift]) for shift in (5, 4, 3, 2, 1)])
            out[f"{timeframe}_{feat}_last"] = cols[-1]
            out[f"{timeframe}_{feat}_prev"] = np.where(partial, cols[-2], cols[-1])
            out[f"{timeframe}_{feat}_mean5"] = done.mean(axis=0)
            out[f"{timeframe}_{feat}_slope"] = done[-1] - done[0]
    frame = pd.DataFrame(out, index=df.index)
    for timeframe, _width in WINDOWS:
        frame[f"{timeframe}_trend"] = frame[f"{timeframe}_ema_gap_over_atr_prev"]
    frame["htf_agree"] = np.sign(frame[["daily_trend", "weekly_trend", "monthly_trend"]]).sum(axis=1)
    return frame


def symbol_history(events: pd.DataFrame, rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Prior kept win rate for each row. `events` are the resolved rows that count."""
    target = events if rows is None else rows
    left = pd.DataFrame(
        {
            "symbol": target["symbol"].to_numpy(),
            "decided_at": pd.to_datetime(target["decided_at"]),
            "row_id": np.arange(len(target)),
        }
    )
    resolved = pd.DataFrame(
        {
            "symbol": events["symbol"].to_numpy(),
            "resolved_at": pd.to_datetime(events["resolved_at"]),
            "y_bounce": events["y_bounce"].to_numpy(),
        }
    )
    resolved = resolved.dropna(subset=["resolved_at"]).sort_values(["symbol", "resolved_at"], kind="mergesort")
    resolved["cum_wins"] = resolved.groupby("symbol", sort=False)["y_bounce"].cumsum()
    resolved["cum_n"] = resolved.groupby("symbol", sort=False).cumcount() + 1
    merged = pd.merge_asof(
        left.sort_values(["decided_at", "symbol"], kind="mergesort"),
        resolved.sort_values(["resolved_at", "symbol"], kind="mergesort"),
        left_on="decided_at",
        right_on="resolved_at",
        by="symbol",
        allow_exact_matches=False,
    ).sort_values("row_id")
    count = merged["cum_n"].fillna(0.0).to_numpy()
    wins = merged["cum_wins"].fillna(0.0).to_numpy()
    return pd.DataFrame({"sym_winrate": (wins + 2.2) / (count + 10), "sym_n": count})


def ctx_columns(df: pd.DataFrame) -> list[str]:
    return [name for name in df.columns if name.startswith("ctx_") and name not in DEAD_CTX and name not in DUP_CTX]


def training_frame(kept: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Same column order as the frozen candidate. `kept` is already filtered."""
    summary = htf_summary(kept)
    history = symbol_history(kept)
    features = ctx_columns(kept) + list(summary.columns) + ["sym_winrate", "sym_n"]
    frame = pd.concat(
        [kept.reset_index(drop=True), summary.reset_index(drop=True), history.reset_index(drop=True)],
        axis=1,
    )
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()
    return frame, features


def score_matrix(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Build model columns for every saved row. History counts kept outcomes only."""
    kept = df.loc[~df["outcome_label"].isin(DROP)].copy()
    summary = htf_summary(df)
    history = symbol_history(kept, df)
    frame = pd.concat([df.reset_index(drop=True), summary.reset_index(drop=True), history.reset_index(drop=True)], axis=1)
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()
    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} model features, first {missing[:8]}")
    return frame
