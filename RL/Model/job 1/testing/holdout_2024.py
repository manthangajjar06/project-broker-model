"""One 2024–2026 test of the return-bar model. No retune.

The model and the cutoff are fit only on returns before 2024.
Scores are written in this folder. The live frozen file and the datasets are not changed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RL = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RL))

from Model.bounce_features import htf_summary  # noqa: E402
from Model.clock import known_clock  # noqa: E402
from Model.htf_encode import encode_htf  # noqa: E402
from Model.load import csv_path, load_bars  # noqa: E402
from build_return_features import HTF_NAMES, PRIOR_COUNT, PRIOR_WINS, ZONE_CTX, _touch  # noqa: E402
from return_bars import _first_fill  # noqa: E402

TRAIN_FEATURES = HERE / "return_features.csv"
SOURCE = HERE / "dataset_v2.csv"
BARS = HERE / "return_bars.csv"
OOF = HERE / "oof_scores.csv"
CONFIG = HERE / "frozen_config.json"
MODEL_PATH = HERE / "return_candidate.txt"
CUTOFF_PATH = HERE / "return_cutoff.json"
REPORT = HERE / "holdout_report.txt"
SCORES = HERE / "holdout_scores.csv"
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2027-01-01")
FILLED = {"win", "loss", "premature_entry"}
KEYS = ["symbol", "decided_at", "zone_start", "zone_end"]
ID_COLUMNS = {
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
    "year",
    "resolved_at",
}
DRAWS = 1000
SEED = 23


def _params() -> dict:
    params = dict(json.loads(CONFIG.read_text(encoding="utf-8"))["params"])
    params["deterministic"] = True
    params["num_threads"] = 1
    return params


def _history(decisions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    left = pd.DataFrame(
        {
            "symbol": decisions["symbol"].to_numpy(),
            "return_close": pd.to_datetime(decisions["return_close"]),
            "row_id": np.arange(len(decisions)),
        }
    )
    resolved = events.loc[events["resolved_at"].notna(), ["symbol", "resolved_at", "y_bounce_any"]].copy()
    resolved["resolved_at"] = pd.to_datetime(resolved["resolved_at"])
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


def _band(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def _month_means(df: pd.DataFrame, column: str) -> tuple[float, float]:
    months = [group[column].to_numpy(dtype=float) for _, group in df.groupby("month", sort=True)]
    if not months:
        return float("nan"), float("nan")
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(months), len(months))
        means.append(float(np.concatenate([months[i] for i in pick]).mean()))
    return _band(means)


def _plan_r(df: pd.DataFrame) -> np.ndarray:
    risk = df["entry"].to_numpy(dtype=float) - df["stop"].to_numpy(dtype=float)
    reward = df["target"].to_numpy(dtype=float) - df["entry"].to_numpy(dtype=float)
    multiple = np.where(risk > 0, reward / risk, np.nan)
    multiple = np.minimum(multiple, 20.0)
    y = df["y_bounce_any"].to_numpy(dtype=int)
    return np.where(y == 1, multiple, -1.0)


def _freeze(train: pd.DataFrame, features: list[str]) -> tuple[lgb.Booster, int, float]:
    params = _params()
    fit = train.loc[train["year"] < 2023]
    watch = train.loc[train["year"] == 2023]
    if fit.empty or watch.empty:
        raise SystemExit("tree lock is missing 2023 or the years before it")
    watched = lgb.train(
        params,
        lgb.Dataset(fit[features], label=fit["y_bounce_any"].astype(int), feature_name=features, free_raw_data=False),
        num_boost_round=1000,
        valid_sets=[
            lgb.Dataset(
                watch[features],
                label=watch["y_bounce_any"].astype(int),
                feature_name=features,
                free_raw_data=False,
            )
        ],
        valid_names=["watch"],
        callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
    )
    trees = int(watched.best_iteration or watched.num_trees())
    model = lgb.train(
        params,
        lgb.Dataset(train[features], label=train["y_bounce_any"].astype(int), feature_name=features, free_raw_data=False),
        num_boost_round=trees,
    )
    oof = pd.read_csv(OOF)
    oof = oof.loc[oof["model"].eq("return"), "p"].to_numpy(dtype=float)
    cutoff = float(np.quantile(oof, 0.85))
    model.save_model(str(MODEL_PATH))
    CUTOFF_PATH.write_text(
        json.dumps({"cutoff": cutoff, "trees": trees, "source": "85th percentile of 2019-2023 out-of-fold scores"}, indent=2) + "\n",
        encoding="utf-8",
    )
    return model, trees, cutoff


def _test_returns(saved: pd.DataFrame) -> pd.DataFrame:
    """Filled zones whose return close is in 2024–2026. Training rows stay out."""
    known = pd.read_csv(BARS)
    known["decided_at"] = pd.to_datetime(known["decided_at"])
    known["return_close"] = pd.to_datetime(known["return_close"], errors="coerce")
    known["return_index"] = pd.to_numeric(known["return_index"], errors="coerce")
    known = known.loc[known["outcome_label"].isin(FILLED) & known["return_index"].notna()].copy()
    late_known = known.loc[known["return_close"].notna() & (known["return_close"] >= START) & (known["return_close"] < END)].copy()

    fresh = saved.loc[saved["decided_at"] >= START].copy()
    found = []
    skipped_clock = 0
    no_fill = 0
    symbols = sorted(fresh["symbol"].astype(str).unique())
    print(f"2024+ zones {len(fresh)} on {len(symbols)} symbols", flush=True)
    for number, symbol in enumerate(symbols, start=1):
        path = csv_path(symbol)
        if not path.is_file():
            continue
        bars = load_bars(path, use_cache=False)
        part = fresh.loc[fresh["symbol"] == symbol]
        print(f"{number}/{len(symbols)} {symbol} {len(part)}", flush=True)
        for row in part.itertuples(index=False):
            zone_end = int(row.zone_end)
            if not (0 <= zone_end < len(bars)):
                skipped_clock += 1
                continue
            clock = known_clock(bars[zone_end])
            if clock != pd.Timestamp(row.decided_at).to_pydatetime():
                skipped_clock += 1
                continue
            fill_at = _first_fill(bars, zone_end, row.entry, row.stop, row.target)
            if fill_at is None:
                no_fill += 1
                continue
            fill_clock = known_clock(bars[fill_at])
            if fill_clock is None:
                skipped_clock += 1
                continue
            found.append(
                {
                    "symbol": symbol,
                    "decided_at": pd.Timestamp(row.decided_at),
                    "zone_start": int(row.zone_start),
                    "zone_end": zone_end,
                    "outcome_label": row.outcome_label,
                    "y_bounce_any": int(row.y_bounce_any),
                    "entry": float(row.entry),
                    "stop": float(row.stop),
                    "target": float(row.target),
                    "resolved_at": pd.Timestamp(row.resolved_at),
                    "return_index": fill_at,
                    "return_close": pd.Timestamp(fill_clock),
                }
            )
    fresh_returns = pd.DataFrame(found)
    if len(fresh_returns):
        fresh_returns = fresh_returns.loc[
            (fresh_returns["return_close"] >= START) & (fresh_returns["return_close"] < END)
        ].copy()
    late_known = late_known.merge(saved[KEYS + ["resolved_at"]], on=KEYS, how="left")
    columns = KEYS + [
        "outcome_label",
        "y_bounce_any",
        "entry",
        "stop",
        "target",
        "resolved_at",
        "return_index",
        "return_close",
    ]
    print(
        f"already known 2024-2026 returns {len(late_known)}  "
        f"new fills {len(fresh_returns)}  no fill {no_fill}  bad clock {skipped_clock}",
        flush=True,
    )
    frames = []
    if len(late_known):
        frames.append(late_known[columns])
    if len(fresh_returns):
        frames.append(fresh_returns[columns])
    if not frames:
        return pd.DataFrame()
    test = pd.concat(frames, ignore_index=True)
    test["decided_at"] = pd.to_datetime(test["decided_at"])
    test["return_close"] = pd.to_datetime(test["return_close"])
    test["resolved_at"] = pd.to_datetime(test["resolved_at"])
    test["y_bounce_any"] = test["y_bounce_any"].astype(int)
    return test


def _features(rows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    htf_rows = []
    touch_rows = []
    kept = []
    symbols = sorted(rows["symbol"].astype(str).unique())
    for number, symbol in enumerate(symbols, start=1):
        bars = load_bars(csv_path(symbol), use_cache=False)
        part = rows.loc[rows["symbol"] == symbol]
        print(f"features {number}/{len(symbols)} {symbol} {len(part)}", flush=True)
        for idx, row in part.iterrows():
            index = int(row.return_index)
            visible = bars[: index + 1]
            clock = known_clock(visible[-1])
            if clock is None or clock != pd.Timestamp(row.return_close).to_pydatetime():
                raise SystemExit(f"{symbol} test return close does not match bar {index}")
            encoded = encode_htf(visible, clock)
            htf_rows.append({name: value for name, value in zip(HTF_NAMES, encoded)})
            touch_rows.append(
                _touch(visible[-1], float(row.entry), float(row.stop), float(row.target), index - int(row.zone_end))
            )
            kept.append(idx)
    chosen = rows.loc[kept].reset_index(drop=True)
    if (chosen["resolved_at"] < chosen["return_close"]).any():
        raise SystemExit("a test row resolves before its return close")
    htf = htf_summary(pd.DataFrame(htf_rows)).reset_index(drop=True)
    touch = pd.DataFrame(touch_rows).reset_index(drop=True)
    history = _history(chosen, events).reset_index(drop=True)
    frame = pd.concat([chosen.reset_index(drop=True), htf, touch, history], axis=1)
    frame["year"] = pd.to_datetime(frame["return_close"]).dt.year.astype(int)
    return frame


def main() -> None:
    train = pd.read_csv(TRAIN_FEATURES)
    train["return_close"] = pd.to_datetime(train["return_close"])
    train["y_bounce_any"] = train["y_bounce_any"].astype(int)
    if int(train["year"].max()) > 2023:
        raise SystemExit("training file contains a year after 2023")
    features = [name for name in train.columns if name not in ID_COLUMNS]
    model, trees, cutoff = _freeze(train, features)
    print(f"froze {trees} trees  cutoff {cutoff:.6f}", flush=True)

    usecols = KEYS + ["resolved_at", "outcome_label", "entry", "stop", "target", *ZONE_CTX]
    saved = pd.read_csv(SOURCE, usecols=usecols)
    saved["decided_at"] = pd.to_datetime(saved["decided_at"])
    saved["resolved_at"] = pd.to_datetime(saved["resolved_at"])
    saved["outcome_label"] = saved["outcome_label"].astype(str).str.strip()
    saved = saved.loc[saved["outcome_label"].isin(FILLED)].copy()
    saved["y_bounce_any"] = saved["outcome_label"].isin(["win", "premature_entry"]).astype(int)

    test_rows = _test_returns(saved)
    if test_rows.empty:
        raise SystemExit("no 2024-2026 returns")
    test_rows = test_rows.merge(saved[KEYS + ZONE_CTX], on=KEYS, how="left", validate="one_to_one")
    if test_rows[ZONE_CTX[0]].isna().any():
        raise SystemExit("a test return did not match the saved zone columns")
    print(f"building features for {len(test_rows)} test returns", flush=True)
    built = _features(test_rows, saved)
    if built["year"].min() < 2024 or built["year"].max() > 2026:
        raise SystemExit("test years left 2024-2026")
    missing = [name for name in features if name not in built.columns]
    if missing:
        raise SystemExit(f"test frame is missing {missing[:8]}")
    built["p"] = model.predict(built[features], num_iteration=trees)
    built["same_bar"] = built["resolved_at"].eq(built["return_close"]).astype(int)
    keep = KEYS + ["year", "return_close", "resolved_at", "outcome_label", "y_bounce_any", "entry", "stop", "target", "p", "same_bar"]
    built[keep].to_csv(SCORES, index=False)

    base = float(built["y_bounce_any"].mean())
    taken = built.loc[built["p"] >= cutoff].copy()
    taken["month"] = pd.to_datetime(taken["return_close"]).dt.to_period("M")
    taken["r"] = _plan_r(taken)
    win_lo, win_hi = _month_means(taken, "y_bounce_any")
    r_lo, r_hi = _month_means(taken, "r")
    later = built.loc[built["same_bar"].eq(0)]
    later_taken = later.loc[later["p"] >= cutoff]
    lines = [
        f"train rows {len(train)}  trees {trees}  cutoff {cutoff:.6f}",
        f"test returns {len(built)}  years {int(built['year'].min())}-{int(built['year'].max())}  base {base:.4f}",
        f"same bar {int(built['same_bar'].sum())}  still open after the fill {int((built['same_bar'] == 0).sum())}",
        f"taken n {len(taken)}  win {float(taken['y_bounce_any'].mean()):.4f} [{win_lo:.4f}, {win_hi:.4f}]",
        f"expR {float(np.nanmean(taken['r'])):.3f} [{r_lo:.3f}, {r_hi:.3f}]",
        f"{'PASS' if win_lo > base else 'FAIL'}  taken win-rate interval sits above the 2024-2026 base rate",
        f"{'PASS' if r_lo > 0 else 'FAIL'}  expected-R interval sits above zero",
        (
            f"still open: n {len(later)} base {float(later['y_bounce_any'].mean()):.4f}  "
            f"taken n {len(later_taken)} win {float(later_taken['y_bounce_any'].mean()) if len(later_taken) else float('nan'):.4f}"
        ),
        "not proven" if not (win_lo > base and r_lo > 0) else "2024-2026 test passed",
        "live frozen file was not changed",
    ]
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
