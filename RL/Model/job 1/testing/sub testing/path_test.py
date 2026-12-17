"""Zone-day picture, return-day picture, and the path between them.

Reads the copies in this folder and the 2-hour files. Does not write the
datasets, the frozen model, the return model, or the chart.
Does not use a return after 2023.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RL = HERE.parents[3]
sys.path.insert(0, str(RL))

from Model.higher import build_series  # noqa: E402
from Model.load import csv_path, load_bars  # noqa: E402

FEATURES = HERE / "return_features.csv"
BARS = HERE / "return_bars.csv"
CONFIG = HERE / "frozen_config.json"
OUT = HERE / "return_features_path.csv"
REPORT = HERE / "path_report.txt"
CUTOFF = pd.Timestamp("2024-01-01")
GAP_ATR = 0.5
FLAT_ATR = 0.1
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
    "return_index",
}
DAY_COLUMNS = [
    "zone_close_ema20_atr",
    "zone_ema_gap_atr",
    "zone_range_atr",
    "zone_volume_avg",
    "zone_trend_sign",
    "ret_close_ema20_atr",
    "ret_ema_gap_atr",
    "ret_range_atr",
    "ret_volume_avg",
    "ret_trend_sign",
    "chg_trend",
    "chg_range",
    "chg_volume",
]
PATH_COLUMNS = [
    "path_days",
    "path_drop_atr",
    "path_push_atr",
    "path_down_share",
    "path_gap_share",
    "path_approach",
]
DRAWS = 1000
SEED = 23


def _num(value) -> float:
    if value is None or value != value:
        return np.nan
    return float(value)


def _picture(bars, clock: datetime) -> tuple[float, float, float, float, float]:
    series = build_series(bars, "daily", clock)
    empty = (np.nan, np.nan, np.nan, np.nan, np.nan)
    if not series:
        return empty
    bar = series[-1]
    atr = bar.atr
    if atr is None or atr != atr or atr <= 0:
        return empty
    close_ema = np.nan if bar.ema_20 is None else (bar.close - bar.ema_20) / atr
    gap = np.nan if bar.ema_20 is None or bar.ema_50 is None else (bar.ema_20 - bar.ema_50) / atr
    span = bar.true_range / atr if bar.true_range == bar.true_range else np.nan
    volume = np.nan
    if bar.average_volume not in (None, 0) and bar.average_volume == bar.average_volume:
        volume = bar.volume / bar.average_volume
    sign = 0.0 if gap != gap else float(np.sign(gap))
    return (_num(close_ema), _num(gap), _num(span), _num(volume), sign)


def _path(bars, zone_end: int, fill_at: int, entry: float, zone_clock: datetime, fill_clock: datetime) -> dict:
    atr = bars[fill_at].atr_14
    usable = atr is not None and atr == atr and atr > 0
    prior = list(range(zone_end + 1, fill_at))
    out = {
        "path_days": (fill_clock.date() - zone_clock.date()).days,
        "path_drop_atr": np.nan,
        "path_push_atr": np.nan,
        "path_down_share": np.nan,
        "path_gap_share": np.nan,
        "path_approach": np.nan,
    }
    if prior and usable:
        lows = [bars[i].low for i in prior]
        highs = [bars[i].high for i in prior]
        out["path_drop_atr"] = max(0.0, (entry - min(lows)) / atr)
        out["path_push_atr"] = max(0.0, (max(highs) - entry) / atr)
        out["path_down_share"] = float(np.mean([bars[i].close < bars[i].open for i in prior]))
        gaps = []
        for index in prior:
            previous = bars[index - 1].close
            gaps.append(abs(bars[index].open - previous) / atr > GAP_ATR)
        out["path_gap_share"] = float(np.mean(gaps))
    if usable and fill_at - 3 > zone_end:
        first = bars[fill_at - 3].close
        last = bars[fill_at - 1].close
        slope = (last - first) / atr
        if slope > FLAT_ATR:
            out["path_approach"] = 1.0
        elif slope < -FLAT_ATR:
            out["path_approach"] = -1.0
        else:
            out["path_approach"] = 0.0
    return out


def _build(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    symbols = sorted(frame["symbol"].astype(str).unique())
    print(f"path rows {len(frame)} symbols {len(symbols)}", flush=True)
    for number, symbol in enumerate(symbols, start=1):
        bars = load_bars(csv_path(symbol), use_cache=False)
        part = frame.loc[frame["symbol"] == symbol]
        print(f"{number}/{len(symbols)} {symbol} {len(part)}", flush=True)
        for row in part.itertuples(index=False):
            zone_end = int(row.zone_end)
            fill_at = int(row.return_index)
            if fill_at <= zone_end or fill_at >= len(bars):
                raise SystemExit(f"{symbol} bad return index {fill_at}")
            zone_clock = pd.Timestamp(row.decided_at).to_pydatetime()
            fill_clock = pd.Timestamp(row.return_close).to_pydatetime()
            if fill_clock >= CUTOFF.to_pydatetime():
                raise SystemExit(f"{symbol} return is in 2024")
            zone = _picture(bars, zone_clock)
            back = _picture(bars, fill_clock)
            item = _path(bars, zone_end, fill_at, float(row.entry), zone_clock, fill_clock)
            item.update(
                {
                    "symbol": symbol,
                    "decided_at": pd.Timestamp(row.decided_at),
                    "zone_start": int(row.zone_start),
                    "zone_end": zone_end,
                    "zone_close_ema20_atr": zone[0],
                    "zone_ema_gap_atr": zone[1],
                    "zone_range_atr": zone[2],
                    "zone_volume_avg": zone[3],
                    "zone_trend_sign": zone[4],
                    "ret_close_ema20_atr": back[0],
                    "ret_ema_gap_atr": back[1],
                    "ret_range_atr": back[2],
                    "ret_volume_avg": back[3],
                    "ret_trend_sign": back[4],
                    "chg_trend": back[1] - zone[1],
                    "chg_range": back[2] - zone[2],
                    "chg_volume": back[3] - zone[3],
                }
            )
            rows.append(item)
    return pd.DataFrame(rows)


def _params() -> dict:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))["params"]
    params = dict(raw)
    params["deterministic"] = True
    params["num_threads"] = 1
    return params


def _fit_watch(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = sorted(int(year) for year in train["year"].unique())
    if len(years) >= 2:
        stop = years[-1]
        return train.loc[train["year"] < stop], train.loc[train["year"] == stop]
    ordered = train.sort_values("return_close")
    cut = int(len(ordered) * 0.7)
    return ordered.iloc[:cut], ordered.iloc[cut:]


def _walk(frame: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    params = _params()
    parts = []
    for year in range(2019, 2024):
        train = frame.loc[frame["year"] < year]
        score = frame.loc[frame["year"] == year]
        if score.empty or int(score["year"].max()) > 2023:
            raise SystemExit(f"refusing year {year}")
        fit, watch = _fit_watch(train)
        model = lgb.train(
            params,
            lgb.Dataset(fit[names], label=fit["y_bounce_any"].astype(int), feature_name=names, free_raw_data=False),
            num_boost_round=1000,
            valid_sets=[
                lgb.Dataset(
                    watch[names],
                    label=watch["y_bounce_any"].astype(int),
                    feature_name=names,
                    free_raw_data=False,
                )
            ],
            valid_names=["watch"],
            callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
        )
        best = int(model.best_iteration or model.num_trees())
        part = score[KEYS + ["year", "y_bounce_any", "entry", "stop", "target", "return_close"]].copy()
        part["p"] = model.predict(score[names], num_iteration=best)
        parts.append(part)
        print(f"  {year} trees {best} rows {len(score)}", flush=True)
    scored = pd.concat(parts, ignore_index=True)
    if int(scored["year"].max()) > 2023:
        raise SystemExit("scored a year after 2023")
    return scored


def _auc(df: pd.DataFrame) -> float:
    y = df["y_bounce_any"].to_numpy(dtype=int)
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, df["p"]))


def _band(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def _month_means(df: pd.DataFrame, column: str) -> tuple[float, float]:
    months = [group[column].to_numpy(dtype=float) for _, group in df.groupby("month", sort=True)]
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(months), len(months))
        means.append(float(np.concatenate([months[i] for i in pick]).mean()))
    return _band(means)


def _gate(df: pd.DataFrame, base: float) -> dict:
    cutoff = float(np.quantile(df["p"].to_numpy(dtype=float), 0.85))
    taken = df.loc[df["p"] >= cutoff].copy()
    taken["month"] = pd.to_datetime(taken["return_close"]).dt.to_period("M")
    risk = taken["entry"].to_numpy(dtype=float) - taken["stop"].to_numpy(dtype=float)
    reward = taken["target"].to_numpy(dtype=float) - taken["entry"].to_numpy(dtype=float)
    multiple = np.minimum(np.where(risk > 0, reward / risk, np.nan), 20.0)
    y = taken["y_bounce_any"].to_numpy(dtype=int)
    taken["r"] = np.where(y == 1, multiple, -1.0)
    win_lo, win_hi = _month_means(taken, "y_bounce_any")
    r_lo, r_hi = _month_means(taken, "r")
    return {
        "auc": _auc(df),
        "n": len(taken),
        "cutoff": cutoff,
        "win": float(taken["y_bounce_any"].mean()),
        "win_lo": win_lo,
        "win_hi": win_hi,
        "win_ok": win_lo > base,
        "r": float(np.nanmean(taken["r"])),
        "r_lo": r_lo,
        "r_hi": r_hi,
        "r_ok": r_lo > 0,
    }


def main() -> None:
    base = pd.read_csv(FEATURES)
    base["decided_at"] = pd.to_datetime(base["decided_at"])
    base["return_close"] = pd.to_datetime(base["return_close"])
    base["y_bounce_any"] = base["y_bounce_any"].astype(int)
    if int(base["year"].max()) > 2023 or base["return_close"].max() >= CUTOFF:
        raise SystemExit("return features include 2024")

    bars = pd.read_csv(BARS)
    bars["decided_at"] = pd.to_datetime(bars["decided_at"])
    bars["return_close"] = pd.to_datetime(bars["return_close"], errors="coerce")
    bars["return_index"] = pd.to_numeric(bars["return_index"], errors="coerce")
    bars = bars.loc[bars["return_index"].notna() & bars["return_close"].notna()].copy()
    bars = bars.loc[bars["return_close"] < CUTOFF].copy()
    merged = base.merge(bars[KEYS + ["return_index"]], on=KEYS, how="inner", validate="one_to_one")
    if len(merged) != len(base):
        raise SystemExit(f"join kept {len(merged)} of {len(base)}")

    extra = _build(merged)
    frame = base.merge(extra, on=KEYS, how="inner", validate="one_to_one")
    if int(frame["year"].max()) > 2023:
        raise SystemExit("path frame includes a year after 2023")
    frame.to_csv(OUT, index=False)
    print(f"wrote {OUT.name} rows {len(frame)}", flush=True)

    current = [name for name in base.columns if name not in ID_COLUMNS]
    day = current + DAY_COLUMNS
    both = day + PATH_COLUMNS
    print("current", flush=True)
    scored = {
        "current": _walk(frame, current),
        "day": _walk(frame, day),
        "path": _walk(frame, both),
    }
    base_rate = float(scored["current"]["y_bounce_any"].mean())
    gates = {name: _gate(part, base_rate) for name, part in scored.items()}
    day_beats = gates["day"]["auc"] > gates["current"]["auc"]
    path_beats_day = gates["path"]["auc"] > gates["day"]["auc"]
    path_beats_current = gates["path"]["auc"] > gates["current"]["auc"]
    passed = {
        name: gate["win_ok"] and gate["r_ok"]
        for name, gate in gates.items()
    }
    kept = (day_beats or path_beats_current) and path_beats_day and passed["path"] and (passed["day"] or passed["path"])
    # The written rule: path columns stay only if set 3 beats set 2, and set 2 or 3
    # beats the current model, and the gate passes.
    kept = path_beats_day and (day_beats or path_beats_current) and passed["path"]
    lines = [
        f"rows {len(frame)}  oof base {base_rate:.4f}",
        f"current features {len(current)}  day {len(day)}  path {len(both)}",
    ]
    for name in ("current", "day", "path"):
        gate = gates[name]
        lines.append(
            f"{name} AUC {gate['auc']:.4f}  taken n {gate['n']}  "
            f"win {gate['win']:.4f} [{gate['win_lo']:.4f}, {gate['win_hi']:.4f}]  "
            f"expR {gate['r']:.3f} [{gate['r_lo']:.3f}, {gate['r_hi']:.3f}]  "
            f"{'PASS' if passed[name] else 'FAIL'}"
        )
    lines.append(f"{'PASS' if day_beats else 'FAIL'}  day pictures beat the current return model on AUC")
    lines.append(f"{'PASS' if path_beats_day else 'FAIL'}  path shape beats the day pictures on AUC")
    lines.append("kept for a later 2024 test" if kept else "not kept")
    lines.append("return_candidate.txt was not changed")
    lines.append("2024-2026 was not opened")
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
