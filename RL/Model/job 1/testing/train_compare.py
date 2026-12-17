"""Walk-forward compare on 2019–2023. Does not write the dataset or the frozen model.

Three models, all predicting y_bounce_any:
  zone score    p_accept only
  birth         frozen features measured when the zone is born
  return        features measured at the return close

The fold year is the year of the return close, which is when the decision is made.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RL = HERE.parents[2]
sys.path.insert(0, str(RL))

from Model.bounce_features import training_frame  # noqa: E402

FEATURES = HERE / "return_features.csv"
SOURCE = HERE / "dataset_v2.csv"
CONFIG = HERE / "frozen_config.json"
REPORT = HERE / "compare_report.txt"
OOF_PATH = HERE / "oof_scores.csv"
CUTOFF = pd.Timestamp("2024-01-01")
FILLED = {"win", "loss", "premature_entry"}
KEYS = ["symbol", "decided_at", "zone_start", "zone_end"]
DRAWS = 1000
SEED = 23


def _params(feature_count: int) -> dict:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))["params"]
    params = dict(raw)
    params["deterministic"] = True
    params["num_threads"] = 1
    if feature_count < 2:
        params["feature_fraction"] = 1.0
    return params


def _fit_watch(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = sorted(int(year) for year in train["year"].unique())
    if len(years) >= 2:
        stop = years[-1]
        return train.loc[train["year"] < stop], train.loc[train["year"] == stop]
    ordered = train.sort_values("return_close")
    cut = int(len(ordered) * 0.7)
    return ordered.iloc[:cut], ordered.iloc[cut:]


def _walk(frame: pd.DataFrame, features: list[str], name: str) -> tuple[pd.DataFrame, list[int]]:
    params = _params(len(features))
    parts = []
    trees = []
    for year in range(2019, 2024):
        train = frame.loc[frame["year"] < year]
        score = frame.loc[frame["year"] == year]
        if score.empty or int(score["year"].max()) > 2023:
            raise SystemExit(f"{name} refusing year {year}")
        fit, watch = _fit_watch(train)
        if fit.empty or watch.empty:
            raise SystemExit(f"{name} {year} has nothing to fit")
        model = lgb.train(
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
        best = int(model.best_iteration or model.num_trees())
        trees.append(best)
        part = score[KEYS + ["year", "y_bounce_any", "entry", "stop", "target", "return_close"]].copy()
        part["model"] = name
        part["p"] = model.predict(score[features], num_iteration=best)
        parts.append(part)
        print(f"  {year} {name} trees {best} rows {len(score)}", flush=True)
    scored = pd.concat(parts, ignore_index=True)
    if int(scored["year"].max()) > 2023:
        raise SystemExit(f"{name} scored a year after 2023")
    return scored, trees


def _auc(y, p) -> float:
    if len(y) < 2 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _band(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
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


def _gate(scored: pd.DataFrame, base: float) -> dict:
    cutoff = float(np.quantile(scored["p"].to_numpy(dtype=float), 0.85))
    taken = scored.loc[scored["p"] >= cutoff].copy()
    taken["month"] = pd.to_datetime(taken["return_close"]).dt.to_period("M")
    taken["r"] = _plan_r(taken)
    win = float(taken["y_bounce_any"].mean()) if len(taken) else float("nan")
    win_lo, win_hi = _month_means(taken, "y_bounce_any")
    r_hat = float(np.nanmean(taken["r"])) if len(taken) else float("nan")
    r_lo, r_hi = _month_means(taken.dropna(subset=["r"]), "r")
    return {
        "cutoff": cutoff,
        "n": len(taken),
        "win": win,
        "win_lo": win_lo,
        "win_hi": win_hi,
        "win_ok": win_lo > base,
        "r": r_hat,
        "r_lo": r_lo,
        "r_hi": r_hi,
        "r_ok": r_lo > 0,
    }


def main() -> None:
    built = pd.read_csv(FEATURES)
    built["decided_at"] = pd.to_datetime(built["decided_at"])
    built["return_close"] = pd.to_datetime(built["return_close"])
    built["y_bounce_any"] = built["y_bounce_any"].astype(int)
    if int(built["year"].max()) > 2023 or built["return_close"].max() >= CUTOFF:
        raise SystemExit("return features include 2024")

    raw = pd.read_csv(SOURCE)
    raw["decided_at"] = pd.to_datetime(raw["decided_at"])
    raw["resolved_at"] = pd.to_datetime(raw["resolved_at"])
    raw = raw.loc[raw["decided_at"] < CUTOFF].copy()
    raw = raw.loc[raw["outcome_label"].isin(FILLED)].copy()
    raw.loc[raw["resolved_at"] >= CUTOFF, "resolved_at"] = pd.NaT
    birth_frame, birth_features = training_frame(raw)
    birth_frame["decided_at"] = pd.to_datetime(birth_frame["decided_at"])
    rename = {name: f"b_{name}" for name in birth_features}
    birth_part = birth_frame[KEYS + birth_features + ["p_accept"]].rename(columns=rename)
    birth_names = [rename[name] for name in birth_features]

    frame = built.merge(birth_part, on=KEYS, how="inner", validate="one_to_one")
    if len(frame) != len(built):
        raise SystemExit(f"join kept {len(frame)} of {len(built)} return rows")
    if int(frame["year"].max()) > 2023:
        raise SystemExit("joined frame includes a year after 2023")

    id_columns = {
        "symbol", "decided_at", "zone_start", "zone_end", "outcome_label", "y_bounce_any",
        "entry", "stop", "target", "return_close", "year",
    }
    return_features = [name for name in built.columns if name not in id_columns]

    print(f"rows {len(frame)}  birth features {len(birth_features)}  return features {len(return_features)}", flush=True)
    scored = {}
    trees = {}
    for name, features in (
        ("zone", ["p_accept"]),
        ("birth", birth_names),
        ("return", return_features),
    ):
        print(name, flush=True)
        scored[name], trees[name] = _walk(frame, features, name)

    oof = pd.concat(scored.values(), ignore_index=True)
    oof.to_csv(OOF_PATH, index=False)
    base = float(scored["return"]["y_bounce_any"].mean())
    aucs = {name: _auc(part["y_bounce_any"], part["p"]) for name, part in scored.items()}
    gates = {name: _gate(part, base) for name, part in scored.items()}
    beats = aucs["return"] > aucs["zone"] and aucs["return"] > aucs["birth"]
    kept = beats and gates["return"]["win_ok"] and gates["return"]["r_ok"]

    lines = [
        f"oof rows {len(scored['return'])}  years 2019-2023  base rate {base:.4f}",
        f"zone features 1  trees {trees['zone']}",
        f"birth features {len(birth_features)}  trees {trees['birth']}",
        f"return features {len(return_features)}  trees {trees['return']}",
        f"AUC zone {aucs['zone']:.4f}  birth {aucs['birth']:.4f}  return {aucs['return']:.4f}",
        f"{'PASS' if beats else 'FAIL'}  return AUC beats zone score and birth features",
    ]
    for name in ("zone", "birth", "return"):
        gate = gates[name]
        lines.append(
            f"{name} taken n {gate['n']} cutoff {gate['cutoff']:.4f}  "
            f"win {gate['win']:.4f} [{gate['win_lo']:.4f}, {gate['win_hi']:.4f}]  "
            f"expR {gate['r']:.3f} [{gate['r_lo']:.3f}, {gate['r_hi']:.3f}]"
        )
    ret = gates["return"]
    lines.append(
        f"{'PASS' if ret['win_ok'] else 'FAIL'}  return taken win-rate interval sits above the base rate"
    )
    lines.append(
        f"{'PASS' if ret['r_ok'] else 'FAIL'}  return expected-R interval sits above zero"
    )
    lines.append("kept" if kept else "not proven")
    lines.append("frozen chart score stays the live one" if not kept else "2019-2023 gate passed; 2024-2026 was not run")
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
