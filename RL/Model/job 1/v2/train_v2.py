"""Walk-forward 2019-2023 training, calibration, and confusion-matrix gate for v2.

Does NOT touch testing/ or 2024-2026.
Reads:
  - v2/v2_features_pre2024.csv
  - testing/oof_scores.csv (for direct comparison against the testing checkpoint)

Writes:
  - v2/v2_oof_scores.csv
  - v2/v2_compare_report.txt
  - v2/v2_config.json (selected features, hyperparams, and OOF-locked gate)
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
TESTING = HERE.parent / "testing"
FEATURES_PATH = HERE / "v2_features_pre2024.csv"
TESTING_OOF_PATH = TESTING / "oof_scores.csv"
OUT_OOF = HERE / "v2_oof_scores.csv"
OUT_REPORT = HERE / "v2_compare_report.txt"
OUT_CONFIG = HERE / "v2_config.json"

CUTOFF_DATE = pd.Timestamp("2024-01-01")
SEEDS = (23, 42, 77)
COST_R = 0.10
DRAWS = 1000
BOOT_SEED = 23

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
    "resolved_at",
    "same_bar",
    "close_le_stop",
}

LGB_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.02,
    "num_leaves": 7,
    "min_child_samples": 60,
    "feature_fraction": 0.35,
    "bagging_fraction": 0.75,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "verbosity": -1,
    "deterministic": True,
    "num_threads": 1,
}


def _select_features(df: pd.DataFrame) -> list[str]:
    """Keep numeric features that are not ID/target/leakage columns."""
    feats = [
        col
        for col in df.columns
        if col not in ID_COLUMNS and pd.api.types.is_numeric_dtype(df[col])
    ]
    return feats


def _fit_fold_models(
    train_df: pd.DataFrame,
    features: list[str],
) -> tuple[list[tuple[lgb.Booster, int]], object, LogisticRegression]:
    """Fit multi-seed LightGBM + Logistic Regression + Platt calibrator on `train_df`."""
    X_tr = train_df[features]
    y_tr = train_df["y_bounce_any"].astype(int).to_numpy()

    # Chronological 3-fold inner CV (or stratified if single year) for tree count & Platt calibration
    ordered = train_df.sort_values("return_close").reset_index(drop=True)
    n = len(ordered)
    inner_oof_lgb = np.zeros(n, dtype=float)
    inner_oof_lr = np.zeros(n, dtype=float)
    best_iters: list[int] = []

    skf = StratifiedKFold(n_splits=3, shuffle=False)
    for fit_idx, val_idx in skf.split(ordered[features], ordered["y_bounce_any"].astype(int)):
        X_f, y_f = ordered.iloc[fit_idx][features], ordered.iloc[fit_idx]["y_bounce_any"].astype(int).to_numpy()
        X_v, y_v = ordered.iloc[val_idx][features], ordered.iloc[val_idx]["y_bounce_any"].astype(int).to_numpy()

        p = dict(LGB_PARAMS)
        p["seed"] = 23
        p["bagging_seed"] = 23
        p["feature_fraction_seed"] = 23
        p["data_random_seed"] = 23
        m = lgb.train(
            p,
            lgb.Dataset(X_f, label=y_f, free_raw_data=False),
            num_boost_round=600,
            valid_sets=[lgb.Dataset(X_v, label=y_v, free_raw_data=False)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best = int(np.clip(m.best_iteration or 150, 60, 450))
        best_iters.append(best)
        inner_oof_lgb[val_idx] = m.predict(X_v, num_iteration=best)

        lr_inner = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=2000),
        )
        lr_inner.fit(X_f, y_f)
        inner_oof_lr[val_idx] = lr_inner.predict_proba(X_v)[:, 1]

    n_trees = int(np.clip(round(float(np.median(best_iters))), 80, 400))

    # Fit Platt calibrator on inner OOF blended probabilities
    blend_inner = 0.75 * inner_oof_lgb + 0.25 * inner_oof_lr
    calibrator = LogisticRegression(C=1.0, max_iter=1000)
    calibrator.fit(blend_inner.reshape(-1, 1), ordered["y_bounce_any"].astype(int).to_numpy())

    # Fit final full-train models for this fold
    lgb_models: list[tuple[lgb.Booster, int]] = []
    for sd in SEEDS:
        p = dict(LGB_PARAMS)
        p["seed"] = sd
        p["bagging_seed"] = sd
        p["feature_fraction_seed"] = sd
        p["data_random_seed"] = sd
        booster = lgb.train(
            p,
            lgb.Dataset(X_tr, label=y_tr, feature_name=features, free_raw_data=False),
            num_boost_round=n_trees,
        )
        lgb_models.append((booster, n_trees))

    lr_full = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.05, max_iter=2000),
    )
    lr_full.fit(X_tr, y_tr)
    return lgb_models, lr_full, calibrator


def _predict_fold(
    df: pd.DataFrame,
    features: list[str],
    lgb_models: list[tuple[lgb.Booster, int]],
    lr_model: object,
    calibrator: LogisticRegression,
) -> tuple[np.ndarray, np.ndarray]:
    X = df[features]
    p_lgb = np.mean([m.predict(X, num_iteration=n) for m, n in lgb_models], axis=0)
    p_lr = lr_model.predict_proba(X)[:, 1]
    p_raw = 0.75 * p_lgb + 0.25 * p_lr
    p_cal = calibrator.predict_proba(p_raw.reshape(-1, 1))[:, 1]
    # Hard rule: if fill bar closed at or below stop, never take
    stopped = df["close_le_stop"].to_numpy(dtype=int) == 1
    p_cal = np.where(stopped, 0.0, p_cal)
    p_raw = np.where(stopped, 0.0, p_raw)
    return p_raw, p_cal


def _plan_r(df: pd.DataFrame) -> np.ndarray:
    risk = df["entry"].to_numpy(dtype=float) - df["stop"].to_numpy(dtype=float)
    reward = df["target"].to_numpy(dtype=float) - df["entry"].to_numpy(dtype=float)
    mult = np.minimum(np.where(risk > 0, reward / risk, np.nan), 20.0)
    y = df["y_bounce_any"].to_numpy(dtype=int)
    return np.where(y == 1, mult, -1.0)


def _month_ci(df: pd.DataFrame, col: str) -> tuple[float, float]:
    months = [g[col].to_numpy(dtype=float) for _, g in df.groupby("month", sort=True)]
    if not months:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    means = [
        float(np.concatenate([months[i] for i in rng.integers(0, len(months), len(months))]).mean())
        for _ in range(DRAWS)
    ]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _cm_metrics(y: np.ndarray, pred: np.ndarray, p: np.ndarray, r_vals: np.ndarray) -> dict:
    mask = np.asarray(pred, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(y, mask.astype(int), labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y) if len(y) else float("nan")
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    bal_acc = 0.5 * (tpr + tnr)
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    mcc = float(matthews_corrcoef(y, mask.astype(int))) if len(np.unique(mask)) > 1 else 0.0
    exp_r = float(np.nanmean(r_vals[mask])) if mask.sum() > 0 else float("nan")
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    pr_auc = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    return {
        "n": int(len(y)),
        "taken": int(mask.sum()),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "acc": acc,
        "bal_acc": bal_acc,
        "mcc": mcc,
        "prec": prec,
        "recall": tpr,
        "tnr": tnr,
        "auc": auc,
        "pr_auc": pr_auc,
        "exp_r": exp_r,
    }


def _fit_survive_model(train_all: pd.DataFrame, features: list[str]) -> lgb.Booster:
    """Predict P(not same_bar_loss) on all non-stopped rows before `yr`."""
    sub = train_all.loc[train_all["close_le_stop"] == 0].copy()
    y_surv = (~((sub["same_bar"] == 1) & (sub["y_bounce_any"] == 0))).astype(int).to_numpy()
    p = dict(LGB_PARAMS)
    p["seed"] = 23
    p["bagging_seed"] = 23
    p["feature_fraction_seed"] = 23
    p["data_random_seed"] = 23
    return lgb.train(
        p,
        lgb.Dataset(sub[features], label=y_surv, feature_name=features, free_raw_data=False),
        num_boost_round=150,
    )


def _select_gate(oof: pd.DataFrame) -> tuple[float, float]:
    """Pick (p_min, e_min) on 2019-2023 OOF to maximize MCC & (TP+TN) across all rows."""
    y = oof["y_bounce_any"].to_numpy(dtype=int)
    p = oof["p_joint"].to_numpy(dtype=float)
    rr = np.minimum(oof["touch_rr"].to_numpy(dtype=float), 15.0)
    ev = p * rr - (1.0 - p) - COST_R
    not_stopped = oof["close_le_stop"].to_numpy(dtype=int) == 0

    best_score = -1.0
    best_pair = (0.55, 0.25)
    for p_min in np.linspace(0.45, 0.68, 47):
        for e_min in (0.0, 0.25, 0.50, 0.75, 1.00):
            pred = (p >= p_min) & (ev >= e_min) & not_stopped
            if pred.sum() < 200 or pred.sum() > len(oof) * 0.70:
                continue
            mcc = matthews_corrcoef(y, pred)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            prec = tp / (tp + fp)
            if prec < 0.74:
                continue
            bal = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
            score = mcc + 0.5 * bal
            if score > best_score:
                best_score = score
                best_pair = (float(p_min), float(e_min))
    return best_pair


def main() -> None:
    df = pd.read_csv(FEATURES_PATH)
    df["decided_at"] = pd.to_datetime(df["decided_at"])
    df["return_close"] = pd.to_datetime(df["return_close"])
    df["y_bounce_any"] = df["y_bounce_any"].astype(int)
    if int(df["year"].max()) > 2023 or df["return_close"].max() >= CUTOFF_DATE:
        raise SystemExit("Refusing 2024+ rows in v2 OOF training")

    features = _select_features(df)
    print(f"Loaded {len(df)} pre-2024 rows with {len(features)} features", flush=True)

    parts = []
    fold_trees = []
    for yr in range(2019, 2024):
        train_all = df.loc[df["year"] < yr].copy()
        train_df = train_all.loc[(train_all["same_bar"] == 0) & (train_all["close_le_stop"] == 0)].copy()
        val_df = df.loc[df["year"] == yr].copy()
        lgb_models, lr_model, calibrator = _fit_fold_models(train_df, features)
        surv_model = _fit_survive_model(train_all, features)
        fold_trees.append(lgb_models[0][1])
        p_raw, p_cal = _predict_fold(val_df, features, lgb_models, lr_model, calibrator)
        p_surv = surv_model.predict(val_df[features])
        p_surv = np.where(val_df["close_le_stop"].to_numpy(int) == 1, 0.0, p_surv)
        p_joint = p_cal * p_surv
        part = val_df[
            ["symbol", "decided_at", "zone_start", "zone_end", "year", "y_bounce_any",
             "same_bar", "close_le_stop", "entry", "stop", "target", "touch_rr", "return_close"]
        ].copy()
        part["p_raw"] = p_raw
        part["p_cal"] = p_cal
        part["p_surv"] = p_surv
        part["p_joint"] = p_joint
        parts.append(part)
        print(f"  Fold {yr}: train_open={len(train_df)}, trees={lgb_models[0][1]}, val={len(val_df)}", flush=True)

    oof = pd.concat(parts, ignore_index=True)
    p_min, e_min = _select_gate(oof)
    rr_eff = np.minimum(oof["touch_rr"].to_numpy(dtype=float), 15.0)
    oof["ev_r"] = oof["p_joint"] * rr_eff - (1.0 - oof["p_joint"]) - COST_R
    oof["taken"] = (
        (oof["p_joint"] >= p_min)
        & (oof["ev_r"] >= e_min)
        & (oof["close_le_stop"] == 0)
    ).astype(int)
    oof["r_realized"] = _plan_r(oof)
    oof.to_csv(OUT_OOF, index=False)

    # Load testing checkpoint OOF for apples-to-apples comparison
    test_oof = pd.read_csv(TESTING_OOF_PATH)
    test_oof = test_oof.loc[test_oof["model"] == "return"].copy()
    test_oof["decided_at"] = pd.to_datetime(test_oof["decided_at"])
    comp = oof[["symbol", "decided_at", "zone_start", "zone_end", "same_bar"]].merge(
        test_oof, on=["symbol", "decided_at", "zone_start", "zone_end"], how="inner"
    )
    comp["taken"] = (comp["p"] >= 0.5372947304434341).astype(int)
    comp["r_realized"] = _plan_r(comp)

    lines = [
        f"v2 OOF (2019-2023) rows={len(oof)} features={len(features)} fold_trees={fold_trees}",
        f"Gate: p_joint >= {p_min:.4f} AND ev_r >= {e_min:.2f} AND close_le_stop == 0",
        "",
    ]

    for label, sub_v2, sub_old in (
        ("ALL (2019-2023)", oof, comp),
        ("OPEN ONLY (same_bar=0)", oof[oof["same_bar"] == 0], comp[comp["same_bar"] == 0]),
    ):
        m_old = _cm_metrics(
            sub_old["y_bounce_any"].to_numpy(int),
            sub_old["taken"].to_numpy(int),
            sub_old["p"].to_numpy(float),
            sub_old["r_realized"].to_numpy(float),
        )
        m_new = _cm_metrics(
            sub_v2["y_bounce_any"].to_numpy(int),
            sub_v2["taken"].to_numpy(int),
            sub_v2["p_joint"].to_numpy(float),
            sub_v2["r_realized"].to_numpy(float),
        )
        taken_v2 = sub_v2[sub_v2["taken"] == 1].copy()
        taken_v2["month"] = pd.to_datetime(taken_v2["return_close"]).dt.to_period("M")
        w_lo, w_hi = _month_ci(taken_v2, "y_bounce_any")
        r_lo, r_hi = _month_ci(taken_v2, "r_realized")

        lines.append(f"=== {label} ===")
        lines.append(
            f"  CHECKPOINT : n={m_old['n']} taken={m_old['taken']} | "
            f"TP={m_old['TP']} TN={m_old['TN']} FP={m_old['FP']} FN={m_old['FN']} | "
            f"Acc={m_old['acc']:.4f} BalAcc={m_old['bal_acc']:.4f} MCC={m_old['mcc']:.4f} | "
            f"Prec={m_old['prec']:.4f} AUC={m_old['auc']:.4f} PR-AUC={m_old['pr_auc']:.4f} ExpR={m_old['exp_r']:.3f}"
        )
        lines.append(
            f"  V2 MODEL   : n={m_new['n']} taken={m_new['taken']} | "
            f"TP={m_new['TP']} TN={m_new['TN']} FP={m_new['FP']} FN={m_new['FN']} | "
            f"Acc={m_new['acc']:.4f} BalAcc={m_new['bal_acc']:.4f} MCC={m_new['mcc']:.4f} | "
            f"Prec={m_new['prec']:.4f} [{w_lo:.4f},{w_hi:.4f}] AUC={m_new['auc']:.4f} PR-AUC={m_new['pr_auc']:.4f} ExpR={m_new['exp_r']:.3f} [{r_lo:.3f},{r_hi:.3f}]"
        )
        lines.append(
            f"  DELTA      : TP {m_new['TP']-m_old['TP']:+d}, TN {m_new['TN']-m_old['TN']:+d}, "
            f"TP+TN {(m_new['TP']+m_new['TN'])-(m_old['TP']+m_old['TN']):+d}, "
            f"MCC {m_new['mcc']-m_old['mcc']:+.4f}, AUC {m_new['auc']-m_old['auc']:+.4f}"
        )
        lines.append("")

    lines.append("=== YEAR-BY-YEAR V2 (ALL ROWS) ===")
    for yr, g in oof.groupby("year"):
        m_y = _cm_metrics(
            g["y_bounce_any"].to_numpy(int),
            g["taken"].to_numpy(int),
            g["p_joint"].to_numpy(float),
            g["r_realized"].to_numpy(float),
        )
        lines.append(
            f"  {yr}: n={m_y['n']} taken={m_y['taken']} TP={m_y['TP']} TN={m_y['TN']} FP={m_y['FP']} FN={m_y['FN']} "
            f"Acc={m_y['acc']:.4f} MCC={m_y['mcc']:.4f} Prec={m_y['prec']:.4f} AUC={m_y['auc']:.4f} ExpR={m_y['exp_r']:.3f}"
        )

    config = {
        "features": features,
        "p_min": p_min,
        "e_min": e_min,
        "cost_r": COST_R,
        "seeds": list(SEEDS),
        "lgb_params": LGB_PARAMS,
        "fold_trees": fold_trees,
    }
    OUT_CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    text = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
