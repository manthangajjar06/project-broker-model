"""Walk-forward 2019-2023 training for Bounceback V3 (3-family calibrated ensemble).

Families (open-trade Stage 2):
  1. LightGBM (3 seeds, leaf-wise trees)
  2. CatBoost (3 seeds, symmetric/oblivious trees)
  3. Smooth Linear + Neural (LogisticRegression + regularized MLPClassifier)

Stage 1 (same-bar survival):
  LightGBM + CatBoost blend on `close_le_stop == 0` rows.

Zero 2024+ rows are read or touched. Compares strictly against `deps/v2_oof_scores.csv`.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
DEPS = HERE / "deps"
FEATURES_PATH = HERE / "v3_features_pre2024.csv"
V2_OOF_PATH = DEPS / "v2_oof_scores.csv"
OUT_OOF = HERE / "v3_oof_scores.csv"
OUT_REPORT = HERE / "v3_compare_report.txt"
OUT_CONFIG = HERE / "v3_config.json"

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
    "y_bounce",
    "mfe_r",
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
    "feature_fraction": 0.30,
    "bagging_fraction": 0.75,
    "bagging_freq": 1,
    "lambda_l2": 12.0,
    "verbosity": -1,
    "deterministic": True,
    "num_threads": 4,
}

CAT_PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
    "learning_rate": 0.025,
    "depth": 4,
    "l2_leaf_reg": 12.0,
    "subsample": 0.75,
    "rsm": 0.35,
    "bootstrap_type": "Bernoulli",
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": 4,
}


def _make_lr() -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("qt", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=23)),
            ("clf", LogisticRegression(C=0.03, max_iter=2000)),
        ]
    )


def _make_mlp(seed: int = 23) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("qt", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed)),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    alpha=3.0,
                    learning_rate_init=1e-3,
                    batch_size=64,
                    max_iter=300,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=15,
                    random_state=seed,
                ),
            ),
        ]
    )


def select_candidate_features(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c not in ID_COLUMNS and pd.api.types.is_numeric_dtype(df[c])
    ]


def prune_collinear_on_train(
    train_df: pd.DataFrame, features: list[str], corr_thresh: float = 0.98
) -> list[str]:
    """Drop zero-variance and near-duplicate (|r| > corr_thresh) features strictly on train_df."""
    X = train_df[features].copy()
    stds = X.std(numeric_only=True)
    alive = [c for c in features if pd.notna(stds.get(c)) and float(stds[c]) > 1e-12]
    if len(alive) <= 1:
        return alive
    corr = X[alive].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    drop = {col for col in upper.columns if (upper[col] > corr_thresh).any()}
    return [c for c in alive if c not in drop]


def _optimize_blend_weights(
    y: np.ndarray,
    preds_list: list[np.ndarray],
    prior: np.ndarray = np.array([0.40, 0.40, 0.13, 0.07]),
    reg: float = 0.02,
) -> np.ndarray:
    """Learn non-negative simplex blend weights on inner OOF minimizing log-loss + mild prior shrinkage."""
    P = np.column_stack(preds_list)

    def obj(w: np.ndarray) -> float:
        p = np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y, p) + reg * np.sum((w - prior) ** 2))

    res = minimize(
        obj,
        x0=prior.copy(),
        bounds=[(0.0, 1.0)] * len(preds_list),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def fit_survive_ensemble(
    train_all: pd.DataFrame, features: list[str]
) -> dict:
    """Stage 1: LightGBM + CatBoost survival ensemble on `close_le_stop == 0`."""
    sub = train_all.loc[train_all["close_le_stop"] == 0].copy()
    X_s = sub[features]
    y_s = (~((sub["same_bar"] == 1) & (sub["y_bounce_any"] == 0))).astype(int).to_numpy()

    p_lgb = dict(LGB_PARAMS)
    p_lgb.update(seed=23, bagging_seed=23, feature_fraction_seed=23, data_random_seed=23)
    m_lgb = lgb.train(
        p_lgb,
        lgb.Dataset(X_s, label=y_s, feature_name=features, free_raw_data=False),
        num_boost_round=160,
    )

    c_params = dict(CAT_PARAMS)
    c_params.update(iterations=240, random_seed=23)
    m_cat = CatBoostClassifier(**c_params)
    m_cat.fit(X_s, y_s)
    return {"lgb": m_lgb, "cat": m_cat, "features": features}


def predict_survive_ensemble(df: pd.DataFrame, surv_bundle: dict) -> np.ndarray:
    X = df[surv_bundle["features"]]
    p1 = surv_bundle["lgb"].predict(X)
    p2 = surv_bundle["cat"].predict_proba(X)[:, 1]
    p_surv = 0.55 * p1 + 0.45 * p2
    stopped = df["close_le_stop"].to_numpy(dtype=int) == 1
    return np.where(stopped, 0.0, p_surv)


def fit_open_ensemble(train_df: pd.DataFrame, features: list[str]) -> dict:
    """Stage 2: 3-family (LightGBM + CatBoost + Logistic + MLP) calibrated ensemble."""
    ordered = train_df.sort_values("return_close").reset_index(drop=True)
    y_ord = ordered["y_bounce_any"].astype(int).to_numpy()
    n = len(ordered)

    oof_lgb = np.zeros(n, dtype=float)
    oof_cat = np.zeros(n, dtype=float)
    oof_lr = np.zeros(n, dtype=float)
    oof_mlp = np.zeros(n, dtype=float)
    lgb_iters: list[int] = []
    cat_iters: list[int] = []

    skf = StratifiedKFold(n_splits=3, shuffle=False)
    for fit_idx, val_idx in skf.split(ordered[features], y_ord):
        X_f, y_f = ordered.iloc[fit_idx][features], y_ord[fit_idx]
        X_v, y_v = ordered.iloc[val_idx][features], y_ord[val_idx]

        # 1. LightGBM
        pl = dict(LGB_PARAMS)
        pl.update(seed=23, bagging_seed=23, feature_fraction_seed=23, data_random_seed=23)
        ml = lgb.train(
            pl,
            lgb.Dataset(X_f, label=y_f, free_raw_data=False),
            num_boost_round=650,
            valid_sets=[lgb.Dataset(X_v, label=y_v, free_raw_data=False)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        bl = int(np.clip(ml.best_iteration or 180, 70, 450))
        lgb_iters.append(bl)
        oof_lgb[val_idx] = ml.predict(X_v, num_iteration=bl)

        # 2. CatBoost
        pc = dict(CAT_PARAMS)
        pc.update(iterations=700, random_seed=23)
        mc = CatBoostClassifier(**pc)
        mc.fit(X_f, y_f, eval_set=(X_v, y_v), early_stopping_rounds=60, verbose=False)
        bc = int(np.clip((mc.get_best_iteration() or 220) + 1, 90, 550))
        cat_iters.append(bc)
        oof_cat[val_idx] = mc.predict_proba(X_v)[:, 1]

        # 3. Logistic Regression
        lr_i = _make_lr()
        lr_i.fit(X_f, y_f)
        oof_lr[val_idx] = lr_i.predict_proba(X_v)[:, 1]

        # 4. Regularized MLP
        mlp_i = _make_mlp(seed=23)
        mlp_i.fit(X_f, y_f)
        oof_mlp[val_idx] = mlp_i.predict_proba(X_v)[:, 1]

    n_lgb = int(np.clip(round(float(np.median(lgb_iters))), 80, 420))
    n_cat = int(np.clip(round(float(np.median(cat_iters))), 100, 520))

    weights = _optimize_blend_weights(y_ord, [oof_lgb, oof_cat, oof_lr, oof_mlp])
    blend_inner = (
        weights[0] * oof_lgb
        + weights[1] * oof_cat
        + weights[2] * oof_lr
        + weights[3] * oof_mlp
    )
    calibrator = LogisticRegression(C=1.0, max_iter=1000)
    calibrator.fit(blend_inner.reshape(-1, 1), y_ord)

    # Fit full models on all train_df
    X_tr = train_df[features]
    y_tr = train_df["y_bounce_any"].astype(int).to_numpy()

    lgb_models = []
    cat_models = []
    mlp_models = []
    for sd in SEEDS:
        pl = dict(LGB_PARAMS)
        pl.update(seed=sd, bagging_seed=sd, feature_fraction_seed=sd, data_random_seed=sd)
        b_lgb = lgb.train(
            pl,
            lgb.Dataset(X_tr, label=y_tr, feature_name=features, free_raw_data=False),
            num_boost_round=n_lgb,
        )
        lgb_models.append(b_lgb)

        pc = dict(CAT_PARAMS)
        pc.update(iterations=n_cat, random_seed=sd)
        b_cat = CatBoostClassifier(**pc)
        b_cat.fit(X_tr, y_tr)
        cat_models.append(b_cat)

        b_mlp = _make_mlp(seed=sd)
        b_mlp.fit(X_tr, y_tr)
        mlp_models.append(b_mlp)

    lr_full = _make_lr()
    lr_full.fit(X_tr, y_tr)

    return {
        "features": features,
        "lgb_models": lgb_models,
        "cat_models": cat_models,
        "lr_model": lr_full,
        "mlp_models": mlp_models,
        "calibrator": calibrator,
        "weights": weights.tolist(),
        "n_lgb": n_lgb,
        "n_cat": n_cat,
    }


def predict_open_ensemble(df: pd.DataFrame, bundle: dict) -> tuple[np.ndarray, np.ndarray]:
    X = df[bundle["features"]]
    p_lgb = np.mean([m.predict(X) for m in bundle["lgb_models"]], axis=0)
    p_cat = np.mean([m.predict_proba(X)[:, 1] for m in bundle["cat_models"]], axis=0)
    p_lr = bundle["lr_model"].predict_proba(X)[:, 1]
    p_mlp = np.mean([m.predict_proba(X)[:, 1] for m in bundle["mlp_models"]], axis=0)
    w = bundle["weights"]
    p_raw = w[0] * p_lgb + w[1] * p_cat + w[2] * p_lr + w[3] * p_mlp
    p_cal = bundle["calibrator"].predict_proba(p_raw.reshape(-1, 1))[:, 1]
    stopped = df["close_le_stop"].to_numpy(dtype=int) == 1
    return np.where(stopped, 0.0, p_raw), np.where(stopped, 0.0, p_cal)


def plan_r(df: pd.DataFrame) -> np.ndarray:
    risk = df["entry"].to_numpy(dtype=float) - df["stop"].to_numpy(dtype=float)
    reward = df["target"].to_numpy(dtype=float) - df["entry"].to_numpy(dtype=float)
    mult = np.minimum(np.where(risk > 0, reward / risk, np.nan), 20.0)
    y = df["y_bounce_any"].to_numpy(dtype=int)
    return np.where(y == 1, mult, -1.0)


def month_ci(df: pd.DataFrame, col: str) -> tuple[float, float]:
    months = [g[col].to_numpy(dtype=float) for _, g in df.groupby("month", sort=True)]
    if not months:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    means = [
        float(np.concatenate([months[i] for i in rng.integers(0, len(months), len(months))]).mean())
        for _ in range(DRAWS)
    ]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def cm_metrics(y: np.ndarray, pred: np.ndarray, p: np.ndarray, r_vals: np.ndarray) -> dict:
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
        "auc": auc,
        "pr_auc": pr_auc,
        "exp_r": exp_r,
    }


def select_two_tier_gates(oof: pd.DataFrame) -> tuple[float, float, float]:
    """Select (p_std, p_a_plus, e_min) strictly on 2019-2023 OOF."""
    y = oof["y_bounce_any"].to_numpy(dtype=int)
    p = oof["p_joint"].to_numpy(dtype=float)
    rr = np.minimum(oof["touch_rr"].to_numpy(dtype=float), 15.0)
    ev = p * rr - (1.0 - p) - COST_R
    not_stopped = oof["close_le_stop"].to_numpy(dtype=int) == 0

    best_score = -1.0
    best_std = (0.55, 0.0)
    for prec_floor in (0.76, 0.74):
        found = False
        for p_min in np.linspace(0.45, 0.70, 51):
            for e_min in (0.0, 0.25, 0.50, 0.75, 1.00):
                pred = (p >= p_min) & (ev >= e_min) & not_stopped
                if pred.sum() < 200 or pred.sum() > len(oof) * 0.70:
                    continue
                tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
                prec = tp / (tp + fp)
                if prec < prec_floor:
                    continue
                mcc = matthews_corrcoef(y, pred)
                bal = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
                score = mcc + 0.5 * bal
                if score > best_score:
                    best_score = score
                    best_std = (float(p_min), float(e_min))
                    found = True
        if found:
            break

    p_std, e_min = best_std
    # High-conviction A+ tier targeting >= 82% precision with max coverage (min 150 trades)
    p_a_plus = min(0.90, p_std + 0.12)
    for target_prec in (0.83, 0.82, 0.80):
        cands = []
        for p_hi in np.linspace(p_std + 0.02, 0.88, 87):
            pred = (p >= p_hi) & (ev >= e_min) & not_stopped
            if pred.sum() < 150:
                continue
            prec = float(y[pred].mean())
            if prec >= target_prec:
                cands.append((int(pred.sum()), float(p_hi), prec))
        if cands:
            cands.sort(key=lambda t: (-t[0], t[1]))
            p_a_plus = cands[0][1]
            break

    return p_std, p_a_plus, e_min


def main() -> None:
    df = pd.read_csv(FEATURES_PATH)
    df["decided_at"] = pd.to_datetime(df["decided_at"])
    df["return_close"] = pd.to_datetime(df["return_close"])
    df["y_bounce_any"] = df["y_bounce_any"].astype(int)
    if int(df["year"].max()) > 2023 or df["return_close"].max() >= CUTOFF_DATE:
        raise SystemExit("Refusing 2024+ rows in V3 OOF training")

    raw_features = select_candidate_features(df)
    print(f"Loaded {len(df)} pre-2024 rows with {len(raw_features)} candidate features", flush=True)

    parts = []
    fold_meta = []
    for yr in range(2019, 2024):
        train_all = df.loc[df["year"] < yr].copy()
        train_open = train_all.loc[(train_all["same_bar"] == 0) & (train_all["close_le_stop"] == 0)].copy()
        val_df = df.loc[df["year"] == yr].copy()

        fold_feats = prune_collinear_on_train(train_open, raw_features, corr_thresh=0.98)
        open_bundle = fit_open_ensemble(train_open, fold_feats)
        surv_bundle = fit_survive_ensemble(train_all, fold_feats)

        p_raw, p_cal = predict_open_ensemble(val_df, open_bundle)
        p_surv = predict_survive_ensemble(val_df, surv_bundle)
        p_joint = p_cal * p_surv

        part = val_df[
            [
                "symbol",
                "decided_at",
                "zone_start",
                "zone_end",
                "year",
                "y_bounce_any",
                "same_bar",
                "close_le_stop",
                "entry",
                "stop",
                "target",
                "touch_rr",
                "return_close",
            ]
        ].copy()
        part["p_raw"] = p_raw
        part["p_cal"] = p_cal
        part["p_surv"] = p_surv
        part["p_joint"] = p_joint
        parts.append(part)

        fm = {
            "year": yr,
            "n_features": len(fold_feats),
            "n_lgb": open_bundle["n_lgb"],
            "n_cat": open_bundle["n_cat"],
            "weights": [round(w, 3) for w in open_bundle["weights"]],
        }
        fold_meta.append(fm)
        print(f"  Fold {yr}: {fm} | val={len(val_df)}", flush=True)

    oof = pd.concat(parts, ignore_index=True)
    p_std, p_a_plus, e_min = select_two_tier_gates(oof)
    rr_eff = np.minimum(oof["touch_rr"].to_numpy(dtype=float), 15.0)
    oof["ev_r"] = oof["p_joint"] * rr_eff - (1.0 - oof["p_joint"]) - COST_R
    not_stopped = oof["close_le_stop"] == 0
    oof["taken"] = ((oof["p_joint"] >= p_std) & (oof["ev_r"] >= e_min) & not_stopped).astype(int)
    oof["tier"] = np.where(
        (oof["p_joint"] >= p_a_plus) & (oof["ev_r"] >= e_min) & not_stopped,
        "A+",
        np.where(oof["taken"] == 1, "STD", "SKIP"),
    )
    oof["r_realized"] = plan_r(oof)
    oof.to_csv(OUT_OOF, index=False)

    # Lock final pre-2024 pruned feature list for export & holdout
    full_open = df.loc[(df["same_bar"] == 0) & (df["close_le_stop"] == 0)].copy()
    locked_features = prune_collinear_on_train(full_open, raw_features, corr_thresh=0.98)

    # Load frozen V2 OOF from v3/deps for apples-to-apples comparison
    v2_oof = pd.read_csv(V2_OOF_PATH)
    v2_oof["decided_at"] = pd.to_datetime(v2_oof["decided_at"])

    lines = [
        f"V3 OOF (2019-2023) rows={len(oof)} candidate_feats={len(raw_features)} locked_feats={len(locked_features)}",
        f"STD Gate : p_joint >= {p_std:.4f} AND ev_r >= {e_min:.2f} AND close_le_stop == 0",
        f"A+  Gate : p_joint >= {p_a_plus:.4f} AND ev_r >= {e_min:.2f} AND close_le_stop == 0",
        f"Folds    : {fold_meta}",
        "",
    ]

    for label, sub_v3, sub_v2 in (
        ("ALL (2019-2023)", oof, v2_oof),
        ("OPEN ONLY (same_bar=0)", oof[oof["same_bar"] == 0], v2_oof[v2_oof["same_bar"] == 0]),
    ):
        m_v2 = cm_metrics(
            sub_v2["y_bounce_any"].to_numpy(int),
            sub_v2["taken"].to_numpy(int),
            sub_v2["p_joint"].to_numpy(float),
            sub_v2["r_realized"].to_numpy(float),
        )
        m_v3 = cm_metrics(
            sub_v3["y_bounce_any"].to_numpy(int),
            sub_v3["taken"].to_numpy(int),
            sub_v3["p_joint"].to_numpy(float),
            sub_v3["r_realized"].to_numpy(float),
        )
        tk = sub_v3[sub_v3["taken"] == 1].copy()
        tk["month"] = pd.to_datetime(tk["return_close"]).dt.to_period("M")
        w_lo, w_hi = month_ci(tk, "y_bounce_any")
        r_lo, r_hi = month_ci(tk, "r_realized")

        ap = sub_v3[sub_v3["tier"] == "A+"]
        ap_prec = float(ap["y_bounce_any"].mean()) if len(ap) else float("nan")
        ap_expr = float(ap["r_realized"].mean()) if len(ap) else float("nan")

        lines.append(f"=== {label} ===")
        lines.append(
            f"  V2 BASELINE : n={m_v2['n']} taken={m_v2['taken']} | "
            f"TP={m_v2['TP']} TN={m_v2['TN']} FP={m_v2['FP']} FN={m_v2['FN']} | "
            f"Acc={m_v2['acc']:.4f} BalAcc={m_v2['bal_acc']:.4f} MCC={m_v2['mcc']:.4f} | "
            f"Prec={m_v2['prec']:.4f} AUC={m_v2['auc']:.4f} PR-AUC={m_v2['pr_auc']:.4f} ExpR={m_v2['exp_r']:.3f}"
        )
        lines.append(
            f"  V3 MODEL    : n={m_v3['n']} taken={m_v3['taken']} | "
            f"TP={m_v3['TP']} TN={m_v3['TN']} FP={m_v3['FP']} FN={m_v3['FN']} | "
            f"Acc={m_v3['acc']:.4f} BalAcc={m_v3['bal_acc']:.4f} MCC={m_v3['mcc']:.4f} | "
            f"Prec={m_v3['prec']:.4f} [{w_lo:.4f},{w_hi:.4f}] AUC={m_v3['auc']:.4f} PR-AUC={m_v3['pr_auc']:.4f} ExpR={m_v3['exp_r']:.3f} [{r_lo:.3f},{r_hi:.3f}]"
        )
        lines.append(
            f"  V3 A+ TIER  : n_taken={len(ap)} ({len(ap)/len(sub_v3):.1%} cov) | Prec={ap_prec:.4f} | ExpR={ap_expr:.3f}"
        )
        lines.append(
            f"  DELTA vs V2 : Acc {m_v3['acc']-m_v2['acc']:+.4f}, MCC {m_v3['mcc']-m_v2['mcc']:+.4f}, "
            f"Prec {m_v3['prec']-m_v2['prec']:+.4f}, AUC {m_v3['auc']-m_v2['auc']:+.4f}, ExpR {m_v3['exp_r']-m_v2['exp_r']:+.3f}"
        )
        lines.append("")

    lines.append("=== YEAR-BY-YEAR V3 (ALL ROWS) ===")
    for yr, g in oof.groupby("year"):
        m_y = cm_metrics(
            g["y_bounce_any"].to_numpy(int),
            g["taken"].to_numpy(int),
            g["p_joint"].to_numpy(float),
            g["r_realized"].to_numpy(float),
        )
        ap_y = g[g["tier"] == "A+"]
        ap_p = float(ap_y["y_bounce_any"].mean()) if len(ap_y) else float("nan")
        lines.append(
            f"  {yr}: n={m_y['n']} taken={m_y['taken']} (A+={len(ap_y)}@{ap_p:.3f}) | "
            f"Acc={m_y['acc']:.4f} MCC={m_y['mcc']:.4f} Prec={m_y['prec']:.4f} AUC={m_y['auc']:.4f} ExpR={m_y['exp_r']:.3f}"
        )

    config = {
        "features": locked_features,
        "p_std": p_std,
        "p_a_plus": p_a_plus,
        "e_min": e_min,
        "cost_r": COST_R,
        "seeds": list(SEEDS),
        "lgb_params": LGB_PARAMS,
        "cat_params": CAT_PARAMS,
        "fold_meta": fold_meta,
    }
    OUT_CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    text = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
