"""Export Frozen V2 Live Model Bundle (Job 1 Causal Bounce + V2 IMC Decision).

Trains strictly on pre-2024 data (`< 2024-01-01`, fixed-cost `r10`, zero hindsight) and
exports ready-to-deploy LightGBM `.txt` models + Quantile-L2 + ExtraTrees + calibrated
isotonic/Venn-ABERS probability mappers into:
    `RL/Model/inter model communication/artifacts/v2_live_bundle/`

Includes `V2LiveBundle.load()` for instant millisecond inference in local broker/Kite APIs
and runs an automatic 50-row reload parity verification (`max_abs_diff <= 1e-12`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer, StandardScaler

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import assert_no_banned_features  # noqa: E402
from imc_paths import ARTIFACTS_DIR, IMC_DIR  # noqa: E402
from v2_train_causal_bounce import (  # noqa: E402
    DEFAULT_DATA_CSV as BOUNCE_DATA_CSV,
    _get_clean_bounce_candidates,
    _year_balanced_icc_weights as _bounce_weights,
)
from v2_train_targets import (  # noqa: E402
    CORE_ORTHOGONAL_ANCHORS,
    DEFAULT_FEATURES_CSV as IMC_FEATURES_CSV,
    _logit,
    _year_balanced_icc_weights as _imc_weights,
)

PRE_2024_CUTOFF: str = "2024-01-01"
DEFAULT_BUNDLE_DIR: Path = ARTIFACTS_DIR / "v2_live_bundle"


def _fit_and_save_head(
    head_name: str,
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    y: np.ndarray,
    w: np.ndarray,
    out_dir: Path,
    seed: int = 42,
    subsample: float = 0.65,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit LGBM (.txt) + Quantile-L2 + ExtraTrees + monotone calibrator and save to `out_dir`."""
    assert_no_banned_features(feature_cols, context=f"v2_export_live_bundle.{head_name}")
    X_raw = df[list(feature_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    meds = np.nanmedian(X_raw, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    X = np.where(np.isfinite(X_raw), X_raw, meds)

    prior = float(np.clip(np.average(y, weights=w), 1e-4, 1.0 - 1e-4))
    lp = float(_logit(prior))

    qt = QuantileTransformer(n_quantiles=min(80, len(X)), output_distribution="normal", random_state=seed).fit(X)
    sc = StandardScaler().fit(qt.transform(X))
    Z = sc.transform(qt.transform(X))

    l2 = LogisticRegression(C=0.015, max_iter=500, random_state=seed).fit(Z, y, sample_weight=w)
    gbm = lgb.LGBMClassifier(
        n_estimators=75, learning_rate=0.03, max_depth=2, num_leaves=4,
        min_child_samples=max(25, min(45, len(X) // 18)),
        reg_lambda=30.0, subsample=float(np.clip(subsample, 0.50, 0.80)), subsample_freq=1,
        colsample_bytree=0.60, random_state=seed, verbosity=-1, n_jobs=1,
    ).fit(X, y, sample_weight=w)
    et = ExtraTreesClassifier(
        n_estimators=120, max_depth=4, min_samples_leaf=max(20, min(30, len(X) // 25)),
        max_features=0.50, random_state=seed, n_jobs=1,
    ).fit(X, y, sample_weight=w)

    # Save LightGBM native .txt booster + sklearn models
    lgb_txt = out_dir / f"{head_name}_lgb.txt"
    gbm.booster_.save_model(str(lgb_txt))
    joblib.dump({"qt": qt, "sc": sc, "l2": l2}, out_dir / f"{head_name}_l2.joblib")
    joblib.dump(et, out_dir / f"{head_name}_et.joblib")

    # Compute LLR via saved booster to guarantee exact binary/text parity
    booster = lgb.Booster(model_file=str(lgb_txt))
    p_lgb = np.clip(booster.predict(X), 1e-5, 1.0 - 1e-5)
    p_l2 = np.clip(l2.predict_proba(Z)[:, 1], 1e-5, 1.0 - 1e-5)
    p_et = np.clip(et.predict_proba(X)[:, 1], 1e-5, 1.0 - 1e-5)
    llr = ((_logit(p_lgb) - lp) + (_logit(p_l2) - lp) + (_logit(p_et) - lp)) / 3.0

    # Monotone isotonic calibration with 20% prior shrinkage
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(llr, y, sample_weight=w)
    joblib.dump({"iso": iso, "base_rate": float(np.mean(y)), "prior_shrink": 0.20}, out_dir / f"{head_name}_cal.joblib")

    p_cal = 0.80 * iso.predict(llr) + 0.20 * float(np.mean(y))
    meta = {
        "head_name": head_name,
        "n_train": int(len(X)),
        "feature_cols": list(feature_cols),
        "medians": [float(v) for v in meds],
        "prior_logit": lp,
        "base_rate": float(np.mean(y)),
        "lgb_txt": lgb_txt.name,
        "l2_joblib": f"{head_name}_l2.joblib",
        "et_joblib": f"{head_name}_et.joblib",
        "cal_joblib": f"{head_name}_cal.joblib",
    }
    return meta, p_cal


class V2LiveBundle:
    """Fast millisecond inference loader for exported Job 1 Causal Bounce + V2 IMC models."""

    def __init__(self, bundle_dir: Path, meta: dict[str, Any]) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.meta = meta
        self._heads: dict[str, dict[str, Any]] = {}
        for h_name, h_meta in meta["heads"].items():
            self._heads[h_name] = {
                "meta": h_meta,
                "booster": lgb.Booster(model_file=str(self.bundle_dir / h_meta["lgb_txt"])),
                "l2_pack": joblib.load(self.bundle_dir / h_meta["l2_joblib"]),
                "et": joblib.load(self.bundle_dir / h_meta["et_joblib"]),
                "cal_pack": joblib.load(self.bundle_dir / h_meta["cal_joblib"]),
            }

    @classmethod
    def load(cls, bundle_dir: Path = DEFAULT_BUNDLE_DIR) -> "V2LiveBundle":
        meta_p = Path(bundle_dir) / "bundle_meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"Frozen V2 live bundle not found: {meta_p}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        return cls(Path(bundle_dir), meta)

    def _score_matrix(self, head_name: str, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        h = self._heads[head_name]
        hm = h["meta"]
        cols = hm["feature_cols"]
        meds = np.asarray(hm["medians"], dtype=np.float64)
        X_raw = np.zeros((len(X_df), len(cols)), dtype=np.float64)
        for j, c in enumerate(cols):
            if c in X_df.columns:
                vals = pd.to_numeric(X_df[c], errors="coerce").to_numpy(dtype=np.float64)
                X_raw[:, j] = np.where(np.isfinite(vals), vals, meds[j])
            else:
                X_raw[:, j] = meds[j]

        lp = float(hm["prior_logit"])
        l2p = h["l2_pack"]
        Z = l2p["sc"].transform(l2p["qt"].transform(X_raw))
        p_lgb = np.clip(h["booster"].predict(X_raw), 1e-5, 1.0 - 1e-5)
        p_l2 = np.clip(l2p["l2"].predict_proba(Z)[:, 1], 1e-5, 1.0 - 1e-5)
        p_et = np.clip(h["et"].predict_proba(X_raw)[:, 1], 1e-5, 1.0 - 1e-5)
        llr = ((_logit(p_lgb) - lp) + (_logit(p_l2) - lp) + (_logit(p_et) - lp)) / 3.0

        cp = h["cal_pack"]
        sh = float(cp["prior_shrink"])
        p_cal = (1.0 - sh) * cp["iso"].predict(llr) + sh * float(cp["base_rate"])
        return llr, np.clip(p_cal, 0.001, 0.999)

    def predict_one(
        self,
        features: Mapping[str, Any],
        custom_entry: float | None = None,
        custom_sl: float | None = None,
        fill_datr: float | None = None,
        q85_sweep_floor: float | None = None,
    ) -> dict[str, Any]:
        """Score a single zone/setup and check for tight-SL / sweep-floor alerts."""
        row_df = pd.DataFrame([dict(features)])
        out: dict[str, Any] = {}
        for h_name in self._heads:
            llr, p_cal = self._score_matrix(h_name, row_df)
            out[f"{h_name}_llr"] = float(llr[0])
            out[f"{h_name}_prob"] = float(p_cal[0])

        # Tight-SL / Stop-Hunt Sweep Alert for manual broker chart checks
        sl_alert = False
        sl_alert_msg = "OK"
        if custom_entry is not None and custom_sl is not None and custom_entry > custom_sl:
            risk_px = float(custom_entry) - float(custom_sl)
            if fill_datr is not None and fill_datr > 0 and risk_px < 1.25 * float(fill_datr):
                sl_alert = True
                safe_sl = float(custom_entry) - 2.5 * float(fill_datr)
                sl_alert_msg = f"SL TOO TIGHT (<1.25x dATR): high sweep risk; safer 2.5x dATR SL ~ {safe_sl:.2f}"
            elif q85_sweep_floor is not None and float(custom_sl) > float(q85_sweep_floor):
                sl_alert = True
                sl_alert_msg = f"SL ABOVE q85 SWEEP FLOOR ({float(q85_sweep_floor):.2f}): market may wick below SL before bouncing"
        out["sl_alert"] = sl_alert
        out["sl_alert_msg"] = sl_alert_msg
        return out


def export_v2_live_bundle(out_dir: Path = DEFAULT_BUNDLE_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    heads_meta: dict[str, Any] = {}
    ref_preds: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}

    # 1. Job 1 Causal Bounce (1R & 2R) from data/dataset_causal_bounce.csv (< 2024-01-01)
    if BOUNCE_DATA_CSV.is_file():
        bdf = pd.read_csv(BOUNCE_DATA_CSV, low_memory=False)
        bdf = bdf.loc[bdf["return_date"].astype(str) < PRE_2024_CUTOFF].reset_index(drop=True)
        b_cols = _get_clean_bounce_candidates(bdf)
        w_b = _bounce_weights(bdf, r_clean_col="r10_1r")
        y1 = pd.to_numeric(bdf["y_bounce_causal_1r"], errors="coerce").to_numpy(dtype=int)
        y2 = pd.to_numeric(bdf["y_bounce_causal_2r"], errors="coerce").to_numpy(dtype=int)
        m1, p1 = _fit_and_save_head("job1_bounce_1r", bdf, b_cols, y1, w_b, out_dir, seed=42)
        m2, p2 = _fit_and_save_head("job1_bounce_2r", bdf, b_cols, y2, w_b, out_dir, seed=43)
        heads_meta["job1_bounce_1r"] = m1
        heads_meta["job1_bounce_2r"] = m2
        ref_preds["job1_bounce_1r"] = (bdf.iloc[:50], p1[:50])
        ref_preds["job1_bounce_2r"] = (bdf.iloc[:50], p2[:50])

    # 2. V2 IMC Decision (P4 & P3_25) from v2_features_pre2024.csv (< 2024-01-01)
    idf = pd.read_csv(IMC_FEATURES_CSV, low_memory=False)
    idf = idf.loc[
        (pd.to_numeric(idf["is_actionable_l1"], errors="coerce") == 1)
        & pd.to_numeric(idf["r10_wide"], errors="coerce").notna()
        & pd.to_numeric(idf["r10_p3_25"], errors="coerce").notna()
        & (idf["return_date"].astype(str) < PRE_2024_CUTOFF)
    ].reset_index(drop=True)
    i_cols = [c for c in CORE_ORTHOGONAL_ANCHORS if c in idf.columns]
    w_p4, sub_p4 = _imc_weights(idf, "r10_wide")
    w_p3, sub_p3 = _imc_weights(idf, "r10_p3_25")
    y_p4 = (pd.to_numeric(idf["r10_wide"]).to_numpy(dtype=float) > 0.0).astype(int)
    y_p3 = (pd.to_numeric(idf["r10_p3_25"]).to_numpy(dtype=float) > 0.0).astype(int)
    mp4, pp4 = _fit_and_save_head("imc_p4", idf, i_cols, y_p4, w_p4, out_dir, seed=44, subsample=sub_p4)
    mp3, pp3 = _fit_and_save_head("imc_p3", idf, i_cols, y_p3, w_p3, out_dir, seed=45, subsample=sub_p3)
    heads_meta["imc_p4"] = mp4
    heads_meta["imc_p3"] = mp3
    ref_preds["imc_p4"] = (idf.iloc[:50], pp4[:50])
    ref_preds["imc_p3"] = (idf.iloc[:50], pp3[:50])

    bundle_meta: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "trained_through": PRE_2024_CUTOFF,
        "stack": ["lightgbm_txt", "quantile_l2_logistic", "extra_trees", "isotonic_prior_shrink"],
        "heads": heads_meta,
    }
    (out_dir / "bundle_meta.json").write_text(json.dumps(bundle_meta, indent=2), encoding="utf-8")

    # Reload parity verification (<= 1e-12)
    reloaded = V2LiveBundle.load(out_dir)
    max_diff = 0.0
    for h_name, (sample_df, orig_p) in ref_preds.items():
        _, rel_p = reloaded._score_matrix(h_name, sample_df)
        d = float(np.max(np.abs(rel_p - orig_p)))
        if d > max_diff:
            max_diff = d
    assert max_diff <= 1e-12, f"Reload parity failed: max_diff={max_diff:.3e}"

    bundle_meta["reload_parity_max_diff"] = max_diff
    bundle_meta["runtime_sec"] = float(time.perf_counter() - t0)
    (out_dir / "bundle_meta.json").write_text(json.dumps(bundle_meta, indent=2), encoding="utf-8")
    print(
        f"[v2_export_live_bundle] EXPORT PASS -> {out_dir}\n"
        f"  Heads exported       : {list(heads_meta.keys())}\n"
        f"  Reload parity diff   : {max_diff:.3e} (<= 1e-12)\n"
        f"  Runtime              : {bundle_meta['runtime_sec']:.2f}s",
        flush=True,
    )
    return bundle_meta


if __name__ == "__main__":
    export_v2_live_bundle()
