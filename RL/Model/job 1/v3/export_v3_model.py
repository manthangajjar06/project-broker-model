"""Serialize trained V3 model bundle(s) to disk and verify exact reload parity (< 1e-6)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from predict_v3 import V3BounceModel  # noqa: E402
from train_v3 import (  # noqa: E402
    SEEDS,
    fit_open_ensemble,
    fit_survive_ensemble,
    predict_open_ensemble,
    predict_survive_ensemble,
)

PRE2024_PATH = HERE / "v3_features_pre2024.csv"
CONFIG_PATH = HERE / "v3_config.json"
ARTIFACTS_DIR = HERE / "artifacts"


def save_bundle(
    out_dir: Path,
    open_bundle: dict,
    surv_bundle: dict,
    cfg: dict,
    trained_through: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    surv_bundle["lgb"].save_model(str(out_dir / "surv_lgb.txt"))
    surv_bundle["cat"].save_model(str(out_dir / "surv_cat.cbm"))

    for sd, m_lgb in zip(SEEDS, open_bundle["lgb_models"]):
        m_lgb.save_model(str(out_dir / f"open_lgb_seed{sd}.txt"))
    for sd, m_cat in zip(SEEDS, open_bundle["cat_models"]):
        m_cat.save_model(str(out_dir / f"open_cat_seed{sd}.cbm"))
    for sd, m_mlp in zip(SEEDS, open_bundle["mlp_models"]):
        joblib.dump(m_mlp, out_dir / f"open_mlp_seed{sd}.joblib")

    joblib.dump(open_bundle["lr_model"], out_dir / "open_lr.joblib")
    joblib.dump(open_bundle["calibrator"], out_dir / "calibrator.joblib")

    meta = {
        "trained_through": trained_through,
        "features": open_bundle["features"],
        "weights": open_bundle["weights"],
        "n_lgb": open_bundle["n_lgb"],
        "n_cat": open_bundle["n_cat"],
        "p_std": cfg["p_std"],
        "p_a_plus": cfg["p_a_plus"],
        "e_min": cfg["e_min"],
        "cost_r": cfg["cost_r"],
        "seeds": list(SEEDS),
    }
    (out_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    features = list(cfg["features"])

    train_all = pd.read_csv(PRE2024_PATH)
    train_all["decided_at"] = pd.to_datetime(train_all["decided_at"])
    train_all["return_close"] = pd.to_datetime(train_all["return_close"])
    train_all["y_bounce_any"] = train_all["y_bounce_any"].astype(int)
    if int(train_all["year"].max()) > 2023:
        raise SystemExit("Training data includes 2024+")

    train_open = train_all.loc[(train_all["same_bar"] == 0) & (train_all["close_le_stop"] == 0)].copy()
    print(f"Fitting locked holdout_bundle on pre-2024: open={len(train_open)}, all={len(train_all)}", flush=True)
    open_b = fit_open_ensemble(train_open, features)
    surv_b = fit_survive_ensemble(train_all, features)

    holdout_dir = ARTIFACTS_DIR / "holdout_bundle"
    save_bundle(holdout_dir, open_b, surv_b, cfg, trained_through="2023-12-31")

    # Verify exact reload parity on 50 sample rows
    sample = train_all.tail(50).copy()
    _, p_cal_mem = predict_open_ensemble(sample, open_b)
    p_surv_mem = predict_survive_ensemble(sample, surv_b)
    p_joint_mem = p_cal_mem * p_surv_mem

    reloaded = V3BounceModel(holdout_dir)
    pred_disk = reloaded.predict_df(sample)
    max_diff = float(np.max(np.abs(p_joint_mem - pred_disk["p_joint"].to_numpy())))
    if max_diff > 1e-6:
        raise SystemExit(f"PARITY FAIL: max_diff={max_diff}")
    print(f"PASS: saved {holdout_dir} (weights={[round(w, 3) for w in open_b['weights']]}, reload parity max_diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
