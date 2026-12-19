"""Load a serialized V3 model bundle from disk and score new return-bar feature rows."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


class V3BounceModel:
    """Self-contained deployable V3 bounceback model loaded strictly from disk artifacts."""

    def __init__(self, bundle_dir: Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        meta = json.loads((self.bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
        self.features: list[str] = list(meta["features"])
        self.weights: list[float] = list(meta["weights"])
        self.p_std: float = float(meta["p_std"])
        self.p_a_plus: float = float(meta["p_a_plus"])
        self.e_min: float = float(meta["e_min"])
        self.cost_r: float = float(meta["cost_r"])
        self.seeds: list[int] = list(meta["seeds"])

        self.surv_lgb = lgb.Booster(model_file=str(self.bundle_dir / "surv_lgb.txt"))
        self.surv_cat = CatBoostClassifier()
        self.surv_cat.load_model(str(self.bundle_dir / "surv_cat.cbm"))

        self.open_lgb = [
            lgb.Booster(model_file=str(self.bundle_dir / f"open_lgb_seed{sd}.txt"))
            for sd in self.seeds
        ]
        self.open_cat = []
        for sd in self.seeds:
            cm = CatBoostClassifier()
            cm.load_model(str(self.bundle_dir / f"open_cat_seed{sd}.cbm"))
            self.open_cat.append(cm)

        self.open_lr = joblib.load(self.bundle_dir / "open_lr.joblib")
        self.open_mlp = [
            joblib.load(self.bundle_dir / f"open_mlp_seed{sd}.joblib")
            for sd in self.seeds
        ]
        self.calibrator = joblib.load(self.bundle_dir / "calibrator.joblib")

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features]
        stopped = df["close_le_stop"].to_numpy(dtype=int) == 1

        p_lgb = np.mean([m.predict(X) for m in self.open_lgb], axis=0)
        p_cat = np.mean([m.predict_proba(X)[:, 1] for m in self.open_cat], axis=0)
        p_lr = self.open_lr.predict_proba(X)[:, 1]
        p_mlp = np.mean([m.predict_proba(X)[:, 1] for m in self.open_mlp], axis=0)

        w = self.weights
        p_raw = w[0] * p_lgb + w[1] * p_cat + w[2] * p_lr + w[3] * p_mlp
        p_cal = self.calibrator.predict_proba(p_raw.reshape(-1, 1))[:, 1]
        p_raw = np.where(stopped, 0.0, p_raw)
        p_cal = np.where(stopped, 0.0, p_cal)

        p_surv = 0.55 * self.surv_lgb.predict(X) + 0.45 * self.surv_cat.predict_proba(X)[:, 1]
        p_surv = np.where(stopped, 0.0, p_surv)

        p_joint = p_cal * p_surv
        rr_eff = np.minimum(df["touch_rr"].to_numpy(dtype=float), 15.0)
        ev_r = p_joint * rr_eff - (1.0 - p_joint) - self.cost_r

        not_stopped = ~stopped
        taken = ((p_joint >= self.p_std) & (ev_r >= self.e_min) & not_stopped).astype(int)
        tier = np.where(
            (p_joint >= self.p_a_plus) & (ev_r >= self.e_min) & not_stopped,
            "A+",
            np.where(taken == 1, "STD", "SKIP"),
        )
        return pd.DataFrame(
            {
                "p_raw": p_raw,
                "p_cal": p_cal,
                "p_surv": p_surv,
                "p_joint": p_joint,
                "ev_r": ev_r,
                "taken": taken,
                "tier": tier,
            },
            index=df.index,
        )
