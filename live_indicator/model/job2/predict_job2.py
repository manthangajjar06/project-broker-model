"""Standalone Independent Harness for New Job 2 (V2 Smart Entry-Exit Model).

Lives inside `RL/Model/inter model communication/job 2/` with zero external IMC imports.
Loads `model/imc_p4_lgb.txt` & `model/imc_p3_lgb.txt` (+ L2, ET, calibrators) and includes
the causal tight-SL / q85 sweep-floor alert check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

THIS_DIR: Path = Path(__file__).resolve().parent
MODEL_DIR: Path = THIS_DIR / "model"


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


class Job2SmartEntryExitModel:
    """Independent frozen Job 2 / V2 Smart Entry-Exit predictor (`P4_DECOUPLED` & `P3_25`)."""

    def __init__(self, model_dir: Path, meta: dict[str, Any]) -> None:
        self.model_dir = Path(model_dir)
        self.meta = meta
        self._heads: dict[str, dict[str, Any]] = {}
        for h_name, hm in meta["heads"].items():
            self._heads[h_name] = {
                "meta": hm,
                "booster": lgb.Booster(model_file=str(self.model_dir / hm["lgb_txt"])),
                "l2_pack": joblib.load(self.model_dir / hm["l2_joblib"]),
                "et": joblib.load(self.model_dir / hm["et_joblib"]),
                "cal_pack": joblib.load(self.model_dir / hm["cal_joblib"]),
            }

    @classmethod
    def load(cls, model_dir: Path = MODEL_DIR) -> "Job2SmartEntryExitModel":
        meta_p = Path(model_dir) / "job2_meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"Job 2 meta not found: {meta_p}")
        return cls(Path(model_dir), json.loads(meta_p.read_text(encoding="utf-8")))

    def predict(
        self,
        features: Mapping[str, Any],
        custom_entry: float | None = None,
        custom_sl: float | None = None,
        fill_datr: float | None = None,
        q85_sweep_floor: float | None = None,
    ) -> dict[str, Any]:
        row_df = pd.DataFrame([dict(features)])
        out: dict[str, Any] = {}
        for h_name, h in self._heads.items():
            hm = h["meta"]
            cols = hm["feature_cols"]
            meds = np.asarray(hm["medians"], dtype=np.float64)
            X = np.zeros((1, len(cols)), dtype=np.float64)
            for j, c in enumerate(cols):
                v = pd.to_numeric(row_df[c], errors="coerce").iloc[0] if c in row_df.columns else np.nan
                X[0, j] = float(v) if np.isfinite(v) else float(meds[j])

            lp = float(hm["prior_logit"])
            l2p = h["l2_pack"]
            Z = l2p["sc"].transform(l2p["qt"].transform(X))
            p_lgb = np.clip(h["booster"].predict(X), 1e-5, 1.0 - 1e-5)
            p_l2 = np.clip(l2p["l2"].predict_proba(Z)[:, 1], 1e-5, 1.0 - 1e-5)
            p_et = np.clip(h["et"].predict_proba(X)[:, 1], 1e-5, 1.0 - 1e-5)
            llr = float(((_logit(p_lgb) - lp) + (_logit(p_l2) - lp) + (_logit(p_et) - lp))[0] / 3.0)

            cp = h["cal_pack"]
            sh = float(cp["prior_shrink"])
            p_cal = float(np.clip((1.0 - sh) * cp["iso"].predict([llr])[0] + sh * float(cp["base_rate"]), 0.001, 0.999))
            out[f"{h_name}_llr"] = llr
            out[f"{h_name}_prob"] = p_cal

        sl_alert = False
        sl_alert_msg = "OK"
        if custom_entry is not None and custom_sl is not None and custom_entry > custom_sl:
            risk_px = float(custom_entry) - float(custom_sl)
            if fill_datr is not None and fill_datr > 0 and risk_px < 1.25 * float(fill_datr):
                sl_alert = True
                safe_sl = float(custom_entry) - 2.5 * float(fill_datr)
                sl_alert_msg = f"SL TOO TIGHT (<1.25x dATR): safer 2.5x dATR SL ~ {safe_sl:.2f}"
            elif q85_sweep_floor is not None and float(custom_sl) > float(q85_sweep_floor):
                sl_alert = True
                sl_alert_msg = f"SL ABOVE q85 SWEEP FLOOR ({float(q85_sweep_floor):.2f}): high stop-hunt risk"
        out["sl_alert"] = sl_alert
        out["sl_alert_msg"] = sl_alert_msg
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone Job 2 Smart Entry-Exit Model Harness")
    ap.add_argument("--self-test", action="store_true", help="Run standalone load & predict self-test")
    args = ap.parse_args()
    m = Job2SmartEntryExitModel.load()
    if args.self_test:
        res = m.predict({}, custom_entry=1000.0, custom_sl=995.0, fill_datr=20.0)
        assert 0.0 < res["imc_p4_prob"] < 1.0 and 0.0 < res["imc_p3_prob"] < 1.0
        assert res["sl_alert"] is True
        print(f"[job 2] STANDALONE SELF-TEST PASS: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
