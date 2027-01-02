"""Unified Strictly-Causal Inference Module for ``RL/Model/testing 2.0 job 2/`` (Run #5).

Loads a serialized 20-head bundle (`artifacts/holdout_bundle/` or `artifacts/live_bundle/`) and scores:
  1. `predict_a5r(appr_df)`          -> Approach-time locked A5-R Entry/SL, decoupled `target_safe` &
                                        `target_runner`, inner-CV CQR Sweep-Risk, High-Precision Skip,
                                        and forward-only Causal HMM
  2. `predict_causal_bounce(cb_df)`  -> Bounce V5 Live-Swing Native (`cb_swing_p4_p`, `cb_swing_run_p`,
                                        `cb_swing_ev_reg`, `cb_swing_ev_cal`, separate `cb_p_bounce`),
                                        consistent regime + anti-chasing gate, monotonic `STD/A+/A++`
                                        tiers, constant-rupee swing sizing x conviction sizing, &
                                        per-trade `shap_top_reasons`
  3. `predict_exit_v2(cb_scored_df)` -> Exit V3 pure post-touch monotonic survival (`0.5R..2.0R`),
                                        inner-CV CQR Live MFE `q25/q50/q75`, live `runner_score`, &
                                        DUAL customer risk profiles side-by-side (`P4_SWING_SAFE` default
                                        + `P3_SWING_RUNNER` max-ExpR profile)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except ImportError:
    CatBoostClassifier = None  # type: ignore[assignment]
    CatBoostRegressor = None  # type: ignore[assignment]

try:
    import xgboost as xgb
except ImportError:
    xgb = None  # type: ignore[assignment]

HERE = Path(__file__).resolve().parent
RL = HERE.parents[1]
if not (RL / "entry.py").exists():
    for parent in HERE.parents:
        if (parent / "entry.py").exists():
            RL = parent
            break
for p in (str(RL), str(HERE / "deps"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from anchors_sim import (  # noqa: E402
    compute_swing_vol_size_mult_array,
    generate_wide_candidate_grid,
)
from approach_features import build_nifty_regime_series  # noqa: E402
from quant_ml_utils import (  # noqa: E402
    HMM_FEATURE_COLS,
    CausalMarketHMM,
    apply_calibrator,
    apply_cqr_offsets,
    attach_hmm_features_to_frame,
    blend_logit_probs,
    extract_lgb_top_reasons,
    predict_l2_logistic_head,
    predict_ridge_regressor_head,
)
from train_a5r import (  # noqa: E402
    SWEEP_QUANTILES,
    select_a5r_candidates,
)
from train_causal_bounce import (  # noqa: E402
    CLEAN_SLIP_MAX_R,
    apply_causal_tiers,
    apply_regime_and_chasing_gate,
    apply_stage2_policy,
    compute_causal_percentile_ranks,
    compute_conviction_sizing,
)
from train_exit_v2 import (  # noqa: E402
    ACTION_LABELS,
    MFE_QUANTILES,
    apply_exit_policy,
    chain_live_survival_probs,
    compute_runner_score,
)


def _load_bin_head(head_dir: Path) -> dict[str, Any]:
    meta = json.loads((head_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("const") is not None:
        return {
            "lgb": [],
            "cat": [],
            "xgb": [],
            "lr": None,
            "weights": {"lgb": 1.0},
            "w": 1.0,
            "blend_space": str(meta.get("blend_space", "logit")),
            "cal": None,
            "cal_mode": "identity",
            "temp_t": 1.0,
            "const": float(meta["const"]),
            "feature_names": meta.get("feature_names", []),
        }
    lgb_models = [lgb.Booster(model_file=str(p)) for p in sorted(head_dir.glob("lgb_*.txt"))]
    cat_models = []
    if CatBoostClassifier is not None:
        for p in sorted(head_dir.glob("cat_*.cbm")):
            m = CatBoostClassifier()
            m.load_model(str(p))
            cat_models.append(m)
    xgb_models = []
    if xgb is not None:
        for p in sorted(head_dir.glob("xgb_*.json")):
            b = xgb.Booster()
            b.load_model(str(p))
            xgb_models.append(b)
    lr_p = head_dir / "lr.joblib"
    lr_model = joblib.load(lr_p) if lr_p.is_file() else None
    cal_p = head_dir / "cal.joblib"
    cal = joblib.load(cal_p) if cal_p.is_file() else None
    weights = meta.get("weights") or {"lgb": float(meta.get("w", 0.5)), "cat": 1.0 - float(meta.get("w", 0.5))}
    return {
        "lgb": lgb_models,
        "cat": cat_models,
        "xgb": xgb_models,
        "lr": lr_model,
        "weights": weights,
        "w": float(meta.get("w", 0.5)),
        "blend_space": str(meta.get("blend_space", "logit")),
        "cal": cal,
        "cal_mode": str(meta.get("cal_mode", "identity")),
        "temp_t": float(meta.get("temp_t", 1.0)),
        "const": None,
        "feature_names": meta.get("feature_names", []),
    }


def _pred_bin_head(head: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    if head.get("const") is not None or not head.get("lgb"):
        return np.full(len(X), float(head.get("const", 0.5)), dtype=float)
    preds: dict[str, np.ndarray] = {"lgb": np.mean([m.predict(X) for m in head["lgb"]], axis=0)}
    if head.get("lr") is not None:
        preds["lr"] = predict_l2_logistic_head(head["lr"], X)
    if head.get("cat"):
        preds["cat"] = np.mean([m.predict_proba(X)[:, 1] for m in head["cat"]], axis=0)
    if head.get("xgb"):
        xgb_preds = []
        for b in head["xgb"]:
            fnames = b.feature_names
            Xm = X[fnames] if (fnames and all(f in X.columns for f in fnames)) else X
            xgb_preds.append(np.asarray(b.predict(xgb.DMatrix(Xm)), dtype=float))
        preds["xgb"] = np.mean(xgb_preds, axis=0)

    weights = head.get("weights") or {"lgb": float(head.get("w", 0.5))}
    if head.get("blend_space", "logit") == "logit":
        raw = blend_logit_probs(preds, weights)
    else:
        active = [(k, float(weights.get(k, 0.0)), preds[k]) for k in preds]
        tot = sum(max(w, 0.0) for _, w, _ in active)
        if tot <= 1e-12:
            tot = float(len(active))
            active = [(k, 1.0, p) for k, _, p in active]
        raw = np.zeros(len(X), dtype=float)
        for _, w, p in active:
            raw += (max(w, 0.0) / tot) * p
        raw = np.clip(raw, 1e-5, 1.0 - 1e-5)
    return apply_calibrator(head.get("cal"), str(head.get("cal_mode", "identity")), raw, temp_t=float(head.get("temp_t", 1.0)))


def _load_reg_head(head_dir: Path) -> dict[str, Any]:
    meta = json.loads((head_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("const") is not None:
        return {"lgb": [], "ridge": None, "weights": {"lgb": 0.5, "ridge": 0.5}, "const": float(meta["const"])}
    lgb_models = [lgb.Booster(model_file=str(p)) for p in sorted(head_dir.glob("lgb_*.txt"))]
    ridge_p = head_dir / "ridge.joblib"
    ridge_m = joblib.load(ridge_p) if ridge_p.is_file() else None
    return {
        "lgb": lgb_models,
        "ridge": ridge_m,
        "weights": meta.get("weights", {"lgb": 0.5, "ridge": 0.5}),
        "const": None,
        "feature_names": meta.get("feature_names", []),
    }


def _pred_reg_head(head: dict[str, Any], X: pd.DataFrame, lo: float = -1.5, hi: float = 3.0) -> np.ndarray:
    if head.get("const") is not None or not head.get("lgb"):
        return np.full(len(X), float(head.get("const", 0.0)), dtype=float)
    w = head.get("weights", {"lgb": 0.5, "ridge": 0.5})
    p_lgb = np.mean([m.predict(X) for m in head["lgb"]], axis=0)
    if head.get("ridge") is not None:
        p_rdg = predict_ridge_regressor_head(head["ridge"], X)
        out = float(w.get("lgb", 0.5)) * p_lgb + float(w.get("ridge", 0.5)) * p_rdg
    else:
        out = p_lgb
    return np.clip(out, lo, hi)


def _load_quant_head(head_dir: Path) -> dict[str, Any]:
    meta = json.loads((head_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("const") is not None:
        return {"lgb": [], "cat": [], "xgb": [], "const": float(meta["const"])}
    lgb_models = [lgb.Booster(model_file=str(p)) for p in sorted(head_dir.glob("lgb_*.txt"))]
    cat_models = []
    if CatBoostRegressor is not None:
        for p in sorted(head_dir.glob("cat_*.cbm")):
            m = CatBoostRegressor()
            m.load_model(str(p))
            cat_models.append(m)
    xgb_models = []
    if xgb is not None:
        for p in sorted(head_dir.glob("xgb_*.json")):
            b = xgb.Booster()
            b.load_model(str(p))
            xgb_models.append(b)
    return {"lgb": lgb_models, "cat": cat_models, "xgb": xgb_models, "const": None}


def _pred_quant_head(head: dict[str, Any], X: pd.DataFrame, lo: float, hi: float) -> np.ndarray:
    if head.get("const") is not None or not head.get("lgb"):
        return np.full(len(X), float(head.get("const", lo)), dtype=float)
    parts = [np.mean([m.predict(X) for m in head["lgb"]], axis=0)]
    if head.get("cat"):
        parts.append(np.mean([m.predict(X) for m in head["cat"]], axis=0))
    if head.get("xgb"):
        xgb_preds = []
        for b in head["xgb"]:
            fnames = b.feature_names
            Xm = X[fnames] if (fnames and all(f in X.columns for f in fnames)) else X
            xgb_preds.append(np.asarray(b.predict(xgb.DMatrix(Xm)), dtype=float))
        parts.append(np.mean(xgb_preds, axis=0))
    return np.clip(np.mean(parts, axis=0), lo, hi)


class TestingJob2Model:
    """Self-contained Run #5 closed-loop inference engine (`A5-R -> Bounce V5 -> Exit V3`)."""

    def __init__(self, bundle_dir: Path, regime_obs: pd.DataFrame | None = None) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.a5r_cfg = json.loads((self.bundle_dir / "a5r_config.json").read_text(encoding="utf-8"))
        self.cb_cfg = json.loads((self.bundle_dir / "causal_bounce_config.json").read_text(encoding="utf-8"))
        self.exit_cfg = json.loads((self.bundle_dir / "exit_v2_config.json").read_text(encoding="utf-8"))

        hmm_p = self.bundle_dir / "hmm_regime.json"
        self.hmm = CausalMarketHMM.load_json(hmm_p) if hmm_p.is_file() else None
        self._regime_obs = regime_obs
        self._hmm_map: dict[str, dict[str, float]] | None = None

        cqr_p = self.bundle_dir / "cqr_offsets.json"
        cqr_file = json.loads(cqr_p.read_text(encoding="utf-8")) if cqr_p.is_file() else {}
        self.cqr_sweep_cfg = cqr_file.get("cqr_sweep_cfg", self.a5r_cfg.get("cqr_sweep_cfg"))
        self.cqr_mfe_cfg = cqr_file.get("cqr_mfe_cfg", self.exit_cfg.get("cqr_mfe_cfg"))

        # Stage 1 (8 heads)
        self.h_bad = _load_bin_head(self.bundle_dir / "a5r_bad")
        self.h_sweep = _load_bin_head(self.bundle_dir / "a5r_sweep")
        self.q_sweep = {
            q: _load_quant_head(self.bundle_dir / f"a5r_sweep_q{int(round(q * 100))}")
            for q in SWEEP_QUANTILES
        }
        self.h_ev_fill = _load_bin_head(self.bundle_dir / "a5r_ev_fill")
        self.h_ev_win = _load_bin_head(self.bundle_dir / "a5r_ev_win")
        sh_dir = self.bundle_dir / "a5r_ev_sh"
        self.h_ev_sh = _load_bin_head(sh_dir) if (sh_dir / "meta.json").is_file() else None

        # Stage 2 (4 separate heads)
        self.h_cb_plan = _load_bin_head(self.bundle_dir / "causal_bounce")
        self.h_cb_swing_p4 = _load_bin_head(self.bundle_dir / "causal_bounce_swing_p4")
        self.h_cb_swing_run = _load_bin_head(self.bundle_dir / "causal_bounce_swing_run")
        self.h_cb_ev_reg = _load_reg_head(self.bundle_dir / "causal_bounce_ev_reg")

        # Stage 3 Exit V4 (3 Inner-CV CQR Live MFE Quantiles; optional legacy ML survival heads)
        def _maybe_load_bin(sub_name: str):
            p = self.bundle_dir / sub_name
            return _load_bin_head(p) if (p / "meta.json").is_file() else None

        self.h_050 = _maybe_load_bin("exit_h050")
        self.h_100 = _maybe_load_bin("exit_h100")
        self.h_150 = _maybe_load_bin("exit_h150")
        self.h_200 = _maybe_load_bin("exit_h200")
        self.h_rev = _maybe_load_bin("exit_hrev")
        self.q_mfe = {
            q: _load_quant_head(self.bundle_dir / f"exit_mfe_q{int(round(q * 100))}")
            for q in MFE_QUANTILES
        }

    def _ensure_hmm_map(self) -> dict[str, dict[str, float]]:
        if self._hmm_map is not None:
            return self._hmm_map
        if self.hmm is None:
            self._hmm_map = {}
            return self._hmm_map
        if self._regime_obs is None:
            self._regime_obs = build_nifty_regime_series()
        self._hmm_map = self.hmm.filter_forward_only(self._regime_obs)
        return self._hmm_map

    def _maybe_attach_hmm(self, df: pd.DataFrame, date_col: str, required_feats: list[str]) -> pd.DataFrame:
        needs_hmm = any(c in required_feats for c in HMM_FEATURE_COLS)
        if not needs_hmm:
            return df
        missing = any(c not in df.columns for c in HMM_FEATURE_COLS)
        if not missing and df[list(HMM_FEATURE_COLS)].notna().any().all():
            return df
        hmm_map = self._ensure_hmm_map()
        if date_col in df.columns:
            return attach_hmm_features_to_frame(df, hmm_map, date_col=date_col)
        out = df.copy()
        for c in HMM_FEATURE_COLS:
            if c not in out.columns:
                out[c] = np.nan
        return out

    def predict_a5r(
        self,
        appr_df: pd.DataFrame,
        policy_override: dict | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        a5r_feats = self.a5r_cfg["a5r_feature_cols"]
        ev_feats = self.a5r_cfg["ev_feature_cols"]
        df = self._maybe_attach_hmm(appr_df.copy().reset_index(drop=True), "appr_date", a5r_feats)
        X_zone = df[a5r_feats]

        df["a5r_p_bad"] = _pred_bin_head(self.h_bad, X_zone)
        df["a5r_skip_pred"] = (df["a5r_p_bad"] >= float(self.a5r_cfg["bad_entry_cutoff"])).astype(int)
        df["a5r_p_sweep"] = _pred_bin_head(self.h_sweep, X_zone)

        q_raw_cols = [_pred_quant_head(self.q_sweep[q], X_zone, 0.0, 2.5) for q in SWEEP_QUANTILES]
        q_raw_sorted = np.sort(np.column_stack(q_raw_cols), axis=1)
        q_raw_map = {}
        for idx_q, q in enumerate(SWEEP_QUANTILES):
            q_raw_map[q] = q_raw_sorted[:, idx_q]
            df[f"a5r_q{int(round(q * 100))}_sweep_atr_raw"] = q_raw_sorted[:, idx_q]
        q_cqr_map = apply_cqr_offsets(
            q_raw_map,
            SWEEP_QUANTILES,
            self.cqr_sweep_cfg,
            vol_scale=df["vol_ratio_2h"].to_numpy(float) if "vol_ratio_2h" in df.columns else None,
            lo=0.0,
            hi=2.5,
        )
        for q in SWEEP_QUANTILES:
            df[f"a5r_q{int(round(q * 100))}_sweep_atr"] = q_cqr_map[q]

        cand_rows = []
        for z_idx, r in df.iterrows():
            anchors = {
                "uoc_body_hi": float(r["uoc_body_hi"]),
                "uoc_high": float(r["uoc_high"]),
                "body_hi_03d": float(r["body_hi_03d"]),
                "true_zone_low": float(r["true_zone_low"]),
                "near_swing_low": float(r["near_swing_low"]),
                "has_near_swing": float(r["has_near_swing"]) if "has_near_swing" in r and pd.notna(r["has_near_swing"]) else 0.0,
                "target_anchor": float(r["target_anchor"]),
                "birth_datr": float(r["birth_datr"]),
            }
            for c in generate_wide_candidate_grid(anchors, float(r["appr_atr2h"]), float(r["appr_datr"])):
                cand_rows.append({"zone_idx": int(z_idx), **c})
        cand_df = pd.DataFrame(cand_rows)

        base_merge = [c for c in ev_feats if c in df.columns and c not in cand_df.columns]
        cand_full = cand_df.merge(df[base_merge], left_on="zone_idx", right_index=True, how="left")

        X_ev = cand_full[ev_feats]
        cand_full["pred_p_fill"] = _pred_bin_head(self.h_ev_fill, X_ev)
        cand_full["pred_p_win"] = _pred_bin_head(self.h_ev_win, X_ev)
        cand_full["pred_p_sh"] = _pred_bin_head(self.h_ev_sh, X_ev) if self.h_ev_sh is not None else 0.0

        pol = policy_override or self.a5r_cfg["selected_policy"]
        chosen = select_a5r_candidates(cand_full, df, pol)

        med_risk = float(self.a5r_cfg["median_risk_datr"])
        ren = chosen[
            [
                "cand_name", "entry_mode", "stop_k_atr", "entry", "entry_leg2", "eff_entry", "stop",
                "target", "target_runner", "target_capped_by", "swing_tucked", "buf_atr2h", "buf_datr",
                "cand_risk_datr", "cand_rr", "cand_runner_rr", "pred_p_fill", "pred_p_win", "pred_p_sh",
                "pred_exp_r_fill", "pred_ev_score",
            ]
        ].rename(
            columns={
                "cand_name": "a5r_cand_name", "entry_mode": "a5r_entry_mode", "stop_k_atr": "a5r_stop_k_atr",
                "entry": "a5r_entry", "entry_leg2": "a5r_entry_leg2", "eff_entry": "a5r_eff_entry",
                "stop": "a5r_stop", "target": "a5r_target", "target_runner": "a5r_target_runner",
                "target_capped_by": "a5r_target_capped_by", "swing_tucked": "a5r_swing_tucked",
                "buf_atr2h": "a5r_buf_atr2h", "buf_datr": "a5r_buf_datr", "cand_risk_datr": "a5r_risk_datr",
                "cand_rr": "a5r_rr", "cand_runner_rr": "a5r_runner_rr", "pred_p_fill": "a5r_pred_p_fill",
                "pred_p_win": "a5r_pred_p_win", "pred_p_sh": "a5r_pred_p_sh", "pred_exp_r_fill": "a5r_pred_exp_r",
                "pred_ev_score": "a5r_pred_ev",
            }
        )
        zone_out = df.join(ren, how="inner")
        zone_out["a5r_size_mult"] = np.clip(med_risk / np.maximum(zone_out["a5r_risk_datr"], 0.05), 0.35, 2.00)
        return zone_out, cand_full

    def predict_causal_bounce(self, cb_df: pd.DataFrame) -> pd.DataFrame:
        swing_feats = self.cb_cfg["swing_feature_cols"]
        plan_feats = self.cb_cfg["plan_feature_cols"]
        date_col = "return_date" if "return_date" in cb_df.columns else "return_close"
        out = self._maybe_attach_hmm(cb_df.copy(), date_col, list(set(swing_feats) | set(plan_feats)))

        cls = out["close_le_stop"].to_numpy(int) == 1
        p_plan = np.where(cls, 0.0, _pred_bin_head(self.h_cb_plan, out[plan_feats]))
        p_sw_p4_ml = np.where(cls, 0.0, _pred_bin_head(self.h_cb_swing_p4, out[swing_feats]))
        p_sw_run = np.where(cls, 0.0, _pred_bin_head(self.h_cb_swing_run, out[swing_feats]))
        ev_reg = np.where(cls, -1.0, _pred_reg_head(self.h_cb_ev_reg, out[swing_feats]))

        ref_knots = self.cb_cfg.get("ml_rank_ref_quantiles")
        if ref_knots:
            rk_sw_p4 = np.where(cls, 0.0, compute_causal_percentile_ranks(p_sw_p4_ml, ref_knots))
        else:
            rk_sw_p4 = np.where(cls, 0.0, 0.50)

        sb = out["same_bar"].to_numpy(int) if "same_bar" in out.columns else np.zeros(len(out), dtype=int)
        regime_gate = self.cb_cfg.get("regime_gate", {"use_macro_gate": False, "max_chase_r": CLEAN_SLIP_MAX_R})
        reg_pass = apply_regime_and_chasing_gate(
            out["mkt_d_above_ema20"].to_numpy(float) if "mkt_d_above_ema20" in out.columns else np.ones(len(out)),
            out["cb_mkt_vol_reg_touch"].to_numpy(float) if "cb_mkt_vol_reg_touch" in out.columns else np.zeros(len(out)),
            out["cb_close_above_entry_r"].to_numpy(float),
            regime_gate,
        )

        if "policy_mode" in self.cb_cfg:
            taken, tier, p_sw_p4, ev_cal = apply_stage2_policy(
                out, self.cb_cfg, p_sw_p4_ml, rk_sw_p4, regime_pass=reg_pass
            )
        else:
            p_sw_p4 = p_sw_p4_ml
            taken, tier, ev_cal = apply_causal_tiers(
                p_sw_p4,
                out["a5r_skip_pred"].to_numpy(int),
                out["close_le_stop"].to_numpy(int),
                sb,
                self.cb_cfg,
                regime_pass=reg_pass,
            )

        # Constant-rupee volatility sizing anchored strictly to Pre-2024 median risk %
        med_sw_risk = float(self.cb_cfg.get("median_swing_risk_pct", 0.06))
        if "swing_risk_pct" in out.columns:
            sw_sz = compute_swing_vol_size_mult_array(out["swing_risk_pct"].to_numpy(float), med_sw_risk)
        else:
            sw_sz = np.ones(len(out), dtype=float)
        out["swing_size_mult"] = sw_sz

        sizing_mode = str(self.cb_cfg.get("sizing_mode", "discrete"))
        b_oof = float(self.cb_cfg.get("b_oof", 0.65))
        conv_mult, tot_mult = compute_conviction_sizing(tier, p_sw_p4, sw_sz, b_oof=b_oof, sizing_mode=sizing_mode)

        out["cb_p_bounce"] = p_plan
        out["cb_swing_p4_p"] = p_sw_p4
        out["cb_swing_p4_ml_p"] = p_sw_p4_ml
        out["cb_swing_p4_rank"] = rk_sw_p4
        out["cb_live_p"] = p_sw_p4
        out["cb_swing_run_p"] = p_sw_run
        out["cb_swing_ev_reg"] = ev_reg
        out["cb_swing_ev_cal"] = ev_cal
        out["cb_live_ev_proxy"] = ev_cal
        out["cb_regime_pass"] = reg_pass.astype(int)
        out["cb_taken"] = taken
        out["cb_tier"] = tier
        out["size_conviction_mult"] = conv_mult
        out["total_size_mult"] = tot_mult
        out["clean_live_entry"] = np.where(
            cls, 0, (out["cb_close_above_entry_r"].to_numpy(float) <= CLEAN_SLIP_MAX_R).astype(int)
        )
        out["shap_top_reasons"] = extract_lgb_top_reasons(
            self.h_cb_swing_p4.get("lgb", []), out[swing_feats], feature_names=swing_feats
        )
        return out

    def predict_exit_v2(
        self,
        cb_scored_df: pd.DataFrame,
        policy_override: str | None = None,
    ) -> pd.DataFrame:
        exit_feats = self.exit_cfg["exit_feature_cols"]
        date_col = "return_date" if "return_date" in cb_scored_df.columns else "return_close"
        out = self._maybe_attach_hmm(cb_scored_df.copy(), date_col, exit_feats)
        stopped = out["close_le_stop"].to_numpy(int) == 1
        n = len(out)

        emp = self.exit_cfg.get(
            "empirical_survival_rates",
            {"p_050": 0.72, "p_100_g050": 0.65, "p_150_g050": 0.45, "p_200_g100": 0.50, "p_rev_g050": 0.35},
        )
        p050 = _pred_bin_head(self.h_050, out[exit_feats]) if self.h_050 is not None else np.full(n, float(emp["p_050"]))
        p100_g = _pred_bin_head(self.h_100, out[exit_feats]) if self.h_100 is not None else np.full(n, float(emp["p_100_g050"]))
        p150_g = _pred_bin_head(self.h_150, out[exit_feats]) if self.h_150 is not None else np.full(n, float(emp["p_150_g050"]))
        p200_g = _pred_bin_head(self.h_200, out[exit_feats]) if self.h_200 is not None else np.full(n, float(emp["p_200_g100"]))
        p_rev = np.where(
            stopped,
            1.0,
            _pred_bin_head(self.h_rev, out[exit_feats]) if self.h_rev is not None else np.full(n, float(emp["p_rev_g050"])),
        )

        surv = chain_live_survival_probs(
            p_050=p050,
            p_100_g050=p100_g,
            p_150_g050=p150_g,
            p_200_g100=p200_g,
            stopped_mask=stopped,
        )
        for k, v in surv.items():
            out[k] = v

        out["p_live_rev_given_050"] = p_rev
        qm_raw = [_pred_quant_head(self.q_mfe[q], out[exit_feats], 0.0, 10.0) for q in MFE_QUANTILES]
        qm_sorted = np.sort(np.column_stack(qm_raw), axis=1)
        q_raw_map = {}
        for i_q, q in enumerate(MFE_QUANTILES):
            q_raw_map[q] = qm_sorted[:, i_q]
            out[f"live_mfe_q{int(round(q * 100))}_raw"] = np.where(stopped, 0.0, qm_sorted[:, i_q])
        q_cqr_map = apply_cqr_offsets(
            q_raw_map,
            MFE_QUANTILES,
            self.cqr_mfe_cfg,
            vol_scale=out["vol_ratio_2h"].to_numpy(float) if "vol_ratio_2h" in out.columns else None,
            lo=0.0,
            hi=10.0,
        )
        for q in MFE_QUANTILES:
            out[f"live_mfe_q{int(round(q * 100))}"] = np.where(stopped, 0.0, q_cqr_map[q])

        out["runner_score"] = compute_runner_score(
            out["p_live_100_given_050"].to_numpy(float),
            out["p_live_150_given_050"].to_numpy(float),
            out["p_live_rev_given_050"].to_numpy(float),
            out["live_mfe_q50"].to_numpy(float),
            stopped_mask=stopped,
        )

        # Export BOTH customer risk profiles side-by-side (`P4_SWING_SAFE` default + `P3_SWING_RUNNER`)
        pol_default = policy_override or self.exit_cfg["selected_policy"]
        acts_p4 = apply_exit_policy(out, pol_default, self.exit_cfg["all_policies"][pol_default])
        acts_p3 = apply_exit_policy(out, "P3_SWING_RUNNER", self.exit_cfg["all_policies"]["P3_SWING_RUNNER"])

        out["exit_policy"] = pol_default
        out["exit_action"] = acts_p4
        out["exit_label"] = [ACTION_LABELS.get(str(a), str(a)) for a in acts_p4]
        out["p4_swing_action"] = acts_p4
        out["p3_runner_action"] = acts_p3
        out["rev_risk_band"] = np.where(
            out["p_live_rev_given_050"] >= float(self.exit_cfg["rev_q75"]),
            "HIGH_REV_RISK",
            np.where(out["p_live_rev_given_050"] >= float(self.exit_cfg["rev_q50"]), "MOD_REV_RISK", "LOW_REV_RISK"),
        )
        return out
