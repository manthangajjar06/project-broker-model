"""Export complete serialized model bundles for ``RL/Model/testing 2.0 job 2/`` (Run #5).

Produces TWO strict self-contained bundles under `artifacts/`:
  1. `holdout_bundle/` — trained & purged strictly on `<= 2023-12-31` (ZERO 2024+ rows ever seen!)
  2. `live_bundle/`    — trained on full available history (`<= latest`) for live deployment.

Exports all 20 heads (`8` Stage-1 A5-R + `4` Stage-2 Bounce V5 + `8` Stage-3 Exit V3) with:
  - LightGBM (`lgb_*.txt`), CatBoost (`cat_*.cbm`), XGBoost (`xgb_*.json`),
    L2 LogisticRegression (`lr.joblib`), Ridge Regressor (`ridge.joblib`)
  - Calibration (`cal.joblib` when Platt, scalar `temp_t` in `meta.json` when Temperature Scaling)
  - Separate per-head feature lists (`a5r_feature_cols`, `ev_feature_cols`, `swing_feature_cols`,
    `plan_feature_cols`, `exit_feature_cols`) — ZERO cross-head SHAP contamination!
  - Cross-fitted `a5r_p_bad` (5-fold StratifiedKFold inside export) before Stage-2 training
  - Causal forward-only HMM regime params (`hmm_regime.json`) & inner-CV CQR (`cqr_offsets.json`)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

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

from anchors_sim import compute_swing_vol_size_mult_array  # noqa: E402
from approach_features import build_approach_dataset, build_nifty_regime_series  # noqa: E402
from quant_ml_utils import (  # noqa: E402
    CausalMarketHMM,
    apply_cqr_offsets,
    attach_hmm_features_to_frame,
    compute_recency_weights,
)
from train_a5r import (  # noqa: E402
    SWEEP_QUANTILES,
    fit_binary_ensemble,
    fit_lean_regressor_ensemble,
    fit_quantile_ensemble,
    predict_binary_ensemble,
    predict_quantile_ensemble,
    select_a5r_candidates,
    simulate_counterfactual_table,
)
from train_causal_bounce import (  # noqa: E402
    _fit_struct_tier_probs,
    apply_structural_clearance_tiers,
    build_causal_bounce_frame,
    fit_rank_reference_quantiles,
)
from train_exit_v2 import (  # noqa: E402
    MFE_QUANTILES,
    attach_upside_labels,
    compute_empirical_survival_rates,
)

APPROACH_PATH = HERE / "approach_dataset.csv"
A5R_CFG_PATH = HERE / "a5r_config.json"
CB_CFG_PATH = HERE / "causal_bounce_config.json"
EXIT_CFG_PATH = HERE / "exit_v2_config.json"
ARTIFACTS_DIR = HERE / "artifacts"


def _save_bin_head(bundle: dict[str, Any], out_dir: Path, feature_names: list[str] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(bundle.get("lgb", [])):
        m.booster_.save_model(str(out_dir / f"lgb_{i}.txt"))
    for i, m in enumerate(bundle.get("cat", [])):
        m.save_model(str(out_dir / f"cat_{i}.cbm"))
    for i, m in enumerate(bundle.get("xgb", [])):
        m.get_booster().save_model(str(out_dir / f"xgb_{i}.json"))
    if bundle.get("lr") is not None:
        joblib.dump(bundle["lr"], out_dir / "lr.joblib")
    if bundle.get("cal") is not None:
        joblib.dump(bundle["cal"], out_dir / "cal.joblib")
    meta = {
        "w": float(bundle.get("w", 0.5)),
        "weights": bundle.get("weights", {"lgb": float(bundle.get("w", 0.5))}),
        "blend_space": str(bundle.get("blend_space", "logit")),
        "cal_mode": str(bundle.get("cal_mode", "identity")),
        "temp_t": float(bundle.get("temp_t", 1.0)),
        "const": bundle.get("const"),
        "feature_names": list(feature_names) if feature_names is not None else [],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _save_reg_head(bundle: dict[str, Any], out_dir: Path, feature_names: list[str] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(bundle.get("lgb", [])):
        m.booster_.save_model(str(out_dir / f"lgb_{i}.txt"))
    if bundle.get("ridge") is not None:
        joblib.dump(bundle["ridge"], out_dir / "ridge.joblib")
    meta = {
        "weights": bundle.get("weights", {"lgb": 0.5, "ridge": 0.5}),
        "const": bundle.get("const"),
        "feature_names": list(feature_names) if feature_names is not None else [],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _save_quant_head(bundle: dict[str, Any], out_dir: Path, feature_names: list[str] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(bundle.get("lgb", [])):
        m.booster_.save_model(str(out_dir / f"lgb_{i}.txt"))
    for i, m in enumerate(bundle.get("cat", [])):
        m.save_model(str(out_dir / f"cat_{i}.cbm"))
    for i, m in enumerate(bundle.get("xgb", [])):
        m.get_booster().save_model(str(out_dir / f"xgb_{i}.json"))
    meta = {
        "const": bundle.get("const"),
        "feature_names": list(feature_names) if feature_names is not None else [],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _crossfit_p_bad(
    X: pd.DataFrame,
    y: np.ndarray,
    use_xgb: bool,
    blend_space: str,
    cal_strategy: str,
) -> np.ndarray:
    """5-fold out-of-fold `a5r_p_bad` so Stage-2 training has zero in-sample optimism shift."""
    y_arr = np.asarray(y, dtype=int)
    if len(y_arr) < 50 or int(np.sum(y_arr == 1)) < 10 or int(np.sum(y_arr == 0)) < 10:
        b = fit_binary_ensemble(X, y_arr, use_xgb=use_xgb, blend_space=blend_space, cal_strategy=cal_strategy)
        return predict_binary_ensemble(b, X)

    n_splits = min(5, int(np.sum(y_arr == 1)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=23)
    oof = np.zeros(len(y_arr), dtype=float)
    for tr_i, va_i in skf.split(X, y_arr):
        b = fit_binary_ensemble(
            X.iloc[tr_i],
            y_arr[tr_i],
            X.iloc[va_i],
            seeds=(23, 42),
            n_estimators=260,
            use_xgb=use_xgb,
            blend_space=blend_space,
            cal_strategy=cal_strategy,
        )
        oof[va_i] = b["pred"]
    return oof


def export_one_bundle(
    name: str,
    appr_all: pd.DataFrame,
    a5r_cfg: dict[str, Any],
    cb_cfg: dict[str, Any],
    exit_cfg: dict[str, Any],
    regime_obs: pd.DataFrame,
    max_year: int | None,
) -> Path:
    bdir = ARTIFACTS_DIR / name
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)

    sub = (
        appr_all[appr_all["decided_year"] <= max_year].copy().reset_index(drop=True)
        if max_year is not None
        else appr_all.copy().reset_index(drop=True)
    )
    print(f"[Export {name}] Training 20 Run #5 heads on zones={len(sub)} (max_year={max_year or 'ALL'})...")

    # Fit strictly causal HMM on dates <= max_year-12-31 (or ALL for live_bundle) & forward-filter
    max_date_str = f"{max_year}-12-31" if max_year is not None else None
    hmm_model = CausalMarketHMM.fit(regime_obs, max_date=max_date_str)
    hmm_model.save_json(bdir / "hmm_regime.json")
    hmm_map = hmm_model.filter_forward_only(regime_obs)

    a5r_feats = a5r_cfg["a5r_feature_cols"]
    ev_feats = a5r_cfg["ev_feature_cols"]
    s1_ens = a5r_cfg.get("stage1_ensemble_cfg", {"use_xgb": True, "blend_space": "logit", "cal_strategy": "auto"})
    use_xgb_s1 = bool(s1_ens.get("use_xgb", True))
    blend_s1 = str(s1_ens.get("blend_space", "logit"))
    cal_s1 = str(s1_ens.get("cal_strategy", "auto"))

    zone_aug, cand_df = simulate_counterfactual_table(sub)
    zone_aug = attach_hmm_features_to_frame(zone_aug, hmm_map, date_col="appr_date")

    # 1. Stage 1 (A5-R) — 8 heads
    h_bad = fit_binary_ensemble(
        zone_aug[a5r_feats],
        zone_aug["y_bad_entry"].to_numpy(int),
        use_xgb=use_xgb_s1,
        blend_space=blend_s1,
        cal_strategy=cal_s1,
    )
    _save_bin_head(h_bad, bdir / "a5r_bad", feature_names=a5r_feats)

    sw_m = (zone_aug["y_bad_entry"] == 0) & (zone_aug["sweep_obs"] == 1)
    if max_year is not None:
        sw_m = sw_m & (zone_aug["zone_outcome_known_year"] <= max_year)
    h_sweep = fit_binary_ensemble(
        zone_aug.loc[sw_m, a5r_feats],
        zone_aug.loc[sw_m, "y_sweep"].to_numpy(int),
        use_xgb=use_xgb_s1,
        blend_space=blend_s1,
        cal_strategy=cal_s1,
    )
    _save_bin_head(h_sweep, bdir / "a5r_sweep", feature_names=a5r_feats)

    q_sweep = {}
    for q in SWEEP_QUANTILES:
        bq = fit_quantile_ensemble(
            zone_aug.loc[sw_m, a5r_feats],
            zone_aug.loc[sw_m, "sweep_depth_atr2h"].to_numpy(float),
            q,
            use_xgb=use_xgb_s1,
        )
        q_sweep[q] = bq
        _save_quant_head(bq, bdir / f"a5r_sweep_q{int(round(q * 100))}", feature_names=a5r_feats)

    # Cross-fit `a5r_p_bad` out-of-fold so Stage 2 never trains on in-sample `a5r_p_bad`
    zone_aug["a5r_p_bad"] = _crossfit_p_bad(
        zone_aug[a5r_feats],
        zone_aug["y_bad_entry"].to_numpy(int),
        use_xgb=use_xgb_s1,
        blend_space=blend_s1,
        cal_strategy=cal_s1,
    )
    zone_aug["a5r_skip_pred"] = (zone_aug["a5r_p_bad"] >= float(a5r_cfg["bad_entry_cutoff"])).astype(int)
    zone_aug["a5r_p_sweep"] = predict_binary_ensemble(h_sweep, zone_aug[a5r_feats])
    q_raw_map = {q: predict_quantile_ensemble(q_sweep[q], zone_aug[a5r_feats]) for q in SWEEP_QUANTILES}
    q_cqr_map = apply_cqr_offsets(
        q_raw_map,
        SWEEP_QUANTILES,
        a5r_cfg.get("cqr_sweep_cfg"),
        vol_scale=zone_aug["vol_ratio_2h"].to_numpy(float),
        lo=0.0,
        hi=2.5,
    )
    for q in SWEEP_QUANTILES:
        zone_aug[f"a5r_q{int(round(q * 100))}_sweep_atr"] = q_cqr_map[q]

    base_merge = [c for c in ev_feats if c in zone_aug.columns and c not in cand_df.columns]
    cand_full = cand_df.merge(zone_aug[base_merge], left_on="zone_idx", right_index=True, how="left")

    tr_nb = cand_full["y_bad_entry"] == 0
    if max_year is not None:
        tr_nb = tr_nb & (cand_full["cand_outcome_known_year"] <= max_year)
    h_ev_fill = fit_binary_ensemble(
        cand_full.loc[tr_nb, ev_feats],
        cand_full.loc[tr_nb, "cand_filled"].to_numpy(int),
        seeds=(23, 42),
        n_estimators=300,
        groups=cand_full.loc[tr_nb, "zone_idx"].to_numpy(),
        use_xgb=use_xgb_s1,
        blend_space=blend_s1,
        cal_strategy=cal_s1,
    )
    _save_bin_head(h_ev_fill, bdir / "a5r_ev_fill", feature_names=ev_feats)

    tr_fil = tr_nb & (cand_full["cand_filled"] == 1)
    h_ev_win = fit_binary_ensemble(
        cand_full.loc[tr_fil, ev_feats],
        cand_full.loc[tr_fil, "cand_y_bounce"].to_numpy(int),
        seeds=(23, 42),
        n_estimators=350,
        groups=cand_full.loc[tr_fil, "zone_idx"].to_numpy(),
        use_xgb=use_xgb_s1,
        blend_space=blend_s1,
        cal_strategy=cal_s1,
    )
    _save_bin_head(h_ev_win, bdir / "a5r_ev_win", feature_names=ev_feats)

    h_ev_sh = fit_binary_ensemble(
        cand_full.loc[tr_fil, ev_feats],
        cand_full.loc[tr_fil, "cand_stop_hunted"].to_numpy(int),
        seeds=(23, 42),
        n_estimators=280,
        groups=cand_full.loc[tr_fil, "zone_idx"].to_numpy(),
        use_xgb=use_xgb_s1,
        blend_space=blend_s1,
        cal_strategy=cal_s1,
    )
    _save_bin_head(h_ev_sh, bdir / "a5r_ev_sh", feature_names=ev_feats)

    # 2. Build Stage 2 & 3 closed-loop training frame strictly on A5-R's chosen plans
    cand_full["pred_p_fill"] = predict_binary_ensemble(h_ev_fill, cand_full[ev_feats])
    cand_full["pred_p_win"] = predict_binary_ensemble(h_ev_win, cand_full[ev_feats])
    cand_full["pred_p_sh"] = predict_binary_ensemble(h_ev_sh, cand_full[ev_feats])
    pol = a5r_cfg["selected_policy"]
    chosen = select_a5r_candidates(cand_full, zone_aug, pol)

    ren = chosen[
        [
            "cand_name", "entry_mode", "stop_k_atr", "entry", "entry_leg2", "eff_entry", "stop", "target",
            "target_runner", "target_capped_by", "swing_tucked", "buf_atr2h", "buf_datr", "cand_risk_datr",
            "cand_rr", "cand_runner_rr", "pred_p_fill", "pred_p_win", "pred_p_sh", "pred_exp_r_fill",
            "cand_filled", "cand_fill_index", "cand_resolve_index", "cand_outcome_known_year",
            "cand_same_bar", "cand_close_le_stop", "cand_y_bounce", "cand_net_r", "cand_stop_hunted",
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
            "cand_filled": "a5r_filled", "cand_fill_index": "a5r_fill_index",
            "cand_resolve_index": "a5r_resolve_index", "cand_outcome_known_year": "a5r_outcome_known_year",
            "cand_same_bar": "a5r_same_bar", "cand_close_le_stop": "a5r_close_le_stop",
            "cand_y_bounce": "a5r_y_bounce", "cand_net_r": "a5r_net_r", "cand_stop_hunted": "a5r_stop_hunted",
        }
    )
    a5r_train_df = zone_aug.join(ren, how="inner")
    a5r_train_df["a5r_size_mult"] = np.clip(
        float(a5r_cfg["median_risk_datr"]) / np.maximum(a5r_train_df["a5r_risk_datr"], 0.05), 0.35, 2.00
    )

    swing_p4_cfg = cb_cfg["swing_p4_cfg"]
    swing_runner_cfg = cb_cfg["swing_runner_cfg"]

    cb_train = build_causal_bounce_frame(
        a5r_train_df,
        swing_p4_cfg=swing_p4_cfg,
        swing_runner_cfg=swing_runner_cfg,
    )
    if max_year is not None:
        cb_train = cb_train[
            (cb_train["return_year"] <= max_year)
            & (cb_train["swing_outcome_known_year"] <= max_year)
        ].copy().reset_index(drop=True)
    cb_train["swing_size_mult"] = compute_swing_vol_size_mult_array(
        cb_train["swing_risk_pct"].to_numpy(float),
        float(cb_cfg.get("median_swing_risk_pct", 0.06)),
    )
    cb_train = attach_hmm_features_to_frame(cb_train, hmm_map, date_col="return_date")
    cb_train = attach_upside_labels(
        cb_train,
        swing_p4_cfg=swing_p4_cfg,
        swing_runner_cfg=swing_runner_cfg,
    )

    use_lr = bool(cb_cfg.get("use_lr", True))
    shallow_trees = bool(cb_cfg.get("shallow_trees", True))
    use_xgb = bool(cb_cfg.get("use_xgb", False))
    blend_space = str(cb_cfg.get("blend_space", "prob"))
    cal_strategy = str(cb_cfg.get("cal_strategy", "platt"))
    recency_lam = float(cb_cfg.get("recency_lam", 0.0))
    lgb_override = cb_cfg.get("lgb_param_override")

    swing_feats = cb_cfg["swing_feature_cols"]
    plan_feats = cb_cfg["plan_feature_cols"]
    exit_feats = exit_cfg["exit_feature_cols"]

    open_m = (cb_train["same_bar"] == 0) & (cb_train["close_le_stop"] == 0)
    plan_m = open_m & ((cb_train["outcome_known_year"] <= max_year) if max_year is not None else True)
    p4_m = open_m & (cb_train["swing_p4_filled"] == 1) & cb_train["y_swing_p4_win"].notna()
    run_m = open_m & (cb_train["swing_run_filled"] == 1) & cb_train["y_swing_runner_win"].notna()

    sw_plan = compute_recency_weights(cb_train.loc[plan_m, "return_year"].to_numpy(int), recency_lam)
    sw_p4 = compute_recency_weights(cb_train.loc[p4_m, "return_year"].to_numpy(int), recency_lam)
    sw_run = compute_recency_weights(cb_train.loc[run_m, "return_year"].to_numpy(int), recency_lam)

    # 3. Stage 2 (Bounce V5) — 4 separate heads (ZERO cross-head SHAP contamination!)
    h_cb_plan = fit_binary_ensemble(
        cb_train.loc[plan_m, plan_feats],
        cb_train.loc[plan_m, "y_bounce_a5r"].to_numpy(int),
        n_estimators=260,
        sample_weight=sw_plan,
        use_xgb=use_xgb,
        use_lr=use_lr,
        shallow_trees=shallow_trees,
        blend_space=blend_space,
        cal_strategy=cal_strategy,
    )
    _save_bin_head(h_cb_plan, bdir / "causal_bounce", feature_names=plan_feats)

    h_cb_sw_p4 = fit_binary_ensemble(
        cb_train.loc[p4_m, swing_feats],
        cb_train.loc[p4_m, "y_swing_p4_win"].to_numpy(int),
        n_estimators=260,
        sample_weight=sw_p4,
        use_xgb=use_xgb,
        use_lr=use_lr,
        shallow_trees=shallow_trees,
        blend_space=blend_space,
        cal_strategy=cal_strategy,
        lgb_param_override=lgb_override,
    )
    _save_bin_head(h_cb_sw_p4, bdir / "causal_bounce_swing_p4", feature_names=swing_feats)

    # Refresh bundle-local causal rank reference quantiles & empirical structural tier probabilities
    # strictly on `cb_train` (<= 2023 purged for holdout_bundle, full history for live_bundle!)
    cb_cfg_out = json.loads(json.dumps(cb_cfg))
    p_tr_ml = predict_binary_ensemble(h_cb_sw_p4, cb_train.loc[p4_m, swing_feats])
    cb_cfg_out["ml_rank_ref_quantiles"] = fit_rank_reference_quantiles(p_tr_ml)
    _, tr_struct_tier, _, _ = apply_structural_clearance_tiers(cb_train, cb_cfg_out)
    cb_cfg_out["struct_tier_probs"] = _fit_struct_tier_probs(cb_train, tr_struct_tier)

    h_cb_sw_run = fit_binary_ensemble(
        cb_train.loc[run_m, swing_feats],
        cb_train.loc[run_m, "y_swing_runner_win"].to_numpy(int),
        n_estimators=260,
        sample_weight=sw_run,
        use_xgb=use_xgb,
        use_lr=use_lr,
        shallow_trees=shallow_trees,
        blend_space=blend_space,
        cal_strategy=cal_strategy,
        lgb_param_override=lgb_override,
    )
    _save_bin_head(h_cb_sw_run, bdir / "causal_bounce_swing_run", feature_names=swing_feats)

    h_cb_ev_reg = fit_lean_regressor_ensemble(
        cb_train.loc[p4_m, swing_feats],
        cb_train.loc[p4_m, "swing_p4_net_r_25bps"].to_numpy(float),
        n_estimators=220,
        sample_weight=sw_p4,
    )
    _save_reg_head(h_cb_ev_reg, bdir / "causal_bounce_ev_reg", feature_names=swing_feats)

    # 4. Stage 3 (Exit Engine V4) — Empirical monotonic survival baselines + 3 Inner-CV CQR Live MFE heads!
    ex_open = open_m & (cb_train["swing_p4_filled"] == 1) & cb_train["live_hit_050_sw"].notna()
    sw_ex = compute_recency_weights(cb_train.loc[ex_open, "return_year"].to_numpy(int), recency_lam)

    exit_cfg_out = json.loads(json.dumps(exit_cfg))
    exit_cfg_out["empirical_survival_rates"] = compute_empirical_survival_rates(cb_train.loc[ex_open])

    if bool(exit_cfg_out.get("use_ml_survival_heads", False)):
        ex_050 = ex_open & (cb_train["live_hit_050_sw"] == 1.0)
        ex_100 = ex_open & (cb_train["live_hit_100_sw"] == 1.0)
        ex_rev = ex_open & cb_train["live_rev_given_050"].notna()
        sw_050 = compute_recency_weights(cb_train.loc[ex_050, "return_year"].to_numpy(int), recency_lam)
        sw_100 = compute_recency_weights(cb_train.loc[ex_100, "return_year"].to_numpy(int), recency_lam)
        sw_rev = compute_recency_weights(cb_train.loc[ex_rev, "return_year"].to_numpy(int), recency_lam)
        _save_bin_head(
            fit_binary_ensemble(
                cb_train.loc[ex_open, exit_feats], cb_train.loc[ex_open, "live_hit_050_sw"].to_numpy(int),
                n_estimators=240, sample_weight=sw_ex, use_xgb=use_xgb, use_lr=use_lr,
                shallow_trees=shallow_trees, blend_space=blend_space, cal_strategy=cal_strategy,
            ),
            bdir / "exit_h050", feature_names=exit_feats,
        )
        for hname, tcol in (("exit_h100", "live_hit_100_given_050"), ("exit_h150", "live_hit_150_given_050")):
            _save_bin_head(
                fit_binary_ensemble(
                    cb_train.loc[ex_050, exit_feats], cb_train.loc[ex_050, tcol].to_numpy(int),
                    n_estimators=220, sample_weight=sw_050, use_xgb=use_xgb, use_lr=use_lr,
                    shallow_trees=shallow_trees, blend_space=blend_space, cal_strategy=cal_strategy,
                ),
                bdir / hname, feature_names=exit_feats,
            )
        _save_bin_head(
            fit_binary_ensemble(
                cb_train.loc[ex_100, exit_feats], cb_train.loc[ex_100, "live_hit_200_given_100"].to_numpy(int),
                n_estimators=220, sample_weight=sw_100, use_xgb=use_xgb, use_lr=use_lr,
                shallow_trees=shallow_trees, blend_space=blend_space, cal_strategy=cal_strategy,
            ),
            bdir / "exit_h200", feature_names=exit_feats,
        )
        _save_bin_head(
            fit_binary_ensemble(
                cb_train.loc[ex_rev, exit_feats], cb_train.loc[ex_rev, "live_rev_given_050"].to_numpy(int),
                n_estimators=220, sample_weight=sw_rev, use_xgb=use_xgb, use_lr=use_lr,
                shallow_trees=shallow_trees, blend_space=blend_space, cal_strategy=cal_strategy,
            ),
            bdir / "exit_hrev", feature_names=exit_feats,
        )

    for q in MFE_QUANTILES:
        bq = fit_quantile_ensemble(
            cb_train.loc[ex_open, exit_feats],
            cb_train.loc[ex_open, "live_mfe_pre_stop_r"].to_numpy(float),
            q,
            n_estimators=240,
            sample_weight=sw_ex,
            use_xgb=False,
            clip_lo=0.0,
            clip_hi=10.0,
        )
        _save_quant_head(bq, bdir / f"exit_mfe_q{int(round(q * 100))}", feature_names=exit_feats)

    # Save frozen configs + consolidated inner-CV CQR offsets
    cqr_offsets = {
        "cqr_sweep_cfg": a5r_cfg.get("cqr_sweep_cfg", {"mode": "standard", "offsets": {}}),
        "cqr_mfe_cfg": exit_cfg_out.get("cqr_mfe_cfg", {"mode": "standard", "offsets": {}}),
    }
    (bdir / "cqr_offsets.json").write_text(json.dumps(cqr_offsets, indent=2), encoding="utf-8")
    (bdir / "a5r_config.json").write_text(json.dumps(a5r_cfg, indent=2), encoding="utf-8")
    (bdir / "causal_bounce_config.json").write_text(json.dumps(cb_cfg_out, indent=2), encoding="utf-8")
    (bdir / "exit_v2_config.json").write_text(json.dumps(exit_cfg_out, indent=2), encoding="utf-8")

    # Reload verification
    from predict_v2 import TestingJob2Model

    _ = TestingJob2Model(bdir)
    n_files = sum(1 for _ in bdir.rglob("*") if _.is_file())
    n_heads = 20 if bool(exit_cfg_out.get("use_ml_survival_heads", False)) else 15
    print(f"[Export {name}] Verified reload & saved {n_files} files ({n_heads} heads + inner-CV CQR) -> {bdir}")
    return bdir


def main() -> int:
    appr = pd.read_csv(APPROACH_PATH) if APPROACH_PATH.is_file() else build_approach_dataset()
    a5r_cfg = json.loads(A5R_CFG_PATH.read_text(encoding="utf-8"))
    cb_cfg = json.loads(CB_CFG_PATH.read_text(encoding="utf-8"))
    exit_cfg = json.loads(EXIT_CFG_PATH.read_text(encoding="utf-8"))
    regime_obs = build_nifty_regime_series()

    export_one_bundle("holdout_bundle", appr, a5r_cfg, cb_cfg, exit_cfg, regime_obs, max_year=2023)
    export_one_bundle("live_bundle", appr, a5r_cfg, cb_cfg, exit_cfg, regime_obs, max_year=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
