"""Step 3: Deterministic Pre-2024 Bundle Exporter & Parity Verifier (`export_imc_bundle.py`).

Fits final deterministic models strictly on purged `<= 2023-12-31` rows:
  - `(return_year < 2024) & (outcome_known_year_max <= 2023)`
Writes inside `artifacts/holdout_bundle/`:
  - `j1_reaction_model.joblib`
  - `decision_l2.joblib`
  - `decision_lgb_seed23.txt`
  - `decision_lgb_seed42.txt`
  - `decision_lgb_seed77.txt`
  - `decision_meta.json`
  - `sl_router_config.json`
  - `bundle_parity_check.json`

Immediately reloads the saved bundle via `InterModelDecisionEngine(bundle_dir)`,
scores 100 pre-2024 rows, and hard-asserts `max_abs_diff < 1e-6` vs in-memory predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import (  # noqa: E402
    DECISION_FEATURE_COLS,
    LAYER2_JOB1_MICRO_COLS,
    assert_no_banned_features,
)
from imc_paths import ARTIFACTS_DIR, IMC_DIR  # noqa: E402
from imc_signal_bridge import (  # noqa: E402
    compute_j1_reaction_oof_scores,
    fit_j1_reaction_model,
)
from predict_imc import (  # noqa: E402
    BLEND_W_L2,
    BLEND_W_LGB,
    LGB_PARAMS,
    LGB_SEEDS,
    InterModelDecisionEngine,
    apply_policy_frame,
    blend_raw_l2_lgb,
    build_decision_matrix,
    compute_actionable_mask,
    predict_lgb_mean_proba,
    route_sl_tier_frame,
)
from train_decision_model import (  # noqa: E402
    CONFIG_JSON_PATH,
    fit_deterministic_bundle_models,
)

from quant_ml_utils import apply_temperature_scaling  # noqa: E402

BRIDGE_CSV_PATH: Path = IMC_DIR / "imc_bridge_pre2024.csv"
BUNDLE_DIR: Path = ARTIFACTS_DIR / "holdout_bundle"
PARITY_TOL: float = 1e-6


def main() -> None:
    if not BRIDGE_CSV_PATH.is_file():
        raise FileNotFoundError(f"Missing Step 2 bridge CSV: {BRIDGE_CSV_PATH}")
    if not CONFIG_JSON_PATH.is_file():
        raise FileNotFoundError(
            f"Missing Step 3 config JSON ({CONFIG_JSON_PATH}). Run train_decision_model.py first."
        )

    assert_no_banned_features(DECISION_FEATURE_COLS, "export_imc_bundle:DECISION_FEATURE_COLS")
    assert_no_banned_features(LAYER2_JOB1_MICRO_COLS, "export_imc_bundle:LAYER2_JOB1_MICRO_COLS")

    cfg = json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
    target_col = str(cfg["winning_target"])
    policy_spec = dict(cfg["winning_policy_spec"])
    policy_name = str(cfg["winning_policy_name"])
    sl_router_name = str(cfg["winning_sl_router"])
    prob_source = str(policy_spec.get("prob_source", "blend"))

    bridge = pd.read_csv(BRIDGE_CSV_PATH, low_memory=False)
    ret_year = pd.to_numeric(bridge["return_year"], errors="coerce")
    assert ret_year.notna().all(), "Found NaN return_year in bridge CSV"
    assert int(ret_year.max()) <= 2023, f"Holdout leak detected: max(return_year)={int(ret_year.max())}"

    known_col = "outcome_known_year_max" if "outcome_known_year_max" in bridge.columns else "swing_outcome_known_year"
    known_year = pd.to_numeric(bridge[known_col], errors="coerce")
    ret_date = bridge["return_date"].astype(str)

    # Strictly purged <= 2023-12-31 training mask (excludes the 8 rows resolving in 2024!)
    purged_all_mask = (ret_year < 2024) & (known_year <= 2023) & (ret_date <= "2023-12-31")
    purged_all = bridge.loc[purged_all_mask].copy().reset_index(drop=True)
    assert int(pd.to_numeric(purged_all[known_col]).max()) <= 2023
    assert str(purged_all["return_date"].astype(str).max()) <= "2023-12-31"

    n_excluded_2024_res = int((~purged_all_mask).sum())
    print(
        f"[Export] Purged <=2023 rows: {len(purged_all)} / {len(bridge)} "
        f"(excluded {n_excluded_2024_res} rows resolving after 2023)"
    )

    # 1. Fit final Job 1 reaction model on purged <= 2023 clean rows for future (>= 2024) inference.
    #    For Layer 3 stacking/training below, use STRICTLY PURGED EXPANDING OOF j1_reaction_score
    #    (never in-sample predictions from j1_model fit on all purged_all rows!).
    j1_model = fit_j1_reaction_model(purged_all, LAYER2_JOB1_MICRO_COLS)
    j1_oof_scores, j1_oof_stats = compute_j1_reaction_oof_scores(purged_all, LAYER2_JOB1_MICRO_COLS)
    purged_all["j1_reaction_score"] = np.clip(np.asarray(j1_oof_scores, dtype=float), 0.0, 1.0)
    print(
        f"[Export] J1 purged OOF AUC={j1_oof_stats['oof_auc']:.4f} "
        f"(scored_clean={j1_oof_stats['n_oof_scored_clean']}, 2019_nan={j1_oof_stats['n_oof_missing_2019']}); "
        f"final j1_model fitted on all purged <=2023 clean rows for live/holdout inference only."
    )

    # 2. Fit Layer 3 deterministic decision models strictly on purged <= 2023 actionable rows
    act_mask = compute_actionable_mask(purged_all)
    y_all = pd.to_numeric(purged_all[target_col], errors="coerce").to_numpy(dtype=float)
    tr_mask = act_mask & np.isfinite(y_all)
    act_train = purged_all.loc[tr_mask].copy().reset_index(drop=True)
    X_tr = build_decision_matrix(act_train, DECISION_FEATURE_COLS)
    y_tr = pd.to_numeric(act_train[target_col], errors="coerce").astype(int).to_numpy()
    j1_act = pd.to_numeric(act_train["j1_reaction_score"], errors="coerce").to_numpy(dtype=float)
    n_j1_finite_act = int(np.sum(np.isfinite(j1_act)))
    n_j1_nan_act = int(np.sum(~np.isfinite(j1_act)))
    print(
        f"[Export] Fitting final decision models on n={len(act_train)} purged actionable rows "
        f"(target={target_col}, j1_oof_finite={n_j1_finite_act}, j1_oof_nan={n_j1_nan_act}) ..."
    )

    bundle_obj = fit_deterministic_bundle_models(X_tr, y_tr)

    # Compute frozen policy cutoffs strictly from purged training-fold inner-CV OOF probabilities
    oof_p_src = bundle_obj["oof_p_l2"] if prob_source == "l2" else bundle_obj["oof_p_blend"]
    def _cut_from_spec(key: str) -> float | None:
        if key not in policy_spec or policy_spec[key] is None:
            return None
        return round(float(np.quantile(oof_p_src, float(policy_spec[key]))), 8)

    veto_cutoff = _cut_from_spec("veto_q")
    upgrade_cutoff = _cut_from_spec("upgrade_q")
    aplus_cutoff = _cut_from_spec("aplus_q")

    # 3. Serialize bundle artifacts deterministically
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    j1_path = BUNDLE_DIR / "j1_reaction_model.joblib"
    l2_path = BUNDLE_DIR / "decision_l2.joblib"
    joblib.dump(j1_model, j1_path)
    joblib.dump(bundle_obj["l2_model"], l2_path)

    lgb_files: list[str] = []
    for seed, m in zip(LGB_SEEDS, bundle_obj["lgb_models"]):
        fname = f"decision_lgb_seed{int(seed)}.txt"
        m.booster_.save_model(str(BUNDLE_DIR / fname))
        lgb_files.append(fname)

    router_cfg: dict[str, Any] = {
        "router_name": sl_router_name,
        "params": {},
        "sl_tiers": {"TIGHT": "datr_15", "MEDIUM": "datr_20", "WIDE": "baseline_25_datr"},
    }
    (BUNDLE_DIR / "sl_router_config.json").write_text(
        json.dumps(router_cfg, indent=2, allow_nan=False), encoding="utf-8"
    )

    j1_oof_auc_val = float(j1_oof_stats["oof_auc"])
    meta: dict[str, Any] = {
        "bundle_version": "imc_step3_deterministic_v1",
        "trained_through_date": "2023-12-31",
        "purge_rule": f"(return_year < 2024) & ({known_col} <= 2023) & (return_date <= '2023-12-31')",
        "j1_oof_source": "purged_expanding_oof",
        "j1_oof_auc_purged": round(j1_oof_auc_val, 6) if np.isfinite(j1_oof_auc_val) else None,
        "n_j1_oof_finite_in_act_train": n_j1_finite_act,
        "n_j1_oof_nan_in_act_train": n_j1_nan_act,
        "n_purged_total_rows": int(len(purged_all)),
        "n_purged_actionable_rows": int(len(act_train)),
        "n_excluded_post2023_resolved": n_excluded_2024_res,
        "target_col": target_col,
        "decision_feature_cols": list(DECISION_FEATURE_COLS),
        "j1_feature_cols": list(LAYER2_JOB1_MICRO_COLS),
        "lgb_model_files": lgb_files,
        "lgb_seeds": list(LGB_SEEDS),
        "lgb_params": dict(LGB_PARAMS),
        "selected_l2_c": float(bundle_obj["best_c"]),
        "c_cv_logloss": bundle_obj["c_cv_logloss"],
        "blend_w_l2": BLEND_W_L2,
        "blend_w_lgb": BLEND_W_LGB,
        "temp_l2": float(bundle_obj["temp_l2"]),
        "temp_lgb": float(bundle_obj["temp_lgb"]),
        "temp_blend": float(bundle_obj["temp_blend"]),
        "winning_policy_name": policy_name,
        "winning_policy_spec": policy_spec,
        "winning_sl_router": sl_router_name,
        "veto_cutoff": veto_cutoff,
        "upgrade_cutoff": upgrade_cutoff,
        "aplus_cutoff": aplus_cutoff,
        "oof_promotion_passed": bool(cfg.get("oof_promotion_passed", False)),
    }
    (BUNDLE_DIR / "decision_meta.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8"
    )

    # 4. Reload parity check on 100 pre-2024 rows (< 1e-6)
    sample_df = bridge.head(100).copy().reset_index(drop=True)
    X_j1_s = np.column_stack(
        [pd.to_numeric(sample_df[c], errors="coerce").to_numpy(dtype=float) for c in LAYER2_JOB1_MICRO_COLS]
    )
    mem_j1 = np.clip(np.asarray(j1_model.predict_proba(X_j1_s)[:, 1], dtype=float), 0.0, 1.0)
    sample_mem = sample_df.copy()
    sample_mem["j1_reaction_score"] = mem_j1
    X_s = build_decision_matrix(sample_mem, DECISION_FEATURE_COLS)

    mem_p_l2_raw = np.clip(np.asarray(bundle_obj["l2_model"].predict_proba(X_s)[:, 1], dtype=float), 1e-5, 1.0 - 1e-5)
    mem_p_lgb_raw = predict_lgb_mean_proba(bundle_obj["lgb_models"], X_s)
    mem_p_blend_raw = blend_raw_l2_lgb(mem_p_l2_raw, mem_p_lgb_raw, BLEND_W_L2, BLEND_W_LGB)

    mem_p_l2 = np.clip(apply_temperature_scaling(mem_p_l2_raw, float(bundle_obj["temp_l2"])), 0.0, 1.0)
    mem_p_lgb = np.clip(apply_temperature_scaling(mem_p_lgb_raw, float(bundle_obj["temp_lgb"])), 0.0, 1.0)
    mem_p_blend = np.clip(apply_temperature_scaling(mem_p_blend_raw, float(bundle_obj["temp_blend"])), 0.0, 1.0)
    mem_p_dec = mem_p_l2 if prob_source == "l2" else mem_p_blend
    mem_take, mem_tier, mem_smult, _ = apply_policy_frame(
        sample_mem,
        p_l2=mem_p_l2,
        p_blend=mem_p_blend,
        policy_spec=policy_spec,
        veto_cutoff=veto_cutoff,
        upgrade_cutoff=upgrade_cutoff,
        aplus_cutoff=aplus_cutoff,
    )
    mem_sl_tier = route_sl_tier_frame(sample_mem, sl_router_name, router_cfg["params"])

    engine = InterModelDecisionEngine(BUNDLE_DIR)
    reloaded = engine.score_frame(sample_df, use_precomputed_j1=False)

    diffs = {
        "j1_reaction_score": float(np.max(np.abs(mem_j1 - reloaded["j1_reaction_score"].to_numpy(dtype=float)))),
        "p_l2": float(np.max(np.abs(mem_p_l2 - reloaded["p_l2"].to_numpy(dtype=float)))),
        "p_lgb": float(np.max(np.abs(mem_p_lgb - reloaded["p_lgb"].to_numpy(dtype=float)))),
        "p_decision": float(np.max(np.abs(mem_p_dec - reloaded["p_decision"].to_numpy(dtype=float)))),
        "position_size_mult": float(np.max(np.abs(mem_smult - reloaded["position_size_mult"].to_numpy(dtype=float)))),
    }
    max_abs_diff = float(max(diffs.values()))
    dec_match = bool(np.array_equal(np.where(mem_take, "TAKE", "SKIP"), reloaded["decision"].to_numpy(dtype=object)))
    tier_match = bool(np.array_equal(mem_tier, reloaded["tier"].to_numpy(dtype=object)))
    sl_match = bool(np.array_equal(mem_sl_tier, reloaded["sl_tier"].to_numpy(dtype=object)))
    parity_ok = bool(max_abs_diff < PARITY_TOL and dec_match and tier_match and sl_match)

    parity_payload: dict[str, Any] = {
        "n_rows": int(len(sample_df)),
        "tolerance": PARITY_TOL,
        "max_abs_diff": max_abs_diff,
        "per_column_max_abs_diff": diffs,
        "decision_exact_match": dec_match,
        "tier_exact_match": tier_match,
        "sl_tier_exact_match": sl_match,
        "reload_parity_ok": parity_ok,
    }
    (BUNDLE_DIR / "bundle_parity_check.json").write_text(
        json.dumps(parity_payload, indent=2, allow_nan=False), encoding="utf-8"
    )

    assert parity_ok, f"Bundle reload parity FAILED: {json.dumps(parity_payload)}"
    print(
        f"[Export] Bundle saved to {BUNDLE_DIR} | "
        f"max_abs_diff={max_abs_diff:.3e} (< {PARITY_TOL:.0e}) | "
        f"exact_match(dec/tier/sl)={dec_match}/{tier_match}/{sl_match} | PARITY=PASS"
    )


if __name__ == "__main__":
    main()
