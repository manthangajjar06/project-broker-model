"""Step 3: Deterministic Inter-Model Decision Inference Engine (`predict_imc.py`).

Shared single source of truth for:
  - Deterministic model hyperparameters & logit-space blending weights
  - Causal bounded SL tier routing (`fixed_wide`, `fixed_medium`, `fixed_tight`,
    `adaptive_vol_react`, `causal_router_l1_l2`, `causal_router_cleared_med`)
  - Decision policy application (`TAKE` / `SKIP`, `A+` / `STD` / `SKIP`, sizing)
  - Standalone `InterModelDecisionEngine(bundle_dir)` supporting both batch
    `score_frame()` and single-trade `score_live_setup(layer1, layer2)`.

Zero CatBoost / XGBoost / Optuna / SHAP / hmmlearn hard imports.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import (  # noqa: E402
    DECISION_FEATURE_COLS,
    LAYER2_JOB1_MICRO_COLS,
    Layer1Proposal,
    Layer2Reaction,
    Layer3Decision,
    assert_no_banned_features,
)
from imc_paths import ensure_sys_paths  # noqa: E402
from imc_simulators import compute_bounded_sl_price  # noqa: E402

ensure_sys_paths()

from quant_ml_utils import (  # noqa: E402
    apply_temperature_scaling,
    sigmoid,
    to_logit,
)

# ---------------------------------------------------------------------------
# Locked Deterministic Model Constants (100% reproducible, no CatBoost)
# ---------------------------------------------------------------------------

L2_C_GRID: tuple[float, ...] = (0.05, 0.15, 0.50)
LGB_SEEDS: tuple[int, ...] = (23, 42, 77)
LGB_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "max_depth": 2,
    "num_leaves": 4,
    "min_child_samples": 40,
    "learning_rate": 0.03,
    "n_estimators": 90,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 2.0,
    "reg_lambda": 15.0,
    "n_jobs": 1,
    "verbose": -1,
}

BLEND_W_L2: float = 0.55
BLEND_W_LGB: float = 0.45

SIZE_MULT_STD: float = 0.50
SIZE_MULT_APLUS: float = 1.00

SL_TIER_TO_CANDIDATE: dict[str, str] = {
    "TIGHT": "datr_15",
    "MEDIUM": "datr_20",
    "WIDE": "baseline_25_datr",
}

assert_no_banned_features(DECISION_FEATURE_COLS, "predict_imc:DECISION_FEATURE_COLS")
assert_no_banned_features(LAYER2_JOB1_MICRO_COLS, "predict_imc:LAYER2_JOB1_MICRO_COLS")


# ---------------------------------------------------------------------------
# Pure Deterministic Feature & Probability Helpers
# ---------------------------------------------------------------------------

def _to_float_array(df: pd.DataFrame, col: str, default: float = np.nan) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), float(default), dtype=float)
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def build_decision_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = DECISION_FEATURE_COLS,
) -> np.ndarray:
    """Extract clean float64 feature matrix with +/-inf coerced to NaN."""
    cols = list(feature_cols)
    assert_no_banned_features(cols, "build_decision_matrix")
    if len(df) == 0:
        return np.empty((0, len(cols)), dtype=float)
    mat = np.column_stack([_to_float_array(df, c) for c in cols])
    return np.asarray(mat, dtype=np.float64)


def predict_lgb_mean_proba(models: Sequence[Any], X: np.ndarray) -> np.ndarray:
    """Average predicted probabilities across deterministic multi-seed LightGBM models."""
    if len(X) == 0:
        return np.empty(0, dtype=float)
    if not models:
        return np.full(len(X), np.nan, dtype=float)
    preds = []
    for m in models:
        if isinstance(m, lgb.Booster):
            p = np.asarray(m.predict(X), dtype=float)
        else:
            p = np.asarray(m.predict_proba(X)[:, 1], dtype=float)
        preds.append(np.clip(p, 1e-5, 1.0 - 1e-5))
    return np.clip(np.mean(np.vstack(preds), axis=0), 1e-5, 1.0 - 1e-5)


def blend_raw_l2_lgb(
    p_l2_raw: np.ndarray,
    p_lgb_raw: np.ndarray,
    w_l2: float = BLEND_W_L2,
    w_lgb: float = BLEND_W_LGB,
) -> np.ndarray:
    """Logit-space convex blend of raw L2 Logistic and shallow LightGBM probabilities."""
    p1 = np.clip(np.asarray(p_l2_raw, dtype=float), 1e-5, 1.0 - 1e-5)
    p2 = np.clip(np.asarray(p_lgb_raw, dtype=float), 1e-5, 1.0 - 1e-5)
    tot = max(float(w_l2) + float(w_lgb), 1e-12)
    z = (float(w_l2) / tot) * to_logit(p1) + (float(w_lgb) / tot) * to_logit(p2)
    return np.clip(sigmoid(z), 1e-5, 1.0 - 1e-5)


def compute_actionable_mask(df: pd.DataFrame) -> np.ndarray:
    """Locked Mode L1 actionable universe mask."""
    same_bar = _to_float_array(df, "same_bar", default=0.0)
    close_le_stop = _to_float_array(df, "close_le_stop", default=0.0)
    skip_pred = _to_float_array(df, "a5r_skip_pred", default=0.0)
    cb_above = _to_float_array(df, "cb_close_above_entry_r", default=np.nan)
    return (
        (same_bar == 0.0)
        & (close_le_stop == 0.0)
        & (skip_pred == 0.0)
        & np.isfinite(cb_above)
        & (cb_above <= 0.65)
    )


def compute_struct_clearance_mask(df: pd.DataFrame) -> np.ndarray:
    """Job 2 Run #6 all-weather structural clearance backbone."""
    d200 = _to_float_array(df, "cb_d_above_ema200", default=np.nan)
    e50_blk = _to_float_array(df, "cb_ema50_blocks_runner", default=np.nan)
    return (d200 == 1.0) & (e50_blk == 0.0)


# ---------------------------------------------------------------------------
# Causal Bounded SL Tier Router
# ---------------------------------------------------------------------------

def route_sl_tier_frame(
    df: pd.DataFrame,
    router_name: str,
    router_cfg: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Route every row strictly using causal pre-entry signals into TIGHT/MEDIUM/WIDE."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=object)

    name = str(router_name).strip()
    if name == "fixed_wide":
        return np.full(n, "WIDE", dtype=object)
    if name == "fixed_medium":
        return np.full(n, "MEDIUM", dtype=object)
    if name == "fixed_tight":
        return np.full(n, "TIGHT", dtype=object)

    vol_r = _to_float_array(df, "vol_ratio_2h")
    p_sw = _to_float_array(df, "a5r_p_sweep")
    c_loc = _to_float_array(df, "touch_close_loc")
    j1 = _to_float_array(df, "j1_reaction_score")
    e20_blk = _to_float_array(df, "cb_ema20_blocks_runner")

    cfg = dict(router_cfg or {})

    if name == "adaptive_vol_react":
        calm = (
            np.isfinite(vol_r) & (vol_r <= 1.05)
            & np.isfinite(p_sw) & (p_sw <= 0.45)
            & np.isfinite(c_loc) & (c_loc >= 0.55)
        )
        elev = (
            (np.isfinite(vol_r) & (vol_r >= 1.35))
            | (np.isfinite(p_sw) & (p_sw >= 0.65))
        )
        return np.where(calm, "TIGHT", np.where(elev, "WIDE", "MEDIUM")).astype(object)

    if name == "causal_router_l1_l2":
        vol_hi = float(cfg.get("vol_hi", 1.25))
        vol_lo = float(cfg.get("vol_lo", 0.95))
        sw_hi = float(cfg.get("sweep_hi", 0.55))
        sw_lo = float(cfg.get("sweep_lo", 0.40))
        cloc_lo = float(cfg.get("cloc_lo", 0.50))
        j1_hi = float(cfg.get("j1_hi", 0.72))
        j1_lo = float(cfg.get("j1_lo", 0.65))

        wide_mask = (
            (np.isfinite(vol_r) & (vol_r >= vol_hi))
            | (np.isfinite(p_sw) & (p_sw >= sw_hi))
            | (e20_blk == 1.0)
            | (np.isfinite(j1) & (j1 < j1_lo))
        )
        tight_mask = (
            (~wide_mask)
            & np.isfinite(vol_r) & (vol_r <= vol_lo)
            & np.isfinite(p_sw) & (p_sw <= sw_lo)
            & (e20_blk == 0.0)
            & np.isfinite(c_loc) & (c_loc >= cloc_lo)
            & np.isfinite(j1) & (j1 >= j1_hi)
        )
        return np.where(tight_mask, "TIGHT", np.where(wide_mask, "WIDE", "MEDIUM")).astype(object)

    if name == "causal_router_cleared_med":
        vol_med = float(cfg.get("vol_med", 1.15))
        sw_med = float(cfg.get("sweep_med", 0.50))
        j1_med = float(cfg.get("j1_med", 0.68))

        med_mask = (
            (e20_blk == 0.0)
            & np.isfinite(vol_r) & (vol_r <= vol_med)
            & np.isfinite(p_sw) & (p_sw <= sw_med)
            & ((~np.isfinite(j1)) | (j1 >= j1_med))
        )
        return np.where(med_mask, "MEDIUM", "WIDE").astype(object)

    raise ValueError(f"Unknown SL router name: {router_name!r}")


# ---------------------------------------------------------------------------
# Decision Policy Application
# ---------------------------------------------------------------------------

def apply_policy_frame(
    df: pd.DataFrame,
    p_l2: np.ndarray,
    p_blend: np.ndarray,
    policy_spec: Mapping[str, Any],
    veto_cutoff: np.ndarray | float | None = None,
    upgrade_cutoff: np.ndarray | float | None = None,
    aplus_cutoff: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Apply a transparent causal policy to produce `(take_mask, tiers, size_mult, reasons)`.

    All threshold arrays/floats must be fitted strictly on training folds (never eval).
    When a required ML probability is NaN (e.g. eval_year=2019 with 0 prior resolved rows),
    hybrid policies fall back cleanly to the zero-ML `struct_clearance` backbone while
    pure ML policies honestly skip (no leakage).
    """
    n = len(df)
    if n == 0:
        return (
            np.zeros(0, dtype=bool),
            np.empty(0, dtype=object),
            np.zeros(0, dtype=float),
            [],
        )

    act = compute_actionable_mask(df)
    sc = compute_struct_clearance_mask(df)
    e20_blk = _to_float_array(df, "cb_ema20_blocks_runner")
    d200 = _to_float_array(df, "cb_d_above_ema200")
    j1 = _to_float_array(df, "j1_reaction_score")

    kind = str(policy_spec["kind"])
    prob_source = str(policy_spec.get("prob_source", "blend"))
    p_vec = np.asarray(p_l2 if prob_source == "l2" else p_blend, dtype=float)
    p_ok = np.isfinite(p_vec)

    def _as_arr(val: np.ndarray | float | None) -> np.ndarray:
        if val is None:
            return np.full(n, np.nan, dtype=float)
        if np.ndim(val) == 0:
            return np.full(n, float(val), dtype=float)
        return np.asarray(val, dtype=float)

    v_cut = _as_arr(veto_cutoff)
    u_cut = _as_arr(upgrade_cutoff)
    a_cut = _as_arr(aplus_cutoff)

    veto_fired = np.zeros(n, dtype=bool)
    upgrade_fired = np.zeros(n, dtype=bool)

    if kind == "struct_clearance_only":
        take = act & sc
    elif kind == "all_actionable":
        take = act.copy()
    elif kind == "hybrid_sc_veto":
        # Skip bottom-risk tail ONLY when out-of-sample probability and training cutoff are finite.
        veto_fired = sc & p_ok & np.isfinite(v_cut) & (p_vec < v_cut)
        take = act & sc & (~veto_fired)
    elif kind == "hybrid_sc_veto_upgrade_d200_e20":
        veto_fired = sc & p_ok & np.isfinite(v_cut) & (p_vec < v_cut)
        cand_up = (
            (~sc)
            & (d200 == 1.0)
            & (e20_blk == 0.0)
            & p_ok
            & np.isfinite(u_cut)
            & (p_vec >= u_cut)
        )
        upgrade_fired = cand_up
        take = act & ((sc & (~veto_fired)) | cand_up)
    elif kind == "hybrid_sc_veto_upgrade_hi_prob":
        veto_fired = sc & p_ok & np.isfinite(v_cut) & (p_vec < v_cut)
        cand_up = (~sc) & p_ok & np.isfinite(u_cut) & (p_vec >= u_cut)
        upgrade_fired = cand_up
        take = act & ((sc & (~veto_fired)) | cand_up)
    elif kind == "hybrid_sc_plus_d200_j1":
        # Zero extra ML threshold: upgrade d200-bullish, ema20-cleared setups with strong J1 reaction
        j1_thr = float(policy_spec.get("j1_upgrade_thr", 0.72))
        veto_fired = sc & p_ok & np.isfinite(v_cut) & (p_vec < v_cut)
        cand_up = (~sc) & (d200 == 1.0) & (e20_blk == 0.0) & np.isfinite(j1) & (j1 >= j1_thr)
        upgrade_fired = cand_up
        take = act & ((sc & (~veto_fired)) | cand_up)
    elif kind == "ml_threshold":
        # Pure ML policy: requires finite out-of-sample probability and finite training cutoff.
        take = act & p_ok & np.isfinite(v_cut) & (p_vec >= v_cut)
        veto_fired = act & p_ok & np.isfinite(v_cut) & (p_vec < v_cut)
    else:
        raise ValueError(f"Unknown policy kind: {kind!r}")

    # Tier assignment: A+ for ema20-cleared structural winners OR top-conviction upgraded rows
    aplus_mask = take & (
        (sc & (e20_blk == 0.0))
        | (upgrade_fired & p_ok & np.isfinite(a_cut) & (p_vec >= a_cut))
    )
    tiers = np.where(~take, "SKIP", np.where(aplus_mask, "A+", "STD")).astype(object)
    size_mult = np.where(~take, 0.0, np.where(aplus_mask, SIZE_MULT_APLUS, SIZE_MULT_STD)).astype(float)

    # Human-readable deterministic reasons
    reasons: list[str] = []
    for i in range(n):
        if not act[i]:
            reasons.append("not_actionable_gate")
        elif not take[i]:
            if veto_fired[i]:
                reasons.append(f"ml_risk_veto(p={p_vec[i]:.3f}<{v_cut[i]:.3f})")
            elif kind == "ml_threshold" and not p_ok[i]:
                reasons.append("no_prior_ml_model_2019")
            else:
                reasons.append("struct_clearance_skip")
        else:
            parts = []
            if upgrade_fired[i]:
                parts.append("ml_upgrade")
            elif sc[i]:
                parts.append("struct_cleared")
            else:
                parts.append("actionable_pass")
            if tiers[i] == "A+":
                parts.append("ema20_clear_or_top_prob")
            if p_ok[i]:
                parts.append(f"p={p_vec[i]:.3f}")
            else:
                parts.append("p=na_fallback")
            reasons.append("|".join(parts))

    return take, tiers, size_mult, reasons


# ---------------------------------------------------------------------------
# Standalone Bundle Inference Engine
# ---------------------------------------------------------------------------

class InterModelDecisionEngine:
    """Deterministic reloaded inference engine for Step 3 serialized bundles."""

    def __init__(self, bundle_dir: Path | str) -> None:
        self.bundle_dir = Path(bundle_dir)
        if not self.bundle_dir.is_dir():
            raise FileNotFoundError(f"IMC bundle directory not found: {self.bundle_dir}")

        meta_path = self.bundle_dir / "decision_meta.json"
        router_path = self.bundle_dir / "sl_router_config.json"
        j1_path = self.bundle_dir / "j1_reaction_model.joblib"
        l2_path = self.bundle_dir / "decision_l2.joblib"

        for p in (meta_path, router_path, j1_path, l2_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required bundle file missing: {p}")

        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.router_config: dict[str, Any] = json.loads(router_path.read_text(encoding="utf-8"))
        self.j1_model: Any = joblib.load(j1_path)
        self.l2_model: Any = joblib.load(l2_path)

        lgb_files = self.meta.get("lgb_model_files")
        if lgb_files:
            self.lgb_paths = [self.bundle_dir / str(f) for f in lgb_files]
        else:
            self.lgb_paths = sorted(self.bundle_dir.glob("decision_lgb_seed*.txt"))
        if not self.lgb_paths:
            raise FileNotFoundError(f"No LightGBM seed model files found in {self.bundle_dir}")
        self.lgb_models: list[lgb.Booster] = [lgb.Booster(model_file=str(p)) for p in self.lgb_paths]

        self.feature_cols: list[str] = list(self.meta.get("decision_feature_cols", DECISION_FEATURE_COLS))
        self.j1_feature_cols: list[str] = list(self.meta.get("j1_feature_cols", LAYER2_JOB1_MICRO_COLS))
        assert_no_banned_features(self.feature_cols, "InterModelDecisionEngine:feature_cols")
        assert_no_banned_features(self.j1_feature_cols, "InterModelDecisionEngine:j1_feature_cols")

        self.w_l2: float = float(self.meta.get("blend_w_l2", BLEND_W_L2))
        self.w_lgb: float = float(self.meta.get("blend_w_lgb", BLEND_W_LGB))
        self.temp_l2: float = float(self.meta.get("temp_l2", 1.0))
        self.temp_lgb: float = float(self.meta.get("temp_lgb", 1.0))
        self.temp_blend: float = float(self.meta.get("temp_blend", 1.0))

        self.policy_spec: dict[str, Any] = dict(self.meta["winning_policy_spec"])
        self.veto_cutoff: float | None = (
            float(self.meta["veto_cutoff"]) if self.meta.get("veto_cutoff") is not None else None
        )
        self.upgrade_cutoff: float | None = (
            float(self.meta["upgrade_cutoff"]) if self.meta.get("upgrade_cutoff") is not None else None
        )
        self.aplus_cutoff: float | None = (
            float(self.meta["aplus_cutoff"]) if self.meta.get("aplus_cutoff") is not None else None
        )
        self.sl_router_name: str = str(self.router_config.get("router_name", "fixed_wide"))
        self.sl_router_params: dict[str, Any] = dict(self.router_config.get("params", {}))

    def _compute_j1_scores(self, df: pd.DataFrame, use_precomputed_j1: bool) -> np.ndarray:
        if use_precomputed_j1 and "j1_reaction_score" in df.columns:
            return _to_float_array(df, "j1_reaction_score")
        if len(df) == 0:
            return np.empty(0, dtype=float)
        X_j1 = np.column_stack([_to_float_array(df, c) for c in self.j1_feature_cols])
        return np.clip(np.asarray(self.j1_model.predict_proba(X_j1)[:, 1], dtype=float), 0.0, 1.0)

    def _resolve_stop_and_risk(
        self,
        df: pd.DataFrame,
        sl_tiers: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(df)
        rec_stop = np.full(n, np.nan, dtype=float)
        rec_risk = np.full(n, np.nan, dtype=float)
        if n == 0:
            return rec_stop, rec_risk

        # Resolve entry reference defensively (prefer explicit live_entry_ref).
        entry_arr = _to_float_array(df, "live_entry_ref")
        for alt_col in ("swing_live_entry", "return_close"):
            if alt_col in df.columns:
                alt_arr = _to_float_array(df, alt_col)
                missing_e = ~np.isfinite(entry_arr)
                entry_arr[missing_e] = alt_arr[missing_e]

        # 1. Per-row precomputed stop/risk when finite for the routed tier.
        tier_suffix = {"TIGHT": "tight", "MEDIUM": "medium", "WIDE": "wide"}
        for tier_label, suf in tier_suffix.items():
            sp_col = f"stop_price_{suf}"
            rk_col = f"risk_pct_{suf}"
            if sp_col not in df.columns:
                continue
            sp_arr = _to_float_array(df, sp_col)
            rk_arr = _to_float_array(df, rk_col) if rk_col in df.columns else np.full(n, np.nan, dtype=float)
            m = (sl_tiers == tier_label) & np.isfinite(sp_arr)
            if np.any(m):
                rec_stop[m] = sp_arr[m]
                rk_ok = m & np.isfinite(rk_arr)
                rec_risk[rk_ok] = rk_arr[rk_ok]
                rk_calc = m & (~np.isfinite(rk_arr)) & np.isfinite(entry_arr) & (entry_arr > 0)
                rec_risk[rk_calc] = np.maximum(entry_arr[rk_calc] - sp_arr[rk_calc], 0.0) / entry_arr[rk_calc]

        # 2. For rows still missing a stop price, compute from live geometric fields.
        need = ~np.isfinite(rec_stop)
        if np.any(need):
            a5s_arr = _to_float_array(df, "a5r_stop")
            tzl_arr = _to_float_array(df, "true_zone_low")
            datr_arr = _to_float_array(df, "fill_datr")
            a2h_arr = _to_float_array(df, "cb_touch_atr2h")
            tlo_arr = _to_float_array(df, "touch_low")
            q85_arr = _to_float_array(df, "a5r_q85_sweep_atr")
            vol_arr = _to_float_array(df, "vol_ratio_2h")
            psw_arr = _to_float_array(df, "a5r_p_sweep")
            cloc_arr = _to_float_array(df, "touch_close_loc")

            for i in np.where(need)[0]:
                cand = SL_TIER_TO_CANDIDATE[str(sl_tiers[i])]
                if cand == "a5r_stop":
                    if np.isfinite(a5s_arr[i]):
                        rec_stop[i] = float(a5s_arr[i])
                        if np.isfinite(entry_arr[i]) and entry_arr[i] > 0:
                            rec_risk[i] = max(entry_arr[i] - rec_stop[i], 0.0) / entry_arr[i]
                    continue
                if not (
                    np.isfinite(entry_arr[i])
                    and np.isfinite(a5s_arr[i])
                    and np.isfinite(tzl_arr[i])
                    and np.isfinite(datr_arr[i])
                    and datr_arr[i] > 0.0
                ):
                    continue
                sp, _ = compute_bounded_sl_price(
                    candidate_name=cand,
                    live_entry_ref=float(entry_arr[i]),
                    a5r_stop=float(a5s_arr[i]),
                    true_zone_low=float(tzl_arr[i]),
                    fill_datr=float(datr_arr[i]),
                    touch_atr2h=float(a2h_arr[i]) if np.isfinite(a2h_arr[i]) else float(datr_arr[i]) * 0.5,
                    touch_low=float(tlo_arr[i]) if np.isfinite(tlo_arr[i]) else float(tzl_arr[i]),
                    a5r_q85_sweep_atr=float(q85_arr[i]),
                    vol_ratio_2h=float(vol_arr[i]),
                    a5r_p_sweep=float(psw_arr[i]),
                    touch_close_loc=float(cloc_arr[i]),
                )
                rec_stop[i] = sp
                if entry_arr[i] > 0:
                    rec_risk[i] = max(entry_arr[i] - sp, 0.0) / entry_arr[i]
        return rec_stop, rec_risk

    def score_frame(
        self,
        bridge_df: pd.DataFrame,
        use_precomputed_j1: bool = False,
    ) -> pd.DataFrame:
        """Score a DataFrame of Layer 1 + Layer 2 signals deterministically."""
        work = bridge_df.copy()
        j1_scores = self._compute_j1_scores(work, use_precomputed_j1=use_precomputed_j1)
        work["j1_reaction_score"] = j1_scores

        X = build_decision_matrix(work, self.feature_cols)
        if len(work) > 0:
            p_l2_raw = np.clip(np.asarray(self.l2_model.predict_proba(X)[:, 1], dtype=float), 1e-5, 1.0 - 1e-5)
            p_lgb_raw = predict_lgb_mean_proba(self.lgb_models, X)
            p_blend_raw = blend_raw_l2_lgb(p_l2_raw, p_lgb_raw, w_l2=self.w_l2, w_lgb=self.w_lgb)

            p_l2 = np.clip(apply_temperature_scaling(p_l2_raw, self.temp_l2), 0.0, 1.0)
            p_lgb = np.clip(apply_temperature_scaling(p_lgb_raw, self.temp_lgb), 0.0, 1.0)
            p_blend = np.clip(apply_temperature_scaling(p_blend_raw, self.temp_blend), 0.0, 1.0)
        else:
            p_l2 = np.empty(0, dtype=float)
            p_lgb = np.empty(0, dtype=float)
            p_blend = np.empty(0, dtype=float)

        prob_source = str(self.policy_spec.get("prob_source", "blend"))
        p_decision = p_l2 if prob_source == "l2" else p_blend

        take_mask, tiers, size_mult, reasons = apply_policy_frame(
            df=work,
            p_l2=p_l2,
            p_blend=p_blend,
            policy_spec=self.policy_spec,
            veto_cutoff=self.veto_cutoff,
            upgrade_cutoff=self.upgrade_cutoff,
            aplus_cutoff=self.aplus_cutoff,
        )
        sl_tiers = route_sl_tier_frame(work, self.sl_router_name, self.sl_router_params)
        rec_stop, rec_risk = self._resolve_stop_and_risk(work, sl_tiers)

        out = pd.DataFrame(index=bridge_df.index)
        out["j1_reaction_score"] = j1_scores
        out["p_l2"] = p_l2
        out["p_lgb"] = p_lgb
        out["p_decision"] = p_decision
        out["decision"] = np.where(take_mask, "TAKE", "SKIP")
        out["tier"] = tiers
        out["sl_tier"] = sl_tiers
        out["recommended_stop"] = rec_stop
        out["recommended_risk_pct"] = rec_risk
        out["position_size_mult"] = size_mult
        out["decision_reasons"] = reasons
        return out

    def score_live_setup(
        self,
        layer1: Layer1Proposal,
        layer2: Layer2Reaction,
    ) -> Layer3Decision:
        """Single-trade advisory interface returning a `Layer3Decision` dataclass.

        Raises `ValueError` instead of silently falling back to `layer1.a5r_stop`
        when the routed SL tier's stop price cannot be resolved from either
        precomputed `stop_price_{tier}` or live geometry (`true_zone_low`,
        `fill_datr`, `live_entry_ref`).
        """
        row_dict = {**layer1.to_dict(), **layer2.to_dict()}
        # Provide safe default actionable flags when caller supplies live post-touch packet
        row_dict.setdefault("same_bar", 0)
        row_dict.setdefault("close_le_stop", 0)
        use_pre_j1 = np.isfinite(float(layer2.j1_reaction_score))
        scored = self.score_frame(pd.DataFrame([row_dict]), use_precomputed_j1=use_pre_j1)
        r = scored.iloc[0]

        decision = str(r["decision"])
        tier = str(r["tier"])
        sl_tier = str(r["sl_tier"])
        sl_cand = SL_TIER_TO_CANDIDATE[sl_tier]
        p_dec = float(r["p_decision"]) if np.isfinite(r["p_decision"]) else float("nan")
        rec_stop_raw = float(r["recommended_stop"])
        if not np.isfinite(rec_stop_raw):
            suf = sl_tier.lower()
            raise ValueError(
                f"Cannot resolve stop_price for sl_tier={sl_tier!r} (sl_candidate={sl_cand!r}) "
                f"on {layer1.symbol}@{layer1.decided_at}: supply either precomputed "
                f"`stop_price_{suf}` or finite (`a5r_stop`, `true_zone_low`, `fill_datr` > 0, "
                f"`live_entry_ref`). Refusing to fall back silently to `layer1.a5r_stop`."
            )
        rec_stop = rec_stop_raw
        rec_risk = float(r["recommended_risk_pct"]) if np.isfinite(r["recommended_risk_pct"]) else float("nan")
        live_entry_ref = (
            float(layer2.live_entry_ref)
            if np.isfinite(float(layer2.live_entry_ref))
            else float("nan")
        )
        reason = str(r["decision_reasons"])

        return Layer3Decision(
            symbol=str(layer1.symbol),
            decided_at=str(layer1.decided_at),
            zone_start=int(layer1.zone_start),
            zone_end=int(layer1.zone_end),
            action=tier,
            entry_mode=str(layer1.entry_mode),
            sl_candidate=sl_cand,
            sl_tier=sl_tier,
            stop_price=rec_stop,
            live_entry_ref=live_entry_ref,
            decision_score=p_dec,
            override_applied=("ml_risk_veto" in reason or "ml_upgrade" in reason),
            reason=reason,
            extra={
                "decision": decision,
                "j1_reaction_score": float(r["j1_reaction_score"]) if np.isfinite(r["j1_reaction_score"]) else None,
                "p_l2": float(r["p_l2"]) if np.isfinite(r["p_l2"]) else None,
                "p_lgb": float(r["p_lgb"]) if np.isfinite(r["p_lgb"]) else None,
                "recommended_risk_pct": rec_risk if np.isfinite(rec_risk) else None,
                "position_size_mult": float(r["position_size_mult"]),
            },
        )
