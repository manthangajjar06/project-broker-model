"""V2 Phase C: Bounded `K=4` LCB-Pessimistic Contextual Exit/SL Bandit & OPE Evaluator.

Implements Pillar 5 exit routing strictly inside `RL/Model/inter model communication/` on
pre-2024 data (`date < "2024-01-01"`):
  - Bounded `K = 4` action space:
      a_0 (`SAFE_ANCHOR`)           : Mode L1 + 2.5x dATR + P4_SWING_SAFE (Run #6 safe fallback; mu_0=0, sigma_0=0)
      a_1 (`RUNNER_WIDE`)           : Mode L1 + 2.0x dATR + P3_SWING_RUNNER (`1.5R` TP)
      a_2 (`RUNNER_TRAIL`)          : Mode L1 + 2.0x dATR + P3_DECOUPLED trail (`+1.75 dATR` arm / `1.50 dATR` trail)
      a_3 (`TIGHT_PULLBACK_RUNNER`) : Mode L2 + 1.5x dATR + P3_DECOUPLED fixed TP `3.75 dATR` (cost_r_15 <= 0.065 gate)
  - Compact orthogonal context (`d == 12 <= 12`).
  - Trains advantage regressors `Delta_{i,a} = r10_{i,a} - r10_{i,a0}` strictly on cost-clean `r10`
    (rejects `r25`/`25bps` loudly!).
  - Uncertainty via `B = 50` monthly block-bootstrap replicates (`YYYY-MM` blocks) + fold-local
    Mahalanobis OOD detector automatically falling back to `a_0` on OOD inputs (`d_mahal > tau_ood_hard`).
  - Off-Policy Evaluation (OPE) suite: `SNIPS`, `DR` (Doubly Robust), and `SWITCH-DR` with hard
    propensity floor guard (`>= 0.05`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import assert_no_banned_features  # noqa: E402
from imc_paths import COMPOSITE_KEY_COLS, IMC_DIR  # noqa: E402
from v2_footprint_sector import simulate_sector_capped_concurrency  # noqa: E402
from v2_validation_utils import (  # noqa: E402
    CombinatorialPurgedCV,
    TrialLedger,
    assert_zero_fold_overlap,
    compute_cscv_pbo,
)
from quant_ml_utils import compute_portfolio_stats  # noqa: E402

PRE_2024_CUTOFF: str = "2024-01-01"
ARM_NAMES: tuple[str, ...] = (
    "a0_safe_p4",
    "a1_runner_p3_20",
    "a2_runner_p3_trail",
    "a3_l2_p3_fix15",
)
COST_R_15_MAX_GATE: float = 0.065
N_BOOTSTRAP_BLOCKS: int = 50
MIN_PROPENSITY_FLOOR: float = 0.05

BANDIT_CONTEXT_COLS: tuple[str, ...] = (
    "vol_ratio_2h",
    "atr_pctile_100",
    "zone_height_datr",
    "uoc_lower_wick_datr",
    "target_span_datr",
    "cb_d_above_ema200",
    "cb_ema50_blocks_runner",
    "htf_d_anchor_is_mature_fresh",
    "htf_d_supply_proximity",
    "fp_vpin_10b",
    "is_sec_rollover_1_2",
    "pc_blend_p3_25_llr",
)
assert len(BANDIT_CONTEXT_COLS) == 12 <= 12
assert_no_banned_features(BANDIT_CONTEXT_COLS, "BANDIT_CONTEXT_COLS")

DEFAULT_FEATURES_CSV: Path = IMC_DIR / "v2_features_pre2024.csv"
DEFAULT_PC_OOF_CSV: Path = IMC_DIR / "v2_phase_c_oof_scores.csv"
DEFAULT_PC_LEDGER_JSON: Path = IMC_DIR / "v2_phase_c_trial_ledger.json"

DEFAULT_OUT_CSV: Path = IMC_DIR / "v2_exit_bandit_oof.csv"
DEFAULT_CFG_JSON: Path = IMC_DIR / "v2_exit_bandit_config.json"
DEFAULT_REPORT_TXT: Path = IMC_DIR / "v2_exit_bandit_report.txt"


# ---------------------------------------------------------------------------
# Off-Policy Evaluation (OPE) Suite: SNIPS, DR & SWITCH-DR
# ---------------------------------------------------------------------------

def _validate_ope_inputs(
    actions_logged: np.ndarray,
    rewards_logged: np.ndarray,
    propensities: np.ndarray,
    target_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(actions_logged, dtype=np.int64).ravel()
    r = np.asarray(rewards_logged, dtype=np.float64).ravel()
    p_b = np.asarray(propensities, dtype=np.float64).ravel()
    pi_t = np.asarray(target_probs, dtype=np.float64)
    if not (len(a) == len(r) == len(p_b) == pi_t.shape[0]):
        raise ValueError("OPE input length mismatch.")
    if np.any(p_b < MIN_PROPENSITY_FLOOR) or np.any(p_b > 1.0):
        raise ValueError(
            f"OPE propensity floor violation: all logged propensities must be in [{MIN_PROPENSITY_FLOOR}, 1.0], "
            f"got [{float(np.min(p_b)):.4f}, {float(np.max(p_b)):.4f}]."
        )
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(pi_t)):
        raise ValueError("OPE rewards/target_probs must be finite.")
    return a, r, p_b, pi_t


def evaluate_ope_snips(
    actions_logged: np.ndarray,
    rewards_logged: np.ndarray,
    propensities: np.ndarray,
    target_probs: np.ndarray,
) -> dict[str, float]:
    """Self-Normalized Importance Sampling (SNIPS, Swaminathan & Joachims 2015)."""
    a, r, p_b, pi_t = _validate_ope_inputs(actions_logged, rewards_logged, propensities, target_probs)
    idx = np.arange(len(a))
    w = pi_t[idx, a] / p_b
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return {"value": 0.0, "se": 0.0, "ess": 0.0}
    val = float(np.sum(w * r) / w_sum)
    var = float(np.sum(((w / w_sum) ** 2) * ((r - val) ** 2)))
    ess = float((w_sum ** 2) / max(float(np.sum(w ** 2)), 1e-12))
    return {"value": val, "se": math.sqrt(max(0.0, var)), "ess": ess}


def evaluate_ope_dr(
    actions_logged: np.ndarray,
    rewards_logged: np.ndarray,
    propensities: np.ndarray,
    target_probs: np.ndarray,
    q_hat: np.ndarray,
) -> dict[str, float]:
    """Doubly Robust OPE estimator (Dudik, Langford & Li 2011)."""
    a, r, p_b, pi_t = _validate_ope_inputs(actions_logged, rewards_logged, propensities, target_probs)
    q = np.asarray(q_hat, dtype=np.float64)
    if q.shape != pi_t.shape:
        raise ValueError(f"q_hat shape {q.shape} != target_probs shape {pi_t.shape}.")
    idx = np.arange(len(a))
    w = pi_t[idx, a] / p_b
    dm_term = np.sum(pi_t * q, axis=1)
    dr_i = dm_term + w * (r - q[idx, a])
    return {
        "value": float(np.mean(dr_i)),
        "se": float(np.std(dr_i, ddof=1) / math.sqrt(max(len(dr_i), 1))),
        "dm_value": float(np.mean(dm_term)),
    }


def evaluate_ope_switch_dr(
    actions_logged: np.ndarray,
    rewards_logged: np.ndarray,
    propensities: np.ndarray,
    target_probs: np.ndarray,
    q_hat: np.ndarray,
    *,
    tau_switch: float = 10.0,
) -> dict[str, float]:
    """SWITCH-DR OPE estimator (Wang, Agarwal & Dudik 2017) bounding variance via importance cap `tau`."""
    a, r, p_b, pi_t = _validate_ope_inputs(actions_logged, rewards_logged, propensities, target_probs)
    q = np.asarray(q_hat, dtype=np.float64)
    idx = np.arange(len(a))
    w = pi_t[idx, a] / p_b
    dm_term = np.sum(pi_t * q, axis=1)
    sw_mask = (w <= float(tau_switch)).astype(np.float64)
    sw_i = dm_term + sw_mask * w * (r - q[idx, a])
    return {
        "value": float(np.mean(sw_i)),
        "se": float(np.std(sw_i, ddof=1) / math.sqrt(max(len(sw_i), 1))),
        "switch_rate": float(1.0 - np.mean(sw_mask)),
    }


# ---------------------------------------------------------------------------
# LCB-Pessimistic Contextual Exit Bandit (`B=50` Monthly Block-Bootstrap + OOD)
# ---------------------------------------------------------------------------

class LCBPessimisticExitBandit:
    """Bounded `K=4` contextual bandit with monthly block-bootstrap LCB & Mahalanobis OOD guard."""

    def __init__(
        self,
        *,
        lambda_pess: float = 1.0,
        n_bootstrap: int = N_BOOTSTRAP_BLOCKS,
        ridge_alpha: float = 60.0,
        cost_r_15_max: float = COST_R_15_MAX_GATE,
        seed: int = 42,
    ) -> None:
        self.lambda_pess = float(lambda_pess)
        self.n_bootstrap = int(n_bootstrap)
        self.ridge_alpha = float(ridge_alpha)
        self.cost_r_15_max = float(cost_r_15_max)
        self.seed = int(seed)
        self._medians: np.ndarray = np.zeros(0, dtype=np.float64)
        self._scaler: StandardScaler | None = None
        self._models: dict[int, list[Ridge]] = {}
        self._cov_inv: np.ndarray = np.eye(1, dtype=np.float64)
        self._tau_ood_soft: float = 10.0
        self._tau_ood_hard: float = 15.0

    def _clean_x(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if fit:
            meds = np.nanmedian(arr, axis=0)
            self._medians = np.where(np.isfinite(meds), meds, 0.0)
        return np.where(np.isfinite(arr), arr, self._medians)

    def fit(
        self,
        X_tr: np.ndarray,
        r_clean_arms: np.ndarray,
        month_blocks: Sequence[str],
        *,
        r_clean_col_names: Sequence[str] | None = None,
    ) -> "LCBPessimisticExitBandit":
        """Fit bootstrap advantage models `Delta_a = r10_a - r10_a0` strictly on fixed-cost `r10`."""
        if r_clean_col_names is not None:
            for cn in r_clean_col_names:
                cl = str(cn).lower()
                if "r25" in cl or "25bps" in cl or "25_bps" in cl:
                    raise ValueError(f"Bandit refuses variable-cost 25bps reward column: {cn!r}")
        if X_tr.shape[1] > 12:
            raise ValueError(f"Bandit context budget violated: d={X_tr.shape[1]} > 12")
        if r_clean_arms.shape[1] != 4:
            raise ValueError(f"Expected K=4 arms, got {r_clean_arms.shape[1]}")

        Xc = self._clean_x(X_tr, fit=True)
        self._scaler = StandardScaler().fit(Xc)
        Z = np.clip(self._scaler.transform(Xc), -6.0, 6.0)

        # Fold-local regularized Mahalanobis OOD metric
        d = Z.shape[1]
        cov = np.cov(Z, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov_reg = cov + 0.25 * np.eye(d)
        self._cov_inv = np.linalg.inv(cov_reg)
        d_mahal = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", Z, self._cov_inv, Z), 0.0))
        self._tau_ood_soft = float(np.quantile(d_mahal, 0.98))
        self._tau_ood_hard = float(np.quantile(d_mahal, 0.999)) + 2.5

        # Monthly block-bootstrap index table
        m_arr = np.asarray([str(m) for m in month_blocks])
        uniq_m = np.unique(m_arr)
        m_to_idx = [np.flatnonzero(m_arr == um) for um in uniq_m]
        rng = np.random.default_rng(self.seed)

        r0 = r_clean_arms[:, 0]
        self._models = {1: [], 2: [], 3: []}
        for b in range(self.n_bootstrap):
            if len(m_to_idx) >= 2:
                picks = rng.integers(0, len(m_to_idx), size=len(m_to_idx))
                b_idx = np.concatenate([m_to_idx[int(pi)] for pi in picks])
            else:
                b_idx = rng.integers(0, len(Z), size=len(Z))
            Zb = Z[b_idx]
            for a in (1, 2, 3):
                delta_a = np.where(np.isfinite(r_clean_arms[b_idx, a] - r0[b_idx]), r_clean_arms[b_idx, a] - r0[b_idx], 0.0)
                reg = Ridge(alpha=self.ridge_alpha).fit(Zb, delta_a)
                self._models[a].append(reg)
        return self

    def predict(
        self,
        X_te: np.ndarray,
        cost_r_15: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return chosen arm, LCB matrix, advantage means, bootstrap stds, and OOD fallback flag."""
        assert self._scaler is not None
        Xc = self._clean_x(X_te, fit=False)
        Z = self._scaler.transform(Xc)
        d_mahal = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", Z, self._cov_inv, Z), 0.0))
        is_ood = d_mahal > self._tau_ood_hard

        # Clip Z only for Ridge inference; OOD flag uses true unclipped d_mahal!
        Zc = np.clip(Z, -6.0, 6.0)
        n = len(Xc)
        mu = np.zeros((n, 4), dtype=np.float64)
        sig = np.zeros((n, 4), dtype=np.float64)
        lcb = np.zeros((n, 4), dtype=np.float64)

        ood_inflate = 0.20 * np.maximum(0.0, d_mahal - self._tau_ood_soft)
        c15 = np.asarray(cost_r_15, dtype=np.float64).ravel()
        a3_blocked = (~np.isfinite(c15)) | (c15 > self.cost_r_15_max)

        for a in (1, 2, 3):
            preds = np.vstack([m.predict(Zc) for m in self._models[a]])
            mu_a = np.mean(preds, axis=0)
            sd_a = np.std(preds, axis=0, ddof=1) if preds.shape[0] >= 2 else np.zeros(n, dtype=np.float64)
            sd_eff = np.sqrt(sd_a ** 2 + ood_inflate ** 2)
            mu[:, a] = mu_a
            sig[:, a] = sd_eff
            lcb[:, a] = mu_a - self.lambda_pess * sd_eff

        # Hard cost gate on a_3 (`TIGHT_PULLBACK_RUNNER` Mode L2 1.5x dATR)
        lcb[a3_blocked, 3] = -1e9
        chosen = np.argmax(lcb, axis=1).astype(np.int64)
        # Hard OOD fallback to a_0 (`SAFE_ANCHOR` Run #6)
        chosen[is_ood] = 0
        return {
            "chosen_arm": chosen,
            "mu": mu,
            "sigma": sig,
            "lcb": lcb,
            "d_mahal": d_mahal,
            "ood_fallback": is_ood,
            "a3_blocked": a3_blocked,
        }


# ---------------------------------------------------------------------------
# Reward Matrix Builder & End-to-End CPCV(10, 2) Runner
# ---------------------------------------------------------------------------

def _build_arm_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(r10_arms, r25_arms, cost_r_15)` with unconditional `0.0R` for unfilled Mode L2."""
    n = len(df)
    r10_a0 = pd.to_numeric(df["r10_wide"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    r25_a0 = pd.to_numeric(df["r25_wide"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    r10_a1 = pd.to_numeric(df["r10_p3_20"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    r25_a1 = pd.to_numeric(df["r25_p3_20"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    r10_a2 = pd.to_numeric(df["r10_p3_dec_trail_20"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    r25_a2 = pd.to_numeric(df["r25_p3_dec_trail_20"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    f_l2 = (pd.to_numeric(df["filled_l2_p3_fix_15"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) == 1.0)
    r10_a3 = np.where(f_l2, pd.to_numeric(df["r10_l2_p3_fix_15"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    r25_a3 = np.where(f_l2, pd.to_numeric(df["r25_l2_p3_fix_15"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0)

    rp15 = pd.to_numeric(df["risk_pct_p4_15"], errors="coerce").to_numpy(dtype=np.float64)
    cost_r_15 = np.where(np.isfinite(rp15) & (rp15 > 1e-6), 0.0025 / np.maximum(rp15, 1e-6), np.inf)

    return (
        np.column_stack([r10_a0, r10_a1, r10_a2, r10_a3]),
        np.column_stack([r25_a0, r25_a1, r25_a2, r25_a3]),
        cost_r_15,
    )


def _eval_arm_portfolio(
    df: pd.DataFrame,
    chosen: np.ndarray,
    r25_arms: np.ndarray,
    r10_arms: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    cap_mode: str = "sector",
    n_trials: int = 21,
) -> dict[str, Any]:
    idx = np.arange(len(df))
    r25 = r25_arms[idx, chosen]
    r10 = r10_arms[idx, chosen]
    sub = df.copy()
    sub["_r25"] = r25
    sub["_r10"] = r10
    if mask is not None:
        sub = sub.loc[mask].copy()
    sub = sub.reset_index(drop=True)
    if len(sub) == 0:
        return {"n": 0, "exp25": 0.0, "exp10": 0.0, "tot25": 0.0, "pf": 0.0, "dd": 0.0}
    if cap_mode == "sector":
        cap = simulate_sector_capped_concurrency(sub, return_col="_r25", start_col="entry_time", end_col="resolve_time", max_open=8, n_trials=n_trials)
        acc = cap["accepted_indices"]
    else:
        from quant_ml_utils import simulate_capped_concurrency
        cap = simulate_capped_concurrency(sub, return_col="_r25", start_col="entry_time", end_col="resolve_time", max_open=8, n_trials=n_trials)
        acc = cap["accepted_indices"]
    ra = sub.loc[acc, "_r25"].to_numpy(dtype=float)
    r1a = sub.loc[acc, "_r10"].to_numpy(dtype=float)
    st = compute_portfolio_stats(ra, n_trials=n_trials)
    return {
        "n": int(st["n"]),
        "exp25": float(np.mean(ra)) if len(ra) > 0 else 0.0,
        "exp10": float(np.mean(r1a)) if len(r1a) > 0 else 0.0,
        "tot25": float(np.sum(ra)) if len(ra) > 0 else 0.0,
        "pf": float(st["pf"]),
        "dd": float(st["max_dd"]),
        "grn": float(100.0 * np.mean(ra > 0.0)) if len(ra) > 0 else 0.0,
    }


def run_exit_bandit_pipeline(
    features_csv: Path = DEFAULT_FEATURES_CSV,
    pc_oof_csv: Path = DEFAULT_PC_OOF_CSV,
    pc_ledger_json: Path = DEFAULT_PC_LEDGER_JSON,
    out_csv: Path = DEFAULT_OUT_CSV,
    cfg_json: Path = DEFAULT_CFG_JSON,
    report_txt: Path = DEFAULT_REPORT_TXT,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    feat_df = pd.read_csv(features_csv)
    pc_df = pd.read_csv(pc_oof_csv)
    assert str(feat_df["return_date"].astype(str).max()) < PRE_2024_CUTOFF
    assert int(pd.to_numeric(feat_df["return_year"]).max()) <= 2023

    df = feat_df.merge(
        pc_df[list(COMPOSITE_KEY_COLS) + ["pc_blend_p3_25_llr", "pc_blend_p4_llr"]],
        on=COMPOSITE_KEY_COLS,
        how="inner",
        validate="one_to_one",
    )
    df = df.sort_values("entry_time", kind="mergesort").reset_index(drop=True)
    n = len(df)
    years = pd.to_numeric(df["return_year"]).to_numpy(dtype=int)
    months = pd.to_datetime(df["entry_time"]).dt.strftime("%Y-%m").to_numpy()
    sc_mask = df["struct_tier"].isin(["STD", "A+"]).to_numpy(dtype=bool)

    X_all = df[list(BANDIT_CONTEXT_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    r10_arms, r25_arms, cost_r_15 = _build_arm_matrices(df)

    # CPCV(10, 2) over 3 conservative pessimism levels (3 counted trials)
    cpcv = CombinatorialPurgedCV(n_groups=10, k_test_groups=2, embargo_calendar_days=28)
    splits = cpcv.split(df, entry_time_col="entry_time", resolve_time_col="resolve_time")
    blocks = cpcv.get_blocks(df, entry_time_col="entry_time")

    if pc_ledger_json.is_file():
        ledger = TrialLedger.from_json(pc_ledger_json, strict=True)
        ledger.max_trials_budget = 35
        # Keep re-runs idempotent by replacing prior PhaseC_Bandit entries
        ledger.trials = [t for t in ledger.trials if t.get("phase") != "PhaseC_Bandit"]
    else:
        ledger = TrialLedger(max_trials_budget=35, strict=True)

    lambdas = (0.5, 1.0, 1.5)
    lam_results: dict[float, dict[str, Any]] = {}
    best_lam = 1.0
    best_key = (-1, -1e9)
    a0_vec = np.zeros(n, dtype=np.int64)
    ref_sc = _eval_arm_portfolio(df, a0_vec, r25_arms, r10_arms, mask=sc_mask, cap_mode="sector", n_trials=ledger.count + len(lambdas))

    perf_mat = np.zeros((10, len(lambdas) + 1), dtype=np.float64)
    for g in range(10):
        gm = np.zeros(n, dtype=bool)
        gm[blocks[g]] = True
        gm &= sc_mask
        perf_mat[g, 0] = float(np.mean(r25_arms[gm, 0])) if np.any(gm) else 0.0

    for l_idx, lam in enumerate(lambdas):
        split_preds: dict[tuple[int, tuple[int, ...]], pd.Series] = {}
        block_lcb: list[list[np.ndarray]] = [[] for _ in range(10)]
        ood_cnt = 0
        for sp in splits:
            tr_i, te_i, tb = sp["train_idx"], sp["test_idx"], sp["test_blocks"]
            assert_zero_fold_overlap(df, tr_i, sp["test_idx_by_block"], embargo_calendar_days=28)
            bandit = LCBPessimisticExitBandit(lambda_pess=lam, n_bootstrap=N_BOOTSTRAP_BLOCKS, ridge_alpha=60.0, seed=5000 + int(sp["split_id"]))
            bandit.fit(X_all[tr_i], r10_arms[tr_i], months[tr_i], r_clean_col_names=("r10_wide", "r10_p3_20", "r10_p3_dec_trail_20", "r10_l2_p3_fix_15"))
            pr = bandit.predict(X_all[te_i], cost_r_15[te_i])
            ood_cnt += int(np.sum(pr["ood_fallback"]))
            off = 0
            for g in tb:
                bi = sp["test_idx_by_block"][g]
                bl = len(bi)
                split_preds[(g, tb)] = pd.Series(pr["chosen_arm"][off : off + bl], index=bi)
                block_lcb[g].append(pr["lcb"][off : off + bl])
                off += bl

        paths = cpcv.reconstruct_paths(split_preds)
        pooled_chosen = np.zeros(n, dtype=np.int64)
        pooled_lcb = np.zeros((n, 4), dtype=np.float64)
        for g in range(10):
            avg_lcb = np.mean(np.stack(block_lcb[g], axis=0), axis=0)
            pooled_lcb[blocks[g]] = avg_lcb
            pooled_chosen[blocks[g]] = np.argmax(avg_lcb, axis=1).astype(np.int64)

        # Count CPCV paths beating a_0 on STD+A+ (both 25bps & 0.10R stress)
        beats = 0
        for pid in range(9):
            pc_arm = paths[pid]["concatenated"].reindex(np.arange(n)).to_numpy(dtype=np.int64)
            st_p = _eval_arm_portfolio(df, pc_arm, r25_arms, r10_arms, mask=sc_mask, cap_mode="sector", n_trials=ledger.count + len(lambdas))
            if st_p["exp25"] > ref_sc["exp25"] and st_p["exp10"] > ref_sc["exp10"]:
                beats += 1

        st_pool = _eval_arm_portfolio(df, pooled_chosen, r25_arms, r10_arms, mask=sc_mask, cap_mode="sector", n_trials=ledger.count + len(lambdas))
        for g in range(10):
            gm = np.zeros(n, dtype=bool)
            gm[blocks[g]] = True
            gm &= sc_mask
            perf_mat[g, l_idx + 1] = float(np.mean(r25_arms[gm, pooled_chosen[gm]])) if np.any(gm) else 0.0

        arm_mix = {ARM_NAMES[a]: int(np.sum(pooled_chosen[sc_mask] == a)) for a in range(4)}
        lam_results[lam] = {
            "lambda_pess": lam,
            "st_sc": st_pool,
            "beats_paths": beats,
            "ood_fallbacks_splits": ood_cnt,
            "arm_mix_sc": arm_mix,
            "pooled_chosen": pooled_chosen,
            "pooled_lcb": pooled_lcb,
        }
        ledger.record(name=f"bandit_k4_lam_{lam:.1f}", phase="PhaseC_Bandit", metrics={"exp25": st_pool["exp25"], "exp10": st_pool["exp10"], "beats": beats})
        key = (beats, st_pool["exp25"])
        if key > best_key:
            best_key = key
            best_lam = lam

    pbo_res = compute_cscv_pbo(perf_mat, metric="mean", n_subsets=10)
    # Exact probability that the IS-selected bandit lambda outperforms a_0 OOS across all 252 CSCV splits
    import itertools as _it
    cscv_win_cnt = 0
    cscv_total = 0
    for is_idx in _it.combinations(range(10), 5):
        oos_idx = [j for j in range(10) if j not in is_idx]
        is_best_col = int(np.argmax(np.mean(perf_mat[list(is_idx), :], axis=0)))
        if float(np.mean(perf_mat[oos_idx, is_best_col])) > float(np.mean(perf_mat[oos_idx, 0])):
            cscv_win_cnt += 1
        cscv_total += 1
    prob_beats_a0_cscv = float(cscv_win_cnt) / float(max(cscv_total, 1))
    ledger.to_json(pc_ledger_json)

    best = lam_results[best_lam]
    # Simulate epsilon-greedy logged bandit (eps=0.20) for OPE sanity check
    rng = np.random.default_rng(777)
    eps = 0.20
    n_sc = int(np.sum(sc_mask))
    sc_idx = np.flatnonzero(sc_mask)
    a_star_sc = best["pooled_chosen"][sc_idx]
    b_probs = np.full((n_sc, 4), eps / 4.0, dtype=np.float64)
    b_probs[np.arange(n_sc), a_star_sc] += 1.0 - eps
    a_log = np.array([rng.choice(4, p=b_probs[i]) for i in range(n_sc)], dtype=np.int64)
    p_log = b_probs[np.arange(n_sc), a_log]
    r_log = r25_arms[sc_idx, a_log]
    pi_t = np.eye(4, dtype=np.float64)[a_star_sc]
    q_hat = np.repeat(np.mean(r25_arms[sc_idx], axis=0, keepdims=True), n_sc, axis=0)
    true_val = float(np.mean(r25_arms[sc_idx, a_star_sc]))
    ope_snips = evaluate_ope_snips(a_log, r_log, p_log, pi_t)
    ope_dr = evaluate_ope_dr(a_log, r_log, p_log, pi_t, q_hat)
    ope_sw = evaluate_ope_switch_dr(a_log, r_log, p_log, pi_t, q_hat, tau_switch=10.0)

    # Fit final OOD threshold sanity test on full pre-2024 training matrix
    final_bandit = LCBPessimisticExitBandit(lambda_pess=best_lam, n_bootstrap=N_BOOTSTRAP_BLOCKS, ridge_alpha=60.0, seed=9999)
    final_bandit.fit(X_all, r10_arms, months, r_clean_col_names=("r10_wide", "r10_p3_20", "r10_p3_dec_trail_20", "r10_l2_p3_fix_15"))
    X_ood = np.where(np.isfinite(X_all[:25]), X_all[:25], 0.0) + 12.0 * np.nanstd(X_all, axis=0, keepdims=True)
    ood_chk = final_bandit.predict(X_ood, cost_r_15[:25])
    ood_rate = float(np.mean(ood_chk["chosen_arm"] == 0))

    # Save CSV
    chosen_b = best["pooled_chosen"]
    idx_all = np.arange(n)
    out_df = pd.DataFrame({
        **{c: df[c] for c in COMPOSITE_KEY_COLS},
        "return_date": df["return_date"], "return_year": years,
        "entry_time": df["entry_time"], "resolve_time": df["resolve_time"],
        "struct_tier": df["struct_tier"], "sector": df["sector"],
        "cost_r_15": cost_r_15,
        "chosen_arm": chosen_b,
        "chosen_arm_name": [ARM_NAMES[int(a)] for a in chosen_b],
        "bandit_r25": r25_arms[idx_all, chosen_b],
        "bandit_r10": r10_arms[idx_all, chosen_b],
        "a0_r25": r25_arms[:, 0],
        "a0_r10": r10_arms[:, 0],
        "lcb_a0": best["pooled_lcb"][:, 0],
        "lcb_a1": best["pooled_lcb"][:, 1],
        "lcb_a2": best["pooled_lcb"][:, 2],
        "lcb_a3": best["pooled_lcb"][:, 3],
    })
    out_df.to_csv(out_csv, index=False)

    cfg = {
        "date_fence": PRE_2024_CUTOFF,
        "arms": list(ARM_NAMES),
        "context_cols": list(BANDIT_CONTEXT_COLS),
        "d_context": len(BANDIT_CONTEXT_COLS),
        "n_bootstrap_blocks": N_BOOTSTRAP_BLOCKS,
        "cost_r_15_max_gate": COST_R_15_MAX_GATE,
        "best_lambda_pess": best_lam,
        "best_beats_paths": best["beats_paths"],
        "best_st_sc": best["st_sc"],
        "best_arm_mix_sc": best["arm_mix_sc"],
        "cscv_pbo": round(float(pbo_res["pbo"]), 6),
        "prob_beats_a0_cscv": round(prob_beats_a0_cscv, 6),
        "ood_fallback_rate_12sigma": round(ood_rate, 4),
        "cumulative_trials": int(ledger.count),
        "max_trials_budget": int(ledger.max_trials_budget),
        "ope_check": {"true_val": round(true_val, 5), "snips": ope_snips, "dr": ope_dr, "switch_dr": ope_sw},
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    cfg_json.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    lines = [
        "=" * 104,
        "V2 PHASE C — BOUNDED K=4 LCB-PESSIMISTIC CONTEXTUAL EXIT/SL BANDIT & OPE REPORT",
        "=" * 104,
        f"Rows (Actionable L1): {n:,} (STD+A+={n_sc:,}) | Context d={len(BANDIT_CONTEXT_COLS)} <= 12 | B={N_BOOTSTRAP_BLOCKS} monthly blocks",
        f"Cumulative Trials   : {ledger.count}/{ledger.max_trials_budget} | lambda_tie_PBO={pbo_res['pbo']:.4f} | P(bandit>a0 OOS)={100*prob_beats_a0_cscv:.1f}% ({cscv_win_cnt}/{cscv_total}) | Runtime={cfg['runtime_sec']:.1f}s",
        f"OOD 12-sigma Test   : {100*ood_rate:.1f}% fallback to a_0 (Run #6 SAFE_ANCHOR)",
        "",
        "1. STD+A+ CPCV(10, 2) BANDIT COMPARISON (SECTOR-CAPPED MAX-8, 25 bps & 0.10R STRESS)",
        "-" * 104,
        f"  a_0 SAFE_ANCHOR (Run#6): n={ref_sc['n']:3d} | Grn={ref_sc['grn']:5.1f}% | Exp25={ref_sc['exp25']:+.3f}R | Exp10={ref_sc['exp10']:+.3f}R | Tot25={ref_sc['tot25']:+.1f}R | PF={ref_sc['pf']:.3f} | DD={ref_sc['dd']:.2f}R",
    ]
    for lam in lambdas:
        lr = lam_results[lam]
        st = lr["st_sc"]
        lines.append(
            f"  LCB lambda={lam:.1f} {'*' if lam==best_lam else ' '}        : n={st['n']:3d} | Grn={st['grn']:5.1f}% | "
            f"Exp25={st['exp25']:+.3f}R | Exp10={st['exp10']:+.3f}R | Tot25={st['tot25']:+.1f}R | PF={st['pf']:.3f} | "
            f"DD={st['dd']:.2f}R | Beats={lr['beats_paths']}/9 | Mix={lr['arm_mix_sc']}"
        )
    lines.extend([
        "",
        "2. OFF-POLICY EVALUATION (OPE) SANITY CHECK (eps=0.20 LOGGED BANDIT, prop >= 0.05)",
        "-" * 104,
        f"  True Counterfactual : {true_val:+.4f}R",
        f"  SNIPS               : {ope_snips['value']:+.4f}R (SE={ope_snips['se']:.4f}, ESS={ope_snips['ess']:.1f})",
        f"  DR (Doubly Robust)  : {ope_dr['value']:+.4f}R (SE={ope_dr['se']:.4f}, DM={ope_dr['dm_value']:+.4f})",
        f"  SWITCH-DR (tau=10)  : {ope_sw['value']:+.4f}R (SE={ope_sw['se']:.4f}, switch_rate={100*ope_sw['switch_rate']:.2f}%)",
        "=" * 104,
    ])
    rep = "\n".join(lines)
    report_txt.write_text(rep, encoding="utf-8")
    print(rep)
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="V2 Phase C K=4 LCB-Pessimistic Contextual Exit/SL Bandit")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_CSV)
    parser.add_argument("--pc-oof", type=Path, default=DEFAULT_PC_OOF_CSV)
    parser.add_argument("--pc-ledger", type=Path, default=DEFAULT_PC_LEDGER_JSON)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--cfg-out", type=Path, default=DEFAULT_CFG_JSON)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_TXT)
    args = parser.parse_args()
    run_exit_bandit_pipeline(
        features_csv=args.features,
        pc_oof_csv=args.pc_oof,
        pc_ledger_json=args.pc_ledger,
        out_csv=args.out_csv,
        cfg_json=args.cfg_out,
        report_txt=args.report_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
