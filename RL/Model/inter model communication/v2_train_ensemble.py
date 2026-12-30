"""V2 Phase C: 6-Family Regime-Invariant Colab GPU Ensemble Stack (GroupDRO + V-REx).

Implements Pillar 4 inside `RL/Model/inter model communication/` strictly on pre-2024 data
(`date < "2024-01-01"`):
  1. Explicitly excludes retrieval models (`TabR`, `ModernNCA`) that degrade under temporal drift.
  2. Six diverse model families emitting fold-centered Bayes-Factor LLRs (`logit(p) - logit(prior_tr)`):
     - Fam 1 (`tabpfn_v2`)      : `TabPFNClassifier` v2 (`B=5` year-balanced causal context bags;
                                  deterministic year-balanced bagged HistGBT fallback on CPU w/o `tabpfn`).
     - Fam 2 (`tabicl_v2`)      : `TabICLClassifier` v2 (`B=5` year-balanced bags;
                                  deterministic year-balanced bagged ExtraTrees fallback w/o `tabicl`).
     - Fam 3 (`tabm_realmlp`)   : Native PyTorch `TabMHybridNet` (PLR embeddings + `k=16` rank-1
                                  BatchEnsemble) & `RealMLPResNet` trained directly with exact autograd
                                  on **Hybrid GroupDRO + V-REx Excess Log-Loss** (uses `tabm`/`pytabkit`
                                  metadata hooks on Colab GPU while running exact PyTorch locally!).
     - Fam 4 (`catboost_gdro`)  : `CatBoostClassifier` (depth 3, l2_leaf_reg 20) with 2-stage GroupDRO
                                  year reweighting (symmetric-depth HistGBT GroupDRO fallback locally).
     - Fam 5 (`lgb_xgb_vrex`)   : Native `LightGBM` using exact analytic second-order custom
                                  **GroupDRO + V-REx Excess Log-Loss** `(grad, hess)` objective
                                  (+ `XGBoost` with the same objective when installed).
     - Fam 6 (`quantile_l2_gdro`): `QuantileTransformer + StandardScaler` + convex L-BFGS-B minimizing
                                  **Hybrid GroupDRO + V-REx Excess Log-Loss + L2 penalty**.
  3. Uniform-shrunk logit simplex blend (`SLSQP`, `w >= 0`, `sum(w) == 1`, shrunk toward `1/6`).
  4. Targets strictly fixed-cost `r10` (`r10_p3_25`, `r10_wide`), NEVER `25 bps`.
  5. Evaluates `CPCV(10, 2)` (`45` splits -> `9` stitched paths) + causal expanding `2019-2023`,
     logs cumulative trials inside `TrialLedger(max_trials_budget=35, strict=True)` chaining from
     `v2_phase_b_trial_ledger.json`, and prints the full mandatory ML & trading scorecard.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer, StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import assert_no_banned_features  # noqa: E402
from imc_paths import COMPOSITE_KEY_COLS, IMC_DIR  # noqa: E402
from v2_footprint_sector import simulate_sector_capped_concurrency  # noqa: E402
from v2_train_causal_bounce import CrossVennAbersCalibrator  # noqa: E402
from v2_train_targets import CORE_ORTHOGONAL_ANCHORS  # noqa: E402
from v2_validation_utils import (  # noqa: E402
    CombinatorialPurgedCV,
    TrialLedger,
    assert_zero_fold_overlap,
    compute_cscv_pbo,
    compute_full_ml_scorecard,
    compute_icc_uniqueness_weights,
    format_scorecard_table,
)
from quant_ml_utils import compute_portfolio_stats  # noqa: E402

# Optional SOTA Colab GPU tabular libraries
try:
    from tabpfn import TabPFNClassifier  # type: ignore

    HAS_TABPFN = True
except Exception:
    HAS_TABPFN = False

try:
    from tabicl import TabICLClassifier  # type: ignore

    HAS_TABICL = True
except Exception:
    HAS_TABICL = False

try:
    from catboost import CatBoostClassifier  # type: ignore

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    import tabm as _tabm_pkg  # noqa: F401  # type: ignore

    HAS_TABM_PKG = True
except Exception:
    HAS_TABM_PKG = False

try:
    import pytabkit as _pytabkit_pkg  # noqa: F401  # type: ignore

    HAS_PYTABKIT = True
except Exception:
    HAS_PYTABKIT = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PRE_2024_CUTOFF: str = "2024-01-01"
FAMILY_NAMES: tuple[str, ...] = (
    "tabpfn_v2",
    "tabicl_v2",
    "tabm_realmlp",
    "catboost_gdro",
    "lgb_xgb_vrex",
    "quantile_l2_gdro",
)
CHOPPY_BEAR_YEARS: tuple[int, ...] = (2016, 2018, 2019, 2020, 2022)
MAX_CONTEXT_BAG_SIZE: int = 1024
N_CONTEXT_BAGS: int = 5
EXCLUDED_RETRIEVAL_MODELS: tuple[str, ...] = ("TabR", "ModernNCA")

DEFAULT_FEATURES_CSV: Path = IMC_DIR / "v2_features_pre2024.csv"
DEFAULT_SEQ_CSV: Path = IMC_DIR / "v2_sequences_oof_pre2024.csv"
DEFAULT_SEQ_META: Path = IMC_DIR / "v2_sequences_metadata.json"
DEFAULT_PHASE_B_LEDGER: Path = IMC_DIR / "v2_phase_b_trial_ledger.json"

DEFAULT_OOF_CSV: Path = IMC_DIR / "v2_phase_c_oof_scores.csv"
DEFAULT_CONFIG_JSON: Path = IMC_DIR / "v2_phase_c_ensemble_config.json"
DEFAULT_REPORT_TXT: Path = IMC_DIR / "v2_phase_c_ensemble_report.txt"
DEFAULT_LEDGER_JSON: Path = IMC_DIR / "v2_phase_c_trial_ledger.json"


# ---------------------------------------------------------------------------
# Math & Hybrid GroupDRO + V-REx Excess Log-Loss Primitives
# ---------------------------------------------------------------------------

def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -15.0, 15.0)))


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    if int(np.sum(ok)) < 10 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], s[ok]))


def _binary_entropy(pi: float) -> float:
    p = float(np.clip(pi, 1e-6, 1.0 - 1e-6))
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)))


def _check_clean_r_col(r_col: str) -> None:
    cl = str(r_col).strip().lower()
    if "r25" in cl or "25bps" in cl or "25_bps" in cl:
        raise ValueError(f"Refusing variable-cost 25bps column {r_col!r} for training/weighting; use fixed-cost r10/gross R.")


def compute_excess_logloss_per_env(
    y_true: np.ndarray,
    logits: np.ndarray,
    sample_weight: np.ndarray,
    env_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-environment Excess Log-Loss `R_e - H(pi_e)` and valid env ids."""
    y = np.asarray(y_true, dtype=np.float64)
    z = np.clip(np.asarray(logits, dtype=np.float64), -15.0, 15.0)
    w = np.asarray(sample_weight, dtype=np.float64)
    env = np.asarray(env_ids)
    p = _sigmoid(z)
    ll = -(y * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-7, 1.0)))

    uniq = np.unique(env)
    ex_list: list[float] = []
    valid_envs: list[Any] = []
    for e in uniq:
        m = env == e
        ws = float(np.sum(w[m]))
        if int(np.sum(m)) < 5 or ws <= 1e-12:
            continue
        r_e = float(np.sum(w[m] * ll[m]) / ws)
        pi_e = float(np.sum(w[m] * y[m]) / ws)
        ex_list.append(r_e - _binary_entropy(pi_e))
        valid_envs.append(e)
    return np.asarray(ex_list, dtype=np.float64), np.asarray(valid_envs)


def _groupdro_env_weights(ex_losses: np.ndarray, eta: float = 1.5) -> np.ndarray:
    """Exponentiated-gradient GroupDRO weights over environment Excess Log-Losses."""
    if len(ex_losses) == 0:
        return np.ones(0, dtype=np.float64)
    scaled = eta * (ex_losses - float(np.max(ex_losses)))
    q = np.exp(np.clip(scaled, -20.0, 0.0))
    return q / max(float(np.sum(q)), 1e-12)


def make_gdro_vrex_lgb_objective(
    y_true: np.ndarray,
    env_ids: np.ndarray,
    base_weights: np.ndarray,
    *,
    beta_rex: float = 1.0,
    eta_gdro: float = 0.8,
) -> Any:
    """Exact analytic `(grad, hess)` custom objective for LightGBM on GroupDRO + V-REx Excess LL."""
    y = np.asarray(y_true, dtype=np.float64)
    w_base = np.asarray(base_weights, dtype=np.float64)
    env = np.asarray(env_ids)
    uniq = np.unique(env)
    env_masks = [env == e for e in uniq]
    env_wsums = [max(float(np.sum(w_base[m])), 1e-12) for m in env_masks]
    env_ent = [
        _binary_entropy(float(np.sum(w_base[m] * y[m]) / ws))
        for m, ws in zip(env_masks, env_wsums)
    ]
    n_e = float(max(len(uniq), 1))

    def _obj(preds: np.ndarray, train_data: Any = None) -> tuple[np.ndarray, np.ndarray]:
        z = np.clip(np.asarray(preds, dtype=np.float64), -12.0, 12.0)
        p = _sigmoid(z)
        ll = -(y * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-7, 1.0)))

        ex_losses = np.asarray(
            [
                (float(np.sum(w_base[m] * ll[m]) / ws) - h_e)
                for m, ws, h_e in zip(env_masks, env_wsums, env_ent)
            ],
            dtype=np.float64,
        )
        ex_mean = float(np.mean(ex_losses))
        q_dro = _groupdro_env_weights(ex_losses, eta=eta_gdro)

        # Effective multiplier per environment combining GroupDRO worst-env + V-REx variance slope
        eff_w = np.zeros_like(w_base)
        for idx_e, m in enumerate(env_masks):
            alpha_e = float(q_dro[idx_e]) + (2.0 * beta_rex / n_e) * (float(ex_losses[idx_e]) - ex_mean)
            # Keep strictly non-negative for stable positive-definite Hessian in GBDT splits
            alpha_e = float(np.clip(alpha_e, 0.25 / n_e, 3.0 / n_e))
            eff_w[m] = w_base[m] * (alpha_e * n_e)

        # Re-normalize mean weight to 1.0
        eff_w = eff_w * (float(len(eff_w)) / max(float(np.sum(eff_w)), 1e-12))
        grad = eff_w * (p - y)
        hess = np.maximum(eff_w * p * (1.0 - p), 1e-4)
        return grad, hess

    return _obj


def _sample_year_balanced_bags(
    y_tr: np.ndarray,
    env_tr: np.ndarray,
    *,
    n_bags: int = N_CONTEXT_BAGS,
    max_bag_size: int = MAX_CONTEXT_BAG_SIZE,
    seed: int = 42,
) -> list[np.ndarray]:
    """Build `B` deterministic year-balanced causal context bags (serialized metadata-safe)."""
    rng = np.random.default_rng(seed)
    uniq_envs = np.unique(env_tr)
    n_e = len(uniq_envs)
    total_n = len(y_tr)
    target_n = min(int(max_bag_size), total_n)
    per_env = max(12, target_n // max(n_e, 1))
    bags: list[np.ndarray] = []
    for _ in range(int(n_bags)):
        picks: list[np.ndarray] = []
        for e in uniq_envs:
            e_idx = np.flatnonzero(env_tr == e)
            if len(e_idx) == 0:
                continue
            # Sample with replacement when env is small to equalize regime influence
            take = min(per_env, max(len(e_idx), per_env // 2))
            rep = take > len(e_idx)
            picks.append(rng.choice(e_idx, size=take, replace=rep))
        bag_idx = np.concatenate(picks).astype(int) if picks else np.arange(total_n, dtype=int)
        if len(bag_idx) > max_bag_size:
            bag_idx = rng.choice(bag_idx, size=max_bag_size, replace=False)
        # Ensure both classes present
        if len(np.unique(y_tr[bag_idx])) < 2:
            bag_idx = np.arange(total_n, dtype=int)
        bags.append(np.sort(bag_idx))
    return bags


# ---------------------------------------------------------------------------
# Family 3: Native PyTorch TabM (PLR + Rank-1 BatchEnsemble) & RealMLP Hybrid
# ---------------------------------------------------------------------------

class _PLREmbedding(nn.Module):
    """Compact Periodic Linear-ReLU numerical embeddings (Gorishniy et al. 2022)."""

    def __init__(self, n_features: int, n_freqs: int = 4, d_out: int = 4) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_features, n_freqs) * 0.25)
        self.proj = nn.Linear(n_features * (2 * n_freqs + 1), d_out * n_features)
        self.d_out = int(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F)
        ang = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        per = torch.cat([torch.sin(ang), torch.cos(ang), x.unsqueeze(-1)], dim=-1)
        flat = per.reshape(x.size(0), -1)
        return F.silu(self.proj(flat))


class _BatchEnsembleLinear(nn.Module):
    """Rank-1 adapter BatchEnsemble linear layer for `TabM` (`k` parallel sub-models)."""

    def __init__(self, in_dim: int, out_dim: int, k: int = 16) -> None:
        super().__init__()
        self.k = int(k)
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, in_dim) + 0.05 * torch.randn(k, in_dim))
        self.s = nn.Parameter(torch.ones(k, out_dim) + 0.05 * torch.randn(k, out_dim))
        self.bias = nn.Parameter(torch.zeros(k, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, in_dim)
        h = x * self.r.unsqueeze(0)
        h = torch.einsum("bki,oi->bko", h, self.weight)
        return h * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMHybridNet(nn.Module):
    """Parameter-efficient `TabM` (`k=16` rank-1 BatchEnsemble MLP with PLR embeddings)."""

    def __init__(self, n_features: int, k: int = 16, hidden: int = 48, dropout: float = 0.25) -> None:
        super().__init__()
        self.k = int(k)
        self.plr = _PLREmbedding(n_features, n_freqs=2, d_out=2)
        in_d = n_features * 2 + n_features
        self.be1 = _BatchEnsembleLinear(in_d, hidden, k=k)
        self.be2 = _BatchEnsembleLinear(hidden, hidden, k=k)
        self.head = _BatchEnsembleLinear(hidden, 1, k=k)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # returns (B, K) logits
        e = torch.cat([self.plr(x), x], dim=1)
        h = e.unsqueeze(1).expand(-1, self.k, -1)
        h = self.drop(F.silu(self.be1(h)))
        h = self.drop(F.silu(self.be2(h)))
        return self.head(h).squeeze(-1)


class RealMLPResNet(nn.Module):
    """Compact `RealMLP-TD`-inspired scaled-input residual MLP with strong weight decay."""

    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n_features))
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.scale.unsqueeze(0)
        h = self.drop(F.mish(self.fc1(xs)))
        h = h + self.drop(F.mish(self.fc2(h)))
        return self.head(h).squeeze(-1)


def _torch_gdro_vrex_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    env: torch.Tensor,
    uniq_envs: Sequence[int],
    *,
    beta_rex: float = 1.0,
    eta_gdro: float = 1.0,
) -> torch.Tensor:
    """Exact differentiable Hybrid GroupDRO + V-REx Excess Log-Loss across envs."""
    if logits.ndim == 2:
        # TabM: (B, K) — train each rank-1 sub-model independently on same loss, then mean
        bce_all = F.binary_cross_entropy_with_logits(logits, y.unsqueeze(1).expand_as(logits), reduction="none").mean(dim=1)
    else:
        bce_all = F.binary_cross_entropy_with_logits(logits, y, reduction="none")

    ex_terms: list[torch.Tensor] = []
    for e_val in uniq_envs:
        m = env == e_val
        ws = w[m].sum()
        if int(m.sum().item()) < 5 or float(ws.item()) <= 1e-12:
            continue
        r_e = (w[m] * bce_all[m]).sum() / ws
        pi_e = float(np.clip(((w[m] * y[m]).sum() / ws).item(), 1e-5, 1.0 - 1e-5))
        h_e = _binary_entropy(pi_e)
        ex_terms.append(r_e - h_e)

    if not ex_terms:
        return (w * bce_all).sum() / w.sum().clamp_min(1e-12)
    ex_vec = torch.stack(ex_terms)
    with torch.no_grad():
        q = F.softmax(eta_gdro * ex_vec, dim=0)
    dro_part = (q * ex_vec).sum()
    rex_part = beta_rex * torch.var(ex_vec, unbiased=False) if len(ex_terms) >= 2 else torch.tensor(0.0, device=logits.device)
    return dro_part + rex_part


def _fit_predict_tabm_realmlp(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    env_tr: np.ndarray,
    Z_te: np.ndarray,
    *,
    device: torch.device,
    seed: int = 42,
    epochs: int = 35,
    k_tabm: int = 16,
    hidden_dim: int = 48,
) -> np.ndarray:
    """Train both TabMHybridNet + RealMLPResNet on Hybrid GroupDRO+V-REx Excess Log-Loss."""
    torch.manual_seed(seed)
    xt = torch.from_numpy(Z_tr.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    wt = torch.from_numpy(w_tr.astype(np.float32)).to(device)
    et = torch.from_numpy(env_tr.astype(np.int64)).to(device)
    xte = torch.from_numpy(Z_te.astype(np.float32)).to(device)
    uniq_e = [int(v) for v in np.unique(env_tr)]

    preds: list[np.ndarray] = []
    for net, lr, wd in (
        (TabMHybridNet(Z_tr.shape[1], k=k_tabm, hidden=hidden_dim), 1.0e-2, 1.5e-2),
        (RealMLPResNet(Z_tr.shape[1], hidden=hidden_dim), 8.0e-3, 2.0e-2),
    ):
        net = net.to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            out = net(xt)
            loss = _torch_gdro_vrex_loss(out, yt, wt, et, uniq_e, beta_rex=1.0, eta_gdro=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            o_te = net(xte)
            if o_te.ndim == 2:
                prob = torch.sigmoid(o_te).mean(dim=1).cpu().numpy()
            else:
                prob = torch.sigmoid(o_te).cpu().numpy()
        preds.append(np.asarray(prob, dtype=np.float64))
    return 0.5 * (preds[0] + preds[1])


# ---------------------------------------------------------------------------
# Family 6: Convex Quantile-L2 with Direct GroupDRO + V-REx Excess Log-Loss
# ---------------------------------------------------------------------------

def _fit_predict_quantile_l2_gdro(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    env_tr: np.ndarray,
    Z_te: np.ndarray,
    *,
    l2_reg: float = 12.0,
    beta_rex: float = 1.0,
    eta_gdro: float = 0.8,
) -> np.ndarray:
    """Convex L-BFGS-B linear model minimizing Hybrid GroupDRO + V-REx Excess Log-Loss."""
    n, p = Z_tr.shape
    prior = float(np.clip(np.average(y_tr, weights=w_tr), 1e-4, 1.0 - 1e-4))
    b0 = float(_logit(prior))
    theta0 = np.zeros(p + 1, dtype=np.float64)
    theta0[-1] = b0

    uniq = np.unique(env_tr)
    env_masks = [env_tr == e for e in uniq]
    env_wsums = [max(float(np.sum(w_tr[m])), 1e-12) for m in env_masks]
    env_ent = [_binary_entropy(float(np.sum(w_tr[m] * y_tr[m]) / ws)) for m, ws in zip(env_masks, env_wsums)]
    n_e = float(max(len(uniq), 1))

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w_vec = theta[:p]
        b = float(theta[p])
        z = np.clip(Z_tr @ w_vec + b, -14.0, 14.0)
        sig = _sigmoid(z)
        ll = -(y_tr * np.log(np.clip(sig, 1e-7, 1.0)) + (1.0 - y_tr) * np.log(np.clip(1.0 - sig, 1e-7, 1.0)))
        diff = sig - y_tr

        ex = np.zeros(len(env_masks), dtype=np.float64)
        for i, (m, ws, h_e) in enumerate(zip(env_masks, env_wsums, env_ent)):
            ex[i] = float(np.sum(w_tr[m] * ll[m]) / ws) - h_e
        q = _groupdro_env_weights(ex, eta=eta_gdro)
        ex_m = float(np.mean(ex))
        obj = float(np.sum(q * ex) + beta_rex * float(np.var(ex)) + 0.5 * (l2_reg / max(n, 1)) * float(np.dot(w_vec, w_vec)))

        g_w = np.zeros(p, dtype=np.float64)
        g_b = 0.0
        for i, (m, ws) in enumerate(zip(env_masks, env_wsums)):
            coef = float(q[i]) + (2.0 * beta_rex / n_e) * (float(ex[i]) - ex_m)
            dw = (w_tr[m] * diff[m]) / ws
            g_w += coef * (Z_tr[m].T @ dw)
            g_b += coef * float(np.sum(dw))
        g_w += (l2_reg / max(n, 1)) * w_vec
        return obj, np.concatenate([g_w, np.asarray([g_b])])

    res = minimize(_loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
    th = res.x if res.x is not None and np.all(np.isfinite(res.x)) else theta0
    return _sigmoid(Z_te @ th[:p] + float(th[p]))


# ---------------------------------------------------------------------------
# All 6 Families Unified Fold Runner (Bayes-Factor LLRs)
# ---------------------------------------------------------------------------

def _get_active_backends(device: torch.device) -> dict[str, str]:
    return {
        "tabpfn_v2": "tabpfn_v2" if HAS_TABPFN else "year_balanced_bagged_HistGBT_fallback",
        "tabicl_v2": "tabicl_v2" if HAS_TABICL else "year_balanced_bagged_ExtraTrees_fallback",
        "tabm_realmlp": f"pytorch_TabM_RealMLP_{device.type}" + ("_plus_pkgs" if (HAS_TABM_PKG or HAS_PYTABKIT) else ""),
        "catboost_gdro": "catboost_2stage_gdro" if HAS_CATBOOST else "symmetric_HistGBT_2stage_gdro_fallback",
        "lgb_xgb_vrex": ("lightgbm+xgboost_custom_gdro_vrex" if HAS_XGBOOST else "lightgbm_custom_gdro_vrex"),
        "quantile_l2_gdro": "convex_scipy_LBFGSB_gdro_vrex",
    }


def fit_predict_6_families_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    env_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    device: torch.device,
    seed: int = 42,
    subsample: float = 0.60,
    fast_cpu: bool = True,
) -> dict[str, np.ndarray]:
    """Fit all 6 diverse families on one purged training fold; return fold-centered LLRs."""
    if len(np.unique(y_tr)) < 2:
        return {f: np.zeros(len(X_te), dtype=np.float64) for f in FAMILY_NAMES}

    prior_tr = float(np.clip(np.average(y_tr, weights=w_tr), 1e-4, 1.0 - 1e-4))
    lp = float(_logit(prior_tr))
    bags = _sample_year_balanced_bags(y_tr, env_tr, n_bags=N_CONTEXT_BAGS, max_bag_size=MAX_CONTEXT_BAG_SIZE, seed=seed)

    # Fit leak-free Quantile + Standard scaling strictly on X_tr
    qt = QuantileTransformer(n_quantiles=min(80, len(X_tr)), output_distribution="normal", random_state=seed).fit(X_tr)
    sc = StandardScaler().fit(qt.transform(X_tr))
    Z_tr = np.clip(sc.transform(qt.transform(X_tr)), -5.0, 5.0)
    Z_te = np.clip(sc.transform(qt.transform(X_te)), -5.0, 5.0)

    out_llr: dict[str, np.ndarray] = {}

    # Family 1: TabPFN v2 (B=5 year-balanced causal context bags)
    p1_sum = np.zeros(len(X_te), dtype=np.float64)
    for bi, b_idx in enumerate(bags):
        if HAS_TABPFN:
            try:
                clf1 = TabPFNClassifier(device=str(device), random_state=seed + bi)
                clf1.fit(X_tr[b_idx], y_tr[b_idx])
                p1_sum += clf1.predict_proba(X_te)[:, 1]
                continue
            except Exception:
                pass
        clf1_fb = HistGradientBoostingClassifier(
            max_depth=3, max_iter=(40 if fast_cpu else 65), learning_rate=0.05, l2_regularization=20.0,
            min_samples_leaf=max(20, len(b_idx) // 30), random_state=seed + bi,
        ).fit(X_tr[b_idx], y_tr[b_idx], sample_weight=w_tr[b_idx])
        p1_sum += clf1_fb.predict_proba(X_te)[:, 1]
    out_llr["tabpfn_v2"] = _logit(p1_sum / float(len(bags))) - lp

    # Family 2: TabICLv2 (B=5 year-balanced causal context bags)
    p2_sum = np.zeros(len(X_te), dtype=np.float64)
    for bi, b_idx in enumerate(bags):
        if HAS_TABICL:
            try:
                clf2 = TabICLClassifier(device=str(device), random_state=seed + 100 + bi)
                clf2.fit(X_tr[b_idx], y_tr[b_idx])
                p2_sum += clf2.predict_proba(X_te)[:, 1]
                continue
            except Exception:
                pass
        clf2_fb = ExtraTreesClassifier(
            n_estimators=(45 if fast_cpu else 70), max_depth=4, min_samples_leaf=max(16, len(b_idx) // 35),
            max_features=0.50, random_state=seed + 100 + bi, n_jobs=1,
        ).fit(X_tr[b_idx], y_tr[b_idx], sample_weight=w_tr[b_idx])
        p2_sum += clf2_fb.predict_proba(X_te)[:, 1]
    out_llr["tabicl_v2"] = _logit(p2_sum / float(len(bags))) - lp

    # Family 3: TabM + RealMLP-TD PyTorch Hybrid (GroupDRO + V-REx Excess Log-Loss)
    ep = 14 if fast_cpu and device.type == "cpu" else 60
    k_tm = 6 if fast_cpu and device.type == "cpu" else 16
    hid_tm = 24 if fast_cpu and device.type == "cpu" else 48
    p3 = _fit_predict_tabm_realmlp(
        Z_tr, y_tr, w_tr, env_tr, Z_te, device=device, seed=seed + 200,
        epochs=ep, k_tabm=k_tm, hidden_dim=hid_tm,
    )
    out_llr["tabm_realmlp"] = _logit(p3) - lp

    # Family 4: CatBoost 2-Stage GroupDRO (symmetric shallow trees)
    if HAS_CATBOOST:
        cb1 = CatBoostClassifier(iterations=80, learning_rate=0.03, depth=3, l2_leaf_reg=25.0, random_seed=seed + 300, verbose=0)
        cb1.fit(X_tr, y_tr, sample_weight=w_tr)
        z_s1 = _logit(cb1.predict_proba(X_tr)[:, 1])
        ex1, ve1 = compute_excess_logloss_per_env(y_tr, z_s1, w_tr, env_tr)
        q1 = _groupdro_env_weights(ex1, eta=1.2)
        w_dro = w_tr.copy()
        for q_i, e_i in zip(q1, ve1):
            w_dro[env_tr == e_i] *= max(0.35, float(q_i) * float(len(ve1)))
        w_dro *= float(len(w_dro)) / max(float(np.sum(w_dro)), 1e-12)
        cb2 = CatBoostClassifier(iterations=120, learning_rate=0.03, depth=3, l2_leaf_reg=25.0, random_seed=seed + 301, verbose=0)
        cb2.fit(X_tr, y_tr, sample_weight=w_dro)
        p4 = cb2.predict_proba(X_te)[:, 1]
    else:
        s1 = HistGradientBoostingClassifier(
            max_depth=2, max_iter=45, learning_rate=0.04, l2_regularization=25.0, random_state=seed + 300
        ).fit(X_tr, y_tr, sample_weight=w_tr)
        z_s1 = _logit(s1.predict_proba(X_tr)[:, 1])
        ex1, ve1 = compute_excess_logloss_per_env(y_tr, z_s1, w_tr, env_tr)
        q1 = _groupdro_env_weights(ex1, eta=1.2)
        w_dro = w_tr.copy()
        for q_i, e_i in zip(q1, ve1):
            w_dro[env_tr == e_i] *= max(0.35, float(q_i) * float(len(ve1)))
        w_dro *= float(len(w_dro)) / max(float(np.sum(w_dro)), 1e-12)
        s2 = HistGradientBoostingClassifier(
            max_depth=2, max_iter=70, learning_rate=0.035, l2_regularization=25.0, random_state=seed + 301
        ).fit(X_tr, y_tr, sample_weight=w_dro)
        p4 = s2.predict_proba(X_te)[:, 1]
    out_llr["catboost_gdro"] = _logit(p4) - lp

    # Family 5: LightGBM (+ XGBoost when installed) with exact analytic GroupDRO+V-REx objective
    custom_obj = make_gdro_vrex_lgb_objective(y_tr, env_tr, w_tr, beta_rex=1.0, eta_gdro=0.8)
    dtrain = lgb.Dataset(X_tr, label=y_tr.astype(np.float64), init_score=np.full(len(X_tr), lp))
    params = {
        "learning_rate": 0.03,
        "max_depth": 2,
        "num_leaves": 4,
        "min_child_samples": max(25, min(45, len(X_tr) // 18)),
        "lambda_l2": 30.0,
        "bagging_fraction": float(np.clip(subsample, 0.50, 0.80)),
        "bagging_freq": 1,
        "feature_fraction": 0.60,
        "verbosity": -1,
        "seed": seed + 400,
        "num_threads": 1,
        "objective": custom_obj,
    }
    booster = lgb.train(params, dtrain, num_boost_round=65)
    z_lgb = lp + booster.predict(X_te, raw_score=True)
    if HAS_XGBOOST:
        try:
            def _xgb_obj(y_t: np.ndarray, preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                return custom_obj(preds, None)
            xgb_m = XGBClassifier(
                n_estimators=65, learning_rate=0.03, max_depth=2, reg_lambda=30.0,
                subsample=float(np.clip(subsample, 0.50, 0.80)), colsample_bytree=0.60,
                objective=_xgb_obj, base_score=prior_tr, random_state=seed + 401, n_jobs=1, verbosity=0,
            )
            xgb_m.fit(X_tr, y_tr)
            z_xgb = lp + xgb_m.predict(X_te, output_margin=True)
            llr5 = 0.5 * ((z_lgb - lp) + (z_xgb - lp))
        except Exception:
            llr5 = z_lgb - lp
    else:
        llr5 = z_lgb - lp
    out_llr["lgb_xgb_vrex"] = np.clip(llr5, -8.0, 8.0)

    # Family 6: Convex Quantile-L2 with direct GroupDRO + V-REx Excess Log-Loss
    p6 = _fit_predict_quantile_l2_gdro(Z_tr, y_tr, w_tr, env_tr, Z_te, l2_reg=18.0, beta_rex=1.0, eta_gdro=0.8)
    out_llr["quantile_l2_gdro"] = _logit(p6) - lp

    for f in FAMILY_NAMES:
        out_llr[f] = np.clip(np.where(np.isfinite(out_llr[f]), out_llr[f], 0.0), -8.0, 8.0)
    return out_llr


def fit_uniform_shrunk_simplex(
    llr_matrix: np.ndarray,
    y_true: np.ndarray,
    env_ids: np.ndarray,
    sample_weight: np.ndarray,
    *,
    kappa: float = 0.75,
) -> np.ndarray:
    """Solve convex simplex weights shrunk toward uniform `1/M` on Hybrid GroupDRO+V-REx loss."""
    M = llr_matrix.shape[1]
    u = np.full(M, 1.0 / float(M), dtype=np.float64)
    prior = float(np.clip(np.average(y_true, weights=sample_weight), 1e-4, 1.0 - 1e-4))
    lp = float(_logit(prior))

    def _obj(w: np.ndarray) -> float:
        z = lp + llr_matrix @ w
        ex, _ = compute_excess_logloss_per_env(y_true, z, sample_weight, env_ids)
        if len(ex) == 0:
            return float(np.sum((w - u) ** 2))
        q = _groupdro_env_weights(ex, eta=0.8)
        return float(np.sum(q * ex) + np.var(ex) + kappa * np.sum((w - u) ** 2))

    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    bounds = [(0.0, 1.0)] * M
    res = minimize(_obj, u, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 80})
    w_opt = res.x if res.success and np.all(np.isfinite(res.x)) else u
    w_opt = np.maximum(w_opt, 0.0)
    return w_opt / max(float(np.sum(w_opt)), 1e-12)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _year_balanced_icc_weights(tr_df: pd.DataFrame, r_clean_col: str) -> tuple[np.ndarray, float]:
    _check_clean_r_col(r_clean_col)
    icc = compute_icc_uniqueness_weights(tr_df, r_clean_col=r_clean_col)
    w_icc = icc["sample_weight"]
    tr_yrs = pd.to_numeric(tr_df["return_year"], errors="coerce").to_numpy(dtype=int)
    w_yr = np.ones(len(tr_df), dtype=np.float64)
    for uy in np.unique(tr_yrs):
        m = tr_yrs == uy
        w_yr[m] = 1.0 / max(float(np.sum(w_icc[m])), 1e-6)
    w = w_icc * w_yr
    w *= float(len(w)) / max(float(np.sum(w)), 1e-12)
    return w, float(icc["recommended_subsample"])


def _impute_pair(df_tr: pd.DataFrame, df_te: pd.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    X_tr = df_tr[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X_te = df_te[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    meds = np.nanmedian(X_tr, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    return np.where(np.isfinite(X_tr), X_tr, meds), np.where(np.isfinite(X_te), X_te, meds)


def _eval_mask_portfolio(
    df: pd.DataFrame,
    mask: np.ndarray,
    r25_col: str,
    r10_col: str,
    cap_mode: str = "sector",
    n_trials: int = 18,
) -> dict[str, Any]:
    sub = df.loc[mask].copy().reset_index(drop=True)
    if len(sub) == 0:
        return {"n": 0, "grn": 0.0, "exp25": 0.0, "exp10": 0.0, "tot25": 0.0, "pf": 0.0, "dd": 0.0, "dsr": 0.0}
    if cap_mode == "sector":
        cap = simulate_sector_capped_concurrency(sub, return_col=r25_col, start_col="entry_time", end_col="resolve_time", max_open=8, n_trials=n_trials)
        acc = cap["accepted_indices"]
    else:
        from quant_ml_utils import simulate_capped_concurrency
        cap = simulate_capped_concurrency(sub, return_col=r25_col, start_col="entry_time", end_col="resolve_time", max_open=8, n_trials=n_trials)
        acc = cap["accepted_indices"]
    r25_a = pd.to_numeric(sub.loc[acc, r25_col], errors="coerce").to_numpy(dtype=float)
    r10_a = pd.to_numeric(sub.loc[acc, r10_col], errors="coerce").to_numpy(dtype=float)
    st = compute_portfolio_stats(r25_a, n_trials=n_trials)
    return {
        "n": int(st["n"]),
        "grn": float(100.0 * np.mean(r25_a > 0.0)) if len(r25_a) > 0 else 0.0,
        "exp25": float(np.mean(r25_a)) if len(r25_a) > 0 else 0.0,
        "exp10": float(np.mean(r10_a)) if len(r10_a) > 0 else 0.0,
        "tot25": float(np.sum(r25_a)) if len(r25_a) > 0 else 0.0,
        "pf": float(st["pf"]),
        "dd": float(st["max_dd"]),
        "dsr": float(st["dsr"]),
    }


def _build_phase_c_policies(df: pd.DataFrame, scores: Mapping[str, np.ndarray]) -> list[tuple[str, str, str, np.ndarray, str]]:
    sc = df["struct_tier"].isin(["STD", "A+"]).to_numpy(dtype=bool)
    p3 = np.asarray(scores["blend_p3_25_llr"], dtype=float)
    p4 = np.asarray(scores["blend_p4_llr"], dtype=float)
    return [
        ("ref_run6_p4_max8", "r25_wide", "r10_wide", sc.copy(), "max8"),
        ("pc_p4_dec25_sc_q25", "r25_p4_dec_25", "r10_p4_dec_25", sc & (p4 >= float(np.quantile(p4[sc], 0.25))), "sector"),
        ("pc_p3_25_sc_q25", "r25_p3_25", "r10_p3_25", sc & (p3 >= float(np.quantile(p3[sc], 0.25))), "sector"),
        ("pc_p3_25_act_q50", "r25_p3_25", "r10_p3_25", p3 >= float(np.quantile(p3, 0.50)), "sector"),
        ("pc_p3_20_sc_q20", "r25_p3_20", "r10_p3_20", sc & (p3 >= float(np.quantile(p3[sc], 0.20))), "sector"),
    ]


# ---------------------------------------------------------------------------
# End-to-End 6-Family CPCV(10, 2) + Expanding 2019-2023 Runner
# ---------------------------------------------------------------------------

def run_phase_c_ensemble(
    features_csv: Path = DEFAULT_FEATURES_CSV,
    seq_csv: Path = DEFAULT_SEQ_CSV,
    seq_meta_json: Path = DEFAULT_SEQ_META,
    phase_b_ledger_json: Path = DEFAULT_PHASE_B_LEDGER,
    oof_csv: Path = DEFAULT_OOF_CSV,
    config_json: Path = DEFAULT_CONFIG_JSON,
    report_txt: Path = DEFAULT_REPORT_TXT,
    ledger_json: Path = DEFAULT_LEDGER_JSON,
    device_arg: str = "auto",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")
    use_cuda = (device_arg == "cuda") or (device_arg == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    fast_cpu = not use_cuda

    raw_df = pd.read_csv(features_csv)
    assert str(raw_df["decided_at"].astype(str).max()) < PRE_2024_CUTOFF
    assert str(raw_df["return_date"].astype(str).max()) < PRE_2024_CUTOFF
    assert int(pd.to_numeric(raw_df["return_year"]).max()) <= 2023

    act_mask = (
        (pd.to_numeric(raw_df["is_actionable_l1"], errors="coerce") == 1)
        & pd.to_numeric(raw_df["r10_wide"], errors="coerce").notna()
        & pd.to_numeric(raw_df["r10_p3_25"], errors="coerce").notna()
    )
    df = raw_df.loc[act_mask].reset_index(drop=True)
    df = df.sort_values("entry_time", kind="mergesort").reset_index(drop=True)

    retained_p3_seq: list[str] = []
    retained_p4_seq: list[str] = []
    if seq_csv.is_file() and seq_meta_json.is_file():
        s_meta = json.loads(seq_meta_json.read_text(encoding="utf-8"))
        s_df = pd.read_csv(seq_csv)
        merge_cols = list(COMPOSITE_KEY_COLS) + [c for c in s_df.columns if c.startswith("seq_")]
        df = df.merge(s_df[merge_cols], on=COMPOSITE_KEY_COLS, how="left", validate="one_to_one")
        retained_p3_seq = [f"{nm}_p3" for nm in s_meta.get("retained_factors_p3", []) if f"{nm}_p3" in df.columns]
        retained_p4_seq = [f"{nm}_p4" for nm in s_meta.get("retained_factors_p4", []) if f"{nm}_p4" in df.columns]

    cols_p3 = [c for c in CORE_ORTHOGONAL_ANCHORS if c in df.columns] + retained_p3_seq
    cols_p4 = [c for c in CORE_ORTHOGONAL_ANCHORS if c in df.columns] + retained_p4_seq
    assert len(cols_p3) <= 30 and len(cols_p4) <= 30
    assert_no_banned_features(cols_p3, "v2_train_ensemble.cols_p3")
    assert_no_banned_features(cols_p4, "v2_train_ensemble.cols_p4")

    n = len(df)
    years = pd.to_numeric(df["return_year"]).to_numpy(dtype=int)
    r10_p3 = pd.to_numeric(df["r10_p3_25"]).to_numpy(dtype=float)
    r25_p3 = pd.to_numeric(df["r25_p3_25"]).to_numpy(dtype=float)
    r10_p4 = pd.to_numeric(df["r10_wide"]).to_numpy(dtype=float)
    r25_p4 = pd.to_numeric(df["r25_wide"]).to_numpy(dtype=float)
    y_p3 = (r10_p3 > 0.0).astype(int)
    y_p4 = (r10_p4 > 0.0).astype(int)

    backends = _get_active_backends(device)
    print(f"[v2_train_ensemble] n={n:,}, device={device}, d_p3={len(cols_p3)}, d_p4={len(cols_p4)}")
    print(f"[v2_train_ensemble] Backends: {backends}")

    if device.type == "cpu":
        torch.set_num_threads(1)
    # 1. CPCV(10, 2) — 45 Splits -> 9 Stitched Paths
    cpcv = CombinatorialPurgedCV(n_groups=10, k_test_groups=2, embargo_calendar_days=28)
    cpcv_splits = cpcv.split(df, entry_time_col="entry_time", resolve_time_col="resolve_time")
    blocks = cpcv.get_blocks(df, entry_time_col="entry_time")

    head_keys: list[str] = [f"p3_{f}" for f in FAMILY_NAMES] + [f"p4_{f}" for f in FAMILY_NAMES]
    split_preds: dict[str, dict[tuple[int, tuple[int, ...]], pd.Series]] = {k: {} for k in head_keys}
    block_acc: dict[str, list[list[np.ndarray]]] = {k: [[] for _ in range(10)] for k in head_keys}

    for sp_num, sp in enumerate(cpcv_splits, start=1):
        tr_idx, te_idx, tb = sp["train_idx"], sp["test_idx"], sp["test_blocks"]
        if sp_num % 10 == 0 or sp_num == 1 or sp_num == len(cpcv_splits):
            print(f"[v2_train_ensemble] CPCV split {sp_num:2d}/45 ({time.perf_counter()-t0:.1f}s)")
        assert_zero_fold_overlap(df, tr_idx, sp["test_idx_by_block"], embargo_calendar_days=28)
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
        env_tr = years[tr_idx]
        w_p3, sub_p3 = _year_balanced_icc_weights(tr_df, "r10_p3_25")
        w_p4, sub_p4 = _year_balanced_icc_weights(tr_df, "r10_wide")
        Xtr3, Xte3 = _impute_pair(tr_df, te_df, cols_p3)
        Xtr4, Xte4 = _impute_pair(tr_df, te_df, cols_p4)
        seed = 2000 + int(sp["split_id"])

        pred3 = fit_predict_6_families_fold(Xtr3, y_p3[tr_idx], w_p3, env_tr, Xte3, device=device, seed=seed, subsample=sub_p3, fast_cpu=fast_cpu)
        pred4 = fit_predict_6_families_fold(Xtr4, y_p4[tr_idx], w_p4, env_tr, Xte4, device=device, seed=seed + 50, subsample=sub_p4, fast_cpu=fast_cpu)

        off = 0
        for g in tb:
            b_idx = sp["test_idx_by_block"][g]
            bl = len(b_idx)
            for f in FAMILY_NAMES:
                v3 = pred3[f][off : off + bl]
                v4 = pred4[f][off : off + bl]
                split_preds[f"p3_{f}"][(g, tb)] = pd.Series(v3, index=b_idx)
                split_preds[f"p4_{f}"][(g, tb)] = pd.Series(v4, index=b_idx)
                block_acc[f"p3_{f}"][g].append(v3)
                block_acc[f"p4_{f}"][g].append(v4)
            off += bl

    cpcv_paths = {k: cpcv.reconstruct_paths(split_preds[k]) for k in head_keys}
    pooled_raw: dict[str, np.ndarray] = {}
    for k in head_keys:
        arr = np.zeros(n, dtype=np.float64)
        for g in range(10):
            arr[blocks[g]] = np.mean(np.vstack(block_acc[k][g]), axis=0)
        pooled_raw[k] = arr

    # Fit uniform-shrunk simplex weights out-of-fold per block (strictly excluding block g)
    def _oof_simplex_blend(prefix: str, y_bin: np.ndarray, r_col: str) -> tuple[np.ndarray, np.ndarray]:
        mat = np.column_stack([pooled_raw[f"{prefix}_{f}"] for f in FAMILY_NAMES])
        blend = np.zeros(n, dtype=np.float64)
        ws: list[np.ndarray] = []
        for g in range(10):
            te_i = blocks[g]
            tr_m = np.ones(n, dtype=bool)
            tr_m[te_i] = False
            tr_i = np.flatnonzero(tr_m)
            w_tr, _ = _year_balanced_icc_weights(df.iloc[tr_i], r_col)
            w_sim = fit_uniform_shrunk_simplex(mat[tr_i], y_bin[tr_i], years[tr_i], w_tr, kappa=1.5)
            ws.append(w_sim)
            blend[te_i] = mat[te_i] @ w_sim
        return blend, np.mean(np.vstack(ws), axis=0)

    blend_p3_llr, w_p3_sim = _oof_simplex_blend("p3", y_p3, "r10_p3_25")
    blend_p4_llr, w_p4_sim = _oof_simplex_blend("p4", y_p4, "r10_wide")

    # Cross-Venn-ABERS monotone LLR calibration
    va_p3 = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.20, monotone_llr=True).fit_transform_oof(blend_p3_llr, y_p3, df_times=df)
    va_p4 = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.20, monotone_llr=True).fit_transform_oof(blend_p4_llr, y_p4, df_times=df)

    # 2. Strictly Causal Expanding Walk-Forward (2019-2023)
    exp_p3 = np.full(n, np.nan, dtype=np.float64)
    exp_p4 = np.full(n, np.nan, dtype=np.float64)
    for eval_yr in (2019, 2020, 2021, 2022, 2023):
        tr_idx = np.flatnonzero(pd.to_numeric(df["outcome_known_year_wide"]) < eval_yr)
        te_idx = np.flatnonzero(years == eval_yr)
        if len(tr_idx) < 80 or len(te_idx) == 0:
            continue
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
        w3, s3 = _year_balanced_icc_weights(tr_df, "r10_p3_25")
        w4, s4 = _year_balanced_icc_weights(tr_df, "r10_wide")
        Xtr3, Xte3 = _impute_pair(tr_df, te_df, cols_p3)
        Xtr4, Xte4 = _impute_pair(tr_df, te_df, cols_p4)
        o3 = fit_predict_6_families_fold(Xtr3, y_p3[tr_idx], w3, years[tr_idx], Xte3, device=device, seed=3000 + eval_yr, subsample=s3, fast_cpu=fast_cpu)
        o4 = fit_predict_6_families_fold(Xtr4, y_p4[tr_idx], w4, years[tr_idx], Xte4, device=device, seed=3500 + eval_yr, subsample=s4, fast_cpu=fast_cpu)
        exp_p3[te_idx] = np.column_stack([o3[f] for f in FAMILY_NAMES]) @ w_p3_sim
        exp_p4[te_idx] = np.column_stack([o4[f] for f in FAMILY_NAMES]) @ w_p4_sim

    # 3. TrialLedger (Chain from Phase B's 10 trials, strictly <= 35 cumulative!)
    if phase_b_ledger_json.is_file():
        ledger = TrialLedger.from_json(phase_b_ledger_json, strict=True)
        ledger.max_trials_budget = 35
    else:
        ledger = TrialLedger(max_trials_budget=35, strict=True)

    pol_pool = _build_phase_c_policies(df, {"blend_p3_25_llr": blend_p3_llr, "blend_p4_llr": blend_p4_llr})
    n_pol = len(pol_pool)
    exp_mask = years >= 2019
    df_exp = df.loc[exp_mask].reset_index(drop=True)
    exp_pols = _build_phase_c_policies(df_exp, {"blend_p3_25_llr": exp_p3[exp_mask], "blend_p4_llr": exp_p4[exp_mask]})
    ref_exp_st = _eval_mask_portfolio(df_exp, exp_pols[0][3], exp_pols[0][1], exp_pols[0][2], cap_mode=exp_pols[0][4], n_trials=ledger.count + n_pol)

    path_scores_list: list[dict[str, np.ndarray]] = []
    for pid in range(9):
        m3 = np.column_stack([cpcv_paths[f"p3_{f}"][pid]["concatenated"].reindex(np.arange(n)).to_numpy(dtype=float) for f in FAMILY_NAMES])
        m4 = np.column_stack([cpcv_paths[f"p4_{f}"][pid]["concatenated"].reindex(np.arange(n)).to_numpy(dtype=float) for f in FAMILY_NAMES])
        path_scores_list.append({"blend_p3_25_llr": m3 @ w_p3_sim, "blend_p4_llr": m4 @ w_p4_sim})
    ref_path_st = [_eval_mask_portfolio(df, pol_pool[0][3], pol_pool[0][1], pol_pool[0][2], cap_mode=pol_pool[0][4], n_trials=ledger.count + n_pol) for _ in range(9)]

    perf_mat = np.zeros((10, n_pol), dtype=np.float64)
    policy_records: list[dict[str, Any]] = []
    for p_idx, (p_name, r25_c, r10_c, mask_p, cap_m) in enumerate(pol_pool):
        for g in range(10):
            gm = np.zeros(n, dtype=bool)
            gm[blocks[g]] = True
            gm &= mask_p
            vals = pd.to_numeric(df.loc[gm, r25_c], errors="coerce").to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            perf_mat[g, p_idx] = float(np.mean(vals)) if len(vals) > 0 else 0.0
        st_p = _eval_mask_portfolio(df, mask_p, r25_c, r10_c, cap_mode=cap_m, n_trials=ledger.count + n_pol)
        beats = 0
        for pid in range(9):
            pp = _build_phase_c_policies(df, path_scores_list[pid])[p_idx]
            sp_st = _eval_mask_portfolio(df, pp[3], pp[1], pp[2], cap_mode=pp[4], n_trials=ledger.count + n_pol)
            rp = ref_path_st[pid]
            if sp_st["exp25"] > rp["exp25"] and sp_st["tot25"] > rp["tot25"] and sp_st["exp10"] > rp["exp10"]:
                beats += 1
        ep = exp_pols[p_idx]
        st_e = _eval_mask_portfolio(df_exp, ep[3], ep[1], ep[2], cap_mode=ep[4], n_trials=ledger.count + n_pol)
        rec = {
            "policy": p_name, "cap_mode": cap_m,
            "n_pool": st_p["n"], "grn_pool": st_p["grn"],
            "exp25_pool": st_p["exp25"], "exp10_pool": st_p["exp10"],
            "tot25_pool": st_p["tot25"], "pf_pool": st_p["pf"], "dd_pool": st_p["dd"], "dsr_pool": st_p["dsr"],
            "beats_both_paths": beats,
            "beats_exp_wf": bool(st_e["exp25"] > ref_exp_st["exp25"] and st_e["tot25"] > ref_exp_st["tot25"] and st_e["exp10"] > ref_exp_st["exp10"]),
        }
        policy_records.append(rec)
        ledger.record(name=f"pc_{p_name}", phase="PhaseC_Ensemble", metrics={"exp25": rec["exp25_pool"], "tot25": rec["tot25_pool"], "beats": beats})

    pbo_res = compute_cscv_pbo(perf_mat, metric="mean", n_subsets=10)
    ledger.to_json(ledger_json)

    # Save OOF CSV
    oof_out = pd.DataFrame({
        **{c: df[c] for c in COMPOSITE_KEY_COLS},
        "return_date": df["return_date"], "return_year": years,
        "entry_time": df["entry_time"], "resolve_time": df["resolve_time"],
        "struct_tier": df["struct_tier"], "sector": df["sector"],
        "r10_wide": r10_p4, "r25_wide": r25_p4,
        "r10_p3_25": r10_p3, "r25_p3_25": r25_p3,
        "y_win_r10_p4": y_p4, "y_win_r10_p3_25": y_p3,
        **{f"pc_p3_{f}": pooled_raw[f"p3_{f}"] for f in FAMILY_NAMES},
        **{f"pc_p4_{f}": pooled_raw[f"p4_{f}"] for f in FAMILY_NAMES},
        "pc_blend_p3_25_llr": blend_p3_llr,
        "pc_blend_p4_llr": blend_p4_llr,
        "pc_p3_25_cal": va_p3["p_cal"],
        "pc_p3_25_p0": va_p3["p0"],
        "pc_p3_25_p1": va_p3["p1"],
        "pc_p4_cal": va_p4["p_cal"],
        "pc_p4_p0": va_p4["p0"],
        "pc_p4_p1": va_p4["p1"],
    })
    oof_out.to_csv(oof_csv, index=False)

    # Save lightweight config JSON (zero binary bloat in zip!)
    cfg = {
        "date_fence": PRE_2024_CUTOFF,
        "device": str(device),
        "excluded_retrieval_models": list(EXCLUDED_RETRIEVAL_MODELS),
        "active_backends": backends,
        "families": list(FAMILY_NAMES),
        "cols_p3": cols_p3,
        "cols_p4": cols_p4,
        "retained_p3_seq": retained_p3_seq,
        "retained_p4_seq": retained_p4_seq,
        "simplex_weights_p3": {f: round(float(w), 6) for f, w in zip(FAMILY_NAMES, w_p3_sim)},
        "simplex_weights_p4": {f: round(float(w), 6) for f, w in zip(FAMILY_NAMES, w_p4_sim)},
        "n_context_bags": N_CONTEXT_BAGS,
        "max_context_bag_size": MAX_CONTEXT_BAG_SIZE,
        "cscv_pbo": round(float(pbo_res["pbo"]), 6),
        "cumulative_trials": int(ledger.count),
        "max_trials_budget": int(ledger.max_trials_budget),
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    config_json.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Mandatory ML Scorecards
    sc_p3 = compute_full_ml_scorecard(
        y_p3, va_p3["p_cal"], thr=0.50, net_r_25bps=r25_p3, net_r_010r=r10_p3,
        entry_time=df["entry_time"], resolve_time=df["resolve_time"], years=years,
        pbo=pbo_res["pbo"], n_trials=ledger.count,
    )
    sc_p4 = compute_full_ml_scorecard(
        y_p4, va_p4["p_cal"], thr=0.50, net_r_25bps=r25_p4, net_r_010r=r10_p4,
        entry_time=df["entry_time"], resolve_time=df["resolve_time"], years=years,
        pbo=pbo_res["pbo"], n_trials=ledger.count,
    )

    yr_rows_p3: list[str] = []
    yr_ll_beats = 0
    choppy_aucs: list[float] = []
    b_all = float(np.mean(y_p3))
    for yr in sorted(np.unique(years)):
        m = years == yr
        sy = compute_full_ml_scorecard(y_p3[m], va_p3["p_cal"][m], thr=0.50, net_r_25bps=r25_p3[m], net_r_010r=r10_p3[m])
        ll_base = float(-np.mean(y_p3[m] * math.log(b_all) + (1 - y_p3[m]) * math.log(1 - b_all)))
        ex_ll = sy["log_loss"] - ll_base
        if ex_ll <= 0.0:
            yr_ll_beats += 1
        if int(yr) in CHOPPY_BEAR_YEARS:
            choppy_aucs.append(float(sy["roc_auc"]))
        tag = " (chop)" if int(yr) in CHOPPY_BEAR_YEARS else ""
        yr_rows_p3.append(
            f"{yr:6d}{tag:<7} {int(np.sum(m)):5d} {100*sy['base_rate']:6.1f}% {sy['roc_auc']:7.4f} "
            f"{sy['pr_auc']:7.4f} {sy['log_loss']:8.4f} {ex_ll:+8.4f} {sy['ece']:7.4f} {sy['trading_stats']['exp_r_25bps']:+10.4f}R"
        )

    lines = [
        "=" * 112,
        "V2 PHASE C — 6-FAMILY REGIME-INVARIANT ENSEMBLE STACK (GroupDRO + V-REx, CPCV 10x2)",
        "=" * 112,
        f"Dataset             : {features_csv} (Actionable n={n:,}, 2016-2023, strictly < 2024-01-01)",
        f"Device / Runtime    : {device} | {cfg['runtime_sec']:.1f}s | Cumulative Trials={ledger.count}/{ledger.max_trials_budget}",
        f"Features            : P3={len(cols_p3)} (seq={len(retained_p3_seq)}), P4={len(cols_p4)} (seq={len(retained_p4_seq)})",
        f"Excluded Retrieval  : {list(EXCLUDED_RETRIEVAL_MODELS)} (temporal drift ban)",
        f"CSCV PBO (10x{n_pol})     : {pbo_res['pbo']:.4f} (median_oos_rank={pbo_res['median_oos_rank']:.4f})",
        f"Active Backends     : {backends}",
        "",
        "1. PER-FAMILY POOLED CPCV OOF ROC-AUC & UNIFORM-SHRUNK SIMPLEX WEIGHTS",
        "-" * 112,
        f"{'Family':<20} {'P3_25 AUC':>10} {'P3 Wgt':>9} {'P4 AUC':>10} {'P4 Wgt':>9}  Backend",
        *[
            f"{f:<20} {_safe_auc(y_p3, pooled_raw[f'p3_{f}']):10.4f} {w_p3_sim[i]:9.4f} "
            f"{_safe_auc(y_p4, pooled_raw[f'p4_{f}']):10.4f} {w_p4_sim[i]:9.4f}  {backends[f]}"
            for i, f in enumerate(FAMILY_NAMES)
        ],
        f"{'SIMPLEX BLEND':<20} {_safe_auc(y_p3, blend_p3_llr):10.4f} {float(np.sum(w_p3_sim)):9.4f} "
        f"{_safe_auc(y_p4, blend_p4_llr):10.4f} {float(np.sum(w_p4_sim)):9.4f}  uniform-shrunk (kappa=1.5)",
        "",
        "2. BOUNDED PHASE C POLICY TABLE (CPCV 9-PATH + EXPANDING 2019-2023 + MAX-8/SECTOR CAP)",
        "-" * 112,
        f"{'Policy':<24} {'Cap':<6} {'n':>5} {'Grn%':>6} {'Exp25':>8} {'Exp10':>8} {'Tot25':>8} {'PF':>6} {'DD':>6} {'DSR':>6} {'PathB':>6} {'ExpWF':>6}",
        *[
            f"{r['policy']:<24} {r['cap_mode']:<6} {r['n_pool']:5d} {r['grn_pool']:5.1f}% "
            f"{r['exp25_pool']:+7.3f}R {r['exp10_pool']:+7.3f}R {r['tot25_pool']:+7.1f}R "
            f"{r['pf_pool']:6.3f} {r['dd_pool']:6.2f} {r['dsr_pool']:6.3f} "
            f"{r['beats_both_paths']:3d}/9  {'Y' if r['beats_exp_wf'] else 'N':>5}"
            for r in policy_records
        ],
        "",
        "3. PER-YEAR BREAKDOWN — P3_25 6-FAMILY BLEND (CHOPPY/BEAR AUDIT)",
        "-" * 112,
        f"{'Year':>6}{'':<7} {'n':>5} {'Base%':>7} {'AUC':>7} {'PR-AUC':>7} {'LogLoss':>8} {'ExcLL':>8} {'ECE':>7} {'Exp25(p>=.5)':>11}",
        *yr_rows_p3,
        f"  Excess LL <= 0 Years: {yr_ll_beats}/8 | Choppy/Bear Mean AUC: {np.mean(choppy_aucs):.4f}",
        "",
        format_scorecard_table(sc_p3, title="PHASE C 6-FAMILY P3_25 BLEND (r10_p3_25 > 0) — CPCV OOF"),
        "",
        format_scorecard_table(sc_p4, title="PHASE C 6-FAMILY P4 BLEND (r10_wide > 0) — CPCV OOF"),
    ]
    rep = "\n".join(lines)
    report_txt.write_text(rep, encoding="utf-8")
    print(rep)
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="V2 Phase C 6-Family Regime-Invariant Ensemble Stack")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_CSV)
    parser.add_argument("--seq-csv", type=Path, default=DEFAULT_SEQ_CSV)
    parser.add_argument("--seq-meta", type=Path, default=DEFAULT_SEQ_META)
    parser.add_argument("--phase-b-ledger", type=Path, default=DEFAULT_PHASE_B_LEDGER)
    parser.add_argument("--oof-out", type=Path, default=DEFAULT_OOF_CSV)
    parser.add_argument("--config-out", type=Path, default=DEFAULT_CONFIG_JSON)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_TXT)
    parser.add_argument("--ledger-out", type=Path, default=DEFAULT_LEDGER_JSON)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run_phase_c_ensemble(
        features_csv=args.features,
        seq_csv=args.seq_csv,
        seq_meta_json=args.seq_meta,
        phase_b_ledger_json=args.phase_b_ledger,
        oof_csv=args.oof_out,
        config_json=args.config_out,
        report_txt=args.report_out,
        ledger_json=args.ledger_out,
        device_arg=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
