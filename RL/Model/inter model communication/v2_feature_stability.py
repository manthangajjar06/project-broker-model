"""V2 Phase B: 4-Stage Strictly Fold-Local Feature Stability Gate & Master Feature Merger.

Merges:
  - ``v2_causal_pre2024.csv`` (2,801 rows, 343 cols — Phase A causal corpus)
  - ``v2_htf_features_pre2024.csv`` (2,801 rows — 46 Daily/Weekly zone lifecycle features)
  - ``v2_footprint_sector_pre2024.csv`` (2,801 rows — 14 footprint + 7 sector features + sector)

into ``v2_features_pre2024.csv`` (strictly ``< "2024-01-01"``) and implements the 4-stage
anti-overfit feature selection gate strictly on cost-clean targets (``r10_*`` or ``gross_r_*``):

  - Stage 1: Yearly Rank-IC Sign Consistency (same-sign >= 75%, |ICIR| >= 0.50,
             worst opposite-sign year >= -0.05).
  - Stage 2: ONC Clustered MDA (Spearman-distance hierarchical clustering with silhouette k,
             whole-cluster permutation importance inside 5-block PurgedEmbargoedKFold).
  - Stage 3: Within-Year Block-Shuffled Boruta + L1 Stability Selection (Pi_j >= 0.65).
  - Stage 4: Hard Parsimony Cap (``d <= max_features``, default 22, within 20-25).

Hard guards:
  - Loudly raises ``ValueError`` if ``target_col`` references ``r25`` / ``25bps`` (eliminating
    the 25 bps rank tie-break volatility artifact).
  - Asserts ``imc_contracts.assert_no_banned_features`` on the entire candidate pool and output.
  - Zero access to ``2024+`` bars or rows anywhere.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import ConstantInputWarning, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import QuantileTransformer, StandardScaler

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import (  # noqa: E402
    BANNED_FEATURE_COLS,
    BANNED_FEATURE_PREFIXES,
    assert_no_banned_features,
)
from imc_paths import COMPOSITE_KEY_COLS, IMC_DIR  # noqa: E402
from v2_footprint_sector import (  # noqa: E402
    ALL_FP_SECTOR_FEATURE_COLS,
    FOOTPRINT_FEATURE_COLS,
    SECTOR_FEATURE_COLS,
)
from v2_htf_zones import HTF_FEATURE_COLS  # noqa: E402
from v2_validation_utils import PurgedEmbargoedKFold  # noqa: E402

PRE_2024_CUTOFF: str = "2024-01-01"
DEFAULT_CAUSAL_CSV: Path = IMC_DIR / "v2_causal_pre2024.csv"
DEFAULT_HTF_CSV: Path = IMC_DIR / "v2_htf_features_pre2024.csv"
DEFAULT_FP_SEC_CSV: Path = IMC_DIR / "v2_footprint_sector_pre2024.csv"
DEFAULT_MERGED_CSV: Path = IMC_DIR / "v2_features_pre2024.csv"
DEFAULT_SELECTED_JSON: Path = IMC_DIR / "v2_selected_features.json"
DEFAULT_REPORT_TXT: Path = IMC_DIR / "v2_feature_stability_report.txt"

# All 10 verified 5/5-year sign-consistent unused causal signals from investigation_report_v2.md
PROVEN_BRIDGE_SIGNALS: tuple[str, ...] = (
    "uoc_lower_wick_datr",
    "target_span_datr",
    "max_exc_before_fill_r",
    "leg_out_thrust_datr",
    "appr_d_ema200_dist_atr",
    "target_to_swing_high60_r",
    "weekly_ema20_dist_atr",
    "bars_since_visit",
    "cb_touch_upper_wick_pct",
    "stock_rel_ret20_atr",
)

# Clean structural / approach / return / clearance features (zero raw prices, zero outcomes)
CLEAN_BASE_STRUCT_COLS: tuple[str, ...] = (
    *PROVEN_BRIDGE_SIGNALS,
    "zone_height_datr",
    "uoc_upper_wick_datr",
    "uoc_upper_wick_ratio",
    "uoc_lower_wick_ratio",
    "uoc_body_ratio",
    "uoc_is_green",
    "is_dbr",
    "is_super",
    "base_span",
    "has_near_swing",
    "leg_in_range_datr",
    "swing_low_gap_datr",
    "bars_since_zone_log",
    "prior_near_misses",
    "vol_ratio_2h",
    "vol_ratio_d",
    "appr_drop_3b_atr",
    "appr_drop_5b_atr",
    "appr_drop_10b_atr",
    "appr_bar_range_atr",
    "appr_close_loc",
    "appr_lower_wick_pct",
    "appr_red_streak",
    "appr_vol_ratio",
    "excursion_t1_mult",
    "appr_close_vs_ema20_atr",
    "appr_close_vs_ema50_atr",
    "appr_ema20_slope5",
    "appr_d_above_ema200",
    "appr_d_above_ema50",
    "appr_d_ema50_gt_ema200",
    "daily_ema20_dist_atr",
    "daily_ema50_dist_atr",
    "weekly_ema50_dist_atr",
    "atr_pctile_100",
    "volume_vs_avg",
    "n_visits",
    "touch_delta_over_vol",
    "touch_poc_loc",
    "touch_lower_buy",
    "touch_upper_buy",
    "touch_absorption",
    "penetration_r",
    "rel_vol_tod",
    "approach_ret3_atr",
    "approach_decel",
    "approach_delta_3",
    "stop_to_swing_low60_r",
    "close_to_20d_high_atr",
    "stock_rel_ret4_atr",
    "path_drop_atr",
    "path_push_atr",
    "path_down_share",
    "path_approach",
    "ema20_blocks_target",
    "ema50_blocks_target",
    "target_to_ema20_r",
    "target_to_ema50_r",
    "close_to_ema50_atr",
    "ema20_slope5_atr",
    "ema50_slope10_atr",
    "target_to_swing_high20_r",
    "touch_wick_rej_ratio",
    "touch_close_loc",
    "touch_vol_contraction",
    "touch_open_gap_atr",
    "penetration_x_absorption",
    "cb_close_above_entry_r",
    "cb_low_below_entry_r",
    "cb_touch_lower_wick_pct",
    "cb_touch_body_pct",
    "cb_touch_range_atr",
    "cb_dist_to_stop_atr",
    "cb_low_to_stop_atr",
    "cb_ema20_blocks_runner",
    "cb_ema50_blocks_runner",
    "cb_close_to_sh20_atr",
    "cb_drop3_to_touch_atr",
    "cb_d_above_ema200",
    "cb_d_above_ema50",
    "cb_d_ema50_gt_ema200",
    "cb_d_ema200_dist_atr",
    "a5r_p_bad",
    "a5r_p_sweep",
    "a5r_q85_sweep_atr",
    "a5r_buf_atr2h",
)

# Non-ML metadata / outcome columns excluded when constructing automatic candidate pools
NON_CANDIDATE_EXACT_COLS: frozenset[str] = frozenset(
    {
        *COMPOSITE_KEY_COLS,
        "sector",
        "pattern",
        "leg_out_mode",
        "appr_date",
        "return_date",
        "entry_time",
        "resolve_time",
        "struct_tier",
        "a5r_entry_mode",
        "a5r_target_capped_by",
        "a5r_skip_pred",
        "status_wide",
        "exit_reason_wide",
        "decided_year",
        "return_year",
        "t_appr",
        "fill_index",
        "same_bar",
        "close_le_stop",
        "in_job2_oof",
        "is_clean_touch",
        "is_no_chase",
        "is_actionable_l1",
        "is_std_or_aplus",
    }
)


def _assert_cost_clean_target(target_col: str) -> None:
    """Reject 25 bps cost-contaminated targets to prevent volatility tie-break artifacts."""
    t_low = str(target_col).strip().lower()
    if any(tok in t_low for tok in ("r25", "25bps", "net_r_25", "win_25", "cost_r_25")):
        raise ValueError(
            f"Forbidden cost-contaminated target_col={target_col!r}! "
            "Feature stability screening MUST run strictly on fixed-cost r10 or gross_r."
        )


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 8:
        return 0.0
    xm = x[mask]
    ym = y[mask]
    if np.std(xm) <= 1e-12 or np.std(ym) <= 1e-12:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        rho, _ = spearmanr(xm, ym)
    if rho is None or not math.isfinite(float(rho)):
        return 0.0
    return float(rho)


def _yearly_effect_ic(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman IC (for binary <=2 unique values, uses rank-biserial via spearmanr safely)."""
    return _safe_spearman(x, y)


def _prepare_clean_matrix(df: pd.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Convert selected DataFrame columns to float64 matrix with column-median imputation."""
    raw = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    meds = np.nanmedian(raw, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    inds = np.where(~np.isfinite(raw))
    if len(inds[0]) > 0:
        raw = raw.copy()
        raw[inds] = meds[inds[1]]
    return raw, meds


def get_clean_candidate_pool(df: pd.DataFrame) -> list[str]:
    """Return deduplicated, ban-checked candidate feature list present in `df`."""
    ordered: list[str] = []
    seen: set[str] = set()
    preferred = [
        *HTF_FEATURE_COLS,
        *FOOTPRINT_FEATURE_COLS,
        *SECTOR_FEATURE_COLS,
        *CLEAN_BASE_STRUCT_COLS,
    ]
    for col in preferred:
        if col in seen or col not in df.columns or col in NON_CANDIDATE_EXACT_COLS:
            continue
        if col in BANNED_FEATURE_COLS or col.startswith(BANNED_FEATURE_PREFIXES):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        seen.add(col)
        ordered.append(col)

    assert_no_banned_features(ordered, context="v2_feature_stability.candidate_pool")
    return ordered


def merge_phase_b_features(
    causal_csv: Path = DEFAULT_CAUSAL_CSV,
    htf_csv: Path = DEFAULT_HTF_CSV,
    fp_sec_csv: Path = DEFAULT_FP_SEC_CSV,
    out_csv: Path = DEFAULT_MERGED_CSV,
) -> pd.DataFrame:
    """Merge Phase A causal dataset with HTF zones and footprint/sector features on COMPOSITE_KEY_COLS."""
    base = pd.read_csv(causal_csv)
    htf = pd.read_csv(htf_csv)
    fp_sec = pd.read_csv(fp_sec_csv)

    for label, frame in (("causal", base), ("htf", htf), ("fp_sec", fp_sec)):
        if len(frame) != len(base):
            raise ValueError(f"Row count mismatch in {label}: {len(frame)} != {len(base)}")
        dups = int(frame.duplicated(subset=COMPOSITE_KEY_COLS).sum())
        if dups != 0:
            raise AssertionError(f"Duplicate COMPOSITE_KEY_COLS in {label}: {dups}")
        if "decided_at" in frame.columns:
            max_dec = str(frame["decided_at"].astype(str).max())
            if max_dec >= PRE_2024_CUTOFF:
                raise AssertionError(f"2024+ row leaked in {label}: max(decided_at)={max_dec}")

    # Normalize key dtypes before strict 1:1 merge
    for frame in (base, htf, fp_sec):
        frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
        frame["decided_at"] = frame["decided_at"].astype(str).str.strip()
        frame["zone_start"] = frame["zone_start"].astype(int)
        frame["zone_end"] = frame["zone_end"].astype(int)

    htf_new_cols = [c for c in htf.columns if c not in COMPOSITE_KEY_COLS and c not in base.columns]
    merged = base.merge(
        htf[[*COMPOSITE_KEY_COLS, *htf_new_cols]],
        on=COMPOSITE_KEY_COLS,
        how="inner",
        validate="one_to_one",
    )

    fp_new_cols = [c for c in fp_sec.columns if c not in COMPOSITE_KEY_COLS and c not in merged.columns]
    merged = merged.merge(
        fp_sec[[*COMPOSITE_KEY_COLS, *fp_new_cols]],
        on=COMPOSITE_KEY_COLS,
        how="inner",
        validate="one_to_one",
    )

    assert len(merged) == len(base), f"Merge dropped rows: {len(merged)} != {len(base)}"
    assert int(merged.duplicated(subset=COMPOSITE_KEY_COLS).sum()) == 0
    assert str(merged["return_date"].astype(str).max()) < PRE_2024_CUTOFF
    assert int(pd.to_numeric(merged["return_year"]).max()) <= 2023

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    return merged


def _stage1_yearly_ic_screen(
    df: pd.DataFrame,
    candidate_cols: Sequence[str],
    y: np.ndarray,
    years: np.ndarray,
    *,
    min_sign_frac: float = 0.75,
    min_abs_icir: float = 0.50,
    max_opp_sign: float = 0.05,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Stage 1: Yearly Rank-IC Sign Consistency & ICIR screen on cost-clean target."""
    unique_years = sorted(int(yr) for yr in np.unique(years) if np.isfinite(yr))
    stats: dict[str, dict[str, Any]] = {}
    survivors: list[str] = []

    for col in candidate_cols:
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        yr_ics: dict[int, float] = {}
        ic_list: list[float] = []
        for yr in unique_years:
            ymask = years == yr
            if int(np.sum(ymask)) < 15:
                continue
            rho = _yearly_effect_ic(x[ymask], y[ymask])
            yr_ics[yr] = rho
            ic_list.append(rho)

        pooled_ic = _safe_spearman(x, y)
        if len(ic_list) < 2:
            stats[col] = {
                "pooled_ic": pooled_ic,
                "mean_ic": pooled_ic,
                "std_ic": 0.0,
                "icir": 0.0,
                "sign_frac": 0.0,
                "dominant_sign": 1 if pooled_ic >= 0 else -1,
                "worst_opp": -1.0,
                "yearly_ics": yr_ics,
                "passed_strict": False,
            }
            continue

        arr = np.asarray(ic_list, dtype=float)
        mean_ic = float(np.mean(arr))
        std_ic = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        icir = float(mean_ic / std_ic) if std_ic > 1e-12 else 0.0
        dom_sign = 1 if mean_ic >= 0.0 else -1
        signed_arr = dom_sign * arr
        sign_frac = float(np.mean(signed_arr > 0.0))
        worst_opp = float(np.min(signed_arr))  # >= -0.05 means worst opposite-sign <= 0.05 mag

        passed = (
            sign_frac >= min_sign_frac
            and abs(icir) >= min_abs_icir
            and worst_opp >= -max_opp_sign
        )
        stats[col] = {
            "pooled_ic": pooled_ic,
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "icir": icir,
            "sign_frac": sign_frac,
            "dominant_sign": dom_sign,
            "worst_opp": worst_opp,
            "yearly_ics": yr_ics,
            "passed_strict": bool(passed),
        }
        if passed:
            survivors.append(col)

    return survivors, stats


def _onc_cluster_features(
    X: np.ndarray,
    cols: Sequence[str],
    max_k: int = 12,
) -> dict[int, list[str]]:
    """Cluster correlated features using Spearman distance hierarchical clustering + silhouette k."""
    p = len(cols)
    if p <= 2:
        return {0: list(cols)}

    # Guard constant columns
    stds = np.std(X, axis=0)
    if np.any(stds <= 1e-12):
        rng = np.random.default_rng(7)
        X_use = X + np.where(stds <= 1e-12, rng.normal(0.0, 1e-9, size=X.shape), 0.0)
    else:
        X_use = X

    ranks = np.apply_along_axis(lambda v: pd.Series(v).rank().to_numpy(dtype=float), 0, X_use)
    corr = np.corrcoef(ranks, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)

    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")

    best_k = min(max(2, p // 3), max_k, p - 1)
    best_sil = -1.0
    upper_k = min(max_k, p - 1)
    for k in range(2, upper_k + 1):
        labels = fcluster(Z, t=k, criterion="maxclust")
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= p:
            continue
        try:
            sil = float(silhouette_score(dist, labels, metric="precomputed"))
        except Exception:
            continue
        if sil > best_sil:
            best_sil = sil
            best_k = k

    final_labels = fcluster(Z, t=best_k, criterion="maxclust")
    clusters: dict[int, list[str]] = {}
    for col, lbl in zip(cols, final_labels):
        clusters.setdefault(int(lbl), []).append(col)
    return clusters


def _stage2_onc_clustered_mda(
    df: pd.DataFrame,
    cols: Sequence[str],
    y: np.ndarray,
    stage1_stats: dict[str, dict[str, Any]],
    entry_time_col: str,
    resolve_time_col: str,
    *,
    reps_per_cluster: int = 2,
    random_state: int = 42,
) -> tuple[list[str], dict[int, list[str]], dict[int, float]]:
    """Stage 2: ONC Clustered MDA using purged inner folds & regularized LightGBM."""
    if len(cols) <= 3:
        return list(cols), {1: list(cols)}, {1: 1.0}

    X, _ = _prepare_clean_matrix(df, cols)
    clusters = _onc_cluster_features(X, cols, max_k=min(14, max(3, len(cols) // 2)))
    col_to_idx = {c: i for i, c in enumerate(cols)}

    # Build purged inner CV folds (fallback to 3 splits if small training slice)
    n_splits = 5 if len(df) >= 250 else 3
    has_times = (
        entry_time_col in df.columns
        and resolve_time_col in df.columns
        and pd.to_datetime(df[entry_time_col], errors="coerce").notna().all()
        and pd.to_datetime(df[resolve_time_col], errors="coerce").notna().all()
    )
    if has_times:
        cv = PurgedEmbargoedKFold(n_splits=n_splits, embargo_trading_days=20, embargo_calendar_days=28)
        folds = cv.split(df, entry_time_col=entry_time_col, resolve_time_col=resolve_time_col)
    else:
        idx_all = np.arange(len(df), dtype=int)
        blocks = np.array_split(idx_all, n_splits)
        folds = [
            (np.concatenate([blocks[j] for j in range(n_splits) if j != i]), blocks[i])
            for i in range(n_splits)
        ]

    rng = np.random.default_rng(random_state)
    cluster_mda_scores: dict[int, list[float]] = {cid: [] for cid in clusters}
    valid_folds = 0

    for f_i, (tr_idx, va_idx) in enumerate(folds):
        if len(tr_idx) < 40 or len(va_idx) < 15:
            continue
        valid_folds += 1
        model = lgb.LGBMRegressor(
            n_estimators=90,
            learning_rate=0.04,
            max_depth=3,
            num_leaves=7,
            min_child_samples=max(15, min(35, len(tr_idx) // 10)),
            reg_lambda=15.0,
            reg_alpha=1.0,
            subsample=0.75,
            colsample_bytree=0.75,
            random_state=random_state + f_i,
            verbosity=-1,
            n_jobs=1,
        )
        model.fit(X[tr_idx], y[tr_idx])
        base_pred = model.predict(X[va_idx])
        base_mse = float(np.mean((y[va_idx] - base_pred) ** 2))

        for cid, c_cols in clusters.items():
            c_idx = [col_to_idx[c] for c in c_cols]
            deltas: list[float] = []
            for _ in range(3):
                Xp = X[va_idx].copy()
                perm = rng.permutation(len(va_idx))
                Xp[:, c_idx] = Xp[perm][:, c_idx]
                p_mse = float(np.mean((y[va_idx] - model.predict(Xp)) ** 2))
                deltas.append(p_mse - base_mse)
            cluster_mda_scores[cid].append(float(np.mean(deltas)))

    cluster_mda: dict[int, float] = {
        cid: float(np.mean(vals)) if vals else 0.0
        for cid, vals in cluster_mda_scores.items()
    }

    survivors: list[str] = []
    if valid_folds == 0:
        for cid, c_cols in sorted(clusters.items()):
            ranked = sorted(
                c_cols,
                key=lambda c: abs(stage1_stats.get(c, {}).get("icir", 0.0)),
                reverse=True,
            )
            survivors.extend(ranked[:reps_per_cluster])
        return survivors, clusters, cluster_mda

    for cid, mda_val in sorted(cluster_mda.items(), key=lambda kv: kv[1], reverse=True):
        if mda_val > 0.0:
            ranked = sorted(
                clusters[cid],
                key=lambda c: (
                    abs(stage1_stats.get(c, {}).get("icir", 0.0)),
                    abs(stage1_stats.get(c, {}).get("pooled_ic", 0.0)),
                ),
                reverse=True,
            )
            survivors.extend(ranked[:reps_per_cluster])

    # Safety fallback if strict >0 pruned almost every cluster inside a small CPCV split
    if len(survivors) < 6:
        seen = set(survivors)
        for cid, _ in sorted(cluster_mda.items(), key=lambda kv: kv[1], reverse=True):
            ranked = sorted(
                clusters[cid],
                key=lambda c: abs(stage1_stats.get(c, {}).get("icir", 0.0)),
                reverse=True,
            )
            for c in ranked[:reps_per_cluster]:
                if c not in seen:
                    survivors.append(c)
                    seen.add(c)
            if len(survivors) >= min(12, len(cols)):
                break

    return survivors, clusters, cluster_mda


def _stage3_boruta_and_l1_stability(
    df: pd.DataFrame,
    cols: Sequence[str],
    y: np.ndarray,
    years: np.ndarray,
    *,
    n_boruta: int = 15,
    n_l1_boot: int = 25,
    pi_threshold: float = 0.65,
    random_state: int = 42,
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Stage 3: Within-year block-shuffled Boruta + L1 stability selection."""
    p = len(cols)
    if p == 0:
        return [], {}

    X, _ = _prepare_clean_matrix(df, cols)
    y_bin = (y > 0.0).astype(int)
    unique_years = sorted(int(yr) for yr in np.unique(years) if np.isfinite(yr))
    year_indices = [np.flatnonzero(years == yr) for yr in unique_years]

    rng = np.random.default_rng(random_state)
    boruta_hits = np.zeros(p, dtype=float)
    min_child = max(15, min(35, len(y) // 12))

    # 3A: Within-year block-shuffled Boruta (LightGBM gain importance vs max shadow)
    for b_i in range(n_boruta):
        X_shadow = X.copy()
        for y_idx in year_indices:
            if len(y_idx) > 1:
                perm = rng.permutation(len(y_idx))
                X_shadow[y_idx] = X_shadow[y_idx[perm]]
        X_aug = np.hstack([X, X_shadow])
        model = lgb.LGBMRegressor(
            n_estimators=70,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=7,
            min_child_samples=min_child,
            reg_lambda=15.0,
            subsample=0.75,
            colsample_bytree=0.70,
            random_state=random_state + 100 + b_i,
            verbosity=-1,
            n_jobs=1,
        )
        model.fit(X_aug, y)
        imps = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
        real_imp = imps[:p]
        shadow_imp = imps[p:]
        shadow_bar = float(np.percentile(shadow_imp, 90)) if len(shadow_imp) > 0 else 0.0
        boruta_hits += (real_imp > shadow_bar).astype(float)

    boruta_freq = boruta_hits / float(max(1, n_boruta))

    # 3B: Year-stratified 70% subsample L1 Logistic stability selection
    l1_hits = np.zeros(p, dtype=float)
    l1_valid = 0
    for b_i in range(n_l1_boot):
        sub_list = []
        for y_idx in year_indices:
            k = max(2, int(round(0.70 * len(y_idx)))) if len(y_idx) >= 3 else len(y_idx)
            sub_list.append(rng.choice(y_idx, size=k, replace=False))
        sub_idx = np.concatenate(sub_list)
        if len(np.unique(y_bin[sub_idx])) < 2:
            continue
        l1_valid += 1
        try:
            qt = QuantileTransformer(
                n_quantiles=min(80, len(sub_idx)),
                output_distribution="normal",
                random_state=random_state + b_i,
            )
            X_tr = qt.fit_transform(X[sub_idx])
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            clf = LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.18,
                max_iter=500,
                random_state=random_state + b_i,
            )
            clf.fit(X_tr, y_bin[sub_idx])
            coefs = np.abs(clf.coef_.ravel())
            l1_hits += (coefs > 1e-6).astype(float)
        except Exception:
            continue

    l1_freq = l1_hits / float(max(1, l1_valid))

    scores: dict[str, dict[str, float]] = {}
    survivors: list[str] = []
    for i, col in enumerate(cols):
        bf = float(boruta_freq[i])
        lf = float(l1_freq[i])
        comb = float(0.55 * bf + 0.45 * lf)
        scores[col] = {
            "boruta_freq": bf,
            "l1_freq": lf,
            "stability_score": comb,
        }
        if bf >= pi_threshold or lf >= pi_threshold or comb >= pi_threshold:
            survivors.append(col)

    return survivors, scores


def select_stable_features(
    train_df: pd.DataFrame,
    candidate_cols: Sequence[str] | None = None,
    target_col: str = "r10_wide",
    year_col: str = "return_year",
    max_features: int = 22,
    min_features: int = 10,
    entry_time_col: str = "entry_time",
    resolve_time_col: str = "resolve_time",
    random_state: int = 42,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Run the 4-stage strictly fold-local stability gate on cost-clean `target_col`.

    Raises ValueError immediately if `target_col` references `r25` or `25bps`.
    """
    _assert_cost_clean_target(target_col)
    if target_col not in train_df.columns:
        raise ValueError(f"target_col={target_col!r} not found in train_df.")
    if year_col not in train_df.columns:
        raise ValueError(f"year_col={year_col!r} not found in train_df.")
    if max_features > 25:
        raise ValueError(f"max_features={max_features} violates Phase B parsimony cap (<= 25).")

    if candidate_cols is None:
        cand_list = get_clean_candidate_pool(train_df)
    else:
        cand_list = [str(c) for c in candidate_cols if str(c) in train_df.columns]
    assert_no_banned_features(cand_list, context="select_stable_features.candidate_cols")

    y_all = pd.to_numeric(train_df[target_col], errors="coerce").to_numpy(dtype=float)
    valid_mask = np.isfinite(y_all)
    work = train_df.loc[valid_mask].reset_index(drop=True)
    y = y_all[valid_mask]
    years = pd.to_numeric(work[year_col], errors="coerce").to_numpy(dtype=float)

    if len(work) < 40:
        raise ValueError(f"Insufficient valid rows ({len(work)}) for 4-stage stability gate.")

    # Stage 1 — Strict yearly IC consistency
    s1_strict, s1_stats = _stage1_yearly_ic_screen(
        work,
        cand_list,
        y,
        years,
        min_sign_frac=0.75,
        min_abs_icir=0.50,
        max_opp_sign=0.05,
    )

    # Relaxed Stage-1 pool ONLY if strict returns fewer than min_features (preserves ranking discipline)
    s1_used_relaxed = False
    if len(s1_strict) >= min_features:
        s1_pool = list(s1_strict)
    else:
        s1_used_relaxed = True
        ranked_all = sorted(
            cand_list,
            key=lambda c: (
                int(s1_stats[c]["passed_strict"]),
                s1_stats[c]["sign_frac"] >= 0.75,
                round(s1_stats[c]["sign_frac"], 3),
                abs(s1_stats[c]["icir"]),
                abs(s1_stats[c]["pooled_ic"]),
            ),
            reverse=True,
        )
        # Keep top <= max(36, 2*max_features) orthogonal candidates with sign_frac >= 0.60
        relaxed_cap = max(36, 2 * max_features)
        s1_pool = [
            c for c in ranked_all
            if s1_stats[c]["sign_frac"] >= 0.60 and abs(s1_stats[c]["pooled_ic"]) >= 0.015
        ][:relaxed_cap]
        if len(s1_pool) < min_features:
            s1_pool = ranked_all[: min(max(min_features * 2, 24), len(ranked_all))]

    # Stage 2 — ONC Clustered MDA
    s2_pool, clusters, cluster_mda = _stage2_onc_clustered_mda(
        work,
        s1_pool,
        y,
        s1_stats,
        entry_time_col=entry_time_col,
        resolve_time_col=resolve_time_col,
        reps_per_cluster=2,
        random_state=random_state,
    )

    # Stage 3 — Within-year block-shuffled Boruta + L1 stability selection
    n_boruta = 8 if fast_mode else 15
    n_l1_boot = 15 if fast_mode else 25
    s3_strict, s3_scores = _stage3_boruta_and_l1_stability(
        work,
        s2_pool,
        y,
        years,
        n_boruta=n_boruta,
        n_l1_boot=n_l1_boot,
        pi_threshold=0.65,
        random_state=random_state,
    )

    # Rank Stage-2 survivors by composite stability + ICIR + sign consistency
    def _rank_key(col: str) -> tuple[float, float, float]:
        sc = s3_scores.get(col, {"stability_score": 0.0, "boruta_freq": 0.0, "l1_freq": 0.0})
        st = s1_stats.get(col, {"icir": 0.0, "sign_frac": 0.0, "pooled_ic": 0.0, "passed_strict": False})
        return (
            float(st["passed_strict"]) * 0.35 + float(sc["stability_score"]),
            float(st["sign_frac"]),
            abs(float(st["icir"])),
        )

    s3_ranked = sorted(s3_strict if len(s3_strict) >= min_features else s2_pool, key=_rank_key, reverse=True)
    # Stage 4 — Hard parsimony cap (d <= max_features)
    final_features = list(dict.fromkeys(s3_ranked))[:max_features]
    if len(final_features) < min_features:
        for c in sorted(s1_pool, key=_rank_key, reverse=True):
            if c not in final_features:
                final_features.append(c)
            if len(final_features) >= min(min_features, len(cand_list)):
                break

    assert_no_banned_features(final_features, context="select_stable_features.selected_features")
    assert len(final_features) <= max_features

    return {
        "target_col": str(target_col),
        "n_rows": int(len(work)),
        "n_candidates": int(len(cand_list)),
        "stage1_strict_survivors": s1_strict,
        "stage1_used_relaxed": bool(s1_used_relaxed),
        "stage1_pool": s1_pool,
        "stage2_survivors": s2_pool,
        "stage2_n_clusters": int(len(clusters)),
        "stage2_clusters": {str(k): v for k, v in clusters.items()},
        "stage2_cluster_mda": {str(k): float(v) for k, v in cluster_mda.items()},
        "stage3_strict_survivors": s3_strict,
        "stage3_scores": s3_scores,
        "selected_features": final_features,
        "n_selected": int(len(final_features)),
        "feature_stats": {c: s1_stats[c] for c in cand_list if c in s1_stats},
    }


def _format_stability_report(
    merged_df: pd.DataFrame,
    res_p4: dict[str, Any],
    res_p3: dict[str, Any],
    res_std_p4: dict[str, Any],
) -> str:
    lines: list[str] = [
        "=" * 114,
        "V2 PHASE B — 4-STAGE FEATURE STABILITY GATE REPORT (STRICTLY PRE-2024, COST-CLEAN r10)",
        "=" * 114,
        f"Merged Dataset      : {DEFAULT_MERGED_CSV} ({len(merged_df):,} rows x {len(merged_df.columns)} cols)",
        f"Date Fence          : max(decided_at)={merged_df['decided_at'].max()}, max(return_date)={merged_df['return_date'].max()}, max(return_year)={int(merged_df['return_year'].max())}",
        f"Candidate Pool      : {res_p4['n_candidates']} ban-checked numeric features (HTF=46, FP=14, SEC=7 + clean structural/bridge)",
        "",
    ]

    for label, res in (
        ("ACTIONABLE L1 -> r10_wide (P4_SWING_SAFE)", res_p4),
        ("ACTIONABLE L1 -> r10_p3_20 (P3_SWING_RUNNER)", res_p3),
        ("STD+A+ -> r10_wide (P4_SWING_SAFE Diagnostic)", res_std_p4),
    ):
        lines.extend(
            [
                "-" * 114,
                f"[{label}]  n={res['n_rows']} | S1_strict={len(res['stage1_strict_survivors'])} (relaxed={res['stage1_used_relaxed']}, pool={len(res['stage1_pool'])}) | "
                f"S2_clusters={res['stage2_n_clusters']} -> {len(res['stage2_survivors'])} | "
                f"S3_strict={len(res['stage3_strict_survivors'])} | FINAL={res['n_selected']}",
                "-" * 114,
                f"{'Rank':>4} {'Feature':<32} {'Src':<6} {'PoolIC':>7} {'MeanIC':>7} {'ICIR':>7} {'Sign%':>6} {'WrstOp':>7} {'Boruta':>6} {'L1':>6} {'S1*':>4}",
            ]
        )
        for rank_i, feat in enumerate(res["selected_features"], start=1):
            st = res["feature_stats"][feat]
            sc = res["stage3_scores"].get(feat, {"boruta_freq": 0.0, "l1_freq": 0.0})
            src = (
                "HTF" if feat.startswith("htf_")
                else "FP" if feat.startswith("fp_")
                else "SEC" if feat.startswith("sec_") or feat in ("is_sec_rollover_1_2", "is_washout_ge3", "stock_vs_sec_pullback_5d")
                else "BRG*" if feat in PROVEN_BRIDGE_SIGNALS
                else "BASE"
            )
            lines.append(
                f"{rank_i:4d} {feat:<32} {src:<6} {st['pooled_ic']:+7.4f} {st['mean_ic']:+7.4f} "
                f"{st['icir']:+7.2f} {100.0 * st['sign_frac']:5.0f}% {st['worst_opp']:+7.4f} "
                f"{sc['boruta_freq']:6.2f} {sc['l1_freq']:6.2f} {'Y' if st['passed_strict'] else 'N':>4}"
            )
        lines.append("")

    # Also show strict Stage-1 5/5+ survivors across all candidates
    lines.extend(
        [
            "-" * 114,
            "ALL STRICT STAGE-1 SURVIVORS ON ACTIONABLE r10_wide (Sign% >= 75%, |ICIR| >= 0.50, WorstOpp >= -0.05)",
            "-" * 114,
        ]
    )
    if res_p4["stage1_strict_survivors"]:
        for feat in res_p4["stage1_strict_survivors"]:
            st = res_p4["feature_stats"][feat]
            yr_str = " ".join(f"{yr}:{val:+.2f}" for yr, val in sorted(st["yearly_ics"].items()))
            lines.append(
                f"  {feat:<32} PoolIC={st['pooled_ic']:+.4f} ICIR={st['icir']:+.2f} Sign={100*st['sign_frac']:.0f}% | {yr_str}"
            )
    else:
        lines.append("  (none met all 3 strict criteria simultaneously on Actionable r10_wide)")

    lines.append("=" * 114)
    return "\n".join(lines)


def _run_self_checks(df: pd.DataFrame) -> None:
    """Verify loud rejection of r25 targets and parsimony cap <= 25."""
    caught_r25 = False
    try:
        select_stable_features(df, target_col="r25_wide", fast_mode=True)
    except ValueError:
        caught_r25 = True
    assert caught_r25, "select_stable_features failed to loudly reject r25_wide!"

    caught_cap = False
    try:
        select_stable_features(df, target_col="r10_wide", max_features=30, fast_mode=True)
    except ValueError:
        caught_cap = True
    assert caught_cap, "select_stable_features failed to reject max_features=30!"


def main() -> int:
    parser = argparse.ArgumentParser(description="V2 Phase B Feature Merger & 4-Stage Stability Gate")
    parser.add_argument("--skip-merge", action="store_true", help="Reuse existing v2_features_pre2024.csv")
    parser.add_argument("--max-features", type=int, default=22)
    args = parser.parse_args()

    if args.skip_merge and DEFAULT_MERGED_CSV.is_file():
        merged = pd.read_csv(DEFAULT_MERGED_CSV)
    else:
        merged = merge_phase_b_features()

    act = merged[pd.to_numeric(merged["is_actionable_l1"], errors="coerce") == 1].reset_index(drop=True)
    std_ap = merged[pd.to_numeric(merged["is_std_or_aplus"], errors="coerce") == 1].reset_index(drop=True)

    _run_self_checks(act.iloc[:200])

    cands = get_clean_candidate_pool(act)
    res_p4 = select_stable_features(act, candidate_cols=cands, target_col="r10_wide", max_features=args.max_features)
    res_p3 = select_stable_features(act, candidate_cols=cands, target_col="r10_p3_20", max_features=args.max_features)
    res_std_p4 = select_stable_features(std_ap, candidate_cols=cands, target_col="r10_wide", max_features=args.max_features)

    # Save concise JSON (strip bulky per-feature yearly stats only for non-selected? Keep compact summary)
    json_payload = {
        "date_fence": PRE_2024_CUTOFF,
        "n_merged_rows": int(len(merged)),
        "n_merged_cols": int(len(merged.columns)),
        "n_candidates": int(len(cands)),
        "candidate_pool": cands,
        "r10_wide_selected": res_p4["selected_features"],
        "r10_p3_20_selected": res_p3["selected_features"],
        "std_ap_r10_wide_selected": res_std_p4["selected_features"],
        "r10_wide_stage1_strict": res_p4["stage1_strict_survivors"],
        "r10_p3_20_stage1_strict": res_p3["stage1_strict_survivors"],
        "std_ap_r10_wide_stage1_strict": res_std_p4["stage1_strict_survivors"],
        "r10_wide_stage2_n_clusters": res_p4["stage2_n_clusters"],
        "r10_p3_20_stage2_n_clusters": res_p3["stage2_n_clusters"],
    }
    DEFAULT_SELECTED_JSON.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    report = _format_stability_report(merged, res_p4, res_p3, res_std_p4)
    DEFAULT_REPORT_TXT.write_text(report, encoding="utf-8")
    print(report)
    print(f"[SAVED] {DEFAULT_SELECTED_JSON}")
    print(f"[SAVED] {DEFAULT_REPORT_TXT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
