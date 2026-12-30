"""V2 Single-Shot Locked 2024-2026 Holdout Evaluator (`v2_holdout.py`).

Runs strictly inside `RL/Model/inter model communication/` with single-shot holdout
discipline (ZERO retuning, ZERO post-holdout refitting, ZERO writes to any frozen folder):

  Stage 1 (`freeze_pre2024_bundle`):
    Fits ONE final V2 Phase C bundle strictly on purged pre-2024 rows
    (`return_year <= 2023`, `outcome_known_year_wide <= 2023`,
     `outcome_known_year_p3_25 <= 2023`, `return_date < "2024-01-01"`):
      - Weekly sequence encoder (`seq_weekly_mr_logit_p3`, Stream 3 `(11, 53)`)
      - Fixed-cost `r10` year-balanced ICC sample weights + imputation medians
      - Frozen `CrossVennAbersCalibrator` (`n_folds=5, prior_shrink=0.20, monotone_llr=True`)
      - Frozen `q25`/`q50` cutoffs from pre-2024 CPCV OOF scores
      - Frozen `LCBPessimisticExitBandit` (`K=4`, `d=12`, `B=50` monthly blocks, `12-sigma` OOD -> `a_0`)
      - Frozen simplex weights & `best_lambda_pess` from pre-2024 Phase C configs

  Stage 2 (`extract_causal_2024_2026_dataset`):
    Runs the exact same causal zone discovery (`Model.score`), Stage-1 `struct_adaptive`
    plan, Mode L1 simulation, decoupled exit matrix (`v2_decoupled_simulators.py`),
    HTF zone lifecycle (`v2_htf_zones.py`, with 10-row stratified prefix-slice parity <= 1e-12),
    signed footprint + 10-bucket VPIN + NIFTY-100 sector clustering (`v2_footprint_sector.py`),
    and weekly sequence Stream 3 (`v2_sequences.py`) strictly causally on 2024-2026 touches
    (`bars[:fill_index + 1]`). Read-only cohort benchmark columns (`in_job2_holdout`,
    `job2_cb_taken`, `job2_cb_tier`, `job2_swing_p4_net_r_25bps`, `a5r_skip_pred`) are
    joined strictly for apples-to-apples Run #6 comparison & parity checks (NEVER passed to ML).

  Stage 3 (`evaluate_single_shot_holdout`):
    Performs ONE single-shot predict-on-holdout evaluation of the 6-family stack
    (`TabPFN v2`, `TabICLv2`, `TabM/RealMLP`, `CatBoost`, `LightGBM+XGBoost`, `Quantile-L2`),
    computes full mandatory ML & trading scorecards (`25 bps`, `0.10R` stress, `Max-8 + Sector Cap`,
    year-by-year `2024/2025/2026`, `5x` same-day random-stock excess alpha, `ECE`, `AUC`,
    and `K=4` bandit OOD fallback rate), and saves:
      - `v2_holdout_scores.csv`
      - `v2_holdout_report.txt`
      - `v2_holdout_freeze_meta.json`

Use `--dry-run-freeze` locally to verify Stage 1 strictly on `<= 2023-12-31` WITHOUT
opening any `2024+` holdout file or running local CPU holdout evaluation.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import assert_no_banned_features  # noqa: E402
from imc_paths import (  # noqa: E402
    COMPOSITE_KEY_COLS,
    DATA_DIR,
    IMC_DIR,
    JOB2_DIR,
    JOB2_RUN6_HOLDOUT_BASELINE,
    ensure_sys_paths,
)

ensure_sys_paths()

from Model.clock import known_clock  # noqa: E402
from Model.higher import HigherBook  # noqa: E402
from Model.load import Bar, load_bars  # noqa: E402
from Model.predict import load_frozen_model  # noqa: E402
from Model.score import accepted_zones, score_zones  # noqa: E402
from anchors_sim import (  # noqa: E402
    MAX_AGE_BARS,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    compute_prior_day_daily_ema_map,
    find_approach_bar,
    simulate_causal_plan,
    build_candidate_plan,
    zone_structural_anchors,
)
from approach_features import extract_approach_features  # noqa: E402
from quant_ml_utils import (  # noqa: E402
    compute_portfolio_stats,
    compute_same_day_random_stock_benchmark,
    simulate_capped_concurrency,
)
from train_causal_bounce import extract_causal_return_features  # noqa: E402
from v2_expand_pre2024_dataset import (  # noqa: E402
    CARRY_APPROACH_NON_A5R_COLS,
    EXTRA_APPROACH_CONTEXT_COLS,
    _attach_actionable_and_struct_tiers,
    _blocked_simulation_matrix_columns,
    _run_clean_touch_simulation_matrix,
    _symbol_from_csv_path,
    clear_upstream_id_caches,
    compute_causal_birth_extra_features,
    select_struct_adaptive_mode_and_k,
)
from v2_exit_bandit import (  # noqa: E402
    ARM_NAMES,
    BANDIT_CONTEXT_COLS,
    LCBPessimisticExitBandit,
    N_BOOTSTRAP_BLOCKS,
    _build_arm_matrices,
)
from v2_footprint_sector import (  # noqa: E402
    CANONICAL_SECTORS,
    FOOTPRINT_FEATURE_COLS,
    NIFTY100_SECTOR_MAP,
    SECTOR_FEATURE_COLS,
    _SECTOR_MEMBERS,
    _resolve_causal_touch_timestamps,
    compute_sector_features as compute_pre2024_sector_features,
    extract_footprint_features,
    simulate_sector_capped_concurrency,
    validate_sector_map_contract,
)
from v2_htf_zones import (  # noqa: E402
    HTF_FEATURE_COLS,
    MAX_HTF_AGE_DAILY,
    MAX_HTF_AGE_WEEKLY,
    _active_zones_at_cutoff,
    _assemble_htf_feature_dict,
    _build_full_symbol_completed_htf,
    _detect_raw_htf_candidates,
    _period_key,
    _resolve_completed_avg_vol,
    _resolve_scale_safe_atr,
    _safe_bar_clock,
    build_enriched_series,
    clear_htf_caches,
    extract_htf_zone_features,
    load_strictly_pre2024_bars,
)
from v2_sequences import (  # noqa: E402
    HAS_AEON,
    HTF_CHANNELS,
    STREAM_3_WEEKLY_COMP,
    STREAM_3_WEEKLY_LEN,
    DeterministicRocketBank,
    _clip_f,
    _extract_htf_stream_tensor_fast,
    _logit,
    _safe_price_denom,
)
from v2_train_causal_bounce import CrossVennAbersCalibrator  # noqa: E402
from v2_train_ensemble import (  # noqa: E402
    EXCLUDED_RETRIEVAL_MODELS,
    FAMILY_NAMES,
    MAX_CONTEXT_BAG_SIZE,
    N_CONTEXT_BAGS,
    _get_active_backends,
    _year_balanced_icc_weights,
    fit_predict_6_families_fold,
)
from v2_train_targets import CORE_ORTHOGONAL_ANCHORS  # noqa: E402
from v2_validation_utils import (  # noqa: E402
    compute_full_ml_scorecard,
    compute_icc_uniqueness_weights,
    format_scorecard_table,
)

if HAS_AEON:
    try:
        from aeon.transformations.collection.convolution_based import (  # type: ignore
            MiniRocketMultivariate,
        )
    except Exception:
        MiniRocketMultivariate = None  # type: ignore
else:
    MiniRocketMultivariate = None  # type: ignore

# ---------------------------------------------------------------------------
# Constants & Canonical Paths
# ---------------------------------------------------------------------------

PRE_2024_CUTOFF: str = "2024-01-01"
HOLDOUT_WARMUP_DATE: str = "2023-12-25"
HOLDOUT_YEARS: tuple[int, ...] = (2024, 2025, 2026)
RANDOM_SEED_BENCH: int = 23

DEFAULT_FEATURES_PRE2024: Path = IMC_DIR / "v2_features_pre2024.csv"
DEFAULT_SEQ_PRE2024: Path = IMC_DIR / "v2_sequences_oof_pre2024.csv"
DEFAULT_SEQ_META: Path = IMC_DIR / "v2_sequences_metadata.json"
DEFAULT_ENS_CONFIG: Path = IMC_DIR / "v2_phase_c_ensemble_config.json"
DEFAULT_BANDIT_CONFIG: Path = IMC_DIR / "v2_exit_bandit_config.json"
DEFAULT_PC_OOF: Path = IMC_DIR / "v2_phase_c_oof_scores.csv"

DEFAULT_SCORES_OUT: Path = IMC_DIR / "v2_holdout_scores.csv"
DEFAULT_REPORT_OUT: Path = IMC_DIR / "v2_holdout_report.txt"
DEFAULT_FREEZE_META_OUT: Path = IMC_DIR / "v2_holdout_freeze_meta.json"


# ---------------------------------------------------------------------------
# Frozen Bundle Container
# ---------------------------------------------------------------------------


@dataclass
class FrozenWeeklySeqEncoder:
    """Strictly pre-2024 frozen Stream 3 weekly Rocket + L2 LLR encoder."""

    rocket_transformer: Any
    scaler: StandardScaler
    clf: LogisticRegression
    logit_prior: float
    backend_name: str
    factor_name: str = "seq_weekly_mr_logit"

    def transform_llr(self, s3_tensor: np.ndarray) -> np.ndarray:
        if len(s3_tensor) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.backend_name == "aeon_MiniRocket":
            F_te = np.asarray(self.rocket_transformer.transform(s3_tensor), dtype=np.float64)
        else:
            F_te = np.asarray(self.rocket_transformer.transform(s3_tensor), dtype=np.float64)
        F_te = np.where(np.isfinite(F_te), F_te, 0.0)
        p_te = self.clf.predict_proba(self.scaler.transform(F_te))[:, 1]
        return np.clip(_logit(p_te) - self.logit_prior, -8.0, 8.0)


@dataclass
class FrozenV2PhaseCBundle:
    """Immutable pre-2024 bundle frozen strictly on `<= 2023-12-31`."""

    train_df: pd.DataFrame
    cols_p3: list[str]
    cols_p4: list[str]
    retained_p3_seq: list[str]
    retained_p4_seq: list[str]
    X_tr_p3: np.ndarray
    X_tr_p4: np.ndarray
    meds_p3: np.ndarray
    meds_p4: np.ndarray
    y_p3_tr: np.ndarray
    y_p4_tr: np.ndarray
    w_p3_tr: np.ndarray
    w_p4_tr: np.ndarray
    sub_p3: float
    sub_p4: float
    env_tr: np.ndarray
    w_p3_sim: np.ndarray
    w_p4_sim: np.ndarray
    va_cal_p3: CrossVennAbersCalibrator
    va_cal_p4: CrossVennAbersCalibrator
    cutoffs: dict[str, float]
    oof_stats: dict[str, float]
    bandit: LCBPessimisticExitBandit
    best_lambda_pess: float
    bandit_ood_rate_12sigma: float
    weekly_seq_encoder: FrozenWeeklySeqEncoder | None
    device: torch.device
    fast_cpu: bool
    active_backends: dict[str, str]
    freeze_meta: dict[str, Any]


# ---------------------------------------------------------------------------
# Small Helpers
# ---------------------------------------------------------------------------


def _num(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        if pd.isna(val):
            return float("nan")
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if np.isfinite(fv) else float("nan")


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    if int(np.sum(ok)) < 10 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], s[ok]))


def _assert_unique_keys(df: pd.DataFrame, label: str) -> None:
    if len(df) == 0:
        return
    dups = int(df.duplicated(subset=COMPOSITE_KEY_COLS).sum())
    if dups != 0:
        raise AssertionError(
            f"Duplicate composite keys found in {label}: {dups} on {COMPOSITE_KEY_COLS}"
        )


def _impute_with_medians(df: pd.DataFrame, cols: Sequence[str], meds: np.ndarray) -> np.ndarray:
    arr = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return np.where(np.isfinite(arr), arr, meds)


def _fit_medians(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    arr = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    meds = np.nanmedian(arr, axis=0)
    return np.where(np.isfinite(meds), meds, 0.0)


def _normalize_simplex(weights_map: Mapping[str, Any] | None) -> np.ndarray:
    if not weights_map:
        return np.full(len(FAMILY_NAMES), 1.0 / float(len(FAMILY_NAMES)), dtype=np.float64)
    arr = np.asarray([max(0.0, float(weights_map.get(f, 0.0))) for f in FAMILY_NAMES], dtype=np.float64)
    tot = float(np.sum(arr))
    if not np.isfinite(tot) or tot <= 1e-12:
        return np.full(len(FAMILY_NAMES), 1.0 / float(len(FAMILY_NAMES)), dtype=np.float64)
    return arr / tot


def _resolve_device(device_arg: str) -> tuple[torch.device, bool]:
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")
    use_cuda = (device_arg == "cuda") or (device_arg == "auto" and torch.cuda.is_available())
    return torch.device("cuda" if use_cuda else "cpu"), (not use_cuda)


def _build_weekly_nifty_map(
    symbols: Sequence[str],
    *,
    data_dir: Path,
    pre2024_only: bool,
    bar_cache: Mapping[str, Sequence[Bar]] | None = None,
) -> dict[str, float]:
    """Compute cross-sectional median ATR-normalized completed weekly returns."""
    buckets_w: dict[str, list[float]] = {}
    for sym in sorted(set(str(s).strip().upper() for s in symbols)):
        if bar_cache is not None and sym in bar_cache:
            bars = list(bar_cache[sym])
        elif pre2024_only:
            try:
                bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
            except FileNotFoundError:
                continue
        else:
            csv_p = Path(data_dir) / f"NSE_{sym}_2hour.csv"
            if not csv_p.is_file():
                continue
            bars = list(load_bars(str(csv_p)))
        if pre2024_only:
            bars = [b for b in bars if str(b.date) < PRE_2024_CUTOFF]
        if not bars:
            continue
        clk = _safe_bar_clock(bars[-1])
        ser = [
            p
            for p in build_enriched_series(
                bars,
                "weekly",
                clk,
                symbol=sym,
                use_cache=False,
                strict_prior_day=True,
            )
            if not p.partial
        ]
        for i in range(1, len(ser)):
            p, pp = ser[i], ser[i - 1]
            atr = _safe_price_denom(p.atr if p.atr is not None else p.true_range, p.close)
            r = _clip_f((p.close - pp.close) / atr, -6.0, 6.0)
            buckets_w.setdefault(p.period, []).append(r)
    return {k: float(np.median(v)) for k, v in buckets_w.items() if len(v) >= 5}


def _extract_stream3_weekly_batch(
    df: pd.DataFrame,
    nifty_w_map: Mapping[str, float],
    *,
    data_dir: Path,
    pre2024_only: bool,
    bar_cache: Mapping[str, Sequence[Bar]] | None = None,
) -> np.ndarray:
    """Extract Stream 3 weekly tensor `(N, 11, 53)` causally row-by-row."""
    n = len(df)
    s3_all = np.zeros((n, HTF_CHANNELS, STREAM_3_WEEKLY_LEN), dtype=np.float32)
    if n == 0:
        return s3_all
    work = df.reset_index(drop=True)
    for sym_raw, grp in work.groupby(work["symbol"].astype(str).str.strip().str.upper(), sort=True):
        sym = str(sym_raw)
        if bar_cache is not None and sym in bar_cache:
            bars = list(bar_cache[sym])
        elif pre2024_only:
            bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        else:
            csv_p = Path(data_dir) / f"NSE_{sym}_2hour.csv"
            bars = list(load_bars(str(csv_p)))
        if pre2024_only:
            assert max(str(b.date) for b in bars) < PRE_2024_CUTOFF
        sym_clk = _safe_bar_clock(bars[-1])
        comp_w = [
            p
            for p in build_enriched_series(
                bars,
                "weekly",
                sym_clk,
                symbol=sym,
                use_cache=False,
                strict_prior_day=True,
            )
            if not p.partial
        ]
        comp_w_keys = [p.period for p in comp_w]
        for row_idx in grp.index.to_numpy(dtype=int):
            row = work.iloc[row_idx]
            fi = int(row["fill_index"])
            uhi = float(row["uoc_high"])
            if pre2024_only:
                assert str(bars[fi].date) < PRE_2024_CUTOFF
            s3_all[row_idx] = _extract_htf_stream_tensor_fast(
                bars,
                fi,
                comp_w,
                comp_w_keys,
                "weekly",
                STREAM_3_WEEKLY_COMP,
                uhi,
                nifty_w_map,
            )
    if not np.all(np.isfinite(s3_all)):
        raise AssertionError("Non-finite values detected in Stream 3 weekly tensor!")
    return s3_all


def _fit_frozen_weekly_seq_encoder(
    train_df: pd.DataFrame,
    y_p3_tr: np.ndarray,
    data_dir: Path,
) -> FrozenWeeklySeqEncoder:
    """Fit frozen Stream 3 weekly Rocket + L2 LLR encoder strictly on `<= 2023-12-31`."""
    assert int(pd.to_numeric(train_df["return_year"]).max()) <= 2023
    assert str(train_df["return_date"].astype(str).max()) < PRE_2024_CUTOFF

    all_syms = sorted(train_df["symbol"].astype(str).str.strip().str.upper().unique().tolist())
    nifty_w_pre = _build_weekly_nifty_map(all_syms, data_dir=data_dir, pre2024_only=True)
    s3_tr = _extract_stream3_weekly_batch(
        train_df,
        nifty_w_pre,
        data_dir=data_dir,
        pre2024_only=True,
    )

    icc = compute_icc_uniqueness_weights(train_df, r_clean_col="r10_p3_25")
    w_icc = icc["sample_weight"]
    prior = float(np.clip(np.average(y_p3_tr, weights=w_icc), 1e-4, 1.0 - 1e-4))
    lp = float(_logit(prior))

    backend_name = "deterministic_causal_rocket_bank"
    trf: Any = None
    if HAS_AEON and MiniRocketMultivariate is not None:
        try:
            trf = MiniRocketMultivariate(n_kernels=2000, random_state=131, n_jobs=1)
            F_tr = np.asarray(trf.fit_transform(s3_tr), dtype=np.float64)
            backend_name = "aeon_MiniRocket"
        except Exception:
            trf = None
    if trf is None:
        trf = DeterministicRocketBank(in_channels=s3_tr.shape[1], n_kernels=96, seed=131)
        F_tr = np.asarray(trf.transform(s3_tr), dtype=np.float64)

    F_tr = np.where(np.isfinite(F_tr), F_tr, 0.0)
    sc = StandardScaler().fit(F_tr)
    clf = LogisticRegression(C=0.005, max_iter=500, random_state=131).fit(
        sc.transform(F_tr),
        y_p3_tr,
        sample_weight=w_icc,
    )
    return FrozenWeeklySeqEncoder(
        rocket_transformer=trf,
        scaler=sc,
        clf=clf,
        logit_prior=lp,
        backend_name=backend_name,
    )


# ---------------------------------------------------------------------------
# Causal Full-History Cross-Sectional Maps (Used ONLY in Stage 2 Holdout)
# ---------------------------------------------------------------------------


def _build_full_market_breadth(data_dir: Path) -> dict[tuple[str, str], dict[str, float]]:
    """Exact `build_pre2024_market_breadth` formula without `< 2024` truncation."""
    files = sorted(Path(data_dir).glob("NSE_*_2hour.csv"))
    frames: list[pd.DataFrame] = []
    usecols = ["date", "time", "close", "volume", "atr_14", "avg_volume_14d", "ema_20", "ema_50"]
    for path in files:
        df = pd.read_csv(path, usecols=usecols)
        if df.empty:
            continue
        df["date"] = df["date"].astype(str)
        close = pd.to_numeric(df["close"], errors="coerce")
        atr = pd.to_numeric(df["atr_14"], errors="coerce").replace(0, np.nan)
        ema20 = pd.to_numeric(df["ema_20"], errors="coerce")
        ema50 = pd.to_numeric(df["ema_50"], errors="coerce")
        vol = pd.to_numeric(df["volume"], errors="coerce")
        avg_vol = pd.to_numeric(df["avg_volume_14d"], errors="coerce").replace(0, np.nan)
        frames.append(
            pd.DataFrame(
                {
                    "date": df["date"],
                    "time": df["time"].astype(str),
                    "above_ema20": np.where(ema20.notna(), (close > ema20).astype(float), np.nan),
                    "above_ema50": np.where(ema50.notna(), (close > ema50).astype(float), np.nan),
                    "ret1_atr": (close - close.shift(1)) / atr,
                    "ret4_atr": (close - close.shift(4)) / atr,
                    "ret20_atr": (close - close.shift(20)) / atr,
                    "vol_rel": vol / avg_vol,
                }
            )
        )
    if not frames:
        return {}
    all_bars = pd.concat(frames, ignore_index=True)
    grouped = all_bars.groupby(["date", "time"], sort=False).agg(
        mkt_above_ema20=("above_ema20", "mean"),
        mkt_above_ema50=("above_ema50", "mean"),
        mkt_ret1_atr_med=("ret1_atr", "median"),
        mkt_ret4_atr_med=("ret4_atr", "median"),
        mkt_ret20_atr_med=("ret20_atr", "median"),
        mkt_vol_rel_med=("vol_rel", "median"),
    )
    out: dict[tuple[str, str], dict[str, float]] = {}
    for (d, t), row in grouped.iterrows():
        out[(str(d), str(t))] = {
            "mkt_above_ema20": _num(row["mkt_above_ema20"]),
            "mkt_above_ema50": _num(row["mkt_above_ema50"]),
            "mkt_ret1_atr_med": _num(row["mkt_ret1_atr_med"]),
            "mkt_ret4_atr_med": _num(row["mkt_ret4_atr_med"]),
            "mkt_ret20_atr_med": _num(row["mkt_ret20_atr_med"]),
            "mkt_vol_rel_med": _num(row["mkt_vol_rel_med"]),
        }
    return out


def _build_full_htf_market_breadth(data_dir: Path) -> dict[str, dict[str, float]]:
    """Exact `build_pre2024_htf_market_breadth` formula (strictly `.shift(1)` prior day)."""
    files = sorted(Path(data_dir).glob("NSE_*_2hour.csv"))
    daily_frames: list[pd.DataFrame] = []
    for path in files:
        df = pd.read_csv(path, usecols=["date", "high", "low", "close"])
        if df.empty:
            continue
        df["date"] = df["date"].astype(str)
        for col in ("high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        d = (
            df.groupby("date", sort=True)
            .agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
            .reset_index()
        )
        prev_c = d["close"].shift(1)
        tr = np.maximum(
            d["high"] - d["low"],
            np.maximum((d["high"] - prev_c).abs(), (d["low"] - prev_c).abs()),
        )
        datr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().replace(0, np.nan)
        ema20 = d["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        ema50 = d["close"].ewm(span=50, adjust=False, min_periods=50).mean()

        dt = pd.to_datetime(d["date"])
        iso = dt.dt.isocalendar()
        d["yw"] = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
        w = d.groupby("yw", sort=True)["close"].last().reset_index()
        w["w_ema20"] = w["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        w["w_above_ema20_prev"] = np.where(
            w["w_ema20"].shift(1).notna(),
            (w["close"].shift(1) > w["w_ema20"].shift(1)).astype(float),
            np.nan,
        )
        d = d.merge(w[["yw", "w_above_ema20_prev"]], on="yw", how="left")
        daily_frames.append(
            pd.DataFrame(
                {
                    "date": d["date"],
                    "d_above_ema20": np.where(
                        ema20.shift(1).notna(),
                        (d["close"].shift(1) > ema20.shift(1)).astype(float),
                        np.nan,
                    ),
                    "d_above_ema50": np.where(
                        ema50.shift(1).notna(),
                        (d["close"].shift(1) > ema50.shift(1)).astype(float),
                        np.nan,
                    ),
                    "d_ret5_atr": (d["close"].shift(1) - d["close"].shift(6)) / datr.shift(1),
                    "w_above_ema20": d["w_above_ema20_prev"],
                }
            )
        )
    if not daily_frames:
        return {}
    all_d = pd.concat(daily_frames, ignore_index=True)
    agg = (
        all_d.groupby("date", sort=True)
        .agg(
            mkt_d_above_ema20=("d_above_ema20", "mean"),
            mkt_d_above_ema50=("d_above_ema50", "mean"),
            mkt_d_ret5_med=("d_ret5_atr", "median"),
            mkt_w_above_ema20=("w_above_ema20", "mean"),
        )
        .sort_index()
    )
    agg["mkt_d_breadth_chg5"] = agg["mkt_d_above_ema20"] - agg["mkt_d_above_ema20"].shift(5)
    out: dict[str, dict[str, float]] = {}
    for date_str, row in agg.iterrows():
        out[str(date_str)] = {
            "mkt_d_above_ema20": _num(row["mkt_d_above_ema20"]),
            "mkt_d_above_ema50": _num(row["mkt_d_above_ema50"]),
            "mkt_d_ret5_med": _num(row["mkt_d_ret5_med"]),
            "mkt_d_breadth_chg5": _num(row["mkt_d_breadth_chg5"]),
            "mkt_w_above_ema20": _num(row["mkt_w_above_ema20"]),
        }
    return out


def _build_full_nifty_vol_regime(data_dir: Path) -> dict[str, float]:
    """Exact `build_pre2024_nifty_vol_regime` formula (strictly `.shift(1)` prior day)."""
    files = sorted(Path(data_dir).glob("NSE_*_2hour.csv"))
    frames: list[pd.DataFrame] = []
    for path in files:
        df = pd.read_csv(path, usecols=["date", "high", "low", "close"])
        if df.empty:
            continue
        df["date"] = df["date"].astype(str)
        for col in ("high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        d = (
            df.groupby("date", sort=True)
            .agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
            .reset_index()
        )
        pc = d["close"].shift(1)
        tr = np.maximum(
            d["high"] - d["low"],
            np.maximum((d["high"] - pc).abs(), (d["low"] - pc).abs()),
        )
        datr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        d["atr_pct_prev"] = (datr / d["close"].replace(0, np.nan)).shift(1)
        frames.append(d[["date", "atr_pct_prev"]])
    if not frames:
        return {}
    all_d = pd.concat(frames, ignore_index=True)
    agg = all_d.groupby("date", sort=True)["atr_pct_prev"].median().sort_index()
    pct_rank = agg.rolling(60, min_periods=10).apply(
        lambda x: float(np.mean(x <= x[-1])),
        raw=True,
    )
    return {str(k): _num(v) for k, v in pct_rank.items()}


def _build_daily_close_panel(
    data_dir: Path,
    *,
    pre2024_only: bool = False,
) -> pd.DataFrame:
    """Build sorted `(date x symbol)` daily close panel (optionally fenced `< 2024-01-01`)."""
    files = sorted(Path(data_dir).glob("NSE_*_2hour.csv"))
    series_map: dict[str, pd.Series] = {}
    for path in files:
        sym = _symbol_from_csv_path(path)
        df = pd.read_csv(path, usecols=["date", "time", "close"])
        if df.empty:
            continue
        df["date"] = df["date"].astype(str).str.strip()
        if pre2024_only:
            df = df[df["date"] < PRE_2024_CUTOFF]
        if df.empty:
            continue
        df["time"] = df["time"].astype(str).str.strip()
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df.dropna(subset=["close"]).sort_values(["date", "time"], kind="mergesort")
        if df.empty:
            continue
        s = df.groupby("date", sort=True)["close"].last()
        series_map[sym] = s
    if not series_map:
        return pd.DataFrame()
    panel = pd.DataFrame(series_map).sort_index()
    panel.index = panel.index.astype(str)
    if pre2024_only:
        assert str(panel.index.max()) < PRE_2024_CUTOFF
    return panel


def _compute_causal_sector_features_full(
    df: pd.DataFrame,
    daily_close_panel: pd.DataFrame,
    bars_by_symbol: Mapping[str, Sequence[Bar]] | None = None,
) -> pd.DataFrame:
    """Exact mirror of `v2_footprint_sector.compute_sector_features` without the `< 2024` assert.

    Prior-day 20d/5d returns read strictly `panel_dates[p_idx] < touch_date` (leave-one-out),
    and 3-day peer zone touches count distinct `peer_sym != self_sym` strictly in
    `[self_ts - 3d, self_ts]` (`peer_ts <= self_ts`).
    """
    n_rows = len(df)
    if n_rows == 0:
        empty = pd.DataFrame(index=df.index)
        empty["sector"] = pd.Series(dtype=str)
        for col in SECTOR_FEATURE_COLS:
            empty[col] = pd.Series(dtype=float)
        return empty

    if not daily_close_panel.empty:
        panel_dates = [str(d) for d in daily_close_panel.index.tolist()]
        assert panel_dates == sorted(panel_dates), "daily_close_panel index must be sorted ascending"
        panel_syms = [str(c).strip().upper() for c in daily_close_panel.columns.tolist()]
        close_mat = daily_close_panel.to_numpy(dtype=float)
        sym_to_col = {s: j for j, s in enumerate(panel_syms)}
        first_valid_pos: dict[str, int] = {}
        for j, s in enumerate(panel_syms):
            valid_rows = np.flatnonzero(np.isfinite(close_mat[:, j]) & (close_mat[:, j] > 0.0))
            if len(valid_rows) > 0:
                first_valid_pos[s] = int(valid_rows[0])
    else:
        panel_dates = []
        panel_syms = []
        close_mat = np.empty((0, 0), dtype=float)
        sym_to_col = {}
        first_valid_pos = {}

    syms = df["symbol"].astype(str).str.strip().str.upper().to_numpy()
    unknown_syms = sorted({str(s) for s in syms if str(s) not in NIFTY100_SECTOR_MAP})
    if unknown_syms:
        raise KeyError(f"Symbols missing from NIFTY100_SECTOR_MAP: {unknown_syms}")

    sectors = np.array([NIFTY100_SECTOR_MAP[str(s)] for s in syms], dtype=object)
    touch_ts = _resolve_causal_touch_timestamps(df, bars_by_symbol=bars_by_symbol)
    touch_ns = touch_ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    touch_dates = touch_ts.dt.strftime("%Y-%m-%d").to_numpy()

    sec_to_panel_cols: dict[str, np.ndarray] = {
        sec: np.asarray([sym_to_col[m] for m in _SECTOR_MEMBERS[sec] if m in sym_to_col], dtype=int)
        for sec in CANONICAL_SECTORS
    }

    sec_peer_rs_20d = np.zeros(n_rows, dtype=float)
    stock_vs_sec_pullback_5d = np.zeros(n_rows, dtype=float)
    active_peer_counts = np.zeros(n_rows, dtype=int)

    ret20_cache: dict[int, np.ndarray] = {}
    ret5_cache: dict[int, np.ndarray] = {}

    def _get_ret_vec(prior_idx: int, lag: int, cache: dict[int, np.ndarray]) -> np.ndarray:
        if prior_idx in cache:
            return cache[prior_idx]
        c_now = close_mat[prior_idx]
        c_lag = close_mat[prior_idx - lag]
        ok = np.isfinite(c_now) & np.isfinite(c_lag) & (c_now > 0.0) & (c_lag > 0.0)
        vec = np.full(len(panel_syms), np.nan, dtype=float)
        vec[ok] = c_now[ok] / c_lag[ok] - 1.0
        cache[prior_idx] = vec
        return vec

    for i in range(n_rows):
        s_sym = str(syms[i])
        sec = str(sectors[i])
        t_date = str(touch_dates[i])
        self_col = sym_to_col.get(s_sym, -1)

        p_idx = bisect_left(panel_dates, t_date) - 1
        if p_idx >= 0:
            assert panel_dates[p_idx] < t_date
            active_peer_counts[i] = sum(
                1
                for m in _SECTOR_MEMBERS[sec]
                if m != s_sym and m in first_valid_pos and first_valid_pos[m] <= p_idx
            )
        else:
            active_peer_counts[i] = max(0, len(_SECTOR_MEMBERS[sec]) - 1)

        sec_cols = sec_to_panel_cols[sec]
        peer_cols = sec_cols[sec_cols != self_col]

        if p_idx >= 20 and len(peer_cols) > 0:
            r20 = _get_ret_vec(p_idx, 20, ret20_cache)
            peer_r20 = r20[peer_cols]
            peer_r20 = peer_r20[np.isfinite(peer_r20)]
            if len(peer_r20) > 0:
                mkt_mask = np.isfinite(r20)
                if self_col >= 0:
                    mkt_mask[self_col] = False
                mkt_r20 = r20[mkt_mask]
                if len(mkt_r20) > 0:
                    sec_peer_rs_20d[i] = float(np.median(peer_r20) - np.median(mkt_r20))

        if p_idx >= 5 and self_col >= 0 and len(peer_cols) > 0:
            r5 = _get_ret_vec(p_idx, 5, ret5_cache)
            self_r5 = r5[self_col]
            if np.isfinite(self_r5):
                peer_r5 = r5[peer_cols]
                peer_r5 = peer_r5[np.isfinite(peer_r5)]
                if len(peer_r5) > 0:
                    stock_vs_sec_pullback_5d[i] = float(self_r5 - np.median(peer_r5))

    three_days_ns = int(pd.Timedelta(days=3).value)
    sec_peer_zone_touches_3d = np.zeros(n_rows, dtype=float)
    for sec in CANONICAL_SECTORS:
        sec_idx = np.flatnonzero(sectors == sec)
        if len(sec_idx) <= 1:
            continue
        order = np.argsort(touch_ns[sec_idx], kind="mergesort")
        sorted_idx = sec_idx[order]
        sorted_ns = touch_ns[sorted_idx]
        sorted_syms = syms[sorted_idx]
        left = 0
        right = 0
        m_sec = len(sorted_idx)
        for pos in range(m_sec):
            cur_ns = sorted_ns[pos]
            min_ns = cur_ns - three_days_ns
            while right < m_sec and sorted_ns[right] <= cur_ns:
                right += 1
            while left < right and sorted_ns[left] < min_ns:
                left += 1
            self_sym_here = sorted_syms[pos]
            distinct_peers = {
                sorted_syms[k]
                for k in range(left, right)
                if sorted_syms[k] != self_sym_here
            }
            sec_peer_zone_touches_3d[sorted_idx[pos]] = float(len(distinct_peers))

    denom_peers = np.maximum(
        np.maximum(active_peer_counts.astype(float), sec_peer_zone_touches_3d),
        1.0,
    )
    out = pd.DataFrame(index=df.index)
    out["sector"] = sectors.astype(str)
    out["sec_peer_rs_20d"] = np.nan_to_num(sec_peer_rs_20d, nan=0.0, posinf=0.0, neginf=0.0)
    out["stock_vs_sec_pullback_5d"] = np.nan_to_num(
        stock_vs_sec_pullback_5d, nan=0.0, posinf=0.0, neginf=0.0
    )
    out["sec_peer_zone_touches_3d"] = sec_peer_zone_touches_3d
    out["sec_peer_touch_share_3d"] = np.clip(sec_peer_zone_touches_3d / denom_peers, 0.0, 1.0)
    out["is_sec_rollover_1_2"] = np.where(
        (sec_peer_zone_touches_3d >= 1.0) & (sec_peer_zone_touches_3d <= 2.0),
        1.0,
        0.0,
    )
    out["is_washout_ge3"] = np.where(sec_peer_zone_touches_3d >= 3.0, 1.0, 0.0)
    out["sec_weak_regime_flag"] = np.where(sec_peer_rs_20d < 0.0, 1.0, 0.0)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Freeze Strictly Pre-2024 Bundle (`<= 2023-12-31`)
# ---------------------------------------------------------------------------


def freeze_pre2024_bundle(
    *,
    features_pre2024: Path = DEFAULT_FEATURES_PRE2024,
    seq_pre2024: Path = DEFAULT_SEQ_PRE2024,
    seq_meta: Path = DEFAULT_SEQ_META,
    ens_config: Path = DEFAULT_ENS_CONFIG,
    bandit_config: Path = DEFAULT_BANDIT_CONFIG,
    pc_oof_csv: Path = DEFAULT_PC_OOF,
    data_dir: Path = DATA_DIR,
    device_arg: str = "auto",
    verify_dry_run: bool = False,
) -> FrozenV2PhaseCBundle:
    """Fit and freeze ONE Phase C bundle strictly on purged pre-2024 data (`<= 2023-12-31`)."""
    t0 = time.perf_counter()
    device, fast_cpu = _resolve_device(device_arg)
    if device.type == "cpu":
        torch.set_num_threads(1)

    raw_df = pd.read_csv(features_pre2024, low_memory=False)
    for date_col in ("decided_at", "return_date"):
        max_d = str(raw_df[date_col].astype(str).max())
        if max_d >= PRE_2024_CUTOFF:
            raise AssertionError(f"Pre-2024 training CSV violated < {PRE_2024_CUTOFF} on {date_col}: {max_d}")

    purged_mask = (
        (pd.to_numeric(raw_df["is_actionable_l1"], errors="coerce") == 1)
        & (pd.to_numeric(raw_df["return_year"], errors="coerce") <= 2023)
        & (pd.to_numeric(raw_df["outcome_known_year_wide"], errors="coerce") <= 2023)
        & (pd.to_numeric(raw_df["outcome_known_year_p3_25"], errors="coerce") <= 2023)
        & (raw_df["return_date"].astype(str) < PRE_2024_CUTOFF)
        & (raw_df["decided_at"].astype(str) < PRE_2024_CUTOFF)
        & pd.to_numeric(raw_df["r10_wide"], errors="coerce").notna()
        & pd.to_numeric(raw_df["r10_p3_25"], errors="coerce").notna()
    )
    train_df = raw_df.loc[purged_mask].copy()
    train_df = train_df.sort_values("entry_time", kind="mergesort").reset_index(drop=True)

    assert len(train_df) >= 1700, f"Unexpectedly small pre-2024 purged train set: {len(train_df)}"
    assert int(pd.to_numeric(train_df["return_year"]).max()) <= 2023
    assert int(pd.to_numeric(train_df["outcome_known_year_wide"]).max()) <= 2023
    assert int(pd.to_numeric(train_df["outcome_known_year_p3_25"]).max()) <= 2023
    assert str(train_df["resolve_time"].astype(str).max()) < PRE_2024_CUTOFF, (
        f"resolve_time leaked past 2023: {train_df['resolve_time'].max()}"
    )

    # Load pre-2024 sequence retention metadata & OOF sequence factors
    retained_p3_names: list[str] = []
    retained_p4_names: list[str] = []
    if seq_pre2024.is_file() and seq_meta.is_file():
        s_meta = json.loads(seq_meta.read_text(encoding="utf-8"))
        s_df = pd.read_csv(seq_pre2024)
        assert int(pd.to_numeric(s_df["return_year"]).max()) <= 2023
        assert str(s_df["return_date"].astype(str).max()) < PRE_2024_CUTOFF
        seq_cols = list(COMPOSITE_KEY_COLS) + [c for c in s_df.columns if c.startswith("seq_")]
        train_df = train_df.merge(
            s_df[seq_cols],
            on=COMPOSITE_KEY_COLS,
            how="left",
            validate="one_to_one",
        )
        retained_p3_names = [
            str(nm) for nm in s_meta.get("retained_factors_p3", []) if f"{nm}_p3" in train_df.columns
        ]
        retained_p4_names = [
            str(nm) for nm in s_meta.get("retained_factors_p4", []) if f"{nm}_p4" in train_df.columns
        ]

    retained_p3_seq = [f"{nm}_p3" for nm in retained_p3_names]
    retained_p4_seq = [f"{nm}_p4" for nm in retained_p4_names]

    cols_p3 = [c for c in CORE_ORTHOGONAL_ANCHORS if c in train_df.columns] + retained_p3_seq
    cols_p4 = [c for c in CORE_ORTHOGONAL_ANCHORS if c in train_df.columns] + retained_p4_seq
    assert_no_banned_features(cols_p3, "v2_holdout.cols_p3")
    assert_no_banned_features(cols_p4, "v2_holdout.cols_p4")

    # Read frozen pre-2024 hyperparameters (simplex weights & bandit pessimism)
    ens_cfg = json.loads(ens_config.read_text(encoding="utf-8")) if ens_config.is_file() else {}
    bandit_cfg = json.loads(bandit_config.read_text(encoding="utf-8")) if bandit_config.is_file() else {}
    w_p3_sim = _normalize_simplex(ens_cfg.get("simplex_weights_p3"))
    w_p4_sim = _normalize_simplex(ens_cfg.get("simplex_weights_p4"))
    best_lambda_pess = float(bandit_cfg.get("best_lambda_pess", 1.0))

    # Fixed-cost r10 targets & year-balanced ICC weights (NEVER r25!)
    y_p3_tr = (pd.to_numeric(train_df["r10_p3_25"]).to_numpy(dtype=np.float64) > 0.0).astype(int)
    y_p4_tr = (pd.to_numeric(train_df["r10_wide"]).to_numpy(dtype=np.float64) > 0.0).astype(int)
    env_tr = pd.to_numeric(train_df["return_year"]).to_numpy(dtype=int)
    w_p3_tr, sub_p3 = _year_balanced_icc_weights(train_df, "r10_p3_25")
    w_p4_tr, sub_p4 = _year_balanced_icc_weights(train_df, "r10_wide")

    # Fit frozen Stream 3 weekly sequence encoder strictly on <= 2023-12-31
    weekly_seq_encoder: FrozenWeeklySeqEncoder | None = None
    if "seq_weekly_mr_logit_p3" in retained_p3_seq:
        print("[Stage 1] Fitting frozen Stream 3 weekly sequence encoder strictly on <= 2023-12-31 ...")
        weekly_seq_encoder = _fit_frozen_weekly_seq_encoder(train_df, y_p3_tr, data_dir=data_dir)
        print(
            f"[Stage 1] Weekly seq encoder frozen: backend={weekly_seq_encoder.backend_name}, "
            f"lp={weekly_seq_encoder.logit_prior:+.4f}"
        )

    meds_p3 = _fit_medians(train_df, cols_p3)
    meds_p4 = _fit_medians(train_df, cols_p4)
    X_tr_p3 = _impute_with_medians(train_df, cols_p3, meds_p3)
    X_tr_p4 = _impute_with_medians(train_df, cols_p4, meds_p4)

    # Fit frozen Cross-Venn-ABERS calibrators & q25/q50 cutoffs strictly on pre-2024 CPCV OOF
    pc_oof = pd.read_csv(pc_oof_csv)
    assert int(pd.to_numeric(pc_oof["return_year"]).max()) <= 2023
    assert str(pc_oof["return_date"].astype(str).max()) < PRE_2024_CUTOFF
    pc_oof = pc_oof.sort_values("entry_time", kind="mergesort").reset_index(drop=True)

    oof_p3_llr = pd.to_numeric(pc_oof["pc_blend_p3_25_llr"], errors="coerce").to_numpy(dtype=np.float64)
    oof_p4_llr = pd.to_numeric(pc_oof["pc_blend_p4_llr"], errors="coerce").to_numpy(dtype=np.float64)
    oof_y_p3 = pd.to_numeric(pc_oof["y_win_r10_p3_25"], errors="coerce").to_numpy(dtype=int)
    oof_y_p4 = pd.to_numeric(pc_oof["y_win_r10_p4"], errors="coerce").to_numpy(dtype=int)
    oof_sc = pc_oof["struct_tier"].isin(["STD", "A+"]).to_numpy(dtype=bool)

    va_cal_p3 = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.20, monotone_llr=True).fit(oof_p3_llr, oof_y_p3)
    va_cal_p4 = CrossVennAbersCalibrator(n_folds=5, prior_shrink=0.20, monotone_llr=True).fit(oof_p4_llr, oof_y_p4)

    cutoffs = {
        "q25_p4_sc": float(np.quantile(oof_p4_llr[oof_sc], 0.25)),
        "q25_p3_sc": float(np.quantile(oof_p3_llr[oof_sc], 0.25)),
        "q20_p3_sc": float(np.quantile(oof_p3_llr[oof_sc], 0.20)),
        "q50_p3_act": float(np.quantile(oof_p3_llr, 0.50)),
    }
    oof_stats = {
        "oof_p3_llr_mean": float(np.mean(oof_p3_llr)),
        "oof_p3_llr_std": float(np.std(oof_p3_llr, ddof=1)),
        "oof_p4_llr_mean": float(np.mean(oof_p4_llr)),
        "oof_p4_llr_std": float(np.std(oof_p4_llr, ddof=1)),
        "oof_p3_base_rate": float(np.mean(oof_y_p3)),
        "oof_p4_base_rate": float(np.mean(oof_y_p4)),
    }

    # Fit frozen K=4 LCB-Pessimistic Exit Bandit strictly on <= 2023-12-31
    df_b = train_df.merge(
        pc_oof[list(COMPOSITE_KEY_COLS) + ["pc_blend_p3_25_llr"]],
        on=COMPOSITE_KEY_COLS,
        how="inner",
        validate="one_to_one",
    ).sort_values("entry_time", kind="mergesort").reset_index(drop=True)
    months_tr = pd.to_datetime(df_b["entry_time"]).dt.strftime("%Y-%m").to_numpy()
    assert str(np.max(months_tr)) <= "2023-12", f"Bandit month leaked past 2023-12: {np.max(months_tr)}"
    X_b_tr = df_b[list(BANDIT_CONTEXT_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    r10_arms_tr, _, cost_r_15_tr = _build_arm_matrices(df_b)

    bandit = LCBPessimisticExitBandit(
        lambda_pess=best_lambda_pess,
        n_bootstrap=N_BOOTSTRAP_BLOCKS,
        ridge_alpha=60.0,
        seed=9999,
    )
    bandit.fit(
        X_b_tr,
        r10_arms_tr,
        months_tr,
        r_clean_col_names=("r10_wide", "r10_p3_20", "r10_p3_dec_trail_20", "r10_l2_p3_fix_15"),
    )
    X_ood = np.where(np.isfinite(X_b_tr[:25]), X_b_tr[:25], 0.0) + 12.0 * np.nanstd(X_b_tr, axis=0, keepdims=True)
    ood_chk = bandit.predict(X_ood, cost_r_15_tr[:25])
    bandit_ood_rate = float(np.mean(ood_chk["chosen_arm"] == 0))
    assert bandit_ood_rate == 1.0, f"Bandit 12-sigma OOD fallback rate != 100%: {bandit_ood_rate:.4f}"

    active_backends = _get_active_backends(device)
    freeze_meta: dict[str, Any] = {
        "date_fence": PRE_2024_CUTOFF,
        "trained_through_date": str(train_df["return_date"].max()),
        "max_resolve_time": str(train_df["resolve_time"].max()),
        "n_train_rows": int(len(train_df)),
        "n_train_std_aplus": int(train_df["struct_tier"].isin(["STD", "A+"]).sum()),
        "device": str(device),
        "excluded_retrieval_models": list(EXCLUDED_RETRIEVAL_MODELS),
        "active_backends": active_backends,
        "weekly_seq_backend": (weekly_seq_encoder.backend_name if weekly_seq_encoder is not None else None),
        "cols_p3": cols_p3,
        "cols_p4": cols_p4,
        "retained_p3_seq": retained_p3_seq,
        "retained_p4_seq": retained_p4_seq,
        "simplex_weights_p3": {f: round(float(w), 6) for f, w in zip(FAMILY_NAMES, w_p3_sim)},
        "simplex_weights_p4": {f: round(float(w), 6) for f, w in zip(FAMILY_NAMES, w_p4_sim)},
        "cutoffs": {k: round(float(v), 6) for k, v in cutoffs.items()},
        "oof_stats": {k: round(float(v), 6) for k, v in oof_stats.items()},
        "best_lambda_pess": best_lambda_pess,
        "bandit_n_train": int(len(df_b)),
        "bandit_ood_rate_12sigma": round(bandit_ood_rate, 4),
        "n_context_bags": N_CONTEXT_BAGS,
        "max_context_bag_size": MAX_CONTEXT_BAG_SIZE,
        "stage1_runtime_sec": round(time.perf_counter() - t0, 2),
    }

    if verify_dry_run:
        print("[Dry-Run Freeze] Running 5-row smoke inference on 6-family P3_25 & P4 stacks ...")
        sm3 = fit_predict_6_families_fold(
            X_tr_p3, y_p3_tr, w_p3_tr, env_tr, X_tr_p3[:5],
            device=device, seed=2024, subsample=sub_p3, fast_cpu=fast_cpu,
        )
        sm4 = fit_predict_6_families_fold(
            X_tr_p4, y_p4_tr, w_p4_tr, env_tr, X_tr_p4[:5],
            device=device, seed=2074, subsample=sub_p4, fast_cpu=fast_cpu,
        )
        for nm, dct in (("p3", sm3), ("p4", sm4)):
            for fam in FAMILY_NAMES:
                vals = np.asarray(dct[fam], dtype=np.float64)
                if vals.shape != (5,) or not np.all(np.isfinite(vals)):
                    raise AssertionError(f"Smoke inference failed for {nm}:{fam}: {vals}")

        print("[Dry-Run Freeze] Checking causal sector feature parity vs v2_footprint_sector (<= 1e-12) ...")
        panel_pre = _build_daily_close_panel(data_dir=data_dir, pre2024_only=True)
        sec_ref = compute_pre2024_sector_features(train_df, daily_close_panel=panel_pre, data_dir=data_dir)
        sec_new = _compute_causal_sector_features_full(train_df, daily_close_panel=panel_pre)
        max_sec_diff = 0.0
        for col in SECTOR_FEATURE_COLS:
            d = float(np.max(np.abs(sec_ref[col].to_numpy(dtype=float) - sec_new[col].to_numpy(dtype=float))))
            if d > max_sec_diff:
                max_sec_diff = d
        assert max_sec_diff <= 1e-12, f"Sector parity check failed: max_diff={max_sec_diff:.3e}"
        freeze_meta["dry_run_sector_parity_max_diff"] = max_sec_diff
        freeze_meta["dry_run_smoke_ok"] = True

    return FrozenV2PhaseCBundle(
        train_df=train_df,
        cols_p3=cols_p3,
        cols_p4=cols_p4,
        retained_p3_seq=retained_p3_seq,
        retained_p4_seq=retained_p4_seq,
        X_tr_p3=X_tr_p3,
        X_tr_p4=X_tr_p4,
        meds_p3=meds_p3,
        meds_p4=meds_p4,
        y_p3_tr=y_p3_tr,
        y_p4_tr=y_p4_tr,
        w_p3_tr=w_p3_tr,
        w_p4_tr=w_p4_tr,
        sub_p3=sub_p3,
        sub_p4=sub_p4,
        env_tr=env_tr,
        w_p3_sim=w_p3_sim,
        w_p4_sim=w_p4_sim,
        va_cal_p3=va_cal_p3,
        va_cal_p4=va_cal_p4,
        cutoffs=cutoffs,
        oof_stats=oof_stats,
        bandit=bandit,
        best_lambda_pess=best_lambda_pess,
        bandit_ood_rate_12sigma=bandit_ood_rate,
        weekly_seq_encoder=weekly_seq_encoder,
        device=device,
        fast_cpu=fast_cpu,
        active_backends=active_backends,
        freeze_meta=freeze_meta,
    )


# ---------------------------------------------------------------------------
# Stage 2: Strictly Causal `2024-2026` Feature, HTF, Footprint, Sector & Outcome Extraction
# ---------------------------------------------------------------------------


def _select_stratified_positions(df: pd.DataFrame, n_samples: int = 10) -> list[int]:
    if len(df) <= n_samples:
        return list(range(len(df)))
    pos = np.linspace(0, len(df) - 1, n_samples, dtype=int)
    return sorted(set(int(p) for p in pos))


def extract_causal_2024_2026_dataset(
    *,
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, list[Bar]], dict[str, np.ndarray], dict[str, Any]]:
    """Extract all causal 2024-2026 holdout touches, features, simulations, and Stream 3 tensors."""
    t0 = time.perf_counter()
    validate_sector_map_contract(data_dir)
    all_csvs = sorted(Path(data_dir).glob("NSE_*_2hour.csv"))
    if not all_csvs:
        raise FileNotFoundError(f"No NSE_*_2hour.csv files found in {data_dir}")

    print(f"[Stage 2] Building full-history causal breadth/vol/sector panels across {len(all_csvs)} CSVs ...")
    breadth_2h = _build_full_market_breadth(data_dir)
    htf_breadth = _build_full_htf_market_breadth(data_dir)
    vol_regime = _build_full_nifty_vol_regime(data_dir)
    daily_panel = _build_daily_close_panel(data_dir, pre2024_only=False)

    model = load_frozen_model()
    bar_cache: dict[str, list[Bar]] = {}
    datr_cache: dict[str, np.ndarray] = {}

    # First pass: load bars & build weekly cross-sectional median map
    syms_all: list[str] = []
    for csv_p in all_csvs:
        sym = _symbol_from_csv_path(csv_p)
        bars = list(load_bars(str(csv_p)))
        if len(bars) > 20:
            bar_cache[sym] = bars
            syms_all.append(sym)
    nifty_w_full = _build_weekly_nifty_map(
        syms_all,
        data_dir=data_dir,
        pre2024_only=False,
        bar_cache=bar_cache,
    )

    touch_stub_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    holdout_s3_list: list[np.ndarray] = []

    print(f"[Stage 2] Running causal zone discovery & feature extraction on 2024-2026 ({len(syms_all)} symbols) ...")
    for sym in sorted(syms_all):
        clear_upstream_id_caches()
        clear_htf_caches()
        bars = bar_cache[sym]
        atr2h = compute_causal_atr2h_series(bars)
        datr = compute_causal_datr_series(bars, atr2h)
        datr_cache[sym] = datr
        prior_ema_map = compute_prior_day_daily_ema_map(bars)

        d_keys, all_comp_d = _build_full_symbol_completed_htf(bars, "daily")
        w_keys, all_comp_w = _build_full_symbol_completed_htf(bars, "weekly")
        raw_d = _detect_raw_htf_candidates(all_comp_d, "daily", annotate_broken_idx=True)
        raw_w = _detect_raw_htf_candidates(all_comp_w, "weekly", annotate_broken_idx=True)

        higher = HigherBook()
        higher.run_model(sym, bars)
        try:
            scored = accepted_zones(score_zones(bars, model))
            for item in scored:
                zone = item.zone
                zs = int(zone.start)
                ze = int(zone.end)
                if zs < 0 or ze <= zs or ze >= len(bars):
                    continue
                clock = known_clock(bars[ze])
                if clock is None or not higher.allows_decision(clock):
                    continue
                decided_at = clock.strftime("%Y-%m-%d %H:%M:%S")
                decided_year = int(clock.year)
                pat = str(zone.pattern).strip().upper()
                lom = str(zone.leg_out_mode).strip().upper()
                p_acc = float(item.probability)

                birth_anc = zone_structural_anchors(
                    bars=bars,
                    zone_start=zs,
                    zone_end=ze,
                    pattern=pat,
                    leg_out_mode=lom,
                    p_accept=p_acc,
                    atr2h=atr2h,
                    datr_arr=datr,
                )
                appr_info = find_approach_bar(
                    bars=bars,
                    zone_end=ze,
                    top_entry=float(birth_anc["top_entry"]),
                    target_anchor=float(birth_anc["target_anchor"]),
                    birth_datr=float(birth_anc["birth_datr"]),
                    max_age_bars=MAX_AGE_BARS,
                )
                t_appr = int(appr_info["t_appr"])
                if t_appr < ze or t_appr >= len(bars):
                    continue

                appr_feats = extract_approach_features(
                    bars=bars,
                    zone_start=zs,
                    zone_end=ze,
                    t_appr=t_appr,
                    pattern=pat,
                    leg_out_mode=lom,
                    p_accept=p_acc,
                    prior_near_misses=int(appr_info["prior_near_misses"]),
                    htf_breadth_map=htf_breadth,
                    vol_regime_map=vol_regime,
                    atr2h_series=atr2h,
                    datr_series=datr,
                    prior_day_ema_map=prior_ema_map,
                )
                em, k_snap = select_struct_adaptive_mode_and_k(appr_feats)
                plan = build_candidate_plan(
                    anchors=birth_anc,
                    entry_mode=em,
                    stop_k_atr=k_snap,
                    appr_atr2h=float(appr_feats["appr_atr2h"]),
                    appr_datr=float(appr_feats["appr_datr"]),
                )
                sim_plan = simulate_causal_plan(
                    bars=bars,
                    zone_end=ze,
                    t_appr=t_appr,
                    entry=float(plan["entry"]),
                    stop=float(plan["stop"]),
                    target=float(plan["target"]),
                    birth_datr=float(birth_anc["birth_datr"]),
                    entry_leg2=float(plan["entry_leg2"]),
                    max_age_bars=MAX_AGE_BARS,
                    target_runner=float(plan["target_runner"]),
                )
                if int(sim_plan["filled"]) != 1:
                    continue

                fill_idx = int(sim_plan["fill_index"])
                if fill_idx <= ze or fill_idx >= len(bars):
                    continue
                fb = bars[fill_idx]
                fb_date = str(fb.date)
                if fb_date < HOLDOUT_WARMUP_DATE:
                    continue

                fb_clk_obj = known_clock(fb)
                if fb_clk_obj is not None:
                    return_close = fb_clk_obj.strftime("%Y-%m-%d %H:%M:%S")
                    return_year = int(fb_clk_obj.year)
                else:
                    return_close = f"{fb.date} {fb.time}"
                    return_year = int(fb_date[:4])

                touch_stub_rows.append(
                    {
                        "symbol": sym,
                        "decided_at": decided_at,
                        "zone_start": zs,
                        "zone_end": ze,
                        "fill_index": fill_idx,
                        "return_date": fb_date,
                        "return_close": return_close,
                        "return_year": return_year,
                    }
                )
                if return_year < 2024:
                    continue

                birth_extra = compute_causal_birth_extra_features(
                    bars=bars,
                    zone_start=zs,
                    zone_end=ze,
                    clock=clock,
                )
                clear_upstream_id_caches()
                try:
                    ret_feats = extract_causal_return_features(
                        bars=bars[: fill_idx + 1],
                        zone_start=zs,
                        zone_end=ze,
                        fill_at=fill_idx,
                        entry=float(plan["eff_entry"]),
                        stop=float(plan["stop"]),
                        target=float(plan["target"]),
                        breadth_2h=breadth_2h,
                        htf_breadth=htf_breadth,
                        vol_regime=vol_regime,
                        atr2h_series=atr2h[: fill_idx + 1],
                        target_runner=float(plan["target_runner"]),
                        prior_day_ema_map=prior_ema_map,
                    )
                finally:
                    clear_upstream_id_caches()

                same_bar = int(sim_plan["same_bar"])
                close_le_stop = int(sim_plan["close_le_stop"])
                fill_datr = float(datr[fill_idx])
                true_zone_low = float(birth_anc["true_zone_low"])
                uoc_high = float(birth_anc["uoc_high"])
                touch_atr2h = float(atr2h[fill_idx])

                rec: dict[str, Any] = {
                    "symbol": sym,
                    "decided_at": decided_at,
                    "zone_start": zs,
                    "zone_end": ze,
                    "decided_year": decided_year,
                    "pattern": pat,
                    "leg_out_mode": lom,
                    "t_appr": t_appr,
                    "appr_date": str(bars[t_appr].date),
                    "return_year": return_year,
                    "return_close": return_close,
                    "return_date": fb_date,
                    "fill_index": fill_idx,
                    "same_bar": same_bar,
                    "close_le_stop": close_le_stop,
                    "true_zone_low": true_zone_low,
                    "uoc_high": uoc_high,
                    "uoc_body_hi": float(birth_anc["uoc_body_hi"]),
                    "uoc_low": float(birth_anc["uoc_low"]),
                    "fill_datr": fill_datr,
                    "birth_datr": float(birth_anc["birth_datr"]),
                    "a5r_entry": float(plan["entry"]),
                    "a5r_eff_entry": float(plan["eff_entry"]),
                    "a5r_stop": float(plan["stop"]),
                    "a5r_target": float(plan["target"]),
                    "a5r_target_runner": float(plan["target_runner"]),
                }

                ret_key_set = set(ret_feats.keys())
                for col in CARRY_APPROACH_NON_A5R_COLS:
                    if col in ret_key_set:
                        continue
                    if col in appr_feats:
                        rec[col] = _num(appr_feats[col])
                    elif col in birth_extra:
                        rec[col] = _num(birth_extra[col])
                    else:
                        rec[col] = float("nan")
                for col, val in birth_extra.items():
                    if col not in ret_key_set:
                        rec[col] = _num(val)
                for col in EXTRA_APPROACH_CONTEXT_COLS:
                    if col in appr_feats and col not in ret_key_set and col not in rec:
                        rec[col] = _num(appr_feats[col])
                for k, v in ret_feats.items():
                    if k != "close_le_stop":
                        rec[str(k)] = _num(v)
                rec["same_bar"] = same_bar
                rec["close_le_stop"] = close_le_stop

                # Full Decoupled & Mode L2 Simulation Matrix
                if same_bar == 0 and close_le_stop == 0:
                    sim_cols = _run_clean_touch_simulation_matrix(
                        bars=bars,
                        fill_idx=fill_idx,
                        uoc_high=uoc_high,
                        a5r_stop=float(plan["stop"]),
                        true_zone_low=true_zone_low,
                        fill_datr=fill_datr,
                    )
                else:
                    sim_cols = _blocked_simulation_matrix_columns(ref_year=return_year)
                rec.update(sim_cols)

                # 46 HTF Lifecycle Features (batched completed prefix strictly < fill_date / current_monday)
                touch_clk = _safe_bar_clock(fb)
                fill_monday = _period_key("weekly", fb_date)
                m_d = bisect_left(d_keys, fb_date)
                m_w = bisect_left(w_keys, fill_monday)
                active_d_dem, active_d_sup = _active_zones_at_cutoff(raw_d, all_comp_d, m_d, MAX_HTF_AGE_DAILY)
                active_w_dem, active_w_sup = _active_zones_at_cutoff(raw_w, all_comp_w, m_w, MAX_HTF_AGE_WEEKLY)
                ltf_lo = min(true_zone_low, uoc_high)
                ltf_hi = max(true_zone_low, uoc_high)
                a_d = _resolve_scale_safe_atr(all_comp_d, m_d, fill_datr, 1.0, ltf_lo, ltf_hi, float(fb.close))
                a_w = _resolve_scale_safe_atr(all_comp_w, m_w, fill_datr, math.sqrt(5.0), ltf_lo, ltf_hi, float(fb.close))
                a_d_fill = fill_datr if (math.isfinite(fill_datr) and fill_datr > 0.0) else a_d
                v_d_ref = _resolve_completed_avg_vol(all_comp_d, m_d)
                today_rev: list[Bar] = []
                k_t = fill_idx
                while k_t >= 0 and bars[k_t].date == fb_date:
                    bk = bars[k_t]
                    kc = known_clock(bk)
                    if kc is not None and kc <= touch_clk:
                        today_rev.append(bk)
                    k_t -= 1
                htf_feats = _assemble_htf_feature_dict(
                    active_d_demand=active_d_dem,
                    active_d_supply=active_d_sup,
                    active_w_demand=active_w_dem,
                    active_w_supply=active_w_sup,
                    a_d=a_d,
                    a_w=a_w,
                    a_d_fill=a_d_fill,
                    v_d_ref=v_d_ref,
                    ltf_lo=ltf_lo,
                    ltf_hi=ltf_hi,
                    p_now=float(fb.close),
                    l_2h=float(fb.low),
                    clock=touch_clk,
                    today_bars=list(reversed(today_rev)),
                )
                rec.update(htf_feats)

                # 14 Signed Footprint & 10-Bucket VPIN Features (strictly bars[:fill_idx + 1])
                fp_feats = extract_footprint_features(
                    bars=bars[: fill_idx + 1],
                    zone_start=zs,
                    zone_end=ze,
                    fill_idx=fill_idx,
                    true_zone_low=true_zone_low,
                    uoc_high=uoc_high,
                    fill_datr=fill_datr,
                    touch_atr2h=touch_atr2h,
                )
                rec.update(fp_feats)

                # Stream 3 Weekly Tensor `(11, 53)` strictly causal at fill_idx
                s3_row = _extract_htf_stream_tensor_fast(
                    bars,
                    fill_idx,
                    all_comp_w,
                    w_keys,
                    "weekly",
                    STREAM_3_WEEKLY_COMP,
                    uoc_high,
                    nifty_w_full,
                )
                holdout_rows.append(rec)
                holdout_s3_list.append(s3_row)
        finally:
            higher.close_stock()
            clear_upstream_id_caches()
            clear_htf_caches()

    holdout_df = pd.DataFrame(holdout_rows)
    s3_ho = np.stack(holdout_s3_list, axis=0) if holdout_s3_list else np.zeros((0, HTF_CHANNELS, STREAM_3_WEEKLY_LEN), dtype=np.float32)
    stub_df = pd.DataFrame(touch_stub_rows)
    _assert_unique_keys(holdout_df, "holdout_df_raw")
    _assert_unique_keys(stub_df, "stub_df")
    assert len(holdout_df) > 0, "Zero 2024-2026 holdout rows extracted!"
    assert int(pd.to_numeric(holdout_df["return_year"]).min()) >= 2024

    # Mandatory 10-row stratified HTF prefix-slice parity check (<= 1e-12)
    parity_pos = _select_stratified_positions(holdout_df, 10)
    max_htf_parity = 0.0
    for pos in parity_pos:
        r = holdout_df.iloc[pos]
        sym = str(r["symbol"]).upper()
        fi = int(r["fill_index"])
        b_list = bar_cache[sym]
        single_htf = extract_htf_zone_features(
            b_list[: fi + 1],
            fi,
            float(r["true_zone_low"]),
            float(r["uoc_high"]),
            float(r["fill_datr"]),
            symbol=sym,
            use_cache=False,
        )
        for col in HTF_FEATURE_COLS:
            d = abs(float(r[col]) - float(single_htf[col]))
            if d > max_htf_parity:
                max_htf_parity = d
            if d > 1e-12:
                raise AssertionError(
                    f"Holdout HTF prefix parity failed on {sym}[{fi}].{col}: diff={d:.3e}"
                )

    # Compute causal sector features on 2023-12-25..2026 stubs, then attach to >= 2024 rows
    sec_stub = _compute_causal_sector_features_full(stub_df, daily_panel, bars_by_symbol=bar_cache)
    sec_attach = pd.concat([stub_df[COMPOSITE_KEY_COLS], sec_stub[["sector", *SECTOR_FEATURE_COLS]]], axis=1)
    holdout_df = holdout_df.merge(sec_attach, on=COMPOSITE_KEY_COLS, how="left", validate="one_to_one")
    assert int(holdout_df[SECTOR_FEATURE_COLS].isna().sum().sum()) == 0

    # Left-join read-only Stage-1 trap veto `a5r_skip_pred` from frozen holdout table
    a5r_ho_path = JOB2_DIR / "a5r_holdout_scores.csv"
    if a5r_ho_path.is_file():
        a5r_ho = pd.read_csv(a5r_ho_path, usecols=[*COMPOSITE_KEY_COLS, "a5r_skip_pred"])
        a5r_ho["symbol"] = a5r_ho["symbol"].astype(str).str.strip().str.upper()
        a5r_ho["decided_at"] = a5r_ho["decided_at"].astype(str)
        a5r_ho["zone_start"] = pd.to_numeric(a5r_ho["zone_start"], errors="coerce").astype(int)
        a5r_ho["zone_end"] = pd.to_numeric(a5r_ho["zone_end"], errors="coerce").astype(int)
        _assert_unique_keys(a5r_ho, "a5r_holdout_scores.csv")
        holdout_df = holdout_df.merge(a5r_ho, on=COMPOSITE_KEY_COLS, how="left", validate="one_to_one")
        holdout_df["a5r_skip_pred"] = pd.to_numeric(holdout_df["a5r_skip_pred"], errors="coerce").fillna(0).astype(int)
    else:
        holdout_df["a5r_skip_pred"] = 0

    holdout_df = _attach_actionable_and_struct_tiers(holdout_df)

    # Left-join read-only Run #6 cohort benchmark markers (NEVER passed to ML!)
    ev_ho_path = JOB2_DIR / "exit_v2_holdout_scores.csv"
    parity_n = 0
    parity_max_diff = float("nan")
    if ev_ho_path.is_file():
        ev_ho = pd.read_csv(
            ev_ho_path,
            usecols=[*COMPOSITE_KEY_COLS, "cb_taken", "cb_tier", "swing_p4_net_r_25bps"],
        )
        ev_ho["symbol"] = ev_ho["symbol"].astype(str).str.strip().str.upper()
        ev_ho["decided_at"] = ev_ho["decided_at"].astype(str)
        ev_ho["zone_start"] = pd.to_numeric(ev_ho["zone_start"], errors="coerce").astype(int)
        ev_ho["zone_end"] = pd.to_numeric(ev_ho["zone_end"], errors="coerce").astype(int)
        _assert_unique_keys(ev_ho, "exit_v2_holdout_scores.csv")
        ev_ho = ev_ho.rename(
            columns={
                "cb_taken": "bench_run6_cb_taken",
                "cb_tier": "bench_run6_cb_tier",
                "swing_p4_net_r_25bps": "bench_run6_p4_r25",
            }
        )
        ev_ho["in_bench_run6_cohort"] = 1
        holdout_df = holdout_df.merge(ev_ho, on=COMPOSITE_KEY_COLS, how="left", validate="one_to_one")
        holdout_df["in_bench_run6_cohort"] = holdout_df["in_bench_run6_cohort"].fillna(0).astype(int)
        holdout_df["bench_run6_cb_taken"] = pd.to_numeric(holdout_df["bench_run6_cb_taken"], errors="coerce").fillna(0).astype(int)

        pm = (
            (holdout_df["in_bench_run6_cohort"] == 1)
            & pd.to_numeric(holdout_df["r25_wide"], errors="coerce").notna()
            & pd.to_numeric(holdout_df["bench_run6_p4_r25"], errors="coerce").notna()
        )
        parity_n = int(pm.sum())
        if parity_n > 0:
            diffs = np.abs(
                pd.to_numeric(holdout_df.loc[pm, "r25_wide"]).to_numpy(dtype=float)
                - pd.to_numeric(holdout_df.loc[pm, "bench_run6_p4_r25"]).to_numpy(dtype=float)
            )
            parity_max_diff = float(np.max(diffs))
            assert parity_max_diff <= 1e-10, (
                f"Holdout Run #6 simulator parity breach: max_diff={parity_max_diff:.3e}"
            )
    else:
        holdout_df["in_bench_run6_cohort"] = 0
        holdout_df["bench_run6_cb_taken"] = 0
        holdout_df["bench_run6_cb_tier"] = ""
        holdout_df["bench_run6_p4_r25"] = float("nan")

    # Sort holdout_df and s3_ho in exact matching chronological order
    order = np.argsort(pd.to_datetime(holdout_df["return_close"]).to_numpy(dtype="datetime64[ns]"), kind="mergesort")
    holdout_df = holdout_df.iloc[order].reset_index(drop=True)
    s3_ho = s3_ho[order]
    assert int(pd.to_numeric(holdout_df["return_year"]).min()) >= 2024

    diag = {
        "n_total_holdout_filled": int(len(holdout_df)),
        "n_actionable_l1": int((holdout_df["is_actionable_l1"] == 1).sum()),
        "n_std_aplus": int(holdout_df["struct_tier"].isin(["STD", "A+"]).sum()),
        "n_in_bench_cohort": int((holdout_df["in_bench_run6_cohort"] == 1).sum()),
        "htf_prefix_parity_max_diff": max_htf_parity,
        "htf_prefix_parity_rows": len(parity_pos),
        "run6_sim_parity_n": parity_n,
        "run6_sim_parity_max_diff": parity_max_diff,
        "stage2_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[Stage 2] Extracted {diag}")
    return holdout_df, s3_ho, bar_cache, datr_cache, diag


# ---------------------------------------------------------------------------
# Stage 3: Single-Shot Locked Scorecard & Reporting
# ---------------------------------------------------------------------------


def _eval_policy_stats(
    df: pd.DataFrame,
    mask: np.ndarray,
    r25_col: str,
    r10_col: str,
    *,
    cap_mode: str = "sector",
) -> dict[str, Any]:
    sub = df.loc[mask].copy()
    sub = sub[np.isfinite(pd.to_numeric(sub[r25_col], errors="coerce"))].reset_index(drop=True)
    if len(sub) == 0:
        return {"n": 0, "grn": 0.0, "exp25": 0.0, "exp10": 0.0, "tot25": 0.0, "pf": 0.0, "dd": 0.0, "pos_yrs": 0, "tot_yrs": 3, "yr_map": {}}
    if cap_mode == "sector":
        cap = simulate_sector_capped_concurrency(sub, return_col=r25_col, start_col="entry_time", end_col="resolve_time", max_open=8)
        acc = cap["accepted_indices"]
    elif cap_mode == "max8":
        cap = simulate_capped_concurrency(sub, return_col=r25_col, start_col="entry_time", end_col="resolve_time", max_open=8)
        acc = cap["accepted_indices"]
    else:
        acc = list(range(len(sub)))
    acc_df = sub.iloc[acc].copy()
    r25 = pd.to_numeric(acc_df[r25_col], errors="coerce").to_numpy(dtype=float)
    r10 = pd.to_numeric(acc_df[r10_col], errors="coerce").to_numpy(dtype=float)
    st = compute_portfolio_stats(r25)
    yr_map: dict[int, dict[str, float]] = {}
    pos_yrs = 0
    for yr in HOLDOUT_YEARS:
        ym = (pd.to_numeric(acc_df["return_year"], errors="coerce") == yr).to_numpy()
        if int(ym.sum()) == 0:
            yr_map[yr] = {"n": 0, "grn": 0.0, "exp25": 0.0, "exp10": 0.0, "tot25": 0.0, "pf": 0.0}
            continue
        ry25 = r25[ym]
        ry10 = r10[ym]
        sy = compute_portfolio_stats(ry25)
        if float(sy["mean_r"]) > 0.0:
            pos_yrs += 1
        yr_map[yr] = {
            "n": int(sy["n"]),
            "grn": float(sy["green_pct"]),
            "exp25": float(sy["mean_r"]),
            "exp10": float(np.nanmean(ry10)),
            "tot25": float(sy["total_r"]),
            "pf": float(sy["pf"]),
        }
    return {
        "n": int(st["n"]),
        "grn": float(st["green_pct"]),
        "exp25": float(st["mean_r"]),
        "exp10": float(np.nanmean(r10)) if len(r10) else 0.0,
        "tot25": float(st["total_r"]),
        "pf": float(st["pf"]),
        "dd": float(st["max_dd"]),
        "pos_yrs": int(pos_yrs),
        "tot_yrs": len(HOLDOUT_YEARS),
        "yr_map": yr_map,
    }


def _fmt_policy_row(label: str, st: Mapping[str, Any]) -> str:
    return (
        f"  {label:<32} {int(st['n']):4d}  {float(st['grn']):5.1f}%  "
        f"{float(st['exp25']):+8.4f}R  {float(st['exp10']):+8.4f}R  "
        f"{float(st['tot25']):+7.2f}R  {float(st['pf']):6.3f}  "
        f"{float(st['dd']):5.2f}R  {int(st['pos_yrs'])}/{int(st['tot_yrs'])}"
    )


def evaluate_single_shot_holdout(
    bundle: FrozenV2PhaseCBundle,
    holdout_df: pd.DataFrame,
    s3_ho: np.ndarray,
    bar_cache: dict[str, list[Bar]],
    datr_cache: dict[str, np.ndarray],
    stage2_diag: dict[str, Any],
    *,
    data_dir: Path = DATA_DIR,
    scores_out: Path = DEFAULT_SCORES_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    freeze_meta_out: Path = DEFAULT_FREEZE_META_OUT,
) -> dict[str, Any]:
    """Perform ONE single-shot locked holdout evaluation on `2024-2026` (ZERO retuning)."""
    t0 = time.perf_counter()

    act_mask = (
        (pd.to_numeric(holdout_df["is_actionable_l1"], errors="coerce") == 1)
        & pd.to_numeric(holdout_df["r10_wide"], errors="coerce").notna()
        & pd.to_numeric(holdout_df["r10_p3_25"], errors="coerce").notna()
    ).to_numpy(dtype=bool)
    df = holdout_df.loc[act_mask].copy().reset_index(drop=True)
    s3_act = s3_ho[act_mask]
    order = np.argsort(pd.to_datetime(df["entry_time"]).to_numpy(dtype="datetime64[ns]"), kind="mergesort")
    df = df.iloc[order].reset_index(drop=True)
    s3_act = s3_act[order]
    assert int(pd.to_numeric(df["return_year"]).min()) >= 2024

    # 1. Frozen weekly sequence factor on holdout
    if bundle.weekly_seq_encoder is not None:
        df["seq_weekly_mr_logit_p3"] = bundle.weekly_seq_encoder.transform_llr(s3_act)

    # 2. Impute strictly using pre-2024 medians & run single-shot 6-family inference
    X_ho_p3 = _impute_with_medians(df, bundle.cols_p3, bundle.meds_p3)
    X_ho_p4 = _impute_with_medians(df, bundle.cols_p4, bundle.meds_p4)

    print(
        f"[Stage 3] Single-shot scoring {len(df):,} actionable 2024-2026 rows "
        f"(train={len(bundle.train_df):,}, device={bundle.device}) ..."
    )
    pred3 = fit_predict_6_families_fold(
        bundle.X_tr_p3,
        bundle.y_p3_tr,
        bundle.w_p3_tr,
        bundle.env_tr,
        X_ho_p3,
        device=bundle.device,
        seed=2024,
        subsample=bundle.sub_p3,
        fast_cpu=bundle.fast_cpu,
    )
    pred4 = fit_predict_6_families_fold(
        bundle.X_tr_p4,
        bundle.y_p4_tr,
        bundle.w_p4_tr,
        bundle.env_tr,
        X_ho_p4,
        device=bundle.device,
        seed=2074,
        subsample=bundle.sub_p4,
        fast_cpu=bundle.fast_cpu,
    )

    m3 = np.column_stack([pred3[f] for f in FAMILY_NAMES])
    m4 = np.column_stack([pred4[f] for f in FAMILY_NAMES])
    blend_p3_llr = m3 @ bundle.w_p3_sim
    blend_p4_llr = m4 @ bundle.w_p4_sim

    va3 = bundle.va_cal_p3.predict_bounds(blend_p3_llr)
    va4 = bundle.va_cal_p4.predict_bounds(blend_p4_llr)

    # 3. Apply frozen pre-2024 cutoffs (ZERO retuning!)
    sc_mask = df["struct_tier"].isin(["STD", "A+"]).to_numpy(dtype=bool)
    in_bench = (pd.to_numeric(df["in_bench_run6_cohort"], errors="coerce") == 1).to_numpy(dtype=bool)
    bench_taken = (pd.to_numeric(df["bench_run6_cb_taken"], errors="coerce") == 1).to_numpy(dtype=bool)

    sel_p4_dec25_sc_q25 = sc_mask & (blend_p4_llr >= bundle.cutoffs["q25_p4_sc"])
    sel_p3_25_sc_q25 = sc_mask & (blend_p3_llr >= bundle.cutoffs["q25_p3_sc"])
    sel_p3_25_act_q50 = blend_p3_llr >= bundle.cutoffs["q50_p3_act"]

    # 4. Route K=4 exits via frozen LCB-Pessimistic Exit Bandit
    df["pc_blend_p3_25_llr"] = blend_p3_llr
    X_b_ho = df[list(BANDIT_CONTEXT_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    r10_arms_ho, r25_arms_ho, cost_r_15_ho = _build_arm_matrices(df)
    b_pred = bundle.bandit.predict(X_b_ho, cost_r_15_ho)
    chosen = b_pred["chosen_arm"]
    idx_all = np.arange(len(df))
    df["chosen_arm"] = chosen
    df["chosen_arm_name"] = [ARM_NAMES[int(a)] for a in chosen]
    df["bandit_d_mahal"] = b_pred["d_mahal"]
    df["bandit_ood_fallback"] = b_pred["ood_fallback"].astype(int)
    df["bandit_a3_blocked"] = b_pred["a3_blocked"].astype(int)
    df["bandit_r25"] = r25_arms_ho[idx_all, chosen]
    df["bandit_r10"] = r10_arms_ho[idx_all, chosen]

    # Attach predictions & policy flags
    for f in FAMILY_NAMES:
        df[f"pc_p3_{f}"] = pred3[f]
        df[f"pc_p4_{f}"] = pred4[f]
    df["pc_blend_p3_25_llr"] = blend_p3_llr
    df["pc_blend_p4_llr"] = blend_p4_llr
    df["pc_p3_25_cal"] = va3["p_cal"]
    df["pc_p3_25_p0"] = va3["p0"]
    df["pc_p3_25_p1"] = va3["p1"]
    df["pc_p4_cal"] = va4["p_cal"]
    df["pc_p4_p0"] = va4["p0"]
    df["pc_p4_p1"] = va4["p1"]
    df["sel_p4_dec25_sc_q25"] = sel_p4_dec25_sc_q25.astype(int)
    df["sel_p3_25_sc_q25"] = sel_p3_25_sc_q25.astype(int)
    df["sel_p3_25_act_q50"] = sel_p3_25_act_q50.astype(int)

    # Save v2_holdout_scores.csv
    save_cols = [
        *COMPOSITE_KEY_COLS,
        "return_date", "return_year", "entry_time", "resolve_time",
        "struct_tier", "sector", "in_bench_run6_cohort", "bench_run6_cb_taken",
        "bench_run6_cb_tier", "sec_weak_regime_flag",
        "r10_wide", "r25_wide", "r10_p4_dec_25", "r25_p4_dec_25",
        "r10_p3_25", "r25_p3_25", "r10_p3_20", "r25_p3_20",
        *(["seq_weekly_mr_logit_p3"] if "seq_weekly_mr_logit_p3" in df.columns else []),
        *(f"pc_p3_{f}" for f in FAMILY_NAMES),
        *(f"pc_p4_{f}" for f in FAMILY_NAMES),
        "pc_blend_p3_25_llr", "pc_blend_p4_llr",
        "pc_p3_25_cal", "pc_p3_25_p0", "pc_p3_25_p1",
        "pc_p4_cal", "pc_p4_p0", "pc_p4_p1",
        "sel_p4_dec25_sc_q25", "sel_p3_25_sc_q25", "sel_p3_25_act_q50",
        "chosen_arm", "chosen_arm_name", "bandit_d_mahal", "bandit_ood_fallback",
        "bandit_a3_blocked", "bandit_r25", "bandit_r10",
    ]
    df[save_cols].to_csv(scores_out, index=False)

    # 5. Compute Full Portfolio Comparisons (Full V2 Universe + Matched Run #6 Cohort)
    st_r6_recomp = _eval_policy_stats(df, bench_taken, "r25_wide", "r10_wide", cap_mode="none")
    st_r6_max8 = _eval_policy_stats(df, bench_taken, "r25_wide", "r10_wide", cap_mode="max8")

    full_unc = [
        ("Run #6 Rule (Full V2, Uncap)", _eval_policy_stats(df, sc_mask, "r25_wide", "r10_wide", cap_mode="none")),
        ("pc_p4_dec25_sc_q25 (Uncap)", _eval_policy_stats(df, sel_p4_dec25_sc_q25, "r25_p4_dec_25", "r10_p4_dec_25", cap_mode="none")),
        ("pc_p3_25_sc_q25 (Uncap)", _eval_policy_stats(df, sel_p3_25_sc_q25, "r25_p3_25", "r10_p3_25", cap_mode="none")),
        ("pc_p3_25_act_q50 (Uncap)", _eval_policy_stats(df, sel_p3_25_act_q50, "r25_p3_25", "r10_p3_25", cap_mode="none")),
        ("K=4 LCB Bandit SC (Uncap)", _eval_policy_stats(df, sc_mask, "bandit_r25", "bandit_r10", cap_mode="none")),
    ]
    full_cap = [
        ("Run #6 Rule (Full V2, SecCap)", _eval_policy_stats(df, sc_mask, "r25_wide", "r10_wide", cap_mode="sector")),
        ("pc_p4_dec25_sc_q25 (SecCap)", _eval_policy_stats(df, sel_p4_dec25_sc_q25, "r25_p4_dec_25", "r10_p4_dec_25", cap_mode="sector")),
        ("pc_p3_25_sc_q25 (SecCap)", _eval_policy_stats(df, sel_p3_25_sc_q25, "r25_p3_25", "r10_p3_25", cap_mode="sector")),
        ("pc_p3_25_act_q50 (SecCap)", _eval_policy_stats(df, sel_p3_25_act_q50, "r25_p3_25", "r10_p3_25", cap_mode="sector")),
        ("K=4 LCB Bandit SC (SecCap)", _eval_policy_stats(df, sc_mask, "bandit_r25", "bandit_r10", cap_mode="sector")),
    ]
    matched_cap = [
        ("Run #6 Recomp (Cohort, Uncap)", st_r6_recomp),
        ("Run #6 Recomp (Cohort, Max-8)", st_r6_max8),
        ("pc_p4_dec25_sc_q25 (Cohort)", _eval_policy_stats(df, in_bench & sel_p4_dec25_sc_q25, "r25_p4_dec_25", "r10_p4_dec_25", cap_mode="sector")),
        ("pc_p3_25_sc_q25 (Cohort)", _eval_policy_stats(df, in_bench & sel_p3_25_sc_q25, "r25_p3_25", "r10_p3_25", cap_mode="sector")),
        ("pc_p3_25_act_q50 (Cohort)", _eval_policy_stats(df, in_bench & sel_p3_25_act_q50, "r25_p3_25", "r10_p3_25", cap_mode="sector")),
        ("K=4 LCB Bandit SC (Cohort)", _eval_policy_stats(df, in_bench & sc_mask, "bandit_r25", "bandit_r10", cap_mode="sector")),
    ]

    # 6. 5x Same-Day Random NIFTY-100 Stock Excess Alpha
    def _rand_bench(mask: np.ndarray, r25_col: str, strategy: str, sl_k: float) -> dict[str, Any]:
        sub = df.loc[mask, ["symbol", "return_date", r25_col]].copy()
        sub = sub[np.isfinite(pd.to_numeric(sub[r25_col], errors="coerce"))].reset_index(drop=True)
        if len(sub) == 0:
            return {"excess_net_r": 0.0, "bench_mean_r": 0.0, "n_zone": 0}
        return compute_same_day_random_stock_benchmark(
            trades_df=sub,
            zone_return_col=r25_col,
            strategy=strategy,
            sl_datr_k=sl_k,
            n_draws=5,
            seed=RANDOM_SEED_BENCH,
            data_dir=data_dir,
            bar_cache=bar_cache,
            datr_cache=datr_cache,
        )

    print("[Stage 3] Computing 5x same-day random NIFTY-100 stock excess alpha ...")
    rb_r6 = _rand_bench(bench_taken, "r25_wide", "p4_swing", 2.5)
    rb_p4 = _rand_bench(sel_p4_dec25_sc_q25, "r25_p4_dec_25", "p4_swing", 2.5)
    rb_p3 = _rand_bench(sel_p3_25_sc_q25, "r25_p3_25", "p3_runner", 2.5)

    # 7. Mandatory ML Scorecards (Pooled + Per-Year + Per-Tier)
    y_p3_ho = (pd.to_numeric(df["r10_p3_25"]).to_numpy(dtype=np.float64) > 0.0).astype(int)
    y_p4_ho = (pd.to_numeric(df["r10_wide"]).to_numpy(dtype=np.float64) > 0.0).astype(int)
    r25_p3_ho = pd.to_numeric(df["r25_p3_25"]).to_numpy(dtype=np.float64)
    r10_p3_ho = pd.to_numeric(df["r10_p3_25"]).to_numpy(dtype=np.float64)
    r25_p4_ho = pd.to_numeric(df["r25_wide"]).to_numpy(dtype=np.float64)
    r10_p4_ho = pd.to_numeric(df["r10_wide"]).to_numpy(dtype=np.float64)
    years_ho = pd.to_numeric(df["return_year"]).to_numpy(dtype=int)

    sc_p3 = compute_full_ml_scorecard(
        y_p3_ho, va3["p_cal"], thr=0.50, net_r_25bps=r25_p3_ho, net_r_010r=r10_p3_ho,
        entry_time=df["entry_time"], resolve_time=df["resolve_time"], years=years_ho,
    )
    sc_p4 = compute_full_ml_scorecard(
        y_p4_ho, va4["p_cal"], thr=0.50, net_r_25bps=r25_p4_ho, net_r_010r=r10_p4_ho,
        entry_time=df["entry_time"], resolve_time=df["resolve_time"], years=years_ho,
    )

    arm_mix_sc = {ARM_NAMES[a]: int(np.sum(chosen[sc_mask] == a)) for a in range(4)}
    ood_rate_sc = float(np.mean(b_pred["ood_fallback"][sc_mask])) if np.any(sc_mask) else 0.0
    a3_blk_rate_sc = float(np.mean(b_pred["a3_blocked"][sc_mask])) if np.any(sc_mask) else 0.0

    # Assemble Report
    lines: list[str] = [
        "=" * 114,
        "V2 SINGLE-SHOT LOCKED 2024-2026 HOLDOUT REPORT (FROZEN STRICTLY <= 2023-12-31, ZERO RETUNING)",
        "=" * 114,
        f"Train Freeze Fence   : <= 2023-12-31 (n_train={len(bundle.train_df):,}, max_ret={bundle.freeze_meta['trained_through_date']}, max_res={bundle.freeze_meta['max_resolve_time']})",
        f"Device / Backends    : {bundle.device} | {bundle.active_backends}",
        f"Weekly Seq Backend   : {bundle.freeze_meta['weekly_seq_backend']} | P3 dims={len(bundle.cols_p3)}, P4 dims={len(bundle.cols_p4)}",
        f"Frozen Cutoffs (OOF) : q25_p4_sc={bundle.cutoffs['q25_p4_sc']:+.4f} | q25_p3_sc={bundle.cutoffs['q25_p3_sc']:+.4f} | q50_p3_act={bundle.cutoffs['q50_p3_act']:+.4f}",
        f"Holdout Universe     : filled={stage2_diag['n_total_holdout_filled']:,} | actionable={len(df):,} | STD+A+={int(sc_mask.sum()):,} | in_Run6_cohort={int(in_bench.sum()):,}",
        f"Gate-0 Checks        : HTF_prefix_parity={stage2_diag['htf_prefix_parity_max_diff']:.3e} (n={stage2_diag['htf_prefix_parity_rows']}) | Run6_sim_parity={stage2_diag['run6_sim_parity_max_diff']:.3e} (n={stage2_diag['run6_sim_parity_n']})",
        f"Runtimes (sec)       : Stage1={bundle.freeze_meta['stage1_runtime_sec']:.1f}s | Stage2={stage2_diag['stage2_runtime_sec']:.1f}s | Stage3={time.perf_counter()-t0:.1f}s",
        "",
        "1A. SIDE-BY-SIDE 2024-2026 SCORECARD — FULL V2 CAUSAL UNIVERSE (25 bps & 0.10R STRESS)",
        "-" * 114,
        f"  {'Policy':<32} {'n':>4}  {'Grn%':>6}  {'Exp25':>9}  {'Exp10':>9}  {'Tot25':>8}  {'PF25':>6}  {'DD':>6}  {'Yrs+'}",
        f"  {'Run #6 Frozen Ref (Prod)':<32} {int(JOB2_RUN6_HOLDOUT_BASELINE['n']):4d}  {float(JOB2_RUN6_HOLDOUT_BASELINE['green_pct']):5.1f}%  {float(JOB2_RUN6_HOLDOUT_BASELINE['exp_r_25bps']):+8.4f}R  {'n/a':>9}  {float(JOB2_RUN6_HOLDOUT_BASELINE['total_r_25bps']):+7.2f}R  {float(JOB2_RUN6_HOLDOUT_BASELINE['pf_25bps']):6.3f}  {float(JOB2_RUN6_HOLDOUT_BASELINE['max_dd_r']):5.2f}R  {int(JOB2_RUN6_HOLDOUT_BASELINE['pos_years'])}/3",
        _fmt_policy_row("Run #6 Recomp (Cohort, Uncap)", st_r6_recomp),
        *(_fmt_policy_row(lbl, st) for lbl, st in full_unc),
        "  --- Max-8 + Sector-Weakness Concurrency Cap ---",
        *(_fmt_policy_row(lbl, st) for lbl, st in full_cap),
        "",
        "1B. APPLES-TO-APPLES MATCHED JOB 2 COHORT (in_bench_run6_cohort == 1)",
        "-" * 114,
        f"  {'Policy':<32} {'n':>4}  {'Grn%':>6}  {'Exp25':>9}  {'Exp10':>9}  {'Tot25':>8}  {'PF25':>6}  {'DD':>6}  {'Yrs+'}",
        *(_fmt_policy_row(lbl, st) for lbl, st in matched_cap),
        "",
        "1C. 5x SAME-DAY RANDOM NIFTY-100 STOCK EXCESS ALPHA",
        "-" * 114,
        f"  Run #6 Recomp (Cohort) : n={rb_r6.get('n_zone', 0):3d} | bench={float(rb_r6.get('bench_mean_r', 0.0)):+.4f}R | excess_alpha={float(rb_r6.get('excess_net_r', 0.0)):+.4f}R (ref +{float(JOB2_RUN6_HOLDOUT_BASELINE['excess_alpha_r']):.3f}R)",
        f"  pc_p4_dec25_sc_q25     : n={rb_p4.get('n_zone', 0):3d} | bench={float(rb_p4.get('bench_mean_r', 0.0)):+.4f}R | excess_alpha={float(rb_p4.get('excess_net_r', 0.0)):+.4f}R",
        f"  pc_p3_25_sc_q25        : n={rb_p3.get('n_zone', 0):3d} | bench={float(rb_p3.get('bench_mean_r', 0.0)):+.4f}R | excess_alpha={float(rb_p3.get('excess_net_r', 0.0)):+.4f}R",
        "",
        "2. YEAR-BY-YEAR BREAKDOWN (2024 / 2025 / 2026, MAX-8 + SECTOR CAP)",
        "-" * 114,
    ]
    for lbl, st in [("Run #6 Recomp (Cohort, Uncap)", st_r6_recomp), *full_cap]:
        y_parts = []
        for yr in HOLDOUT_YEARS:
            ym = st["yr_map"][yr]
            y_parts.append(f"{yr}: n={ym['n']:3d} {ym['grn']:4.1f}% {ym['exp25']:+.3f}R ({ym['tot25']:+.1f}R, PF {ym['pf']:.2f})")
        lines.append(f"  {lbl:<30} | " + " | ".join(y_parts))

    lines.extend([
        "",
        "3. PER-FAMILY HOLDOUT ROC-AUC, LLR SHIFT & K=4 BANDIT DIAGNOSTICS",
        "-" * 114,
        f"  {'Family':<22} {'P3_25 AUC':>10} {'P3 Wgt':>8} {'P4 AUC':>10} {'P4 Wgt':>8}",
        *[
            f"  {f:<22} {_safe_auc(y_p3_ho, pred3[f]):10.4f} {bundle.w_p3_sim[i]:8.4f} "
            f"{_safe_auc(y_p4_ho, pred4[f]):10.4f} {bundle.w_p4_sim[i]:8.4f}"
            for i, f in enumerate(FAMILY_NAMES)
        ],
        f"  {'SIMPLEX BLEND':<22} {_safe_auc(y_p3_ho, blend_p3_llr):10.4f} {1.0:8.4f} {_safe_auc(y_p4_ho, blend_p4_llr):10.4f} {1.0:8.4f}",
        *(
            [f"  {'seq_weekly_mr_logit_p3':<22} {_safe_auc(y_p3_ho, df['seq_weekly_mr_logit_p3'].to_numpy(dtype=float)):10.4f}"]
            if "seq_weekly_mr_logit_p3" in df.columns
            else []
        ),
        f"  LLR Shift P3_25 : OOF mean={bundle.oof_stats['oof_p3_llr_mean']:+.4f} sd={bundle.oof_stats['oof_p3_llr_std']:.4f} | HO mean={float(np.mean(blend_p3_llr)):+.4f} sd={float(np.std(blend_p3_llr, ddof=1)):.4f}",
        f"  LLR Shift P4    : OOF mean={bundle.oof_stats['oof_p4_llr_mean']:+.4f} sd={bundle.oof_stats['oof_p4_llr_std']:.4f} | HO mean={float(np.mean(blend_p4_llr)):+.4f} sd={float(np.std(blend_p4_llr, ddof=1)):.4f}",
        f"  K=4 Bandit (lam={bundle.best_lambda_pess:.1f}) : SC mix={arm_mix_sc} | OOD fallback={100*ood_rate_sc:.2f}% | a3_cost_blocked={100*a3_blk_rate_sc:.1f}%",
        "",
        "4. PER-YEAR & PER-TIER ML DISCRIMINATION (P3_25 & P4 BLENDS)",
        "-" * 114,
    ])
    for yr in HOLDOUT_YEARS:
        ym = years_ho == yr
        lines.append(
            f"  {yr}: n={int(ym.sum()):3d} | P3_25 base={100*np.mean(y_p3_ho[ym]):5.1f}% AUC={_safe_auc(y_p3_ho[ym], blend_p3_llr[ym]):.4f} "
            f"| P4 base={100*np.mean(y_p4_ho[ym]):5.1f}% AUC={_safe_auc(y_p4_ho[ym], blend_p4_llr[ym]):.4f}"
        )
    for tier in ("ALL", "A+", "STD", "SKIP"):
        tm = np.ones(len(df), dtype=bool) if tier == "ALL" else (df["struct_tier"].to_numpy() == tier)
        if int(tm.sum()) == 0:
            continue
        lines.append(
            f"  Tier {tier:<4}: n={int(tm.sum()):3d} | P3_25 AUC={_safe_auc(y_p3_ho[tm], blend_p3_llr[tm]):.4f} Exp25={float(np.mean(r25_p3_ho[tm])):+.4f}R "
            f"| P4 AUC={_safe_auc(y_p4_ho[tm], blend_p4_llr[tm]):.4f} Exp25={float(np.mean(r25_p4_ho[tm])):+.4f}R"
        )

    lines.extend([
        "",
        format_scorecard_table(sc_p3, title="V2 HOLDOUT P3_25 6-FAMILY BLEND (r10_p3_25 > 0) — 2024-2026"),
        "",
        format_scorecard_table(sc_p4, title="V2 HOLDOUT P4 6-FAMILY BLEND (r10_wide > 0) — 2024-2026"),
    ])

    report_text = "\n".join(lines) + "\n"
    report_out.write_text(report_text, encoding="utf-8")
    freeze_meta_out.write_text(json.dumps(bundle.freeze_meta, indent=2), encoding="utf-8")
    print(report_text)
    print(f"[SAVED] {scores_out}")
    print(f"[SAVED] {report_out}")
    print(f"[SAVED] {freeze_meta_out}")
    return bundle.freeze_meta


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V2 Single-Shot Locked 2024-2026 Holdout Evaluator")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dry-run-freeze",
        action="store_true",
        help="Verify Stage-1 pre-2024 freeze strictly on <= 2023-12-31 WITHOUT opening any 2024+ files.",
    )
    parser.add_argument("--features-pre2024", type=Path, default=DEFAULT_FEATURES_PRE2024)
    parser.add_argument("--seq-pre2024", type=Path, default=DEFAULT_SEQ_PRE2024)
    parser.add_argument("--seq-meta", type=Path, default=DEFAULT_SEQ_META)
    parser.add_argument("--ens-config", type=Path, default=DEFAULT_ENS_CONFIG)
    parser.add_argument("--bandit-config", type=Path, default=DEFAULT_BANDIT_CONFIG)
    parser.add_argument("--pc-oof", type=Path, default=DEFAULT_PC_OOF)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--scores-out", type=Path, default=DEFAULT_SCORES_OUT)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--freeze-meta-out", type=Path, default=DEFAULT_FREEZE_META_OUT)
    args = parser.parse_args(argv)

    bundle = freeze_pre2024_bundle(
        features_pre2024=args.features_pre2024,
        seq_pre2024=args.seq_pre2024,
        seq_meta=args.seq_meta,
        ens_config=args.ens_config,
        bandit_config=args.bandit_config,
        pc_oof_csv=args.pc_oof,
        data_dir=args.data_dir,
        device_arg=args.device,
        verify_dry_run=bool(args.dry_run_freeze),
    )

    if args.dry_run_freeze:
        print("=" * 96)
        print("DRY-RUN FREEZE PASS (STRICTLY <= 2023-12-31 — ZERO 2024+ FILES OPENED)")
        print("=" * 96)
        print(json.dumps(bundle.freeze_meta, indent=2))
        print("=" * 96)
        return 0

    holdout_df, s3_ho, bar_cache, datr_cache, stage2_diag = extract_causal_2024_2026_dataset(
        data_dir=args.data_dir,
    )
    evaluate_single_shot_holdout(
        bundle=bundle,
        holdout_df=holdout_df,
        s3_ho=s3_ho,
        bar_cache=bar_cache,
        datr_cache=datr_cache,
        stage2_diag=stage2_diag,
        data_dir=args.data_dir,
        scores_out=args.scores_out,
        report_out=args.report_out,
        freeze_meta_out=args.freeze_meta_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
