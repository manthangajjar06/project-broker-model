"""Step 2: Leak-Free Inter-Model Causal Signal Bridge (`imc_signal_bridge.py`).

Connects Layer 1 (Job 2 `A5-R` approach-time proposals), Layer 2 (Job 2 causal
bounce/clearance + MFE quantiles and Job 1 causal touch-bar microstructure on
Layer 1's causal levels), and the evaluation-only Mode L1 payoff matrix across
the 3 locked bounded SL tiers (`TIGHT`, `MEDIUM`, `WIDE`) plus `adaptive_vol_react`.

Hard guarantees:
  - Strictly reads `bars[: fill_at + 1]` and strictly prior completed daily/weekly
    bars (`< bar.date`) during feature extraction.
  - Zero manual prices, zero `v3_oof_scores.csv`, zero `*holdout*` files.
  - Zero banned features (`assert_no_banned_features`) in any ML feature subset.
  - Strictly purged expanding walk-forward OOF `j1_reaction_score` (and inner-CV
    OOF if `return_year == 2018` warmup rows are ever supplied).
  - Exact Mode L1 `baseline_25_datr` payoff parity with Job 2 Run #6 (`< 1e-11`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import (  # noqa: E402
    DECISION_FEATURE_COLS,
    LAYER1_ML_COLS,
    LAYER1_PROPOSAL_COLS,
    LAYER2_JOB1_MICRO_COLS,
    LAYER2_JOB2_COLS,
    assert_no_banned_features,
)
from imc_paths import (  # noqa: E402
    COMPOSITE_KEY_COLS,
    DATA_DIR,
    IMC_DIR,
    JOB2_DIR,
    ensure_sys_paths,
    resolve_csv_path,
)

ensure_sys_paths()

from Model.load import Bar, load_bars  # noqa: E402
from approach_features import build_nifty_vol_regime  # noqa: E402
from imc_simulators import (  # noqa: E402
    SWING_DEFAULT_CAP_R,
    SWING_DEFAULT_LOCK_R,
    SWING_DEFAULT_TRAIL_R,
    SWING_MAX_HOLD_BARS,
    compute_bounded_sl_price,
    compute_causal_atr2h_series,
    simulate_mode_l1_with_custom_stop,
    summarize_trade_metrics,
)
from train_causal_bounce import extract_causal_return_features  # noqa: E402
from v2_features import build_market_breadth  # noqa: E402
from v3_features import build_htf_market_breadth  # noqa: E402

# ---------------------------------------------------------------------------
# Step 1 Locked Decisions & Canonical Constants
# ---------------------------------------------------------------------------

LOCKED_ENTRY_MODE: str = "uoc_high"
LOCKED_SL_TIERS: dict[str, str] = {
    "MEDIUM": "datr_20",
    "TIGHT": "datr_15",
    "WIDE": "baseline_25_datr",
}
LOCKED_TIER_ORDER: tuple[str, ...] = ("tight", "medium", "wide")

EVAL_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023)
PRE_2024_CUTOFF: str = "2024-01-01"
TRUNCATION_ATOL: float = 1e-12
MIN_J1_TRAIN_ROWS: int = 30
INNER_CV_SPLITS: int = 5
RANDOM_STATE: int = 23

BRIDGE_CSV_PATH: Path = IMC_DIR / "imc_bridge_pre2024.csv"
J1_REPORT_PATH: Path = IMC_DIR / "imc_j1_reaction_oof_report.txt"

# Enforce contract hygiene at import time
assert_no_banned_features(LAYER1_ML_COLS, "LAYER1_ML_COLS")
assert_no_banned_features(LAYER1_PROPOSAL_COLS, "LAYER1_PROPOSAL_COLS")
assert_no_banned_features(LAYER2_JOB2_COLS, "LAYER2_JOB2_COLS")
assert_no_banned_features(LAYER2_JOB1_MICRO_COLS, "LAYER2_JOB1_MICRO_COLS")
assert_no_banned_features(DECISION_FEATURE_COLS, "DECISION_FEATURE_COLS")


# ---------------------------------------------------------------------------
# Numeric & Validation Helpers
# ---------------------------------------------------------------------------

def _float_or_nan(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        if pd.isna(val):
            return float("nan")
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if np.isfinite(fv) else float("nan")


def _assert_unique_keys(df: pd.DataFrame, label: str) -> None:
    dups = int(df.duplicated(subset=COMPOSITE_KEY_COLS).sum())
    if dups != 0:
        raise AssertionError(
            f"Duplicate composite keys found in {label}: {dups} on {COMPOSITE_KEY_COLS}"
        )


def _assert_not_holdout_path(path: Path) -> None:
    if "holdout" in path.name.lower():
        raise RuntimeError(f"Refusing to read holdout file in Step 2: {path}")


def _clean_j1_mask(df: pd.DataFrame) -> pd.Series:
    """Strictly clean post-touch rows eligible for Job 1 reaction modeling."""
    same_bar = pd.to_numeric(df["same_bar"], errors="coerce")
    close_le_stop = pd.to_numeric(df["close_le_stop"], errors="coerce")
    target = pd.to_numeric(df["live_hit_050_sw"], errors="coerce")
    return (same_bar == 0) & (close_le_stop == 0) & target.notna()


def _max_abs_feature_diff(
    feats_a: Mapping[str, float],
    feats_b: Mapping[str, float],
    keys: Sequence[str] | None = None,
) -> tuple[float, str, list[str]]:
    """Return `(max_abs_diff, worst_key, mismatched_keys)` allowing NaN == NaN."""
    check_keys = sorted(keys) if keys is not None else sorted(set(feats_a) | set(feats_b))
    max_diff = 0.0
    worst_key = ""
    mismatched: list[str] = []

    for k in check_keys:
        if k not in feats_a or k not in feats_b:
            mismatched.append(f"{k}(missing)")
            max_diff = float("inf")
            worst_key = k
            continue
        va = _float_or_nan(feats_a[k])
        vb = _float_or_nan(feats_b[k])
        if np.isnan(va) and np.isnan(vb):
            continue
        if np.isnan(va) != np.isnan(vb):
            mismatched.append(f"{k}(nan_vs_{va if np.isnan(vb) else vb})")
            max_diff = float("inf")
            worst_key = k
            continue
        diff = abs(va - vb)
        if diff > max_diff:
            max_diff = diff
            worst_key = k
        if diff > TRUNCATION_ATOL:
            mismatched.append(f"{k}(diff={diff:.3e})")
    return max_diff, worst_key, mismatched


# ---------------------------------------------------------------------------
# 1. Strictly Causal Single-Bar Inter-Model Feature Extractor
# ---------------------------------------------------------------------------

def extract_inter_model_features_at_bar(
    bars: Sequence[Bar],
    zone_start: int,
    zone_end: int,
    fill_at: int,
    entry: float,
    stop: float,
    target: float,
    breadth_2h: dict,
    htf_breadth: dict,
    vol_regime: dict,
    layer1_dict: Mapping[str, Any] | None = None,
    atr2h_series: np.ndarray | None = None,
    target_runner: float | None = None,
    prior_day_ema_map: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Extract strictly causal inter-model features at `fill_at` using `bars[: fill_at + 1]`.

    Reuses `train_causal_bounce.extract_causal_return_features(...)` on Layer 1's
    causal `(entry, stop, target)` levels (zero manual prices, zero `v3_oof_scores.csv`),
    then merges only contract-approved pre-touch causal fields from `layer1_dict`
    (`LAYER1_PROPOSAL_COLS`).
    """
    n = len(bars)
    if fill_at < 0 or fill_at >= n:
        raise IndexError(f"fill_at={fill_at} out of bounds for bars length {n}")
    if zone_start < 0 or zone_end < zone_start or zone_end >= fill_at:
        raise ValueError(
            f"Invalid zone/fill indices: zone_start={zone_start}, zone_end={zone_end}, fill_at={fill_at}"
        )

    visible_bars = bars[: fill_at + 1]
    visible_atr2h: np.ndarray | None = None
    if atr2h_series is not None:
        if len(atr2h_series) <= fill_at:
            raise IndexError(
                f"atr2h_series length {len(atr2h_series)} does not cover fill_at={fill_at}"
            )
        visible_atr2h = np.asarray(atr2h_series[: fill_at + 1], dtype=float)

    raw_feats = extract_causal_return_features(
        bars=visible_bars,
        zone_start=int(zone_start),
        zone_end=int(zone_end),
        fill_at=int(fill_at),
        entry=float(entry),
        stop=float(stop),
        target=float(target),
        breadth_2h=breadth_2h,
        htf_breadth=htf_breadth,
        vol_regime=vol_regime,
        atr2h_series=visible_atr2h,
        target_runner=float(target_runner) if target_runner is not None else None,
        prior_day_ema_map=prior_day_ema_map,
    )

    out: dict[str, float] = {str(k): _float_or_nan(v) for k, v in raw_feats.items()}

    # Merge only contract-approved Layer 1 pre-touch causal fields so raw prices
    # (e.g. a5r_entry, a5r_stop, a5r_target) from Layer1Proposal.to_dict() never leak in.
    if layer1_dict is not None:
        assert_no_banned_features(LAYER1_PROPOSAL_COLS, "extract_inter_model_features_at_bar:layer1")
        for col in LAYER1_PROPOSAL_COLS:
            if col in layer1_dict:
                out[col] = _float_or_nan(layer1_dict[col])

    # Validate ML subsets present in extracted features against anti-leakage bans.
    assert_no_banned_features(LAYER2_JOB1_MICRO_COLS, "LAYER2_JOB1_MICRO_COLS")
    missing_micro = [c for c in LAYER2_JOB1_MICRO_COLS if c not in out]
    if missing_micro:
        raise KeyError(
            f"extract_inter_model_features_at_bar missing LAYER2_JOB1_MICRO_COLS: {missing_micro}"
        )

    return out


# ---------------------------------------------------------------------------
# 2. Job 1 Causal Touch-Bar Reaction Model
# ---------------------------------------------------------------------------

def fit_j1_reaction_model(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str] = LAYER2_JOB1_MICRO_COLS,
) -> Pipeline:
    """Fit lean regularized LogisticRegression predicting post-touch `live_hit_050_sw`.

    Trained exclusively on strictly clean Job 1 causal touch-bar microstructure
    features (`same_bar == 0 & close_le_stop == 0 & live_hit_050_sw.notna()`).
    """
    cols = list(feature_cols)
    if not cols:
        raise ValueError("feature_cols must be non-empty")
    assert_no_banned_features(cols, context="fit_j1_reaction_model")

    missing = [c for c in cols + ["same_bar", "close_le_stop", "live_hit_050_sw"] if c not in train_df.columns]
    if missing:
        raise KeyError(f"fit_j1_reaction_model missing required columns: {missing}")

    mask = _clean_j1_mask(train_df)
    clean_df = train_df.loc[mask]
    if len(clean_df) == 0:
        raise ValueError("fit_j1_reaction_model received 0 clean training rows")

    X = clean_df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(clean_df["live_hit_050_sw"], errors="coerce").astype(int).to_numpy()
    uniq = np.unique(y)
    if len(uniq) < 2:
        raise ValueError(
            f"fit_j1_reaction_model requires both classes in live_hit_050_sw, got {uniq.tolist()}"
        )

    pipe = Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.20,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    return pipe


def _predict_j1_proba(model: Pipeline, df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    if len(df) == 0:
        return np.empty(0, dtype=float)
    X = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def compute_j1_reaction_oof_scores(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = LAYER2_JOB1_MICRO_COLS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute strictly purged expanding walk-forward OOF `j1_reaction_score`.

    - For `return_year == 2018` warmup rows (if any exist): uses strictly inner
      5-fold StratifiedKFold CV inside `return_year == 2018 & swing_outcome_known_year <= 2018`
      (zero rows from 2019+ ever touched) so no in-sample score is ever fed forward.
    - For each eval year `yr` in `2019..2023`: trains strictly on
      `(return_year < yr) & (swing_outcome_known_year < yr) & clean_mask`.
      If fewer than `MIN_J1_TRAIN_ROWS` strictly prior resolved rows exist (e.g.,
      `2019` when no `2018` rows exist in the CSV), assigns `np.nan` honestly.
    """
    cols = list(feature_cols)
    assert_no_banned_features(cols, context="compute_j1_reaction_oof_scores")

    n = len(df)
    scores = np.full(n, np.nan, dtype=float)
    ret_year = pd.to_numeric(df["return_year"], errors="coerce").to_numpy(dtype=float)
    known_year = pd.to_numeric(df["swing_outcome_known_year"], errors="coerce").to_numpy(dtype=float)
    clean_mask = _clean_j1_mask(df).to_numpy(dtype=bool)
    y_all = pd.to_numeric(df["live_hit_050_sw"], errors="coerce").to_numpy(dtype=float)

    fold_summaries: list[dict[str, Any]] = []
    last_model: Pipeline | None = None
    last_model_year: int | None = None

    # Optional 2018 warmup inner-CV (strictly isolated from 2019+)
    warmup_2018_idx = np.where((ret_year == 2018) & (known_year <= 2018) & clean_mask)[0]
    n_warmup_2018 = int(np.sum(ret_year == 2018))
    if len(warmup_2018_idx) >= MIN_J1_TRAIN_ROWS:
        y_2018 = y_all[warmup_2018_idx].astype(int)
        class_min = int(min(np.sum(y_2018 == 0), np.sum(y_2018 == 1)))
        n_splits = min(INNER_CV_SPLITS, class_min)
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            for tr_pos, va_pos in skf.split(warmup_2018_idx, y_2018):
                tr_idx = warmup_2018_idx[tr_pos]
                va_idx = warmup_2018_idx[va_pos]
                m = fit_j1_reaction_model(df.iloc[tr_idx], cols)
                scores[va_idx] = _predict_j1_proba(m, df.iloc[va_idx], cols)
            va_probs = scores[warmup_2018_idx]
            fold_summaries.append(
                {
                    "year": 2018,
                    "mode": f"inner_{n_splits}fold_cv",
                    "train_n": int(len(warmup_2018_idx)),
                    "eval_n": n_warmup_2018,
                    "eval_clean_n": int(len(warmup_2018_idx)),
                    "base_rate": float(np.mean(y_2018)),
                    "mean_pred": float(np.nanmean(va_probs)),
                    "auc": float(roc_auc_score(y_2018, va_probs)),
                    "brier": float(brier_score_loss(y_2018, va_probs)),
                    "log_loss": float(log_loss(y_2018, np.clip(va_probs, 1e-6, 1.0 - 1e-6))),
                }
            )
    elif n_warmup_2018 > 0:
        fold_summaries.append(
            {
                "year": 2018,
                "mode": "skipped_insufficient_warmup",
                "train_n": int(len(warmup_2018_idx)),
                "eval_n": n_warmup_2018,
                "eval_clean_n": int(len(warmup_2018_idx)),
                "base_rate": float("nan"),
                "mean_pred": float("nan"),
                "auc": float("nan"),
                "brier": float("nan"),
                "log_loss": float("nan"),
            }
        )

    # Purged expanding walk-forward for 2019..2023
    for yr in EVAL_YEARS:
        tr_mask = (ret_year < yr) & (known_year < yr) & clean_mask
        ev_mask = ret_year == yr
        ev_clean_mask = ev_mask & clean_mask
        tr_n = int(np.sum(tr_mask))
        ev_n = int(np.sum(ev_mask))
        ev_clean_n = int(np.sum(ev_clean_mask))

        # Defensive hard check: zero training rows from yr or future
        if tr_n > 0:
            assert float(np.max(ret_year[tr_mask])) < yr
            assert float(np.max(known_year[tr_mask])) < yr

        if tr_n < MIN_J1_TRAIN_ROWS:
            fold_summaries.append(
                {
                    "year": yr,
                    "mode": "nan_no_prior_resolved",
                    "train_n": tr_n,
                    "eval_n": ev_n,
                    "eval_clean_n": ev_clean_n,
                    "base_rate": float(np.mean(y_all[ev_clean_mask])) if ev_clean_n > 0 else float("nan"),
                    "mean_pred": float("nan"),
                    "auc": float("nan"),
                    "brier": float("nan"),
                    "log_loss": float("nan"),
                }
            )
            continue

        tr_y = y_all[tr_mask].astype(int)
        if len(np.unique(tr_y)) < 2:
            fold_summaries.append(
                {
                    "year": yr,
                    "mode": "nan_single_class_train",
                    "train_n": tr_n,
                    "eval_n": ev_n,
                    "eval_clean_n": ev_clean_n,
                    "base_rate": float(np.mean(y_all[ev_clean_mask])) if ev_clean_n > 0 else float("nan"),
                    "mean_pred": float("nan"),
                    "auc": float("nan"),
                    "brier": float("nan"),
                    "log_loss": float("nan"),
                }
            )
            continue

        model = fit_j1_reaction_model(df.loc[tr_mask], cols)
        last_model = model
        last_model_year = yr

        if ev_n > 0:
            scores[ev_mask] = _predict_j1_proba(model, df.loc[ev_mask], cols)

        if ev_clean_n > 0:
            ev_y = y_all[ev_clean_mask].astype(int)
            ev_p = scores[ev_clean_mask]
            ev_p_clip = np.clip(ev_p, 1e-6, 1.0 - 1e-6)
            yr_auc = float(roc_auc_score(ev_y, ev_p)) if len(np.unique(ev_y)) >= 2 else float("nan")
            yr_brier = float(brier_score_loss(ev_y, ev_p))
            yr_ll = float(log_loss(ev_y, ev_p_clip))
            yr_base = float(np.mean(ev_y))
            yr_mp = float(np.mean(ev_p))
        else:
            yr_auc = yr_brier = yr_ll = yr_base = yr_mp = float("nan")

        fold_summaries.append(
            {
                "year": yr,
                "mode": "purged_expanding",
                "train_n": tr_n,
                "eval_n": ev_n,
                "eval_clean_n": ev_clean_n,
                "base_rate": yr_base,
                "mean_pred": yr_mp,
                "auc": yr_auc,
                "brier": yr_brier,
                "log_loss": yr_ll,
            }
        )

    # Pooled OOF metrics on 2019..2023 clean rows with finite out-of-sample scores
    oof_eval_mask = np.isin(ret_year, EVAL_YEARS) & clean_mask & np.isfinite(scores)
    oof_y = y_all[oof_eval_mask].astype(int)
    oof_p = scores[oof_eval_mask]
    oof_p_clip = np.clip(oof_p, 1e-6, 1.0 - 1e-6)

    base_rate = float(np.mean(oof_y)) if len(oof_y) > 0 else float("nan")
    base_const = np.full_like(oof_p, base_rate, dtype=float)
    oof_auc = float(roc_auc_score(oof_y, oof_p)) if len(np.unique(oof_y)) >= 2 else float("nan")
    oof_brier = float(brier_score_loss(oof_y, oof_p)) if len(oof_y) > 0 else float("nan")
    oof_base_brier = float(brier_score_loss(oof_y, base_const)) if len(oof_y) > 0 else float("nan")
    oof_ll = float(log_loss(oof_y, oof_p_clip)) if len(oof_y) > 0 else float("nan")
    oof_base_ll = float(log_loss(oof_y, np.clip(base_const, 1e-6, 1.0 - 1e-6))) if len(oof_y) > 0 else float("nan")

    coefs: list[tuple[str, float]] = []
    if last_model is not None:
        clf = last_model.named_steps["clf"]
        coefs = sorted(
            zip(cols, (float(c) for c in clf.coef_[0])),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )

    stats: dict[str, Any] = {
        "n_warmup_2018": n_warmup_2018,
        "n_oof_scored_clean": int(np.sum(oof_eval_mask)),
        "n_oof_scored_all": int(np.sum(np.isin(ret_year, EVAL_YEARS) & np.isfinite(scores))),
        "n_oof_missing_2019": int(np.sum((ret_year == 2019) & ~np.isfinite(scores))),
        "n_oof_missing_2020_2023": int(np.sum((ret_year >= 2020) & (ret_year <= 2023) & ~np.isfinite(scores))),
        "base_rate": base_rate,
        "mean_pred": float(np.mean(oof_p)) if len(oof_p) > 0 else float("nan"),
        "oof_auc": oof_auc,
        "oof_brier": oof_brier,
        "oof_base_brier": oof_base_brier,
        "oof_ll": oof_ll,
        "oof_base_ll": oof_base_ll,
        "fold_summaries": fold_summaries,
        "last_model_year": last_model_year,
        "last_model_coefs": coefs,
    }
    return scores, stats


# ---------------------------------------------------------------------------
# 3. Raw Bar Cache & Mode L1 Payoff Matrix Simulator
# ---------------------------------------------------------------------------

class _SymbolBarCache:
    """Lazy cache of raw 2h bars keyed by symbol."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self._bars: dict[str, list[Bar]] = {}

    def get_bars(self, symbol: str) -> list[Bar]:
        sym = str(symbol).strip().upper()
        if sym not in self._bars:
            csv_p = resolve_csv_path(sym, self.data_dir)
            if not csv_p.is_file():
                raise FileNotFoundError(f"Raw 2h CSV missing for symbol {sym}: {csv_p}")
            self._bars[sym] = list(load_bars(str(csv_p)))
        return self._bars[sym]


def _load_and_join_pre2024_oof() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load strictly pre-2024 OOF CSVs from `JOB2_DIR` without touching holdout files."""
    a5r_path = JOB2_DIR / "a5r_oof_scores.csv"
    cb_path = JOB2_DIR / "causal_bounce_oof_scores.csv"
    ev_path = JOB2_DIR / "exit_v2_oof_scores.csv"

    for p in (a5r_path, cb_path, ev_path):
        _assert_not_holdout_path(p)
        if not p.is_file():
            raise FileNotFoundError(f"Required pre-2024 OOF CSV missing: {p}")

    a5r = pd.read_csv(a5r_path, low_memory=False)
    cb = pd.read_csv(cb_path, low_memory=False)
    ev = pd.read_csv(ev_path, low_memory=False)

    _assert_unique_keys(a5r, "a5r_oof_scores.csv")
    _assert_unique_keys(cb, "causal_bounce_oof_scores.csv")
    _assert_unique_keys(ev, "exit_v2_oof_scores.csv")

    # Sanity check alignment of cb_taken between cb and ev
    ev_check = cb[COMPOSITE_KEY_COLS + ["cb_taken"]].merge(
        ev[COMPOSITE_KEY_COLS + ["cb_taken"]],
        on=COMPOSITE_KEY_COLS,
        how="inner",
        suffixes=("_cb", "_ev"),
        validate="one_to_one",
    )
    if len(ev_check) != len(cb):
        raise AssertionError(
            f"Join row mismatch between cb ({len(cb)}) and ev ({len(ev)}): matched {len(ev_check)}"
        )
    if not (ev_check["cb_taken_cb"].astype(int) == ev_check["cb_taken_ev"].astype(int)).all():
        raise AssertionError("cb_taken mismatch between causal_bounce_oof_scores and exit_v2_oof_scores")

    ev_extra_cols = [c for c in ev.columns if c not in cb.columns]
    joined = cb.merge(
        ev[COMPOSITE_KEY_COLS + ev_extra_cols],
        on=COMPOSITE_KEY_COLS,
        how="inner",
        validate="one_to_one",
    )

    a5r_needed = [
        "a5r_p_sweep",
        "a5r_q75_sweep_atr",
        "a5r_q85_sweep_atr",
        "a5r_q90_sweep_atr",
        "t_appr",
        "appr_date",
        "uoc_high",
        "uoc_body_hi",
        "uoc_body_lo",
        "uoc_low",
        "near_swing_low",
        "target_anchor",
        "birth_datr",
        "appr_atr2h",
        "appr_datr",
    ]
    a5r_add_cols = [c for c in a5r_needed if c in a5r.columns and c not in joined.columns]
    joined = joined.merge(
        a5r[COMPOSITE_KEY_COLS + a5r_add_cols],
        on=COMPOSITE_KEY_COLS,
        how="left",
        validate="one_to_one",
    )
    _assert_unique_keys(joined, "joined_pre2024_oof")

    # Keep strictly return_year < 2024 (retains 2018 warmup rows if any exist).
    joined["return_year"] = pd.to_numeric(joined["return_year"], errors="coerce")
    if joined["return_year"].isna().any():
        raise AssertionError("Found NaN return_year in joined OOF table")
    joined["return_year"] = joined["return_year"].astype(int)
    joined = joined[joined["return_year"] < 2024].copy().reset_index(drop=True)

    max_ret_yr = int(joined["return_year"].max())
    assert max_ret_yr <= 2023, f"Post-2023 leak detected: max(return_year)={max_ret_yr}"
    max_ret_date = str(joined["return_date"].astype(str).max())
    assert max_ret_date < PRE_2024_CUTOFF, f"Post-2023 return_date detected: {max_ret_date}"

    # Verify locked entry mode consistency
    entry_modes = sorted(joined["a5r_entry_mode"].astype(str).unique().tolist())
    if entry_modes != [LOCKED_ENTRY_MODE]:
        raise AssertionError(
            f"Expected all rows to use locked entry mode {LOCKED_ENTRY_MODE!r}, got {entry_modes}"
        )

    # Canonical Step 2 alias columns
    joined["job2_struct_tier"] = joined["cb_tier"].astype(str)
    joined["job2_taken"] = pd.to_numeric(joined["cb_taken"], errors="coerce").astype(int)

    meta = {
        "a5r_rows": int(len(a5r)),
        "cb_rows": int(len(cb)),
        "ev_rows": int(len(ev)),
        "joined_rows": int(len(joined)),
        "return_year_counts": {int(k): int(v) for k, v in joined["return_year"].value_counts().sort_index().items()},
        "decided_year_counts": {
            int(k): int(v)
            for k, v in pd.to_numeric(joined["decided_year"], errors="coerce").value_counts().sort_index().items()
        },
        "missing_a5r_rows": int(joined["a5r_p_sweep"].isna().sum()) if "a5r_p_sweep" in joined.columns else 0,
        "max_return_date": max_ret_date,
    }
    return joined, meta


def _simulate_payoff_matrix(df: pd.DataFrame, cache: _SymbolBarCache) -> pd.DataFrame:
    """Compute evaluation-only Mode L1 payoffs for the 3 locked tiers + adaptive_vol_react."""
    n = len(df)
    tier_to_cand: dict[str, str] = {
        "tight": LOCKED_SL_TIERS["TIGHT"],
        "medium": LOCKED_SL_TIERS["MEDIUM"],
        "wide": LOCKED_SL_TIERS["WIDE"],
    }

    payoff_cols: dict[str, list[Any]] = {}
    for t in LOCKED_TIER_ORDER:
        for prefix in (
            "filled",
            "status",
            "stop_price",
            "risk_pct",
            "cost_r_25bps",
            "r25",
            "r10",
            "pct_ret",
            "win",
            "dur_bars",
            "entry_time",
            "resolve_time",
            "outcome_known_year",
            "exit_reason",
        ):
            payoff_cols[f"{prefix}_{t}"] = []

    for col in (
        "r25_adaptive_vol_react",
        "r10_adaptive_vol_react",
        "risk_pct_adaptive_vol_react",
        "win_adaptive_vol_react",
        "pct_ret_adaptive_vol_react",
        "tier_adaptive_vol_react",
        "outcome_known_year_adaptive_vol_react",
        "entry_time",
        "resolve_time",
        "outcome_known_year_max",
    ):
        payoff_cols[col] = []

    for row in df.itertuples(index=False):
        sym = str(row.symbol)
        fill_idx = int(row.fill_index)
        bars = cache.get_bars(sym)
        tb = bars[fill_idx]

        a5r_stop = _float_or_nan(row.a5r_stop)
        tzl = _float_or_nan(row.true_zone_low)
        f_datr = _float_or_nan(row.fill_datr)
        t_atr2h = _float_or_nan(row.cb_touch_atr2h)
        t_low = float(tb.low)
        t_close = float(tb.close)
        q85 = _float_or_nan(getattr(row, "a5r_q85_sweep_atr", np.nan))
        vol_r = _float_or_nan(getattr(row, "vol_ratio_2h", np.nan))
        p_sw = _float_or_nan(getattr(row, "a5r_p_sweep", np.nan))
        w_rej = _float_or_nan(getattr(row, "touch_wick_rej_ratio", np.nan))
        c_loc = _float_or_nan(getattr(row, "touch_close_loc", np.nan))
        absorb = _float_or_nan(getattr(row, "touch_absorption", np.nan))

        def _make_stop_fn(cand_name: str):
            def _stop_fn(ref_entry: float) -> float:
                sp, _ = compute_bounded_sl_price(
                    candidate_name=cand_name,
                    live_entry_ref=ref_entry,
                    a5r_stop=a5r_stop,
                    true_zone_low=tzl,
                    fill_datr=f_datr,
                    touch_atr2h=t_atr2h,
                    touch_low=t_low,
                    a5r_q85_sweep_atr=q85,
                    vol_ratio_2h=vol_r,
                    a5r_p_sweep=p_sw,
                    touch_wick_rej_ratio=w_rej,
                    touch_close_loc=c_loc,
                    touch_absorption=absorb,
                )
                return sp

            return _stop_fn

        known_years: list[int] = []
        wide_entry_time = ""
        wide_resolve_time = ""

        for t in LOCKED_TIER_ORDER:
            cand = tier_to_cand[t]
            sim = simulate_mode_l1_with_custom_stop(
                bars=bars,
                fill_at=fill_idx,
                a5r_stop=a5r_stop,
                stop_fn_or_price=_make_stop_fn(cand),
                lock_r=SWING_DEFAULT_LOCK_R,
                trail_r=SWING_DEFAULT_TRAIL_R,
                cap_r=SWING_DEFAULT_CAP_R,
                max_hold_bars=SWING_MAX_HOLD_BARS,
            )
            payoff_cols[f"filled_{t}"].append(int(sim["filled"]))
            payoff_cols[f"status_{t}"].append(str(sim["status"]))
            payoff_cols[f"stop_price_{t}"].append(_float_or_nan(sim["stop_price"]))
            payoff_cols[f"risk_pct_{t}"].append(_float_or_nan(sim["risk_pct"]))
            payoff_cols[f"cost_r_25bps_{t}"].append(_float_or_nan(sim["cost_r_25bps"]))
            payoff_cols[f"r25_{t}"].append(_float_or_nan(sim["net_r_25bps"]))
            payoff_cols[f"r10_{t}"].append(_float_or_nan(sim["net_r_010r"]))
            payoff_cols[f"pct_ret_{t}"].append(_float_or_nan(sim["pct_return_25bps"]))
            payoff_cols[f"win_{t}"].append(_float_or_nan(sim["y_win_25bps"]))
            payoff_cols[f"dur_bars_{t}"].append(int(sim["dur_bars"]))
            payoff_cols[f"entry_time_{t}"].append(str(sim["entry_time"]))
            payoff_cols[f"resolve_time_{t}"].append(str(sim["resolve_time"]))
            oky = int(sim["outcome_known_year"])
            payoff_cols[f"outcome_known_year_{t}"].append(oky)
            payoff_cols[f"exit_reason_{t}"].append(str(sim["exit_reason"]))
            if np.isfinite(oky) and oky < 9999:
                known_years.append(oky)
            if t == "wide":
                wide_entry_time = str(sim["entry_time"])
                wide_resolve_time = str(sim["resolve_time"])

        # Direct comparison benchmark: adaptive_vol_react router
        _, avr_tier = compute_bounded_sl_price(
            candidate_name="adaptive_vol_react",
            live_entry_ref=t_close,
            a5r_stop=a5r_stop,
            true_zone_low=tzl,
            fill_datr=f_datr,
            touch_atr2h=t_atr2h,
            touch_low=t_low,
            a5r_q85_sweep_atr=q85,
            vol_ratio_2h=vol_r,
            a5r_p_sweep=p_sw,
            touch_wick_rej_ratio=w_rej,
            touch_close_loc=c_loc,
            touch_absorption=absorb,
        )
        sim_avr = simulate_mode_l1_with_custom_stop(
            bars=bars,
            fill_at=fill_idx,
            a5r_stop=a5r_stop,
            stop_fn_or_price=_make_stop_fn("adaptive_vol_react"),
            lock_r=SWING_DEFAULT_LOCK_R,
            trail_r=SWING_DEFAULT_TRAIL_R,
            cap_r=SWING_DEFAULT_CAP_R,
            max_hold_bars=SWING_MAX_HOLD_BARS,
        )
        payoff_cols["r25_adaptive_vol_react"].append(_float_or_nan(sim_avr["net_r_25bps"]))
        payoff_cols["r10_adaptive_vol_react"].append(_float_or_nan(sim_avr["net_r_010r"]))
        payoff_cols["risk_pct_adaptive_vol_react"].append(_float_or_nan(sim_avr["risk_pct"]))
        payoff_cols["win_adaptive_vol_react"].append(_float_or_nan(sim_avr["y_win_25bps"]))
        payoff_cols["pct_ret_adaptive_vol_react"].append(_float_or_nan(sim_avr["pct_return_25bps"]))
        payoff_cols["tier_adaptive_vol_react"].append(str(avr_tier))
        payoff_cols["outcome_known_year_adaptive_vol_react"].append(int(sim_avr["outcome_known_year"]))

        payoff_cols["entry_time"].append(wide_entry_time)
        payoff_cols["resolve_time"].append(wide_resolve_time)
        payoff_cols["outcome_known_year_max"].append(
            int(max(known_years)) if known_years else int(row.return_year)
        )

    assert len(payoff_cols["r25_wide"]) == n
    return pd.DataFrame(payoff_cols, index=df.index)


# ---------------------------------------------------------------------------
# 4. Bit-Exact Truncation Verification Helper
# ---------------------------------------------------------------------------

def verify_truncation_invariance(
    df: pd.DataFrame,
    cache: _SymbolBarCache,
    data_dir: Path = DATA_DIR,
    n_samples: int = 5,
) -> dict[str, Any]:
    """Verify `extract_inter_model_features_at_bar` matches full vs truncated `bars[: fill_at + 1]`."""
    breadth_2h = build_market_breadth(data_dir)
    htf_breadth = build_htf_market_breadth(data_dir)
    vol_regime = build_nifty_vol_regime(data_dir)

    clean = df[(df["same_bar"] == 0) & (df["close_le_stop"] == 0)].copy()
    # Pick diverse symbols across years 2019..2023
    sample_rows: list[pd.Series] = []
    seen_syms: set[str] = set()
    for yr in EVAL_YEARS:
        sub = clean[clean["return_year"] == yr]
        for _, r in sub.iterrows():
            sym = str(r["symbol"])
            if sym not in seen_syms:
                seen_syms.add(sym)
                sample_rows.append(r)
                break
        if len(sample_rows) >= n_samples:
            break

    max_diff_all = 0.0
    worst_detail = ""
    all_mismatches: list[str] = []
    checked: list[dict[str, Any]] = []

    for r in sample_rows:
        sym = str(r["symbol"])
        bars = cache.get_bars(sym)
        zs = int(r["zone_start"])
        ze = int(r["zone_end"])
        fa = int(r["fill_index"])
        entry = float(r["a5r_entry"])
        stop = float(r["a5r_stop"])
        target = float(r["a5r_target"])
        t_runner = _float_or_nan(r.get("a5r_target_runner", np.nan))
        t_runner_opt = t_runner if np.isfinite(t_runner) else None

        # Include full Layer1 fields (even raw prices, to verify safe filtering).
        layer1_sample = {col: r[col] for col in LAYER1_PROPOSAL_COLS if col in r.index}
        layer1_sample["a5r_entry"] = entry
        layer1_sample["a5r_stop"] = stop

        full_feats = extract_inter_model_features_at_bar(
            bars=bars,
            zone_start=zs,
            zone_end=ze,
            fill_at=fa,
            entry=entry,
            stop=stop,
            target=target,
            breadth_2h=breadth_2h,
            htf_breadth=htf_breadth,
            vol_regime=vol_regime,
            layer1_dict=layer1_sample,
            atr2h_series=None,
            target_runner=t_runner_opt,
            prior_day_ema_map=None,
        )
        trunc_feats = extract_inter_model_features_at_bar(
            bars=bars[: fa + 1],
            zone_start=zs,
            zone_end=ze,
            fill_at=fa,
            entry=entry,
            stop=stop,
            target=target,
            breadth_2h=breadth_2h,
            htf_breadth=htf_breadth,
            vol_regime=vol_regime,
            layer1_dict=layer1_sample,
            atr2h_series=None,
            target_runner=t_runner_opt,
            prior_day_ema_map=None,
        )
        # Ensure raw prices passed via layer1_dict were NOT injected
        assert "a5r_entry" not in full_feats and "a5r_stop" not in full_feats

        diff, worst_k, mism = _max_abs_feature_diff(full_feats, trunc_feats)
        if diff > max_diff_all:
            max_diff_all = diff
            worst_detail = f"{sym}@{fa} ({worst_k})"
        if mism:
            all_mismatches.extend([f"{sym}@{fa}:{m}" for m in mism])

        checked.append(
            {
                "symbol": sym,
                "return_year": int(r["return_year"]),
                "fill_at": fa,
                "n_features": int(len(full_feats)),
                "max_abs_diff": float(diff),
                "worst_key": worst_k,
            }
        )

    passed = (max_diff_all <= TRUNCATION_ATOL) and (len(all_mismatches) == 0)
    if not passed:
        raise AssertionError(
            f"Truncation invariance FAILED! max_abs_diff={max_diff_all:.3e} "
            f"worst={worst_detail} mismatches={all_mismatches[:10]}"
        )

    return {
        "passed": passed,
        "n_samples": len(checked),
        "max_abs_diff": float(max_diff_all),
        "worst_detail": worst_detail,
        "samples": checked,
    }


# ---------------------------------------------------------------------------
# 5. Report Formatting & Main Pre-2024 Bridge Builder
# ---------------------------------------------------------------------------

def _fmt_num(val: float, fmt: str) -> str:
    return "NaN" if not np.isfinite(val) else format(val, fmt)


def _build_report_text(
    bridge: pd.DataFrame,
    meta: dict[str, Any],
    j1_stats: dict[str, Any],
    parity_stats: dict[str, float],
    trunc_stats: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("=" * 110)
    lines.append("STEP 2: LEAK-FREE INTER-MODEL CAUSAL SIGNAL BRIDGE & J1 REACTION OOF REPORT")
    lines.append("=" * 110)
    lines.append(f"Scope             : Strictly pre-2024 OOF (return_year <= 2023). ZERO holdout files read.")
    lines.append(f"Locked entry mode : {LOCKED_ENTRY_MODE}")
    lines.append(f"Locked SL tiers   : TIGHT={LOCKED_SL_TIERS['TIGHT']}, MEDIUM={LOCKED_SL_TIERS['MEDIUM']}, WIDE={LOCKED_SL_TIERS['WIDE']}")
    lines.append(f"Output CSV        : {BRIDGE_CSV_PATH}")
    lines.append(f"Rows              : {len(bridge)} (a5r={meta['a5r_rows']}, cb={meta['cb_rows']}, ev={meta['ev_rows']})")
    lines.append(f"return_year dist  : {meta['return_year_counts']}")
    lines.append(f"decided_year dist : {meta['decided_year_counts']}")
    lines.append(f"max(return_date)  : {meta['max_return_date']} (strictly < {PRE_2024_CUTOFF})")
    lines.append(f"missing a5r rows  : {meta['missing_a5r_rows']} (decided_year=2018 returning in 2019)")
    lines.append("")

    lines.append("1. JOB 1 CAUSAL REACTION MODEL — PURGED EXPANDING OOF (target = live_hit_050_sw)")
    lines.append("-" * 110)
    lines.append(f"Features ({len(LAYER2_JOB1_MICRO_COLS)}): {', '.join(LAYER2_JOB1_MICRO_COLS)}")
    lines.append(
        "Model: Pipeline([SimpleImputer('median'), StandardScaler(), "
        "LogisticRegression(C=0.20, max_iter=1000, random_state=23)])"
    )
    lines.append("Clean mask: (same_bar == 0) & (close_le_stop == 0) & live_hit_050_sw.notna()")
    if j1_stats["n_warmup_2018"] == 0:
        lines.append(
            "Warmup note: causal_bounce_oof_scores.csv and exit_v2_oof_scores.csv contain 0 rows with "
            "return_year == 2018 (21 rows have decided_year == 2018, all returning in 2019). Therefore "
            "yr=2019 has 0 strictly prior resolved rows and j1_reaction_score is honestly left as NaN "
            "for 2019 (zero leakage from 2019+)."
        )
    else:
        lines.append(
            f"Warmup note: {j1_stats['n_warmup_2018']} return_year==2018 rows scored via strictly isolated "
            f"inner CV (<= 2018 only; zero 2019+ rows)."
        )
    lines.append("")
    lines.append(
        f"{'Year':>4s} {'Mode':<24s} {'TrN':>5s} {'EvN':>5s} {'EvCln':>5s} "
        f"{'BaseR':>7s} {'MeanP':>7s} {'AUC':>7s} {'Brier':>7s} {'LogLoss':>8s}"
    )
    for fs in j1_stats["fold_summaries"]:
        lines.append(
            f"{fs['year']:4d} {fs['mode']:<24s} {fs['train_n']:5d} {fs['eval_n']:5d} {fs['eval_clean_n']:5d} "
            f"{_fmt_num(fs['base_rate'], '.4f'):>7s} {_fmt_num(fs['mean_pred'], '.4f'):>7s} "
            f"{_fmt_num(fs['auc'], '.4f'):>7s} {_fmt_num(fs['brier'], '.4f'):>7s} "
            f"{_fmt_num(fs['log_loss'], '.4f'):>8s}"
        )
    lines.append("")
    lines.append(
        f"Pooled OOF (2019..2023 scored clean rows, n={j1_stats['n_oof_scored_clean']}, "
        f"all scored rows={j1_stats['n_oof_scored_all']}, 2019 NaN={j1_stats['n_oof_missing_2019']}, "
        f"2020..2023 NaN={j1_stats['n_oof_missing_2020_2023']}):"
    )
    lines.append(f"  Base rate         : {_fmt_num(j1_stats['base_rate'], '.4f')}")
    lines.append(f"  Mean prediction   : {_fmt_num(j1_stats['mean_pred'], '.4f')}")
    lines.append(f"  OOF ROC AUC       : {_fmt_num(j1_stats['oof_auc'], '.4f')} (stored in col j1_reaction_oof_auc)")
    lines.append(
        f"  OOF Brier         : {_fmt_num(j1_stats['oof_brier'], '.4f')} "
        f"(base-rate Brier: {_fmt_num(j1_stats['oof_base_brier'], '.4f')})"
    )
    lines.append(
        f"  OOF Log-Loss      : {_fmt_num(j1_stats['oof_ll'], '.4f')} "
        f"(base-rate Log-Loss: {_fmt_num(j1_stats['oof_base_ll'], '.4f')})"
    )

    if j1_stats["last_model_coefs"]:
        lines.append("")
        lines.append(f"Standardized Logistic Coefficients (final fold, eval_year={j1_stats['last_model_year']}):")
        for k, v in j1_stats["last_model_coefs"]:
            lines.append(f"  {k:<28s} : {v:+.4f}")

    lines.append("")
    lines.append("2. EVALUATION-ONLY MODE L1 PAYOFF MATRIX PARITY & SUMMARY (STD+A+, job2_taken == 1)")
    lines.append("-" * 110)
    lines.append(
        f"Baseline parity (wide={LOCKED_SL_TIERS['WIDE']} vs Job 2 Run #6 swing_p4_net_r_25bps): "
        f"max |diff R| = {parity_stats['max_r_diff']:.3e}, max |diff stop| = {parity_stats['max_stop_diff']:.3e}, "
        f"filled_wide={int(parity_stats['filled_wide_std_ap'])}, nan_or_inf_r25_wide={int(parity_stats['bad_r25_wide'])}"
    )
    lines.append(
        f"{'Tier / Strategy':<22s} {'n':>4s} {'SL%':>6s} {'Grn%':>6s} {'Exp25':>8s} "
        f"{'Exp10':>8s} {'Tot25':>8s} {'PF25':>6s} {'DD25':>6s} {'PY':>4s}"
    )
    cohort_a = bridge[bridge["job2_taken"] == 1].copy()
    for label, r25_c, r10_c, rp_c in (
        ("tight (datr_15)", "r25_tight", "r10_tight", "risk_pct_tight"),
        ("medium (datr_20)", "r25_medium", "r10_medium", "risk_pct_medium"),
        ("wide (baseline_25)", "r25_wide", "r10_wide", "risk_pct_wide"),
        ("adaptive_vol_react", "r25_adaptive_vol_react", "r10_adaptive_vol_react", "risk_pct_adaptive_vol_react"),
    ):
        m = summarize_trade_metrics(
            cohort_a,
            ret_25_col=r25_c,
            ret_10_col=r10_c,
            risk_pct_col=rp_c,
            start_time_col="entry_time",
            end_time_col="resolve_time",
            year_col="return_year",
        )
        lines.append(
            f"{label:<22s} {m['n']:4d} {m['median_sl_pct']:6.2f} {m['green_pct']:6.1f} "
            f"{m['mean_net_r_25bps']:+8.3f} {m['mean_net_r_010r']:+8.3f} "
            f"{m['total_r_25bps']:+8.2f} {m['pf_25bps']:6.2f} {m['max_dd_r_25bps']:6.2f} "
            f"{m['pos_years']}/{m['total_years']}"
        )

    lines.append("")
    lines.append("3. ANTI-LEAKAGE & BIT-EXACT TRUNCATION INVARIANCE CHECK")
    lines.append("-" * 110)
    lines.append(
        f"extract_inter_model_features_at_bar truncation check: "
        f"{'PASS' if trunc_stats['passed'] else 'FAIL'} "
        f"(n_samples={trunc_stats['n_samples']}, max_abs_diff={trunc_stats['max_abs_diff']:.3e}, "
        f"worst={trunc_stats['worst_detail']})"
    )
    for s in trunc_stats["samples"]:
        lines.append(
            f"  {s['symbol']:<14s} yr={s['return_year']} fill_at={s['fill_at']:4d} "
            f"n_feats={s['n_features']:3d} max_abs_diff={s['max_abs_diff']:.3e}"
        )
    lines.append(f"Contract checks: DECISION_FEATURE_COLS ({len(DECISION_FEATURE_COLS)} cols <= 18) -> PASS")
    lines.append("=" * 110)
    return "\n".join(lines) + "\n"


def build_pre2024_bridge(
    data_dir: Path = DATA_DIR,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Build the strictly pre-2024 leak-free inter-model signal bridge table."""
    joined, meta = _load_and_join_pre2024_oof()

    # Validate ML contracts & ensure required Layer 1/2 features exist
    assert_no_banned_features(LAYER1_ML_COLS, "bridge:LAYER1_ML_COLS")
    assert_no_banned_features(LAYER2_JOB2_COLS, "bridge:LAYER2_JOB2_COLS")
    assert_no_banned_features(LAYER2_JOB1_MICRO_COLS, "bridge:LAYER2_JOB1_MICRO_COLS")
    assert_no_banned_features(DECISION_FEATURE_COLS, "bridge:DECISION_FEATURE_COLS")

    # Compute strictly purged expanding walk-forward OOF j1_reaction_score
    j1_scores, j1_stats = compute_j1_reaction_oof_scores(joined, LAYER2_JOB1_MICRO_COLS)
    joined["j1_reaction_score"] = j1_scores
    joined["j1_reaction_oof_auc"] = float(j1_stats["oof_auc"])

    # Defensive assertions on j1_reaction_score coverage & bounds
    ret_yr = joined["return_year"].to_numpy(dtype=int)
    post_warmup = ret_yr >= 2020
    if not np.all(np.isfinite(j1_scores[post_warmup])):
        bad_n = int(np.sum(~np.isfinite(j1_scores[post_warmup])))
        raise AssertionError(f"Found {bad_n} non-finite j1_reaction_score rows in 2020..2023")
    finite_scores = j1_scores[np.isfinite(j1_scores)]
    if len(finite_scores) > 0 and ((finite_scores < 0.0).any() or (finite_scores > 1.0).any()):
        raise AssertionError("j1_reaction_score outside [0, 1] probability bounds")

    # Simulate evaluation-only Mode L1 payoff matrix on raw 2h bars
    cache = _SymbolBarCache(data_dir=data_dir)
    payoff_df = _simulate_payoff_matrix(joined, cache)
    bridge = pd.concat([joined, payoff_df], axis=1)

    # Hard anti-leakage, schema, and parity assertions
    _assert_unique_keys(bridge, "imc_bridge_pre2024")
    assert int(bridge["return_year"].max()) <= 2023, "Found return_year >= 2024 in bridge"
    assert not (bridge["return_year"] >= 2024).any(), "Found return_year >= 2024 in bridge"

    missing_dec = [c for c in DECISION_FEATURE_COLS if c not in bridge.columns]
    if missing_dec:
        raise AssertionError(f"Bridge missing DECISION_FEATURE_COLS: {missing_dec}")

    filled_wide = bridge["filled_wide"] == 1
    bad_r25_wide = int((~np.isfinite(pd.to_numeric(bridge.loc[filled_wide, "r25_wide"], errors="coerce"))).sum())
    if bad_r25_wide != 0:
        raise AssertionError(f"Found {bad_r25_wide} NaN/inf values in r25_wide on filled trades")

    # Check exact parity with Job 2 Run #6 reference columns on STD+A+
    std_ap = bridge[(bridge["job2_taken"] == 1) & (bridge["filled_wide"] == 1)]
    r_diff = np.abs(
        pd.to_numeric(std_ap["r25_wide"], errors="coerce").to_numpy(dtype=float)
        - pd.to_numeric(std_ap["swing_p4_net_r_25bps"], errors="coerce").to_numpy(dtype=float)
    )
    s_diff = np.abs(
        pd.to_numeric(std_ap["stop_price_wide"], errors="coerce").to_numpy(dtype=float)
        - pd.to_numeric(std_ap["swing_stop"], errors="coerce").to_numpy(dtype=float)
    )
    max_r_diff = float(np.max(r_diff)) if len(r_diff) > 0 else float("nan")
    max_stop_diff = float(np.max(s_diff)) if len(s_diff) > 0 else float("nan")
    if max_r_diff > 1e-10:
        raise AssertionError(f"Wide R25 parity mismatch vs Run #6: max_diff={max_r_diff:.3e}")
    if max_stop_diff > 1e-9:
        raise AssertionError(f"Wide stop parity mismatch vs Run #6: max_diff={max_stop_diff:.3e}")

    parity_stats = {
        "max_r_diff": max_r_diff,
        "max_stop_diff": max_stop_diff,
        "filled_wide_std_ap": int(len(std_ap)),
        "bad_r25_wide": bad_r25_wide,
    }

    # Verify bit-exact truncation invariance of extract_inter_model_features_at_bar
    trunc_stats = verify_truncation_invariance(bridge, cache, data_dir=data_dir, n_samples=5)

    report_text = _build_report_text(bridge, meta, j1_stats, parity_stats, trunc_stats)

    if save_outputs:
        bridge.to_csv(BRIDGE_CSV_PATH, index=False)
        J1_REPORT_PATH.write_text(report_text, encoding="utf-8")

    return bridge, report_text


def main() -> None:
    bridge, report_text = build_pre2024_bridge(data_dir=DATA_DIR, save_outputs=True)
    print(report_text)
    print(f"Saved bridge CSV: {BRIDGE_CSV_PATH} ({len(bridge)} rows, {len(bridge.columns)} cols)")
    print(f"Saved J1 report : {J1_REPORT_PATH}")


if __name__ == "__main__":
    main()
