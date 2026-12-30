"""Phase 4: Exit Engine V4 — Pure Post-Touch Mechanical Dual Swing Exits & Inner-CV CQR MFE (Run #6).

Run #6 Simplifications & Upgrades over Run #5:
  1. Preserves 100% of Run #5's Pure Post-Touch Anti-Leakage Contract (`j >= fill_idx + 1`,
     zero reading of `bars[fill_idx].high`, verified by Gate 0 Check 8a mutation invariance).
  2. Replaces Run #5's 5 noisy ~0.48-AUC ML exit-routing classifiers with clean, zero-overfitting
     mechanical dual customer profiles + fold-causal empirical survival baselines:
     - **`P4_SWING_SAFE` (Locked Default):** Exact frozen `swing_p4_cfg` (`2.5x dATR SL / 0.50R Lock
       + BE + 0.75R Chandelier -> 3.0R Cap`, zero noisy ML cap-switching!).
     - **`P3_SWING_RUNNER` (Max-ExpR Profile):** Constant-geometry `2.0x dATR SL -> 1.5R TP`.
  3. Retains full-sample 5-fold Inner-CV CQR Live MFE Quantiles (`q25 / q50 / q75`) on strictly
     market-neutral `EXIT_CURATED_FEATURES` (removing raw macro breadth/vol levels) — verified on
     Run #5 Holdout (`28.1% / 50.8% / 78.5%`) as an informative upside-range forecast!
  4. Cuts honest `n_trials_exit` cleanly down to `2` (`P4_SWING_SAFE` & `P3_SWING_RUNNER`).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
DEPS = HERE / "deps"
RL = HERE.parents[1]
if not (RL / "entry.py").exists():
    for parent in HERE.parents:
        if (parent / "entry.py").exists():
            RL = parent
            break
for p in (str(RL), str(DEPS), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Model.load import Bar, csv_path, load_bars  # noqa: E402
from anchors_sim import (  # noqa: E402
    COST_BPS_ROUNDTRIP,
    COST_R,
    COST_R_STRESS,
    MAX_RR_CAP,
    SWING_DEFAULT_CAP_R,
    SWING_DEFAULT_LOCK_R,
    SWING_DEFAULT_SL_DATR_K,
    SWING_DEFAULT_TRAIL_R,
    SWING_MAX_HOLD_BARS,
    SWING_RUNNER_SL_DATR_K,
    SWING_RUNNER_TP_R,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    compute_swing_levels,
    simulate_live_swing_p4,
    simulate_live_swing_runner,
)
from approach_features import (  # noqa: E402
    FORBIDDEN_CAUSAL_COLS,
    build_nifty_regime_series,
)
from quant_ml_utils import (  # noqa: E402
    HMM_FEATURE_COLS,
    CausalMarketHMM,
    apply_cqr_offsets,
    attach_hmm_features_to_frame,
    compute_portfolio_stats,
    compute_recency_weights,
    fit_inner_cv_cqr_offsets,
    simulate_capped_concurrency,
)
from train_a5r import (  # noqa: E402
    fit_binary_ensemble,
    fit_quantile_ensemble,
)
from train_causal_bounce import (  # noqa: E402
    MACRO_LEVEL_BAN_COLS,
    MAX_OPEN_POSITIONS,
    SWING_GEOMETRY_CHEAT_COLS,
    month_block_ci,
)

CB_OOF_PATH = HERE / "causal_bounce_oof_scores.csv"
CB_PRE2024_PATH = HERE / "causal_bounce_pre2024.csv"
CB_CFG_PATH = HERE / "causal_bounce_config.json"
OUT_OOF = HERE / "exit_v2_oof_scores.csv"
OUT_CONFIG = HERE / "exit_v2_config.json"
OUT_REPORT = HERE / "exit_v2_oof_report.txt"

CUTOFF_YEAR = 2024
MFE_QUANTILES = (0.25, 0.50, 0.75)

SWING_EXIT_ACTIONS = (
    "swing_safe_mech",
    "swing_safe_cap200",
    "swing_safe_cap250",
    "swing_safe_cap350",
    "swing_runner_fixed150",
    "swing_runner_trail100",
)

ACTION_LABELS = {
    "swing_safe_mech": "P4 Safe (Mechanical): 50% Lock + BE + 0.75R Chandelier -> Frozen Cap",
    "swing_safe_cap200": "P4 Safe: 50% Lock + BE + 0.75R Chandelier -> 2.0R Cap",
    "swing_safe_cap250": "P4 Safe: 50% Lock + BE + 0.75R Chandelier -> 2.5R Cap",
    "swing_safe_cap350": "P4 Safe: 50% Lock + BE + 0.75R Chandelier -> 3.5R Cap",
    "swing_runner_fixed150": "P3 Runner (Mechanical): 2.0x dATR SL -> Constant 1.5R (~3.0x dATR) TP",
    "swing_runner_trail100": "P3 Runner: 2.0x dATR SL -> 1.0R Trail (armed +1R) -> 2.5R Cap",
}

# Dedicated Market-Neutral Exit V4 Curated Features (ZERO raw macro breadth/vol levels!)
EXIT_CURATED_FEATURES: tuple[str, ...] = (
    # Stock HTF trend & relative strength
    "cb_d_above_ema200",
    "cb_d_ema50_gt_ema200",
    "cb_d_ema200_dist_atr",
    "daily_ema20_above",
    "daily_ema20_dist_atr",
    "daily_ema50_dist_atr",
    "weekly_ema20_above",
    "weekly_ema20_dist_atr",
    "monthly_ema20_dist_atr",
    "ema50_slope10_atr",
    "stock_rel_ret4_atr",
    "stock_rel_ret20_atr",
    "atr_pctile_100",
    "close_to_20d_high_atr",
    "close_to_ema50_atr",
    # Overhead room & swing structure
    "cb_close_to_sh20_atr",
    "cb_runner_to_sh60_r",
    "cb_ema20_blocks_runner",
    "cb_ema50_blocks_runner",
    # Zone & approach quality
    "p_accept",
    "is_dbr",
    "zone_height_datr",
    "leg_out_thrust_datr",
    "path_approach",
    "path_down_share",
    "appr_drop_5b_atr",
    "vol_ratio_2h",
    "days_since_zone",
    # Touch & orderflow continuation drivers
    "touch_absorption",
    "touch_delta_over_vol",
    "touch_imb_share",
    "cb_close_above_entry_r",
    "cb_touch_body_pct",
    "touch_wick_rej_ratio",
    "penetration_r",
)


def select_exit_curated_features(df: pd.DataFrame, include_hmm: bool = False) -> list[str]:
    """Select dedicated market-neutral Exit V4 features (strictly bans geometry cheats & raw macro levels)."""
    cols = [
        c
        for c in EXIT_CURATED_FEATURES
        if c in df.columns
        and c not in FORBIDDEN_CAUSAL_COLS
        and c not in SWING_GEOMETRY_CHEAT_COLS
        and c not in MACRO_LEVEL_BAN_COLS
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if include_hmm:
        for h in HMM_FEATURE_COLS:
            if h in df.columns and h not in cols:
                cols.append(h)
    bad = (
        (set(cols) & FORBIDDEN_CAUSAL_COLS)
        | (set(cols) & SWING_GEOMETRY_CHEAT_COLS)
        | (set(cols) & MACRO_LEVEL_BAN_COLS)
    )
    assert not bad, f"FORBIDDEN / GEOMETRY-CHEAT / MACRO-LEVEL COLS LEAKED INTO EXIT FEATURES: {bad}"
    return cols


def select_continuation_features(all_feats: list[str]) -> list[str]:
    """Backward-compatible wrapper filtering continuation-safe features."""
    allowed = set(EXIT_CURATED_FEATURES) | set(HMM_FEATURE_COLS)
    keep = [c for c in all_feats if c in allowed and c not in FORBIDDEN_CAUSAL_COLS and c not in SWING_GEOMETRY_CHEAT_COLS]
    return keep if len(keep) >= 15 else [c for c in all_feats if c not in FORBIDDEN_CAUSAL_COLS and c not in SWING_GEOMETRY_CHEAT_COLS]


# ---------------------------------------------------------------------------
# Strictly Post-Touch Survival Labels & Dual Swing Action Payoffs (j >= fill_idx + 1)
# ---------------------------------------------------------------------------

def compute_post_touch_exit_labels(
    bars: Sequence[Bar],
    fill_idx: int,
    a5r_stop: float,
    true_zone_low: float,
    datr_fill: float,
    swing_p4_cfg: dict[str, float] | None = None,
    swing_runner_cfg: dict[str, float] | None = None,
    max_hold_bars: int = SWING_MAX_HOLD_BARS,
) -> dict[str, float]:
    """Compute PURE POST-TOUCH survival labels, live MFE, and dual swing action payoffs.

    STRICT ANTI-PRE-HIT CONTRACT:
      - Loops strictly from `j = fill_idx + 1` onward (anchored to `next_bar_open` and `swing_stop`).
      - NEVER reads `bars[fill_idx].high` or `bars[fill_idx].low`!
      - Mutating `bars[fill_idx].high = 1e6` leaves EVERY returned field bit-identical (`0.0` diff).
    """
    p4_c = swing_p4_cfg or {
        "sl_datr_k": SWING_DEFAULT_SL_DATR_K,
        "lock_r": SWING_DEFAULT_LOCK_R,
        "trail_r": SWING_DEFAULT_TRAIL_R,
        "cap_r": SWING_DEFAULT_CAP_R,
    }
    run_c = swing_runner_cfg or {
        "sl_datr_k": SWING_RUNNER_SL_DATR_K,
        "tp_r": SWING_RUNNER_TP_R,
    }

    empty: dict[str, float] = {
        "live_hit_050_sw": np.nan,
        "live_hit_100_sw": np.nan,
        "live_hit_150_sw": np.nan,
        "live_hit_200_sw": np.nan,
        "live_hit_100_given_050": np.nan,
        "live_hit_150_given_050": np.nan,
        "live_hit_200_given_100": np.nan,
        "live_rev_given_050": np.nan,
        "live_mfe_pre_stop_r": np.nan,
    }
    for act in SWING_EXIT_ACTIONS:
        empty[f"r25_{act}"] = np.nan
        empty[f"r10_{act}"] = np.nan

    n = len(bars)
    if fill_idx < 0 or fill_idx + 1 >= n:
        return empty

    touch_close = float(bars[fill_idx].close)
    if touch_close <= float(a5r_stop):
        return empty

    sl_k = float(p4_c["sl_datr_k"])
    lock_r = float(p4_c["lock_r"])
    trail_r = float(p4_c["trail_r"])

    planned = compute_swing_levels(
        live_entry=touch_close,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        datr_fill=datr_fill,
        sl_datr_k=sl_k,
        lock_r=lock_r,
        trail_r=trail_r,
        cap_r=float(p4_c["cap_r"]),
    )
    entry_idx = fill_idx + 1
    live_entry = float(bars[entry_idx].open)
    if live_entry <= planned["swing_stop"] or live_entry >= planned["swing_lock_price"]:
        return empty

    lvl = compute_swing_levels(
        live_entry=live_entry,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        datr_fill=datr_fill,
        sl_datr_k=sl_k,
        lock_r=lock_r,
        trail_r=trail_r,
        cap_r=float(p4_c["cap_r"]),
    )
    stop_p = lvl["swing_stop"]
    risk = lvl["swing_risk"]

    lvl_050 = live_entry + 0.50 * risk
    lvl_100 = live_entry + 1.00 * risk
    lvl_150 = live_entry + 1.50 * risk
    lvl_200 = live_entry + 2.00 * risk

    hit_050 = 0.0
    hit_100 = 0.0
    hit_150 = 0.0
    hit_200 = 0.0
    rev_given_050 = np.nan
    max_high_pre_stop = live_entry

    # STRICT POST-TOUCH LOOP: starts at j = fill_idx + 1 (NEVER touches bars[fill_idx].high!)
    end_j = min(n, entry_idx + int(max_hold_bars))
    for j in range(entry_idx, end_j):
        bj = bars[j]
        lo = float(bj.low)
        hi = float(bj.high)

        # Conservative stop-first tie-breaking before crediting any upside on bar j
        if lo <= stop_p:
            if hit_050 == 1.0 and hit_100 == 0.0 and np.isnan(rev_given_050):
                rev_given_050 = 1.0
            break

        # If +0.50R was already hit on an EARLIER bar, check whether price reversed back to BE
        # before reaching +1.00R!
        if hit_050 == 1.0 and hit_100 == 0.0 and np.isnan(rev_given_050) and lo <= live_entry:
            rev_given_050 = 1.0

        if hi > max_high_pre_stop:
            max_high_pre_stop = hi
        if hi >= lvl_050:
            hit_050 = 1.0
        if hi >= lvl_100:
            hit_100 = 1.0
            if np.isnan(rev_given_050):
                rev_given_050 = 0.0
        if hi >= lvl_150:
            hit_150 = 1.0
        if hi >= lvl_200:
            hit_200 = 1.0

    # If +0.50R hit and never hit +1.00R or BE within hold window, record non-reversal (0.0)
    if hit_050 == 1.0 and np.isnan(rev_given_050):
        rev_given_050 = 0.0

    live_mfe = float(np.clip((max_high_pre_stop - live_entry) / risk, 0.0, 10.0))

    out: dict[str, float] = {
        "live_hit_050_sw": hit_050,
        "live_hit_100_sw": hit_100,
        "live_hit_150_sw": hit_150,
        "live_hit_200_sw": hit_200,
        "live_hit_100_given_050": hit_100 if hit_050 == 1.0 else np.nan,
        "live_hit_150_given_050": hit_150 if hit_050 == 1.0 else np.nan,
        "live_hit_200_given_100": hit_200 if hit_100 == 1.0 else np.nan,
        "live_rev_given_050": rev_given_050,
        "live_mfe_pre_stop_r": live_mfe,
    }

    # Exact bar-by-bar net returns (BOTH 25 bps & 0.10R stress) for mechanical & cap swing exit actions
    frozen_cap = float(p4_c.get("cap_r", SWING_DEFAULT_CAP_R))
    for act, cap_val in (
        ("swing_safe_mech", frozen_cap),
        ("swing_safe_cap200", 2.00),
        ("swing_safe_cap250", 2.50),
        ("swing_safe_cap350", 3.50),
    ):
        sim = simulate_live_swing_p4(
            bars=bars,
            fill_at=fill_idx,
            a5r_stop=a5r_stop,
            true_zone_low=true_zone_low,
            datr_fill=datr_fill,
            sl_datr_k=sl_k,
            lock_r=lock_r,
            trail_r=trail_r,
            cap_r=cap_val,
            max_hold_bars=max_hold_bars,
            cost_bps=COST_BPS_ROUNDTRIP,
            cost_r_stress=COST_R_STRESS,
        )
        out[f"r25_{act}"] = float(sim["net_r_25bps"]) if sim["filled"] == 1 else np.nan
        out[f"r10_{act}"] = float(sim["net_r_010r"]) if sim["filled"] == 1 else np.nan

    sim_run_fix = simulate_live_swing_runner(
        bars=bars,
        fill_at=fill_idx,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        datr_fill=datr_fill,
        sl_datr_k=float(run_c["sl_datr_k"]),
        tp_r=float(run_c["tp_r"]),
        trail_r=None,
        max_hold_bars=max_hold_bars,
        cost_bps=COST_BPS_ROUNDTRIP,
        cost_r_stress=COST_R_STRESS,
    )
    out["r25_swing_runner_fixed150"] = float(sim_run_fix["net_r_25bps"]) if sim_run_fix["filled"] == 1 else np.nan
    out["r10_swing_runner_fixed150"] = float(sim_run_fix["net_r_010r"]) if sim_run_fix["filled"] == 1 else np.nan

    sim_run_tr = simulate_live_swing_runner(
        bars=bars,
        fill_at=fill_idx,
        a5r_stop=a5r_stop,
        true_zone_low=true_zone_low,
        datr_fill=datr_fill,
        sl_datr_k=float(run_c["sl_datr_k"]),
        tp_r=2.50,
        trail_r=1.00,
        max_hold_bars=max_hold_bars,
        cost_bps=COST_BPS_ROUNDTRIP,
        cost_r_stress=COST_R_STRESS,
    )
    out["r25_swing_runner_trail100"] = float(sim_run_tr["net_r_25bps"]) if sim_run_tr["filled"] == 1 else np.nan
    out["r10_swing_runner_trail100"] = float(sim_run_tr["net_r_010r"]) if sim_run_tr["filled"] == 1 else np.nan

    return out


def compute_legacy_plan_hit_075(
    bars: Sequence[Bar],
    fill_idx: int,
    entry: float,
    stop: float,
    target: float,
) -> float:
    """Separate diagnostic-only legacy `plan_hit_075_t1` (NEVER used for live exit training/routing)."""
    n = len(bars)
    if fill_idx < 0 or fill_idx >= n or not (stop < entry < target):
        return 0.0
    t075 = entry + 0.75 * (target - entry)
    for j in range(fill_idx, min(n, fill_idx + 160)):
        if float(bars[j].low) <= stop:
            return 0.0
        if float(bars[j].high) >= t075:
            return 1.0
    return 0.0


def attach_upside_labels(
    cb_df: pd.DataFrame,
    swing_p4_cfg: dict[str, float] | None = None,
    swing_runner_cfg: dict[str, float] | None = None,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Attach strictly post-touch Exit V3 survival labels, live MFE & dual swing action returns."""
    bar_cache: dict[str, list] = {}
    datr_cache: dict[str, np.ndarray] = {}
    extra: list[dict[str, Any]] = []

    for idx, r in cb_df.iterrows():
        sym = str(r["symbol"])
        if sym not in bar_cache:
            p = (data_dir / f"NSE_{sym}_2hour.csv") if data_dir is not None else csv_path(sym)
            b_list = load_bars(p)
            bar_cache[sym] = b_list
            a2h = compute_causal_atr2h_series(b_list)
            datr_cache[sym] = compute_causal_datr_series(b_list, a2h)

        bars = bar_cache[sym]
        fi = int(r["fill_index"])
        a_stop = float(r["a5r_stop"])
        t_low = float(r["true_zone_low"]) if ("true_zone_low" in r and pd.notna(r["true_zone_low"])) else a_stop
        d_fill = float(r["fill_datr"]) if ("fill_datr" in r and pd.notna(r["fill_datr"])) else float(datr_cache[sym][min(fi, len(bars) - 1)])

        res = compute_post_touch_exit_labels(
            bars=bars,
            fill_idx=fi,
            a5r_stop=a_stop,
            true_zone_low=t_low,
            datr_fill=d_fill,
            swing_p4_cfg=swing_p4_cfg,
            swing_runner_cfg=swing_runner_cfg,
        )
        res["plan_hit_075_t1"] = compute_legacy_plan_hit_075(
            bars, fi, float(r["a5r_eff_entry"]), a_stop, float(r["a5r_target"])
        )
        res["_row_idx"] = idx
        extra.append(res)

    edf = pd.DataFrame(extra).set_index("_row_idx")
    return cb_df.join(edf)


# ---------------------------------------------------------------------------
# Monotonic Post-Touch Survival Chaining, Live Runner Score & Dual Exit Routing
# ---------------------------------------------------------------------------

def chain_live_survival_probs(
    p_050: np.ndarray,
    p_100_g050: np.ndarray,
    p_150_g050: np.ndarray,
    p_200_g100: np.ndarray,
    stopped_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Chain strictly monotonic post-touch swing survival probabilities: `0.5R >= 1.0R >= 1.5R >= 2.0R`."""
    st = np.asarray(stopped_mask, dtype=bool)
    p050 = np.where(st, 0.0, np.clip(np.asarray(p_050, dtype=float), 0.0, 1.0))
    c100 = np.where(st, 0.0, np.clip(np.asarray(p_100_g050, dtype=float), 0.0, 1.0))
    c150 = np.where(st, 0.0, np.minimum(c100, np.clip(np.asarray(p_150_g050, dtype=float), 0.0, 1.0)))
    c200_g100 = np.where(st, 0.0, np.clip(np.asarray(p_200_g100, dtype=float), 0.0, 1.0))

    p100 = p050 * c100
    p150 = p050 * c150
    p200 = np.minimum(p150, p100 * c200_g100)
    return {
        "p_live_050_sw": p050,
        "p_live_100_sw": p100,
        "p_live_150_sw": p150,
        "p_live_200_sw": p200,
        "p_live_100_given_050": c100,
        "p_live_150_given_050": c150,
        "p_live_200_given_100": c200_g100,
    }


def chain_survival_probs(
    p_100: np.ndarray,
    p_075_raw: np.ndarray,
    p_150_g: np.ndarray,
    p_200_g: np.ndarray,
    p_250_g: np.ndarray,
    stopped_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Backward-compatible 5-point monotonic survival chaining helper."""
    p100 = np.where(stopped_mask, 0.0, np.clip(p_100, 0.0, 1.0))
    p075 = np.where(stopped_mask, 0.0, np.maximum(p100, np.clip(p_075_raw, 0.0, 1.0)))
    c150 = np.where(stopped_mask, 0.0, np.clip(p_150_g, 0.0, 1.0))
    c200 = np.where(stopped_mask, 0.0, np.minimum(c150, np.clip(p_200_g, 0.0, 1.0)))
    c250 = np.where(stopped_mask, 0.0, np.minimum(c200, np.clip(p_250_g, 0.0, 1.0)))
    return {
        "p_075_t1": p075,
        "p_100_t1": p100,
        "p_150_t1": p100 * c150,
        "p_200_t1": p100 * c200,
        "p_250_t1": p100 * c250,
        "p_150_given_t1": c150,
        "p_200_given_t1": c200,
        "p_250_given_t1": c250,
    }


def compute_runner_score(
    p_100_g050: np.ndarray,
    p_150_g050: np.ndarray,
    p_rev_g050: np.ndarray,
    live_mfe_q50: np.ndarray,
    stopped_mask: np.ndarray,
) -> np.ndarray:
    """Live-anchored post-touch runner score in `[0, 1]` (NEVER anchored to Plan T1 or a5r_rr!)."""
    rev_safety = np.clip(1.0 - np.asarray(p_rev_g050, dtype=float), 0.0, 1.0)
    mfe_norm = np.clip(np.asarray(live_mfe_q50, dtype=float) / 2.5, 0.0, 1.0)
    cont_p = 0.50 * np.asarray(p_100_g050, dtype=float) + 0.50 * np.asarray(p_150_g050, dtype=float)
    raw = 0.35 * rev_safety + 0.35 * mfe_norm + 0.30 * cont_p
    return np.where(np.asarray(stopped_mask, dtype=bool), 0.0, np.clip(raw, 0.0, 1.0))


def apply_exit_policy(df: pd.DataFrame, policy: str, params: dict[str, Any]) -> np.ndarray:
    """Route each trade to its swing exit action under `P4_SWING_SAFE`, `P3_SWING_RUNNER`, or `P0_SWING_BASE`."""
    n = len(df)
    if policy == "P0_SWING_BASE":
        return np.full(n, "swing_safe_mech", dtype=object)

    if policy == "P4_SWING_SAFE":
        # Run #6 clean mechanical default: exact frozen `swing_p4_cfg` (zero noisy ML cap-switching!)
        if str(params.get("mode", "mechanical")) == "mechanical":
            return np.full(n, "swing_safe_mech", dtype=object)
        rs = df["runner_score"].to_numpy(float)
        pr = df["p_live_rev_given_050"].to_numpy(float)
        c_mid = float(params["c_mid"])
        c_hi = float(params["c_hi"])
        rev_hi = float(params.get("rev_hi", 0.85))
        acts = np.full(n, "swing_safe_cap250", dtype=object)
        for i in range(n):
            if pr[i] >= rev_hi or rs[i] < c_mid:
                acts[i] = "swing_safe_cap200"
            elif rs[i] >= c_hi:
                acts[i] = "swing_safe_cap350"
            else:
                acts[i] = "swing_safe_cap250"
        return acts

    if policy == "P3_SWING_RUNNER":
        mode = str(params.get("mode", "fixed150"))
        if mode == "fixed150":
            return np.full(n, "swing_runner_fixed150", dtype=object)
        rs = df["runner_score"].to_numpy(float)
        c_trail = float(params.get("c_trail", 0.70))
        acts = np.where(rs >= c_trail, "swing_runner_trail100", "swing_runner_fixed150").astype(object)
        return acts

    raise ValueError(f"Unknown Exit policy: {policy}")


def compute_empirical_survival_rates(df: pd.DataFrame) -> dict[str, float]:
    """Compute strictly monotonic empirical post-touch survival rates on training rows."""
    ok = (
        (df["same_bar"].to_numpy(int) == 0)
        & (df["close_le_stop"].to_numpy(int) == 0)
        & (df["swing_p4_filled"].to_numpy(int) == 1)
        & df["live_hit_050_sw"].notna().to_numpy()
    )
    sub = df.loc[ok]
    if len(sub) < 10:
        return {
            "p_050": 0.72,
            "p_100_g050": 0.65,
            "p_150_g050": 0.45,
            "p_200_g100": 0.50,
            "p_rev_g050": 0.35,
        }
    p050 = float(sub["live_hit_050_sw"].mean())
    s050 = sub[sub["live_hit_050_sw"] == 1.0]
    s100 = sub[sub["live_hit_100_sw"] == 1.0]
    srev = sub[sub["live_rev_given_050"].notna()]

    c100 = float(s050["live_hit_100_given_050"].mean()) if len(s050) >= 5 else 0.65
    c150 = float(s050["live_hit_150_given_050"].mean()) if len(s050) >= 5 else 0.45
    c150 = min(c150, c100)
    c200 = float(s100["live_hit_200_given_100"].mean()) if len(s100) >= 5 else 0.50
    prev = float(srev["live_rev_given_050"].mean()) if len(srev) >= 5 else 0.35
    return {
        "p_050": round(float(np.clip(p050, 0.05, 0.95)), 5),
        "p_100_g050": round(float(np.clip(c100, 0.05, 0.95)), 5),
        "p_150_g050": round(float(np.clip(c150, 0.05, 0.95)), 5),
        "p_200_g100": round(float(np.clip(c200, 0.05, 0.95)), 5),
        "p_rev_g050": round(float(np.clip(prev, 0.05, 0.95)), 5),
    }


def lookup_action_returns(df: pd.DataFrame, actions: np.ndarray, cost_mode: str = "r25") -> np.ndarray:
    """Lookup exact simulated net R (`r25` = 25 bps realistic, `r10` = 0.10R stress) for each action."""
    out = np.full(len(df), np.nan, dtype=float)
    for act in np.unique(actions):
        col = f"{cost_mode}_{act}"
        if col in df.columns:
            m = actions == act
            out[m] = df.loc[m, col].to_numpy(float)
    return out


def optimize_exit_policies_oof(oof_df: pd.DataFrame) -> tuple[dict[str, Any], int]:
    """Lock clean mechanical dual swing exit profiles (`P4_SWING_SAFE` & `P3_SWING_RUNNER`) — zero noisy ML routing."""
    pr = oof_df["p_live_rev_given_050"].to_numpy(float) if "p_live_rev_given_050" in oof_df.columns else np.array([0.35])
    pr_ok = pr[np.isfinite(pr)]
    rev_q50 = float(np.nanquantile(pr_ok, 0.50)) if len(pr_ok) else 0.35
    rev_q75 = float(np.nanquantile(pr_ok, 0.75)) if len(pr_ok) else 0.45

    all_policies: dict[str, dict[str, Any]] = {
        "P4_SWING_SAFE": {"mode": "mechanical"},
        "P3_SWING_RUNNER": {"mode": "fixed150"},
    }
    selected_policy = "P4_SWING_SAFE"
    return (
        {
            "selected_policy": selected_policy,
            "selected_params": all_policies[selected_policy],
            "runner_policy": "P3_SWING_RUNNER",
            "runner_params": all_policies["P3_SWING_RUNNER"],
            "all_policies": all_policies,
            "rev_q50": round(rev_q50, 5),
            "rev_q75": round(rev_q75, 5),
            "cost_bps": COST_BPS_ROUNDTRIP,
            "cost_r_stress": COST_R_STRESS,
            "action_labels": ACTION_LABELS,
        },
        2,
    )


def run_oof_training() -> None:
    cb_pre = pd.read_csv(CB_PRE2024_PATH)
    cb_oof = pd.read_csv(CB_OOF_PATH)
    cb_cfg = json.loads(CB_CFG_PATH.read_text(encoding="utf-8"))

    swing_p4_cfg = cb_cfg["swing_p4_cfg"]
    swing_runner_cfg = cb_cfg["swing_runner_cfg"]

    keys = ["symbol", "decided_at", "zone_start", "zone_end"]
    merge_cols = [
        c
        for c in (
            "cb_p_bounce",
            "cb_live_p",
            "cb_swing_p4_p",
            "cb_swing_p4_ml_p",
            "cb_swing_p4_rank",
            "cb_swing_run_p",
            "cb_swing_ev_reg",
            "cb_swing_ev_cal",
            "cb_regime_pass",
            "cb_taken",
            "cb_tier",
            "cb_live_ev_proxy",
            "size_conviction_mult",
            "total_size_mult",
            "shap_top_reasons",
        )
        if c in cb_oof.columns
    ]
    full_pre = cb_pre.merge(cb_oof[keys + merge_cols], on=keys, how="left")
    print(f"[Exit V4 Run#6] Computing PURE post-touch (j >= fill_idx + 1) labels & mechanical swing payoffs ({len(full_pre)} rows)...")
    full_pre = attach_upside_labels(
        full_pre,
        swing_p4_cfg=swing_p4_cfg,
        swing_runner_cfg=swing_runner_cfg,
    )

    exit_feats = select_exit_curated_features(full_pre, include_hmm=False)
    eval_years = sorted(y for y in full_pre["return_year"].unique() if 2019 <= y < CUTOFF_YEAR)
    print(f"[Exit V4 Run#6] Market-neutral exit_feats={len(exit_feats)} | mechanical dual profiles + Inner-CV CQR Live MFE")

    oof_050 = np.full(len(full_pre), np.nan)
    oof_100_g = np.full(len(full_pre), np.nan)
    oof_150_g = np.full(len(full_pre), np.nan)
    oof_200_g = np.full(len(full_pre), np.nan)
    oof_rev = np.full(len(full_pre), np.nan)
    oof_mfe_raw = {q: np.full(len(full_pre), np.nan) for q in MFE_QUANTILES}

    for yr in eval_years:
        tr_open = (
            (full_pre["return_year"] < yr)
            & (full_pre["swing_outcome_known_year"] < yr)
            & (full_pre["same_bar"] == 0)
            & (full_pre["close_le_stop"] == 0)
            & (full_pre["swing_p4_filled"] == 1)
            & full_pre["live_hit_050_sw"].notna()
        )
        va_m = full_pre["return_year"] == yr

        # Fold-causal empirical survival baselines (zero noisy 0.48-AUC ML routing classifiers!)
        emp_yr = compute_empirical_survival_rates(full_pre.loc[tr_open])
        oof_050[va_m.to_numpy()] = emp_yr["p_050"]
        oof_100_g[va_m.to_numpy()] = emp_yr["p_100_g050"]
        oof_150_g[va_m.to_numpy()] = emp_yr["p_150_g050"]
        oof_200_g[va_m.to_numpy()] = emp_yr["p_200_g100"]
        oof_rev[va_m.to_numpy()] = emp_yr["p_rev_g050"]

        if tr_open.sum() < 40:
            for q in MFE_QUANTILES:
                oof_mfe_raw[q][va_m.to_numpy()] = 0.5 + 1.5 * q
            continue

        qm = []
        for q in MFE_QUANTILES:
            bq = fit_quantile_ensemble(
                full_pre.loc[tr_open, exit_feats],
                full_pre.loc[tr_open, "live_mfe_pre_stop_r"].to_numpy(float),
                q,
                full_pre.loc[va_m, exit_feats],
                n_estimators=240,
                use_xgb=False,
                clip_lo=0.0,
                clip_hi=10.0,
            )
            qm.append(bq["pred"])
        sm = np.sort(np.column_stack(qm), axis=1)
        for i_q, q in enumerate(MFE_QUANTILES):
            oof_mfe_raw[q][va_m.to_numpy()] = sm[:, i_q]

    eval_df = full_pre[full_pre["return_year"] >= 2019].copy().reset_index(drop=True)
    eval_idx = full_pre["return_year"].to_numpy() >= 2019
    stopped = eval_df["close_le_stop"].to_numpy(int) == 1

    surv = chain_live_survival_probs(
        p_050=oof_050[eval_idx],
        p_100_g050=oof_100_g[eval_idx],
        p_150_g050=oof_150_g[eval_idx],
        p_200_g100=oof_200_g[eval_idx],
        stopped_mask=stopped,
    )
    for k, v in surv.items():
        eval_df[k] = v
    eval_df["p_live_rev_given_050"] = np.where(stopped, 1.0, np.clip(oof_rev[eval_idx], 0.0, 1.0))

    # Full-Sample 5-Fold Inner-CV CQR for Live MFE q25/q50/q75 (strictly <= 2023 purged!)
    mfe_cqr_mask = (
        (full_pre["return_year"] < CUTOFF_YEAR)
        & (full_pre["swing_outcome_known_year"] <= CUTOFF_YEAR - 1)
        & (full_pre["same_bar"] == 0)
        & (full_pre["close_le_stop"] == 0)
        & (full_pre["swing_p4_filled"] == 1)
        & full_pre["live_mfe_pre_stop_r"].notna()
    )
    mfe_cqr_df = full_pre.loc[mfe_cqr_mask].reset_index(drop=True)
    frozen_emp_surv = compute_empirical_survival_rates(mfe_cqr_df)
    print(f"[Exit V4 Run#6] Calibrating Live MFE CQR via 5-fold inner CV on purged <=2023 rows (n={len(mfe_cqr_df)})...")

    def _fit_pred_mfe_q(X_f_tr, y_f_tr, alpha_q, X_f_va, sw_f_tr):
        bq = fit_quantile_ensemble(
            X_f_tr,
            y_f_tr,
            alpha=alpha_q,
            X_va=X_f_va,
            seeds=(23, 42),
            n_estimators=240,
            sample_weight=sw_f_tr,
            use_xgb=False,
            clip_lo=0.0,
            clip_hi=10.0,
        )
        return bq["pred"]

    cqr_mfe_cfg, cqr_mfe_diag = fit_inner_cv_cqr_offsets(
        X_cal=mfe_cqr_df[exit_feats],
        y_cal=mfe_cqr_df["live_mfe_pre_stop_r"].to_numpy(float),
        quantiles=MFE_QUANTILES,
        fit_predict_quantile_fn=_fit_pred_mfe_q,
        vol_scale=mfe_cqr_df["vol_ratio_2h"].to_numpy(float) if "vol_ratio_2h" in mfe_cqr_df.columns else None,
        n_splits=5,
        lo=0.0,
        hi=10.0,
        lower_quantiles=(0.25,),
    )

    for q in MFE_QUANTILES:
        eval_df[f"live_mfe_q{int(round(q * 100))}_raw"] = np.where(stopped, 0.0, oof_mfe_raw[q][eval_idx])
    q_mfe_all = {q: eval_df[f"live_mfe_q{int(round(q * 100))}_raw"].to_numpy(float) for q in MFE_QUANTILES}
    q_mfe_adj = apply_cqr_offsets(
        q_mfe_all,
        MFE_QUANTILES,
        cqr_mfe_cfg,
        vol_scale=eval_df["vol_ratio_2h"].to_numpy(float) if "vol_ratio_2h" in eval_df.columns else None,
        lo=0.0,
        hi=10.0,
    )
    for q in MFE_QUANTILES:
        eval_df[f"live_mfe_q{int(round(q * 100))}"] = np.where(stopped, 0.0, q_mfe_adj[q])

    eval_df["runner_score"] = compute_runner_score(
        eval_df["p_live_100_given_050"].to_numpy(float),
        eval_df["p_live_150_given_050"].to_numpy(float),
        eval_df["p_live_rev_given_050"].to_numpy(float),
        eval_df["live_mfe_q50"].to_numpy(float),
        stopped_mask=stopped,
    )

    exit_cfg, exit_trials = optimize_exit_policies_oof(eval_df)
    exit_cfg["exit_feature_cols"] = exit_feats
    exit_cfg["all_feats"] = exit_feats
    exit_cfg["cont_feats"] = exit_feats
    exit_cfg["use_ml_survival_heads"] = False
    exit_cfg["empirical_survival_rates"] = frozen_emp_surv
    exit_cfg["cqr_mfe_cfg"] = cqr_mfe_cfg
    exit_cfg["cqr_mfe_diag"] = cqr_mfe_diag
    exit_cfg["n_trials_exit"] = int(exit_trials)
    exit_cfg["n_grid_evals_exit"] = int(exit_trials)

    sel_pol = exit_cfg["selected_policy"]
    acts_p4 = apply_exit_policy(eval_df, "P4_SWING_SAFE", exit_cfg["all_policies"]["P4_SWING_SAFE"])
    acts_p3 = apply_exit_policy(eval_df, "P3_SWING_RUNNER", exit_cfg["all_policies"]["P3_SWING_RUNNER"])

    eval_df["exit_policy"] = sel_pol
    eval_df["exit_action"] = acts_p4
    eval_df["exit_label"] = [ACTION_LABELS.get(str(a), str(a)) for a in acts_p4]
    eval_df["rev_risk_band"] = "EMPIRICAL_BASE"
    eval_df["p4_swing_action"] = acts_p4
    eval_df["p4_swing_r25"] = lookup_action_returns(eval_df, acts_p4, "r25")
    eval_df["p4_swing_r10"] = lookup_action_returns(eval_df, acts_p4, "r10")

    eval_df["p3_runner_action"] = acts_p3
    eval_df["p3_runner_r25"] = lookup_action_returns(eval_df, acts_p3, "r25")
    eval_df["p3_runner_r10"] = lookup_action_returns(eval_df, acts_p3, "r10")

    eval_df.to_csv(OUT_OOF, index=False)
    OUT_CONFIG.write_text(json.dumps(exit_cfg, indent=2), encoding="utf-8")

    op = eval_df[(eval_df["same_bar"] == 0) & (eval_df["close_le_stop"] == 0) & (eval_df["swing_p4_filled"] == 1)]
    tk = op[op["cb_taken"] == 1]
    mono_ok = (
        (eval_df["p_live_050_sw"] >= eval_df["p_live_100_sw"] - 1e-12)
        & (eval_df["p_live_100_sw"] >= eval_df["p_live_150_sw"] - 1e-12)
        & (eval_df["p_live_150_sw"] >= eval_df["p_live_200_sw"] - 1e-12)
    ).mean() * 100.0

    mfe_cov_raw = {q: float((op["live_mfe_pre_stop_r"] <= op[f"live_mfe_q{int(round(q * 100))}_raw"]).mean()) * 100.0 for q in MFE_QUANTILES}
    mfe_cov_cqr = {q: float((op["live_mfe_pre_stop_r"] <= op[f"live_mfe_q{int(round(q * 100))}"]).mean()) * 100.0 for q in MFE_QUANTILES}
    mfe_rho = float(spearmanr(op["live_mfe_pre_stop_r"], op["live_mfe_q50"]).statistic) if len(op) > 5 else 0.0

    lines = [
        f"Phase 4 (Exit Engine V4 Run #6 — Pure Post-Touch Mechanical Dual Exits + Inner-CV CQR MFE) OOF Report (2019-2023) | rows={len(eval_df)} | live_open={len(op)}",
        f"Monotonicity: {mono_ok:.1f}% | Default: {sel_pol} ({exit_cfg['selected_params']}) | Runner Profile: P3_SWING_RUNNER ({exit_cfg['runner_params']})",
        f"Empirical Post-Touch Survival Baselines (<=2023): {frozen_emp_surv}",
        f"Live MFE CQR ({cqr_mfe_cfg['mode']}, inner-CV n={cqr_mfe_diag.get('n_cal',0)}): raw q25/50/75={mfe_cov_raw[0.25]:.1f}%/{mfe_cov_raw[0.50]:.1f}%/{mfe_cov_raw[0.75]:.1f}% -> CQR={mfe_cov_cqr[0.25]:.1f}%/{mfe_cov_cqr[0.50]:.1f}%/{mfe_cov_cqr[0.75]:.1f}% | q50 Spearman={mfe_rho:+.4f}",
        "",
        "=== Dual Customer Swing Exit Comparison (STD+A+ Actionable Open, 2019-2023) ===",
    ]
    for pol_name, p_dict in exit_cfg["all_policies"].items():
        pa = apply_exit_policy(tk, pol_name, p_dict)
        r25 = lookup_action_returns(tk, pa, "r25")
        r10 = lookup_action_returns(tk, pa, "r10")
        st25 = compute_portfolio_stats(r25)
        st10 = compute_portfolio_stats(r10)
        tmp = tk.copy()
        tmp["_r25"] = r25
        ci = month_block_ci(tmp, "_r25")
        st_cap8 = simulate_capped_concurrency(tmp, "_r25", "swing_entry_time", "swing_resolve_time", max_open=MAX_OPEN_POSITIONS)
        tag = " <-- LOCKED DEFAULT" if pol_name == sel_pol else (" <-- MAX-EXPR PROFILE" if pol_name == "P3_SWING_RUNNER" else "")
        lines.append(
            f"  {pol_name:18s} | 25bps (n={st25['n']:3d}): {st25['mean_r']:+.3f}R [{ci[0]:+.3f},{ci[1]:+.3f}] ({st25['green_pct']:4.1f}% grn, PF={st25['pf']:.2f}) | 0.10R={st10['mean_r']:+.3f}R | Max8={st_cap8['mean_r']:+.3f}R (DD={st_cap8['max_dd']:.1f}R){tag}"
        )

    report = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    run_oof_training()
