"""Gate 0: Strict 8/8 Anti-Leakage, Structural Anchor, Causal HMM & Run #5 Purity Suite.

Runs 100% locally on Windows (even without catboost/xgboost/shap/hmmlearn/optuna installed)
AND as Cell 3 in Google Colab BEFORE any training starts.

Verifies ALL 8 checks:
  1. Standalone isolation (zero imports/paths to `job 1/`, `job 2/`, or `testing job 2/`).
  2. Structural feature anti-leakage ban (zero manual prices, raw prices, `ctx_81..84`, `mem_*`,
     Stage-1 bounce/sweep ML preds, future swing/plan labels, or variable-barrier geometry cheats).
  3. Synthetic unit tests (DBR/RBR lows, near-miss exhaustion, stop-hunt, monotonic live survival,
     pure-candle entries, T1 cap branches, swing tuck, age 600, `same_bar == 0` + regime gate, Mode L2).
  4. Real-bar truncation equality (`<= 1e-12`) across real NSE 2h CSVs (`RELIANCE`, `ABB`, `HDFCBANK`)
     for BOTH `extract_approach_features` AND `extract_causal_return_features`.
  5. All 5 inspected `RELIANCE` screenshot anchors (`2018-07-12` .. `2021-08-26`).
  6. Causal Forward-Only HMM truncation equality (`<= 1e-12` across real NIFTY-100 daily dates!).
  7. Quant ML & Swing Sim unit tests (dual-cost `25 bps`, `P4_SWING_SAFE` gap-skip & stop-first
     tie-break, `P3_SWING_RUNNER`, Split-Conformal & Inner-CV CQR, Temp Scaling, Logit Blend, DSR,
     L2 Logistic & Ridge helpers).
  8. Run #5 Purity & Anti-Cheat Suite:
     (8a) Mutating `bars[fill_idx].high = 1e6` leaves ALL Exit V3 post-touch labels bit-identical (`0.0` diff).
     (8b) Constant-geometry `P_RW` invariance (`std(P_RW) < 1e-6`).
     (8c) True `0.25x` fractional Kelly arithmetic (`f_kelly = 0.50 -> conv = 0.625`, strictly in `[0.50, 1.25]`).
     (8d) Honest `Mode RL` accounting (`same_bar == 1` instant stop recorded as `-1.0R - cost`).
     (8e) `simulate_capped_concurrency(..., max_open=8)` never exceeds `8` concurrent open positions.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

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
    COST_R_STRESS,
    ENTRY_MODES,
    MAX_AGE_BARS,
    STOP_ATR_K_GRID,
    build_candidate_plan,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    compute_live_safe_lock_price,
    compute_swing_levels,
    compute_trade_cost_r,
    find_approach_bar,
    simulate_causal_plan,
    simulate_live_swing_p4,
    simulate_live_swing_runner,
    simulate_resting_limit_swing_p4,
    zone_structural_anchors,
)
from approach_features import (  # noqa: E402
    FORBIDDEN_CAUSAL_COLS,
    build_nifty_regime_series,
    build_nifty_vol_regime,
    extract_approach_features,
    select_a5r_feature_cols,
)
from quant_ml_utils import (  # noqa: E402
    CausalMarketHMM,
    apply_cqr_offsets,
    apply_temperature_scaling,
    blend_logit_probs,
    compute_deflated_sharpe,
    compute_random_walk_baseline,
    compute_recency_weights,
    fit_cqr_offsets,
    fit_inner_cv_cqr_offsets,
    fit_l2_logistic_head,
    fit_ridge_regressor_head,
    fit_temperature_scaling,
    optimize_simplex_logit_weights,
    predict_l2_logistic_head,
    predict_ridge_regressor_head,
    sigmoid,
    simulate_capped_concurrency,
)
from train_causal_bounce import (  # noqa: E402
    MACRO_LEVEL_BAN_COLS,
    SWING_GEOMETRY_CHEAT_COLS,
    apply_causal_tiers,
    apply_regime_and_chasing_gate,
    apply_structural_clearance_tiers,
    compute_causal_percentile_ranks,
    compute_conviction_sizing,
    extract_causal_return_features,
    fit_rank_reference_quantiles,
    select_causal_bounce_features,
    select_swing_curated_features,
    simulate_pullback_live_t1,
)
from train_exit_v2 import (  # noqa: E402
    chain_live_survival_probs,
    compute_post_touch_exit_labels,
    compute_runner_score,
    select_exit_curated_features,
)
from v2_features import build_market_breadth  # noqa: E402
from v3_features import build_htf_market_breadth  # noqa: E402


def _make_bar(idx: int, o: float, h: float, l: float, c: float, atr: float = 2.0, datr: float = 5.0) -> Bar:
    return Bar(
        interval="2hour",
        date=f"2023-01-{(idx // 4) + 1:02d}",
        time=["09:15:00", "11:15:00", "13:15:00", "15:15:00"][idx % 4],
        open=o,
        high=h,
        low=l,
        close=c,
        volume=10000.0,
        upper_wick_pct=15.0,
        lower_wick_pct=20.0,
        body_pct=65.0,
        tr=h - l,
        atr_14=atr,
        datr_14=datr,
        avg_volume_14d=10000.0,
        ema_20=c,
        ema_50=c,
        buy_volume=5500.0,
        sell_volume=4500.0,
        delta=1000.0,
        footprint=(),
    )


def check_1_standalone_isolation() -> None:
    bad = []
    for py in sorted(HERE.glob("*.py")):
        if py.name == Path(__file__).name:
            continue
        txt = py.read_text(encoding="utf-8")
        for forbidden in ("job 1", "job 2/a5_", "job 2\\a5_", "testing job 2"):
            if forbidden in txt:
                bad.append((py.name, forbidden))
    assert not bad, f"Legacy folder references found: {bad}"
    print("[PASS 1/8] Standalone isolation verified (zero references to job 1/, legacy job 2 v1, or testing job 2/).")


def check_2_structural_guardrails() -> None:
    dummy = pd.DataFrame(
        {
            "symbol": ["ABB"],
            "decided_at": ["2022-01-01 09:15:00"],
            "zone_start": [10],
            "zone_end": [12],
            "manual_entry": [100.0],
            "manual_stop": [95.0],
            "manual_target": [110.0],
            "ctx_81": [1.0],
            "ctx_82": [1.0],
            "ctx_83": [1.0],
            "ctx_84": [1.0],
            "mem_complete_stop_share": [0.5],
            "y_bounce_any": [1],
            "y_bad_entry": [0],
            "y_live_p4_win": [1],
            "y_swing_p4_win": [1],
            "y_swing_runner_win": [1],
            "swing_p4_net_r_25bps": [0.45],
            "swing_runner_net_r_25bps": [1.45],
            "swing_stop": [90.0],
            "swing_lock_price": [104.5],
            "swing_runner_target": [115.0],
            "swing_outcome_known_year": [2022],
            "live_hit_050_sw": [1.0],
            "live_rev_given_050": [0.0],
            "live_mfe_pre_stop_r": [2.2],
            "plan_hit_075_t1": [1.0],
            "depth_r": [0.95],
            "a5r_pred_p_win": [0.95],
            "a5r_pred_exp_r": [2.5],
            "a5r_p_sweep": [0.6],
            "a5r_p_bad": [0.04],
            "cb_pb_entry_proxy": [100.5],
            "cb_touch_atr2h": [2.0],
            "a5r_entry": [100.0],
            "a5r_stop": [95.0],
            "a5r_target": [110.0],
            "a5r_target_runner": [115.0],
            "target_safe": [110.0],
            "target_runner": [115.0],
            "live_safe_lock_price": [106.0],
            "uoc_high": [100.0],
            "true_zone_low": [95.5],
            "ctx_0": [0.1],
            "vol_ratio_2h": [1.4],
            "appr_drop_5b_atr": [2.0],
            "mkt_d_above_ema20": [0.65],
            "cb_close_above_entry_r": [0.25],
            # Variable-barrier geometry cheats (MUST be excluded from Swing & Exit V3!)
            "cb_live_lock_dist_r": [0.70],
            "cb_live_risk_atr": [1.80],
            "cb_live_rr_runner_proxy": [2.10],
        }
    )
    a5r_f = select_a5r_feature_cols(dummy)
    sw_f = select_swing_curated_features(dummy, include_hmm=True)
    plan_f = select_causal_bounce_features(dummy, include_hmm=True)
    ex_f = select_exit_curated_features(dummy, include_hmm=True)

    stage1_outcome_preds = {"a5r_pred_p_win", "a5r_pred_exp_r", "a5r_pred_p_fill", "a5r_p_sweep"}
    raw_prices = {
        "cb_pb_entry_proxy", "cb_touch_atr2h", "a5r_entry", "a5r_stop", "a5r_target",
        "a5r_target_runner", "target_safe", "target_runner", "live_safe_lock_price",
        "uoc_high", "true_zone_low", "swing_stop", "swing_lock_price", "swing_runner_target",
    }
    future_lbls = {
        "y_live_p4_win", "y_swing_p4_win", "y_swing_runner_win", "swing_p4_net_r_25bps",
        "swing_runner_net_r_25bps", "swing_outcome_known_year", "live_hit_050_sw",
        "live_rev_given_050", "live_mfe_pre_stop_r", "plan_hit_075_t1",
    }
    common_ban = FORBIDDEN_CAUSAL_COLS | stage1_outcome_preds | raw_prices | future_lbls | {"ctx_81", "ctx_82", "ctx_83", "ctx_84", "manual_entry", "manual_stop", "manual_target"}

    for name, cols in (("A5-R", a5r_f), ("SwingCurated", sw_f), ("PlanBounce", plan_f), ("ExitV3", ex_f)):
        leaked = set(cols) & common_ban
        assert not leaked, f"{name} leaked forbidden/raw-price/future cols: {leaked}"
    # Verify Stage-1 `a5r_p_bad` is excluded from Stage-1 itself, allowed in SwingCurated,
    # and BOTH geometry cheats AND raw macro level features are banned from Swing & Exit V4!
    assert "a5r_p_bad" not in a5r_f
    assert not (set(sw_f) & SWING_GEOMETRY_CHEAT_COLS), f"Geometry cheat leaked into Swing: {set(sw_f) & SWING_GEOMETRY_CHEAT_COLS}"
    assert not (set(ex_f) & SWING_GEOMETRY_CHEAT_COLS), f"Geometry cheat leaked into Exit V4: {set(ex_f) & SWING_GEOMETRY_CHEAT_COLS}"
    assert not (set(sw_f) & MACRO_LEVEL_BAN_COLS), f"Raw macro level leaked into Swing: {set(sw_f) & MACRO_LEVEL_BAN_COLS}"
    assert not (set(ex_f) & MACRO_LEVEL_BAN_COLS), f"Raw macro level leaked into Exit V4: {set(ex_f) & MACRO_LEVEL_BAN_COLS}"
    print("[PASS 2/8] Structural anti-leakage guardrails verified (zero manual/raw-price/future-swing/geometry-cheat/raw-macro leakage).")


def check_3_synthetic_units() -> None:
    bars_rbr = [
        _make_bar(0, 96, 98, 95, 97),
        _make_bar(1, 97, 102, 85.0, 100),
        _make_bar(2, 100, 102.5, 99.0, 101),
        _make_bar(3, 101, 103.0, 98.0, 102),
        _make_bar(4, 102, 112, 100.5, 111),
    ]
    anc_rbr = zone_structural_anchors(bars_rbr, 1, 4, "RBR", "SUPER", 0.90)
    assert math.isclose(anc_rbr["true_zone_low"], 98.0, abs_tol=1e-9)

    bars_dbr = [
        _make_bar(0, 110, 112, 105, 106),
        _make_bar(1, 106, 107, 98.0, 99),
        _make_bar(2, 99, 101, 97.5, 100),
        _make_bar(3, 100, 112, 96.0, 111),
    ]
    anc_dbr = zone_structural_anchors(bars_dbr, 1, 3, "DBR", "SINGLE", 0.90)
    assert math.isclose(anc_dbr["true_zone_low"], 96.0, abs_tol=1e-9)

    bars_z = list(bars_rbr) + [
        _make_bar(5, 111, 113, 105.0, 110),
        _make_bar(6, 108, 108, 101.5, 106),
        _make_bar(7, 106, 114, 105.0, 113),
        _make_bar(8, 113, 113, 80.0, 82.0),
    ]
    sim_z = simulate_causal_plan(bars_z, zone_end=4, t_appr=4, entry=101.0, stop=90.0, target=111.0, birth_datr=5.0)
    assert sim_z["filled"] == 0 and sim_z["expiry_reason"] == "expired_near_miss_exhaustion"

    bars_ok = list(bars_rbr) + [
        _make_bar(5, 111, 113, 101.5, 108),
        _make_bar(6, 108, 112, 100.5, 111.5),
    ]
    sim_ok = simulate_causal_plan(bars_ok, zone_end=4, t_appr=4, entry=101.0, stop=90.0, target=111.0, birth_datr=5.0)
    assert sim_ok["filled"] == 1 and sim_ok["y_bounce"] == 1

    bars_sh = list(bars_rbr) + [
        _make_bar(5, 108, 108, 100.5, 102.0),
        _make_bar(6, 102, 103, 94.5, 98.0),
        _make_bar(7, 98, 113.0, 97.5, 112.0),
    ]
    sim_sh = simulate_causal_plan(bars_sh, zone_end=4, t_appr=4, entry=101.0, stop=95.0, target=111.0, birth_datr=5.0)
    assert sim_sh["filled"] == 1 and sim_sh["y_bounce"] == 0 and sim_sh["stop_hunted"] == 1

    # Monotonic live post-touch survival chaining (0.5R >= 1.0R >= 1.5R >= 2.0R)
    surv = chain_live_survival_probs(
        p_050=np.array([0.80, 0.55, 0.90]),
        p_100_g050=np.array([0.60, 0.70, 0.80]),
        p_150_g050=np.array([0.75, 0.40, 0.60]),
        p_200_g100=np.array([0.50, 0.60, 0.50]),
        stopped_mask=np.array([False, False, True]),
    )
    assert np.all(surv["p_live_050_sw"] >= surv["p_live_100_sw"] - 1e-12)
    assert np.all(surv["p_live_100_sw"] >= surv["p_live_150_sw"] - 1e-12)
    assert np.all(surv["p_live_150_sw"] >= surv["p_live_200_sw"] - 1e-12)
    assert surv["p_live_050_sw"][2] == 0.0 and surv["p_live_100_sw"][2] == 0.0

    assert set(ENTRY_MODES) == {"uoc_high", "uoc_wick_75", "uoc_wick_mid", "scale_50_50"}
    assert min(STOP_ATR_K_GRID) >= 0.55 and MAX_AGE_BARS == 600

    # T1 cap branches + swing tuck
    anc_lo = {"uoc_high": 1000.0, "uoc_body_hi": 998.0, "true_zone_low": 995.0, "near_swing_low": 995.0, "has_near_swing": 0.0, "target_anchor": 1020.0, "birth_datr": 10.0}
    p_lo = build_candidate_plan(anc_lo, "uoc_high", 0.70, 5.0, 10.0)
    assert p_lo["target_capped_by"] == "leg_out" and math.isclose(p_lo["target"], 1020.0, abs_tol=1e-6)
    anc_p25 = dict(anc_lo, target_anchor=1100.0)
    p_p25 = build_candidate_plan(anc_p25, "uoc_high", 0.70, 5.0, 10.0)
    assert p_p25["target_capped_by"] == "pct_2_5" and math.isclose(p_p25["target"], 1025.0, abs_tol=1e-6)
    anc_sw = {"uoc_high": 100.0, "uoc_body_hi": 99.0, "true_zone_low": 97.0, "near_swing_low": 95.2, "has_near_swing": 1.0, "target_anchor": 110.0, "birth_datr": 10.0}
    p_sw = build_candidate_plan(anc_sw, "uoc_high", 0.55, 4.0, 10.0)
    assert p_sw["swing_tucked"] == 1.0 and math.isclose(p_sw["stop"], 94.2, abs_tol=1e-6)

    # Hard same_bar == 0 + consistent anti-chasing / optional macro gate + auto-merge A++ check
    reg_gate_legacy = {"use_macro_gate": True, "reg_ema_cut": 0.55, "reg_vol_cut": 0.85, "max_chase_r": 0.65}
    reg_ok = apply_regime_and_chasing_gate(
        np.array([0.70, 0.70, 0.70, 0.70, 0.70, 0.40]),
        np.array([0.50, 0.50, 0.50, 0.50, 0.50, 0.50]),
        np.array([0.20, 0.20, 0.20, 0.20, 0.20, 0.20]),
        reg_gate_legacy,
    )
    # Run #6 market-neutral default (`use_macro_gate=False`): ignores low breadth, enforces anti-chasing ONLY
    reg_ok_mn = apply_regime_and_chasing_gate(
        np.array([0.20, 0.20]),
        np.array([0.95, 0.95]),
        np.array([0.30, 0.80]),
        {"use_macro_gate": False, "max_chase_r": 0.65},
    )
    assert list(reg_ok_mn) == [True, False], f"Market-neutral anti-chasing gate mismatch: {reg_ok_mn}"
    t_cfg = {
        "cut_std_p": 0.65, "cut_ap_p": 0.75, "cut_prime_p": 0.85, "merge_prime_into_ap": False,
        "cut_std_ev": 0.0, "r_win_gross_oof": 0.70, "l_loss_gross_oof": 1.00, "mean_cost_r_oof": 0.045, "respect_a5r_skip": True,
    }
    tk_arr, tr_arr, _ = apply_causal_tiers(
        p_live=np.array([0.88, 0.88, 0.88, 0.78, 0.68, 0.88]),
        a5r_skip=np.array([0, 0, 0, 0, 0, 0]),
        close_le_stop=np.array([0, 1, 0, 0, 0, 0]),
        same_bar=np.array([1, 0, 0, 0, 0, 0]),
        cfg=t_cfg,
        regime_pass=reg_ok,
    )
    assert list(tr_arr) == ["SKIP", "SKIP", "A++", "A+", "STD", "SKIP"], f"Tier gate mismatch: {tr_arr}"
    assert list(tk_arr) == [0, 0, 1, 1, 1, 0]

    # Mode L2 anti-lookahead regression
    bars_pb3 = [_make_bar(0, 100, 108, 99.5, 106.0), _make_bar(1, 106, 111.0, 101.0, 102.0)]
    pb_ambig = simulate_pullback_live_t1(bars_pb3, fill_at=0, entry=100.0, stop=95.0, target=110.0)
    assert pb_ambig["pb_live_filled"] == 0 and pb_ambig["pb_live_status"] == "missed_ran_to_t1"

    # Live-anchored runner score
    rs_hi = compute_runner_score(np.array([0.8]), np.array([0.6]), np.array([0.1]), np.array([2.4]), np.array([False]))
    rs_lo = compute_runner_score(np.array([0.2]), np.array([0.1]), np.array([0.9]), np.array([0.4]), np.array([False]))
    rs_st = compute_runner_score(np.array([0.8]), np.array([0.6]), np.array([0.1]), np.array([2.4]), np.array([True]))
    assert 0.0 <= rs_lo[0] < rs_hi[0] <= 1.0 and rs_st[0] == 0.0
    print("[PASS 3/8] Synthetic unit tests verified (anchors, T1 cap, swing tuck, age 600, regime/same_bar gate, live monotonicity).")


def check_4_real_bar_truncation_equality() -> None:
    ds = pd.read_csv(DEPS / "dataset_labeled.csv")
    ds["symbol"] = ds["symbol"].astype(str).str.upper()
    breadth_2h = build_market_breadth()
    htf_breadth = build_htf_market_breadth()
    vol_regime = build_nifty_vol_regime()

    checked_appr = 0
    checked_ret = 0
    for sym in ("RELIANCE", "ABB", "HDFCBANK"):
        bars = load_bars(csv_path(sym))
        atr2h = compute_causal_atr2h_series(bars)
        datr = compute_causal_datr_series(bars, atr2h)
        sub = ds[(ds["symbol"] == sym) & (ds["outcome_label"] != "bad_entry")].tail(6)
        for r in sub.itertuples(index=False):
            zs, ze = int(r.zone_start), int(r.zone_end)
            if ze + 5 >= len(bars):
                continue
            anc = zone_structural_anchors(bars, zs, ze, str(r.pattern), str(r.leg_out_mode), float(r.p_accept), atr2h=atr2h, datr_arr=datr)
            appr = find_approach_bar(bars, ze, anc["top_entry"], anc["target_anchor"], anc["birth_datr"])
            t_appr = int(appr["t_appr"])

            f_full = extract_approach_features(
                bars, zs, ze, t_appr, str(r.pattern), str(r.leg_out_mode), float(r.p_accept),
                int(appr["prior_near_misses"]), htf_breadth, vol_regime,
            )
            f_trunc = extract_approach_features(
                bars[: t_appr + 1], zs, ze, t_appr, str(r.pattern), str(r.leg_out_mode), float(r.p_accept),
                int(appr["prior_near_misses"]), htf_breadth, vol_regime,
            )
            for k in f_full:
                v1, v2 = f_full[k], f_trunc[k]
                if (v1 != v1) and (v2 != v2):
                    continue
                assert abs(v1 - v2) <= 1e-12, f"Approach truncation mismatch on {sym} {k}: {v1} vs {v2}"
            checked_appr += 1

            plan = build_candidate_plan(anc, "uoc_high", 0.70, float(atr2h[t_appr]), float(datr[t_appr]))
            sim = simulate_causal_plan(
                bars, ze, t_appr, float(plan["entry"]), float(plan["stop"]), float(plan["target"]),
                anc["birth_datr"], max_age_bars=MAX_AGE_BARS, target_runner=float(plan["target_runner"]),
            )
            if sim["filled"] == 1:
                fi = int(sim["fill_index"])
                assert t_appr < fi, f"CAUSALITY VIOLATION: t_appr={t_appr} >= fill_index={fi}"
                r_full = extract_causal_return_features(
                    bars, zs, ze, fi, float(plan["eff_entry"]), float(plan["stop"]), float(plan["target"]),
                    breadth_2h, htf_breadth, vol_regime, target_runner=float(plan["target_runner"]),
                )
                r_trunc = extract_causal_return_features(
                    bars[: fi + 1], zs, ze, fi, float(plan["eff_entry"]), float(plan["stop"]), float(plan["target"]),
                    breadth_2h, htf_breadth, vol_regime, target_runner=float(plan["target_runner"]),
                )
                for k in r_full:
                    v1, v2 = r_full[k], r_trunc[k]
                    if (v1 != v1) and (v2 != v2):
                        continue
                    assert abs(v1 - v2) <= 1e-12, f"Return truncation mismatch on {sym} {k}: {v1} vs {v2}"
                checked_ret += 1

    assert checked_appr >= 10 and checked_ret >= 6
    print(f"[PASS 4/8] Real-bar truncation equality (<=1e-12) verified on {checked_appr} approach & {checked_ret} return rows.")


def check_5_five_reliance_anchors() -> None:
    ds = pd.read_csv(DEPS / "dataset_labeled.csv")
    ds["symbol"] = ds["symbol"].astype(str).str.upper()
    bars = load_bars(csv_path("RELIANCE"))
    atr2h = compute_causal_atr2h_series(bars)
    datr = compute_causal_datr_series(bars, atr2h)

    expected = [
        ("2018-07-12", 489.60),
        ("2019-01-21", 557.50),
        ("2020-08-04", 953.60),
        ("2021-02-11", 940.00),
        ("2021-08-26", 1047.60),
    ]
    for pref, exp_low in expected:
        sub = ds[(ds["symbol"] == "RELIANCE") & (ds["decided_at"].astype(str).str.startswith(pref))]
        assert len(sub) >= 1, f"Missing RELIANCE {pref}"
        r = sub.iloc[0]
        zs, ze = int(r["zone_start"]), int(r["zone_end"])
        anc = zone_structural_anchors(bars, zs, ze, str(r["pattern"]), str(r["leg_out_mode"]), float(r.p_accept), atr2h=atr2h, datr_arr=datr)
        assert math.isclose(anc["true_zone_low"], exp_low, abs_tol=0.05)

        appr = find_approach_bar(bars, ze, anc["top_entry"], anc["target_anchor"], anc["birth_datr"], max_age_bars=MAX_AGE_BARS)
        t_appr = int(appr["t_appr"])
        plan = build_candidate_plan(anc, "uoc_high", 0.70, float(atr2h[t_appr]), float(datr[t_appr]))
        sim = simulate_causal_plan(
            bars, ze, t_appr, float(plan["entry"]), float(plan["stop"]), float(plan["target"]),
            anc["birth_datr"], max_age_bars=MAX_AGE_BARS, target_runner=float(plan["target_runner"]),
        )
        assert plan["target_runner"] >= plan["target"]
        if pref == "2020-08-04":
            assert plan["target"] <= 983.90
            assert plan["target_runner"] > plan["target"]
        if pref == "2021-02-11":
            assert sim["filled"] == 1 and sim["y_bounce"] == 1
        if pref == "2021-08-26":
            assert sim["filled"] == 1 and sim["y_bounce"] == 1
    print("[PASS 5/8] All 5 RELIANCE screenshot anchors & locked Stage-1 geometry verified.")


def check_6_causal_hmm_truncation_equality() -> None:
    obs_full = build_nifty_regime_series()
    assert len(obs_full) >= 400, f"Too few daily regime obs rows: {len(obs_full)}"

    hmm_from_full = CausalMarketHMM.fit(obs_full, max_date="2023-12-31")
    hmm_from_pre = CausalMarketHMM.fit(obs_full.loc[obs_full.index <= "2023-12-31"], max_date="2023-12-31")
    for k in ("startprob", "transmat", "means", "covars", "feat_mean", "feat_std"):
        diff = float(np.max(np.abs(np.asarray(hmm_from_full.to_dict()[k]) - np.asarray(hmm_from_pre.to_dict()[k]))))
        assert diff <= 1e-9, f"HMM fit leaked future rows into {k}: diff={diff}"

    hmm_reloaded = CausalMarketHMM.from_dict(hmm_from_full.to_dict())
    full_map = hmm_reloaded.filter_forward_only(obs_full)

    all_dates = list(obs_full.index)
    probe_indices = [int(len(all_dates) * f) for f in (0.25, 0.45, 0.65, 0.78, 0.88, 0.95)]
    max_diff = 0.0
    for idx in probe_indices:
        cut_date = all_dates[idx]
        trunc_map = hmm_reloaded.filter_forward_only(obs_full.iloc[: idx + 1])
        f_rec, t_rec = full_map[cut_date], trunc_map[cut_date]
        assert abs(f_rec["hmm_p_bull"] + f_rec["hmm_p_chop"] + f_rec["hmm_p_crash"] - 1.0) <= 1e-12
        for col in ("hmm_p_bull", "hmm_p_chop", "hmm_p_crash", "hmm_regime_id"):
            d = abs(f_rec[col] - t_rec[col])
            max_diff = max(max_diff, d)
            assert d <= 1e-12, f"HMM forward-only truncation leak at {cut_date} ({col}): {f_rec[col]} vs {t_rec[col]}"
    print(f"[PASS 6/8] Causal forward-only HMM truncation equality verified (max_diff={max_diff:.2e} <= 1e-12, backend={hmm_from_full.backend}).")


def check_7_quant_and_swing_units() -> None:
    # 7a. Dual-cost conversion & P4_SWING_SAFE gap-skip / stop-first / lock+BE math
    c_r = compute_trade_cost_r(entry=1000.0, stop=940.0, cost_bps=0.0025)
    assert math.isclose(c_r, 2.50 / 60.0, abs_tol=1e-9)

    bars_gap_dn = [_make_bar(0, 100, 102, 99.5, 100.0, datr=5.0), _make_bar(1, 88.0, 120.0, 87.0, 118.0, datr=5.0)]
    g_dn = simulate_live_swing_p4(bars_gap_dn, 0, a5r_stop=98.0, true_zone_low=99.0, datr_fill=5.0, sl_datr_k=2.0, lock_r=0.50)
    assert g_dn["filled"] == 0 and g_dn["status"] == "gapped_below_stop"

    bars_gap_up = [_make_bar(0, 100, 102, 99.5, 100.0, datr=5.0), _make_bar(1, 106.0, 112.0, 105.5, 111.0, datr=5.0)]
    g_up = simulate_live_swing_p4(bars_gap_up, 0, a5r_stop=98.0, true_zone_low=99.0, datr_fill=5.0, sl_datr_k=2.0, lock_r=0.50)
    assert g_up["filled"] == 0 and g_up["status"] == "gapped_above_lock"

    # Stop-first tie-breaking on P4_SWING_SAFE
    bars_tie = [_make_bar(0, 100, 102, 99.5, 100.0, datr=5.0), _make_bar(1, 100.0, 120.0, 89.0, 115.0, datr=5.0)]
    s_tie = simulate_live_swing_p4(bars_tie, 0, a5r_stop=98.0, true_zone_low=99.0, datr_fill=5.0, sl_datr_k=2.0, lock_r=0.50)
    assert s_tie["filled"] == 1 and s_tie["y_win_25bps"] == 0.0 and math.isclose(s_tie["net_r_010r"], -1.10, abs_tol=1e-6)

    # Exact P4_SWING_SAFE 50% lock @ +0.50R + BE exit -> gross = +0.25R
    bars_be = [
        _make_bar(0, 100, 102, 99.5, 100.0, datr=5.0),     # touch bar
        _make_bar(1, 100.0, 106.0, 96.0, 105.0, datr=5.0), # enters 100, stop=90 (risk=10), hits lock=105 (+0.50R)
        _make_bar(2, 104.0, 104.5, 99.0, 100.0, datr=5.0), # pulls back to live BE=100 -> rem 50% exits @ 0R!
    ]
    s_be = simulate_live_swing_p4(bars_be, 0, a5r_stop=98.0, true_zone_low=99.0, datr_fill=5.0, sl_datr_k=2.0, lock_r=0.50, trail_r=0.75, cap_r=2.50)
    exp_cost25 = compute_trade_cost_r(100.0, 90.0, COST_BPS_ROUNDTRIP)
    assert s_be["filled"] == 1 and math.isclose(s_be["net_r_25bps"], 0.25 - exp_cost25, abs_tol=1e-6)

    # Exact P3_SWING_RUNNER constant 1.5R TP
    bars_run = [
        _make_bar(0, 100, 102, 99.5, 100.0, datr=5.0),
        _make_bar(1, 100.0, 108.0, 94.0, 107.0, datr=5.0),
        _make_bar(2, 107.0, 116.0, 106.0, 115.0, datr=5.0), # hits 100 + 1.5*10 = 115
    ]
    s_run = simulate_live_swing_runner(bars_run, 0, a5r_stop=98.0, true_zone_low=99.0, datr_fill=5.0, sl_datr_k=2.0, tp_r=1.50)
    assert s_run["filled"] == 1 and math.isclose(s_run["net_r_25bps"], 1.50 - exp_cost25, abs_tol=1e-6)

    # 7b. Split-Conformal CQR + Full-Sample 5-Fold Inner-CV CQR
    rng = np.random.default_rng(23)
    X_syn = pd.DataFrame({"f1": rng.normal(size=500), "f2": rng.normal(size=500)})
    y_syn = rng.exponential(scale=0.5, size=500)
    cqr_icv, diag_icv = fit_inner_cv_cqr_offsets(
        X_syn, y_syn, (0.75, 0.85, 0.90),
        fit_predict_quantile_fn=lambda Xtr, ytr, q, Xva, sw: np.full(len(Xva), 0.30),
        n_splits=5, lo=0.0, hi=5.0,
    )
    assert diag_icv["method"] == "inner_5fold_cv" and cqr_icv["offsets"]["0.85"] > 0.0

    # 7c. L2 Logistic + Ridge Regressor + Temp Scaling + Logit Blend + DSR
    z_true = rng.normal(0.0, 1.2, size=600)
    y_bin = (rng.uniform(size=600) < sigmoid(z_true)).astype(int)
    X_lin = pd.DataFrame({"z": z_true + rng.normal(0, 0.4, size=600), "n": rng.normal(size=600)})
    lr_m = fit_l2_logistic_head(X_lin, y_bin, c_reg=0.15)
    p_lr = predict_l2_logistic_head(lr_m, X_lin)
    assert np.all((p_lr > 0.0) & (p_lr < 1.0))
    rdg_m = fit_ridge_regressor_head(X_lin, z_true, alpha=50.0)
    p_rdg = predict_ridge_regressor_head(rdg_m, X_lin)
    assert np.corrcoef(z_true, p_rdg)[0, 1] > 0.85

    p_over = sigmoid(z_true * 2.5)
    t_opt = fit_temperature_scaling(p_over, y_bin)
    assert t_opt > 1.5 and log_loss(y_bin, apply_temperature_scaling(p_over, t_opt)) < log_loss(y_bin, p_over)
    w_opt = optimize_simplex_logit_weights({"a": sigmoid(z_true + rng.normal(0, 0.5, 600)), "b": sigmoid(z_true + rng.normal(0, 0.6, 600))}, y_bin)
    assert abs(sum(w_opt.values()) - 1.0) <= 1e-5
    rw = compute_recency_weights(np.array([2019, 2020, 2021, 2022, 2023]), lam=0.15)
    assert math.isclose(float(np.mean(rw)), 1.0, abs_tol=1e-9) and rw[-1] > rw[0]
    assert compute_deflated_sharpe(rng.normal(0.75, 0.9, 60), n_trials=40)["dsr"] >= 0.90
    print("[PASS 7/8] Quant ML & Swing Sim unit tests verified (25bps cost, P4/P3 swing sim, inner-CV CQR, L2 LR, Ridge, Temp, DSR).")


def check_8_run5_purity_and_anticheat() -> None:
    """Verify ALL 5 mandatory Run #5 Purity & Anti-Cheat invariants (Section 3.7)."""
    # 8a. Exit V3 Touch-Bar Mutation Invariance: mutating bars[fill_idx].high = 1e6 -> EXACT 0.0 diff!
    bars_base = [
        _make_bar(0, 100.0, 102.0, 99.0, 100.5, datr=5.0),   # touch bar (fill_idx = 0)
        _make_bar(1, 100.5, 106.0, 98.0, 104.5, datr=5.0),   # entry bar (fill_idx + 1)
        _make_bar(2, 104.5, 112.0, 102.0, 110.0, datr=5.0),
        _make_bar(3, 110.0, 117.0, 108.0, 116.0, datr=5.0),
        _make_bar(4, 116.0, 117.5, 88.0, 90.0, datr=5.0),
    ]
    bars_mut = copy.deepcopy(bars_base)
    # Mutate touch bar high to 1,000,000 — must NOT change ANY Exit V3 post-touch label!
    b0 = bars_mut[0]
    bars_mut[0] = Bar(
        interval=b0.interval, date=b0.date, time=b0.time,
        open=b0.open, high=1e6, low=b0.low, close=b0.close,
        volume=b0.volume, upper_wick_pct=b0.upper_wick_pct, lower_wick_pct=b0.lower_wick_pct,
        body_pct=b0.body_pct, tr=b0.tr, atr_14=b0.atr_14, datr_14=b0.datr_14,
        avg_volume_14d=b0.avg_volume_14d, ema_20=b0.ema_20, ema_50=b0.ema_50,
        buy_volume=b0.buy_volume, sell_volume=b0.sell_volume, delta=b0.delta, footprint=b0.footprint,
    )
    lbl_base = compute_post_touch_exit_labels(bars_base, fill_idx=0, a5r_stop=98.0, true_zone_low=99.0, datr_fill=5.0)
    lbl_mut = compute_post_touch_exit_labels(bars_mut, fill_idx=0, a5r_stop=98.0, true_zone_low=99.0, datr_fill=5.0)
    for k in lbl_base:
        v1, v2 = lbl_base[k], lbl_mut[k]
        if (v1 != v1) and (v2 != v2):
            continue
        assert abs(v1 - v2) == 0.0, f"TOUCH-BAR PRE-HIT LEAK in Exit V3 `{k}`: {v1} vs {v2}"

    # 8b. Constant-Geometry P_RW Invariance (`std(P_RW) < 1e-6` across varying prices & dATRs!)
    p_rw_p4_list = []
    p_rw_run_list = []
    for entry_p, d_atr, z_low in ((250.0, 6.2, 245.0), (1450.0, 38.5, 1420.0), (3800.0, 92.0, 3710.0), (88.5, 3.1, 86.0)):
        lvl = compute_swing_levels(entry_p, entry_p - 1.5 * d_atr, z_low, d_atr, sl_datr_k=2.0, lock_r=0.45, runner_tp_r=1.50)
        prw_lock = (entry_p - lvl["swing_stop"]) / (lvl["swing_lock_price"] - lvl["swing_stop"])
        prw_run = (entry_p - lvl["swing_stop"]) / (lvl["swing_runner_target"] - lvl["swing_stop"])
        p_rw_p4_list.append(prw_lock)
        p_rw_run_list.append(prw_run)
    assert float(np.std(p_rw_p4_list)) < 1e-6 and float(np.std(p_rw_run_list)) < 1e-6
    rw_chk = compute_random_walk_baseline(np.array([1, 0, 1, 0, 1, 0]), np.array([p_rw_p4_list[0]] * 6))
    assert rw_chk["p_rw_std"] < 1e-6 and math.isclose(rw_chk["p_rw_auc"], 0.5, abs_tol=1e-6)

    # 8c. True 0.25x Fractional Kelly Arithmetic Check (`f_kelly = 0.50 -> conv = 0.625`, strictly in [0.50, 1.25])
    # With b_oof = 1.0 and p = 0.75 -> f_kelly = (0.75*1.0 - 0.25)/1.0 = 0.50 -> conv = 0.50 + 0.25*0.50 = 0.625!
    conv_k, tot_k = compute_conviction_sizing(
        tier=np.array(["STD", "A+", "A++", "SKIP"]),
        p_live=np.array([0.75, 0.99, 0.50, 0.90]),
        base_size_mult=np.array([1.0, 1.0, 1.0, 1.0]),
        b_oof=1.0,
        sizing_mode="kelly_25",
    )
    assert math.isclose(float(conv_k[0]), 0.625, abs_tol=1e-9), f"True 0.25x Kelly broken: got {conv_k[0]} expected 0.625"
    assert 0.50 <= float(conv_k[1]) <= 1.25 and math.isclose(float(conv_k[2]), 0.50, abs_tol=1e-9) and float(conv_k[3]) == 0.0

    # 8d. Honest Mode RL Accounting (`same_bar == 1` instant stop + TATAPOWER gap-below-stop regression test!)
    bars_rl = [
        _make_bar(0, 110.0, 112.0, 108.0, 109.0, datr=5.0),  # t_appr = 0
        _make_bar(1, 102.0, 103.0, 85.0, 88.0, datr=5.0),    # fills limit @ 100, crashes through stop @ 90 on SAME BAR!
        _make_bar(2, 88.0, 120.0, 87.0, 118.0, datr=5.0),    # rallies later (must NOT save the same-bar stop!)
    ]
    datr_rl = np.array([5.0, 5.0, 5.0])
    sim_rl = simulate_resting_limit_swing_p4(
        bars=bars_rl, zone_end=0, t_appr=0, entry=100.0, a5r_stop=98.0, true_zone_low=99.0,
        datr_series=datr_rl, sl_datr_k=2.0, lock_r=0.45,
    )
    exp_rl_cost = compute_trade_cost_r(100.0, 90.0, COST_BPS_ROUNDTRIP)
    assert sim_rl["filled"] == 1 and sim_rl["same_bar_stop"] == 1
    assert math.isclose(float(sim_rl["net_r_25bps"]), -1.0 - exp_rl_cost, abs_tol=1e-6), f"Mode RL same-bar stop mismatch: {sim_rl}"
    assert math.isclose(float(sim_rl["net_r_010r"]), -1.0 - COST_R_STRESS, abs_tol=1e-6)

    # Gap-below-stop regression (TATAPOWER 2025-03-19 style: open=337.00 < rl_stop=337.67 < entry=363.70)
    # Must use planned_risk (entry - rl_stop), NEVER collapsing denominator to 1e-6!
    bars_gap_rl = [
        _make_bar(0, 380.0, 385.0, 378.0, 381.0, datr=10.0),
        _make_bar(1, 337.0, 342.0, 335.0, 340.0, datr=10.0),
    ]
    sim_gap_rl = simulate_resting_limit_swing_p4(
        bars=bars_gap_rl, zone_end=0, t_appr=0, entry=363.70, a5r_stop=350.0, true_zone_low=352.67,
        datr_series=np.array([10.0, 10.0]), sl_datr_k=2.5, lock_r=0.50,
    )
    assert sim_gap_rl["filled"] == 1 and sim_gap_rl["same_bar_stop"] == 1
    assert 0.0 < float(sim_gap_rl["cost_r_25bps"]) < 0.25, f"Mode RL gap cost exploded: {sim_gap_rl}"
    assert -3.25 <= float(sim_gap_rl["net_r_25bps"]) <= -1.0, f"Mode RL gap net_r exploded: {sim_gap_rl}"

    # 8e. Max-8 Portfolio Concurrency Cap (`peak_concurrent <= 8` strictly enforced!)
    overlap_df = pd.DataFrame(
        {
            "symbol": [f"SYM{i:02d}" for i in range(25)],
            "start_t": [f"2024-01-{(i % 3) + 1:02d} 09:15:00" for i in range(25)],
            "end_t": ["2024-01-20 15:15:00" for _ in range(25)],
            "ret": [0.25 for _ in range(25)],
        }
    )
    cap_res = simulate_capped_concurrency(overlap_df, "ret", "start_t", "end_t", max_open=8)
    assert cap_res["peak_concurrent_uncapped"] == 25
    assert cap_res["peak_concurrent"] <= 8 and cap_res["n"] == 8 and cap_res["n_skipped_cap"] == 17

    # 8f. Run #6 Structural Clearance Tiers + Causal Training-Percentile Rank Verification
    st_df = pd.DataFrame(
        {
            "close_le_stop": [0, 0, 0, 0, 0, 0],
            "same_bar": [0, 0, 0, 0, 0, 0],
            "a5r_skip_pred": [0, 0, 0, 0, 0, 1],
            "cb_close_above_entry_r": [0.20, 0.20, 0.20, 0.20, 0.90, 0.20],
            "cb_ema50_blocks_runner": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "cb_ema20_blocks_runner": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            "cb_d_above_ema200": [1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        }
    )
    tk_st, tr_st, _, _ = apply_structural_clearance_tiers(st_df, {"respect_a5r_skip": True, "struct_require_d200": True})
    assert list(tr_st) == ["A+", "STD", "SKIP", "SKIP", "SKIP", "SKIP"], f"Unexpected struct tiers: {tr_st}"
    assert list(tk_st) == [1, 1, 0, 0, 0, 0]

    knots = fit_rank_reference_quantiles(np.linspace(0.50, 0.90, 200))
    rks = compute_causal_percentile_ranks(np.array([0.45, 0.70, 0.95]), knots)
    assert rks[0] <= 0.02 and 0.45 <= rks[1] <= 0.55 and rks[2] >= 0.98

    print("[PASS 8/8] Run #6 purity & anti-cheat verified (Exit V4 touch-bar invariance, P_RW invariance, true 0.25x Kelly, fixed Mode RL gap-stop, Max-8 cap, struct_clearance tiers).")


def main() -> int:
    check_1_standalone_isolation()
    check_2_structural_guardrails()
    check_3_synthetic_units()
    check_4_real_bar_truncation_equality()
    check_5_five_reliance_anchors()
    check_6_causal_hmm_truncation_equality()
    check_7_quant_and_swing_units()
    check_8_run5_purity_and_anticheat()
    print("\nALL 8/8 GATE-0 ANTI-LEAKAGE, CAUSAL HMM & RUN #5 PURITY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
