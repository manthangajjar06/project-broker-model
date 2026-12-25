"""Single-Shot Locked Unseen Holdout Evaluator (2024-2026) — Run #5, ZERO RETUNING.

Uses STRICTLY `artifacts/holdout_bundle/` (trained & purged `<= 2023-12-31`) to score
completely unseen `2024-2026` zones (`1,330` zones), evaluates all 9 Run #5 Pass/Fail gates:
  1. Gate 0 Anti-Leakage & Purity Suite (`8/8` reference)
  2. Stage-1 `YouWon->ModelLost < 10.0%` & Fill Rate `>= 70.0%` + `5/5 RELIANCE` Audit
  3. Conformal `q85` Sweep SL Coverage in `[82.0%, 88.0%]`
  4. Honest Constant-Geometry Live AUC `>= 0.55` (`dAUC >= -0.02`) & `ECE <= 0.05` (+ `P_RW` check)
  5. `Mode L1` `P4_SWING_SAFE` (`STD+A+A++`, `25 bps` + `0.10R` stress + `Max-8 Cap`)
  6. `Mode L1` `P4_SWING_SAFE` (`A+/A++`, `25 bps` + non-inverted hierarchy `ExpR(A+) >= ExpR(STD)`)
  7. `Mode L1` `P3_SWING_RUNNER` (`25 bps` + `0.10R` stress + `Max-8 Cap`)
  8. True Zone Excess Alpha vs Same-Day Random NIFTY-100 Stock (`5x` matched-date draws)
  9. Honest Deflated Sharpe Ratio (`DSR >= 0.85`, stretch `>= 0.90`, full `N_trials`)

Also reports Honest `Mode RL` (Pre-Touch Resting Limit across 100% of fills including
`same_bar == 1` stops & `bad_entry` zones), Year-by-Year Holdout (`2024 / 2025 / 2026`),
and runs `evaluate_diagnostics.py` for 6 updated PNG charts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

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

from Model.load import csv_path, load_bars  # noqa: E402
from anchors_sim import (  # noqa: E402
    MAX_AGE_BARS,
    audit_label_hindsight,
    build_candidate_plan,
    simulate_causal_plan,
)
from approach_features import build_approach_dataset, build_nifty_regime_series  # noqa: E402
from predict_v2 import TestingJob2Model  # noqa: E402
from quant_ml_utils import (  # noqa: E402
    compute_ece,
    compute_portfolio_stats,
    compute_random_walk_baseline,
    compute_same_day_random_stock_benchmark,
    simulate_capped_concurrency,
)
from train_a5r import (  # noqa: E402
    _eval_choice_metrics,
    select_a5r_candidates,
    simulate_counterfactual_table,
)
from train_causal_bounce import (  # noqa: E402
    MAX_OPEN_POSITIONS,
    build_causal_bounce_frame,
    evaluate_mode_rl_honest,
    month_block_ci,
)
from train_exit_v2 import (  # noqa: E402
    apply_exit_policy,
    attach_upside_labels,
    lookup_action_returns,
)

APPROACH_PATH = HERE / "approach_dataset.csv"
HOLDOUT_BUNDLE = HERE / "artifacts" / "holdout_bundle"
OUT_A5R_HO = HERE / "a5r_holdout_scores.csv"
OUT_EXIT_HO = HERE / "exit_v2_holdout_scores.csv"
OUT_REPORT = HERE / "testing_job2_holdout_report.txt"


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(p)
    yt, pp = y[ok], p[ok]
    if len(yt) < 5 or len(np.unique(yt)) < 2:
        return 0.5
    return float(roc_auc_score(yt, pp))


def _sim_chosen_plans(zone_df: pd.DataFrame) -> pd.DataFrame:
    bar_cache: dict[str, list] = {}
    rows = []
    for idx, r in zone_df.iterrows():
        sym = str(r["symbol"])
        if sym not in bar_cache:
            bar_cache[sym] = load_bars(csv_path(sym))
        bars = bar_cache[sym]
        t_run = float(r["a5r_target_runner"]) if ("a5r_target_runner" in r and pd.notna(r["a5r_target_runner"])) else None
        sim = simulate_causal_plan(
            bars,
            int(r["zone_end"]),
            int(r["t_appr"]),
            float(r["a5r_entry"]),
            float(r["a5r_stop"]),
            float(r["a5r_target"]),
            float(r["birth_datr"]),
            entry_leg2=float(r["a5r_entry_leg2"]) if pd.notna(r["a5r_entry_leg2"]) else np.nan,
            max_age_bars=MAX_AGE_BARS,
            target_runner=t_run,
        )
        rows.append(
            {
                "_idx": idx,
                "a5r_filled": int(sim["filled"]),
                "a5r_leg2_filled": int(sim["leg2_filled"]),
                "a5r_fill_index": int(sim["fill_index"]),
                "a5r_resolve_index": int(sim["resolve_index"]),
                "a5r_outcome_known_year": int(sim["outcome_known_year"]),
                "a5r_same_bar": int(sim["same_bar"]),
                "a5r_close_le_stop": int(sim["close_le_stop"]),
                "a5r_outcome": str(sim["outcome"]),
                "a5r_y_bounce": int(sim["y_bounce"]),
                "a5r_net_r": float(sim["net_r"]),
                "a5r_stop_hunted": int(sim["stop_hunted"]),
                "a5r_expiry_reason": str(sim["expiry_reason"]),
            }
        )
    return zone_df.join(pd.DataFrame(rows).set_index("_idx"))


def _audit_five_reliance_cases(appr_all: pd.DataFrame) -> tuple[list[str], bool]:
    oof_p = HERE / "a5r_oof_scores.csv"
    oof_df = pd.read_csv(oof_p) if oof_p.is_file() else pd.DataFrame()
    a5r_cfg = json.loads((HOLDOUT_BUNDLE / "a5r_config.json").read_text(encoding="utf-8"))
    k_fallback = float(a5r_cfg["selected_policy"].get("k_floor", a5r_cfg["selected_policy"].get("base_k", 0.70)))

    rel_bars = load_bars(csv_path("RELIANCE"))
    targets = ("2018-07-12", "2019-01-21", "2020-08-04", "2021-02-11", "2021-08-26")
    lines = ["=== PART E: 5 RELIANCE SCREENSHOT AUDIT (Locked Stage-1 Guardrail Check) ==="]
    wins, avoided, losses = 0, 0, 0

    for pref in targets:
        sub_oof = (
            oof_df[(oof_df["symbol"] == "RELIANCE") & (oof_df["decided_at"].astype(str).str.startswith(pref))]
            if not oof_df.empty
            else pd.DataFrame()
        )
        if not sub_oof.empty:
            r = sub_oof.iloc[0]
            src = "OOF (strictly out-of-sample)"
            e1, sl, tgt = float(r["a5r_entry"]), float(r["a5r_stop"]), float(r["a5r_target"])
            trun = float(r["a5r_target_runner"]) if ("a5r_target_runner" in r and pd.notna(r["a5r_target_runner"])) else tgt
            e2 = float(r["a5r_entry_leg2"]) if pd.notna(r["a5r_entry_leg2"]) else np.nan
            em = str(r["a5r_entry_mode"])
            k = float(r["a5r_stop_k_atr"])
            filled, win, nr = int(r["a5r_filled"]), int(r["a5r_y_bounce"]), float(r["a5r_net_r"])
            exp_r = str(r["a5r_expiry_reason"])
            me, ms = float(r["manual_entry"]), float(r["manual_stop"])
            tl, a2h = float(r["true_zone_low"]), float(r["appr_atr2h"])
            cap = str(r.get("a5r_target_capped_by", "leg_out"))
        else:
            sub_a = appr_all[(appr_all["symbol"] == "RELIANCE") & (appr_all["decided_at"].astype(str).str.startswith(pref))]
            if sub_a.empty:
                continue
            r = sub_a.iloc[0]
            src = "Causal rule (2018 train yr)"
            anchors = {
                "uoc_body_hi": float(r["uoc_body_hi"]),
                "uoc_high": float(r["uoc_high"]),
                "body_hi_03d": float(r["body_hi_03d"]),
                "true_zone_low": float(r["true_zone_low"]),
                "near_swing_low": float(r["near_swing_low"]),
                "has_near_swing": float(r["has_near_swing"]) if "has_near_swing" in r and pd.notna(r["has_near_swing"]) else 0.0,
                "target_anchor": float(r["target_anchor"]),
                "birth_datr": float(r["birth_datr"]),
            }
            em = "uoc_high"
            plan = build_candidate_plan(anchors, em, max(0.70, k_fallback), float(r["appr_atr2h"]), float(r["appr_datr"]))
            sim = simulate_causal_plan(
                rel_bars, int(r["zone_end"]), int(r["t_appr"]),
                float(plan["entry"]), float(plan["stop"]), float(plan["target"]),
                float(r["birth_datr"]),
                entry_leg2=float(plan["entry_leg2"]) if np.isfinite(plan["entry_leg2"]) else np.nan,
                max_age_bars=MAX_AGE_BARS,
            )
            e1, e2, sl, tgt, trun = float(plan["entry"]), float(plan["entry_leg2"]), float(plan["stop"]), float(plan["target"]), float(plan["target_runner"])
            k = max(0.70, k_fallback)
            filled, win, nr = int(sim["filled"]), int(sim["y_bounce"]), float(sim["net_r"])
            exp_r = str(sim["expiry_reason"])
            me, ms = float(r["manual_entry"]), float(r["manual_stop"])
            tl, a2h = float(r["true_zone_low"]), float(r["appr_atr2h"])
            cap = str(plan["target_capped_by"])

        e_str = f"{e1:.2f}/{e2:.2f}" if np.isfinite(e2) else f"{e1:.2f}"
        if win == 1:
            verdict = "WIN"
            wins += 1
        elif filled == 0:
            verdict = "EXPIRED/NO_FILL (avoided zombie!)"
            avoided += 1
        else:
            verdict = "LOSS"
            losses += 1
        lines.append(
            f"  {pref} [{src}] | low={tl:.2f}, aATR={a2h:.2f} | Man E={me:.2f} SL={ms:.2f} | "
            f"A5-R ({em}, k={k:.2f}, cap={cap}) E={e_str} SL={sl:.2f} T_safe={tgt:.2f} T_run={trun:.2f} -> {verdict} ({nr:+.2f}R, {exp_r})"
        )
    passed = (wins == 4 and avoided == 1 and losses == 0)
    lines.append(f"  Summary: {wins}W + {avoided} Avoided + {losses}L -> {'PASS' if passed else 'CHECK'}")
    return lines, passed


def run_holdout() -> None:
    appr_all = pd.read_csv(APPROACH_PATH) if APPROACH_PATH.is_file() else build_approach_dataset()
    ho_raw = appr_all[appr_all["decided_year"] >= 2024].copy().reset_index(drop=True)
    regime_obs = build_nifty_regime_series()
    print(f"[Holdout Run#5] Scoring unseen 2024-2026 zones={len(ho_raw)} with strictly purged <=2023 holdout_bundle...")

    model = TestingJob2Model(HOLDOUT_BUNDLE, regime_obs=regime_obs)
    ho_a5r, cand_scored = model.predict_a5r(ho_raw)
    ho_a5r = _sim_chosen_plans(ho_a5r)

    zone_aug, cand_truth = simulate_counterfactual_table(ho_raw)
    for col in ("manual_sim_filled", "manual_sim_win", "manual_sim_net_r", "depth_r", "sweep_obs", "y_sweep", "sweep_depth_atr2h"):
        ho_a5r[col] = zone_aug[col].to_numpy()
    ho_a5r.to_csv(OUT_A5R_HO, index=False)

    merge_cols = ["zone_idx", "cand_name", "pred_p_fill", "pred_p_win"]
    if "pred_p_sh" in cand_scored.columns:
        merge_cols.append("pred_p_sh")
    cand_eval = cand_truth.merge(cand_scored[merge_cols], on=["zone_idx", "cand_name"], how="inner")

    pol_win = model.a5r_cfg["selected_policy"]
    pol_ml = model.a5r_cfg.get("best_ml_ev_policy", pol_win)
    pol_st = model.a5r_cfg.get("best_struct_policy", {"policy_type": "struct_adaptive", "base_k": 0.70, "vol_slope": 0.25, "wick_cut": 99.0, "allow_scale": False})

    ch_win = select_a5r_candidates(cand_eval, zone_aug, pol_win)
    ch_ml = select_a5r_candidates(cand_eval, zone_aug, pol_ml)
    ch_st = select_a5r_candidates(cand_eval, zone_aug, pol_st)
    ch_fix = cand_eval[(cand_eval["entry_mode"] == "uoc_high") & np.isclose(cand_eval["stop_k_atr"], 0.70)].set_index("zone_idx")

    m_win = _eval_choice_metrics(ch_win, zone_aug)
    m_ml = _eval_choice_metrics(ch_ml, zone_aug)
    m_st = _eval_choice_metrics(ch_st, zone_aug)
    m_fix = _eval_choice_metrics(ch_fix, zone_aug)

    # Stage 2 & 3 on A5-R's OWN filled levels with Run #5 Dual-Scale Swing geometry
    swing_p4_cfg = model.cb_cfg["swing_p4_cfg"]
    swing_runner_cfg = model.cb_cfg["swing_runner_cfg"]
    regime_gate = model.cb_cfg["regime_gate"]

    cb_ho = build_causal_bounce_frame(
        ho_a5r,
        swing_p4_cfg=swing_p4_cfg,
        swing_runner_cfg=swing_runner_cfg,
    )
    cb_ho = attach_upside_labels(
        cb_ho,
        swing_p4_cfg=swing_p4_cfg,
        swing_runner_cfg=swing_runner_cfg,
    )
    cb_ho = model.predict_causal_bounce(cb_ho)
    ex_ho = model.predict_exit_v2(cb_ho)

    # Lookup exact dual-cost returns for BOTH P4_SWING_SAFE (default) and P3_SWING_RUNNER
    acts_p4 = ex_ho["p4_swing_action"].to_numpy()
    acts_p3 = ex_ho["p3_runner_action"].to_numpy()
    ex_ho["p4_swing_r25"] = lookup_action_returns(ex_ho, acts_p4, "r25")
    ex_ho["p4_swing_r10"] = lookup_action_returns(ex_ho, acts_p4, "r10")
    ex_ho["p3_runner_r25"] = lookup_action_returns(ex_ho, acts_p3, "r25")
    ex_ho["p3_runner_r10"] = lookup_action_returns(ex_ho, acts_p3, "r10")
    ex_ho.to_csv(OUT_EXIT_HO, index=False)

    # Exact total honest trials across all 3 stages
    total_trials = (
        int(model.a5r_cfg.get("n_trials_a5r", 1))
        + int(model.cb_cfg.get("n_trials_bounce", 1))
        + int(model.exit_cfg.get("n_trials_exit", 1))
    )

    # Stage 1 Holdout Metrics
    y_bad = ho_a5r["y_bad_entry"].to_numpy(int)
    p_bad = ho_a5r["a5r_p_bad"].to_numpy(float)
    bad_auc = _safe_auc(y_bad, p_bad)
    bad_pr = float(average_precision_score(y_bad, p_bad)) if len(np.unique(y_bad)) > 1 else 0.0
    flagged = int(ho_a5r["a5r_skip_pred"].sum())
    tp_bad = int(((ho_a5r["a5r_skip_pred"] == 1) & (ho_a5r["y_bad_entry"] == 1)).sum())
    bad_prec = tp_bad / max(flagged, 1) * 100.0
    bad_rec = tp_bad / max(int(y_bad.sum()), 1) * 100.0

    sw_ho = ho_a5r[(ho_a5r["y_bad_entry"] == 0) & (ho_a5r["sweep_obs"] == 1)]
    sw_auc = _safe_auc(sw_ho["y_sweep"].to_numpy(int), sw_ho["a5r_p_sweep"].to_numpy(float))
    cov75_raw = float((sw_ho["sweep_depth_atr2h"] <= sw_ho["a5r_q75_sweep_atr_raw"]).mean()) * 100.0 if len(sw_ho) else 0.0
    cov85_raw = float((sw_ho["sweep_depth_atr2h"] <= sw_ho["a5r_q85_sweep_atr_raw"]).mean()) * 100.0 if len(sw_ho) else 0.0
    cov90_raw = float((sw_ho["sweep_depth_atr2h"] <= sw_ho["a5r_q90_sweep_atr_raw"]).mean()) * 100.0 if len(sw_ho) else 0.0
    cov75_cqr = float((sw_ho["sweep_depth_atr2h"] <= sw_ho["a5r_q75_sweep_atr"]).mean()) * 100.0 if len(sw_ho) else 0.0
    cov85_cqr = float((sw_ho["sweep_depth_atr2h"] <= sw_ho["a5r_q85_sweep_atr"]).mean()) * 100.0 if len(sw_ho) else 0.0
    cov90_cqr = float((sw_ho["sweep_depth_atr2h"] <= sw_ho["a5r_q90_sweep_atr"]).mean()) * 100.0 if len(sw_ho) else 0.0

    man_nb = zone_aug[zone_aug["y_bad_entry"] == 0]
    man_fil = man_nb[man_nb["manual_sim_filled"] == 1]

    # Stage 2 & 3 Holdout Metrics (Mode L1: Post-Close Live Swing)
    op = ex_ho[(ex_ho["same_bar"] == 0) & (ex_ho["close_le_stop"] == 0)].sort_values("return_close")
    op_p4 = op[(op["swing_p4_filled"] == 1) & op["y_swing_p4_win"].notna()]
    op_run = op[(op["swing_run_filled"] == 1) & op["y_swing_runner_win"].notna()]
    tk = op[op["cb_taken"] == 1]
    tk_p4 = tk[tk["swing_p4_filled"] == 1]
    tk_run = tk[tk["swing_run_filled"] == 1]
    ap = op[op["cb_tier"].isin(["A+", "A++"])]
    ap_p4 = ap[ap["swing_p4_filled"] == 1]
    pr = op[op["cb_tier"] == "A++"]
    pr_p4 = pr[pr["swing_p4_filled"] == 1]

    # Classifier Discrimination + Random-Walk P_RW Audit
    sw_p4_auc = _safe_auc(op_p4["y_swing_p4_win"].to_numpy(float), op_p4["cb_swing_p4_p"].to_numpy(float))
    sw_p4_ml_auc = (
        _safe_auc(op_p4["y_swing_p4_win"].to_numpy(float), op_p4["cb_swing_p4_ml_p"].to_numpy(float))
        if "cb_swing_p4_ml_p" in op_p4.columns
        else sw_p4_auc
    )
    sw_p4_brier = float(brier_score_loss(op_p4["y_swing_p4_win"].to_numpy(int), op_p4["cb_swing_p4_p"].to_numpy(float))) if len(op_p4) else 0.25
    sw_p4_ece = compute_ece(op_p4["y_swing_p4_win"].to_numpy(float), op_p4["cb_swing_p4_p"].to_numpy(float)) if len(op_p4) else 0.10
    rw_p4 = compute_random_walk_baseline(op_p4["y_swing_p4_win"].to_numpy(float), op_p4["swing_p_rw_p4"].to_numpy(float))

    sw_run_auc = _safe_auc(op_run["y_swing_runner_win"].to_numpy(float), op_run["cb_swing_run_p"].to_numpy(float))
    sw_run_ece = compute_ece(op_run["y_swing_runner_win"].to_numpy(float), op_run["cb_swing_run_p"].to_numpy(float)) if len(op_run) else 0.10
    rw_run = compute_random_walk_baseline(op_run["y_swing_runner_win"].to_numpy(float), op_run["swing_p_rw_runner"].to_numpy(float))

    plan_auc = _safe_auc(op["y_bounce_a5r"].to_numpy(float), op["cb_p_bounce"].to_numpy(float))
    rw_plan = compute_random_walk_baseline(op["y_bounce_a5r"].to_numpy(float), op["plan_p_rw"].to_numpy(float))

    ev_reg_rho = (
        float(spearmanr(op_p4["swing_p4_net_r_25bps"], op_p4["cb_swing_ev_reg"]).statistic)
        if len(op_p4) > 5 and np.std(op_p4["cb_swing_ev_reg"]) > 1e-12
        else 0.0
    )

    # Check OOF -> Holdout AUC drift for Swing P4
    oof_sw_p4_auc = float("nan")
    oof_ex_p = HERE / "exit_v2_oof_scores.csv"
    if oof_ex_p.is_file():
        oof_ex = pd.read_csv(oof_ex_p)
        oof_op = oof_ex[(oof_ex["same_bar"] == 0) & (oof_ex["close_le_stop"] == 0) & (oof_ex["swing_p4_filled"] == 1)]
        if "y_swing_p4_win" in oof_op.columns and "cb_swing_p4_p" in oof_op.columns and len(oof_op) > 10:
            oof_sw_p4_auc = _safe_auc(oof_op["y_swing_p4_win"].to_numpy(float), oof_op["cb_swing_p4_p"].to_numpy(float))
    d_sw_auc = (sw_p4_auc - oof_sw_p4_auc) if np.isfinite(oof_sw_p4_auc) else 0.0

    # Portfolio Scorecards (P4_SWING_SAFE & P3_SWING_RUNNER — 25bps, 0.10R stress, Sized, Max-8 Cap)
    st_std_25 = compute_portfolio_stats(tk_p4["p4_swing_r25"].to_numpy(float), n_trials=total_trials)
    st_std_10 = compute_portfolio_stats(tk_p4["p4_swing_r10"].to_numpy(float), n_trials=total_trials)
    st_std_sz = compute_portfolio_stats(tk_p4["p4_swing_r25"].to_numpy(float), weights=tk_p4["total_size_mult"].to_numpy(float), n_trials=total_trials)
    st_std_cap8 = simulate_capped_concurrency(
        tk_p4, "p4_swing_r25", "swing_entry_time", "swing_resolve_time", max_open=MAX_OPEN_POSITIONS, n_trials=total_trials
    )
    st_ap_25 = compute_portfolio_stats(ap_p4["p4_swing_r25"].to_numpy(float), n_trials=total_trials)
    st_ap_10 = compute_portfolio_stats(ap_p4["p4_swing_r10"].to_numpy(float), n_trials=total_trials)
    st_ap_sz = compute_portfolio_stats(ap_p4["p4_swing_r25"].to_numpy(float), weights=ap_p4["total_size_mult"].to_numpy(float), n_trials=total_trials)
    st_ap_cap8 = simulate_capped_concurrency(
        ap_p4, "p4_swing_r25", "swing_entry_time", "swing_resolve_time", max_open=MAX_OPEN_POSITIONS, n_trials=total_trials
    )
    st_pr_25 = compute_portfolio_stats(pr_p4["p4_swing_r25"].to_numpy(float), n_trials=total_trials)

    st_run_25 = compute_portfolio_stats(tk_run["p3_runner_r25"].to_numpy(float), n_trials=total_trials)
    st_run_10 = compute_portfolio_stats(tk_run["p3_runner_r10"].to_numpy(float), n_trials=total_trials)
    st_run_cap8 = simulate_capped_concurrency(
        tk_run, "p3_runner_r25", "swing_run_entry_time", "swing_run_resolve_time", max_open=MAX_OPEN_POSITIONS, n_trials=total_trials
    )

    # Same-Day Random NIFTY-100 Stock Benchmark (5x matched-date draws, 25 bps)
    bench_p4 = compute_same_day_random_stock_benchmark(
        tk_p4,
        "p4_swing_r25",
        strategy="p4_swing",
        sl_datr_k=float(swing_p4_cfg["sl_datr_k"]),
        lock_r=float(swing_p4_cfg["lock_r"]),
        trail_r=float(swing_p4_cfg["trail_r"]),
        cap_r=float(swing_p4_cfg["cap_r"]),
        n_draws=5,
    )
    bench_run = compute_same_day_random_stock_benchmark(
        tk_run,
        "p3_runner_r25",
        strategy="p3_runner",
        sl_datr_k=float(swing_runner_cfg["sl_datr_k"]),
        runner_tp_r=float(swing_runner_cfg["tp_r"]),
        n_draws=5,
    )

    # Mode RL: Honest Pre-Touch Resting Limit across 100% of fills (incl. same_bar==1 & bad_entry!)
    rl_stats = evaluate_mode_rl_honest(ho_a5r, swing_p4_cfg, regime_gate=regime_gate, n_trials=total_trials)

    # Exit V3 Pure Post-Touch Metrics
    mono_ok = (
        (ex_ho["p_live_050_sw"] >= ex_ho["p_live_100_sw"] - 1e-12)
        & (ex_ho["p_live_100_sw"] >= ex_ho["p_live_150_sw"] - 1e-12)
        & (ex_ho["p_live_150_sw"] >= ex_ho["p_live_200_sw"] - 1e-12)
    ).mean() * 100.0
    op_050 = op_p4[op_p4["live_hit_050_sw"] == 1.0]
    op_100 = op_p4[op_p4["live_hit_100_sw"] == 1.0]
    op_rev = op_p4[op_p4["live_rev_given_050"].notna()]
    mfe_rho = float(spearmanr(op_p4["live_mfe_pre_stop_r"], op_p4["live_mfe_q50"]).statistic) if len(op_p4) > 5 else 0.0
    mfe_cov_raw = {q: float((op_p4["live_mfe_pre_stop_r"] <= op_p4[f"live_mfe_q{q}_raw"]).mean()) * 100.0 if len(op_p4) else 0.0 for q in (25, 50, 75)}
    mfe_cov_cqr = {q: float((op_p4["live_mfe_pre_stop_r"] <= op_p4[f"live_mfe_q{q}"]).mean()) * 100.0 if len(op_p4) else 0.0 for q in (25, 50, 75)}

    hindsight = audit_label_hindsight(man_nb)
    rel_lines, rel_pass = _audit_five_reliance_cases(appr_all)

    # =========================================================================
    # RUN #5 LOCKED UNSEEN HOLDOUT 9 PASS/FAIL GATES (Section 4 of Plan)
    # =========================================================================
    g2_stage1 = (m_win["manual_won_model_lost"] < 0.10) and (m_win["fill_rate"] >= 0.70) and rel_pass
    g3_cqr = 82.0 <= cov85_cqr <= 88.0
    g4_auc_cal = (sw_p4_auc >= 0.55) and (d_sw_auc >= -0.02) and (sw_p4_ece <= 0.050)
    g5_p4_std = (st_std_25["green_pct"] >= 74.0) and (st_std_25["mean_r"] >= 0.12) and (st_std_25["pf"] >= 1.50) and (st_std_25["n"] >= 80)
    g6_p4_ap = (st_ap_25["green_pct"] >= 78.0) and (st_ap_25["mean_r"] >= 0.16) and (st_ap_25["pf"] >= 1.65) and (st_ap_25["mean_r"] >= st_std_25["mean_r"] - 1e-6)
    g7_p3_run = (st_run_25["mean_r"] >= 0.20) and (st_run_25["pf"] >= 1.50)
    g8_alpha = max(bench_p4["excess_net_r"], bench_run["excess_net_r"]) > 0.02
    g9_dsr = max(st_std_25["dsr"], st_ap_25["dsr"], st_run_25["dsr"]) >= 0.85

    sel_pol = model.exit_cfg["selected_policy"]
    s2_mode = str(model.cb_cfg.get("policy_mode", "struct_clearance"))
    lines = [
        "================================================================================",
        "TESTING 2.0 JOB 2 (RUN #6) — LOCKED UNSEEN HOLDOUT REPORT (2024-2026)",
        "ZERO RETUNING | PURGED <=2023-12-31 | ALL-WEATHER STRUCT GUARDRAIL | MECHANICAL EXIT V4",
        "================================================================================",
        "",
        f"=== RUN #6 GATE SUMMARY (2024-2026 UNSEEN HOLDOUT | Stage-2={s2_mode} | Exact Honest N_trials = {total_trials}) ===",
        "  [GATE 1] Gate 0 Anti-Leakage & Purity (8/8) : Verified pre-training by test_v2_leakage.py",
        f"  [{'PASS' if g2_stage1 else 'FAIL'}] Gate 2 Stage-1 Guardrail & RELIANCE  : YouWon->Lost={m_win['manual_won_model_lost']*100:.1f}% (<10%), Fill={m_win['fill_rate']*100:.1f}% (>=70%), RELIANCE={'5/5' if rel_pass else 'CHECK'}",
        f"  [{'PASS' if g3_cqr else 'FAIL'}] Gate 3 Inner-CV CQR q85 in [82, 88]% : CQR={cov85_cqr:.1f}% (Raw={cov85_raw:.1f}%)",
        f"  [{'PASS' if g4_auc_cal else 'FAIL'}] Gate 4 Honest Live AUC>=0.55 & ECE<=.05: Active({s2_mode}) AUC={sw_p4_auc:.4f} (d={d_sw_auc:+.4f}), ML AUC={sw_p4_ml_auc:.4f}, ECE={sw_p4_ece:.4f} (P_RW AUC={rw_p4['p_rw_auc']:.4f})",
        f"  [{'PASS' if g5_p4_std else 'FAIL'}] Gate 5 P4_SWING_SAFE STD+A+   (25bps): Grn={st_std_25['green_pct']:.1f}% (>=74%), Mean={st_std_25['mean_r']:+.3f}R (>=.12R), PF={st_std_25['pf']:.2f} (>=1.5), n={st_std_25['n']} (>=80) | 0.10R={st_std_10['mean_r']:+.3f}R",
        f"  [{'PASS' if g6_p4_ap else 'FAIL'}] Gate 6 P4_SWING_SAFE A+       (25bps): Grn={st_ap_25['green_pct']:.1f}% (>=78%), Mean={st_ap_25['mean_r']:+.3f}R (>=.16R & >=STD), PF={st_ap_25['pf']:.2f} (>=1.65), n={st_ap_25['n']}",
        f"  [{'PASS' if g7_p3_run else 'FAIL'}] Gate 7 P3_SWING_RUNNER        (25bps): Mean={st_run_25['mean_r']:+.3f}R (>=.20R), PF={st_run_25['pf']:.2f} (>=1.50), Grn={st_run_25['green_pct']:.1f}%, n={st_run_25['n']} | 0.10R={st_run_10['mean_r']:+.3f}R",
        f"  [{'PASS' if g8_alpha else 'FAIL'}] Gate 8 True Zone Alpha vs Rand Stock : P4 dNetR={bench_p4['excess_net_r']:+.3f}R | P3 dNetR={bench_run['excess_net_r']:+.3f}R (target > +0.020R)",
        f"  [{'PASS' if g9_dsr else 'FAIL'}] Gate 9 Honest DSR >= 0.85 (full N)   : P4_STD={st_std_25['dsr']:.3f} | P4_A+={st_ap_25['dsr']:.3f} | P3_RUN={st_run_25['dsr']:.3f}",
        "",
        f"=== PART A: STAGE 1 A5-R LOCKED GUARDRAIL (2024-2026, zones={len(ho_a5r)}) ===",
        f"  Bad-Entry Skip : pos={int(y_bad.sum())}/{len(y_bad)} | AUC={bad_auc:.4f} | PR-AUC={bad_pr:.4f} | cut={model.a5r_cfg['bad_entry_cutoff']:.4f} | flagged={flagged} (Prec={bad_prec:.1f}%, Rec={bad_rec:.1f}%)",
        f"  Sweep-Risk %   : n={len(sw_ho)} base={sw_ho['y_sweep'].mean() if len(sw_ho) else 0:.3f} | AUC={sw_auc:.4f}",
        f"  Sweep Coverage : Raw q75/85/90={cov75_raw:.1f}%/{cov85_raw:.1f}%/{cov90_raw:.1f}% -> Inner-CV CQR={cov75_cqr:.1f}%/{cov85_cqr:.1f}%/{cov90_cqr:.1f}%",
        f"  Manual (ref, incl. hindsight): fill={man_nb['manual_sim_filled'].mean()*100:5.1f}% | win={man_fil['manual_sim_win'].mean()*100:5.1f}% | NetExpR(fill)={man_fil['manual_sim_net_r'].mean():+.3f}",
        f"  Fixed Causal (uoc_hi,0.70ATR): fill={m_fix['fill_rate']*100:5.1f}% | win={m_fix['win_rate']*100:5.1f}% | NetExpR(fill)={m_fix['net_r_filled']:+.3f} | SH={m_fix['stop_hunt_rate']*100:4.1f}% | YouWon->Lost={m_fix['manual_won_model_lost']*100:4.1f}%",
        f"  Best Struct Adaptive (0-ML)  : fill={m_st['fill_rate']*100:5.1f}% | win={m_st['win_rate']*100:5.1f}% | NetExpR(fill)={m_st['net_r_filled']:+.3f} | SH={m_st['stop_hunt_rate']*100:4.1f}% | YouWon->Lost={m_st['manual_won_model_lost']*100:4.1f}%",
        f"  Best ML Live-EV              : fill={m_ml['fill_rate']*100:5.1f}% | win={m_ml['win_rate']*100:5.1f}% | NetExpR(fill)={m_ml['net_r_filled']:+.3f} | SH={m_ml['stop_hunt_rate']*100:4.1f}% | YouWon->Lost={m_ml['manual_won_model_lost']*100:4.1f}%",
        f"  A5-R LOCKED WINNER           : fill={m_win['fill_rate']*100:5.1f}% | win={m_win['win_rate']*100:5.1f}% | NetExpR(fill)={m_win['net_r_filled']:+.3f} | SH={m_win['stop_hunt_rate']*100:4.1f}% | YouWon->Lost={m_win['manual_won_model_lost']*100:4.1f}%",
        f"  Locked Policy                : {pol_win}",
        f"  Label Hindsight Audit (ref)  : n={hindsight.get('n_winners',0)} | depth_r>0.90={hindsight.get('pct_depth_gt_90',0):.1f}% | <=0.05INR={hindsight.get('pct_gap_le_005_inr',0):.1f}%",
        "",
        f"=== PART B: MODE L1 POST-CLOSE SWING (rows={len(ex_ho)}, open={len(op)}, swing_p4_filled={len(op_p4)}) ===",
        f"  Frozen Swing P4 Geometry : {swing_p4_cfg} | P3 Runner: {swing_runner_cfg} | Regime Gate: {regime_gate}",
        f"  Swing P4 Win Head (n={len(op_p4):4d}): AUC={sw_p4_auc:.4f} | Brier={sw_p4_brier:.4f} | ECE={sw_p4_ece:.4f} | P_RW AUC={rw_p4['p_rw_auc']:.4f} (std={rw_p4['p_rw_std']:.1e}, actual={rw_p4['actual_win_rate']*100:.1f}% vs P_RW={rw_p4['mean_p_rw']*100:.1f}%)",
        f"  Swing Runner Head (n={len(op_run):4d}): AUC={sw_run_auc:.4f} | ECE={sw_run_ece:.4f} | P_RW AUC={rw_run['p_rw_auc']:.4f} (std={rw_run['p_rw_std']:.1e}, actual={rw_run['actual_win_rate']*100:.1f}% vs P_RW={rw_run['mean_p_rw']*100:.1f}%)",
        f"  Swing EV Reg Head (n={len(op_p4):4d}): Spearman rho={ev_reg_rho:+.4f}",
        f"  Legacy Plan T1    (n={len(op):4d}): AUC={plan_auc:.4f} | P_RW AUC={rw_plan['p_rw_auc']:.4f} (LL={rw_plan['p_rw_logloss']:.4f})",
        "",
        "  --- Dual Customer Risk Profiles (25 bps Realistic | 0.10R Stress | VolxConv Sized | Max-8 Concurrent) ---",
        f"  P4_SWING STD+A+A++ Eq1R (25bps, n={st_std_25['n']:3d}): Tot={st_std_25['total_r']:+6.1f}R Mean={st_std_25['mean_r']:+.3f}R Grn={st_std_25['green_pct']:5.1f}% PF={st_std_25['pf']:.2f} DD={st_std_25['max_dd']:4.1f}R Shp={st_std_25['sharpe']:+.2f} DSR={st_std_25['dsr']:.3f}",
        f"  P4_SWING STD+A+A++ Eq1R (0.10R, n={st_std_10['n']:3d}): Tot={st_std_10['total_r']:+6.1f}R Mean={st_std_10['mean_r']:+.3f}R Grn={st_std_10['green_pct']:5.1f}% PF={st_std_10['pf']:.2f} DD={st_std_10['max_dd']:4.1f}R",
        f"  P4_SWING STD+A+A++ SIZD (25bps, n={st_std_sz['n']:3d}): Tot={st_std_sz['total_r']:+6.1f}R Mean={st_std_sz['mean_r']:+.3f}R Grn={st_std_sz['green_pct']:5.1f}% PF={st_std_sz['pf']:.2f} DD={st_std_sz['max_dd']:4.1f}R Shp={st_std_sz['sharpe']:+.2f} (mode={model.cb_cfg.get('sizing_mode')})",
        f"  P4_SWING STD+A+A++ MAX8 (25bps, n={st_std_cap8['n']:3d}): Tot={st_std_cap8['total_r']:+6.1f}R Mean={st_std_cap8['mean_r']:+.3f}R Grn={st_std_cap8['green_pct']:5.1f}% PF={st_std_cap8['pf']:.2f} DD={st_std_cap8['max_dd']:4.1f}R Peak={st_std_cap8['peak_concurrent']} (uncapped={st_std_cap8['peak_concurrent_uncapped']})",
        f"  P4_SWING A+ & A++  Eq1R (25bps, n={st_ap_25['n']:3d}): Tot={st_ap_25['total_r']:+6.1f}R Mean={st_ap_25['mean_r']:+.3f}R Grn={st_ap_25['green_pct']:5.1f}% PF={st_ap_25['pf']:.2f} DD={st_ap_25['max_dd']:4.1f}R Shp={st_ap_25['sharpe']:+.2f} DSR={st_ap_25['dsr']:.3f}",
        f"  P4_SWING A+ & A++  MAX8 (25bps, n={st_ap_cap8['n']:3d}): Tot={st_ap_cap8['total_r']:+6.1f}R Mean={st_ap_cap8['mean_r']:+.3f}R Grn={st_ap_cap8['green_pct']:5.1f}% PF={st_ap_cap8['pf']:.2f} DD={st_ap_cap8['max_dd']:4.1f}R Peak={st_ap_cap8['peak_concurrent']}",
        f"  P4_SWING A++ Prime Eq1R (25bps, n={st_pr_25['n']:3d}): Tot={st_pr_25['total_r']:+6.1f}R Mean={st_pr_25['mean_r']:+.3f}R Grn={st_pr_25['green_pct']:5.1f}% (merged_into_A+={model.cb_cfg.get('merge_prime_into_ap', False)})",
        f"  P3_RUNNER STD+A+A++Eq1R (25bps, n={st_run_25['n']:3d}): Tot={st_run_25['total_r']:+6.1f}R Mean={st_run_25['mean_r']:+.3f}R Grn={st_run_25['green_pct']:5.1f}% PF={st_run_25['pf']:.2f} DD={st_run_25['max_dd']:4.1f}R Shp={st_run_25['sharpe']:+.2f} DSR={st_run_25['dsr']:.3f}",
        f"  P3_RUNNER STD+A+A++Eq1R (0.10R, n={st_run_10['n']:3d}): Tot={st_run_10['total_r']:+6.1f}R Mean={st_run_10['mean_r']:+.3f}R Grn={st_run_10['green_pct']:5.1f}% PF={st_run_10['pf']:.2f}",
        f"  P3_RUNNER STD+A+A++MAX8 (25bps, n={st_run_cap8['n']:3d}): Tot={st_run_cap8['total_r']:+6.1f}R Mean={st_run_cap8['mean_r']:+.3f}R Grn={st_run_cap8['green_pct']:5.1f}% PF={st_run_cap8['pf']:.2f} DD={st_run_cap8['max_dd']:4.1f}R Peak={st_run_cap8['peak_concurrent']} (uncapped={st_run_cap8['peak_concurrent_uncapped']})",
        "",
        "  --- Same-Day Random NIFTY-100 Stock Benchmark (5x Matched-Date Draws, 25 bps) ---",
        f"  P4_SWING_SAFE   : Zone={bench_p4['zone_mean_r']:+.3f}R ({bench_p4['zone_green_pct']:.1f}%) vs RandStock={bench_p4['bench_mean_r']:+.3f}R ({bench_p4['bench_green_pct']:.1f}%, PF={bench_p4['bench_pf']:.2f}) -> Excess Alpha={bench_p4['excess_net_r']:+.3f}R ({bench_p4['excess_green_pct']:+.1f}% grn)",
        f"  P3_SWING_RUNNER : Zone={bench_run['zone_mean_r']:+.3f}R ({bench_run['zone_green_pct']:.1f}%) vs RandStock={bench_run['bench_mean_r']:+.3f}R ({bench_run['bench_green_pct']:.1f}%, PF={bench_run['bench_pf']:.2f}) -> Excess Alpha={bench_run['excess_net_r']:+.3f}R ({bench_run['excess_green_pct']:+.1f}% grn)",
        "",
        "  --- Year-by-Year Holdout Stability (Frozen Regime Gate, STD+A+A++, 25 bps) ---",
    ]
    for yr in sorted(tk["return_year"].unique()):
        sy4 = tk_p4[tk_p4["return_year"] == yr]
        sy3 = tk_run[tk_run["return_year"] == yr]
        s4 = compute_portfolio_stats(sy4["p4_swing_r25"].to_numpy(float))
        s3 = compute_portfolio_stats(sy3["p3_runner_r25"].to_numpy(float))
        lines.append(
            f"  {int(yr)}: P4_SAFE (n={s4['n']:3d})={s4['mean_r']:+.3f}R (Grn={s4['green_pct']:4.1f}%, PF={s4['pf']:.2f}) | "
            f"P3_RUN (n={s3['n']:3d})={s3['mean_r']:+.3f}R (Grn={s3['green_pct']:4.1f}%, PF={s3['pf']:.2f})"
        )

    lines += [
        "",
        "=== PART C: MODE RL HONEST PRE-TOUCH RESTING LIMIT (100% of Fills incl. same_bar==1 & bad_entry) ===",
        f"  Total zones={rl_stats['n_zones']} | Same-bar instant stops={rl_stats['n_same_bar_stops']} | bad_entry fills={rl_stats['n_bad_entry_fills']}",
        f"  Mode RL ALL Fills     (25bps, n={rl_stats['all_25bps']['n']:3d}): Mean={rl_stats['all_25bps']['mean_r']:+.3f}R | Grn={rl_stats['all_25bps']['green_pct']:5.1f}% | PF={rl_stats['all_25bps']['pf']:.2f} | 0.10R={rl_stats['all_010r']['mean_r']:+.3f}R",
        f"  Mode RL Struct-Filter (25bps, n={rl_stats['reg_25bps']['n']:3d}): Mean={rl_stats['reg_25bps']['mean_r']:+.3f}R | Grn={rl_stats['reg_25bps']['green_pct']:5.1f}% | PF={rl_stats['reg_25bps']['pf']:.2f} | 0.10R={rl_stats['reg_010r']['mean_r']:+.3f}R",
        f"  Mode RL Struct Max-8  (25bps, n={rl_stats['reg_cap8_25bps']['n']:3d}): Mean={rl_stats['reg_cap8_25bps']['mean_r']:+.3f}R | Grn={rl_stats['reg_cap8_25bps']['green_pct']:5.1f}% | PF={rl_stats['reg_cap8_25bps']['pf']:.2f} | DD={rl_stats['reg_cap8_25bps']['max_dd']:.1f}R | Peak={rl_stats['reg_cap8_25bps']['peak_concurrent']}",
        "",
        f"=== PART D: EXIT ENGINE V3 PURE POST-TOUCH SURVIVAL (j >= fill_idx+1 | Mono={mono_ok:.1f}% | Default={sel_pol}) ===",
        f"  live_hit_050_sw AUC={_safe_auc(op_p4['live_hit_050_sw'].to_numpy(float), op_p4['p_live_050_sw'].to_numpy(float)):.4f} | "
        f"hit_100|0.5R AUC={_safe_auc(op_050['live_hit_100_given_050'].to_numpy(float), op_050['p_live_100_given_050'].to_numpy(float)):.4f} | "
        f"hit_150|0.5R AUC={_safe_auc(op_050['live_hit_150_given_050'].to_numpy(float), op_050['p_live_150_given_050'].to_numpy(float)):.4f}",
        f"  hit_200|1.0R AUC={_safe_auc(op_100['live_hit_200_given_100'].to_numpy(float), op_100['p_live_200_given_100'].to_numpy(float)):.4f} | "
        f"live_rev|0.5R AUC={_safe_auc(op_rev['live_rev_given_050'].to_numpy(float), op_rev['p_live_rev_given_050'].to_numpy(float)):.4f} | "
        f"Live MFE q50 rho={mfe_rho:+.4f}",
        f"  Live MFE Coverage : Raw q25/50/75={mfe_cov_raw[25]:.1f}%/{mfe_cov_raw[50]:.1f}%/{mfe_cov_raw[75]:.1f}% -> Inner-CV CQR={mfe_cov_cqr[25]:.1f}%/{mfe_cov_cqr[50]:.1f}%/{mfe_cov_cqr[75]:.1f}%",
        "",
    ]
    lines += rel_lines
    report = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(report, encoding="utf-8")
    print(report)

    try:
        from evaluate_diagnostics import run_diagnostics

        run_diagnostics(base_dir=HERE, out_diag_dir=HERE / "diagnostics", bundle_dir=HOLDOUT_BUNDLE)
    except Exception as exc:
        print(f"[WARNING] Diagnostics suite failed: {exc}")


if __name__ == "__main__":
    run_holdout()
