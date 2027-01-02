"""Full ML & Trading Diagnostics Suite for ``RL/Model/testing 2.0 job 2/`` (Run #5).

Generates 6 publication-grade diagnostic PNG charts under `diagnostics/` plus `diagnostics_report.txt`:
  1. `confusion_matrices.png` — Confusion matrices (Bad-Entry Skip, Swing P4 STD/A+, Swing Runner, Exit V3)
  2. `roc_pr_curves.png`      — OOF vs Unseen Holdout ROC & PR curves across all 8 Run #5 classifiers
  3. `calibration_lift.png`   — Reliability diagram (ECE/Brier) + 5-Quintile Live Swing Lift
  4. `equity_drawdown.png`    — Unseen 2024-2026 Equity & Drawdown (P4 Safe Uncapped/Max-8/Sized & P3 Runner Max-8)
  5. `feature_importance.png` — Top-15 LightGBM Gain (%) audit (`< 30%` single-feature dominance gate)
  6. `shap_summary.png`       — TreeSHAP summary plot on Unseen Holdout for `causal_bounce_swing_p4`

Also prints:
  - Honest Deflated Sharpe Ratio (`DSR`) accounting for exact `N_trials` across all 3 phases
  - Inner-CV Split-Conformal CQR empirical coverage audit (`Sweep q75/85/90` & `Live MFE q25/50/75`)
  - Side-by-side Dual-Cost (`25 bps` & `0.10R`) & Max-8 Concurrent Portfolio Risk Scorecard
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

try:
    import lightgbm as lgb
except ImportError:
    lgb = None  # type: ignore[assignment]

try:
    import shap as _shap
except ImportError:
    _shap = None  # type: ignore[assignment]

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from quant_ml_utils import (  # noqa: E402
    compute_ece,
    compute_portfolio_stats,
    simulate_capped_concurrency,
)


def _has_two_classes(y: np.ndarray) -> bool:
    u = np.unique(y[np.isfinite(y)])
    return len(u) >= 2


def _cm_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt_raw = np.asarray(y_true, dtype=float)
    yp_raw = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(yt_raw) & np.isfinite(yp_raw)
    yt = yt_raw[ok].astype(int)
    yp = yp_raw[ok].astype(int)
    if len(yt) == 0:
        return {"n": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0, "acc": 0.0, "prec": 0.0, "rec": 0.0, "spec": 0.0, "f1": 0.0, "mcc": 0.0}
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    acc = (tp + tn) / max(len(yt), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    f1 = f1_score(yt, yp, zero_division=0)
    mcc = matthews_corrcoef(yt, yp) if (len(np.unique(yt)) > 1 and len(np.unique(yp)) > 1) else 0.0
    return {
        "n": int(len(yt)), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "acc": float(acc), "prec": float(prec), "rec": float(rec), "spec": float(spec),
        "f1": float(f1), "mcc": float(mcc),
    }


def _plot_cm_grid(panels: list[tuple[str, dict[str, float]]], out_path: Path) -> None:
    ncols = 3
    nrows = max(1, math.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.5, 4.4 * nrows), dpi=160)
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, (title, st) in zip(axes_arr, panels):
        mat = np.array([[st["tn"], st["fp"]], [st["fn"], st["tp"]]], dtype=float)
        ax.imshow(mat, cmap="Blues", aspect="auto")
        for (i, j), val in np.ndenumerate(mat):
            lbl = [("TN", "FP"), ("FN", "TP")][i][j]
            thresh = mat.max() * 0.55 if mat.max() > 0 else 1.0
            color = "white" if val > thresh else "#111827"
            ax.text(j, i, f"{lbl}\n{int(val)}", ha="center", va="center", fontsize=11, fontweight="bold", color=color)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual 0", "Actual 1"], fontsize=9)
        sub = (
            f"n={st['n']} | Acc={st['acc']*100:.1f}% | Prec={st['prec']*100:.1f}%\n"
            f"Rec={st['rec']*100:.1f}% | Spec={st['spec']*100:.1f}% | F1={st['f1']:.3f} | MCC={st['mcc']:+.3f}"
        )
        ax.set_title(f"{title}\n{sub}", fontsize=9.5, pad=8)
    for ax in axes_arr[len(panels) :]:
        ax.axis("off")
    fig.suptitle("Run #6 Confusion Matrices — OOF (2019–2023) vs Unseen Holdout (2024–2026)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_pr(specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], out_path: Path) -> list[str]:
    nrows = max(1, len(specs))
    fig, axes = plt.subplots(nrows, 2, figsize=(12.2, 2.9 * nrows), dpi=160)
    if nrows == 1:
        axes = np.array([axes])
    drift_lines = ["=== 2. OOF vs Unseen Holdout ROC-AUC & PR-AUC Drift (Run #6 Active Classifiers) ==="]
    for idx, (label, yo, po, yh, ph) in enumerate(specs):
        ax_roc, ax_pr = axes[idx, 0], axes[idx, 1]
        ok_o = np.isfinite(yo) & np.isfinite(po)
        ok_h = np.isfinite(yh) & np.isfinite(ph)
        yo_c, po_c = yo[ok_o], po[ok_o]
        yh_c, ph_c = yh[ok_h], ph[ok_h]
        auc_o = auc_h = ap_o = ap_h = float("nan")
        if _has_two_classes(yo_c):
            fpr_o, tpr_o, _ = roc_curve(yo_c, po_c)
            auc_o = roc_auc_score(yo_c, po_c)
            ax_roc.plot(fpr_o, tpr_o, color="#2563eb", lw=1.8, label=f"OOF (AUC={auc_o:.3f})")
            p_o, r_o, _ = precision_recall_curve(yo_c, po_c)
            ap_o = average_precision_score(yo_c, po_c)
            ax_pr.plot(r_o, p_o, color="#2563eb", lw=1.8, label=f"OOF (PR={ap_o:.3f})")
        if _has_two_classes(yh_c):
            fpr_h, tpr_h, _ = roc_curve(yh_c, ph_c)
            auc_h = roc_auc_score(yh_c, ph_c)
            ax_roc.plot(fpr_h, tpr_h, color="#dc2626", lw=1.8, ls="--", label=f"Holdout (AUC={auc_h:.3f})")
            p_h, r_h, _ = precision_recall_curve(yh_c, ph_c)
            ap_h = average_precision_score(yh_c, ph_c)
            ax_pr.plot(r_h, p_h, color="#dc2626", lw=1.8, ls="--", label=f"Holdout (PR={ap_h:.3f})")
        ax_roc.plot([0, 1], [0, 1], color="#9ca3af", lw=0.9, ls=":")
        ax_roc.set_title(f"{label} — ROC", fontsize=10, fontweight="bold")
        ax_roc.set_xlabel("FPR")
        ax_roc.set_ylabel("TPR")
        ax_roc.legend(loc="lower right", fontsize=8.5)
        ax_roc.grid(alpha=0.25)

        ax_pr.set_title(f"{label} — Precision-Recall", fontsize=10, fontweight="bold")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend(loc="best", fontsize=8.5)
        ax_pr.grid(alpha=0.25)

        drift = auc_h - auc_o if (np.isfinite(auc_o) and np.isfinite(auc_h)) else float("nan")
        drift_lines.append(
            f"  {label:32s} | OOF AUC={auc_o:.4f} PR={ap_o:.4f} | HO AUC={auc_h:.4f} PR={ap_h:.4f} | dAUC={drift:+.4f}"
        )
    fig.suptitle("Run #6 OOF (2019–2023) vs Unseen Holdout (2024–2026) ROC & PR Curves", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return drift_lines


def _plot_calibration_lift(op_oof: pd.DataFrame, op_ho: pd.DataFrame, out_path: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    lines = ["=== 3. Calibration (ECE / Brier) & 5-Quintile Constant-Geometry Swing Lift ==="]

    p_col = "cb_swing_p4_p"
    y_col = "y_swing_p4_win"

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#6b7280", ls=":", lw=1.2, label="Perfect Calibration")
    for name, df, col in (("OOF 19-23 (Swing P4)", op_oof, "#2563eb"), ("Holdout 24-26 (Swing P4)", op_ho, "#dc2626")):
        sub = df[df[y_col].notna() & df[p_col].notna()] if y_col in df.columns else pd.DataFrame()
        if len(sub) == 0:
            continue
        y = sub[y_col].to_numpy(float)
        p = np.clip(sub[p_col].to_numpy(float), 0.0, 1.0)
        ece = compute_ece(y, p, 10)
        brier = brier_score_loss(y, p)
        lines.append(f"  {name:24s}: n={len(y):4d} | Brier={brier:.4f} | ECE={ece:.4f}")
        xs, ys = [], []
        bins = np.linspace(0.0, 1.0, 11)
        for i in range(10):
            m = (p >= bins[i]) & (p <= bins[i + 1] if i == 9 else p < bins[i + 1])
            if np.sum(m) >= 5:
                xs.append(float(np.mean(p[m])))
                ys.append(float(np.mean(y[m])))
        ax.plot(xs, ys, marker="o", lw=2.0, color=col, label=f"{name} (Brier={brier:.3f}, ECE={ece:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted P(P4_SWING_SAFE Green)")
    ax.set_ylabel("Actual P4_SWING_SAFE Green Rate")
    ax.set_title("Reliability Diagram (Bounce V5 Constant-Geometry Swing P4)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    ho_sw = op_ho[op_ho[y_col].notna() & op_ho[p_col].notna()].copy() if y_col in op_ho.columns else pd.DataFrame()
    if len(ho_sw) >= 15 and ho_sw[p_col].nunique() <= 4 and "cb_tier" in ho_sw.columns:
        lines.append("  Holdout Structural Tier Lift (Bounce V6 All-Weather Structural Clearance, 25 bps):")
        t_labels, pred_m, live_g = [], [], []
        for tname in ("SKIP", "STD", "A+"):
            s = ho_sw[ho_sw["cb_tier"].isin(["A+", "A++"])] if tname == "A+" else ho_sw[ho_sw["cb_tier"] == tname]
            if len(s) == 0:
                continue
            pm = float(s[p_col].mean()) * 100.0
            lg = float(s[y_col].mean()) * 100.0
            r4 = float(s["p4_swing_r25"].dropna().mean()) if ("p4_swing_r25" in s.columns and s["p4_swing_r25"].notna().any()) else float("nan")
            r3 = float(s["p3_runner_r25"].dropna().mean()) if ("p3_runner_r25" in s.columns and s["p3_runner_r25"].notna().any()) else float("nan")
            t_labels.append(f"{tname}\n(n={len(s)})")
            pred_m.append(pm)
            live_g.append(lg)
            lines.append(f"    {tname:6s} (n={len(s):3d}): pred={pm:5.1f}% | P4_Green={lg:5.1f}% | P4_25bps={r4:+.3f}R | P3_Run={r3:+.3f}R")
        x = np.arange(len(t_labels))
        w = 0.35
        ax2.bar(x - w / 2, pred_m, width=w, color="#94a3b8", label="Pre-2024 Calibrated %")
        ax2.bar(x + w / 2, live_g, width=w, color="#059669", label="Actual Holdout Green %")
        ax2.set_xticks(x)
        ax2.set_xticklabels(t_labels)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Rate (%)")
        ax2.set_title("Holdout Structural Tier Lift (2024–2026 Swing P4)", fontsize=10.5, fontweight="bold")
        ax2.legend(fontsize=8.5)
        ax2.grid(axis="y", alpha=0.25)
    elif len(ho_sw) >= 25:
        ho_sw["q"] = pd.qcut(ho_sw[p_col].rank(method="first"), 5, labels=["Q1\nLow", "Q2", "Q3", "Q4", "Q5\nTop"])
        lines.append("  Holdout 5-Quintile Lift (Bounce V5 Constant-Geometry Swing P4, 25 bps):")
        qs, pred_m, live_g = [], [], []
        for ql in ["Q1\nLow", "Q2", "Q3", "Q4", "Q5\nTop"]:
            s = ho_sw[ho_sw["q"] == ql]
            pm = float(s[p_col].mean()) * 100.0
            lg = float(s[y_col].mean()) * 100.0
            r4 = float(s["p4_swing_r25"].dropna().mean()) if ("p4_swing_r25" in s.columns and s["p4_swing_r25"].notna().any()) else float("nan")
            r3 = float(s["p3_runner_r25"].dropna().mean()) if ("p3_runner_r25" in s.columns and s["p3_runner_r25"].notna().any()) else float("nan")
            qs.append(ql)
            pred_m.append(pm)
            live_g.append(lg)
            ql_flat = ql.replace("\n", " ")
            lines.append(f"    {ql_flat:6s} (n={len(s):3d}): pred={pm:5.1f}% | P4_Green={lg:5.1f}% | P4_25bps={r4:+.3f}R | P3_Run={r3:+.3f}R")
        x = np.arange(len(qs))
        w = 0.35
        ax2.bar(x - w / 2, pred_m, width=w, color="#94a3b8", label="Predicted Swing P4 %")
        ax2.bar(x + w / 2, live_g, width=w, color="#059669", label="Actual Swing P4 Green %")
        ax2.set_xticks(x)
        ax2.set_xticklabels(qs)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Rate (%)")
        ax2.set_title("Holdout 5-Quintile Lift (2024–2026 Swing P4)", fontsize=10.5, fontweight="bold")
        ax2.legend(fontsize=8.5)
        ax2.grid(axis="y", alpha=0.25)
    else:
        ax2.text(0.5, 0.5, "Insufficient Holdout rows for quintiles", ha="center", va="center")
        ax2.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return lines


def _plot_equity_drawdown(ex_ho: pd.DataFrame, out_path: Path, total_trials: int) -> list[str]:
    lines = [f"=== 4. Dual-Cost & Max-8 Concurrency Risk Scorecard (Unseen 2024-2026 | Honest N_trials={total_trials}) ==="]
    op = ex_ho[(ex_ho["same_bar"] == 0) & (ex_ho["close_le_stop"] == 0)].copy()
    op = op.sort_values("return_close") if "return_close" in op.columns else op

    tiers = [
        ("STD+A+A++", op[op["cb_taken"] == 1]),
        ("A+ & A++", op[op["cb_tier"].isin(["A+", "A++"])]),
        ("A++ PRIME", op[op["cb_tier"] == "A++"]),
    ]
    eval_specs = [
        ("P4Safe_25bps_Eq1R", "p4_swing_r25", None, False),
        ("P4Safe_010R_Stress", "p4_swing_r10", None, False),
        ("P4Safe_25bps_Sized", "p4_swing_r25", "total_size_mult", False),
        ("P4Safe_25bps_Max8", "p4_swing_r25", None, True),
        ("P3Run_25bps_Eq1R", "p3_runner_r25", None, False),
        ("P3Run_010R_Stress", "p3_runner_r10", None, False),
        ("P3Run_25bps_Max8", "p3_runner_r25", None, True),
    ]
    for t_name, t_df in tiers:
        lines.append(f"  --- Tier: {t_name} (n={len(t_df)}) ---")
        for lbl, col, wcol, is_cap8 in eval_specs:
            if col not in t_df.columns:
                continue
            if is_cap8:
                s_col = "swing_run_entry_time" if "p3_" in col else "swing_entry_time"
                e_col = "swing_run_resolve_time" if "p3_" in col else "swing_resolve_time"
                st = simulate_capped_concurrency(t_df, col, s_col, e_col, max_open=8, weight_col=wcol, n_trials=total_trials)
            else:
                wts = t_df[wcol].to_numpy(float) if (wcol is not None and wcol in t_df.columns) else None
                st = compute_portfolio_stats(t_df[col].to_numpy(float), weights=wts, n_trials=total_trials)
            if st["n"] == 0:
                continue
            extra = f" | Peak={st['peak_concurrent']}" if is_cap8 else ""
            lines.append(
                f"    {lbl:19s} | n={st['n']:3d} | Tot={st['total_r']:+6.1f}R | Mean={st['mean_r']:+.3f}R | Grn={st['green_pct']:5.1f}% | PF={st['pf']:4.2f} | DD={st['max_dd']:4.1f}R | Strk={st['max_streak']:2d} | Shp={st['sharpe']:+.2f} | DSR={st['dsr']:.3f}{extra}"
            )

    tk = op[op["cb_taken"] == 1].copy()
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 7.6), dpi=160, sharex=False)

    cap8_p4 = simulate_capped_concurrency(tk, "p4_swing_r25", "swing_entry_time", "swing_resolve_time", max_open=8)
    cap8_p3 = simulate_capped_concurrency(tk, "p3_runner_r25", "swing_run_entry_time", "swing_run_resolve_time", max_open=8)
    tk_c8_p4 = tk.loc[cap8_p4["accepted_indices"]] if cap8_p4["accepted_indices"] else tk.iloc[0:0]
    tk_c8_p3 = tk.loc[cap8_p3["accepted_indices"]] if cap8_p3["accepted_indices"] else tk.iloc[0:0]

    series_list = [
        ("P4_SWING_SAFE (25bps Uncapped Eq-1R)", tk, "p4_swing_r25", None, "#059669", "-"),
        ("P4_SWING_SAFE (25bps Max-8 Cap)", tk_c8_p4, "p4_swing_r25", None, "#2563eb", "--"),
        ("P4_SWING_SAFE (25bps VolxConv Sized)", tk, "p4_swing_r25", "total_size_mult", "#7c3aed", "-."),
        ("P3_SWING_RUNNER (25bps Max-8 Cap)", tk_c8_p3, "p3_runner_r25", None, "#dc2626", "-"),
    ]
    plotted = False
    for label, sub_df, col, wcol, color, ls in series_list:
        if col not in sub_df.columns or len(sub_df) < 2:
            continue
        r_raw = sub_df[col].to_numpy(float)
        if wcol and wcol in sub_df.columns:
            w_raw = sub_df[wcol].to_numpy(float)
            ok = np.isfinite(r_raw) & np.isfinite(w_raw) & (w_raw > 0)
            vals = r_raw[ok] * w_raw[ok]
        else:
            vals = r_raw[np.isfinite(r_raw)]
        if len(vals) < 2:
            continue
        eq = np.cumsum(vals)
        peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
        dd = eq - peak
        x = np.arange(1, len(eq) + 1)
        axes[0].plot(x, eq, color=color, ls=ls, lw=1.9, label=f"{label} ({eq[-1]:+.1f}R, n={len(eq)})")
        axes[1].plot(x, dd, color=color, ls=ls, lw=1.4, label=label)
        plotted = True

    if plotted:
        axes[0].axhline(0, color="#6b7280", lw=0.8, ls=":")
        axes[0].set_ylabel("Cumulative Net R")
        axes[0].set_title("Run #6 Unseen 2024–2026 Equity Curve (STD+A+ Mode L1 Dual-Scale Swing)", fontsize=11, fontweight="bold")
        axes[0].legend(fontsize=8.5, loc="best")
        axes[0].grid(alpha=0.25)

        axes[1].axhline(0, color="#6b7280", lw=0.8, ls=":")
        axes[1].set_ylabel("Drawdown (R)")
        axes[1].set_xlabel("Trade Sequence #")
        axes[1].set_title("Drawdown Curve (R)", fontsize=11, fontweight="bold")
        axes[1].grid(alpha=0.25)
    else:
        axes[0].text(0.5, 0.5, "Insufficient taken Holdout trades for equity curve", ha="center", va="center")
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return lines


def _cqr_audit_lines(a5_oof: pd.DataFrame, a5_ho: pd.DataFrame, op_oof: pd.DataFrame, op_ho: pd.DataFrame) -> list[str]:
    lines = ["=== 5. Full-Sample 5-Fold Inner-CV CQR Empirical Coverage Audit ==="]
    for split_lbl, a5_df in (("OOF 19-23", a5_oof), ("Holdout 24-26", a5_ho)):
        sw = a5_df[(a5_df["y_bad_entry"] == 0) & (a5_df["sweep_obs"] == 1)]
        if len(sw) == 0:
            continue
        raw_s, cqr_s = [], []
        for q in (75, 85, 90):
            rc = f"a5r_q{q}_sweep_atr_raw"
            cc = f"a5r_q{q}_sweep_atr"
            if rc in sw.columns:
                raw_s.append(f"q{q}={(sw['sweep_depth_atr2h'] <= sw[rc]).mean()*100:.1f}%")
            if cc in sw.columns:
                cqr_s.append(f"q{q}={(sw['sweep_depth_atr2h'] <= sw[cc]).mean()*100:.1f}%")
        lines.append(f"  Sweep SL  ({split_lbl:13s}, n={len(sw):3d}) | Raw: {', '.join(raw_s)} | CQR: {', '.join(cqr_s)}")

    for split_lbl, op_df in (("OOF 19-23", op_oof), ("Holdout 24-26", op_ho)):
        sub = op_df[op_df["live_mfe_pre_stop_r"].notna()] if "live_mfe_pre_stop_r" in op_df.columns else pd.DataFrame()
        if len(sub) == 0:
            continue
        raw_s, cqr_s = [], []
        for q in (25, 50, 75):
            rc = f"live_mfe_q{q}_raw"
            cc = f"live_mfe_q{q}"
            if rc in sub.columns:
                raw_s.append(f"q{q}={(sub['live_mfe_pre_stop_r'] <= sub[rc]).mean()*100:.1f}%")
            if cc in sub.columns:
                cqr_s.append(f"q{q}={(sub['live_mfe_pre_stop_r'] <= sub[cc]).mean()*100:.1f}%")
        lines.append(f"  Live MFE  ({split_lbl:13s}, n={len(sub):3d}) | Raw: {', '.join(raw_s)} | CQR: {', '.join(cqr_s)}")
    return lines


def _plot_feature_importance(bundle_dir: Path, out_path: Path) -> list[str]:
    lines = ["=== 6. Top-15 Feature Importance Audit by LightGBM Gain (holdout_bundle, < 30% Gate) ==="]
    heads = [
        ("a5r_bad", "A5-R Bad-Entry Veto"),
        ("a5r_ev_win", "A5-R EV P(win)"),
        ("causal_bounce_swing_p4", "Bounce V6 Swing P4 ML"),
        ("causal_bounce_swing_run", "Bounce V6 Swing Runner ML"),
    ]
    if lgb is None or not bundle_dir.exists():
        lines.append("  Skipped (lightgbm or holdout_bundle not found).")
        fig, ax = plt.subplots(figsize=(8, 3), dpi=160)
        ax.text(0.5, 0.5, "Feature importance skipped", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return lines

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=160)
    max_single_gain = 0.0
    for ax, (h_name, title) in zip(axes.ravel(), heads):
        h_dir = bundle_dir / h_name
        txts = sorted(h_dir.glob("lgb_*.txt")) if h_dir.exists() else []
        if not txts:
            ax.text(0.5, 0.5, f"{title}: no LightGBM models", ha="center", va="center")
            ax.axis("off")
            lines.append(f"  {title}: missing models in {h_dir}")
            continue
        gain_acc: dict[str, float] = {}
        for p in txts:
            booster = lgb.Booster(model_file=str(p))
            names = booster.feature_name()
            gains = booster.feature_importance(importance_type="gain")
            tot = float(np.sum(gains))
            if tot <= 0:
                continue
            for nm, g in zip(names, gains):
                gain_acc[nm] = gain_acc.get(nm, 0.0) + float(g) / tot / len(txts) * 100.0
        top = sorted(gain_acc.items(), key=lambda kv: kv[1], reverse=True)[:15]
        if not top:
            ax.text(0.5, 0.5, f"{title}: zero gain", ha="center", va="center")
            ax.axis("off")
            continue
        top_feat, top_pct = top[0]
        max_single_gain = max(max_single_gain, top_pct)
        warn = " [WARNING > 30%!]" if top_pct > 30.0 else ""
        lines.append(f"  {title}: #1={top_feat} ({top_pct:.1f}%){warn}")
        for nm, pct in top[:5]:
            lines.append(f"    - {nm:32s}: {pct:5.1f}%")
        labels = [kv[0] for kv in reversed(top)]
        vals = [kv[1] for kv in reversed(top)]
        colors = ["#dc2626" if v > 30.0 else "#2563eb" for v in vals]
        ax.barh(labels, vals, color=colors)
        ax.set_xlabel("Normalized Gain (%)")
        ax.set_title(f"{title} — Top 15 Gain", fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.25)

    lines.append(f"  Max Single-Feature Gain Across Audited Heads: {max_single_gain:.1f}% ({'PASS < 30%' if max_single_gain < 30.0 else 'FAIL'})")
    fig.suptitle("Run #6 LightGBM Top-15 Feature Gain Audit (Zero-Leakage Gate < 30%)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return lines


def _plot_shap_summary(bundle_dir: Path, op_ho: pd.DataFrame, out_path: Path) -> list[str]:
    """Generate TreeSHAP summary plot (`shap_summary.png`) for `causal_bounce_swing_p4` on Unseen Holdout."""
    lines = ["=== 7. TreeSHAP Global Feature Impact Audit (`causal_bounce_swing_p4`, Unseen Holdout) ==="]
    h_dir = bundle_dir / "causal_bounce_swing_p4"
    if not h_dir.exists():
        h_dir = bundle_dir / "causal_bounce"
    txts = sorted(h_dir.glob("lgb_*.txt")) if h_dir.exists() else []
    if lgb is None or not txts or len(op_ho) < 10:
        lines.append("  Skipped (missing LightGBM models or holdout rows).")
        fig, ax = plt.subplots(figsize=(8, 3), dpi=160)
        ax.text(0.5, 0.5, "SHAP summary skipped", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return lines

    boosters = [lgb.Booster(model_file=str(p)) for p in txts]
    feats = boosters[0].feature_name()
    X = op_ho.reindex(columns=feats)

    shap_acc = np.zeros((len(X), len(feats)), dtype=float)
    for b in boosters:
        c = np.asarray(b.predict(X, pred_contrib=True), dtype=float)
        shap_acc += c[:, : len(feats)] / len(boosters)

    mean_abs = np.mean(np.abs(shap_acc), axis=0)
    top_idx = np.argsort(-mean_abs)[:20]
    for rank, j in enumerate(top_idx[:10], 1):
        lines.append(f"  #{rank:2d} {feats[j]:32s} | mean |SHAP| = {mean_abs[j]:.4f}")

    if _shap is not None:
        try:
            plt.figure(figsize=(10.5, 7.5), dpi=160)
            _shap.summary_plot(shap_acc, X, feature_names=feats, max_display=20, show=False)
            plt.title("Bounce V5 Swing P4 — TreeSHAP Summary (Unseen 2024–2026 Holdout)", fontsize=12, fontweight="bold")
            plt.tight_layout()
            plt.savefig(out_path, bbox_inches="tight")
            plt.close("all")
            return lines
        except Exception:
            plt.close("all")

    fig, ax = plt.subplots(figsize=(10.2, 7.2), dpi=160)
    lbls = [feats[j] for j in reversed(top_idx)]
    vals = [mean_abs[j] for j in reversed(top_idx)]
    ax.barh(lbls, vals, color="#0d9488")
    ax.set_xlabel("Mean |TreeSHAP| (log-odds impact)")
    ax.set_title("Bounce V5 Swing P4 — Top-20 TreeSHAP Drivers (Unseen 2024–2026 Holdout)", fontsize=11.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return lines


def run_diagnostics(
    base_dir: Path | None = None,
    out_diag_dir: Path | None = None,
    bundle_dir: Path | None = None,
) -> Path:
    bdir = Path(base_dir) if base_dir is not None else HERE
    ddir = Path(out_diag_dir) if out_diag_dir is not None else (bdir / "diagnostics")
    ddir.mkdir(parents=True, exist_ok=True)
    hbundle = Path(bundle_dir) if bundle_dir is not None else (bdir / "artifacts" / "holdout_bundle")

    a5_oof = pd.read_csv(bdir / "a5r_oof_scores.csv")
    a5_ho = pd.read_csv(bdir / "a5r_holdout_scores.csv")
    ex_oof = pd.read_csv(bdir / "exit_v2_oof_scores.csv")
    ex_ho = pd.read_csv(bdir / "exit_v2_holdout_scores.csv")

    total_trials = 0
    for cfg_name, key in (
        ("a5r_config.json", "n_trials_a5r"),
        ("causal_bounce_config.json", "n_trials_bounce"),
        ("exit_v2_config.json", "n_trials_exit"),
    ):
        cp = hbundle / cfg_name
        if not cp.is_file():
            cp = bdir / cfg_name
        if cp.is_file():
            total_trials += int(json.loads(cp.read_text(encoding="utf-8")).get(key, 0))
    total_trials = max(1, total_trials)

    op_oof = ex_oof[(ex_oof["same_bar"] == 0) & (ex_oof["close_le_stop"] == 0)].copy()
    op_ho = ex_ho[(ex_ho["same_bar"] == 0) & (ex_ho["close_le_stop"] == 0)].copy()
    p4_oof = op_oof[(op_oof["swing_p4_filled"] == 1) & op_oof["y_swing_p4_win"].notna()]
    p4_ho = op_ho[(op_ho["swing_p4_filled"] == 1) & op_ho["y_swing_p4_win"].notna()]
    run_oof = op_oof[(op_oof["swing_run_filled"] == 1) & op_oof["y_swing_runner_win"].notna()]
    run_ho = op_ho[(op_ho["swing_run_filled"] == 1) & op_ho["y_swing_runner_win"].notna()]

    cm_panels = [
        ("Bad-Entry Skip (OOF)", _cm_stats(a5_oof["y_bad_entry"], a5_oof["a5r_skip_pred"])),
        ("Bad-Entry Skip (Holdout)", _cm_stats(a5_ho["y_bad_entry"], a5_ho["a5r_skip_pred"])),
        ("Swing P4 STD+A+ (OOF)", _cm_stats(p4_oof["y_swing_p4_win"], p4_oof["cb_taken"])),
        ("Swing P4 STD+A+ (Holdout)", _cm_stats(p4_ho["y_swing_p4_win"], p4_ho["cb_taken"])),
        ("Swing P4 A+ (Holdout)", _cm_stats(p4_ho["y_swing_p4_win"], p4_ho["cb_tier"].isin(["A+", "A++"]).astype(int))),
        ("Swing Runner STD+A+ (HO)", _cm_stats(run_ho["y_swing_runner_win"], run_ho["cb_taken"])),
    ]
    _plot_cm_grid(cm_panels, ddir / "confusion_matrices.png")

    report_lines = [
        "================================================================================",
        "TESTING 2.0 JOB 2 (RUN #6) — FULL ML, CQR, SHAP & SWING PORTFOLIO DIAGNOSTICS",
        "================================================================================",
        "",
        "=== 1. Confusion Matrices (OOF 2019-2023 vs Unseen Holdout 2024-2026) ===",
    ]
    for title, st in cm_panels:
        report_lines.append(
            f"  {title:30s} | TP={st['tp']:3d} FP={st['fp']:3d} TN={st['tn']:3d} FN={st['fn']:3d} | Acc={st['acc']*100:5.1f}% Prec={st['prec']*100:5.1f}% Rec={st['rec']*100:5.1f}% Spec={st['spec']*100:5.1f}% F1={st['f1']:.3f} MCC={st['mcc']:+.3f}"
        )

    sw_oof = a5_oof[(a5_oof["y_bad_entry"] == 0) & (a5_oof["sweep_obs"] == 1)]
    sw_ho = a5_ho[(a5_ho["y_bad_entry"] == 0) & (a5_ho["sweep_obs"] == 1)]

    p4_ml_oof_col = "cb_swing_p4_ml_p" if "cb_swing_p4_ml_p" in p4_oof.columns else "cb_swing_p4_p"
    p4_ml_ho_col = "cb_swing_p4_ml_p" if "cb_swing_p4_ml_p" in p4_ho.columns else "cb_swing_p4_p"

    roc_specs = [
        ("Bad-Entry Skip", a5_oof["y_bad_entry"].to_numpy(float), a5_oof["a5r_p_bad"].to_numpy(float), a5_ho["y_bad_entry"].to_numpy(float), a5_ho["a5r_p_bad"].to_numpy(float)),
        ("Sweep-Risk P(dip<low)", sw_oof["y_sweep"].to_numpy(float), sw_oof["a5r_p_sweep"].to_numpy(float), sw_ho["y_sweep"].to_numpy(float), sw_ho["a5r_p_sweep"].to_numpy(float)),
        ("Bounce V6 Swing P4 Active", p4_oof["y_swing_p4_win"].to_numpy(float), p4_oof["cb_swing_p4_p"].to_numpy(float), p4_ho["y_swing_p4_win"].to_numpy(float), p4_ho["cb_swing_p4_p"].to_numpy(float)),
        ("Bounce V6 Swing P4 ML Head", p4_oof["y_swing_p4_win"].to_numpy(float), p4_oof[p4_ml_oof_col].to_numpy(float), p4_ho["y_swing_p4_win"].to_numpy(float), p4_ho[p4_ml_ho_col].to_numpy(float)),
        ("Bounce V6 Swing Runner ML", run_oof["y_swing_runner_win"].to_numpy(float), run_oof["cb_swing_run_p"].to_numpy(float), run_ho["y_swing_runner_win"].to_numpy(float), run_ho["cb_swing_run_p"].to_numpy(float)),
        ("Bounce V6 Legacy Plan T1", op_oof["y_bounce_a5r"].to_numpy(float), op_oof["cb_p_bounce"].to_numpy(float), op_ho["y_bounce_a5r"].to_numpy(float), op_ho["cb_p_bounce"].to_numpy(float)),
    ]
    report_lines.append("")
    report_lines += _plot_roc_pr(roc_specs, ddir / "roc_pr_curves.png")

    report_lines.append("")
    report_lines += _plot_calibration_lift(p4_oof, p4_ho, ddir / "calibration_lift.png")

    report_lines.append("")
    report_lines += _plot_equity_drawdown(ex_ho, ddir / "equity_drawdown.png", total_trials=total_trials)

    report_lines.append("")
    report_lines += _cqr_audit_lines(a5_oof, a5_ho, p4_oof, p4_ho)

    report_lines.append("")
    report_lines += _plot_feature_importance(hbundle, ddir / "feature_importance.png")

    report_lines.append("")
    report_lines += _plot_shap_summary(hbundle, p4_ho, ddir / "shap_summary.png")

    rep_path = bdir / "diagnostics_report.txt"
    text = "\n".join(report_lines) + "\n"
    rep_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"[Diagnostics] Saved 6 PNG charts -> {ddir}")
    return rep_path


if __name__ == "__main__":
    run_diagnostics()
