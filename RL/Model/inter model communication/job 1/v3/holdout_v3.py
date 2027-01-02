"""Single locked 2024-2026 holdout evaluation for V3 using saved `artifacts/holdout_bundle/`.

Zero retuning. Also builds `v3_features_holdout.csv` and optionally trains `artifacts/live_bundle/`
on full history (<= 2026) AFTER the locked holdout report is written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEPS = HERE / "deps"
RL = HERE.parents[2]
sys.path.insert(0, str(RL))
sys.path.insert(0, str(DEPS))
sys.path.insert(0, str(HERE))

from Model.bounce_features import htf_summary  # noqa: E402
from Model.clock import known_clock  # noqa: E402
from Model.htf_encode import encode_htf  # noqa: E402
from Model.load import csv_path, load_bars  # noqa: E402
from build_return_features import HTF_NAMES, ZONE_CTX, _touch  # noqa: E402
from export_v3_model import save_bundle  # noqa: E402
from holdout_2024 import _history, _test_returns  # noqa: E402
from predict_v3 import V3BounceModel  # noqa: E402
from train_v3 import cm_metrics, fit_open_ensemble, fit_survive_ensemble, month_ci, plan_r  # noqa: E402
from v2_features import build_market_breadth, day_picture, extract_return_row_features, path_features  # noqa: E402
from v3_features import BIRTH_V3_EXTRA, build_htf_market_breadth, extract_v3_extra_features  # noqa: E402

PRE2024_PATH = HERE / "v3_features_pre2024.csv"
CONFIG_PATH = HERE / "v3_config.json"
DATASET_PATH = DEPS / "dataset_labeled.csv"
V2_HOLDOUT_PATH = DEPS / "v2_holdout_scores.csv"
HOLD_FEATS_OUT = HERE / "v3_features_holdout.csv"
OUT_SCORES = HERE / "v3_holdout_scores.csv"
OUT_REPORT = HERE / "v3_holdout_report.txt"
ARTIFACTS_DIR = HERE / "artifacts"

FILLED = {"win", "loss", "premature_entry"}
KEYS = ["symbol", "decided_at", "zone_start", "zone_end"]
BIRTH_V2_EXTRA = ["p_accept", "ctx_41", "ctx_42", "ctx_44", "ctx_82", "ctx_83", "ctx_84"]


def _build_holdout_features(
    test_rows: pd.DataFrame,
    events: pd.DataFrame,
    breadth_2h: dict,
    breadth_htf: dict,
) -> pd.DataFrame:
    htf_rows, touch_rows, extra_rows, kept = [], [], [], []
    symbols = sorted(test_rows["symbol"].astype(str).unique())
    for num, symbol in enumerate(symbols, start=1):
        bars = load_bars(csv_path(symbol), use_cache=False)
        part = test_rows.loc[test_rows["symbol"] == symbol]
        if num == 1 or num % 20 == 0 or num == len(symbols):
            print(f"  holdout features {num}/{len(symbols)} {symbol} ({len(part)})", flush=True)
        for idx, row in part.iterrows():
            fill_at = int(row.return_index)
            zone_end = int(row.zone_end)
            visible = bars[: fill_at + 1]
            fill_clock = known_clock(visible[-1])
            if fill_clock is None or fill_clock != pd.Timestamp(row.return_close).to_pydatetime():
                raise SystemExit(f"{symbol} holdout clock mismatch at {fill_at}")
            zone_clock = pd.Timestamp(row.decided_at).to_pydatetime()

            encoded = encode_htf(visible, fill_clock)
            htf_rows.append({name: val for name, val in zip(HTF_NAMES, encoded)})
            touch_rows.append(_touch(visible[-1], float(row.entry), float(row.stop), float(row.target), fill_at - zone_end))

            z_pic = day_picture(bars[: zone_end + 1], zone_clock)
            r_pic = day_picture(visible, fill_clock)
            p_feats = path_features(bars, zone_end, fill_at, float(row.entry), zone_clock, fill_clock)
            v2_f = extract_return_row_features(
                bars=visible,
                zone_end=zone_end,
                fill_at=fill_at,
                entry=float(row.entry),
                stop=float(row.stop),
                target=float(row.target),
                zone_clock=zone_clock,
                fill_clock=fill_clock,
                breadth_map=breadth_2h,
            )
            v3_f = extract_v3_extra_features(
                bars=visible,
                zone_end=zone_end,
                fill_at=fill_at,
                entry=float(row.entry),
                stop=float(row.stop),
                target=float(row.target),
                fill_clock=fill_clock,
                htf_breadth_map=breadth_htf,
                v2_row_feats=v2_f,
            )
            comb = dict(v2_f)
            comb.update(v3_f)
            comb.update(p_feats)
            comb.update(
                {
                    "zone_close_ema20_atr": z_pic[0],
                    "zone_ema_gap_atr": z_pic[1],
                    "zone_range_atr": z_pic[2],
                    "zone_volume_avg": z_pic[3],
                    "zone_trend_sign": z_pic[4],
                    "ret_close_ema20_atr": r_pic[0],
                    "ret_ema_gap_atr": r_pic[1],
                    "ret_range_atr": r_pic[2],
                    "ret_volume_avg": r_pic[3],
                    "ret_trend_sign": r_pic[4],
                    "chg_trend": r_pic[1] - z_pic[1],
                    "chg_range": r_pic[2] - z_pic[2],
                    "chg_volume": r_pic[3] - z_pic[3],
                }
            )
            extra_rows.append(comb)
            kept.append(idx)

    chosen = test_rows.loc[kept].reset_index(drop=True)
    htf = htf_summary(pd.DataFrame(htf_rows)).reset_index(drop=True)
    touch = pd.DataFrame(touch_rows).reset_index(drop=True)
    history = _history(chosen, events).reset_index(drop=True)
    extra = pd.DataFrame(extra_rows).reset_index(drop=True)

    frame = pd.concat([chosen, htf, touch, history, extra], axis=1)
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()
    frame["year"] = pd.to_datetime(frame["return_close"]).dt.year.astype(int)
    frame["same_bar"] = frame["resolved_at"].eq(frame["return_close"]).astype(int)
    return frame


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model = V3BounceModel(ARTIFACTS_DIR / "holdout_bundle")

    usecols = KEYS + [
        "resolved_at",
        "outcome_label",
        "entry",
        "stop",
        "target",
        *ZONE_CTX,
        *BIRTH_V2_EXTRA,
        *BIRTH_V3_EXTRA,
    ]
    saved = pd.read_csv(DATASET_PATH, usecols=usecols)
    saved["decided_at"] = pd.to_datetime(saved["decided_at"])
    saved["resolved_at"] = pd.to_datetime(saved["resolved_at"])
    saved["outcome_label"] = saved["outcome_label"].astype(str).str.strip()
    saved = saved.loc[saved["outcome_label"].isin(FILLED)].copy()
    saved["y_bounce_any"] = saved["outcome_label"].isin(["win", "premature_entry"]).astype(int)

    test_rows = _test_returns(saved)
    test_rows = test_rows.merge(
        saved[KEYS + ZONE_CTX + BIRTH_V2_EXTRA + BIRTH_V3_EXTRA],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    print("Building 2h & HTF NIFTY-100 breadth maps...", flush=True)
    breadth_2h = build_market_breadth()
    breadth_htf = build_htf_market_breadth()
    hold = _build_holdout_features(test_rows, saved, breadth_2h, breadth_htf)
    if int(hold["year"].min()) < 2024 or int(hold["year"].max()) > 2026:
        raise SystemExit("Holdout years outside 2024-2026")
    hold.to_csv(HOLD_FEATS_OUT, index=False)

    preds = model.predict_df(hold)
    for col in preds.columns:
        hold[col] = preds[col].to_numpy()
    hold["r_realized"] = plan_r(hold)

    keep_cols = KEYS + [
        "year",
        "return_close",
        "resolved_at",
        "outcome_label",
        "y_bounce_any",
        "same_bar",
        "close_le_stop",
        "entry",
        "stop",
        "target",
        "touch_rr",
        "p_raw",
        "p_cal",
        "p_surv",
        "p_joint",
        "ev_r",
        "taken",
        "tier",
        "r_realized",
    ]
    hold[keep_cols].to_csv(OUT_SCORES, index=False)

    v2_hold = pd.read_csv(V2_HOLDOUT_PATH)
    v2_hold["decided_at"] = pd.to_datetime(v2_hold["decided_at"])

    lines = [
        f"V3 Locked Holdout (2024-2026) rows={len(hold)} | STD p>={cfg['p_std']:.4f}, A+ p>={cfg['p_a_plus']:.4f}, ev>={cfg['e_min']:.2f}",
        "",
    ]
    for label, sub_v3, sub_v2 in (
        ("ALL (2024-2026)", hold, v2_hold),
        ("OPEN ONLY (same_bar=0)", hold[hold["same_bar"] == 0], v2_hold[v2_hold["same_bar"] == 0]),
    ):
        m_v2 = cm_metrics(
            sub_v2["y_bounce_any"].to_numpy(int),
            sub_v2["taken"].to_numpy(int),
            sub_v2["p_joint"].to_numpy(float),
            sub_v2["r_realized"].to_numpy(float),
        )
        m_v3 = cm_metrics(
            sub_v3["y_bounce_any"].to_numpy(int),
            sub_v3["taken"].to_numpy(int),
            sub_v3["p_joint"].to_numpy(float),
            sub_v3["r_realized"].to_numpy(float),
        )
        tk = sub_v3[sub_v3["taken"] == 1].copy()
        tk["month"] = pd.to_datetime(tk["return_close"]).dt.to_period("M")
        w_lo, w_hi = month_ci(tk, "y_bounce_any")
        r_lo, r_hi = month_ci(tk, "r_realized")

        ap = sub_v3[sub_v3["tier"] == "A+"]
        ap_prec = float(ap["y_bounce_any"].mean()) if len(ap) else float("nan")
        ap_expr = float(ap["r_realized"].mean()) if len(ap) else float("nan")

        lines.append(f"=== {label} ===")
        lines.append(
            f"  V2 BASELINE : n={m_v2['n']} taken={m_v2['taken']} | "
            f"TP={m_v2['TP']} TN={m_v2['TN']} FP={m_v2['FP']} FN={m_v2['FN']} | "
            f"Acc={m_v2['acc']:.4f} BalAcc={m_v2['bal_acc']:.4f} MCC={m_v2['mcc']:.4f} | "
            f"Prec={m_v2['prec']:.4f} AUC={m_v2['auc']:.4f} PR-AUC={m_v2['pr_auc']:.4f} ExpR={m_v2['exp_r']:.3f}"
        )
        lines.append(
            f"  V3 MODEL    : n={m_v3['n']} taken={m_v3['taken']} | "
            f"TP={m_v3['TP']} TN={m_v3['TN']} FP={m_v3['FP']} FN={m_v3['FN']} | "
            f"Acc={m_v3['acc']:.4f} BalAcc={m_v3['bal_acc']:.4f} MCC={m_v3['mcc']:.4f} | "
            f"Prec={m_v3['prec']:.4f} [{w_lo:.4f},{w_hi:.4f}] AUC={m_v3['auc']:.4f} PR-AUC={m_v3['pr_auc']:.4f} ExpR={m_v3['exp_r']:.3f} [{r_lo:.3f},{r_hi:.3f}]"
        )
        lines.append(
            f"  V3 A+ TIER  : n_taken={len(ap)} ({len(ap)/len(sub_v3):.1%} cov) | Prec={ap_prec:.4f} | ExpR={ap_expr:.3f}"
        )
        lines.append(
            f"  DELTA vs V2 : Acc {m_v3['acc']-m_v2['acc']:+.4f}, MCC {m_v3['mcc']-m_v2['mcc']:+.4f}, "
            f"Prec {m_v3['prec']-m_v2['prec']:+.4f}, AUC {m_v3['auc']-m_v2['auc']:+.4f}, ExpR {m_v3['exp_r']-m_v2['exp_r']:+.3f}"
        )
        lines.append("")

    lines.append("=== YEAR-BY-YEAR V3 HOLDOUT (ALL ROWS) ===")
    for yr, g in hold.groupby("year"):
        m_y = cm_metrics(
            g["y_bounce_any"].to_numpy(int),
            g["taken"].to_numpy(int),
            g["p_joint"].to_numpy(float),
            g["r_realized"].to_numpy(float),
        )
        ap_y = g[g["tier"] == "A+"]
        ap_p = float(ap_y["y_bounce_any"].mean()) if len(ap_y) else float("nan")
        lines.append(
            f"  {yr}: n={m_y['n']} taken={m_y['taken']} (A+={len(ap_y)}@{ap_p:.3f}) | "
            f"Acc={m_y['acc']:.4f} MCC={m_y['mcc']:.4f} Prec={m_y['prec']:.4f} AUC={m_y['auc']:.4f} ExpR={m_y['exp_r']:.3f}"
        )

    text = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(text, encoding="utf-8")
    print(text, flush=True)

    # Export final live_bundle trained on full history (pre-2024 + holdout) AFTER locked holdout finishes
    pre_df = pd.read_csv(PRE2024_PATH)
    pre_df["return_close"] = pd.to_datetime(pre_df["return_close"])
    hold["return_close"] = pd.to_datetime(hold["return_close"])
    feats = list(cfg["features"])
    common_cols = feats + ["return_close", "y_bounce_any", "same_bar", "close_le_stop"]
    full_all = pd.concat([pre_df[common_cols], hold[common_cols]], ignore_index=True)
    full_open = full_all.loc[(full_all["same_bar"] == 0) & (full_all["close_le_stop"] == 0)].copy()
    print(f"Exporting live_bundle on full history (<=2026): open={len(full_open)}, all={len(full_all)}", flush=True)
    live_open = fit_open_ensemble(full_open, feats)
    live_surv = fit_survive_ensemble(full_all, feats)
    save_bundle(ARTIFACTS_DIR / "live_bundle", live_open, live_surv, cfg, trained_through="2026-latest")
    print("PASS: saved artifacts/live_bundle/", flush=True)


if __name__ == "__main__":
    main()
