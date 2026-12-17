"""Single locked 2024-2026 holdout test for v2. No retuning.

Reads:
  - v2/v2_features_pre2024.csv (train 2018-2023)
  - v2/v2_config.json (locked features, hyperparams, fold_trees, p_min, e_min)
  - testing/dataset_labeled.csv, testing/return_bars.csv, testing/holdout_scores.csv

Writes:
  - v2/v2_holdout_scores.csv
  - v2/v2_holdout_report.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JOB_DIR = HERE.parent
TESTING = JOB_DIR / "testing"
RL = JOB_DIR.parents[1]
sys.path.insert(0, str(RL))
sys.path.insert(0, str(TESTING))
sys.path.insert(0, str(HERE))

from Model.bounce_features import htf_summary  # noqa: E402
from Model.clock import known_clock  # noqa: E402
from Model.htf_encode import encode_htf  # noqa: E402
from Model.load import csv_path, load_bars  # noqa: E402
from build_return_features import HTF_NAMES, ZONE_CTX, _touch  # noqa: E402
from holdout_2024 import _history, _test_returns  # noqa: E402
from train_v2 import (  # noqa: E402
    _cm_metrics,
    _fit_fold_models,
    _fit_survive_model,
    _month_ci,
    _plan_r,
    _predict_fold,
)
from v2_features import (  # noqa: E402
    build_market_breadth,
    day_picture,
    extract_return_row_features,
    path_features,
)

PRE2024_PATH = HERE / "v2_features_pre2024.csv"
CONFIG_PATH = HERE / "v2_config.json"
DATASET_PATH = TESTING / "dataset_labeled.csv"
TESTING_HOLDOUT_PATH = TESTING / "holdout_scores.csv"
OUT_SCORES = HERE / "v2_holdout_scores.csv"
OUT_REPORT = HERE / "v2_holdout_report.txt"

FILLED = {"win", "loss", "premature_entry"}
KEYS = ["symbol", "decided_at", "zone_start", "zone_end"]
BIRTH_EXTRA = ["p_accept", "ctx_41", "ctx_42", "ctx_44", "ctx_82", "ctx_83", "ctx_84"]


def _build_holdout_features(
    test_rows: pd.DataFrame,
    events: pd.DataFrame,
    breadth_map: dict[tuple[str, str], dict[str, float]],
) -> pd.DataFrame:
    htf_rows = []
    touch_rows = []
    extra_rows = []
    kept = []

    symbols = sorted(test_rows["symbol"].astype(str).unique())
    for num, symbol in enumerate(symbols, start=1):
        bars = load_bars(csv_path(symbol), use_cache=False)
        part = test_rows.loc[test_rows["symbol"] == symbol]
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
            htf_rows.append({name: value for name, value in zip(HTF_NAMES, encoded)})
            touch_rows.append(
                _touch(
                    visible[-1],
                    float(row.entry),
                    float(row.stop),
                    float(row.target),
                    fill_at - zone_end,
                )
            )

            z_pic = day_picture(bars[: zone_end + 1], zone_clock)
            r_pic = day_picture(visible, fill_clock)
            p_feats = path_features(bars, zone_end, fill_at, float(row.entry), zone_clock, fill_clock)
            v2_feats = extract_return_row_features(
                bars=visible,
                zone_end=zone_end,
                fill_at=fill_at,
                entry=float(row.entry),
                stop=float(row.stop),
                target=float(row.target),
                zone_clock=zone_clock,
                fill_clock=fill_clock,
                breadth_map=breadth_map,
            )
            v2_feats.update(p_feats)
            v2_feats.update(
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
            extra_rows.append(v2_feats)
            kept.append(idx)

    chosen = test_rows.loc[kept].reset_index(drop=True)
    htf = htf_summary(pd.DataFrame(htf_rows)).reset_index(drop=True)
    touch = pd.DataFrame(touch_rows).reset_index(drop=True)
    history = _history(chosen, events).reset_index(drop=True)
    extra = pd.DataFrame(extra_rows).reset_index(drop=True)

    frame = pd.concat([chosen, htf, touch, history, extra], axis=1)
    frame["year"] = pd.to_datetime(frame["return_close"]).dt.year.astype(int)
    frame["same_bar"] = frame["resolved_at"].eq(frame["return_close"]).astype(int)
    return frame


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    features = list(cfg["features"])
    p_min = float(cfg["p_min"])
    e_min = float(cfg["e_min"])
    cost_r = float(cfg["cost_r"])

    train_all = pd.read_csv(PRE2024_PATH)
    train_all["decided_at"] = pd.to_datetime(train_all["decided_at"])
    train_all["return_close"] = pd.to_datetime(train_all["return_close"])
    train_all["y_bounce_any"] = train_all["y_bounce_any"].astype(int)
    if int(train_all["year"].max()) > 2023:
        raise SystemExit("Training data includes 2024+")

    train_open = train_all.loc[(train_all["same_bar"] == 0) & (train_all["close_le_stop"] == 0)].copy()
    print(f"Fitting locked v2 models on pre-2024: open={len(train_open)}, all={len(train_all)}", flush=True)
    lgb_models, lr_model, calibrator = _fit_fold_models(train_open, features)
    surv_model = _fit_survive_model(train_all, features)

    usecols = KEYS + ["resolved_at", "outcome_label", "entry", "stop", "target", *ZONE_CTX, *BIRTH_EXTRA]
    saved = pd.read_csv(DATASET_PATH, usecols=usecols)
    saved["decided_at"] = pd.to_datetime(saved["decided_at"])
    saved["resolved_at"] = pd.to_datetime(saved["resolved_at"])
    saved["outcome_label"] = saved["outcome_label"].astype(str).str.strip()
    saved = saved.loc[saved["outcome_label"].isin(FILLED)].copy()
    saved["y_bounce_any"] = saved["outcome_label"].isin(["win", "premature_entry"]).astype(int)

    test_rows = _test_returns(saved)
    test_rows = test_rows.merge(saved[KEYS + ZONE_CTX + BIRTH_EXTRA], on=KEYS, how="left", validate="one_to_one")
    print("Building NIFTY 100 breadth map...", flush=True)
    breadth_map = build_market_breadth()
    hold = _build_holdout_features(test_rows, saved, breadth_map)
    if int(hold["year"].min()) < 2024 or int(hold["year"].max()) > 2026:
        raise SystemExit("Holdout years outside 2024-2026")

    p_raw, p_cal = _predict_fold(hold, features, lgb_models, lr_model, calibrator)
    p_surv = surv_model.predict(hold[features])
    p_surv = np.where(hold["close_le_stop"].to_numpy(int) == 1, 0.0, p_surv)
    p_joint = p_cal * p_surv

    rr_eff = np.minimum(hold["touch_rr"].to_numpy(float), 15.0)
    ev_r = p_joint * rr_eff - (1.0 - p_joint) - cost_r
    taken = ((p_joint >= p_min) & (ev_r >= e_min) & (hold["close_le_stop"].to_numpy(int) == 0)).astype(int)

    hold["p_raw"] = p_raw
    hold["p_cal"] = p_cal
    hold["p_surv"] = p_surv
    hold["p_joint"] = p_joint
    hold["ev_r"] = ev_r
    hold["taken"] = taken
    hold["r_realized"] = _plan_r(hold)

    keep_cols = KEYS + [
        "year", "return_close", "resolved_at", "outcome_label", "y_bounce_any",
        "same_bar", "close_le_stop", "entry", "stop", "target", "touch_rr",
        "p_raw", "p_cal", "p_surv", "p_joint", "ev_r", "taken", "r_realized",
    ]
    hold[keep_cols].to_csv(OUT_SCORES, index=False)

    old_hold = pd.read_csv(TESTING_HOLDOUT_PATH)
    old_hold["decided_at"] = pd.to_datetime(old_hold["decided_at"])
    old_hold["taken"] = (old_hold["p"] >= 0.5372947304434341).astype(int)
    old_hold["r_realized"] = _plan_r(old_hold)

    lines = [
        f"v2 Holdout (2024-2026) rows={len(hold)} gate: p_joint >= {p_min:.4f} AND ev_r >= {e_min:.2f}",
        "",
    ]
    for label, sub_v2, sub_old in (
        ("ALL (2024-2026)", hold, old_hold),
        ("OPEN ONLY (same_bar=0)", hold[hold["same_bar"] == 0], old_hold[old_hold["same_bar"] == 0]),
    ):
        m_old = _cm_metrics(
            sub_old["y_bounce_any"].to_numpy(int),
            sub_old["taken"].to_numpy(int),
            sub_old["p"].to_numpy(float),
            sub_old["r_realized"].to_numpy(float),
        )
        m_new = _cm_metrics(
            sub_v2["y_bounce_any"].to_numpy(int),
            sub_v2["taken"].to_numpy(int),
            sub_v2["p_joint"].to_numpy(float),
            sub_v2["r_realized"].to_numpy(float),
        )
        tk = sub_v2[sub_v2["taken"] == 1].copy()
        tk["month"] = pd.to_datetime(tk["return_close"]).dt.to_period("M")
        w_lo, w_hi = _month_ci(tk, "y_bounce_any")
        r_lo, r_hi = _month_ci(tk, "r_realized")
        lines.append(f"=== {label} ===")
        lines.append(
            f"  CHECKPOINT : n={m_old['n']} taken={m_old['taken']} | "
            f"TP={m_old['TP']} TN={m_old['TN']} FP={m_old['FP']} FN={m_old['FN']} | "
            f"Acc={m_old['acc']:.4f} BalAcc={m_old['bal_acc']:.4f} MCC={m_old['mcc']:.4f} | "
            f"Prec={m_old['prec']:.4f} AUC={m_old['auc']:.4f} PR-AUC={m_old['pr_auc']:.4f} ExpR={m_old['exp_r']:.3f}"
        )
        lines.append(
            f"  V2 MODEL   : n={m_new['n']} taken={m_new['taken']} | "
            f"TP={m_new['TP']} TN={m_new['TN']} FP={m_new['FP']} FN={m_new['FN']} | "
            f"Acc={m_new['acc']:.4f} BalAcc={m_new['bal_acc']:.4f} MCC={m_new['mcc']:.4f} | "
            f"Prec={m_new['prec']:.4f} [{w_lo:.4f},{w_hi:.4f}] AUC={m_new['auc']:.4f} PR-AUC={m_new['pr_auc']:.4f} ExpR={m_new['exp_r']:.3f} [{r_lo:.3f},{r_hi:.3f}]"
        )
        lines.append(
            f"  DELTA      : TP {m_new['TP']-m_old['TP']:+d}, TN {m_new['TN']-m_old['TN']:+d}, "
            f"TP+TN {(m_new['TP']+m_new['TN'])-(m_old['TP']+m_old['TN']):+d}, "
            f"MCC {m_new['mcc']-m_old['mcc']:+.4f}, AUC {m_new['auc']-m_old['auc']:+.4f}"
        )
        lines.append("")

    text = "\n".join(lines) + "\n"
    OUT_REPORT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
