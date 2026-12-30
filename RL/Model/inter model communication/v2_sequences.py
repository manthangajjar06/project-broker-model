"""V2 Phase C: Multi-Timeframe In-Between Candle Sequence Engine (Tier 1 + Tier 2 SSL).

Implements Pillar 2 inside `RL/Model/inter model communication/` strictly on pre-2024 data
(`date < "2024-01-01"`):
  1. NSE `15:15` Sawtooth Fix: slot-conditional 20-bar trailing causal median volume
     (ignoring Muhurat `>= 17:00`) + Brownian slot-effective ATR (`atr2h * sqrt(delta_min / 120)`).
  2. Four strictly causal, price/volume scale-invariant streams (zero raw epsilons, zero NaN/Inf):
     - Stream 1A: Trailing 2h tensor `(14, 64)` (`SSL_CHANNEL_INDICES` = 11 zone-agnostic channels).
     - Stream 1B: Full variable journey `bars[zone_end..fill_index]` (`91` features = `28` 3-Phase
       Causal Pooling at `t_apex` + `63` depth-2 global & apex-split Log-Signatures on the 6
       diffusive-scaled cumulative channels; uses `iisignature` when installed, else exact closed-form
       Lyndon depth-2 basis).
     - Stream 2 : Daily tensor `(11, 61)` (`60` completed `< bar.date` + `1` live partial, own `dATR_14`).
     - Stream 3 : Weekly tensor `(11, 53)` (`52` completed `< current_monday` + `1` live partial, own `wATR_14`).
  3. Tier 1 encoders (`aeon` MultiRocket / MiniRocket when installed, else deterministic fixed-kernel
     dilated 1D conv bank with PPV+MPV+MIPV pooling) + Log-Signature L2 probe via nested 5-fold
     `PurgedEmbargoedKFold(embargo_calendar_days=28)` -> 4 fold-centered Bayes-Factor LLR factors.
  4. Tier 2 encoder: Fold-Causal Left-Padded `CausalTS2VecEncoder` in PyTorch (strict left-only zero
     padding; pretrained strictly on unlabeled 2h bars `< val_year` for each `val_year` 2016..2023,
     never `>= 2024-01-01`; 100% frozen encoder -> `[h[t], mean(h[ze+1:t+1]), h[t]-h[ze]]` L2 probe).
  5. Hard bans: NO BiGRU / bidirectional RNN, NO TimesNet / FFT, NO unpretrained end-to-end deep nets.
  6. Retention gate: keep a factor ONLY IF standalone purged OOF `AUC >= 0.525` AND `>= 6/8` yrs `> 0.50`.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import date, datetime, timedelta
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
from sklearn.preprocessing import QuantileTransformer, StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR: Path = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from imc_contracts import assert_no_banned_features  # noqa: E402
from imc_paths import COMPOSITE_KEY_COLS, DATA_DIR, IMC_DIR, ensure_sys_paths  # noqa: E402

ensure_sys_paths()

from Model.load import Bar  # noqa: E402
from Model.snapshot import session_fraction  # noqa: E402
from v2_htf_zones import (  # noqa: E402
    _safe_bar_clock,
    build_enriched_series,
    compute_delta_ratio_bvc,
    load_strictly_pre2024_bars,
)
from v2_validation_utils import (  # noqa: E402
    PurgedEmbargoedKFold,
    assert_zero_fold_overlap,
    compute_icc_uniqueness_weights,
)

# Optional Colab GPU/CPU sequence acceleration packages
try:
    import iisignature  # type: ignore

    HAS_IISIGNATURE = True
except Exception:
    HAS_IISIGNATURE = False

try:
    from aeon.transformations.collection.convolution_based import (  # type: ignore
        MiniRocketMultivariate,
        MultiRocket,
    )

    HAS_AEON = True
except Exception:
    HAS_AEON = False

# ---------------------------------------------------------------------------
# Constants & Output Paths
# ---------------------------------------------------------------------------

PRE_2024_CUTOFF: str = "2024-01-01"
STREAM_1A_LEN: int = 64
STREAM_1A_CHANNELS: int = 14
STREAM_2_DAILY_COMP: int = 60
STREAM_2_DAILY_LEN: int = 61
STREAM_3_WEEKLY_COMP: int = 52
STREAM_3_WEEKLY_LEN: int = 53
HTF_CHANNELS: int = 11
LOGSIG_DIM_D2_C6: int = 21  # 6 displacements + 15 Levy areas
POOLING_3PHASE_DIM: int = 28
STREAM_1B_DIM: int = POOLING_3PHASE_DIM + 3 * LOGSIG_DIM_D2_C6  # 28 + 63 = 91

# 11 zone-agnostic channels of Stream 1A used for unlabeled SSL pretraining
SSL_CHANNEL_INDICES: tuple[int, ...] = (0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12)
SSL_IN_CHANNELS: int = len(SSL_CHANNEL_INDICES)  # 11

REGULAR_SLOTS_120: frozenset[str] = frozenset({"09:15:00", "11:15:00", "13:15:00"})
CLOSE_SLOT_15: str = "15:15:00"
MUHURAT_CUTOFF: str = "17:00:00"

CLIP_LO: float = -10.0
CLIP_HI: float = 10.0

SEQ_FACTOR_NAMES: tuple[str, ...] = (
    "seq_path_sig_logit",
    "seq_2h_mr_logit",
    "seq_daily_mr_logit",
    "seq_weekly_mr_logit",
    "seq_ssl_2h_logit",
)

MIN_RETAIN_AUC: float = 0.525
MIN_RETAIN_POS_YEARS: int = 6
PRE2024_YEARS: tuple[int, ...] = (2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023)

DEFAULT_FEATURES_CSV: Path = IMC_DIR / "v2_features_pre2024.csv"
DEFAULT_OUT_CSV: Path = IMC_DIR / "v2_sequences_oof_pre2024.csv"
DEFAULT_META_JSON: Path = IMC_DIR / "v2_sequences_metadata.json"
DEFAULT_REPORT_TXT: Path = IMC_DIR / "v2_sequences_report.txt"

_IISIG_PREP_CACHE: dict[tuple[int, int], Any] = {}


# ---------------------------------------------------------------------------
# Pure Relative Scale-Free Numeric Helpers (Zero Raw Additive Epsilons)
# ---------------------------------------------------------------------------

def _clip_f(val: float, lo: float = CLIP_LO, hi: float = CLIP_HI) -> float:
    if not math.isfinite(val):
        return 0.0
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _safe_price_denom(atr: float | None, ref_price: float) -> float:
    """Relative scale-free price denominator (never adds fixed raw rupees)."""
    p_abs = abs(float(ref_price)) if math.isfinite(float(ref_price)) else 0.0
    floor = max(1e-12 * p_abs, 1e-30)
    if atr is None or not math.isfinite(float(atr)) or float(atr) <= 0.0:
        return floor
    return max(float(atr), floor)


def _safe_vol_denom(vol_ref: float | None, cur_vol: float) -> float:
    """Relative scale-free volume denominator (never adds fixed raw shares)."""
    v_abs = abs(float(cur_vol)) if math.isfinite(float(cur_vol)) else 0.0
    floor = max(1e-12 * v_abs, 1e-30)
    if vol_ref is None or not math.isfinite(float(vol_ref)) or float(vol_ref) <= 0.0:
        return floor
    return max(float(vol_ref), floor)


def _slot_delta_and_frac(time_str: str) -> tuple[float, float, bool]:
    """Return `(delta_min, bar_dur_frac, is_regular_slot)` for NSE 2h bars."""
    t = str(time_str).strip()
    if t >= MUHURAT_CUTOFF:
        return 60.0, 0.5, False
    if t == CLOSE_SLOT_15:
        return 15.0, 0.125, True
    if t in REGULAR_SLOTS_120:
        return 120.0, 1.0, True
    return 120.0, 1.0, False


def _logit(p: np.ndarray | float) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    if int(np.sum(ok)) < 10 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], s[ok]))


# ---------------------------------------------------------------------------
# Causal Bar-Level Feature Precomputation (Prefix-Exact, Slot-Normalized)
# ---------------------------------------------------------------------------

def _compute_causal_2h_bar_arrays(
    bars: Sequence[Bar],
    nifty_2h_map: Mapping[tuple[str, str], float] | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal slot-normalized arrays for `bars[0..N-1]` (prefix-exact)."""
    n = len(bars)
    ret1_atr = np.zeros(n, dtype=np.float64)
    body_slot_atr = np.zeros(n, dtype=np.float64)
    uwick_slot_atr = np.zeros(n, dtype=np.float64)
    lwick_slot_atr = np.zeros(n, dtype=np.float64)
    log_rel_vol_slot = np.zeros(n, dtype=np.float64)
    fp_delta_ratio = np.zeros(n, dtype=np.float64)
    fp_absorption = np.zeros(n, dtype=np.float64)
    dist_ema20_atr = np.zeros(n, dtype=np.float64)
    dist_ema50_atr = np.zeros(n, dtype=np.float64)
    rel_ret_nifty_atr = np.zeros(n, dtype=np.float64)
    bar_dur_frac = np.ones(n, dtype=np.float64)
    excess_vol = np.zeros(n, dtype=np.float64)
    atr_eff_arr = np.zeros(n, dtype=np.float64)
    closes = np.zeros(n, dtype=np.float64)
    highs = np.zeros(n, dtype=np.float64)

    # Trailing 20-bar causal median buffer PER regular time slot (strictly prior bars < k)
    slot_hist: dict[str, deque[float]] = {
        "09:15:00": deque(maxlen=20),
        "11:15:00": deque(maxlen=20),
        "13:15:00": deque(maxlen=20),
        "15:15:00": deque(maxlen=20),
    }

    for k in range(n):
        b = bars[k]
        op = float(b.open)
        hi = float(b.high)
        lo = float(b.low)
        cl = float(b.close)
        vol = max(float(b.volume), 0.0)
        closes[k] = cl
        highs[k] = hi

        d_min, d_frac, is_reg = _slot_delta_and_frac(b.time)
        bar_dur_frac[k] = d_frac

        prev_cl = float(bars[k - 1].close) if k > 0 else op
        raw_tr = max(hi - lo, abs(hi - prev_cl), abs(lo - prev_cl))
        atr_raw = b.atr_14 if (b.atr_14 is not None and math.isfinite(float(b.atr_14)) and float(b.atr_14) > 0.0) else raw_tr
        atr_denom = _safe_price_denom(atr_raw, cl)
        atr_eff = _safe_price_denom(atr_denom * math.sqrt(d_min / 120.0), cl)
        atr_eff_arr[k] = atr_eff

        # Strictly prior slot-conditional volume median (never includes bar k itself)
        t_key = str(b.time).strip()
        hist = slot_hist.get(t_key) if is_reg else None
        if hist is not None and len(hist) >= 3:
            slot_med = float(np.median(np.fromiter(hist, dtype=np.float64)))
        elif b.avg_volume_14d is not None and math.isfinite(float(b.avg_volume_14d)) and float(b.avg_volume_14d) > 0.0:
            slot_med = float(b.avg_volume_14d) * (d_frac / 3.125)
        else:
            slot_med = vol

        if hist is not None and is_reg and vol > 0.0:
            hist.append(vol)

        vol_denom = _safe_vol_denom(slot_med, vol)
        if vol > 0.0 and slot_med > 0.0:
            lrv = math.log((vol + 0.05 * vol_denom) / (1.05 * vol_denom))
        else:
            lrv = 0.0
        log_rel_vol_slot[k] = _clip_f(lrv, -4.0, 4.0)

        r1 = (cl - prev_cl) / atr_eff if k > 0 else 0.0
        ret1_atr[k] = _clip_f(r1, -6.0, 6.0)
        body_slot_atr[k] = _clip_f((cl - op) / atr_eff, -6.0, 6.0)
        uwick_slot_atr[k] = _clip_f((hi - max(op, cl)) / atr_eff, 0.0, 6.0)
        lwick_slot_atr[k] = _clip_f((min(op, cl) - lo) / atr_eff, 0.0, 6.0)

        dr = compute_delta_ratio_bvc(
            float(b.buy_volume), float(b.sell_volume), float(b.delta), lo, hi, cl
        )
        fp_delta_ratio[k] = _clip_f(dr, -1.0, 1.0)

        # Scale-free passive lower-wick absorption proxy
        span = hi - lo
        if span > 1e-12 * max(abs(cl), 1e-30):
            close_loc = _clip_f((cl - lo) / span, 0.0, 1.0)
            lw_ratio = _clip_f((min(op, cl) - lo) / span, 0.0, 1.0)
        else:
            close_loc = 0.5
            lw_ratio = 0.0
        fp_absorption[k] = _clip_f(max(0.0, -dr) * lw_ratio * close_loc * 2.0, 0.0, 2.0)

        if b.ema_20 is not None and math.isfinite(float(b.ema_20)):
            dist_ema20_atr[k] = _clip_f((cl - float(b.ema_20)) / atr_denom, -8.0, 8.0)
        if b.ema_50 is not None and math.isfinite(float(b.ema_50)):
            dist_ema50_atr[k] = _clip_f((cl - float(b.ema_50)) / atr_denom, -8.0, 8.0)

        if nifty_2h_map is not None:
            m_ret = nifty_2h_map.get((b.date, b.time), 0.0)
        else:
            m_ret = 0.0
        rel_ret_nifty_atr[k] = _clip_f(r1 - float(m_ret), -6.0, 6.0)

        excess_vol[k] = _clip_f((raw_tr / atr_eff) - 1.0, -3.0, 5.0)

    return {
        "ret1_atr": ret1_atr,
        "body_slot_atr": body_slot_atr,
        "uwick_slot_atr": uwick_slot_atr,
        "lwick_slot_atr": lwick_slot_atr,
        "log_rel_vol_slot": log_rel_vol_slot,
        "fp_delta_ratio": fp_delta_ratio,
        "fp_absorption": fp_absorption,
        "dist_ema20_atr": dist_ema20_atr,
        "dist_ema50_atr": dist_ema50_atr,
        "rel_ret_nifty_atr": rel_ret_nifty_atr,
        "bar_dur_frac": bar_dur_frac,
        "excess_vol": excess_vol,
        "atr_eff": atr_eff_arr,
        "closes": closes,
        "highs": highs,
    }


def _compute_log_signature_depth2(path: np.ndarray) -> np.ndarray:
    """Compute exact basepoint-zeroed depth-2 log-signature (`21` terms for `6` channels).

    Uses C++ `iisignature.logsig` when available; otherwise uses the exact closed-form
    Lyndon-basis depth-2 formula: 6 total displacements + 15 signed Levy areas.
    """
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] < 2:
        return np.zeros(LOGSIG_DIM_D2_C6, dtype=np.float64)

    # Basepoint zeroing
    p0 = arr - arr[0:1, :]
    if HAS_IISIGNATURE:
        key = (6, 2)
        prep = _IISIG_PREP_CACHE.get(key)
        if prep is None:
            prep = iisignature.prepare(6, 2)
            _IISIG_PREP_CACHE[key] = prep
        ls = np.asarray(iisignature.logsig(p0, prep), dtype=np.float64)
        return np.clip(np.where(np.isfinite(ls), ls, 0.0), CLIP_LO, CLIP_HI)

    # Exact closed-form depth-2 log-signature (Lyndon basis: level-1 increments + level-2 Levy areas)
    dx = np.diff(p0, axis=0)  # (T-1, 6)
    mid = 0.5 * (p0[:-1, :] + p0[1:, :])  # midpoint Stratonovich integral = exact piecewise-linear area
    disp = p0[-1, :]  # (6,)
    levy: list[float] = []
    for i in range(6):
        mi = mid[:, i]
        di = dx[:, i]
        for j in range(i + 1, 6):
            area = 0.5 * float(np.sum(mi * dx[:, j] - mid[:, j] * di))
            levy.append(area)
    out = np.concatenate([disp, np.asarray(levy, dtype=np.float64)])
    return np.clip(np.where(np.isfinite(out), out, 0.0), CLIP_LO, CLIP_HI)


def _extract_stream_1b_journey(
    arr: Mapping[str, np.ndarray],
    zone_end: int,
    fill_index: int,
    uoc_high: float,
    fill_datr: float,
) -> np.ndarray:
    """Extract 91-dim Stream 1B vector: 28 3-Phase Pooling + 63 Depth-2 Log-Signatures."""
    out = np.zeros(STREAM_1B_DIM, dtype=np.float64)
    ze = max(0, min(int(zone_end), int(fill_index)))
    fi = max(ze, int(fill_index))
    L = fi - ze
    if L <= 0:
        return out

    fd = _safe_price_denom(fill_datr, uoc_high)
    # Causal apex strictly in [ze+1 .. fi]
    sub_h = arr["highs"][ze + 1 : fi + 1]
    apex_rel = int(np.argmax(sub_h))
    t_apex = ze + 1 + apex_rel

    # Build 6-channel diffusive-scaled cumulative path over [ze .. fi]
    seg_len = fi - ze + 1
    inv_sqrt_L = 1.0 / math.sqrt(float(max(L, 1)))
    tau = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
    exc = np.arcsinh((arr["closes"][ze : fi + 1] - float(uoc_high)) / fd)
    exc = exc - exc[0]
    c_delta = np.cumsum(arr["fp_delta_ratio"][ze : fi + 1]) * inv_sqrt_L
    c_vol = np.cumsum(arr["log_rel_vol_slot"][ze : fi + 1]) * inv_sqrt_L
    c_xvol = np.cumsum(arr["excess_vol"][ze : fi + 1]) * inv_sqrt_L
    c_rel = np.cumsum(arr["rel_ret_nifty_atr"][ze : fi + 1]) * inv_sqrt_L

    path_global = np.column_stack([tau, exc, c_delta, c_vol, c_xvol, c_rel])
    ap_local = t_apex - ze
    path_dep = path_global[: ap_local + 1]
    path_ret = path_global[ap_local:]

    # 3-Phase Causal Trajectory Pooling (28 features: 9 dep + 8 apex + 11 ret)
    dep_s = slice(ze + 1, t_apex + 1)
    ret_s = slice(t_apex, fi + 1)
    dep_n = max(1, t_apex - ze)
    ret_n = max(1, fi - t_apex + 1)

    max_exc_datr = _clip_f((float(arr["highs"][t_apex]) - float(uoc_high)) / fd, -4.0, 10.0)
    dep_ret_end_datr = _clip_f((float(arr["closes"][t_apex]) - float(arr["closes"][ze])) / fd, -6.0, 10.0)
    dep_speed = _clip_f(dep_ret_end_datr / float(dep_n), -5.0, 5.0)
    dep_delta_m = float(np.mean(arr["fp_delta_ratio"][dep_s]))
    dep_vol_m = float(np.mean(arr["log_rel_vol_slot"][dep_s]))
    dep_uwick_m = float(np.mean(arr["uwick_slot_atr"][dep_s]))
    dep_lwick_m = float(np.mean(arr["lwick_slot_atr"][dep_s]))
    dep_rel_m = float(np.mean(arr["rel_ret_nifty_atr"][dep_s]))
    dep_xvol_m = float(np.mean(arr["excess_vol"][dep_s]))

    apex_time_frac = _clip_f(float(t_apex - ze) / float(max(L, 1)), 0.0, 1.0)
    apex_delta = float(arr["fp_delta_ratio"][t_apex])
    apex_vol = float(arr["log_rel_vol_slot"][t_apex])
    apex_uwick = float(arr["uwick_slot_atr"][t_apex])
    apex_lwick = float(arr["lwick_slot_atr"][t_apex])
    apex_rel = float(arr["rel_ret_nifty_atr"][t_apex])
    apex_xvol = float(arr["excess_vol"][t_apex])
    apex_body = float(arr["body_slot_atr"][t_apex])

    ret_drop_datr = _clip_f((float(arr["closes"][fi]) - float(arr["highs"][t_apex])) / fd, -10.0, 4.0)
    ret_speed = _clip_f(abs(ret_drop_datr) / float(ret_n), 0.0, 5.0)
    speed_asym = _clip_f(math.log((ret_speed + 0.05) / (abs(dep_speed) + 0.05)), -4.0, 4.0)
    ret_delta_m = float(np.mean(arr["fp_delta_ratio"][ret_s]))
    ret_vol_m = float(np.mean(arr["log_rel_vol_slot"][ret_s]))
    vol_dryup = _clip_f(ret_vol_m - dep_vol_m, -5.0, 5.0)
    ret_rel_m = float(np.mean(arr["rel_ret_nifty_atr"][ret_s]))
    ret_xvol_m = float(np.mean(arr["excess_vol"][ret_s]))
    tail3_s = slice(max(ze, fi - 2), fi + 1)
    tail3_absorb = float(np.mean(arr["fp_absorption"][tail3_s]))
    tail3_delta = float(np.mean(arr["fp_delta_ratio"][tail3_s]))
    log_L = _clip_f(math.log1p(float(L)), 0.0, 8.0)

    pooling = np.asarray(
        [
            # Departure (9)
            dep_ret_end_datr, dep_speed, dep_delta_m, dep_vol_m,
            dep_uwick_m, dep_lwick_m, dep_rel_m, dep_xvol_m, log_L,
            # Apex (8)
            max_exc_datr, apex_time_frac, apex_delta, apex_vol,
            apex_uwick, apex_lwick, apex_rel, apex_xvol + 0.0 * apex_body,
            # Return / Approach (11)
            ret_drop_datr, ret_speed, speed_asym, ret_delta_m, ret_vol_m,
            vol_dryup, ret_rel_m, ret_xvol_m, tail3_absorb, tail3_delta,
            _clip_f(float(arr["dist_ema20_atr"][fi]), -8.0, 8.0),
        ],
        dtype=np.float64,
    )
    pooling = np.clip(np.where(np.isfinite(pooling), pooling, 0.0), CLIP_LO, CLIP_HI)

    sig_g = _compute_log_signature_depth2(path_global)
    sig_d = _compute_log_signature_depth2(path_dep)
    sig_r = _compute_log_signature_depth2(path_ret)

    out[:POOLING_3PHASE_DIM] = pooling
    out[POOLING_3PHASE_DIM : POOLING_3PHASE_DIM + 21] = sig_g
    out[POOLING_3PHASE_DIM + 21 : POOLING_3PHASE_DIM + 42] = sig_d
    out[POOLING_3PHASE_DIM + 42 :] = sig_r
    return out


def _extract_stream_1a_tensor(
    arr: Mapping[str, np.ndarray],
    zone_start: int,
    zone_end: int,
    fill_index: int,
    true_zone_low: float,
    uoc_high: float,
    fill_datr: float,
) -> np.ndarray:
    """Extract Stream 1A trailing 2h tensor `(14, 64)` (left zero-padded)."""
    t_out = np.zeros((STREAM_1A_CHANNELS, STREAM_1A_LEN), dtype=np.float32)
    fi = int(fill_index)
    start_k = max(0, fi - STREAM_1A_LEN + 1)
    pad = STREAM_1A_LEN - (fi - start_k + 1)
    fd = _safe_price_denom(fill_datr, uoc_high)

    for j, k in enumerate(range(start_k, fi + 1)):
        col_pos = pad + j
        cl = float(arr["closes"][k])
        t_out[0, col_pos] = _clip_f(float(arr["ret1_atr"][k]))
        t_out[1, col_pos] = _clip_f(float(arr["body_slot_atr"][k]))
        t_out[2, col_pos] = _clip_f(float(arr["uwick_slot_atr"][k]))
        t_out[3, col_pos] = _clip_f(float(arr["lwick_slot_atr"][k]))
        t_out[4, col_pos] = _clip_f(math.asinh((cl - float(uoc_high)) / fd))
        t_out[5, col_pos] = _clip_f(math.asinh((cl - float(true_zone_low)) / fd))
        t_out[6, col_pos] = _clip_f(float(arr["log_rel_vol_slot"][k]))
        t_out[7, col_pos] = _clip_f(float(arr["fp_delta_ratio"][k]))
        t_out[8, col_pos] = _clip_f(float(arr["fp_absorption"][k]))
        t_out[9, col_pos] = _clip_f(float(arr["dist_ema20_atr"][k]))
        t_out[10, col_pos] = _clip_f(float(arr["dist_ema50_atr"][k]))
        t_out[11, col_pos] = _clip_f(float(arr["rel_ret_nifty_atr"][k]))
        t_out[12, col_pos] = _clip_f(float(arr["bar_dur_frac"][k]))
        if k < int(zone_start):
            t_out[13, col_pos] = 0.0
        elif k <= int(zone_end):
            t_out[13, col_pos] = 0.5
        else:
            t_out[13, col_pos] = 1.0
    return t_out


def _monday_iso(date_str: str) -> str:
    d = date.fromisoformat(date_str)
    return (d - timedelta(days=d.weekday())).isoformat()


def _encode_htf_items_to_tensor(
    items: Sequence[tuple[int, Any, float, float]],
    tf: str,
    total_len: int,
    uoc_high: float,
    nifty_htf_map: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Encode `(col_pos, EnrichedPeriodBar, is_partial, f_elapsed)` items into `(11, total_len)`."""
    out = np.zeros((HTF_CHANNELS, total_len), dtype=np.float32)
    if not items:
        return out
    all_shown = [it[1] for it in items]
    prev_close_fallback = all_shown[0].open
    for idx_it, (col_pos, p, is_part, f_el) in enumerate(items):
        prev_cl = all_shown[idx_it - 1].close if idx_it > 0 else prev_close_fallback
        atr_own = _safe_price_denom(p.atr if p.atr is not None else p.true_range, p.close)
        atr_eff = _safe_price_denom(atr_own * (math.sqrt(f_el) if is_part > 0.5 else 1.0), p.close)

        r1 = (p.close - prev_cl) / atr_eff
        body = (p.close - p.open) / atr_eff
        uwick = (p.high - max(p.open, p.close)) / atr_eff
        lwick = (min(p.open, p.close) - p.low) / atr_eff
        dist_uoc = math.asinh((p.close - float(uoc_high)) / atr_own)

        v_expected = (p.average_volume * (f_el if is_part > 0.5 else 1.0)) if (p.average_volume is not None and p.average_volume > 0.0) else p.volume
        v_den = _safe_vol_denom(v_expected, p.volume)
        lrv = math.log((p.volume + 0.05 * v_den) / (1.05 * v_den)) if (p.volume > 0.0 and v_expected > 0.0) else 0.0

        dr = compute_delta_ratio_bvc(p.buy_volume, p.sell_volume, p.delta, p.low, p.high, p.close)
        d_e20 = ((p.close - p.ema_20) / atr_own) if p.ema_20 is not None else 0.0
        if tf == "daily":
            d_e_slow = ((p.close - p.ema_200) / atr_own) if p.ema_200 is not None else 0.0
        else:
            d_e_slow = ((p.close - p.ema_50) / atr_own) if p.ema_50 is not None else 0.0

        m_key = p.last_date if tf == "daily" else p.period
        m_ret = float(nifty_htf_map.get(m_key, 0.0)) if nifty_htf_map is not None else 0.0
        rel_r = r1 - m_ret

        out[0, col_pos] = _clip_f(r1, -6.0, 6.0)
        out[1, col_pos] = _clip_f(body, -6.0, 6.0)
        out[2, col_pos] = _clip_f(uwick, 0.0, 6.0)
        out[3, col_pos] = _clip_f(lwick, 0.0, 6.0)
        out[4, col_pos] = _clip_f(dist_uoc)
        out[5, col_pos] = _clip_f(lrv, -4.0, 4.0)
        out[6, col_pos] = _clip_f(dr, -1.0, 1.0)
        out[7, col_pos] = _clip_f(d_e20, -8.0, 8.0)
        out[8, col_pos] = _clip_f(d_e_slow, -8.0, 8.0)
        out[9, col_pos] = _clip_f(rel_r, -6.0, 6.0)
        out[10, col_pos] = float(is_part)
    return out


def _extract_htf_stream_tensor_fast(
    bars: Sequence[Bar],
    fill_index: int,
    comp_series: Sequence[Any],
    comp_keys: Sequence[str],
    tf: str,
    n_comp_keep: int,
    uoc_high: float,
    nifty_htf_map: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Fast O(log T) batched HTF stream extractor (bit-exact completed prefix + tiny partial slice)."""
    import bisect
    from types import SimpleNamespace

    last_bar = bars[fill_index]
    clk = _safe_bar_clock(last_bar)
    if tf == "daily":
        cutoff_key = last_bar.date
        f_elapsed = max(0.10, float(session_fraction(clk)))
        part_match = lambda d: d == last_bar.date
    else:
        mon = _monday_iso(last_bar.date)
        cutoff_key = mon
        wd = date.fromisoformat(last_bar.date).weekday()
        f_elapsed = max(0.10, min(1.0, (float(wd) + float(session_fraction(clk))) / 5.0))
        part_match = lambda d: d >= mon

    end_c = bisect.bisect_left(comp_keys, cutoff_key)
    comp_tail = comp_series[max(0, end_c - n_comp_keep) : end_c]
    pad = n_comp_keep - len(comp_tail)

    items: list[tuple[int, Any, float, float]] = [(pad + i, p, 0.0, 1.0) for i, p in enumerate(comp_tail)]

    # Gather partial bar strictly from trailing contiguous bars <= fill_index
    p_start = fill_index
    while p_start > 0 and part_match(bars[p_start - 1].date):
        p_start -= 1
    p_bars = bars[p_start : fill_index + 1]
    if p_bars:
        op = float(p_bars[0].open)
        hi = max(float(b.high) for b in p_bars)
        lo = min(float(b.low) for b in p_bars)
        cl = float(p_bars[-1].close)
        vol = sum(float(b.volume) for b in p_bars)
        bvol = sum(float(b.buy_volume) for b in p_bars)
        svol = sum(float(b.sell_volume) for b in p_bars)
        dlt = sum(float(b.delta) for b in p_bars)
        prev = comp_tail[-1] if comp_tail else None
        prev_cl = float(prev.close) if prev is not None else op
        tr = max(hi - lo, abs(hi - prev_cl), abs(lo - prev_cl))
        ema20 = (prev.ema_20 + (2.0 / 21.0) * (cl - prev.ema_20)) if (prev is not None and prev.ema_20 is not None) else None
        ema50 = (prev.ema_50 + (2.0 / 51.0) * (cl - prev.ema_50)) if (prev is not None and prev.ema_50 is not None) else None
        ema200 = (prev.ema_200 + (2.0 / 201.0) * (cl - prev.ema_200)) if (prev is not None and prev.ema_200 is not None) else None
        atr_p = ((prev.atr * 13.0 + tr) / 14.0) if (prev is not None and prev.atr is not None) else tr
        # Match v2_htf_zones._prior_average_14 (strictly prior 14 completed bars)
        avg_v = float(np.mean([float(x.volume) for x in comp_tail[-14:]])) if comp_tail else None
        p_obj = SimpleNamespace(
            open=op, high=hi, low=lo, close=cl, volume=vol,
            buy_volume=bvol, sell_volume=svol, delta=dlt, true_range=tr,
            ema_20=ema20, ema_50=ema50, ema_200=ema200, atr=atr_p,
            average_volume=avg_v, last_date=last_bar.date, period=cutoff_key,
        )
        items.append((n_comp_keep, p_obj, 1.0, f_elapsed))

    return _encode_htf_items_to_tensor(items, tf, n_comp_keep + 1, uoc_high, nifty_htf_map=nifty_htf_map)


def _extract_htf_stream_tensor(
    bars_prefix: Sequence[Bar],
    tf: str,
    n_comp_keep: int,
    uoc_high: float,
    symbol: str,
    nifty_htf_map: Mapping[str, float] | None = None,
    use_cache: bool = False,
) -> np.ndarray:
    """Extract Stream 2 Daily `(11, 61)` or Stream 3 Weekly `(11, 53)` with OWN Wilder ATR."""
    total_len = n_comp_keep + 1
    if not bars_prefix:
        return np.zeros((HTF_CHANNELS, total_len), dtype=np.float32)
    last_bar = bars_prefix[-1]
    clk = _safe_bar_clock(last_bar)
    series = build_enriched_series(
        bars_prefix,
        tf,
        clk,
        symbol=symbol,
        use_cache=use_cache,
        strict_prior_day=True,
    )
    if not series:
        return np.zeros((HTF_CHANNELS, total_len), dtype=np.float32)

    completed = [p for p in series if not p.partial]
    partials = [p for p in series if p.partial]
    comp_tail = completed[-n_comp_keep:]
    pad = n_comp_keep - len(comp_tail)

    # Compute partial elapsed fraction causally
    f_elapsed = 1.0
    if partials:
        if tf == "daily":
            f_elapsed = max(0.10, float(session_fraction(clk)))
        else:
            wd = date.fromisoformat(last_bar.date).weekday()  # Mon=0 .. Fri=4
            day_frac = float(session_fraction(clk))
            f_elapsed = max(0.10, min(1.0, (float(wd) + day_frac) / 5.0))

    items: list[tuple[int, Any, float, float]] = [(pad + i, p, 0.0, 1.0) for i, p in enumerate(comp_tail)]
    if partials:
        items.append((n_comp_keep, partials[-1], 1.0, f_elapsed))
    return _encode_htf_items_to_tensor(items, tf, total_len, uoc_high, nifty_htf_map=nifty_htf_map)


def extract_sequence_streams_for_row(
    bars: Sequence[Bar],
    zone_start: int,
    zone_end: int,
    fill_index: int,
    true_zone_low: float,
    uoc_high: float,
    fill_datr: float,
    *,
    symbol: str = "SYM",
    nifty_maps: Mapping[str, Any] | None = None,
    use_cache: bool = False,
) -> dict[str, np.ndarray]:
    """Single-row strictly causal extractor (reads strictly `bars[:fill_index + 1]`)."""
    fi = int(fill_index)
    prefix = bars[: fi + 1]
    n2h_map = nifty_maps.get("2h") if nifty_maps is not None else None
    nd_map = nifty_maps.get("daily") if nifty_maps is not None else None
    nw_map = nifty_maps.get("weekly") if nifty_maps is not None else None

    arr_2h = _compute_causal_2h_bar_arrays(prefix, nifty_2h_map=n2h_map)
    s1a = _extract_stream_1a_tensor(arr_2h, zone_start, zone_end, fi, true_zone_low, uoc_high, fill_datr)
    s1b = _extract_stream_1b_journey(arr_2h, zone_end, fi, uoc_high, fill_datr)
    s2 = _extract_htf_stream_tensor(prefix, "daily", STREAM_2_DAILY_COMP, uoc_high, symbol, nd_map, use_cache=use_cache)
    s3 = _extract_htf_stream_tensor(prefix, "weekly", STREAM_3_WEEKLY_COMP, uoc_high, symbol, nw_map, use_cache=use_cache)
    return {"s1a": s1a, "s1b": s1b, "s2": s2, "s3": s3}


# ---------------------------------------------------------------------------
# Strictly Pre-2024 Cross-Sectional NIFTY-100 Median Return Maps
# ---------------------------------------------------------------------------

def build_pre2024_nifty_maps(symbols: Sequence[str], data_dir: Path = DATA_DIR) -> dict[str, dict[Any, float]]:
    """Build strictly pre-2024 cross-sectional median ATR-normalized returns (2h / D / W)."""
    buckets_2h: dict[tuple[str, str], list[float]] = {}
    buckets_d: dict[str, list[float]] = {}
    buckets_w: dict[str, list[float]] = {}

    for sym in sorted(set(str(s).strip().upper() for s in symbols)):
        try:
            bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        except FileNotFoundError:
            continue
        prev_cl: float | None = None
        for b in bars:
            if b.date >= PRE_2024_CUTOFF:
                break
            d_min, _, is_reg = _slot_delta_and_frac(b.time)
            if prev_cl is not None and is_reg:
                raw_tr = max(b.high - b.low, abs(b.high - prev_cl), abs(b.low - prev_cl))
                atr = _safe_price_denom(b.atr_14 if b.atr_14 is not None else raw_tr, b.close)
                atr_eff = _safe_price_denom(atr * math.sqrt(d_min / 120.0), b.close)
                r = _clip_f((b.close - prev_cl) / atr_eff, -6.0, 6.0)
                buckets_2h.setdefault((b.date, b.time), []).append(r)
            prev_cl = b.close

        # Completed Daily & Weekly medians (using final pre-2024 bar clock)
        if bars:
            clk = _safe_bar_clock(bars[-1])
            for tf, bkt in (("daily", buckets_d), ("weekly", buckets_w)):
                ser = [p for p in build_enriched_series(bars, tf, clk, symbol=sym, use_cache=True, strict_prior_day=True) if not p.partial]
                for i in range(1, len(ser)):
                    p, pp = ser[i], ser[i - 1]
                    atr = _safe_price_denom(p.atr if p.atr is not None else p.true_range, p.close)
                    r = _clip_f((p.close - pp.close) / atr, -6.0, 6.0)
                    key = p.last_date if tf == "daily" else p.period
                    bkt.setdefault(key, []).append(r)

    return {
        "2h": {k: float(np.median(v)) for k, v in buckets_2h.items() if len(v) >= 5},
        "daily": {k: float(np.median(v)) for k, v in buckets_d.items() if len(v) >= 5},
        "weekly": {k: float(np.median(v)) for k, v in buckets_w.items() if len(v) >= 5},
    }


# ---------------------------------------------------------------------------
# Tier 1 Deterministic Dilated Convolution Bank (MultiRocket/MiniRocket Fallback)
# ---------------------------------------------------------------------------

class DeterministicRocketBank:
    """Fixed-kernel dilated 1D convolution transform (PPV + Max + Mean-Positive pooling).

    Used as a fast, deterministic, zero-overfit CPU fallback when `aeon` is not installed.
    """

    def __init__(self, in_channels: int, n_kernels: int = 128, seed: int = 42) -> None:
        self.in_channels = int(in_channels)
        self.n_kernels = int(n_kernels)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.kernel_size = 5
        self.dilations = (1, 2, 4, 8)
        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []
        per_d = max(8, self.n_kernels // len(self.dilations))
        for _ in self.dilations:
            w = rng.normal(0.0, 1.0, size=(per_d, self.in_channels, self.kernel_size)).astype(np.float32)
            # Zero-mean kernels (matches ROCKET/MiniRocket contrast invariance)
            w = w - w.mean(axis=2, keepdims=True)
            w = w / np.maximum(np.linalg.norm(w.reshape(per_d, -1), axis=1, keepdims=True), 1e-6).reshape(per_d, 1, 1)
            b = rng.uniform(-0.8, 0.8, size=(per_d,)).astype(np.float32)
            self._weights.append(w)
            self._biases.append(b)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform `(N, C, L)` tensor into `(N, F)` fixed-kernel summary features."""
        xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
        feats: list[np.ndarray] = []
        with torch.no_grad():
            for w_np, b_np, d in zip(self._weights, self._biases, self.dilations):
                w = torch.from_numpy(w_np)
                b = torch.from_numpy(b_np)
                pad_left = (self.kernel_size - 1) * d
                xp = F.pad(xt, (pad_left, 0))
                z = F.conv1d(xp, w, bias=b, dilation=d)  # (N, K, L)
                ppv = (z > 0.0).float().mean(dim=2)
                mpv = z.amax(dim=2)
                mipv = F.relu(z).mean(dim=2)
                feats.append(torch.cat([ppv, mpv, mipv], dim=1).numpy())
        out = np.concatenate(feats, axis=1).astype(np.float64)
        return np.where(np.isfinite(out), out, 0.0)


def _fit_transform_rocket_fold(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    stream_kind: str,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Use `aeon` MultiRocket/MiniRocket when installed, else `DeterministicRocketBank`."""
    if HAS_AEON:
        try:
            if stream_kind == "2h":
                trf = MultiRocket(n_kernels=2500, random_state=seed, n_jobs=1)
                backend = "aeon_MultiRocket"
            else:
                trf = MiniRocketMultivariate(n_kernels=2000, random_state=seed, n_jobs=1)
                backend = "aeon_MiniRocket"
            F_tr = np.asarray(trf.fit_transform(X_tr), dtype=np.float64)
            F_te = np.asarray(trf.transform(X_te), dtype=np.float64)
            return (
                np.where(np.isfinite(F_tr), F_tr, 0.0),
                np.where(np.isfinite(F_te), F_te, 0.0),
                backend,
            )
        except Exception:
            pass
    bank = DeterministicRocketBank(in_channels=X_tr.shape[1], n_kernels=96, seed=seed)
    return bank.transform(X_tr), bank.transform(X_te), "deterministic_causal_rocket_bank"


# ---------------------------------------------------------------------------
# Tier 2: Strictly Causal Left-Padded TS2Vec Encoder (PyTorch, Zero Future Leakage)
# ---------------------------------------------------------------------------

class CausalDilatedConv1d(nn.Module):
    """1D dilated convolution with strictly LEFT-ONLY zero padding (100% prefix-causal)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad_left = (int(kernel_size) - 1) * int(dilation)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0:
            x = F.pad(x, (self.pad_left, 0))
        return self.conv(x)


class _CausalResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        self.c1 = CausalDilatedConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.c2 = CausalDilatedConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.c1(x)))
        h = self.drop(F.gelu(self.c2(h)))
        return x + h


class CausalTS2VecEncoder(nn.Module):
    """Strictly causal left-padded dilated TCN encoder for TS2Vec contrastive pretraining."""

    def __init__(
        self,
        in_channels: int = SSL_IN_CHANNELS,
        hidden_dim: int = 32,
        out_dim: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        self.input_proj = nn.Conv1d(in_channels, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [_CausalResBlock(hidden_dim, kernel_size=3, dilation=d, dropout=0.05) for d in dilations]
        )
        self.out_proj = nn.Conv1d(hidden_dim, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map `(B, C_in, T)` -> `(B, out_dim, T)` with exact prefix causality."""
        h = F.gelu(self.input_proj(x))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)


def _hierarchical_ts2vec_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Compact hierarchical temporal + instance InfoNCE contrastive loss (`z1, z2: (B, D, T)`)."""
    total = torch.tensor(0.0, device=z1.device, dtype=z1.dtype)
    levels = 0
    a, b = z1, z2
    while True:
        # Instance contrast at pooled scale
        za = F.normalize(a.mean(dim=2), dim=1)
        zb = F.normalize(b.mean(dim=2), dim=1)
        B = za.size(0)
        if B >= 2:
            logits_inst = (za @ zb.T) / 0.2
            labels = torch.arange(B, device=z1.device)
            loss_inst = 0.5 * (F.cross_entropy(logits_inst, labels) + F.cross_entropy(logits_inst.T, labels))
        else:
            loss_inst = torch.tensor(0.0, device=z1.device, dtype=z1.dtype)

        # Temporal contrast across time steps within each series (sampled for speed)
        T = a.size(2)
        if T >= 4:
            ta = F.normalize(a.transpose(1, 2), dim=2)  # (B, T, D)
            tb = F.normalize(b.transpose(1, 2), dim=2)
            logits_t = torch.bmm(ta, tb.transpose(1, 2)) / 0.2  # (B, T, T)
            t_labels = torch.arange(T, device=z1.device).unsqueeze(0).expand(B, T)
            loss_t = 0.5 * (
                F.cross_entropy(logits_t.reshape(B * T, T), t_labels.reshape(B * T))
                + F.cross_entropy(logits_t.transpose(1, 2).reshape(B * T, T), t_labels.reshape(B * T))
            )
        else:
            loss_t = torch.tensor(0.0, device=z1.device, dtype=z1.dtype)

        total = total + 0.5 * (loss_inst + loss_t)
        levels += 1
        if T <= 4:
            break
        a = F.max_pool1d(a, kernel_size=2)
        b = F.max_pool1d(b, kernel_size=2)
    return total / float(max(levels, 1))


def _pretrain_causal_ts2vec_for_year(
    sym_ssl_corpus: Mapping[str, tuple[np.ndarray, np.ndarray]],
    val_year: int,
    device: torch.device,
    *,
    crop_len: int = 128,
    n_steps: int = 60,
    batch_size: int = 24,
    seed: int = 42,
) -> tuple[CausalTS2VecEncoder, dict[str, Any]]:
    """Pretrain strictly on unlabeled 2h bars with `date < f'{val_year}-01-01'`."""
    cutoff = f"{int(val_year)}-01-01"
    if cutoff > PRE_2024_CUTOFF:
        raise AssertionError(f"SSL cutoff breached pre-2024 fence: {cutoff}")

    torch.manual_seed(seed + int(val_year))
    rng = np.random.default_rng(seed + int(val_year))

    eligible: list[np.ndarray] = []
    max_date = ""
    total_bars = 0
    for sym, (dates, feat_mat) in sym_ssl_corpus.items():
        # Strictly < cutoff (binary search on sorted ISO date strings)
        end_idx = int(np.searchsorted(dates, cutoff, side="left"))
        if end_idx < crop_len:
            continue
        sub_mat = feat_mat[:, :end_idx]
        d_last = str(dates[end_idx - 1])
        if d_last >= cutoff:
            raise AssertionError(f"SSL date fence violation on {sym}: {d_last} >= {cutoff}")
        if d_last > max_date:
            max_date = d_last
        total_bars += end_idx
        eligible.append(sub_mat)

    enc = CausalTS2VecEncoder(in_channels=SSL_IN_CHANNELS, hidden_dim=32, out_dim=32, dilations=(1, 2, 4, 8)).to(device)
    if len(eligible) < 2:
        enc.eval()
        return enc, {"cutoff": cutoff, "max_pretrain_bar_date": max_date, "n_pretrain_bars": total_bars, "n_symbols": len(eligible), "n_steps": 0}

    opt = torch.optim.AdamW(enc.parameters(), lr=2e-3, weight_decay=1e-4)
    enc.train()
    last_loss = 0.0
    for _ in range(int(n_steps)):
        picks = rng.integers(0, len(eligible), size=batch_size)
        batch = np.zeros((batch_size, SSL_IN_CHANNELS, crop_len), dtype=np.float32)
        for bi, si in enumerate(picks):
            mat = eligible[int(si)]
            s_max = mat.shape[1] - crop_len
            st = int(rng.integers(0, s_max + 1))
            batch[bi] = mat[:, st : st + crop_len]
        xb = torch.from_numpy(batch).to(device)
        # Lightweight timestamp masking + jitter views (strictly within each crop)
        mask1 = (torch.rand(batch_size, 1, crop_len, device=device) > 0.15).float()
        mask2 = (torch.rand(batch_size, 1, crop_len, device=device) > 0.15).float()
        v1 = xb * mask1 + 0.02 * torch.randn_like(xb)
        v2 = xb * mask2 + 0.02 * torch.randn_like(xb)
        opt.zero_grad()
        loss = _hierarchical_ts2vec_loss(enc(v1), enc(v2))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach().cpu().item())

    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    fence_info = {
        "cutoff": cutoff,
        "max_pretrain_bar_date": max_date,
        "n_pretrain_bars": int(total_bars),
        "n_symbols": int(len(eligible)),
        "n_steps": int(n_steps),
        "final_loss": round(last_loss, 5),
    }
    return enc, fence_info


def _extract_frozen_ssl_embeddings(
    enc: CausalTS2VecEncoder,
    s1a_batch: np.ndarray,
    ze_offsets: Sequence[int],
    device: torch.device,
) -> np.ndarray:
    """Pool 100% frozen causal embeddings `[h[t], mean(h[ze+1:t+1]), h[t] - h[ze]]` (96 dims)."""
    n = len(s1a_batch)
    out = np.zeros((n, 96), dtype=np.float64)
    if n == 0:
        return out
    x_ssl = np.asarray(s1a_batch[:, SSL_CHANNEL_INDICES, :], dtype=np.float32)
    enc.eval()
    with torch.no_grad():
        for st in range(0, n, 128):
            ed = min(n, st + 128)
            xb = torch.from_numpy(x_ssl[st:ed]).to(device)
            hb = enc(xb).cpu().numpy()  # (b, 32, 64)
            for j in range(ed - st):
                row_i = st + j
                hi = hb[j]  # (32, 64)
                ze_pos = max(0, min(STREAM_1A_LEN - 1, int(ze_offsets[row_i])))
                h_t = hi[:, -1]
                h_ze = hi[:, ze_pos]
                if ze_pos + 1 < STREAM_1A_LEN:
                    h_mean = hi[:, ze_pos + 1 :].mean(axis=1)
                else:
                    h_mean = h_t
                out[row_i, :32] = h_t
                out[row_i, 32:64] = h_mean
                out[row_i, 64:96] = h_t - h_ze
    return np.where(np.isfinite(out), out, 0.0)


# ---------------------------------------------------------------------------
# Purged Nested OOF Linear Probe (Fold-Centered Bayes-Factor LLR)
# ---------------------------------------------------------------------------

def _fit_purged_oof_llr_probe(
    df_meta: pd.DataFrame,
    X_raw: np.ndarray,
    y_bin: np.ndarray,
    r_clean_col: str,
    *,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    c_reg: float = 0.015,
    use_quantile: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Emit fold-centered Bayes-Factor LLRs strictly inside purged-embargoed folds."""
    n = len(df_meta)
    oof_llr = np.zeros(n, dtype=np.float64)
    for fi, (tr_idx, te_idx) in enumerate(splits):
        assert_zero_fold_overlap(df_meta, tr_idx, te_idx, embargo_calendar_days=28)
        tr_df = df_meta.iloc[tr_idx]
        yt = y_bin[tr_idx]
        if len(np.unique(yt)) < 2:
            continue
        icc = compute_icc_uniqueness_weights(tr_df, r_clean_col=r_clean_col)
        w_tr = icc["sample_weight"]
        prior = float(np.clip(np.average(yt, weights=w_tr), 1e-4, 1.0 - 1e-4))
        lp = float(_logit(prior))

        Xtr = np.where(np.isfinite(X_raw[tr_idx]), X_raw[tr_idx], 0.0)
        Xte = np.where(np.isfinite(X_raw[te_idx]), X_raw[te_idx], 0.0)
        if use_quantile:
            qt = QuantileTransformer(n_quantiles=min(80, len(Xtr)), output_distribution="normal", random_state=seed + fi).fit(Xtr)
            Xtr_s = qt.transform(Xtr)
            Xte_s = qt.transform(Xte)
        else:
            Xtr_s, Xte_s = Xtr, Xte
        sc = StandardScaler().fit(Xtr_s)
        clf = LogisticRegression(C=c_reg, max_iter=500, random_state=seed + fi).fit(
            sc.transform(Xtr_s), yt, sample_weight=w_tr
        )
        p_te = clf.predict_proba(sc.transform(Xte_s))[:, 1]
        oof_llr[te_idx] = _logit(p_te) - lp
    return oof_llr


def _fit_purged_oof_rocket_llr(
    df_meta: pd.DataFrame,
    X_tensor: np.ndarray,
    y_bin: np.ndarray,
    r_clean_col: str,
    *,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    stream_kind: str,
    seed: int = 42,
) -> tuple[np.ndarray, str]:
    n = len(df_meta)
    oof_llr = np.zeros(n, dtype=np.float64)
    backend_used = ""
    for fi, (tr_idx, te_idx) in enumerate(splits):
        assert_zero_fold_overlap(df_meta, tr_idx, te_idx, embargo_calendar_days=28)
        tr_df = df_meta.iloc[tr_idx]
        yt = y_bin[tr_idx]
        if len(np.unique(yt)) < 2:
            continue
        icc = compute_icc_uniqueness_weights(tr_df, r_clean_col=r_clean_col)
        w_tr = icc["sample_weight"]
        prior = float(np.clip(np.average(yt, weights=w_tr), 1e-4, 1.0 - 1e-4))
        lp = float(_logit(prior))

        F_tr, F_te, backend_used = _fit_transform_rocket_fold(X_tensor[tr_idx], X_tensor[te_idx], stream_kind=stream_kind, seed=seed + fi)
        sc = StandardScaler().fit(F_tr)
        clf = LogisticRegression(C=0.005, max_iter=500, random_state=seed + fi).fit(
            sc.transform(F_tr), yt, sample_weight=w_tr
        )
        oof_llr[te_idx] = _logit(clf.predict_proba(sc.transform(F_te))[:, 1]) - lp
    return oof_llr, backend_used


def _evaluate_factor_retention(
    y_bin: np.ndarray,
    years: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    pooled_auc = _safe_auc(y_bin, scores)
    yr_aucs: dict[str, float] = {}
    pos_yrs = 0
    for yr in sorted(np.unique(years)):
        m = years == yr
        a = _safe_auc(y_bin[m], scores[m])
        yr_aucs[str(int(yr))] = round(a, 4) if math.isfinite(a) else 0.5
        if math.isfinite(a) and a > 0.50:
            pos_yrs += 1
    retained = bool(math.isfinite(pooled_auc) and pooled_auc >= MIN_RETAIN_AUC and pos_yrs >= MIN_RETAIN_POS_YEARS)
    return {
        "pooled_auc": round(pooled_auc, 4) if math.isfinite(pooled_auc) else 0.5,
        "pos_years": int(pos_yrs),
        "n_years": int(len(yr_aucs)),
        "yr_aucs": yr_aucs,
        "retained": retained,
    }


# ---------------------------------------------------------------------------
# End-to-End Pipeline Runner
# ---------------------------------------------------------------------------

def run_v2_sequences_pipeline(
    features_csv: Path = DEFAULT_FEATURES_CSV,
    out_csv: Path = DEFAULT_OUT_CSV,
    meta_json: Path = DEFAULT_META_JSON,
    report_txt: Path = DEFAULT_REPORT_TXT,
    data_dir: Path = DATA_DIR,
    device_arg: str = "auto",
    full_ssl: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")
    use_cuda = (device_arg == "cuda") or (device_arg == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")

    # CPU uses lean deterministic SSL step budget; Colab T4/L4 GPU runs full pretraining
    if use_cuda or full_ssl:
        ssl_steps, ssl_crop, ssl_bs = 250, 256, 32
    else:
        ssl_steps, ssl_crop, ssl_bs = 45, 128, 20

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
    n = len(df)
    years = pd.to_numeric(df["return_year"]).to_numpy(dtype=int)
    y_p3 = (pd.to_numeric(df["r10_p3_25"]).to_numpy(dtype=float) > 0.0).astype(int)
    y_p4 = (pd.to_numeric(df["r10_wide"]).to_numpy(dtype=float) > 0.0).astype(int)

    print(f"[v2_sequences] Actionable rows={n:,}, device={device}, HAS_IISIG={HAS_IISIGNATURE}, HAS_AEON={HAS_AEON}, ssl_steps={ssl_steps}")

    # 1. Build strictly pre-2024 cross-sectional NIFTY-100 maps
    all_syms = sorted(df["symbol"].astype(str).str.strip().str.upper().unique().tolist())
    nifty_maps = build_pre2024_nifty_maps(all_syms, data_dir=data_dir)
    print(f"[v2_sequences] Built pre-2024 NIFTY-100 maps across {len(all_syms)} symbols ({time.perf_counter()-t0:.1f}s)")

    # 2. Extract all 4 causal streams batched by symbol (fast & zero-leakage)
    s1a_all = np.zeros((n, STREAM_1A_CHANNELS, STREAM_1A_LEN), dtype=np.float32)
    s1b_all = np.zeros((n, STREAM_1B_DIM), dtype=np.float32)
    s2_all = np.zeros((n, HTF_CHANNELS, STREAM_2_DAILY_LEN), dtype=np.float32)
    s3_all = np.zeros((n, HTF_CHANNELS, STREAM_3_WEEKLY_LEN), dtype=np.float32)
    ze_offsets = np.zeros(n, dtype=int)
    sym_ssl_corpus: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for sym, grp in df.groupby(df["symbol"].astype(str).str.strip().str.upper(), sort=True):
        bars = load_strictly_pre2024_bars(sym, data_dir=data_dir, use_cache=True)
        arr_2h = _compute_causal_2h_bar_arrays(bars, nifty_2h_map=nifty_maps["2h"])

        # Prepare strictly zone-agnostic unlabeled SSL corpus matrix `(11, T)` for this symbol
        dates_arr = np.asarray([b.date for b in bars], dtype=str)
        ssl_mat = np.vstack(
            [
                arr_2h["ret1_atr"],
                arr_2h["body_slot_atr"],
                arr_2h["uwick_slot_atr"],
                arr_2h["lwick_slot_atr"],
                arr_2h["log_rel_vol_slot"],
                arr_2h["fp_delta_ratio"],
                arr_2h["fp_absorption"],
                arr_2h["dist_ema20_atr"],
                arr_2h["dist_ema50_atr"],
                arr_2h["rel_ret_nifty_atr"],
                arr_2h["bar_dur_frac"],
            ]
        ).astype(np.float32)
        ssl_mat = np.clip(np.where(np.isfinite(ssl_mat), ssl_mat, 0.0), CLIP_LO, CLIP_HI)
        sym_ssl_corpus[sym] = (dates_arr, ssl_mat)

        sym_clk = _safe_bar_clock(bars[-1])
        comp_d = [p for p in build_enriched_series(bars, "daily", sym_clk, symbol=sym, use_cache=True, strict_prior_day=True) if not p.partial]
        comp_d_keys = [p.last_date for p in comp_d]
        comp_w = [p for p in build_enriched_series(bars, "weekly", sym_clk, symbol=sym, use_cache=True, strict_prior_day=True) if not p.partial]
        comp_w_keys = [p.period for p in comp_w]

        for row_idx in grp.index.to_numpy(dtype=int):
            row = df.iloc[row_idx]
            zs = int(row["zone_start"])
            ze = int(row["zone_end"])
            fi = int(row["fill_index"])
            tzl = float(row["true_zone_low"])
            uhi = float(row["uoc_high"])
            fd = float(row["fill_datr"])

            s1a_all[row_idx] = _extract_stream_1a_tensor(arr_2h, zs, ze, fi, tzl, uhi, fd)
            s1b_all[row_idx] = _extract_stream_1b_journey(arr_2h, ze, fi, uhi, fd).astype(np.float32)
            ze_offsets[row_idx] = max(0, min(STREAM_1A_LEN - 1, STREAM_1A_LEN - 1 - (fi - ze)))
            s2_all[row_idx] = _extract_htf_stream_tensor_fast(bars, fi, comp_d, comp_d_keys, "daily", STREAM_2_DAILY_COMP, uhi, nifty_maps["daily"])
            s3_all[row_idx] = _extract_htf_stream_tensor_fast(bars, fi, comp_w, comp_w_keys, "weekly", STREAM_3_WEEKLY_COMP, uhi, nifty_maps["weekly"])

    # Sanity finite check across all tensors
    for nm, t in (("s1a", s1a_all), ("s1b", s1b_all), ("s2", s2_all), ("s3", s3_all)):
        if not np.all(np.isfinite(t)):
            raise AssertionError(f"Non-finite values in stream {nm}!")
    print(f"[v2_sequences] Extracted 4 streams (s1a={s1a_all.shape}, s1b={s1b_all.shape}, s2={s2_all.shape}, s3={s3_all.shape}) in {time.perf_counter()-t0:.1f}s")

    # 3. Tier 2: Fold-Causal Left-Padded TS2Vec embeddings (strictly < val_year per year!)
    ssl_emb_all = np.zeros((n, 96), dtype=np.float64)
    ssl_date_fences: dict[str, dict[str, Any]] = {}
    for vy in sorted(np.unique(years)):
        enc, fence = _pretrain_causal_ts2vec_for_year(
            sym_ssl_corpus,
            int(vy),
            device=device,
            crop_len=ssl_crop,
            n_steps=ssl_steps,
            batch_size=ssl_bs,
            seed=42,
        )
        ssl_date_fences[str(int(vy))] = fence
        vm = years == vy
        ssl_emb_all[vm] = _extract_frozen_ssl_embeddings(enc, s1a_all[vm], ze_offsets[vm], device=device)
    print(f"[v2_sequences] Pretrained & extracted 8 fold-causal frozen TS2Vec encoders ({time.perf_counter()-t0:.1f}s)")

    # 4. Nested 5-Fold Purged OOF -> 5 Scalar Bayes-Factor LLR Factors (for P3_25 & P4)
    pkf = PurgedEmbargoedKFold(n_splits=5, embargo_trading_days=20, embargo_calendar_days=28)
    splits = pkf.split(df, entry_time_col="entry_time", resolve_time_col="resolve_time")

    p3_factors: dict[str, np.ndarray] = {}
    p4_factors: dict[str, np.ndarray] = {}

    p3_factors["seq_path_sig_logit"] = _fit_purged_oof_llr_probe(df, s1b_all, y_p3, "r10_p3_25", splits=splits, c_reg=0.015, use_quantile=True, seed=101)
    p4_factors["seq_path_sig_logit"] = _fit_purged_oof_llr_probe(df, s1b_all, y_p4, "r10_wide", splits=splits, c_reg=0.015, use_quantile=True, seed=201)

    p3_factors["seq_2h_mr_logit"], bk_2h = _fit_purged_oof_rocket_llr(df, s1a_all, y_p3, "r10_p3_25", splits=splits, stream_kind="2h", seed=111)
    p4_factors["seq_2h_mr_logit"], _ = _fit_purged_oof_rocket_llr(df, s1a_all, y_p4, "r10_wide", splits=splits, stream_kind="2h", seed=211)

    p3_factors["seq_daily_mr_logit"], bk_d = _fit_purged_oof_rocket_llr(df, s2_all, y_p3, "r10_p3_25", splits=splits, stream_kind="daily", seed=121)
    p4_factors["seq_daily_mr_logit"], _ = _fit_purged_oof_rocket_llr(df, s2_all, y_p4, "r10_wide", splits=splits, stream_kind="daily", seed=221)

    p3_factors["seq_weekly_mr_logit"], bk_w = _fit_purged_oof_rocket_llr(df, s3_all, y_p3, "r10_p3_25", splits=splits, stream_kind="weekly", seed=131)
    p4_factors["seq_weekly_mr_logit"], _ = _fit_purged_oof_rocket_llr(df, s3_all, y_p4, "r10_wide", splits=splits, stream_kind="weekly", seed=231)

    p3_factors["seq_ssl_2h_logit"] = _fit_purged_oof_llr_probe(df, ssl_emb_all, y_p3, "r10_p3_25", splits=splits, c_reg=0.005, use_quantile=False, seed=141)
    p4_factors["seq_ssl_2h_logit"] = _fit_purged_oof_llr_probe(df, ssl_emb_all, y_p4, "r10_wide", splits=splits, c_reg=0.005, use_quantile=False, seed=241)

    # 5. Evaluate Standalone Purged OOF Retention Rule (AUC >= 0.525 AND >= 6/8 yrs > 0.50)
    eval_p3 = {nm: _evaluate_factor_retention(y_p3, years, p3_factors[nm]) for nm in SEQ_FACTOR_NAMES}
    eval_p4 = {nm: _evaluate_factor_retention(y_p4, years, p4_factors[nm]) for nm in SEQ_FACTOR_NAMES}
    retained_p3 = [nm for nm in SEQ_FACTOR_NAMES if eval_p3[nm]["retained"]]
    retained_p4 = [nm for nm in SEQ_FACTOR_NAMES if eval_p4[nm]["retained"]]

    # Save CSV
    out_data: dict[str, Any] = {c: df[c] for c in COMPOSITE_KEY_COLS}
    out_data["return_date"] = df["return_date"]
    out_data["return_year"] = years
    out_data["entry_time"] = df["entry_time"]
    out_data["resolve_time"] = df["resolve_time"]
    for nm in SEQ_FACTOR_NAMES:
        out_data[f"{nm}_p3"] = p3_factors[nm]
        out_data[f"{nm}_p4"] = p4_factors[nm]
    assert_no_banned_features([f"{nm}_p3" for nm in SEQ_FACTOR_NAMES] + [f"{nm}_p4" for nm in SEQ_FACTOR_NAMES], "v2_sequences_oof")
    out_df = pd.DataFrame(out_data)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    # Save metadata JSON
    meta: dict[str, Any] = {
        "date_fence": PRE_2024_CUTOFF,
        "n_rows": int(n),
        "device": str(device),
        "backends": {
            "log_signature": "iisignature" if HAS_IISIGNATURE else "closed_form_lyndon_d2",
            "rocket_2h": bk_2h,
            "rocket_daily": bk_d,
            "rocket_weekly": bk_w,
            "ssl_2h": "causal_left_padded_ts2vec_frozen_probe",
        },
        "architecture_bans": {
            "bigru_used": False,
            "timesnet_fft_used": False,
            "end_to_end_deep_supervised": False,
        },
        "ssl_date_fences": ssl_date_fences,
        "retention_rule": {"min_auc": MIN_RETAIN_AUC, "min_pos_years": MIN_RETAIN_POS_YEARS},
        "eval_p3_25": eval_p3,
        "eval_p4_wide": eval_p4,
        "retained_factors_p3": retained_p3,
        "retained_factors_p4": retained_p4,
        "tensor_shapes": {
            "s1a": list(s1a_all.shape),
            "s1b": list(s1b_all.shape),
            "s2": list(s2_all.shape),
            "s3": list(s3_all.shape),
        },
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save readable report
    lines = [
        "=" * 104,
        "V2 PHASE C — MULTI-TIMEFRAME IN-BETWEEN CANDLE SEQUENCE ENGINE REPORT (STRICTLY < 2024-01-01)",
        "=" * 104,
        f"Rows (Actionable L1): {n:,} | Device: {device} | Runtime: {meta['runtime_sec']:.1f}s",
        f"Tensor Shapes       : S1A={s1a_all.shape}, S1B={s1b_all.shape}, S2(D)={s2_all.shape}, S3(W)={s3_all.shape}",
        f"Backends            : LogSig={meta['backends']['log_signature']} | 2h={bk_2h} | D={bk_d} | W={bk_w}",
        f"Architecture Bans   : BiGRU=False | TimesNet/FFT=False | End-to-End Deep Supervised=False",
        f"Retention Rule      : Standalone Purged 5-Fold OOF AUC >= {MIN_RETAIN_AUC:.3f} AND >= {MIN_RETAIN_POS_YEARS}/8 yrs > 0.50",
        "",
        "1. STANDALONE PURGED OOF SEQUENCE FACTORS — P3_25 (r10_p3_25 > 0)",
        "-" * 104,
        f"{'Factor':<24} {'AUC':>7} {'PosYrs':>7} {'Keep?':>7}  Yearly AUCs (2016..2023)",
    ]
    for nm in SEQ_FACTOR_NAMES:
        ev = eval_p3[nm]
        y_str = " ".join(f"{yr[-2:]}:{ev['yr_aucs'].get(yr,0.5):.3f}" for yr in sorted(ev["yr_aucs"]))
        lines.append(f"{nm:<24} {ev['pooled_auc']:7.4f} {ev['pos_years']:3d}/{ev['n_years']:<3d} {'YES' if ev['retained'] else 'NO':>7}  {y_str}")
    lines.extend([
        "",
        "2. STANDALONE PURGED OOF SEQUENCE FACTORS — P4_SWING_SAFE (r10_wide > 0)",
        "-" * 104,
        f"{'Factor':<24} {'AUC':>7} {'PosYrs':>7} {'Keep?':>7}  Yearly AUCs (2016..2023)",
    ])
    for nm in SEQ_FACTOR_NAMES:
        ev = eval_p4[nm]
        y_str = " ".join(f"{yr[-2:]}:{ev['yr_aucs'].get(yr,0.5):.3f}" for yr in sorted(ev["yr_aucs"]))
        lines.append(f"{nm:<24} {ev['pooled_auc']:7.4f} {ev['pos_years']:3d}/{ev['n_years']:<3d} {'YES' if ev['retained'] else 'NO':>7}  {y_str}")
    lines.extend([
        "",
        f"Retained for P3_25  : {retained_p3}",
        f"Retained for P4     : {retained_p4}",
        "",
        "3. FOLD-CAUSAL TS2VEC SSL DATE FENCES (STRICTLY < val_year & < 2024-01-01)",
        "-" * 104,
    ])
    for vy, fi in sorted(ssl_date_fences.items()):
        lines.append(
            f"  val_year={vy}: cutoff<{fi['cutoff']} | max_bar={fi['max_pretrain_bar_date']} | "
            f"bars={fi['n_pretrain_bars']:,} | syms={fi['n_symbols']} | steps={fi['n_steps']}"
        )
    lines.append("=" * 104)
    rep_str = "\n".join(lines)
    report_txt.write_text(rep_str, encoding="utf-8")
    print(rep_str)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="V2 Phase C Multi-TF Sequence Engine")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_CSV)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--meta-json", type=Path, default=DEFAULT_META_JSON)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_TXT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--full-ssl", action="store_true")
    args = parser.parse_args()
    run_v2_sequences_pipeline(
        features_csv=args.features,
        out_csv=args.out_csv,
        meta_json=args.meta_json,
        report_txt=args.report_out,
        device_arg=args.device,
        full_ssl=args.full_ssl,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
