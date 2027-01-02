"""Step 6 QA Suite: Comprehensive 10-Check Anti-Leakage & Integrity Test Suite.

Verifies all 10 inter-model communication invariants inside the isolated workspace
`RL/Model/inter model communication/` without modifying any frozen production folder
or read-only `job 1` / `job 2` copy.

CLI flags:
  --pre-train    Gracefully skip Check 7 (bundle reload parity) and
                 bridge/training-CSV assertions in Check 6 (and allow Check 3
                 fallback to `train_causal_bounce.extract_causal_return_features`)
                 when Step 2/3 outputs are not yet generated.
  --pre-package  Gracefully skip Check 10 (Colab notebook & zip archive check)
                 when packaging outputs are not yet generated.
  (no flags)     Run ALL 10/10 checks hard-fail (exit code 0 only if all pass).
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import inspect
import json
import math
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

IMC_DIR: Path = Path(__file__).resolve().parent
if str(IMC_DIR) not in sys.path:
    sys.path.insert(0, str(IMC_DIR))

from imc_paths import (  # noqa: E402
    ARTIFACTS_DIR,
    COMPOSITE_KEY_COLS,
    DATA_DIR,
    JOB2_DIR,
    RL_ROOT,
    ensure_sys_paths,
    resolve_csv_path,
)

ensure_sys_paths()

from Model.clock import known_clock  # noqa: E402
from Model.load import Bar, load_bars  # noqa: E402
from anchors_sim import (  # noqa: E402
    MAX_AGE_BARS,
    build_candidate_plan,
    compute_causal_atr2h_series,
    compute_causal_datr_series,
    find_approach_bar,
    simulate_causal_plan,
    simulate_live_swing_p4,
    zone_structural_anchors,
)
from approach_features import (  # noqa: E402
    FORBIDDEN_CAUSAL_COLS,
    build_nifty_vol_regime,
)
from imc_contracts import (  # noqa: E402
    BANNED_FEATURE_COLS,
    DECISION_FEATURE_COLS,
    LAYER2_JOB1_MICRO_COLS,
    SL_CANDIDATE_NAMES,
    assert_no_banned_features,
)
from imc_simulators import (  # noqa: E402
    COST_BPS_ROUNDTRIP,
    COST_R_STRESS,
    SWING_DEFAULT_CAP_R,
    SWING_DEFAULT_LOCK_R,
    SWING_DEFAULT_SL_DATR_K,
    SWING_DEFAULT_TRAIL_R,
    SWING_RUNNER_TP_R,
    compute_bounded_sl_price,
    compute_trade_cost_r,
    simulate_mode_l1_runner_with_custom_stop,
    simulate_mode_l1_with_custom_stop,
    summarize_trade_metrics,
)
from quant_ml_utils import simulate_capped_concurrency  # noqa: E402
from train_causal_bounce import (  # noqa: E402
    MACRO_LEVEL_BAN_COLS,
    SWING_GEOMETRY_CHEAT_COLS,
    extract_causal_return_features,
)
from v2_features import build_market_breadth  # noqa: E402
from v3_features import build_htf_market_breadth  # noqa: E402


# ---------------------------------------------------------------------------
# Small Helpers
# ---------------------------------------------------------------------------


def _make_bar(
    idx: int,
    o: float,
    h: float,
    l: float,
    c: float,
    atr: float = 2.0,
    datr: float = 5.0,
    ema_20: float | None = None,
    ema_50: float | None = None,
) -> Bar:
    """Construct a clean deterministic synthetic 2-hour bar."""
    day = (idx // 4) + 1
    month = 1 + (day - 1) // 28
    dom = ((day - 1) % 28) + 1
    slots = ("09:15:00", "11:15:00", "13:15:00", "15:15:00")
    return Bar(
        interval="2hour",
        date=f"2023-{month:02d}-{dom:02d}",
        time=slots[idx % 4],
        open=float(o),
        high=float(h),
        low=float(l),
        close=float(c),
        volume=10000.0,
        upper_wick_pct=15.0,
        lower_wick_pct=20.0,
        body_pct=65.0,
        tr=float(h - l),
        atr_14=float(atr),
        datr_14=float(datr),
        avg_volume_14d=10000.0,
        ema_20=float(c if ema_20 is None else ema_20),
        ema_50=float(c if ema_50 is None else ema_50),
        buy_volume=5500.0,
        sell_volume=4500.0,
        delta=1000.0,
        footprint=(),
    )


def _replace_bar(bars: Sequence[Bar], idx: int, **kwargs: Any) -> list[Bar]:
    """Return a deep-copied bar list with `bars[idx]` safely modified (handles frozen Bar)."""
    copied = copy.deepcopy(list(bars))
    target = copied[idx]
    if dataclasses.is_dataclass(target):
        copied[idx] = dataclasses.replace(target, **kwargs)
    else:
        for k, v in kwargs.items():
            setattr(target, k, v)
    return copied


def _find_imc_file(filename: str) -> Path | None:
    """Locate a generated IMC CSV/JSON artifact in `IMC_DIR` or `ARTIFACTS_DIR`."""
    for base in (IMC_DIR, ARTIFACTS_DIR):
        cand = base / filename
        if cand.is_file():
            return cand
    return None


def _is_nan_val(val: Any) -> bool:
    try:
        return bool(np.isnan(float(val)))
    except (TypeError, ValueError):
        return False


def _assert_exact_metric_equal(a: Any, b: Any, label: str) -> None:
    """Assert EXACT 0.0 difference between two metric outputs (NaN == NaN allowed)."""
    if isinstance(a, str) or isinstance(b, str):
        assert str(a) == str(b), f"{label} mismatch: {a!r} != {b!r}"
        return
    a_nan = _is_nan_val(a)
    b_nan = _is_nan_val(b)
    if a_nan or b_nan:
        assert a_nan and b_nan, f"{label} NaN mismatch: {a!r} vs {b!r}"
        return
    fa, fb = float(a), float(b)
    assert fa - fb == 0.0, f"{label} non-zero diff: {fa!r} vs {fb!r} (diff={fa - fb!r})"


def _strip_docstrings_and_comments(source: str) -> list[tuple[int, str]]:
    """Return non-docstring, non-comment code text using AST strings + line scan."""
    tree = ast.parse(source)
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    end_ln = getattr(val, "end_lineno", val.lineno)
                    for ln in range(val.lineno, end_ln + 1):
                        doc_lines.add(ln)

    cleaned: list[tuple[int, str]] = []
    for idx, line in enumerate(source.splitlines(), start=1):
        if idx in doc_lines:
            continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        code_part = line.split(" #", 1)[0]
        cleaned.append((idx, code_part))
    return cleaned


def _call_bridge_extractor(
    extractor: Callable[..., dict[str, Any]],
    bars: Sequence[Bar],
    row: pd.Series,
    fill_idx: int,
    breadth_2h: dict[Any, Any],
    htf_breadth: dict[Any, Any],
    vol_regime: dict[Any, Any],
) -> dict[str, Any]:
    """Call `imc_signal_bridge.extract_inter_model_features_at_bar` using its declared signature."""
    sig = inspect.signature(extractor)
    params = sig.parameters
    kwargs: dict[str, Any] = {}

    if "bars" in params:
        kwargs["bars"] = bars
    if "zone_start" in params:
        kwargs["zone_start"] = int(row["zone_start"])
    if "zone_end" in params:
        kwargs["zone_end"] = int(row["zone_end"])
    if "fill_at" in params:
        kwargs["fill_at"] = int(fill_idx)
    elif "fill_index" in params:
        kwargs["fill_index"] = int(fill_idx)
    if "entry" in params:
        kwargs["entry"] = float(row["a5r_eff_entry"])
    if "stop" in params:
        kwargs["stop"] = float(row["a5r_stop"])
    if "target" in params:
        kwargs["target"] = float(row["a5r_target"])
    if "target_runner" in params:
        kwargs["target_runner"] = float(row["a5r_target_runner"])
    if "breadth_2h" in params:
        kwargs["breadth_2h"] = breadth_2h
    if "htf_breadth" in params:
        kwargs["htf_breadth"] = htf_breadth
    if "vol_regime" in params:
        kwargs["vol_regime"] = vol_regime
    if "a5r_row" in params:
        kwargs["a5r_row"] = row
    if "row" in params:
        kwargs["row"] = row
    if "symbol" in params:
        kwargs["symbol"] = str(row["symbol"]).upper()

    return extractor(**kwargs)


def _strip_colab_magics(cell_source: str) -> str:
    """Strip Colab shell (`!`) and line/cell magic (`%`, `%%`) lines before `ast.parse`."""
    lines = cell_source.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return ""
    cleaned: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            cleaned.append("pass")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _print_check_result(idx: int, message: str, skipped: bool = False) -> None:
    tag = "SKIP" if skipped else "PASS"
    print(f"[{tag} {idx}/10] {message}")


# ---------------------------------------------------------------------------
# 10 Integrity Checks
# ---------------------------------------------------------------------------


def check_1_production_isolation() -> None:
    """Verify zero imports/writes targeting frozen production folders & valid paths."""
    assert RL_ROOT.is_dir(), f"RL_ROOT does not exist: {RL_ROOT}"
    assert (RL_ROOT / "entry.py").is_file(), f"RL_ROOT missing entry.py: {RL_ROOT}"
    assert DATA_DIR.is_dir(), f"DATA_DIR does not exist: {DATA_DIR}"

    csv_files = list(DATA_DIR.glob("NSE_*_2hour.csv"))
    assert len(csv_files) >= 90, f"Expected ~100 NSE_*_2hour.csv files in {DATA_DIR}, found {len(csv_files)}"

    frozen_dirs = (
        (RL_ROOT / "Model" / "job 1").resolve(),
        (RL_ROOT / "Model" / "job 2").resolve(),
        (RL_ROOT / "RL").resolve(),
    )
    imc_resolved = IMC_DIR.resolve()
    for fd in frozen_dirs:
        assert imc_resolved != fd, f"IMC_DIR resolves to frozen dir: {fd}"

    bad_imports = {"bounce_score", "job2_score"}
    frozen_path_patterns = [
        re.compile(r"Model[/\\]+job\s*1\b", re.IGNORECASE),
        re.compile(r"Model[/\\]+job\s*2\b", re.IGNORECASE),
        re.compile(r"\bbounce_score\.py\b", re.IGNORECASE),
        re.compile(r"\bjob2_score\.py\b", re.IGNORECASE),
        re.compile(r"\bRL[/\\]+RL\b", re.IGNORECASE),
        re.compile(r"RL_ROOT\s*/\s*['\"]RL['\"]"),
        re.compile(r"IMC_DIR\.parent\s*/\s*['\"]job\s*[12]['\"]", re.IGNORECASE),
        re.compile(r"\.parent\s*/\s*['\"]job\s*[12]['\"]", re.IGNORECASE),
    ]
    write_call_re = re.compile(
        r"\b(write_text|write_bytes|to_csv|to_parquet|to_json|unlink|rmtree|rmdir|remove|move|copytree|copy2)\s*\(",
        re.IGNORECASE,
    )
    job_ref_re = re.compile(r"(JOB1_V3_DIR|JOB2_DIR|JOB2_DEPS_DIR|job\s*1|job\s*2)", re.IGNORECASE)

    offenses: list[str] = []
    py_files = sorted(p for p in IMC_DIR.glob("*.py") if p.name != Path(__file__).name)
    assert len(py_files) > 0, f"No top-level Python files found in {IMC_DIR}"

    for py in py_files:
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        is_colab_packager = py.name == "build_colab_package.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in bad_imports:
                        offenses.append(f"{py.name}:{node.lineno} forbidden import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in bad_imports:
                    offenses.append(f"{py.name}:{node.lineno} forbidden from-import {node.module!r}")

            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if is_colab_packager and node.value == "RL/RL/src/model/model.txt":
                    continue
                for pat in frozen_path_patterns:
                    if pat.search(node.value):
                        offenses.append(
                            f"{py.name}:{getattr(node, 'lineno', 0)} forbidden frozen path string {node.value!r}"
                        )

        for lineno, code_line in _strip_docstrings_and_comments(src):
            is_readonly_frozen_model_ref = (
                is_colab_packager
                and (
                    "RL/RL/src/model/model.txt" in code_line
                    or 'RL_ROOT / "RL" / "src" / "model" / "model.txt"' in code_line
                )
                and not write_call_re.search(code_line)
                and not re.search(r"open\s*\([^)]*['\"][wax+]", code_line)
            )
            if not is_readonly_frozen_model_ref:
                for pat in frozen_path_patterns:
                    if pat.search(code_line):
                        offenses.append(f"{py.name}:{lineno} frozen path reference: {code_line.strip()}")
            if write_call_re.search(code_line) and job_ref_re.search(code_line):
                offenses.append(f"{py.name}:{lineno} potential write to job 1/job 2: {code_line.strip()}")
            if re.search(r"open\s*\([^)]*['\"][wax+]", code_line) and job_ref_re.search(code_line):
                offenses.append(f"{py.name}:{lineno} open() write targeting job 1/job 2: {code_line.strip()}")

    assert not offenses, "Production isolation violations:\n  " + "\n  ".join(offenses)
    _print_check_result(
        1,
        f"Production isolation verified ({len(py_files)} IMC .py files clean; "
        f"{len(csv_files)} 2h CSVs found via DATA_DIR).",
    )


def check_2_feature_ban_list() -> None:
    """Verify `assert_no_banned_features` passes clean sets and rejects all poison categories."""
    assert_no_banned_features(DECISION_FEATURE_COLS, "DECISION_FEATURE_COLS")
    assert_no_banned_features(LAYER2_JOB1_MICRO_COLS, "LAYER2_JOB1_MICRO_COLS")
    assert len(DECISION_FEATURE_COLS) <= 18, (
        f"DECISION_FEATURE_COLS exceeds 18 features: {len(DECISION_FEATURE_COLS)}"
    )
    assert FORBIDDEN_CAUSAL_COLS.issubset(BANNED_FEATURE_COLS), (
        "FORBIDDEN_CAUSAL_COLS must be a subset of BANNED_FEATURE_COLS"
    )
    assert MACRO_LEVEL_BAN_COLS.issubset(BANNED_FEATURE_COLS), (
        "MACRO_LEVEL_BAN_COLS must be a subset of BANNED_FEATURE_COLS"
    )
    assert SWING_GEOMETRY_CHEAT_COLS.issubset(BANNED_FEATURE_COLS), (
        "SWING_GEOMETRY_CHEAT_COLS must be a subset of BANNED_FEATURE_COLS"
    )

    poison_cases = [
        ("manual_stop", "manual price/stop"),
        ("v3_p_joint", "v3 manual probability"),
        ("mkt_d_above_ema20", "MACRO_LEVEL_BAN_COLS"),
        ("cb_live_lock_dist_r", "SWING_GEOMETRY_CHEAT_COLS"),
        ("uoc_high", "raw price"),
        ("swing_p4_net_r_25bps", "future outcome"),
        ("r25_tight", "prefix ban"),
    ]
    for bad_col, category in poison_cases:
        poisoned = list(DECISION_FEATURE_COLS) + [bad_col]
        raised = False
        try:
            assert_no_banned_features(poisoned, f"poison_{bad_col}")
        except AssertionError:
            raised = True
        assert raised, f"assert_no_banned_features FAILED to reject {bad_col!r} ({category})!"

    _print_check_result(
        2,
        f"Feature ban list verified ({len(DECISION_FEATURE_COLS)} decision cols, "
        f"{len(LAYER2_JOB1_MICRO_COLS)} J1 micro cols, all {len(poison_cases)} poison categories rejected).",
    )


def check_3_real_bar_truncation_equality(pre_train: bool = False) -> None:
    """Verify full vs truncated (`bars[: fill_idx + 1]`) equality <= 1e-12 on 6 real pre-2024 rows."""
    oof_path = JOB2_DIR / "causal_bounce_oof_scores.csv"
    assert oof_path.is_file(), f"Missing read-only OOF file: {oof_path}"

    oof = pd.read_csv(oof_path)
    oof["symbol"] = oof["symbol"].astype(str).str.upper()
    oof["return_year"] = pd.to_numeric(oof["return_year"], errors="coerce")
    oof = oof[(oof["return_year"] <= 2023) & (pd.to_numeric(oof["swing_p4_filled"], errors="coerce") == 1)].copy()
    if "same_bar" in oof.columns:
        oof = oof[pd.to_numeric(oof["same_bar"], errors="coerce") == 0]
    if "close_le_stop" in oof.columns:
        oof = oof[pd.to_numeric(oof["close_le_stop"], errors="coerce") == 0]

    extractor: Callable[..., dict[str, Any]] | None = None
    mode_label = "imc_signal_bridge.extract_inter_model_features_at_bar"
    try:
        import imc_signal_bridge  # type: ignore[import-not-found]

        if not hasattr(imc_signal_bridge, "extract_inter_model_features_at_bar"):
            raise AttributeError("imc_signal_bridge missing extract_inter_model_features_at_bar")
        extractor = imc_signal_bridge.extract_inter_model_features_at_bar
    except ModuleNotFoundError:
        if not pre_train:
            raise AssertionError(
                "imc_signal_bridge.py not found (required when --pre-train is not set)."
            )
        mode_label = "fallback: train_causal_bounce.extract_causal_return_features (--pre-train)"

    breadth_2h = build_market_breadth()
    htf_breadth = build_htf_market_breadth()
    vol_regime = build_nifty_vol_regime()

    checked = 0
    max_diff_seen = 0.0
    for sym in ("RELIANCE", "ABB", "HDFCBANK"):
        sym_rows = oof[oof["symbol"] == sym].tail(2)
        assert len(sym_rows) == 2, f"Expected 2 pre-2024 filled rows for {sym}, got {len(sym_rows)}"
        bars = load_bars(resolve_csv_path(sym, DATA_DIR))

        for _, row in sym_rows.iterrows():
            zs = int(row["zone_start"])
            ze = int(row["zone_end"])
            fi = int(row["fill_index"])
            assert 0 <= zs <= ze < fi < len(bars), f"Invalid indices for {sym}: zs={zs}, ze={ze}, fi={fi}"

            if extractor is not None:
                f_full = _call_bridge_extractor(extractor, bars, row, fi, breadth_2h, htf_breadth, vol_regime)
                f_trunc = _call_bridge_extractor(
                    extractor, bars[: fi + 1], row, fi, breadth_2h, htf_breadth, vol_regime
                )
            else:
                entry = float(row["a5r_eff_entry"])
                stop = float(row["a5r_stop"])
                target = float(row["a5r_target"])
                target_runner = float(row["a5r_target_runner"])
                f_full = extract_causal_return_features(
                    bars,
                    zs,
                    ze,
                    fi,
                    entry,
                    stop,
                    target,
                    breadth_2h,
                    htf_breadth,
                    vol_regime,
                    target_runner=target_runner,
                )
                f_trunc = extract_causal_return_features(
                    bars[: fi + 1],
                    zs,
                    ze,
                    fi,
                    entry,
                    stop,
                    target,
                    breadth_2h,
                    htf_breadth,
                    vol_regime,
                    target_runner=target_runner,
                )

            assert set(f_full.keys()) == set(f_trunc.keys()), (
                f"Feature key mismatch on {sym} fill_idx={fi}: "
                f"{set(f_full.keys()) ^ set(f_trunc.keys())}"
            )
            for k, v1 in f_full.items():
                v2 = f_trunc[k]
                if isinstance(v1, (bool, np.bool_)) or isinstance(v2, (bool, np.bool_)):
                    assert bool(v1) == bool(v2), f"Bool mismatch on {sym}.{k}: {v1} vs {v2}"
                    continue
                if isinstance(v1, str) or isinstance(v2, str):
                    assert str(v1) == str(v2), f"String mismatch on {sym}.{k}: {v1!r} vs {v2!r}"
                    continue
                if v1 is None and v2 is None:
                    continue
                try:
                    fv1, fv2 = float(v1), float(v2)
                except (TypeError, ValueError):
                    assert v1 == v2, f"Value mismatch on {sym}.{k}: {v1!r} vs {v2!r}"
                    continue
                if math.isnan(fv1) and math.isnan(fv2):
                    continue
                assert math.isfinite(fv1) and math.isfinite(fv2), (
                    f"NaN/Inf mismatch on {sym}.{k}: {fv1} vs {fv2}"
                )
                diff = abs(fv1 - fv2)
                max_diff_seen = max(max_diff_seen, diff)
                assert diff <= 1e-12, (
                    f"TRUNCATION LEAKAGE on {sym} fill_idx={fi} feature={k!r}: "
                    f"full={fv1} vs trunc={fv2} (diff={diff:.3e})"
                )
            checked += 1

    assert checked == 6, f"Expected 6 checked rows, got {checked}"
    _print_check_result(
        3,
        f"Real-bar truncation equality passed on {checked} pre-2024 rows "
        f"(RELIANCE/ABB/HDFCBANK, max_abs_diff={max_diff_seen:.3e}, {mode_label}).",
    )


def check_4_touch_bar_mutation_invariance() -> None:
    """Mutate `bars[fill_idx].high = 1e6` and verify EXACT 0.0 diff across ALL 7 SL candidates."""
    oof_path = JOB2_DIR / "causal_bounce_oof_scores.csv"
    oof = pd.read_csv(oof_path)
    oof["symbol"] = oof["symbol"].astype(str).str.upper()
    row = oof[
        (oof["symbol"] == "RELIANCE")
        & (pd.to_numeric(oof["return_year"], errors="coerce") <= 2023)
        & (pd.to_numeric(oof["swing_p4_filled"], errors="coerce") == 1)
    ].iloc[-1]

    real_bars = load_bars(resolve_csv_path("RELIANCE", DATA_DIR))
    real_fi = int(row["fill_index"])
    real_atr2h = compute_causal_atr2h_series(real_bars[: real_fi + 1])
    real_datr = compute_causal_datr_series(real_bars[: real_fi + 1], real_atr2h)

    synth_bars = [
        _make_bar(0, 100.0, 103.0, 99.0, 101.0, atr=3.0, datr=6.0),
        _make_bar(1, 101.0, 102.0, 98.0, 100.5, atr=3.0, datr=6.0),
        _make_bar(2, 100.5, 105.0, 99.5, 104.0, atr=3.0, datr=6.0),
        _make_bar(3, 104.0, 107.0, 100.0, 101.0, atr=3.0, datr=6.0),
        _make_bar(4, 101.0, 103.0, 97.5, 99.0, atr=3.0, datr=6.0),
    ]

    cases = [
        (
            "real_RELIANCE",
            real_bars,
            real_fi,
            float(row["a5r_stop"]),
            float(row["true_zone_low"]),
            float(real_datr[real_fi]),
            float(real_atr2h[real_fi]),
            float(real_bars[real_fi].low),
        ),
        (
            "synthetic",
            synth_bars,
            1,
            95.0,
            96.0,
            6.0,
            3.0,
            98.0,
        ),
    ]

    metrics = ("filled", "status", "net_r_25bps", "net_r_010r", "pct_return_25bps", "y_win_25bps", "exit_reason", "resolve_index")
    assert len(SL_CANDIDATE_NAMES) == 7, f"Expected 7 SL candidates, got {len(SL_CANDIDATE_NAMES)}"

    for case_name, bars, fi, a5r_stop, tzl, f_datr, t_atr2h, t_low in cases:
        mut_bars = _replace_bar(bars, fi, high=1e6)
        for cand in SL_CANDIDATE_NAMES:
            def _stop_fn(ref_entry: float, _cand: str = cand) -> float:
                sp, _ = compute_bounded_sl_price(
                    candidate_name=_cand,
                    live_entry_ref=ref_entry,
                    a5r_stop=a5r_stop,
                    true_zone_low=tzl,
                    fill_datr=f_datr,
                    touch_atr2h=t_atr2h,
                    touch_low=t_low,
                    a5r_q85_sweep_atr=0.80,
                    vol_ratio_2h=1.00,
                    a5r_p_sweep=0.40,
                    touch_close_loc=0.60,
                )
                return sp

            base_res = simulate_mode_l1_with_custom_stop(bars, fi, a5r_stop, _stop_fn)
            mut_res = simulate_mode_l1_with_custom_stop(mut_bars, fi, a5r_stop, _stop_fn)
            for m in metrics:
                _assert_exact_metric_equal(base_res[m], mut_res[m], f"{case_name}.{cand}.{m}")

    _print_check_result(
        4,
        f"Touch-bar mutation invariance (high=1e6) exact 0.0 diff across all "
        f"{len(SL_CANDIDATE_NAMES)} SL candidates (real + synthetic).",
    )


def check_5_simulator_and_cost_math() -> None:
    """Verify cost scaling, gap skips, stop-first tie-breaking, lock/BE, runner TP, P_RW, and P4 parity."""
    # (1) 25 bps cost scaling: entry=1000, stop=950 -> cost_r = 2.50 / 50.0 = 0.05
    cost_r = compute_trade_cost_r(1000.0, 950.0, 0.0025)
    assert math.isclose(cost_r, 0.05, abs_tol=1e-12), f"Expected cost_r=0.05, got {cost_r}"

    # (2) gap_below_stop skip when next_open <= planned_stop
    b_gap_dn = [
        _make_bar(0, 102.0, 103.0, 99.0, 100.0),
        _make_bar(1, 90.0, 95.0, 88.0, 92.0),  # open 90 <= planned_stop 95
    ]
    res_dn = simulate_mode_l1_with_custom_stop(b_gap_dn, 0, a5r_stop=95.0, stop_fn_or_price=95.0)
    assert res_dn["filled"] == 0 and res_dn["status"] == "gapped_below_stop", res_dn

    # (3) gap_above_lock skip when next_open >= planned_lock (touch_close=100, stop=90 -> lock=105)
    b_gap_up = [
        _make_bar(0, 98.0, 101.0, 97.0, 100.0),
        _make_bar(1, 105.0, 110.0, 104.0, 108.0),  # open 105 >= planned_lock 105
    ]
    res_up = simulate_mode_l1_with_custom_stop(b_gap_up, 0, a5r_stop=90.0, stop_fn_or_price=90.0, lock_r=0.50)
    assert res_up["filled"] == 0 and res_up["status"] == "gapped_above_lock", res_up

    # (4) Stop-first tie-breaking on bar touching both stop and lock
    b_tie = [
        _make_bar(0, 101.0, 102.0, 99.0, 100.0),
        _make_bar(1, 100.0, 112.0, 89.0, 106.0),  # stop=90, lock=105 -> both hit, stop wins
    ]
    res_tie = simulate_mode_l1_with_custom_stop(b_tie, 0, a5r_stop=90.0, stop_fn_or_price=90.0, lock_r=0.50)
    assert res_tie["filled"] == 1 and res_tie["exit_reason"] == "stop_loss", res_tie
    assert float(res_tie["net_r_25bps"]) < -1.0, res_tie

    # (5) Exact 50% lock at +0.50R + BE exit next bar -> gross +0.25R
    # live_entry=100, stop=90 -> risk=10, lock=105, cost_r_25=0.25/10=0.025
    b_be = [
        _make_bar(0, 101.0, 102.0, 99.0, 100.0),
        _make_bar(1, 100.0, 105.5, 99.0, 104.0),  # hits lock=105, arms BE=100 from bar 2
        _make_bar(2, 103.0, 103.5, 99.5, 101.0),  # hits BE=100
    ]
    res_be = simulate_mode_l1_with_custom_stop(
        b_be, 0, a5r_stop=90.0, stop_fn_or_price=90.0, lock_r=0.50, trail_r=0.75, cap_r=3.00
    )
    exp_cost_25 = compute_trade_cost_r(100.0, 90.0, COST_BPS_ROUNDTRIP)
    assert res_be["filled"] == 1 and res_be["exit_reason"] == "be_exit", res_be
    assert math.isclose(float(res_be["net_r_25bps"]), 0.25 - exp_cost_25, abs_tol=1e-12), res_be
    assert math.isclose(float(res_be["net_r_010r"]), 0.25 - COST_R_STRESS, abs_tol=1e-12), res_be

    # (6) Exact P3_SWING_RUNNER +1.50R TP math
    b_run = [
        _make_bar(0, 101.0, 102.0, 99.0, 100.0),
        _make_bar(1, 100.0, 115.5, 99.0, 114.0),  # entry=100, stop=90, tp=+1.5R=115
    ]
    res_run = simulate_mode_l1_runner_with_custom_stop(
        b_run, 0, a5r_stop=90.0, stop_fn_or_price=90.0, tp_r=SWING_RUNNER_TP_R
    )
    assert res_run["filled"] == 1 and res_run["exit_reason"] == "runner_tp", res_run
    assert math.isclose(float(res_run["net_r_25bps"]), 1.50 - exp_cost_25, abs_tol=1e-12), res_run
    assert math.isclose(float(res_run["net_r_010r"]), 1.50 - COST_R_STRESS, abs_tol=1e-12), res_run

    # (7) Constant P_RW invariance across varying prices/ATRs
    prw_p4_vals: list[float] = []
    prw_run_vals: list[float] = []
    for price, atr in ((100.0, 2.0), (500.0, 15.0), (1000.0, 40.0), (5000.0, 250.0)):
        stop = price - 3.0 * atr
        bs = [
            _make_bar(0, price, price + atr, price - atr, price, atr=atr, datr=2.0 * atr),
            _make_bar(1, price, price + 0.2 * atr, price - 0.2 * atr, price + 0.1 * atr, atr=atr, datr=2.0 * atr),
        ]
        prw_p4_vals.append(float(simulate_mode_l1_with_custom_stop(bs, 0, stop, stop)["p_rw"]))
        prw_run_vals.append(float(simulate_mode_l1_runner_with_custom_stop(bs, 0, stop, stop)["p_rw"]))
    assert float(np.std(prw_p4_vals)) < 1e-6, f"P4 p_rw not constant: {prw_p4_vals}"
    assert float(np.std(prw_run_vals)) < 1e-6, f"Runner p_rw not constant: {prw_run_vals}"
    assert math.isclose(prw_p4_vals[0], 1.0 / (1.0 + SWING_DEFAULT_LOCK_R), abs_tol=1e-12)
    assert math.isclose(prw_run_vals[0], 1.0 / (1.0 + SWING_RUNNER_TP_R), abs_tol=1e-12)

    # (8) baseline_25_datr exact agreement with anchors_sim.simulate_live_swing_p4
    parity_scenarios = [
        ("be_exit", b_be, 0, 95.0, 96.0, 4.0),
        ("stop_loss", b_tie, 0, 95.0, 96.0, 4.0),
        ("gap_down", b_gap_dn, 0, 95.0, 96.0, 4.0),
        ("gap_up", b_gap_up, 0, 90.0, 96.0, 4.0),
        (
            "cap_target",
            [
                _make_bar(0, 100.0, 101.0, 99.0, 100.0, atr=2.0, datr=4.0),
                _make_bar(1, 100.0, 106.0, 99.5, 105.0, atr=2.0, datr=4.0),
                _make_bar(2, 105.0, 140.0, 104.0, 138.0, atr=2.0, datr=4.0),
            ],
            0,
            95.0,
            96.0,
            4.0,
        ),
    ]
    for name, s_bars, fi, a5r_s, tzl, datr_f in parity_scenarios:
        ref = simulate_live_swing_p4(
            s_bars,
            fill_at=fi,
            a5r_stop=a5r_s,
            true_zone_low=tzl,
            datr_fill=datr_f,
            sl_datr_k=SWING_DEFAULT_SL_DATR_K,
            lock_r=SWING_DEFAULT_LOCK_R,
            trail_r=SWING_DEFAULT_TRAIL_R,
            cap_r=SWING_DEFAULT_CAP_R,
        )

        def _base_stop_fn(ref_entry: float, _a5r: float = a5r_s, _tzl: float = tzl, _d: float = datr_f) -> float:
            sp, _ = compute_bounded_sl_price(
                "baseline_25_datr",
                live_entry_ref=ref_entry,
                a5r_stop=_a5r,
                true_zone_low=_tzl,
                fill_datr=_d,
                touch_atr2h=_d * 0.5,
                touch_low=_tzl,
            )
            return sp

        got = simulate_mode_l1_with_custom_stop(
            s_bars,
            fill_at=fi,
            a5r_stop=a5r_s,
            stop_fn_or_price=_base_stop_fn,
            lock_r=SWING_DEFAULT_LOCK_R,
            trail_r=SWING_DEFAULT_TRAIL_R,
            cap_r=SWING_DEFAULT_CAP_R,
        )
        for key in ("filled", "status", "exit_reason", "resolve_index", "net_r_25bps", "net_r_010r", "y_win_25bps"):
            _assert_exact_metric_equal(ref[key], got[key], f"p4_parity.{name}.{key}")

    _print_check_result(
        5,
        "Simulator & cost math verified (25bps=0.05R, gap skips, stop-first, BE=+0.25R, "
        "runner=+1.50R, constant P_RW, exact P4 parity).",
    )


def check_6_temporal_purging(pre_train: bool = False) -> None:
    """Verify strict pre-2024 temporal bounds, unique composite keys, and purge rules in code."""
    checked_items: list[str] = []
    skipped_items: list[str] = []

    bridge_path = _find_imc_file("imc_bridge_pre2024.csv")
    if bridge_path is not None:
        bridge = pd.read_csv(bridge_path)
        assert len(bridge) > 0, f"{bridge_path} is empty"
        ry = pd.to_numeric(bridge["return_year"], errors="coerce")
        assert ry.notna().all(), f"NaN return_year found in {bridge_path}"
        assert int(ry.max()) <= 2023, f"Holdout leakage in {bridge_path}: max(return_year)={int(ry.max())}"
        missing_keys = [c for c in COMPOSITE_KEY_COLS if c not in bridge.columns]
        assert not missing_keys, f"Missing composite key cols in {bridge_path}: {missing_keys}"
        n_dups = int(bridge.duplicated(subset=COMPOSITE_KEY_COLS).sum())
        assert n_dups == 0, f"Found {n_dups} duplicate composite keys in {bridge_path}"
        checked_items.append(f"{bridge_path.name}(n={len(bridge)}, max_yr={int(ry.max())})")
    elif pre_train:
        skipped_items.append("imc_bridge_pre2024.csv")
    else:
        raise AssertionError("imc_bridge_pre2024.csv not found (required in default full mode).")

    oof_path = _find_imc_file("imc_decision_oof_scores.csv")
    if oof_path is not None:
        oof = pd.read_csv(oof_path)
        assert len(oof) > 0, f"{oof_path} is empty"
        ry = pd.to_numeric(oof["return_year"], errors="coerce")
        assert ry.notna().all(), f"NaN return_year found in {oof_path}"
        assert int(ry.max()) <= 2023, f"Holdout leakage in {oof_path}: max(return_year)={int(ry.max())}"
        assert int(ry.min()) >= 2019, f"Unexpected pre-2019 row in {oof_path}: min(return_year)={int(ry.min())}"
        if all(c in oof.columns for c in COMPOSITE_KEY_COLS):
            n_dups = int(oof.duplicated(subset=COMPOSITE_KEY_COLS).sum())
            assert n_dups == 0, f"Found {n_dups} duplicate composite keys in {oof_path}"
        checked_items.append(f"{oof_path.name}(n={len(oof)}, yrs={int(ry.min())}-{int(ry.max())})")
    elif pre_train:
        skipped_items.append("imc_decision_oof_scores.csv")
    else:
        raise AssertionError("imc_decision_oof_scores.csv not found (required in default full mode).")

    trainer_path = IMC_DIR / "train_decision_model.py"
    if trainer_path.is_file():
        src = trainer_path.read_text(encoding="utf-8")
        has_ret_purge = bool(re.search(r"return_year['\"\]]?\s*<\s*yr\b", src)) or (
            "return_year" in src and "< yr" in src
        )
        has_known_purge = "outcome_known_year" in src and bool(
            re.search(r"outcome_known_year[^\n]*<", src)
        )
        assert has_ret_purge, f"{trainer_path.name} missing strict `return_year < yr` purge check!"
        assert has_known_purge, f"{trainer_path.name} missing `outcome_known_year` purge check!"
        checked_items.append("train_decision_model.py(purge_rules_ok)")
    elif pre_train:
        skipped_items.append("train_decision_model.py")
    else:
        raise AssertionError("train_decision_model.py not found (required in default full mode).")

    if skipped_items and not checked_items:
        _print_check_result(
            6,
            f"Temporal purging deferred (--pre-train; pending: {', '.join(skipped_items)}).",
            skipped=True,
        )
    else:
        note = f"; skipped (--pre-train): {', '.join(skipped_items)}" if skipped_items else ""
        _print_check_result(6, f"Temporal purging verified: {', '.join(checked_items)}{note}.")


def check_7_bundle_reload_parity(pre_train: bool = False) -> None:
    """Reload holdout bundle via `InterModelDecisionEngine`, check determinism & parity < 1e-6."""
    bundle_dir = ARTIFACTS_DIR / "holdout_bundle"
    predict_path = IMC_DIR / "predict_imc.py"
    bridge_path = _find_imc_file("imc_bridge_pre2024.csv")

    missing = []
    if not bundle_dir.is_dir():
        missing.append("artifacts/holdout_bundle")
    if not predict_path.is_file():
        missing.append("predict_imc.py")
    if bridge_path is None:
        missing.append("imc_bridge_pre2024.csv")

    if missing:
        if pre_train:
            _print_check_result(
                7,
                f"Bundle reload parity deferred (--pre-train; missing: {', '.join(missing)}).",
                skipped=True,
            )
            return
        raise AssertionError(f"Check 7 missing required artifact(s): {missing}")

    import predict_imc  # type: ignore[import-not-found]

    engine_cls = predict_imc.InterModelDecisionEngine
    init_sig = inspect.signature(engine_cls.__init__)
    if "bundle_dir" in init_sig.parameters:
        engine = engine_cls(bundle_dir=bundle_dir)
    else:
        engine = engine_cls(bundle_dir)

    bridge = pd.read_csv(bridge_path).head(50).copy()
    assert len(bridge) >= 1, "imc_bridge_pre2024.csv has no rows to score"

    out1 = engine.score_frame(bridge.copy())
    out2 = engine.score_frame(bridge.copy())
    assert len(out1) == len(bridge) and len(out2) == len(bridge), "score_frame changed row count"

    # Determinism check
    for col in out1.columns:
        assert col in out2.columns, f"Missing column {col!r} on second score_frame call"
        if pd.api.types.is_numeric_dtype(out1[col]):
            v1 = pd.to_numeric(out1[col], errors="coerce").to_numpy(dtype=float)
            v2 = pd.to_numeric(out2[col], errors="coerce").to_numpy(dtype=float)
            both_nan = np.isnan(v1) & np.isnan(v2)
            assert np.all(both_nan | (np.abs(v1 - v2) == 0.0)), (
                f"Non-deterministic output in column {col!r}"
            )
        else:
            assert out1[col].astype(str).tolist() == out2[col].astype(str).tolist(), (
                f"Non-deterministic string output in column {col!r}"
            )

    # Validate output schema, probabilities, decisions, SL tiers
    required_cols = ("decision", "sl_tier")
    for rc in required_cols:
        assert rc in out1.columns, f"Missing required output column {rc!r} in score_frame output"

    decisions = set(out1["decision"].astype(str).str.upper().unique())
    assert decisions.issubset({"TAKE", "SKIP"}), f"Invalid decision values: {decisions}"

    sl_tiers = set(out1["sl_tier"].astype(str).str.upper().unique())
    assert sl_tiers.issubset({"TIGHT", "MEDIUM", "WIDE"}), f"Invalid sl_tier values: {sl_tiers}"

    prob_cols = [c for c in out1.columns if c.startswith("p_") or "prob" in c.lower()]
    for pc in prob_cols:
        pv = pd.to_numeric(out1[pc], errors="coerce").to_numpy(dtype=float)
        finite = pv[np.isfinite(pv)]
        assert np.all((finite >= 0.0) & (finite <= 1.0)), (
            f"Probability column {pc!r} out of [0, 1] bounds: min={finite.min()}, max={finite.max()}"
        )

    # Saved reload parity check (< 1e-6)
    parity_verified = False
    for fname in ("bundle_parity_check.json", "imc_decision_config.json", "decision_meta.json"):
        for base in (bundle_dir, ARTIFACTS_DIR, IMC_DIR):
            cfg_path = base / fname
            if not cfg_path.is_file():
                continue
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            for key in ("max_abs_diff", "reload_max_abs_diff", "parity_max_abs_diff", "bundle_reload_max_diff"):
                if key in data and data[key] is not None:
                    diff_val = float(data[key])
                    assert diff_val < 1e-6, f"Reload parity FAILED in {cfg_path.name} ({key}={diff_val})"
                    parity_verified = True
            if "reload_parity_ok" in data:
                assert bool(data["reload_parity_ok"]) is True, f"reload_parity_ok is False in {cfg_path.name}"
                parity_verified = True
            if "parity" in data and isinstance(data["parity"], dict):
                for key in ("max_abs_diff", "reload_max_abs_diff"):
                    if key in data["parity"] and data["parity"][key] is not None:
                        diff_val = float(data["parity"][key])
                        assert diff_val < 1e-6, f"Reload parity FAILED in {cfg_path.name} parity.{key}={diff_val}"
                        parity_verified = True

    assert parity_verified, (
        "No saved reload parity diff (< 1e-6) found in bundle_parity_check.json / "
        "imc_decision_config.json / decision_meta.json"
    )
    _print_check_result(
        7,
        f"Bundle reload parity verified (n={len(out1)}, deterministic, valid decisions/tiers/probs, parity < 1e-6).",
    )


def check_8_max8_concurrency_cap() -> None:
    """Create 25 overlapping synthetic trades over 3 days and verify strict max_open=8 cap."""
    rows = []
    for i in range(25):
        hour = 9 + (i // 6)
        minute = (i % 6) * 10
        rows.append(
            {
                "symbol": f"SYM{i:02d}",
                "entry_time": f"2023-06-01 {hour:02d}:{minute:02d}:00",
                "resolve_time": f"2023-06-03 {hour:02d}:{minute:02d}:00",
                "net_r_25bps": 0.25 if (i % 3 != 0) else -0.50,
                "net_r_010r": 0.15 if (i % 3 != 0) else -0.60,
                "risk_pct": 0.05,
                "return_year": 2023,
            }
        )
    df = pd.DataFrame(rows)

    capped = simulate_capped_concurrency(
        df,
        return_col="net_r_25bps",
        start_col="entry_time",
        end_col="resolve_time",
        max_open=8,
    )
    assert int(capped["peak_concurrent"]) <= 8, f"peak_concurrent exceeded 8: {capped['peak_concurrent']}"
    assert int(capped["n"]) == 8, f"Expected n==8 accepted trades, got {capped['n']}"
    assert int(capped["n_skipped_cap"]) == 17, f"Expected n_skipped_cap==17, got {capped['n_skipped_cap']}"

    summary = summarize_trade_metrics(
        df,
        ret_25_col="net_r_25bps",
        ret_10_col="net_r_010r",
        risk_pct_col="risk_pct",
        start_time_col="entry_time",
        end_time_col="resolve_time",
        year_col="return_year",
        max_open=8,
    )
    assert int(summary["peak_concurrent"]) <= 8, f"Summary peak_concurrent exceeded 8: {summary['peak_concurrent']}"
    assert int(summary["capped_max8_n"]) == 8, f"Expected capped_max8_n==8, got {summary['capped_max8_n']}"

    _print_check_result(
        8,
        f"Max-8 concurrency cap verified (25 overlapping -> n={capped['n']}, "
        f"skipped={capped['n_skipped_cap']}, peak={capped['peak_concurrent']}).",
    )


def check_9_feedback_loop_integrity(pre_train: bool = False) -> None:
    """Verify blind replay snapshot isolation, anti-hindsight ledger, grading math & retrain no-op."""
    try:
        import imc_feedback_loop as fl  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        if pre_train:
            _print_check_result(
                9,
                "Feedback loop integrity deferred (--pre-train; imc_feedback_loop.py not found).",
                skipped=True,
            )
            return
        raise

    oof_path = JOB2_DIR / "causal_bounce_oof_scores.csv"
    oof = pd.read_csv(oof_path)
    row = oof[
        (oof["symbol"].astype(str).str.upper() == "RELIANCE")
        & (pd.to_numeric(oof["return_year"], errors="coerce") <= 2023)
        & (pd.to_numeric(oof["swing_p4_filled"], errors="coerce") == 1)
    ].iloc[-1]

    bars = load_bars(resolve_csv_path("RELIANCE", DATA_DIR))
    fill_idx = int(row["fill_index"])
    model_stop = float(row["a5r_stop"])
    touch_close = float(bars[fill_idx].close)
    assert touch_close > model_stop, f"Expected touch_close > model_stop on sample row: {touch_close} <= {model_stop}"

    zone_meta = {
        "zone_start": int(row["zone_start"]),
        "zone_end": int(row["zone_end"]),
        "decided_at": str(row["decided_at"]),
    }
    model_suggestion = {
        "action": "SKIP",
        "stop_price": model_stop,
        "live_entry_ref": touch_close,
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        snap1 = fl.create_blind_replay_snapshot(
            symbol="RELIANCE",
            bars=bars,
            zone_meta=zone_meta,
            fill_index=fill_idx,
            model_decision=model_suggestion,
            out_dir=tmp_dir / "snaps",
        )
        snap2 = fl.create_blind_replay_snapshot(
            symbol="RELIANCE",
            bars=bars,
            zone_meta=zone_meta,
            fill_index=fill_idx,
            model_decision=model_suggestion,
            out_dir=tmp_dir / "snaps",
        )
        assert int(snap1["max_bar_index"]) == fill_idx, "Snapshot max_bar_index != fill_index"
        assert all(int(b["bar_index"]) <= fill_idx for b in snap1["bars"]), "Future bar leaked into snapshot!"
        assert len(snap1["snapshot_hash"]) == 64, "snapshot_hash must be 64-char SHA-256 hex"
        assert snap1["snapshot_hash"] == snap2["snapshot_hash"], "snapshot_hash is not deterministic!"

        ledger_path = tmp_dir / "overrides.jsonl"
        now_iso = datetime.now(timezone.utc).isoformat()
        clk = str(known_clock(bars[fill_idx]) or f"{bars[fill_idx].date} {bars[fill_idx].time}")

        # Valid blind_replay override (user TAKE vs model SKIP)
        valid_blind = {
            "source": "blind_replay",
            "symbol": "RELIANCE",
            "cutoff_bar_index": fill_idx,
            "decision_clock": clk,
            "logged_utc_ts": now_iso,
            "snapshot_hash": snap1["snapshot_hash"],
            "model_suggestion": model_suggestion,
            "user_decision": "TAKE",
            "user_entry": touch_close,
            "user_stop": model_stop,
            "reason": "unit_test_blind_take",
        }
        fl.log_human_override(ledger_path, valid_blind)

        # Valid live_paper override
        valid_live = {
            "source": "live_paper",
            "symbol": "RELIANCE",
            "cutoff_bar_index": fill_idx,
            "decision_clock": clk,
            "logged_utc_ts": now_iso,
            "snapshot_hash": "a" * 64,
            "model_suggestion": {"action": "TAKE", "stop_price": model_stop, "live_entry_ref": touch_close},
            "user_decision": "SKIP",
            "reason": "unit_test_live_skip",
        }
        fl.log_human_override(ledger_path, valid_live)

        # Reject post-hoc outcome keys (`net_r`, `y_win`) and missing `snapshot_hash`
        for label, bad_patch in (
            ("net_r", {"net_r": 0.50}),
            ("y_win", {"y_win": 1}),
            ("missing_snapshot_hash", {"snapshot_hash": ""}),
        ):
            bad_rec = dict(valid_blind)
            bad_rec.update(bad_patch)
            raised = False
            try:
                fl.log_human_override(ledger_path, bad_rec)
            except ValueError:
                raised = True
            assert raised, f"log_human_override FAILED to raise ValueError on {label}!"

        # Grade resolved overrides & verify exact delta_net_r_25bps math
        graded = fl.grade_resolved_overrides(ledger_path, data_dir=DATA_DIR)
        assert len(graded) == 2, f"Expected 2 graded overrides, got {len(graded)}"
        expected_sim = simulate_mode_l1_with_custom_stop(
            bars=bars,
            fill_at=fill_idx,
            a5r_stop=model_stop,
            stop_fn_or_price=model_stop,
        )
        expected_r25 = (
            float(expected_sim["net_r_25bps"])
            if int(expected_sim["filled"]) == 1
            else 0.0
        )
        # Row 0: model SKIP (0.0), user TAKE (expected_r25) -> delta = +expected_r25
        # Row 1: model TAKE (expected_r25), user SKIP (0.0) -> delta = -expected_r25
        assert math.isclose(float(graded.iloc[0]["delta_net_r_25bps"]), expected_r25 - 0.0, abs_tol=1e-12), graded.iloc[0].to_dict()
        assert math.isclose(float(graded.iloc[1]["delta_net_r_25bps"]), 0.0 - expected_r25, abs_tol=1e-12), graded.iloc[1].to_dict()

        # Safe no-op retrain when n_verified < min_verified
        ret = fl.retrain_with_human_feedback(
            base_bridge_df=None,
            graded_df=graded,
            output_bundle_dir=tmp_dir / "bundle",
            min_verified=30,
        )
        assert ret.get("promoted") is False, f"Expected promoted=False below min_verified, got {ret}"

    _print_check_result(
        9,
        f"Feedback loop integrity verified (blind snapshot hash deterministic, anti-hindsight rejected, "
        f"exact delta_net_r_25bps={expected_r25:+.4f}, retrain no-op below min_verified).",
    )


def check_10_colab_package_integrity(pre_package: bool = False) -> None:
    """Validate Colab notebook JSON/syntax and code zip archive contents & cleanliness."""
    nb_path = IMC_DIR / "inter_model_comm_colab.ipynb"
    zip_path = IMC_DIR / "inter_model_comm_code.zip"

    missing = [p.name for p in (nb_path, zip_path) if not p.is_file()]
    if missing:
        if pre_package:
            _print_check_result(
                10,
                f"Colab package check deferred (--pre-package; missing: {', '.join(missing)}).",
                skipped=True,
            )
            return
        raise AssertionError(f"Check 10 missing required package file(s): {missing}")

    # Validate notebook JSON & code cell syntax
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4, f"Expected nbformat == 4, got {nb.get('nbformat')!r}"
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) > 0, "Notebook has no cells"

    n_code_cells = 0
    for idx, cell in enumerate(cells):
        src_raw = cell.get("source", "")
        src = "".join(src_raw) if isinstance(src_raw, list) else str(src_raw)
        if cell.get("cell_type") == "code":
            n_code_cells += 1
            cleaned = _strip_colab_magics(src)
            if cleaned.strip():
                try:
                    ast.parse(cleaned, filename=f"{nb_path.name}:cell_{idx}")
                except SyntaxError as exc:
                    raise AssertionError(f"SyntaxError in {nb_path.name} cell {idx}: {exc}") from exc
    assert n_code_cells > 0, "Notebook contains zero code cells"

    # Validate zip archive
    assert zipfile.is_zipfile(zip_path), f"{zip_path} is not a valid zip archive"
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]

    bad_data = [
        n for n in names
        if n.lower().endswith(".csv") and (
            "rl/data/" in n.lower() or "/data/nse_" in n.lower() or n.lower().startswith("data/nse_")
        )
    ]
    assert not bad_data, f"Zip illegally contains RL/data CSVs: {bad_data[:5]}"

    bad_pycache = [n for n in names if "__pycache__" in n.split("/")]
    assert not bad_pycache, f"Zip contains __pycache__ entries: {bad_pycache[:5]}"

    basenames = {Path(n).name for n in names}
    has_entry = any(n == "RL/entry.py" or n.endswith("/RL/entry.py") or n == "entry.py" for n in names)
    assert has_entry, "Zip missing RL/entry.py"

    required_files = [
        "imc_paths.py",
        "imc_contracts.py",
        "imc_simulators.py",
        "imc_signal_bridge.py",
        "imc_feedback_loop.py",
        "train_decision_model.py",
        "predict_imc.py",
        "test_imc_integrity.py",
        "holdout_imc.py",
    ]
    missing_in_zip = [f for f in required_files if f not in basenames]
    assert not missing_in_zip, f"Zip missing core file(s): {missing_in_zip}"

    _print_check_result(
        10,
        f"Colab package integrity verified ({len(cells)} cells / {n_code_cells} syntax-ok code cells; "
        f"zip has {len(names)} entries, clean of RL/data & __pycache__).",
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 10-check IMC anti-leakage & integrity test suite."
    )
    parser.add_argument(
        "--pre-train",
        action="store_true",
        help="Gracefully skip Check 7 and not-yet-generated bridge/trainer/feedback artifacts.",
    )
    parser.add_argument(
        "--pre-package",
        action="store_true",
        help="Gracefully skip Check 10 (Colab notebook & zip archive) if not yet generated.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    print("=" * 72)
    print("IMC 10-Check Anti-Leakage & Integrity Test Suite")
    print(f"IMC_DIR: {IMC_DIR}")
    print(f"RL_ROOT: {RL_ROOT} | DATA_DIR: {DATA_DIR}")
    print(f"Flags: pre_train={args.pre_train}, pre_package={args.pre_package}")
    print("=" * 72)

    check_1_production_isolation()
    check_2_feature_ban_list()
    check_3_real_bar_truncation_equality(pre_train=args.pre_train)
    check_4_touch_bar_mutation_invariance()
    check_5_simulator_and_cost_math()
    check_6_temporal_purging(pre_train=args.pre_train)
    check_7_bundle_reload_parity(pre_train=args.pre_train)
    check_8_max8_concurrency_cap()
    check_9_feedback_loop_integrity(pre_train=args.pre_train)
    check_10_colab_package_integrity(pre_package=args.pre_package)

    print("=" * 72)
    if args.pre_train or args.pre_package:
        print("ALL 10/10 IMC INTEGRITY CHECKS PASSED! (with requested pre-flight flags)")
    else:
        print("ALL 10/10 IMC INTEGRITY CHECKS PASSED!")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
