"""Purged Cross-Validation, CPCV/PBO, ICC Sample Uniqueness, Trial Ledger & Standardized ML Scorecard.

Phase A validation hygiene toolkit for ``RL/Model/inter model communication/``:
  1. ``PurgedEmbargoedKFold`` & ``assert_zero_fold_overlap`` — chronological time-series K-Fold
     with exact interval overlap purging and 28-calendar-day (~20 NSE trading-day) post-test embargo.
  2. ``CombinatorialPurgedCV`` — ``CPCV(N=10, k=2)`` generating 45 purged-embargoed splits and
     reconstructing 9 complete stitched out-of-sample paths (Bailey et al. 2017; Lopez de Prado 2018).
  3. ``compute_cscv_pbo`` — Combinatorially Symmetric Cross-Validation Probability of Backtest
     Overfitting (Bailey et al. 2017).
  4. ``TrialLedger`` & ``compute_honest_dsr`` — anti-p-hacking multiple-testing budget ledger and
     Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio wrapper.
  5. ``compute_icc_uniqueness_weights`` — Kish/ICC correlation-adjusted sample uniqueness and
     cost-clean ``|r_clean|`` return-attributed weights with hard anti-leakage guards.
  6. ``compute_full_ml_scorecard`` & ``format_scorecard_table`` — mandatory standardized binary
     classification, 10-bin calibration, and trading/portfolio risk scorecard.
"""

from __future__ import annotations

import itertools
import json
import math
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, log_loss as sk_log_loss, roc_auc_score

from imc_paths import ensure_sys_paths

ensure_sys_paths()

from quant_ml_utils import (  # noqa: E402
    compute_deflated_sharpe,
    compute_ece,
    compute_portfolio_stats,
    simulate_capped_concurrency,
)

__all__ = [
    "PurgedEmbargoedKFold",
    "assert_zero_fold_overlap",
    "CombinatorialPurgedCV",
    "compute_cscv_pbo",
    "TrialLedger",
    "compute_honest_dsr",
    "compute_icc_uniqueness_weights",
    "compute_full_ml_scorecard",
    "format_scorecard_table",
]


# ---------------------------------------------------------------------------
# Internal Timestamp & Validation Helpers
# ---------------------------------------------------------------------------

def _normalize_timestamp_series(series: pd.Series, col_name: str) -> pd.Series:
    """Parse a timestamp series into tz-naive ``datetime64[ns]``, raising loudly on ``NaT``."""
    ts = pd.to_datetime(series, errors="coerce")
    if ts.isna().any():
        bad_cnt = int(ts.isna().sum())
        raise ValueError(
            f"Column {col_name!r} contains {bad_cnt} invalid/missing timestamp(s) out of {len(series)}."
        )
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def _parse_trade_intervals(
    df: pd.DataFrame,
    entry_time_col: str,
    resolve_time_col: str,
) -> tuple[pd.Series, pd.Series]:
    """Validate and parse ``[entry_time, resolve_time]`` interval columns on ``df``."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(df).__name__}.")
    if entry_time_col not in df.columns:
        raise ValueError(f"Missing required entry_time_col {entry_time_col!r} in DataFrame.")
    if resolve_time_col not in df.columns:
        raise ValueError(f"Missing required resolve_time_col {resolve_time_col!r} in DataFrame.")
    if len(df) == 0:
        raise ValueError("DataFrame must be non-empty.")

    entry_ts = _normalize_timestamp_series(df[entry_time_col], entry_time_col)
    resolve_ts = _normalize_timestamp_series(df[resolve_time_col], resolve_time_col)

    inverted = resolve_ts < entry_ts
    if bool(inverted.any()):
        first_bad = int(np.flatnonzero(inverted.to_numpy(dtype=bool))[0])
        raise ValueError(
            f"Found {int(inverted.sum())} row(s) with {resolve_time_col!r} < {entry_time_col!r} "
            f"(first at positional index {first_bad}: "
            f"entry={entry_ts.iloc[first_bad]}, resolve={resolve_ts.iloc[first_bad]})."
        )
    return entry_ts, resolve_ts


def _chronological_order(entry_ts: pd.Series) -> np.ndarray:
    """Return 0-based positional indices stably sorted by ``entry_ts`` via mergesort."""
    arr = entry_ts.to_numpy(dtype="datetime64[ns]")
    return np.argsort(arr, kind="mergesort").astype(int)


def _extract_test_blocks_for_assertion(
    n_rows: int,
    entry_ts: pd.Series,
    test_idx: (
        np.ndarray
        | Sequence[int]
        | dict[Any, np.ndarray]
        | Sequence[np.ndarray]
    ),
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Normalize ``test_idx`` into ``(flat_test_idx, list_of_contiguous_block_arrays)``.

    Supports:
      - ``dict[block_id, np.ndarray]`` (e.g. ``split["test_idx_by_block"]`` from CPCV),
      - ``Sequence[np.ndarray]`` (list/tuple of per-block index arrays),
      - flat 1D ``np.ndarray`` or ``Sequence[int]`` (automatically decomposed into maximal
        contiguous chronological runs so multi-block CPCV flat ``test_idx`` arrays are
        checked block-by-block rather than forming a false bounding box over middle train blocks).
    """
    blocks: list[np.ndarray] = []

    if isinstance(test_idx, dict):
        for k in sorted(test_idx.keys()):
            arr = np.asarray(test_idx[k], dtype=int).ravel()
            if len(arr) > 0:
                blocks.append(arr)
        flat = np.concatenate(blocks).astype(int) if blocks else np.zeros(0, dtype=int)
        return flat, blocks

    if (
        isinstance(test_idx, (list, tuple))
        and len(test_idx) > 0
        and isinstance(test_idx[0], (np.ndarray, list, tuple, pd.Index, pd.Series))
    ):
        for item in test_idx:
            arr = np.asarray(item, dtype=int).ravel()
            if len(arr) > 0:
                blocks.append(arr)
        flat = np.concatenate(blocks).astype(int) if blocks else np.zeros(0, dtype=int)
        return flat, blocks

    flat = np.asarray(test_idx, dtype=int).ravel()
    if len(flat) == 0:
        return flat, []

    if np.any((flat < 0) | (flat >= n_rows)):
        raise IndexError(f"test_idx contains out-of-bounds index for DataFrame of length {n_rows}.")

    order = _chronological_order(entry_ts)
    rank_of_pos = np.empty(n_rows, dtype=int)
    rank_of_pos[order] = np.arange(n_rows, dtype=int)

    test_ranks = np.sort(np.unique(rank_of_pos[flat]))
    split_points = np.flatnonzero(np.diff(test_ranks) > 1) + 1
    rank_runs = np.split(test_ranks, split_points)
    blocks = [order[run].astype(int) for run in rank_runs if len(run) > 0]
    return flat, blocks


# ---------------------------------------------------------------------------
# 1. Purged-Embargoed K-Fold & Zero-Overlap Assertion
# ---------------------------------------------------------------------------

def assert_zero_fold_overlap(
    df: pd.DataFrame,
    train_idx: np.ndarray | Sequence[int],
    test_idx: (
        np.ndarray
        | Sequence[int]
        | dict[Any, np.ndarray]
        | Sequence[np.ndarray]
    ),
    entry_time_col: str = "entry_time",
    resolve_time_col: str = "resolve_time",
    embargo_calendar_days: int = 28,
) -> None:
    """Hard-assert zero train/test interval overlap and zero post-test embargo breach.

    Parameters
    ----------
    df : pd.DataFrame
        Source trade DataFrame indexed positionally ``0 .. len(df) - 1``.
    train_idx : np.ndarray | Sequence[int]
        0-based positional training indices.
    test_idx : np.ndarray | Sequence[int] | dict[Any, np.ndarray] | Sequence[np.ndarray]
        0-based positional test indices, either as a flat array, a list of per-block arrays,
        or ``dict[block_id, np.ndarray]`` (such as ``split["test_idx_by_block"]``).
    entry_time_col : str, default="entry_time"
        Trade entry timestamp column name.
    resolve_time_col : str, default="resolve_time"
        Trade resolution/exit timestamp column name.
    embargo_calendar_days : int, default=28
        Post-test embargo duration in calendar days (~20 NSE trading days).

    Raises
    ------
    AssertionError
        If train and test indices intersect, if any training interval overlaps any test
        block's ``[min(entry_time), max(resolve_time)]`` span, or if any training trade
        enters inside ``(t_end, t_end + pd.Timedelta(days=embargo_calendar_days)]``.
    """
    if int(embargo_calendar_days) < 0:
        raise ValueError(f"embargo_calendar_days must be >= 0, got {embargo_calendar_days}.")

    entry_ts, resolve_ts = _parse_trade_intervals(df, entry_time_col, resolve_time_col)
    n_rows = len(df)

    tr_arr = np.asarray(train_idx, dtype=int).ravel()
    if len(tr_arr) > 0 and np.any((tr_arr < 0) | (tr_arr >= n_rows)):
        raise IndexError(f"train_idx contains out-of-bounds index for DataFrame of length {n_rows}.")

    flat_test, test_blocks = _extract_test_blocks_for_assertion(n_rows, entry_ts, test_idx)
    if len(flat_test) > 0 and np.any((flat_test < 0) | (flat_test >= n_rows)):
        raise IndexError(f"test_idx contains out-of-bounds index for DataFrame of length {n_rows}.")

    shared = np.intersect1d(tr_arr, flat_test)
    if len(shared) > 0:
        raise AssertionError(
            f"Train and test index sets intersect on {len(shared)} row(s): sample={shared[:5].tolist()}."
        )

    if len(tr_arr) == 0 or len(test_blocks) == 0:
        return

    tr_entry = entry_ts.iloc[tr_arr].to_numpy(dtype="datetime64[ns]")
    tr_resolve = resolve_ts.iloc[tr_arr].to_numpy(dtype="datetime64[ns]")
    embargo_delta = pd.Timedelta(days=int(embargo_calendar_days)).to_timedelta64()

    for b_num, b_idx in enumerate(test_blocks):
        t_start = entry_ts.iloc[b_idx].min().to_datetime64()
        t_end = resolve_ts.iloc[b_idx].max().to_datetime64()
        t_embargo_end = t_end + embargo_delta

        overlap_mask = (tr_entry <= t_end) & (tr_resolve >= t_start)
        if bool(np.any(overlap_mask)):
            bad_pos = int(np.flatnonzero(overlap_mask)[0])
            bad_row = int(tr_arr[bad_pos])
            raise AssertionError(
                f"Fold overlap violation on test block #{b_num} [{pd.Timestamp(t_start)}, {pd.Timestamp(t_end)}]: "
                f"{int(np.sum(overlap_mask))} training row(s) overlap test span "
                f"(first offending positional row={bad_row}, "
                f"entry={pd.Timestamp(tr_entry[bad_pos])}, resolve={pd.Timestamp(tr_resolve[bad_pos])})."
            )

        embargo_mask = (tr_entry > t_end) & (tr_entry <= t_embargo_end)
        if bool(np.any(embargo_mask)):
            bad_pos = int(np.flatnonzero(embargo_mask)[0])
            bad_row = int(tr_arr[bad_pos])
            raise AssertionError(
                f"Fold embargo violation after test block #{b_num} "
                f"({pd.Timestamp(t_end)}, {pd.Timestamp(t_embargo_end)}]: "
                f"{int(np.sum(embargo_mask))} training row(s) entered inside embargo window "
                f"(first offending positional row={bad_row}, entry={pd.Timestamp(tr_entry[bad_pos])})."
            )


class PurgedEmbargoedKFold:
    """Chronological K-Fold splitter with exact interval purging and post-test calendar embargo.

    Replaces leaky shuffled inner-CV with contiguous chronological blocks purged across
    ``[min(entry_time[test]), max(resolve_time[test])]`` plus a post-block embargo of
    ``embargo_calendar_days`` (default 28 calendar days ≈ 20 NSE trading days).
    """

    assert_zero_fold_overlap = staticmethod(assert_zero_fold_overlap)

    def __init__(
        self,
        n_splits: int = 5,
        embargo_trading_days: int = 20,
        embargo_calendar_days: int = 28,
    ) -> None:
        if int(n_splits) < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}.")
        if int(embargo_trading_days) < 0:
            raise ValueError(f"embargo_trading_days must be >= 0, got {embargo_trading_days}.")
        if int(embargo_calendar_days) < 0:
            raise ValueError(f"embargo_calendar_days must be >= 0, got {embargo_calendar_days}.")

        self.n_splits: int = int(n_splits)
        self.embargo_trading_days: int = int(embargo_trading_days)
        self.embargo_calendar_days: int = int(embargo_calendar_days)

    def get_n_splits(
        self,
        X: Any = None,
        y: Any = None,
        groups: Any = None,
    ) -> int:
        """Return the number of splitting iterations in the cross-validator."""
        return self.n_splits

    def split(
        self,
        df: pd.DataFrame,
        entry_time_col: str = "entry_time",
        resolve_time_col: str = "resolve_time",
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Generate ``n_splits`` purged and embargoed ``(train_idx, test_idx)`` positional index pairs.

        Parameters
        ----------
        df : pd.DataFrame
            Trade DataFrame containing ``entry_time_col`` and ``resolve_time_col``.
        entry_time_col : str, default="entry_time"
            Entry timestamp column name.
        resolve_time_col : str, default="resolve_time"
            Resolution timestamp column name.

        Returns
        -------
        list[tuple[np.ndarray, np.ndarray]]
            List of ``(train_idx, test_idx)`` tuples containing 0-based positional indices into ``df``.
        """
        entry_ts, resolve_ts = _parse_trade_intervals(df, entry_time_col, resolve_time_col)
        if len(df) < self.n_splits:
            raise ValueError(
                f"Cannot split DataFrame of length {len(df)} into n_splits={self.n_splits} blocks."
            )

        order = _chronological_order(entry_ts)
        blocks = [blk.astype(int) for blk in np.array_split(order, self.n_splits)]

        entry_arr = entry_ts.to_numpy(dtype="datetime64[ns]")
        resolve_arr = resolve_ts.to_numpy(dtype="datetime64[ns]")
        embargo_delta = pd.Timedelta(days=self.embargo_calendar_days).to_timedelta64()

        splits: list[tuple[np.ndarray, np.ndarray]] = []
        for b_id, test_idx in enumerate(blocks):
            t_start = entry_arr[test_idx].min()
            t_end = resolve_arr[test_idx].max()
            t_embargo_end = t_end + embargo_delta

            cand_train = np.concatenate(
                [blocks[j] for j in range(self.n_splits) if j != b_id]
            ).astype(int)
            tr_entry = entry_arr[cand_train]
            tr_resolve = resolve_arr[cand_train]

            purge_mask = (tr_entry <= t_end) & (tr_resolve >= t_start)
            embargo_mask = (tr_entry > t_end) & (tr_entry <= t_embargo_end)
            train_idx = cand_train[~(purge_mask | embargo_mask)].astype(int)

            assert_zero_fold_overlap(
                df,
                train_idx=train_idx,
                test_idx={b_id: test_idx},
                entry_time_col=entry_time_col,
                resolve_time_col=resolve_time_col,
                embargo_calendar_days=self.embargo_calendar_days,
            )
            splits.append((train_idx, test_idx.copy()))

        return splits


# ---------------------------------------------------------------------------
# 2. Combinatorial Purged Cross-Validation (CPCV)
# ---------------------------------------------------------------------------

def _normalize_split_predictions_by_block(
    split_predictions_by_block: dict[Any, Any],
    all_combos: list[tuple[int, ...]],
) -> dict[tuple[int, tuple[int, ...]], Any]:
    """Normalize block prediction keys to canonical ``(block_id, test_blocks_tuple)``."""
    if not isinstance(split_predictions_by_block, dict) or len(split_predictions_by_block) == 0:
        raise ValueError("split_predictions_by_block must be a non-empty dictionary.")

    combo_by_id: dict[int, tuple[int, ...]] = {sid: c for sid, c in enumerate(all_combos)}
    combo_set: set[tuple[int, ...]] = set(all_combos)
    normalized: dict[tuple[int, tuple[int, ...]], Any] = {}

    for raw_key, raw_val in split_predictions_by_block.items():
        # Nested dict form: key is test_blocks or (split_id, test_blocks), value is {block_id: pred}
        if isinstance(raw_val, dict):
            if (
                isinstance(raw_key, tuple)
                and len(raw_key) == 2
                and isinstance(raw_key[0], (int, np.integer))
                and isinstance(raw_key[1], (tuple, list))
            ):
                combo = tuple(sorted(int(x) for x in raw_key[1]))
            elif isinstance(raw_key, (tuple, list)):
                combo = tuple(sorted(int(x) for x in raw_key))
            elif isinstance(raw_key, (int, np.integer)) and int(raw_key) in combo_by_id:
                combo = combo_by_id[int(raw_key)]
            else:
                raise ValueError(f"Unrecognized nested split key in split_predictions_by_block: {raw_key!r}")
            if combo not in combo_set:
                raise ValueError(f"Invalid test_blocks combination {combo!r} for configured (n_groups, k_test_groups).")
            for blk_k, blk_pred in raw_val.items():
                g = int(blk_k)
                if g not in combo:
                    raise ValueError(f"Block {g} is not a member of test_blocks {combo}.")
                normalized[(g, combo)] = blk_pred
            continue

        if not (isinstance(raw_key, tuple) and len(raw_key) == 2):
            raise ValueError(
                f"Expected tuple key (block_id, test_blocks) in split_predictions_by_block, got {raw_key!r}."
            )

        k0, k1 = raw_key
        # Canonical form: (block_id, (b0, b1, ...))
        if isinstance(k0, (int, np.integer)) and isinstance(k1, (tuple, list)):
            g = int(k0)
            combo = tuple(sorted(int(x) for x in k1))
        # Reversed tuple form: ((b0, b1, ...), block_id)
        elif isinstance(k0, (tuple, list)) and isinstance(k1, (int, np.integer)):
            combo = tuple(sorted(int(x) for x in k0))
            g = int(k1)
        # (split_id, block_id) form
        elif isinstance(k0, (int, np.integer)) and isinstance(k1, (int, np.integer)):
            sid = int(k0)
            if sid not in combo_by_id:
                raise ValueError(f"split_id {sid} out of range 0..{len(all_combos) - 1}.")
            combo = combo_by_id[sid]
            g = int(k1)
        else:
            raise ValueError(
                f"Unrecognized key structure {raw_key!r}; expected (block_id, test_blocks)."
            )

        if combo not in combo_set:
            raise ValueError(f"Invalid test_blocks combination {combo!r} for configured (n_groups, k_test_groups).")
        if g not in combo:
            raise ValueError(f"Block {g} is not contained in split test_blocks {combo}.")
        normalized[(g, combo)] = raw_val

    return normalized


def _reconstruct_cpcv_paths(
    split_predictions_by_block: dict[tuple[int, tuple[int, ...]], pd.Series | np.ndarray],
    n_groups: int = 10,
    k_test_groups: int = 2,
) -> list[dict[str, Any]]:
    """Reconstruct ``phi = C(N - 1, k - 1)`` complete stitched OOS paths from CPCV block predictions.

    Parameters
    ----------
    split_predictions_by_block : dict[tuple[int, tuple[int, ...]], pd.Series | np.ndarray]
        Mapping ``(block_id, test_blocks) -> predictions`` for every ``test_blocks`` combination
        and every ``block_id in test_blocks`` (e.g. ``90`` entries for ``N=10, k=2``).
    n_groups : int, default=10
        Total number of chronological groups ``N``.
    k_test_groups : int, default=2
        Number of test groups ``k`` per split.

    Returns
    -------
    list[dict[str, Any]]
        List of ``phi`` path dictionaries, each containing ``path_id``, ``block_to_split``,
        ``values`` (ordered ``block 0 .. N-1``), and ``concatenated`` (when all values are
        NumPy arrays or pandas Series).
    """
    ng = int(n_groups)
    kt = int(k_test_groups)
    if ng < 2:
        raise ValueError(f"n_groups must be >= 2, got {ng}.")
    if kt < 1 or kt >= ng:
        raise ValueError(f"k_test_groups must satisfy 1 <= k < n_groups ({ng}), got {kt}.")

    all_combos = list(itertools.combinations(range(ng), kt))
    phi = math.comb(ng - 1, kt - 1)
    expected_entries = len(all_combos) * kt
    if phi * ng != expected_entries:
        raise AssertionError(f"Combinatorial identity failed: phi*N={phi * ng} != {expected_entries}.")

    preds_map = _normalize_split_predictions_by_block(split_predictions_by_block, all_combos)

    missing = [
        (g, combo)
        for combo in all_combos
        for g in combo
        if (g, combo) not in preds_map
    ]
    if missing:
        raise ValueError(
            f"Missing {len(missing)} block prediction(s) in split_predictions_by_block; "
            f"first missing={missing[:5]!r}."
        )

    path_block_to_split: list[dict[int, tuple[int, ...]]] = [{} for _ in range(phi)]
    for g in range(ng):
        splits_with_g = [combo for combo in all_combos if g in combo]
        if len(splits_with_g) != phi:
            raise AssertionError(f"Expected {phi} splits containing block {g}, got {len(splits_with_g)}.")
        for p_id, combo in enumerate(splits_with_g):
            if g in path_block_to_split[p_id]:
                raise AssertionError(f"Duplicate block {g} assigned to path {p_id}.")
            path_block_to_split[p_id][g] = combo

    expected_block_set = set(range(ng))
    used_pairs: set[tuple[int, tuple[int, ...]]] = set()
    paths: list[dict[str, Any]] = []

    for p_id in range(phi):
        b2s_raw = path_block_to_split[p_id]
        if len(b2s_raw) != ng or set(b2s_raw.keys()) != expected_block_set:
            raise AssertionError(
                f"Path {p_id} does not contain every block 0..{ng - 1} exactly once: keys={sorted(b2s_raw.keys())}."
            )
        block_to_split = {g: b2s_raw[g] for g in range(ng)}
        values: list[Any] = []
        for g in range(ng):
            pair = (g, block_to_split[g])
            if pair in used_pairs:
                raise AssertionError(f"Block-split pair {pair} reused across multiple OOS paths.")
            used_pairs.add(pair)
            values.append(preds_map[pair])

        rec: dict[str, Any] = {
            "path_id": int(p_id),
            "block_to_split": block_to_split,
            "values": values,
        }
        if len(values) > 0 and all(isinstance(v, (pd.Series, np.ndarray)) for v in values):
            if all(isinstance(v, pd.Series) for v in values):
                rec["concatenated"] = pd.concat(values, axis=0)
            elif all(isinstance(v, np.ndarray) for v in values):
                rec["concatenated"] = np.concatenate(values, axis=0)
            else:
                rec["concatenated"] = np.concatenate([np.asarray(v) for v in values], axis=0)
        paths.append(rec)

    if len(used_pairs) != expected_entries:
        raise AssertionError(
            f"Expected {expected_entries} distinct (block, split) assignments across {phi} paths, "
            f"got {len(used_pairs)}."
        )
    return paths


class _ReconstructPathsDescriptor:
    """Descriptor allowing ``reconstruct_paths`` to be called on either an instance or the class."""

    def __get__(
        self,
        instance: CombinatorialPurgedCV | None,
        owner: type[CombinatorialPurgedCV],
    ) -> Callable[..., list[dict[str, Any]]]:
        if instance is None:
            return _reconstruct_cpcv_paths

        def _bound_reconstruct_paths(
            split_predictions_by_block: dict[tuple[int, tuple[int, ...]], pd.Series | np.ndarray],
            n_groups: int | None = None,
            k_test_groups: int | None = None,
        ) -> list[dict[str, Any]]:
            ng = instance.n_groups if n_groups is None else int(n_groups)
            kt = instance.k_test_groups if k_test_groups is None else int(k_test_groups)
            return _reconstruct_cpcv_paths(
                split_predictions_by_block=split_predictions_by_block,
                n_groups=ng,
                k_test_groups=kt,
            )

        _bound_reconstruct_paths.__doc__ = _reconstruct_cpcv_paths.__doc__
        return _bound_reconstruct_paths


class CombinatorialPurgedCV:
    """Combinatorial Purged Cross-Validation ``CPCV(N, k)`` (Bailey et al. 2017; Lopez de Prado 2018).

    For default ``(n_groups=10, k_test_groups=2)``:
      - Generates ``C(10, 2) = 45`` purged-and-embargoed train/test splits.
      - Reconstructs ``phi(10, 2) = (2 / 10) * 45 = 9`` complete stitched out-of-sample paths,
        each covering every chronological block ``0 .. 9`` exactly once.
    """

    reconstruct_paths = _ReconstructPathsDescriptor()

    def __init__(
        self,
        n_groups: int = 10,
        k_test_groups: int = 2,
        embargo_calendar_days: int = 28,
    ) -> None:
        if int(n_groups) < 2:
            raise ValueError(f"n_groups must be >= 2, got {n_groups}.")
        if int(k_test_groups) < 1 or int(k_test_groups) >= int(n_groups):
            raise ValueError(
                f"k_test_groups must satisfy 1 <= k < n_groups ({n_groups}), got {k_test_groups}."
            )
        if int(embargo_calendar_days) < 0:
            raise ValueError(f"embargo_calendar_days must be >= 0, got {embargo_calendar_days}.")

        self.n_groups: int = int(n_groups)
        self.k_test_groups: int = int(k_test_groups)
        self.embargo_calendar_days: int = int(embargo_calendar_days)

    @property
    def n_splits(self) -> int:
        """Total number of combinatorial splits ``C(n_groups, k_test_groups)``."""
        return math.comb(self.n_groups, self.k_test_groups)

    @property
    def n_paths(self) -> int:
        """Number of complete stitched OOS paths ``phi = C(n_groups - 1, k_test_groups - 1)``."""
        return math.comb(self.n_groups - 1, self.k_test_groups - 1)

    def get_blocks(
        self,
        df: pd.DataFrame,
        entry_time_col: str = "entry_time",
    ) -> list[np.ndarray]:
        """Partition ``df`` chronologically by ``entry_time_col`` into ``n_groups`` contiguous blocks."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pd.DataFrame, got {type(df).__name__}.")
        if entry_time_col not in df.columns:
            raise ValueError(f"Missing required entry_time_col {entry_time_col!r} in DataFrame.")
        if len(df) < self.n_groups:
            raise ValueError(
                f"Cannot partition DataFrame of length {len(df)} into n_groups={self.n_groups} blocks."
            )

        entry_ts = _normalize_timestamp_series(df[entry_time_col], entry_time_col)
        order = _chronological_order(entry_ts)
        return [blk.astype(int) for blk in np.array_split(order, self.n_groups)]

    def split(
        self,
        df: pd.DataFrame,
        entry_time_col: str = "entry_time",
        resolve_time_col: str = "resolve_time",
    ) -> list[dict[str, Any]]:
        """Generate all ``C(n_groups, k_test_groups)`` purged and embargoed CPCV splits.

        Every candidate training row is purged against the ``[min(entry), max(resolve)]`` span
        and post-block ``embargo_calendar_days`` embargo of EVERY test block ``g in test_blocks``.
        """
        entry_ts, resolve_ts = _parse_trade_intervals(df, entry_time_col, resolve_time_col)
        if len(df) < self.n_groups:
            raise ValueError(
                f"Cannot split DataFrame of length {len(df)} into n_groups={self.n_groups} blocks."
            )

        blocks = self.get_blocks(df, entry_time_col=entry_time_col)
        entry_arr = entry_ts.to_numpy(dtype="datetime64[ns]")
        resolve_arr = resolve_ts.to_numpy(dtype="datetime64[ns]")
        embargo_delta = pd.Timedelta(days=self.embargo_calendar_days).to_timedelta64()

        block_spans: dict[int, tuple[np.datetime64, np.datetime64]] = {
            g: (entry_arr[blocks[g]].min(), resolve_arr[blocks[g]].max())
            for g in range(self.n_groups)
        }

        splits: list[dict[str, Any]] = []
        for split_id, test_blocks in enumerate(
            itertools.combinations(range(self.n_groups), self.k_test_groups)
        ):
            tb_tuple = tuple(int(g) for g in test_blocks)
            tb_set = set(tb_tuple)

            test_idx_by_block = {g: blocks[g].copy() for g in tb_tuple}
            test_idx = np.concatenate([blocks[g] for g in tb_tuple]).astype(int)

            cand_train = np.concatenate(
                [blocks[g] for g in range(self.n_groups) if g not in tb_set]
            ).astype(int)
            tr_entry = entry_arr[cand_train]
            tr_resolve = resolve_arr[cand_train]

            drop_mask = np.zeros(len(cand_train), dtype=bool)
            for g in tb_tuple:
                t_start, t_end = block_spans[g]
                t_embargo_end = t_end + embargo_delta
                purge_g = (tr_entry <= t_end) & (tr_resolve >= t_start)
                embargo_g = (tr_entry > t_end) & (tr_entry <= t_embargo_end)
                drop_mask |= purge_g | embargo_g

            train_idx = cand_train[~drop_mask].astype(int)
            assert_zero_fold_overlap(
                df,
                train_idx=train_idx,
                test_idx=test_idx_by_block,
                entry_time_col=entry_time_col,
                resolve_time_col=resolve_time_col,
                embargo_calendar_days=self.embargo_calendar_days,
            )

            splits.append(
                {
                    "split_id": int(split_id),
                    "test_blocks": tb_tuple,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                    "test_idx_by_block": test_idx_by_block,
                }
            )

        return splits


# ---------------------------------------------------------------------------
# 3. Bailey et al. (2017) CSCV Probability of Backtest Overfitting (PBO)
# ---------------------------------------------------------------------------

def _score_cscv_partition(sub_matrix: np.ndarray, metric: str) -> np.ndarray:
    """Compute column-wise IS or OOS trial performance across ``sub_matrix`` rows."""
    if metric == "mean":
        return np.mean(sub_matrix, axis=0)
    if metric == "sharpe":
        if sub_matrix.shape[0] < 2:
            return np.zeros(sub_matrix.shape[1], dtype=float)
        mu = np.mean(sub_matrix, axis=0)
        sd = np.std(sub_matrix, axis=0, ddof=1)
        safe_sd = np.where(sd > 1e-12, sd, 1.0)
        return np.where(sd > 1e-12, mu / safe_sd, 0.0)
    raise ValueError(f"Unsupported CSCV metric {metric!r}; expected 'sharpe' or 'mean'.")


def compute_cscv_pbo(
    perf_matrix: np.ndarray,
    metric: str = "sharpe",
    n_subsets: int = 10,
) -> dict[str, Any]:
    """Compute Bailey et al. (2017) Combinatorially Symmetric Cross-Validation PBO.

    Parameters
    ----------
    perf_matrix : np.ndarray
        2D array ``M`` of shape ``(T_blocks, N_trials)`` containing block/period performance
        for ``N_trials >= 2`` candidate configurations.
    metric : str, default="sharpe"
        Performance aggregation metric across subsets: ``"sharpe"`` (``mean / std``, ``0`` when
        ``std <= 1e-12``) or ``"mean"`` (mean across blocks).
    n_subsets : int, default=10
        Even number ``S`` of chronological subsets. If ``M.shape[0] < n_subsets`` under default
        ``n_subsets=10`` and ``M.shape[0]`` is an even integer ``>= 2``, uses ``S = M.shape[0]``
        rows directly; otherwise validates and partitions ``M`` into ``S`` contiguous blocks.

    Returns
    -------
    dict[str, Any]
        ``{"pbo": float, "n_combinations": int, "median_oos_rank": float, "logits": list[float]}``.
    """
    metric_norm = str(metric).strip().lower()
    if metric_norm not in ("sharpe", "mean"):
        raise ValueError(f"metric must be 'sharpe' or 'mean', got {metric!r}.")

    M = np.asarray(perf_matrix, dtype=float)
    if M.ndim != 2:
        raise ValueError(f"perf_matrix must be 2D (T_blocks, N_trials), got shape={M.shape}.")
    if not np.all(np.isfinite(M)):
        raise ValueError("perf_matrix contains NaN or infinite values.")

    t_rows, n_trials = M.shape
    if n_trials < 2:
        raise ValueError(f"perf_matrix must have at least 2 trial columns (N_trials >= 2), got {n_trials}.")

    s_req = int(n_subsets)
    if s_req < 2 or (s_req % 2) != 0:
        raise ValueError(f"n_subsets must be an even integer >= 2, got {n_subsets}.")

    if t_rows == s_req:
        s_eff = s_req
        subsets = [M[i : i + 1, :] for i in range(s_eff)]
    elif t_rows > s_req:
        s_eff = s_req
        subsets = [np.asarray(chunk, dtype=float) for chunk in np.array_split(M, s_eff, axis=0)]
    else:
        # t_rows < s_req: allow automatic row-level fallback only if caller left default n_subsets=10
        # and M already has an even number of pre-aggregated block rows >= 2 (e.g. 8 pre-2024 years).
        if s_req == 10 and t_rows >= 2 and (t_rows % 2) == 0:
            s_eff = t_rows
            subsets = [M[i : i + 1, :] for i in range(s_eff)]
        else:
            raise ValueError(
                f"perf_matrix has T_blocks={t_rows} rows, which cannot be partitioned into "
                f"n_subsets={s_req} even subsets."
            )

    if metric_norm == "sharpe" and s_eff < 4 and all(sub.shape[0] == 1 for sub in subsets):
        raise ValueError(
            f"metric='sharpe' requires at least 2 observations per half-split (got S={s_eff} single-row subsets)."
        )

    half = s_eff // 2
    total_comb = math.comb(s_eff, half)

    if s_eff <= 16:
        is_partitions: list[tuple[int, ...]] = list(itertools.combinations(range(s_eff), half))
    else:
        target_k = min(1000, total_comb)
        rng = np.random.default_rng(23)
        sampled_set: set[tuple[int, ...]] = set()
        all_idx = np.arange(s_eff, dtype=int)
        while len(sampled_set) < target_k:
            pick = tuple(sorted(int(x) for x in rng.choice(all_idx, size=half, replace=False)))
            sampled_set.add(pick)
        is_partitions = sorted(sampled_set)

    single_row_fast = all(sub.shape[0] == 1 for sub in subsets)
    all_s_set = list(range(s_eff))

    w_bars: list[float] = []
    logits: list[float] = []

    for is_idx in is_partitions:
        is_set = set(is_idx)
        oos_idx = [s for s in all_s_set if s not in is_set]

        if single_row_fast:
            m_is = M[list(is_idx), :]
            m_oos = M[oos_idx, :]
        else:
            m_is = np.vstack([subsets[s] for s in is_idx])
            m_oos = np.vstack([subsets[s] for s in oos_idx])

        r_is = _score_cscv_partition(m_is, metric_norm)
        r_oos = _score_cscv_partition(m_oos, metric_norm)

        n_star = int(np.argmax(r_is))
        oos_ranks = rankdata(r_oos, method="average")
        w_bar = float(oos_ranks[n_star]) / float(n_trials + 1)
        w_bar_clipped = float(np.clip(w_bar, 1e-12, 1.0 - 1e-12))
        lam = math.log(w_bar_clipped / (1.0 - w_bar_clipped))

        w_bars.append(w_bar)
        logits.append(float(lam))

    logits_arr = np.asarray(logits, dtype=float)
    w_bars_arr = np.asarray(w_bars, dtype=float)

    return {
        "pbo": float(np.mean(logits_arr <= 0.0)),
        "n_combinations": int(len(logits_arr)),
        "median_oos_rank": float(np.median(w_bars_arr)),
        "logits": [float(x) for x in logits_arr.tolist()],
    }


# ---------------------------------------------------------------------------
# 4. TrialLedger & Honest Deflated Sharpe Ratio (DSR)
# ---------------------------------------------------------------------------

def _sanitize_json_value(val: Any) -> Any:
    """Convert NumPy scalars/containers into JSON-safe Python primitives."""
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, np.ndarray)):
        seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
        return [_sanitize_json_value(x) for x in seq]
    return str(val)


class TrialLedger:
    """Persistent trial accounting ledger enforcing the ``max_trials_budget`` multiple-testing cap."""

    def __init__(
        self,
        max_trials_budget: int = 35,
        strict: bool = False,
        trials: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        if int(max_trials_budget) < 1:
            raise ValueError(f"max_trials_budget must be >= 1, got {max_trials_budget}.")
        self.max_trials_budget: int = int(max_trials_budget)
        self.strict: bool = bool(strict)
        self.trials: list[dict[str, Any]] = [dict(t) for t in trials] if trials is not None else []

    @property
    def count(self) -> int:
        """Total number of recorded strategy/policy trials."""
        return len(self.trials)

    def __len__(self) -> int:
        return len(self.trials)

    def record(
        self,
        name: str,
        phase: str,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a counted strategy/policy trial, warning or raising if exceeding ``max_trials_budget``."""
        name_clean = str(name).strip()
        phase_clean = str(phase).strip()
        if not name_clean:
            raise ValueError("Trial name must be a non-empty string.")
        if not phase_clean:
            raise ValueError("Trial phase must be a non-empty string.")

        next_id = len(self.trials) + 1
        if next_id > self.max_trials_budget:
            msg = (
                f"TrialLedger budget exceeded: trial #{next_id} ({name_clean!r}, phase={phase_clean!r}) "
                f"exceeds max_trials_budget={self.max_trials_budget}."
            )
            if self.strict:
                raise RuntimeError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        entry: dict[str, Any] = {
            "trial_id": int(next_id),
            "name": name_clean,
            "phase": phase_clean,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "metrics": _sanitize_json_value(metrics) if metrics is not None else {},
        }
        self.trials.append(entry)
        return dict(entry)

    def to_dict(self) -> dict[str, Any]:
        """Serialize ledger state to a JSON-compatible dictionary."""
        return {
            "max_trials_budget": int(self.max_trials_budget),
            "strict": bool(self.strict),
            "count": int(self.count),
            "budget_exceeded": bool(self.count > self.max_trials_budget),
            "trials": list(self.trials),
        }

    def to_json(self, path: str | Path) -> Path:
        """Persist ledger state to ``path`` as formatted UTF-8 JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def from_json(cls, path: str | Path, strict: bool | None = None) -> TrialLedger:
        """Load a ``TrialLedger`` from a JSON file written by ``to_json``."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        budget = int(payload.get("max_trials_budget", 35))
        use_strict = bool(payload.get("strict", False)) if strict is None else bool(strict)
        trials = payload.get("trials", [])
        if not isinstance(trials, list):
            raise ValueError(f"Invalid 'trials' field in {in_path}: expected list.")
        return cls(max_trials_budget=budget, strict=use_strict, trials=trials)


def compute_honest_dsr(
    returns: np.ndarray,
    n_trials: int,
    max_trials_budget: int = 35,
    trial_sr_std: float | None = None,
) -> dict[str, Any]:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio with trial-budget auditing.

    Wraps ``quant_ml_utils.compute_deflated_sharpe(returns, n_trials=..., trial_sr_std=...)``
    and warns if ``n_trials > max_trials_budget``.
    """
    if int(n_trials) < 1:
        raise ValueError(f"n_trials must be >= 1 for honest DSR accounting, got {n_trials}.")
    if int(max_trials_budget) < 1:
        raise ValueError(f"max_trials_budget must be >= 1, got {max_trials_budget}.")

    m_trials = int(n_trials)
    budget = int(max_trials_budget)
    budget_exceeded = m_trials > budget
    if budget_exceeded:
        warnings.warn(
            f"compute_honest_dsr: n_trials={m_trials} exceeds max_trials_budget={budget}.",
            UserWarning,
            stacklevel=2,
        )

    base = compute_deflated_sharpe(
        np.asarray(returns, dtype=float),
        n_trials=m_trials,
        trial_sr_std=trial_sr_std,
    )
    return {
        **base,
        "max_trials_budget": budget,
        "budget_exceeded": bool(budget_exceeded),
    }


# ---------------------------------------------------------------------------
# 5. Kish / ICC Sample Uniqueness & Cost-Clean Return-Attributed Weights
# ---------------------------------------------------------------------------

def _estimate_exact_overlap_pair_correlation(
    s_idx: np.ndarray,
    e_idx: np.ndarray,
    r_clean: np.ndarray,
    rho_fallback: float,
) -> tuple[float, int]:
    """Compute exact symmetric pairwise Pearson correlation across all overlapping trade pairs.

    Uses ``O(N log N)`` interval endpoint sorting, binary search, and prefix-sum algebra to
    evaluate 100% of overlapping pairs ``(i < j : max(s_i, s_j) <= min(e_i, e_j))`` without
    materializing ``O(N^2)`` pair lists.
    """
    n = len(r_clean)
    if n < 2:
        return float(rho_fallback), 0

    # Sort stably by start date index so overlap iff s_sorted[j] <= e_sorted[i] for j > i
    order = np.argsort(s_idx, kind="mergesort")
    s_sorted = s_idx[order]
    e_sorted = e_idx[order]
    r_sorted = r_clean[order]

    right_end = np.searchsorted(s_sorted, e_sorted, side="right")
    idx_arr = np.arange(n, dtype=np.int64)
    left_counts = np.maximum(0, right_end - (idx_arr + 1))
    n_pairs = int(np.sum(left_counts))

    if n_pairs < 30:
        return float(rho_fallback), n_pairs

    # Compute right-endpoint degree via difference array over [i + 1, right_end[i])
    deg_diff = np.zeros(n + 1, dtype=np.int64)
    active = left_counts > 0
    np.add.at(deg_diff, idx_arr[active] + 1, 1)
    np.add.at(deg_diff, right_end[active], -1)
    right_counts = np.cumsum(deg_diff[:-1])
    total_deg = (left_counts + right_counts).astype(float)

    pref_r = np.concatenate([[0.0], np.cumsum(r_sorted)])
    pair_r_sums = pref_r[right_end] - pref_r[idx_arr + 1]
    sum_ij = float(np.sum(r_sorted[active] * pair_r_sums[active]))

    two_p = 2.0 * float(n_pairs)
    mu_pair = float(np.sum(total_deg * r_sorted)) / two_p
    var_pair = float(np.sum(total_deg * ((r_sorted - mu_pair) ** 2))) / two_p

    if not math.isfinite(var_pair) or var_pair <= 1e-12:
        return float(rho_fallback), n_pairs

    cov_pair = (sum_ij / float(n_pairs)) - (mu_pair ** 2)
    if not math.isfinite(cov_pair):
        return float(rho_fallback), n_pairs

    rho_est = float(np.clip(cov_pair / var_pair, 0.0, 0.85))
    return rho_est, n_pairs


def compute_icc_uniqueness_weights(
    df_train: pd.DataFrame,
    r_clean_col: str,
    entry_time_col: str = "entry_time",
    resolve_time_col: str = "resolve_time",
    eval_start: Any | None = None,
    rho_fallback: float = 0.17,
    r_floor: float = 0.25,
    r_cap: float = 2.50,
) -> dict[str, Any]:
    """Compute fold-local Kish/ICC uniqueness and ``|r_clean|`` return-attributed sample weights.

    Hard Anti-Leakage Checks
    ------------------------
    1. Rejects variable-friction ``25 bps`` return columns (``"25bps"`` or ``"r25"`` in
       ``r_clean_col.lower()``) to prevent mechanical ``daily_atr_pct`` cost tie-break leakage.
    2. When ``eval_start`` is provided, asserts ``max(resolve_time) < pd.to_datetime(eval_start)``
       so evaluation-period concurrency or outcomes never leak into training weights.
    """
    col_lower = str(r_clean_col).strip().lower()
    if "25bps" in col_lower or "25_bps" in col_lower or "r25" in col_lower:
        raise ValueError(
            f"Anti-leakage violation: r_clean_col={r_clean_col!r} appears to use variable 25bps friction. "
            "Use a fixed-cost (e.g. 'r10_wide', 'net_r_010r') or gross R column."
        )

    entry_ts, resolve_ts = _parse_trade_intervals(df_train, entry_time_col, resolve_time_col)
    if r_clean_col not in df_train.columns:
        raise ValueError(f"Missing required r_clean_col {r_clean_col!r} in df_train.")
    if float(r_floor) < 0.0 or float(r_cap) < 0.0:
        raise ValueError(f"r_floor ({r_floor}) and r_cap ({r_cap}) must be non-negative.")

    if eval_start is not None:
        eval_ts = pd.to_datetime(eval_start, errors="coerce")
        if pd.isna(eval_ts):
            raise ValueError(f"Invalid eval_start timestamp: {eval_start!r}.")
        if getattr(eval_ts, "tzinfo", None) is not None:
            eval_ts = eval_ts.tz_convert("UTC").tz_localize(None)
        max_resolve = resolve_ts.max()
        if not (max_resolve < eval_ts):
            raise ValueError(
                f"Anti-leakage violation: df_train max({resolve_time_col})={max_resolve} "
                f"is not strictly < eval_start={eval_ts}."
            )

    r_clean = pd.to_numeric(df_train[r_clean_col], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(r_clean)):
        bad_cnt = int(np.sum(~np.isfinite(r_clean)))
        raise ValueError(
            f"Column {r_clean_col!r} contains {bad_cnt} non-finite (NaN/inf) value(s) in df_train."
        )

    n_rows = len(df_train)
    entry_dates = entry_ts.dt.normalize()
    resolve_dates = resolve_ts.dt.normalize()

    min_date = entry_dates.min()
    max_date = resolve_dates.max()
    bdate_grid = pd.bdate_range(start=min_date, end=max_date)
    trading_calendar = (
        bdate_grid
        .union(pd.DatetimeIndex(entry_dates))
        .union(pd.DatetimeIndex(resolve_dates))
        .sort_values()
    )
    cal_arr = trading_calendar.to_numpy(dtype="datetime64[ns]")
    n_days = len(cal_arr)

    entry_d_arr = entry_dates.to_numpy(dtype="datetime64[ns]")
    resolve_d_arr = resolve_dates.to_numpy(dtype="datetime64[ns]")
    s_idx = np.searchsorted(cal_arr, entry_d_arr, side="left")
    e_idx = np.searchsorted(cal_arr, resolve_d_arr, side="right") - 1

    # Exact daily active trade concurrency c_t via difference array
    c_diff = np.zeros(n_days + 1, dtype=np.int64)
    np.add.at(c_diff, s_idx, 1)
    np.add.at(c_diff, e_idx + 1, -1)
    c_t = np.cumsum(c_diff[:-1]).astype(float)

    active_days = c_t > 0.0
    mean_concurrency = float(np.mean(c_t[active_days])) if np.any(active_days) else 0.0
    max_concurrency = int(round(float(np.max(c_t[active_days])))) if np.any(active_days) else 0

    rho_fb = float(np.clip(rho_fallback, 0.0, 0.85))
    rho_tr, n_overlap_pairs = _estimate_exact_overlap_pair_correlation(
        s_idx=s_idx,
        e_idx=e_idx,
        r_clean=r_clean,
        rho_fallback=rho_fb,
    )

    c_safe = np.maximum(c_t, 1.0)
    inv_ldp_day = np.where(active_days, 1.0 / c_safe, 0.0)
    inv_icc_day = np.where(active_days, 1.0 / (1.0 + rho_tr * (c_safe - 1.0)), 0.0)

    pref_ldp = np.concatenate([[0.0], np.cumsum(inv_ldp_day)])
    pref_icc = np.concatenate([[0.0], np.cumsum(inv_icc_day)])
    span_len = (e_idx - s_idx + 1).astype(float)

    u_ldp = (pref_ldp[e_idx + 1] - pref_ldp[s_idx]) / span_len
    u_icc = (pref_icc[e_idx + 1] - pref_icc[s_idx]) / span_len

    payoff_mag = float(r_floor) + np.minimum(np.abs(r_clean), float(r_cap))
    w_raw = u_icc * payoff_mag
    w_sum = float(np.sum(w_raw))
    if w_sum <= 1e-12:
        sample_weight = np.ones(n_rows, dtype=float)
    else:
        sample_weight = (float(n_rows) * w_raw / w_sum).astype(float)

    u_icc_sq_sum = float(np.sum(u_icc ** 2))
    u_ldp_sq_sum = float(np.sum(u_ldp ** 2))
    n_eff_icc = float((float(np.sum(u_icc)) ** 2) / u_icc_sq_sum) if u_icc_sq_sum > 1e-12 else 0.0
    n_eff_ldp = float((float(np.sum(u_ldp)) ** 2) / u_ldp_sq_sum) if u_ldp_sq_sum > 1e-12 else 0.0
    recommended_subsample = float(np.clip(float(np.mean(u_icc)), 0.35, 0.70))

    return {
        "u_icc": np.asarray(u_icc, dtype=float),
        "u_ldp": np.asarray(u_ldp, dtype=float),
        "sample_weight": np.asarray(sample_weight, dtype=float),
        "rho_tr": float(rho_tr),
        "n_overlap_pairs": int(n_overlap_pairs),
        "mean_concurrency": float(mean_concurrency),
        "max_concurrency": int(max_concurrency),
        "n_eff_icc": float(n_eff_icc),
        "n_eff_ldp": float(n_eff_ldp),
        "recommended_subsample": float(recommended_subsample),
    }


# ---------------------------------------------------------------------------
# 6. Mandatory Standardized ML & Trading Scorecard
# ---------------------------------------------------------------------------

def compute_full_ml_scorecard(
    y_true: Sequence[int | float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    thr: float = 0.5,
    net_r_25bps: Sequence[float] | np.ndarray | None = None,
    net_r_010r: Sequence[float] | np.ndarray | None = None,
    entry_time: Sequence[Any] | pd.Series | np.ndarray | None = None,
    resolve_time: Sequence[Any] | pd.Series | np.ndarray | None = None,
    years: Sequence[int] | pd.Series | np.ndarray | None = None,
    pbo: float | None = None,
    n_trials: int = 1,
) -> dict[str, Any]:
    """Compute the full standardized ML classification, calibration, and trading scorecard.

    Parameters
    ----------
    y_true : array-like of {0, 1}
        Ground-truth binary labels.
    y_prob : array-like of float in [0, 1]
        Predicted positive-class probabilities.
    thr : float, default=0.5
        Decision threshold ``y_prob >= thr`` for binary classification and trade selection.
    net_r_25bps : array-like of float, optional
        Realized per-trade Net-R under 25 bps NSE delivery cost.
    net_r_010r : array-like of float, optional
        Realized per-trade Net-R under fixed ``0.10R`` stress cost.
    entry_time : array-like, optional
        Trade entry timestamps (used for chronological drawdown ordering, year inference,
        and Max-8 capped concurrency simulation).
    resolve_time : array-like, optional
        Trade exit timestamps (paired with ``entry_time`` for Max-8 capped concurrency stats).
    years : array-like of int, optional
        Calendar year per trade for ``pos_years / total_years`` consistency check.
    pbo : float, optional
        Precomputed CSCV Probability of Backtest Overfitting in ``[0, 1]``.
    n_trials : int, default=1
        Counted strategy/policy trials for Deflated Sharpe Ratio accounting.
    """
    yt_raw = np.asarray(y_true, dtype=float).ravel()
    yp_raw = np.asarray(y_prob, dtype=float).ravel()
    if len(yt_raw) != len(yp_raw):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(yt_raw)} != len(y_prob)={len(yp_raw)}."
        )

    ok = np.isfinite(yt_raw) & np.isfinite(yp_raw)
    n = int(np.sum(ok))
    if n == 0:
        raise ValueError("y_true and y_prob contain 0 valid finite observation pairs.")

    yt_vals = yt_raw[ok]
    if not np.all((yt_vals == 0.0) | (yt_vals == 1.0)):
        raise ValueError("y_true must contain binary {0, 1} labels.")

    yt = yt_vals.astype(int)
    yp = np.clip(yp_raw[ok], 0.0, 1.0)
    yp_clip = np.clip(yp, 1e-6, 1.0 - 1e-6)
    thr_f = float(thr)
    y_hat = (yp >= thr_f).astype(int)

    tp = int(np.sum((yt == 1) & (y_hat == 1)))
    fp = int(np.sum((yt == 0) & (y_hat == 1)))
    tn = int(np.sum((yt == 0) & (y_hat == 0)))
    fn = int(np.sum((yt == 1) & (y_hat == 0)))

    base_rate = float(np.mean(yt))
    accuracy = float((tp + tn) / n)
    recall_sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    balanced_accuracy = float(0.5 * (recall_sensitivity + specificity))
    precision_ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    mcc_denom = math.sqrt(
        float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    )
    mcc = float(((tp * tn) - (fp * fn)) / mcc_denom) if mcc_denom > 0.0 else 0.0

    has_two_classes = len(np.unique(yt)) >= 2
    roc_auc = float(roc_auc_score(yt, yp)) if has_two_classes else float("nan")
    pr_auc = float(average_precision_score(yt, yp)) if has_two_classes else float("nan")

    brier = float(np.mean((yp - yt) ** 2))
    base_brier = float(base_rate * (1.0 - base_rate))
    bss = float(1.0 - (brier / base_brier)) if base_brier > 1e-12 else 0.0

    ll = float(sk_log_loss(yt, yp_clip, labels=[0, 1]))
    base_p_clip = float(np.clip(base_rate, 1e-6, 1.0 - 1e-6))
    base_ll = float(sk_log_loss(yt, np.full(n, base_p_clip, dtype=float), labels=[0, 1]))
    ece = float(compute_ece(yt, yp, n_bins=10))

    bin_edges = np.linspace(0.0, 1.0, 11)
    reliability_10bin: list[dict[str, Any]] = []
    for b_i in range(10):
        lo = round(float(bin_edges[b_i]), 2)
        hi = round(float(bin_edges[b_i + 1]), 2)
        in_bin = (yp >= bin_edges[b_i]) & (yp <= bin_edges[b_i + 1] if b_i == 9 else yp < bin_edges[b_i + 1])
        cnt = int(np.sum(in_bin))
        reliability_10bin.append(
            {
                "bin_lo": lo,
                "bin_hi": hi,
                "count": cnt,
                "mean_pred": float(np.mean(yp[in_bin])) if cnt > 0 else float("nan"),
                "emp_rate": float(np.mean(yt[in_bin])) if cnt > 0 else float("nan"),
            }
        )

    # Build trading_stats on selected trades (y_prob >= thr)
    pbo_val = float(pbo) if pbo is not None else float("nan")
    m_trials = max(1, int(n_trials))

    if net_r_25bps is None:
        trading_stats: dict[str, Any] = {
            "n_trades": 0,
            "exp_r_25bps": float("nan"),
            "exp_r_010r": float("nan"),
            "total_r_25bps": float("nan"),
            "pf_25bps": float("nan"),
            "max_dd_r": float("nan"),
            "pos_years": 0,
            "total_years": 0,
            "pbo": pbo_val,
            "dsr": float("nan"),
        }
    else:
        r25_all = np.asarray(net_r_25bps, dtype=float).ravel()
        if len(r25_all) != len(yt_raw):
            raise ValueError(f"len(net_r_25bps)={len(r25_all)} != len(y_true)={len(yt_raw)}.")
        r25 = r25_all[ok]

        r10: np.ndarray | None = None
        if net_r_010r is not None:
            r10_all = np.asarray(net_r_010r, dtype=float).ravel()
            if len(r10_all) != len(yt_raw):
                raise ValueError(f"len(net_r_010r)={len(r10_all)} != len(y_true)={len(yt_raw)}.")
            r10 = r10_all[ok]

        et_sub: pd.Series | None = None
        if entry_time is not None:
            et_arr = pd.Series(list(entry_time))
            if len(et_arr) != len(yt_raw):
                raise ValueError(f"len(entry_time)={len(et_arr)} != len(y_true)={len(yt_raw)}.")
            et_sub = et_arr.iloc[np.flatnonzero(ok)].reset_index(drop=True)

        rt_sub: pd.Series | None = None
        if resolve_time is not None:
            rt_arr = pd.Series(list(resolve_time))
            if len(rt_arr) != len(yt_raw):
                raise ValueError(f"len(resolve_time)={len(rt_arr)} != len(y_true)={len(yt_raw)}.")
            rt_sub = rt_arr.iloc[np.flatnonzero(ok)].reset_index(drop=True)

        yr_sub: np.ndarray | None = None
        if years is not None:
            yr_all = pd.to_numeric(pd.Series(list(years)), errors="coerce").to_numpy(dtype=float)
            if len(yr_all) != len(yt_raw):
                raise ValueError(f"len(years)={len(yr_all)} != len(y_true)={len(yt_raw)}.")
            yr_sub = yr_all[ok]
        elif et_sub is not None:
            parsed_et = pd.to_datetime(et_sub, errors="coerce")
            if parsed_et.notna().any():
                yr_sub = parsed_et.dt.year.to_numpy(dtype=float)

        sel_mask = (y_hat == 1) & np.isfinite(r25)
        sel_idx = np.flatnonzero(sel_mask)

        # Sort selected trades chronologically when entry_time is available
        if et_sub is not None and len(sel_idx) > 0:
            et_sel_parsed = pd.to_datetime(et_sub.iloc[sel_idx], errors="coerce")
            if et_sel_parsed.notna().all():
                chrono_ord = np.argsort(et_sel_parsed.to_numpy(dtype="datetime64[ns]"), kind="mergesort")
                sel_idx = sel_idx[chrono_ord]

        r25_sel = r25[sel_idx]
        pstats = compute_portfolio_stats(r25_sel, n_trials=m_trials)
        n_tr = int(pstats["n"])
        exp_25 = float(np.mean(r25_sel)) if n_tr > 0 else 0.0
        tot_25 = float(np.sum(r25_sel)) if n_tr > 0 else 0.0

        if r10 is not None:
            r10_sel = r10[sel_idx]
            r10_fin = r10_sel[np.isfinite(r10_sel)]
            exp_10 = float(np.mean(r10_fin)) if len(r10_fin) > 0 else (0.0 if n_tr == 0 else float("nan"))
        else:
            exp_10 = float("nan")

        pos_years = 0
        total_years = 0
        if yr_sub is not None and n_tr > 0:
            yr_sel = yr_sub[sel_idx]
            fin_yr = np.isfinite(yr_sel)
            if np.any(fin_yr):
                yr_df = pd.DataFrame({"yr": yr_sel[fin_yr].astype(int), "r25": r25_sel[fin_yr]})
                yr_totals = yr_df.groupby("yr", sort=True)["r25"].sum()
                total_years = int(len(yr_totals))
                pos_years = int(np.sum(yr_totals.to_numpy(dtype=float) > 0.0))

        trading_stats = {
            "n_trades": n_tr,
            "exp_r_25bps": exp_25,
            "exp_r_010r": exp_10,
            "total_r_25bps": tot_25,
            "pf_25bps": float(pstats["pf"]),
            "max_dd_r": float(pstats["max_dd"]),
            "pos_years": int(pos_years),
            "total_years": int(total_years),
            "pbo": pbo_val,
            "dsr": float(pstats["dsr"]),
        }

        if et_sub is not None and rt_sub is not None and n_tr > 0:
            sim_df = pd.DataFrame(
                {
                    "net_r_25bps": r25_sel,
                    "entry_time": et_sub.iloc[sel_idx].to_numpy(),
                    "resolve_time": rt_sub.iloc[sel_idx].to_numpy(),
                }
            )
            if r10 is not None:
                sim_df["net_r_010r"] = r10[sel_idx]
            cap_res = simulate_capped_concurrency(
                sim_df,
                return_col="net_r_25bps",
                start_col="entry_time",
                end_col="resolve_time",
                max_open=8,
                n_trials=m_trials,
            )
            acc_idx = cap_res["accepted_indices"]
            cap_exp10 = (
                float(np.nanmean(sim_df.loc[acc_idx, "net_r_010r"].to_numpy(dtype=float)))
                if (r10 is not None and len(acc_idx) > 0)
                else float("nan")
            )
            trading_stats["capped_max8"] = {
                "n_trades": int(cap_res["n"]),
                "exp_r_25bps": float(cap_res["mean_r"]),
                "exp_r_010r": cap_exp10,
                "total_r_25bps": float(cap_res["total_r"]),
                "pf_25bps": float(cap_res["pf"]),
                "max_dd_r": float(cap_res["max_dd"]),
                "dsr": float(cap_res["dsr"]),
                "peak_concurrent": int(cap_res["peak_concurrent"]),
                "peak_concurrent_uncapped": int(cap_res["peak_concurrent_uncapped"]),
                "n_skipped_cap": int(cap_res["n_skipped_cap"]),
            }

    return {
        "thr": thr_f,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n": n,
        "base_rate": base_rate,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_ppv": precision_ppv,
        "npv": npv,
        "recall_sensitivity": recall_sensitivity,
        "specificity": specificity,
        "f1": f1,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "base_brier": base_brier,
        "bss": bss,
        "log_loss": ll,
        "base_log_loss": base_ll,
        "ece": ece,
        "reliability_10bin": reliability_10bin,
        "trading_stats": trading_stats,
    }


def _fmt_num(val: Any, fmt: str = ".4f", signed: bool = False) -> str:
    """Format finite float cleanly or return ``'N/A'`` for ``None`` / ``NaN``."""
    if val is None:
        return "N/A"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return "N/A"
    prefix = "+" if (signed and fv >= 0.0) else ""
    return f"{prefix}{fv:{fmt}}"


def format_scorecard_table(scorecard: dict[str, Any], title: str = "") -> str:
    """Render a standardized pure-ASCII table with confusion matrix, 10-bin reliability, and trading stats."""
    if not isinstance(scorecard, dict):
        raise TypeError(f"Expected scorecard dict, got {type(scorecard).__name__}.")

    width = 88
    sep_eq = "=" * width
    sep_dash = "-" * width
    header = str(title).strip() or "STANDARDIZED ML & TRADING SCORECARD"

    n = int(scorecard.get("n", 0))
    thr = float(scorecard.get("thr", 0.5))
    tp = int(scorecard.get("tp", 0))
    fp = int(scorecard.get("fp", 0))
    tn = int(scorecard.get("tn", 0))
    fn = int(scorecard.get("fn", 0))

    ll = scorecard.get("log_loss", float("nan"))
    base_ll = scorecard.get("base_log_loss", float("nan"))
    excess_ll = (
        float(ll) - float(base_ll)
        if (ll is not None and base_ll is not None and math.isfinite(float(ll)) and math.isfinite(float(base_ll)))
        else float("nan")
    )

    lines: list[str] = [
        sep_eq,
        f"{header}  (n={n}, thr={thr:.3f}, base_rate={_fmt_num(scorecard.get('base_rate'), '.4f')})",
        sep_eq,
        "1. CONFUSION MATRIX & CLASSIFICATION / PROPER SCORING METRICS",
        sep_dash,
        "                    +----------------+----------------+----------------+",
        "                    |    Pred = 1    |    Pred = 0    |   Row Total    |",
        "  +-----------------+----------------+----------------+----------------+",
        f"  | Actual = 1      | TP = {tp:9d} | FN = {fn:9d} | {tp + fn:14d} |",
        f"  | Actual = 0      | FP = {fp:9d} | TN = {tn:9d} | {tn + fp:14d} |",
        "  +-----------------+----------------+----------------+----------------+",
        f"  | Col Total       | {tp + fp:14d} | {fn + tn:14d} | {n:14d} |",
        "  +-----------------+----------------+----------------+----------------+",
        "",
        (
            f"  Accuracy          : {_fmt_num(scorecard.get('accuracy'), '.4f')}    "
            f"Balanced Acc      : {_fmt_num(scorecard.get('balanced_accuracy'), '.4f')}    "
            f"MCC               : {_fmt_num(scorecard.get('mcc'), '.4f', signed=True)}"
        ),
        (
            f"  Precision (PPV)   : {_fmt_num(scorecard.get('precision_ppv'), '.4f')}    "
            f"NPV               : {_fmt_num(scorecard.get('npv'), '.4f')}    "
            f"F1 Score          : {_fmt_num(scorecard.get('f1'), '.4f')}"
        ),
        (
            f"  Recall (Sens)     : {_fmt_num(scorecard.get('recall_sensitivity'), '.4f')}    "
            f"Specificity       : {_fmt_num(scorecard.get('specificity'), '.4f')}    "
            f"ECE (10-bin)      : {_fmt_num(scorecard.get('ece'), '.4f')}"
        ),
        (
            f"  ROC-AUC           : {_fmt_num(scorecard.get('roc_auc'), '.4f')}    "
            f"PR-AUC            : {_fmt_num(scorecard.get('pr_auc'), '.4f')}    "
            f"Brier Skill (BSS) : {_fmt_num(scorecard.get('bss'), '.4f', signed=True)}"
        ),
        (
            f"  Brier / Base      : {_fmt_num(scorecard.get('brier'), '.4f')} / {_fmt_num(scorecard.get('base_brier'), '.4f')}    "
            f"LogLoss / Base    : {_fmt_num(ll, '.4f')} / {_fmt_num(base_ll, '.4f')} "
            f"(Excess {_fmt_num(excess_ll, '.4f', signed=True)})"
        ),
        "",
        "2. 10-BIN CALIBRATION RELIABILITY TABLE",
        sep_dash,
        "  Bin Range      |   Count |  Share% |  Mean Pred |   Emp Rate |  Gap (Emp-Pred)",
        "  ---------------+---------+---------+------------+------------+----------------",
    ]

    rel_bins = scorecard.get("reliability_10bin", [])
    for idx_b, b_rec in enumerate(rel_bins):
        lo = float(b_rec.get("bin_lo", idx_b * 0.1))
        hi = float(b_rec.get("bin_hi", (idx_b + 1) * 0.1))
        cnt = int(b_rec.get("count", 0))
        share = (100.0 * cnt / n) if n > 0 else 0.0
        r_br = "]" if idx_b == len(rel_bins) - 1 else ")"
        bin_str = f"[{lo:0.2f}, {hi:0.2f}{r_br}"
        if cnt > 0:
            mp = float(b_rec.get("mean_pred", float("nan")))
            er = float(b_rec.get("emp_rate", float("nan")))
            gap = er - mp if (math.isfinite(mp) and math.isfinite(er)) else float("nan")
            mp_s = _fmt_num(mp, ".4f")
            er_s = _fmt_num(er, ".4f")
            gap_s = _fmt_num(gap, ".4f", signed=True)
        else:
            mp_s = "---"
            er_s = "---"
            gap_s = "---"
        lines.append(
            f"  {bin_str:<14} | {cnt:7d} | {share:6.2f}% | {mp_s:>10} | {er_s:>10} | {gap_s:>15}"
        )

    ts = scorecard.get("trading_stats", {}) or {}
    pos_y = int(ts.get("pos_years", 0))
    tot_y = int(ts.get("total_years", 0))
    yr_str = f"{pos_y}/{tot_y}" if tot_y > 0 else "N/A"

    lines.extend(
        [
            "",
            "3. TRADING & ANTI-OVERFIT PORTFOLIO STATS (SELECTED: y_prob >= thr)",
            sep_dash,
            (
                f"  Trades (n)        : {int(ts.get('n_trades', 0)):<10d}"
                f"ExpR (25bps)      : {_fmt_num(ts.get('exp_r_25bps'), '.4f', signed=True):<12}"
                f"ExpR (0.10R)      : {_fmt_num(ts.get('exp_r_010r'), '.4f', signed=True)}"
            ),
            (
                f"  Total R (25bps)   : {_fmt_num(ts.get('total_r_25bps'), '.2f', signed=True):<10}"
                f"PF (25bps)        : {_fmt_num(ts.get('pf_25bps'), '.3f'):<12}"
                f"MaxDD (R)         : {_fmt_num(ts.get('max_dd_r'), '.2f')}"
            ),
            (
                f"  Positive Years    : {yr_str:<10}"
                f"CSCV PBO          : {_fmt_num(ts.get('pbo'), '.4f'):<12}"
                f"Honest DSR        : {_fmt_num(ts.get('dsr'), '.4f')}"
            ),
        ]
    )

    cap8 = ts.get("capped_max8")
    if isinstance(cap8, dict):
        lines.append(
            f"  Max-8 Capped      : n={int(cap8.get('n_trades', 0))} "
            f"(skipped={int(cap8.get('n_skipped_cap', 0))}, peak={int(cap8.get('peak_concurrent', 0))}/"
            f"{int(cap8.get('peak_concurrent_uncapped', 0))}) | "
            f"Exp25={_fmt_num(cap8.get('exp_r_25bps'), '.4f', signed=True)} | "
            f"Tot25={_fmt_num(cap8.get('total_r_25bps'), '.2f', signed=True)} | "
            f"PF25={_fmt_num(cap8.get('pf_25bps'), '.3f')} | "
            f"DD={_fmt_num(cap8.get('max_dd_r'), '.2f')}R"
        )

    lines.append(sep_eq)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-Test Suite (Strictly Synthetic Pre-2024 Timestamps < "2024-01-01")
# ---------------------------------------------------------------------------

def _run_self_tests() -> None:
    """Execute deterministic end-to-end self-tests for all V2 validation utilities."""
    rng = np.random.default_rng(202312)
    n_samples = 600

    # Strictly pre-2024 timestamps: 2016-01-04 .. 2023-10-15 (< "2024-01-01")
    base_start = pd.Timestamp("2016-01-04 09:15:00")
    day_offsets = rng.integers(0, 2750, size=n_samples)
    slot_hours = rng.choice([0, 2, 4, 6], size=n_samples)
    hold_days = rng.integers(2, 35, size=n_samples)

    entry_times = [
        base_start + pd.Timedelta(days=int(d), hours=int(h))
        for d, h in zip(day_offsets, slot_hours)
    ]
    resolve_times = [
        et + pd.Timedelta(days=int(hd), hours=2)
        for et, hd in zip(entry_times, hold_days)
    ]
    assert max(resolve_times) < pd.Timestamp("2024-01-01"), "Self-test violated < 2024-01-01 boundary!"

    # Latent regime factor creating realistic cross-trade overlap correlation
    month_bucket = np.array([et.year * 12 + et.month for et in entry_times], dtype=int)
    unique_months = np.unique(month_bucket)
    month_shock_map = {int(m): float(rng.normal(0.12, 0.35)) for m in unique_months}
    common_shock = np.array([month_shock_map[int(m)] for m in month_bucket], dtype=float)

    r_clean = common_shock + rng.normal(0.05, 0.75, size=n_samples)
    r_25bps = r_clean - 0.04
    y_true = (r_clean > 0.0).astype(int)
    logits_pred = 0.85 * common_shock + 0.55 * r_clean + rng.normal(0.0, 0.9, size=n_samples)
    y_prob = 1.0 / (1.0 + np.exp(-np.clip(logits_pred, -20.0, 20.0)))

    df = pd.DataFrame(
        {
            "entry_time": entry_times,
            "resolve_time": resolve_times,
            "r10_wide": r_clean,
            "net_r_25bps": r_25bps,
            "y_true": y_true,
            "y_prob": y_prob,
            "year": [et.year for et in entry_times],
        }
    )

    # 1. PurgedEmbargoedKFold(5) zero overlap & embargo check (+ negative leak test)
    pekf = PurgedEmbargoedKFold(n_splits=5, embargo_trading_days=20, embargo_calendar_days=28)
    kf_splits = pekf.split(df)
    assert len(kf_splits) == 5
    for fold_i, (tr_idx, te_idx) in enumerate(kf_splits):
        assert len(tr_idx) > 0 and len(te_idx) > 0
        assert_zero_fold_overlap(df, tr_idx, te_idx, embargo_calendar_days=28)
    # Verify assert_zero_fold_overlap catches intentional overlap
    caught_overlap = False
    try:
        leaked_tr = np.append(kf_splits[0][0], kf_splits[0][1][0])
        assert_zero_fold_overlap(df, leaked_tr, kf_splits[0][1], embargo_calendar_days=28)
    except AssertionError:
        caught_overlap = True
    assert caught_overlap, "assert_zero_fold_overlap failed to catch deliberate overlap!"
    print(f"[PASS] PurgedEmbargoedKFold(5): {len(kf_splits)} folds verified with zero overlap & 28d embargo.")

    # 2. CombinatorialPurgedCV(10, 2) -> 45 splits, 9 complete paths
    cpcv = CombinatorialPurgedCV(n_groups=10, k_test_groups=2, embargo_calendar_days=28)
    blocks = cpcv.get_blocks(df)
    assert len(blocks) == 10
    assert sum(len(b) for b in blocks) == len(df)

    cpcv_splits = cpcv.split(df)
    assert len(cpcv_splits) == 45
    split_preds: dict[tuple[int, tuple[int, ...]], pd.Series] = {}
    for sp in cpcv_splits:
        assert_zero_fold_overlap(df, sp["train_idx"], sp["test_idx_by_block"], embargo_calendar_days=28)
        assert_zero_fold_overlap(df, sp["train_idx"], sp["test_idx"], embargo_calendar_days=28)
        tb = sp["test_blocks"]
        for g, b_idx in sp["test_idx_by_block"].items():
            split_preds[(g, tb)] = pd.Series(df["y_prob"].iloc[b_idx].to_numpy(), index=b_idx)

    paths = cpcv.reconstruct_paths(split_preds)
    paths_static = CombinatorialPurgedCV.reconstruct_paths(split_preds, n_groups=10, k_test_groups=2)
    assert len(paths) == 9 and len(paths_static) == 9
    for p_rec in paths:
        assert set(p_rec["block_to_split"].keys()) == set(range(10))
        assert len(p_rec["values"]) == 10
        assert "concatenated" in p_rec and len(p_rec["concatenated"]) == len(df)
        assert len(p_rec["concatenated"].index.unique()) == len(df)
    print(f"[PASS] CombinatorialPurgedCV(10, 2): {len(cpcv_splits)} splits -> {len(paths)} complete OOS paths.")

    # 3. compute_cscv_pbo check
    perf_mat = rng.normal(0.05, 0.20, size=(10, 12))
    perf_mat[:, 0] += 0.45  # Clear dominant strategy -> low PBO
    pbo_res = compute_cscv_pbo(perf_mat, metric="sharpe", n_subsets=10)
    assert 0.0 <= pbo_res["pbo"] <= 1.0
    assert pbo_res["n_combinations"] == math.comb(10, 5) == 252
    assert len(pbo_res["logits"]) == 252
    print(
        f"[PASS] compute_cscv_pbo: PBO={pbo_res['pbo']:.4f}, "
        f"n_combinations={pbo_res['n_combinations']}, median_oos_rank={pbo_res['median_oos_rank']:.4f}."
    )

    # 4. TrialLedger & compute_honest_dsr check
    ledger = TrialLedger(max_trials_budget=3, strict=False)
    ledger.record("baseline_run6", phase="PhaseA", metrics={"exp_r": 0.170})
    ledger.record("decoupled_p4", phase="PhaseA", metrics={"exp_r": 0.195})
    ledger.record("decoupled_p3", phase="PhaseA", metrics={"exp_r": 0.320})
    with warnings.catch_warnings(record=True) as caught_w:
        warnings.simplefilter("always")
        ledger.record("over_budget_trial", phase="PhaseA")
        assert len(caught_w) == 1
    assert ledger.count == 4

    with tempfile.TemporaryDirectory() as tmp_dir:
        j_path = Path(tmp_dir) / "trial_ledger.json"
        ledger.to_json(j_path)
        reloaded = TrialLedger.from_json(j_path, strict=True)
        assert reloaded.count == 4
        caught_strict = False
        try:
            reloaded.record("strict_fail", phase="PhaseA")
        except RuntimeError:
            caught_strict = True
        assert caught_strict, "Strict TrialLedger failed to raise RuntimeError over budget!"

    dsr_res = compute_honest_dsr(r_25bps, n_trials=3, max_trials_budget=35)
    assert 0.0 <= dsr_res["dsr"] <= 1.0 and not dsr_res["budget_exceeded"]
    print(f"[PASS] TrialLedger & compute_honest_dsr: DSR={dsr_res['dsr']:.4f} (SR={dsr_res['sr']:.4f}).")

    # 5. compute_icc_uniqueness_weights anti-leakage & exact correlation check
    for forbidden_col in ("net_r_25bps", "r25_wide"):
        df[forbidden_col] = r_25bps
        rejected_r25 = False
        try:
            compute_icc_uniqueness_weights(df, r_clean_col=forbidden_col)
        except ValueError:
            rejected_r25 = True
        assert rejected_r25, f"Failed to reject forbidden 25bps column {forbidden_col!r}!"

    rejected_eval_leak = False
    try:
        compute_icc_uniqueness_weights(df, r_clean_col="r10_wide", eval_start="2023-01-01")
    except ValueError:
        rejected_eval_leak = True
    assert rejected_eval_leak, "Failed to reject eval_start <= max(resolve_time)!"

    icc_res = compute_icc_uniqueness_weights(
        df,
        r_clean_col="r10_wide",
        eval_start="2023-12-31",
    )
    assert len(icc_res["sample_weight"]) == len(df)
    assert abs(float(np.mean(icc_res["sample_weight"])) - 1.0) < 1e-10
    assert 0.0 <= icc_res["rho_tr"] <= 0.85
    assert icc_res["n_eff_ldp"] <= icc_res["n_eff_icc"] <= len(df) + 1e-9
    assert 0.35 <= icc_res["recommended_subsample"] <= 0.70

    # Brute-force cross-check of exact pair correlation on first 120 rows
    sub120 = df.iloc[:120].copy()
    sub_res = compute_icc_uniqueness_weights(sub120, r_clean_col="r10_wide")
    ed120 = pd.to_datetime(sub120["entry_time"]).dt.normalize().to_numpy()
    rd120 = pd.to_datetime(sub120["resolve_time"]).dt.normalize().to_numpy()
    rc120 = sub120["r10_wide"].to_numpy(dtype=float)
    xs_bf, ys_bf = [], []
    bf_pairs = 0
    for i in range(len(sub120)):
        for j in range(i + 1, len(sub120)):
            if max(ed120[i], ed120[j]) <= min(rd120[i], rd120[j]):
                bf_pairs += 1
                xs_bf.extend([rc120[i], rc120[j]])
                ys_bf.extend([rc120[j], rc120[i]])
    assert sub_res["n_overlap_pairs"] == bf_pairs
    if bf_pairs >= 30:
        bf_rho = float(np.clip(np.corrcoef(xs_bf, ys_bf)[0, 1], 0.0, 0.85))
        assert abs(sub_res["rho_tr"] - bf_rho) < 1e-12
    print(
        f"[PASS] compute_icc_uniqueness_weights: rho_tr={icc_res['rho_tr']:.4f}, "
        f"pairs={icc_res['n_overlap_pairs']}, mean_c={icc_res['mean_concurrency']:.2f}, "
        f"N_eff_LdP={icc_res['n_eff_ldp']:.1f}, N_eff_ICC={icc_res['n_eff_icc']:.1f}, "
        f"subsample={icc_res['recommended_subsample']:.3f}."
    )

    # 6. compute_full_ml_scorecard & format_scorecard_table check
    sc = compute_full_ml_scorecard(
        y_true=df["y_true"],
        y_prob=df["y_prob"],
        thr=0.55,
        net_r_25bps=df["net_r_25bps"],
        net_r_010r=df["r10_wide"],
        entry_time=df["entry_time"],
        resolve_time=df["resolve_time"],
        years=df["year"],
        pbo=pbo_res["pbo"],
        n_trials=3,
    )
    assert sc["tp"] + sc["fp"] + sc["tn"] + sc["fn"] == len(df)
    assert sum(b["count"] for b in sc["reliability_10bin"]) == len(df)
    assert sc["trading_stats"]["n_trades"] == sc["tp"] + sc["fp"]
    rendered = format_scorecard_table(sc, title="SELF-TEST V2 VALIDATION SCORECARD (SYNTHETIC < 2024)")
    print("[PASS] compute_full_ml_scorecard & format_scorecard_table:")
    print(rendered)


if __name__ == "__main__":
    _run_self_tests()
