"""Inter-model anti-leakage contracts, feature lists, SL specs, and message schemas.

Enforces a single source of truth imported directly from the read-only `job 2` copy
(`approach_features.FORBIDDEN_CAUSAL_COLS`, `train_causal_bounce.MACRO_LEVEL_BAN_COLS`,
`train_causal_bounce.SWING_GEOMETRY_CHEAT_COLS`) combined with explicit raw-price,
manual/v3 hindsight, and future-outcome bans.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from imc_paths import ensure_sys_paths

ensure_sys_paths()

from approach_features import FORBIDDEN_CAUSAL_COLS  # noqa: E402
from train_causal_bounce import (  # noqa: E402
    MACRO_LEVEL_BAN_COLS,
    SWING_GEOMETRY_CHEAT_COLS,
)

# ---------------------------------------------------------------------------
# Anti-Leakage Column & Prefix Bans
# ---------------------------------------------------------------------------

RAW_PRICE_BAN_COLS: frozenset[str] = frozenset(
    {
        "uoc_high",
        "uoc_low",
        "uoc_body_hi",
        "uoc_body_lo",
        "true_zone_low",
        "near_swing_low",
        "legacy_struct_low",
        "top_entry",
        "zone_mid",
        "target_anchor",
        "a5r_entry",
        "a5r_entry_leg2",
        "a5r_eff_entry",
        "a5r_stop",
        "a5r_target",
        "a5r_target_runner",
        "swing_live_entry",
        "swing_stop",
        "swing_lock_price",
        "swing_cap_price",
        "swing_runner_stop",
        "swing_runner_target",
        "return_close",
        "cb_pb_entry_proxy",
        "cb_touch_atr2h",
    }
)

MANUAL_AND_V3_HINDSIGHT_BAN_COLS: frozenset[str] = frozenset(
    {
        "manual_entry",
        "manual_stop",
        "manual_target",
        "manual_sim_filled",
        "manual_sim_win",
        "manual_sim_net_r",
        "v3_p_joint",
        "v3_p_cal",
        "v3_p_surv",
        "v3_ev_r",
        "v3_taken",
        "v3_tier",
        "p_joint",
        "p_cal",
        "p_surv",
        "depth_r",
        "y_bounce_any",
        "y_bad_entry",
        "ctx_81",
        "ctx_82",
        "ctx_83",
        "ctx_84",
        "mem_complete_stop_share",
    }
)

FUTURE_OUTCOME_BAN_COLS: frozenset[str] = frozenset(
    {
        "outcome_label",
        "a5r_outcome",
        "a5r_y_bounce",
        "a5r_net_r",
        "a5r_stop_hunted",
        "y_bounce_a5r",
        "y_swing_p4_win",
        "y_swing_runner_win",
        "swing_p4_net_r_25bps",
        "swing_p4_net_r_010r",
        "swing_runner_net_r_25bps",
        "swing_runner_net_r_010r",
        "live_hit_050_sw",
        "live_hit_100_sw",
        "live_hit_150_sw",
        "live_hit_200_sw",
        "live_hit_100_given_050",
        "live_hit_150_given_050",
        "live_hit_200_given_100",
        "live_rev_given_050",
        "live_mfe_pre_stop_r",
        "plan_hit_075_t1",
        "outcome_known_year",
        "swing_outcome_known_year",
        "zone_outcome_known_year",
        "a5r_outcome_known_year",
        "swing_dur_bars",
        "swing_run_dur_bars",
        "swing_p4_exit_reason",
        "r25_swing_safe_mech",
        "r10_swing_safe_mech",
    }
)

BANNED_FEATURE_COLS: frozenset[str] = (
    FORBIDDEN_CAUSAL_COLS
    | SWING_GEOMETRY_CHEAT_COLS
    | MACRO_LEVEL_BAN_COLS
    | RAW_PRICE_BAN_COLS
    | MANUAL_AND_V3_HINDSIGHT_BAN_COLS
    | FUTURE_OUTCOME_BAN_COLS
)

BANNED_FEATURE_PREFIXES: tuple[str, ...] = (
    "manual_",
    "v3_",
    "mem_",
    "r25_",
    "r10_",
    "win_",
    "pct_ret_",
    "outcome_known_year",
    "y_",
    "p4_swing_",
    "p3_runner_",
    "swing_p4_net",
    "swing_runner_net",
    "live_hit_",
    "live_rev_",
)


def assert_no_banned_features(cols: Sequence[str], context: str = "") -> None:
    """Raise `AssertionError` if any column violates the anti-leakage contract."""
    offending: list[str] = []
    for raw in cols:
        col = str(raw)
        if col in BANNED_FEATURE_COLS or col.startswith(BANNED_FEATURE_PREFIXES):
            offending.append(col)
    if offending:
        label = f" in {context}" if context else ""
        raise AssertionError(
            f"Banned/leaky feature columns detected{label}: {sorted(set(offending))}"
        )


# ---------------------------------------------------------------------------
# Inter-Model Feature Contracts (Layer 1 -> Layer 2 -> Layer 3)
# ---------------------------------------------------------------------------

LAYER1_PROPOSAL_COLS: list[str] = [
    "a5r_p_bad",
    "a5r_skip_pred",  # hard veto gate flag (not intended as an ML feature)
    "a5r_p_sweep",
    "a5r_q75_sweep_atr",
    "a5r_q85_sweep_atr",
    "a5r_q90_sweep_atr",
    "vol_ratio_2h",
    "uoc_upper_wick_ratio",
    "has_near_swing",
    "zone_height_datr",
    "a5r_buf_atr2h",
]

# ML-safe Layer 1 subset excluding the hard veto flag `a5r_skip_pred`.
LAYER1_ML_COLS: list[str] = [c for c in LAYER1_PROPOSAL_COLS if c != "a5r_skip_pred"]

LAYER2_JOB2_COLS: list[str] = [
    "cb_d_above_ema200",
    "cb_d_ema50_gt_ema200",
    "cb_d_ema200_dist_atr",
    "cb_ema50_blocks_runner",
    "cb_ema20_blocks_runner",
    "cb_close_above_entry_r",
    "cb_p_bounce",
    "live_mfe_q25",
    "live_mfe_q50",
    "live_mfe_q75",
]

LAYER2_JOB1_MICRO_COLS: list[str] = [
    "touch_wick_rej_ratio",
    "touch_close_loc",
    "touch_absorption",
    "touch_delta_over_vol",
    "touch_imb_share",
    "touch_poc_loc",
    "penetration_r",
    "penetration_x_absorption",
    "rel_vol_tod",
    "cb_touch_body_pct",
    "cb_touch_lower_wick_pct",
    "cb_touch_upper_wick_pct",
    "ema20_blocks_target",
    "ema50_blocks_target",
]

# Compact Layer 3 inter-model decision inputs (strictly <= 18 summary signals)
DECISION_FEATURE_COLS: list[str] = [
    "a5r_p_bad",
    "a5r_p_sweep",
    "a5r_q85_sweep_atr",
    "vol_ratio_2h",
    "zone_height_datr",
    "cb_d_above_ema200",
    "cb_d_ema50_gt_ema200",
    "cb_d_ema200_dist_atr",
    "cb_ema50_blocks_runner",
    "cb_ema20_blocks_runner",
    "cb_close_above_entry_r",
    "cb_p_bounce",
    "live_mfe_q25",
    "live_mfe_q50",
    "live_mfe_q75",
    "j1_reaction_score",
    "touch_close_loc",
    "touch_absorption",
]

assert len(DECISION_FEATURE_COLS) <= 18, (
    f"DECISION_FEATURE_COLS exceeds max budget of 18 (got {len(DECISION_FEATURE_COLS)})"
)
assert_no_banned_features(LAYER1_ML_COLS, "LAYER1_ML_COLS")
assert_no_banned_features(LAYER1_PROPOSAL_COLS, "LAYER1_PROPOSAL_COLS")
assert_no_banned_features(LAYER2_JOB2_COLS, "LAYER2_JOB2_COLS")
assert_no_banned_features(LAYER2_JOB1_MICRO_COLS, "LAYER2_JOB1_MICRO_COLS")
assert_no_banned_features(DECISION_FEATURE_COLS, "DECISION_FEATURE_COLS")

# ---------------------------------------------------------------------------
# Bounded Structural Stop-Loss Candidate Specifications
# ---------------------------------------------------------------------------

SL_CANDIDATE_NAMES: tuple[str, ...] = (
    "baseline_25_datr",
    "a5r_stop",
    "cqr_q85_floor",
    "touch_low_05atr",
    "datr_15",
    "datr_20",
    "adaptive_vol_react",
)

SL_CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "baseline_25_datr": {
        "tier": "WIDE",
        "formula": "min(a5r_stop, true_zone_low - 1.50 * datr, live_entry_ref - 2.50 * datr)",
        "description": "Run #6 production baseline zone-anchored 2.5x daily-ATR floor.",
        "uses_cqr": False,
        "uses_touch": False,
    },
    "a5r_stop": {
        "tier": "TIGHT",
        "formula": "a5r_stop",
        "description": "Layer 1 A5-R structural stop with zero extra daily-ATR widening.",
        "uses_cqr": False,
        "uses_touch": False,
    },
    "cqr_q85_floor": {
        "tier": "TIGHT",
        "formula": "min(a5r_stop, true_zone_low - max(q85_sweep_atr, 0.50) * touch_atr2h)",
        "description": "Conformal q85 sweep-depth floor below true zone low.",
        "uses_cqr": True,
        "uses_touch": False,
    },
    "touch_low_05atr": {
        "tier": "TIGHT",
        "formula": "min(a5r_stop, touch_low - 0.50 * touch_atr2h)",
        "description": "Touch-bar low minus 0.50x 2h ATR confirmation buffer.",
        "uses_cqr": False,
        "uses_touch": True,
    },
    "datr_15": {
        "tier": "TIGHT",
        "formula": "min(a5r_stop, true_zone_low - 1.00 * datr, live_entry_ref - 1.50 * datr)",
        "description": "Tighter zone-anchored 1.5x daily-ATR floor.",
        "uses_cqr": False,
        "uses_touch": False,
    },
    "datr_20": {
        "tier": "MEDIUM",
        "formula": "min(a5r_stop, true_zone_low - 1.25 * datr, live_entry_ref - 2.00 * datr)",
        "description": "Balanced zone-anchored 2.0x daily-ATR floor.",
        "uses_cqr": False,
        "uses_touch": False,
    },
    "adaptive_vol_react": {
        "tier": "ADAPTIVE",
        "formula": (
            "datr_15 if (vol_ratio_2h<=1.05 & p_sweep<=0.45 & touch_close_loc>=0.55) "
            "else baseline_25_datr if (vol_ratio_2h>=1.35 | p_sweep>=0.65) else datr_20"
        ),
        "description": "Causal bounded router switching across TIGHT/MEDIUM/WIDE tiers.",
        "uses_cqr": False,
        "uses_touch": True,
    },
}


# ---------------------------------------------------------------------------
# Inter-Model Message Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Layer1Proposal:
    """Layer 1 (A5-R approach-time) causal proposal handed to Layer 2."""

    symbol: str
    decided_at: str
    zone_start: int
    zone_end: int
    t_appr: int
    entry_mode: str = "uoc_high"
    a5r_entry: float = float("nan")
    a5r_stop: float = float("nan")
    a5r_target: float = float("nan")
    a5r_target_runner: float = float("nan")
    a5r_p_bad: float = float("nan")
    a5r_skip_pred: int = 0
    a5r_p_sweep: float = float("nan")
    a5r_q75_sweep_atr: float = float("nan")
    a5r_q85_sweep_atr: float = float("nan")
    a5r_q90_sweep_atr: float = float("nan")
    vol_ratio_2h: float = float("nan")
    uoc_upper_wick_ratio: float = float("nan")
    has_near_swing: float = float("nan")
    zone_height_datr: float = float("nan")
    a5r_buf_atr2h: float = float("nan")
    # Optional live execution geometry (excluded from ML features by RAW_PRICE_BAN_COLS).
    true_zone_low: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Layer2Reaction:
    """Layer 2 (Job 2 bounce/MFE + Job 1 causal touch microstructure) packet."""

    symbol: str
    decided_at: str
    zone_start: int
    zone_end: int
    fill_index: int = -1
    cb_d_above_ema200: float = float("nan")
    cb_d_ema50_gt_ema200: float = float("nan")
    cb_d_ema200_dist_atr: float = float("nan")
    cb_ema50_blocks_runner: float = float("nan")
    cb_ema20_blocks_runner: float = float("nan")
    cb_close_above_entry_r: float = float("nan")
    cb_p_bounce: float = float("nan")
    live_mfe_q25: float = float("nan")
    live_mfe_q50: float = float("nan")
    live_mfe_q75: float = float("nan")
    j1_reaction_score: float = float("nan")
    touch_wick_rej_ratio: float = float("nan")
    touch_close_loc: float = float("nan")
    touch_absorption: float = float("nan")
    touch_delta_over_vol: float = float("nan")
    touch_imb_share: float = float("nan")
    touch_poc_loc: float = float("nan")
    penetration_r: float = float("nan")
    penetration_x_absorption: float = float("nan")
    rel_vol_tod: float = float("nan")
    cb_touch_body_pct: float = float("nan")
    cb_touch_lower_wick_pct: float = float("nan")
    cb_touch_upper_wick_pct: float = float("nan")
    ema20_blocks_target: float = float("nan")
    ema50_blocks_target: float = float("nan")
    # Optional live execution geometry & precomputed SL tiers (never fed into ML features).
    live_entry_ref: float = float("nan")
    fill_datr: float = float("nan")
    touch_low: float = float("nan")
    cb_touch_atr2h: float = float("nan")
    stop_price_tight: float = float("nan")
    stop_price_medium: float = float("nan")
    stop_price_wide: float = float("nan")
    risk_pct_tight: float = float("nan")
    risk_pct_medium: float = float("nan")
    risk_pct_wide: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Layer3Decision:
    """Layer 3 final trade decision combining Layer 1 + Layer 2 + SL routing."""

    symbol: str
    decided_at: str
    zone_start: int
    zone_end: int
    action: str  # e.g. "SKIP", "STD", "A+"
    entry_mode: str = "uoc_high"
    sl_candidate: str = "baseline_25_datr"
    sl_tier: str = "WIDE"
    stop_price: float = float("nan")
    live_entry_ref: float = float("nan")
    decision_score: float = float("nan")
    override_applied: bool = False
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OverrideRecord:
    """Audit record when Layer 3 overrides a Layer 1/Layer 2 default action."""

    symbol: str
    decided_at: str
    zone_start: int
    zone_end: int
    source_layer: str
    target_layer: str
    override_type: str  # e.g. "VETO", "SL_TIGHTEN", "SL_WIDEN", "ENTRY_SWITCH"
    before_value: str
    after_value: str
    trigger_metric: str = ""
    trigger_value: float = float("nan")
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
