import { formatPrice } from '../data/format'

function fmtPct(value, digits = 0) {
  if (!Number.isFinite(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

function fmtSignedR(value) {
  if (!Number.isFinite(value)) return '—'
  return `${value >= 0 ? '+' : ''}${value.toFixed(2)}R`
}

function shortRevBand(band) {
  if (!band) return ''
  if (band.startsWith('LOW')) return 'LOW'
  if (band.startsWith('MOD')) return 'MOD'
  if (band.startsWith('HIGH')) return 'HIGH'
  return band
}

function revBandClass(band) {
  if (!band) return 'flat'
  if (band.startsWith('LOW')) return 'j2-clean'
  if (band.startsWith('HIGH')) return 'j2-warn'
  return 'j2-chased'
}

/**
 * Compact read-only Job 2 / Testing Job 2 (Closed-Loop V2) strip below ManualLabel.
 * Never mutates manual Entry / SL / Target prices or dataset.csv.
 */
export default function Job2Strip({ job2, zone }) {
  if (!zone) return null

  if (!job2) {
    return (
      <div className="job2-bar">
        <span className="outcome-tag j2-head">Job 2</span>
        <span className="job2-empty">
          No saved Job 2 score for this zone (read-only scores exist for OOF 2019–2023 and Holdout 2024–2026 zones).
        </span>
      </div>
    )
  }

  const isV2 = job2.version === 'testing_v2'
  const headName = isV2 ? 'Testing J2' : 'Job 2 v1'
  const splitText = job2.split === 'holdout' ? 'Holdout 24–26' : 'OOF 19–23'
  const skipFlag = job2.a5_skip_pred === 1
  const takenSkip = job2.has_exit && job2.v3_taken === 0

  const a5Tooltip = [
    `${headName} (${splitText})`,
    job2.a5_entry_mode ? `Entry mode: ${job2.a5_entry_mode}` : null,
    Number.isFinite(job2.a5_ml_entry) ? `Entry: ${formatPrice(job2.a5_ml_entry)}` : null,
    Number.isFinite(job2.a5_ml_entry_leg2) ? `Entry leg 2 (50%): ${formatPrice(job2.a5_ml_entry_leg2)}` : null,
    Number.isFinite(job2.a5_ml_stop) ? `Stop: ${formatPrice(job2.a5_ml_stop)}` : null,
    Number.isFinite(job2.a5_stop_k_atr) ? `Approach ATR buffer: ${job2.a5_stop_k_atr.toFixed(2)}× 2h ATR` : null,
    Number.isFinite(job2.a5_size_mult) ? `Constant-rupee position size: ${job2.a5_size_mult.toFixed(2)}×` : null,
    Number.isFinite(job2.a5_p_bad) ? `Bad-entry risk: ${fmtPct(job2.a5_p_bad, 1)}` : null,
    job2.a5_expiry_reason ? `Order status: ${job2.a5_expiry_reason}` : null,
  ].filter(Boolean).join('\n')

  const exitTooltip = job2.has_exit
    ? [
        `Policy: ${job2.exit_policy || 'P3_STAGED_RUNNER'} (${job2.exit_action || '—'})`,
        job2.exit_label ? `Action: ${job2.exit_label}` : null,
        Number.isFinite(job2.runner_score) ? `Runner score: ${(job2.runner_score * 100).toFixed(1)}%` : null,
        Number.isFinite(job2.p_150_given_t1) ? `P(1.5x | T1): ${fmtPct(job2.p_150_given_t1, 1)}` : null,
        Number.isFinite(job2.p_200_given_t1) ? `P(2.0x | T1): ${fmtPct(job2.p_200_given_t1, 1)}` : null,
        Number.isFinite(job2.p_250_given_t1) ? `P(2.5x | T1): ${fmtPct(job2.p_250_given_t1, 1)}` : null,
        Number.isFinite(job2.plan_r_fixed_100) ? `Fixed T1 Plan R: ${fmtSignedR(job2.plan_r_fixed_100)} → Exit Plan R: ${fmtSignedR(job2.exit_plan_r)}` : null,
        Number.isFinite(job2.live_r_fixed_100) ? `Fixed T1 Live R: ${fmtSignedR(job2.live_r_fixed_100)} → Exit Live R: ${fmtSignedR(job2.exit_live_r)}` : null,
      ].filter(Boolean).join('\n')
    : ''

  const curveText = job2.has_exit
    ? `0.75x ${fmtPct(job2.p_075_t1)} · 1x ${fmtPct(job2.p_100_t1)} · 1.5x ${fmtPct(job2.p_150_t1)} · 2x ${fmtPct(job2.p_200_t1)} · 2.5x ${fmtPct(job2.p_250_t1)}`
    : ''

  const curveTooltip = job2.has_exit
    ? [
        isV2
          ? 'Monotonic Pre-Stop Upside Survival Curve (anchored strictly to Causal Bounce V4 on A5-R levels):'
          : 'Monotonic Pre-Stop Upside Survival Curve (at return-bar close):',
        `P(0.75x T1): ${fmtPct(job2.p_075_t1, 1)}`,
        `P(1.00x T1): ${fmtPct(job2.p_100_t1, 1)}`,
        `P(1.50x T1): ${fmtPct(job2.p_150_t1, 1)}  [|T1: ${fmtPct(job2.p_150_given_t1, 1)}]`,
        `P(2.00x T1): ${fmtPct(job2.p_200_t1, 1)}  [|T1: ${fmtPct(job2.p_200_given_t1, 1)}]`,
        `P(2.50x T1): ${fmtPct(job2.p_250_t1, 1)}  [|T1: ${fmtPct(job2.p_250_given_t1, 1)}]`,
        Number.isFinite(job2.mfe_r_q25) && Number.isFinite(job2.mfe_r_q50) && Number.isFinite(job2.mfe_r_q75)
          ? `Pre-stop MFE quantiles: q25 ${job2.mfe_r_q25.toFixed(2)}R / q50 ${job2.mfe_r_q50.toFixed(2)}R / q75 ${job2.mfe_r_q75.toFixed(2)}R`
          : null,
      ].filter(Boolean).join('\n')
    : ''

  let exitBadgeText = ''
  if (job2.has_exit) {
    if (job2.is_runner && Number.isFinite(job2.runner_cap_mult)) {
      const stagedTag = String(job2.exit_action || '').startsWith('staged') ? 'Staged ' : 'Step-Trail '
      exitBadgeText = `${stagedTag}→ ${job2.runner_cap_mult.toFixed(1)}x T1`
    } else {
      exitBadgeText = job2.exit_label || 'Exit 100% @ T1'
    }
    if (takenSkip) exitBadgeText += isV2 ? ' (Causal skip)' : ' (V3 skip)'
  }

  return (
    <div className="job2-bar">
      <span className="outcome-tag j2-head" title={`Read-only overlay · ${headName} · ${splitText}`}>
        {headName} · {splitText}
      </span>

      {/* Bad-entry skip gate */}
      {Number.isFinite(job2.a5_p_bad) && (
        <span className={`outcome-tag ${skipFlag ? 'j2-warn' : 'j2-clean'}`} title={a5Tooltip}>
          {skipFlag ? `Skip Risk ${fmtPct(job2.a5_p_bad, 1)}` : `Entry OK (${fmtPct(job2.a5_p_bad, 1)})`}
        </span>
      )}

      {/* A5 / A5-R Entry, Stop, Approach-ATR & Constant-Rupee Size */}
      {Number.isFinite(job2.a5_ml_entry) && Number.isFinite(job2.a5_ml_stop) && (
        <span className="outcome-tag j2-a5" title={a5Tooltip}>
          {isV2 ? 'A5-R' : 'A5'} E {formatPrice(job2.a5_ml_entry)}
          {Number.isFinite(job2.a5_ml_entry_leg2) ? `/${formatPrice(job2.a5_ml_entry_leg2)}` : ''}
          {' · SL '}
          {formatPrice(job2.a5_ml_stop)}
          {Number.isFinite(job2.a5_stop_k_atr) ? ` (${job2.a5_stop_k_atr.toFixed(2)}×ATR)` : ''}
        </span>
      )}

      {Number.isFinite(job2.a5_size_mult) && (
        <span
          className="outcome-tag flat"
          title="Constant-rupee position size multiplier relative to median risk (wider SL -> smaller size, same rupee risk)"
        >
          Size {job2.a5_size_mult.toFixed(2)}×
        </span>
      )}

      {/* Sweep-Risk % (replaces noisy Bounce MID band per Fix 5!) */}
      {Number.isFinite(job2.a5_p_sweep) && (
        <span
          className={`outcome-tag ${job2.a5_p_sweep >= 0.55 ? 'j2-chased' : 'j2-bounce'}`}
          title="Calibrated probability that a winning bounce sweeps below true_zone_low before reaching T1"
        >
          Sweep Risk {fmtPct(job2.a5_p_sweep, 0)}
        </span>
      )}

      {/* Closed-loop Causal Bounce-Back V4 badge (scored strictly on A5-R's actual levels!) */}
      {isV2 && Number.isFinite(job2.cb_p_bounce) && (
        <span
          className={`outcome-tag ${job2.cb_taken === 1 ? 'j2-runner' : 'j2-muted'}`}
          title="Closed-Loop Causal Bounce-Back V4 probability computed strictly on A5-R's actual Entry/SL/Target (zero manual levels)"
        >
          Causal {(job2.cb_p_bounce * 100).toFixed(1)}% · {job2.cb_tier || (job2.cb_taken === 1 ? 'taken' : 'SKIP')}
        </span>
      )}

      {/* Exit Engine, Survival Curve, Reversal Risk, MFE, Live Slippage */}
      {job2.has_exit ? (
        <>
          <span
            className={`outcome-tag ${
              takenSkip ? 'j2-muted' : (job2.is_runner ? 'j2-runner' : 'j2-cap')
            }`}
            title={exitTooltip}
          >
            {exitBadgeText}
          </span>

          <span className="outcome-tag j2-curve" title={curveTooltip}>
            {curveText}
          </span>

          {Number.isFinite(job2.p_rev_given_be1r) && (
            <span
              className={`outcome-tag ${revBandClass(job2.rev_risk_band)}`}
              title="P(stop loss after reaching +1R) — reversal risk if held without lock"
            >
              Rev {shortRevBand(job2.rev_risk_band)} {fmtPct(job2.p_rev_given_be1r, 0)}
            </span>
          )}

          {Number.isFinite(job2.mfe_r_q50) && (
            <span className="outcome-tag flat" title={curveTooltip}>
              MFE q50 {job2.mfe_r_q50.toFixed(2)}R
            </span>
          )}

          {job2.close_le_stop ? (
            <span
              className="outcome-tag j2-warn"
              title="Return bar closed at or below Stop Loss — live next-bar entry skipped"
            >
              Return Closed ≤ SL
            </span>
          ) : Number.isFinite(job2.touch_slip_r) && (
            <span
              className={`outcome-tag ${job2.clean_live_entry ? 'j2-clean' : 'j2-chased'}`}
              title="Causal return-bar close distance above plan entry (Clean <= +0.75R vs Chased > +0.75R)"
            >
              {job2.clean_live_entry ? 'Live Clean' : 'Live Chased'} {fmtSignedR(job2.touch_slip_r)}
            </span>
          )}

          {(Number.isFinite(job2.exit_plan_r) || Number.isFinite(job2.exit_live_r)) && (
            <span className="job2-realized" title={exitTooltip}>
              Plan {fmtSignedR(job2.exit_plan_r)}
              {Number.isFinite(job2.exit_live_r) ? ` · Live ${fmtSignedR(job2.exit_live_r)}` : ''}
            </span>
          )}
        </>
      ) : (
        <span className="job2-empty">
          {job2.a5_expiry_reason && job2.a5_expiry_reason !== 'touched' && job2.a5_expiry_reason !== 'filled'
            ? `Order ${job2.a5_expiry_reason.replace(/_/g, ' ')} (zombie fill avoided)`
            : 'Entry/SL draft only (zone did not fill / no return-bar exit score)'}
        </span>
      )}
    </div>
  )
}
