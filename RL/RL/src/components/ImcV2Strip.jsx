import { formatPrice } from '../data/format'

function fmtPct(value, digits = 1) {
  if (!Number.isFinite(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

function fmtSignedR(value) {
  if (!Number.isFinite(value)) return '—'
  return `${value >= 0 ? '+' : ''}${value.toFixed(2)}R`
}

function fmtSigned(value, digits = 2) {
  if (!Number.isFinite(value)) return '—'
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`
}

/**
 * Compact read-only V2 Inter-Model Communication (Phases A–D + Stage 2 ML) strip.
 */
export default function ImcV2Strip({ imc, zone }) {
  if (!zone) return null

  if (!imc) {
    return (
      <div className="job2-bar">
        <span className="outcome-tag j2-head">V2 IMC</span>
        <span className="job2-empty">
          No pre-2024 V2 IMC record for this zone (read-only OOF records cover 2016–2023 filled zones).
        </span>
      </div>
    )
  }

  const tier = imc.struct_tier || 'SKIP'
  const isStdOrAplus = tier === 'A+' || tier === 'STD'
  const isActionable = imc.is_actionable_l1 === 1
  const weakSector = Number.isFinite(imc.sec_peer_rs_20d) && imc.sec_peer_rs_20d < 0
  const rollover = imc.is_sec_rollover_1_2 === 1
  const blackout = imc.earn_blackout_flag === 1
  const pead = imc.pead_window_flag === 1
  const tailVetoP4 = imc.veto_t10_p4_sc === 1
  const tailVetoP3 = imc.veto_t10_p3_sc === 1
  const takeP4 = imc.t11_take_p4 === 1
  const takeP3 = imc.t11_take_p3 === 1

  const htfLabel =
    imc.htf_ltf_inside_w_frac > 0
      ? 'Weekly Overlap'
      : imc.htf_d_anchor_is_mature_fresh === 1
        ? 'Mature Daily Fresh'
        : imc.htf_d_anchor_is_coformed === 1
          ? 'Co-formed Trap'
          : '2h Only'
  const htfClass =
    imc.htf_ltf_inside_w_frac > 0 || imc.htf_d_anchor_is_mature_fresh === 1
      ? 'j2-clean'
      : imc.htf_d_anchor_is_coformed === 1
        ? 'j2-warn'
        : 'flat'

  const phaseDTooltip = [
    'Phase D Orthogonal NSE Feeds (strictly < bar date):',
    `Delivery Z20: ${fmtSigned(imc.deliv_pct_z20)} | Birth Conv: ${fmtSigned(imc.deliv_birth_conviction)} | Rupee Ratio: ${Number.isFinite(imc.deliv_rupee_ratio_20d) ? imc.deliv_rupee_ratio_20d.toFixed(2) + 'x' : '—'}`,
    `SEBI Reg-29 Blackout (<=2d): ${blackout ? 'YES' : 'No'} (days to next: ${Number.isFinite(imc.earn_days_to_next) ? imc.earn_days_to_next.toFixed(0) : '—'})`,
    `PEAD Window (1–15d): ${pead ? 'YES' : 'No'} | Last Earnings Gap: ${fmtSigned(imc.last_earnings_gap_datr)} dATR`,
    `FII Flow Z20 (FAO OI proxy): ${fmtSigned(imc.fii_net_z20)} | DII Absorb: ${fmtSigned(imc.dii_absorb_ratio)}`,
  ].join('\n')

  const mlTooltip = [
    'Stage 2 ML Upgrades (T9 Ranker + T10 Tail-Risk Veto + T11 Combo):',
    `Entry (Mode L1): ${Number.isFinite(imc.live_entry_wide) ? formatPrice(imc.live_entry_wide) : '—'} | Stop (2.5x dATR): ${Number.isFinite(imc.stop_price_wide) ? formatPrice(imc.stop_price_wide) : '—'}`,
    `T11 Calibrated P(Win): P4=${fmtPct(imc.t11_p_p4)} | P3_25=${fmtPct(imc.t11_p_p3)}`,
    `T9 Ranker Score: P4=${fmtSigned(imc.t9_s_p4)} | P3_25=${fmtSigned(imc.t9_s_p3)}`,
    `T10 Tail-Risk Veto (Fast-SL + q80 MAE): P4=${tailVetoP4 ? 'VETO' : 'OK'} | P3=${tailVetoP3 ? 'VETO' : 'OK'}`,
    `Realized Outcomes (25 bps):`,
    `  P4_DECOUPLED: ${fmtSignedR(imc.r25_p4_dec_25)} (${imc.exit_reason_p4_dec_25 || '—'}, ${imc.dur_bars_p4_dec_25 ?? '—'}b)`,
    `  P3_25 Runner: ${fmtSignedR(imc.r25_p3_25)} (${imc.exit_reason_p3_25 || '—'}, ${imc.dur_bars_p3_25 ?? '—'}b)`,
    `  Run #6 Base : ${fmtSignedR(imc.r25_wide)} (${imc.exit_reason_wide || '—'})`,
  ].join('\n')

  const sectorTooltip = [
    `Sector: ${imc.sector || '—'}`,
    `Leave-One-Out Sector RS (20d): ${fmtSigned(imc.sec_peer_rs_20d)}`,
    `Portfolio Cap: ${weakSector ? 'Weak Sector -> Max-1 Open' : 'Normal Sector -> Max-2 Open'}`,
    `Peer Rollover (1–2 peers): ${rollover ? 'YES (caution)' : 'No'}`,
  ].join('\n')

  return (
    <div className="job2-bar">
      <span className="outcome-tag j2-head" title="Read-only V2 Inter-Model Communication (Phases A–D + Stage 2 ML)">
        V2 IMC · {imc.return_year || 'OOF'}
      </span>

      <span className={`outcome-tag ${isStdOrAplus ? 'j2-clean' : 'j2-warn'}`} title={`Mode L1 Actionable: ${isActionable ? 'YES' : 'NO'}`}>
        Tier {tier}{!isActionable ? ' (Blocked)' : ''}
      </span>

      <span className={`outcome-tag ${htfClass}`} title={`HTF Daily Supply Proximity: ${Number.isFinite(imc.htf_d_supply_proximity) ? imc.htf_d_supply_proximity.toFixed(2) : '—'}`}>
        HTF: {htfLabel}
      </span>

      <span className={`outcome-tag ${weakSector || rollover ? 'j2-chased' : 'j2-clean'}`} title={sectorTooltip}>
        {imc.sector || 'SEC'} · {weakSector ? 'Cap1' : 'Cap2'}{rollover ? ' · Rollover' : ''}
      </span>

      <span className={`outcome-tag ${blackout ? 'j2-warn' : 'flat'}`} title={phaseDTooltip}>
        {blackout ? 'NSE: EARN BLACKOUT' : `NSE: Deliv ${fmtSigned(imc.deliv_pct_z20, 1)}σ · FII ${fmtSigned(imc.fii_net_z20, 1)}σ`}
      </span>

      {isActionable && (
        <span className={`outcome-tag ${tailVetoP4 || tailVetoP3 ? 'j2-warn' : 'j2-clean'}`} title={mlTooltip}>
          {tailVetoP4 || tailVetoP3 ? 'T10 Tail Veto' : `T11 P4 ${fmtPct(imc.t11_p_p4, 0)} / P3 ${fmtPct(imc.t11_p_p3, 0)}`}
        </span>
      )}

      {isActionable && (
        <span className={`outcome-tag ${takeP4 || takeP3 ? 'j2-clean' : 'flat'}`} title={mlTooltip}>
          {takeP4 && takeP3
            ? 'TAKE P4+P3'
            : takeP3
              ? 'TAKE P3_25'
              : takeP4
                ? 'TAKE P4_DEC'
                : 'SKIP'}
        </span>
      )}

      {Number.isFinite(imc.r25_p4_dec_25) && (
        <span className={`outcome-tag ${imc.r25_p4_dec_25 > 0 ? 'j2-clean' : 'j2-warn'}`} title={mlTooltip}>
          P4d {fmtSignedR(imc.r25_p4_dec_25)} · P3 {fmtSignedR(imc.r25_p3_25)}
        </span>
      )}
    </div>
  )
}
