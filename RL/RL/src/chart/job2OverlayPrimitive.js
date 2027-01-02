/**
 * Read-only Job 2 / Testing Job 2 (Closed-Loop V2) chart overlay primitive.
 *
 * Draws clean, non-interactive visual layers alongside the draggable LongPositionPrimitive:
 *   - Dashed A5 / A5-R Entry (plus optional 2nd dashed leg for 50/50 scale-in)
 *   - Dashed A5 / A5-R Approach-ATR Stop Loss (with ATR multiple tag when available)
 *   - Dashed upside survival ladder (1.5x T1, 2.0x T1) + active Runner Cap (2.5x / 3.0x T1)
 *
 * Note (Fix 5): The noisy turnaround-low ("Bounce MID") band was removed; sweep risk is now
 * shown cleanly as a calibrated percentage badge in Job2Strip.
 */

import { formatPrice } from '../data/format'
import { LEFT_PAD } from './seriesData'

const FONT = "-apple-system, BlinkMacSystemFont, 'Trebuchet MS', Roboto, sans-serif"

const A5_ENTRY_COLOR = '#4f46e5'
const A5_ENTRY_LEG2_COLOR = '#6366f1'
const A5_ENTRY_SKIP_COLOR = '#dc2626'
const A5_STOP_COLOR = '#d97706'
const T150_COLOR = 'rgba(13, 148, 136, 0.85)'
const T200_COLOR = 'rgba(5, 150, 105, 0.85)'
const RUNNER_COLOR = '#047857'

function round(value) {
  return Math.round(value)
}

function hairline(pixelRatio, scale = 1) {
  return Math.max(1, Math.round(pixelRatio * 0.55 * scale) || 1)
}

function resolveSpan(chart, overlay, horizontal) {
  const anchorFrom = Number.isFinite(overlay.focus) ? overlay.focus : overlay.from
  const anchorTo = overlay.to
  if (!Number.isFinite(anchorFrom) || !Number.isFinite(anchorTo)) return null

  let x1 = chart.timeScale().logicalToCoordinate(LEFT_PAD + anchorFrom)
  const x2 = chart.timeScale().logicalToCoordinate(LEFT_PAD + anchorTo)
  if (x1 == null || x2 == null) return null

  let left = round(Math.min(x1, x2) * horizontal)
  let right = round(Math.max(x1, x2) * horizontal)

  if (right - left < round(80 * horizontal) && Number.isFinite(overlay.from)) {
    const fallbackX1 = chart.timeScale().logicalToCoordinate(LEFT_PAD + overlay.from)
    if (fallbackX1 != null) {
      x1 = fallbackX1
      left = round(Math.min(x1, x2) * horizontal)
      right = round(Math.max(x1, x2) * horizontal)
    }
  }
  if (right <= left + 2) return null
  return { left, right }
}

function drawDashedLine(context, left, right, y, color, dash, pixelRatio, scale = 1) {
  const width = hairline(pixelRatio, scale)
  context.save()
  context.strokeStyle = color
  context.lineWidth = width
  context.setLineDash(dash.map((d) => Math.max(1, round(d * pixelRatio))))
  context.beginPath()
  const yAligned = Math.round(y) + (width % 2 === 1 ? 0.5 : 0)
  context.moveTo(left, yAligned)
  context.lineTo(right, yAligned)
  context.stroke()
  context.restore()
}

function drawRightPill(context, rightX, y, text, color, horizontal, vertical, bold = false) {
  const fontSize = Math.max(10, Math.round(10.5 * vertical))
  context.save()
  context.font = `${bold ? 700 : 600} ${fontSize}px ${FONT}`
  context.textBaseline = 'middle'
  const textWidth = context.measureText(text).width
  const padX = round(5 * horizontal)
  const padY = round(2.5 * vertical)
  const boxH = fontSize + padY * 2
  const boxW = textWidth + padX * 2
  const boxX = rightX - boxW
  const boxY = Math.round(y - boxH / 2)
  const radius = Math.max(2, round(3 * horizontal))

  context.fillStyle = 'rgba(255, 255, 255, 0.92)'
  context.strokeStyle = color
  context.lineWidth = Math.max(1, Math.round(horizontal * 0.6))
  context.beginPath()
  if (typeof context.roundRect === 'function') {
    context.roundRect(boxX, boxY, boxW, boxH, radius)
  } else {
    context.rect(boxX, boxY, boxW, boxH)
  }
  context.fill()
  context.stroke()

  context.fillStyle = color
  context.fillText(text, boxX + padX, Math.round(y) + 0.5)
  context.restore()
}

class Job2LinesRenderer {
  constructor(source) {
    this.source = source
  }

  draw(target) {
    const { chart, series, overlay } = this.source
    if (!chart || !series || !overlay) return

    target.useBitmapCoordinateSpace((scope) => {
      const { context, horizontalPixelRatio: h, verticalPixelRatio: v, bitmapSize } = scope
      const span = resolveSpan(chart, overlay, h)
      if (!span || span.right < 0 || span.left > bitmapSize.width) return

      const paneRight = bitmapSize.width
      const paneHeight = bitmapSize.height
      const pad = round(6 * h)
      const pillRightX = Math.min(span.right - pad, paneRight - pad)
      const showPills = pillRightX > span.left + round(40 * h)

      const isV2 = overlay.version === 'testing_v2'
      const pfx = isV2 ? 'A5-R' : 'J2 A5'
      const pills = []

      const pushLine = (price, text, color, dash, scale = 1, bold = false) => {
        if (!Number.isFinite(price)) return
        const coord = series.priceToCoordinate(price)
        if (coord == null) return
        const y = round(coord * v)
        if (y < -40 || y > paneHeight + 40) return
        drawDashedLine(context, span.left, span.right, y, color, dash, h, scale)
        if (showPills && y >= round(10 * v) && y <= paneHeight - round(10 * v)) {
          pills.push({ y, text, color, bold })
        }
      }

      // 1. Entry (single limit or 50/50 scale-in leg 1 + leg 2)
      if (Number.isFinite(overlay.a5_ml_entry)) {
        const isSkip = overlay.a5_skip_pred === 1
        const legTag = Number.isFinite(overlay.a5_ml_entry_leg2) ? ' E1 (50%)' : ' Entry'
        const tag = isSkip
          ? `${pfx}${legTag} ${formatPrice(overlay.a5_ml_entry)} · SKIP RISK`
          : `${pfx}${legTag} ${formatPrice(overlay.a5_ml_entry)}`
        pushLine(
          overlay.a5_ml_entry,
          tag,
          isSkip ? A5_ENTRY_SKIP_COLOR : A5_ENTRY_COLOR,
          [5, 4],
          1.15,
          isSkip,
        )
      }
      if (Number.isFinite(overlay.a5_ml_entry_leg2)) {
        pushLine(
          overlay.a5_ml_entry_leg2,
          `${pfx} E2 (50%) ${formatPrice(overlay.a5_ml_entry_leg2)}`,
          A5_ENTRY_LEG2_COLOR,
          [3, 4],
          0.95,
          false,
        )
      }

      // 2. Stop Loss (with approach-ATR multiplier when available in testing_v2)
      if (Number.isFinite(overlay.a5_ml_stop)) {
        const kTag = Number.isFinite(overlay.a5_stop_k_atr)
          ? ` (${overlay.a5_stop_k_atr.toFixed(2)}×ATR)`
          : ''
        pushLine(
          overlay.a5_ml_stop,
          `${pfx} SL ${formatPrice(overlay.a5_ml_stop)}${kTag}`,
          A5_STOP_COLOR,
          [5, 4],
          1.15,
          false,
        )
      }

      // 2b. A5-R T1 target line (shown clearly in testing_v2 so Entry / SL / T1 are all visible)
      if (isV2 && Number.isFinite(overlay.a5_ml_target)) {
        const p100 = Number.isFinite(overlay.p_100_t1) ? ` (${Math.round(overlay.p_100_t1 * 100)}%)` : ''
        pushLine(
          overlay.a5_ml_target,
          `A5-R T1 ${formatPrice(overlay.a5_ml_target)}${p100}`,
          '#0891b2',
          [5, 3],
          1.15,
          false,
        )
      }

      // 3. Upside Survival Ladder + Runner Cap (built on A5-R's actual levels in testing_v2)
      if (overlay.has_exit) {
        const pct = (prob) => (Number.isFinite(prob) ? ` (${Math.round(prob * 100)}%)` : '')
        if (Number.isFinite(overlay.t150)) {
          pushLine(
            overlay.t150,
            `1.5x T1 ${formatPrice(overlay.t150)}${pct(overlay.p_150_t1)}`,
            T150_COLOR,
            [4, 4],
            1.0,
            false,
          )
        }
        if (Number.isFinite(overlay.t200)) {
          pushLine(
            overlay.t200,
            `2.0x T1 ${formatPrice(overlay.t200)}${pct(overlay.p_200_t1)}`,
            T200_COLOR,
            [4, 4],
            1.0,
            false,
          )
        }
        if (
          overlay.is_runner
          && Number.isFinite(overlay.runner_cap_price)
          && Number.isFinite(overlay.runner_cap_mult)
          && Math.abs(overlay.runner_cap_mult - 1.5) > 0.05
          && Math.abs(overlay.runner_cap_mult - 2.0) > 0.05
        ) {
          const skipNote = overlay.v3_taken === 0 ? ' · skip' : ''
          pushLine(
            overlay.runner_cap_price,
            `Runner ${overlay.runner_cap_mult.toFixed(1)}x ${formatPrice(overlay.runner_cap_price)}${skipNote}`,
            RUNNER_COLOR,
            [6, 3],
            1.35,
            true,
          )
        }
      }

      if (!pills.length) return

      pills.sort((a, b) => a.y - b.y)
      const minGap = round(17 * v)
      for (let i = 1; i < pills.length; i += 1) {
        if (pills[i].y - pills[i - 1].y < minGap) {
          pills[i].y = pills[i - 1].y + minGap
        }
      }

      for (const pill of pills) {
        if (pill.y > paneHeight - round(8 * v)) continue
        drawRightPill(context, pillRightX, pill.y, pill.text, pill.color, h, v, pill.bold)
      }
    })
  }
}

class Job2LinesPaneView {
  constructor(source) {
    this.source = source
    this.paneRenderer = new Job2LinesRenderer(source)
  }

  zOrder() {
    return 'normal'
  }

  renderer() {
    return this.paneRenderer
  }
}

export class Job2OverlayPrimitive {
  constructor() {
    this.overlay = null
    this.chart = null
    this.series = null
    this.requestUpdate = () => {}
    this.linesView = new Job2LinesPaneView(this)
  }

  attached({ chart, series, requestUpdate }) {
    this.chart = chart
    this.series = series
    this.requestUpdate = requestUpdate
  }

  detached() {
    this.chart = null
    this.series = null
    this.overlay = null
  }

  setOverlay(overlay) {
    this.overlay = overlay || null
    this.requestUpdate()
  }

  clear() {
    this.overlay = null
    this.requestUpdate()
  }

  updateAllViews() {}

  paneViews() {
    return [this.linesView]
  }
}
