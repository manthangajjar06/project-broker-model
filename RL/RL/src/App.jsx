import { useEffect, useMemo, useState } from 'react'
import modelText from './model/model.txt?raw'
import ChartStage from './chart/ChartStage'
import Footprint from './components/Footprint'
import Job2Strip from './components/Job2Strip'
import ImcV2Strip from './components/ImcV2Strip'
import Legend from './components/Legend'
import ManualLabel from './components/ManualLabel'
import OutcomeReview from './components/OutcomeReview'
import SymbolSearch from './components/SymbolSearch'
import { parseCsv } from './data/csv'
import {
  buildLabelableZones,
  loadReviewed,
  reviewKey,
  reviewedMapFromRows,
} from './data/labelZones'
import { loadOutcomes, outcomesForSymbol } from './data/outcomes'
import { displaySymbol, formatPrice, formatSigned, intervalLabel, tone } from './data/format'
import './styles/app.css'

export default function App() {
  const [symbols, setSymbols] = useState([])
  const [selected, setSelected] = useState(null)
  const [bars, setBars] = useState([])
  const [activeIndex, setActiveIndex] = useState(-1)
  const [catalogState, setCatalogState] = useState('loading')
  const [loadedFile, setLoadedFile] = useState('')
  const [error, setError] = useState('')
  const [allOutcomes, setAllOutcomes] = useState([])
  const [outcomeIndex, setOutcomeIndex] = useState(0)
  const [reviewMode, setReviewMode] = useState(false)
  const [labelMode, setLabelMode] = useState(true)
  const [showJob2, setShowJob2] = useState(true)
  const [showImcV2, setShowImcV2] = useState(true)
  const [imcV2Rows, setImcV2Rows] = useState([])
  const [job2Source, setJob2Source] = useState('auto')
  const [hasTestingV2, setHasTestingV2] = useState(false)
  const [blindMode, setBlindMode] = useState(false)
  const [labelIndex, setLabelIndex] = useState(0)
  const [prices, setPrices] = useState({ entry: '', stop: '', target: '' })
  const [reviewedRows, setReviewedRows] = useState([])

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/symbols', { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error('Could not read the symbol list')
        return response.json()
      })
      .then((list) => {
        setSymbols(list)
        setCatalogState('ready')
        setSelected(list.find((item) => item.symbol === 'RELIANCE') ?? list[0] ?? null)
        if (!list.length) setError('No CSV files found in the data folder.')
      })
      .catch((reason) => {
        if (reason?.name === 'AbortError') return
        setCatalogState('ready')
        setError(reason instanceof Error ? reason.message : 'Could not read the symbol list')
      })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    loadOutcomes(controller.signal)
      .then((rows) => setAllOutcomes(rows))
      .catch((reason) => {
        if (reason?.name === 'AbortError') return
        console.warn(reason)
      })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!selected) return undefined
    const controller = new AbortController()
    const file = selected.file
    let active = true
    fetch(`/api/csv/${encodeURIComponent(file)}`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`Could not load ${selected.symbol}`)
        return response.text()
      })
      .then((text) => {
        if (!active) return
        const parsed = parseCsv(text)
        if (!parsed.length) throw new Error(`${selected.symbol} has no candles`)
        setBars(parsed)
        setActiveIndex(parsed.length - 1)
        setLoadedFile(file)
        setError('')
      })
      .catch((reason) => {
        if (!active || reason?.name === 'AbortError') return
        setError(reason instanceof Error ? reason.message : `Could not load ${selected.symbol}`)
      })
    return () => {
      active = false
      controller.abort()
    }
  }, [selected])

  const symbolOutcomes = useMemo(
    () => outcomesForSymbol(allOutcomes, selected?.symbol),
    [allOutcomes, selected],
  )

  const labelZones = useMemo(
    () => (labelMode ? buildLabelableZones(bars, modelText) : []),
    [bars, labelMode],
  )

  useEffect(() => {
    setOutcomeIndex(0)
  }, [selected?.symbol, symbolOutcomes.length])

  useEffect(() => {
    setLabelIndex(0)
  }, [selected?.symbol, labelZones.length])

  useEffect(() => {
    if (!selected?.symbol || !labelMode) {
      setReviewedRows([])
      return undefined
    }
    const controller = new AbortController()
    loadReviewed(selected.symbol, controller.signal, job2Source)
      .then((rows) => {
        setHasTestingV2(rows.hasTestingV2 === true)
        setReviewedRows(rows)
      })
      .catch((reason) => {
        if (reason?.name === 'AbortError') return
        console.warn(reason)
        setReviewedRows([])
      })
    return () => controller.abort()
  }, [selected?.symbol, labelMode, job2Source])

  const reviewedMap = useMemo(() => reviewedMapFromRows(reviewedRows), [reviewedRows])

  useEffect(() => {
    const zone = labelZones[labelIndex]
    if (!zone) {
      setPrices({ entry: '', stop: '', target: '' })
      return
    }

    const saved = reviewedMap.get(
      reviewKey(selected?.symbol, zone.zone_start, zone.zone_end),
    )

    // Prefer previously saved prices when this zone was already reviewed.
    if (saved && [saved.entry, saved.stop, saved.target].every(Number.isFinite)) {
      let entry = Number(saved.entry)
      let stop = Number(saved.stop)
      let target = Number(saved.target)
      if (!(stop < entry)) {
        const gap = Math.max(Math.abs(stop) * 1e-4, 0.01)
        entry = stop + gap
      }
      if (!(target > entry)) {
        target = entry + Math.max(entry - stop, 0.01)
      }
      setPrices({
        entry: entry.toFixed(2),
        stop: stop.toFixed(2),
        target: target.toFixed(2),
      })
      return
    }

    let entry = zone.suggested_entry
    let stop = zone.suggested_stop
    let target = zone.hint_target
    // Keep a drawable long box even when §15 raw entry sits at/below stop.
    if (Number.isFinite(entry) && Number.isFinite(stop) && !(stop < entry)) {
      const gap = Math.max(Math.abs(stop) * 1e-4, 0.01)
      entry = stop + gap
    }
    if (Number.isFinite(entry) && Number.isFinite(stop) && !(Number.isFinite(target) && target > entry)) {
      target = entry + Math.max(entry - stop, 0.01)
    }

    setPrices({
      entry: entry != null && Number.isFinite(Number(entry)) ? Number(entry).toFixed(2) : '',
      stop: stop != null && Number.isFinite(Number(stop)) ? Number(stop).toFixed(2) : '',
      target: target != null && Number.isFinite(Number(target)) ? Number(target).toFixed(2) : '',
    })
  }, [labelZones, labelIndex, reviewedMap, selected?.symbol])

  useEffect(() => {
    const name = selected?.symbol ?? 'Chart'
    document.title = `${name} · 2h`
  }, [selected])

  const last = bars.length ? bars[bars.length - 1] : null
  const previous = bars.length > 1 ? bars[bars.length - 2] : null
  const change = last && previous ? last.close - previous.close : 0
  const changePercent = previous?.close ? (change / previous.close) * 100 : 0
  const loadedName = displaySymbol(last?.symbol) || selected?.symbol || ''
  const loading = catalogState === 'loading' || Boolean(selected && loadedFile !== selected.file && !error)
  const reviewRow = reviewMode && !labelMode && symbolOutcomes.length
    ? symbolOutcomes[outcomeIndex]
    : null
  const labelZone = labelMode && labelZones.length ? labelZones[labelIndex] : null
  useEffect(() => {
    if (!selected?.symbol || !labelMode || !showImcV2) {
      setImcV2Rows([])
      return
    }
    const controller = new AbortController()
    fetch(`/api/imc-v2?symbol=${encodeURIComponent(selected.symbol)}`, { signal: controller.signal })
      .then((res) => (res.ok ? res.json() : { rows: [] }))
      .then((data) => setImcV2Rows(Array.isArray(data?.rows) ? data.rows : []))
      .catch(() => {
        if (!controller.signal.aborted) setImcV2Rows([])
      })
    return () => controller.abort()
  }, [selected?.symbol, labelMode, showImcV2])

  const imcV2Map = useMemo(() => {
    const map = new Map()
    for (const row of imcV2Rows) {
      map.set(`${String(row.symbol || '').toUpperCase()}|${row.zone_start}|${row.zone_end}`, row)
    }
    return map
  }, [imcV2Rows])

  const currentReviewed = labelZone
    ? reviewedMap.get(reviewKey(selected?.symbol, labelZone.zone_start, labelZone.zone_end))
    : null
  const currentJob2 = currentReviewed?.job2 ?? null
  const currentImcV2 = labelZone
    ? imcV2Map.get(`${String(selected?.symbol || '').toUpperCase()}|${labelZone.zone_start}|${labelZone.zone_end}`) ?? null
    : null
  const labelLevel = (() => {
    if (!labelZone) return null
    const lastBar = Math.max(bars.length - 1, 0)
    const zoneStart = Number.isFinite(labelZone.zone_start)
      ? labelZone.zone_start
      : (Number.isFinite(labelZone.from) ? labelZone.from : 0)
    const decision = Number.isFinite(labelZone.markerIndex)
      ? labelZone.markerIndex
      : (Number.isFinite(labelZone.zone_end) ? labelZone.zone_end : zoneStart)
    // Path window after the decision (same +40 as before).
    const pathEnd = Math.min(decision + 40, lastBar)
    // First zone retest, if known — keep the box covering that too.
    const touchEnd = Number.isFinite(labelZone.to) ? Math.min(labelZone.to, lastBar) : pathEnd
    // Extra bars before leg-in so the impulse into the zone stays visible.
    const LEG_IN_LOOKBACK = 18
    const boxTo = blindMode ? decision : Math.max(pathEnd, touchEnd)
    return {
      // Behind the zone (leg-in + lookback) AND forward into the path.
      from: Math.max(0, zoneStart - LEG_IN_LOOKBACK),
      to: boxTo,
      // Camera / crosshair stay on the decision candle, not the left edge.
      focus: decision,
      // UOC = base candle (leg-in + 1). Marker sits under its low.
      uocIndex: zoneStart + 1,
      uocLow: Number.isFinite(labelZone.uoc_low) ? labelZone.uoc_low : null,
      zoneKey: `${labelZone.zone_start}-${labelZone.zone_end}-${labelZone.decided_at}`,
      entry: Number(prices.entry),
      stop: Number(prices.stop),
      target: Number(prices.target),
    }
  })()

  // Blind Labeling Mode (Fix 7): strictly hide bars > zone_end so future wicks cannot bias new labels.
  const chartBars = useMemo(() => {
    if (blindMode && labelMode && labelLevel && Number.isFinite(labelLevel.focus)) {
      return bars.slice(0, labelLevel.focus + 1)
    }
    return bars
  }, [bars, blindMode, labelMode, labelLevel])

  const chartSeriesKey = blindMode && labelMode && labelLevel && Number.isFinite(labelLevel.focus)
    ? `${loadedFile}|blind:${labelLevel.focus}`
    : loadedFile

  const legendIndex = chartBars.length ? Math.min(activeIndex, chartBars.length - 1) : -1

  const labelFrom = labelLevel?.from
  const labelFocus = labelLevel?.focus
  const labelTo = labelLevel?.to
  const job2Overlay = useMemo(() => {
    if (!labelMode || !showJob2 || !currentJob2) return null
    if (!Number.isFinite(labelFrom) || !Number.isFinite(labelTo)) return null
    return {
      ...currentJob2,
      from: labelFrom,
      focus: labelFocus,
      to: labelTo,
    }
  }, [labelMode, showJob2, currentJob2, labelFrom, labelFocus, labelTo])

  function chooseSymbol(item) {
    if (!item || item.file === selected?.file) return
    setError('')
    setSelected(item)
  }

  function advanceAfterLabel() {
    if (labelIndex < labelZones.length - 1) {
      setLabelIndex(labelIndex + 1)
      return
    }
    const position = symbols.findIndex((item) => item.symbol === selected?.symbol)
    const next = position >= 0 ? symbols[position + 1] : null
    if (next) chooseSymbol(next)
  }

  return (
    <div className="app">
      <header className="chrome">
        <div className="toolbar">
          <SymbolSearch symbols={symbols} current={selected} onSelect={chooseSymbol} />
          <span className="interval">{intervalLabel(last?.interval || selected?.interval)}</span>
          {last && (
            <div className={`quote ${tone(change)}`}>
              <span className="quote-price">{formatPrice(last.close)}</span>
              <span className="quote-change">
                {formatSigned(change)} ({formatSigned(changePercent)}%)
              </span>
            </div>
          )}

          <div className="toolbar-fill" />

          <label className="outcome-toggle">
            <input
              type="checkbox"
              checked={labelMode}
              onChange={(event) => {
                const on = event.target.checked
                setLabelMode(on)
                if (on) setReviewMode(false)
              }}
            />
            Label zones
          </label>

          <label className="outcome-toggle" title="Show read-only Job 2 / Testing Job 2 overlay on chart">
            <input
              type="checkbox"
              checked={showJob2}
              onChange={(event) => {
                const on = event.target.checked
                setShowJob2(on)
                if (on && !labelMode) {
                  setLabelMode(true)
                  setReviewMode(false)
                }
              }}
            />
            Job 2 overlay
          </label>

          <label className="outcome-toggle" title="Show read-only V2 Inter-Model Communication strip (HTF, Sector Cap, Phase D NSE, Stage 2 T9/T10/T11)">
            <input
              type="checkbox"
              checked={showImcV2}
              onChange={(event) => {
                const on = event.target.checked
                setShowImcV2(on)
                if (on && !labelMode) {
                  setLabelMode(true)
                  setReviewMode(false)
                }
              }}
            />
            V2 IMC
          </label>

          {showJob2 && labelMode && (
            <select
              className="j2-source-select"
              value={job2Source}
              onChange={(event) => setJob2Source(event.target.value)}
              title="Switch between baseline Job 2 v1 and new Closed-Loop Testing Job 2"
            >
              <option value="auto">Auto ({hasTestingV2 ? 'Testing J2' : 'Job 2 v1'})</option>
              <option value="testing_v2" disabled={!hasTestingV2}>
                Testing Job 2 {hasTestingV2 ? '(V2)' : '(run Colab first)'}
              </option>
              <option value="v1">Job 2 v1 (baseline)</option>
            </select>
          )}

          {labelMode && (
            <label
              className="outcome-toggle"
              title="Blind Labeling Mode (Fix 7): hide all candles after zone_end so future wicks cannot influence manual Entry/SL"
            >
              <input
                type="checkbox"
                checked={blindMode}
                onChange={(event) => setBlindMode(event.target.checked)}
              />
              Hide future bars
            </label>
          )}

          <label className="outcome-toggle">
            <input
              type="checkbox"
              checked={reviewMode}
              onChange={(event) => {
                const on = event.target.checked
                setReviewMode(on)
                if (on) setLabelMode(false)
              }}
            />
            Outcome review
          </label>

          {loading && (
            <span className="range">
              {bars.length === 0 ? 'Loading…' : `Loading ${selected?.symbol ?? ''}…`}
            </span>
          )}
        </div>

        {labelMode && (
          <div className="label-bar">
            <ManualLabel
              zones={labelZones}
              index={labelIndex}
              onIndexChange={setLabelIndex}
              entry={prices.entry}
              stop={prices.stop}
              target={prices.target}
              onPricesChange={setPrices}
              disabled={loading}
              symbol={selected?.symbol || ''}
              reviewedMap={reviewedMap}
              onAdvance={advanceAfterLabel}
              onSaved={(row) => {
                setReviewedRows((previous) => {
                  const key = reviewKey(row.symbol, row.zone_start, row.zone_end)
                  const prior = previous.find(
                    (item) => reviewKey(item.symbol, item.zone_start, item.zone_end) === key,
                  )
                  const next = previous.filter(
                    (item) => reviewKey(item.symbol, item.zone_start, item.zone_end) !== key,
                  )
                  const merged = { ...row }
                  if (prior?.p_bounce != null) {
                    merged.p_bounce = prior.p_bounce
                    merged.in_sample = prior.in_sample === true
                    merged.score_note = prior.score_note || ''
                  }
                  if (prior?.job2 != null) {
                    merged.job2 = prior.job2
                  }
                  next.push(merged)
                  return next
                })
                loadReviewed(row.symbol, undefined, job2Source)
                  .then((rows) => {
                    setHasTestingV2(rows.hasTestingV2 === true)
                    setReviewedRows(rows)
                  })
                  .catch(() => {})
              }}
            />
          </div>
        )}

        {labelMode && showJob2 && (
          <Job2Strip job2={currentJob2} zone={labelZone} />
        )}

        {labelMode && showImcV2 && (
          <ImcV2Strip imc={currentImcV2} zone={labelZone} />
        )}

        {reviewMode && !labelMode && (
          <div className="label-bar">
            <OutcomeReview
              rows={symbolOutcomes}
              index={outcomeIndex}
              onIndexChange={setOutcomeIndex}
              disabled={loading}
            />
          </div>
        )}
      </header>

      {error && <div className="banner" role="alert">{error}</div>}

      <main className="stage">
        <ChartStage
          bars={chartBars}
          symbol={loadedName}
          seriesKey={chartSeriesKey}
          reviewRow={reviewRow}
          labelLevel={labelLevel}
          job2Overlay={job2Overlay}
          onIndexChange={setActiveIndex}
          onLabelPricesChange={(next) => {
            setPrices({
              entry: next.entry,
              stop: next.stop,
              target: next.target,
            })
          }}
        />
        <Legend bars={chartBars} index={legendIndex} compact={labelMode} />
        {!labelMode && <Footprint bars={chartBars} index={legendIndex} />}
        {!loading && !bars.length && !error && (
          <div className="empty">Choose a symbol to open its 2-hour chart.</div>
        )}
      </main>
    </div>
  )
}
