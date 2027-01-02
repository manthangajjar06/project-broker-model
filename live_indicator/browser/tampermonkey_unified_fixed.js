// ==UserScript==
// @name         Kite Unified Demand Scanner + Live IMC Long Position
// @namespace    live-indicator-unified-fixed
// @version      2.0.0
// @description  Fetches full multi-year Kite 2h history via enctoken, draws DBR/RBR zones + draggable Long Position tool, and live-updates Job 1/Job 2 bounce-back probability & SL sweep alerts as you drag Entry/SL/Target.
// @match        https://kite.zerodha.com/*
// @noframes
// @run-at       document-idle
// @grant        GM_xmlhttpRequest
// @grant        unsafeWindow
// @connect      project-broker-model.onrender.com
// ==/UserScript==

(function () {
  'use strict';
  const W = typeof unsafeWindow !== 'undefined' ? unsafeWindow : window;
  const BASE_URL = 'https://project-broker-model.onrender.com';
  const SCAN_URL = `${BASE_URL}/scan`;
  const SCORE_URL = `${BASE_URL}/score-position`;
  const POLL_MS = 2500;
  const DRAG_POLL_MS = 450;
  const HISTORY_DAYS = 900; // ~2.5 years of 2h candles for Daily EMA200 + Weekly EMA20 + dATR
  const CHUNK_DAYS = 180;
  const LOCKED = { lock: true, disableSelection: true, disableSave: true };
  const COLORS = { fresh: '#00C853', worked: '#FFB300', invalidated: '#90A4AE', entry: '#2196F3' };
  const MARKER_RENDER_VERSION = 3;

  const state = {
    key: null,
    chart: null,
    chartWin: null,
    symbol: null,
    candles: [],
    visuals: new Map(),
    arrows: new Map(),
    longPos: new Map(), // visual_id -> { id, zone, lastKey, timer, imc }
    historyCache: new Map(), // instrument -> { candles, fetchedAt }
    busy: false,
    hud: null,
  };

  if (W.__liveIndicatorUnifiedFixed) return;
  W.__liveIndicatorUnifiedFixed = true;

  function findChart(win, depth = 5, seen = new Set()) {
    if (!win || depth < 0 || seen.has(win)) return null;
    seen.add(win);
    try {
      if (win.tradingViewApi && win.chartWidget) return win;
      for (const iframe of win.document.querySelectorAll('iframe')) {
        const found = findChart(iframe.contentWindow, depth - 1, seen);
        if (found) return found;
      }
    } catch (_) {}
    return null;
  }

  function getCookie(name) {
    const m = (W.document.cookie || '').match(new RegExp(`(?:^|;\\s*)${name}=([^;]+)`));
    return m ? decodeURIComponent(m[1]) : '';
  }

  function getInstrumentFromUrl() {
    const seg = (W.location.pathname || '').replace(/\/+$/, '').split('/').pop();
    return /^\d+$/.test(seg || '') ? seg : null;
  }

  function fmtDate(d) {
    const pad = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  }

  async function fetchFullHistory(instrument) {
    if (!instrument) return [];
    const cached = state.historyCache.get(instrument);
    if (cached && Date.now() - cached.fetchedAt < 30 * 60 * 1000) return cached.candles;

    const enctoken = getCookie('enctoken');
    if (!enctoken) return [];
    const userId = getCookie('user_id');
    const now = new Date();
    const start = new Date(now.getTime() - HISTORY_DAYS * 86400 * 1000);
    const byTs = new Map();

    let curEnd = new Date(now.getTime());
    while (curEnd > start) {
      const curStart = new Date(Math.max(start.getTime(), curEnd.getTime() - CHUNK_DAYS * 86400 * 1000));
      const qs = new URLSearchParams({ oi: '1', from: fmtDate(curStart), to: fmtDate(curEnd) });
      if (userId) qs.set('user_id', userId);
      const url = `https://kite.zerodha.com/oms/instruments/historical/${instrument}/2hour?${qs.toString()}`;
      try {
        const resp = await W.fetch(url, {
          credentials: 'include',
          headers: { Authorization: `enctoken ${enctoken}` },
        });
        if (resp.ok) {
          const json = await resp.json();
          const rows = json?.data?.candles || [];
          for (const row of rows) {
            const ts = Date.parse(row[0]);
            if (Number.isFinite(ts)) {
              byTs.set(ts, {
                timestamp: ts,
                open: Number(row[1]),
                high: Number(row[2]),
                low: Number(row[3]),
                close: Number(row[4]),
                volume: Number(row[5] ?? 0),
              });
            }
          }
        }
      } catch (err) {
        console.warn('[Unified Scanner] History chunk fetch failed', err);
      }
      curEnd = new Date(curStart.getTime() - 86400 * 1000);
    }

    const candles = [...byTs.values()].sort((a, b) => a.timestamp - b.timestamp);
    if (candles.length > 0) {
      state.historyCache.set(instrument, { candles, fetchedAt: Date.now() });
      console.info(`[Unified Scanner] Loaded ${candles.length} full 2h candles for instrument ${instrument}`);
    }
    return candles;
  }

  function mergeCandles(histCandles, chartCandles) {
    const byTs = new Map();
    for (const c of histCandles) byTs.set(c.timestamp, c);
    for (const c of chartCandles) byTs.set(c.timestamp, c);
    return [...byTs.values()].sort((a, b) => a.timestamp - b.timestamp);
  }

  function getTickSize(win) {
    try {
      const info = win.chartWidget.model().mainSeries().symbolInfo();
      const ps = Number(info?.pricescale || 100);
      const mm = Number(info?.minmov || 1);
      if (ps > 0 && mm > 0) return mm / ps;
    } catch (_) {}
    return 0.05;
  }

  function readChart() {
    const win = findChart(W);
    if (!win) throw Error('Kite chart API unavailable');
    const items = win.chartWidget.model().mainSeries().bars()._items;
    const candles = (Array.isArray(items) ? items : []).map((bar) => ({
      timestamp: bar.timeMs,
      open: bar.value[1],
      high: bar.value[2],
      low: bar.value[3],
      close: bar.value[4],
      volume: bar.value[5] ?? 0,
    })).filter((c) => [c.timestamp, c.open, c.high, c.low, c.close].every(Number.isFinite));
    if (candles.length < 3) throw Error('Waiting for valid chart candles');
    const title = W.document.title.match(/([A-Z0-9&-]+) \(NSE\)/i);
    const chart = win.tradingViewApi.activeChart();
    const resolution = chart.resolution?.() ?? 'unknown';
    const last = candles[candles.length - 1];
    const instrument = getInstrumentFromUrl();
    return {
      win,
      chart,
      instrument,
      candles,
      symbol: title ? `NSE:${title[1]}` : 'NSE:UNKNOWN',
      key: `${title?.[1] ?? 'UNKNOWN'}|${instrument ?? ''}|${resolution}|${candles.length}|${last.timestamp}`,
    };
  }

  function postJson(url, payload) {
    return new Promise((resolve, reject) => GM_xmlhttpRequest({
      method: 'POST',
      url,
      headers: { 'Content-Type': 'application/json' },
      data: JSON.stringify(payload),
      timeout: 60000,
      onload: (response) => {
        try {
          response.status < 300
            ? resolve(JSON.parse(response.responseText))
            : reject(Error(`HTTP ${response.status}: ${response.responseText}`));
        } catch (error) {
          reject(error);
        }
      },
      onerror: () => reject(Error('API unreachable')),
      ontimeout: () => reject(Error('API timeout')),
    }));
  }

  function ensureHud() {
    if (state.hud && W.document.body.contains(state.hud)) return state.hud;
    const el = W.document.createElement('div');
    el.id = 'imc-live-pos-hud';
    Object.assign(el.style, {
      position: 'fixed',
      top: '56px',
      right: '88px',
      zIndex: '99999',
      background: 'rgba(18, 22, 31, 0.93)',
      color: '#E6EDF3',
      border: '1px solid #30363D',
      borderRadius: '8px',
      padding: '10px 12px',
      fontFamily: 'system-ui, -apple-system, sans-serif',
      fontSize: '12px',
      lineHeight: '1.45',
      minWidth: '250px',
      boxShadow: '0 6px 20px rgba(0,0,0,0.45)',
      pointerEvents: 'auto',
      display: 'none',
    });
    W.document.body.appendChild(el);
    state.hud = el;
    return el;
  }

  function renderHud(symbol, imc, isUpdating = false) {
    const hud = ensureHud();
    if (!imc) { hud.style.display = 'none'; return; }
    hud.style.display = 'block';
    const bp = Math.round(Number(imc.live_bounce_prob || 0) * 100);
    const j1 = Math.round(Number(imc.job1_bounce_1r_prob || 0) * 100);
    const p4 = Math.round(Number(imc.imc_p4_prob || 0) * 100);
    const bpColor = bp >= 60 ? '#00E676' : bp >= 45 ? '#FFB300' : '#FF5252';
    const alertBg = imc.sl_alert ? 'rgba(255, 82, 82, 0.16)' : 'rgba(0, 230, 118, 0.12)';
    const alertColor = imc.sl_alert ? '#FF6E6E' : '#00E676';
    hud.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <strong style="font-size:12.5px;">${symbol} · Live Long Position</strong>
        <span style="font-size:10px;opacity:0.75;">${isUpdating ? 'Scoring…' : 'Draggable'}</span>
      </div>
      <div style="font-size:14px;font-weight:700;color:${bpColor};margin-bottom:4px;">
        Bounce Prob: ${bp}% <span style="font-size:11px;font-weight:400;color:#9BA3B0;">(J1 ${j1}% · P4 ${p4}%)</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:2px 10px;font-size:11.5px;margin-bottom:6px;">
        <div>Entry: <b>${Number(imc.entry).toFixed(2)}</b></div>
        <div>R:R: <b>${Number(imc.rr).toFixed(2)}R</b></div>
        <div>SL: <b>${Number(imc.sl).toFixed(2)}</b> (${Number(imc.risk_datr).toFixed(2)}×dATR)</div>
        <div>Target: <b>${Number(imc.target).toFixed(2)}</b></div>
      </div>
      <div style="background:${alertBg};color:${alertColor};padding:4px 7px;border-radius:5px;font-size:11px;">
        ${imc.sl_alert ? '⚠ ' + imc.sl_alert_msg : '✓ SL Safe (q85 floor ~ ' + Number(imc.q85_sweep_floor).toFixed(2) + ')'}
      </div>
    `;
  }

  async function remove(chart, ids) {
    await Promise.all(ids.map(async (id) => { try { await chart.removeEntity(id); } catch (_) {} }));
  }

  function zoneFingerprint(zone, meta) {
    return JSON.stringify([zone.status, zone.draw_until, zone.zone_low, zone.zone_high, zone.entry.final_entry, meta.last_closed_at]);
  }
  function arrowFingerprint(zone) {
    return JSON.stringify([MARKER_RENDER_VERSION, zone.status, zone.ml, zone.imc?.live_bounce_prob, zone.formed_at, zone.zone_low, zone.zone_high]);
  }

  async function drawVisual(chart, zone, meta) {
    const from = Math.floor(new Date(zone.formed_at).getTime() / 1000);
    const to = Math.floor(new Date(zone.draw_until || meta.last_closed_at).getTime() / 1000);
    const color = COLORS[zone.status] || COLORS.invalidated;
    const box = await chart.createMultipointShape(
      [{ time: from, price: zone.zone_high }, { time: to, price: zone.zone_low }],
      { shape: 'rectangle', ...LOCKED, overrides: { linecolor: color, backgroundColor: color, transparency: 85, linewidth: 2 } },
    );
    const entry = await chart.createMultipointShape(
      [{ time: from, price: zone.entry.final_entry }, { time: to, price: zone.entry.final_entry }],
      { shape: 'trend_line', ...LOCKED, overrides: { linecolor: zone.entry.warning ? '#FF9800' : COLORS.entry, linewidth: 2 } },
    );
    return [box, entry];
  }

  async function drawArrow(chart, zone) {
    const time = Math.floor(new Date(zone.formed_at).getTime() / 1000);
    const imcTxt = zone.imc ? ` | BOUNCE ${Math.round(Number(zone.imc.live_bounce_prob) * 100)}%` : '';
    if (zone.status === 'fresh') {
      const mlText = zone.ml ? ` | ML ${zone.ml.label.toUpperCase()} ${Math.round(Number(zone.ml.p_accept) * 100)}%` : '';
      const pendingId = await chart.createShape(
        { time, price: zone.zone_low },
        { shape: 'arrow_up', text: `${zone.pattern_type} PENDING${mlText}${imcTxt}`, ...LOCKED, overrides: { color: '#FFD600', fontsize: 12 } },
      );
      return [pendingId];
    }
    if (!zone.ml) return [];
    const label = zone.ml.label;
    const acceptedPct = Math.round(Number(zone.ml.p_accept) * 100);
    const rejected = label === 'rejected';
    const text = rejected
      ? `${zone.pattern_type} ${zone.leg_out_mode} REJECTED ${100 - acceptedPct}%`
      : label === 'uncertain'
        ? `${zone.pattern_type} ${zone.leg_out_mode} UNSURE p=${acceptedPct}%${imcTxt}`
        : `${zone.pattern_type} ${zone.leg_out_mode} ACCEPTED ${acceptedPct}%${imcTxt}`;
    const mlId = await chart.createShape(
      { time, price: rejected ? zone.zone_high : zone.zone_low },
      { shape: rejected ? 'arrow_down' : 'arrow_up', text, ...LOCKED, overrides: { color: rejected ? '#FF1744' : label === 'accepted' ? '#00E676' : '#FFB300', fontsize: 12 } },
    );
    return [mlId];
  }

  async function drawLongPosition(chart, win, zone, meta) {
    if (!zone.imc) return null;
    const tick = getTickSize(win);
    const from = Math.floor(new Date(zone.formed_at).getTime() / 1000);
    const to = Math.floor(new Date(zone.draw_until || meta.last_closed_at).getTime() / 1000);
    const entry = Number(zone.imc.entry);
    const sl = Number(zone.imc.sl);
    const target = Number(zone.imc.target);
    const stopTicks = Math.max(1, Math.round((entry - sl) / tick));
    const profitTicks = Math.max(1, Math.round((target - entry) / tick));
    const id = await chart.createMultipointShape(
      [{ time: from, price: entry }, { time: Math.max(to, from + 7200 * 6), price: entry }],
      {
        shape: 'long_position',
        lock: false,
        disableSelection: false,
        disableSave: true,
        overrides: {
          stopLevel: stopTicks,
          profitLevel: profitTicks,
          alwaysShowStats: true,
        },
      },
    );
    return {
      id,
      zone,
      tick,
      imc: zone.imc,
      lastKey: `${entry.toFixed(2)}|${sl.toFixed(2)}|${target.toFixed(2)}`,
      timer: null,
    };
  }

  function pollDraggedPositions() {
    if (!state.chart || state.longPos.size === 0) return;
    for (const [vid, rec] of state.longPos) {
      try {
        const shape = state.chart.getShapeById(rec.id);
        if (!shape) continue;
        const pts = shape.getPoints();
        const props = shape.getProperties();
        if (!Array.isArray(pts) || pts.length === 0 || !props) continue;
        const entry = Number(pts[0].price);
        const stopTicks = Number(props.stopLevel);
        const profitTicks = Number(props.profitLevel);
        if (![entry, stopTicks, profitTicks].every(Number.isFinite)) continue;
        const sl = entry - stopTicks * rec.tick;
        const target = entry + profitTicks * rec.tick;
        const key = `${entry.toFixed(2)}|${sl.toFixed(2)}|${target.toFixed(2)}`;
        if (key === rec.lastKey) continue;
        rec.lastKey = key;
        if (rec.timer) clearTimeout(rec.timer);
        renderHud(state.symbol, { ...rec.imc, entry, sl, target, rr: (target - entry) / Math.max(entry - sl, 0.01) }, true);
        rec.timer = setTimeout(async () => {
          try {
            const resp = await postJson(SCORE_URL, {
              symbol: state.symbol,
              candles: state.candles,
              zone_low: Number(rec.zone.zone_low),
              zone_high: Number(rec.zone.zone_high),
              entry,
              sl,
              target,
              p_accept: rec.zone.ml ? Number(rec.zone.ml.p_accept) : 0.65,
            });
            if (resp?.imc) {
              rec.imc = resp.imc;
              renderHud(state.symbol, resp.imc, false);
            }
          } catch (err) {
            console.warn('[Unified Scanner] /score-position failed', vid, err);
          }
        }, 350);
      } catch (_) {}
    }
  }

  async function apply(chart, win, zones, meta) {
    if (state.chart && state.chart !== chart) {
      for (const rec of state.visuals.values()) await remove(state.chart, rec.ids);
      for (const rec of state.arrows.values()) await remove(state.chart, rec.ids);
      for (const rec of state.longPos.values()) await remove(state.chart, [rec.id]);
      state.visuals.clear(); state.arrows.clear(); state.longPos.clear();
    }
    state.chart = chart;
    state.chartWin = win;

    const visuals = new Map();
    for (const zone of zones) if (!visuals.has(zone.visual_id)) visuals.set(zone.visual_id, zone);

    for (const [id, rec] of [...state.visuals]) {
      const zone = visuals.get(id);
      if (!zone || rec.fp !== zoneFingerprint(zone, meta)) { await remove(chart, rec.ids); state.visuals.delete(id); }
    }
    for (const [id, zone] of visuals) {
      if (!state.visuals.has(id)) {
        try { state.visuals.set(id, { fp: zoneFingerprint(zone, meta), ids: await drawVisual(chart, zone, meta) }); }
        catch (error) { console.warn('[Unified Scanner] Zone drawing failed', id, error); }
      }
    }

    for (const [id, rec] of [...state.arrows]) {
      const zone = visuals.get(id);
      if (!zone || rec.fp !== arrowFingerprint(zone)) { await remove(chart, rec.ids); state.arrows.delete(id); }
    }
    for (const [id, zone] of visuals) {
      if (!state.arrows.has(id)) {
        try { state.arrows.set(id, { fp: arrowFingerprint(zone), ids: await drawArrow(chart, zone) }); }
        catch (error) { console.warn('[Unified Scanner] Arrow drawing failed', id, error); }
      }
    }

    // Auto-draw draggable Long Position tool on FRESH / PENDING zones only
    const freshZones = new Map([...visuals.entries()].filter(([, z]) => z.status === 'fresh' && z.imc));
    for (const [id, rec] of [...state.longPos]) {
      if (!freshZones.has(id)) { await remove(chart, [rec.id]); state.longPos.delete(id); }
    }
    let latestImc = null;
    for (const [id, zone] of freshZones) {
      latestImc = zone.imc;
      if (!state.longPos.has(id)) {
        try {
          const lp = await drawLongPosition(chart, win, zone, meta);
          if (lp) state.longPos.set(id, lp);
        } catch (error) {
          console.warn('[Unified Scanner] Long Position draw failed', id, error);
        }
      }
    }
    renderHud(state.symbol, latestImc, false);
  }

  async function sync() {
    if (state.busy || W.document.hidden) return;
    let data;
    try { data = readChart(); } catch (_) { return; }
    if (state.key === data.key) return;
    state.busy = true;
    try {
      const fullHist = await fetchFullHistory(data.instrument);
      const mergedAll = fullHist.length > 0 ? mergeCandles(fullHist, data.candles) : data.candles;
      const merged = mergedAll.slice(-1200); // ~1.5 yrs of 2h bars: full EMA200 warmup + fast Render response
      state.symbol = data.symbol;
      state.candles = merged.slice(-600); // fast payload for live drag /score-position
      const response = await postJson(SCAN_URL, { symbol: data.symbol, candles: merged });
      await apply(data.chart, data.win, response.zones || [], response.meta || {});
      state.key = data.key;
      console.info('[Unified Scanner]', {
        candlesSent: merged.length,
        zones: response.zones?.length ?? 0,
        imcError: response.meta?.imc_error ?? null,
      });
    } catch (error) {
      console.warn('[Unified Scanner] Scan failed', error);
    } finally {
      state.busy = false;
    }
  }

  W.document.addEventListener('visibilitychange', () => { if (!W.document.hidden) { state.key = null; sync(); } });
  setInterval(sync, POLL_MS);
  setInterval(pollDraggedPositions, DRAG_POLL_MS);
  sync();
}());
