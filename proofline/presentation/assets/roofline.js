(function renderRoofline() {
  const svg = document.getElementById('roofline');
  const W = 560,
    H = 320,
    padL = 54,
    padR = 18,
    padT = 18,
    padB = 40;
  const el = (tag, attrs, txt) => mk(svg, tag, attrs, txt);
  if (!(
    typeof DATA.peak_tflops === 'number' &&
    Number.isFinite(DATA.peak_tflops) &&
    DATA.peak_tflops > 0 &&
    typeof DATA.bw_gbs === 'number' &&
    Number.isFinite(DATA.bw_gbs) &&
    DATA.bw_gbs > 0
  )) {
    el(
      'text',
      { x: W / 2, y: H / 2, fill: '#8b949e', 'font-size': 12, 'text-anchor': 'middle' },
      'Invalid hardware peak/BW parameters; Roofline ceiling unavailable.',
    );
    return;
  }
  const peak = DATA.peak_tflops,
    logPeak = Math.log10(peak),
    logBw = Math.log10(DATA.bw_gbs) - 3.0;
  const logRidge = logPeak - logBw,
    ridge = Math.pow(10, logRidge);
  const ptAi = (pt) => (typeof pt.ai_raw === 'number' && Number.isFinite(pt.ai_raw) ? pt.ai_raw : pt.ai);
  const ptTf = (pt) =>
    typeof pt.tflops_raw === 'number' && Number.isFinite(pt.tflops_raw) ? pt.tflops_raw : pt.tflops;
  const ptRaw = (pt, rawK, dispK) =>
    typeof pt[rawK] === 'number' && Number.isFinite(pt[rawK]) ? pt[rawK] : pt[dispK];
  const plottable = (DATA.points || []).filter((pt) => {
    const a = ptAi(pt),
      t = ptTf(pt);
    return (
      typeof a === 'number' &&
      Number.isFinite(a) &&
      a > 0 &&
      typeof t === 'number' &&
      Number.isFinite(t) &&
      t > 0
    );
  });
  let xMin = Math.min(-1.0, logRidge - 1.0),
    xMax = Math.max(3.0, logRidge + Math.log10(16));
  let yMin = Math.min(logPeak - 1.0, Math.max(-2.0, logPeak - 3.0)),
    yMax = logPeak + Math.log10(2.0);
  plottable.forEach((pt) => {
    const la = Math.log10(ptAi(pt)),
      lt = Math.log10(ptTf(pt));
    if (la < xMin) xMin = la - 0.30103;
    if (la > xMax) xMax = la + 0.30103;
    if (lt < yMin) yMin = lt - 0.30103;
    if (lt > yMax) yMax = lt + 0.30103;
  });
  if (xMax <= xMin) xMax = xMin + 1.0;
  if (yMax <= yMin) yMax = yMin + 1.0;
  const sxLog = (lx) => padL + ((lx - xMin) / (xMax - xMin)) * (W - padL - padR);
  const syLog = (ly) => H - padB - ((ly - yMin) / (yMax - yMin)) * (H - padT - padB);
  const sx = (x) => sxLog(Math.log10(x)),
    sy = (y) => syLog(Math.log10(y));
  el('rect', {
    x: padL,
    y: padT,
    width: W - padL - padR,
    height: H - padT - padB,
    fill: '#0d1117',
    stroke: '#30363d',
  });
  const p1yLog = Math.min(logPeak, logBw + xMin);
  el('polyline', {
    points: `${sxLog(xMin)},${syLog(p1yLog)} ${sxLog(logRidge)},${syLog(logPeak)} ${sxLog(xMax)},${syLog(logPeak)}`,
    fill: 'none',
    stroke: '#58a6ff',
    'stroke-width': 2.4,
  });
  const ridgeX = sxLog(logRidge);
  el('line', {
    x1: ridgeX,
    y1: padT,
    x2: ridgeX,
    y2: H - padB,
    stroke: '#30363d',
    'stroke-dasharray': '4,4',
  });
  const ridgeLbl =
    Number.isFinite(ridge) && ridge > 0
      ? ridge < 0.1 || ridge >= 1e6
        ? ridge.toExponential(2)
        : ridge.toFixed(1)
      : `10^${logRidge.toFixed(1)}`;
  el(
    'text',
    { x: Math.min(W - 110, Math.max(padL + 4, ridgeX + 5)), y: padT + 14, fill: '#8b949e', 'font-size': 11 },
    `Ridge ${ridgeLbl} FLOP/B`,
  );
  el(
    'text',
    { x: W / 2, y: H - 8, fill: '#8b949e', 'font-size': 11, 'text-anchor': 'middle' },
    'Arithmetic Intensity (FLOP / Byte, log10)',
  );
  const nMeasured = plottable.filter((pt) => pt.evidence_tier === 'MEASURED').length,
    nTheory = plottable.length - nMeasured;
  const yLbl =
    nMeasured > 0 && nTheory === 0
      ? 'Attained TFLOP/s (log10)'
      : nMeasured > 0 && nTheory > 0
        ? 'Mixed: Attained (ring) & Bound (dot) TFLOP/s (log10)'
        : 'Roofline Bound TFLOP/s (log10, upper bound)';
  el(
    'text',
    {
      x: 14,
      y: H / 2,
      fill: '#8b949e',
      'font-size': 11,
      transform: `rotate(-90 14 ${H / 2})`,
      'text-anchor': 'middle',
    },
    yLbl,
  );
  const insp = document.getElementById('inspector');
  plottable.forEach((pt) => {
    const a = ptAi(pt),
      t = ptTf(pt);
    const cx = Math.min(W - padR - 4, Math.max(padL + 4, sx(a))),
      cy = Math.min(H - padB - 4, Math.max(padT + 4, sy(t)));
    const col = Math.log10(a) < logRidge ? '#d29922' : '#3fb950',
      isMeas = pt.evidence_tier === 'MEASURED';
    const c = el('circle', {
      cx,
      cy,
      r: isMeas ? 6.2 : 5.0,
      fill: col,
      stroke: isMeas ? '#ffffff' : '#0d1117',
      'stroke-width': isMeas ? 2.0 : 1.2,
      style: 'cursor:pointer',
    });
    const tierTag = pt.evidence_tier || 'THEORETICAL_BOUND';
    const fmtVal = (v) =>
      typeof v !== 'number' || !Number.isFinite(v)
        ? 'n/a'
        : (Math.abs(v) < 1e-2 || Math.abs(v) >= 1e6) && v !== 0
          ? v.toExponential(2)
          : v.toFixed(3);
    const tDisp = ptRaw(pt, 'time_us_raw', 'time_us'),
      wDisp = ptRaw(pt, 'W_GFLOP_raw', 'W_GFLOP'),
      qDisp = ptRaw(pt, 'Q_MB_raw', 'Q_MB');
    const show = () => {
      insp.textContent = `${pt.label} [${tierTag}] | AI=${fmtVal(a)} FLOP/B | ${fmtVal(t)} TF/s | ${fmtVal(tDisp)} us (${pt.time_source || 't'}) | W=${fmtVal(wDisp)} GF | Q=${fmtVal(qDisp)} MB (${pt.traffic_source || 'Q'})`;
    };
    c.addEventListener('mouseenter', show);
    c.addEventListener('click', show);
  });
})();
(function renderWaterfall() {
  const svg = document.getElementById('waterfall'),
    el = (tag, attrs, txt) => mk(svg, tag, attrs, txt);
  const wfVal = (x) =>
    typeof x.saved_us_raw === 'number' && Number.isFinite(x.saved_us_raw) ? x.saved_us_raw : x.saved_us;
  const items = (DATA.waterfall || [])
    .filter((x) => typeof wfVal(x) === 'number' && Number.isFinite(wfVal(x)) && wfVal(x) > 0)
    .slice(0, 8);
  if (!items.length) {
    el(
      'text',
      { x: 280, y: 160, fill: '#8b949e', 'font-size': 13, 'text-anchor': 'middle' },
      'No graph optimization prescriptions attached (run with --advise).',
    );
    return;
  }
  const maxV = Math.max(...items.map(wfVal)),
    barH = 26,
    gap = 10,
    left = 210,
    maxW = 280;
  const fmtSaved = (v) => (v < 0.1 || v >= 1e6 ? v.toExponential(2) : v.toFixed(1));
  items.forEach((it, idx) => {
    const sv = wfVal(it),
      y = 16 + idx * (barH + gap),
      w = Math.max(4, (sv / maxV) * maxW);
    const lbl = it.title.length > 28 ? it.title.slice(0, 27) + '…' : it.title;
    el('text', { x: left - 8, y: y + 17, fill: '#e6edf3', 'font-size': 11, 'text-anchor': 'end' }, lbl);
    el('rect', { x: left, y, width: w, height: barH, rx: 4, fill: '#3fb950' });
    el('text', { x: left + w + 6, y: y + 17, fill: '#8b949e', 'font-size': 11 }, `-${fmtSaved(sv)} us`);
  });
})();
