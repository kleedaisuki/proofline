(function drawBars() {
  const svg = document.getElementById('kbarchart');
  const ks = (Array.isArray(DATA.kernels) ? DATA.kernels : [])
    .filter((k) => k && typeof k === 'object')
    .slice(0, 10);
  const kLat = (k) =>
    typeof k.validated_latency_us === 'number' &&
    Number.isFinite(k.validated_latency_us) &&
    k.validated_latency_us >= 0
      ? k.validated_latency_us
      : null;
  const validT = ks.map((k) => kLat(k)).filter((v) => typeof v === 'number' && Number.isFinite(v) && v >= 0);
  if (!ks.length) {
    mk(svg, 'text', { x: 480, y: 140, fill: '#8b949e', 'text-anchor': 'middle' }, 'No kernel entries');
    return;
  }
  const posT = validT.filter((v) => v > 0),
    maxT = posT.length ? Math.max(...posT) : 0,
    left = 240,
    maxW = 540,
    barH = 20,
    gap = 7;
  ks.forEach((k, i) => {
    const y = 14 + i * (barH + gap),
      kv = kLat(k);
    const hasT = typeof kv === 'number' && Number.isFinite(kv) && kv >= 0;
    const w = hasT && maxT > 0 ? (kv / maxT) * maxW : 0,
      visW = hasT && kv > 0 && w < 1.5 ? 1.5 : w;
    const col =
      k.infeasible || k.latency_invalid
        ? '#f85149'
        : k.phase === 'bwd'
          ? k.critical_path === false
            ? '#d29922'
            : '#a371f7'
          : '#58a6ff';
    const lbl = `${k.kernel_id} (${k.phase === 'bwd' ? k.bwd_role || 'bwd' : 'fwd'})`;
    const smemTxt =
      typeof k.est_smem_kb === 'number' && Number.isFinite(k.est_smem_kb)
        ? `${fmtPos(k.est_smem_kb, 1)} KiB`
        : 'N/A';
    const occTxt =
      typeof k.est_occupancy_pct === 'number' && Number.isFinite(k.est_occupancy_pct)
        ? `${fmtPos(k.est_occupancy_pct, 0)}%`
        : 'N/A';
    mk(svg, 'text', { x: left - 8, y: y + 14, fill: '#e6edf3', 'font-size': 11, 'text-anchor': 'end' }, lbl);
    if (visW > 0)
      mk(svg, 'rect', { x: left, y, width: visW, height: barH, rx: 3, fill: hasT ? col : '#30363d' });
    mk(
      svg,
      'text',
      { x: left + visW + 8, y: y + 14, fill: '#8b949e', 'font-size': 11 },
      `${hasT ? fmtPos(kv, 2) + ' us' : 'N/A'} | SMEM ${smemTxt} | occ ${occTxt}`,
    );
  });
})();
