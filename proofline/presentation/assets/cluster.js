(function draw() {
  const svg = document.getElementById('cchart');
  const items = Array.isArray(DATA.items) ? DATA.items : [];
  if (!items.length) {
    mk(svg, 'text', { x: 480, y: 70, fill: '#8b949e', 'text-anchor': 'middle' }, 'No entries');
    return;
  }
  const vals = items.map((it) =>
    DATA.is_log
      ? Math.log10(Math.max(0.1, Number(it.value) || 0.1)) + 1.0
      : Math.max(0, Number(it.value) || 0),
  );
  const maxV = Math.max(...vals, 1e-6),
    left = 310,
    maxW = 500,
    barH = 19,
    gap = 8;
  items.forEach((it, i) => {
    const y = 14 + i * (barH + gap),
      v = vals[i],
      w = Math.max(v > 0 ? 3 : 0, (v / maxV) * maxW);
    mk(
      svg,
      'text',
      { x: left - 10, y: y + 13, fill: '#e6edf3', 'font-size': 11, 'text-anchor': 'end' },
      String(it.label || ''),
    );
    if (w > 0) mk(svg, 'rect', { x: left, y, width: w, height: barH, rx: 3, fill: it.color || '#58a6ff' });
    mk(svg, 'text', { x: left + w + 8, y: y + 13, fill: '#8b949e', 'font-size': 11 }, String(it.text || ''));
  });
})();
