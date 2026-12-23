const NS = 'http://www.w3.org/2000/svg';
function mk(svg, tag, attrs, txt) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
  if (txt !== undefined) n.textContent = txt;
  svg.appendChild(n);
  return n;
}
function fmtPos(v, dec) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return 'N/A';
  if (v === 0) return (0).toFixed(dec);
  const s = v.toFixed(dec);
  return Number(s) === 0 || Math.abs(v) >= 1e9 ? v.toExponential(2) : s;
}
