(function drawPareto() {
  const svg = document.getElementById('pareto');
  const info = document.getElementById('pareto-info');
  const plans = (DATA.plans || []).filter((p) => p && typeof p === 'object');
  const planNum = (p, rawK, dispK) => {
    if (Object.prototype.hasOwnProperty.call(p, rawK)) {
      return typeof p[rawK] === 'number' && Number.isFinite(p[rawK]) && p[rawK] >= 0 ? p[rawK] : null;
    }
    if (typeof p[dispK] === 'number' && Number.isFinite(p[dispK]) && p[dispK] >= 0) return p[dispK];
    return null;
  };
  const validUs = plans
    .map((p) => planNum(p, 'est_latency_us_raw', 'est_latency_us'))
    .filter((v) => v !== null);
  if (!plans.length || !validUs.length) {
    mk(
      svg,
      'text',
      { x: 280, y: 150, fill: '#8b949e', 'text-anchor': 'middle' },
      'No finite counterfactual plans',
    );
    return;
  }
  const posUs = validUs.filter((v) => v > 0);
  const maxUs = posUs.length ? Math.max(...posUs) : 0;
  const left = 195,
    maxW = 290,
    barH = 34,
    gap = 16;
  const pset = new Set(DATA.pareto || []);
  plans.forEach((pl, i) => {
    const y = 26 + i * (barH + gap);
    const us = planNum(pl, 'est_latency_us_raw', 'est_latency_us');
    const hbm = planNum(pl, 'est_hbm_mb_raw', 'est_hbm_mb');
    const spVal = planNum(pl, 'speedup_vs_baseline_x_raw', 'speedup_vs_baseline_x');
    const hasUs = us !== null;
    const hasSp = spVal !== null && spVal > 0;
    const w = hasUs && maxUs > 0 ? (us / maxUs) * maxW : 0;
    const visW = hasUs && us > 0 && w < 1.5 ? 1.5 : w;
    const bstat = pl.activation_budget_status || 'not_applicable';
    const budgetBad = pl.budget_verified === false || (bstat !== 'not_applicable' && bstat !== 'satisfied');
    const boundsBad = Boolean(pl.bounds_inconsistent) || pl.bounds_consistent === false;
    const certBad = pl.feasible !== true || pl.certified_feasible !== true || boundsBad || budgetBad;
    const col = certBad ? '#f85149' : pset.has(pl.plan_id) ? '#3fb950' : '#58a6ff';
    const lbl =
      (pset.has(pl.plan_id) && !certBad ? '* ' : '') +
      pl.plan_id +
      (boundsBad
        ? ' [INCONSISTENT]'
        : pl.feasible !== true
          ? ' [INFEASIBLE]'
          : pl.certified_feasible !== true
            ? ' [UNCERTIFIED]'
            : '');
    mk(
      svg,
      'text',
      { x: left - 8, y: y + 21, fill: '#e6edf3', 'font-size': 11.5, 'text-anchor': 'end' },
      lbl,
    );
    if (visW > 0) {
      mk(svg, 'rect', { x: left, y, width: visW, height: barH, rx: 3, fill: hasUs ? col : '#30363d' });
    }
    const r = mk(svg, 'rect', {
      x: left,
      y,
      width: Math.max(12, visW),
      height: barH,
      fill: 'transparent',
      style: 'cursor:pointer',
    });
    const usShort = hasUs ? (us > 0 && us < 10 ? fmtPos(us, 4) : fmtPos(us, 2)) : 'N/A';
    const txtVal = hasUs ? `${usShort} us (${hasSp && !certBad ? fmtPos(spVal, 2) + 'x' : 'N/A'})` : 'N/A';
    mk(svg, 'text', { x: left + visW + 7, y: y + 21, fill: '#c9d1d9', 'font-size': 11 }, txtVal);
    r.addEventListener('mouseenter', () => {
      const hbmTxt = hbm !== null ? `${fmtPos(hbm, 3)} MB` : 'N/A';
      info.textContent = `${pl.title} | ${hasUs ? fmtPos(us, 4) + ' us' : 'N/A'} | HBM=${hbmTxt} | effort=${pl.effort} | feasible=${pl.feasible} | budget=${bstat}`;
    });
  });
})();
(function drawCliff() {
  const svg = document.getElementById('regcliff');
  const info = document.getElementById('cliff-info');
  const occ = DATA.occ || {};
  const pts = occ.points || [];
  if (!occ.supported || !pts.length) {
    mk(
      svg,
      'text',
      { x: 280, y: 150, fill: '#8b949e', 'font-size': 12, 'text-anchor': 'middle' },
      occ.unavailable_reason || 'Occupancy cliff curve unavailable',
    );
    return;
  }
  const W = 560,
    H = 300,
    pL = 48,
    pR = 18,
    pT = 22,
    pB = 38;
  const rMin = Number(occ.min_regs || pts[0].regs || 8);
  const rMax = Number(occ.max_regs || pts[pts.length - 1].regs || 255);
  const sx = (r) => pL + ((r - rMin) / Math.max(1, rMax - rMin)) * (W - pL - pR);
  const sy = (o) => H - pB - (o / 100.0) * (H - pT - pB);
  mk(svg, 'rect', {
    x: pL,
    y: pT,
    width: W - pL - pR,
    height: H - pT - pB,
    fill: '#0d1117',
    stroke: '#30363d',
  });
  [25, 50, 75, 100].forEach((v) => {
    mk(svg, 'line', { x1: pL, y1: sy(v), x2: W - pR, y2: sy(v), stroke: '#21262d' });
    mk(
      svg,
      'text',
      { x: pL - 6, y: sy(v) + 4, fill: '#8b949e', 'font-size': 10, 'text-anchor': 'end' },
      `${v}%`,
    );
  });
  // True step-after SVG path (never diagonally interpolating discrete register allocation cliffs!)
  let dPath = `M${sx(pts[0].regs).toFixed(1)},${sy(pts[0].occ_pct).toFixed(1)}`;
  for (let i = 1; i < pts.length; i++) {
    dPath += ` H${sx(pts[i].regs).toFixed(1)} V${sy(pts[i].occ_pct).toFixed(1)}`;
  }
  mk(svg, 'path', { d: dPath, fill: 'none', stroke: '#58a6ff', 'stroke-width': 2.2 });
  if (typeof occ.est_regs === 'number' && Number.isFinite(occ.est_regs)) {
    const x = sx(Math.min(rMax, Math.max(rMin, occ.est_regs)));
    mk(svg, 'line', {
      x1: x,
      y1: pT,
      x2: x,
      y2: H - pB,
      stroke: '#d29922',
      'stroke-dasharray': '4,3',
      'stroke-width': 1.6,
    });
    mk(
      svg,
      'text',
      { x: Math.min(W - 80, x + 4), y: pT + 14, fill: '#d29922', 'font-size': 10.5 },
      `est=${occ.est_regs}`,
    );
  }
  if (typeof occ.measured_regs === 'number' && Number.isFinite(occ.measured_regs)) {
    const x = sx(Math.min(rMax, Math.max(rMin, occ.measured_regs)));
    mk(svg, 'line', { x1: x, y1: pT, x2: x, y2: H - pB, stroke: '#3fb950', 'stroke-width': 1.8 });
    mk(
      svg,
      'text',
      { x: Math.min(W - 110, x + 4), y: pT + 28, fill: '#3fb950', 'font-size': 10.5 },
      `matched meas=${occ.measured_regs}`,
    );
  }
  pts.forEach((p) => {
    const c = mk(svg, 'circle', {
      cx: sx(p.regs),
      cy: sy(p.occ_pct),
      r: 3.2,
      fill: 'transparent',
      style: 'cursor:pointer',
    });
    c.addEventListener('mouseenter', () => {
      info.textContent = `${occ.label} | regs/thr=${p.regs} -> occ=${p.occ_pct}% (${p.ctas} CTAs/SM, limiter=${p.limiter})`;
    });
  });
  mk(
    svg,
    'text',
    { x: W / 2, y: H - 8, fill: '#8b949e', 'font-size': 11, 'text-anchor': 'middle' },
    `Registers / Thread (${occ.arch}, ${occ.threads} thr/CTA, ${occ.smem_kb} KiB SMEM)`,
  );
})();
(function drawBanks() {
  const svg = document.getElementById('bankgrid');
  const sum = document.getElementById('bank-summary');
  const bn = document.getElementById('btn-naive');
  const bs = document.getElementById('btn-swiz');
  const B = DATA.bank || {};
  if (!B.supported) {
    bn.disabled = true;
    bs.disabled = true;
    sum.textContent = B.unavailable_reason || 'Bank grid unavailable';
    mk(
      svg,
      'text',
      { x: 480, y: 110, fill: '#8b949e', 'font-size': 12, 'text-anchor': 'middle' },
      B.unavailable_reason || 'No SMEM-tiled GEMM schedule to visualize.',
    );
    return;
  }
  function render(mode) {
    svg.innerHTML = '';
    const grid = mode === 'swiz' ? B.swiz_grid || [] : B.naive_grid || [];
    const hits = mode === 'swiz' ? B.swiz_col0_hits || [] : B.naive_col0_hits || [];
    const way = mode === 'swiz' ? B.swizzled_max_way : B.naive_max_way;
    const nCols = Number(B.n_word_cols || 32);
    sum.textContent = `${B.label} | ${mode === 'swiz' ? B.swizzle_label : 'Unpadded'} -> col-0 (32-lane stride) max ${way}-way bank access (cells show bank ID 0..31)`;
    const cw = 27,
      ch = 22,
      pL = 56,
      pT = 24;
    for (let c = 0; c < nCols; c++) {
      mk(
        svg,
        'text',
        { x: pL + c * cw + cw / 2, y: 15, fill: '#8b949e', 'font-size': 9, 'text-anchor': 'middle' },
        `W${c}`,
      );
    }
    grid.forEach((row, r) => {
      mk(
        svg,
        'text',
        { x: pL - 6, y: pT + r * ch + 15, fill: '#8b949e', 'font-size': 10, 'text-anchor': 'end' },
        `Row ${r}`,
      );
      row.forEach((bankId, c) => {
        const h = hits[bankId] || 0;
        const fill = c === 0 ? (h <= 1 ? '#1f6f3b' : h <= 4 ? '#8a5a10' : '#8b2626') : '#161b22';
        mk(svg, 'rect', {
          x: pL + c * cw,
          y: pT + r * ch,
          width: cw - 2,
          height: ch - 2,
          rx: 3,
          fill,
          stroke: '#30363d',
        });
        mk(
          svg,
          'text',
          {
            x: pL + c * cw + cw / 2 - 1,
            y: pT + r * ch + 14,
            fill: '#e6edf3',
            'font-size': 9,
            'text-anchor': 'middle',
          },
          String(bankId),
        );
      });
    });
  }
  bn.addEventListener('click', () => {
    bn.classList.add('active');
    bs.classList.remove('active');
    render('naive');
  });
  bs.addEventListener('click', () => {
    bs.classList.add('active');
    bn.classList.remove('active');
    render('swiz');
  });
  render('naive');
})();
(function drawMegakernel() {
  const svg = document.getElementById('megatimeline');
  const info = document.getElementById('mega-info');
  if (!svg) return;
  const M = DATA.mega || {};
  const stages = (Array.isArray(M.stages) ? M.stages : []).filter((s) => s && typeof s === 'object');
  const isFinNonNeg = (v) => typeof v === 'number' && Number.isFinite(v) && v >= 0;
  const maxT = Math.max(
    isFinNonNeg(M.t_seq_graph_us) ? M.t_seq_graph_us : 0,
    isFinNonNeg(M.t_megakernel_est_us) ? M.t_megakernel_est_us : 0,
    isFinNonNeg(M.t_abs_floor_us) ? M.t_abs_floor_us : 0,
  );
  if (!M.applicable || !stages.length || !(maxT > 0)) {
    mk(
      svg,
      'text',
      { x: 480, y: 105, fill: '#8b949e', 'text-anchor': 'middle' },
      'No positive-duration multi-stage inter-kernel timeline available.',
    );
    return;
  }
  const W = 960,
    pL = 138,
    pR = 24,
    trackW = W - pL - pR;
  const sx = (t) => pL + (t / maxT) * trackW;
  const defs = mk(svg, 'defs', {});
  const pat = mk(defs, 'pattern', {
    id: 'bubblehatch',
    width: 6,
    height: 6,
    patternUnits: 'userSpaceOnUse',
    patternTransform: 'rotate(45)',
  });
  mk(pat, 'rect', { width: 6, height: 6, fill: '#4a2c0f' });
  mk(pat, 'line', { x1: 0, y1: 0, x2: 0, y2: 6, stroke: '#d29922', 'stroke-width': 2 });

  // Legend row
  const leg = [
    ['#58a6ff', 'Compute'],
    ['#39c5cf', 'Store Act'],
    ['#a371f7', 'Load Weights'],
    ['url(#bubblehatch)', 'Boundary Bubble'],
    ['#3fb950', 'Megakernel Stage'],
  ];
  let lx = pL;
  leg.forEach(([col, txt]) => {
    mk(svg, 'rect', { x: lx, y: 10, width: 12, height: 10, rx: 2, fill: col, stroke: '#30363d' });
    mk(svg, 'text', { x: lx + 16, y: 19, fill: '#8b949e', 'font-size': 10.5 }, txt);
    lx += txt.length * 6.5 + 34;
  });

  // Track backgrounds
  mk(
    svg,
    'text',
    { x: pL - 10, y: 66, fill: '#e6edf3', 'font-size': 11.5, 'text-anchor': 'end' },
    'Sequential (Graph)',
  );
  mk(svg, 'rect', { x: pL, y: 44, width: trackW, height: 36, rx: 4, fill: '#0b0f14', stroke: '#30363d' });
  mk(
    svg,
    'text',
    { x: pL - 10, y: 134, fill: '#e6edf3', 'font-size': 11.5, 'text-anchor': 'end' },
    'Persistent Mega',
  );
  mk(svg, 'rect', { x: pL, y: 112, width: trackW, height: 36, rx: 4, fill: '#0b0f14', stroke: '#30363d' });

  // Symmetric drawing rule: bound EACH track independently by its own total duration (maxT is ONLY for shared x-axis scaling; kills R12 P2-06!).
  const hasSeqT = isFinNonNeg(M.t_seq_graph_us) && M.t_seq_graph_us > 0;
  const hasMegaT = isFinNonNeg(M.t_megakernel_est_us) && M.t_megakernel_est_us > 0;
  const seqTrackLim = hasSeqT ? M.t_seq_graph_us * (1 + 1e-6) + 1e-6 : -1;
  const megaTrackLim = hasMegaT ? M.t_megakernel_est_us * (1 + 1e-6) + 1e-6 : -1;
  let prevSeqEnd = 0;
  stages.forEach((st) => {
    const seqSpanValid =
      hasSeqT &&
      isFinNonNeg(st.seq_start_us) &&
      isFinNonNeg(st.seq_end_us) &&
      st.seq_start_us + 1e-9 >= prevSeqEnd &&
      st.seq_end_us >= st.seq_start_us &&
      st.seq_end_us <= seqTrackLim;
    if (
      seqSpanValid &&
      isFinNonNeg(st.seq_bubble_start_us) &&
      st.seq_bubble_start_us + 1e-9 >= prevSeqEnd &&
      st.seq_start_us > st.seq_bubble_start_us
    ) {
      const bx0 = sx(st.seq_bubble_start_us),
        bx1 = sx(st.seq_start_us),
        bw = bx1 - bx0;
      if (bw > 0.25) {
        mk(svg, 'rect', {
          x: bx0,
          y: 46,
          width: bw,
          height: 32,
          fill: 'url(#bubblehatch)',
          stroke: '#d29922',
          'stroke-width': 0.6,
        });
      }
      const bHit = mk(svg, 'rect', {
        x: bx0,
        y: 44,
        width: Math.max(4, bw),
        height: 36,
        fill: 'transparent',
        style: 'cursor:pointer',
      });
      bHit.addEventListener('mouseenter', () => {
        info.textContent = `Boundary before #${st.stage_id} (${st.name}): bubble=${isFinNonNeg(st.boundary_bubble_us) ? fmtPos(st.boundary_bubble_us, 2) : 'N/A'} us (launch + grid drain + tail wave)`;
      });
    }
    if (seqSpanValid) {
      prevSeqEnd = st.seq_end_us;
      const sLoadRaw = isFinNonNeg(st.seq_load_end_us) ? st.seq_load_end_us : st.seq_start_us;
      const sCompRaw = isFinNonNeg(st.seq_compute_end_us) ? st.seq_compute_end_us : st.seq_end_us;
      const splitMono = st.seq_start_us <= sLoadRaw && sLoadRaw <= sCompRaw && sCompRaw <= st.seq_end_us;
      const x0 = sx(st.seq_start_us),
        x1 = sx(st.seq_end_us);
      if (splitMono) {
        const xl = sx(sLoadRaw),
          xc = sx(sCompRaw);
        [
          [x0, xl, '#a371f7'],
          [xl, xc, '#58a6ff'],
          [xc, x1, '#39c5cf'],
        ].forEach(([a, b, fill]) => {
          if (b > a && b - a > 0.25) {
            mk(svg, 'rect', {
              x: a,
              y: 46,
              width: b - a,
              height: 32,
              fill,
              stroke: '#0d1117',
              'stroke-width': 0.5,
            });
          }
        });
      } else if (x1 - x0 > 0.25) {
        mk(svg, 'rect', {
          x: x0,
          y: 46,
          width: x1 - x0,
          height: 32,
          fill: '#58a6ff',
          stroke: '#0d1117',
          'stroke-width': 0.5,
        });
      }
      const sHit = mk(svg, 'rect', {
        x: x0,
        y: 44,
        width: Math.max(4, x1 - x0),
        height: 36,
        fill: 'transparent',
        style: 'cursor:pointer',
      });
      sHit.addEventListener('mouseenter', () => {
        info.textContent = `Seq Stage #${st.stage_id} ${st.name} (${st.family}, ${st.n_ctas} CTAs): [${fmtPos(st.seq_start_us, 2)}..${fmtPos(st.seq_end_us, 2)} us] | load_wt=${isFinNonNeg(st.load_wt_us) ? fmtPos(st.load_wt_us, 2) : 'N/A'} us, store_act=${isFinNonNeg(st.store_act_us) ? fmtPos(st.store_act_us, 2) : 'N/A'} us`;
      });
    }
    if (
      hasMegaT &&
      isFinNonNeg(st.mega_start_us) &&
      isFinNonNeg(st.mega_end_us) &&
      st.mega_end_us > st.mega_start_us &&
      st.mega_end_us <= megaTrackLim
    ) {
      const mx0 = sx(st.mega_start_us),
        mx1 = sx(st.mega_end_us),
        mw = mx1 - mx0;
      const mFill = M.feasible ? '#2ea043' : '#6e7681';
      if (mw > 0.25) {
        mk(svg, 'rect', {
          x: mx0,
          y: 114,
          width: mw,
          height: 32,
          rx: 3,
          fill: mFill,
          opacity: 0.86,
          stroke: '#0d1117',
          'stroke-width': 0.6,
        });
      }
      const mHit = mk(svg, 'rect', {
        x: mx0,
        y: 112,
        width: Math.max(4, mw),
        height: 36,
        fill: 'transparent',
        style: 'cursor:pointer',
      });
      mHit.addEventListener('mouseenter', () => {
        info.textContent = `Megakernel Stage #${st.stage_id} ${st.name} (${st.family}): [${fmtPos(st.mega_start_us, 2)}..${fmtPos(st.mega_end_us, 2)} us] | Store||Load overlapped=${isFinNonNeg(st.overlapped_us) ? fmtPos(st.overlapped_us, 2) : 'N/A'} us`;
      });
    }
  });

  // Roofline floor vertical marker
  if (typeof M.t_abs_floor_us === 'number' && Number.isFinite(M.t_abs_floor_us)) {
    const fx = sx(M.t_abs_floor_us);
    mk(svg, 'line', {
      x1: fx,
      y1: 36,
      x2: fx,
      y2: 162,
      stroke: '#f85149',
      'stroke-dasharray': '4,3',
      'stroke-width': 1.5,
    });
    mk(
      svg,
      'text',
      { x: Math.min(W - 135, fx + 4), y: 175, fill: '#f85149', 'font-size': 10.5 },
      `T_abs_floor=${fmtPos(M.t_abs_floor_us, 2)} us`,
    );
  }

  // Axis ticks
  [0, 0.25, 0.5, 0.75, 1.0].forEach((frac) => {
    const tx = pL + frac * trackW;
    mk(svg, 'line', { x1: tx, y1: 156, x2: tx, y2: 162, stroke: '#8b949e' });
    mk(
      svg,
      'text',
      { x: tx, y: 198, fill: '#8b949e', 'font-size': 10, 'text-anchor': 'middle' },
      `${fmtPos(frac * maxT, 2)} us`,
    );
  });
})();
