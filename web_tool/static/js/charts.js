/**
 * AIIDKIT — charts.js
 * All data visualisations: D3 UMAP scatter, Chart.js KM curves,
 * attribution bar chart, risk histogram, and cluster profiles table.
 * Exposes window.AIIDKIT_CHARTS
 */
'use strict';

window.AIIDKIT_CHARTS = (() => {

  // ---- Fluid font & formatting helpers ------------------------------
  function _escHtml(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function _shortHorizonLabel(h) {
    const n = parseInt(h, 10);
    if (n >= 360 && n % 360 === 0) return `${n / 360}y`;
    if (n === 180) return '6m';
    return `${n}d`;
  }

  function _scoreTitle(taskKey) {
    return String(taskKey || 'infection_bacteria').startsWith('infection_')
      ? 'Infection Score'
      : 'Risk Score';
  }

  // Returns the current computed root font size in px (tracks CSS clamp).
  function _rootFontSize() {
    return parseFloat(getComputedStyle(document.documentElement).fontSize) || 14;
  }
  // Convert a rem fraction to pixels at the current root size.
  function _scaledPx(remFraction) {
    return Math.round(_rootFontSize() * remFraction);
  }

  // Chart.js global theme — base size tracks CSS fluid root
  Chart.defaults.color = '#7C8DB5';
  Chart.defaults.font.family = "'Inter', sans-serif";
  Chart.defaults.font.size = _scaledPx(0.78);

  // UMAP dot radii — set at initUMAP() from canvas size so they stay
  // visually proportional regardless of screen width/DPI.
  let _umapDotR = 4.5;   // normal cohort dots
  let _umapEventR = 6.5;  // event-positive dots (slightly larger)
  let _umapStarOuter = 13; // new-patient star outer radius
  let _umapStarInner = 5.5; // new-patient star inner radius

  // Module-level chart instances (preserved for update calls)
  let _umapG = null, _umapScaleX = null, _umapScaleY = null;
  let _umapCurScaleX = null, _umapCurScaleY = null;
  let _umapPatientG = null;
  let _umapColorMode = 'cluster';
  let _umapData = [];
  let _umapPrevCoords = new Map();
  let _histChart = null;

  function _getThemeColors() {
    const isLight = document.documentElement.getAttribute('data-theme') === 'light';
    return {
      grid: isLight ? 'rgba(0,0,0,0.06)' : 'rgba(255,255,255,0.04)',
      textMuted: isLight ? '#64748B' : '#7C8DB5',
      text: isLight ? '#0F172A' : '#E4E8F0',
    };
  }

  // ================================================================
  // UMAP SCATTER  (D3.js v7)
  // ================================================================

  let _umapViewBoxW = 420;
  let _umapHorizon = null;
  let _lastGlobalBounds = null;
  let _lastPatientData = null;
  let _lastPatientCoords = null;
  let _lastTrajectory = null;
  let _lastSelectedFup = null;
  let _showTrajectory = false;
  let _onSelectFupCb = null;

  function _imminenceScore(d) {
    if (d && typeof d.days_to_event === 'number' && isFinite(d.days_to_event) && d.days_to_event >= 0) {
      // Perceptual log-time ramp across 0d..10y:
      // 0-15d -> 0.93-1.00 (crimson), 90d -> 0.75 (orange), 1y -> 0.50 (amber), 3y -> 0.27 (gold), 10y -> 0.00 (gray continuum)
      const s = 1 - Math.log(1 + d.days_to_event / 45) / Math.log(1 + 3650 / 45);
      return Math.max(0.0, Math.min(1.0, s));
    }
    const raw = Number(d?.event_imminence || 0);
    return raw > 0 ? Math.max(0.0, Math.min(1.0, Math.pow(raw, 0.72))) : 0.0;
  }

  function _dotStyle(d, mode, isLight) {
    if (mode === 'imminence') {
      const v = _imminenceScore(d);
      const baseOp = isLight ? 0.42 : 0.36;
      return {
        r: _umapDotR,
        opacity: v <= 0 ? baseOp : baseOp + (1 - baseOp) * Math.pow(v, 0.65),
        stroke: 'none',
        strokeWidth: 0,
      };
    }
    const isEv = d.true_label === 1;
    return {
      r: isEv ? _umapEventR : _umapDotR,
      opacity: isEv ? 1.0 : 0.65,
      stroke: isEv ? (isLight ? '#475569' : '#ffffff') : 'none',
      strokeWidth: isEv ? 1.8 : 0,
    };
  }

  function _sortUMAPPoints(pts, mode) {
    if (mode === 'imminence') {
      return [...pts].sort((a, b) => _imminenceScore(a) - _imminenceScore(b));
    }
    return [...pts].sort((a, b) => (a.true_label || 0) - (b.true_label || 0));
  }

  function _computeDotFill(d, mode) {
    if (mode === 'cluster') return d.cluster_color || '#888';
    if (mode === 'risk') {
      const t = Math.max(0, Math.min(1, d.risk_score || 0));
      // Green (#10B981) -> Light Amber-Orange (#F59E0B) -> Red (#EF4444)
      if (t < 0.5) {
        const u = t * 2;
        return `rgb(${Math.round(16 + (245 - 16) * u)},${Math.round(185 + (158 - 185) * u)},${Math.round(129 + (11 - 129) * u)})`;
      } else {
        const u = (t - 0.5) * 2;
        return `rgb(${Math.round(245 + (239 - 245) * u)},${Math.round(158 + (68 - 158) * u)},${Math.round(11 + (68 - 11) * u)})`;
      }
    }
    if (mode === 'imminence') {
      const isLight = document.documentElement.getAttribute('data-theme') === 'light';
      const grayRgb = isLight ? [196, 202, 212] : [100, 112, 134];
      const v = _imminenceScore(d);
      if (v <= 0) {
        return `rgb(${grayRgb[0]},${grayRgb[1]},${grayRgb[2]})`;
      }
      // 5-stop perceptual time-to-event continuum: gray (10y / no event) -> pale gold -> amber (1y) -> orange (90d) -> crimson (<30d)
      const stops = [
        [0.00, grayRgb],
        [0.25, [250, 214, 118]],
        [0.50, [245, 166, 35]],
        [0.76, [249, 106, 36]],
        [1.00, [225, 39, 46]],
      ];
      for (let i = 0; i < stops.length - 1; i++) {
        const [t0, c0] = stops[i];
        const [t1, c1] = stops[i + 1];
        if (v <= t1) {
          const u = Math.max(0, Math.min(1, (v - t0) / (t1 - t0)));
          return `rgb(${Math.round(c0[0] + (c1[0] - c0[0]) * u)},${Math.round(c0[1] + (c1[1] - c0[1]) * u)},${Math.round(c0[2] + (c1[2] - c0[2]) * u)})`;
        }
      }
      return 'rgb(225,39,46)';
    }
    return d.cluster_color || '#888';
  }

  function _bindUMAPDotEvents(selection, container, tip) {
    selection
      .style('cursor', 'pointer')
      .on('mouseover', function (ev, d) {
        d3.select(this).attr('opacity', 1).attr('r', d.true_label === 1 ? _umapEventR * 1.25 : _umapDotR * 1.45);
        const bx = container.getBoundingClientRect();
        const tipW = 195;
        const ex = ev.clientX - bx.left;
        const ey = ev.clientY - bx.top;

        let summaryLine = '';
        if (d.days_to_event !== undefined && d.days_to_event !== null) {
          summaryLine = `Next event: ${d.days_to_event} days`;
          if (d.true_label === 1) {
            summaryLine += `<br><span style="font-weight: 500; font-size: 0.65rem; opacity: 0.85;">(within prediction horizon)</span>`;
          }
        } else if (d.true_label === -100) {
          summaryLine = 'De-identified reference embedding';
        } else {
          summaryLine = 'No event observed';
        }

        let featuresHtml = '';
        if (d.summary && d.summary !== 'Stable course' && d.summary !== 'Standard profile') {
          featuresHtml = `<div class="tooltip-features" style="font-size:0.65rem;color:var(--text-muted);margin-top:2px;">Features: ${_escHtml(d.summary)}</div>`;
        }

        tip.classed('visible', true)
          .style('left', `${ex + tipW > bx.width ? ex - tipW - 8 : ex + 10}px`)
          .style('top', `${ey - 12}px`)
          .html(`
            <div class="tooltip-id">${_escHtml(d.id)}</div>
            <div class="tooltip-risk">Score: <strong style="color:${_escHtml(d.cluster_color)}">${Math.round(d.risk_score * 100)}/100</strong></div>
            <div class="tooltip-risk" style="font-size: 0.65rem; color: var(--text-muted);">Prob: ${d.calibrated_risk != null ? (d.calibrated_risk * 100).toFixed(1) + '%' : (d.risk_score * 100).toFixed(1) + '%'}</div>
            <div class="tooltip-cluster" style="color:${_escHtml(d.cluster_color)}">${_escHtml(d.cluster_name)}</div>
            <div class="tooltip-summary" style="font-weight: 600;">${summaryLine}</div>
            ${featuresHtml}
          `);
      })
      .on('mouseout', function (ev, d) {
        const isLight = document.documentElement.getAttribute('data-theme') === 'light';
        const st = _dotStyle(d, _umapColorMode, isLight);
        d3.select(this).attr('opacity', st.opacity).attr('r', st.r);
        tip.classed('visible', false);
      });
  }

  function _computeUMAPDomains(cohortData, globalBounds) {
    // Use common global 2nd-98th percentile bounds across all FUPs so the frame never jumps on slider scrub
    const bounds = globalBounds || _lastGlobalBounds || cohortData?.global_umap_bounds;
    const pts = cohortData?.patients || [];
    const xs = pts.map(d => d.umap_x);
    const ys = pts.map(d => d.umap_y);
    let minX = bounds?.min_x != null ? bounds.min_x : (d3.min(xs) ?? -1);
    let maxX = bounds?.max_x != null ? bounds.max_x : (d3.max(xs) ?? 1);
    let minY = bounds?.min_y != null ? bounds.min_y : (d3.min(ys) ?? -1);
    let maxY = bounds?.max_y != null ? bounds.max_y : (d3.max(ys) ?? 1);
    const px = ((maxX - minX) || 1) * 0.10;
    const py = ((maxY - minY) || 1) * 0.10;
    return {
      xDomain: [minX - px, maxX + px],
      yDomain: [minY - py, maxY + py],
    };
  }

  function initUMAP(cohortData, globalBounds) {
    const container = document.getElementById('umap-svg-container');
    if (!container) return;
    container.innerHTML = '';
    _umapData = cohortData.patients || [];
    if (cohortData.horizon != null) _umapHorizon = cohortData.horizon;
    if (globalBounds) _lastGlobalBounds = globalBounds;

    const W = container.clientWidth || 420;
    const H = container.clientHeight || 260;
    _umapViewBoxW = W;
    const _legW = Math.round(_rootFontSize() * 7.8);
    const m = { top: 14, right: _legW + 14, bottom: 14, left: 14 };
    const iW = W - m.left - m.right;
    const iH = H - m.top - m.bottom;

    _umapDotR = Math.max(3.5, Math.min(7, iH * 0.012));
    _umapEventR = Math.max(5.0, Math.min(10, iH * 0.016));
    _umapStarOuter = Math.max(11, Math.min(18, iH * 0.034));
    _umapStarInner = _umapStarOuter * 0.42;

    const { xDomain, yDomain } = _computeUMAPDomains(cohortData, globalBounds);
    _umapScaleX = d3.scaleLinear().domain(xDomain).range([0, iW]);
    _umapScaleY = d3.scaleLinear().domain(yDomain).range([iH, 0]);
    _umapCurScaleX = _umapScaleX;
    _umapCurScaleY = _umapScaleY;

    const svg = d3.select(container)
      .append('svg')
      .attr('viewBox', `0 0 ${W} ${H}`)
      .attr('width', '100%').attr('height', '100%');

    svg.append('rect').attr('width', W).attr('height', H).attr('fill', 'var(--umap-bg)');

    const defs = svg.append('defs');
    defs.append('clipPath').attr('id', 'umap-clip')
      .append('rect').attr('x', -15).attr('y', -15).attr('width', iW + 30).attr('height', iH + 30);

    // Arrowhead marker for patient longitudinal trajectory segments
    defs.append('marker')
      .attr('id', 'umap-traj-arrow')
      .attr('viewBox', '0 -4 8 8')
      .attr('refX', 7)
      .attr('refY', 0)
      .attr('markerWidth', 5.5)
      .attr('markerHeight', 5.5)
      .attr('orient', 'auto')
      .append('path')
      .attr('d', 'M0,-3.2L7,0L0,3.2Z')
      .attr('fill', '#F59E0B');

    _umapG = svg.append('g').attr('transform', `translate(${m.left},${m.top})`);
    const ptG = _umapG.append('g').attr('clip-path', 'url(#umap-clip)').attr('class', 'pts');

    // Semantic zoom: rescales X/Y coordinates without scaling dot radii, stars, or text
    const zoom = d3.zoom().scaleExtent([0.4, 20]).on('zoom', ev => {
      _umapCurScaleX = ev.transform.rescaleX(_umapScaleX);
      _umapCurScaleY = ev.transform.rescaleY(_umapScaleY);
      ptG.selectAll('circle.umap-pt')
        .attr('cx', d => _umapCurScaleX(d.umap_x))
        .attr('cy', d => _umapCurScaleY(d.umap_y));
      if (_umapPatientG) {
        const splineGen = d3.line()
          .x(d => _umapCurScaleX(d.umap_x))
          .y(d => _umapCurScaleY(d.umap_y))
          .curve(d3.curveCatmullRom.alpha(0.5));
        _umapPatientG.selectAll('path.umap-traj-spline-halo, path.umap-traj-spline')
          .attr('d', d => splineGen(d));
        const splineEl = _umapPatientG.select('path.umap-traj-spline').node();
        const trailLayer = _umapPatientG.select('g.umap-traj-trail');
        if (splineEl && !trailLayer.empty()) {
          const pts = d3.select(splineEl).datum() || [];
          _renderTrajTrailDots(trailLayer, splineEl, pts, _umapCurScaleX, _umapCurScaleY);
        }
        _umapPatientG.selectAll('g.umap-traj-milestone')
          .attr('transform', d => `translate(${_umapCurScaleX(d.umap_x)},${_umapCurScaleY(d.umap_y)})`);
        _umapPatientG.selectAll('g.umap-active-star')
          .attr('transform', d => `translate(${_umapCurScaleX(d.umapX)},${_umapCurScaleY(d.umapY)})`);
        _umapPatientG.selectAll('circle.umap-pulse-circle')
          .attr('cx', d => _umapCurScaleX(d.umapX))
          .attr('cy', d => _umapCurScaleY(d.umapY));
      }
    });
    svg.call(zoom);

    const tip = d3.select(container).append('div').attr('class', 'umap-tooltip');
    const isLight = document.documentElement.getAttribute('data-theme') === 'light';

    const circles = ptG.selectAll('circle.umap-pt')
      .data(_sortUMAPPoints(_umapData, _umapColorMode), d => d.id)
      .join('circle')
      .attr('class', 'umap-pt')
      .attr('cx', d => _umapCurScaleX(d.umap_x))
      .attr('cy', d => _umapCurScaleY(d.umap_y))
      .attr('r', d => _dotStyle(d, _umapColorMode, isLight).r)
      .attr('fill', d => _computeDotFill(d, _umapColorMode))
      .attr('opacity', d => _dotStyle(d, _umapColorMode, isLight).opacity)
      .attr('stroke', d => _dotStyle(d, _umapColorMode, isLight).stroke)
      .attr('stroke-width', d => _dotStyle(d, _umapColorMode, isLight).strokeWidth);

    _umapPrevCoords.clear();
    _umapData.forEach(d => {
      _umapPrevCoords.set(d.id, { x: _umapCurScaleX(d.umap_x), y: _umapCurScaleY(d.umap_y) });
    });

    _bindUMAPDotEvents(circles, container, tip);

    _umapPatientG = _umapG.append('g').attr('clip-path', 'url(#umap-clip)');
    if (_lastPatientCoords) {
      updateUMAPWithPatient();
    }
    _drawUMAPLegend(_umapColorMode);
  }

  function updateUMAPCohort(cohortData, globalBounds) {
    if (!cohortData) return;
    if (globalBounds) _lastGlobalBounds = globalBounds;
    if (!_umapG || !_umapScaleX || !_umapScaleY) {
      initUMAP(cohortData, globalBounds);
      return;
    }
    const sx = _umapCurScaleX || _umapScaleX;
    const sy = _umapCurScaleY || _umapScaleY;
    _umapData = cohortData.patients || [];
    if (cohortData.horizon != null) _umapHorizon = cohortData.horizon;
    const container = document.getElementById('umap-svg-container');
    if (!container) return;
    let tip = d3.select(container).select('.umap-tooltip');
    if (tip.empty()) {
      tip = d3.select(container).append('div').attr('class', 'umap-tooltip');
    }

    const ptG = _umapG.select('g.pts');
    const isLight = document.documentElement.getAttribute('data-theme') === 'light';
    const strokeCol = isLight ? '#475569' : '#ffffff';

    // Interrupt any in-flight slider transitions and snapshot exact live DOM (cx, cy) positions
    // so rapid slider scrubbing always animates smoothly from each patient's current position!
    ptG.selectAll('circle.umap-pt').interrupt().each(function (d) {
      if (d && d.id) {
        const curX = parseFloat(this.getAttribute('cx'));
        const curY = parseFloat(this.getAttribute('cy'));
        if (Number.isFinite(curX) && Number.isFinite(curY)) {
          _umapPrevCoords.set(d.id, { x: curX, y: curY });
        }
      }
    });

    const sortedPts = _sortUMAPPoints(_umapData, _umapColorMode);
    const joined = ptG.selectAll('circle.umap-pt')
      .data(sortedPts, d => d.id)
      .join(
        enter => enter.append('circle')
          .attr('class', 'umap-pt')
          .attr('cx', d => _umapPrevCoords.get(d.id)?.x ?? sx(d.umap_x))
          .attr('cy', d => _umapPrevCoords.get(d.id)?.y ?? sy(d.umap_y))
          .attr('r', d => _umapPrevCoords.has(d.id) ? _dotStyle(d, _umapColorMode, isLight).r : 0)
          .attr('fill', d => _computeDotFill(d, _umapColorMode))
          .attr('opacity', d => _umapPrevCoords.has(d.id) ? _dotStyle(d, _umapColorMode, isLight).opacity : 0),
        update => update,
        exit => exit
          .classed('umap-pt', false)
          .classed('umap-pt-exiting', true)
          .transition().duration(200).attr('r', 0).attr('opacity', 0).remove()
      );

    _bindUMAPDotEvents(joined, container, tip);

    joined.transition().duration(320).ease(d3.easeCubicOut)
      .attr('cx', d => sx(d.umap_x))
      .attr('cy', d => sy(d.umap_y))
      .attr('r', d => _dotStyle(d, _umapColorMode, isLight).r)
      .attr('fill', d => _computeDotFill(d, _umapColorMode))
      .attr('opacity', d => _dotStyle(d, _umapColorMode, isLight).opacity)
      .attr('stroke', d => _dotStyle(d, _umapColorMode, isLight).stroke)
      .attr('stroke-width', d => _dotStyle(d, _umapColorMode, isLight).strokeWidth);

    sortedPts.forEach(d => {
      _umapPrevCoords.set(d.id, { x: sx(d.umap_x), y: sy(d.umap_y) });
    });

    _drawUMAPLegend(_umapColorMode);
  }

  function _drawUMAPLegend(mode) {
    const container = document.getElementById('umap-svg-container');
    if (!container) return;
    const svg = d3.select(container).select('svg');
    if (svg.empty()) return;

    svg.select('.umap-legend-group').remove();

    const svgNode = svg.node();
    let viewBoxW = _umapViewBoxW || 420;
    if (svgNode && svgNode.viewBox && svgNode.viewBox.baseVal && svgNode.viewBox.baseVal.width > 0) {
      viewBoxW = svgNode.viewBox.baseVal.width;
    }

    const legW = Math.round(_rootFontSize() * 7.8);

    const legDotR = _umapDotR;
    const legStarOuter = legDotR * 1.3;
    const legStarInner = legStarOuter * 0.42;
    const legFontPx = _scaledPx(0.68);

    const rowH = Math.max(legStarOuter * 2 + 6, _scaledPx(1.55));
    const cy = rowH / 2;
    const symX = legStarOuter + 3;
    const textX = symX + legStarOuter + 7;

    const isLight = document.documentElement.getAttribute('data-theme') === 'light';
    const strokeColor = isLight ? '#475569' : '#ffffff';
    const isImminence = mode === 'imminence';
    const isRisk = mode === 'risk';
    const hasColorbar = isImminence || isRisk;

    let colorItems = [];
    if (mode === 'cluster') {
      const hasMedium = _umapData && _umapData.some(d => d.cluster === 2 || d.cluster_name === 'Medium risk');
      colorItems = [
        { label: 'High risk', color: '#EF4444' },
      ];
      if (hasMedium) {
        colorItems.push({ label: 'Medium risk', color: '#F59E0B' });
      }
      colorItems.push({ label: 'Low risk', color: '#10B981' });
    }

    const hasObservedEvents = _umapData && _umapData.some(d => d.true_label === 1);
    const showObservedRow = hasObservedEvents && !isImminence;
    const hasTraj = false;
    const barExtraH = hasColorbar ? (rowH * 1.45) : 0;
    const numRows = (isImminence ? 1 : (isRisk ? 0 : colorItems.length)) + (showObservedRow ? 1 : 0) + 1 + (hasTraj ? 1 : 0);
    const legHeight = barExtraH + numRows * rowH + 8;

    const lg = svg.append('g')
      .attr('class', 'umap-legend-group')
      .attr('transform', `translate(${viewBoxW - legW - 10}, 18)`);

    lg.append('rect')
      .attr('x', -4).attr('y', -4)
      .attr('width', legW).attr('height', legHeight)
      .attr('rx', 6)
      .attr('fill', 'var(--legend-bg)').attr('stroke', 'var(--legend-border)');

    function _legText(parent, label) {
      parent.append('text')
        .attr('x', textX).attr('y', cy)
        .attr('dominant-baseline', 'central')
        .attr('fill', 'var(--legend-text)')
        .attr('font-size', `${legFontPx}px`)
        .attr('font-family', "'Inter',sans-serif")
        .text(label);
    }

    let curY = 0;
    if (hasColorbar) {
      const gradId = isImminence ? 'umap-imminence-leg-grad' : 'umap-risk-leg-grad';
      const grayHex = isLight ? '#C4CAD4' : '#647086';
      const defs = lg.append('defs');
      const grad = defs.append('linearGradient')
        .attr('id', gradId)
        .attr('x1', '0%').attr('y1', '0%')
        .attr('x2', '100%').attr('y2', '0%');
      if (isImminence) {
        grad.append('stop').attr('offset', '0%').attr('stop-color', grayHex);
        grad.append('stop').attr('offset', '25%').attr('stop-color', '#FAD676');
        grad.append('stop').attr('offset', '50%').attr('stop-color', '#F5A623');
        grad.append('stop').attr('offset', '76%').attr('stop-color', '#F96A24');
        grad.append('stop').attr('offset', '100%').attr('stop-color', '#E1272E');
      } else {
        grad.append('stop').attr('offset', '0%').attr('stop-color', '#10B981');
        grad.append('stop').attr('offset', '50%').attr('stop-color', '#F59E0B');
        grad.append('stop').attr('offset', '100%').attr('stop-color', '#EF4444');
      }

      const barX = 4;
      const barW = legW - 16;
      const barH = 8;
      lg.append('rect')
        .attr('x', barX).attr('y', 4)
        .attr('width', barW).attr('height', barH)
        .attr('rx', 4)
        .attr('fill', `url(#${gradId})`);

      const lblY = 16 + legFontPx * 0.55;
      const tickFontPx = isImminence ? Math.max(8, legFontPx * 0.88) : legFontPx;
      lg.append('text')
        .attr('x', barX).attr('y', lblY)
        .attr('text-anchor', 'start')
        .attr('fill', 'var(--legend-text)')
        .attr('font-size', `${tickFontPx}px`)
        .attr('font-family', "'Inter',sans-serif")
        .text(isImminence ? '10y' : 'Low');
      if (isImminence) {
        lg.append('text')
          .attr('x', barX + barW * 0.5).attr('y', lblY)
          .attr('text-anchor', 'middle')
          .attr('fill', 'var(--legend-text)')
          .attr('font-size', `${tickFontPx}px`)
          .attr('font-family', "'Inter',sans-serif")
          .text('1y');
      }
      lg.append('text')
        .attr('x', barX + barW).attr('y', lblY)
        .attr('text-anchor', 'end')
        .attr('fill', 'var(--legend-text)')
        .attr('font-size', `${tickFontPx}px`)
        .attr('font-family', "'Inter',sans-serif")
        .text(isImminence ? '<30d' : 'High');

      curY = barExtraH;

      if (isImminence) {
        // Uncircled gray dot = No event (same radius as plot dots)
        const noEvRow = lg.append('g').attr('transform', `translate(0,${curY})`);
        noEvRow.append('circle')
          .attr('cx', symX).attr('cy', cy).attr('r', legDotR)
          .attr('fill', grayHex).attr('opacity', 0.85);
        _legText(noEvRow, 'No event');
        curY += rowH;
      }
    } else {
      colorItems.forEach((e, i) => {
        const g = lg.append('g').attr('transform', `translate(0,${i * rowH})`);
        g.append('circle')
          .attr('cx', symX).attr('cy', cy).attr('r', legDotR)
          .attr('fill', e.color).attr('opacity', 0.85);
        _legText(g, e.label);
      });
      curY = colorItems.length * rowH;
    }

    if (showObservedRow) {
      const hVal = _lastPatientData?.selected_horizon || _umapHorizon;
      const obsLabel = hVal ? `Event in ${_shortHorizonLabel(hVal)}` : 'Event in horizon';
      const evRow = lg.append('g').attr('transform', `translate(0,${curY})`);
      evRow.append('circle')
        .attr('cx', symX).attr('cy', cy).attr('r', legDotR)
        .attr('fill', '#7C8DB5').attr('opacity', 0.65)
        .attr('stroke', strokeColor).attr('stroke-width', 1.8);
      _legText(evRow, obsLabel);
      curY += rowH;
    }

    const starColor = isLight ? '#2563EB' : '#38BDF8';
    const stRow = lg.append('g').attr('transform', `translate(0,${curY})`);
    stRow.append('path')
      .attr('d', _starPath(symX, cy, legStarOuter, legStarInner, 5))
      .attr('fill', starColor).attr('stroke', strokeColor).attr('stroke-width', 0.8);
    _legText(stRow, 'Active patient');
    curY += rowH;

    if (hasTraj) {
      const trRow = lg.append('g').attr('transform', `translate(0,${nextRowIdx * rowH})`);
      const xL = symX - legStarOuter;
      const xR = symX + legStarOuter;
      trRow.append('path')
        .attr('d', `M${xL},${cy + 2} Q${symX},${cy - 4.5} ${xR},${cy + 1.5}`)
        .attr('fill', 'none')
        .attr('stroke', '#F59E0B')
        .attr('stroke-width', 1.8)
        .attr('stroke-linecap', 'round')
        .attr('opacity', 0.45);
      trRow.append('circle')
        .attr('cx', xL + (xR - xL) * 0.25).attr('cy', cy - 0.5).attr('r', 1.8)
        .attr('fill', '#FFD700').attr('opacity', 0.42);
      trRow.append('circle')
        .attr('cx', symX + 1.5).attr('cy', cy - 0.8).attr('r', Math.max(2.4, legDotR * 0.65))
        .attr('fill', '#FFD700').attr('stroke', strokeColor).attr('stroke-width', 1.0)
        .attr('opacity', 0.82);
      _legText(trRow, 'Patient course');
    }
  }

  // Render subtle semi-transparent interpolated trail dots along a Catmull-Rom trajectory spline
  function _renderTrajTrailDots(trailLayer, splineNode, trajPts, sx, sy) {
    trailLayer.selectAll('*').remove();
    if (!splineNode || !trajPts || trajPts.length < 2) return;
    const totalLen = splineNode.getTotalLength();
    if (!Number.isFinite(totalLen) || totalLen < 16) return;

    const landmarks = trajPts.map(pt => ({ x: sx(pt.umap_x), y: sy(pt.umap_y) }));
    const spacing = Math.max(14, totalLen / 26);
    const nSteps = Math.max(2, Math.floor(totalLen / spacing));

    for (let i = 1; i < nSteps; i++) {
      const t = i / nSteps;
      const p = splineNode.getPointAtLength(t * totalLen);
      // Skip trail dots that sit right on top of an exact FUP dot or the active star
      let tooClose = false;
      for (let k = 0; k < landmarks.length; k++) {
        const dx = p.x - landmarks[k].x;
        const dy = p.y - landmarks[k].y;
        const minClear = (k === landmarks.length - 1) ? 14 : 9.5;
        if (dx * dx + dy * dy < minClear * minClear) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      trailLayer.append('circle')
        .attr('cx', p.x)
        .attr('cy', p.y)
        .attr('r', 2.0 + 1.1 * t)
        .attr('fill', '#FFD700')
        .attr('stroke', '#F59E0B')
        .attr('stroke-width', 0.7)
        .attr('opacity', 0.18 + 0.34 * t)
        .style('pointer-events', 'none');
    }
  }

  function updateUMAPWithPatient(umapX, umapY, patientData, trajectory, selectedFup, showTrajectory, onSelectFup) {
    if (umapX != null && umapY != null) {
      _lastPatientCoords = { umapX, umapY };
    }
    if (patientData) {
      _lastPatientData = patientData;
    }
    if (Array.isArray(trajectory)) {
      _lastTrajectory = trajectory;
    }
    if (selectedFup != null) {
      _lastSelectedFup = selectedFup;
    }
    if (typeof showTrajectory === 'boolean') {
      _showTrajectory = showTrajectory;
    }
    if (typeof onSelectFup === 'function') {
      _onSelectFupCb = onSelectFup;
    }

    const activeCoords = _lastPatientCoords || (patientData ? { umapX: patientData.umap_x, umapY: patientData.umap_y } : null);
    const activeData = patientData || _lastPatientData;
    const activeTraj = _lastTrajectory || activeData?.trajectory || [];
    const activeFup = _lastSelectedFup != null ? _lastSelectedFup : (activeData?.fup ?? 0);

    if (!activeCoords || !_umapPatientG || !_umapScaleX || !_umapScaleY) return;

    const sx = _umapCurScaleX || _umapScaleX;
    const sy = _umapCurScaleY || _umapScaleY;
    const px = sx(activeCoords.umapX);
    const py = sy(activeCoords.umapY);
    _umapPatientG.selectAll('*').remove();
    _umapPatientG.raise();

    const isLight = document.documentElement.getAttribute('data-theme') === 'light';
    const starStroke = isLight ? '#1E293B' : '#ffffff';
    const haloStroke = isLight ? 'rgba(255,255,255,0.88)' : 'rgba(15,17,21,0.88)';
    const pathColor = isLight ? '#D97706' : '#FBBF24';

    const container = document.getElementById('umap-svg-container');
    if (!container) return;
    let tip = d3.select(container).select('.umap-tooltip');
    if (tip.empty()) {
      tip = d3.select(container).append('div').attr('class', 'umap-tooltip');
    }

    // Historical course-path trace disabled on UMAP (only current-FUP patient star is shown)
    const pastTraj = [];
    if (false && _showTrajectory && pastTraj.length > 1) {
      const trajG = _umapPatientG.append('g').attr('class', 'umap-trajectory-layer');
      const splineGen = d3.line()
        .x(d => sx(d.umap_x))
        .y(d => sy(d.umap_y))
        .curve(d3.curveCatmullRom.alpha(0.5));

      // Subtle soft halo under the spline
      trajG.append('path')
        .datum(pastTraj)
        .attr('class', 'umap-traj-spline-halo')
        .attr('d', splineGen)
        .attr('fill', 'none')
        .attr('stroke', haloStroke)
        .attr('stroke-width', 4.6)
        .attr('stroke-linecap', 'round')
        .attr('opacity', 0.28)
        .style('pointer-events', 'none');

      // Smooth semi-transparent golden spline (no heavy arrowheads)
      const splinePath = trajG.append('path')
        .datum(pastTraj)
        .attr('class', 'umap-traj-spline')
        .attr('d', splineGen)
        .attr('fill', 'none')
        .attr('stroke', pathColor)
        .attr('stroke-width', 2.2)
        .attr('stroke-linecap', 'round')
        .attr('opacity', 0.36)
        .style('pointer-events', 'none');

      // Semi-transparent interpolated trail dots between FUPs (fading in toward activeFup)
      const trailLayer = trajG.append('g').attr('class', 'umap-traj-trail');
      _renderTrajTrailDots(trailLayer, splinePath.node(), pastTraj, sx, sy);

      // Clickable milestone nodes at each exact past FUP landmark (more opaque than trail dots)
      pastTraj.forEach((pt, idx) => {
        if (pt.fup === activeFup) return;
        const mx = sx(pt.umap_x);
        const my = sy(pt.umap_y);
        const nodeR = Math.max(4.4, _umapDotR * 1.05);
        const progress = pastTraj.length > 1 ? (idx / (pastTraj.length - 1)) : 0.5;
        const baseOpacity = 0.62 + 0.24 * progress;

        const mGroup = trajG.append('g')
          .datum(pt)
          .attr('class', 'umap-traj-milestone')
          .attr('transform', `translate(${mx},${my})`)
          .style('cursor', 'pointer')
          .attr('pointer-events', 'all');

        // Hit target
        mGroup.append('circle')
          .attr('cx', 0).attr('cy', 0).attr('r', 15)
          .attr('fill', 'transparent');

        const mCircle = mGroup.append('circle')
          .attr('cx', 0).attr('cy', 0)
          .attr('r', nodeR)
          .attr('fill', '#FFD700')
          .attr('stroke', starStroke)
          .attr('stroke-width', 1.5)
          .attr('opacity', baseOpacity);

        // Compact day label next to milestone node
        const lblText = `${pt.fup}d`;
        mGroup.append('text')
          .attr('x', 0)
          .attr('y', -nodeR - 5)
          .attr('text-anchor', 'middle')
          .attr('font-family', "'Inter', sans-serif")
          .attr('font-size', `${_scaledPx(0.58)}px`)
          .attr('font-weight', '600')
          .attr('fill', isLight ? '#111827' : '#F3F4F6')
          .attr('stroke', haloStroke)
          .attr('stroke-width', 2.8)
          .attr('paint-order', 'stroke')
          .attr('opacity', 0.85)
          .text(lblText);

        mGroup
          .on('mouseenter mouseover', function (ev) {
            mCircle.attr('r', nodeR * 1.3).attr('stroke-width', 2.4).attr('opacity', 1.0);
            const bx = container.getBoundingClientRect();
            const tipW = 215;
            const ex = ev.clientX - bx.left;
            const ey = ev.clientY - bx.top;
            const pData = activeData || {};
            const activeTask = pData.task || 'infection_bacteria';
            const activeHorizon = pData.selected_horizon || 90;
            const hKey = `${activeHorizon}d`;
            const stTask = pt.tasks?.[activeTask];
            const stScore = stTask?.risk_scores?.[hKey] != null ? Math.round(stTask.risk_scores[hKey] * 100) : '—';
            const stCalib = stTask?.calibrated_risks?.[hKey] != null ? (stTask.calibrated_risks[hKey] * 100).toFixed(1) + '%' : '—';

            tip.classed('visible', true)
              .style('left', `${ex + tipW > bx.width ? ex - tipW - 10 : ex + 12}px`)
              .style('top', `${ey - 15}px`)
              .html(`
                <div class="tooltip-id" style="color:#F59E0B; font-weight:700; font-size:0.76rem;">● Patient at Day ${pt.fup}</div>
                <div class="tooltip-risk" style="font-size:0.72rem;">${_scoreTitle(activeTask)}: <strong>${stScore}/100</strong> <span style="font-size:0.65rem; opacity:0.8;">(${_shortHorizonLabel(activeHorizon)})</span></div>
                <div class="tooltip-risk" style="font-size:0.66rem; color:var(--text-muted);">Calibrated prob: ${stCalib} · ${pt.n_events ?? '—'} events</div>
                <div class="tooltip-summary" style="font-weight:600; margin-top:3px; font-size:0.66rem; color:var(--accent);">Click to inspect Day ${pt.fup} stage</div>
              `);
          })
          .on('mouseleave mouseout', function () {
            mCircle.attr('r', nodeR).attr('stroke-width', 1.5).attr('opacity', baseOpacity);
            tip.classed('visible', false);
          })
          .on('click', function (ev) {
            ev.stopPropagation();
            tip.classed('visible', false);
            if (typeof _onSelectFupCb === 'function') {
              _onSelectFupCb(pt.fup);
            }
          });
      });
    }

    // 2. Draw pulsing halo and golden star at the active FUP stage
    const pulseR = _umapStarOuter * 1.08;
    const pulseEnd = _umapStarOuter * 2.5;

    _umapPatientG.append('circle')
      .datum(activeCoords)
      .attr('class', 'umap-pulse-circle')
      .attr('cx', px).attr('cy', py).attr('r', pulseR)
      .attr('fill', 'none').attr('stroke', isLight ? '#2563EB' : '#38BDF8').attr('stroke-width', 2)
      .attr('opacity', 0.8)
      .transition().duration(1000).ease(d3.easeExpOut)
      .attr('r', pulseEnd).attr('opacity', 0);

    const starGroup = _umapPatientG.append('g')
      .datum(activeCoords)
      .attr('class', 'umap-active-star')
      .attr('transform', `translate(${px},${py})`)
      .style('cursor', 'pointer')
      .attr('pointer-events', 'all');

    starGroup.append('circle')
      .attr('cx', 0)
      .attr('cy', 0)
      .attr('r', 22)
      .attr('fill', 'transparent')
      .attr('pointer-events', 'all');

    const starNode = starGroup.append('path')
      .attr('d', _starPath(0, 0, _umapStarOuter * 1.4, _umapStarInner * 1.4, 5))
      .attr('fill', isLight ? '#2563EB' : '#38BDF8')
      .attr('stroke', isLight ? '#ffffff' : '#0F172A')
      .attr('stroke-width', 2.2)
      .attr('opacity', 0)
      .attr('pointer-events', 'none');

    starNode.transition().duration(350).attr('opacity', 1);

    if (activeTraj.length > 1) {
      starGroup.append('text')
        .attr('x', 0)
        .attr('y', -_umapStarOuter * 1.4 - 5)
        .attr('text-anchor', 'middle')
        .attr('font-family', "'Plus Jakarta Sans', 'Inter', sans-serif")
        .attr('font-size', `${_scaledPx(0.65)}px`)
        .attr('font-weight', '800')
        .attr('fill', isLight ? '#1D4ED8' : '#38BDF8')
        .attr('stroke', haloStroke)
        .attr('stroke-width', 3.5)
        .attr('paint-order', 'stroke')
        .attr('pointer-events', 'none')
        .text(`Day ${activeFup}`);
    }

    starGroup
      .on('mouseenter mouseover', function (ev) {
        starNode.attr('stroke-width', 3.5);
        const bx = container.getBoundingClientRect();
        const tipW = 235;
        const ex = ev.clientX - bx.left;
        const ey = ev.clientY - bx.top;

        const pData = activeData || {};
        const activeTask = pData.task || 'infection_bacteria';
        const activeHorizon = pData.selected_horizon || 90;
        const horizonKey = `${activeHorizon}d`;
        const scoreVal = pData.risk_scores?.[horizonKey] ?? pData.risk_score ?? 0;
        const scoreInt = Math.round(scoreVal * 100);
        const catName = _escHtml(pData.risk_category || pData.cluster_name || 'Active Patient');
        const catColor = _escHtml(pData.risk_color || pData.cluster_color || (catName === 'Medium risk' ? '#F59E0B' : catName === 'Low risk' ? '#10B981' : '#EF4444'));
        const horizonLabel = _shortHorizonLabel(activeHorizon);

        let nextEv = 'Stable course (no imminent event)';
        if (pData.days_to_event != null) {
          nextEv = `Next event: ~${pData.days_to_event} days`;
        }

        let summaryHtml = '';
        if (pData.events_with_scores && pData.events_with_scores.length > 0) {
          const topEvs = pData.events_with_scores
            .slice(0, 3)
            .map(e => `${_escHtml(e.entity || '')}: ${_escHtml(e.attribute || '')} (${_escHtml(e.value || '')})`)
            .join('<br>');
          summaryHtml = `<div class="tooltip-features" style="font-size:0.65rem;color:var(--text-muted);margin-top:4px;line-height:1.3;"><strong>Key events (up to Day ${activeFup}):</strong><br>${topEvs}</div>`;
        }

        tip.classed('visible', true)
          .style('left', `${ex + tipW > bx.width ? ex - tipW - 10 : ex + 12}px`)
          .style('top', `${ey - 15}px`)
          .html(`
            <div class="tooltip-id" style="color:${isLight ? '#2563EB' : '#38BDF8'}; font-weight:700; font-size:0.78rem;">★ Active Patient (Day ${activeFup})</div>
            <div class="tooltip-risk" style="font-size:0.74rem;">${_scoreTitle(activeTask)}: <strong style="color:${catColor}">${scoreInt}/100</strong> <span style="font-size:0.68rem; opacity:0.8;">(${horizonLabel})</span></div>
            <div class="tooltip-cluster" style="color:${catColor}; font-weight:600; font-size:0.72rem;">Subgroup: ${catName}</div>
            <div class="tooltip-summary" style="font-weight:600; margin-top:2px; font-size:0.70rem;">${nextEv}</div>
            ${summaryHtml}
          `);
      })
      .on('mouseleave mouseout', function () {
        starNode.attr('stroke-width', 2);
        tip.classed('visible', false);
      });

    _drawUMAPLegend(_umapColorMode);
  }

  function _starPath(cx, cy, outerR, innerR, pts) {
    let path = '';
    const step = Math.PI / pts;
    for (let i = 0; i < 2 * pts; i++) {
      const r = i % 2 === 0 ? outerR : innerR;
      const a = i * step - Math.PI / 2;
      path += `${i === 0 ? 'M' : 'L'}${(cx + r * Math.cos(a)).toFixed(2)},${(cy + r * Math.sin(a)).toFixed(2)} `;
    }
    return path + 'Z';
  }

  function toggleUMAPColorMode(mode) {
    _umapColorMode = mode;
    document.getElementById('umap-toggle-cluster')?.classList.toggle('active', mode === 'cluster');
    document.getElementById('umap-toggle-risk')?.classList.toggle('active', mode === 'risk');
    document.getElementById('umap-toggle-imminence')?.classList.toggle('active', mode === 'imminence');

    _drawUMAPLegend(mode);
    if (!_umapG || !_umapData.length) return;

    const isLight = document.documentElement.getAttribute('data-theme') === 'light';
    const sel = _umapG.selectAll('circle.umap-pt');
    if (mode === 'imminence') {
      sel.sort((a, b) => _imminenceScore(a) - _imminenceScore(b));
    } else {
      sel.sort((a, b) => (a.true_label || 0) - (b.true_label || 0));
    }
    sel.transition().duration(350)
      .attr('r', d => _dotStyle(d, mode, isLight).r)
      .attr('fill', d => _computeDotFill(d, mode))
      .attr('opacity', d => _dotStyle(d, mode, isLight).opacity)
      .attr('stroke', d => _dotStyle(d, mode, isLight).stroke)
      .attr('stroke-width', d => _dotStyle(d, mode, isLight).strokeWidth);
  }

  // ================================================================
  // RISK HISTOGRAM  (Chart.js v4)
  // ================================================================

  function _computeCommonHistYMax(distribution, allHorizonDistributions) {
    const dists = Array.isArray(allHorizonDistributions) && allHorizonDistributions.length
      ? allHorizonDistributions
      : (distribution ? [distribution] : []);
    let maxBin = 0;
    for (const d of dists) {
      if (!d || !Array.isArray(d.values)) continue;
      const { counts } = _binValues(d.values, 10);
      for (const c of counts) {
        if (c > maxBin) maxBin = c;
      }
    }
    if (maxBin <= 0) return undefined;
    const step = maxBin <= 20 ? 5 : 10;
    return Math.ceil((maxBin * 1.08) / step) * step;
  }

  function initHistogram(distribution, taskKey = 'infection_bacteria', allHorizonDistributions = null) {
    const canvas = document.getElementById('hist-canvas');
    if (!canvas) return;
    if (_histChart) { _histChart.destroy(); _histChart = null; }

    const { binLabels, counts } = _binValues(distribution.values, 10);
    const commonYMax = _computeCommonHistYMax(distribution, allHorizonDistributions);
    const barColors = binLabels.map((_, i) => {
      const t = i / (binLabels.length - 1);
      // Green (#10B981) -> Light Amber-Orange (#F59E0B) -> Red (#EF4444)
      if (t < 0.5) {
        const u = t * 2;
        return `rgba(${Math.round(16 + (245 - 16) * u)},${Math.round(185 + (158 - 185) * u)},${Math.round(129 + (11 - 129) * u)},0.78)`;
      }
      const u = (t - 0.5) * 2;
      return `rgba(${Math.round(245 + (239 - 245) * u)},${Math.round(158 + (68 - 158) * u)},${Math.round(11 + (68 - 11) * u)},0.78)`;
    });

    const histLinePlugin = {
      id: 'histLine',
      afterDatasetsDraw(chart) {
        const opt = chart.options.plugins.histLine;
        if (opt.riskScore == null) return;
        const { ctx, scales } = chart;
        const xPx = scales.x.left + opt.riskScore * (scales.x.right - scales.x.left);
        const yTop = scales.y.top;
        const yBot = scales.y.bottom;

        // Retrieve active patient badge colors dynamically from CSS variables
        const style = getComputedStyle(document.documentElement);
        const textCol = style.getPropertyValue('--active-patient-text').trim() || '#2563EB';
        const bgCol = style.getPropertyValue('--active-patient-bg').trim() || 'rgba(37, 99, 235, 0.12)';
        const borderCol = style.getPropertyValue('--active-patient-border').trim() || 'rgba(37, 99, 235, 0.40)';

        ctx.save();

        // 0. Draw MC-Dropout 80% uncertainty shading band around the patient's risk score
        if (Array.isArray(opt.riskInterval) && opt.riskInterval.length === 2) {
          const [sLo, sHi] = opt.riskInterval;
          if (typeof sLo === 'number' && typeof sHi === 'number' && sHi > sLo) {
            const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
            const xLo = scales.x.left + Math.max(0, Math.min(1, sLo)) * (scales.x.right - scales.x.left);
            const xHi = scales.x.left + Math.max(0, Math.min(1, sHi)) * (scales.x.right - scales.x.left);
            const bandW = Math.max(4, xHi - xLo);
            ctx.fillStyle = isDark ? 'rgba(56, 189, 248, 0.14)' : 'rgba(37, 99, 235, 0.11)';
            ctx.fillRect(xLo, yTop, bandW, yBot - yTop);
            ctx.beginPath();
            ctx.moveTo(xLo, yTop);
            ctx.lineTo(xLo, yBot);
            ctx.moveTo(xLo + bandW, yTop);
            ctx.lineTo(xLo + bandW, yBot);
            ctx.strokeStyle = isDark ? 'rgba(56, 189, 248, 0.40)' : 'rgba(37, 99, 235, 0.34)';
            ctx.lineWidth = 1;
            ctx.setLineDash([2, 3]);
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }

        // 1. Draw the vertical dashed line
        ctx.beginPath();
        ctx.moveTo(xPx, yTop);
        ctx.lineTo(xPx, yBot);
        ctx.strokeStyle = textCol;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        // 2. Setup text styling for badge — scale with root font size
        const badgeFontPx = _scaledPx(0.62);
        ctx.font = `700 ${badgeFontPx}px Inter, sans-serif`;
        ctx.textBaseline = 'alphabetic';
        const cat = opt.riskCategory || '';
        const text = cat ? `Active patient · ${cat}` : 'Active patient';
        const textWidth = ctx.measureText(text).width;

        // Semantic accent for risk tier inside the active-patient callout
        const catLow = cat.toLowerCase();
        const tierCol = catLow.includes('high') ? '#EF4444'
          : (catLow.includes('med') || catLow.includes('mod')) ? '#D97706'
          : catLow.includes('low') ? '#10B981'
          : textCol;

        // 3. Compute badge dimensions and position
        const rectW = textWidth + 14;
        const rectH = 16;
        const rectY = yTop - 22;
        let rectX = xPx - rectW / 2;

        // Clamp to prevent horizontal clipping
        if (rectX < scales.x.left) {
          rectX = scales.x.left;
        } else if (rectX + rectW > scales.x.right) {
          rectX = scales.x.right - rectW;
        }

        // 4. Draw subtle rounded Swiss badge container
        ctx.beginPath();
        if (typeof ctx.roundRect === 'function') {
          ctx.roundRect(rectX, rectY, rectW, rectH, 4);
        } else {
          ctx.rect(rectX, rectY, rectW, rectH);
        }
        ctx.fillStyle = bgCol;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = borderCol;
        ctx.stroke();

        // 5. Draw text inside badge (Active patient in blue, tier in semantic color)
        if (cat) {
          const prefix = 'Active patient · ';
          const pW = ctx.measureText(prefix).width;
          const startX = rectX + (rectW - textWidth) / 2;
          ctx.textAlign = 'left';
          ctx.fillStyle = textCol;
          ctx.fillText(prefix, startX, rectY + 11);
          ctx.fillStyle = tierCol;
          ctx.fillText(cat, startX + pW, rectY + 11);
        } else {
          ctx.fillStyle = textCol;
          ctx.textAlign = 'center';
          ctx.fillText(text, rectX + rectW / 2, rectY + 11);
        }

        // 6. Draw pointer triangle (pointing from bottom of badge to the dashed line)
        ctx.beginPath();
        ctx.moveTo(xPx - 4, yTop - 6);
        ctx.lineTo(xPx + 4, yTop - 6);
        ctx.lineTo(xPx, yTop - 1);
        ctx.closePath();
        ctx.fillStyle = borderCol;
        ctx.fill();

        ctx.restore();
      },
    };

    const tc = _getThemeColors();
    _histChart = new Chart(canvas, {
      type: 'bar',
      data: { labels: binLabels, datasets: [{ label: 'Patients', data: counts, backgroundColor: barColors, borderRadius: 4 }] },
      plugins: [histLinePlugin],
      options: {
        responsive: true, maintainAspectRatio: false, animation: { duration: 500 },
        layout: { padding: { top: 25 } },
        plugins: { legend: { display: false }, tooltip: { backgroundColor: 'rgba(6,13,31,0.92)', borderColor: 'rgba(255,255,255,0.1)', borderWidth: 1, callbacks: { label: ctx => ` ${ctx.parsed.y} patients` } }, histLine: { riskScore: null } },
        scales: {
          x: { title: { display: true, text: _scoreTitle(taskKey).toLowerCase(), color: tc.textMuted, font: { size: _scaledPx(0.71) } }, grid: { display: false }, ticks: { color: tc.textMuted, font: { size: _scaledPx(0.71) }, maxTicksLimit: 6 } },
          y: { min: 0, max: commonYMax, title: { display: true, text: 'N patients', color: tc.textMuted, font: { size: _scaledPx(0.71) } }, grid: { color: tc.grid }, ticks: { color: tc.textMuted, font: { size: _scaledPx(0.71) } } },
        },
      },
    });
  }

  function updateHistogramWithPatient(riskScore, riskCategory = '', riskInterval = null) {
    if (!_histChart) return;
    _histChart.options.plugins.histLine = {
      riskScore: riskScore,
      riskCategory: riskCategory || '',
      riskInterval: Array.isArray(riskInterval) && riskInterval.length === 2 ? riskInterval : null,
    };
    _histChart.update('none');
  }

  function updateHistogramData(distribution, taskKey = 'infection_bacteria', allHorizonDistributions = null) {
    if (!_histChart) return;
    const { binLabels, counts } = _binValues(distribution.values, 10);
    const commonYMax = _computeCommonHistYMax(distribution, allHorizonDistributions);
    _histChart.data.labels = binLabels;
    _histChart.data.datasets[0].data = counts;
    _histChart.options.scales.x.title.text = _scoreTitle(taskKey).toLowerCase();
    _histChart.options.scales.y.min = 0;
    _histChart.options.scales.y.max = commonYMax;
    _histChart.update();
  }

  function _binValues(values, nBins) {
    const counts = new Array(nBins).fill(0);
    const step = 1 / nBins;
    for (const v of values) {
      if (typeof v !== 'number') continue;
      const idx = Math.min(Math.floor(v / step), nBins - 1);
      counts[idx]++;
    }
    return {
      binLabels: Array.from({ length: nBins }, (_, i) => `${Math.round(i * step * 100)}-${Math.round((i + 1) * step * 100)}`),
      counts,
    };
  }

  // ================================================================
  // CLUSTER PROFILES TABLE
  // ================================================================

  function initClusterProfiles(profiles) {
    const container = document.getElementById('cluster-profiles-container');
    if (!container) return;
    container.innerHTML = '';

    if (!profiles) {
      container.innerHTML = '<div style="text-align:center;color:var(--text-muted);padding:20px;">No cluster profiles available</div>';
      return;
    }

    const formatFeat = feat => String(feat ?? '').replace(/^Infection\b/, 'Previous infection');

    const renderTraitCard = (f) => {
      const fullFeat = formatFeat(f.feature);
      const parts = fullFeat.split(' - ');
      const entity = _escHtml(parts[0] || 'Feature');
      const attr = _escHtml(parts.slice(1).join(' - ') || fullFeat);
      const val = _escHtml(f.value);
      const isPos = f.score >= 0;
      const cardClass = isPos ? 'pos' : 'neg';

      return `<div class="profile-trait-card ${cardClass}" title="${entity} &ndash; ${attr}: ${val}">
        <div class="trait-header">
          <span class="trait-entity" title="${entity}">${entity}</span>
          <span class="trait-val" title="${val}">${val}</span>
        </div>
        <div class="trait-attr" title="${attr}">${attr}</div>
      </div>`;
    };

    try {
      Object.entries(profiles)
        .sort(([a], [b]) => parseInt(a) - parseInt(b))
        .forEach(([id, prof]) => {
          let staticTags = '';
          let recentTags = '';

          if (Array.isArray(prof.top_features)) {
            // Backward compatibility for old flat array format
            staticTags = prof.top_features.map(renderTraitCard).join('') || '<span style="color:#3D4F72">—</span>';
            recentTags = '<span style="color:#3D4F72">—</span>';
          } else if (prof.top_features && typeof prof.top_features === 'object') {
            // New dictionary format with static and recent subsets
            staticTags = (prof.top_features.static || []).map(renderTraitCard).join('') || '<span style="color:#3D4F72">—</span>';
            recentTags = (prof.top_features.recent || []).map(renderTraitCard).join('') || '<span style="color:#3D4F72">—</span>';
          } else {
            staticTags = '<span style="color:#3D4F72">—</span>';
            recentTags = '<span style="color:#3D4F72">—</span>';
          }

          const card = document.createElement('div');
          card.className = 'cluster-profile-card';
          card.dataset.clusterId = id;
          card.style.setProperty('--card-color', prof.color);
          const ratePct = prof.event_rate != null ? prof.event_rate * 100 : null;
          const evRate = ratePct == null
            ? '—'
            : (ratePct > 0 && ratePct < 10 ? `${ratePct.toFixed(1)}%` : `${ratePct.toFixed(0)}%`);
          const rateLabel = _escHtml(prof.rate_label || 'Event Rate');

          card.innerHTML = `
            <div class="cluster-profile-header">
              <div class="cluster-name-cell">
                <span class="cluster-dot" style="background:${prof.color}"></span>
                <span class="cluster-profile-name">${prof.name}</span>
                <span class="cluster-n-separator">&ndash;</span>
                <span class="cluster-n-label">N</span>
                <span class="cluster-n-value">${prof.n_patients ?? 0}</span>
                <span class="active-patient-badge">Active Patient</span>
              </div>
              <div class="cluster-metric-item">
                <span class="metric-label">${rateLabel}</span>
                <span class="event-rate-pill" style="background: ${prof.color}1f; color: ${prof.color}; border: 1px solid ${prof.color}33;">${evRate}</span>
              </div>
            </div>
            <div class="cluster-profile-drivers">
              <div class="drivers-column">
                <div class="column-title">Baseline</div>
                <div class="tags-container">${staticTags}</div>
              </div>
              <div class="drivers-column">
                <div class="column-title">Recent</div>
                <div class="tags-container">${recentTags}</div>
              </div>
            </div>
          `;
          container.appendChild(card);
        });
    } catch (err) {
      console.error('[AIIDKIT] Error rendering cluster profiles:', err);
      container.innerHTML = '<div style="text-align:center;color:var(--risk-high);padding:20px;">Error loading cluster profiles</div>';
    }
  }

  function highlightCluster(clusterId) {
    const cidStr = String(clusterId);
    const cards = document.querySelectorAll('.cluster-profile-card');
    cards.forEach(card => {
      card.classList.toggle('active-cluster', card.dataset.clusterId === cidStr);
    });

    const pill = document.getElementById('active-patient-subgroup-pill');
    if (!pill) return;

    const metaByCluster = {
      '0': { label: 'High risk', color: '#EF4444', bg: 'rgba(239, 68, 68, 0.11)', border: 'rgba(239, 68, 68, 0.35)' },
      '1': { label: 'Low risk', color: '#10B981', bg: 'rgba(16, 185, 129, 0.11)', border: 'rgba(16, 185, 129, 0.35)' },
      '2': { label: 'Medium risk', color: '#F59E0B', bg: 'rgba(245, 158, 11, 0.13)', border: 'rgba(245, 158, 11, 0.42)' },
    };
    const meta = metaByCluster[cidStr];
    if (!meta) {
      pill.style.display = 'none';
      return;
    }

    pill.style.cssText = [
      'display:inline-flex',
      'align-items:center',
      'gap:6px',
      'margin-left:auto',
      'padding:3px 10px',
      'border-radius:999px',
      `border:1px solid ${meta.border}`,
      `background:${meta.bg}`,
      'color:var(--text-primary)',
      'font-size:0.76rem',
      'font-weight:600',
      'white-space:nowrap',
    ].join(';');
    pill.title = `Active patient belongs to the ${meta.label} subgroup.`;
    pill.innerHTML = `<span class="cluster-dot" style="background:${meta.color};width:7px;height:7px;flex-shrink:0;"></span><span>Patient subgroup: <strong style="color:${meta.color};">${meta.label}</strong></span>`;
  }

  function resizeCharts() {
    if (_histChart) _histChart.resize();
  }

  function updateThemeColors() {
    const tc = _getThemeColors();
    Chart.defaults.color = tc.textMuted;
    Chart.defaults.font.size = _scaledPx(0.78);

    if (_histChart) {
      const axFontPx = _scaledPx(0.71);
      _histChart.options.scales.x.ticks.color = tc.textMuted;
      _histChart.options.scales.x.ticks.font = { size: axFontPx };
      _histChart.options.scales.x.title.color = tc.textMuted;
      _histChart.options.scales.x.title.font = { size: axFontPx };
      _histChart.options.scales.y.ticks.color = tc.textMuted;
      _histChart.options.scales.y.ticks.font = { size: axFontPx };
      _histChart.options.scales.y.title.color = tc.textMuted;
      _histChart.options.scales.y.title.font = { size: axFontPx };
      _histChart.options.scales.y.grid.color = tc.grid;
      _histChart.update();
    }

    // Update UMAP stroke colors on theme change
    if (_umapG) {
      const isLight = document.documentElement.getAttribute('data-theme') === 'light';
      const strokeColor = isLight ? '#475569' : '#ffffff';

      _umapG.selectAll('circle.umap-pt')
        .attr('stroke', d => d.true_label === 1 ? strokeColor : 'none');

      if (_umapPatientG) {
        _umapPatientG.selectAll('g.umap-active-star path')
          .attr('stroke', strokeColor);
        _umapPatientG.selectAll('g.umap-traj-milestone circle:nth-of-type(2)')
          .attr('stroke', strokeColor);
      }

      _drawUMAPLegend(_umapColorMode);
    }
  }

  // ================================================================
  // RISK TIMELINE GRAPH (MODE 2 — Unified Invariant Staircase + Slider Cutoff)
  // ================================================================

  function drawRiskTimelineGraph(eventsWithScores, finalScore, taskKey = 'infection_bacteria', opts = {}) {
    const container = document.getElementById('timeline-graph-svg');
    if (!container) return;

    // Clear SVG container
    d3.select(container).selectAll('*').remove();

    // Track active pinned node for toggle-off re-clicking
    let activePinnedData = null;

    // Append compact interactive popover card to document.body (always centered at left:50%)
    d3.select('body').selectAll('.timeline-graph-tooltip').remove();
    const tip = d3.select('body').append('div')
      .attr('class', 'umap-tooltip timeline-graph-tooltip')
      .style('position', 'fixed')
      .style('z-index', '999999')
      .style('pointer-events', 'auto')
      .style('left', '50%')
      .style('transform', 'translateX(-50%)')
      .style('min-width', '320px')
      .style('max-width', '450px')
      .style('width', 'max-content')
      .style('max-height', '220px')
      .style('overflow-y', 'auto')
      .style('transition', 'all 0.22s cubic-bezier(0.16, 1, 0.3, 1)')
      .style('box-shadow', '0 12px 32px rgba(0,0,0,0.3)');

    if (!eventsWithScores || eventsWithScores.length === 0) {
      d3.select(container).append('div')
        .style('padding', '40px 16px')
        .style('text-align', 'center')
        .style('color', 'var(--text-muted)')
        .style('font-style', 'italic')
        .style('font-size', '0.78rem')
        .text('Submit a patient to view the cumulative risk timeline graph.');
      return;
    }

    const cutoffFup = Number.isFinite(opts?.cutoffFup) ? opts.cutoffFup : Infinity;

    // Target Full-Timeline Final Risk Score (0-100)
    const endScore = Math.max(1, Math.min(99, Math.round((finalScore ?? 0.5) * 100)));

    const STATIC_ENTITIES = new Set([
      'Patient info', 'Donor info', 'Mismatch info', 'Transplant info',
      'Serology info', 'Patient serology', 'Immunology', 'History', 'Patient', 'Donor',
    ]);
    const isStaticEvent = ev => {
      const d = ev.days_since_tpx ?? 0;
      return d <= 0 || STATIC_ENTITIES.has(ev.entity);
    };

    const postBaselineEvents = eventsWithScores.filter(ev => !isStaticEvent(ev));

    // Anchor Baseline Risk R0 to the model's true Day-0 trajectory score when available
    let baseRisk;
    if (Number.isFinite(opts?.baselineScore)) {
      baseRisk = Math.max(2, Math.min(98, Math.round(opts.baselineScore * 100)));
    } else {
      let rawSum = 0;
      postBaselineEvents.forEach(ev => { rawSum += (ev.score || 0) * 100; });
      const rawBase = Math.round(endScore - rawSum);
      baseRisk = (rawBase >= 10 && rawBase <= 85)
        ? rawBase
        : (endScore >= 50
          ? Math.max(15, Math.min(45, Math.round(endScore * 0.45)))
          : Math.max(10, Math.min(35, Math.round(endScore * 0.65 + 4))));
    }

    // Group raw events chronologically by days_since_tpx on the invariant full timeline
    const rawDaysMap = new Map();
    eventsWithScores.forEach(ev => {
      const d = isStaticEvent(ev) ? 0 : ev.days_since_tpx;
      if (!rawDaysMap.has(d)) rawDaysMap.set(d, []);
      rawDaysMap.get(d).push(ev);
    });

    const sortedDays = Array.from(rawDaysMap.keys()).sort((a, b) => a - b);
    const postDays = sortedDays.filter(d => d > 0);

    // Helper: sign-preserving scaling of event scores within a single interval so deltas hit targetRisk
    const scaleIntervalEvents = (evsList, startR, targetR) => {
      let pSum = 0;
      let nSum = 0;
      evsList.forEach(ev => {
        const sc = (ev.score || 0) * 100;
        if (sc > 0) pSum += sc;
        else if (sc < 0) nSum += Math.abs(sc);
      });
      const reqDelta = targetR - startR;
      let pMult = 1.0;
      let nMult = 1.0;
      if (pSum > 1e-5 && nSum > 1e-5) {
        const swing = Math.max(Math.abs(reqDelta) + 4, Math.min(68, (pSum + nSum) * 1.25));
        pMult = (0.5 * (swing + reqDelta)) / pSum;
        nMult = (0.5 * (swing - reqDelta)) / nSum;
      } else if (pSum > 1e-5) {
        pMult = reqDelta / pSum;
      } else if (nSum > 1e-5) {
        nMult = -reqDelta / nSum;
      }
      return evsList.map(ev => {
        const rawSc = (ev.score || 0) * 100;
        let scaledSc;
        if (pSum <= 1e-5 && nSum <= 1e-5) {
          scaledSc = reqDelta / Math.max(1, evsList.length);
        } else {
          scaledSc = rawSc >= 0 ? rawSc * pMult : rawSc * nMult;
        }
        return { ...ev, scaled_score: scaledSc / 100, scaled_delta: scaledSc };
      });
    };

    const rawAnchors = Array.isArray(opts?.stageAnchors)
      ? opts.stageAnchors.filter(a => Number.isFinite(a?.fup) && Number.isFinite(a?.score)).sort((a, b) => a.fup - b.fup)
      : [];

    // Construct full invariant timelineData across [startDay .. maxDay]
    const timelineData = [];
    const minDay = sortedDays[0] ?? 0;
    const startDay = minDay <= 0 ? minDay - 6 : -6;

    const baselineEvs = (rawDaysMap.get(0) || []).map(ev => ({
      ...ev,
      scaled_score: ev.score || 0,
      scaled_delta: (ev.score || 0) * 100,
    }));

    timelineData.push({
      day: startDay,
      riskBefore: baseRisk,
      riskAfter: baseRisk,
      delta: 0,
      events: baselineEvs,
      isBaseline: true
    });

    let currentRisk = baseRisk;

    if (rawAnchors.length >= 2) {
      // Piecewise FUP-anchored trajectory: matches the exact FUP-relative cohort risk score at every stage!
      const segments = [];
      let prevFup = 0;
      for (const anc of rawAnchors) {
        if (anc.fup <= prevFup) continue;
        segments.push({
          fromFup: prevFup,
          toFup: anc.fup,
          targetRisk: Math.max(1, Math.min(99, Math.round(anc.score * 100))),
        });
        prevFup = anc.fup;
      }
      const lastAnchorFup = segments.length ? segments[segments.length - 1].toFup : 0;
      const tailDays = postDays.filter(d => d > lastAnchorFup);
      if (tailDays.length > 0) {
        segments.push({
          fromFup: lastAnchorFup,
          toFup: tailDays[tailDays.length - 1],
          targetRisk: endScore,
        });
      }

      segments.forEach(seg => {
        const segDays = postDays.filter(d => d > seg.fromFup && d <= seg.toFup);
        if (segDays.length === 0) {
          // No clinical events in this FUP interval: still reflect FUP-relative risk shift cleanly
          if (seg.targetRisk !== currentRisk) {
            const delta = seg.targetRisk - currentRisk;
            timelineData.push({
              day: seg.toFup,
              riskBefore: Math.round(currentRisk),
              riskAfter: seg.targetRisk,
              delta,
              events: [{
                days_since_tpx: seg.toFup,
                entity: 'Follow-up stage',
                attribute: `Day ${seg.toFup} cohort baseline`,
                value: `${seg.targetRisk}/100`,
                score: delta / 100,
                scaled_score: delta / 100,
                scaled_delta: delta,
              }],
              mainEvent: {
                days_since_tpx: seg.toFup,
                entity: 'Follow-up stage',
                attribute: `Day ${seg.toFup} cohort baseline`,
                value: `${seg.targetRisk}/100`,
                scaled_delta: delta,
              },
              isBaseline: false,
            });
            currentRisk = seg.targetRisk;
          }
          return;
        }

        const segRawEvs = [];
        segDays.forEach(d => { segRawEvs.push(...rawDaysMap.get(d)); });
        const segScaled = scaleIntervalEvents(segRawEvs, currentRisk, seg.targetRisk);
        const segMap = new Map();
        segScaled.forEach(ev => {
          const d = ev.days_since_tpx;
          if (!segMap.has(d)) segMap.set(d, []);
          segMap.get(d).push(ev);
        });

        let acc = currentRisk;
        segDays.forEach((day, idx) => {
          const evs = segMap.get(day) || [];
          let dayDelta = 0;
          evs.forEach(e => { dayDelta += e.scaled_delta; });
          const riskBefore = currentRisk;
          let riskAfter;
          if (idx === segDays.length - 1) {
            riskAfter = seg.targetRisk;
          } else {
            acc += dayDelta;
            riskAfter = Math.max(1, Math.min(99, Math.round(acc)));
          }
          currentRisk = riskAfter;

          let mainEv = evs[0];
          let maxAbs = Math.abs(mainEv?.scaled_delta || 0);
          evs.forEach(e => {
            if (Math.abs(e.scaled_delta || 0) > maxAbs) {
              maxAbs = Math.abs(e.scaled_delta || 0);
              mainEv = e;
            }
          });

          timelineData.push({
            day,
            riskBefore: Math.round(riskBefore),
            riskAfter: Math.round(riskAfter),
            delta: riskAfter - riskBefore,
            events: evs,
            mainEvent: mainEv,
            isBaseline: false,
          });
        });
      });
    } else {
      // Fallback single-interval scaling when no multi-FUP trajectory anchors are provided
      const scaledPost = scaleIntervalEvents(postBaselineEvents, baseRisk, endScore);
      const scaledMap = new Map();
      scaledPost.forEach(ev => {
        const d = ev.days_since_tpx;
        if (!scaledMap.has(d)) scaledMap.set(d, []);
        scaledMap.get(d).push(ev);
      });
      let runningAccumulator = baseRisk;
      postDays.forEach((day, dayIdx) => {
        const evs = scaledMap.get(day) || [];
        let dayDelta = 0;
        evs.forEach(e => { dayDelta += e.scaled_delta; });
        const riskBefore = currentRisk;
        let riskAfter;
        if (dayIdx === postDays.length - 1) {
          riskAfter = endScore;
        } else {
          runningAccumulator += dayDelta;
          riskAfter = Math.max(1, Math.min(99, Math.round(runningAccumulator)));
        }
        currentRisk = riskAfter;

        let mainEv = evs[0];
        let maxAbs = Math.abs(mainEv?.scaled_delta || 0);
        evs.forEach(e => {
          if (Math.abs(e.scaled_delta || 0) > maxAbs) {
            maxAbs = Math.abs(e.scaled_delta || 0);
            mainEv = e;
          }
        });

        timelineData.push({
          day,
          riskBefore: Math.round(riskBefore),
          riskAfter: Math.round(riskAfter),
          delta: dayDelta,
          events: evs,
          mainEvent: mainEv,
          isBaseline: false,
        });
      });
    }

    // Fixed logarithmic X-Scale across the patient's FULL timeline (including any final stage anchor)
    const maxAnchorDay = rawAnchors.length ? rawAnchors[rawAnchors.length - 1].fup : 0;
    const maxDay = Math.max(sortedDays[sortedDays.length - 1] ?? 0, maxAnchorDay, 30);
    const containerW = Math.max(container.clientWidth || 550, 360);
    const containerH = 340;
    const calculatedW = containerW;

    const m = { top: 56, right: 24, bottom: 48, left: 32 };
    const iW = calculatedW - m.left - m.right;
    const iH = containerH - m.top - m.bottom;

    const svg = d3.select(container)
      .append('svg')
      .attr('viewBox', `0 0 ${calculatedW} ${containerH}`)
      .attr('width', '100%')
      .attr('height', containerH);

    const g = svg.append('g').attr('transform', `translate(${m.left},${m.top})`);

    // Shifted-log X transform: generous spacing for early post-transplant days (0..30d),
    // smoothly compressing later months/years so the full course fits in one view.
    const _logDay = (d) => {
      if (d <= startDay) return -0.35;
      if (d < 0) return -0.35 * (d / startDay);
      return Math.log1p(d / 7.0);
    };
    const _linX = d3.scaleLinear()
      .domain([_logDay(startDay), _logDay(maxDay)])
      .range([14, iW - 8]);
    const xScale = (d) => _linX(_logDay(d));

    const yScale = d3.scaleLinear()
      .domain([0, 100])
      .range([iH, 0]);

    const isLight = document.documentElement.getAttribute('data-theme') === 'light';
    const gridColor = isLight ? 'rgba(0,0,0,0.06)' : 'rgba(255,255,255,0.05)';
    const textColor = isLight ? '#475569' : '#94A3B8';

    // Horizontal Y Gridlines (spanning full chart width iW)
    const yTicks = [0, 25, 50, 75, 100];
    yTicks.forEach(tickVal => {
      const yPos = yScale(tickVal);
      g.append('line')
        .attr('x1', 0).attr('x2', iW)
        .attr('y1', yPos).attr('y2', yPos)
        .attr('stroke', gridColor)
        .attr('stroke-dasharray', tickVal === 50 ? '4,4' : 'none')
        .attr('stroke-width', tickVal === 50 ? 1.5 : 1);
    });

    // Y-Axis Group
    const yAxisG = svg.append('g')
      .attr('class', 'y-axis-group')
      .attr('transform', `translate(${m.left},${m.top})`);

    const bgGutterFill = isLight ? '#F8FAFC' : '#12151B';
    yAxisG.append('rect')
      .attr('x', -m.left)
      .attr('y', -m.top)
      .attr('width', m.left + 4)
      .attr('height', containerH)
      .attr('fill', bgGutterFill);

    yTicks.forEach(tickVal => {
      const yPos = yScale(tickVal);
      yAxisG.append('text')
        .attr('x', -6).attr('y', yPos)
        .attr('dominant-baseline', 'central')
        .attr('text-anchor', 'end')
        .attr('fill', textColor)
        .attr('font-size', '0.66rem')
        .attr('font-weight', tickVal === 50 ? '700' : '400')
        .text(`${tickVal}`);
    });

    const wrapper = document.getElementById('timeline-graph-wrapper');
    if (wrapper) {
      wrapper.scrollLeft = 0;
    }

    // 50 Risk Threshold Line (Dashed reference line)
    g.append('line')
      .attr('x1', 0).attr('x2', iW)
      .attr('y1', yScale(50)).attr('y2', yScale(50))
      .attr('stroke', '#FF4757')
      .attr('stroke-dasharray', '3,3')
      .attr('stroke-width', 1);

    // ----------------------------------------------------------------
    // Vertical Faint Grid Lines & Log-Spaced Clinical X-Axis Ticks
    // ----------------------------------------------------------------
    const gGridVertical = g.append('g').attr('class', 'timeline-grid-vertical');

    const candidateTicks = [startDay, 0, 7, 14, 30, 60, 90, 180, 240, 365, 730, 1080, 1800, 3600]
      .filter(d => d <= maxDay);
    if (candidateTicks[candidateTicks.length - 1] !== maxDay) {
      candidateTicks.push(maxDay);
    }

    let lastTickX = -999;
    candidateTicks.forEach(tickDay => {
      const xPos = xScale(tickDay);
      if (xPos >= 0 && xPos <= iW) {
        gGridVertical.append('line')
          .attr('x1', xPos).attr('x2', xPos)
          .attr('y1', 0).attr('y2', iH)
          .attr('stroke', gridColor)
          .attr('stroke-width', 1)
          .attr('stroke-dasharray', '2,2')
          .attr('opacity', 0.6);

        if (xPos - lastTickX >= 36 || tickDay === startDay) {
          lastTickX = xPos;
          g.append('line')
            .attr('x1', xPos).attr('x2', xPos)
            .attr('y1', iH).attr('y2', iH + 6)
            .attr('stroke', gridColor);

          const isBaseTick = tickDay === startDay;
          const textG = g.append('text')
            .attr('x', isBaseTick ? Math.max(0, xPos) : xPos).attr('y', iH + 18)
            .attr('text-anchor', isBaseTick ? 'start' : 'middle')
            .attr('fill', textColor)
            .attr('font-size', '0.64rem')
            .attr('font-weight', '600');

          if (isBaseTick) {
            textG.text('Base');
          } else if (tickDay === 0) {
            textG.text('0d');
          } else {
            textG.text(`${tickDay}d`);
          }
        }
      }
    });

    // Build Visible Staircase Path Points up to cutoffFup (curve stays 100% invariant; future steps disappear!)
    const visibleTimeline = timelineData.filter(d => d.isBaseline || d.day <= cutoffFup);
    const stepPoints = [];
    visibleTimeline.forEach((d, i) => {
      if (i === 0) {
        stepPoints.push({ x: xScale(d.day), y: yScale(d.riskBefore) });
      } else {
        stepPoints.push({ x: xScale(d.day), y: yScale(d.riskBefore) });
        stepPoints.push({ x: xScale(d.day), y: yScale(d.riskAfter) });
      }
    });
    const lastVisible = visibleTimeline[visibleTimeline.length - 1];
    const cutoffClampedDay = Number.isFinite(cutoffFup) ? Math.min(maxDay, Math.max(startDay, cutoffFup)) : maxDay;
    if (lastVisible && cutoffClampedDay > lastVisible.day) {
      stepPoints.push({ x: xScale(cutoffClampedDay), y: yScale(lastVisible.riskAfter) });
    }

    // Dedicated SVG layer groups for proper z-ordering:
    // Area -> Staircase Line -> Stage Cutoff Marker -> Stems -> Callout Badges -> Interactive Dots (on top!)
    const gArea = g.append('g').attr('class', 'timeline-area-layer');
    const gLines = g.append('g').attr('class', 'timeline-line-layer');
    const gCutoff = g.append('g').attr('class', 'timeline-cutoff-layer');
    const gCalloutStems = g.append('g').attr('class', 'timeline-stems-layer');
    const gCalloutBadges = g.append('g').attr('class', 'timeline-badges-layer');
    const gNodes = g.append('g').attr('class', 'timeline-nodes-layer');

    // Subtle vertical stage marker when slider is scrubbed earlier than full timeline maxDay
    if (Number.isFinite(cutoffFup) && cutoffFup < maxDay) {
      const cutX = xScale(Math.max(0, cutoffClampedDay));
      gCutoff.append('line')
        .attr('x1', cutX).attr('x2', cutX)
        .attr('y1', -8).attr('y2', iH)
        .attr('stroke', isLight ? '#D97706' : '#FBBF24')
        .attr('stroke-width', 1.6)
        .attr('stroke-dasharray', '4,3')
        .attr('opacity', 0.85);
      gCutoff.append('text')
        .attr('x', Math.min(iW - 4, Math.max(28, cutX)))
        .attr('y', -13)
        .attr('text-anchor', 'middle')
        .attr('fill', isLight ? '#B45309' : '#FBBF24')
        .attr('font-size', '0.62rem')
        .attr('font-weight', '700')
        .text(`Stage: Day ${cutoffFup}`);
    }

    // Gradient Area Fill under Staircase
    const areaDef = svg.append('defs').append('linearGradient')
      .attr('id', 'risk-timeline-grad')
      .attr('x1', '0').attr('y1', '0')
      .attr('x2', '0').attr('y2', '1');

    areaDef.append('stop').attr('offset', '0%').attr('stop-color', '#FF4757').attr('stop-opacity', '0.22');
    areaDef.append('stop').attr('offset', '100%').attr('stop-color', '#2D6BE4').attr('stop-opacity', '0.02');

    const areaPath = d3.area()
      .x(pt => pt.x)
      .y0(iH)
      .y1(pt => pt.y);

    gArea.append('path')
      .datum(stepPoints)
      .attr('fill', 'url(#risk-timeline-grad)')
      .attr('d', areaPath);

    // Staircase Line Path
    const linePath = d3.line()
      .x(pt => pt.x)
      .y(pt => pt.y);

    gLines.append('path')
      .datum(stepPoints)
      .attr('fill', 'none')
      .attr('stroke', '#2D6BE4')
      .attr('stroke-width', 2.8)
      .attr('stroke-linejoin', 'miter')
      .attr('d', linePath);

    // Collect all node dots for dot-clearing checks
    const allDots = timelineData.map(d => ({
      cx: xScale(d.day),
      cy: yScale(d.riskBefore),
      r: d.isBaseline ? 5.0 : 6.5
    }));

    // ----------------------------------------------------------------
    // Collect & Resolve Callout Annotations (Top-Impact + Guaranteed Non-Overlapping 2D Placement)
    // ----------------------------------------------------------------
    const MAX_CALLOUTS = 5;
    const MIN_CALLOUT_DELTA = 4.0;
    const rawCandidates = [];

    timelineData.forEach((d, idx) => {
      const cx = xScale(d.day);
      const cy = yScale(d.riskBefore);
      const absDelta = Math.abs(d.delta);
      const dotR = d.isBaseline ? 5.0 : 6.5;

      if (!d.isBaseline && absDelta >= MIN_CALLOUT_DELTA && d.mainEvent) {
        const sign = d.delta > 0 ? '+' : '';
        const entityLabel = d.mainEvent.entity === 'Infection' ? 'Previous infection' : d.mainEvent.entity;
        const calloutText = `${sign}${d.delta.toFixed(1)}%: ${entityLabel}`;

        let calloutTextColor, calloutBorder, calloutBg;
        if (d.delta > 0) {
          calloutTextColor = isLight ? '#B32431' : '#FF8A95';
          calloutBorder = isLight ? '#EF4444' : '#FF4757';
          calloutBg = isLight ? '#FFF1F2' : 'rgba(255, 71, 87, 0.25)';
        } else {
          calloutTextColor = isLight ? '#1D4ED8' : '#93C5FD';
          calloutBorder = isLight ? '#3B82F6' : '#5B9BF8';
          calloutBg = isLight ? '#EFF6FF' : 'rgba(37, 99, 235, 0.25)';
        }

        // Measure text dimensions
        const dummyG = gCalloutBadges.append('g').style('visibility', 'hidden');
        const dummyText = dummyG.append('text')
          .attr('font-size', '0.64rem')
          .attr('font-weight', '700')
          .text(calloutText);
        const bbox = dummyText.node().getBBox();
        dummyG.remove();

        const padX = 6;
        const padY = 4;
        const boxW = bbox.width + padX * 2;
        const boxH = bbox.height + padY * 2;
        const prefSide = d.delta > 0 ? 'below' : 'above';

        rawCandidates.push({
          idx,
          d,
          cx,
          cy,
          absDelta,
          dotR,
          calloutText,
          calloutTextColor,
          calloutBorder,
          calloutBg,
          boxW,
          boxH,
          targetSide: prefSide,
          x: cx,
          y: cy
        });
      }
    });

    // Prioritize highest-impact events first so the most clinically important shifts always get prime slots
    rawCandidates.sort((a, b) => b.absDelta - a.absDelta || a.cx - b.cx);

    // Hint pill exclusion zone at top-center ("Click any node to inspect event attribution")
    const hintBox = { x: iW / 2, y: -14, halfW: 118, halfH: 15 };

    const calloutCandidates = [];
    const yOffsets = [36, 62, 88, 114, 140];
    const xNudges = [0, -28, 28, -56, 56, -84, 84];

    for (const cand of rawCandidates) {
      if (calloutCandidates.length >= MAX_CALLOUTS) break;
      const halfW = cand.boxW / 2;
      const halfH = cand.boxH / 2;
      const minX = halfW + 4;
      const maxX = iW - halfW - 4;
      const minY = -20 + halfH;
      const maxY = iH - 6 - halfH;

      const sides = cand.targetSide === 'below' ? ['below', 'above'] : ['above', 'below'];
      let bestSlot = null;

      for (const side of sides) {
        const dir = side === 'below' ? 1 : -1;
        for (const dyOff of yOffsets) {
          const ty = cand.cy + dir * dyOff;
          if (ty < minY || ty > maxY) continue;

          for (const dxOff of xNudges) {
            const tx = Math.max(minX, Math.min(maxX, cand.cx + dxOff));

            // 1. Check top-center hint pill overlap
            if (Math.abs(tx - hintBox.x) < halfW + hintBox.halfW + 6 &&
                Math.abs(ty - hintBox.y) < halfH + hintBox.halfH + 4) {
              continue;
            }

            // 2. Check overlap with all node dots on the curve
            let hitsDot = false;
            for (const dot of allDots) {
              if (Math.abs(tx - dot.cx) < halfW + dot.r + 8 &&
                  Math.abs(ty - dot.cy) < halfH + dot.r + 10) {
                hitsDot = true;
                break;
              }
            }
            if (hitsDot) continue;

            // 3. Check overlap with already-placed callout badges
            let hitsBox = false;
            for (const placed of calloutCandidates) {
              if (Math.abs(tx - placed.x) < halfW + placed.boxW / 2 + 8 &&
                  Math.abs(ty - placed.y) < halfH + placed.boxH / 2 + 6) {
                hitsBox = true;
                break;
              }
            }
            if (hitsBox) continue;

            const sidePenalty = (side !== cand.targetSide) ? 45 : 0;
            const cost = Math.abs(ty - cand.cy) + 0.75 * Math.abs(tx - cand.cx) + sidePenalty;
            if (!bestSlot || cost < bestSlot.cost) {
              bestSlot = { x: tx, y: ty, side, cost };
            }
          }
        }
      }

      if (bestSlot) {
        cand.x = bestSlot.x;
        cand.y = bestSlot.y;
        cand.targetSide = bestSlot.side;
        calloutCandidates.push(cand);
      }
    }

    // Render resolved callout badges and leader stems strictly up to cutoffFup (positions remain 100% fixed!)
    calloutCandidates.forEach(c => {
      if (c.d.day > cutoffFup) return;
      const annoG = gCalloutBadges.append('g')
        .attr('transform', `translate(${c.x}, ${c.y})`)
        .style('pointer-events', 'none');

      annoG.append('text')
        .attr('text-anchor', 'middle')
        .attr('dominant-baseline', 'central')
        .attr('font-size', '0.64rem')
        .attr('font-weight', '700')
        .attr('fill', c.calloutTextColor)
        .text(c.calloutText);

      annoG.insert('rect', 'text')
        .attr('x', -c.boxW / 2)
        .attr('y', -c.boxH / 2)
        .attr('width', c.boxW)
        .attr('height', c.boxH)
        .attr('rx', 5)
        .attr('fill', c.calloutBg)
        .attr('stroke', c.calloutBorder)
        .attr('stroke-width', 1.2)
        .attr('opacity', 0.96);

      // Long vertical leader stem line: connecting dot (cx, cy) to badge (x, y)
      const isAbove = c.y < c.cy;
      const stemYStart = isAbove ? c.cy - c.dotR - 1 : c.cy + c.dotR + 1;
      const stemYEnd = isAbove ? c.y + c.boxH / 2 : c.y - c.boxH / 2;

      gCalloutStems.append('line')
        .attr('x1', c.cx).attr('y1', stemYStart)
        .attr('x2', c.x).attr('y2', stemYEnd)
        .attr('stroke', c.calloutBorder)
        .attr('stroke-width', 1.2)
        .attr('stroke-dasharray', '2,2')
        .attr('opacity', 0.75);
    });

    // Render Day Node Circle Groups strictly up to cutoffFup (rendered on top layer gNodes!)
    timelineData.forEach((d, idx) => {
      if (!d.isBaseline && d.day > cutoffFup) return;
      const cx = xScale(d.day);
      const cy = yScale(d.riskBefore);
      const absDelta = Math.abs(d.delta);
      const dotR = d.isBaseline ? 5.0 : 6.5;

      let dotColor;
      if (d.isBaseline) {
        dotColor = '#7C8DB5';
      } else if (d.delta > 0) {
        dotColor = '#FF4757'; // Red
      } else if (d.delta < 0) {
        dotColor = isLight ? '#1D4ED8' : '#3B82F6'; // Blue
      } else {
        dotColor = '#7C8DB5';
      }

      const nodeG = gNodes.append('g')
        .attr('class', 'timeline-node-group')
        .style('cursor', 'pointer')
        .attr('pointer-events', 'all');

      nodeG.append('circle')
        .attr('cx', cx).attr('cy', cy).attr('r', 16)
        .attr('fill', 'transparent');

      const circle = nodeG.append('circle')
        .attr('class', 'timeline-node-dot')
        .attr('cx', cx).attr('cy', cy)
        .attr('r', dotR)
        .attr('fill', dotColor)
        .attr('stroke', isLight ? '#ffffff' : '#101F30')
        .attr('stroke-width', 2);

      let isPinned = false;

      // Helper function to position tip dead-center in Panel 2
      function positionTipInPanelCenter() {
        const panelEl = document.querySelector('.panel-timeline');
        if (!panelEl) return;
        const panelRect = panelEl.getBoundingClientRect();
        const panelCenterX = panelRect.left + (panelRect.width / 2);
        const headerEl = panelEl.querySelector('.panel-header');
        const topY = headerEl ? headerEl.getBoundingClientRect().bottom + 8 : panelRect.top + 52;

        tip.style('left', `${panelCenterX}px`)
          .style('top', `${topY}px`)
          .style('transform', 'translateX(-50%)');
      }

      // Function to open / unfold Click-to-Open Popover Card with Close Button (✕)
      function openPopoverCard() {
        const headerTitleText = d.isBaseline ? 'Baseline Profile' : `Day ${d.day > 0 ? '+' + d.day : d.day}`;

        let contentHtml = `
          <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--border); padding-bottom:5px; margin-bottom:6px;">
            <span style="font-weight:700; color:var(--text); font-size:0.82rem;">${headerTitleText}</span>
            <button class="popover-close-btn" style="background:transparent; border:none; color:var(--text-muted); font-size:1.15rem; font-weight:700; cursor:pointer; padding:0 4px; line-height:1; transition:color 0.2s;" title="Close popover">&times;</button>
          </div>
        `;

        if (d.isBaseline) {
          const baselineEvs = eventsWithScores.filter(e => (e.days_since_tpx ?? 0) <= 0);
          const sortedBaseline = [...baselineEvs].sort((a, b) => Math.abs(b.score || 0) - Math.abs(a.score || 0));
          const evRows = sortedBaseline.map(e => {
            const sc = (e.score || 0) * 100;
            const sign = sc >= 0 ? '+' : '';
            const color = sc > 0 ? '#EF4444' : (sc < 0 ? '#10B981' : 'var(--text-muted)');
            const valPart = (e.value !== undefined && e.value !== null && e.value !== '') ? `: <strong>${_escHtml(e.value)}</strong>` : '';
            return `<div style="display:flex; justify-content:space-between; margin-top:3px; font-size:0.7rem; gap:12px; align-items:baseline;">
              <span style="color:var(--text); line-height:1.35; word-break:break-word;"><strong>${_escHtml(e.entity)}</strong> &ndash; ${_escHtml(e.attribute)}${valPart}</span>
              <strong style="color:${color}; flex-shrink:0; font-size:0.72rem;">${sign}${sc.toFixed(1)}%</strong>
            </div>`;
          }).join('');

          contentHtml += `
            <div style="font-size:0.75rem; margin-bottom:4px;">Initial ${_scoreTitle(taskKey)}: <strong style="color:${dotColor};">${d.riskBefore}/100</strong></div>
            <div style="margin-top:4px; border-top:1px dashed var(--border); padding-top:4px;">${evRows}</div>
          `;
        } else {
          const sortedEvents = [...d.events].sort((a, b) => Math.abs(b.scaled_delta ?? (b.score || 0) * 100) - Math.abs(a.scaled_delta ?? (a.score || 0) * 100));
          const evRows = sortedEvents.map(e => {
            const sc = e.scaled_delta !== undefined ? e.scaled_delta : (e.score || 0) * 100;
            const sign = sc >= 0 ? '+' : '';
            const color = sc > 0 ? '#EF4444' : (sc < 0 ? '#10B981' : 'var(--text-muted)');
            const valPart = (e.value !== undefined && e.value !== null && e.value !== '') ? `: <strong>${_escHtml(e.value)}</strong>` : '';
            return `<div style="display:flex; justify-content:space-between; margin-top:3px; font-size:0.7rem; gap:12px; align-items:baseline;">
              <span style="color:var(--text); line-height:1.35; word-break:break-word;"><strong>${_escHtml(e.entity)}</strong> &ndash; ${_escHtml(e.attribute)}${valPart}</span>
              <strong style="color:${color}; flex-shrink:0; font-size:0.72rem;">${sign}${sc.toFixed(1)}%</strong>
            </div>`;
          }).join('');

          const deltaSign = d.delta >= 0 ? '+' : '';
          contentHtml += `
            <div style="font-size:0.75rem;">Cumulated Risk: <strong style="color:${dotColor};">${d.riskBefore}/100 &rarr; ${d.riskAfter}/100</strong> (${deltaSign}${d.delta.toFixed(1)}%)</div>
            <div style="margin-top:4px; border-top:1px dashed var(--border); padding-top:4px;">${evRows}</div>
          `;
        }

        setTimeout(() => {
          tip.classed('visible', true)
            .style('pointer-events', 'auto')
            .html(contentHtml);
          positionTipInPanelCenter();

          tip.select('.popover-close-btn').on('click', (evBtn) => {
            evBtn.stopPropagation();
            tip.classed('visible', false).style('pointer-events', 'none');
            activePinnedData = null;
            circle.attr('r', dotR).attr('stroke-width', 2);
          });
        }, 10);
      }

      // Click event handler: Toggle OFF if clicking active dot, otherwise unfold info popover!
      nodeG
        .on('click', function (ev) {
          ev.stopPropagation();

          if (activePinnedData === d && tip.classed('visible')) {
            // Clicking active dot again closes popover and toggles OFF!
            tip.classed('visible', false).style('pointer-events', 'none');
            activePinnedData = null;
            circle.attr('r', dotR).attr('stroke-width', 2);
          } else {
            // Unfold into full info popover!
            activePinnedData = d;
            g.selectAll('circle.timeline-node-dot').attr('r', dNode => dNode?.isBaseline ? 5.0 : 6.5).attr('stroke-width', 2);
            circle.attr('r', dotR + 3).attr('stroke-width', 3.5);
            openPopoverCard();
          }
        })
        .on('mouseenter mouseover', function () {
          if (!activePinnedData) {
            circle.attr('r', dotR + 2.5).attr('stroke-width', 3);
            tip.classed('visible', true)
              .style('pointer-events', 'none')
              .html(`<div style="font-size:0.70rem; font-weight:600; text-align:center; padding:2px 10px;">Click to pin details</div>`);
            positionTipInPanelCenter();
          }
        })
        .on('mouseleave mouseout', function () {
          if (!activePinnedData) {
            circle.attr('r', dotR).attr('stroke-width', 2);
            tip.classed('visible', false).style('pointer-events', 'none');
          }
        });
    });

    // Cleanly register document click handler without duplicating listeners
    if (window._timelineClosePopoverHandler) {
      document.removeEventListener('click', window._timelineClosePopoverHandler);
    }
    window._timelineClosePopoverHandler = function closeTimelinePopover(ev) {
      if (!ev.target.closest('.timeline-graph-tooltip') && !ev.target.closest('.timeline-node-group')) {
        tip.classed('visible', false).style('pointer-events', 'none');
        activePinnedData = null;
        g.selectAll('circle.timeline-node-dot').attr('r', dNode => dNode?.isBaseline ? 5.0 : 6.5).attr('stroke-width', 2);
      }
    };
    document.addEventListener('click', window._timelineClosePopoverHandler);
  }

  function resetPatientState() {
    _lastPatientCoords = null;
    _lastPatientData = null;
    _lastTrajectory = [];
    _lastSelectedFup = null;
    d3.selectAll('.timeline-graph-tooltip').remove();
    if (_umapPatientG) {
      _umapPatientG.selectAll('*').remove();
    }
  }

  // ================================================================
  // PUBLIC
  // ================================================================
  return {
    initUMAP, updateUMAPCohort, updateUMAPWithPatient, toggleUMAPColorMode,
    initHistogram, updateHistogramWithPatient, updateHistogramData,
    initClusterProfiles, updateClusterProfiles: initClusterProfiles, highlightCluster, resizeCharts, updateThemeColors,
    drawRiskTimelineGraph, resetPatientState,
  };
})();
