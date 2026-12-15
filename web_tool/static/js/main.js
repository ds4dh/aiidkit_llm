/**
 * AIIDKIT — main.js
 * Application orchestrator: multi-domain specialist routing (Bacteria, Viruses,
 * Fungi, Graft Loss, Mortality), state management, dynamic horizon cards,
 * per-domain UMAP manifolds & trajectories, and UI event listeners.
 * Exposes window.AIIDKIT  (call init() on DOMContentLoaded)
 */
'use strict';

window.AIIDKIT = (() => {

  function _escHtml(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function _formatHorizonLabel(h, config) {
    const fromCfg = config?.horizon_labels?.[String(h)];
    if (fromCfg) return fromCfg;
    if (h >= 360 && h % 360 === 0) {
      const y = h / 360;
      return y === 1 ? '1 year' : `${y} years`;
    }
    if (h === 180) return '6 months';
    return `${h} days`;
  }

  function _formatHorizonShortLabel(h, config) {
    const fromCfg = config?.horizon_short_labels?.[String(h)];
    if (fromCfg) return fromCfg;
    if (h >= 360 && h % 360 === 0) return `${h / 360}y`;
    if (h === 180) return '6m';
    return `${h}d`;
  }

  // ================================================================
  // STATE (Multi-Domain Specialist Aware)
  // ================================================================
  const state = {
    config:                  null,
    cohortsByDomain:         {},   // { [domain]: { [fup]: cohortObj } }
    predictionsByDomain:     {},   // { [domain]: { [fup]: predObj } }
    trajectoriesByDomain:    {},   // { [domain]: trajectoryArray }
    summaryByFup:            {},   // { [fup]: { fup, tasks: { [task]: summary } } }
    renderedUmapDomain:      null,
    fupSteps:                [],
    maxFup:                  0,
    patientMaxDay:           0,
    showTrajectory:          false,
    bgFetchToken:            0,
    selectedTask:            'infection_bacteria',
    selectedHorizon:         90,
    preferredAcuteHorizon:   90,
    preferredLongHorizon:    360,
    selectedFup:             30,
    chartsInitialized:       false,
    currentPatientRawEvents: null,
  };

  function _getTaskDomain(taskKey = state.selectedTask) {
    return state.config?.task_to_domain?.[taskKey] || 'default';
  }

  function _getDomainLabel(domainKey) {
    const dObj = (state.config?.domains || []).find(d => d.domain === domainKey);
    return dObj?.label || '';
  }

  function _getAvailableHorizons(taskKey = state.selectedTask) {
    const taskSpecific = state.config?.task_horizons?.[taskKey];
    if (Array.isArray(taskSpecific) && taskSpecific.length > 0) {
      return taskSpecific;
    }
    return state.config?.available_horizons?.length
      ? state.config.available_horizons
      : [30, 60, 90];
  }

  function _syncHorizonForTask(taskKey) {
    const allowed = _getAvailableHorizons(taskKey);
    if (allowed.includes(state.selectedHorizon)) return false;
    const isLongTerm = allowed[0] >= 180;
    const pref = isLongTerm ? state.preferredLongHorizon : state.preferredAcuteHorizon;
    state.selectedHorizon = allowed.includes(pref) ? pref : allowed[Math.min(2, allowed.length - 1)];
    return true;
  }

  function _rememberHorizonPreference(h) {
    if (h >= 360) {
      state.preferredLongHorizon = h;
    } else {
      state.preferredAcuteHorizon = h;
    }
  }

  function _getActiveTrajectory() {
    const dom = _getTaskDomain(state.selectedTask);
    return state.trajectoriesByDomain[dom] || [];
  }

  function getActiveTaskCohort() {
    const dom = _getTaskDomain(state.selectedTask);
    const domMap = state.cohortsByDomain[dom] || {};
    const activeCohortObj = domMap[state.selectedFup] || domMap[state.config?.default_fup ?? 30] || Object.values(domMap)[0];
    if (!activeCohortObj) return null;
    const taskCohort = activeCohortObj.tasks?.[state.selectedTask] || activeCohortObj;
    if (activeCohortObj.global_umap_bounds && !taskCohort.global_umap_bounds) {
      taskCohort.global_umap_bounds = activeCohortObj.global_umap_bounds;
    }
    return taskCohort;
  }

  function _buildLightweightStagePred(fup) {
    const dom = _getTaskDomain(state.selectedTask);
    const domPreds = state.predictionsByDomain[dom] || {};
    const basePred = domPreds[state.maxFup] || Object.values(domPreds)[0];
    if (!basePred) return null;

    const baseTask = basePred.tasks?.[state.selectedTask] || basePred;
    const baseHoriz = baseTask.by_horizon?.[String(state.selectedHorizon)] || baseTask;
    const traj = _getActiveTrajectory();
    const trajPt = traj.find(pt => pt.fup === fup);
    if (!trajPt) return baseHoriz;

    const stTask = trajPt.tasks?.[state.selectedTask];
    const hKey = `${state.selectedHorizon}d`;
    const riskScores = stTask?.risk_scores || baseHoriz.risk_scores;
    const calibRisks = stTask?.calibrated_risks || baseHoriz.calibrated_risks;
    const stageRiskIntervals = stTask?.risk_score_intervals || null;
    const stageCalIntervals = stTask?.calibrated_risk_intervals || null;
    const stageRiskStd = stTask?.risk_score_std || null;
    const selRisk = riskScores?.[hKey] ?? baseHoriz.risk_score;
    const selCalib = calibRisks?.[hKey] ?? baseHoriz.calibrated_risk;
    const selRiskInterval = stageRiskIntervals?.[hKey] || null;
    const selCalInterval = stageCalIntervals?.[hKey] || null;
    const evsUpToFup = (baseHoriz.events_with_scores || []).filter(e => parseFloat(e.days_since_tpx ?? 0) <= fup);

    const taskCohort = getActiveTaskCohort();
    const cohortPts = taskCohort?.horizons?.[state.selectedHorizon]?.patients || [];
    let clusterId = baseHoriz.cluster;
    let clusterName = baseHoriz.cluster_name;
    let clusterColor = baseHoriz.cluster_color;
    let percentile = baseHoriz.percentile;
    if (cohortPts.length > 0) {
      let bestDist = Infinity;
      for (const p of cohortPts) {
        const d2 = (p.umap_x - trajPt.umap_x) ** 2 + (p.umap_y - trajPt.umap_y) ** 2;
        if (d2 < bestDist) {
          bestDist = d2;
          clusterId = p.cluster;
          clusterName = p.cluster_name;
          clusterColor = p.cluster_color;
        }
      }
      const lowerCount = cohortPts.filter(p => p.risk_score < selRisk).length;
      percentile = Math.round((lowerCount / cohortPts.length) * 100);
    }

    const taskMeta = (state.config?.available_tasks || []).find(t => t.key === state.selectedTask);
    const taskLabel = taskMeta?.label || state.selectedTask;
    const scoreInt = selRisk != null ? Math.round(selRisk * 100) : null;
    const calPct = selCalib != null ? (selCalib * 100).toFixed(1) + '%' : null;
    const ciTxt = (Array.isArray(selCalInterval) && selCalInterval.length === 2)
      ? `, 80% CI: ${(selCalInterval[0] * 100).toFixed(1)}–${(selCalInterval[1] * 100).toFixed(1)}%`
      : '';
    const stageNarrative = (scoreInt != null)
      ? `At Day ${fup} (${state.selectedHorizon}-day horizon), the patient's score for ${taskLabel} is ${scoreInt}/100`
        + (calPct ? ` (calibrated probability: ${calPct}${ciTxt})` : '')
        + `, placing them in the '${clusterName}' subgroup relative to the Day ${fup} reference cohort.`
      : baseHoriz.narrative;

    return {
      ...baseHoriz,
      fup,
      umap_x: trajPt.umap_x,
      umap_y: trajPt.umap_y,
      risk_scores: riskScores,
      calibrated_risks: calibRisks,
      risk_score_intervals: stageRiskIntervals,
      calibrated_risk_intervals: stageCalIntervals,
      risk_score_std: stageRiskStd,
      risk_score: selRisk,
      calibrated_risk: selCalib,
      risk_score_interval: selRiskInterval,
      calibrated_risk_interval: selCalInterval,
      risk_category: clusterName,
      risk_color: clusterColor,
      cluster: clusterId,
      cluster_name: clusterName,
      cluster_color: clusterColor,
      percentile,
      narrative: stageNarrative,
      events_with_scores: evsUpToFup,
    };
  }

  function _getUnifiedTimelineContext() {
    const dom = _getTaskDomain(state.selectedTask);
    const domPreds = state.predictionsByDomain[dom] || {};
    const fullPred = domPreds[state.maxFup] || Object.values(domPreds)[0];
    if (!fullPred) return null;
    const fullTask = fullPred.tasks?.[state.selectedTask] || fullPred;
    const fullHoriz = fullTask.by_horizon?.[String(state.selectedHorizon)] || fullTask;
    const fullEvents = fullHoriz.events_with_scores || [];
    const finalFullScore = fullHoriz.risk_score;

    const traj = _getActiveTrajectory();
    const day0Pt = traj.find(pt => pt.fup === 0) || traj[0];
    const hKey = `${state.selectedHorizon}d`;
    const baselineScore = day0Pt?.tasks?.[state.selectedTask]?.risk_scores?.[hKey];
    const stageAnchors = traj
      .map(pt => ({
        fup: Number(pt.fup),
        score: pt.tasks?.[state.selectedTask]?.risk_scores?.[hKey],
      }))
      .filter(a => Number.isFinite(a.fup) && Number.isFinite(a.score))
      .sort((a, b) => a.fup - b.fup);
    return {
      fullEvents,
      visibleEvents: fullEvents.filter(e => parseFloat(e.days_since_tpx ?? 0) <= state.selectedFup),
      finalFullScore,
      baselineScore,
      stageAnchors,
      cutoffFup: state.selectedFup,
    };
  }

  function getActiveTaskPrediction() {
    const dom = _getTaskDomain(state.selectedTask);
    const domPreds = state.predictionsByDomain[dom] || {};
    if (state.selectedFup === state.maxFup && domPreds[state.maxFup]) {
      const taskPred = domPreds[state.maxFup].tasks?.[state.selectedTask] || domPreds[state.maxFup];
      return taskPred.by_horizon?.[String(state.selectedHorizon)] || taskPred;
    }
    return _buildLightweightStagePred(state.selectedFup);
  }

  // ================================================================
  // API
  // ================================================================

  async function _fetch(url, options) {
    const res = await fetch(url, options);
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try { const j = await res.json(); msg = j.error || msg; } catch (_) {}
      throw new Error(msg);
    }
    return res.json();
  }

  const _URLS = window.AIIDKIT_URLS || {};
  const fetchConfig = () => _fetch(_URLS.config || 'api/config');

  const _cohortInFlight = {};
  const fetchCohort = async (fup, domainKey = null) => {
    const targetFup = fup != null ? fup : 30;
    const dom = domainKey || _getTaskDomain(state.selectedTask);
    if (!state.cohortsByDomain[dom]) {
      state.cohortsByDomain[dom] = {};
    }
    if (state.cohortsByDomain[dom][targetFup]) {
      return state.cohortsByDomain[dom][targetFup];
    }
    const flightKey = `${dom}:${targetFup}`;
    if (_cohortInFlight[flightKey]) {
      return _cohortInFlight[flightKey];
    }
    const cohortUrl = _URLS.cohort || 'api/cohort';
    _cohortInFlight[flightKey] = _fetch(`${cohortUrl}?fup=${targetFup}&domain=${encodeURIComponent(dom)}`)
      .then((c) => {
        state.cohortsByDomain[dom][targetFup] = c;
        delete _cohortInFlight[flightKey];
        return c;
      })
      .catch((err) => {
        delete _cohortInFlight[flightKey];
        throw err;
      });
    return _cohortInFlight[flightKey];
  };

  function submitPrediction(events, horizon, fup, task, maxFup, background = false) {
    return _fetch(_URLS.predict || 'api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        events,
        horizon,
        fup,
        max_fup: maxFup != null ? maxFup : fup,
        task: task || state.selectedTask,
        background,
      }),
    });
  }

  async function fetchRiskSummary(events, fup) {
    if (!events?.length) return null;
    if (state.summaryByFup[fup]) return state.summaryByFup[fup];
    try {
      const res = await _fetch(_URLS.predictSummary || 'api/predict_summary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ events, fup }),
      });
      state.summaryByFup[fup] = res;
      return res;
    } catch (err) {
      console.warn('[AIIDKIT] Risk summary fetch failed:', err);
      return null;
    }
  }

  const _PRIMARY_OUTCOME_SPECS = [
    {
      key: 'infection_bacteria',
      label: 'Bacteria',
      icon: '<svg class="risk-tile-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="9" width="16" height="6" rx="3" transform="rotate(-25 12 12)"/><circle cx="9.5" cy="12.8" r="0.8" fill="currentColor"/><circle cx="14.2" cy="11.2" r="0.8" fill="currentColor"/></svg>',
    },
    {
      key: 'infection_virus',
      label: 'Virus',
      icon: '<svg class="risk-tile-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M19.1 4.9L17 7M7 17l-2.1 2.1"/></svg>',
    },
    {
      key: 'infection_fungi',
      label: 'Fungi',
      icon: '<svg class="risk-tile-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 21V11"/><path d="M5 11a7 7 0 0 1 14 0H5z"/><circle cx="9.5" cy="7.5" r="0.7" fill="currentColor"/><circle cx="14" cy="8.5" r="0.7" fill="currentColor"/></svg>',
    },
    {
      key: 'graft_loss',
      label: 'Graft loss',
      icon: '<svg class="risk-tile-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15.5 4.5c-2.5 0-4.2 1.8-4.5 4-.3 1.8.8 2.8.8 3.5s-1.1 1.7-.8 3.5c.3 2.2 2 4 4.5 4 3 0 5-2.6 5-7.5s-2-7.5-5-7.5z"/><path d="M11 10.5H7.5a2 2 0 0 0-2 2V19"/></svg>',
    },
    {
      key: 'death',
      label: 'Mortality',
      icon: '<svg class="risk-tile-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h4l2.5-6 4 12 2.5-6H21"/></svg>',
    },
  ];

  const _PATHOGEN_SUB_SPECS = [
    { key: 'infection_grp_enterobacterales', label: 'Enterobact.' },
    { key: 'infection_grp_gram_positive',    label: 'Gram+' },
    { key: 'infection_grp_gn_nonfermenters', label: 'GN non-ferm.' },
    { key: 'infection_grp_clostridium',      label: 'C. diff' },
    { key: 'infection_grp_herpes_viruses',   label: 'Herpes' },
    { key: 'infection_grp_cmv',              label: 'CMV' },
    { key: 'infection_grp_bkpyv',            label: 'BKPyV' },
    { key: 'infection_grp_candida',          label: 'Candida' },
  ];

  function _formatShortProb(cal) {
    if (cal == null || isNaN(cal)) return '—';
    const pct = cal * 100;
    if (pct < 0.1) return '<0.1%';
    if (pct < 1) return `${pct.toFixed(1)}%`;
    return `${Math.round(pct)}%`;
  }

  function renderRiskSummaryStrip() {
    const primWrap = document.getElementById('risk-summary-primary');
    const pathWrap = document.getElementById('risk-summary-pathogens');
    if (!primWrap || !pathWrap) return;

    const sumTasks = state.summaryByFup[state.selectedFup]?.tasks || {};
    const availKeys = new Set((state.config?.available_tasks || []).map(t => t.key));

    const getTaskSnap = (tKey) => {
      if (sumTasks[tKey]) return sumTasks[tKey];
      const dom = _getTaskDomain(tKey);
      const domPred = state.predictionsByDomain[dom]?.[state.selectedFup]?.tasks?.[tKey];
      if (!domPred) return null;
      return {
        risk_score: domPred.risk_score,
        calibrated_risk: domPred.calibrated_risk,
        risk_category: domPred.risk_category,
        default_horizon: domPred.selected_horizon,
      };
    };

    primWrap.innerHTML = '';
    _PRIMARY_OUTCOME_SPECS.forEach(spec => {
      if (availKeys.size && !availKeys.has(spec.key)) return;
      const snap = getTaskSnap(spec.key);
      const tier = snap ? _tierClass(snap.risk_category, snap.risk_score) : '';
      const isAct = state.selectedTask === spec.key;
      const probStr = snap ? _formatShortProb(snap.calibrated_risk) : '…';
      const scoreStr = snap && snap.risk_score != null ? `${Math.round(snap.risk_score * 100)}/100` : '';
      const hShort = snap?.default_horizon ? _formatHorizonShortLabel(snap.default_horizon, state.config) : '';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.role = 'tab';
      btn.setAttribute('aria-selected', isAct ? 'true' : 'false');
      btn.className = `risk-tile${tier ? ` ${tier}` : ''}${isAct ? ' active' : ''}`;
      btn.title = `${spec.label}${hShort ? ` (${hShort})` : ''}${snap ? ` · ${probStr} (${scoreStr}, ${snap.risk_category})` : ''}`;
      btn.innerHTML = `
        <span class="risk-tile-left">${spec.icon}<span class="risk-tile-name">${_escHtml(spec.label)}</span></span>
        <span class="risk-tile-metrics">
          <span class="risk-tile-prob">${probStr}</span>
          ${scoreStr ? `<span class="risk-tile-score">${scoreStr}</span>` : ''}
        </span>
      `;
      btn.addEventListener('click', () => setSelectedTask(spec.key));
      primWrap.appendChild(btn);
    });

    pathWrap.innerHTML = '';
    let pathCount = 0;
    _PATHOGEN_SUB_SPECS.forEach(spec => {
      if (availKeys.size && !availKeys.has(spec.key)) return;
      pathCount += 1;
      const snap = getTaskSnap(spec.key);
      const tier = snap ? _tierClass(snap.risk_category, snap.risk_score) : '';
      const isAct = state.selectedTask === spec.key;
      const probStr = snap ? _formatShortProb(snap.calibrated_risk) : '…';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.role = 'tab';
      btn.setAttribute('aria-selected', isAct ? 'true' : 'false');
      btn.className = `risk-pathogen-pill${tier ? ` ${tier}` : ''}${isAct ? ' active' : ''}`;
      btn.title = `${spec.label}${snap ? ` · ${probStr} (${Math.round((snap.risk_score || 0) * 100)}/100, ${snap.risk_category})` : ''}`;
      btn.innerHTML = `
        <span class="risk-pathogen-left"><span class="risk-pathogen-dot"></span><span class="risk-pathogen-name">${_escHtml(spec.label)}</span></span>
        <span class="risk-pathogen-prob">${probStr}</span>
      `;
      btn.addEventListener('click', () => setSelectedTask(spec.key));
      pathWrap.appendChild(btn);
    });

    const pToggle = document.getElementById('risk-summary-pathogens-toggle');
    if (pToggle) {
      pToggle.style.display = pathCount ? '' : 'none';
    }
  }

  // ================================================================
  // LOADING OVERLAY & TOASTS
  // ================================================================

  const showLoading = (msg = 'Analysing patient data…') => {
    const el = document.querySelector('#loading-overlay .loading-text');
    if (el) el.textContent = msg;
    document.getElementById('loading-overlay')?.classList.remove('hidden');
  };
  const hideLoading = () => document.getElementById('loading-overlay')?.classList.add('hidden');

  function showToast(message, type = 'info', duration = 4200) {
    const container = document.getElementById('toast-container');
    if (!container) return null;
    const icons = {
      success: '\u2713',
      error: '\u2717',
      info: '\u2139',
      loading: '<span class="toast-spinner"></span>',
    };
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `<span>${icons[type] || '\u2139'}</span>${_escHtml(message)}`;
    container.appendChild(toast);

    if (duration > 0) {
      setTimeout(() => {
        toast.style.cssText += 'opacity:0;transform:translateY(-15px);transition:opacity 0.3s,transform 0.3s;';
        setTimeout(() => toast.remove(), 350);
      }, duration);
    }
    return toast;
  }

  // ================================================================
  // RESULTS AREA & COLLAPSIBLE LATERAL SIDEBAR
  // ================================================================

  function _refreshChartsAfterLayoutChange() {
    if (!state.chartsInitialized) return;
    const C = window.AIIDKIT_CHARTS;
    const dom = _getTaskDomain(state.selectedTask);
    const taskCohort = getActiveTaskCohort();
    const activeCohort = taskCohort?.horizons?.[state.selectedHorizon];
    const activePred = getActiveTaskPrediction();
    if (!C || !activeCohort) return;

    C.initUMAP(activeCohort, taskCohort.global_umap_bounds);
    state.renderedUmapDomain = dom;
    if (activePred) {
      C.updateUMAPWithPatient(
        activePred.umap_x,
        activePred.umap_y,
        activePred,
        _getActiveTrajectory(),
        state.selectedFup,
        state.showTrajectory,
        (clickedFup) => setSelectedFup(clickedFup)
      );
      const tlCtx = _getUnifiedTimelineContext();
      if (tlCtx && tlCtx.fullEvents.length) {
        C.drawRiskTimelineGraph?.(tlCtx.fullEvents, tlCtx.finalFullScore, state.selectedTask, {
          cutoffFup: tlCtx.cutoffFup,
          baselineScore: tlCtx.baselineScore,
          stageAnchors: tlCtx.stageAnchors,
        });
      }
    }
    C.resizeCharts?.();
  }

  function setSidebarCollapsed(collapsed, refitCharts = true) {
    const sidebar = document.getElementById('app-sidebar');
    if (!sidebar) return;
    sidebar.classList.toggle('collapsed', Boolean(collapsed));
    if (refitCharts && state.chartsInitialized) {
      setTimeout(_refreshChartsAfterLayoutChange, 280);
    }
  }

  function _getAllCohortDistributionsForTask(taskKey) {
    const dom = _getTaskDomain(taskKey);
    const byFup = state.cohortsByDomain[dom] || {};
    const dists = [];
    Object.values(byFup).forEach(fupCohort => {
      const tData = fupCohort?.tasks?.[taskKey] || (taskKey === state.config?.task ? fupCohort : null);
      if (!tData?.horizons) return;
      Object.values(tData.horizons).forEach(h => {
        if (h?.risk_distribution) dists.push(h.risk_distribution);
      });
    });
    return dists;
  }

  function showResults() {
    switchAppView('detail');
    document.getElementById('results-area')?.classList.remove('hidden');
    document.getElementById('empty-state')?.classList.add('hidden');
    document.getElementById('sidebar-collapse-btn')?.classList.remove('hidden');
    document.getElementById('header-new-patient-btn')?.classList.remove('hidden');

    setSidebarCollapsed(true, false);

    if (!state.chartsInitialized) {
      const C = window.AIIDKIT_CHARTS;
      const dom = _getTaskDomain(state.selectedTask);
      const taskCohort = getActiveTaskCohort();
      if (C && taskCohort) {
        requestAnimationFrame(() => {
          setTimeout(() => {
            const activeCohort = taskCohort.horizons[state.selectedHorizon];
            const activePred = getActiveTaskPrediction();
            C.initUMAP(activeCohort, taskCohort.global_umap_bounds);
            state.renderedUmapDomain = dom;
            const allHDists = _getAllCohortDistributionsForTask(state.selectedTask);
            C.initHistogram(activeCohort.risk_distribution, state.selectedTask, allHDists);
            C.initClusterProfiles(activeCohort.cluster_profiles);

            if (activePred) {
              C.updateUMAPWithPatient(
                activePred.umap_x,
                activePred.umap_y,
                activePred,
                _getActiveTrajectory(),
                state.selectedFup,
                state.showTrajectory,
                (clickedFup) => setSelectedFup(clickedFup)
              );
              C.updateHistogramWithPatient(activePred.risk_score, activePred.risk_category, activePred.risk_score_interval);
              C.highlightCluster(activePred.cluster);
              const tlCtx = _getUnifiedTimelineContext();
              if (tlCtx && tlCtx.fullEvents.length) {
                C.drawRiskTimelineGraph?.(tlCtx.fullEvents, tlCtx.finalFullScore, state.selectedTask, {
                  cutoffFup: tlCtx.cutoffFup,
                  baselineScore: tlCtx.baselineScore,
                  stageAnchors: tlCtx.stageAnchors,
                });
              }
            }
            state.chartsInitialized = true;
          }, 280);
        });
      }
    } else {
      requestAnimationFrame(() => {
        setTimeout(_refreshChartsAfterLayoutChange, 280);
      });
    }
  }

  // ================================================================
  // DYNAMIC HORIZON CARDS & RISK BADGE
  // ================================================================

  function _badgeClass(cat) {
    return {
      'Low risk': 'badge-low',
      'Medium risk': 'badge-mod',
      'Moderate risk': 'badge-mod',
      'High risk': 'badge-high',
      'Very high risk': 'badge-vhigh',
    }[cat] || 'badge-low';
  }

  function updateRiskBadge(_category) {
    // Risk tier is rendered inside the histogram's Active patient callout pill
  }

  function renderHorizonCards() {
    const container = document.getElementById('risk-horizons-container');
    const metricsRow = document.getElementById('unified-metrics-row');
    if (!container) return;

    const horizons = _getAvailableHorizons(state.selectedTask);
    const isMultiGrid = horizons.length > 3;
    container.classList.toggle('multi-horizon-grid', isMultiGrid);
    metricsRow?.classList.toggle('has-multi-horizons', isMultiGrid);

    container.innerHTML = '';
    horizons.forEach((h, idx) => {
      const item = document.createElement('div');
      item.className = `risk-horizon-item${h === state.selectedHorizon ? ' active-horizon' : ''}`;
      if (isMultiGrid && horizons.length % 2 === 1 && idx === horizons.length - 1) {
        item.classList.add('span-full-col');
      }
      item.id = `horizon-card-${h}`;
      item.dataset.horizon = String(h);
      item.innerHTML = `
        <span class="horizon-label">${_escHtml(_formatHorizonLabel(h, state.config))}</span>
        <span id="risk-${h}d" class="horizon-value">\u2014</span>
      `;
      item.addEventListener('click', () => {
        if (state.selectedHorizon === h) return;
        state.selectedHorizon = h;
        _rememberHorizonPreference(h);
        applyActiveTaskAndHorizon(true);
      });
      container.appendChild(item);
    });

    // Also render synchronized Horizon selector pills in the sticky top control bar
    const topPills = document.getElementById('topbar-horizon-pills');
    if (topPills) {
      topPills.innerHTML = '';
      horizons.forEach(h => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `topbar-horizon-pill${h === state.selectedHorizon ? ' active' : ''}`;
        btn.dataset.horizon = String(h);
        btn.textContent = _formatHorizonShortLabel(h, state.config);
        btn.title = `Predict over ${_formatHorizonLabel(h, state.config)}`;
        btn.addEventListener('click', () => {
          if (state.selectedHorizon === h) return;
          state.selectedHorizon = h;
          _rememberHorizonPreference(h);
          applyActiveTaskAndHorizon(true);
        });
        topPills.appendChild(btn);
      });
    }
  }

  function updateRiskScoreCards(riskScores, calibratedRisks, horizon, riskIntervals = null, calIntervals = null) {
    const horizons = _getAvailableHorizons(state.selectedTask);
    if (!document.getElementById(`horizon-card-${horizons[0]}`) ||
        document.querySelectorAll('#risk-horizons-container .risk-horizon-item').length !== horizons.length) {
      renderHorizonCards();
    }
    horizons.forEach(h => {
      const card = document.getElementById(`horizon-card-${h}`);
      const el = document.getElementById(`risk-${h}d`);
      if (!el) return;
      const hk = `${h}d`;
      const score = riskScores?.[hk];
      const risk = calibratedRisks?.[hk];
      const sInt = riskIntervals?.[hk];
      const cInt = calIntervals?.[hk];

      if (score != null) {
        let scoreCiHtml = '';
        if (Array.isArray(sInt) && sInt.length === 2) {
          const halfW = Math.round(((sInt[1] - sInt[0]) * 100) / 2);
          if (halfW >= 1) {
            scoreCiHtml = `<span class="horizon-ci-range" title="80% MC-Dropout uncertainty interval">±${halfW}</span>`;
          }
        }
        let htmlVal = `<span class="horizon-score-val">${Math.round(score * 100)}/100${scoreCiHtml}</span>`;
        if (risk != null) {
          const pctStr = risk < 0.01 ? '<1%' : `${Math.round(risk * 100)}%`;
          let probCi = '';
          if (Array.isArray(cInt) && cInt.length === 2) {
            const loP = Math.round(cInt[0] * 100);
            const hiP = Math.round(cInt[1] * 100);
            if (hiP > loP) probCi = ` (${loP}–${hiP}%)`;
          }
          htmlVal += `<span class="horizon-risk-pct">Prob: ${pctStr}${probCi}</span>`;
        }
        el.innerHTML = htmlVal;
      } else {
        el.textContent = '\u2014';
      }

      if (card) {
        card.classList.toggle('active-horizon', h === horizon);
      }
    });
    document.querySelectorAll('#topbar-horizon-pills .topbar-horizon-pill').forEach(btn => {
      btn.classList.toggle('active', parseInt(btn.dataset.horizon, 10) === horizon);
    });
  }

  // ================================================================
  // CLINICAL TIMELINE
  // ================================================================

  function renderTimeline(eventsWithScores) {
    const list = document.getElementById('timeline-list');
    if (!list) return;
    const tlCtx = _getUnifiedTimelineContext();
    const listEvents = tlCtx ? tlCtx.visibleEvents : (eventsWithScores || []);
    if (!listEvents.length) {
      list.innerHTML = '<li class="timeline-placeholder">No events up to this follow-up stage.</li>';
      if (tlCtx && tlCtx.fullEvents.length) {
        window.AIIDKIT_CHARTS?.drawRiskTimelineGraph?.(tlCtx.fullEvents, tlCtx.finalFullScore, state.selectedTask, {
          cutoffFup: tlCtx.cutoffFup,
          baselineScore: tlCtx.baselineScore,
          stageAnchors: tlCtx.stageAnchors,
        });
      }
      return;
    }

    function getTimelineTextColor(score) {
      const clamped = Math.max(-0.2, Math.min(0.2, score));
      const t = (clamped + 0.2) / 0.4;
      const isLight = document.documentElement.getAttribute('data-theme') === 'light';
      const startB = isLight ? [26, 86, 219] : [79, 142, 247];
      const midG   = isLight ? [100, 116, 139] : [180, 190, 210];
      const endR   = isLight ? [179, 36, 49] : [255, 71, 87];

      const u = t < 0.5 ? t * 2 : (t - 0.5) * 2;
      const c0 = t < 0.5 ? startB : midG;
      const c1 = t < 0.5 ? midG : endR;
      return `rgb(${Math.round(c0[0] + (c1[0] - c0[0]) * u)}, ${Math.round(c0[1] + (c1[1] - c0[1]) * u)}, ${Math.round(c0[2] + (c1[2] - c0[2]) * u)})`;
    }

    const sorted = [...listEvents].sort((a, b) => a.days_since_tpx - b.days_since_tpx);
    list.innerHTML = '';

    const activeCohort = getActiveTaskCohort()?.horizons?.[state.selectedHorizon];
    const rawFeatures = activeCohort?.cluster_profiles?.['0']?.top_features || [];
    const highRiskFeatures = Array.isArray(rawFeatures)
      ? rawFeatures
      : [...(rawFeatures.static || []), ...(rawFeatures.recent || [])];

    sorted.forEach((ev, i) => {
      const sc = ev.score ?? 0;
      const intensity = Math.min(1.0, Math.abs(sc) / 0.2);
      const textC = getTimelineTextColor(sc);

      let barC, bgStyle, badgeStyle, badgeClass, badgeText;
      if (sc > 0) {
        barC = `rgba(255, 71, 87, ${0.35 + 0.65 * intensity})`;
        bgStyle = `background: rgba(255, 71, 87, ${0.02 + 0.08 * intensity})`;
        badgeStyle = `background: rgba(255, 71, 87, ${0.08 + 0.22 * intensity}); color: ${textC}; border: 1px solid rgba(255, 71, 87, ${0.12 + 0.28 * intensity}); font-weight: 700;`;
        badgeText = `Risk Impact: +${sc.toFixed(3)}`;
        badgeClass = 'score-pos';
      } else if (sc < 0) {
        barC = `rgba(79, 142, 247, ${0.35 + 0.65 * intensity})`;
        bgStyle = `background: rgba(79, 142, 247, ${0.02 + 0.08 * intensity})`;
        badgeStyle = `background: rgba(79, 142, 247, ${0.08 + 0.22 * intensity}); color: ${textC}; border: 1px solid rgba(79, 142, 247, ${0.12 + 0.28 * intensity}); font-weight: 700;`;
        badgeText = `Risk Impact: ${sc.toFixed(3)}`;
        badgeClass = 'score-neg';
      } else {
        barC = 'rgba(61, 79, 114, 0.35)';
        bgStyle = 'background: transparent';
        badgeStyle = `background: rgba(255, 255, 255, 0.05); color: ${textC}; border: 1px solid rgba(255, 255, 255, 0.04);`;
        badgeText = 'Risk Impact: 0.000';
        badgeClass = 'score-neu';
      }

      const matchesCohortRisk = highRiskFeatures.some(f => {
        const featName = `${ev.entity} - ${ev.attribute}`;
        return f.feature === featName && String(f.value) === String(ev.value);
      });

      const cohortRiskBadge = matchesCohortRisk
        ? '<span class="cohort-risk-badge">Cohort Risk Driver</span>'
        : '';
      const entityLabel = _escHtml(ev.entity === 'Infection' ? 'Previous infection' : ev.entity);

      const li = document.createElement('li');
      li.className = 'timeline-item';
      li.style.animationDelay = `${i * 25}ms`;
      li.style.cssText += `; ${bgStyle}; padding: 10px 14px; border-radius: var(--radius-sm); margin-bottom: 5px; display: flex; align-items: center; gap: 12px;`;

      li.innerHTML = `
        <div class="timeline-day" style="flex-shrink: 0; margin-right: 4px;">
          <div class="timeline-day-num">${_escHtml(ev.days_since_tpx)}</div>
          <div class="timeline-day-unit">day</div>
        </div>
        <div class="timeline-bar" style="background:${barC}; flex-shrink: 0; width: 3.5px; border-radius: 2px; align-self: stretch;"></div>
        <div class="timeline-content-2line" style="flex: 1; display: flex; flex-direction: column; gap: 4px; min-width: 0; padding-right: 8px;">
          <div class="timeline-row-top" style="display: flex; align-items: center; justify-content: space-between; gap: 10px;">
            <span class="timeline-entity-tag" style="margin: 0; flex-shrink: 0;">${entityLabel}</span>
            <span class="timeline-value-text" style="font-size: 0.74rem; font-weight: 700; font-variant-numeric: tabular-nums; color: ${textC}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-left: auto;"><strong>Value:</strong> ${_escHtml(ev.value)}</span>
          </div>
          <div class="timeline-row-bottom" style="display: flex; align-items: center; justify-content: space-between; gap: 10px;">
            <span class="timeline-attribute-name" style="font-size: 0.75rem; color: var(--text); font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">${_escHtml(ev.attribute)}</span>
            <div class="timeline-badges-wrap" style="display: flex; align-items: center; gap: 6px; flex-shrink: 0; margin-left: auto;">
              <span class="timeline-score ${badgeClass}" style="${badgeStyle}">${badgeText}</span>
              ${cohortRiskBadge}
            </div>
          </div>
        </div>`;
      list.appendChild(li);
    });

    if (tlCtx && tlCtx.fullEvents.length) {
      window.AIIDKIT_CHARTS?.drawRiskTimelineGraph?.(tlCtx.fullEvents, tlCtx.finalFullScore, state.selectedTask, {
        cutoffFup: tlCtx.cutoffFup,
        baselineScore: tlCtx.baselineScore,
        stageAnchors: tlCtx.stageAnchors,
      });
    } else {
      const activePred = getActiveTaskPrediction();
      window.AIIDKIT_CHARTS?.drawRiskTimelineGraph?.(sorted, activePred?.risk_score, state.selectedTask);
    }
  }

  // ================================================================
  // ANALYSE, SPECIALIST SWITCHING & FUP STAGE MANAGEMENT
  // ================================================================

  function clearPredictionResults() {
    state.bgFetchToken += 1;
    state.predictionsByDomain = {};
    state.trajectoriesByDomain = {};
    state.renderedUmapDomain = null;
    state.fupSteps = [];
    state.chartsInitialized = false;
    window.AIIDKIT_CHARTS?.resetPatientState?.();

    document.getElementById('results-area')?.classList.add('hidden');
    document.getElementById('empty-state')?.classList.remove('hidden');
    document.getElementById('sidebar-collapse-btn')?.classList.add('hidden');
    document.getElementById('header-new-patient-btn')?.classList.add('hidden');
    setSidebarCollapsed(false, false);
  }

  function resetAnalysis() {
    state.currentPatientRawEvents = null;
    clearPredictionResults();
    window.AIIDKIT_FORM?.clearForm();
    window.AIIDKIT_FORM?.clearUpload();
    showToast('Ready for new analysis.', 'info');
  }

  function calculateAutoFup(events) {
    if (!events || !events.length) return { fup: 0, maxDay: 0, fupSteps: [0] };
    const validDays = events
      .map(ev => parseFloat(ev.days_since_tpx))
      .filter(d => !isNaN(d) && d >= 0);
    const maxDay = validDays.length ? Math.max(...validDays) : 0;
    const avail = (state.config?.available_fups || [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360])
      .slice()
      .sort((a, b) => a - b);

    let bestFup = avail.find(f => f >= maxDay);
    if (bestFup === undefined) {
      bestFup = avail[avail.length - 1] ?? 0;
    }
    const fupSteps = avail.filter(f => f <= bestFup);
    if (!fupSteps.length) fupSteps.push(0);
    return { fup: bestFup, maxDay: Math.round(maxDay), fupSteps };
  }

  function _updateFupLabelsAndBadges() {
    const fup = state.selectedFup;
    const dom = _getTaskDomain(state.selectedTask);
    const domLabel = _getDomainLabel(dom);
    const domPreds = state.predictionsByDomain[dom] || {};

    const panelTitle = document.getElementById('assessment-panel-title');
    if (panelTitle) {
      panelTitle.textContent = 'Risk assessment';
    }

    const taskBadge = document.getElementById('assessment-task-badge');
    if (taskBadge) {
      const taskObj = (state.config?.available_tasks || []).find(t => t.key === state.selectedTask);
      taskBadge.textContent = taskObj?.label || state.selectedTask;
    }

    const umapCaption = document.getElementById('umap-cohort-caption');
    if (umapCaption) {
      const prefix = domLabel ? `${domLabel} manifold` : 'Reference cohort';
      if (fup === state.maxFup) {
        umapCaption.textContent = `${prefix} at Day ${fup} post-transplant (matched to patient timeline: Day ${state.patientMaxDay}) — proximity reflects clinical similarity.`;
      } else {
        umapCaption.textContent = `Historical stage view: ${prefix} & patient state at Day ${fup} post-transplant (full patient timeline reaches Day ${state.patientMaxDay}).`;
      }
    }

    const slider = document.getElementById('fup-slider');
    if (slider && state.fupSteps.length > 0) {
      const idx = state.fupSteps.indexOf(fup);
      if (idx >= 0 && parseInt(slider.value, 10) !== idx) {
        slider.value = String(idx);
      }
    }

    document.querySelectorAll('.fup-tick-btn').forEach(btn => {
      const btnFup = parseInt(btn.dataset.fup, 10);
      btn.classList.toggle('active', btnFup === fup);
      btn.classList.toggle('cached', Boolean(domPreds[state.maxFup] && state.cohortsByDomain[dom]?.[btnFup]));
    });
  }

  function _updateFupBackgroundStatus() {
    const dom = _getTaskDomain(state.selectedTask);
    const domPreds = state.predictionsByDomain[dom] || {};
    const domCohorts = state.cohortsByDomain[dom] || {};
    const hasMainPred = Boolean(domPreds[state.maxFup]);

    document.querySelectorAll('.fup-tick-btn').forEach(btn => {
      const btnFup = parseInt(btn.dataset.fup, 10);
      btn.classList.toggle('cached', Boolean(hasMainPred && domCohorts[btnFup]));
    });
  }

  function renderFupSliderBar() {
    const slider = document.getElementById('fup-slider');
    const ticksWrap = document.getElementById('fup-slider-ticks');
    const dom = _getTaskDomain(state.selectedTask);
    const domPreds = state.predictionsByDomain[dom] || {};
    const steps = state.fupSteps.length ? state.fupSteps : [state.selectedFup];

    if (slider) {
      slider.min = '0';
      slider.max = String(Math.max(0, steps.length - 1));
      slider.step = '1';
      slider.value = String(Math.max(0, steps.indexOf(state.selectedFup)));
      slider.disabled = steps.length <= 1;
    }

    if (ticksWrap) {
      ticksWrap.innerHTML = '';
      steps.forEach((f) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `fup-tick-btn${f === state.selectedFup ? ' active' : ''}${domPreds[f] ? ' cached' : ''}`;
        btn.dataset.fup = String(f);
        btn.textContent = f === 0 ? '0d (Base)' : `${f}d`;
        btn.title = `Switch to Day ${f} post-transplant stage`;
        btn.addEventListener('click', () => setSelectedFup(f));
        ticksWrap.appendChild(btn);
      });
    }

    _updateFupLabelsAndBadges();
    _updateFupBackgroundStatus();
  }

  async function _precomputeEarlierFupsInBackground(events, domainKey, taskKey, horizon, priorFups, maxFup, token) {
    // Only pre-fetch lightweight reference cohort JSONs per FUP; patient trajectory & unified IG
    // attributions across all FUP stages are already resolved by the single maxFup prediction!
    for (const f of priorFups) {
      if (state.bgFetchToken !== token) return;
      try {
        await fetchCohort(f, domainKey);
        if (_getTaskDomain(state.selectedTask) === domainKey) {
          _updateFupBackgroundStatus();
        }
      } catch (err) {
        console.warn(`[AIIDKIT] Background cohort fetch for ${domainKey}@${f} failed:`, err);
      }
    }
  }

  async function _ensureDomainAndTaskPredictionIfNeeded() {
    const events = state.currentPatientRawEvents || window.AIIDKIT_FORM?.getFormEvents?.() || [];
    if (!events.length || !state.chartsInitialized) return;

    const dom = _getTaskDomain(state.selectedTask);
    const currentToken = state.bgFetchToken;
    if (!state.predictionsByDomain[dom]) state.predictionsByDomain[dom] = {};

    const maxFupPred = state.predictionsByDomain[dom][state.maxFup];
    if (!maxFupPred) {
      const domLabel = _getDomainLabel(dom) || dom;
      const loadToast = showToast(`Scoring patient on ${domLabel}…`, 'loading', 0);
      try {
        await fetchCohort(state.selectedFup, dom);
        const res = await submitPrediction(
          events, state.selectedHorizon, state.maxFup, state.selectedTask, state.maxFup, false
        );
        if (state.bgFetchToken !== currentToken) {
          loadToast?.remove();
          return;
        }
        state.predictionsByDomain[dom][state.maxFup] = res;
        if (Array.isArray(res.trajectory)) {
          state.trajectoriesByDomain[dom] = res.trajectory;
        }
        loadToast?.remove();
        _updateFupBackgroundStatus();
        applyActiveTaskAndHorizon(false);

        const priorFups = state.fupSteps.filter(f => f !== state.selectedFup).sort((a, b) => b - a);
        if (priorFups.length > 0) {
          _precomputeEarlierFupsInBackground(
            events, dom, state.selectedTask, state.selectedHorizon, priorFups, state.maxFup, currentToken
          );
        }
      } catch (err) {
        loadToast?.remove();
        showToast(`Specialist prediction failed: ${err.message}`, 'error');
      }
      return;
    }

    const tPred = maxFupPred.tasks?.[state.selectedTask];
    if (tPred && tPred.ig_computed === false) {
      try {
        const updated = await submitPrediction(
          events, state.selectedHorizon, state.maxFup, state.selectedTask, state.maxFup, true
        );
        if (state.bgFetchToken !== currentToken) return;
        state.predictionsByDomain[dom][state.maxFup] = updated;
        applyActiveTaskAndHorizon(true);
      } catch (err) {
        console.warn('[AIIDKIT] Lazy IG fetch error:', err);
      }
    }
  }

  async function setSelectedFup(newFup) {
    const targetFup = parseInt(newFup, 10);
    if (isNaN(targetFup) || !state.fupSteps.includes(targetFup)) return;
    state.selectedFup = targetFup;
    const reqFup = targetFup;
    const reqTask = state.selectedTask;
    _updateFupLabelsAndBadges();

    const dom = _getTaskDomain(reqTask);
    try {
      await fetchCohort(reqFup, dom);
    } catch (err) {
      console.warn('[AIIDKIT] Could not fetch cohort for FUP', reqFup, err);
    }
    if (state.selectedFup !== reqFup || state.selectedTask !== reqTask) return;

    applyActiveTaskAndHorizon(true);
    _ensureDomainAndTaskPredictionIfNeeded();
    if (state.currentPatientRawEvents?.length && !state.summaryByFup[reqFup]) {
      fetchRiskSummary(state.currentPatientRawEvents, reqFup).then(() => {
        if (state.selectedFup === reqFup) renderRiskSummaryStrip();
      });
    }
  }

  function applyActiveTaskAndHorizon(smoothUmap = true) {
    const dom = _getTaskDomain(state.selectedTask);
    const taskCohort = getActiveTaskCohort();
    const activeCohort = taskCohort?.horizons?.[state.selectedHorizon];
    const activePred = getActiveTaskPrediction();
    const C = window.AIIDKIT_CHARTS;

    _updateFupLabelsAndBadges();
    renderRiskSummaryStrip();

    if (activePred) {
      updateRiskBadge(activePred.risk_category);
      updateRiskScoreCards(
        activePred.risk_scores,
        activePred.calibrated_risks,
        state.selectedHorizon,
        activePred.risk_score_intervals,
        activePred.calibrated_risk_intervals
      );
      C?.highlightCluster?.(activePred.cluster);
      renderTimeline(activePred.events_with_scores || []);
      const narr = document.getElementById('narrative-text');
      if (narr) {
        let txt = activePred.narrative || '\u2014';
        const cInt = activePred.calibrated_risk_interval;
        if (Array.isArray(cInt) && cInt.length === 2 && cInt[1] > cInt[0] && txt !== '\u2014') {
          const loStr = (cInt[0] * 100).toFixed(1);
          const hiStr = (cInt[1] * 100).toFixed(1);
          txt = txt.replace(/\)\s*,/, `, 80% CI: ${loStr}\u2013${hiStr}%),`);
        }
        narr.textContent = txt;
      }
    } else {
      updateRiskScoreCards(null, null, state.selectedHorizon);
    }

    if (state.chartsInitialized && C && activeCohort) {
      const sameManifold = smoothUmap && state.renderedUmapDomain === dom;
      if (sameManifold && typeof C.updateUMAPCohort === 'function') {
        C.updateUMAPCohort(activeCohort, taskCohort.global_umap_bounds);
      } else {
        C.initUMAP(activeCohort, taskCohort.global_umap_bounds);
        state.renderedUmapDomain = dom;
      }
      if (activePred) {
        C.updateUMAPWithPatient(
          activePred.umap_x,
          activePred.umap_y,
          activePred,
          _getActiveTrajectory(),
          state.selectedFup,
          state.showTrajectory,
          (clickedFup) => setSelectedFup(clickedFup)
        );
      }
      const allHDists = _getAllCohortDistributionsForTask(state.selectedTask);
      C.updateHistogramData(activeCohort.risk_distribution, state.selectedTask, allHDists);
      if (activePred) {
        C.updateHistogramWithPatient(activePred.risk_score, activePred.risk_category, activePred.risk_score_interval);
      }
      C.updateClusterProfiles(activeCohort.cluster_profiles);
      if (activePred) {
        C.highlightCluster(activePred.cluster);
      }
    }
  }

  async function setSelectedTask(newTask) {
    if (!newTask || state.selectedTask === newTask) return;
    const prevDom = _getTaskDomain(state.selectedTask);
    const nextDom = _getTaskDomain(newTask);
    state.selectedTask = newTask;
    const reqTask = newTask;
    const reqFup = state.selectedFup;

    const sel1 = document.getElementById('task-select');
    if (sel1 && sel1.value !== newTask) sel1.value = newTask;

    const horizonChanged = _syncHorizonForTask(newTask);
    if (horizonChanged || prevDom !== nextDom) {
      renderHorizonCards();
    }

    try {
      await fetchCohort(reqFup, nextDom);
    } catch (err) {
      console.warn('[AIIDKIT] Cohort load failed when switching task:', err);
    }
    if (state.selectedTask !== reqTask || state.selectedFup !== reqFup) return;

    _updateFupBackgroundStatus();
    applyActiveTaskAndHorizon(prevDom === nextDom);
    await _ensureDomainAndTaskPredictionIfNeeded();
  }

  async function handleAnalyse(events) {
    if (!events?.length) {
      showToast('Please add at least one clinical event.', 'error');
      return;
    }

    state.currentPatientRawEvents = events;
    const { fup: autoFup, maxDay, fupSteps } = calculateAutoFup(events);
    const activeDom = _getTaskDomain(state.selectedTask);
    _syncHorizonForTask(state.selectedTask);

    state.bgFetchToken += 1;
    const currentToken = state.bgFetchToken;

    state.maxFup = autoFup;
    state.patientMaxDay = maxDay;
    state.fupSteps = fupSteps;
    state.selectedFup = autoFup;
    state.predictionsByDomain = { [activeDom]: {} };
    state.trajectoriesByDomain = {};
    state.summaryByFup = {};

    const wasAlreadyLoading = !document.getElementById('loading-overlay')?.classList.contains('hidden');
    if (!wasAlreadyLoading) showLoading('Analysing patient…');

    try {
      const [, result] = await Promise.all([
        fetchCohort(autoFup, activeDom),
        submitPrediction(events, state.selectedHorizon, autoFup, state.selectedTask, autoFup, false),
        fetchRiskSummary(events, autoFup),
      ]);
      if (state.bgFetchToken !== currentToken) {
        return;
      }

      state.predictionsByDomain[activeDom][autoFup] = result;
      state.trajectoriesByDomain[activeDom] = Array.isArray(result.trajectory) ? result.trajectory : [];

      renderHorizonCards();
      renderFupSliderBar();
      showResults();
      applyActiveTaskAndHorizon(false);

      showToast('Analysis ready', 'success', 2600);
      window.scrollTo({ top: 0, behavior: 'smooth' });

      const priorFups = fupSteps.filter(f => f < autoFup).sort((a, b) => b - a);
      if (priorFups.length > 0) {
        _precomputeEarlierFupsInBackground(
          events, activeDom, state.selectedTask, state.selectedHorizon, priorFups, autoFup, currentToken
        );
      }
    } catch (err) {
      showToast(`Analysis failed: ${err.message}`, 'error');
      console.error('[AIIDKIT] Prediction error:', err);
    } finally {
      if (!wasAlreadyLoading) hideLoading();
    }
  }

  // ================================================================
  // THEME MANAGEMENT
  // ================================================================

  function _initTheme() {
    const toggleBtn = document.getElementById('theme-toggle');
    if (!toggleBtn) return;

    const savedTheme = localStorage.getItem('theme');
    const systemPref = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    _setTheme(savedTheme || systemPref || 'light');

    toggleBtn.addEventListener('click', () => {
      const currentTheme = document.documentElement.getAttribute('data-theme');
      _setTheme(currentTheme === 'light' ? 'dark' : 'light');
    });
  }

  function _setTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('theme', theme);

    const toggleBtn = document.getElementById('theme-toggle');
    if (toggleBtn) {
      if (theme === 'light') {
        toggleBtn.innerHTML = `
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>
          <span>Dark theme</span>
        `;
        toggleBtn.setAttribute('title', 'Switch to dark theme');
      } else {
        toggleBtn.innerHTML = `
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line></svg>
          <span>Light theme</span>
        `;
        toggleBtn.setAttribute('title', 'Switch to light theme');
      }
    }

    window.AIIDKIT_CHARTS?.updateThemeColors?.();
    const activePred = getActiveTaskPrediction();
    if (activePred) {
      renderTimeline(activePred.events_with_scores || []);
    }
  }

  // ================================================================
  // EVENT LISTENERS
  // ================================================================

  function _setupListeners() {
    document.getElementById('task-select')?.addEventListener('change', (e) => {
      setSelectedTask(e.target.value);
    });

    const fupSlider = document.getElementById('fup-slider');
    fupSlider?.addEventListener('input', (e) => {
      const idx = parseInt(e.target.value, 10);
      const targetFup = state.fupSteps[idx];
      if (targetFup !== undefined && targetFup !== state.selectedFup) {
        setSelectedFup(targetFup);
      }
    });

    document.getElementById('header-brand')?.addEventListener('click', () => switchAppView('dashboard'));

    // Toggle help tooltips cleanly on click/tap (re-clicking closes them immediately)
    document.addEventListener('click', (ev) => {
      const btn = ev.target.closest?.('.panel-help-btn');
      if (btn) {
        ev.stopPropagation();
        const wasOpen = btn.classList.contains('tooltip-open');
        document.querySelectorAll('.panel-help-btn.tooltip-open').forEach(el => el.classList.remove('tooltip-open'));
        if (!wasOpen) {
          btn.classList.add('tooltip-open');
        } else {
          btn.blur();
        }
        return;
      }
      document.querySelectorAll('.panel-help-btn.tooltip-open').forEach(el => el.classList.remove('tooltip-open'));
    });
    document.addEventListener('keydown', (ev) => {
      if (ev.key === 'Escape') {
        document.querySelectorAll('.panel-help-btn.tooltip-open').forEach(el => el.classList.remove('tooltip-open'));
      }
    });
    document.getElementById('risk-summary-pathogens-toggle')?.addEventListener('click', (ev) => {
      const btn = ev.currentTarget;
      const list = document.getElementById('risk-summary-pathogens');
      if (!list) return;
      const isOpen = list.classList.toggle('open');
      btn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
      const caret = btn.querySelector('.toggle-caret');
      if (caret) caret.textContent = isOpen ? '▴' : '▾';
    });
    document.getElementById('header-new-patient-btn')?.addEventListener('click', () => switchAppView('dashboard'));
    document.getElementById('reset-analysis-btn')?.addEventListener('click', resetAnalysis);

    document.getElementById('sidebar-collapsed-rail')?.addEventListener('click', () => setSidebarCollapsed(false, true));
    document.getElementById('sidebar-collapse-btn')?.addEventListener('click', () => setSidebarCollapsed(true, true));

    document.getElementById('umap-toggle-cluster')?.addEventListener('click', () =>
      window.AIIDKIT_CHARTS?.toggleUMAPColorMode?.('cluster'));
    document.getElementById('umap-toggle-risk')?.addEventListener('click', () =>
      window.AIIDKIT_CHARTS?.toggleUMAPColorMode?.('risk'));
    document.getElementById('umap-toggle-imminence')?.addEventListener('click', () =>
      window.AIIDKIT_CHARTS?.toggleUMAPColorMode?.('imminence'));

    const btnList   = document.getElementById('timeline-toggle-list');
    const btnGraph  = document.getElementById('timeline-toggle-graph');
    const wrapList  = document.getElementById('timeline-list-wrapper');
    const wrapGraph = document.getElementById('timeline-graph-outer');

    btnList?.addEventListener('click', () => {
      btnList.classList.add('active');
      btnGraph?.classList.remove('active');
      wrapList?.classList.remove('hidden');
      wrapGraph?.classList.add('hidden');
    });

    btnGraph?.addEventListener('click', () => {
      btnGraph.classList.add('active');
      btnList?.classList.remove('active');
      wrapGraph?.classList.remove('hidden');
      wrapList?.classList.add('hidden');
      const tlCtx = _getUnifiedTimelineContext();
      if (tlCtx && tlCtx.fullEvents.length) {
        window.AIIDKIT_CHARTS?.drawRiskTimelineGraph?.(
          tlCtx.fullEvents,
          tlCtx.finalFullScore,
          state.selectedTask,
          { cutoffFup: tlCtx.cutoffFup, baselineScore: tlCtx.baselineScore, stageAnchors: tlCtx.stageAnchors }
        );
      }
    });

    document.getElementById('analyze-form-btn')?.addEventListener('click', () =>
      handleAnalyse(window.AIIDKIT_FORM?.getFormEvents?.() || []));

    document.querySelectorAll('.example-btn').forEach(btn => {
      btn.addEventListener('click', async () => {
        const type = btn.dataset.example;
        clearPredictionResults();
        document.getElementById('tab-btn-form')?.click();
        await window.AIIDKIT_FORM?.loadExample?.(type);
      });
    });

    // Ward Dashboard <-> Detailed View switcher
    document.getElementById('view-tab-dashboard')?.addEventListener('click', () => switchAppView('dashboard'));
    document.getElementById('view-tab-detail')?.addEventListener('click', () => switchAppView('detail'));
    document.getElementById('ward-custom-patient-btn')?.addEventListener('click', () => {
      clearPredictionResults();
      window.AIIDKIT_FORM?.clearForm?.();
      switchAppView('detail');
    });
    document.getElementById('ward-search-input')?.addEventListener('input', (ev) => {
      _wardState.query = (ev.target.value || '').trim().toLowerCase();
      renderWardDashboardTable();
    });
    document.getElementById('ward-filter-risk')?.addEventListener('change', (ev) => {
      _wardState.riskFilter = ev.target.value || 'all';
      renderWardDashboardTable();
    });
    document.getElementById('ward-filter-stage')?.addEventListener('change', (ev) => {
      _wardState.stageFilter = ev.target.value || 'all';
      renderWardDashboardTable();
    });
    document.getElementById('ward-filter-sex')?.addEventListener('change', (ev) => {
      _wardState.sexFilter = ev.target.value || 'all';
      renderWardDashboardTable();
    });
    document.getElementById('ward-filter-donor')?.addEventListener('change', (ev) => {
      _wardState.donorFilter = ev.target.value || 'all';
      renderWardDashboardTable();
    });
    document.getElementById('ward-reset-filters-btn')?.addEventListener('click', () => {
      _wardState.query = '';
      _wardState.riskFilter = 'all';
      _wardState.stageFilter = 'all';
      _wardState.sexFilter = 'all';
      _wardState.donorFilter = 'all';
      ['ward-search-input'].forEach(id => { const el = document.getElementById(id); if (el) el.value = ''; });
      ['ward-filter-risk', 'ward-filter-stage', 'ward-filter-sex', 'ward-filter-donor'].forEach(id => {
        const el = document.getElementById(id); if (el) el.value = 'all';
      });
      renderWardDashboardTable();
    });
  }

  // ================================================================
  // WARD / PATIENT DASHBOARD VIEW
  // ================================================================

  const _wardState = {
    view: 'dashboard',
    data: null,
    sortKey: 'id',
    sortDir: 'asc',
    query: '',
    riskFilter: 'all',
    stageFilter: 'all',
    sexFilter: 'all',
    donorFilter: 'all',
  };

  function switchAppView(view) {
    _wardState.view = view === 'detail' ? 'detail' : 'dashboard';
    const dashEl = document.getElementById('ward-dashboard-view');
    const detailEl = document.getElementById('detail-main-view');
    const tabDash = document.getElementById('view-tab-dashboard');
    const tabDetail = document.getElementById('view-tab-detail');
    if (_wardState.view === 'dashboard') {
      dashEl?.classList.remove('hidden');
      detailEl?.classList.add('hidden');
      tabDash?.classList.add('active');
      tabDetail?.classList.remove('active');
      document.getElementById('header-new-patient-btn')?.classList.add('hidden');
      if (!_wardState.data) {
        loadWardDashboard();
      }
    } else {
      dashEl?.classList.add('hidden');
      detailEl?.classList.remove('hidden');
      tabDash?.classList.remove('active');
      tabDetail?.classList.add('active');
    }
  }

  async function loadWardDashboard() {
    const tbody = document.getElementById('ward-table-body');
    try {
      const dashUrl = _URLS.dashboard || 'api/dashboard';
      const data = await _fetch(dashUrl);
      _wardState.data = data;
      renderWardDashboardTable();

      // Silently prefetch the most common cohort FUP stages while the clinician browses the list
      // so clicking the very first patient in a fresh session doesn't wait for a ~480 KB cohort fetch.
      const defaultDom = _getTaskDomain(state.selectedTask);
      const avail = state.config?.available_fups || [];
      const seenFups = [];
      (data.patients || []).forEach(p => {
        const f = p.latest_fup;
        if (avail.includes(f) && !seenFups.includes(f) && seenFups.length < 4) {
          seenFups.push(f);
        }
      });
      if (seenFups.length) {
        (async () => {
          for (const f of seenFups) {
            try { await fetchCohort(f, defaultDom); } catch (_) { /* ignore */ }
          }
        })();
      }
    } catch (err) {
      if (tbody) {
        tbody.innerHTML = `<tr><td colspan="8" class="ward-loading-cell">Could not load patient dashboard: ${_escHtml(err.message)}</td></tr>`;
      }
    }
  }

  function _tierClass(clusterName, score) {
    const c = (clusterName || '').toLowerCase();
    if (c.includes('high') || score >= 0.66) return 'tier-high';
    if (c.includes('low') || score <= 0.33) return 'tier-low';
    return 'tier-med';
  }

  function renderWardDashboardTable() {
    const thead = document.getElementById('ward-table-head');
    const tbody = document.getElementById('ward-table-body');
    if (!thead || !tbody || !_wardState.data) return;

    const cols = _wardState.data.columns || [];
    const arrow = (key) => (_wardState.sortKey === key ? (_wardState.sortDir === 'desc' ? ' ↓' : ' ↑') : '');

    thead.innerHTML = `<tr>
      <th class="sortable" data-sort="id">Patient${arrow('id')}</th>
      <th class="sortable" data-sort="latest_fup">Stage${arrow('latest_fup')}</th>
      ${cols.map(c => `<th class="sortable outcome-col" data-sort="outcome:${_escHtml(c.task)}">${_escHtml(c.label)}${arrow('outcome:' + c.task)}<span class="ward-col-sub">${_escHtml(c.sublabel)}</span></th>`).join('')}
      <th style="text-align:right;">Detail</th>
    </tr>`;

    thead.querySelectorAll('th.sortable').forEach(th => {
      th.addEventListener('click', () => {
        const key = th.dataset.sort;
        if (_wardState.sortKey === key) {
          _wardState.sortDir = _wardState.sortDir === 'desc' ? 'asc' : 'desc';
        } else {
          _wardState.sortKey = key;
          _wardState.sortDir = (key === 'id') ? 'asc' : 'desc';
        }
        renderWardDashboardTable();
      });
    });

    const q = _wardState.query;
    const allRows = _wardState.data.patients || [];
    let rows = allRows.filter(p => {
      if (q) {
        const matchText = (p.id || '').toLowerCase().includes(q)
          || (p.name || '').toLowerCase().includes(q)
          || (p.profile || '').toLowerCase().includes(q)
          || (p.donor_type || '').toLowerCase().includes(q);
        if (!matchText) return false;
      }
      if (_wardState.riskFilter !== 'all') {
        const tier = p.max_score >= 0.66 ? 'high' : (p.max_score <= 0.33 ? 'low' : 'med');
        if (tier !== _wardState.riskFilter) return false;
      }
      if (_wardState.stageFilter !== 'all') {
        const f = p.latest_fup || 0;
        if (_wardState.stageFilter === 'early' && f > 30) return false;
        if (_wardState.stageFilter === 'mid' && (f < 60 || f > 180)) return false;
        if (_wardState.stageFilter === 'late' && f < 210) return false;
      }
      if (_wardState.sexFilter !== 'all' && p.sex !== _wardState.sexFilter) return false;
      if (_wardState.donorFilter !== 'all' && p.donor_type !== _wardState.donorFilter) return false;
      return true;
    });

    const countEl = document.getElementById('ward-count-badge');
    if (countEl) {
      countEl.textContent = rows.length === allRows.length
        ? `${allRows.length} patients`
        : `Showing ${rows.length} of ${allRows.length} patients`;
    }

    const dir = _wardState.sortDir === 'desc' ? -1 : 1;
    rows = rows.slice().sort((a, b) => {
      const sk = _wardState.sortKey;
      if (sk === 'id') return dir * String(a.id).localeCompare(String(b.id), undefined, { numeric: true });
      if (sk === 'latest_fup') return dir * ((a.latest_fup || 0) - (b.latest_fup || 0));
      if (sk.startsWith('outcome:')) {
        const tk = sk.slice('outcome:'.length);
        const va = a.outcomes?.[tk]?.score ?? -1;
        const vb = b.outcomes?.[tk]?.score ?? -1;
        return dir * (va - vb);
      }
      return dir * ((a.max_score || 0) - (b.max_score || 0));
    });

    if (rows.length === 0) {
      tbody.innerHTML = `<tr><td colspan="${cols.length + 3}" class="ward-loading-cell">No patients match the selected filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = rows.map(p => {
      const rowTier = p.max_score >= 0.66 ? 'row-tier-high' : (p.max_score <= 0.33 ? 'row-tier-low' : 'row-tier-med');
      const cells = cols.map(c => {
        const o = p.outcomes?.[c.task];
        if (!o) return '<td class="ward-outcome-cell">—</td>';
        const pct = (o.calibrated_risk * 100).toFixed(1) + '%';
        const score = Math.round(o.score * 100);
        const cls = _tierClass(o.cluster_name, o.score);
        return `<td class="ward-outcome-cell">
          <span class="ward-risk-pill ${cls}" title="${_escHtml(c.label)} (${_escHtml(c.sublabel)}): ${pct} estimated risk · score ${score}/100 (${_escHtml(o.cluster_name)})">
            <span class="pill-pct">${pct}</span>
            <span class="pill-score">(${score})</span>
          </span>
        </td>`;
      }).join('');

      const metaBits = [p.sex ? p.sex[0] : '', p.donor_type, p.cmv_serology ? `CMV ${p.cmv_serology}` : ''].filter(x => x && x !== '—').join(' · ');
      return `<tr class="${rowTier}">
        <td>
          <div class="ward-patient-cell" title="${_escHtml(p.name)} — ${_escHtml(p.profile)}">
            <span class="ward-patient-id">${_escHtml(p.name)}</span>
            <span class="ward-patient-meta">${_escHtml(metaBits)}</span>
            <span class="ward-patient-profile">${_escHtml(p.profile)}</span>
          </div>
        </td>
        <td><span class="ward-stage-badge">Day ${p.latest_fup}</span></td>
        ${cells}
        <td style="text-align:right;"><button type="button" class="ward-inspect-btn" data-patient-id="${_escHtml(p.id)}">Analyse →</button></td>
      </tr>`;
    }).join('');

    tbody.querySelectorAll('button.ward-inspect-btn[data-patient-id]').forEach(btn => {
      btn.addEventListener('click', () => {
        openDashboardPatient(btn.dataset.patientId, null, null);
      });
    });
  }

  async function openDashboardPatient(patientId, focusTask = null, focusHorizon = null) {
    try {
      showLoading(`Analysing ${patientId}…`);
      const tpl = _URLS.dashboardPatientBase || 'api/dashboard/__ID__';
      const url = tpl.replace('__ID__', encodeURIComponent(patientId));
      const detail = await _fetch(url);
      const events = detail.events || [];
      if (!events.length) {
        hideLoading();
        showToast(`No events found for ${patientId}`, 'error');
        return;
      }

      if (focusTask) {
        const sel = document.getElementById('task-select');
        if (sel && Array.from(sel.options).some(o => o.value === focusTask)) {
          sel.value = focusTask;
          state.selectedTask = focusTask;
          _syncHorizonForTask(focusTask);
          if (focusHorizon && _getAvailableHorizons(focusTask).includes(focusHorizon)) {
            state.selectedHorizon = focusHorizon;
          }
          renderHorizonCards();
        }
      }

      document.getElementById('tab-btn-form')?.click();
      state.currentPatientRawEvents = events;
      window.AIIDKIT_FORM?.setEvents?.(events);
      // Stay smoothly on Dashboard while handleAnalyse computes; showResults() switches directly to Detailed View
      await handleAnalyse(events);
    } catch (err) {
      showToast(`Failed to open patient ${patientId}: ${err.message}`, 'error');
    } finally {
      hideLoading();
    }
  }

  // ================================================================
  // INIT
  // ================================================================

  async function init() {
    try {
      _initTheme();
      state.config = await fetchConfig();
      state.selectedTask = state.config.task || 'infection_bacteria';
      state.selectedHorizon = state.config.default_horizon || _getAvailableHorizons(state.selectedTask)[0] || 90;
      _syncHorizonForTask(state.selectedTask);

      if (Array.isArray(state.config.available_tasks) && state.config.available_tasks.length > 0) {
        const sel = document.getElementById('task-select');
        if (sel) {
          const hasGroups = state.config.available_tasks.some(t => t.group);
          if (hasGroups) {
            const groups = [];
            const groupMap = new Map();
            state.config.available_tasks.forEach(t => {
              const g = t.group || 'Other';
              if (!groupMap.has(g)) {
                groupMap.set(g, []);
                groups.push(g);
              }
              groupMap.get(g).push(t);
            });
            sel.innerHTML = groups
              .map(g => `<optgroup label="${_escHtml(g)}">${groupMap.get(g).map(t => `<option value="${_escHtml(t.key)}">${_escHtml(t.label)}</option>`).join('')}</optgroup>`)
              .join('');
          } else {
            sel.innerHTML = state.config.available_tasks
              .map(t => `<option value="${_escHtml(t.key)}">${_escHtml(t.label)}</option>`)
              .join('');
          }
          sel.value = state.selectedTask;
        }
      }

      renderHorizonCards();
      state.selectedFup = state.config.default_fup || 30;
      window.AIIDKIT_FORM?.initForm?.(state.config.vocabulary);

      _setupListeners();
      updateRiskScoreCards(null, null, state.selectedHorizon);

      // Load Patient Dashboard & prefetch default cohort silently in background (non-blocking)
      loadWardDashboard();
      fetchCohort(state.selectedFup, _getTaskDomain(state.selectedTask)).catch(() => {});
    } catch (err) {
      showToast(`Startup error: ${err.message}`, 'error');
      console.error('[AIIDKIT] Init error:', err);
    }
  }

  return {
    init,
    showLoading,
    hideLoading,
    showToast,
    setCurrentPatientRawEvents(events) { state.currentPatientRawEvents = events; },
    getCurrentPatientRawEvents() { return state.currentPatientRawEvents; },
    clearPredictionResults,
    handleAnalyse,
  };
})();
