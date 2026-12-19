/* ==========================================================================
   MTT V6 Studio · 前端单页工作台核心逻辑（Pure Vanilla ES6）
   严格对齐 docs/WEB_API_CONTRACT.md 全部接口与字段
   ========================================================================== */

(() => {
  'use strict';

  const API_PRESETS = {
    openai: {
      base_url: 'https://api.openai.com/v1',
      placeholder: 'https://api.openai.com/v1',
      model: 'gpt-4o-mini',
      api_key_env: 'OPENAI_API_KEY',
    },
    sub2api: {
      base_url: '',
      placeholder: '留空自动读取 SUB2API_BASE_URL 或本机配置',
      model: 'gpt-6.2-sol',
      api_key_env: 'SUB2API_API_KEY',
    },
    deepseek: {
      base_url: 'https://api.deepseek.com/v1',
      placeholder: 'https://api.deepseek.com/v1',
      model: 'deepseek-chat',
      api_key_env: 'DEEPSEEK_API_KEY',
    },
    custom: {
      base_url: '',
      placeholder: '输入兼容 OpenAI 协议的 Base URL',
      model: '',
      api_key_env: 'MTT_API_KEY',
    },
  };

  const TEXT_ONLY_MODEL_PREFIXES = [
    'deepseek-chat',
    'deepseek-reasoner',
    'gpt-3.5',
    'o1-mini',
    'codex-auto-review',
  ];

  const PHASE_LABELS = {
    backswing: '引拍阶段',
    impact: '击球阶段',
    follow_through: '随挥阶段',
  };

  const FEATURE_LABELS = {
    elbow_angle: '肘角',
    knee_angle: '膝角',
    wrist_speed: '腕速',
    center_of_mass_y: '髋高变化',
    center_of_mass_x: '髋部横移',
    shoulder_hip_twist: '肩髋扭转',
    backswing_to_impact_seconds: '引拍时长',
    trunk_lean: '躯干前倾',
    shoulder_tilt: '双肩倾斜',
    stance_width: '步法跨距',
    lateral_excursion: '重心横移',
    ankle_angle: '踝角',
    wrist_angle: '腕角',
  };

  const TREND_METRIC_META = {
    wrist_peak_speed: { label: '腕速峰值', unit: '', tableCol: '腕速峰值' },
    elbow_angle_impact: { label: '击球肘角', unit: '°', tableCol: '击球肘角°' },
    knee_angle_impact: { label: '击球膝角', unit: '°', tableCol: '击球膝角°' },
    shoulder_hip_twist: { label: '肩髋夹角峰值', unit: '°', tableCol: '肩髋夹角峰值°' },
    backswing_to_impact_seconds: { label: '引拍时长', unit: 's', tableCol: '引拍时长 s' },
    trunk_lean: { label: '躯干前倾角', unit: '°', tableCol: '躯干前倾角°' },
  };

  const TABLE_CORNER_SHORT = ['1 左远', '2 右远', '3 右近', '4 左近'];
  const TABLE_CORNER_FULL = ['左远角（左上）', '右远角（右上）', '右近角（右下）', '左近角（左下）'];
  const NET_CORNER_SHORT = ['1 网顶左', '2 网顶右', '3 网底右', '4 网底左'];
  const NET_CORNER_FULL = ['网顶左（远端）', '网顶右（近端）', '网底右（近端）', '网底左（远端）'];

  const state = {
    activeView: 'clip',
    gpu: null,
    userTouchedComputeMode: false,

    // 主视频与参考视频
    video: null, // { video_id, filename, width, height, fps, frame_count, duration_sec, stream_url }
    referenceVideo: null,
    templateMode: 'auto', // auto | forehand | backhand | reference

    // 节选时间轴状态
    trimStart: 0,
    trimEnd: 0,
    isPreviewingRange: false,
    draggingTrim: null, // 'in' | 'out' | 'playhead'

    // 扫描结果与回合勾选
    scanResult: null,
    selectedRallyIds: new Set(),

    // 台网标定与锁人
    previewData: null,
    previewFrameIndex: null,
    previewLoading: false,
    previewRequestSeq: 0,
    selectedPlayerIds: new Set(),
    canvasTool: 'select', // select | table4 | net4 | crop | roi | net
    manualCourtRoi: null, // [x1, y1, x2, y2]
    manualTable: { net_x: null, net_top_y: null, table_y: null },
    tablePolygon: [],
    netPolygon: [],
    cropRect: null,
    cropFocus: false,
    calibrationKeyframes: [],
    activeKeyframeIndex: null,
    drawingSession: null,
    hoverPoint: null,
    remarkBackup: null,
    lastEditedPolygon: null,
    suppressNextSvgClick: false,

    // 配置选项
    computeMode: 'hybrid',
    preset: 'doubles_training',
    apiProvider: 'openai',
    apiVisionCapableOverride: null,
    apiVisionSupported: true,
    apiProbe: null,
    apiProbeTimer: null,
    apiProbeSeq: 0,

    // 异步任务轮询与灵动岛定时器
    activeJobId: null,
    activeJobKind: null,
    jobLaunching: false,
    sourceLoading: false,
    jobLaunchSeq: 0,
    jobLaunchController: null,
    jobLaunchAbortReason: null,
    jobPollTimer: null,
    gpuPollTimer: null,
    islandCollapseTimer: null,
    jobResetTimer: null,

    // 报告与复盘状态
    report: null,
    reportJobId: null,
    activePlayerIndex: 0,
    selectedStrokeNumber: null,
    strokeLoopEnabled: false,
    strokeLoopRange: null, // [start, end]
    loopRafId: null,
    trendMetric: 'wrist_peak_speed',
    trendChartMode: 'line',
  };

  // DOM 缓存
  const $ = (id) => document.getElementById(id);
  const dom = {};

  function bindDom() {
    const ids = [
      'dynamicIsland', 'islandMain', 'islandGpuText', 'islandIdleStatus',
      'islandJobCompact', 'islandStageShort', 'islandPercentBig', 'islandDrawer',
      'islandProgressPanel', 'islandStageName', 'islandStageMsg', 'islandEtaText',
      'islandCancelBtn', 'islandProgressBar', 'islandProgressFill',
      'islandFrameCounter', 'islandFpsReadout', 'islandElapsedReadout',
      'islandErrorPanel', 'islandErrorTitle', 'islandErrorDismissBtn', 'islandErrorDetail',
      'telRecommended', 'telMemory', 'telEncDec', 'telPowerTemp',
      'viewSwitcher', 'reviewReadyDot', 'toastStack',

      'uploadDropzone', 'videoFileInput', 'uploadDropLabel', 'uploadPctBadge',
      'localPathInput', 'openLocalBtn', 'runDemoBtn',
      'templateModeGroup', 'refVideoBar', 'refVideoFileInput',
      'refLocalPathInput', 'openRefLocalBtn', 'refVideoStatus',

      'viewportStage', 'sourceVideo', 'calibrationSvg', 'viewportEmpty',
      'viewportHudTop', 'hudFilename', 'hudResolution', 'hudFps', 'hudFrames',
      'hudDuration', 'viewportModeHint',
      'detectPreviewBtn', 'apiCalibrateBtn',
      'btnRemarkTable', 'btnClearTable', 'btnRemarkNet', 'btnClearNet',
      'btnRedetectPlayers', 'btnCropTool', 'btnClearCrop',
      'clearManualCalBtn', 'cropPresets', 'cropFocusToggle', 'undoCalibrationPointBtn',
      'saveKeyframeBtn', 'autoKeyframesBtn', 'calibrationKeyframeRail',
      'playerLockPills', 'calibrationMetaText',

      'btnStepBackSec', 'btnStepBackFrame', 'btnPlayToggle', 'iconPlay', 'iconPause',
      'btnStepFwdFrame', 'btnStepFwdSec', 'currentTimecode', 'totalTimecode',
      'currentFrameBadge', 'sourceRateGroup',
      'trimRuler', 'trimTrack', 'trimMaskLeft', 'trimMaskRight', 'trimSelection',
      'trimHandleIn', 'trimHandleOut', 'trimPlayhead',
      'scanStripWrap', 'scanStrip',
      'btnSetIn', 'btnSetOut', 'btnPreviewRange', 'btnPreviewRangeLabel',
      'btnResetRange', 'inputStartTc', 'inputEndTc', 'trimDurationBadge',
      'btnQuickScan', 'scanResultsDrawer', 'scanStatSummary', 'btnJumpRecFrame',
      'btnSelectAllRallies', 'scanWarnings', 'rallyList',

      'gpuModeHint', 'computeModeGroup', 'presetGroup',
      'selectSkipMode', 'selectExportMode', 'selectTargetPlayers', 'inputMaxPlayers',
      'chkPrimaryOnly', 'chkDetectCuts', 'chkTrackBall', 'chkEnableReid',
      'inputBatchSize', 'selectEncoder', 'inputPoseImgsz', 'inputPoseConf',
      'inputBallImgsz', 'inputBallConf', 'chkUseFp16', 'chkUsePipeline',
      'chkRefinePose', 'chkSmoothLandmarks', 'chkBallRoiZoom',
      'apiDrawer', 'apiProviderGroup', 'inputApiBaseUrl', 'inputApiModel', 'inputApiKeyEnv',
      'inputApiKey', 'btnApiProbe', 'btnApiVerifyVision', 'apiProbeStatus', 'apiProbeDot',
      'apiProbeText', 'apiLocalConfigChip', 'apiModelsRow', 'selectApiModels',
      'apiVisionBanner', 'apiVisionIcon', 'apiVisionTitle', 'apiVisionDesc',
      'apiVisionFeatures', 'rowApiCal', 'apiCalHint', 'apiRefinerHint',
      'chkApiCal', 'chkApiRefiner', 'chkApiCoach',
      'inlineJobProgress', 'inlineJobStage', 'inlineJobPct', 'inlineJobFill',
      'inlineJobMsg', 'inlineCancelBtn',
      'inlineJobError', 'inlineErrorTitle', 'inlineErrorDismissBtn', 'inlineErrorDetail',
      'btnStartAnalyze', 'btnStartAnalyzeText',

      'reviewEmptyState', 'reviewWorkspace', 'reviewRunDemoBtn',
      'reviewPlayerTabs', 'filterScene', 'filterRally', 'filterTech',
      'reviewOverviewStrip', 'reviewVideo', 'reviewLoopIndicator', 'reviewLoopRangeText',
      'revStepBackFrame', 'revPlayToggle', 'revIconPlay', 'revIconPause',
      'revStepFwdFrame', 'reviewTimecode', 'reviewRateGroup', 'chkStrokeLoop',
      'coachFocusCard', 'coachFocusTitle', 'coachFocusBody',
      'strokeRailCount', 'strokeTimelineRail',

      'tacticsEmptyState', 'tacticsWorkspace', 'tacticsPlayerTabs', 'artifactDownloads',
      'techTotalBadge', 'svgTechChart', 'techTableWrap',
      'trendMetricSelect', 'trendChartMode', 'svgTrendChart', 'trendTooltip',
      'ballSpinSummary', 'ballRateBadge', 'svgBallChart', 'ballDiagKpis',
      'perfTotalBadge', 'perfSpecGrid', 'svgTimingChart',
      'metricRowCountBadge', 'fullMetricsHead', 'fullMetricsBody',
    ];
    for (const id of ids) {
      dom[id] = $(id);
    }
  }

  // ========================================================================
  // 通用工具函数
  // ========================================================================

  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function clamp(val, min, max) {
    return Math.min(max, Math.max(min, val));
  }

  function normalizeCropRectUi(rect) {
    if (!Array.isArray(rect) || rect.length !== 4 || !state.video) return null;
    const width = Number(state.video.width) || 0;
    const height = Number(state.video.height) || 0;
    let x1 = clamp(Math.round(Number(rect[0]) || 0), 0, width);
    let y1 = clamp(Math.round(Number(rect[1]) || 0), 0, height);
    let x2 = clamp(Math.round(Number(rect[2]) || 0), 0, width);
    let y2 = clamp(Math.round(Number(rect[3]) || 0), 0, height);
    if (x2 < x1) [x1, x2] = [x2, x1];
    if (y2 < y1) [y1, y2] = [y2, y1];
    if (x2 - x1 < 64 || y2 - y1 < 64) return null;
    if ((x2 - x1) % 2) {
      if (x2 < width) x2 += 1;
      else if (x1 > 0) x1 -= 1;
      else x2 -= 1;
    }
    if ((y2 - y1) % 2) {
      if (y2 < height) y2 += 1;
      else if (y1 > 0) y1 -= 1;
      else y2 -= 1;
    }
    return [clamp(x1, 0, width), clamp(y1, 0, height), clamp(x2, 0, width), clamp(y2, 0, height)];
  }

  function formatTimecode(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const totalMs = Math.round(sec * 1000);
    const ms = totalMs % 1000;
    const totalSec = Math.floor(totalMs / 1000);
    const s = totalSec % 60;
    const m = Math.floor(totalSec / 60);
    const mm = String(m).padStart(2, '0');
    const ss = String(s).padStart(2, '0');
    const mmm = String(ms).padStart(3, '0');
    return `${mm}:${ss}.${mmm}`;
  }

  function formatShortTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }

  function parseTimecode(raw) {
    if (typeof raw !== 'string') return NaN;
    const s = raw.trim();
    if (!s) return NaN;
    if (/^\d+(\.\d+)?$/.test(s)) {
      return parseFloat(s);
    }
    const parts = s.split(':');
    if (parts.length === 2) {
      const m = parseFloat(parts[0]);
      const sec = parseFloat(parts[1]);
      if (Number.isFinite(m) && Number.isFinite(sec)) return m * 60 + sec;
    } else if (parts.length === 3) {
      const h = parseFloat(parts[0]);
      const m = parseFloat(parts[1]);
      const sec = parseFloat(parts[2]);
      if (Number.isFinite(h) && Number.isFinite(m) && Number.isFinite(sec)) {
        return h * 3600 + m * 60 + sec;
      }
    }
    return NaN;
  }

  function shortenGpuName(name) {
    if (!name) return 'GPU';
    return name
      .replace(/^NVIDIA\s+/i, '')
      .replace(/^GeForce\s+/i, '')
      .replace(/\s+Laptop\s+GPU$/i, '')
      .replace(/\s+GPU$/i, '')
      .trim();
  }

  function showToast(message, kind = 'info', duration = 3600) {
    const el = document.createElement('div');
    el.className = 'toast';
    el.dataset.kind = kind;
    el.innerHTML = `<span class="toast-dot"></span><span>${escapeHtml(message)}</span>`;
    dom.toastStack.appendChild(el);
    window.setTimeout(() => {
      el.style.opacity = '0';
      el.style.transform = 'translateY(-4px)';
      el.style.transition = 'opacity 0.2s ease, transform 0.2s ease';
      window.setTimeout(() => el.remove(), 220);
    }, duration);
  }

  function formatErrorDetail(raw) {
    if (raw === null || raw === undefined) return '';
    if (typeof raw === 'string') return raw.trim();
    if (raw instanceof Error) return (raw.message || String(raw)).trim();
    if (Array.isArray(raw)) {
      return raw
        .map((item) => {
          if (item && typeof item === 'object' && item.msg) {
            const loc = Array.isArray(item.loc) ? item.loc.join('.') : '';
            return loc ? `${loc}: ${item.msg}` : String(item.msg);
          }
          return typeof item === 'string' ? item : JSON.stringify(item);
        })
        .filter(Boolean)
        .join('\n')
        .trim();
    }
    if (typeof raw === 'object') {
      const candidate = raw.detail ?? raw.error ?? raw.message;
      if (candidate !== undefined && candidate !== raw) {
        return formatErrorDetail(candidate);
      }
      try {
        return JSON.stringify(raw, null, 2);
      } catch {
        return String(raw);
      }
    }
    return String(raw).trim();
  }

  async function apiJson(url, options = {}) {
    const { headers: optHeaders, ...restOptions } = options;
    const res = await fetch(url, {
      ...restOptions,
      headers: { 'Content-Type': 'application/json', ...(optHeaders || {}) },
    });
    const rawText = await res.text();
    let payload = null;
    let parseFailed = false;
    if (rawText && rawText.trim()) {
      try {
        payload = JSON.parse(rawText);
      } catch {
        payload = null;
        parseFailed = true;
      }
    }
    if (!res.ok) {
      const structuredMsg = payload && formatErrorDetail(payload.detail ?? payload.error ?? payload.message);
      const rawSnippet = rawText ? rawText.trim().slice(0, 1600) : '';
      let msg = structuredMsg;
      if (!msg) {
        msg = rawSnippet ? `HTTP ${res.status}: ${rawSnippet}` : `请求失败 (HTTP ${res.status})`;
      }
      const err = new Error(msg);
      err.httpStatus = res.status;
      throw err;
    }
    if (parseFailed) {
      const err = new Error(`响应格式异常 (HTTP ${res.status}): ${rawText.trim().slice(0, 800)}`);
      err.httpStatus = res.status;
      err.isParseError = true;
      throw err;
    }
    return payload;
  }

  // ========================================================================
  // 视图切换与顶部灵动岛（Dynamic Island）
  // ========================================================================

  function switchView(viewName) {
    state.activeView = viewName;
    dom.viewSwitcher.querySelectorAll('.seg-btn').forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    ['clip', 'review', 'tactics'].forEach((v) => {
      const el = $(`view-${v}`);
      if (el) el.classList.toggle('active', v === viewName);
    });

    if (viewName === 'clip') {
      requestAnimationFrame(syncSvgOverlayBounds);
    } else if (viewName === 'tactics' && state.report) {
      renderTacticsView();
    }
  }

  function setIslandExpanded(expanded) {
    const isExp = Boolean(expanded);
    dom.dynamicIsland.dataset.expanded = isExp ? 'true' : 'false';
    if (dom.islandMain) {
      dom.islandMain.setAttribute('aria-expanded', isExp ? 'true' : 'false');
    }
    if (dom.islandDrawer) {
      dom.islandDrawer.inert = !isExp;
    }
  }

  function clearIslandTimers() {
    if (state.islandCollapseTimer) {
      clearTimeout(state.islandCollapseTimer);
      state.islandCollapseTimer = null;
    }
    if (state.jobResetTimer) {
      clearTimeout(state.jobResetTimer);
      state.jobResetTimer = null;
    }
  }

  function hideJobErrorPanels() {
    dom.islandErrorPanel.hidden = true;
    dom.inlineJobError.hidden = true;
  }

  function dismissJobError(e) {
    if (e) e.stopPropagation();
    clearIslandTimers();
    hideJobErrorPanels();
    if (!state.activeJobId && dom.dynamicIsland.dataset.state === 'error') {
      dom.dynamicIsland.dataset.state = 'idle';
      dom.islandIdleStatus.hidden = false;
      dom.islandIdleStatus.textContent = '就绪';
      setIslandExpanded(false);
    }
  }

  async function pollGpuTelemetry() {
    try {
      const data = await apiJson('/api/system/gpu');
      state.gpu = data;
      renderGpuTelemetry(data);
    } catch {
      dom.islandGpuText.textContent = '遥测离线';
    }
  }

  function renderGpuTelemetry(data) {
    const g = data && data.gpu ? data.gpu : null;
    const rec = data && data.recommended_mode ? data.recommended_mode : 'cpu';

    if (!state.userTouchedComputeMode && ['hybrid', 'gpu', 'cpu', 'api'].includes(rec)) {
      setComputeMode(rec, false);
    }
    dom.gpuModeHint.textContent = data && data.cuda_available
      ? `推荐 ${rec} · NVENC ${data.nvenc_available ? '可用' : '不可用'}`
      : '未检测到 CUDA · 推荐 cpu';

    if (g && g.available) {
      const shortName = shortenGpuName(g.name);
      const util = g.gpu_util != null ? `${Math.round(g.gpu_util)}%` : '--';
      const enc = g.encoder_util != null ? `NVENC ${Math.round(g.encoder_util)}%` : 'NVENC --';
      const pwr = g.power_w != null ? `${Math.round(g.power_w)}W` : '--W';
      const temp = g.temperature_c != null ? `${Math.round(g.temperature_c)}°C` : '--°C';
      dom.islandGpuText.textContent = `${shortName} · ${util} · ${enc} · ${pwr} · ${temp}`;

      const memUsed = g.memory_used_mb != null ? (g.memory_used_mb / 1024).toFixed(1) : '--';
      const memTotal = g.memory_total_mb != null ? (g.memory_total_mb / 1024).toFixed(1) : '--';
      dom.telRecommended.textContent = rec.toUpperCase();
      dom.telMemory.textContent = `${memUsed} / ${memTotal} GB`;
      dom.telEncDec.textContent = `${Math.round(g.encoder_util || 0)}% / ${Math.round(g.decoder_util || 0)}%`;
      dom.telPowerTemp.textContent = `${pwr} / ${temp}`;
    } else {
      dom.islandGpuText.textContent = 'CPU Mode';
      dom.telRecommended.textContent = rec.toUpperCase();
      dom.telMemory.textContent = '无独立显存';
      dom.telEncDec.textContent = data && data.ffmpeg_available ? 'FFmpeg 可用' : 'OpenCV';
      dom.telPowerTemp.textContent = 'CPU 运行';
    }
  }

  function scheduleGpuPoll() {
    if (state.gpuPollTimer) clearInterval(state.gpuPollTimer);
    const interval = state.activeJobId ? 1200 : 2800;
    state.gpuPollTimer = setInterval(pollGpuTelemetry, interval);
  }

  function updateJobProgressUI(job) {
    clearIslandTimers();
    hideJobErrorPanels();

    const p = (job && job.progress) || {};
    const pct = clamp(Number(p.percent) || 0, 0, 100);
    const pctStr = `${pct.toFixed(1)}%`;
    const stage = p.stage || '正在处理';
    const msg = p.message || '执行管线中...';
    const cur = Number(p.current) || 0;
    const tot = Number(p.total) || 0;
    const fps = Number(p.fps) || 0;
    const eta = p.eta_sec;
    const elapsed = Number(job.elapsed_sec) || 0;

    // 灵动岛展开态更新
    dom.dynamicIsland.dataset.state = 'running';
    setIslandExpanded(true);
    dom.islandIdleStatus.hidden = true;
    dom.islandJobCompact.hidden = false;
    dom.islandProgressPanel.hidden = false;

    dom.islandStageShort.textContent = stage;
    dom.islandPercentBig.textContent = pctStr;
    dom.islandStageName.textContent = stage;
    dom.islandStageMsg.textContent = msg;
    dom.islandEtaText.textContent = Number.isFinite(eta) && eta >= 0 ? `ETA ${eta.toFixed(1)}s` : 'ETA 计算中';
    dom.islandProgressBar.setAttribute('aria-valuenow', String(pct.toFixed(1)));
    dom.islandProgressFill.style.width = `${pct}%`;
    dom.islandFrameCounter.textContent = tot > 0 ? `${cur} / ${tot} 帧` : `${cur} 帧`;
    dom.islandFpsReadout.textContent = fps > 0 ? `${fps.toFixed(1)} FPS` : '-- FPS';
    dom.islandElapsedReadout.textContent = `已用 ${elapsed.toFixed(1)}s`;

    // 右侧吸底内联进度条更新
    dom.inlineJobProgress.hidden = false;
    dom.inlineJobStage.textContent = stage;
    dom.inlineJobPct.textContent = pctStr;
    dom.inlineJobFill.style.width = `${pct}%`;
    dom.inlineJobMsg.textContent = Number.isFinite(eta) && eta >= 0
      ? `${msg} · ETA ${eta.toFixed(1)}s`
      : msg;
    dom.btnStartAnalyzeText.textContent = `正在处理 ${pctStr}`;
  }

  function resetJobProgressUI(finalState = 'idle', idleText = '就绪', errorDetail = '', failedStage = '') {
    clearIslandTimers();
    dom.dynamicIsland.dataset.state = finalState;
    dom.islandIdleStatus.hidden = false;
    dom.islandIdleStatus.textContent = idleText;
    dom.islandJobCompact.hidden = true;
    dom.islandProgressPanel.hidden = true;
    dom.inlineJobProgress.hidden = true;
    dom.btnStartAnalyzeText.textContent = '开始生成分析';
    updateActionButtonsState();

    if (finalState === 'error') {
      const baseTitle = idleText && idleText !== '任务失败' ? idleText : '任务执行失败';
      const cleanStage = typeof failedStage === 'string' ? failedStage.trim() : '';
      const fullTitle = cleanStage && !baseTitle.includes(cleanStage)
        ? `${baseTitle} · ${cleanStage}`
        : baseTitle;
      const detailText = formatErrorDetail(errorDetail) || '未知错误，请检查服务端日志或输入参数。';

      dom.islandErrorTitle.textContent = fullTitle;
      dom.islandErrorDetail.textContent = detailText;
      dom.islandErrorPanel.hidden = false;

      dom.inlineErrorTitle.textContent = fullTitle;
      dom.inlineErrorDetail.textContent = detailText;
      dom.inlineJobError.hidden = false;

      setIslandExpanded(true);
    } else {
      hideJobErrorPanels();
      state.islandCollapseTimer = window.setTimeout(() => {
        state.islandCollapseTimer = null;
        if (!state.activeJobId && dom.dynamicIsland.dataset.state !== 'error') {
          setIslandExpanded(false);
        }
      }, 900);
    }
  }

  // ========================================================================
  // 视频载入（上传带进度 / 本机零拷贝直开 / 参考视频）
  // ========================================================================

  function uploadVideoFile(file, role = null) {
    return new Promise((resolve, reject) => {
      const formData = new FormData();
      formData.append('file', file);
      if (role) formData.append('role', role);

      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/videos/upload', true);

      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && !role) {
          const pct = Math.round((ev.loaded / ev.total) * 100);
          dom.uploadPctBadge.hidden = false;
          dom.uploadPctBadge.textContent = `${pct}%`;
          dom.uploadDropLabel.textContent = `正在上传 ${file.name}`;
        }
      };

      xhr.onload = () => {
        if (!role) {
          dom.uploadPctBadge.hidden = true;
          dom.uploadDropLabel.textContent = '拖入或选择本地视频 MP4';
        }
        let body = null;
        try { body = JSON.parse(xhr.responseText); } catch { body = null; }
        if (xhr.status >= 200 && xhr.status < 300 && body) {
          resolve(body);
        } else {
          reject(new Error((body && (body.detail || body.error)) || `上传失败 (${xhr.status})`));
        }
      };

      xhr.onerror = () => {
        if (!role) {
          dom.uploadPctBadge.hidden = true;
          dom.uploadDropLabel.textContent = '拖入或选择本地视频 MP4';
        }
        reject(new Error('网络异常，上传视频失败'));
      };

      xhr.send(formData);
    });
  }

  async function openLocalVideo(pathStr) {
    const clean = (pathStr || '').trim().replace(/^"(.*)"$/, '$1');
    if (!clean) throw new Error('请输入有效的本机视频路径');
    return apiJson('/api/videos/open-local', {
      method: 'POST',
      body: JSON.stringify({ path: clean }),
    });
  }

  function invalidateActiveOrLaunchingJob(reason = 'video_switch') {
    state.jobLaunchSeq += 1;
    if (state.jobLaunchController) {
      state.jobLaunchAbortReason = reason;
      try {
        state.jobLaunchController.abort();
      } catch {
        // ignore abort error
      }
      state.jobLaunchController = null;
    }
    state.jobLaunching = false;
    if (state.jobPollTimer) {
      clearTimeout(state.jobPollTimer);
      state.jobPollTimer = null;
    }
    if (state.activeJobId) {
      const staleJobId = state.activeJobId;
      state.activeJobId = null;
      state.activeJobKind = null;
      fetch(`/api/jobs/${encodeURIComponent(staleJobId)}/cancel`, { method: 'POST' }).catch(() => {});
      scheduleGpuPoll();
    }
  }

  function loadPrimaryVideo(meta) {
    invalidatePendingPreview();
    invalidateActiveOrLaunchingJob('video_switch');
    state.video = meta;
    state.trimStart = 0;
    state.trimEnd = Number(meta.duration_sec) || 0;
    state.isPreviewingRange = false;
    state.scanResult = null;
    state.selectedRallyIds.clear();
    state.previewData = null;
    state.previewFrameIndex = null;
    state.previewLoading = false;
    state.selectedPlayerIds.clear();
    state.manualCourtRoi = null;
    state.manualTable = { net_x: null, net_top_y: null, table_y: null };
    state.tablePolygon = [];
    state.netPolygon = [];
    state.cropRect = null;
    state.cropFocus = false;
    state.calibrationKeyframes = [];
    state.activeKeyframeIndex = null;
    state.drawingSession = null;
    state.hoverPoint = null;
    state.remarkBackup = null;
    state.lastEditedPolygon = null;
    state.suppressNextSvgClick = false;

    // 绑定 Range 视频流
    dom.sourceVideo.src = meta.stream_url;
    dom.sourceVideo.load();
    dom.viewportEmpty.hidden = true;
    dom.viewportHudTop.hidden = false;

    dom.hudFilename.textContent = meta.filename || meta.video_id;
    dom.hudResolution.textContent = `${meta.width}x${meta.height}`;
    dom.hudFps.textContent = `${Number(meta.fps).toFixed(2)} FPS`;
    dom.hudFrames.textContent = `${meta.frame_count} 帧`;
    dom.hudDuration.textContent = formatTimecode(meta.duration_sec);
    dom.totalTimecode.textContent = formatTimecode(meta.duration_sec);

    // 标尺刻度
    const dur = Number(meta.duration_sec) || 0;
    dom.trimRuler.innerHTML = [0, 0.25, 0.5, 0.75, 1]
      .map((ratio) => `<span>${formatShortTime(dur * ratio)}</span>`)
      .join('');

    // 重置扫描与标定区
    dom.scanStripWrap.hidden = true;
    dom.scanResultsDrawer.hidden = true;
    dom.scanStrip.innerHTML = '';
    dom.rallyList.innerHTML = '';
    dom.playerLockPills.innerHTML = '';
    dom.cropFocusToggle.checked = false;
    dom.cropPresets.hidden = true;
    dom.viewportStage.classList.remove('crop-focus');
    renderKeyframes();
    dom.calibrationMetaText.textContent = '已载入原片，可点击「自动识别当前帧」或单独标定台网';
    clearIslandTimers();
    hideJobErrorPanels();
    dom.dynamicIsland.dataset.state = 'idle';
    dom.islandIdleStatus.hidden = false;
    dom.islandJobCompact.hidden = true;
    dom.islandProgressPanel.hidden = true;
    dom.inlineJobProgress.hidden = true;
    dom.btnStartAnalyzeText.textContent = '开始生成分析';
    setIslandExpanded(false);
    dom.islandIdleStatus.textContent = `${meta.filename || '已载入'} · ${Number(meta.fps).toFixed(0)} FPS`;

    setCanvasTool('select');
    updateActionButtonsState();
    updateTrimUI();
    showToast(`已载入原片：${meta.filename}`, 'success');
  }

  function updateActionButtonsState() {
    const hasVideo = Boolean(state.video);
    const busy = Boolean(state.activeJobId || state.jobLaunching);
    const previewBusy = busy || state.previewLoading || state.sourceLoading;

    const videoControls = [
      dom.detectPreviewBtn, dom.apiCalibrateBtn, dom.btnRedetectPlayers,
      dom.btnRemarkTable, dom.btnRemarkNet, dom.btnCropTool,
      dom.saveKeyframeBtn, dom.autoKeyframesBtn,
      dom.btnStepBackSec, dom.btnStepBackFrame, dom.btnPlayToggle,
      dom.btnStepFwdFrame, dom.btnStepFwdSec,
      dom.btnSetIn, dom.btnSetOut, dom.btnPreviewRange, dom.btnResetRange,
      dom.inputStartTc, dom.inputEndTc, dom.btnQuickScan,
    ];
    videoControls.forEach((el) => {
      if (!el) return;
      const isAsyncTrigger = (
        el === dom.btnQuickScan ||
        el === dom.detectPreviewBtn ||
        el === dom.apiCalibrateBtn ||
        el === dom.btnRedetectPlayers
      );
      const isCalMutator = (
        el === dom.btnRemarkTable ||
        el === dom.btnRemarkNet ||
        el === dom.btnCropTool
      );
      el.disabled = !hasVideo || (isAsyncTrigger && previewBusy) || (isCalMutator && state.previewLoading);
    });

    const court = state.previewData && state.previewData.court ? state.previewData.court : null;
    const hasTableData = (
      state.tablePolygon.length > 0 ||
      Boolean(state.manualCourtRoi) ||
      Boolean(court && (
        (Array.isArray(court.table_polygon) && court.table_polygon.length >= 3) ||
        (Array.isArray(court.table_bbox) && court.table_bbox.length === 4)
      ))
    );
    const hasNetData = (
      state.netPolygon.length > 0 ||
      state.manualTable.net_x != null ||
      Boolean(court && (
        (Array.isArray(court.net_polygon) && court.net_polygon.length >= 3) ||
        (Array.isArray(court.net_line) && court.net_line.length === 2) ||
        court.net_x != null
      ))
    );
    const hasCropData = Boolean(state.cropRect);
    const canUndoPoint = (
      (state.canvasTool === 'table4' && state.tablePolygon.length > 0) ||
      (state.canvasTool === 'net4' && state.netPolygon.length > 0) ||
      (state.canvasTool === 'select' && (state.tablePolygon.length > 0 || state.netPolygon.length > 0))
    );

    if (dom.btnClearTable) dom.btnClearTable.disabled = !hasVideo || state.previewLoading || !hasTableData;
    if (dom.btnClearNet) dom.btnClearNet.disabled = !hasVideo || state.previewLoading || !hasNetData;
    if (dom.btnClearCrop) dom.btnClearCrop.disabled = !hasVideo || state.previewLoading || !hasCropData;
    if (dom.undoCalibrationPointBtn) dom.undoCalibrationPointBtn.disabled = !hasVideo || state.previewLoading || !canUndoPoint;
    if (dom.clearManualCalBtn) dom.clearManualCalBtn.disabled = !hasVideo || state.previewLoading || !(hasTableData || hasNetData || hasCropData);

    // 无多模态能力时强制禁用画布上的「API 标定当前帧」按钮，杜绝误触报错
    if (dom.apiCalibrateBtn) {
      if (!state.apiVisionSupported) {
        dom.apiCalibrateBtn.disabled = true;
        dom.apiCalibrateBtn.title = '当前所选模型仅支持纯文本，无法进行看图标定；请切换支持多模态视觉的模型';
      } else {
        dom.apiCalibrateBtn.title = '使用当前多模态视觉模型自动标定球桌、球网与球员';
      }
    }

    const sourceInputs = [
      dom.videoFileInput, dom.localPathInput, dom.openLocalBtn,
      dom.refVideoFileInput, dom.refLocalPathInput, dom.openRefLocalBtn,
    ];
    sourceInputs.forEach((el) => {
      if (el) el.disabled = busy;
    });
    if (dom.uploadDropzone) {
      dom.uploadDropzone.style.pointerEvents = busy ? 'none' : '';
      dom.uploadDropzone.style.opacity = busy ? '0.45' : '';
    }

    const launchBlocked = busy || state.sourceLoading;
    dom.btnStartAnalyze.disabled = !hasVideo || launchBlocked;
    dom.runDemoBtn.disabled = launchBlocked;
    if (dom.reviewRunDemoBtn) dom.reviewRunDemoBtn.disabled = launchBlocked;
  }

  // ========================================================================
  // 原片播放器控制 & 双游标节选时间轴（Trim Timeline）
  // ========================================================================

  function getCurrentSourceFrame() {
    if (!state.video) return 0;
    const fps = Number(state.video.fps) || 30;
    const maxF = Math.max(0, (Number(state.video.frame_count) || 1) - 1);
    return clamp(Math.round((dom.sourceVideo.currentTime || 0) * fps), 0, maxF);
  }

  function seekSourceTo(sec) {
    if (!state.video) return;
    const dur = Number(state.video.duration_sec) || dom.sourceVideo.duration || 0;
    const clamped = clamp(sec, 0, dur);
    dom.sourceVideo.currentTime = clamped;
    updatePlayheadUI(clamped);
  }

  function updatePlayheadUI(currentSec) {
    if (!state.video) return;
    const dur = Number(state.video.duration_sec) || dom.sourceVideo.duration || 1;
    const t = clamp(currentSec, 0, dur);
    const pct = dur > 0 ? (t / dur) * 100 : 0;
    dom.trimPlayhead.style.left = `${pct}%`;
    dom.currentTimecode.textContent = formatTimecode(t);
    const fps = Number(state.video.fps) || 30;
    dom.currentFrameBadge.textContent = `F ${Math.round(t * fps)}`;
  }

  function updateTrimUI() {
    const dur = state.video ? (Number(state.video.duration_sec) || 0) : 0;
    const startPct = dur > 0 ? clamp((state.trimStart / dur) * 100, 0, 100) : 0;
    const endPct = dur > 0 ? clamp((state.trimEnd / dur) * 100, 0, 100) : 100;

    dom.trimMaskLeft.style.width = `${startPct}%`;
    dom.trimMaskRight.style.width = `${100 - endPct}%`;
    dom.trimSelection.style.left = `${startPct}%`;
    dom.trimSelection.style.width = `${Math.max(0, endPct - startPct)}%`;

    dom.trimHandleIn.style.left = `${startPct}%`;
    dom.trimHandleOut.style.left = `${endPct}%`;

    if (document.activeElement !== dom.inputStartTc) {
      dom.inputStartTc.value = formatTimecode(state.trimStart);
    }
    if (document.activeElement !== dom.inputEndTc) {
      dom.inputEndTc.value = formatTimecode(state.trimEnd);
    }
    const span = Math.max(0, state.trimEnd - state.trimStart);
    dom.trimDurationBadge.textContent = `选区 ${span.toFixed(2)}s`;
  }

  function setTrimRange(newStart, newEnd, seekTarget = null) {
    if (!state.video) return;
    const dur = Number(state.video.duration_sec) || 0;
    const minGap = Math.min(0.1, dur / 2);
    let s = clamp(newStart, 0, Math.max(0, dur - minGap));
    let e = clamp(newEnd, minGap, dur);
    if (e - s < minGap) {
      if (seekTarget === 'in') s = Math.max(0, e - minGap);
      else e = Math.min(dur, s + minGap);
    }
    state.trimStart = s;
    state.trimEnd = e;
    updateTrimUI();
    if (seekTarget === 'in') seekSourceTo(s);
    else if (seekTarget === 'out') seekSourceTo(e);
  }

  function stopRangePreview() {
    if (!state.isPreviewingRange) return;
    state.isPreviewingRange = false;
    dom.btnPreviewRangeLabel.textContent = '试播选区';
    dom.btnPreviewRange.classList.remove('btn-ghost-accent');
    dom.btnPreviewRange.classList.add('btn-secondary');
  }

  function toggleRangePreview() {
    if (!state.video) return;
    if (state.isPreviewingRange) {
      dom.sourceVideo.pause();
      stopRangePreview();
      return;
    }
    state.isPreviewingRange = true;
    dom.btnPreviewRangeLabel.textContent = '停止试播';
    dom.btnPreviewRange.classList.remove('btn-secondary');
    dom.btnPreviewRange.classList.add('btn-ghost-accent');
    seekSourceTo(state.trimStart);
    dom.sourceVideo.play().catch(() => stopRangePreview());
  }

  function bindTimelineInteractions() {
    const clientXToTime = (clientX) => {
      if (!state.video) return 0;
      const rect = dom.trimTrack.getBoundingClientRect();
      const ratio = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
      return ratio * (Number(state.video.duration_sec) || 0);
    };

    const startDrag = (kind, ev) => {
      if (!state.video) return;
      ev.preventDefault();
      stopRangePreview();
      state.draggingTrim = kind;
      if (dom.trimTrack.setPointerCapture) {
        try { dom.trimTrack.setPointerCapture(ev.pointerId); } catch {}
      }
      applyDrag(ev.clientX);
    };

    const applyDrag = (clientX) => {
      if (!state.draggingTrim || !state.video) return;
      const t = clientXToTime(clientX);
      if (state.draggingTrim === 'in') {
        setTrimRange(Math.min(t, state.trimEnd - 0.1), state.trimEnd, 'in');
      } else if (state.draggingTrim === 'out') {
        setTrimRange(state.trimStart, Math.max(t, state.trimStart + 0.1), 'out');
      } else if (state.draggingTrim === 'playhead') {
        seekSourceTo(t);
      }
    };

    dom.trimHandleIn.addEventListener('pointerdown', (e) => {
      e.stopPropagation();
      startDrag('in', e);
    });
    dom.trimHandleOut.addEventListener('pointerdown', (e) => {
      e.stopPropagation();
      startDrag('out', e);
    });
    dom.trimTrack.addEventListener('pointerdown', (e) => {
      startDrag('playhead', e);
    });

    dom.trimTrack.addEventListener('pointermove', (e) => {
      if (!state.draggingTrim) return;
      applyDrag(e.clientX);
    });

    const endDrag = () => { state.draggingTrim = null; };
    dom.trimTrack.addEventListener('pointerup', endDrag);
    dom.trimTrack.addEventListener('pointercancel', endDrag);

    // 双向同步输入框
    dom.inputStartTc.addEventListener('change', () => {
      const t = parseTimecode(dom.inputStartTc.value);
      if (Number.isFinite(t)) {
        setTrimRange(t, state.trimEnd, 'in');
      } else {
        updateTrimUI();
      }
    });
    dom.inputEndTc.addEventListener('change', () => {
      const t = parseTimecode(dom.inputEndTc.value);
      if (Number.isFinite(t)) {
        setTrimRange(state.trimStart, t, 'out');
      } else {
        updateTrimUI();
      }
    });

    // 快捷按钮
    dom.btnSetIn.addEventListener('click', () => {
      if (!state.video) return;
      const t = dom.sourceVideo.currentTime || 0;
      const newEnd = t >= state.trimEnd - 0.1 ? Number(state.video.duration_sec) : state.trimEnd;
      setTrimRange(t, newEnd);
    });
    dom.btnSetOut.addEventListener('click', () => {
      if (!state.video) return;
      const t = dom.sourceVideo.currentTime || 0;
      const newStart = t <= state.trimStart + 0.1 ? 0 : state.trimStart;
      setTrimRange(newStart, t);
    });
    dom.btnPreviewRange.addEventListener('click', toggleRangePreview);
    dom.btnResetRange.addEventListener('click', () => {
      if (!state.video) return;
      stopRangePreview();
      setTrimRange(0, Number(state.video.duration_sec) || 0);
    });

    // 播放控制
    dom.btnPlayToggle.addEventListener('click', () => {
      if (!state.video) return;
      if (dom.sourceVideo.paused) dom.sourceVideo.play().catch(() => {});
      else {
        stopRangePreview();
        dom.sourceVideo.pause();
      }
    });
    dom.btnStepBackSec.addEventListener('click', () => {
      stopRangePreview();
      seekSourceTo((dom.sourceVideo.currentTime || 0) - 1.0);
    });
    dom.btnStepFwdSec.addEventListener('click', () => {
      stopRangePreview();
      seekSourceTo((dom.sourceVideo.currentTime || 0) + 1.0);
    });
    dom.btnStepBackFrame.addEventListener('click', () => {
      if (!state.video) return;
      stopRangePreview();
      dom.sourceVideo.pause();
      seekSourceTo((dom.sourceVideo.currentTime || 0) - 1 / (Number(state.video.fps) || 30));
    });
    dom.btnStepFwdFrame.addEventListener('click', () => {
      if (!state.video) return;
      stopRangePreview();
      dom.sourceVideo.pause();
      seekSourceTo((dom.sourceVideo.currentTime || 0) + 1 / (Number(state.video.fps) || 30));
    });

    dom.sourceRateGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.mini-seg');
      if (!btn) return;
      const rate = parseFloat(btn.dataset.rate) || 1;
      dom.sourceVideo.playbackRate = rate;
      dom.sourceRateGroup.querySelectorAll('.mini-seg').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
    });

    dom.sourceVideo.addEventListener('play', () => {
      dom.iconPlay.hidden = true;
      dom.iconPause.hidden = false;
    });
    dom.sourceVideo.addEventListener('pause', () => {
      dom.iconPlay.hidden = false;
      dom.iconPause.hidden = true;
    });
    dom.sourceVideo.addEventListener('timeupdate', () => {
      const t = dom.sourceVideo.currentTime || 0;
      updatePlayheadUI(t);
      if (state.isPreviewingRange && t >= state.trimEnd) {
        dom.sourceVideo.pause();
        dom.sourceVideo.currentTime = state.trimEnd;
        stopRangePreview();
      }
    });
    dom.sourceVideo.addEventListener('loadedmetadata', () => {
      syncSvgOverlayBounds();
      updatePlayheadUI(dom.sourceVideo.currentTime || 0);
    });

    // 键盘快捷键（仅在视图 01 且焦点不在输入控件或按钮时生效）
    document.addEventListener('keydown', (e) => {
      if (state.activeView !== 'clip' || !state.video) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const activeEl = document.activeElement;
      const tag = (activeEl && activeEl.tagName) || '';
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) return;
      const onInteractiveBtn = tag === 'BUTTON' || Boolean(activeEl && activeEl.closest('button, [role="button"]'));

      if (e.code === 'Escape' && state.canvasTool !== 'select') {
        e.preventDefault();
        cancelActiveCalibrationTool();
        return;
      }
      if (e.code === 'Backspace' && (state.canvasTool === 'table4' || state.canvasTool === 'net4')) {
        e.preventDefault();
        undoLastCalibrationPoint();
        return;
      }

      if (e.code === 'Space') {
        if (onInteractiveBtn) return;
        e.preventDefault();
        dom.btnPlayToggle.click();
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        dom.btnStepBackFrame.click();
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        dom.btnStepFwdFrame.click();
      } else if (e.key === 'i' || e.key === 'I') {
        e.preventDefault();
        dom.btnSetIn.click();
      } else if (e.key === 'o' || e.key === 'O') {
        e.preventDefault();
        dom.btnSetOut.click();
      }
    });
  }

  // ========================================================================
  // 画布 SVG 交互标定层（像素级贴合原片 + 点选锁人 + 框选球台 + 标球网）
  // ========================================================================

  function syncSvgOverlayBounds() {
    const svg = dom.calibrationSvg;
    const stage = dom.viewportStage;
    const vid = dom.sourceVideo;
    if (!state.video || !stage) {
      svg.style.display = 'none';
      return;
    }

    const vw = Number(state.video.width) || vid.videoWidth || 1920;
    const vh = Number(state.video.height) || vid.videoHeight || 1080;
    const stageRect = stage.getBoundingClientRect();
    if (stageRect.width <= 0 || stageRect.height <= 0) return;

    const videoAspect = vw / vh;
    const stageAspect = stageRect.width / stageRect.height;

    let renderW, renderH, renderLeft, renderTop;
    if (videoAspect > stageAspect) {
      renderW = stageRect.width;
      renderH = renderW / videoAspect;
      renderLeft = 0;
      renderTop = (stageRect.height - renderH) / 2;
    } else {
      renderH = stageRect.height;
      renderW = renderH * videoAspect;
      renderTop = 0;
      renderLeft = (stageRect.width - renderW) / 2;
    }

    svg.style.display = 'block';
    svg.style.left = `${renderLeft}px`;
    svg.style.top = `${renderTop}px`;
    svg.style.width = `${renderW}px`;
    svg.style.height = `${renderH}px`;
    svg.setAttribute('viewBox', `0 0 ${vw} ${vh}`);
  }

  function clientToVideoCoords(clientX, clientY) {
    const rect = dom.calibrationSvg.getBoundingClientRect();
    const vw = Number(state.video.width) || 1920;
    const vh = Number(state.video.height) || 1080;
    const x = clamp(((clientX - rect.left) / Math.max(1, rect.width)) * vw, 0, vw);
    const y = clamp(((clientY - rect.top) / Math.max(1, rect.height)) * vh, 0, vh);
    return [x, y];
  }

  function updateModeHint() {
    const tool = state.canvasTool;
    dom.viewportModeHint.dataset.mode = tool;

    if (tool === 'roi') {
      dom.viewportModeHint.hidden = false;
      dom.viewportModeHint.textContent = '框选球台模式：在画面上按住拖拽框出球台区域 (court_roi)';
    } else if (tool === 'net') {
      dom.viewportModeHint.hidden = false;
      dom.viewportModeHint.textContent = '标定球网模式：点击设定网顶，或从网顶竖直拖到台面同步标定网高与台面';
    } else if (tool === 'table4') {
      dom.viewportModeHint.hidden = false;
      const idx = Math.min(3, state.tablePolygon.length);
      dom.viewportModeHint.textContent = `重标球桌：第 ${idx + 1}/4 点 · ${TABLE_CORNER_FULL[idx]}（按住拖动微调 · 右键 / Backspace 撤销 · Esc 退出）`;
    } else if (tool === 'net4') {
      dom.viewportModeHint.hidden = false;
      const idx = Math.min(3, state.netPolygon.length);
      dom.viewportModeHint.textContent = `重标球网：第 ${idx + 1}/4 点 · ${NET_CORNER_FULL[idx]}（按住拖动微调 · 右键 / Backspace 撤销 · Esc 退出）`;
    } else if (tool === 'crop') {
      dom.viewportModeHint.hidden = false;
      dom.viewportModeHint.textContent = '裁剪画布：拖出范围，可拖拽四角手柄或框内移动（Esc 退出）';
    } else {
      dom.viewportModeHint.hidden = true;
    }
  }

  function setCanvasTool(tool) {
    state.canvasTool = tool;
    if (tool !== 'table4' && tool !== 'net4') {
      state.hoverPoint = null;
    }
    [dom.btnRemarkTable, dom.btnRemarkNet, dom.btnCropTool].forEach((btn) => {
      if (!btn) return;
      btn.classList.toggle('active', btn.dataset.tool === tool);
    });

    dom.calibrationSvg.classList.toggle('interactive', tool !== 'select');
    dom.calibrationSvg.classList.toggle('mode-table4', tool === 'table4');
    dom.calibrationSvg.classList.toggle('mode-net4', tool === 'net4');
    dom.calibrationSvg.classList.toggle('mode-roi', tool === 'roi');
    dom.calibrationSvg.classList.toggle('mode-net', tool === 'net');
    dom.calibrationSvg.classList.toggle('mode-crop', tool === 'crop');
    dom.cropPresets.hidden = tool !== 'crop';

    updateModeHint();
    updateActionButtonsState();
    renderCalibrationSvg();
  }

  function renderCalibrationSvg(options = {}) {
    const { skipBounds = false, skipMeta = false } = options;
    const svg = dom.calibrationSvg;
    if (!state.video) {
      svg.innerHTML = '';
      return;
    }
    if (!skipBounds) {
      syncSvgOverlayBounds();
    }
    const vw = Number(state.video.width) || 1920;
    const vh = Number(state.video.height) || 1080;
    const scaleFactor = Math.max(1, vw / 960);
    const sw = (2.0 * scaleFactor).toFixed(2);
    const fontSize = Math.round(13 * scaleFactor);
    const padX = Math.round(8 * scaleFactor);
    const badgeH = Math.round(22 * scaleFactor);

    const parts = [];

    const tableDraft = state.drawingSession && state.drawingSession.kind === 'table4'
      ? state.drawingSession.points
      : null;
    const netDraft = state.drawingSession && state.drawingSession.kind === 'net4'
      ? state.drawingSession.points
      : null;
    const tablePts = tableDraft || state.tablePolygon;
    const netPts = netDraft || state.netPolygon;
    const hasEditableTable = tablePts.length > 0 || state.canvasTool === 'table4';
    const hasEditableNet = netPts.length > 0 || state.canvasTool === 'net4';

    // 1. 裁剪画布遮罩与辅助线（四角手柄置顶绘制于第 5 层）
    const activeCropRect = state.drawingSession && state.drawingSession.kind === 'crop'
      ? state.drawingSession.rect
      : state.cropRect;
    if (activeCropRect) {
      const [cx1, cy1, cx2, cy2] = activeCropRect;
      const rw = Math.max(1, cx2 - cx1);
      const rh = Math.max(1, cy2 - cy1);
      const cropPct = Math.round((1 - (rw * rh) / Math.max(1, vw * vh)) * 100);
      const rectFill = state.canvasTool === 'crop' ? 'rgba(245,158,11,0.01)' : 'none';
      parts.push(`<path class="crop-shade" d="M0 0H${vw}V${vh}H0Z M${cx1} ${cy1}H${cx2}V${cy2}H${cx1}Z" fill="rgba(3,7,18,0.56)" fill-rule="evenodd" />`);
      parts.push(`<rect class="crop-rect" x="${cx1}" y="${cy1}" width="${rw}" height="${rh}" fill="${rectFill}" stroke="#F59E0B" stroke-width="${(2.4 * scaleFactor).toFixed(2)}" />`);
      for (let i = 1; i < 3; i += 1) {
        parts.push(`<line x1="${cx1 + rw * i / 3}" y1="${cy1}" x2="${cx1 + rw * i / 3}" y2="${cy2}" stroke="rgba(253,230,138,0.38)" stroke-width="${scaleFactor}" />`);
        parts.push(`<line x1="${cx1}" y1="${cy1 + rh * i / 3}" x2="${cx2}" y2="${cy1 + rh * i / 3}" stroke="rgba(253,230,138,0.38)" stroke-width="${scaleFactor}" />`);
      }
      parts.push(`<rect x="${cx1}" y="${Math.max(0, cy1 - badgeH)}" width="${Math.round(220 * scaleFactor)}" height="${badgeH}" rx="${4 * scaleFactor}" fill="rgba(6,8,11,0.92)" stroke="#F59E0B" stroke-width="${scaleFactor}" />`);
      parts.push(`<text x="${cx1 + padX}" y="${Math.max(badgeH * 0.72, cy1 - badgeH * 0.28)}" fill="#FDE68A" font-size="${fontSize}" font-family="JetBrains Mono, Consolas, monospace">${Math.floor(rw / 2) * 2} × ${Math.floor(rh / 2) * 2} · 裁去 ${cropPct}%</text>`);
    }

    // 2. 识别到的球台与球网兜底展示（已有四点可编辑多边形或正在重标时绝不重复绘制，杜绝双线重影）
    const court = state.previewData && state.previewData.court ? state.previewData.court : null;
    if (court) {
      if (!hasEditableTable) {
        if (Array.isArray(court.table_polygon) && court.table_polygon.length >= 3) {
          const pts = court.table_polygon.map((p) => `${Number(p[0]).toFixed(1)},${Number(p[1]).toFixed(1)}`).join(' ');
          parts.push(`<polygon points="${pts}" fill="rgba(16,185,129,0.12)" stroke="#10B981" stroke-width="${sw}" />`);
        } else if (Array.isArray(court.table_bbox) && court.table_bbox.length === 4) {
          const [x1, y1, x2, y2] = court.table_bbox;
          parts.push(`<rect x="${x1}" y="${y1}" width="${Math.max(1, x2 - x1)}" height="${Math.max(1, y2 - y1)}" fill="rgba(16,185,129,0.12)" stroke="#10B981" stroke-width="${sw}" stroke-dasharray="${8 * scaleFactor},${5 * scaleFactor}" />`);
        }
      }

      if (!hasEditableNet) {
        if (Array.isArray(court.net_polygon) && court.net_polygon.length >= 3) {
          const pts = court.net_polygon.map((p) => `${Number(p[0]).toFixed(1)},${Number(p[1]).toFixed(1)}`).join(' ');
          parts.push(`<polygon points="${pts}" fill="rgba(34,211,238,0.16)" stroke="#22D3EE" stroke-width="${sw}" />`);
        } else if (Array.isArray(court.net_line) && court.net_line.length === 2) {
          const [[nx1, ny1], [nx2, ny2]] = court.net_line;
          parts.push(`<line x1="${nx1}" y1="${ny1}" x2="${nx2}" y2="${ny2}" stroke="#22D3EE" stroke-width="${(2.6 * scaleFactor).toFixed(2)}" />`);
          parts.push(`<circle cx="${nx1}" cy="${ny1}" r="${4.5 * scaleFactor}" fill="#22D3EE" />`);
        } else if (court.net_x != null) {
          const nyTop = court.net_top_y != null ? court.net_top_y : (court.table_y != null ? court.table_y - vh * 0.08 : vh * 0.45);
          const nyBot = court.table_y != null ? court.table_y : nyTop + vh * 0.12;
          parts.push(`<line x1="${court.net_x}" y1="${nyTop}" x2="${court.net_x}" y2="${nyBot}" stroke="#22D3EE" stroke-width="${(2.6 * scaleFactor).toFixed(2)}" />`);
        }
      }
    }

    // 3. 可拖拽有序四点球台与球网多边形主体（手柄绘制于球员框之上，确保角点随时可拖）
    const drawPolygonShape = (points, color, fill) => {
      if (!Array.isArray(points) || points.length < 2) return;
      const pts = points.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
      if (points.length >= 4) {
        parts.push(`<polygon points="${pts}" fill="${fill}" stroke="${color}" stroke-width="${(2.6 * scaleFactor).toFixed(2)}" />`);
      } else if (points.length === 3) {
        parts.push(`<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="${(2.6 * scaleFactor).toFixed(2)}" stroke-linecap="round" stroke-linejoin="round" />`);
      } else {
        parts.push(`<line x1="${points[0][0]}" y1="${points[0][1]}" x2="${points[1][0]}" y2="${points[1][1]}" stroke="${color}" stroke-width="${(2.6 * scaleFactor).toFixed(2)}" stroke-linecap="round" />`);
      }
    };
    drawPolygonShape(tablePts, '#10B981', 'rgba(16,185,129,0.18)');
    drawPolygonShape(netPts, '#22D3EE', 'rgba(34,211,238,0.20)');

    // 兼容旧版手动球台 ROI 与旧版单线球网
    const activeRoi = state.drawingSession && state.drawingSession.kind === 'roi'
      ? state.drawingSession.rect
      : state.manualCourtRoi;
    if (activeRoi) {
      const [x1, y1, x2, y2] = activeRoi;
      const w = Math.max(1, x2 - x1);
      const h = Math.max(1, y2 - y1);
      parts.push(`<rect x="${x1}" y="${y1}" width="${w}" height="${h}" fill="rgba(245,158,11,0.12)" stroke="#F59E0B" stroke-width="${(2.4 * scaleFactor).toFixed(2)}" stroke-dasharray="${8 * scaleFactor},${5 * scaleFactor}" />`);
      parts.push(`<rect x="${x1}" y="${Math.max(0, y1 - badgeH)}" width="${Math.round(132 * scaleFactor)}" height="${badgeH}" rx="${4 * scaleFactor}" fill="rgba(6,8,11,0.88)" stroke="#F59E0B" stroke-width="${1 * scaleFactor}" />`);
      parts.push(`<text x="${x1 + padX}" y="${Math.max(badgeH * 0.72, y1 - badgeH * 0.28)}" fill="#FCD34D" font-size="${fontSize}" font-family="JetBrains Mono, Consolas, monospace">手动球台 ROI</text>`);
    }

    const legacyNetDraft = state.drawingSession && state.drawingSession.kind === 'net'
      ? state.drawingSession.table
      : state.manualTable;
    if (legacyNetDraft && legacyNetDraft.net_x != null) {
      const nx = legacyNetDraft.net_x;
      const nyTop = legacyNetDraft.net_top_y != null ? legacyNetDraft.net_top_y : vh * 0.48;
      const nyBot = legacyNetDraft.table_y != null ? legacyNetDraft.table_y : Math.min(vh, nyTop + vh * 0.14);
      parts.push(`<line x1="${nx}" y1="${nyTop}" x2="${nx}" y2="${nyBot}" stroke="#F59E0B" stroke-width="${(3 * scaleFactor).toFixed(2)}" />`);
      parts.push(`<circle cx="${nx}" cy="${nyTop}" r="${5.5 * scaleFactor}" fill="#F59E0B" stroke="#06080B" stroke-width="${1.5 * scaleFactor}" />`);
      if (legacyNetDraft.table_y != null) {
        parts.push(`<line x1="${Math.max(0, nx - 60 * scaleFactor)}" y1="${nyBot}" x2="${Math.min(vw, nx + 60 * scaleFactor)}" y2="${nyBot}" stroke="#F59E0B" stroke-width="${(1.8 * scaleFactor).toFixed(2)}" stroke-dasharray="${5 * scaleFactor},${4 * scaleFactor}" />`);
      }
    }

    // 4. 候选球员框与编号胶囊（支持直接点击切换锁定）
    const players = state.previewData && Array.isArray(state.previewData.players) ? state.previewData.players : [];
    players.forEach((p) => {
      if (!Array.isArray(p.bbox) || p.bbox.length < 4) return;
      const [x1, y1, x2, y2] = p.bbox;
      const locked = state.selectedPlayerIds.has(p.player_id);
      const strokeColor = locked ? '#34D399' : '#94A3B8';
      const fillColor = locked ? 'rgba(16,185,129,0.13)' : 'rgba(148,163,184,0.06)';
      const handText = p.handedness === 'left' ? '左手' : (p.handedness === 'right' ? '右手' : '惯用手未知');
      const clothText = p.clothing_locked ? ' · 衣着已锁' : '';
      const labelText = `#${p.player_id} ${handText}${clothText}`;
      const labelW = Math.round((labelText.length * 10.5 + 18) * scaleFactor);
      const labelY = Math.max(2, y1 - badgeH - 4 * scaleFactor);

      parts.push(`
        <g class="svg-player-group" data-player-id="${p.player_id}">
          <rect class="svg-player-rect" x="${x1}" y="${y1}" width="${Math.max(1, x2 - x1)}" height="${Math.max(1, y2 - y1)}"
            rx="${4 * scaleFactor}" fill="${fillColor}" stroke="${strokeColor}" stroke-width="${(locked ? 2.6 : 1.8) * scaleFactor}" />
          <rect x="${x1}" y="${labelY}" width="${labelW}" height="${badgeH}" rx="${badgeH / 2}"
            fill="${locked ? 'rgba(6,78,59,0.92)' : 'rgba(15,23,42,0.88)'}" stroke="${strokeColor}" stroke-width="${1.2 * scaleFactor}" />
          <text x="${x1 + padX}" y="${labelY + badgeH * 0.7}" fill="${locked ? '#ECFDF5' : '#CBD5E1'}"
            font-size="${fontSize}" font-weight="600">${escapeHtml(labelText)}</text>
        </g>
      `);
    });

    // 5. 顶层可拖拽角点手柄（球桌 4 点 + 球网 4 点 + 裁剪四角）
    if (activeCropRect) {
      const [cx1, cy1, cx2, cy2] = activeCropRect;
      [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]].forEach((p, i) => {
        parts.push(`<circle class="crop-handle" data-crop-handle="${i}" cx="${p[0]}" cy="${p[1]}" r="${7.5 * scaleFactor}" fill="#F59E0B" stroke="#071014" stroke-width="${1.6 * scaleFactor}" />`);
      });
    }

    const drawPolygonHandles = (points, color, name) => {
      if (!Array.isArray(points) || points.length === 0) return;
      points.forEach((p, i) => {
        parts.push(`
          <g class="manual-point-handle" data-polygon="${name}" data-index="${i}">
            <circle cx="${p[0]}" cy="${p[1]}" r="${13 * scaleFactor}" fill="transparent" />
            <circle class="handle-vis" cx="${p[0]}" cy="${p[1]}" r="${7.5 * scaleFactor}" fill="${color}" stroke="#071014" stroke-width="${1.6 * scaleFactor}" />
            <text x="${p[0]}" y="${p[1] + fontSize * 0.34}" text-anchor="middle" fill="#071014" font-size="${Math.round(11.5 * scaleFactor)}" font-weight="700" pointer-events="none">${i + 1}</text>
          </g>
        `);
      });
    };
    drawPolygonHandles(tablePts, '#10B981', 'table');
    drawPolygonHandles(netPts, '#22D3EE', 'net');

    // 6. 四点连续点选实时橡皮筋预览虚线、半透明预览面与跟随序号徽章
    if (state.canvasTool === 'table4' || state.canvasTool === 'net4') {
      const isTable = state.canvasTool === 'table4';
      const strokeCol = isTable ? '#34D399' : '#67E8F9';
      const previewFill = isTable ? 'rgba(16,185,129,0.14)' : 'rgba(34,211,238,0.16)';
      const lightFill = isTable ? 'rgba(16,185,129,0.08)' : 'rgba(34,211,238,0.09)';
      const shortLabels = isTable ? TABLE_CORNER_SHORT : NET_CORNER_SHORT;
      const currentPts = isTable ? tablePts : netPts;
      const isPlacingNow = Boolean(state.drawingSession && state.drawingSession.kind === state.canvasTool);

      const drawCursorBadge = (anchorX, anchorY, text) => {
        const bW = Math.round((text.length * 10.5 + 18) * scaleFactor);
        const bH = Math.round(22 * scaleFactor);
        let bx = anchorX + 14 * scaleFactor;
        let by = anchorY - bH - 8 * scaleFactor;
        if (bx + bW > vw - 6 * scaleFactor) bx = anchorX - bW - 14 * scaleFactor;
        if (by < 6 * scaleFactor) by = anchorY + 14 * scaleFactor;
        bx = clamp(bx, 4 * scaleFactor, Math.max(4 * scaleFactor, vw - bW - 4 * scaleFactor));
        by = clamp(by, 4 * scaleFactor, Math.max(4 * scaleFactor, vh - bH - 4 * scaleFactor));
        return `
          <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bW}" height="${bH}" rx="${bH / 2}"
            fill="rgba(6,8,11,0.92)" stroke="${strokeCol}" stroke-width="${(1.3 * scaleFactor).toFixed(2)}" />
          <text x="${(bx + bW / 2).toFixed(1)}" y="${(by + bH * 0.69).toFixed(1)}" text-anchor="middle"
            fill="${strokeCol}" font-size="${Math.round(12 * scaleFactor)}" font-weight="600"
            font-family="JetBrains Mono, Consolas, sans-serif">${escapeHtml(text)}</text>
        `;
      };

      const rbParts = [];
      if (!isPlacingNow && state.hoverPoint && currentPts.length < 4) {
        const [hx, hy] = state.hoverPoint;
        const n = currentPts.length;
        const dash = `${7 * scaleFactor},${5 * scaleFactor}`;

        if (n === 3) {
          const quadPts = [...currentPts, [hx, hy]].map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
          rbParts.push(`<polygon points="${quadPts}" fill="${previewFill}" stroke="none" />`);
          rbParts.push(`<line x1="${currentPts[2][0].toFixed(1)}" y1="${currentPts[2][1].toFixed(1)}" x2="${hx.toFixed(1)}" y2="${hy.toFixed(1)}" stroke="${strokeCol}" stroke-width="${(2.2 * scaleFactor).toFixed(2)}" stroke-dasharray="${dash}" />`);
          rbParts.push(`<line x1="${hx.toFixed(1)}" y1="${hy.toFixed(1)}" x2="${currentPts[0][0].toFixed(1)}" y2="${currentPts[0][1].toFixed(1)}" stroke="${strokeCol}" stroke-width="${(2.0 * scaleFactor).toFixed(2)}" stroke-dasharray="${dash}" stroke-opacity="0.82" />`);
        } else if (n === 2) {
          const triPts = [...currentPts, [hx, hy]].map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
          rbParts.push(`<polygon points="${triPts}" fill="${lightFill}" stroke="none" />`);
          rbParts.push(`<line x1="${currentPts[1][0].toFixed(1)}" y1="${currentPts[1][1].toFixed(1)}" x2="${hx.toFixed(1)}" y2="${hy.toFixed(1)}" stroke="${strokeCol}" stroke-width="${(2.2 * scaleFactor).toFixed(2)}" stroke-dasharray="${dash}" />`);
          rbParts.push(`<line x1="${hx.toFixed(1)}" y1="${hy.toFixed(1)}" x2="${currentPts[0][0].toFixed(1)}" y2="${currentPts[0][1].toFixed(1)}" stroke="${strokeCol}" stroke-width="${(1.5 * scaleFactor).toFixed(2)}" stroke-dasharray="${dash}" stroke-opacity="0.42" />`);
        } else if (n === 1) {
          rbParts.push(`<line x1="${currentPts[0][0].toFixed(1)}" y1="${currentPts[0][1].toFixed(1)}" x2="${hx.toFixed(1)}" y2="${hy.toFixed(1)}" stroke="${strokeCol}" stroke-width="${(2.2 * scaleFactor).toFixed(2)}" stroke-dasharray="${dash}" />`);
        }

        // 光标落点准星环
        rbParts.push(`<circle cx="${hx.toFixed(1)}" cy="${hy.toFixed(1)}" r="${6.2 * scaleFactor}" fill="rgba(6,8,11,0.52)" stroke="${strokeCol}" stroke-width="${(1.8 * scaleFactor).toFixed(2)}" />`);
        rbParts.push(`<circle cx="${hx.toFixed(1)}" cy="${hy.toFixed(1)}" r="${2.0 * scaleFactor}" fill="${strokeCol}" />`);
        rbParts.push(drawCursorBadge(hx, hy, shortLabels[n]));
      } else if (isPlacingNow && currentPts.length >= 1) {
        const idx = Math.min(3, currentPts.length - 1);
        const [px, py] = currentPts[idx];
        rbParts.push(drawCursorBadge(px, py, shortLabels[idx]));
      }

      if (rbParts.length) {
        parts.push(`<g class="cal-rubber-band">${rbParts.join('')}</g>`);
      }
    }

    svg.innerHTML = parts.join('');
    if (!skipMeta) {
      renderCalibrationMeta();
      updateCropFocusVisual();
    }
  }

  function renderCalibrationMeta() {
    const players = state.previewData && Array.isArray(state.previewData.players) ? state.previewData.players : [];
    dom.playerLockPills.innerHTML = players.map((p) => {
      const locked = state.selectedPlayerIds.has(p.player_id);
      const hand = p.handedness === 'left' ? '左手' : (p.handedness === 'right' ? '右手' : '');
      return `<button type="button" class="player-chip ${locked ? 'locked' : ''}" data-pid="${p.player_id}">
        <span class="dot ${locked ? 'dot-emerald' : 'dot-slate'}"></span>
        <span class="mono">#${p.player_id}</span>
        <span>${hand}${p.clothing_locked ? ' · 衣着锁' : ''}</span>
      </button>`;
    }).join('');

    const info = [];
    if (state.previewData && state.previewData.court) {
      const c = state.previewData.court;
      const conf = c.confidence != null ? `${Math.round(c.confidence * 100)}%` : '--';
      info.push(`${c.source_label || c.source || '已识别'} (${conf})`);
    }
    if (state.tablePolygon.length > 0) {
      info.push(`球桌 ${state.tablePolygon.length}/4`);
    }
    if (state.netPolygon.length > 0) {
      info.push(`球网 ${state.netPolygon.length}/4`);
    }
    if (state.manualCourtRoi) {
      info.push(`手动ROI [${state.manualCourtRoi.map((v) => Math.round(v)).join(',')}]`);
    }
    if (state.manualTable.net_x != null) {
      const nx = Math.round(state.manualTable.net_x);
      const ny = state.manualTable.net_top_y != null ? Math.round(state.manualTable.net_top_y) : '--';
      info.push(`手动球网 x=${nx} y=${ny}`);
    }
    if (state.cropRect) {
      info.push(`裁剪 ${Math.round(state.cropRect[2] - state.cropRect[0])}×${Math.round(state.cropRect[3] - state.cropRect[1])}`);
    }
    if (state.previewFrameIndex != null) {
      info.push(`锚定帧 F${state.previewFrameIndex}`);
    }
    if ((state.tablePolygon.length === 4 || state.netPolygon.length === 4) && state.canvasTool === 'select') {
      info.push('可直接拖拽角点微调');
    }
    dom.calibrationMetaText.textContent = info.length ? info.join(' · ') : '尚未执行台网识别';
  }

  function togglePlayerLock(pid) {
    invalidatePendingPreview();
    if (state.selectedPlayerIds.has(pid)) {
      state.selectedPlayerIds.delete(pid);
    } else {
      state.selectedPlayerIds.add(pid);
    }
    renderCalibrationSvg();
  }

  function captureCalibrationKeyframe(timeSec = null, source = 'manual') {
    if (!state.video) return;
    const time = timeSec == null ? Number((dom.sourceVideo.currentTime || 0).toFixed(3)) : Number(timeSec.toFixed(3));
    const frame = Math.round(time * (Number(state.video.fps) || 30));
    const item = {
      frame_index: frame,
      time_sec: time,
      scene_id: findSceneIdForFrame(frame),
      source,
      table_polygon: state.tablePolygon.length === 4 ? state.tablePolygon.map((p) => p.slice()) : [],
      net_polygon: state.netPolygon.length === 4 ? state.netPolygon.map((p) => p.slice()) : [],
      selected_player_ids: Array.from(state.selectedPlayerIds).sort((a, b) => a - b),
      player_boxes: {},
      handedness: {},
    };
    (state.previewData && Array.isArray(state.previewData.players) ? state.previewData.players : []).forEach((p) => {
      if (p.player_id == null) return;
      if (Array.isArray(p.bbox)) item.player_boxes[p.player_id] = p.bbox.slice();
      if (p.handedness) item.handedness[p.player_id] = p.handedness;
    });
    const same = state.calibrationKeyframes.findIndex((k) => Math.abs(k.time_sec - time) < 0.02);
    if (same >= 0) state.calibrationKeyframes[same] = item;
    else state.calibrationKeyframes.push(item);
    state.calibrationKeyframes.sort((a, b) => a.time_sec - b.time_sec);
    state.activeKeyframeIndex = state.calibrationKeyframes.findIndex((k) => k === item);
    renderKeyframes();
    showToast(`已保存第 ${state.activeKeyframeIndex + 1} 个标定关键帧`, 'success');
  }

  function restoreCalibrationKeyframe(index) {
    const item = state.calibrationKeyframes[index];
    if (!item) return;
    invalidatePendingPreview();
    state.remarkBackup = null;
    state.drawingSession = null;
    state.hoverPoint = null;
    state.activeKeyframeIndex = index;
    state.tablePolygon = Array.isArray(item.table_polygon) ? item.table_polygon.map((p) => p.slice()) : [];
    state.netPolygon = Array.isArray(item.net_polygon) ? item.net_polygon.map((p) => p.slice()) : [];
    state.selectedPlayerIds = new Set(item.selected_player_ids || []);
    if (dom.sourceVideo) seekSourceTo(item.time_sec);
    setCanvasTool('select');
    renderKeyframes();
  }

  function renderKeyframes() {
    if (!dom.calibrationKeyframeRail) return;
    if (dom.trimTrack) dom.trimTrack.querySelectorAll('.trim-cal-anchor').forEach((el) => el.remove());
    if (!state.calibrationKeyframes.length) {
      dom.calibrationKeyframeRail.innerHTML = '<div class="keyframe-empty">尚未保存关键帧</div>';
      return;
    }
    dom.calibrationKeyframeRail.innerHTML = state.calibrationKeyframes.map((k, i) => {
      const detail = `${k.table_polygon.length === 4 ? '手动台' : ''}${k.net_polygon.length === 4 ? '网' : ''}${k.selected_player_ids.length ? `+${k.selected_player_ids.length}人` : ''}` || '预标定';
      return `<button type="button" class="keyframe-chip ${i === state.activeKeyframeIndex ? 'active' : ''}" data-keyframe-index="${i}">
        <span class="keyframe-index mono">#${i + 1}</span><span class="keyframe-time mono">${formatTimecode(k.time_sec).slice(0, 8)}</span><span class="keyframe-detail">${escapeHtml(detail)}</span><span class="keyframe-delete" data-keyframe-delete="${i}" aria-label="删除关键帧">×</span>
      </button>`;
    }).join('');
    if (dom.trimTrack && state.video) {
      const duration = Math.max(0.001, Number(state.video.duration_sec) || 1);
      state.calibrationKeyframes.forEach((k, i) => {
        const anchor = document.createElement('button');
        anchor.type = 'button';
        anchor.className = 'trim-cal-anchor';
        anchor.style.left = `${clamp((k.time_sec / duration) * 100, 0, 100)}%`;
        anchor.dataset.keyframeIndex = String(i);
        anchor.title = `标定关键帧 #${i + 1} ${formatTimecode(k.time_sec)}`;
        anchor.addEventListener('click', () => restoreCalibrationKeyframe(i));
        dom.trimTrack.appendChild(anchor);
      });
    }
  }

  function applyCropPreset(preset) {
    if (!state.video) return;
    invalidatePendingPreview();
    const w = Number(state.video.width) || 1920;
    const h = Number(state.video.height) || 1080;
    if (preset === 'reset') {
      state.cropRect = null;
      state.cropFocus = false;
      if (dom.cropFocusToggle) dom.cropFocusToggle.checked = false;
      dom.viewportStage.classList.remove('crop-focus');
      renderCalibrationSvg();
      updateActionButtonsState();
      return;
    }
    let ratio = null;
    if (preset === '16:9') ratio = 16 / 9;
    if (preset === '4:3') ratio = 4 / 3;
    if (!ratio) return;
    const margin = 0.92;
    let cw = w * margin;
    let ch = cw / ratio;
    if (ch > h * margin) { ch = h * margin; cw = ch * ratio; }
    const x1 = (w - cw) / 2;
    const y1 = (h - ch) / 2;
    state.cropRect = normalizeCropRectUi([x1, y1, x1 + cw, y1 + ch]);
    renderCalibrationSvg();
    updateCropFocusVisual();
    updateActionButtonsState();
  }

  function updateCropFocusVisual() {
    if (!dom.sourceVideo || !dom.calibrationSvg) return;
    if (!state.cropFocus || !state.cropRect || !state.video) {
      dom.sourceVideo.style.transform = '';
      dom.sourceVideo.style.transformOrigin = '';
      dom.calibrationSvg.style.transform = '';
      dom.calibrationSvg.style.transformOrigin = '';
      return;
    }
    const vw = Number(state.video.width) || 1;
    const vh = Number(state.video.height) || 1;
    const [x1, y1, x2, y2] = state.cropRect;
    const rw = Math.max(64, x2 - x1);
    const rh = Math.max(64, y2 - y1);
    const scale = Math.min(vw / rw, vh / rh);
    const origin = `${(((x1 + x2) / 2) / vw) * 100}% ${(((y1 + y2) / 2) / vh) * 100}%`;
    [dom.sourceVideo, dom.calibrationSvg].forEach((el) => {
      el.style.transformOrigin = origin;
      el.style.transform = `scale(${Math.max(1, scale).toFixed(4)})`;
    });
  }

  function invalidatePendingPreview() {
    state.previewRequestSeq += 1;
    if (state.previewLoading) {
      state.previewLoading = false;
      updateActionButtonsState();
    }
  }

  function snapshotRemarkBackup(kind) {
    const court = state.previewData && state.previewData.court ? state.previewData.court : null;
    if (kind === 'table4') {
      return {
        kind: 'table4',
        polygon: state.tablePolygon.map((p) => p.slice()),
        manualCourtRoi: state.manualCourtRoi ? state.manualCourtRoi.slice() : null,
        courtFields: court ? {
          table_polygon: Array.isArray(court.table_polygon) ? court.table_polygon.map((p) => p.slice()) : null,
          table_bbox: Array.isArray(court.table_bbox) ? court.table_bbox.slice() : null,
        } : null,
      };
    }
    return {
      kind: 'net4',
      polygon: state.netPolygon.map((p) => p.slice()),
      manualTable: { ...state.manualTable },
      courtFields: court ? {
        net_polygon: Array.isArray(court.net_polygon) ? court.net_polygon.map((p) => p.slice()) : null,
        net_line: Array.isArray(court.net_line) ? court.net_line.map((p) => p.slice()) : null,
        net_posts: Array.isArray(court.net_posts) ? court.net_posts.map((p) => p.slice()) : null,
        net_x: court.net_x != null ? court.net_x : null,
      } : null,
    };
  }

  function restoreIncompleteRemark(tool = state.canvasTool) {
    state.drawingSession = null;
    state.hoverPoint = null;
    const backup = state.remarkBackup;
    if (tool === 'table4' && state.tablePolygon.length < 4) {
      if (backup && backup.kind === 'table4') {
        state.tablePolygon = backup.polygon.length === 4 ? backup.polygon.map((p) => p.slice()) : [];
        state.manualCourtRoi = backup.manualCourtRoi ? backup.manualCourtRoi.slice() : null;
        if (backup.courtFields && state.previewData && state.previewData.court) {
          state.previewData.court.table_polygon = backup.courtFields.table_polygon
            ? backup.courtFields.table_polygon.map((p) => p.slice())
            : null;
          state.previewData.court.table_bbox = backup.courtFields.table_bbox
            ? backup.courtFields.table_bbox.slice()
            : null;
        }
      } else {
        state.tablePolygon = [];
      }
    } else if (tool === 'net4' && state.netPolygon.length < 4) {
      if (backup && backup.kind === 'net4') {
        state.netPolygon = backup.polygon.length === 4 ? backup.polygon.map((p) => p.slice()) : [];
        state.manualTable = { ...backup.manualTable };
        if (backup.courtFields && state.previewData && state.previewData.court) {
          state.previewData.court.net_polygon = backup.courtFields.net_polygon
            ? backup.courtFields.net_polygon.map((p) => p.slice())
            : null;
          state.previewData.court.net_line = backup.courtFields.net_line
            ? backup.courtFields.net_line.map((p) => p.slice())
            : null;
          state.previewData.court.net_posts = backup.courtFields.net_posts
            ? backup.courtFields.net_posts.map((p) => p.slice())
            : null;
          state.previewData.court.net_x = backup.courtFields.net_x;
        }
      } else {
        state.netPolygon = [];
      }
    }
    state.remarkBackup = null;
  }

  function cancelActiveCalibrationTool() {
    restoreIncompleteRemark(state.canvasTool);
    setCanvasTool('select');
  }

  function clearTableOnly(silent = false) {
    invalidatePendingPreview();
    if (state.remarkBackup && state.remarkBackup.kind === 'table4') {
      state.remarkBackup = null;
    }
    state.tablePolygon = [];
    state.manualCourtRoi = null;
    if (state.previewData && state.previewData.court) {
      state.previewData.court.table_polygon = null;
      state.previewData.court.table_bbox = null;
    }
    if (state.drawingSession && (state.drawingSession.kind === 'table4' || state.drawingSession.kind === 'roi')) {
      state.drawingSession = null;
    }
    if (state.canvasTool === 'table4') {
      setCanvasTool('select');
    } else {
      updateActionButtonsState();
      renderCalibrationSvg();
    }
    if (!silent) showToast('已清除球桌标定（保留球网与球员）', 'info');
  }

  function clearNetOnly(silent = false) {
    invalidatePendingPreview();
    if (state.remarkBackup && state.remarkBackup.kind === 'net4') {
      state.remarkBackup = null;
    }
    state.netPolygon = [];
    state.manualTable = { net_x: null, net_top_y: null, table_y: null };
    if (state.previewData && state.previewData.court) {
      state.previewData.court.net_polygon = null;
      state.previewData.court.net_line = null;
      state.previewData.court.net_posts = null;
      state.previewData.court.net_x = null;
    }
    if (state.drawingSession && (state.drawingSession.kind === 'net4' || state.drawingSession.kind === 'net')) {
      state.drawingSession = null;
    }
    if (state.canvasTool === 'net4') {
      setCanvasTool('select');
    } else {
      updateActionButtonsState();
      renderCalibrationSvg();
    }
    if (!silent) showToast('已清除球网标定（保留球桌与球员）', 'info');
  }

  function clearCropOnly(silent = false) {
    invalidatePendingPreview();
    state.cropRect = null;
    state.cropFocus = false;
    if (dom.cropFocusToggle) dom.cropFocusToggle.checked = false;
    dom.viewportStage.classList.remove('crop-focus');
    if (state.drawingSession && (state.drawingSession.kind === 'crop' || state.drawingSession.kind === 'edit-crop' || state.drawingSession.kind === 'move-crop')) {
      state.drawingSession = null;
    }
    if (state.canvasTool === 'crop') {
      setCanvasTool('select');
    } else {
      updateActionButtonsState();
      renderCalibrationSvg();
    }
    if (!silent) showToast('已清除画布裁剪框（保留台网与球员）', 'info');
  }

  function undoLastCalibrationPoint() {
    invalidatePendingPreview();
    if (state.drawingSession && (state.drawingSession.kind === 'table4' || state.drawingSession.kind === 'net4')) {
      state.drawingSession = null;
      updateModeHint();
      updateActionButtonsState();
      renderCalibrationSvg();
      return;
    }
    if (state.canvasTool === 'table4') {
      if (state.tablePolygon.length > 0) {
        state.tablePolygon.pop();
        updateModeHint();
        updateActionButtonsState();
        renderCalibrationSvg();
      }
      return;
    }
    if (state.canvasTool === 'net4') {
      if (state.netPolygon.length > 0) {
        state.netPolygon.pop();
        updateModeHint();
        updateActionButtonsState();
        renderCalibrationSvg();
      }
      return;
    }
    const target = (state.lastEditedPolygon === 'net' && state.netPolygon.length > 0)
      ? 'net'
      : (state.tablePolygon.length > 0 ? 'table' : (state.netPolygon.length > 0 ? 'net' : null));
    if (target === 'table') {
      state.remarkBackup = snapshotRemarkBackup('table4');
      state.tablePolygon.pop();
      state.hoverPoint = null;
      setCanvasTool('table4');
    } else if (target === 'net') {
      state.remarkBackup = snapshotRemarkBackup('net4');
      state.netPolygon.pop();
      state.hoverPoint = null;
      setCanvasTool('net4');
    }
  }

  function bindCalibrationInteractions() {
    // 球桌 / 球网 / 球员 / 裁剪各自独立控制
    dom.btnRemarkTable.addEventListener('click', () => {
      if (!state.video) return;
      invalidatePendingPreview();
      if (state.canvasTool === 'table4') {
        cancelActiveCalibrationTool();
        return;
      }
      if (state.canvasTool === 'net4') {
        restoreIncompleteRemark('net4');
      }
      state.remarkBackup = snapshotRemarkBackup('table4');
      state.tablePolygon = [];
      state.manualCourtRoi = null;
      if (state.previewData && state.previewData.court) {
        state.previewData.court.table_polygon = null;
        state.previewData.court.table_bbox = null;
      }
      state.drawingSession = null;
      state.hoverPoint = null;
      setCanvasTool('table4');
    });
    dom.btnClearTable.addEventListener('click', () => clearTableOnly(false));

    dom.btnRemarkNet.addEventListener('click', () => {
      if (!state.video) return;
      invalidatePendingPreview();
      if (state.canvasTool === 'net4') {
        cancelActiveCalibrationTool();
        return;
      }
      if (state.canvasTool === 'table4') {
        restoreIncompleteRemark('table4');
      }
      state.remarkBackup = snapshotRemarkBackup('net4');
      state.netPolygon = [];
      state.manualTable = { net_x: null, net_top_y: null, table_y: null };
      if (state.previewData && state.previewData.court) {
        state.previewData.court.net_polygon = null;
        state.previewData.court.net_line = null;
        state.previewData.court.net_posts = null;
        state.previewData.court.net_x = null;
      }
      state.drawingSession = null;
      state.hoverPoint = null;
      setCanvasTool('net4');
    });
    dom.btnClearNet.addEventListener('click', () => clearNetOnly(false));

    dom.btnRedetectPlayers.addEventListener('click', () => {
      requestFramePreview({ useApi: false, scope: 'players' });
    });

    dom.btnCropTool.addEventListener('click', () => {
      if (!state.video) return;
      invalidatePendingPreview();
      if (state.canvasTool === 'crop') {
        cancelActiveCalibrationTool();
        return;
      }
      if (state.canvasTool === 'table4' || state.canvasTool === 'net4') {
        restoreIncompleteRemark(state.canvasTool);
      }
      state.drawingSession = null;
      setCanvasTool('crop');
    });
    dom.btnClearCrop.addEventListener('click', () => clearCropOnly(false));

    dom.playerLockPills.addEventListener('click', (e) => {
      const chip = e.target.closest('.player-chip');
      if (!chip) return;
      togglePlayerLock(Number(chip.dataset.pid));
    });

    dom.calibrationSvg.addEventListener('click', (e) => {
      if (state.suppressNextSvgClick) {
        state.suppressNextSvgClick = false;
        return;
      }
      if (state.canvasTool !== 'select') return;
      if (e.target.closest && (e.target.closest('.manual-point-handle') || e.target.closest('.crop-handle'))) return;
      const group = e.target.closest('.svg-player-group');
      if (!group) return;
      e.stopPropagation();
      togglePlayerLock(Number(group.dataset.playerId));
    });

    dom.calibrationSvg.addEventListener('contextmenu', (e) => {
      if (state.canvasTool === 'table4' || state.canvasTool === 'net4') {
        e.preventDefault();
        undoLastCalibrationPoint();
      }
    });

    dom.calibrationSvg.addEventListener('pointerdown', (e) => {
      if (!state.video || e.button !== 0) return;
      const [x, y] = clientToVideoCoords(e.clientX, e.clientY);
      const pointHandle = e.target.closest ? e.target.closest('.manual-point-handle') : null;
      const cropHandle = e.target.closest ? e.target.closest('.crop-handle') : null;
      let started = false;

      if (state.canvasTool === 'select') {
        if (pointHandle) {
          state.drawingSession = {
            kind: 'edit-point',
            polygon: pointHandle.dataset.polygon,
            index: Number(pointHandle.dataset.index),
          };
          started = true;
        } else if (cropHandle && state.cropRect) {
          state.drawingSession = { kind: 'edit-crop', handle: Number(cropHandle.dataset.cropHandle) };
          started = true;
        } else {
          // 默认态点选人物框交由 click 事件处理，避免 setPointerCapture 吞掉点击
          return;
        }
      } else if (state.canvasTool === 'crop') {
        if (cropHandle && state.cropRect) {
          state.drawingSession = { kind: 'edit-crop', handle: Number(cropHandle.dataset.cropHandle) };
        } else if (e.target.closest && e.target.closest('.crop-rect') && state.cropRect) {
          state.drawingSession = { kind: 'move-crop', startX: x, startY: y, origin: state.cropRect.slice() };
        } else {
          state.drawingSession = { kind: 'crop', startX: x, startY: y, rect: [x, y, x + 2, y + 2] };
        }
        started = true;
      } else if (state.canvasTool === 'table4' || state.canvasTool === 'net4') {
        const key = state.canvasTool === 'table4' ? 'tablePolygon' : 'netPolygon';
        if (state[key].length >= 4) state[key] = [];
        state.hoverPoint = [x, y];
        state.drawingSession = {
          kind: state.canvasTool,
          points: [...state[key].map((p) => p.slice()), [x, y]],
        };
        started = true;
      } else if (state.canvasTool === 'roi') {
        state.drawingSession = { kind: 'roi', startX: x, startY: y, rect: [x, y, x + 2, y + 2] };
        started = true;
      } else if (state.canvasTool === 'net') {
        state.drawingSession = {
          kind: 'net',
          startX: x,
          startY: y,
          table: { net_x: x, net_top_y: y, table_y: null },
        };
        started = true;
      }

      if (!started) return;
      invalidatePendingPreview();
      e.preventDefault();
      e.stopPropagation();
      if (dom.calibrationSvg.setPointerCapture) {
        try { dom.calibrationSvg.setPointerCapture(e.pointerId); } catch {}
      }
      renderCalibrationSvg({ skipBounds: true, skipMeta: true });
    });

    dom.calibrationSvg.addEventListener('pointermove', (e) => {
      if (!state.video) return;
      const [x, y] = clientToVideoCoords(e.clientX, e.clientY);

      if (!state.drawingSession) {
        if (state.canvasTool === 'table4' || state.canvasTool === 'net4') {
          state.hoverPoint = [x, y];
          renderCalibrationSvg({ skipBounds: true, skipMeta: true });
        }
        return;
      }

      if (state.drawingSession.kind === 'edit-point') {
        const key = state.drawingSession.polygon === 'table' ? 'tablePolygon' : 'netPolygon';
        if (state[key][state.drawingSession.index]) {
          state[key][state.drawingSession.index] = [x, y];
        }
      } else if (state.drawingSession.kind === 'edit-crop') {
        const rect = state.cropRect ? state.cropRect.slice() : null;
        if (rect) {
          const h = state.drawingSession.handle;
          if (h === 0) { rect[0] = Math.min(x, rect[2] - 64); rect[1] = Math.min(y, rect[3] - 64); }
          if (h === 1) { rect[2] = Math.max(x, rect[0] + 64); rect[1] = Math.min(y, rect[3] - 64); }
          if (h === 2) { rect[2] = Math.max(x, rect[0] + 64); rect[3] = Math.max(y, rect[1] + 64); }
          if (h === 3) { rect[0] = Math.min(x, rect[2] - 64); rect[3] = Math.max(y, rect[1] + 64); }
          state.cropRect = normalizeCropRectUi(rect);
        }
      } else if (state.drawingSession.kind === 'move-crop') {
        const origin = state.drawingSession.origin;
        const dx = x - state.drawingSession.startX;
        const dy = y - state.drawingSession.startY;
        const w = origin[2] - origin[0];
        const h = origin[3] - origin[1];
        const nx = clamp(origin[0] + dx, 0, (Number(state.video.width) || 0) - w);
        const ny = clamp(origin[1] + dy, 0, (Number(state.video.height) || 0) - h);
        state.cropRect = normalizeCropRectUi([nx, ny, nx + w, ny + h]);
      } else if (state.drawingSession.kind === 'crop') {
        const x1 = Math.min(state.drawingSession.startX, x);
        const y1 = Math.min(state.drawingSession.startY, y);
        const x2 = Math.max(state.drawingSession.startX, x);
        const y2 = Math.max(state.drawingSession.startY, y);
        state.drawingSession.rect = [x1, y1, x2, y2];
      } else if (state.drawingSession.kind === 'table4' || state.drawingSession.kind === 'net4') {
        const pts = state.drawingSession.points;
        if (pts.length > 0) {
          pts[pts.length - 1] = [x, y];
        }
        state.hoverPoint = [x, y];
      } else if (state.drawingSession.kind === 'roi') {
        const x1 = Math.min(state.drawingSession.startX, x);
        const y1 = Math.min(state.drawingSession.startY, y);
        const x2 = Math.max(state.drawingSession.startX, x);
        const y2 = Math.max(state.drawingSession.startY, y);
        state.drawingSession.rect = [x1, y1, x2, y2];
      } else if (state.drawingSession.kind === 'net') {
        const dy = y - state.drawingSession.startY;
        state.drawingSession.table = {
          net_x: state.drawingSession.startX,
          net_top_y: Math.min(state.drawingSession.startY, y),
          table_y: Math.abs(dy) >= 8 ? Math.max(state.drawingSession.startY, y) : null,
        };
      }
      renderCalibrationSvg({ skipBounds: true, skipMeta: true });
    });

    dom.calibrationSvg.addEventListener('pointerleave', () => {
      if (!state.drawingSession && state.hoverPoint) {
        state.hoverPoint = null;
        renderCalibrationSvg({ skipBounds: true, skipMeta: true });
      }
    });

    const finishDrawing = (e, cancelled = false) => {
      if (!state.drawingSession) return;
      const sess = state.drawingSession;
      state.drawingSession = null;
      if (e && e.pointerId != null && dom.calibrationSvg.releasePointerCapture) {
        try { dom.calibrationSvg.releasePointerCapture(e.pointerId); } catch {}
      }

      if (cancelled) {
        renderCalibrationSvg();
        updateActionButtonsState();
        return;
      }

      if (sess.kind === 'edit-point') {
        const key = sess.polygon === 'table' ? 'tablePolygon' : 'netPolygon';
        const pt = state[key][sess.index];
        if (pt) {
          state[key][sess.index] = [Math.round(pt[0] * 10) / 10, Math.round(pt[1] * 10) / 10];
        }
        state.lastEditedPolygon = sess.polygon;
        state.suppressNextSvgClick = true;
        window.setTimeout(() => { state.suppressNextSvgClick = false; }, 0);
        renderCalibrationSvg();
        updateActionButtonsState();
      } else if (sess.kind === 'edit-crop' || sess.kind === 'move-crop') {
        state.suppressNextSvgClick = true;
        window.setTimeout(() => { state.suppressNextSvgClick = false; }, 0);
        renderCalibrationSvg();
        updateActionButtonsState();
      } else if (sess.kind === 'crop') {
        const rect = normalizeCropRectUi(sess.rect);
        if (rect && rect[2] - rect[0] >= 64 && rect[3] - rect[1] >= 64) {
          state.cropRect = rect;
          showToast('已更新裁剪画布范围', 'success');
        }
        renderCalibrationSvg();
        updateActionButtonsState();
      } else if (sess.kind === 'table4' || sess.kind === 'net4') {
        const key = sess.kind === 'table4' ? 'tablePolygon' : 'netPolygon';
        const points = sess.points.slice(0, 4).map((p) => [
          Math.round(p[0] * 10) / 10,
          Math.round(p[1] * 10) / 10,
        ]);
        state[key] = points;
        state.lastEditedPolygon = sess.kind === 'table4' ? 'table' : 'net';
        if (points.length >= 4) {
          state.hoverPoint = null;
          state.remarkBackup = null;
          showToast(
            sess.kind === 'table4' ? '已完成四点球桌标定，可直接拖拽角点微调' : '已完成四点球网标定，可直接拖拽角点微调',
            'success'
          );
          setCanvasTool('select');
        } else {
          updateModeHint();
          updateActionButtonsState();
          renderCalibrationSvg();
        }
      } else if (sess.kind === 'roi') {
        const [x1, y1, x2, y2] = sess.rect;
        if (x2 - x1 >= 12 && y2 - y1 >= 12) {
          state.manualCourtRoi = [
            Math.round(x1 * 10) / 10,
            Math.round(y1 * 10) / 10,
            Math.round(x2 * 10) / 10,
            Math.round(y2 * 10) / 10,
          ];
          showToast('已更新手动球台 ROI 区域', 'success');
        }
        setCanvasTool('select');
      } else if (sess.kind === 'net') {
        state.manualTable = {
          net_x: Math.round(sess.table.net_x * 10) / 10,
          net_top_y: Math.round(sess.table.net_top_y * 10) / 10,
          table_y: sess.table.table_y != null ? Math.round(sess.table.table_y * 10) / 10 : null,
        };
        showToast('已更新手动球网标定位置', 'success');
        setCanvasTool('select');
      }
    };

    dom.calibrationSvg.addEventListener('pointerup', (e) => finishDrawing(e, false));
    dom.calibrationSvg.addEventListener('pointercancel', (e) => finishDrawing(e, true));

    dom.clearManualCalBtn.addEventListener('click', () => {
      invalidatePendingPreview();
      state.manualCourtRoi = null;
      state.manualTable = { net_x: null, net_top_y: null, table_y: null };
      state.tablePolygon = [];
      state.netPolygon = [];
      state.cropRect = null;
      state.cropFocus = false;
      state.drawingSession = null;
      state.hoverPoint = null;
      state.remarkBackup = null;
      if (dom.cropFocusToggle) dom.cropFocusToggle.checked = false;
      dom.viewportStage.classList.remove('crop-focus');
      if (state.previewData && state.previewData.court) {
        state.previewData.court.table_polygon = null;
        state.previewData.court.table_bbox = null;
        state.previewData.court.net_polygon = null;
        state.previewData.court.net_line = null;
        state.previewData.court.net_posts = null;
        state.previewData.court.net_x = null;
      }
      setCanvasTool('select');
      showToast('已重置全部球桌、球网与裁剪标定', 'info');
    });

    dom.undoCalibrationPointBtn.addEventListener('click', undoLastCalibrationPoint);

    dom.cropPresets.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-crop-preset]');
      if (btn) applyCropPreset(btn.dataset.cropPreset);
    });
    dom.cropFocusToggle.addEventListener('change', () => {
      state.cropFocus = dom.cropFocusToggle.checked;
      dom.viewportStage.classList.toggle('crop-focus', state.cropFocus && Boolean(state.cropRect));
      updateCropFocusVisual();
    });
    dom.saveKeyframeBtn.addEventListener('click', () => captureCalibrationKeyframe());
    dom.autoKeyframesBtn.addEventListener('click', async () => {
      if (!state.video) return;
      const start = state.trimStart;
      const end = state.trimEnd > start ? state.trimEnd : Number(state.video.duration_sec) || start;
      const slots = [start, start + (end - start) * 0.5, end];
      try {
        const res = await apiJson(`/api/videos/${encodeURIComponent(state.video.video_id)}/preview-multi`, {
          method: 'POST',
          body: JSON.stringify({ start_sec: start, end_sec: end, times_sec: slots, frame_indices: slots.map((time) => Math.round(time * (Number(state.video.fps) || 30))), use_api_calibration: false, crop_rect: state.cropRect }),
        });
        const items = Array.isArray(res.keyframes) ? res.keyframes : (Array.isArray(res) ? res : []);
        if (items.length) {
          state.calibrationKeyframes = items.map((k) => ({
            frame_index: k.frame_index || 0,
            time_sec: Number(k.time_sec) || 0,
            scene_id: k.scene_id == null ? null : k.scene_id,
            source: k.source || 'local',
            table_polygon: Array.isArray(k.table_polygon) ? k.table_polygon : [],
            net_polygon: Array.isArray(k.net_polygon) ? k.net_polygon : [],
            selected_player_ids: k.selected_player_ids || [],
            player_boxes: k.player_boxes || {},
            handedness: k.handedness || {},
          }));
          renderKeyframes();
          showToast(`已自动生成 ${items.length} 个预标定关键帧`, 'success');
          return;
        }
      } catch (err) {
        // 后端未提供批量接口时，仍保留均匀时间槽供用户继续微调
      }
      slots.forEach((time) => captureCalibrationKeyframe(time, 'local'));
      showToast('已按选区保存 3 个预标定关键帧', 'success');
    });
    dom.calibrationKeyframeRail.addEventListener('click', (e) => {
      const del = e.target.closest('[data-keyframe-delete]');
      if (del) {
        const index = Number(del.dataset.keyframeDelete);
        state.calibrationKeyframes.splice(index, 1);
        state.activeKeyframeIndex = null;
        renderKeyframes();
        return;
      }
      const chip = e.target.closest('[data-keyframe-index]');
      if (chip) restoreCalibrationKeyframe(Number(chip.dataset.keyframeIndex));
    });

    dom.detectPreviewBtn.addEventListener('click', () => requestFramePreview({ useApi: false, scope: 'all' }));
    dom.apiCalibrateBtn.addEventListener('click', () => requestFramePreview({ useApi: true, scope: 'all' }));

    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(() => syncSvgOverlayBounds());
      ro.observe(dom.viewportStage);
    }
    window.addEventListener('resize', syncSvgOverlayBounds);
  }

  function buildApiProviderPayload() {
    return {
      provider: state.apiProvider,
      base_url: dom.inputApiBaseUrl.value.trim(),
      model: dom.inputApiModel.value.trim(),
      api_key_env: dom.inputApiKeyEnv.value.trim(),
      vision_capable: state.apiVisionCapableOverride,
    };
  }

  function findSceneIdForFrame(frameIndex) {
    if (!state.scanResult || !Array.isArray(state.scanResult.scenes)) return 1;
    const matched = state.scanResult.scenes.find(
      (s) => frameIndex >= s.start_frame && frameIndex <= s.end_frame
    );
    return matched ? matched.scene_id : 1;
  }

  async function requestFramePreview(options = {}) {
    if (!state.video) return;
    const opts = typeof options === 'boolean' ? { useApi: options, scope: 'all' } : (options || {});
    const scope = opts.scope || 'all';
    const isPlayersOnly = scope === 'players';
    const useApi = !isPlayersOnly && Boolean(opts.useApi);

    if (useApi && !state.apiVisionSupported) {
      showToast('当前所选模型仅支持纯文本，无法执行 API 看图标定', 'warn');
      return;
    }
    dom.sourceVideo.pause();
    if (state.canvasTool === 'table4' || state.canvasTool === 'net4') {
      restoreIncompleteRemark(state.canvasTool);
      setCanvasTool('select');
    }
    const frameIndex = getCurrentSourceFrame();
    const timeSec = Number((dom.sourceVideo.currentTime || 0).toFixed(3));
    const sceneId = findSceneIdForFrame(frameIndex);
    const reqSeq = ++state.previewRequestSeq;
    const videoIdAtCall = state.video.video_id;

    state.previewLoading = true;
    updateActionButtonsState();
    dom.calibrationMetaText.textContent = isPlayersOnly
      ? '正在重新识别当前帧球员（保留球桌与球网标定）...'
      : (useApi ? '正在调用 API 视觉标定当前帧...' : '正在自动识别当前帧球桌、球网与球员...');

    try {
      const payload = {
        frame_index: frameIndex,
        time_sec: timeSec,
        scene_id: sceneId,
        scope,
        start_sec: Number(state.trimStart.toFixed(3)),
        end_sec: Number(state.trimEnd.toFixed(3)),
        use_api_calibration: useApi,
        court_roi: isPlayersOnly ? state.manualCourtRoi : null,
        crop_rect: state.cropRect,
        table_polygon: isPlayersOnly && state.tablePolygon.length === 4 ? state.tablePolygon : null,
        net_polygon: isPlayersOnly && state.netPolygon.length === 4 ? state.netPolygon : null,
        table: isPlayersOnly
          ? {
              net_x: state.manualTable.net_x,
              net_top_y: state.manualTable.net_top_y,
              table_y: state.manualTable.table_y,
            }
          : { net_x: null, net_top_y: null, table_y: null },
        compute_config: {
          mode: state.computeMode,
          max_players: clamp(parseInt(dom.inputMaxPlayers.value, 10) || 2, 1, 4),
        },
        api_provider: buildApiProviderPayload(),
        api_key: dom.inputApiKey.value.trim(),
      };

      const res = await apiJson(`/api/videos/${encodeURIComponent(videoIdAtCall)}/preview`, {
        method: 'POST',
        body: JSON.stringify(payload),
      });

      // 竞态防护：请求在途期间若发生手动标定、清除、切视频或更新请求，直接丢弃过期响应
      if (reqSeq !== state.previewRequestSeq || !state.video || state.video.video_id !== videoIdAtCall) {
        return;
      }

      state.previewFrameIndex = res.frame_index != null ? res.frame_index : frameIndex;

      if (isPlayersOnly) {
        // 仅刷新球员框与锁定状态，严格保留用户已调好的球桌与球网 4 点
        const prevCourt = state.previewData && state.previewData.court ? state.previewData.court : null;
        state.previewData = {
          ...(state.previewData || {}),
          ...res,
          court: prevCourt || res.court || null,
        };
      } else {
        // 一键全识别（本地或 API）：强制刷新当前帧球桌 4 点、球网 4 点与全部球员框
        state.remarkBackup = null;
        state.previewData = res;
        state.manualCourtRoi = null;
        state.manualTable = { net_x: null, net_top_y: null, table_y: null };
        const court = res.court || null;
        if (court && Array.isArray(court.table_polygon) && court.table_polygon.length >= 4) {
          state.tablePolygon = court.table_polygon.slice(0, 4).map((p) => [Number(p[0]), Number(p[1])]);
        } else if (court && Array.isArray(court.table_bbox) && court.table_bbox.length === 4) {
          const [x1, y1, x2, y2] = court.table_bbox.map(Number);
          state.tablePolygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
        } else {
          state.tablePolygon = [];
        }

        if (court && Array.isArray(court.net_polygon) && court.net_polygon.length >= 4) {
          state.netPolygon = court.net_polygon.slice(0, 4).map((p) => [Number(p[0]), Number(p[1])]);
        } else if (court && Array.isArray(court.net_line) && court.net_line.length === 2) {
          const [[nx1, ny1], [nx2, ny2]] = court.net_line;
          const botY = court.table_y != null ? Number(court.table_y) : Math.max(Number(ny1), Number(ny2)) + 36;
          state.netPolygon = [
            [Number(nx1), Number(ny1)],
            [Number(nx2), Number(ny2)],
            [Number(nx2), botY],
            [Number(nx1), botY],
          ];
        } else {
          state.netPolygon = [];
        }
      }

      state.selectedPlayerIds.clear();
      if (Array.isArray(res.players)) {
        res.players.forEach((p) => state.selectedPlayerIds.add(p.player_id));
      }

      if (!isPlayersOnly && (state.canvasTool === 'table4' || state.canvasTool === 'net4')) {
        state.drawingSession = null;
        state.hoverPoint = null;
        setCanvasTool('select');
      } else {
        renderCalibrationSvg();
      }

      if (res.notice) {
        showToast(res.notice, 'warn', 4500);
      } else {
        const count = Array.isArray(res.players) ? res.players.length : 0;
        if (isPlayersOnly) {
          showToast(`球员重识完成：识别到 ${count} 位候选球员（已保留台网标定）`, 'success');
        } else {
          showToast(`当前帧识别完成：球桌 ${state.tablePolygon.length}/4 · 球网 ${state.netPolygon.length}/4 · ${count} 位球员`, 'success');
        }
      }
    } catch (err) {
      if (reqSeq !== state.previewRequestSeq || !state.video || state.video.video_id !== videoIdAtCall) {
        return;
      }
      dom.calibrationMetaText.textContent = `标定失败：${err.message}`;
      showToast(`${isPlayersOnly ? '球员重识' : '台网识别'}失败：${err.message}`, 'error');
    } finally {
      if (reqSeq === state.previewRequestSeq) {
        state.previewLoading = false;
        updateActionButtonsState();
      }
    }
  }

  // ========================================================================
  // 回合与机位扫描条带渲染
  // ========================================================================

  function renderScanResult(scan) {
    state.scanResult = scan;
    state.selectedRallyIds.clear();
    const rallies = Array.isArray(scan.rallies) ? scan.rallies : [];
    const scenes = Array.isArray(scan.scenes) ? scan.scenes : [];
    rallies.forEach((r) => {
      if (r.selected) state.selectedRallyIds.add(r.rally_id);
    });

    dom.scanStripWrap.hidden = false;
    dom.scanResultsDrawer.hidden = false;

    const keptPct = ((Number(scan.kept_ratio) || 0) * 100).toFixed(1);
    const skippedSec = (Number(scan.skipped_idle_sec) || 0).toFixed(1);
    dom.scanStatSummary.textContent = `保留 ${keptPct}% · 跳过空闲 ${skippedSec}s · ${scenes.length} 机位 / ${rallies.length} 回合`;

    if (Array.isArray(scan.warnings) && scan.warnings.length > 0) {
      dom.scanWarnings.hidden = false;
      dom.scanWarnings.textContent = scan.warnings.join('；');
    } else {
      dom.scanWarnings.hidden = true;
    }

    renderScanStripAndList();
  }

  function classifyRallyVisualStatus(r) {
    if (r.status === 'idle' || r.status === 'skipped_idle') return 'status-idle';
    if (r.status === 'confirmed' || r.status === 'playing' || r.status === 'kept') return 'status-kept';
    return 'status-uncertain';
  }

  function renderScanStripAndList() {
    if (!state.scanResult || !state.video) return;
    const dur = Math.max(0.001, Number(state.video.duration_sec) || 1);
    const rallies = Array.isArray(state.scanResult.rallies) ? state.scanResult.rallies : [];
    const scenes = Array.isArray(state.scanResult.scenes) ? state.scanResult.scenes : [];

    // 同轴条带
    const stripParts = [];
    rallies.forEach((r) => {
      const left = clamp((r.start_sec / dur) * 100, 0, 100);
      const width = Math.max(0.4, clamp(((r.end_sec - r.start_sec) / dur) * 100, 0, 100 - left));
      const cls = classifyRallyVisualStatus(r);
      const selected = state.selectedRallyIds.has(r.rally_id);
      const title = `回合 #${r.rally_id} (机位 ${r.scene_id}) · ${formatTimecode(r.start_sec)} - ${formatTimecode(r.end_sec)} · ${r.reason || r.status}`;
      stripParts.push(
        `<div class="scan-rally-block ${cls} ${selected ? '' : 'unselected'}"
          data-rally-id="${r.rally_id}" data-start-sec="${r.start_sec}"
          style="left:${left}%;width:${width}%" title="${escapeHtml(title)}"></div>`
      );
    });

    scenes.forEach((s, idx) => {
      if (idx === 0) return;
      const left = clamp((s.start_sec / dur) * 100, 0, 100);
      stripParts.push(
        `<div class="scan-scene-cut" style="left:${left}%" title="机位切换 · 机位 #${s.scene_id} (${formatTimecode(s.start_sec)})"></div>`
      );
    });
    dom.scanStrip.innerHTML = stripParts.join('');

    // 回合紧凑勾选列表
    dom.rallyList.innerHTML = rallies.map((r) => {
      const checked = state.selectedRallyIds.has(r.rally_id);
      const cls = classifyRallyVisualStatus(r);
      const dotCls = cls === 'status-kept' ? 'dot-emerald' : (cls === 'status-uncertain' ? 'dot-amber' : 'dot-slate');
      return `
        <div class="rally-row" data-rally-id="${r.rally_id}" data-start-sec="${r.start_sec}">
          <input type="checkbox" class="rally-chk" data-rally-id="${r.rally_id}" ${checked ? 'checked' : ''} />
          <div class="rally-row-info">
            <div class="rally-row-top">
              <span><span class="dot ${dotCls}"></span> 回合 #${r.rally_id} · 机位 ${r.scene_id}</span>
              <span class="mono">${formatShortTime(r.start_sec)}-${formatShortTime(r.end_sec)}</span>
            </div>
            <div class="rally-row-sub">${escapeHtml(r.reason || r.status)} · 活跃度 ${(Number(r.activity_score || 0) * 100).toFixed(0)}%</div>
          </div>
        </div>
      `;
    }).join('');
  }

  // ========================================================================
  // 异步任务调度（扫描 / 完整分析 / 双人合成演示）与实时轮询
  // ========================================================================

  function buildClipConfigPayload(includeSelectedRallies = false) {
    const cfg = {
      start_sec: Number(state.trimStart.toFixed(3)),
      end_sec: Number(state.trimEnd.toFixed(3)),
      preset: state.preset,
      skip_mode: dom.selectSkipMode.value,
      export_mode: dom.selectExportMode.value,
      scene_mode: dom.chkPrimaryOnly.checked ? 'primary_only' : 'all_valid',
      detect_scene_cuts: dom.chkDetectCuts.checked,
      crop_rect: state.cropRect,
    };
    if (includeSelectedRallies) {
      let pSec = null;
      if (state.video) {
        const fps = Number(state.video.fps) || 30;
        const maxSec = Math.max(state.trimStart, state.trimEnd - 1 / fps);
        const rawSec = dom.sourceVideo.currentTime || state.trimStart;
        const inRangeKf = state.calibrationKeyframes.find((k) => k.time_sec >= state.trimStart && k.time_sec <= maxSec);
        const chosenSec = (rawSec >= state.trimStart && rawSec <= maxSec) ? rawSec : (inRangeKf ? inRangeKf.time_sec : state.trimStart);
        pSec = Number(clamp(chosenSec, state.trimStart, maxSec).toFixed(3));
      }
      cfg.preview_sec = pSec;
      cfg.selected_rallies = state.scanResult ? Array.from(state.selectedRallyIds).sort((a, b) => a - b) : null;
    }
    return cfg;
  }

  function buildAnalyzePayload() {
    const selectedIds = Array.from(state.selectedPlayerIds).sort((a, b) => a - b);
    const useRef = state.templateMode === 'reference' && state.referenceVideo;
    return {
      video_id: state.video.video_id,
      reference_video_id: useRef ? state.referenceVideo.video_id : null,
      template: useRef ? 'auto' : state.templateMode,
      target_players: dom.selectTargetPlayers.value,
      track_ball: dom.chkTrackBall.checked,
      enable_reid: dom.chkEnableReid.checked,
      selected_player_ids: selectedIds,
      preview_frame_index: state.previewFrameIndex != null ? state.previewFrameIndex : getCurrentSourceFrame(),
      crop_rect: state.cropRect,
      table_polygon: state.tablePolygon.length === 4 ? state.tablePolygon : null,
      net_polygon: state.netPolygon.length === 4 ? state.netPolygon : null,
      calibration_keyframes: state.calibrationKeyframes,
      table: {
        net_x: state.manualTable.net_x,
        net_top_y: state.manualTable.net_top_y,
        table_y: state.manualTable.table_y,
      },
      clip_config: buildClipConfigPayload(true),
      compute_config: {
        mode: state.computeMode,
        batch_size: clamp(parseInt(dom.inputBatchSize.value, 10) || 16, 1, 64),
        use_fp16: dom.chkUseFp16.checked,
        use_pipeline: dom.chkUsePipeline.checked,
        max_players: clamp(parseInt(dom.inputMaxPlayers.value, 10) || 2, 1, 4),
        smooth_landmarks: dom.chkSmoothLandmarks.checked,
        refine_pose: dom.chkRefinePose.checked,
        ball_roi_zoom: dom.chkBallRoiZoom.checked,
        pose_imgsz: Math.max(320, parseInt(dom.inputPoseImgsz.value, 10) || 960),
        pose_conf: clamp(parseFloat(dom.inputPoseConf.value) || 0.35, 0.05, 0.95),
        ball_imgsz: Math.max(320, parseInt(dom.inputBallImgsz.value, 10) || 1280),
        ball_conf: clamp(parseFloat(dom.inputBallConf.value) || 0.15, 0.05, 0.95),
        court_roi: state.manualCourtRoi,
        encoder_preference: dom.selectEncoder.value,
        enable_api_calibration: dom.chkApiCal.checked,
        enable_api_stroke_refiner: dom.chkApiRefiner.checked,
        enable_api_coach: dom.chkApiCoach.checked,
        api_provider: buildApiProviderPayload(),
      },
      api_key: dom.inputApiKey.value.trim(),
    };
  }

  const JOB_LAUNCH_TIMEOUT_MS = 30000;
  const JOB_POLL_TIMEOUT_MS = 15000;

  async function launchJob(endpoint, bodyObj, initialStage) {
    if (state.activeJobId || state.jobLaunching) {
      showToast('当前已有任务运行中，请先等待完成或取消', 'warn');
      return;
    }
    if (state.sourceLoading) {
      showToast('正在载入新视频，请等待载入完成后再启动任务', 'warn');
      return;
    }
    const mySeq = ++state.jobLaunchSeq;
    const controller = new AbortController();
    let timedOut = false;
    let createdJobId = null;
    const timeoutId = window.setTimeout(() => {
      timedOut = true;
      if (state.jobLaunchController === controller) {
        state.jobLaunchAbortReason = 'timeout';
      }
      try {
        controller.abort();
      } catch {
        // ignore abort error
      }
    }, JOB_LAUNCH_TIMEOUT_MS);

    state.jobLaunching = true;
    state.jobLaunchController = controller;
    state.jobLaunchAbortReason = null;
    updateActionButtonsState();
    clearIslandTimers();
    hideJobErrorPanels();

    try {
      const res = await apiJson(endpoint, {
        method: 'POST',
        body: JSON.stringify(bodyObj),
        signal: controller.signal,
      });
      if (mySeq !== state.jobLaunchSeq) {
        if (res && res.job_id) {
          fetch(`/api/jobs/${encodeURIComponent(res.job_id)}/cancel`, { method: 'POST' }).catch(() => {});
        }
        return;
      }
      if (!res || !res.job_id) {
        throw new Error('服务端未返回有效的任务 ID');
      }
      createdJobId = res.job_id;
      state.activeJobId = res.job_id;
      state.activeJobKind = res.kind;
      state.jobLaunching = false;
      state.jobLaunchController = null;
      updateActionButtonsState();
      scheduleGpuPoll();
      updateJobProgressUI({
        progress: { percent: 0, stage: initialStage, message: '任务已提交，等待计算管线响应...', current: 0, total: 0, fps: 0, eta_sec: null },
        elapsed_sec: 0,
      });
      startJobPolling(res.job_id, initialStage, mySeq);
    } catch (err) {
      if (mySeq !== state.jobLaunchSeq) {
        return;
      }
      if (createdJobId && state.activeJobId === createdJobId) {
        state.activeJobId = null;
        state.activeJobKind = null;
        fetch(`/api/jobs/${encodeURIComponent(createdJobId)}/cancel`, { method: 'POST' }).catch(() => {});
        scheduleGpuPoll();
      }
      state.jobLaunching = false;
      state.jobLaunchController = null;
      const isAbort = Boolean(err && (err.name === 'AbortError' || controller.signal.aborted));
      if (isAbort && !timedOut && state.jobLaunchAbortReason === 'video_switch') {
        return;
      }
      const errMsg = timedOut
        ? '启动任务请求超时（超过 30s 无响应），请检查后端服务状态后重试'
        : (formatErrorDetail(err) || '启动请求失败');
      showToast(`启动任务失败：${errMsg}`, 'error', 6000);
      resetJobProgressUI('error', '任务启动失败', errMsg, initialStage);
    } finally {
      clearTimeout(timeoutId);
      if (mySeq === state.jobLaunchSeq) {
        if (state.jobLaunchController === controller) {
          state.jobLaunchController = null;
        }
        state.jobLaunching = false;
        updateActionButtonsState();
      }
    }
  }

  function startJobPolling(jobId, initialStage = '', launchSeq = null) {
    if (state.jobPollTimer) {
      clearTimeout(state.jobPollTimer);
      state.jobPollTimer = null;
    }
    let lastStage = initialStage || '';
    let consecutiveErrors = 0;
    const isStale = () => (
      state.activeJobId !== jobId ||
      (launchSeq !== null && state.jobLaunchSeq !== launchSeq)
    );

    const pollOnce = async () => {
      if (isStale()) return;
      const pollController = new AbortController();
      const pollTimeoutId = window.setTimeout(() => {
        try {
          pollController.abort();
        } catch {
          // ignore abort error
        }
      }, JOB_POLL_TIMEOUT_MS);
      try {
        const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`, {
          signal: pollController.signal,
        });
        if (isStale()) return;
        consecutiveErrors = 0;

        if (job && job.progress && job.progress.stage) {
          lastStage = job.progress.stage;
        }

        if (job.status === 'running' || job.status === 'queued' || job.status === 'pending') {
          updateJobProgressUI(job);
          state.jobPollTimer = setTimeout(pollOnce, 400);
          return;
        }

        // 任务结束
        const finishedKind = job.kind || state.activeJobKind;
        state.activeJobId = null;
        state.activeJobKind = null;
        state.jobPollTimer = null;
        scheduleGpuPoll();

        if (job.status === 'succeeded') {
          updateJobProgressUI({
            ...job,
            progress: { ...(job.progress || {}), percent: 100.0, stage: '已完成' },
          });
          const doneSeq = state.jobLaunchSeq;
          state.jobResetTimer = window.setTimeout(() => {
            state.jobResetTimer = null;
            if (
              !state.activeJobId &&
              !state.jobLaunching &&
              state.jobLaunchSeq === doneSeq &&
              dom.dynamicIsland.dataset.state !== 'error'
            ) {
              resetJobProgressUI('idle', '任务已完成');
            }
          }, 450);

          if (finishedKind === 'scan' && job.scan_result) {
            renderScanResult(job.scan_result);
            showToast('选区快速扫描完成，已生成回合与机位分布', 'success');
          } else if (job.report) {
            loadReport(job.report, job.job_id);
            showToast(finishedKind === 'demo' ? '双人合成演示生成完成' : '完整动作分析已生成', 'success');
            switchView('review');
          }
        } else if (job.status === 'cancelled') {
          resetJobProgressUI('idle', '任务已取消');
          showToast('任务已取消', 'warn');
        } else {
          const errText = formatErrorDetail(job.error) || (job.progress && job.progress.message) || '未知错误';
          const failedStage = (job.progress && job.progress.stage) || lastStage;
          resetJobProgressUI('error', '任务失败', errText, failedStage);
          showToast(`任务执行失败：${errText}`, 'error', 6000);
        }
      } catch (err) {
        if (isStale()) return;
        consecutiveErrors += 1;
        const isPollTimeout = Boolean(err && err.name === 'AbortError');
        const isClientHttpErr = Boolean(err && err.httpStatus >= 400 && err.httpStatus < 500);
        const isServerOrParseErr = Boolean(err && (err.httpStatus >= 500 || err.isParseError));
        const maxAttempts = isClientHttpErr ? 1 : ((isServerOrParseErr || isPollTimeout) ? 2 : 4);

        if (consecutiveErrors >= maxAttempts) {
          state.activeJobId = null;
          state.activeJobKind = null;
          state.jobPollTimer = null;
          scheduleGpuPoll();
          if (!err || err.httpStatus !== 404) {
            fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' }).catch(() => {});
          }
          const errText = isPollTimeout
            ? '轮询任务状态超时，请检查后端服务响应'
            : (formatErrorDetail(err) || '轮询任务状态异常');
          resetJobProgressUI('error', '任务状态异常', errText, lastStage);
          showToast(`任务状态异常：${errText}`, 'error', 6000);
          return;
        }
        state.jobPollTimer = setTimeout(pollOnce, 600);
      } finally {
        clearTimeout(pollTimeoutId);
      }
    };

    state.jobPollTimer = setTimeout(pollOnce, 280);
  }

  async function cancelActiveJob() {
    if (!state.activeJobId) return;
    const jid = state.activeJobId;
    try {
      await apiJson(`/api/jobs/${encodeURIComponent(jid)}/cancel`, { method: 'POST' });
      showToast('已发送取消指令，正在安全终止任务...', 'warn');
    } catch (err) {
      showToast(`取消任务失败：${err.message}`, 'error');
    }
  }

  // ========================================================================
  // 视图 02：逐拍复盘（标注视频 + 单拍循环慢放 + 纵向时间轴导轨）
  // ========================================================================

  function normalizePlayersView(report) {
    if (Array.isArray(report.players_view) && report.players_view.length > 0) {
      return report.players_view;
    }
    if (Array.isArray(report.players) && report.players.length > 0) {
      return report.players.map((p) => ({
        player_id: p.player_id,
        coach: p.coach || '',
        strokes: (p.strokes || []).map((s, idx) => ({
          stroke_number: idx + 1,
          label: s.label,
          technique: s.technique,
          technique_zh: s.technique_zh || s.technique || '未知',
          technique_confidence: s.technique_confidence || 0,
          technique_source_label: s.technique_source || '本地规则',
          technique_evidence: s.technique_evidence || '',
          technique_advice: s.technique_advice || '',
          impact_source: s.impact_source || 'wrist_peak',
          raw_impact_frame: s.raw_impact_frame,
          impact_frame: s.impact_frame,
          scene_id: s.scene_id,
          rally_id: s.rally_id,
          orig_start_sec: s.start_frame / (report.fps || 30),
          orig_impact_sec: s.impact_frame / (report.fps || 30),
          orig_end_sec: s.end_frame / (report.fps || 30),
          export_start_sec: s.start_frame / (report.fps || 30),
          export_impact_sec: s.impact_frame / (report.fps || 30),
          export_end_sec: s.end_frame / (report.fps || 30),
          comparison_lines: [],
          phase_distances: {},
          feature_distances: {},
        })),
        metric_rows: [],
        technique_distribution: [],
        csv_url: report.urls && report.urls.csv,
        chart_url: report.urls && report.urls.chart,
      }));
    }
    return [];
  }

  function loadReport(report, jobId) {
    state.report = report;
    state.reportJobId = jobId;
    state.activePlayerIndex = 0;
    state.selectedStrokeNumber = null;
    state.strokeLoopRange = null;

    dom.reviewReadyDot.hidden = false;
    dom.reviewEmptyState.hidden = true;
    dom.reviewWorkspace.hidden = false;
    dom.tacticsEmptyState.hidden = true;
    dom.tacticsWorkspace.hidden = false;

    // 绑定标注视频流
    const videoUrl = report.urls && report.urls.annotated_video;
    if (videoUrl) {
      dom.reviewVideo.src = videoUrl;
      dom.reviewVideo.load();
    }

    renderReviewOverview();
    renderPlayerTabs();
    populateReviewFilters();
    renderReviewPlayerContent();
    renderTacticsView();
  }

  function getActivePlayerView() {
    if (!state.report) return null;
    const views = normalizePlayersView(state.report);
    if (!views.length) return null;
    const idx = clamp(state.activePlayerIndex, 0, views.length - 1);
    return views[idx];
  }

  function renderReviewOverview() {
    const lines = Array.isArray(state.report.overview_lines) ? state.report.overview_lines : [];
    dom.reviewOverviewStrip.innerHTML = lines
      .slice(0, 6)
      .map((line) => `<span class="overview-pill">${escapeHtml(line)}</span>`)
      .join('');
  }

  function renderPlayerTabs() {
    const views = normalizePlayersView(state.report);
    const html = views.map((pv, idx) => `
      <button type="button" class="mini-seg ${idx === state.activePlayerIndex ? 'active' : ''}" data-pidx="${idx}">
        ${pv.player_id} 号球员 (${(pv.strokes || []).length} 拍)
      </button>
    `).join('');

    dom.reviewPlayerTabs.innerHTML = html;
    dom.tacticsPlayerTabs.innerHTML = html;
  }

  function switchActivePlayer(idx) {
    state.activePlayerIndex = idx;
    state.selectedStrokeNumber = null;
    state.strokeLoopRange = null;
    renderPlayerTabs();
    populateReviewFilters();
    renderReviewPlayerContent();
    renderTacticsView();
  }

  function populateReviewFilters() {
    const pv = getActivePlayerView();
    const strokes = (pv && Array.isArray(pv.strokes)) ? pv.strokes : [];

    // 从 report.strokes 或 stroke 字段提取机位/回合
    const scenes = new Set();
    const rallies = new Set();
    const techs = new Set();

    strokes.forEach((s) => {
      if (s.scene_id != null) scenes.add(String(s.scene_id));
      if (s.rally_id != null) rallies.add(String(s.rally_id));
      if (s.technique_zh) techs.add(s.technique_zh);
    });

    if (scenes.size === 0 && Array.isArray(state.report.scenes)) {
      state.report.scenes.forEach((sc) => scenes.add(String(sc.scene_id)));
    }
    if (rallies.size === 0 && Array.isArray(state.report.rallies)) {
      state.report.rallies.forEach((rl) => rallies.add(String(rl.rally_id)));
    }

    dom.filterScene.innerHTML = `<option value="all">全部机位</option>` +
      Array.from(scenes).map((id) => `<option value="${escapeHtml(id)}">机位 #${escapeHtml(id)}</option>`).join('');
    dom.filterRally.innerHTML = `<option value="all">全部回合</option>` +
      Array.from(rallies).map((id) => `<option value="${escapeHtml(id)}">回合 #${escapeHtml(id)}</option>`).join('');
    dom.filterTech.innerHTML = `<option value="all">全部技术细类</option>` +
      Array.from(techs).map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t)}</option>`).join('');
  }

  function getFilteredStrokes(pv) {
    const strokes = (pv && Array.isArray(pv.strokes)) ? pv.strokes : [];
    const scVal = dom.filterScene.value;
    const rlVal = dom.filterRally.value;
    const techVal = dom.filterTech.value;

    // 若 stroke 自身缺 scene_id / rally_id，尝试从 metric_rows 同索引补充
    const mRows = (pv && Array.isArray(pv.metric_rows)) ? pv.metric_rows : [];

    return strokes.filter((s, idx) => {
      const mRow = mRows[idx] || {};
      const sid = s.scene_id != null ? String(s.scene_id) : (mRow['机位'] && mRow['机位'] !== '—' ? String(mRow['机位']) : null);
      const rid = s.rally_id != null ? String(s.rally_id) : (mRow['回合'] && mRow['回合'] !== '—' ? String(mRow['回合']) : null);
      if (scVal !== 'all' && sid !== scVal) return false;
      if (rlVal !== 'all' && rid !== rlVal) return false;
      if (techVal !== 'all' && s.technique_zh !== techVal) return false;
      return true;
    });
  }

  function classifyTechniqueBadge(stroke) {
    const code = (stroke.technique || stroke.label || '').toLowerCase();
    if (code.startsWith('forehand')) return 'cat-forehand';
    if (code.startsWith('backhand')) return 'cat-backhand';
    if (['chop', 'block', 'lob'].includes(code)) return 'cat-defense';
    return 'cat-other';
  }

  function renderReviewPlayerContent() {
    const pv = getActivePlayerView();
    if (!pv) {
      dom.strokeRailCount.textContent = '0 拍';
      dom.strokeTimelineRail.innerHTML = '<p class="empty-desc">暂无球员逐拍数据</p>';
      dom.coachFocusCard.hidden = true;
      return;
    }

    // 教练焦点卡
    if (pv.coach && pv.coach.trim()) {
      dom.coachFocusCard.hidden = false;
      dom.coachFocusTitle.textContent = `${pv.player_id} 号球员 · 教练深度点评`;
      dom.coachFocusBody.textContent = pv.coach.trim();
    } else {
      dom.coachFocusCard.hidden = true;
    }

    const strokes = getFilteredStrokes(pv);
    dom.strokeRailCount.textContent = `${strokes.length} 拍`;

    if (strokes.length === 0) {
      dom.strokeTimelineRail.innerHTML = '<p class="empty-desc" style="padding:18px 0;">当前筛选条件下无匹配拍次</p>';
      return;
    }

    if (state.selectedStrokeNumber == null || !strokes.some((s) => s.stroke_number === state.selectedStrokeNumber)) {
      state.selectedStrokeNumber = strokes[0].stroke_number;
    }

    dom.strokeTimelineRail.innerHTML = strokes.map((s) => {
      const active = s.stroke_number === state.selectedStrokeNumber;
      const catCls = classifyTechniqueBadge(s);
      const confPct = `${Math.round((Number(s.technique_confidence) || 0) * 100)}%`;
      const isBallContact = s.impact_source === 'ball_contact';
      const impactText = isBallContact ? '球路触拍' : '腕速峰值';
      const origTime = s.orig_impact_sec != null ? formatTimecode(s.orig_impact_sec)
        : (s.orig_start_sec != null ? formatTimecode(s.orig_start_sec) : '--');

      let detailHtml = '';
      if (active) {
        const compLines = Array.isArray(s.comparison_lines) && s.comparison_lines.length
          ? `<div class="detail-line"><span class="detail-k">动作对比建议</span><span class="detail-v">${s.comparison_lines.map(escapeHtml).join('；')}</span></div>`
          : '';

        const phaseBars = renderPhaseErrorBars(s.phase_distances);
        const featBars = renderFeatureErrorBars(s.feature_distances);

        detailHtml = `
          <div class="rail-detail">
            <div class="detail-line">
              <span class="detail-k">判定来源与触拍校核</span>
              <span class="detail-v mono">${escapeHtml(s.technique_source_label || '本地规则')} · 帧 ${s.raw_impact_frame ?? '--'} -> ${s.impact_frame ?? '--'} (${impactText})</span>
            </div>
            ${s.technique_evidence ? `<div class="detail-line"><span class="detail-k">判定依据</span><span class="detail-v">${escapeHtml(s.technique_evidence)}</span></div>` : ''}
            ${s.technique_advice ? `<div class="detail-line"><span class="detail-k">技术建议</span><span class="detail-v">${escapeHtml(s.technique_advice)}</span></div>` : ''}
            ${compLines}
            ${phaseBars}
            ${featBars}
          </div>
        `;
      }

      return `
        <div class="rail-item ${active ? 'active' : ''}" data-stroke-num="${s.stroke_number}">
          <span class="rail-node"></span>
          <div class="rail-row-main">
            <span class="stroke-seq mono">#${String(s.stroke_number).padStart(2, '0')}</span>
            <span class="stroke-tc mono">${origTime}</span>
            <span class="tech-badge ${catCls}">${escapeHtml(s.technique_zh || s.label || '未知')}</span>
            <span class="impact-tag ${isBallContact ? 'ball-verified' : ''}">${impactText}</span>
            <span class="conf-pill mono">${confPct}</span>
          </div>
          ${detailHtml}
        </div>
      `;
    }).join('');

    const currentStroke = strokes.find((s) => s.stroke_number === state.selectedStrokeNumber);
    if (currentStroke) {
      updateStrokeLoopRange(currentStroke, false);
    }
  }

  function renderPhaseErrorBars(phaseDistances) {
    if (!phaseDistances || typeof phaseDistances !== 'object') return '';
    const entries = Object.entries(phaseDistances);
    if (!entries.length) return '';

    const rows = entries.map(([phase, feats]) => {
      let val = 0;
      if (typeof feats === 'number') {
        val = feats;
      } else if (feats && typeof feats === 'object') {
        const nums = Object.values(feats).filter((v) => Number.isFinite(v));
        val = nums.length ? nums.reduce((a, b) => a + b, 0) / nums.length : 0;
      }
      const pct = clamp(val * 38, 4, 100);
      return `
        <div class="bar-row">
          <span class="bar-row-label">${escapeHtml(PHASE_LABELS[phase] || phase)}</span>
          <div class="bar-track"><div class="bar-fill ${val > 1.5 ? 'high-err' : ''}" style="width:${pct}%"></div></div>
          <span class="bar-row-val mono">${val.toFixed(2)}</span>
        </div>
      `;
    }).join('');

    return `<div class="detail-line"><span class="detail-k">DTW 阶段误差</span><div class="detail-bars">${rows}</div></div>`;
  }

  function renderFeatureErrorBars(featureDistances) {
    if (!featureDistances || typeof featureDistances !== 'object') return '';
    const entries = Object.entries(featureDistances)
      .filter(([, v]) => Number.isFinite(v))
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6);
    if (!entries.length) return '';

    const maxVal = Math.max(1.5, ...entries.map(([, v]) => v));
    const rows = entries.map(([key, val]) => {
      const pct = clamp((val / maxVal) * 100, 4, 100);
      return `
        <div class="bar-row">
          <span class="bar-row-label">${escapeHtml(FEATURE_LABELS[key] || key)}</span>
          <div class="bar-track"><div class="bar-fill ${val > 1.5 ? 'high-err' : ''}" style="width:${pct}%"></div></div>
          <span class="bar-row-val mono">${val.toFixed(2)}</span>
        </div>
      `;
    }).join('');

    return `<div class="detail-line"><span class="detail-k">关键关节误差分布</span><div class="detail-bars">${rows}</div></div>`;
  }

  function getStrokeSeekBounds(stroke) {
    const start = stroke.export_start_sec != null ? stroke.export_start_sec : stroke.orig_start_sec;
    const end = stroke.export_end_sec != null ? stroke.export_end_sec : stroke.orig_end_sec;
    if (start == null) return null;
    const safeEnd = end != null && end > start ? end : start + 1.2;
    return [Math.max(0, start), safeEnd];
  }

  function updateStrokeLoopRange(stroke, shouldSeek = true) {
    const bounds = getStrokeSeekBounds(stroke);
    state.strokeLoopRange = bounds;

    if (bounds && state.strokeLoopEnabled) {
      dom.reviewLoopIndicator.hidden = false;
      dom.reviewLoopRangeText.textContent = `单拍 #${stroke.stroke_number} 循环 ${formatTimecode(bounds[0])} - ${formatTimecode(bounds[1])}`;
    } else {
      dom.reviewLoopIndicator.hidden = true;
    }

    if (shouldSeek && bounds && dom.reviewVideo.src) {
      dom.reviewVideo.currentTime = bounds[0];
      dom.reviewTimecode.textContent = formatTimecode(bounds[0]);
      if (state.strokeLoopEnabled) {
        dom.reviewVideo.play().catch(() => {});
      }
    }
  }

  function selectStrokeByNumber(strokeNum, seekNow = true) {
    const pv = getActivePlayerView();
    if (!pv) return;
    const stroke = (pv.strokes || []).find((s) => s.stroke_number === strokeNum);
    if (!stroke) return;
    state.selectedStrokeNumber = strokeNum;
    renderReviewPlayerContent();
    updateStrokeLoopRange(stroke, seekNow);

    // 滚动该拍到可见区
    const activeEl = dom.strokeTimelineRail.querySelector(`.rail-item[data-stroke-num="${strokeNum}"]`);
    if (activeEl) {
      activeEl.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  }

  function tickReviewLoop() {
    if (state.strokeLoopEnabled && state.strokeLoopRange && !dom.reviewVideo.paused) {
      const [s, e] = state.strokeLoopRange;
      if (dom.reviewVideo.currentTime >= e || dom.reviewVideo.currentTime < s - 0.15) {
        dom.reviewVideo.currentTime = s;
      }
    }
    state.loopRafId = requestAnimationFrame(tickReviewLoop);
  }

  function bindReviewInteractions() {
    dom.reviewPlayerTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('.mini-seg');
      if (!btn) return;
      switchActivePlayer(Number(btn.dataset.pidx));
    });
    dom.tacticsPlayerTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('.mini-seg');
      if (!btn) return;
      switchActivePlayer(Number(btn.dataset.pidx));
    });

    [dom.filterScene, dom.filterRally, dom.filterTech].forEach((sel) => {
      sel.addEventListener('change', renderReviewPlayerContent);
    });

    dom.strokeTimelineRail.addEventListener('click', (e) => {
      const item = e.target.closest('.rail-item');
      if (!item) return;
      selectStrokeByNumber(Number(item.dataset.strokeNum), true);
    });

    dom.revPlayToggle.addEventListener('click', () => {
      if (!dom.reviewVideo.src) return;
      if (dom.reviewVideo.paused) dom.reviewVideo.play().catch(() => {});
      else dom.reviewVideo.pause();
    });

    dom.revStepBackFrame.addEventListener('click', () => {
      if (!state.report) return;
      dom.reviewVideo.pause();
      const dt = 1 / (Number(state.report.fps) || 30);
      dom.reviewVideo.currentTime = Math.max(0, (dom.reviewVideo.currentTime || 0) - dt);
    });

    dom.revStepFwdFrame.addEventListener('click', () => {
      if (!state.report) return;
      dom.reviewVideo.pause();
      const dt = 1 / (Number(state.report.fps) || 30);
      dom.reviewVideo.currentTime = (dom.reviewVideo.currentTime || 0) + dt;
    });

    dom.reviewRateGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.mini-seg');
      if (!btn) return;
      const rate = parseFloat(btn.dataset.rate) || 1;
      dom.reviewVideo.playbackRate = rate;
      dom.reviewRateGroup.querySelectorAll('.mini-seg').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
    });

    dom.chkStrokeLoop.addEventListener('change', () => {
      state.strokeLoopEnabled = dom.chkStrokeLoop.checked;
      if (state.strokeLoopEnabled && dom.reviewVideo.playbackRate >= 1) {
        dom.reviewVideo.playbackRate = 0.5;
        dom.reviewRateGroup.querySelectorAll('.mini-seg').forEach((b) => {
          b.classList.toggle('active', parseFloat(b.dataset.rate) === 0.5);
        });
      }
      const pv = getActivePlayerView();
      const stroke = pv && (pv.strokes || []).find((s) => s.stroke_number === state.selectedStrokeNumber);
      if (stroke) {
        updateStrokeLoopRange(stroke, state.strokeLoopEnabled);
      } else {
        dom.reviewLoopIndicator.hidden = true;
      }
    });

    dom.reviewVideo.addEventListener('play', () => {
      dom.revIconPlay.hidden = true;
      dom.revIconPause.hidden = false;
    });
    dom.reviewVideo.addEventListener('pause', () => {
      dom.revIconPlay.hidden = false;
      dom.revIconPause.hidden = true;
    });
    dom.reviewVideo.addEventListener('timeupdate', () => {
      dom.reviewTimecode.textContent = formatTimecode(dom.reviewVideo.currentTime || 0);
      if (state.strokeLoopEnabled && state.strokeLoopRange && !dom.reviewVideo.paused) {
        const [s, e] = state.strokeLoopRange;
        if (dom.reviewVideo.currentTime >= e) {
          dom.reviewVideo.currentTime = s;
        }
      }
    });

    state.loopRafId = requestAnimationFrame(tickReviewLoop);
  }

  // ========================================================================
  // 视图 03：技战术与诊断（100% 原生 SVG 图表 + 全量指标表 + 产物下载）
  // ========================================================================

  function renderTacticsView() {
    if (!state.report) return;
    const pv = getActivePlayerView();
    renderArtifactDownloads(pv);
    renderTechDistributionSvg(pv);
    renderTrendSvg(pv);
    renderBallTrajectoryAndDiagnostics();
    renderPerformanceAndTimings();
    renderFullMetricsTable(pv);
  }

  function renderArtifactDownloads(pv) {
    const urls = state.report.urls || {};
    const dlIcon = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>`;
    const items = [
      { key: 'annotated_video', label: '标注视频 MP4', url: urls.annotated_video },
      { key: 'html', label: 'HTML 报告', url: urls.html },
      { key: 'markdown', label: 'Markdown', url: urls.markdown },
      { key: 'json', label: 'JSON 数据', url: urls.json },
      { key: 'player_csv', label: pv ? `${pv.player_id}号 CSV` : '球员 CSV', url: pv && pv.csv_url },
      { key: 'csv', label: '总表 CSV', url: urls.csv },
      { key: 'chart', label: '分析图表 PNG', url: (pv && pv.chart_url) || urls.chart },
    ].filter((it) => Boolean(it.url));

    dom.artifactDownloads.innerHTML = items.map((it) => `
      <a class="download-pill" href="${escapeHtml(it.url)}" download target="_blank" rel="noopener">
        ${dlIcon}
        <span>${escapeHtml(it.label)}</span>
      </a>
    `).join('');
  }

  function renderTechDistributionSvg(pv) {
    let dist = (pv && Array.isArray(pv.technique_distribution)) ? pv.technique_distribution : [];
    if (!dist.length && pv && Array.isArray(pv.strokes) && pv.strokes.length) {
      const map = new Map();
      pv.strokes.forEach((s) => {
        const name = s.technique_zh || s.label || '未知';
        const arr = map.get(name) || [];
        arr.push(Number(s.technique_confidence) || 0);
        map.set(name, arr);
      });
      dist = Array.from(map.entries())
        .sort((a, b) => b[1].length - a[1].length)
        .map(([name, arr]) => ({
          '技术细类': name,
          '拍数': arr.length,
          '平均置信度': `${Math.round((arr.reduce((x, y) => x + y, 0) / arr.length) * 100)}%`,
        }));
    }

    const total = dist.reduce((acc, r) => acc + (Number(r['拍数']) || 0), 0);
    dom.techTotalBadge.textContent = `${total} 拍`;

    if (!dist.length) {
      dom.svgTechChart.innerHTML = '<p class="empty-desc">暂无技术细类统计</p>';
      dom.techTableWrap.innerHTML = '';
      return;
    }

    const maxCount = Math.max(1, ...dist.map((r) => Number(r['拍数']) || 0));
    const rowH = 26;
    const padTop = 8;
    const labelW = 108;
    const rightPad = 78;
    const svgW = 540;
    const barMaxW = svgW - labelW - rightPad;
    const svgH = padTop * 2 + dist.length * rowH;

    const palette = ['#10B981', '#06B6D4', '#34D399', '#38BDF8', '#F59E0B', '#A78BFA'];

    const rowsSvg = dist.map((row, idx) => {
      const y = padTop + idx * rowH;
      const count = Number(row['拍数']) || 0;
      const barW = Math.max(6, (count / maxCount) * barMaxW);
      const color = palette[idx % palette.length];
      const name = row['技术细类'] || '未知';
      const conf = row['平均置信度'] || '--';
      return `
        <g>
          <text x="${labelW - 10}" y="${y + 15}" text-anchor="end" fill="#CBD5E1" font-size="11.5">${escapeHtml(name)}</text>
          <rect x="${labelW}" y="${y + 5}" width="${barMaxW}" height="12" rx="6" fill="rgba(255,255,255,0.045)" />
          <rect x="${labelW}" y="${y + 5}" width="${barW.toFixed(1)}" height="12" rx="6" fill="${color}" fill-opacity="0.88" />
          <text x="${labelW + barMaxW + 10}" y="${y + 15}" fill="#F3F5F8" font-size="11" font-family="JetBrains Mono, Consolas, monospace">${count} 拍 · ${escapeHtml(conf)}</text>
        </g>
      `;
    }).join('');

    dom.svgTechChart.innerHTML = `<svg viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="技术细类分布条形图">${rowsSvg}</svg>`;

    dom.techTableWrap.innerHTML = `
      <table class="mini-table">
        <thead><tr><th>技术细类</th><th>拍数</th><th>占比</th><th>平均置信度</th></tr></thead>
        <tbody>
          ${dist.map((r) => {
            const c = Number(r['拍数']) || 0;
            const share = total > 0 ? `${((c / total) * 100).toFixed(1)}%` : '0.0%';
            return `<tr>
              <td>${escapeHtml(r['技术细类'])}</td>
              <td class="mono">${c}</td>
              <td class="mono">${share}</td>
              <td class="mono">${escapeHtml(r['平均置信度'] || '--')}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>
    `;
  }

  function extractSeriesForPlayer(pv, metricKey) {
    const meta = TREND_METRIC_META[metricKey] || TREND_METRIC_META.wrist_peak_speed;
    const strokes = (pv && Array.isArray(pv.strokes)) ? pv.strokes : [];
    const mRows = (pv && Array.isArray(pv.metric_rows)) ? pv.metric_rows : [];

    // 同时尝试从 report.players[idx].metrics 取原始数值
    const rawPlayers = Array.isArray(state.report.players) ? state.report.players : [];
    const rawPlayer = rawPlayers.find((p) => pv && p.player_id === pv.player_id) || rawPlayers[state.activePlayerIndex];
    const rawMetrics = (rawPlayer && Array.isArray(rawPlayer.metrics))
      ? rawPlayer.metrics
      : (Array.isArray(state.report.metrics) ? state.report.metrics : []);

    const len = Math.max(strokes.length, mRows.length, rawMetrics.length);
    const points = [];

    for (let i = 0; i < len; i++) {
      let val = null;
      if (rawMetrics[i] && rawMetrics[i][metricKey] != null && Number.isFinite(Number(rawMetrics[i][metricKey]))) {
        val = Number(rawMetrics[i][metricKey]);
      } else if (mRows[i] && mRows[i][meta.tableCol] != null && mRows[i][meta.tableCol] !== '—') {
        const parsed = parseFloat(mRows[i][meta.tableCol]);
        if (Number.isFinite(parsed)) val = parsed;
      }
      const strokeNum = strokes[i] ? strokes[i].stroke_number : (i + 1);
      const tech = strokes[i] ? (strokes[i].technique_zh || strokes[i].label) : ((mRows[i] && mRows[i]['技术细类']) || '');
      points.push({ index: i, strokeNum, tech, value: val });
    }
    return { meta, points };
  }

  function renderTrendSvg(pv) {
    const { meta, points } = extractSeriesForPlayer(pv, state.trendMetric);
    const valid = points.filter((p) => p.value != null);
    dom.trendTooltip.hidden = true;

    if (!valid.length) {
      dom.svgTrendChart.innerHTML = '<p class="empty-desc">该指标暂无有效采样值</p>';
      return;
    }

    const svgW = 540;
    const svgH = 220;
    const padL = 48;
    const padR = 18;
    const padT = 18;
    const padB = 30;
    const plotW = svgW - padL - padR;
    const plotH = svgH - padT - padB;

    const vals = valid.map((p) => p.value);
    let minV = Math.min(...vals);
    let maxV = Math.max(...vals);
    if (state.trendChartMode === 'bar') minV = Math.min(0, minV);
    if (Math.abs(maxV - minV) < 1e-6) {
      maxV = minV + 1;
    } else {
      const margin = (maxV - minV) * 0.12;
      maxV += margin;
      if (state.trendChartMode !== 'bar') minV -= margin;
    }

    const xAt = (i) => {
      if (points.length <= 1) return padL + plotW / 2;
      return padL + (i / (points.length - 1)) * plotW;
    };
    const yAt = (v) => padT + plotH - ((v - minV) / (maxV - minV)) * plotH;

    // 水平参考网格线（4 条）
    const gridSvg = [0, 0.33, 0.66, 1].map((r) => {
      const y = padT + plotH * (1 - r);
      const val = minV + (maxV - minV) * r;
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${svgW - padR}" y2="${y.toFixed(1)}" stroke="rgba(255,255,255,0.06)" stroke-width="1" />
        <text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#646D7C" font-size="10" font-family="JetBrains Mono, Consolas, monospace">${val.toFixed(val >= 10 ? 0 : 2)}</text>
      `;
    }).join('');

    let seriesSvg = '';
    if (state.trendChartMode === 'bar') {
      const step = plotW / Math.max(1, points.length);
      const barW = clamp(step * 0.56, 6, 26);
      seriesSvg = points.map((p, idx) => {
        if (p.value == null) return '';
        const cx = padL + step * (idx + 0.5);
        const y = yAt(p.value);
        const h = Math.max(2, padT + plotH - y);
        return `
          <rect class="trend-pt" data-stroke-num="${p.strokeNum}" data-val="${p.value.toFixed(3)}" data-tech="${escapeHtml(p.tech)}"
            x="${(cx - barW / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3"
            fill="url(#mttGradBar)" style="cursor:pointer" />
          <text x="${cx.toFixed(1)}" y="${svgH - 10}" text-anchor="middle" fill="#646D7C" font-size="9.5" font-family="JetBrains Mono, Consolas, monospace">#${p.strokeNum}</text>
        `;
      }).join('');
    } else {
      const validCoords = points.filter((p) => p.value != null).map((p) => [xAt(p.index), yAt(p.value), p]);
      const lineD = validCoords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ');
      const areaD = `${lineD} L ${validCoords[validCoords.length - 1][0].toFixed(1)} ${(padT + plotH).toFixed(1)} L ${validCoords[0][0].toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;

      const dots = validCoords.map(([x, y, p]) => `
        <circle class="trend-pt" data-stroke-num="${p.strokeNum}" data-val="${p.value.toFixed(3)}" data-tech="${escapeHtml(p.tech)}"
          cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.5" fill="#06080B" stroke="#22D3EE" stroke-width="2" style="cursor:pointer" />
      `).join('');

      const xStep = Math.max(1, Math.ceil(points.length / 10));
      const xLabels = points.filter((_, idx) => idx % xStep === 0 || idx === points.length - 1).map((p) => `
        <text x="${xAt(p.index).toFixed(1)}" y="${svgH - 10}" text-anchor="middle" fill="#646D7C" font-size="9.5" font-family="JetBrains Mono, Consolas, monospace">#${p.strokeNum}</text>
      `).join('');

      seriesSvg = `
        <path d="${areaD}" fill="url(#mttGradArea)" />
        <path d="${lineD}" fill="none" stroke="#10B981" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        ${dots}
        ${xLabels}
      `;
    }

    dom.svgTrendChart.innerHTML = `
      <svg viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="逐拍指标趋势图">
        <defs>
          <linearGradient id="mttGradArea" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#10B981" stop-opacity="0.28" />
            <stop offset="100%" stop-color="#06B6D4" stop-opacity="0.01" />
          </linearGradient>
          <linearGradient id="mttGradBar" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#22D3EE" stop-opacity="0.95" />
            <stop offset="100%" stop-color="#10B981" stop-opacity="0.65" />
          </linearGradient>
        </defs>
        ${gridSvg}
        ${seriesSvg}
      </svg>
    `;

    // 悬停提示与点击跳转复盘
    const panel = dom.svgTrendChart.closest('.diag-panel');
    dom.svgTrendChart.querySelectorAll('.trend-pt').forEach((node) => {
      node.addEventListener('mouseenter', (ev) => {
        const num = node.dataset.strokeNum;
        const val = node.dataset.val;
        const tech = node.dataset.tech;
        dom.trendTooltip.hidden = false;
        dom.trendTooltip.textContent = `#${num} ${tech} · ${meta.label}: ${val}${meta.unit}`;
        const pRect = panel.getBoundingClientRect();
        const left = clamp(ev.clientX - pRect.left + 12, 10, pRect.width - 210);
        const top = clamp(ev.clientY - pRect.top - 34, 8, pRect.height - 40);
        dom.trendTooltip.style.left = `${left}px`;
        dom.trendTooltip.style.top = `${top}px`;
      });
      node.addEventListener('mouseleave', () => {
        dom.trendTooltip.hidden = true;
      });
      node.addEventListener('click', () => {
        const num = Number(node.dataset.strokeNum);
        switchView('review');
        selectStrokeByNumber(num, true);
      });
    });
  }

  function renderBallTrajectoryAndDiagnostics() {
    const ball = state.report.ball;
    const court = state.report.court;

    if (!ball) {
      dom.ballRateBadge.textContent = '未启用球追踪';
      dom.ballSpinSummary.textContent = '本次分析未开启球追踪或无球轨迹观测';
      dom.svgBallChart.innerHTML = '<p class="empty-desc">无球路轨迹数据</p>';
      dom.ballDiagKpis.innerHTML = '';
      return;
    }

    const diag = ball.diagnostics || {};
    const totalF = Number(diag.total_frames) || 0;
    const detF = Number(diag.detected_frames) || 0;
    const rate = totalF > 0 ? ((detF / totalF) * 100).toFixed(1) : '0.0';
    dom.ballRateBadge.textContent = `检出率 ${rate}%`;

    const speedTxt = ball.speed_m_s != null
      ? `${Number(ball.speed_m_s).toFixed(1)} m/s`
      : (ball.speed_px_s != null ? `${Math.round(ball.speed_px_s)} px/s` : '速度待标定');
    dom.ballSpinSummary.textContent = `估计球速 ${speedTxt} · 旋转 ${ball.spin || 'unknown'}（${ball.spin_reason || '—'}）`;

    // 原生 SVG 球路散点与过网轨迹图
    const points = Array.isArray(ball.points) ? ball.points : [];
    const bounces = new Set(Array.isArray(ball.bounces) ? ball.bounces : []);
    const crossings = Array.isArray(ball.crossings) ? ball.crossings : [];

    const svgW = 540;
    const svgH = 210;
    const cal = ball.calibration || {};
    const srcW = (court && court.width) || cal.width || (points.length ? Math.max(...points.map((p) => p.x)) * 1.15 : 1920) || 1920;
    const srcH = (court && court.height) || cal.height || (points.length ? Math.max(...points.map((p) => p.y)) * 1.2 : 1080) || 1080;

    const sx = (x) => clamp((x / srcW) * svgW, 6, svgW - 6);
    const sy = (y) => clamp((y / srcH) * svgH, 6, svgH - 6);

    const parts = [];
    // 背景网格框
    parts.push(`<rect x="1" y="1" width="${svgW - 2}" height="${svgH - 2}" rx="8" fill="#0A0D12" stroke="rgba(255,255,255,0.06)" />`);

    // 球台线与球网线
    const tableY = (court && court.table_y != null) ? court.table_y : cal.table_y;
    const netX = (court && court.net_x != null) ? court.net_x : cal.net_x;
    const netTopY = (court && court.net_top_y != null) ? court.net_top_y : cal.net_top_y;

    if (court && Array.isArray(court.table_polygon) && court.table_polygon.length >= 3) {
      const polyPts = court.table_polygon.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');
      parts.push(`<polygon points="${polyPts}" fill="rgba(16,185,129,0.08)" stroke="rgba(16,185,129,0.45)" stroke-width="1.2" />`);
    } else if (tableY != null) {
      const ty = sy(tableY);
      parts.push(`<line x1="28" y1="${ty.toFixed(1)}" x2="${svgW - 28}" y2="${ty.toFixed(1)}" stroke="rgba(16,185,129,0.55)" stroke-width="1.8" />`);
    }

    if (netX != null) {
      const nx = sx(netX);
      const ny1 = netTopY != null ? sy(netTopY) : svgH * 0.42;
      const ny2 = tableY != null ? sy(tableY) : svgH * 0.68;
      parts.push(`<line x1="${nx.toFixed(1)}" y1="${ny1.toFixed(1)}" x2="${nx.toFixed(1)}" y2="${ny2.toFixed(1)}" stroke="#22D3EE" stroke-width="2" stroke-dasharray="3,2" />`);
      parts.push(`<text x="${(nx + 5).toFixed(1)}" y="${Math.max(14, ny1 + 8).toFixed(1)}" fill="#22D3EE" font-size="9.5" font-family="JetBrains Mono, Consolas, monospace">NET</text>`);
    }

    // 抽样渲染轨迹（避免超长视频 DOM 过载）
    const stride = Math.max(1, Math.floor(points.length / 260));
    let pathSeg = [];
    for (let i = 0; i < points.length; i += stride) {
      const pt = points[i];
      const prev = i > 0 ? points[i - stride] : null;
      const px = sx(pt.x);
      const py = sy(pt.y);
      if (prev && Math.abs(pt.frame_index - prev.frame_index) <= stride * 4) {
        pathSeg.push(`L ${px.toFixed(1)} ${py.toFixed(1)}`);
      } else {
        pathSeg.push(`M ${px.toFixed(1)} ${py.toFixed(1)}`);
      }
    }
    if (pathSeg.length) {
      parts.push(`<path d="${pathSeg.join(' ')}" fill="none" stroke="rgba(6,182,212,0.42)" stroke-width="1.3" />`);
    }

    for (let i = 0; i < points.length; i += stride) {
      const pt = points[i];
      const isBounce = bounces.has(pt.frame_index);
      const fill = isBounce ? '#F59E0B' : (pt.predicted ? '#64748B' : '#34D399');
      const r = isBounce ? 3.8 : (pt.predicted ? 1.8 : 2.3);
      parts.push(`<circle cx="${sx(pt.x).toFixed(1)}" cy="${sy(pt.y).toFixed(1)}" r="${r}" fill="${fill}" fill-opacity="0.88" />`);
    }

    // 过网事件计数角标
    parts.push(`<text x="12" y="18" fill="#9BA3B0" font-size="10" font-family="JetBrains Mono, Consolas, monospace">采样点 ${points.length} · 过网 ${crossings.length} 次 · 反弹 ${bounces.size} 次</text>`);

    dom.svgBallChart.innerHTML = `<svg viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="球路过网轨迹图">${parts.join('')}</svg>`;

    // 四重过滤诊断 KPI 面板
    const kpis = [
      { label: '球检出帧 / 总帧', val: `${detF} / ${totalF}`, cls: 'accent' },
      { label: 'ROI 局部找回', val: `${diag.roi_recovered ?? 0}`, cls: 'cyan' },
      { label: '包络外剔除', val: `${diag.envelope_rejected ?? 0}`, cls: '' },
      { label: '静态热点剔除', val: `${diag.static_rejected ?? 0}`, cls: '' },
      { label: '躯干误检剔除', val: `${diag.body_rejected ?? 0}`, cls: '' },
      { label: '动作无关剔除', val: `${diag.action_rejected ?? 0}`, cls: 'amber' },
    ];
    dom.ballDiagKpis.innerHTML = kpis.map((k) => `
      <div class="kpi-cell">
        <span class="kpi-label">${k.label}</span>
        <span class="kpi-val ${k.cls}">${k.val}</span>
      </div>
    `).join('');
  }

  function renderPerformanceAndTimings() {
    const meta = state.report.metadata || {};
    const timings = state.report.stage_timings || {};
    const entries = Object.entries(timings).filter(([, sec]) => Number.isFinite(Number(sec)));
    const totalSec = meta.total_seconds != null
      ? Number(meta.total_seconds)
      : entries.reduce((sum, [, s]) => sum + Number(s), 0);

    dom.perfTotalBadge.textContent = totalSec > 0 ? `总耗时 ${totalSec.toFixed(2)}s` : '--';

    const encoder = meta.video_encoder || meta.encoder || meta.encoder_backend || 'auto';
    const specs = [
      { label: '推理设备', val: shortenGpuName(meta.gpu_name) || (meta.pose_device || 'CPU').toUpperCase() },
      { label: '视频编码器', val: encoder },
      { label: '计算模式', val: `${meta.compute_mode || '--'} · B${meta.batch_size || '--'}` },
      { label: '姿态推理速率', val: meta.pose_fps != null ? `${Number(meta.pose_fps).toFixed(1)} FPS` : '--' },
      { label: '全流程吞吐', val: meta.total_fps != null ? `${Number(meta.total_fps).toFixed(1)} FPS` : '--' },
      { label: 'FP16 / 流水线', val: `${meta.fp16_active ? '开' : '关'} / ${meta.pipeline_active ? '开' : '关'}` },
    ];

    dom.perfSpecGrid.innerHTML = specs.map((s) => `
      <div class="kpi-cell">
        <span class="kpi-label">${s.label}</span>
        <span class="kpi-val" style="font-size:12.5px;">${escapeHtml(s.val)}</span>
      </div>
    `).join('');

    if (!entries.length) {
      dom.svgTimingChart.innerHTML = '<p class="empty-desc">暂无细分阶段耗时记录</p>';
      return;
    }

    const maxS = Math.max(0.01, ...entries.map(([, s]) => Number(s)));
    const sumS = Math.max(0.01, entries.reduce((acc, [, s]) => acc + Number(s), 0));
    const svgW = 540;
    const rowH = 26;
    const labelW = 128;
    const rightPad = 92;
    const barMaxW = svgW - labelW - rightPad;
    const svgH = 12 + entries.length * rowH;

    const bars = entries.map(([stage, sec], idx) => {
      const s = Number(sec);
      const y = 6 + idx * rowH;
      const w = Math.max(4, (s / maxS) * barMaxW);
      const share = ((s / sumS) * 100).toFixed(1);
      const color = idx % 2 === 0 ? '#06B6D4' : '#10B981';
      return `
        <g>
          <text x="${labelW - 10}" y="${y + 15}" text-anchor="end" fill="#CBD5E1" font-size="11">${escapeHtml(stage)}</text>
          <rect x="${labelW}" y="${y + 5}" width="${barMaxW}" height="11" rx="5.5" fill="rgba(255,255,255,0.045)" />
          <rect x="${labelW}" y="${y + 5}" width="${w.toFixed(1)}" height="11" rx="5.5" fill="${color}" fill-opacity="0.86" />
          <text x="${labelW + barMaxW + 10}" y="${y + 15}" fill="#F3F5F8" font-size="10.5" font-family="JetBrains Mono, Consolas, monospace">${s.toFixed(2)}s (${share}%)</text>
        </g>
      `;
    }).join('');

    dom.svgTimingChart.innerHTML = `<svg viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="阶段耗时分布图">${bars}</svg>`;
  }

  function renderFullMetricsTable(pv) {
    const rows = (pv && Array.isArray(pv.metric_rows)) ? pv.metric_rows : [];
    dom.metricRowCountBadge.textContent = `${rows.length} 行`;

    if (!rows.length) {
      dom.fullMetricsHead.innerHTML = '';
      dom.fullMetricsBody.innerHTML = '<tr><td style="padding:16px;color:#646D7C;">暂无逐拍指标记录</td></tr>';
      return;
    }

    const cols = Object.keys(rows[0]);
    const textCols = new Set(['类型', '技术细类', '判定来源', '校核']);
    const wrapCols = new Set(['判定依据', '技术建议']);

    dom.fullMetricsHead.innerHTML = `<tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join('')}</tr>`;
    dom.fullMetricsBody.innerHTML = rows.map((row, idx) => {
      const strokeNum = parseInt(row['拍次'], 10) || (idx + 1);
      const tds = cols.map((c) => {
        const val = row[c] == null ? '—' : String(row[c]);
        const cls = wrapCols.has(c) ? 'wrap-col' : (textCols.has(c) ? '' : 'num-col');
        return `<td class="${cls}">${escapeHtml(val)}</td>`;
      }).join('');
      return `<tr data-stroke-num="${strokeNum}">${tds}</tr>`;
    }).join('');
  }

  // ========================================================================
  // 参数区与全局事件绑定
  // ========================================================================

  function setComputeMode(mode, userAction = true) {
    state.computeMode = mode;
    if (userAction) state.userTouchedComputeMode = true;
    dom.computeModeGroup.querySelectorAll('.seg-opt').forEach((b) => {
      b.classList.toggle('active', b.dataset.val === mode);
    });
  }

  function inferLocalVisionSupport(provider, modelName) {
    if (provider === 'deepseek') return false;
    const lower = (modelName || '').trim().toLowerCase();
    if (!lower) return true;
    return !TEXT_ONLY_MODEL_PREFIXES.some((prefix) => lower.startsWith(prefix));
  }

  function evaluateVisionCapability() {
    const modelName = dom.inputApiModel.value.trim();
    const probe = state.apiProbe && state.apiProbe.provider === state.apiProvider ? state.apiProbe : null;

    let supportsVision;
    if (state.apiVisionCapableOverride !== null) {
      supportsVision = Boolean(state.apiVisionCapableOverride);
    } else if (
      probe &&
      probe.model_capabilities &&
      modelName &&
      Object.prototype.hasOwnProperty.call(probe.model_capabilities, modelName) &&
      typeof probe.model_capabilities[modelName]?.vision === 'boolean'
    ) {
      supportsVision = probe.model_capabilities[modelName].vision;
    } else if (
      probe &&
      typeof probe.supports_vision === 'boolean' &&
      (!probe.selected_model || probe.selected_model === modelName)
    ) {
      supportsVision = probe.supports_vision;
    } else {
      supportsVision = inferLocalVisionSupport(state.apiProvider, modelName);
    }

    const useProbeText = probe && (!probe.selected_model || probe.selected_model === modelName);
    const visionWarning = !supportsVision && useProbeText && probe.vision_warning
      ? probe.vision_warning
      : null;
    const lockedFeatures = !supportsVision
      ? (useProbeText && Array.isArray(probe.locked_features) && probe.locked_features.length
        ? probe.locked_features
        : ['API 关键帧台桌与球员看图标定', '多拍画面三联图视觉技术精判'])
      : [];
    const unlockedFeatures = useProbeText && Array.isArray(probe.unlocked_features) && probe.unlocked_features.length
      ? probe.unlocked_features
      : (supportsVision
        ? ['API 关键帧台桌与球员看图标定', '多拍画面三联图视觉技术精判', '15 类技术数值复核', 'AI 教练深度点评']
        : ['15 类技术数值复核', 'AI 教练深度点评']);

    return { supportsVision, visionWarning, lockedFeatures, unlockedFeatures };
  }

  function updateApiVisionUI() {
    const { supportsVision, visionWarning, lockedFeatures, unlockedFeatures } = evaluateVisionCapability();
    state.apiVisionSupported = supportsVision;

    const checkSvg = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>';
    const warnSvg = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>';

    if (supportsVision) {
      dom.apiVisionBanner.dataset.mode = 'vision';
      dom.apiVisionIcon.innerHTML = checkSvg;
      dom.apiVisionTitle.textContent = '多模态视觉已就绪 · 已解锁看图标定与视觉动作精判';
      dom.apiVisionDesc.hidden = true;
      dom.apiVisionFeatures.hidden = true;

      dom.chkApiCal.disabled = false;
      dom.rowApiCal.classList.remove('is-locked');
      dom.rowApiCal.title = '';
      dom.apiCalHint.textContent = '看图识别球桌透视轮廓与球员位置';
      dom.apiRefinerHint.textContent = '多模态三联图视觉精判 + 15 类数值复核';
    } else {
      dom.apiVisionBanner.dataset.mode = 'text-only';
      dom.apiVisionIcon.innerHTML = warnSvg;
      dom.apiVisionTitle.textContent = '当前模型仅支持纯文本 · 已锁定看图功能';
      dom.apiVisionDesc.hidden = false;
      dom.apiVisionDesc.textContent = visionWarning ||
        '当前模型无多模态图片输入能力，无法解锁「API 关键帧看图标定球桌与球员」与「画面三联图视觉精判」。台桌与球员将由本地 GPU 自动识别，API 仅执行「15 类技术数值复核」与「AI 教练深度点评」。';

      const pills = [
        ...lockedFeatures.map((f) => `<span class="feat-pill locked">已锁定：${escapeHtml(f)}</span>`),
        ...unlockedFeatures.map((f) => `<span class="feat-pill unlocked">可用：${escapeHtml(f)}</span>`),
      ];
      dom.apiVisionFeatures.innerHTML = pills.join('');
      dom.apiVisionFeatures.hidden = pills.length === 0;

      // 自动取消勾选并禁用 API 看图标定开关
      dom.chkApiCal.checked = false;
      dom.chkApiCal.disabled = true;
      dom.rowApiCal.classList.add('is-locked');
      dom.rowApiCal.title = '当前模型仅支持纯文本，已自动锁定看图标定功能';
      dom.apiCalHint.textContent = '纯文本模型不可用，已自动切换由本地 GPU 识别台网';
      dom.apiRefinerHint.textContent = '纯文本模式下仅执行 15 类技术数值复核（跳过三联图）';
    }

    updateActionButtonsState();
  }

  function renderApiModelsSelect(models, capabilities) {
    const list = Array.isArray(models) ? models.filter(Boolean) : [];
    if (!list.length) {
      dom.apiModelsRow.hidden = true;
      dom.selectApiModels.innerHTML = '';
      return;
    }

    const current = dom.inputApiModel.value.trim();
    const caps = capabilities && typeof capabilities === 'object' ? capabilities : {};
    const options = list.map((m) => {
      const hasVision = Object.prototype.hasOwnProperty.call(caps, m) && typeof caps[m]?.vision === 'boolean'
        ? caps[m].vision
        : inferLocalVisionSupport(state.apiProvider, m);
      const tag = hasVision ? '[多模态]' : '[仅文本]';
      return `<option value="${escapeHtml(m)}">${escapeHtml(m)} ${tag}</option>`;
    });

    if (current && !list.includes(current)) {
      const hasVision = inferLocalVisionSupport(state.apiProvider, current);
      options.unshift(`<option value="${escapeHtml(current)}">${escapeHtml(current)} ${hasVision ? '[多模态]' : '[仅文本]'} (当前输入)</option>`);
    }

    dom.selectApiModels.innerHTML = options.join('');
    if (current) {
      dom.selectApiModels.value = current;
    }
    dom.apiModelsRow.hidden = false;
  }

  async function runApiProbe({ verifyVision = false, silent = false } = {}) {
    const seq = ++state.apiProbeSeq;
    const providerAtCall = state.apiProvider;
    const baseUrlAtCall = dom.inputApiBaseUrl.value.trim();

    dom.apiProbeStatus.hidden = false;
    dom.apiProbeStatus.dataset.state = 'loading';
    dom.apiProbeDot.className = 'dot dot-cyan';
    dom.apiProbeText.textContent = verifyVision ? '正在实测多模态传图能力...' : '正在测试连接并拉取模型列表...';
    dom.apiLocalConfigChip.hidden = true;
    dom.btnApiProbe.disabled = true;
    dom.btnApiVerifyVision.disabled = true;

    try {
      const res = await apiJson('/api/system/api-probe', {
        method: 'POST',
        body: JSON.stringify({
          api_provider: buildApiProviderPayload(),
          api_key: dom.inputApiKey.value.trim(),
          verify_vision: Boolean(verifyVision),
        }),
      });

      if (seq !== state.apiProbeSeq) return;

      state.apiProbe = { ...res, provider: providerAtCall };

      if (res.connected) {
        const models = Array.isArray(res.models) ? res.models : [];
        const latencyStr = res.latency_ms != null ? `${Math.round(res.latency_ms)} ms` : '-- ms';
        dom.apiProbeStatus.dataset.state = 'ok';
        dom.apiProbeDot.className = 'dot dot-emerald';
        dom.apiProbeText.textContent = `已连接 · ${latencyStr} · ${models.length} 个模型`;
        dom.apiLocalConfigChip.hidden = !(res.local_config_detected && !baseUrlAtCall);

        if (!dom.inputApiModel.value.trim() && res.selected_model) {
          dom.inputApiModel.value = res.selected_model;
        }
        renderApiModelsSelect(models, res.model_capabilities);

        if (!silent) {
          if (verifyVision) {
            showToast(
              res.supports_vision
                ? `传图实测通过：${res.selected_model || dom.inputApiModel.value} 支持多模态视觉`
                : `传图实测结果：${res.selected_model || dom.inputApiModel.value} 仅支持纯文本`,
              res.supports_vision ? 'success' : 'warn',
              4200
            );
          } else {
            showToast(`API 已连接 (${latencyStr})，获取到 ${models.length} 个可用模型`, 'success');
          }
        }
      } else {
        dom.apiProbeStatus.dataset.state = 'error';
        dom.apiProbeDot.className = 'dot dot-amber';
        dom.apiProbeText.textContent = `连接失败 · ${res.error || '请检查地址或 API Key'}`;
        dom.apiLocalConfigChip.hidden = !(res.local_config_detected && !baseUrlAtCall);
        renderApiModelsSelect([], null);
        if (!silent) {
          showToast(`API 连接测试失败：${res.error || '未知原因'}`, 'error', 4500);
        }
      }
      updateApiVisionUI();
    } catch (err) {
      if (seq !== state.apiProbeSeq) return;
      dom.apiProbeStatus.dataset.state = 'error';
      dom.apiProbeDot.className = 'dot dot-amber';
      dom.apiProbeText.textContent = `探测异常 · ${err.message}`;
      if (!silent) {
        showToast(`API 探测请求失败：${err.message}`, 'error');
      }
      updateApiVisionUI();
    } finally {
      if (seq === state.apiProbeSeq) {
        dom.btnApiProbe.disabled = false;
        dom.btnApiVerifyVision.disabled = false;
      }
    }
  }

  function scheduleApiProbe() {
    if (state.apiProbeTimer) clearTimeout(state.apiProbeTimer);
    state.apiProbeTimer = setTimeout(() => {
      state.apiProbeTimer = null;
      runApiProbe({ verifyVision: false, silent: true });
    }, 450);
  }

  function setApiProvider(provider) {
    state.apiProvider = provider;
    state.apiProbe = null;
    dom.apiProviderGroup.querySelectorAll('.seg-opt').forEach((b) => {
      b.classList.toggle('active', b.dataset.val === provider);
    });
    const preset = API_PRESETS[provider];
    if (preset) {
      dom.inputApiBaseUrl.value = preset.base_url;
      dom.inputApiBaseUrl.placeholder = preset.placeholder || '';
      dom.inputApiModel.value = preset.model;
      dom.inputApiKeyEnv.value = preset.api_key_env;
    }
    dom.apiProbeStatus.hidden = true;
    dom.apiModelsRow.hidden = true;
    dom.selectApiModels.innerHTML = '';
    updateApiVisionUI();
    if (dom.apiDrawer && dom.apiDrawer.open) {
      scheduleApiProbe();
    }
  }

  function bindGlobalEvents() {
    // 顶部视图切换
    dom.viewSwitcher.addEventListener('click', (e) => {
      const btn = e.target.closest('.seg-btn');
      if (!btn) return;
      switchView(btn.dataset.view);
    });

    document.querySelectorAll('[data-goto]').forEach((btn) => {
      btn.addEventListener('click', () => switchView(btn.dataset.goto));
    });

    // 灵动岛展开/收起
    dom.islandMain.addEventListener('click', () => {
      if (state.islandCollapseTimer) {
        clearTimeout(state.islandCollapseTimer);
        state.islandCollapseTimer = null;
      }
      const cur = dom.dynamicIsland.dataset.expanded === 'true';
      setIslandExpanded(!cur);
    });
    dom.islandMain.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        dom.islandMain.click();
      }
    });

    dom.islandCancelBtn.addEventListener('click', cancelActiveJob);
    dom.inlineCancelBtn.addEventListener('click', cancelActiveJob);
    dom.islandErrorDismissBtn.addEventListener('click', dismissJobError);
    dom.inlineErrorDismissBtn.addEventListener('click', dismissJobError);

    // 本地文件上传与拖拽
    const handleFileUpload = async (file) => {
      if (!file) return;
      if (state.activeJobId || state.jobLaunching) {
        showToast('当前已有任务运行中，请先等待完成或取消后再载入新视频', 'warn');
        return;
      }
      state.sourceLoading = true;
      updateActionButtonsState();
      try {
        const meta = await uploadVideoFile(file);
        loadPrimaryVideo(meta);
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        state.sourceLoading = false;
        updateActionButtonsState();
      }
    };

    dom.videoFileInput.addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      handleFileUpload(file);
      dom.videoFileInput.value = '';
    });

    ['dragenter', 'dragover'].forEach((evt) => {
      dom.uploadDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dom.uploadDropzone.classList.add('dragover');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      dom.uploadDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dom.uploadDropzone.classList.remove('dragover');
      });
    });
    dom.uploadDropzone.addEventListener('drop', (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      handleFileUpload(file);
    });

    // 本机路径零拷贝直开
    const doOpenLocal = async () => {
      if (state.activeJobId || state.jobLaunching) {
        showToast('当前已有任务运行中，请先等待完成或取消后再载入新视频', 'warn');
        return;
      }
      state.sourceLoading = true;
      updateActionButtonsState();
      try {
        const meta = await openLocalVideo(dom.localPathInput.value);
        loadPrimaryVideo(meta);
      } catch (err) {
        showToast(`直开失败：${err.message}`, 'error');
      } finally {
        state.sourceLoading = false;
        updateActionButtonsState();
      }
    };
    dom.openLocalBtn.addEventListener('click', doOpenLocal);
    dom.localPathInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') doOpenLocal();
    });

    // 对比基准与参考视频
    dom.templateModeGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.mini-seg');
      if (!btn) return;
      state.templateMode = btn.dataset.val;
      dom.templateModeGroup.querySelectorAll('.mini-seg').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
      dom.refVideoBar.hidden = state.templateMode !== 'reference';
    });

    dom.refVideoFileInput.addEventListener('change', async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      dom.refVideoStatus.textContent = `正在上传 ${file.name}...`;
      try {
        const meta = await uploadVideoFile(file, 'reference');
        state.referenceVideo = meta;
        dom.refVideoStatus.textContent = `已载入：${meta.filename}`;
        showToast(`已载入参考视频：${meta.filename}`, 'success');
      } catch (err) {
        dom.refVideoStatus.textContent = '上传失败';
        showToast(err.message, 'error');
      } finally {
        dom.refVideoFileInput.value = '';
      }
    });

    dom.openRefLocalBtn.addEventListener('click', async () => {
      try {
        const meta = await openLocalVideo(dom.refLocalPathInput.value);
        state.referenceVideo = meta;
        dom.refVideoStatus.textContent = `已直开：${meta.filename}`;
        showToast(`已载入参考视频：${meta.filename}`, 'success');
      } catch (err) {
        showToast(`参考视频直开失败：${err.message}`, 'error');
      }
    });

    // 扫描条带与回合勾选交互
    dom.scanStrip.addEventListener('click', (e) => {
      const blk = e.target.closest('.scan-rally-block');
      if (!blk) return;
      seekSourceTo(parseFloat(blk.dataset.startSec) || 0);
    });

    dom.rallyList.addEventListener('click', (e) => {
      const chk = e.target.closest('.rally-chk');
      if (chk) {
        const rid = Number(chk.dataset.rallyId);
        if (chk.checked) state.selectedRallyIds.add(rid);
        else state.selectedRallyIds.delete(rid);
        renderScanStripAndList();
        return;
      }
      const row = e.target.closest('.rally-row');
      if (row) {
        seekSourceTo(parseFloat(row.dataset.startSec) || 0);
      }
    });

    dom.btnJumpRecFrame.addEventListener('click', () => {
      if (!state.scanResult) return;
      seekSourceTo(Number(state.scanResult.recommended_preview_sec) || 0);
      showToast(`已跳至推荐标定帧 F${state.scanResult.recommended_preview_frame}`, 'info');
    });

    dom.btnSelectAllRallies.addEventListener('click', () => {
      if (!state.scanResult || !Array.isArray(state.scanResult.rallies)) return;
      state.selectedRallyIds.clear();
      state.scanResult.rallies.forEach((r) => {
        if (r.status !== 'idle' && r.status !== 'skipped_idle') {
          state.selectedRallyIds.add(r.rally_id);
        }
      });
      renderScanStripAndList();
    });

    // 右侧参数切换
    dom.computeModeGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.seg-opt');
      if (!btn) return;
      setComputeMode(btn.dataset.val, true);
    });

    dom.presetGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.seg-opt');
      if (!btn) return;
      state.preset = btn.dataset.val;
      dom.presetGroup.querySelectorAll('.seg-opt').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
    });

    dom.apiProviderGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.seg-opt');
      if (!btn) return;
      setApiProvider(btn.dataset.val);
    });

    // API 连接自动探测、模型下拉同步与多模态实时联动
    dom.apiDrawer.addEventListener('toggle', () => {
      if (dom.apiDrawer.open && (!state.apiProbe || state.apiProbe.provider !== state.apiProvider)) {
        scheduleApiProbe();
      }
    });
    dom.btnApiProbe.addEventListener('click', () => runApiProbe({ verifyVision: false, silent: false }));
    dom.btnApiVerifyVision.addEventListener('click', () => runApiProbe({ verifyVision: true, silent: false }));

    dom.inputApiBaseUrl.addEventListener('blur', () => {
      if (dom.apiDrawer.open) scheduleApiProbe();
    });
    dom.inputApiKey.addEventListener('blur', () => {
      if (dom.apiDrawer.open) scheduleApiProbe();
    });
    dom.inputApiModel.addEventListener('input', () => {
      const val = dom.inputApiModel.value.trim();
      if (!dom.apiModelsRow.hidden && Array.from(dom.selectApiModels.options).some((o) => o.value === val)) {
        dom.selectApiModels.value = val;
      }
      updateApiVisionUI();
    });
    dom.selectApiModels.addEventListener('change', () => {
      const chosen = dom.selectApiModels.value;
      if (chosen) {
        dom.inputApiModel.value = chosen;
        updateApiVisionUI();
      }
    });

    // 三大异步任务按钮
    dom.btnQuickScan.addEventListener('click', () => {
      if (!state.video) return;
      launchJob('/api/jobs/scan', {
        video_id: state.video.video_id,
        clip_config: buildClipConfigPayload(false),
      }, '正在扫描选区回合与机位');
    });

    dom.btnStartAnalyze.addEventListener('click', () => {
      if (!state.video) return;
      if (state.templateMode === 'reference' && !state.referenceVideo) {
        showToast('您选择了参考视频对比，请先上传或直开参考视频', 'warn');
        return;
      }
      launchJob('/api/jobs/analyze', buildAnalyzePayload(), '启动动作分析管线');
    });

    const triggerDemo = () => {
      launchJob('/api/jobs/demo', {
        target_players: dom.selectTargetPlayers.value,
        track_ball: dom.chkTrackBall.checked,
      }, '正在生成双人合成演示');
    };
    dom.runDemoBtn.addEventListener('click', triggerDemo);
    dom.reviewRunDemoBtn.addEventListener('click', triggerDemo);

    // 视图 03 趋势图切换 & 数据表点击跳复盘
    dom.trendMetricSelect.addEventListener('change', () => {
      state.trendMetric = dom.trendMetricSelect.value;
      renderTrendSvg(getActivePlayerView());
    });

    dom.trendChartMode.addEventListener('click', (e) => {
      const btn = e.target.closest('.mini-seg');
      if (!btn) return;
      state.trendChartMode = btn.dataset.mode;
      dom.trendChartMode.querySelectorAll('.mini-seg').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
      renderTrendSvg(getActivePlayerView());
    });

    dom.fullMetricsBody.addEventListener('click', (e) => {
      const tr = e.target.closest('tr[data-stroke-num]');
      if (!tr) return;
      const num = Number(tr.dataset.strokeNum);
      switchView('review');
      selectStrokeByNumber(num, true);
    });
  }

  // ========================================================================
  // 启动初始化
  // ========================================================================

  function init() {
    bindDom();
    setIslandExpanded(false);
    bindTimelineInteractions();
    bindCalibrationInteractions();
    bindReviewInteractions();
    bindGlobalEvents();
    updateApiVisionUI();
    updateActionButtonsState();
    pollGpuTelemetry();
    scheduleGpuPoll();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
