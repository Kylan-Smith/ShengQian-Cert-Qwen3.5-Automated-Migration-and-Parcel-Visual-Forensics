const state = {
  reference: "",
  scan: null,
  dataset: null,
  parcelFile: null,
  parcelUrl: null,
};

const $ = (id) => document.getElementById(id);
const setText = (id, value) => { const element = $(id); if (element) element.textContent = value; };
const modelPath = () => $("modelPath").value.trim();
const datasetPath = () => $("datasetPath").value.trim();
const dcpPath = () => $("dcpPath").value.trim();

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;",
  })[character]);
}

function setStatus(id, text, kind = "") {
  const element = $(id);
  if (!element) return;
  element.textContent = text;
  element.className = `status-pill ${kind}`;
}

function setButtonBusy(button, busy, busyText, idleText) {
  button.disabled = busy;
  button.textContent = busy ? busyText : idleText;
  button.setAttribute("aria-busy", String(busy));
}

async function jsonFetch(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok || data.ok === false) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function initializeNavigation() {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".nav-item").forEach((item) => {
        item.classList.remove("active");
        item.removeAttribute("aria-current");
      });
      document.querySelectorAll(".view").forEach((view) => view.classList.remove("active"));
      button.classList.add("active");
      button.setAttribute("aria-current", "page");
      const view = $(`view-${button.dataset.view}`);
      if (view) view.classList.add("active");
      if (button.dataset.mode) switchIntakeMode(button.dataset.mode);
      const url = new URL(window.location.href);
      url.searchParams.set("view", button.dataset.view);
      if (button.dataset.mode) url.searchParams.set("mode", button.dataset.mode);
      else url.searchParams.delete("mode");
      window.history.replaceState({}, "", url);
      window.scrollTo({ top: 0, behavior: "auto" });
      if (button.dataset.view === "exceptions") loadExceptionQueue();
    });
  });
}

async function loadDefaults() {
  const data = await jsonFetch("/api/defaults");
  $("modelPath").value = data.model;
  $("datasetPath").value = data.dataset;
  $("dcpPath").value = data.dcp;
}

async function refreshStatus() {
  setStatus("migrationStatus", "正在读取状态", "warning");
  try {
    const data = await jsonFetch(`/api/status?dataset=${encodeURIComponent(datasetPath())}&model=${encodeURIComponent(modelPath())}`);
    const staticNames = [
      "base config", "HF model", "dataset", "Qwen3.5 plugin",
      "competition invariants", "HF model files", "dataset contents",
    ];
    const staticChecks = staticNames.map((name) => data.checks.find((check) => check.name === name)).filter(Boolean);
    const staticReady = staticChecks.length === staticNames.length && staticChecks.every((check) => check.status === "pass");

    $("checkCount").textContent = `${staticChecks.filter((check) => check.status === "pass").length}/${staticNames.length} STATIC`;
    setText("runtimeLabel", data.ready ? "Ascend 运行条件满足" : staticReady ? "本地编排模式" : "资产待检查");
    const execState = $("executionState");
    if (execState) execState.textContent = data.ready ? "NPU_PREFLIGHT_PASS" : staticReady ? "PLAN_READY" : "STATIC_CHECK";
    const navMigration = $("navMigration");
    if (navMigration) {
      navMigration.textContent = staticReady ? "●" : "!";
      navMigration.className = `nav-state ${staticReady ? "done" : ""}`;
    }
    document.querySelector(".env-dot")?.classList.toggle("ready", data.ready);

    if (data.ready) setStatus("migrationStatus", "NPU 环境就绪", "success");
    else if (staticReady) setStatus("migrationStatus", "PLAN_READY · NPU 待接入", "warning");
    else setStatus("migrationStatus", "静态检查待处理", "warning");
    renderPipeline(data.checks, staticReady);
  } catch (error) {
    setStatus("migrationStatus", "状态读取失败", "warning");
    setText("runtimeLabel", "服务异常");
    $("commandConsole").textContent = `error\n${error.message}`;
  }
}

function renderPipeline(checks, staticReady) {
  const rows = document.querySelectorAll(".pipeline-row");
  const config = checks.find((check) => check.name === "competition invariants");
  const dataset = checks.find((check) => check.name === "dataset contents");

  rows[0].querySelector(".step-state").textContent = staticReady ? "通过" : "待处理";
  rows[0].classList.toggle("active", staticReady);
  rows[1].querySelector(".step-state").textContent = state.scan ? "完成" : "待执行";
  rows[1].classList.toggle("active", Boolean(state.scan));
  rows[2].querySelector(".step-state").textContent = config?.status === "pass" ? "可生成" : "待校验";
  if (dataset) setStatus("datasetStatus", dataset.status === "pass" ? "2000 / 2000 完整" : "数据有问题", dataset.status === "pass" ? "success" : "warning");
}

async function scanModel() {
  const button = $("scanButton");
  setButtonBusy(button, true, "正在扫描", "扫描模型");
  try {
    const data = await jsonFetch(`/api/scan?model=${encodeURIComponent(modelPath())}`);
    state.scan = data;
    renderScan(data);
    const row = document.querySelectorAll(".pipeline-row")[1];
    row.querySelector(".step-state").textContent = "完成";
    row.classList.add("active");
  } catch (error) {
    $("commandConsole").textContent = `scan failed\n${error.message}`;
    $("scanBadge").textContent = "FAILED";
  } finally {
    setButtonBusy(button, false, "正在扫描", "扫描模型");
  }
}

function renderScan(data) {
  const architecture = data.architecture || {};
  $("scanBadge").textContent = data.ready_for_runtime ? "STATIC SCAN PASS" : "NEEDS INPUT";
  const layerSummary = Array.isArray(architecture.layer_types)
    ? `${architecture.layer_types.length} mixed layers`
    : "—";
  const values = [
    ["模型类型", architecture.model_type || "—"],
    ["文本层", architecture.text_layers || "—"],
    ["视觉层", architecture.vision_layers || "—"],
    ["混合注意力", layerSummary],
    ["FSDP 模块", (data.fsdp_apply_modules || []).length],
    ["训练步数", data.train_iters || "—"],
  ];
  $("architecture").innerHTML = `<div class="architecture-grid">${values.map((item) => `<div><span>${item[0]}</span><strong>${escapeHtml(item[1])}</strong></div>`).join("")}</div>`;
  const findings = data.findings || [];
  $("findings").innerHTML = findings.length
    ? findings.slice(0, 3).map((item) => `<div class="finding ${item.severity === "error" ? "" : "success"}"><span>${item.severity === "error" ? "!" : "✓"}</span><div><strong>${item.severity === "error" ? "需要处理" : "静态检查通过"}</strong><small>${escapeHtml(item.message)}</small></div></div>`).join("")
    : `<div class="finding success"><span>✓</span><div><strong>插件与 FSDP2 已发现</strong><small>模型结构具备运行配置生成条件。</small></div></div>`;
  const hasError = findings.some((item) => item.severity === "error");
  const pill = $("findingsToggle");
  if (pill) {
    pill.classList.toggle("success", !hasError);
    pill.querySelector(".pill-icon").textContent = hasError ? "!" : "✓";
  }
  setText("findingsPillLabel", `检查结果 · ${findings.length || 1}`);
  $("commandConsole").textContent = [
    "scan qwen3_5 --target ascend_npu",
    `text_layers ${architecture.text_layers || "-"} / vision_layers ${architecture.vision_layers || "-"}`,
    `fsdp_modules ${(data.fsdp_apply_modules || []).length} / train_iters ${data.train_iters || "-"}`,
    `status ${data.ready_for_runtime ? "STATIC_SCAN_PASS" : "NEEDS_INPUT"}`,
  ].join("\n");
}

async function prepareConfig() {
  const button = $("prepareButton");
  setButtonBusy(button, true, "正在生成", "生成运行配置");
  try {
    const data = await jsonFetch("/api/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: modelPath(), dataset: datasetPath(), dcp: dcpPath() }),
    });
    $("prepareResult").innerHTML = `<span class="result-dot success"></span>runtime YAML 已生成 · 100 steps · GBS 8`;
    $("commandConsole").textContent = [
      "runtime config generated",
      `train_iters ${data.manifest.train_iters}`,
      `global_batch_size ${data.manifest.global_batch_size}`,
      "paths updated 3/3",
      "state generated / not executed",
    ].join("\n");
    const row = document.querySelectorAll(".pipeline-row")[2];
    row.querySelector(".step-state").textContent = "完成";
    row.classList.add("active");
  } catch (error) {
    $("prepareResult").textContent = `生成失败：${error.message}`;
  } finally {
    setButtonBusy(button, false, "正在生成", "生成运行配置");
  }
}

async function exportBundle() {
  const button = $("exportButton");
  setButtonBusy(button, true, "正在导出", "导出迁移包");
  try {
    const response = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: modelPath(), dataset: datasetPath(), dcp: dcpPath() }),
    });
    if (!response.ok) throw new Error(await response.text());
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "shengqian_migration_bundle.zip";
    link.click();
    URL.revokeObjectURL(url);
    $("prepareResult").innerHTML = `<span class="result-dot success"></span>迁移证据包已导出`;
  } catch (error) {
    $("prepareResult").textContent = `导出失败：${error.message}`;
  } finally {
    setButtonBusy(button, false, "正在导出", "导出迁移包");
  }
}

async function loadDataset() {
  const button = $("datasetButton");
  if (button) setButtonBusy(button, true, "校验中", "重新校验");
  try {
    const data = await jsonFetch(`/api/dataset?path=${encodeURIComponent(datasetPath())}`);
    state.dataset = data;
    const values = [
      ["样本", data.samples],
      ["图像引用", data.image_references],
      ["缺失", data.missing_images.length],
      ["结构异常", data.invalid_samples.length],
    ];
    $("dataStats").innerHTML = values.map((item) => `<div><span>${item[0]}</span><strong>${item[1]}</strong></div>`).join("");
    $("dataPath").textContent = `DATASET  ${data.path.split("/").slice(-2).join("/")}`;
    $("rolesList").innerHTML = Object.entries(data.roles || {}).map((item) => `<span class="role-chip">${escapeHtml(item[0])}<strong>${item[1]}</strong></span>`).join("");
    setStatus("datasetStatus", data.valid ? "2000 / 2000 完整" : "数据异常", data.valid ? "success" : "warning");
    $("navDataset")?.classList.toggle("done", data.valid);
    $("datasetImage").src = `/api/dataset-image?path=${encodeURIComponent(datasetPath())}`;
  } catch (error) {
    setStatus("datasetStatus", "校验失败", "warning");
    $("navDataset")?.classList.remove("done");
    $("dataPath").textContent = error.message;
  } finally {
    if (button) setButtonBusy(button, false, "校验中", "重新校验");
  }
}

async function loadReference() {
  const button = $("loadReference");
  if (!button) return;
  setButtonBusy(button, true, "正在载入", "载入赛方参考日志");
  try {
    state.reference = await fetch("/api/reference").then((response) => response.text());
    $("referenceLog").value = state.reference;
    $("candidateLog").value = state.reference;
    $("reportHint").textContent = `已载入参考日志自对齐模式 · ${state.reference.split("\n").length} 行`;
    setStatus("reportStatus", "可生成口径报告", "warning");
  } catch (error) {
    $("reportHint").textContent = error.message;
  } finally {
    setButtonBusy(button, false, "正在载入", "载入赛方参考日志");
  }
}

async function runReport() {
  const button = $("runReport");
  if (!button) return;
  setButtonBusy(button, true, "正在解析", "生成验收报告");
  try {
    const candidateText = $("candidateLog").value;
    const referenceText = $("referenceLog").value;
    const selfCheck = Boolean(referenceText.trim()) && candidateText.trim() === referenceText.trim();
    const data = await jsonFetch("/api/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ candidate: candidateText, reference: referenceText }),
    });
    const report = data.report;
    const precision = report.precision || {};
    const values = [
      ["解析步数", report.candidate.observed_iterations],
      ["性能窗口", `${report.performance.observed_steps}/51`],
      ["平均耗时", report.performance.average_elapsed_ms == null ? "—" : `${report.performance.average_elapsed_ms.toFixed(2)} ms`],
      ["loss 最大误差", precision.loss_error_max_percent == null ? "—" : `${precision.loss_error_max_percent.toFixed(3)}%`],
      ["grad norm 误差", precision.grad_norm_error_max_percent == null ? "—" : `${precision.grad_norm_error_max_percent.toFixed(3)}%`],
    ];
    $("reportMetrics").innerHTML = values.map((item) => `<div class="report-metric ${precision.passed ? "good" : ""}"><span>${item[0]}</span><strong>${item[1]}</strong></div>`).join("");
    $("reportMarkdown").textContent = data.markdown;
    $("reportBadge").textContent = selfCheck ? "PARSER PASS" : precision.passed ? "PRECISION PASS" : "CHECK RESULT";
    $("navReport")?.classList.add("done");
    if (selfCheck && precision.passed) {
      setStatus("reportStatus", "口径校验通过", "success");
      $("reportHint").textContent = "参考日志自对齐 · 不是团队 NPU 成绩";
    } else {
      setStatus("reportStatus", precision.passed ? "真实日志通过" : "报告已生成", precision.passed ? "success" : "warning");
      $("reportHint").textContent = "候选日志与参考日志已完成逐步比较";
    }
  } catch (error) {
    setStatus("reportStatus", "生成失败", "warning");
    $("navReport")?.classList.remove("done");
    $("reportMarkdown").textContent = error.message;
  } finally {
    setButtonBusy(button, false, "正在解析", "生成验收报告");
  }
}

function showParcel(file, sourceText) {
  if (!file) return;
  state.parcelFile = file;
  if (state.parcelUrl) URL.revokeObjectURL(state.parcelUrl);
  state.parcelUrl = URL.createObjectURL(file);
  const image = $("parcelPreview");
  image.src = state.parcelUrl;
  image.style.display = "block";
  $("parcelPlaceholder").style.display = "none";
  $("sampleSourceText").textContent = sourceText;
  $("queueEvidence").disabled = false;
  $("queueEvidence").textContent = "运行本地视觉烟测";
}

function previewParcel() {
  const file = $("parcelImage").files[0];
  showParcel(file, "图片仅用于当前工作台推理。请确认图片权属和隐私。");
}

function fileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("图片读取失败"));
    reader.readAsDataURL(file);
  });
}

function readableQuality(value) {
  return ({ clear: "清晰", blurred: "模糊", occluded: "遮挡", insufficient: "证据不足" })[value] || value || "已生成";
}

async function runLocalEvidence() {
  const file = state.parcelFile;
  if (!file) {
    $("evidenceJson").textContent = "请先选择一张包裹图片。";
    return;
  }
  const button = $("queueEvidence");
  setButtonBusy(button, true, "GPU 推理中", "运行本地视觉烟测");
  setStatus("applicationStatus", "本地 CUDA 推理中", "warning");
  try {
    const imageData = await fileAsDataUrl(file);
    const data = await jsonFetch("/api/infer-local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        case_id: $("caseId").value.trim(),
        model: modelPath(),
        image_data: imageData,
      }),
    });
    const result = data.structured;
    const findings = Array.isArray(result?.visible_findings) ? result.visible_findings : [];
    const locations = Array.isArray(result?.evidence_location) ? result.evidence_location : [];
    const followUps = Array.isArray(result?.follow_up_shots) ? result.follow_up_shots : [];
    const isBlurred = result?.image_quality === "blurred";
    $("qualityValue").textContent = readableQuality(result?.image_quality);
    $("findingValue").textContent = isBlurred ? "图像模糊" : findings.length ? `${findings.length} 项` : result ? "未见异常" : "查看输出";
    $("followUpValue").textContent = followUps.length ? `${followUps.length} 项` : "无需补拍";
    $("reviewValue").textContent = "必需";
    $("findingText").textContent = isBlurred ? "图像模糊，未执行损伤检测，需重新拍摄" : summarizeFindings(findings).join("；") || "未发现可确认异常";
    $("locationText").textContent = summarizeFindings(locations).join("；") || "—";
    $("latencyValue").textContent = `${data.inference.elapsed_seconds.toFixed(2)} s`;
    $("evidenceJson").textContent = JSON.stringify({
      case_id: data.case_id,
      runtime: data.runtime,
      npu_verified: data.npu_verified,
      result: result || null,
      raw_output: result ? undefined : data.inference.output,
      elapsed_seconds: data.inference.elapsed_seconds,
      human_review: true,
    }, null, 2);
    setStatus("applicationStatus", "CUDA SMOKE PASS · NPU FALSE", "success");
    button.textContent = "重新运行视觉烟测";
  } catch (error) {
    setStatus("applicationStatus", "本地推理失败", "warning");
    $("evidenceJson").textContent = error.message;
    button.textContent = "重试本地视觉烟测";
  } finally {
    button.disabled = false;
    button.setAttribute("aria-busy", "false");
  }
}

// ---------------------------------------------------------------------------
// 批量-多包裹检测
// ---------------------------------------------------------------------------
const batch = {
  id: "",
  samples: [],
  running: false,
  readOnly: false,
  tab: "dashboard",
  detailUid: null,
  totalElapsed: 0,
  progress: { index: 0, count: 0 },
};

const BATCH_STATUS_TEXT = { pending: "待检测", running: "检测中", done: "检测完成", failed: "检测失败" };

// 归类过滤器：正常现象（胶带褶皱/反光/印刷/标签等）不算破损。
// 优先信模型输出的 package_status；模型漏掉该字段时按关键词兜底。
// 否定句（"无需补拍""无异常"）是模型误把结论塞进数组的噪声，直接丢弃。
const DAMAGE_HINT_PATTERN = /(破|裂|洞|孔|凹陷|变形|瘪|塌|外露|缺失|断|开|损|渗|缺口)/;
const NORMAL_HINT_PATTERN = /(褶皱|起翘|气泡|反光|光泽|印刷|标签|字迹|瓦楞|正常|灰尘|污渍|水渍|黑点|斑点|色块|亮斑|阴影|轻微压痕)/;
const NEGATIVE_STATEMENT_PATTERN = /(无|未|没|不)[^，。；]{0,6}(异常|破损|损伤|补拍|发现)/;

function isFillerStatement(text) {
  return NEGATIVE_STATEMENT_PATTERN.test(String(text || ""));
}

function isDamageFinding(text) {
  const value = String(text || "");
  if (isFillerStatement(value)) return false;
  if (DAMAGE_HINT_PATTERN.test(value)) return true;
  return !NORMAL_HINT_PATTERN.test(value);
}

function damageFindingsOf(findings) {
  return (Array.isArray(findings) ? findings : []).filter((text) => isDamageFinding(text));
}

// 模型会把同一处描述重复输出，明细里按描述合并计数，写成"描述（N 处）"而不是重复刷屏。
function summarizeFindings(items) {
  const counts = new Map();
  (Array.isArray(items) ? items : []).forEach((item) => {
    const text = String(item ?? "").trim();
    if (!text) return;
    counts.set(text, (counts.get(text) || 0) + 1);
  });
  return [...counts.entries()].map(([text, count]) => (count > 1 ? `${text}（${count} 处）` : text));
}

function followUpsOf(result) {
  return (Array.isArray(result?.follow_up_shots) ? result.follow_up_shots : []).filter((text) => isDamageFinding(text));
}

// 质量性"必须补拍"的类别：这些情况下当前图像本身不足以完成取证，无论模型是否产出
// 损伤类补拍文案都要归入补拍方向（与 BRISQUE 预筛模糊分支一致）。
const REFIRE_QUALITY = ["blurred", "occluded", "insufficient"];

// 统一"是否需补拍"判定的唯一入口：
//   1. 优先采用 follow_up_shots 中被识别为需行动/损伤的补拍建议；
//   2. 若文案被过滤器当作否定噪声丢弃，但图像质量属于"不足类"（模糊/遮挡/证据不足），
//      也稳定判定为需补拍，避免模糊样本被错误归入"正常包裹"专区。
function refireReason(result) {
  const followUps = followUpsOf(result);
  if (followUps.length) return followUps;
  if (result && REFIRE_QUALITY.includes(result.image_quality)) return ["图像质量不足，需补拍"];
  return [];
}

function normalObservationsOf(result) {
  const fromField = Array.isArray(result?.normal_observations) ? result.normal_observations : [];
  const fromFindings = (Array.isArray(result?.visible_findings) ? result.visible_findings : [])
    .filter((text) => !isDamageFinding(text) && !isFillerStatement(text));
  return Array.from(new Set([...fromField, ...fromFindings]));
}

function isDamagedResult(result) {
  if (!result) return false;
  // 统一口径：以过滤后的可见损伤证据为准（与详情页 VISIBLE FINDING 一致）。
  // package_status 只是模型总述——当 visible_findings 全是正常现象
  // （胶带封合边/瓦楞纹理/光影亮斑等）时不得判损。
  return damageFindingsOf(result.visible_findings).length > 0;
}

// 有效结果：复检（补拍后重新检测）结果若存在则以复检为准统计，否则用初检。
// 初检结果始终保留在 sample.structured，复检结果独立存放在 sample.recheck，二者均不互相覆盖。
function effStruct(sample) {
  return sample.recheck?.structured ?? sample.structured ?? null;
}
function effElapsed(sample) {
  return sample.recheck ? sample.recheck.elapsed : sample.elapsed;
}
function effThumb(sample) {
  return sample.recheck?.previewUrl || batchThumb(sample);
}

function isDamagedSample(sample) {
  return isDamagedResult(effStruct(sample));
}

/* ===== 真实数据源 =====
   工作台、运单档案、数据报表三块视图的唯一数据来源，全部取自 batch_history：
   /api/batch/list 给出批次级总数（含失败数），/api/batch/pending 摊平所有批次里已完成检测的样本。
   前端不再内置任何演示数据——没有历史记录时这三块视图就是空态。 */
const historyStore = { batches: [], items: [], loaded: false, error: null, inflight: null };

async function loadHistoryStore() {
  if (historyStore.inflight) return historyStore.inflight;
  const inflight = (async () => {
    const [list, pending] = await Promise.all([jsonFetch("/api/batch/list"), jsonFetch("/api/batch/pending")]);
    historyStore.batches = list.records || [];
    // 只保留真正产出结构化结果的样本，structured 为空的"完成了但没结果"不能算作正常。
    historyStore.items = (pending.items || []).filter((item) => effStruct(item));
  })();
  historyStore.inflight = inflight;
  try {
    await inflight;
    historyStore.error = null;
  } catch (error) {
    historyStore.error = error.message;
  } finally {
    historyStore.loaded = true;
    historyStore.inflight = null;
  }
  return historyStore.items;
}

function histElapsed(item) {
  const value = item.recheck ? item.recheck.elapsed_seconds : item.elapsed_seconds;
  return value == null ? null : value;
}

function histThumb(item) {
  return item.recheck?.image_url || item.image_url || "";
}

function histRefire(item) {
  return refireReason(effStruct(item));
}

// 批次号在图表里必须短且可分辨：BATCH-20260906-57711 → 2026-09-06 · 57711
function batchLabel(batchId) {
  const parts = String(batchId || "").split("-");
  const day = parts[1] || "";
  if (day.length !== 8) return String(batchId || "—");
  return `${day.slice(0, 4)}-${day.slice(4, 6)}-${day.slice(6, 8)} · ${parts[2] || ""}`;
}

// 坐标轴刻度用的更短写法：BATCH-20260906-57711 → 09-06 57711
function batchTick(batchId) {
  const parts = String(batchId || "").split("-");
  const day = parts[1] || "";
  return day.length === 8 ? `${day.slice(4, 6)}-${day.slice(6, 8)} ${parts[2] || ""}` : String(batchId || "—");
}

// 记录里只有批次级时间戳，形如 "2026-09-06 16:06:23"
function histDate(item) {
  return String(item.finished_at || "").slice(0, 10);
}

function histTime(item) {
  const raw = String(item.finished_at || "");
  return raw.length >= 16 ? raw.slice(5, 16) : raw || "—";
}

/* 真实模型输出的可见证据描述很长而且互相近似（"纸箱纸板本体存在明显的撕裂缺口"…），
   按原文画图会得到几十个只出现一次的条目。这里只对证据做聚合归类，原文不改写。
   配色：色相保持原本的红/蓝/橙/琥珀/石板不变，只做柔化（降饱和、提明度），
   调性对齐站内 ov-card 那组柔和渐变；相邻两类必须同时有色相或明度差，
   保证环形图、堆叠图里挨在一起的两段仍能一眼分开。 */
const DAMAGE_CATEGORIES = [
  { label: "撕裂", color: "#D2726A", pattern: /撕裂|撕开|撕破/ },
  { label: "穿孔破洞", color: "#608ED2", pattern: /穿孔|破洞|孔洞|穿刺|开口|穿透/ },
  { label: "纤维断裂", color: "#D38F50", pattern: /纤维断裂|断裂/ },
  { label: "折痕压痕", color: "#E6C688", pattern: /折痕|压痕/ },
  { label: "其他损伤", color: "#96A3B2", pattern: null },
];

function damageCategory(text) {
  const value = String(text || "");
  return DAMAGE_CATEGORIES.find((c) => c.pattern && c.pattern.test(value)) || DAMAGE_CATEGORIES[DAMAGE_CATEGORIES.length - 1];
}

/** 一组证据描述 → 类别计数，按 DAMAGE_CATEGORIES 的固定顺序返回 [label, count] */
function damageCategoryTallyOf(findings) {
  const counts = new Map();
  (Array.isArray(findings) ? findings : []).forEach((text) => {
    const label = damageCategory(text).label;
    counts.set(label, (counts.get(label) || 0) + 1);
  });
  return DAMAGE_CATEGORIES.filter((category) => counts.get(category.label)).map((category) => [category.label, counts.get(category.label)]);
}

/** 损伤证据按类别汇总：label → 证据条数 */
function damageCategoryTally(items) {
  const tally = new Map();
  items.filter(isDamagedSample).forEach((item) => {
    damageFindingsOf(effStruct(item)?.visible_findings).forEach((text) => {
      const label = damageCategory(text).label;
      tally.set(label, (tally.get(label) || 0) + 1);
    });
  });
  return tally;
}

/** 按批次聚合成图表行：破损率 = 该批次破损样本 / 该批次有效结果样本 */
function batchRows(items) {
  return historyStore.batches
    .map((record) => {
      const own = items.filter((item) => item.batch_id === record.batch_id);
      const damaged = own.filter(isDamagedSample).length;
      return {
        id: record.batch_id,
        name: batchLabel(record.batch_id),
        finishedAt: record.finished_at || "",
        total: own.length,
        damaged,
        elapsed: own.map(histElapsed).filter((value) => value != null),
        rate: own.length ? Number(((damaged / own.length) * 100).toFixed(1)) : 0,
      };
    })
    .filter((row) => row.total > 0)
    .sort((a, b) => String(a.finishedAt).localeCompare(String(b.finishedAt)));
}

const BOX_ICON = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M3 6l7-3.5L17 6v8l-7 3.5L3 14V6z"/><path d="M3 6l7 3.5L17 6M10 9.5V16"/></svg>';

function thumbMarkup(url, alt = "") {
  return url ? `<img src="${escapeHtml(url)}" alt="${escapeHtml(alt)}" loading="lazy">` : BOX_ICON;
}

const HISTORY_EMPTY = '<div class="empty-state">暂无历史检测记录</div>';

function newBatchId() {
  const date = new Date();
  const day = `${date.getFullYear()}${String(date.getMonth() + 1).padStart(2, "0")}${String(date.getDate()).padStart(2, "0")}`;
  const serial = String(date.getHours() * 3600 + date.getMinutes() * 60 + date.getSeconds()).padStart(5, "0").slice(-5);
  return `BATCH-${day}-${serial}`;
}

function batchSample(uid) {
  return batch.samples.find((sample) => String(sample.uid) === String(uid));
}

function batchThumb(sample) {
  return sample.thumbUrl || sample.imageUrl || "";
}

function resetBatchTask(keepHistoryNotice = true) {
  batch.samples.forEach((sample) => {
    if (sample.thumbUrl) URL.revokeObjectURL(sample.thumbUrl);
    if (sample.recheck?.previewUrl) URL.revokeObjectURL(sample.recheck.previewUrl);
  });
  batch.samples = [];
  batch.id = newBatchId();
  batch.readOnly = false;
  batch.tab = "dashboard";
  batch.detailUid = null;
  batch.totalElapsed = 0;
  batch.progress = { index: 0, count: 0 };
  $("batchIdInput").value = batch.id;
  $("batchIdInput").disabled = false;
  $("newBatchTask").hidden = true;
  switchBatchTab("dashboard");
  renderBatchAll();
  if (!keepHistoryNotice) return;
}

function switchIntakeMode(mode) {
  if (batch.running) {
    const radio = document.querySelector(`input[name="intakeMode"][value="${mode}"]`);
    if (radio) radio.checked = mode === "batch";
    $("batchNote").textContent = "批量推理进行中，暂不可切换模式";
    return;
  }
  const isBatch = mode === "batch";
  $("singleIntake").hidden = isBatch;
  $("batchIntake").hidden = !isBatch;
  $("singleEvidenceBody").hidden = isBatch;
  $("batchEvidenceBody").hidden = !isBatch;
  $("intakeTitle").textContent = isBatch ? "批量样本输入" : "证据输入";
  $("evidencePanelCode").textContent = isBatch ? "BATCH MODE" : "REVIEW REQUIRED";
  if (isBatch) resetBatchTask();
}

function switchBatchTab(tab) {
  batch.tab = tab;
  document.querySelectorAll(".batch-tab").forEach((button) => button.classList.toggle("active", button.dataset.tab === tab));
  $("batchDashboard").hidden = tab !== "dashboard";
  $("batchDetail").hidden = tab !== "detail";
  if (tab === "detail") {
    if (!batchSample(batch.detailUid) && batch.samples.length) {
      batch.detailUid = batch.samples[0].uid;
    }
    renderBatchDetail();
  }
}

function updateBatchControls() {
  const hasSamples = batch.samples.length > 0;
  $("startBatch").disabled = batch.running || batch.readOnly || !hasSamples;
  $("startBatch").textContent = batch.running
    ? `批量推理中 ${batch.progress.index}/${batch.progress.count}`
    : batch.samples.some((sample) => sample.status === "done") ? "重跑未完成样本" : "启动批量视觉烟测";
  $("batchImages").disabled = batch.running || batch.readOnly;
  $("batchUploadButton").classList.toggle("disabled", batch.running || batch.readOnly);
  $("batchIdInput").disabled = batch.running || batch.readOnly;
  document.querySelectorAll("#intakeModeSwitch input").forEach((input) => { input.disabled = batch.running; });
  $("newBatchTask").hidden = !batch.readOnly;
}

function addBatchFiles(fileList) {
  const files = Array.from(fileList || []).filter((file) => file.type.startsWith("image/"));
  if (!files.length) return;
  let uid = batch.samples.reduce((max, sample) => Math.max(max, sample.uid), 0);
  files.forEach((file) => {
    uid += 1;
    batch.samples.push({
      uid, name: file.name, file,
      thumbUrl: URL.createObjectURL(file),
      dataUrl: null, status: "pending",
      structured: null, error: null, elapsed: null, caseId: null, imageUrl: null,
    });
  });
  renderBatchAll();
}

function renderBatchList() {
  const container = $("batchSampleList");
  if (!batch.samples.length) {
    container.innerHTML = '<div class="empty-state">尚未上传包裹图片</div>';
    return;
  }
  container.innerHTML = batch.samples.map((sample) => `
    <div class="batch-card ${sample.status}" id="batch-card-${sample.uid}" data-uid="${sample.uid}">
      <img class="card-thumb" src="${batchThumb(sample)}" alt="">
      <div class="card-meta"><strong title="${escapeHtml(sample.name)}">${escapeHtml(sample.name)}</strong><small>${sample.elapsed != null ? `${sample.elapsed.toFixed(2)} s` : BATCH_STATUS_TEXT[sample.status]}</small></div>
      <span class="status-tag ${sample.status}">${BATCH_STATUS_TEXT[sample.status]}</span>
      ${batch.readOnly || batch.running ? "" : `<button class="card-delete" data-uid="${sample.uid}" title="移除该样本">×</button>`}
    </div>`).join("");
  container.querySelectorAll(".batch-card").forEach((card) => {
    card.addEventListener("click", () => {
      batch.detailUid = card.dataset.uid;
      switchBatchTab("detail");
    });
    card.querySelector(".card-thumb")?.addEventListener("click", (event) => {
      event.stopPropagation();
      const sample = batchSample(card.dataset.uid);
      if (sample) openLightbox(batchThumb(sample));
    });
  });
  container.querySelectorAll(".card-delete").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      const sample = batchSample(button.dataset.uid);
      if (sample?.thumbUrl) URL.revokeObjectURL(sample.thumbUrl);
      if (sample?.recheck?.previewUrl) URL.revokeObjectURL(sample.recheck.previewUrl);
      batch.samples = batch.samples.filter((item) => String(item.uid) !== button.dataset.uid);
      if (batch.detailUid === button.dataset.uid) switchBatchTab("dashboard");
      renderBatchAll();
    });
  });
}

function scrollSampleIntoView(sample) {
  requestAnimationFrame(() => $(`batch-card-${sample.uid}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" }));
}

function bindZoneItems(containerId) {
  $(containerId).querySelectorAll(".zone-item").forEach((item) => {
    item.addEventListener("click", () => {
      batch.detailUid = item.dataset.uid;
      switchBatchTab("detail");
    });
    item.querySelector("img")?.addEventListener("click", (event) => {
      event.stopPropagation();
      openLightbox(item.querySelector("img").src);
    });
  });
}

function renderBatchZones() {
  const done = batch.samples.filter((sample) => sample.status === "done");
  const damagedPairs = done
    .map((sample) => ({ sample, items: damageFindingsOf(effStruct(sample)?.visible_findings), damaged: isDamagedSample(sample) }))
    .filter((pair) => pair.damaged);
  const refirePairs = done
    .map((sample) => ({ sample, items: refireReason(effStruct(sample)) }))
    .filter((pair) => pair.items.length);
  const classified = new Set([...damagedPairs, ...refirePairs].map((pair) => pair.sample.uid));
  const normal = done.filter((sample) => !classified.has(sample.uid));
  $("damageCount").textContent = damagedPairs.length;
  $("refireCount").textContent = refirePairs.length;
  $("normalCount").textContent = normal.length;
  $("damageList").innerHTML = damagedPairs.length
    ? damagedPairs.map((pair) => `<div class="zone-item" data-uid="${pair.sample.uid}"><img src="${effThumb(pair.sample)}" alt=""><div><strong title="${escapeHtml(pair.sample.name)}">${escapeHtml(pair.sample.name)}</strong><small>${escapeHtml(pair.items.join("；") || "模型判定存在破损")}${pair.sample.recheck ? " · 复检" : ""}</small></div></div>`).join("")
    : '<div class="zone-empty">暂无检出损伤的样本</div>';
  $("refireList").innerHTML = refirePairs.length
    ? refirePairs.map((pair) => `<div class="zone-item" data-uid="${pair.sample.uid}"><img src="${effThumb(pair.sample)}" alt=""><div><strong title="${escapeHtml(pair.sample.name)}">${escapeHtml(pair.sample.name)}</strong><small>${escapeHtml(pair.items.join("；"))}${pair.sample.recheck ? " · 复检仍需补拍" : ""}</small></div></div>`).join("")
    : '<div class="zone-empty">暂无需要补拍的样本</div>';
  $("normalList").innerHTML = normal.length
    ? normal.map((sample) => `<div class="zone-item" data-uid="${sample.uid}"><img src="${effThumb(sample)}" alt=""><div><strong title="${escapeHtml(sample.name)}">${escapeHtml(sample.name)}</strong><small>外观未见异常 · 图像质量 ${escapeHtml(readableQuality(effStruct(sample)?.image_quality))}${sample.recheck ? " · 复检通过" : ""}</small></div></div>`).join("")
    : '<div class="zone-empty">暂无正常包裹样本</div>';
  bindZoneItems("damageList");
  bindZoneItems("refireList");
  bindZoneItems("normalList");
}

function donutChart(items, center, centerSub, firstHead = "状态") {
  const total = items.reduce((sum, item) => sum + item.value, 0);
  const size = 96;
  const stroke = 15;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  let offset = 0;
  const arcs = total > 0
    ? items.filter((item) => item.value > 0).map((item) => {
        const fraction = item.value / total;
        const arc = `<circle cx="${size / 2}" cy="${size / 2}" r="${radius}" fill="none" stroke="${item.color}" stroke-width="${stroke}" stroke-dasharray="${(fraction * circumference).toFixed(2)} ${(circumference - fraction * circumference).toFixed(2)}" stroke-dashoffset="${(-offset * circumference).toFixed(2)}" transform="rotate(-90 ${size / 2} ${size / 2})"><title>${escapeHtml(item.label)} ${item.value}</title></circle>`;
        offset += fraction;
        return arc;
      }).join("")
    : `<circle cx="${size / 2}" cy="${size / 2}" r="${radius}" fill="none" stroke="#e2e8e6" stroke-width="${stroke}"></circle>`;
  const rows = items.map((item) => {
    const pct = total ? Math.round((item.value / total) * 100) : 0;
    const width = total ? ((item.value / total) * 100).toFixed(1) : 0;
    return `<tr>
      <td class="t-label"><i style="background:${item.color}"></i><span>${escapeHtml(item.label)}</span></td>
      <td class="t-count">${item.value}</td>
      <td class="t-pct">${pct}%</td>
      <td class="t-bar"><i style="width:${width}%;background:${item.color}"></i></td>
    </tr>`;
  }).join("");
  return `
    <div class="donut"><svg viewBox="0 0 ${size} ${size}" role="img">${arcs}</svg><div class="donut-center"><strong>${escapeHtml(center)}</strong><small>${escapeHtml(centerSub)}</small></div></div>
    <table class="dash-table">
      <colgroup><col style="width:38%"><col style="width:16%"><col style="width:16%"><col style="width:30%"></colgroup>
      <thead><tr><th>${escapeHtml(firstHead)}</th><th>数量</th><th>占比</th><th>分布</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

/* 类别构成专用：环形图 + 颜色联动的构成明细。
   与批量模块的 donutChart（饼图 + 四列表格）分开，避免改坏批量检测的看板。
   设计要点：加粗圆环给"整体形状"，右侧明细给"精确对比"，两侧悬停互相高亮。 */
function donutPro(items, center, centerLabel) {
  const total = items.reduce((sum, item) => sum + item.value, 0) || 1;
  const size = 148;
  // 用更粗的环身 + 直角切片 + 纯白细缝来压住"柔和"的观感：颜色保持不变，
  // 但扇区边界清晰、整体更硬朗分明，不再是大圆头连成一片的模糊圆环。
  const stroke = 20;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  const gap = 2;
  let start = 0;
  const arcs = items.filter((item) => item.value > 0).map((item, i) => {
    const fraction = item.value / total;
    // 直角切边（butt）不会向外扩，缺口即固定 2px 的白缝；占比小到不足一缝时
    // 兜底画成 10px 的小切片，保证每类都能被看到。
    const length = Math.max(fraction * circumference - gap, 10);
    const offset = -(start * circumference) - gap / 2;
    start += fraction;
    return `<circle class="dstr-arc" data-cat="${escapeHtml(item.label)}" cx="${size / 2}" cy="${size / 2}" r="${radius}"
      fill="none" stroke="${item.color}" stroke-width="${stroke}" stroke-linecap="butt"
      stroke-dasharray="${length.toFixed(2)} ${(circumference - length).toFixed(2)}" stroke-dashoffset="${offset.toFixed(2)}"
      style="--i:${i};--circ:${circumference.toFixed(2)}" transform="rotate(-90 ${size / 2} ${size / 2})"><title>${escapeHtml(item.label)} ${item.value} 条</title></circle>`;
  }).join("");
  const rows = items.map((item, i) => {
    const percent = (item.value / total) * 100;
    return `<li class="dstr-item" data-cat="${escapeHtml(item.label)}" style="--i:${i}">
      <i class="dstr-dot" style="background:${item.color}"></i>
      <span class="dstr-label">${escapeHtml(item.label)}</span>
      <b class="dstr-count">${item.value}</b>
      <em class="dstr-pct">${Math.round(percent)}%</em>
    </li>`;
  }).join("");
  return `<div class="donutx">
    <div class="donutx-ring">
      <svg viewBox="0 0 ${size} ${size}" role="img" aria-label="损伤类别构成">
        <circle cx="${size / 2}" cy="${size / 2}" r="${radius}" fill="none" stroke="#e6ecf4" stroke-width="${stroke}"/>
        ${arcs}
      </svg>
      <div class="donutx-center"><strong>${escapeHtml(String(center))}</strong><small>${escapeHtml(centerLabel)}</small></div>
    </div>
    <ul class="dstr-list">${rows}</ul>
  </div>`;
}

// 环形图与右侧明细的双向悬停联动：一次委托绑定在常驻容器上，重绘后依然有效。
function setDonutHot(container, category) {
  container.querySelectorAll("[data-cat]").forEach((el) => {
    el.classList.toggle("is-hot", Boolean(category) && el.dataset.cat === category);
  });
  container.querySelector(".donutx-ring")?.classList.toggle("is-hover", Boolean(category));
}

function bindDonutLink(container) {
  if (!container) return;
  container.addEventListener("mouseover", (event) => {
    const hit = event.target.closest?.("[data-cat]");
    if (hit) setDonutHot(container, hit.dataset.cat);
  });
  container.addEventListener("mouseout", (event) => {
    const hit = event.target.closest?.("[data-cat]");
    if (hit && !hit.contains(event.relatedTarget)) setDonutHot(container, "");
  });
}

const OV_ICONS = {
  check: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4.5 10.5l3.6 3.6 7.4-8" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  clock: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="7" fill="none" stroke="#fff" stroke-width="1.6"/><path d="M10 6v4.2l3 1.8" fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  timer: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4.5 15.5a7 7 0 1 1 11 0" fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/><path d="M10 10.5L12.5 7" fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/><path d="M8 3.5h4" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/></svg>',
};

function renderBatchDashboard() {
  const total = batch.samples.length;
  const done = batch.samples.filter((sample) => sample.status === "done");
  const failed = batch.samples.filter((sample) => sample.status === "failed");
  const elapsedList = batch.samples.map((sample) => effElapsed(sample)).filter((value) => value != null);
  const totalElapsed = elapsedList.reduce((sum, value) => sum + value, 0);
  const avg = elapsedList.length ? totalElapsed / elapsedList.length : null;
  const detected = (done.length + failed.length) > 0;
  const overview = [
    { label: "样本总数", value: total, grad: "teal", icon: detected ? "check" : null },
    { label: "已完成", value: done.length, grad: "orange", icon: detected ? "check" : null },
    { label: "失败", value: failed.length, grad: "red", icon: detected ? "check" : null },
    { label: "累计耗时", value: elapsedList.length ? `${totalElapsed.toFixed(1)} s` : "—", grad: "purple", icon: "clock" },
    { label: "平均时延", value: avg != null ? `${avg.toFixed(2)} s` : "—", grad: "mint", icon: "timer" },
  ];
  $("dashOverview").innerHTML = `
    <div class="ov-title">${escapeHtml(batch.id || "—")}</div>
    <div class="ov-cards">${overview.map((card) => `
      <div class="ov-card grad-${card.grad}">
        <span class="ov-label">${card.label}</span>
        <strong class="ov-value">${escapeHtml(String(card.value))}</strong>
        ${card.sub ? `<small class="ov-sub">${escapeHtml(card.sub)}</small>` : ""}
        ${card.icon ? `<i class="ov-icon">${OV_ICONS[card.icon]}</i>` : ""}
      </div>`).join("")}
    </div>`;

  const CHART = { clear: "#3e9c6b", blurred: "#d9a441", occluded: "#d97e3f", insufficient: "#c0392b", damage: "#c0392b", intact: "#3e9c6b", refire: "#d9a441", noRefire: "#3e9c6b" };
  const qualityKeys = ["clear", "blurred", "occluded", "insufficient"];
  $("dashQuality").innerHTML = donutChart(
    qualityKeys.map((key) => ({ label: readableQuality(key), value: done.filter((sample) => effStruct(sample)?.image_quality === key).length, color: CHART[key] })),
    String(done.length), "已完成样本",
  );

  const damagedCount = done.filter(isDamagedSample).length;
  $("dashDamage").innerHTML = donutChart(
    [
      { label: "检出损伤", value: damagedCount, color: CHART.damage },
      { label: "无损伤", value: done.length - damagedCount, color: CHART.intact },
    ],
    done.length ? `${((damagedCount / done.length) * 100).toFixed(1)}%` : "—", "异常检出率",
  );
  const freq = new Map();
  done.filter(isDamagedSample).forEach((sample) => damageFindingsOf(effStruct(sample)?.visible_findings).forEach((text) => freq.set(text, (freq.get(text) || 0) + 1)));
  $("dashFreq").innerHTML = freq.size
    ? Array.from(freq.entries()).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([text, count]) => `<span class="freq-chip">${escapeHtml(text)}<b>×${count}</b></span>`).join("")
    : "";

  const refireCount = done.filter((sample) => refireReason(effStruct(sample)).length).length;
  $("dashRefire").innerHTML = donutChart(
    [
      { label: "需补拍", value: refireCount, color: CHART.refire },
      { label: "无需补拍", value: done.length - refireCount, color: CHART.noRefire },
    ],
    String(refireCount), "需补拍样本",
  );

  if (failed.length) {
    $("dashFailed").innerHTML = `${failed.map((sample) => `<div class="failed-item"><span title="${escapeHtml(sample.name)}">${escapeHtml(sample.name)}</span><small>${escapeHtml(sample.error || "推理失败")}</small></div>`).join("")}${batch.readOnly ? "" : '<button class="secondary" id="retestFailed">一键重测失败样本</button>'}`;
    $("retestFailed")?.addEventListener("click", () => runBatchInference((sample) => sample.status === "failed"));
  } else {
    $("dashFailed").innerHTML = '<div class="zone-empty">暂无失败样本</div>';
  }

  const initElapsed = batch.samples.map((sample) => sample.elapsed).filter((value) => value != null);
  const initTotal = initElapsed.reduce((sum, value) => sum + value, 0);
  $("batchJson").textContent = JSON.stringify({
    batch_id: batch.id || null,
    runtime: "local_cuda_smoke_test",
    npu_verified: false,
    summary: { total, completed: done.length, failed: failed.length, total_elapsed_seconds: Number(initTotal.toFixed(2)), average_latency_seconds: initElapsed.length ? Number((initTotal / initElapsed.length).toFixed(2)) : null },
    samples: batch.samples.map((sample) => ({
      name: sample.name, status: sample.status, case_id: sample.caseId,
      elapsed_seconds: sample.elapsed, structured: sample.structured, error: sample.error,
    })),
  }, null, 2);
}

function renderBatchDetail() {
  const body = $("batchDetailBody");
  const sample = batchSample(batch.detailUid);
  if (!sample) {
    body.innerHTML = '<div class="empty-state">从左侧列表点击任意包裹卡片查看详情</div>';
    return;
  }
  const result = sample.structured;
  // 流程行展示"最终有效结果"：有复检即以复检为准，补拍后刷新不会再退回初检数值。
  const final = effStruct(sample);
  const findings = damageFindingsOf(final?.visible_findings);
  const locations = Array.isArray(final?.evidence_location) ? final.evidence_location : [];
  const followUps = refireReason(final);
  const normalNotes = normalObservationsOf(final);
  const finalElapsed = effElapsed(sample);
  const rechecked = !!sample.recheck?.structured;
  body.innerHTML = `
    <div class="detail-meta">
      <img src="${effThumb(sample)}" alt="">
      <div><strong title="${escapeHtml(sample.name)}">${escapeHtml(sample.name)}</strong>
      <small>${BATCH_STATUS_TEXT[sample.status]}${sample.caseId ? ` · ${escapeHtml(sample.caseId)}` : ""}${rechecked ? " · 已复检" : ""}${finalElapsed != null ? ` · ${finalElapsed.toFixed(2)} s` : ""}</small></div>
    </div>
    <div class="evidence-flow">
      <div class="flow-row"><span>01</span><div><strong>图片质量</strong><small>清晰度 / 遮挡 / 证据充分性</small></div><b>${sample.status === "done" ? escapeHtml(readableQuality(final?.image_quality)) : "—"}</b></div>
      <div class="flow-row"><span>02</span><div><strong>可见异常</strong><small>不推断内部不可见损伤</small></div><b>${findings.length ? `${findings.length} 项` : sample.status === "done" ? "未见异常" : "—"}</b></div>
      <div class="flow-row"><span>03</span><div><strong>补拍建议</strong><small>只在证据不足时生成</small></div><b>${followUps.length ? `${followUps.length} 项` : sample.status === "done" ? "无需补拍" : "—"}</b></div>
      <div class="flow-row"><span>04</span><div><strong>人工确认</strong><small>业务提交前保留复核</small></div><b>必需</b></div>
    </div>
    <div class="finding-detail">
      <div><span>VISIBLE FINDING</span><strong title="${escapeHtml(summarizeFindings(findings).join("；"))}">${escapeHtml(summarizeFindings(findings).join("；") || (sample.status === "done" ? "未发现可确认异常" : "—"))}</strong></div>
      <div><span>EVIDENCE LOCATION</span><strong title="${escapeHtml(summarizeFindings(locations).join("；"))}">${escapeHtml(summarizeFindings(locations).join("；") || "—")}</strong></div>
      <div><span>INFERENCE LATENCY</span><strong>${finalElapsed != null ? `${finalElapsed.toFixed(2)} s` : "—"}</strong></div>
    </div>
    ${followUps.length ? `<div class="detail-followup"><span>${rechecked ? "复检补拍建议" : "初检补拍建议"}</span><small>${escapeHtml(followUps.join("；"))}</small></div>` : ""}
    ${normalNotes.length ? `<div class="detail-normal-note"><span>正常现象（不计入破损）</span><small>${escapeHtml(normalNotes.join("；"))}</small></div>` : ""}
    ${refireReason(result).length ? renderRecheckPanel(sample) : ""}
    <pre class="json-contract">${escapeHtml(JSON.stringify({
      name: sample.name, case_id: sample.caseId, status: sample.status,
      runtime: "local_cuda_smoke_test", npu_verified: false,
      result: final || null, raw_output: final ? undefined : sample.error || undefined,
      elapsed_seconds: finalElapsed, human_review: true,
    }, null, 2))}</pre>`;
  body.querySelector(".detail-meta img")?.addEventListener("click", () => openLightbox(effThumb(sample)));
  bindRecheckPanel(body, sample);
}

// 初检补拍建议非空时，展示「补拍复检分析」板块。复检数据独立存放在 sample.recheck，不覆盖初检。
function renderRecheckPanel(sample) {
  const rc = sample.recheck || {};
  const previewSrc = rc.previewUrl || "";
  const running = !!rc.running;
  const canRun = !!rc.file && !running && !batch.running;
  return `
    <div class="recheck-panel">
      <div class="recheck-title">补拍复检分析${rc.count ? `<em>已复检 ${rc.count} 次</em>` : ""}</div>
      <div class="recheck-intake">
        <label class="exc-upload-bar${running ? " disabled" : ""}">
          <input type="file" accept="image/jpeg,image/png,image/webp"${running ? " disabled" : ""}>
          ${previewSrc
            ? `<img class="exc-upload-thumb" src="${escapeHtml(previewSrc)}" alt="补拍照片">`
            : '<span class="exc-upload-thumb exc-upload-empty"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M10 4.5v11M4.5 10h11"/></svg></span>'}
          <span class="exc-upload-text">${running ? "模型重新检测中…" : (previewSrc ? "已选择补拍照片，点击可更换" : "点击选择补拍照片")}</span>
          <span class="exc-upload-btn">${running ? "检测中…" : "选择照片"}</span>
        </label>
        <button class="primary full" id="recheckRun" ${canRun ? "" : "disabled"}>${running ? "复检检测中…" : "运行补拍复检"}</button>
        ${rc.error ? `<div class="recheck-error">${escapeHtml(rc.error)}</div>` : ""}
      </div>
      ${renderRecheckResult(sample)}
    </div>`;
}

function buildRecheckSummary(sample) {
  const init = sample.structured;
  const rc = sample.recheck?.structured;
  if (!rc) return null;
  const initQ = readableQuality(init?.image_quality);
  const initRefire = refireReason(init);
  const initPart = initRefire.length
    ? `初检判定：图片质量「${initQ}」，证据不足、存在补拍建议，需要补拍`
    : `初检判定：图片质量「${initQ}」`;
  const rcQ = readableQuality(rc.image_quality);
  const rcDamage = damageFindingsOf(rc.visible_findings);
  const rcRefire = refireReason(rc);
  if (!rcRefire.length) {
    const tail = rcDamage.length
      ? `检出「${rcDamage[0]}」，图像证据清晰、取证充分，无需再次补拍`
      : "箱体完整清晰、证据充足，无破损异常，无需再次补拍";
    return { pass: true, text: `${initPart}；复检图片质量「${rcQ}」，${tail}。` };
  }
  return { pass: false, text: `${initPart}；复检图片质量「${rcQ}」，画面仍存在「${rcRefire[0]}」等问题，依旧需要重新拍摄。` };
}

function renderRecheckResult(sample) {
  const rc = sample.recheck;
  if (!rc || !rc.structured) return "";
  const r = rc.structured;
  const findings = damageFindingsOf(r.visible_findings);
  const refs = refireReason(r);
  const summary = buildRecheckSummary(sample);
  return `
    <div class="recheck-result">
      <div class="recheck-row"><span>复检图片质量</span><b>${escapeHtml(readableQuality(r.image_quality))}</b></div>
      <div class="recheck-row"><span>复检可见异常</span><b>${escapeHtml(findings.join("；") || "未检出纸箱破损异常")}</b></div>
      <div class="recheck-row"><span>复检补拍建议</span><b>${escapeHtml(refs.join("；") || "无需补拍")}</b></div>
      <div class="recheck-row"><span>复检推理耗时</span><b>${rc.elapsed != null ? `${rc.elapsed.toFixed(2)} s` : "—"}</b></div>
      ${summary ? `<div class="recheck-summary ${summary.pass ? "pass" : "fail"}"><span>${summary.pass ? "复检通过" : "仍需补拍"}</span><p>${escapeHtml(summary.text)}</p></div>` : ""}
    </div>`;
}

function bindRecheckPanel(container, sample) {
  const fileInput = container.querySelector(".exc-upload-bar input[type=file]");
  const runBtn = container.querySelector("#recheckRun");
  fileInput?.addEventListener("change", () => {
    if (sample.recheck?.running) return;
    const file = fileInput.files[0];
    if (!file) return;
    if (!sample.recheck) sample.recheck = { count: 0 };
    if (sample.recheck.previewUrl) URL.revokeObjectURL(sample.recheck.previewUrl);
    sample.recheck.file = file;
    sample.recheck.dataUrl = null;
    sample.recheck.previewUrl = URL.createObjectURL(file);
    sample.recheck.running = false;
    sample.recheck.error = null;
    renderBatchDetail();
  });
  runBtn?.addEventListener("click", () => runRecheck(sample));
}

async function runRecheck(sample) {
  const rc = sample.recheck;
  if (!rc || !rc.file || rc.running || batch.running) return;
  rc.running = true;
  rc.error = null;
  renderBatchDetail();
  let success = false;
  try {
    if (!rc.dataUrl) rc.dataUrl = await fileAsDataUrl(rc.file);
    const data = await jsonFetch("/api/infer-local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        case_id: `${sample.caseId || `${batch.id}-${sample.uid}`}-recheck`,
        model: modelPath(),
        image_data: rc.dataUrl,
      }),
    });
    rc.structured = data.structured ?? null;
    rc.elapsed = data.inference?.elapsed_seconds ?? null;
    rc.count = (rc.count || 0) + 1;
    success = !!rc.structured;
  } catch (error) {
    rc.error = error.message;
  } finally {
    rc.running = false;
  }
  // 复检完成后，用最新复检结果刷新看板统计与左侧专区（初检数据仍永久保留）。
  renderBatchAll();
  // 复检结果就地写回 batch_history 对应记录（初检结果不覆盖），刷新后仍生效。
  if (success) {
    try {
      const index = batch.samples.indexOf(sample);
      const save = await jsonFetch("/api/batch/recheck-save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          batch_id: batch.id,
          index,
          structured: rc.structured,
          elapsed_seconds: rc.elapsed,
          image_data: rc.dataUrl,
        }),
      });
      // 改用服务端持久化后的补拍图地址，刷新页面后预览依然可用。
      if (save.recheck?.image_url) rc.previewUrl = save.recheck.image_url;
      await loadExceptionQueue();
    } catch (error) { console.warn("复检结果保存失败", error); }
  }
}

function openLightbox(src) {
  if (!src) return;
  $("lightboxImage").src = src;
  $("imageLightbox").hidden = false;
}

function closeLightbox() {
  $("imageLightbox").hidden = true;
  $("lightboxImage").src = "";
}

function renderBatchAll() {
  renderBatchList();
  renderBatchZones();
  renderBatchDashboard();
  if (batch.tab === "detail") renderBatchDetail();
  updateBatchControls();
  if (!batch.running) {
    const pending = batch.samples.filter((sample) => sample.status === "pending").length;
    $("batchNote").textContent = batch.readOnly
      ? "只读历史任务 · 如需再次检测请新建批量任务"
      : batch.samples.length
        ? `已就绪 ${batch.samples.length} 张样本 · 待检测 ${pending} 张 · 点击卡片查看详情`
        : "待上传样本 · 支持分批追加 · 文件名沿用原始名称";
  }
}

async function inferBatchSample(sample) {
  if (!sample.dataUrl) sample.dataUrl = await fileAsDataUrl(sample.file);
  const data = await jsonFetch("/api/infer-local", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ case_id: `${batch.id}-${sample.uid}`, model: modelPath(), image_data: sample.dataUrl }),
  });
  return data;
}

async function runBatchInference(filterFn) {
  if (batch.running || batch.readOnly) return;
  const targets = batch.samples.filter(filterFn);
  if (!targets.length) return;
  batch.running = true;
  batch.progress = { index: 0, count: targets.length };
  renderBatchAll();
  for (const sample of targets) {
    batch.progress.index += 1;
    sample.status = "running";
    $("batchNote").textContent = `正在检测 ${batch.progress.index}/${batch.progress.count}：${sample.name}`;
    renderBatchAll();
    scrollSampleIntoView(sample);
    try {
      const data = await inferBatchSample(sample);
      sample.status = "done";
      sample.structured = data.structured ?? null;
      sample.elapsed = data.inference?.elapsed_seconds ?? null;
      sample.caseId = data.case_id;
    } catch (error) {
      sample.status = "failed";
      sample.error = error.message;
    }
    renderBatchAll();
  }
  batch.running = false;
  renderBatchAll();
  const failedCount = batch.samples.filter((sample) => sample.status === "failed").length;
  setStatus("applicationStatus", failedCount ? `批量完成 · ${failedCount} 张失败` : "批量烟测完成 · NPU FALSE", failedCount ? "warning" : "success");
  await saveBatchHistory();
}

async function saveBatchHistory() {
  if (!batch.samples.length) return;
  const elapsedList = batch.samples.map((sample) => sample.elapsed).filter((value) => value != null);
  try {
    await jsonFetch("/api/batch/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        batch_id: batch.id,
        finished_at: new Date().toLocaleString("sv-SE"),
        total_elapsed_seconds: Number(elapsedList.reduce((sum, value) => sum + value, 0).toFixed(2)),
        average_latency_seconds: elapsedList.length ? Number((elapsedList.reduce((sum, value) => sum + value, 0) / elapsedList.length).toFixed(2)) : null,
        samples: batch.samples.map((sample) => ({
          name: sample.name, status: sample.status, case_id: sample.caseId,
          elapsed_seconds: sample.elapsed, structured: sample.structured, error: sample.error,
          image_data: sample.dataUrl || "",
          recheck: sample.recheck ? {
            count: sample.recheck.count || 0,
            structured: sample.recheck.structured ?? null,
            elapsed_seconds: sample.recheck.elapsed ?? null,
          } : null,
        })),
      }),
    });
    await loadBatchHistory();
    await loadExceptionQueue();
  } catch (error) {
    $("batchNote").textContent = `历史保存失败：${error.message}`;
  }
}

async function loadBatchHistory() {
  try {
    const data = await jsonFetch("/api/batch/list");
    const records = data.records || [];
    $("historyList").innerHTML = records.length
      ? records.map((record) => `
        <div class="history-item">
          <div><strong>${escapeHtml(record.batch_id)}</strong><small>${escapeHtml(record.finished_at || "")} · 共 ${record.total} 张 · 成功 ${record.completed}${record.failed ? ` · 失败 ${record.failed}` : ""}</small></div>
          <div class="history-actions">
            <button class="secondary mini" data-id="${escapeHtml(record.batch_id)}">查看报告</button>
            <button class="danger-mini compact" data-del-id="${escapeHtml(record.batch_id)}" title="删除该记录">×</button>
          </div>
        </div>`).join("")
      : '<div class="zone-empty">暂无历史任务</div>';
    $("historyList").querySelectorAll("button[data-id]").forEach((button) => {
      button.addEventListener("click", () => viewHistoryTask(button.dataset.id));
    });
    $("historyList").querySelectorAll("button[data-del-id]").forEach((button) => {
      button.addEventListener("click", async (event) => {
        event.stopPropagation();
        if (!window.confirm(`确定删除批量任务 ${button.dataset.delId} 的历史记录吗？`)) return;
        try {
          await jsonFetch("/api/batch/delete", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: button.dataset.delId }),
          });
          if (batch.readOnly && batch.id === button.dataset.delId) resetBatchTask();
          await loadBatchHistory();
        } catch (error) {
          $("batchNote").textContent = `历史删除失败：${error.message}`;
        }
      });
    });
  } catch (error) {
    $("historyList").innerHTML = `<div class="zone-empty">历史读取失败：${escapeHtml(error.message)}</div>`;
  }
}

async function viewHistoryTask(id) {
  if (batch.running) return;
  try {
    const data = await jsonFetch(`/api/batch/get?id=${encodeURIComponent(id)}`);
    batch.samples.forEach((sample) => {
      if (sample.thumbUrl) URL.revokeObjectURL(sample.thumbUrl);
      if (sample.recheck?.previewUrl) URL.revokeObjectURL(sample.recheck.previewUrl);
    });
    batch.id = data.batch_id;
    batch.readOnly = true;
    batch.tab = "dashboard";
    batch.detailUid = null;
    batch.samples = (data.samples || []).map((sample, index) => {
      const rc = sample.recheck;
      const recheck = rc && rc.structured
        ? {
            count: rc.count || (rc.structured ? 1 : 0),
            structured: rc.structured ?? null,
            elapsed: rc.elapsed_seconds ?? null,
            file: null, dataUrl: null, previewUrl: rc.image_url || "", running: false, error: null,
          }
        : null;
      return {
        uid: index + 1, name: sample.name, file: null, thumbUrl: null,
        imageUrl: sample.image_url || "", dataUrl: null, status: sample.status,
        structured: sample.structured ?? null, error: sample.error ?? null,
        elapsed: sample.elapsed_seconds ?? null, caseId: sample.case_id ?? null,
        recheck,
      };
    });
    $("batchIdInput").value = batch.id;
    switchBatchTab("dashboard");
    renderBatchAll();
  } catch (error) {
    $("batchNote").textContent = `历史读取失败：${error.message}`;
  }
}

function initializeBatch() {
  // 页面默认进入批量-多包裹检测模式（与 index.html 的默认勾选一致）。
  switchIntakeMode("batch");
  document.querySelectorAll('input[name="intakeMode"]').forEach((input) => {
    input.addEventListener("change", () => switchIntakeMode(input.value));
  });
  $("batchImages").addEventListener("change", (event) => {
    addBatchFiles(event.target.files);
    event.target.value = "";
  });
  $("startBatch").addEventListener("click", () => runBatchInference((sample) => sample.status !== "done"));
  $("historyRefresh").addEventListener("click", loadBatchHistory);
  $("historyClearAll").addEventListener("click", async () => {
    if (!window.confirm("确定清空全部批量任务历史记录吗？此操作不可恢复。")) return;
    try {
      await jsonFetch("/api/batch/clear-all", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      if (batch.readOnly) resetBatchTask();
      await loadBatchHistory();
    } catch (error) {
      $("batchNote").textContent = `历史清空失败：${error.message}`;
    }
  });
  $("newBatchTask").addEventListener("click", () => resetBatchTask());
  document.querySelectorAll(".batch-tab").forEach((button) => {
    button.addEventListener("click", () => switchBatchTab(button.dataset.tab));
  });
  $("imageLightbox").addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !$("imageLightbox").hidden) closeLightbox();
  });
}

const DASH_ICONS = {
  scan: '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16"/><path d="M4 12h16"/></svg>',
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7"/></svg>',
  alert: '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4l9 16H3l9-16z"/><path d="M12 10v4M12 17h.01"/></svg>',
  clock: '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8"/><path d="M12 7.5V12l3 2"/></svg>',
};

function kpiCard(icon, tone, label, value, delta, deltaTone) {
  return `<div class="card kpi-card">
    <div class="kpi-ic tone-${tone}">${DASH_ICONS[icon]}</div>
    <div class="kpi-body"><span class="kpi-label">${label}</span>
      <div class="kpi-value">${escapeHtml(String(value))}${delta ? `<em class="kpi-delta ${deltaTone}">${delta}</em>` : ""}</div>
    </div>
  </div>`;
}

function lineChart(points) {
  const w = 620, h = 220, pad = 28;
  const max = Math.max(1, ...points.map((p) => p.value)) * 1.25;
  const step = points.length > 1 ? (w - pad * 2) / (points.length - 1) : 0;
  const xy = points.map((p, i) => [pad + i * step, h - pad - (p.value / max) * (h - pad * 2)]);
  const line = xy.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
  const area = `${line} L${xy[xy.length - 1][0].toFixed(1)} ${h - pad} L${xy[0][0].toFixed(1)} ${h - pad} Z`;
  const dots = xy.map(([x, y], i) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" fill="#fff" stroke="#2f6fd0" stroke-width="2"><title>${escapeHtml(points[i].label)} ${points[i].value}%</title></circle>`).join("");
  const labels = xy.map(([x], i) => `<text x="${x.toFixed(1)}" y="${h - 8}" text-anchor="middle" class="lc-x">${escapeHtml(points[i].label)}</text>`).join("");
  return `<svg viewBox="0 0 ${w} ${h}" class="lc-svg" preserveAspectRatio="none">
    <defs><linearGradient id="lcFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2f6fd0" stop-opacity="0.22"/><stop offset="1" stop-color="#2f6fd0" stop-opacity="0"/></linearGradient></defs>
    <path d="${area}" fill="url(#lcFill)"/>
    <path d="${line}" fill="none" stroke="#2f6fd0" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    ${dots}${labels}
  </svg>`;
}

function renderDashboard() {
  const dateEl = $("dashDate");
  if (dateEl) dateEl.textContent = new Date().toLocaleDateString("zh-CN", { year: "numeric", month: "long", day: "numeric", weekday: "long" });

  // 全部数值都来自 batch_history：批次级总数取自 /api/batch/list，样本级判定取自 /api/batch/pending。
  const items = historyStore.items;
  const batches = historyStore.batches;
  const damaged = items.filter(isDamagedSample);
  const sampleTotal = batches.reduce((sum, record) => sum + (record.total || 0), 0);
  const failedTotal = batches.reduce((sum, record) => sum + (record.failed || 0), 0);
  // 有样本状态为已完成但模型未产出结构化结果，这部分不能计入有效统计。
  const noResult = Math.max(0, sampleTotal - failedTotal - items.length);
  const rate = items.length ? (damaged.length / items.length) * 100 : null;
  const refireCount = items.filter((item) => histRefire(item).length).length;

  $("kpiGrid").innerHTML = [
    kpiCard("scan", "blue", "历史检测样本", sampleTotal.toLocaleString(), `覆盖 ${batches.length} 个批次`, "flat"),
    kpiCard("check", "green", "有效检测结果", items.length.toLocaleString(), [failedTotal ? `失败 ${failedTotal} 张` : "", noResult ? `未产出结果 ${noResult} 张` : ""].filter(Boolean).join(" · ") || "全部产出结果", failedTotal ? "down" : "flat"),
    kpiCard("alert", "orange", "检出破损", damaged.length.toLocaleString(), `待补拍 ${refireCount} 张`, "flat"),
    kpiCard("clock", "purple", "破损率", rate == null ? "—" : `${rate.toFixed(1)}%`, `有效 ${items.length} 条`, "flat"),
  ].join("");

  const rows = batchRows(items);
  $("dashTrend").innerHTML = rows.length
    ? lineChart(rows.map((row) => ({ label: batchTick(row.id), value: row.rate })))
    : HISTORY_EMPTY;

  const tally = damageCategoryTally(items);
  const typeItems = DAMAGE_CATEGORIES
    .filter((category) => tally.get(category.label))
    .map((category) => ({ label: category.label, value: tally.get(category.label), color: category.color }));
  const typeTotal = typeItems.reduce((sum, item) => sum + item.value, 0);
  $("dashTypeDonut").innerHTML = typeItems.length
    ? donutPro(typeItems, String(typeTotal), "损伤证据")
    : HISTORY_EMPTY;

  const recent = [...damaged]
    .sort((a, b) => String(b.finished_at || "").localeCompare(String(a.finished_at || "")))
    .slice(0, 5);
  $("recentList").innerHTML = recent.length
    ? recent.map((item) => {
        const findings = summarizeFindings(damageFindingsOf(effStruct(item)?.visible_findings));
        return `<div class="recent-item">
      <span class="recent-thumb">${thumbMarkup(histThumb(item))}</span>
      <div class="recent-main"><strong>${escapeHtml(item.case_id || item.name || "—")}</strong><small>${escapeHtml(findings[0] || "检出可见损伤")}</small></div>
      <span class="recent-time">${escapeHtml(histTime(item))}</span>
    </div>`;
      }).join("")
    : HISTORY_EMPTY;

  const svcToday = $("svcToday"); if (svcToday) svcToday.textContent = sampleTotal.toLocaleString();
  const svcReview = $("svcReview"); if (svcReview) svcReview.textContent = String(refireCount);
}

/* ===== 数据报表（深度多维分析） =====
   口径与工作台完全一致：所有指标由 batch_history 实时聚合，没有任何内置样例数值。
   时间范围按批次记录的 finished_at 过滤。 */
const rpt = { range: "all", start: "", end: "" };

const RPT_RANGE_LABEL = { all: "全部记录", "7d": "近 7 天", "30d": "近 30 天", quarter: "本季度", custom: "自定义时间" };

function rptBounds() {
  const dateKey = (value) => `${value.getFullYear()}-${String(value.getMonth() + 1).padStart(2, "0")}-${String(value.getDate()).padStart(2, "0")}`;
  const now = new Date();
  const days = { "7d": 7, "30d": 30 }[rpt.range];
  if (days) return { from: dateKey(new Date(now.getTime() - (days - 1) * 86400000)), to: dateKey(now) };
  if (rpt.range === "quarter") return { from: dateKey(new Date(now.getFullYear(), Math.floor(now.getMonth() / 3) * 3, 1)), to: dateKey(now) };
  if (rpt.range === "custom") return { from: rpt.start, to: rpt.end };
  return { from: "", to: "" };
}

function rptItems() {
  const { from, to } = rptBounds();
  return historyStore.items.filter((item) => {
    const date = histDate(item);
    if (from && date < from) return false;
    if (to && date > to) return false;
    return true;
  });
}

function rptKpiCard(icon, tone, label, value, sub) {
  return `<div class="card kpi-card">
    <div class="kpi-ic tone-${tone}">${DASH_ICONS[icon]}</div>
    <div class="kpi-body"><span class="kpi-label">${label}</span>
      <div class="kpi-value">${escapeHtml(String(value))}</div>
      <span class="rpt-delta flat">${escapeHtml(sub)}</span>
    </div>
  </div>`;
}

/* 破损率排行按名次给 5 档"由热到冷"的颜色，颜色本身就是严重程度的刻度。
   条长已经表达了高低，这里再上一档颜色，是为了让整卡不再是一条蓝到底。
   每档配一个加深的同色文字色：数字和条同色系，又不会牺牲对比度。 */
const RATE_RANKS = [
  { bar: ["#E4A79F", "#D2726A"], text: "#B85B52" },
  { bar: ["#E7B489", "#D38F50"], text: "#A9702F" },
  { bar: ["#F0D48C", "#E6B24A"], text: "#96741C" },
  { bar: ["#9DBBE6", "#608ED2"], text: "#3568B4" },
  { bar: ["#93C9D3", "#4FA8B8"], text: "#2F8494" },
];

function hbarChart(rows) {
  if (!rows.length) return HISTORY_EMPTY;
  const max = Math.max(...rows.map((row) => row.rate)) || 1;
  return [...rows].sort((a, b) => b.rate - a.rate).map((row, i) => {
    const rank = RATE_RANKS[Math.min(i, RATE_RANKS.length - 1)];
    const width = ((row.rate / max) * 100).toFixed(1);
    return `<div class="hbar-row">
      <span class="hbar-name" title="${escapeHtml(row.id)}">${escapeHtml(row.name)}</span>
      <span class="hbar-track"><i style="width:${width}%;background:linear-gradient(90deg, ${rank.bar[0]}, ${rank.bar[1]})"></i></span>
      <span class="hbar-val" style="color:${rank.text}">${row.rate}%</span>
    </div>`;
  }).join("");
}

/* 批次 × 损伤类别 的堆叠柱。参照通行的柱状图规范重做：
   柱体加宽、柱间距收紧到约半根柱宽（柱子读起来是"一组"而不是散落的细条），
   段与段之间留 2px 白缝但不断开（仍是一根柱子的连续感），只有最顶一段做小圆角，
   柱顶直接标注该批次的总证据数，网格线压淡并改虚线。y 轴仍从 0 起，口径不变。 */
function stackChart(periods, stack, types) {
  if (!periods.length) return HISTORY_EMPTY;
  const w = 560, h = 240, padL = 34, padR = 10, padB = 26, padT = 12;
  const totals = stack.map((cols) => cols.reduce((s, v) => s + v, 0));
  const max = Math.max(1, ...totals) * 1.15;
  const plotH = h - padB - padT;
  const base = padT + plotH;
  const step = (w - padL - padR) / periods.length;
  const bw = Math.min(88, step * 0.6);
  const grid = [0.25, 0.5, 0.75, 1].map((f) => {
    const y = padT + plotH * (1 - f);
    return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${w - padR}" y2="${y.toFixed(1)}" stroke="#eef2f7" stroke-width="1" stroke-dasharray="3 5"/><text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" class="sc-y">${Math.round(max * f)}</text>`;
  }).join("");
  const bars = stack.map((cols, i) => {
    const cx = padL + step * i + step / 2;
    const x = cx - bw / 2;
    let acc = 0;
    const segs = cols.map((v, j) => {
      if (!v) return "";
      const segH = (v / max) * plotH;
      const top = base - acc - segH;
      acc += segH;
      const isTop = cols.slice(j + 1).every((value) => !value);
      // 非顶段在顶部让出 2px 白缝，段与段之间有边界但仍连成一根柱子。
      const seam = isTop ? 0 : Math.min(2, segH / 3);
      const drawH = Math.max(segH - seam, 1);
      const r = isTop ? Math.min(7, drawH / 2, bw / 2) : 0;
      return `<rect x="${x.toFixed(1)}" y="${(top + seam).toFixed(1)}" width="${bw.toFixed(1)}" height="${drawH.toFixed(1)}" rx="${r.toFixed(1)}" fill="${types[j].color}"><title>${escapeHtml(periods[i])} · ${types[j].label} ${v} 条</title></rect>`;
    }).join("");
    return `<g class="sc-bar">${segs}<text x="${cx.toFixed(1)}" y="${(base - (totals[i] / max) * plotH - 8).toFixed(1)}" text-anchor="middle" class="sc-total">${totals[i]}</text></g>`;
  }).join("");
  const axis = `<line x1="${padL}" y1="${base}" x2="${w - padR}" y2="${base}" stroke="#dde5ee" stroke-width="1"/>`;
  const ticks = periods.map((label, i) => `<text x="${(padL + step * i + step / 2).toFixed(1)}" y="${h - 8}" text-anchor="middle" class="sc-x">${escapeHtml(label)}</text>`).join("");
  return `<svg viewBox="0 0 ${w} ${h}" class="sc-svg">${grid}${axis}${bars}${ticks}</svg>`;
}

const ELAPSED_BUCKETS = [[0, 9], [9, 10], [10, 11], [11, 12], [12, 13], [13, 14], [14, Infinity]];
const ELAPSED_BUCKET_LABELS = ["<9s", "9-10s", "10-11s", "11-12s", "12-13s", "13-14s", "≥14s"];

/** 耗时分布矩阵：行 = 批次，列 = 单样本推理耗时区间，格子 = 落在该区间的样本数 */
function elapsedHeat(items) {
  const rows = batchRows(items).filter((row) => row.elapsed.length);
  if (!rows.length) return HISTORY_EMPTY;
  const cells = rows.map((row) => ELAPSED_BUCKETS.map(([lo, hi]) => row.elapsed.filter((value) => value >= lo && value < hi).length));
  const max = Math.max(1, ...cells.flat());
  let html = `<div class="heat-inner" style="grid-template-columns:124px repeat(${ELAPSED_BUCKET_LABELS.length}, 1fr)">`;
  html += `<span></span>${ELAPSED_BUCKET_LABELS.map((label) => `<span class="heat-hx">${label}</span>`).join("")}`;
  rows.forEach((row, ri) => {
    html += `<span class="heat-hy" title="${escapeHtml(row.id)}">${escapeHtml(row.name)}</span>`;
    html += cells[ri].map((value, ci) => `<i class="heat-cell" style="background:rgba(47,111,208,${(0.08 + (value / max) * 0.87).toFixed(2)})" title="${escapeHtml(row.name)} · ${ELAPSED_BUCKET_LABELS[ci]} · ${value} 张"></i>`).join("");
  });
  html += "</div>";
  return html;
}

/** 单样本损伤证据条数排行：证据越多说明该样本需要人工介入的程度越高。
   这里不放占比进度条——Top 5 的条数往往都是 3，条条满格，条形本身不承载任何信息。
   改成直接标出这条样本命中的损伤类别（沿用环状图那套 5 色），颜色才是有含义的。 */
function rankList(items) {
  const top = items
    .map((item) => {
      const findings = damageFindingsOf(effStruct(item)?.visible_findings);
      return {
        name: item.name || item.case_id || "—",
        thumb: histThumb(item),
        batch: batchLabel(item.batch_id),
        detail: `${item.case_id || "—"} · ${batchLabel(item.batch_id)} · ${summarizeFindings(findings).join("；")}`,
        cats: damageCategoryTallyOf(findings),
        count: findings.length,
      };
    })
    .filter((row) => row.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, 5);
  if (!top.length) return HISTORY_EMPTY;
  // 名次色阶：5 个名次给 5 种颜色（暖红 → 蓝 → 青 → 紫），不再是同一蓝色相的深浅。
  const medal = ["#D2726A", "#608ED2", "#4FA8B8", "#9D8EC7", "#96A3B2"];
  return top.map((row, i) => `<div class="rank-item">
    <span class="rank-thumb">${thumbMarkup(row.thumb, row.name)}<i class="rank-badge" style="background:${medal[i]}">${i + 1}</i></span>
    <div class="rank-main">
      <strong title="${escapeHtml(row.detail)}">${escapeHtml(row.name)}</strong>
      <span class="rank-meta">${escapeHtml(row.batch)}</span>
    </div>
    <div class="rank-cats">${row.cats.map(([label, count]) => `<span class="rank-cat" style="color:${damageCategory(label).color}"><i></i>${escapeHtml(label)}×${count}</span>`).join("")}</div>
    <div class="rank-num"><b>${row.count}</b><small>条证据</small></div>
  </div>`).join("");
}

/** 批次 × 损伤类别 的堆叠矩阵：一次遍历得到，避免按格子重复过滤 */
function batchCategoryMatrix(items) {
  const rows = batchRows(items);
  const tally = damageCategoryTally(items);
  const types = DAMAGE_CATEGORIES.filter((category) => tally.get(category.label));
  const matrix = rows.map(() => types.map(() => 0));
  const batchIndex = new Map(rows.map((row, i) => [row.id, i]));
  const typeIndex = new Map(types.map((category, i) => [category.label, i]));
  items.filter(isDamagedSample).forEach((item) => {
    const ri = batchIndex.get(item.batch_id);
    if (ri == null) return;
    damageFindingsOf(effStruct(item)?.visible_findings).forEach((text) => {
      const ti = typeIndex.get(damageCategory(text).label);
      if (ti != null) matrix[ri][ti] += 1;
    });
  });
  return { rows, types, tally, matrix };
}

function renderReports() {
  const items = rptItems();
  const damaged = items.filter(isDamagedSample);
  const elapsed = items.map(histElapsed).filter((value) => value != null);
  const avg = elapsed.length ? elapsed.reduce((sum, value) => sum + value, 0) / elapsed.length : null;
  const refire = items.filter((item) => histRefire(item).length).length;
  const { rows, types, matrix } = batchCategoryMatrix(items);

  $("rptKpis").innerHTML = [
    rptKpiCard("scan", "blue", "累计有效结果", items.length.toLocaleString(), `覆盖 ${rows.length} 个批次`),
    rptKpiCard("alert", "orange", "整体破损率", items.length ? `${((damaged.length / items.length) * 100).toFixed(1)}%` : "—", `检出破损 ${damaged.length} 张`),
    rptKpiCard("clock", "purple", "平均检测耗时", avg == null ? "—" : `${avg.toFixed(2)}s`, "单样本推理均值"),
    rptKpiCard("check", "green", "待补拍占比", items.length ? `${((refire / items.length) * 100).toFixed(1)}%` : "—", `待补拍 ${refire} 张`),
  ].join("");

  $("rptBranch").innerHTML = hbarChart(rows);
  $("rptStack").innerHTML = stackChart(rows.map((row) => batchTick(row.id)), matrix, types);
  $("rptStackLegend").innerHTML = types.map((t) => `<span class="legend-dot"><i style="background:${t.color}"></i>${t.label}</span>`).join("");
  $("rptHeat").innerHTML = elapsedHeat(items);
  $("rptRank").innerHTML = rankList(items);
}

function exportReportCsv() {
  const items = rptItems();
  const { rows, types, tally, matrix } = batchCategoryMatrix(items);
  const lines = [
    ["报表范围", RPT_RANGE_LABEL[rpt.range] || rpt.range],
    ["导出时间", new Date().toLocaleString("sv-SE")],
    ["数据来源", "batch_history 真实检测记录"],
    [],
    ["批次", "记录时间", "有效结果样本", "检出破损", "破损率(%)", "平均耗时(s)"],
  ];
  rows.forEach((row) => lines.push([
    row.id, row.finishedAt, row.total, row.damaged, row.rate,
    row.elapsed.length ? Number((row.elapsed.reduce((sum, value) => sum + value, 0) / row.elapsed.length).toFixed(2)) : "",
  ]));
  lines.push([]);
  lines.push(["损伤类别", "证据条数"]);
  types.forEach((category) => lines.push([category.label, tally.get(category.label)]));
  lines.push([]);
  lines.push(["批次", ...types.map((t) => t.label)]);
  rows.forEach((row, ri) => lines.push([row.id, ...matrix[ri]]));
  lines.push([]);
  lines.push(["样本文件", "case_id", "批次", "记录时间", "耗时(s)", "结论"]);
  items.forEach((item) => lines.push([
    item.name, item.case_id, item.batch_id, item.finished_at, histElapsed(item) ?? "",
    summarizeFindings(damageFindingsOf(effStruct(item)?.visible_findings)).join("；") || "外观未见异常",
  ]));
  const csv = "\uFEFF" + lines.map((row) => row.map((cell) => `"${String(cell ?? "").replace(/"/g, '""')}"`).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `破损检测报表_${RPT_RANGE_LABEL[rpt.range] || rpt.range}_${new Date().toISOString().slice(0, 10)}.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

function initializeReports() {
  $("rptRange")?.addEventListener("click", (event) => {
    const btn = event.target.closest(".seg-btn");
    if (!btn) return;
    document.querySelectorAll("#rptRange .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    rpt.range = btn.dataset.range;
    const custom = $("rptCustom");
    if (custom) custom.hidden = rpt.range !== "custom";
    renderReports();
  });
  const applyCustom = () => {
    rpt.start = $("rptStart")?.value || "";
    rpt.end = $("rptEnd")?.value || "";
    renderReports();
  };
  $("rptStart")?.addEventListener("change", applyCustom);
  $("rptEnd")?.addEventListener("change", applyCustom);
  $("rptApply")?.addEventListener("click", applyCustom);
  $("exportCsv")?.addEventListener("click", exportReportCsv);
  renderReports();
}

/* ===== 运单档案 =====
   只展示 batch_history 里的真实记录：运单号就是模型返回的 case_id，网点维度换成批次，
   收件人、AI 置信度这些历史记录里根本不存在的字段一律去掉，不再虚构。 */
const rec = { keyword: "", start: "", end: "", filter: "all" };
let recordsCache = null;

function realRecords() {
  return historyStore.items
    .map((item) => {
      const result = effStruct(item);
      const findings = summarizeFindings(damageFindingsOf(result?.visible_findings));
      const refire = summarizeFindings(histRefire(item));
      const damaged = isDamagedSample(item);
      const elapsed = histElapsed(item);
      return {
        id: item.case_id || item.name || "—",
        fileName: item.name || "—",
        batchId: item.batch_id,
        batch: batchLabel(item.batch_id),
        time: histTime(item),
        date: histDate(item),
        status: damaged ? "damaged" : refire.length ? "review" : "normal",
        thumb: histThumb(item),
        damage: findings.length ? findings.join("；") : "外观未见异常",
        quality: readableQuality(result?.image_quality),
        refire: refire.length ? refire.join("；") : "无需补拍",
        recheck: item.recheck?.count || 0,
        duration: elapsed != null ? Number(elapsed).toFixed(2) : "—",
      };
    })
    .sort((a, b) => String(b.date).localeCompare(String(a.date)) || String(b.id).localeCompare(String(a.id)));
}

const REC_STATUS_META = {
  normal: { label: "正常", cls: "ok" },
  damaged: { label: "破损", cls: "bad" },
  review: { label: "待补拍", cls: "warn" },
};

function renderRecords() {
  const all = recordsCache || (recordsCache = realRecords());
  const keyword = rec.keyword.toLowerCase();
  const list = all.filter((r) => {
    if (rec.filter !== "all" && r.status !== rec.filter) return false;
    if (keyword && !(
      r.id.toLowerCase().includes(keyword)
      || r.fileName.toLowerCase().includes(keyword)
      || r.batchId.toLowerCase().includes(keyword)
    )) return false;
    if (rec.start && r.date < rec.start) return false;
    if (rec.end && r.date > rec.end) return false;
    return true;
  });
  const countEl = $("recCount");
  if (countEl) countEl.textContent = `共 ${list.length} 条记录`;
  $("recList").innerHTML = list.length ? list.map((r, i) => {
    const meta = REC_STATUS_META[r.status];
    return `<button class="card rec-item" data-idx="${i}" type="button">
      <span class="rec-thumb">${thumbMarkup(r.thumb)}${r.status === "damaged" ? '<i class="rec-dot"></i>' : ""}</span>
      <span class="rec-main"><strong>${escapeHtml(r.id)}</strong><small>${escapeHtml(r.time)} · ${escapeHtml(r.batch)} · ${escapeHtml(r.fileName)}</small></span>
      <span class="rec-side"><em class="pill-badge ${meta.cls}">${meta.label}</em><i class="rec-arrow"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3.5L10.5 8 6 12.5"/></svg></i></span>
    </button>`;
  }).join("") : '<div class="card placeholder-card"><div class="empty-state">没有符合条件的运单记录</div></div>';
  $("recList").dataset.shown = JSON.stringify(list.map((r) => r.id));
  window.__recShown = list;
}

function openRecordModal(r) {
  const meta = REC_STATUS_META[r.status];
  $("recModalBody").innerHTML = `
    <div class="recm-top">
      <span class="recm-thumb">${thumbMarkup(r.thumb)}${r.status === "damaged" ? '<i class="rec-dot"></i>' : ""}</span>
      <div class="recm-id"><strong>${escapeHtml(r.id)}</strong><small>${escapeHtml(r.fileName)} · ${escapeHtml(r.batch)}</small><em class="pill-badge ${meta.cls}">${meta.label}</em></div>
    </div>
    <div class="recm-grid">
      <div><span>检测时间</span><strong>${escapeHtml(r.time)}</strong></div>
      <div><span>所属批次</span><strong>${escapeHtml(r.batch)}</strong></div>
      <div><span>检测耗时</span><strong>${r.duration === "—" ? "—" : `${escapeHtml(r.duration)} s`}</strong></div>
      <div><span>图像质量</span><strong>${escapeHtml(r.quality)}</strong></div>
    </div>
    <div class="recm-note"><span>检测结论</span><p>${escapeHtml(r.damage)}</p></div>
    <div class="recm-note"><span>补拍建议${r.recheck ? `（已补拍 ${r.recheck} 次）` : ""}</span><p>${escapeHtml(r.refire)}</p></div>`;
  $("recModal").hidden = false;
}

function initializeRecords() {
  $("recKeyword")?.addEventListener("input", (e) => { rec.keyword = e.target.value.trim(); renderRecords(); });
  $("recStart")?.addEventListener("change", (e) => { rec.start = e.target.value; renderRecords(); });
  $("recEnd")?.addEventListener("change", (e) => { rec.end = e.target.value; renderRecords(); });
  $("recFilter")?.addEventListener("change", (e) => { rec.filter = e.target.value; renderRecords(); });
  $("recList")?.addEventListener("click", (e) => {
    const item = e.target.closest(".rec-item");
    if (!item) return;
    const list = window.__recShown || [];
    const r = list[Number(item.dataset.idx)];
    if (r) openRecordModal(r);
  });
  const closeModal = () => { $("recModal").hidden = true; };
  $("recModalClose")?.addEventListener("click", closeModal);
  $("recModal")?.addEventListener("click", (e) => { if (e.target === $("recModal")) closeModal(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("recModal") && !$("recModal").hidden) closeModal(); });
  renderRecords();
}

/* ===== 异常处理（批量补拍队列） =====
   数据来源：/api/batch/pending 扫描 batch_history 中所有批量记录的已完成样本，
   以前端统一口径 refireReason(有效结果) 判定哪些包裹仍需补拍。
   补拍流程：选择新照片 → /api/infer-local 重新检测 → /api/batch/recheck-save
   就地写回对应 record.json → 队列 / 看板 / 运单档案实时刷新，刷新页面后依然保留。 */
const exc = { queue: [], selected: "", query: "", running: false, loading: true, loadError: null, pending: null };

function excEffStruct(item) {
  return item.recheck?.structured ?? item.structured ?? null;
}

function excThumb(item) {
  return item.image_url || "";
}

function excKey(item) {
  return `${item.batch_id}#${item.index}`;
}

// 队列按搜索关键词（文件名 / 批次号 / 补拍原因）过滤，列表与详情共用同一份结果。
function excVisible() {
  const keyword = exc.query.trim().toLowerCase();
  if (!keyword) return exc.queue;
  return exc.queue.filter((item) => {
    const haystack = [
      item.name || "", item.batch_id || "", item.case_id || "",
      ...refireReason(excEffStruct(item)),
    ].join(" ").toLowerCase();
    return haystack.includes(keyword);
  });
}

function excSelectedItem() {
  const visible = excVisible();
  return visible.find((item) => excKey(item) === exc.selected) || visible[0] || null;
}

async function loadExceptionQueue() {
  exc.loading = true;
  exc.loadError = null;
  renderException();
  try {
    const data = await jsonFetch("/api/batch/pending");
    const items = (data.items || []).filter((item) => refireReason(excEffStruct(item)).length);
    const alive = new Set(items.map(excKey));
    exc.queue = items;
    if (exc.selected && !alive.has(exc.selected)) exc.selected = "";
    if (!exc.selected && items.length) exc.selected = excKey(items[0]);
  } catch (error) {
    exc.queue = [];
    exc.loadError = error.message;
  } finally {
    exc.loading = false;
  }
  renderException();
}

function excSyncOtherViews() {
  // 补拍结果写回后重新拉取 batch_history，让运单档案、工作台、数据报表都读到最新状态。
  recordsCache = null;
  renderRecords();
  renderDashboard();
  loadHistoryStore().then(() => {
    recordsCache = null;
    renderRecords();
    renderDashboard();
    renderReports();
  });
  const current = excSelectedItem();
  if (current && batch.id === current.batch_id && !batch.running) {
    const sample = batch.samples[current.index];
    if (sample) {
      sample.recheck = sample.recheck || {};
      sample.recheck.structured = current.recheck?.structured ?? null;
      sample.recheck.elapsed = current.recheck?.elapsed_seconds ?? null;
      sample.recheck.count = current.recheck?.count ?? 0;
      sample.recheck.previewUrl = current.recheck?.image_url || sample.recheck.previewUrl || "";
      renderBatchAll();
    }
  }
}

// 选择照片只做暂存（ObjectURL 预览），必须点击「运行补拍复检」才真正调用模型。
function stageExceptionPhoto(file) {
  if (exc.pending?.url) URL.revokeObjectURL(exc.pending.url);
  exc.pending = { file, url: URL.createObjectURL(file) };
  exc.error = null;
  renderException();
}

function clearExceptionPending() {
  if (exc.pending?.url) URL.revokeObjectURL(exc.pending.url);
  exc.pending = null;
}

async function runExceptionRecheck(item) {
  if (exc.running || !exc.pending?.file) return;
  exc.running = true;
  exc.error = null;
  renderException();
  try {
    const imageData = await fileAsDataUrl(exc.pending.file);
    const data = await jsonFetch("/api/infer-local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        case_id: `${item.batch_id}-${item.index}-recheck`,
        model: modelPath(),
        image_data: imageData,
      }),
    });
    if (!data.structured) throw new Error("模型未返回结构化结果，请重试");
    const save = await jsonFetch("/api/batch/recheck-save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        batch_id: item.batch_id,
        index: item.index,
        structured: data.structured,
        elapsed_seconds: data.inference?.elapsed_seconds ?? null,
        image_data: imageData,
      }),
    });
    item.recheck = save.recheck;
    clearExceptionPending();
  } catch (error) {
    exc.error = error.message;
  } finally {
    exc.running = false;
  }
  // 复检后若已无需补拍则自动移出队列，否则停留在当前条目继续展示复检结果。
  const stillRefire = refireReason(excEffStruct(item)).length;
  if (!stillRefire) {
    exc.queue = exc.queue.filter((entry) => entry !== item);
    if (exc.selected === excKey(item)) exc.selected = "";
  }
  excSyncOtherViews();
  renderException();
}

// 与详情页 buildRecheckSummary 同款结论文案。
function excRecheckSummary(item) {
  const rc = item.recheck?.structured;
  if (!rc) return null;
  const initQ = readableQuality(item.structured?.image_quality);
  const initRefire = refireReason(item.structured);
  const initPart = initRefire.length
    ? `初检判定：图片质量「${initQ}」，证据不足、存在补拍建议，需要补拍`
    : `初检判定：图片质量「${initQ}」`;
  const rcQ = readableQuality(rc.image_quality);
  const rcDamage = damageFindingsOf(rc.visible_findings);
  const rcRefire = refireReason(rc);
  if (!rcRefire.length) {
    const tail = rcDamage.length
      ? `检出「${rcDamage[0]}」，图像证据清晰、取证充分，无需再次补拍`
      : "箱体完整清晰、证据充足，无破损异常，无需再次补拍";
    return { pass: true, text: `${initPart}；复检图片质量「${rcQ}」，${tail}。` };
  }
  return { pass: false, text: `${initPart}；复检图片质量「${rcQ}」，画面仍存在「${rcRefire[0]}」等问题，依旧需要重新拍摄。` };
}

function excStatusBadge(item) {
  const rcStruct = item.recheck?.structured;
  if (rcStruct) {
    return refireReason(rcStruct).length
      ? '<em class="pill-badge bad">仍需补拍</em>'
      : '<em class="pill-badge ok">复检通过</em>';
  }
  return '<em class="pill-badge warn">待补拍</em>';
}

function renderExceptionQueueList(visible) {
  const rows = visible.length ? visible.map((item) => {
    const reasons = refireReason(excEffStruct(item));
    return `<button class="exc-row ${excKey(item) === exc.selected ? "active" : ""}" data-key="${escapeHtml(excKey(item))}">
      <img class="exc-row-thumb" src="${escapeHtml(excThumb(item))}" alt="">
      <span class="exc-row-main">
        <strong>${escapeHtml(item.name || item.case_id || "样本")}</strong>
        <small>${escapeHtml(item.batch_id)} · ${escapeHtml(reasons[0] || "")}${reasons.length > 1 ? ` 等 ${reasons.length} 项` : ""}</small>
      </span>
      ${item.recheck?.count ? `<span class="exc-row-count">已复检 ${item.recheck.count} 次</span>` : ""}
      ${excStatusBadge(item)}
    </button>`;
  }).join("") : '<div class="empty-state">没有匹配的待补拍样本</div>';
  return `<div class="card exc-queue-card">
    <div class="exc-queue-head">
      <h3 class="card-title">补拍队列</h3>
      <span class="exc-queue-total">${visible.length} / ${exc.queue.length} 件</span>
      <label class="exc-search"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><circle cx="9" cy="9" r="5.5"/><path d="M13.2 13.2L17 17"/></svg>
        <input id="excSearch" type="search" placeholder="搜索文件名 / 批次号 / 补拍原因" value="${escapeHtml(exc.query)}" autocomplete="off">
      </label>
    </div>
    <div class="exc-queue-list" id="excQueueList">${rows}</div>
  </div>`;
}

function renderExceptionStage(item) {
  // 流程行与明细展示"最终有效结果"：有复检以复检为准，与包裹详情页口径一致。
  const final = excEffStruct(item);
  const findings = damageFindingsOf(final?.visible_findings);
  const locations = Array.isArray(final?.evidence_location) ? final.evidence_location : [];
  const followUps = refireReason(final);
  const finalElapsed = item.recheck?.structured ? item.recheck.elapsed_seconds : item.elapsed_seconds;
  const rc = item.recheck || {};
  const rcStruct = rc.structured;
  const rcFindings = rcStruct ? damageFindingsOf(rcStruct.visible_findings) : [];
  const rcRefire = rcStruct ? refireReason(rcStruct) : [];
  const summary = excRecheckSummary(item);
  // 已选照片优先显示本次暂存的预览，其次回落到服务端持久化的补拍图。
  const preview = exc.pending?.url || rc.image_url || "";
  const running = exc.running;
  const canRun = !!exc.pending?.file && !running;
  return `<div class="exc-card-wrap">
    <div class="card exc-left">
      <div class="card-head"><div><h3 class="card-title">包裹原图</h3><span class="card-sub">${escapeHtml(item.name || item.case_id || "样本")} · ${escapeHtml(item.batch_id)}</span></div><span class="exc-zoom-hint">悬停放大 · 点击看大图</span></div>
      <div class="exc-image" id="excImage" role="button" tabindex="0" title="点击查看大图"><img src="${escapeHtml(excThumb(item))}" alt="${escapeHtml(item.name || "")} 包裹图"></div>
    </div>
    <div class="card exc-right">
      <div class="card-head"><div><h3 class="card-title">补拍复检分析${rc.count ? `<em>已复检 ${rc.count} 次</em>` : ""}</h3><span class="card-sub">选择补拍照片后运行，调用模型重新检测</span></div>
        ${excStatusBadge(item)}</div>
      <div class="recheck-intake">
        <label class="exc-upload-bar${running ? " disabled" : ""}" id="excUpload">
          <input type="file" accept="image/jpeg,image/png,image/webp"${running ? " disabled" : ""}>
          ${preview
            ? `<img class="exc-upload-thumb" src="${escapeHtml(preview)}" alt="补拍照片">`
            : '<span class="exc-upload-thumb exc-upload-empty"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M10 4.5v11M4.5 10h11"/></svg></span>'}
          <span class="exc-upload-text">${running ? "模型重新检测中…" : (exc.pending?.file ? "已选择补拍照片，点击可更换" : (rc.image_url ? "上次补拍照片，点击可重新选择" : "点击选择补拍照片"))}</span>
          <span class="exc-upload-btn">${running ? "检测中…" : "选择照片"}</span>
        </label>
        <button class="primary full" id="excRun" ${canRun ? "" : "disabled"}>${running ? "复检检测中…" : "运行补拍复检"}</button>
        ${exc.error ? `<div class="recheck-error">${escapeHtml(exc.error)}</div>` : ""}
      </div>
      <div class="evidence-flow">
        <div class="flow-row"><span>01</span><div><strong>图片质量</strong><small>清晰度 / 遮挡 / 证据充分性</small></div><b>${final ? escapeHtml(readableQuality(final.image_quality)) : "—"}</b></div>
        <div class="flow-row"><span>02</span><div><strong>可见异常</strong><small>不推断内部不可见损伤</small></div><b>${final ? (findings.length ? `${findings.length} 项` : "未见异常") : "—"}</b></div>
        <div class="flow-row"><span>03</span><div><strong>补拍建议</strong><small>只在证据不足时生成</small></div><b>${final ? (followUps.length ? `${followUps.length} 项` : "无需补拍") : "—"}</b></div>
        <div class="flow-row"><span>04</span><div><strong>人工确认</strong><small>业务提交前保留复核</small></div><b>必需</b></div>
      </div>
      <div class="finding-detail">
        <div><span>VISIBLE FINDING</span><strong title="${escapeHtml(summarizeFindings(findings).join("；"))}">${escapeHtml(summarizeFindings(findings).join("；") || (final ? "未发现可确认异常" : "—"))}</strong></div>
        <div><span>EVIDENCE LOCATION</span><strong title="${escapeHtml(summarizeFindings(locations).join("；"))}">${escapeHtml(summarizeFindings(locations).join("；") || "—")}</strong></div>
        <div><span>INFERENCE LATENCY</span><strong>${finalElapsed != null ? `${Number(finalElapsed).toFixed(2)} s` : "—"}</strong></div>
      </div>
      ${rcStruct ? `<div class="recheck-result">
        <div class="recheck-row"><span>复检图片质量</span><b>${escapeHtml(readableQuality(rcStruct.image_quality))}</b></div>
        <div class="recheck-row"><span>复检可见异常</span><b>${escapeHtml(rcFindings.join("；") || "未检出纸箱破损异常")}</b></div>
        <div class="recheck-row"><span>复检补拍建议</span><b>${escapeHtml(rcRefire.join("；") || "无需补拍")}</b></div>
        <div class="recheck-row"><span>复检推理耗时</span><b>${rc.elapsed_seconds != null ? `${Number(rc.elapsed_seconds).toFixed(2)} s` : "—"}</b></div>
        ${summary ? `<div class="recheck-summary ${summary.pass ? "pass" : "fail"}"><span>${summary.pass ? "复检通过" : "仍需补拍"}</span><p>${escapeHtml(summary.text)}</p></div>` : ""}
      </div>` : ""}
    </div>
  </div>`;
}

// 窄屏下两卡改为上下堆叠，宽度相同，用图片高度补齐差值让两卡等高；
// 宽屏双列时由 grid 的 align-items: stretch 自动等高。
function syncExceptionHeights() {
  const wrap = document.querySelector(".exc-card-wrap");
  const left = wrap?.querySelector(".exc-left");
  const right = wrap?.querySelector(".exc-right");
  const image = wrap?.querySelector(".exc-image");
  if (!left || !right || !image) return;
  const stacked = getComputedStyle(wrap).gridTemplateColumns.trim().split(/\s+/).length === 1;
  if (!stacked) {
    // 双列时交回 flex: 1 与 grid 的 align-items: stretch 自动等高。
    image.style.flex = "";
    image.style.minHeight = "";
    image.style.maxHeight = "";
    image.style.height = "";
    return;
  }
  // flex-basis 会覆盖 height，堆叠场景改为固定高度直接控制。
  image.style.flex = "none";
  image.style.minHeight = "0";
  image.style.maxHeight = "none";
  image.style.height = "";
  const delta = right.offsetHeight - left.offsetHeight;
  image.style.height = `${Math.max(200, image.offsetHeight + delta)}px`;
}

window.addEventListener("resize", () => {
  if (document.querySelector(".exc-card-wrap")) syncExceptionHeights();
});

function renderException() {
  const stage = $("excStage");
  const total = exc.queue.length;
  const remaining = $("excRemaining");
  if (remaining) remaining.textContent = String(total);
  if (exc.loading) {
    stage.innerHTML = '<div class="card placeholder-card"><div class="empty-state">正在读取补拍队列…</div></div>';
    return;
  }
  if (exc.loadError) {
    stage.innerHTML = `<div class="card placeholder-card"><div class="empty-state">补拍队列读取失败：${escapeHtml(exc.loadError)}</div></div>`;
    return;
  }
  if (!total) {
    stage.innerHTML = `<div class="card exc-done"><svg viewBox="0 0 48 48" fill="none" stroke="#2e9e6f" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><circle cx="24" cy="24" r="20" stroke-opacity=".25"/><path d="M15 24.5l6 6L33 18"/></svg><h3>补拍队列已清空</h3><p>batch_history 中所有批量样本均已完成取证，无需补拍。</p><button class="secondary" id="excReload">重新加载队列</button></div>`;
    $("excReload")?.addEventListener("click", loadExceptionQueue);
    return;
  }
  const visible = excVisible();
  const item = excSelectedItem();
  stage.innerHTML = renderExceptionQueueList(visible)
    + (item ? renderExceptionStage(item) : '<div class="card placeholder-card"><div class="empty-state">未选中样本</div></div>');
  const search = $("excSearch");
  search?.addEventListener("input", () => {
    exc.query = search.value;
    const caret = search.selectionStart;
    renderException();
    const again = $("excSearch");
    again?.focus();
    again?.setSelectionRange(caret, caret);
  });
  $("excQueueList")?.querySelectorAll(".exc-row").forEach((row) => {
    row.addEventListener("click", () => {
      if (exc.running) return;
      if (row.dataset.key !== exc.selected) clearExceptionPending();
      exc.selected = row.dataset.key;
      exc.error = null;
      renderException();
    });
  });
  if (!item) return;
  $("excImage")?.addEventListener("click", () => openLightbox(excThumb(item)));
  const fileInput = stage.querySelector("#excUpload input[type=file]");
  fileInput?.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (!file) return;
    stageExceptionPhoto(file);
  });
  $("excRun")?.addEventListener("click", () => runExceptionRecheck(item));
  syncExceptionHeights();
}

async function initialize() {
  initializeNavigation();
  renderDashboard();
  bindDonutLink($("dashTypeDonut"));
  initializeReports();
  initializeRecords();
  renderException();
  $("quickSingle")?.addEventListener("click", () => document.querySelector('.nav-item[data-view="application"][data-mode="single"]')?.click());
  document.querySelectorAll(".view-all[data-view]").forEach((b) => b.addEventListener("click", () => document.querySelector(`.nav-item[data-view="${b.dataset.view}"]`)?.click()));
  $("refreshStatus")?.addEventListener("click", refreshStatus);
  $("scanButton").addEventListener("click", scanModel);
  $("prepareButton").addEventListener("click", prepareConfig);
  $("exportButton").addEventListener("click", exportBundle);
  $("datasetButton").addEventListener("click", loadDataset);
  $("findingsToggle")?.addEventListener("click", () => {
    const panel = $("findingsPanel");
    const open = panel.hidden;
    panel.hidden = !open;
    $("findingsToggle").setAttribute("aria-expanded", String(open));
  });
  $("loadReference")?.addEventListener("click", loadReference);
  $("runReport")?.addEventListener("click", runReport);
  $("parcelImage").addEventListener("change", previewParcel);
  const sourcePill = $("sampleSource");
  const toggleSourcePill = (event) => {
    event.preventDefault();
    event.stopPropagation();
    sourcePill.setAttribute("aria-expanded", String(sourcePill.getAttribute("aria-expanded") !== "true"));
  };
  sourcePill.addEventListener("click", toggleSourcePill);
  sourcePill.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") toggleSourcePill(event);
  });
  $("queueEvidence").addEventListener("click", runLocalEvidence);
  initializeBatch();

  const requestedView = new URLSearchParams(window.location.search).get("view");
  const requestedButton = document.querySelector(`.nav-item[data-view="${requestedView}"]`);
  if (requestedButton) requestedButton.click();
  else document.querySelector(".nav-item.active")?.setAttribute("aria-current", "page");

  try {
    await loadDefaults();
  } catch (error) {
    setText("runtimeLabel", "默认路径读取失败");
  }

  await Promise.all([refreshStatus(), loadDataset(), loadBatchHistory()]);

  // 工作台 / 运单档案 / 数据报表的唯一数据源：batch_history 真实记录。
  await loadHistoryStore();
  recordsCache = null;
  renderDashboard();
  renderReports();
  renderRecords();
}

document.addEventListener("DOMContentLoaded", initialize);
