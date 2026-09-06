const state = {
  reference: "",
  scan: null,
  dataset: null,
  parcelFile: null,
  parcelUrl: null,
};

const $ = (id) => document.getElementById(id);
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
      $(`view-${button.dataset.view}`).classList.add("active");
      const url = new URL(window.location.href);
      url.searchParams.set("view", button.dataset.view);
      window.history.replaceState({}, "", url);
      window.scrollTo({ top: 0, behavior: "auto" });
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
    $("runtimeLabel").textContent = data.ready ? "Ascend 运行条件满足" : staticReady ? "本地编排模式" : "资产待检查";
    $("executionState").textContent = data.ready ? "NPU_PREFLIGHT_PASS" : staticReady ? "PLAN_READY" : "STATIC_CHECK";
    $("navMigration").textContent = staticReady ? "●" : "!";
    $("navMigration").className = `nav-state ${staticReady ? "done" : ""}`;
    document.querySelector(".env-dot").classList.toggle("ready", data.ready);

    if (data.ready) setStatus("migrationStatus", "NPU 环境就绪", "success");
    else if (staticReady) setStatus("migrationStatus", "PLAN_READY · NPU 待接入", "warning");
    else setStatus("migrationStatus", "静态检查待处理", "warning");
    renderPipeline(data.checks, staticReady);
  } catch (error) {
    setStatus("migrationStatus", "状态读取失败", "warning");
    $("runtimeLabel").textContent = "服务异常";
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
    $("navDataset").classList.toggle("done", data.valid);
    $("datasetImage").src = `/api/dataset-image?path=${encodeURIComponent(datasetPath())}`;
  } catch (error) {
    setStatus("datasetStatus", "校验失败", "warning");
    $("navDataset").classList.remove("done");
    $("dataPath").textContent = error.message;
  } finally {
    if (button) setButtonBusy(button, false, "校验中", "重新校验");
  }
}

async function loadReference() {
  const button = $("loadReference");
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
    $("navReport").classList.add("done");
    if (selfCheck && precision.passed) {
      setStatus("reportStatus", "口径校验通过", "success");
      $("reportHint").textContent = "参考日志自对齐 · 不是团队 NPU 成绩";
    } else {
      setStatus("reportStatus", precision.passed ? "真实日志通过" : "报告已生成", precision.passed ? "success" : "warning");
      $("reportHint").textContent = "候选日志与参考日志已完成逐步比较";
    }
  } catch (error) {
    setStatus("reportStatus", "生成失败", "warning");
    $("navReport").classList.remove("done");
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
  $("sampleSource").textContent = sourceText;
  $("queueEvidence").disabled = false;
  $("queueEvidence").textContent = "运行本地视觉烟测";
}

function previewParcel() {
  const file = $("parcelImage").files[0];
  showParcel(file, "本地上传图片，仅用于当前工作台推理。请确认图片权属和隐私。");
}

async function loadDemoSamples() {
  try {
    const data = await jsonFetch("/api/demo-samples");
    if (!data.samples.length) {
      $("demoSamples").innerHTML = "<small>未发现已筛查样例</small>";
      return;
    }
    $("demoSamples").innerHTML = data.samples.map((sample) => (
      `<button class="secondary sample-button" data-url="${escapeHtml(sample.url)}" data-name="${escapeHtml(sample.name)}" data-note="${escapeHtml(sample.note)}">${escapeHtml(sample.name)}</button>`
    )).join("");
    document.querySelectorAll(".sample-button").forEach((button) => {
      button.addEventListener("click", async () => {
        try {
          setButtonBusy(button, true, "载入中", button.dataset.name);
          const response = await fetch(button.dataset.url);
          if (!response.ok) throw new Error(`样例载入失败：HTTP ${response.status}`);
          const blob = await response.blob();
          const file = new File([blob], `${button.dataset.name}.jpg`, { type: "image/jpeg" });
          showParcel(file, `${button.dataset.note}。来源：暨南大学官全龙团队 Corrugated Cardboard Boxes Dataset。`);
        } catch (error) {
          $("sampleSource").textContent = error.message;
        } finally {
          setButtonBusy(button, false, "载入中", button.dataset.name);
        }
      });
    });
  } catch (error) {
    $("demoSamples").innerHTML = `<small>${escapeHtml(error.message)}</small>`;
  }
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
    $("qualityValue").textContent = readableQuality(result?.image_quality);
    $("findingValue").textContent = findings.length ? `${findings.length} 项` : result ? "未见异常" : "查看输出";
    $("followUpValue").textContent = followUps.length ? `${followUps.length} 项` : "无需补拍";
    $("reviewValue").textContent = "必需";
    $("findingText").textContent = findings.join("；") || "未发现可确认异常";
    $("locationText").textContent = locations.join("；") || "—";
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
    $("navApplication").classList.add("done");
    button.textContent = "重新运行视觉烟测";
  } catch (error) {
    setStatus("applicationStatus", "本地推理失败", "warning");
    $("navApplication").classList.remove("done");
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

function followUpsOf(result) {
  return (Array.isArray(result?.follow_up_shots) ? result.follow_up_shots : []).filter((text) => isDamageFinding(text));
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
    .map((sample) => ({ sample, items: followUpsOf(effStruct(sample)) }))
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

function donutChart(items, center, centerSub) {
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
      <thead><tr><th>状态</th><th>数量</th><th>占比</th><th>分布</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

function renderBatchDashboard() {
  const total = batch.samples.length;
  const done = batch.samples.filter((sample) => sample.status === "done");
  const failed = batch.samples.filter((sample) => sample.status === "failed");
  const elapsedList = batch.samples.map((sample) => effElapsed(sample)).filter((value) => value != null);
  const totalElapsed = elapsedList.reduce((sum, value) => sum + value, 0);
  const avg = elapsedList.length ? totalElapsed / elapsedList.length : null;
  const overview = [
    ["任务编号", batch.id || "—"],
    ["样本总数", total],
    ["已完成", done.length],
    ["失败", failed.length],
    ["累计耗时", elapsedList.length ? `${totalElapsed.toFixed(1)} s` : "—"],
    ["平均时延", avg != null ? `${avg.toFixed(2)} s` : "—"],
  ];
  $("dashOverview").innerHTML = overview.map((item) => `<div><span>${item[0]}</span><strong>${escapeHtml(String(item[1]))}</strong></div>`).join("");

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

  const refireCount = done.filter((sample) => followUpsOf(effStruct(sample)).length).length;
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
  const findings = damageFindingsOf(result?.visible_findings);
  const locations = Array.isArray(result?.evidence_location) ? result.evidence_location : [];
  const followUps = followUpsOf(result);
  const normalNotes = normalObservationsOf(result);
  body.innerHTML = `
    <div class="detail-meta">
      <img src="${batchThumb(sample)}" alt="">
      <div><strong title="${escapeHtml(sample.name)}">${escapeHtml(sample.name)}</strong>
      <small>${BATCH_STATUS_TEXT[sample.status]}${sample.caseId ? ` · ${escapeHtml(sample.caseId)}` : ""}${sample.elapsed != null ? ` · ${sample.elapsed.toFixed(2)} s` : ""}</small></div>
    </div>
    <div class="evidence-flow">
      <div class="flow-row"><span>01</span><div><strong>图片质量</strong><small>清晰度 / 遮挡 / 证据充分性</small></div><b>${sample.status === "done" ? escapeHtml(readableQuality(result?.image_quality)) : "—"}</b></div>
      <div class="flow-row"><span>02</span><div><strong>可见异常</strong><small>不推断内部不可见损伤</small></div><b>${findings.length ? `${findings.length} 项` : sample.status === "done" ? "未见异常" : "—"}</b></div>
      <div class="flow-row"><span>03</span><div><strong>补拍建议</strong><small>只在证据不足时生成</small></div><b>${followUps.length ? `${followUps.length} 项` : sample.status === "done" ? "无需补拍" : "—"}</b></div>
      <div class="flow-row"><span>04</span><div><strong>人工确认</strong><small>业务提交前保留复核</small></div><b>必需</b></div>
    </div>
    <div class="finding-detail">
      <div><span>VISIBLE FINDING</span><strong title="${escapeHtml(findings.join("；"))}">${escapeHtml(findings.join("；") || (sample.status === "done" ? "未发现可确认异常" : "—"))}</strong></div>
      <div><span>EVIDENCE LOCATION</span><strong title="${escapeHtml(locations.join("；"))}">${escapeHtml(locations.join("；") || "—")}</strong></div>
      <div><span>INFERENCE LATENCY</span><strong>${sample.elapsed != null ? `${sample.elapsed.toFixed(2)} s` : "—"}</strong></div>
    </div>
    ${followUps.length ? `<div class="detail-followup"><span>初检补拍建议</span><small>${escapeHtml(followUps.join("；"))}</small></div>` : ""}
    ${normalNotes.length ? `<div class="detail-normal-note"><span>正常现象（不计入破损）</span><small>${escapeHtml(normalNotes.join("；"))}</small></div>` : ""}
    ${followUps.length ? renderRecheckPanel(sample) : ""}
    <pre class="json-contract">${escapeHtml(JSON.stringify({
      name: sample.name, case_id: sample.caseId, status: sample.status,
      runtime: "local_cuda_smoke_test", npu_verified: false,
      result: result || null, raw_output: result ? undefined : sample.error || undefined,
      elapsed_seconds: sample.elapsed, human_review: true,
    }, null, 2))}</pre>`;
  body.querySelector(".detail-meta img")?.addEventListener("click", () => openLightbox(batchThumb(sample)));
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
        <label class="recheck-upload${running ? " disabled" : ""}">
          <input type="file" accept="image/jpeg,image/png,image/webp"${running ? " disabled" : ""}>
          <div class="recheck-preview${previewSrc ? " has-image" : ""}">
            ${previewSrc
              ? `<img src="${previewSrc}" alt="补拍照片预览"><span class="recheck-repick">${running ? "复检检测中…" : "点击重新选择补拍照片"}</span>`
              : `<span class="recheck-placeholder">${running ? "复检检测中…" : "点击此区域选择补拍照片"}</span>`}
          </div>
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
  const initRefire = followUpsOf(init);
  const initPart = initRefire.length
    ? `初检判定：图片质量「${initQ}」，证据不足、存在补拍建议，需要补拍`
    : `初检判定：图片质量「${initQ}」`;
  const rcQ = readableQuality(rc.image_quality);
  const rcDamage = damageFindingsOf(rc.visible_findings);
  const rcRefire = followUpsOf(rc);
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
  const refs = followUpsOf(r);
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
  const fileInput = container.querySelector(".recheck-upload input[type=file]");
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
  // 复检成功则持久化（初检结果不覆盖，复检结果追加保存），刷新后仍生效。
  if (success) {
    try { await saveBatchHistory(); } catch (error) { console.warn("复检结果保存失败", error); }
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
  $("navApplication").classList.add("done");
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
            file: null, dataUrl: null, previewUrl: "", running: false, error: null,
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

async function initialize() {
  initializeNavigation();
  $("refreshStatus").addEventListener("click", refreshStatus);
  $("scanButton").addEventListener("click", scanModel);
  $("prepareButton").addEventListener("click", prepareConfig);
  $("exportButton").addEventListener("click", exportBundle);
  $("datasetButton").addEventListener("click", loadDataset);
  $("loadReference").addEventListener("click", loadReference);
  $("runReport").addEventListener("click", runReport);
  $("parcelImage").addEventListener("change", previewParcel);
  $("queueEvidence").addEventListener("click", runLocalEvidence);
  initializeBatch();

  const requestedView = new URLSearchParams(window.location.search).get("view");
  const requestedButton = document.querySelector(`.nav-item[data-view="${requestedView}"]`);
  if (requestedButton) requestedButton.click();
  else document.querySelector(".nav-item.active")?.setAttribute("aria-current", "page");

  try {
    await loadDefaults();
  } catch (error) {
    $("runtimeLabel").textContent = "默认路径读取失败";
  }

  await Promise.all([refreshStatus(), loadDataset(), loadDemoSamples(), loadBatchHistory()]);
}

document.addEventListener("DOMContentLoaded", initialize);
