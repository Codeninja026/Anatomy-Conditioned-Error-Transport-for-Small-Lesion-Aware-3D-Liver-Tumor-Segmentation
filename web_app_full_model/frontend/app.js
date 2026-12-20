/* ACET-Net two-stage web app — vanilla JS, no build step, no CDN (offline-safe). */
"use strict";

const $ = (id) => document.getElementById(id);
const BLANK_IMG =
  "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
const LAST_JOB_KEY = "acet.lastJob";

const state = {
  ctFile: null,
  gtFile: null,
  jobId: null,
  activeJob: null,
  busy: false,
  meta: null,
  report: null,
  profile: null,
  lastSeq: -1,
  pollTimer: null,
  ws: null,
  maxUploadMB: 500,
  patchHistory: [],
};

/* ------------------------------------------------------------------ utils */
function fmt(n, digits = 2) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return Number(n).toFixed(digits);
}
function fmtProbability(n, digits = 1) {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
  return `${(Number(n) * 100).toFixed(digits)}%`;
}
function setStatus(msg) { $("jobStatus").textContent = msg; }
function showError(msg) {
  const box = $("errorBox");
  box.textContent = msg;
  box.classList.remove("hidden");
}
function clearError() { $("errorBox").classList.add("hidden"); }

function setBusy(on) {
  state.busy = on;
  $("runBtn").disabled = on || !state.ctFile;
  ["roiThreshold", "padMm", "ttaToggle", "manualCt", "manualGt", "welcomeUpload"]
    .forEach((id) => { const el = $(id); if (el) el.disabled = on; });
  document.querySelectorAll(".sample-item").forEach((btn) => {
    btn.disabled = on || btn.dataset.missing === "1";
  });
}

function setImg(img, url) {
  img.dataset.tries = "0";
  img.onerror = () => {
    const tries = Number(img.dataset.tries || 0);
    if (tries >= 2) return;
    img.dataset.tries = String(tries + 1);
    setTimeout(() => {
      img.src = `${url}${url.includes("?") ? "&" : "?"}r=${Date.now()}`;
    }, 600);
  };
  img.src = url;
}

function initPlaceholders() {
  document.querySelectorAll("img").forEach((img) => {
    if (!img.getAttribute("src")) img.src = BLANK_IMG;
  });
}

function setStep(name, status) {
  const li = document.querySelector(`#stepper li[data-step="${name}"]`);
  if (!li) return;
  li.classList.toggle("active", status === "active");
  li.classList.toggle("done", status === "done");
}
function resetStepper() {
  document.querySelectorAll("#stepper li").forEach((li) => {
    li.classList.remove("active", "done");
  });
  setStep("upload", "active");
}
function activateFrom(stepName) {
  const order = ["upload", "preprocess", "stage1", "roi", "stage2", "report"];
  const idx = order.indexOf(stepName);
  order.forEach((s, i) => {
    if (i < idx) setStep(s, "done");
    else if (i === idx) setStep(s, "active");
    else setStep(s, "");
  });
}

/* ---------------------------------------------------------------- health */
async function loadHealth() {
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    const m = h.models || {};
    state.maxUploadMB = Number(h.max_upload_mb || 500);
    $("uploadLimit").textContent = state.maxUploadMB;
    $("welcomeLimit").textContent = `${state.maxUploadMB} MB`;
    $("deviceChip").textContent =
      `device: ${m.device || "?"}${m.cuda_available ? " (GPU)" : " (CPU)"}` +
      (m.stage1_loaded || m.stage2_loaded ? " · models loaded" : "");
  } catch (e) {
    $("deviceChip").textContent = "server unreachable";
  }
}

/* ---------------------------------------------------------- shipped samples */
async function loadSamples() {
  const list = $("sampleList");
  try {
    const r = await fetch("/api/samples");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    if (!data.samples || !data.samples.length) {
      list.innerHTML = `<p class="hint">No shipped samples found — upload a CT above.</p>`;
      return;
    }
    list.innerHTML = "";
    data.samples.forEach((s) => list.appendChild(buildSampleButton(s)));
  } catch (e) {
    list.innerHTML = `<p class="hint">Could not load samples: ${escapeHtml(e.message)}</p>`;
  }
}

function buildSampleButton(s) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "sample-item";
  const meta = [];
  if (s.lesion_count > 0) meta.push(`${s.lesion_count} lesion${s.lesion_count === 1 ? "" : "s"}`);
  if (s.max_diameter_mm > 0) meta.push(`Ø ${s.max_diameter_mm} mm`);
  if (s.total_tumor_volume_mm3 > 0) meta.push(`${s.total_tumor_volume_mm3} mm³`);
  meta.push(`${s.depth} slices`);
  if (s.ct_size_mb) meta.push(`${s.ct_size_mb} MB`);
  btn.innerHTML = `
    <span class="s-left">
      <span class="s-cat">${escapeHtml(s.category_label)}
        ${s.gt_available ? '<span class="sample-gt">GT</span>' : ""}</span>
      <span class="s-meta">${escapeHtml(s.title)}</span>
      <span class="s-meta">${escapeHtml(meta.join(" · "))}</span>
    </span>
    <span class="s-go">Run</span>`;
  if (!s.ct_available) {
    btn.disabled = true;
    btn.dataset.missing = "1";
    btn.title = "sample file missing on server";
  } else {
    btn.disabled = state.busy;
    btn.addEventListener("click", () => runSample(s, btn));
  }
  return btn;
}

async function runSample(s, btn) {
  if (state.busy) return;
  document.querySelectorAll(".sample-item.selected").forEach((item) => item.classList.remove("selected"));
  btn.classList.add("selected");
  $("manualGt").value = "";
  setBusy(true);
  clearError();
  try {
    setStatus(`Loading ${s.patient_id} (${s.category_label})…`);
    const ctResp = await fetch(s.ct_url);
    if (!ctResp.ok) throw new Error(`CT download failed (HTTP ${ctResp.status})`);
    const ctFile = new File([await ctResp.blob()], s.ct, { type: "application/gzip" });
    let gtFile = null;
    if (s.gt_available && s.gt_url) {
      const gtResp = await fetch(s.gt_url);
      if (gtResp.ok) {
        gtFile = new File([await gtResp.blob()], s.gt, { type: "application/gzip" });
      }
    }
    state.ctFile = ctFile;
    state.gtFile = gtFile;
    $("ctFileName").textContent = `Demo case · ${s.ct}`;
    $("gtFileName").textContent = gtFile ? `Reference mask · ${s.gt}` : "No reference mask selected";
    $("gtFileName").classList.toggle("hidden", !gtFile);
    state.profile = null;
    $("runBtn").disabled = state.busy;
    if (gtFile) setStatus(`${s.patient_id} loaded with ground-truth mask — starting two-stage run…`);
    await runJob(ctFile, gtFile, { claimed: true });
  } catch (e) {
    showError(`Sample failed to load: ${e.message}`);
    setBusy(false);
  }
}

/* ----------------------------------------------------------------- inputs */
function bindControls() {
  $("manualCt").addEventListener("change", () => {
    const file = $("manualCt").files[0] || null;
    if (!file) return;
    const problem = validateNifti(file);
    if (problem) {
      showError(problem);
      state.ctFile = null;
      $("ctFileName").textContent = "No CT file selected";
      $("runBtn").disabled = true;
      $("manualCt").value = "";
      return;
    }
    clearError();
    state.ctFile = file;
    state.gtFile = $("manualGt").files[0] || null;
    document.querySelectorAll(".sample-item.selected").forEach((item) => item.classList.remove("selected"));
    $("ctFileName").textContent = `${file.name} · ${formatSize(file.size)}`;
    setStatus("CT volume ready. Add an optional reference mask, then run segmentation.");
    $("runBtn").disabled = state.busy;
  });
  $("manualGt").addEventListener("change", () => {
    const file = $("manualGt").files[0] || null;
    if (!file) {
      state.gtFile = null;
      $("gtFileName").classList.add("hidden");
      return;
    }
    const problem = validateNifti(file);
    if (problem) {
      showError(problem.replace("CT volume", "Reference mask"));
      state.gtFile = null;
      $("gtFileName").classList.add("hidden");
      $("manualGt").value = "";
      return;
    }
    clearError();
    state.gtFile = file;
    $("gtFileName").textContent = `Reference mask · ${file.name} · ${formatSize(file.size)}`;
    $("gtFileName").classList.remove("hidden");
    setStatus(state.ctFile ? "CT and reference mask ready. Run segmentation when ready." : "Reference mask added. Select a CT volume to continue.");
  });
  $("welcomeUpload").addEventListener("click", () => $("manualCt").click());
  $("roiThreshold").addEventListener("input", (e) => {
    $("roiThrVal").textContent = Number(e.target.value).toFixed(2);
  });
  $("padMm").addEventListener("input", (e) => {
    $("padVal").textContent = `${e.target.value} mm`;
  });
  $("thrSlider").addEventListener("input", (e) => {
    $("thrVal").textContent = `≥ ${Number(e.target.value).toFixed(2)}`;
  });
  $("runBtn").addEventListener("click", () => runJob(state.ctFile, state.gtFile));
  $("thrApply").addEventListener("click", applyThreshold);
  $("jumpLesion").addEventListener("click", jumpToLargestLesion);
  $("gradcamBtn").addEventListener("click", computeGradcam);
  let zTimer = null;
  $("zSlider").addEventListener("input", (e) => {
    $("zVal").textContent = e.target.value;
    clearTimeout(zTimer);
    zTimer = setTimeout(() => loadSlices(Number(e.target.value)), 120);
  });
  $("patchHistoryRange").addEventListener("input", (e) => showPatchFrame(Number(e.target.value)));
}

function validateNifti(file) {
  const name = file.name.toLowerCase();
  if (!(name.endsWith(".nii") || name.endsWith(".nii.gz"))) {
    return "Choose a NIfTI file ending in .nii or .nii.gz.";
  }
  if (file.size > state.maxUploadMB * 1024 * 1024) {
    return `File exceeds the ${state.maxUploadMB} MB upload limit.`;
  }
  if (file.size === 0) return "The selected file is empty.";
  return "";
}

function formatSize(bytes) {
  return bytes >= 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

/* ------------------------------------------------------------------ run */
async function runJob(ctFile, gtFile, opts = {}) {
  if (!ctFile) { showError("Upload a CT NIfTI first."); return; }
  if (state.busy && !opts.claimed) {
    setStatus("A scan is already running on this machine — wait for it to finish.");
    return;
  }
  if (!opts.claimed) setBusy(true);
  clearError();
  stopStreaming();
  currentFinalStatus = "";
  resetStepper();
  state.patchHistory = [];
  $("patchHistoryRange").max = 0;
  $("patchHistoryRange").value = 0;
  $("patchHistoryRange").disabled = true;
  $("patchViewLabel").textContent = "Waiting for the first patch";
  $("patchDetail").textContent = "Each preview shows the centre slice of the selected 3D patch.";
  $("welcomePanel").classList.add("hidden");
  $("livePanel").classList.remove("hidden");
  $("liveGrid").classList.add("hidden");
  $("reportPanel").classList.add("hidden");
  $("livePanelTitle").textContent = "Live inference · patch by patch";
  $("liveStageBadge").textContent = "starting…";
  $("liveStageBadge").className = "badge";
  setStatus("Uploading scan…");

  const fd = new FormData();
  fd.append("ct", ctFile);
  if (gtFile) fd.append("gt", gtFile);
  fd.append("roi_threshold", $("roiThreshold").value);
  fd.append("pad_mm", $("padMm").value);
  fd.append("tta", $("ttaToggle").checked ? "true" : "false");

  let resp;
  try {
    resp = await fetch("/api/jobs", { method: "POST", body: fd });
  } catch (e) {
    showError("Upload failed — is the server running? " + e.message);
    setBusy(false);
    return;
  }
  if (!resp.ok) {
    const txt = await resp.text();
    showError(`Server rejected the upload (${resp.status}): ${txt.slice(0, 300)}`);
    setBusy(false);
    return;
  }
  const job = await resp.json();
  state.jobId = job.job_id;
  state.activeJob = job.job_id;
  state.profile = null;
  state.lastSeq = -1;
  setStatus(`Job ${job.job_id} queued — inference runs one scan at a time on this machine.`);
  connectWS(job.job_id);
}

function stopStreaming() {
  if (state.ws) { try { state.ws.close(); } catch (e) {} state.ws = null; }
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
}

function connectWS(jobId) {
  stopStreaming();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/${jobId}`);
  state.ws = ws;
  ws.onmessage = (msg) => {
    if (jobId !== state.activeJob) return;
    try { handleEvent(JSON.parse(msg.data)); } catch (e) { console.error(e); }
  };
  ws.onclose = () => {
    if (state.ws === ws) state.ws = null;
    if (jobId !== state.activeJob) return;
    // Fallback to polling if the socket drops before completion
    if (!["done", "error"].includes(currentFinalStatus)) startPolling(jobId);
  };
  ws.onerror = () => { if (jobId === state.activeJob) startPolling(jobId); };
}

let currentFinalStatus = "";
function startPolling(jobId) {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    if (jobId !== state.activeJob) { stopStreaming(); return; }
    try {
      const r = await fetch(`/api/jobs/${jobId}/events?since=${state.lastSeq + 1}`);
      const data = await r.json();
      data.events.forEach(handleEvent);
      currentFinalStatus = data.status;
      if (data.status === "done" || data.status === "error") stopStreaming();
    } catch (e) { /* keep polling */ }
  }, 1500);
}

function handleEvent(ev) {
  if (typeof ev.seq === "number") {
    if (ev.seq <= state.lastSeq) return;
    state.lastSeq = ev.seq;
  }
  switch (ev.type) {
    case "status":
      activateFrom("preprocess");
      setStatus(ev.message || "Processing…");
      break;
    case "preprocessed":
      setStep("preprocess", "done");
      setStep("upload", "done");
      setStatus(
        `Preprocessed: ${ev.original_shape.join("×")} → ${ev.volume_shape_hwd.join("×")} ` +
        `(spacing ${ev.spacing_xyz.map((v) => fmt(v, 2)).join(", ")} mm)`);
      break;
    case "stage_start":
      activateFrom(ev.stage);
      $("liveStageBadge").textContent = ev.label || ev.stage;
      $("liveStageBadge").className = `badge ${ev.stage}`;
      $("liveProbLabel").textContent = ev.stage === "stage1"
        ? "Stage-1 liver probability (union)"
        : "Tumor probability heatmap";
      setStatus(ev.label || "");
      break;
    case "patch": {
      const stageName = ev.stage === "stage1" ? "Stage 1" : "Stage 2";
      $("patchCounter").innerHTML =
        `<b>${stageName}</b> patch ${ev.idx} / ${ev.total} (${Math.round(ev.progress * 100)}%)`;
      $("patchCoords").textContent =
        `z,y,x start = ${ev.start_zyx.join(", ")} · slice z=${ev.slice_z}`;
      $("timeInfo").textContent =
        `elapsed ${fmt(ev.elapsed_sec, 1)}s · ETA ${fmt(ev.eta_sec, 1)}s`;
      $("stageBar").style.width = `${Math.round(ev.progress * 100)}%`;
      if (ev.previews) {
        $("liveGrid").classList.remove("hidden");
        state.patchHistory.push({ ...ev, frame: state.patchHistory.length + 1 });
        const range = $("patchHistoryRange");
        range.max = String(state.patchHistory.length - 1);
        range.value = String(state.patchHistory.length - 1);
        range.disabled = state.patchHistory.length < 2;
        showPatchFrame(state.patchHistory.length - 1);
      }
      const s = ev.stats || {};
      $("liveStats").textContent = ev.stage === "stage1"
        ? `union-prob mean in patch slice: ${fmt(s.union_prob_mean, 3)}`
        : `tumor-prob mean ${fmt(s.tumor_prob_mean, 3)} · max ${fmt(s.tumor_prob_max, 3)} · tumor pixels in slice: ${s.tumor_pixels_slice ?? "—"}`;
      break;
    }
    case "roi":
      setStep("stage1", "done");
      setStep("roi", "active");
      setStatus(
        `Stage 1 done → ROI box (z,y,x) ${ev.roi_box_zyx.slice(0, 3).join(",")} → ` +
        `${ev.roi_box_zyx.slice(3).join(",")} (threshold ${fmt(ev.roi_threshold, 2)}, pad ${fmt(ev.pad_mm, 0)} mm). ` +
        `Handing the ROI to Stage 2…`);
      setTimeout(() => setStep("roi", "done"), 800);
      break;
    case "stage_done":
      setStep(ev.stage, "done");
      $("stageBar").style.width = "0%";
      setStatus(`${ev.stage === "stage1" ? "Stage 1" : "Stage 2"} finished in ${fmt(ev.elapsed_sec, 1)} s.`);
      break;
    case "done":
      currentFinalStatus = "done";
      state.report = ev.report;
      state.meta = ev.meta;
      activateFrom("report");
      setStep("stage2", "done");
      setStep("report", "done");
      $("liveStageBadge").textContent = "complete";
      $("liveStageBadge").className = "badge done";
      $("livePanelTitle").textContent = "Patch review · browse processed patches";
      setStatus("Segmentation complete — report ready below.");
      if (state.patchHistory.length) {
        showPatchFrame(state.patchHistory.length - 1, true);
      } else {
        $("livePanel").classList.add("hidden");
      }
      saveLastJob(ev.job_id || state.activeJob);
      setBusy(false);
      renderReport(ev.report, ev.meta);
      $("welcomePanel").classList.add("hidden");
      $("livePanel").classList.toggle("hidden", !state.patchHistory.length);
      stopStreaming();
      break;
    case "error":
      currentFinalStatus = "error";
      showError(`Processing failed: ${ev.message || "unknown error"}`);
      setStatus("Failed — see error above.");
      $("liveStageBadge").textContent = "error";
      $("liveStageBadge").className = "badge";
      clearLastJob();
      setBusy(false);
      stopStreaming();
      break;
  }
}

/* ---------------------------------------------------------------- report */
function priorityClass(p) {
  if (p === "prompt review") return "high";
  if (p === "routine") return "low";
  return "";
}

function renderReport(report, meta, opts = {}) {
  state.report = report;
  state.meta = meta || state.meta;
  $("reportPanel").classList.remove("hidden");

  const rec = report.recommendation || {};
  $("recommendation").innerHTML = `
    <p class="headline">${escapeHtml(rec.headline || "—")}
      ${rec.priority ? `<span class="priority-chip ${priorityClass(rec.priority)}">${escapeHtml(rec.priority)}</span>` : ""}
    </p>
    <ul>${(rec.points || []).map((p) => `<li>${escapeHtml(p)}</li>`).join("")}</ul>
    <p class="disclaimer">${escapeHtml(rec.disclaimer || "")}</p>`;

  renderMetrics(report);

  // downloads
  const base = `/api/jobs/${state.jobId}/download`;
  $("dlPred").href = `${base}/pred`;
  $("dlProb").href = `${base}/tumor_prob`;
  $("dlGt").href = `${base}/gt`;
  $("dlGt").classList.toggle("hidden", !report.gt_metrics);
  $("dlReport").href = `${base}/report`;

  // timings
  const t = report.timings_sec || {};
  $("timingsLine").textContent =
    `Timings: stage1 ${fmt(t.stage1_sec, 1)}s · stage2 ${fmt(t.stage2_sec, 1)}s · total ${fmt(t.total_sec, 1)}s` +
    (report.models && report.models.device ? ` · device ${report.models.device}` : "");

  // slice viewer defaults
  const maxZ = meta && meta.max_slice_z != null ? meta.max_slice_z : 0;
  const zSlider = $("zSlider");
  zSlider.max = maxZ;
  let z0 = Math.floor(maxZ / 2);
  const lesions = report.lesions || [];
  if (lesions.length && lesions[0].centroid_zyx) z0 = Math.round(lesions[0].centroid_zyx[0]);
  zSlider.value = z0;
  $("zVal").textContent = z0;
  loadSlices(z0);
  renderCharts(report);
  if (opts.scroll !== false) {
    $("reportPanel").scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function renderMetrics(report) {
  const m = report.metrics || {};
  const c = m.confidence || {};
  const u = m.uncertainty || {};
  const th = m.tumor_threshold != null ? ` (≥ ${m.tumor_threshold})` : " (argmax)";
  $("thrVal").textContent = m.threshold_mode === "threshold" ? `≥ ${fmt(m.tumor_threshold, 2)}` : "argmax";

  const cards = [
    ["Liver volume", fmt(m.liver_volume_ml, 1), "mL"],
    ["Tumor volume", fmt(m.tumor_volume_ml, 2), "mL"],
    ["Tumor burden", fmt(m.tumor_burden_percent_of_liver, 1), "% of liver"],
    ["Lesions detected", report.lesion_count ?? 0, "components"],
    ["Mean tumor probability", Number(m.tumor_voxels) ? fmtProbability(c.mean_tumor_prob_in_tumor) : "—", "predicted tumor voxels"],
    ["Peak tumor probability", fmtProbability(c.max_tumor_prob), "highest voxel in scan"],
    ["Mean liver probability", Number(m.liver_voxels) ? fmtProbability(c.mean_liver_prob_in_liver) : "—", "predicted liver voxels"],
    ["Mean foreground probability", (Number(m.liver_voxels) + Number(m.tumor_voxels)) ? fmtProbability(c.mean_max_class_prob_in_foreground) : "—", "predicted liver + tumor"],
    ["Uncertain foreground", fmt(u.uncertain_foreground_percent, 1), "% max-prob < 0.70"],
  ];
  $("metricCards").innerHTML =
    `<p class="hint" style="grid-column:1/-1">Mask rule: ${th} · spacing ${((m.spacing_zyx_mm || []).map((v) => fmt(v, 2)).join(" × "))} mm</p>` +
    cards.map(([k, v, unit]) =>
      `<div class="card"><div class="k">${k}</div><div class="v">${v}</div><div class="u">${unit}</div></div>`).join("");

  // GT metrics (only when a mask was uploaded)
  const gt = report.gt_metrics;
  $("gtFigure").classList.toggle("hidden", !gt);
  $("diffFigure").classList.toggle("hidden", !gt);
  if (gt) {
    const row = (name, d) =>
      `<div class="card"><div class="k">${name} vs GT</div>
       <div class="v">Dice ${fmt(d.dice, 3)}</div>
       <div class="u">IoU ${fmt(d.iou, 3)} · P ${fmt(d.precision, 3)} · R ${fmt(d.recall, 3)}<br>
       ASD ${fmt(d.asd_mm, 1)} mm · HD95 ${fmt(d.hd95_mm, 1)} mm · spec ${fmt(d.specificity, 3)}</div></div>`;
    $("gtCards").innerHTML = row("Liver", gt.liver) + row("Tumor", gt.tumor);
  } else {
    $("gtCards").innerHTML =
      `<p class="hint">No GT mask uploaded — Dice/IoU not available for this scan (confidence metrics shown instead).</p>`;
  }

  // lesion table
  const tbody = document.querySelector("#lesionTable tbody");
  const lesions = report.lesions || [];
  tbody.innerHTML = lesions.map((l, i) =>
    `<tr><td>${i + 1}</td><td>${fmt(l.equiv_diameter_mm, 1)}</td><td>${fmt(l.volume_ml, 2)}</td>
     <td>${escapeHtml(l.size_group)}</td><td>${(l.centroid_zyx || []).join(", ")}</td>
     <td>${fmt(l.mean_tumor_prob, 2)}</td><td>${fmt(l.max_tumor_prob, 2)}</td></tr>`).join("");
  $("noLesions").classList.toggle("hidden", lesions.length > 0);

  // threshold sensitivity
  const ts = m.threshold_sensitivity_tumor_voxels || {};
  $("thrTableWrap").innerHTML =
    `<table><thead><tr><th>Tumor prob ≥</th><th>0.30</th><th>0.50</th><th>0.70</th><th>0.90</th></tr></thead>
     <tbody><tr><td>tumor voxels</td><td>${ts["0.3"] ?? "—"}</td><td>${ts["0.5"] ?? "—"}</td>
     <td>${ts["0.7"] ?? "—"}</td><td>${ts["0.9"] ?? "—"}</td></tr></tbody></table>`;

  // refresh recommendation headline for this threshold
  const rec = report.recommendation || {};
  $("recommendation").innerHTML = `
    <p class="headline">${escapeHtml(rec.headline || "—")}
      ${rec.priority ? `<span class="priority-chip ${priorityClass(rec.priority)}">${escapeHtml(rec.priority)}</span>` : ""}
    </p>
    <ul>${(rec.points || []).map((p) => `<li>${escapeHtml(p)}</li>`).join("")}</ul>
    <p class="disclaimer">${escapeHtml(rec.disclaimer || "")}</p>`;
}

async function applyThreshold() {
  if (!state.jobId) return;
  const thr = Number($("thrSlider").value);
  $("thrApply").disabled = true;
  try {
    const r = await fetch(`/api/jobs/${state.jobId}/metrics?threshold=${thr}`);
    if (!r.ok) throw new Error(await r.text());
    const report = await r.json();
    state.report = report;
    renderMetrics(report);
    renderCharts(report);
    loadSlices(Number($("zSlider").value));
  } catch (e) {
    showError("Threshold recompute failed: " + e.message);
  } finally {
    $("thrApply").disabled = false;
  }
}

/* ------------------------------------------------------------ slice view */
function loadSlices(z) {
  if (!state.jobId) return;
  const base = `/api/jobs/${state.jobId}/slice.png?z=${z}&kind=`;
  setImg($("slCt"), `${base}ct`);
  setImg($("slStage1"), `${base}stage1`);
  setImg($("slLiver"), `${base}liverprob`);
  setImg($("slProb"), `${base}prob`);
  setImg($("slPred"), `${base}pred`);
  setImg($("slGt"), `${base}gt`);
  setImg($("slDiff"), `${base}diff`);
  setImg($("slUnc"), `${base}uncertainty`);
  if (!$("gradcamFig").classList.contains("hidden")) {
    setImg($("slGradcam"), `/api/jobs/${state.jobId}/gradcam.png?z=${z}`);
  }
}

function showPatchFrame(index, completed = false) {
  const item = state.patchHistory[index];
  if (!item || !item.previews) return;
  $("liveCt").src = `data:image/jpeg;base64,${item.previews.ct}`;
  $("liveProb").src = `data:image/jpeg;base64,${item.previews.prob}`;
  $("livePred").src = `data:image/jpeg;base64,${item.previews.pred}`;
  $("liveProbLabel").textContent = item.stage === "stage1"
    ? "Stage 1 · liver probability"
    : "Stage 2 · tumor probability";
  const stage = item.stage === "stage1" ? "Stage 1 · liver localizer" : "Stage 2 · ACET-Net";
  const last = index === state.patchHistory.length - 1;
  const suffix = completed && last ? " · final processed patch" : last ? " · latest" : "";
  $("patchViewLabel").textContent = `${item.frame} of ${state.patchHistory.length} · ${stage}${suffix}`;
  const [z, y, x] = item.start_zyx || [0, 0, 0];
  const [d, h, w] = item.patch_zyx || [0, 0, 0];
  $("patchDetail").textContent = `Stage patch ${item.idx} of ${item.total} · starts z/y/x ${z} / ${y} / ${x} · size ${d} × ${h} × ${w} · centre slice z = ${item.slice_z}`;
}

/* ------------------------------------------------ session restore helpers */
function saveLastJob(id) {
  try { if (id) sessionStorage.setItem(LAST_JOB_KEY, id); } catch (e) { /* ignore */ }
}
function clearLastJob() {
  try { sessionStorage.removeItem(LAST_JOB_KEY); } catch (e) { /* ignore */ }
}

async function restoreLastJob() {
  let id = null;
  try { id = sessionStorage.getItem(LAST_JOB_KEY); } catch (e) { return; }
  if (!id) return;
  try {
    const r = await fetch(`/api/jobs/${id}`);
    if (!r.ok) { clearLastJob(); return; }
    const j = await r.json();
    if (j.status === "error") { clearLastJob(); return; }
    if (j.status !== "done" || !j.report) return;
    state.jobId = id;
    state.activeJob = id;
    state.report = j.report;
    state.meta = j.meta || null;
    activateFrom("report");
    setStep("stage2", "done");
    setStep("report", "done");
    $("liveStageBadge").textContent = "complete";
    $("liveStageBadge").className = "badge done";
    $("livePanelTitle").textContent = "Patch review · browse processed patches";
    setStatus("Restored the last completed scan from this browser session.");
    renderReport(j.report, j.meta || null, { scroll: false });
    $("welcomePanel").classList.add("hidden");
    $("livePanel").classList.toggle("hidden", !state.patchHistory.length);
  } catch (e) { /* server unreachable — ignore */ }
}

function jumpToLargestLesion() {
  const lesions = (state.report && state.report.lesions) || [];
  if (!lesions.length || !lesions[0].centroid_zyx) {
    setStatus("No lesion to jump to in the current report.");
    return;
  }
  const z = Math.round(lesions[0].centroid_zyx[0]);
  $("zSlider").value = z;
  $("zVal").textContent = z;
  loadSlices(z);
}

async function computeGradcam() {
  if (!state.jobId) return;
  $("gradcamState").textContent = "computing Grad-CAM…";
  $("gradcamBtn").disabled = true;
  try {
    const r = await fetch(`/api/jobs/${state.jobId}/gradcam`, { method: "POST" });
    if (!r.ok) throw new Error(await r.text());
    $("gradcamFig").classList.remove("hidden");
    $("gradcamState").textContent = "ready";
    loadSlices(Number($("zSlider").value));
  } catch (e) {
    $("gradcamState").textContent = "failed";
    showError("Grad-CAM failed: " + e.message);
  } finally {
    $("gradcamBtn").disabled = false;
  }
}

/* ----------------------------------------------------------------- charts */
const SVGNS = "http://www.w3.org/2000/svg";
const C = { liver: "#287F8E", tumor: "#C45A4A", pred: "#536FA5", gt: "#999A96", grid: "#E4E5E2", axis: "#6D716D" };

function sv(tag, attrs = {}) {
  const node = document.createElementNS(SVGNS, tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  return node;
}
function svgText(x, y, str, opts = {}) {
  const t = sv("text", Object.assign({
    x, y, fill: C.axis, "font-size": 10,
    "font-family": "Segoe UI, system-ui, sans-serif",
  }, opts));
  t.textContent = str;
  return t;
}
function svgLegend(svg, x, y, items) {
  let cx = x;
  items.forEach(([label, color]) => {
    svg.appendChild(sv("rect", { x: cx, y: y - 8, width: 9, height: 9, rx: 1, fill: color }));
    svg.appendChild(svgText(cx + 13, y, label, { fill: "#4b4b46" }));
    cx += 13 + label.length * 6 + 16;
  });
}
function chartSvg(mount, W = 640, H = 260) {
  mount.innerHTML = "";
  const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  mount.appendChild(svg);
  return svg;
}

function drawGroupedBars(mount, { categories, series, yMax = 1, yMin = 0, yTicks = 4,
  yFmt = (v) => v.toFixed(2), hlines = [] }) {
  if (!mount) return;
  const W = 420, H = 210, L = 47, R = 8, T = 26, B = 36;
  const svg = chartSvg(mount, W, H);
  const iw = W - L - R, ih = H - T - B;
  if (!(yMax > yMin)) yMax = yMin + 1;
  const yOf = (v) => T + ih - ((v - yMin) / (yMax - yMin)) * ih;
  for (let i = 0; i <= yTicks; i++) {
    const v = yMin + (i / yTicks) * (yMax - yMin);
    const yy = yOf(v);
    svg.appendChild(sv("line", { x1: L, x2: W - R, y1: yy, y2: yy, stroke: C.grid }));
    svg.appendChild(svgText(L - 8, yy + 3.5, yFmt(v), { "text-anchor": "end" }));
  }
  hlines.forEach((h) => {
    const yy = yOf(h.value);
    svg.appendChild(sv("line", { x1: L, x2: W - R, y1: yy, y2: yy, stroke: h.color,
      "stroke-width": 1.2, "stroke-dasharray": "4 3" }));
    svg.appendChild(svgText(W - R - 2, yy - 5, h.label, { "text-anchor": "end", fill: h.color }));
  });
  const catW = iw / categories.length;
  const groupW = catW * 0.62;
  const barW = groupW / Math.max(series.length, 1);
  categories.forEach((cat, ci) => {
    const cx = L + catW * (ci + 0.5);
    svg.appendChild(svgText(cx, H - B + 18, cat, { "text-anchor": "middle" }));
    series.forEach((s, si) => {
      const raw = s.values[ci];
      if (raw == null || !Number.isFinite(Number(raw))) {
        const bx = cx - groupW / 2 + si * barW + barW / 2;
        svg.appendChild(svgText(bx, H - B - 7, "n/a", { "text-anchor": "middle", fill: C.axis, "font-size": 8 }));
        return;
      }
      const v = Number(raw);
      const yy = yOf(Math.max(v, yMin));
      const bar = sv("rect", {
        x: cx - groupW / 2 + si * barW + 1, y: yy,
        width: Math.max(barW - 2, 1), height: Math.max(yOf(yMin) - yy, 0.5), fill: s.color,
      });
      const tip = sv("title");
      tip.textContent = `${cat} — ${s.name}: ${yFmt(v)}`;
      bar.appendChild(tip);
      svg.appendChild(bar);
    });
  });
  svgLegend(svg, L, 14, series.map((s) => [s.name, s.color]));
}

function drawLines(mount, { x, series, yFmt = (v) => v.toFixed(1), xLabel = "slice" }) {
  if (!mount) return;
  const W = 640, H = 260, L = 58, R = 14, T = 28, B = 38;
  const svg = chartSvg(mount, W, H);
  const iw = W - L - R, ih = H - T - B;
  const n = x.length;
  if (!n) {
    mount.innerHTML = `<p class="hint">No per-slice data.</p>`;
    return;
  }
  let vmax = 0;
  series.forEach((s) => s.values.forEach((v) => { if (Number.isFinite(v)) vmax = Math.max(vmax, v); }));
  if (!(vmax > 0)) vmax = 1;
  vmax *= 1.12;
  const xOf = (i) => L + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw);
  const yOf = (v) => T + ih - (Math.max(v, 0) / vmax) * ih;
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const v = (i / yTicks) * vmax;
    const yy = yOf(v);
    svg.appendChild(sv("line", { x1: L, x2: W - R, y1: yy, y2: yy, stroke: C.grid }));
    svg.appendChild(svgText(L - 8, yy + 3.5, yFmt(v), { "text-anchor": "end" }));
  }
  const nticks = Math.min(6, Math.max(2, Math.floor(n / 12)));
  for (let t = 0; t <= nticks; t++) {
    const idx = Math.round((t / nticks) * (n - 1));
    const xx = xOf(idx);
    svg.appendChild(sv("line", { x1: xx, x2: xx, y1: T + ih, y2: T + ih + 4, stroke: C.grid }));
    svg.appendChild(svgText(xx, H - B + 18, String(x[idx]), { "text-anchor": "middle" }));
  }
  series.forEach((s) => {
    const pts = s.values.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`);
    if (pts.length > 1) {
      svg.appendChild(sv("polyline", { points: pts.join(" "), fill: "none", stroke: s.color,
        "stroke-width": 1.6, "stroke-linejoin": "round" }));
    }
  });
  svgLegend(svg, L, 14, series.map((s) => [s.name, s.color]));
  svg.appendChild(svgText(W - R, H - 6, xLabel, { "text-anchor": "end", fill: C.axis }));
}

async function loadProfile(jobId) {
  if (!jobId) return null;
  try {
    const r = await fetch(`/api/jobs/${jobId}/profile`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    state.profile = await r.json();
  } catch (e) {
    state.profile = null;
  }
  return state.profile;
}

async function renderCharts(report) {
  if (!report) return;
  await loadProfile(state.jobId);
  drawMetricsChart(report);
  drawConfidenceChart(report);
  drawThresholdChart(report);
  drawAreaCharts();
}

function drawMetricsChart(report) {
  const mount = $("chartMetrics");
  if (!mount) return;
  const gt = report.gt_metrics;
  if (!gt) {
    mount.innerHTML = `<p class="hint">No GT mask for this scan.</p>`;
    return;
  }
  const pick = (d) => [d.precision, d.recall].map((v) => v == null ? null : Number(v));
  drawGroupedBars(mount, {
    categories: ["Precision", "Recall"],
    series: [
      { name: "Liver", color: C.liver, values: pick(gt.liver) },
      { name: "Tumor", color: C.tumor, values: pick(gt.tumor) },
    ],
    yMax: 1, yTicks: 4, yFmt: (v) => `${Math.round(v * 100)}%`,
  });
}

function drawConfidenceChart(report) {
  const mount = $("chartConfidence");
  const m = report.metrics || {};
  const c = m.confidence || {};
  const hasLiver = Number(m.liver_voxels) > 0;
  const hasTumor = Number(m.tumor_voxels) > 0;
  const hasForeground = hasLiver || hasTumor;
  drawGroupedBars(mount, {
    categories: ["Liver mean", "Tumor mean", "Foreground mean", "Tumor peak"],
    series: [{ name: "Softmax probability", color: C.pred, values: [
      hasLiver ? Number(c.mean_liver_prob_in_liver) : null,
      hasTumor ? Number(c.mean_tumor_prob_in_tumor) : null,
      hasForeground ? Number(c.mean_max_class_prob_in_foreground) : null,
      Number(c.max_tumor_prob || 0),
    ] }],
    yMax: 1, yTicks: 4, yFmt: (v) => `${Math.round(v * 100)}%`,
  });
}

function drawThresholdChart(report) {
  const mount = $("chartThreshold");
  if (!mount) return;
  const ts = (report.metrics && report.metrics.threshold_sensitivity_tumor_voxels) || {};
  const keys = ["0.3", "0.5", "0.7", "0.9"];
  const vals = keys.map((k) => Number(ts[k] || 0));
  const p = state.profile;
  const gtVox = p && p.has_gt ? p.gt_tumor_voxels.reduce((a, b) => a + b, 0) : null;
  const note = $("chartThrNote");
  if (note) note.textContent = gtVox ? `(GT = ${gtVox.toLocaleString()} tumor voxels)` : "";
  drawGroupedBars(mount, {
    categories: keys.map((k) => `≥ ${k}`),
    series: [{ name: "Prediction", color: C.pred, values: vals }],
    yMax: Math.max(...vals, gtVox || 0, 1) * 1.18,
    yTicks: 4, yFmt: (v) => Math.round(v).toLocaleString(),
    hlines: gtVox ? [{ value: gtVox, label: "GT", color: C.gt }] : [],
  });
}

function drawAreaCharts() {
  const p = state.profile;
  const ids = ["chartTumorArea", "chartLiverArea"];
  if (!p) {
    ids.forEach((id) => { const el = $(id); if (el) el.innerHTML = `<p class="hint">Per-slice profile unavailable.</p>`; });
    return;
  }
  const area = (counts) => counts.map((c) => (c * p.voxel_area_mm2) / 100);
  const z = p.pred_tumor_voxels.map((_, i) => i);

  const tumor = [{ name: "Prediction", color: C.pred, values: area(p.pred_tumor_voxels) }];
  if (p.has_gt) tumor.push({ name: "GT", color: C.gt, values: area(p.gt_tumor_voxels) });
  drawLines($("chartTumorArea"), { x: z, series: tumor, yFmt: (v) => v.toFixed(2), xLabel: "slice z" });

  const liver = [{ name: "Prediction", color: C.liver, values: area(p.pred_liver_voxels) }];
  if (p.has_gt) liver.push({ name: "GT", color: C.gt, values: area(p.gt_liver_voxels) });
  drawLines($("chartLiverArea"), { x: z, series: liver, yFmt: (v) => v.toFixed(0), xLabel: "slice z" });
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (ch) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

/* ------------------------------------------------------------------ init */
bindControls();
resetStepper();
initPlaceholders();
loadHealth();
loadSamples();
restoreLastJob();
