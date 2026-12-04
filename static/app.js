/* BioPalm Auth — Interactive Controller (Blueberry Yogurt Mobile & Laptop) */

const DESKTOP_MQ = window.matchMedia("(min-width: 960px)");
const HISTORY_STORAGE_KEY = "biopalm_verification_history_v1";
const MAX_HISTORY_ITEMS = 20;

const ENROLL_PROMPTS = [
  "Enroll Sampel (1/3: Posisi Normal)",
  "Enroll Sampel (2/3: Agak Miring)",
  "Enroll Sampel (3/3: Jarak Berbeda)",
];

// DOM references
const video = document.getElementById("webcam");
const uploadPreview = document.getElementById("upload-preview");
const enrollLiveImg = document.getElementById("enroll-live-img");
const enrollGuideArt = document.getElementById("enroll-guide-art");
const fileInput = document.getElementById("file-input");
const nativeCameraInput = document.getElementById("native-camera-input");
const captureCanvas = document.getElementById("capture-canvas");
const sourceIndicator = document.getElementById("source-indicator");
const errorBanner = document.getElementById("error-banner");
const liveAnnouncer = document.getElementById("live-announcer");

const thresholdInput = document.getElementById("threshold");
const thresholdVal = document.getElementById("threshold-val");
const dilationInput = document.getElementById("dilation-ksize");
const dilationVal = document.getElementById("dilation-val");
const shiftInput = document.getElementById("shift-range");
const shiftVal = document.getElementById("shift-val");
const blockInput = document.getElementById("block-size");
const blockVal = document.getElementById("block-val");
const cInput = document.getElementById("adaptive-c");
const cVal = document.getElementById("c-val");
const minCompInput = document.getElementById("min-comp");
const minCompVal = document.getElementById("mincomp-val");
const claheInput = document.getElementById("clahe-clip");
const claheVal = document.getElementById("clahe-val");

const cropModeSelect = document.getElementById("crop-mode");
const matcherModeSelect = document.getElementById("matcher-mode");
const useBlackhatInput = document.getElementById("use-blackhat");
const useSnapshotInput = document.getElementById("use-snapshot");

const userIdInput = document.getElementById("user-id");
const displayNameInput = document.getElementById("display-name");
const sessionIdInput = document.getElementById("session-id-input");

const workspaceGrid = document.getElementById("workspace-grid");
const viewScan = document.getElementById("view-scan");
const viewHome = document.getElementById("view-home");
const viewInspector = document.getElementById("view-inspector");
const viewSettings = document.getElementById("view-settings");
const viewEnrollHistory = document.getElementById("view-enroll-history");
const panelEnroll = document.getElementById("panel-enroll");
const panelHistory = document.getElementById("panel-history");

let mediaStream = null;
let selectedFile = null;
let lastSnapshot = null; // { blob, filename, cropMode, allowOverride }
let activeVaultSession = null;
let vaultPollTimer = null;
let cachedUsers = [];
let torchEnabled = false;

const urlParams = new URLSearchParams(window.location.search);
const initialSessionParam = urlParams.get("session");
if (initialSessionParam) {
  sessionIdInput.value = initialSessionParam;
  activeVaultSession = initialSessionParam;
}

// Active view state:
// - Mobile: 'home' | 'scan' | 'inspector' | 'settings' | 'enroll' | 'history'
// - Desktop: 'workspace' | 'inspector' | 'settings' | 'enroll-history'
let currentMobileView = initialSessionParam ? "scan" : "home";
let currentDesktopView = "workspace";

function announce(msg) {
  if (liveAnnouncer) liveAnnouncer.textContent = msg;
}

function showError(msg) {
  if (!msg) {
    errorBanner.hidden = true;
    errorBanner.textContent = "";
    return;
  }
  errorBanner.hidden = false;
  errorBanner.textContent = msg;
  announce(msg);
}

/* =========================================================
   NAVIGATION & RESPONSIVE VIEW SYNC
   ========================================================= */
function applyViewVisibility() {
  const isDesktop = DESKTOP_MQ.matches;
  const advAccordion = document.getElementById("adv-accordion");

  if (isDesktop) {
    if (advAccordion && !advAccordion.dataset.userToggled) {
      advAccordion.open = true;
    }
    workspaceGrid.hidden = currentDesktopView !== "workspace";
    viewScan.hidden = false;
    viewHome.hidden = false;
    viewInspector.hidden = currentDesktopView !== "inspector";
    viewSettings.hidden = currentDesktopView !== "settings";
    viewEnrollHistory.hidden = currentDesktopView !== "enroll-history";
    panelEnroll.hidden = false;
    panelHistory.hidden = false;

    document.querySelectorAll(".laptop-nav .nav-pill").forEach((btn) => {
      const active = btn.dataset.nav === currentDesktopView;
      btn.classList.toggle("is-active", active);
      if (active) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
  } else {
    if (advAccordion && !advAccordion.dataset.userToggled) {
      advAccordion.open = false;
    }
    const showWorkspace = currentMobileView === "home" || currentMobileView === "scan";
    workspaceGrid.hidden = !showWorkspace;
    viewHome.hidden = currentMobileView !== "home";
    viewScan.hidden = currentMobileView !== "scan";
    document.querySelectorAll(".mobile-page-header[data-mobile-for]").forEach((hdr) => {
      hdr.hidden = hdr.dataset.mobileFor !== currentMobileView;
    });

    viewInspector.hidden = currentMobileView !== "inspector";
    viewSettings.hidden = currentMobileView !== "settings";

    const showEH = currentMobileView === "enroll" || currentMobileView === "history";
    viewEnrollHistory.hidden = !showEH;
    panelEnroll.hidden = currentMobileView !== "enroll";
    panelHistory.hidden = currentMobileView !== "history";

    const activeBottomTab =
      currentMobileView === "enroll" || currentMobileView === "history"
        ? "home"
        : currentMobileView;

    document.querySelectorAll(".mobile-bottom-nav .bottom-tab").forEach((tab) => {
      const active = tab.dataset.mobileTab === activeBottomTab;
      tab.classList.toggle("is-active", active);
      if (active) tab.setAttribute("aria-current", "page");
      else tab.removeAttribute("aria-current");
    });
  }
}

function navigateTo(target) {
  if (DESKTOP_MQ.matches) {
    if (target === "home" || target === "scan") currentDesktopView = "workspace";
    else if (target === "enroll" || target === "history") currentDesktopView = "enroll-history";
    else currentDesktopView = target;
  } else {
    if (target === "workspace") currentMobileView = "home";
    else if (target === "enroll-history") currentMobileView = "enroll";
    else currentMobileView = target;
  }
  applyViewVisibility();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll(".laptop-nav .nav-pill").forEach((btn) => {
  btn.addEventListener("click", () => navigateTo(btn.dataset.nav));
});

document.querySelectorAll(".mobile-bottom-nav .bottom-tab").forEach((tab) => {
  tab.addEventListener("click", () => navigateTo(tab.dataset.mobileTab));
});

document.getElementById("adv-accordion")?.addEventListener("toggle", (e) => {
  e.currentTarget.dataset.userToggled = "true";
});

DESKTOP_MQ.addEventListener("change", applyViewVisibility);

/* =========================================================
   PAKEM SLIDERS, STEP BUTTONS & CHECKBOX SYNC
   ========================================================= */
function updateRangeVisual(input, target, suffix = "") {
  const min = Number(input.min);
  const max = Number(input.max);
  const val = Number(input.value);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  input.style.setProperty("--pct", `${pct}%`);
  target.textContent = `${input.value}${suffix}`;

  if (input === thresholdInput) {
    const quickThr = document.getElementById("quick-threshold-label");
    const insThr = document.getElementById("inspector-hero-thresh");
    if (quickThr) quickThr.textContent = `${input.value}%`;
    if (insThr) insThr.textContent = `${input.value}%`;
  }
}

function bindRange(input, target, suffix = "") {
  updateRangeVisual(input, target, suffix);
  input.addEventListener("input", () => updateRangeVisual(input, target, suffix));
}

bindRange(thresholdInput, thresholdVal, "%");
bindRange(dilationInput, dilationVal);
bindRange(shiftInput, shiftVal);
bindRange(blockInput, blockVal);
bindRange(cInput, cVal);
bindRange(minCompInput, minCompVal);
bindRange(claheInput, claheVal);

document.querySelectorAll(".step-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const input = document.getElementById(btn.dataset.stepTarget);
    if (!input) return;
    const step = Number(input.step) || 1;
    const min = Number(input.min);
    const max = Number(input.max);
    const dir = Number(btn.dataset.stepDir) || 1;
    const next = Math.min(max, Math.max(min, Number((Number(input.value) + dir * step).toFixed(2))));
    input.value = String(next);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
});

function syncCheckboxes(groupName, checked) {
  document.querySelectorAll(`input[type="checkbox"][data-sync="${groupName}"]`).forEach((cb) => {
    cb.checked = checked;
  });
}

document.querySelectorAll('input[type="checkbox"][data-sync]').forEach((cb) => {
  cb.addEventListener("change", () => {
    syncCheckboxes(cb.dataset.sync, cb.checked);
    if (cb.dataset.sync === "use-snapshot") {
      handleSnapshotToggle(cb.checked);
    }
  });
});

function syncCropLabels() {
  const fullText = cropModeSelect.options[cropModeSelect.selectedIndex]?.text || cropModeSelect.value;
  const quickCrop = document.getElementById("quick-crop-label");
  const enrollCrop = document.getElementById("enroll-crop-label");
  const vfRoi = document.getElementById("vf-roi-label");
  if (quickCrop) quickCrop.textContent = fullText;
  if (enrollCrop) enrollCrop.textContent = cropModeSelect.value;
  if (vfRoi) vfRoi.textContent = `STAGE 0 · ${cropModeSelect.value.toUpperCase()} ROI`;
}

cropModeSelect.addEventListener("change", syncCropLabels);
syncCropLabels();

// Proxy buttons inside Settings / Enroll Wizard to shared action buttons
document.querySelectorAll("[data-proxy-click]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = document.getElementById(btn.dataset.proxyClick);
    if (target) target.click();
  });
});

/* =========================================================
   CAMERA, TORCH, SNAPSHOT BURST & IMAGE PICKER
   ========================================================= */
function updatePreviewImage(srcUrl) {
  uploadPreview.src = srcUrl;
  uploadPreview.hidden = false;
  video.hidden = true;

  if (enrollLiveImg) {
    enrollLiveImg.src = srcUrl;
    enrollLiveImg.hidden = false;
  }
  if (enrollGuideArt) enrollGuideArt.style.opacity = "0.65";
}

async function startCamera() {
  showError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError(
      "Live webcam butuh HTTPS/localhost. Buka lewat https:// atau pakai 'Upload Gambar' / 'Kamera HP (Native)'."
    );
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    });
    video.srcObject = mediaStream;
    video.hidden = false;
    uploadPreview.hidden = true;
    selectedFile = null;
    syncCheckboxes("use-snapshot", false);
    sourceIndicator.textContent = "Sumber: Webcam aktif (crop ROI otomatis)";
    document.getElementById("vf-source-badge").textContent = "LIVE CAM";
    document.getElementById("vf-lighting-text").textContent = "Camera: Ready";
    document.getElementById("btn-start-cam").disabled = true;
    document.getElementById("btn-stop-cam").disabled = false;
    document.getElementById("btn-snap").disabled = false;
    const mobCamBtn = document.getElementById("btn-mobile-webcam");
    if (mobCamBtn) mobCamBtn.textContent = "Kamera Aktif";
  } catch (err) {
    showError(`Gagal mengakses kamera: ${err.message}`);
  }
}

function stopCamera() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  video.srcObject = null;
  video.hidden = true;
  document.getElementById("btn-start-cam").disabled = false;
  document.getElementById("btn-stop-cam").disabled = true;
  document.getElementById("btn-snap").disabled = true;
  const mobCamBtn = document.getElementById("btn-mobile-webcam");
  if (mobCamBtn) mobCamBtn.textContent = "Mulai Kamera";
  sourceIndicator.textContent = selectedFile
    ? `Sumber: File (${selectedFile.name})`
    : "Sumber: belum dipilih";
}

async function captureWebcamRoi() {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const mode = cropModeSelect.value;

  const isAuto = mode === "mediapipe" || mode === "auto_palm";
  const targetW = isAuto ? vw : 256;
  const targetH = isAuto ? vh : 256;
  const side = Math.floor(Math.min(vw, vh) * 0.65);
  const sx = isAuto ? 0 : Math.floor((vw - side) / 2);
  const sy = isAuto ? 0 : Math.floor((vh - side) / 2);
  const sw = isAuto ? vw : side;
  const sh = isAuto ? vh : side;

  captureCanvas.width = targetW;
  captureCanvas.height = targetH;
  const ctx = captureCanvas.getContext("2d", { willReadFrequently: true });

  // Temporal Burst Averaging (5 frames ~140ms) suppresses CMOS sensor grain.
  const burstFrames = 5;
  const acc = new Float32Array(targetW * targetH * 4);
  for (let i = 0; i < burstFrames; i++) {
    ctx.drawImage(video, sx, sy, sw, sh, 0, 0, targetW, targetH);
    const frameData = ctx.getImageData(0, 0, targetW, targetH).data;
    for (let p = 0; p < frameData.length; p++) acc[p] += frameData[p];
    if (i < burstFrames - 1) await new Promise((r) => setTimeout(r, 35));
  }

  const outImg = ctx.createImageData(targetW, targetH);
  for (let p = 0; p < acc.length; p++) outImg.data[p] = Math.round(acc[p] / burstFrames);
  ctx.putImageData(outImg, 0, 0);

  const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/png"));
  return {
    blob,
    filename: isAuto ? "webcam_burst_full.png" : "webcam_burst_roi.png",
    cropMode: isAuto ? mode : "full",
    allowOverride: isAuto,
  };
}

async function freezeSnapshot() {
  if (!mediaStream || video.videoWidth <= 0) {
    showError("Nyalakan kamera terlebih dahulu untuk membekukan snapshot.");
    return;
  }
  lastSnapshot = await captureWebcamRoi();
  syncCheckboxes("use-snapshot", true);
  updatePreviewImage(URL.createObjectURL(lastSnapshot.blob));
  sourceIndicator.textContent = "Sumber: Snapshot dibekukan (siap uji slider)";
  document.getElementById("vf-source-badge").textContent = "SNAPSHOT";
}

function handleSnapshotToggle(checked) {
  if (!checked && mediaStream) {
    uploadPreview.hidden = true;
    video.hidden = false;
    sourceIndicator.textContent = "Sumber: Webcam aktif (crop ROI otomatis)";
    document.getElementById("vf-source-badge").textContent = "LIVE CAM";
  } else if (checked && lastSnapshot) {
    updatePreviewImage(URL.createObjectURL(lastSnapshot.blob));
    sourceIndicator.textContent = `Sumber: Snapshot (${lastSnapshot.filename})`;
    document.getElementById("vf-source-badge").textContent = "SNAPSHOT";
  }
}

function handlePickedImageFile(file) {
  if (!file) return;
  selectedFile = file;
  syncCheckboxes("use-snapshot", false);
  updatePreviewImage(URL.createObjectURL(file));
  sourceIndicator.textContent = `Sumber: Foto (${file.name || "kamera_hp.jpg"})`;
  document.getElementById("vf-source-badge").textContent = "UPLOAD";
  document.getElementById("vf-lighting-text").textContent = `File: ${file.name}`;
  showError("");
}

document.getElementById("btn-start-cam").addEventListener("click", startCamera);
document.getElementById("btn-stop-cam").addEventListener("click", stopCamera);
document.getElementById("btn-snap").addEventListener("click", freezeSnapshot);
document.getElementById("btn-mobile-webcam")?.addEventListener("click", () => {
  if (mediaStream) stopCamera();
  else startCamera();
});
document.getElementById("btn-mobile-snap")?.addEventListener("click", freezeSnapshot);
fileInput.addEventListener("change", () => handlePickedImageFile(fileInput.files[0]));
nativeCameraInput.addEventListener("change", () => handlePickedImageFile(nativeCameraInput.files[0]));

// Mobile Torch hardware toggle with graceful fallback
document.getElementById("btn-mobile-torch")?.addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  const lbl = document.getElementById("mobile-torch-label");
  torchEnabled = !torchEnabled;
  if (mediaStream) {
    const track = mediaStream.getVideoTracks()[0];
    if (track && typeof track.applyConstraints === "function") {
      try {
        await track.applyConstraints({ advanced: [{ torch: torchEnabled }] });
      } catch {
        // Device camera does not expose web torch constraint; keep visual toggle clean.
      }
    }
  }
  btn.setAttribute("aria-pressed", String(torchEnabled));
  if (lbl) lbl.textContent = torchEnabled ? "Torch on" : "Torch off";
});

async function getInputBlobAndCropMode() {
  if (useSnapshotInput.checked && lastSnapshot) {
    return {
      ...lastSnapshot,
      cropMode: lastSnapshot.allowOverride ? cropModeSelect.value : lastSnapshot.cropMode,
    };
  }
  if (mediaStream && video.videoWidth > 0 && !video.hidden) {
    const snap = await captureWebcamRoi();
    lastSnapshot = snap;
    return snap;
  }
  if (selectedFile) {
    const snap = {
      blob: selectedFile,
      filename: selectedFile.name,
      cropMode: cropModeSelect.value,
      allowOverride: true,
    };
    lastSnapshot = snap;
    return snap;
  }
  if (lastSnapshot) {
    return {
      ...lastSnapshot,
      cropMode: lastSnapshot.allowOverride ? cropModeSelect.value : lastSnapshot.cropMode,
    };
  }
  throw new Error("Aktifkan webcam atau unggah gambar telapak tangan terlebih dahulu.");
}

/* =========================================================
   VERIFICATION HISTORY (localStorage)
   ========================================================= */
function readHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function writeHistory(items) {
  try {
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(items.slice(0, MAX_HISTORY_ITEMS)));
  } catch {
    // Ignore storage quota errors
  }
}

function appendHistoryEntry(entry) {
  const items = readHistory();
  items.unshift({
    ...entry,
    timestamp: new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
  });
  writeHistory(items);
  renderHistory();
}

function renderHistory() {
  const ul = document.getElementById("history-list");
  if (!ul) return;
  const items = readHistory();
  ul.innerHTML = "";
  if (items.length === 0) {
    const li = document.createElement("li");
    li.className = "hint";
    li.textContent = "Belum ada riwayat verifikasi pada sesi browser ini.";
    ul.appendChild(li);
    return;
  }
  for (const item of items) {
    const li = document.createElement("li");
    li.className = `history-item${item.ok ? "" : " is-rejected"}`;
    const strong = document.createElement("strong");
    strong.textContent = `${item.title} · ${item.timestamp}`;
    const span = document.createElement("span");
    span.textContent = item.detail;
    li.appendChild(strong);
    li.appendChild(span);
    ul.appendChild(li);
  }
}

document.getElementById("btn-clear-history")?.addEventListener("click", () => {
  writeHistory([]);
  renderHistory();
});

/* =========================================================
   UI UPDATE HELPERS (STAGE IMAGES, AUTH HERO, ENROLL)
   ========================================================= */
function updateQualityAndStages(
  quality,
  stages,
  templateB64 = null,
  overlayB64 = null,
  orbMatchesB64 = null
) {
  const lightText = `Lighting: ${quality.lighting_status.toUpperCase()} (${quality.mean_brightness}) · ROI: ${quality.alignment_method}`;
  const lightBadge = document.getElementById("lighting-badge");
  if (lightBadge) lightBadge.textContent = lightText;
  const vfLight = document.getElementById("vf-lighting-text");
  if (vfLight) vfLight.textContent = `Lighting: ${quality.lighting_status.toUpperCase()} (${quality.mean_brightness})`;
  const vfValleys = document.getElementById("vf-valleys-text");
  if (vfValleys) vfValleys.textContent = `ROI: ${quality.alignment_method}`;

  const latencyBadge = document.getElementById("latency-badge");
  if (latencyBadge) latencyBadge.textContent = `${quality.elapsed_ms} ms`;
  document.getElementById("m-pixels").textContent = `${quality.skeleton_pixels} px`;
  document.getElementById("ins-m-skel").textContent = `${quality.skeleton_pixels} px`;
  document.getElementById("inspector-hero-latency").textContent = `${quality.elapsed_ms}`;

  if (stages) {
    if (stages.stage0_roi_alignment) document.getElementById("img-s0").src = stages.stage0_roi_alignment;
    if (stages.stage1_green_roi) document.getElementById("img-s1").src = stages.stage1_green_roi;
    if (stages.stage2_resized_256) document.getElementById("img-s2").src = stages.stage2_resized_256;
    if (stages.stage3_clahe_median) document.getElementById("img-s3").src = stages.stage3_clahe_median;
    if (stages.stage4_adaptive_binary) document.getElementById("img-s4").src = stages.stage4_adaptive_binary;
    if (stages.stage5a_morph_clean) document.getElementById("img-s5a").src = stages.stage5a_morph_clean;
    if (stages.stage5b_skeleton_1px) document.getElementById("img-s5b").src = stages.stage5b_skeleton_1px;
  }
  document.getElementById("img-tmpl").src = templateB64 || "/static/assets/stage-6.svg";
  document.getElementById("img-overlay").src = overlayB64 || "/static/assets/stage-6.svg";
  document.getElementById("img-orb").src = orbMatchesB64 || "/static/assets/stage-6.svg";
}

function setAuthBox(stateClass, title, meta) {
  const box = document.getElementById("auth-result");
  box.className = `status-banner ${stateClass}`;
  box.querySelector(".status-banner-title").textContent = title;
  box.querySelector(".status-banner-desc").textContent = meta;
}

function setInspectorHero(mode, statusTitle, scoreText, metaText) {
  const card = document.getElementById("inspector-hero-card");
  const eyebrow = document.getElementById("inspector-eyebrow");
  const rejectedActions = document.getElementById("inspector-rejected-actions");

  card.classList.remove("is-idle", "is-verified", "is-rejected");
  if (mode === "verified") {
    card.classList.add("is-verified");
    if (eyebrow) eyebrow.textContent = "VERIFICATION RESULT";
    rejectedActions.hidden = true;
  } else if (mode === "rejected") {
    card.classList.add("is-rejected");
    if (eyebrow) eyebrow.textContent = "VERIFICATION FAILED";
    rejectedActions.hidden = false;
  } else {
    card.classList.add("is-idle");
    if (eyebrow) eyebrow.textContent = "PIPELINE INSPECTION";
    rejectedActions.hidden = true;
  }

  document.getElementById("inspector-hero-status").textContent = statusTitle;
  document.getElementById("inspector-hero-score").textContent = scoreText;
  document.getElementById("inspector-hero-thresh").textContent = `${thresholdInput.value}%`;
  document.getElementById("inspector-hero-meta").textContent = metaText;
}

/* =========================================================
   API CALLS (INSPECT, ENROLL, VERIFY, USERS, VAULT)
   ========================================================= */
async function callEndpoint(path, buildExtraFields) {
  showError("");
  try {
    const { blob, filename, cropMode } = await getInputBlobAndCropMode();
    const form = new FormData();
    form.append("file", blob, filename);
    form.append("crop_mode", cropMode);
    form.append("use_blackhat", String(useBlackhatInput.checked));
    form.append("clip_limit", claheInput.value);
    form.append("block_size", blockInput.value);
    form.append("c_val", cInput.value);
    form.append("min_component_px", minCompInput.value);
    buildExtraFields(form);

    const res = await fetch(path, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    return data;
  } catch (err) {
    showError(err.message);
    return null;
  }
}

async function runInspect() {
  const data = await callEndpoint("/api/pipeline/inspect", () => {});
  if (!data) return;
  updateQualityAndStages(data.quality, data.stages);
  const densityPct = (data.quality.skeleton_density * 100).toFixed(2);
  setAuthBox(
    "status-banner-ok",
    "INSPEKSI 6 TAHAP SELESAI",
    `Density skeleton: ${densityPct}% | Proses ${data.quality.elapsed_ms} ms`
  );
  setInspectorHero(
    "idle",
    "INSPEKSI 6 TAHAP SELESAI",
    `${densityPct}%`,
    `Density skeleton ${densityPct}% · ROI ${data.quality.alignment_method} · ${data.quality.elapsed_ms} ms`
  );
  ["m-iou", "m-orb", "m-shift", "ins-m-ncc", "ins-m-orb", "ins-m-align"].forEach((id) => {
    document.getElementById(id).textContent = "-";
  });
  appendHistoryEntry({
    ok: true,
    title: `INSPECT 6 TAHAP · ${data.quality.elapsed_ms} ms`,
    detail: `Crop: ${cropModeSelect.value} · Skeleton ${data.quality.skeleton_pixels} px (${densityPct}%)`,
  });
  navigateTo("inspector");
}

document.getElementById("btn-inspect").addEventListener("click", runInspect);
document.getElementById("btn-mobile-inspect")?.addEventListener("click", runInspect);

function updateEnrollWizardUI() {
  const uid = userIdInput.value.trim();
  const topUserPill = document.getElementById("topbar-user-pill");
  if (topUserPill) topUserPill.textContent = uid || "1:N";
  const enrollUidDisplay = document.getElementById("enroll-uid-display");
  if (enrollUidDisplay) {
    enrollUidDisplay.textContent = uid
      ? `${uid}${displayNameInput.value.trim() ? ` (${displayNameInput.value.trim()})` : ""}`
      : "Belum ada User ID (isi di Calibration & Pakem)";
  }

  const found = cachedUsers.find((u) => u.user_id === uid);
  const count = found ? found.sample_count : 0;
  const btn = document.getElementById("btn-enroll");
  const isFull = count >= 3;
  const labelText = isFull ? "Sampel Penuh (3/3)" : ENROLL_PROMPTS[count] || ENROLL_PROMPTS[0];
  const hintText = isFull
    ? `User '${uid}' sudah memiliki 3/3 sampel. Klik 'Reset Enroll' jika ingin daftar ulang.`
    : `Progres '${uid || "user"}': ${count}/3 sampel tersimpan.`;

  btn.textContent = labelText;
  btn.disabled = isFull;

  document.querySelectorAll("[data-enroll-label]").forEach((el) => {
    el.textContent = labelText;
    el.disabled = isFull;
  });
  document.querySelectorAll("[data-enroll-hint]").forEach((el) => {
    el.textContent = hintText;
  });

  document.querySelectorAll("#enroll-pose-pills .pose-pill").forEach((pill) => {
    const idx = Number(pill.dataset.pose);
    pill.classList.remove("is-done", "is-current");
    if (idx < count) pill.classList.add("is-done");
    else if (idx === count) pill.classList.add("is-current");
  });

  // Update Mobile active user card & Templates count badge
  const activeUser = found || cachedUsers[0] || null;
  const mobName = document.getElementById("mobile-active-user-name");
  const mobCnt = document.getElementById("mobile-active-sample-count");
  const tmplBadge = document.getElementById("templates-count-badge");
  if (activeUser) {
    if (mobName) mobName.textContent = `${activeUser.user_id} · ${activeUser.display_name}`;
    if (mobCnt) mobCnt.textContent = `${activeUser.sample_count}/3`;
    if (tmplBadge) tmplBadge.textContent = `${activeUser.sample_count}/3`;
  } else {
    if (mobName) mobName.textContent = "Belum ada user terdaftar";
    if (mobCnt) mobCnt.textContent = "0/3";
    if (tmplBadge) tmplBadge.textContent = "0/3";
  }
}

userIdInput.addEventListener("input", updateEnrollWizardUI);
displayNameInput.addEventListener("input", updateEnrollWizardUI);

document.getElementById("btn-enroll").addEventListener("click", async () => {
  const uid = userIdInput.value.trim();
  if (!uid) {
    showError("Isi User ID terlebih dahulu untuk Enroll.");
    navigateTo("settings");
    userIdInput.focus();
    return;
  }
  const found = cachedUsers.find((u) => u.user_id === uid);
  const mode = found && found.sample_count > 0 ? "append" : "replace";
  const data = await callEndpoint("/api/enroll", (form) => {
    form.append("user_id", uid);
    form.append("display_name", displayNameInput.value.trim() || uid);
    form.append("enroll_mode", mode);
  });
  if (!data) return;
  updateQualityAndStages(data.quality, data.stages);
  setAuthBox(
    "status-banner-ok",
    `TERDAFTAR (${data.user.sample_count}/3): ${data.user.display_name}`,
    `User ID '${data.user.user_id}' tersimpan (${data.user.sample_count}/3 sampel, rata-rata ${data.user.skeleton_pixels} px).`
  );
  appendHistoryEntry({
    ok: true,
    title: `ENROLL ${data.user.sample_count}/3 · ${data.user.user_id}`,
    detail: `Crop: ${cropModeSelect.value} · Black-Hat ${useBlackhatInput.checked ? "ON" : "OFF"} · ${data.user.skeleton_pixels} px`,
  });
  await refreshUsers();
});

document.getElementById("btn-enroll-reset").addEventListener("click", async () => {
  const uid = userIdInput.value.trim();
  if (!uid) {
    showError("Isi User ID terlebih dahulu untuk Reset Enroll.");
    navigateTo("settings");
    userIdInput.focus();
    return;
  }
  const data = await callEndpoint("/api/enroll", (form) => {
    form.append("user_id", uid);
    form.append("display_name", displayNameInput.value.trim() || uid);
    form.append("enroll_mode", "replace");
  });
  if (!data) return;
  updateQualityAndStages(data.quality, data.stages);
  setAuthBox(
    "status-banner-ok",
    `RESET ENROLL (1/3): ${data.user.display_name}`,
    `Sampel user '${data.user.user_id}' di-reset dan disimpan ulang (1/3).`
  );
  appendHistoryEntry({
    ok: true,
    title: `RESET ENROLL 1/3 · ${data.user.user_id}`,
    detail: `Sampel sebelumnya diganti · ${data.user.skeleton_pixels} px`,
  });
  await refreshUsers();
});

async function runVerify() {
  const data = await callEndpoint("/api/verify", (form) => {
    const uid = userIdInput.value.trim();
    const sid = sessionIdInput.value.trim();
    if (uid) form.append("user_id", uid);
    if (sid) form.append("session_id", sid);
    form.append("matcher_mode", matcherModeSelect.value);
    form.append("threshold", String(Number(thresholdInput.value) / 100));
    form.append("dilation_ksize", dilationInput.value);
    form.append("shift_range", shiftInput.value);
    form.append("enable_alignment", String(Number(shiftInput.value) > 0));
  });
  if (!data) return;

  updateQualityAndStages(
    data.quality,
    data.stages,
    data.template_preview_b64,
    data.alignment_overlay_b64,
    data.orb_matches_b64
  );

  const nccText = `${(data.match.line_ncc * 100).toFixed(1)}% / ${(data.match.dilated_iou * 100).toFixed(0)}%`;
  const orbText = `${(data.match.orb_score * 100).toFixed(0)}% (${data.match.orb_good_matches})`;
  const alignText = `(${data.match.shift_x},${data.match.shift_y},${data.match.best_angle}°)`;

  document.getElementById("m-iou").textContent = nccText;
  document.getElementById("m-orb").textContent = orbText;
  document.getElementById("m-shift").textContent = alignText;
  document.getElementById("ins-m-ncc").textContent = nccText;
  document.getElementById("ins-m-orb").textContent = orbText;
  document.getElementById("ins-m-align").textContent = alignText;

  if (data.verified) {
    const who = data.matched_user ? `${data.matched_user.display_name} (${data.matched_user.user_id})` : "-";
    const sampleNote = `Sampel #${data.match.matched_sample_index + 1}/${data.match.samples_checked}`;
    const vaultMsg = data.vault_unlocked ? " · Vault TERBUKA!" : "";
    setAuthBox("status-banner-ok", `TERVERIFIKASI (${data.match.score_percent}%)`, `User: ${who} | ${sampleNote}${vaultMsg}`);
    setInspectorHero(
      "verified",
      data.vault_unlocked ? "VERIFIED · VAULT UNLOCKED" : "VERIFIED · MATCH FOUND",
      `${data.match.score_percent}%`,
      `User: ${who} · ${sampleNote}${vaultMsg}`
    );
    appendHistoryEntry({
      ok: true,
      title: `VERIFIED · ${data.match.score_percent}% (${data.matched_user?.user_id || "-"})`,
      detail: `${data.match.matcher_mode} · Threshold ${thresholdInput.value}% · ${data.quality.elapsed_ms} ms${vaultMsg}`,
    });
    if (data.vault_unlocked) pollVault();
  } else {
    const failMeta = `Alasan: ${data.match.reason} (cek ${data.match.samples_checked} sampel)`;
    setAuthBox("status-banner-fail", `DITOLAK (${data.match.score_percent}%)`, failMeta);
    setInspectorHero(
      "rejected",
      "DITOLAK · DI BAWAH THRESHOLD",
      `${data.match.score_percent}%`,
      `Vault terkunci · ${failMeta}`
    );
    appendHistoryEntry({
      ok: false,
      title: `REJECTED · ${data.match.score_percent}%`,
      detail: `Di bawah threshold ${thresholdInput.value}% · ${data.match.reason}`,
    });
  }

  navigateTo("inspector");
}

document.getElementById("btn-verify").addEventListener("click", runVerify);
document.getElementById("btn-mobile-shutter")?.addEventListener("click", runVerify);
document.getElementById("btn-mobile-capture-ready")?.addEventListener("click", runVerify);

/* =========================================================
   USER & TEMPLATE MANAGEMENT
   ========================================================= */
async function refreshUsers() {
  const res = await fetch("/api/users");
  if (!res.ok) return;
  const users = await res.json();
  cachedUsers = users;
  updateEnrollWizardUI();

  // Desktop L01 Summary List
  const summaryUl = document.getElementById("users-summary-list");
  if (summaryUl) {
    summaryUl.innerHTML = "";
    if (users.length === 0) {
      const li = document.createElement("li");
      li.className = "hint";
      li.textContent = "Belum ada user terdaftar.";
      summaryUl.appendChild(li);
    } else {
      for (const u of users) {
        const li = document.createElement("li");
        li.className = "users-summary-item";
        const nameSpan = document.createElement("strong");
        nameSpan.textContent = `${u.user_id} (${u.display_name})`;
        const cntSpan = document.createElement("span");
        cntSpan.className = "mono";
        cntSpan.textContent = `${u.sample_count}/3`;
        li.appendChild(nameSpan);
        li.appendChild(cntSpan);
        summaryUl.appendChild(li);
      }
    }
  }

  // Calibration & Templates Panel List
  const ul = document.getElementById("users-list");
  if (!ul) return;
  ul.innerHTML = "";
  if (users.length === 0) {
    const li = document.createElement("li");
    li.className = "hint";
    li.textContent = "Belum ada user terdaftar.";
    ul.appendChild(li);
    return;
  }

  for (const u of users) {
    const li = document.createElement("li");
    li.className = "template-user-card";

    const left = document.createElement("div");
    left.className = "template-user-left";

    const thumbBox = document.createElement("div");
    thumbBox.className = "template-thumb-box";
    const thumbImg = document.createElement("img");
    thumbImg.src = `/api/users/${encodeURIComponent(u.user_id)}/template?sample_index=0&t=${Date.now()}`;
    thumbImg.alt = `Skeleton ${u.user_id}`;
    thumbImg.addEventListener("error", () => {
      thumbImg.src = "/static/assets/sample-skeleton.svg";
    });
    thumbBox.appendChild(thumbImg);

    const meta = document.createElement("div");
    meta.className = "template-user-meta";
    const title = document.createElement("strong");
    title.textContent = `${u.user_id} · ${u.display_name}`;
    const sub = document.createElement("span");
    sub.textContent = `${u.sample_count}/3 sampel · ${u.skeleton_pixels} px`;
    meta.appendChild(title);
    meta.appendChild(sub);

    left.appendChild(thumbBox);
    left.appendChild(meta);

    const actions = document.createElement("div");
    actions.className = "template-user-actions";

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "btn btn-sm btn-outline";
    selectBtn.textContent = "Pilih";
    selectBtn.addEventListener("click", () => {
      userIdInput.value = u.user_id;
      displayNameInput.value = u.display_name;
      updateEnrollWizardUI();
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn btn-sm btn-danger-outline";
    delBtn.setAttribute("aria-label", `Hapus user ${u.user_id}`);
    delBtn.textContent = "Hapus";
    delBtn.addEventListener("click", async () => {
      await fetch(`/api/users/${encodeURIComponent(u.user_id)}`, { method: "DELETE" });
      await refreshUsers();
    });

    actions.appendChild(selectBtn);
    actions.appendChild(delBtn);
    li.appendChild(left);
    li.appendChild(actions);
    ul.appendChild(li);
  }
}

document.getElementById("btn-refresh-users")?.addEventListener("click", refreshUsers);

/* =========================================================
   CROSS-DEVICE VAULT SESSION & POLLING
   ========================================================= */
function renderVaultState(data) {
  const banner = document.getElementById("vault-state-banner");
  const icon = document.getElementById("vault-state-icon");
  const content = document.getElementById("vault-content");
  const topbarVault = document.getElementById("topbar-vault-pill");
  const onlinePill = document.getElementById("vault-pill-text");
  const sidDisplay = document.getElementById("vault-sid-display");

  if (sidDisplay && data.session_id) sidDisplay.textContent = data.session_id;

  if (data.status === "unlocked") {
    banner.className = "vault-state-pill is-unlocked";
    icon.src = "/static/assets/icon-shield-blue.svg";
    content.textContent = `Unlocked · Vault Terbuka oleh '${data.unlocked_by}' (${data.score_percent}%)`;
    if (topbarVault) {
      topbarVault.className = "status-pill status-pill-ok";
      topbarVault.textContent = "VAULT TERBUKA";
    }
    if (onlinePill) onlinePill.textContent = "UNLOCKED";
  } else {
    banner.className = "vault-state-pill is-locked";
    icon.src = "/static/assets/icon-lock.svg";
    content.textContent = "Locked • Waiting for Palm Scan";
    if (topbarVault) {
      topbarVault.className = "status-pill status-pill-warning";
      topbarVault.textContent = "VAULT TERKUNCI";
    }
    if (onlinePill) onlinePill.textContent = "LAPTOP ONLINE";
  }
}

async function pollVault() {
  if (!activeVaultSession) return;
  const res = await fetch(`/api/vault/status/${encodeURIComponent(activeVaultSession)}`);
  if (res.ok) {
    renderVaultState(await res.json());
  }
}

document.getElementById("btn-create-vault").addEventListener("click", async () => {
  const res = await fetch("/api/vault/session", { method: "POST" });
  if (!res.ok) return;
  const data = await res.json();
  activeVaultSession = data.session_id;
  sessionIdInput.value = data.session_id;

  let baseOrigin = window.location.origin;
  try {
    const netRes = await fetch("/api/network-info");
    if (netRes.ok) {
      const net = await netRes.json();
      if (net.mobile_url) baseOrigin = net.mobile_url.replace(/\/$/, "");
    }
  } catch {
    // Fallback to current origin if network-info check fails.
  }

  const url = `${baseOrigin}/?session=${encodeURIComponent(data.session_id)}`;
  const link = document.getElementById("vault-link");
  link.href = url;
  link.textContent = url;
  document.getElementById("vault-link-row").hidden = false;
  document.getElementById("btn-lock-vault").disabled = false;
  renderVaultState(data);

  if (vaultPollTimer) clearInterval(vaultPollTimer);
  vaultPollTimer = setInterval(pollVault, 1000);
});

document.getElementById("btn-lock-vault").addEventListener("click", async () => {
  if (!activeVaultSession) return;
  const res = await fetch(`/api/vault/lock/${encodeURIComponent(activeVaultSession)}`, {
    method: "POST",
  });
  if (res.ok) renderVaultState(await res.json());
});

document.getElementById("btn-copy-vault-link")?.addEventListener("click", async (e) => {
  const url = document.getElementById("vault-link")?.href;
  if (!url) return;
  try {
    await navigator.clipboard.writeText(url);
    const btn = e.currentTarget;
    btn.textContent = "Tersalin";
    setTimeout(() => {
      btn.textContent = "Salin";
    }, 1500);
  } catch {
    showError("Gagal menyalin link ke clipboard.");
  }
});

/* =========================================================
   MOBILE & SUB-VIEW NAVIGATION HOOKS
   ========================================================= */
document.getElementById("btn-mobile-scan-unlock")?.addEventListener("click", () => navigateTo("scan"));
document.getElementById("btn-open-enroll-mobile")?.addEventListener("click", () => navigateTo("enroll"));
document.getElementById("btn-open-history-mobile")?.addEventListener("click", () => navigateTo("history"));
document.getElementById("btn-history-back-home")?.addEventListener("click", () => navigateTo("home"));
document.getElementById("btn-retry-scan")?.addEventListener("click", () => navigateTo("scan"));
document.getElementById("btn-tune-threshold")?.addEventListener("click", () => navigateTo("settings"));
document.getElementById("btn-enroll-goto-scan")?.addEventListener("click", () => navigateTo("scan"));
document.getElementById("btn-reenroll-all")?.addEventListener("click", () => navigateTo("enroll"));

// Initial boot
applyViewVisibility();
renderHistory();
refreshUsers();
if (activeVaultSession) {
  document.getElementById("vault-sid-display").textContent = activeVaultSession;
  document.getElementById("btn-lock-vault").disabled = false;
  pollVault();
  vaultPollTimer = setInterval(pollVault, 1000);
}
