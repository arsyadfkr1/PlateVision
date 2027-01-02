const LOG_KEY = "platevision_logs_v1";
const THEME_KEY = "platevision_theme_v1";
const $ = (id) => document.getElementById(id);

let camStream = null;
let autoScanTimer = null;
let isScanning = false;

// Theme Toggle (Dark / Light Mode)
const SUN_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32l1.41-1.41"/></svg>`;
const MOON_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`;

function applyTheme(theme) {
  const isDark = theme === "dark";
  document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
  const icon = $("theme-icon");
  if (icon) icon.innerHTML = isDark ? SUN_SVG : MOON_SVG;
  localStorage.setItem(THEME_KEY, isDark ? "dark" : "light");
}

applyTheme(localStorage.getItem(THEME_KEY) || "light");
$("btn-theme-toggle")?.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(current === "dark" ? "light" : "dark");
});

function showToast(message, isSuccess = true) {
  const container = $("toast-container");
  if (!container) return;
  const toast = document.createElement("div");
  toast.className = `toast ${isSuccess ? "success" : ""}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 3200);
}

function showView(viewId) {
  if (viewId !== "camera" && camStream) {
    stopLiveCamera();
  }
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  $(`view-${viewId}`).classList.add("active");
  document.querySelectorAll(".nav-link").forEach(b => {
    b.classList.toggle("active", b.dataset.nav === viewId);
  });
  $("nav-links")?.classList.remove("mobile-open");
  $("btn-mobile-menu")?.setAttribute("aria-expanded", "false");
  if (viewId === "history") renderHistory();
  if (viewId === "eval") loadEvalPage();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// Hamburger Mobile Menu
$("btn-mobile-menu")?.addEventListener("click", (e) => {
  e.stopPropagation();
  const nav = $("nav-links");
  const isOpen = nav.classList.toggle("mobile-open");
  $("btn-mobile-menu").setAttribute("aria-expanded", String(isOpen));
});

// Model Status Popover Toggle
$("model-status-pill")?.addEventListener("click", (e) => {
  e.stopPropagation();
  const pop = $("model-popover");
  const isHidden = pop.classList.toggle("hidden");
  $("model-status-pill").setAttribute("aria-expanded", String(!isHidden));
});

document.addEventListener("click", (e) => {
  const pop = $("model-popover");
  if (pop && !pop.classList.contains("hidden") && !e.target.closest(".model-popover-wrap")) {
    pop.classList.add("hidden");
    $("model-status-pill")?.setAttribute("aria-expanded", "false");
  }
  const nav = $("nav-links");
  if (nav && nav.classList.contains("mobile-open") && !e.target.closest(".navbar")) {
    nav.classList.remove("mobile-open");
    $("btn-mobile-menu")?.setAttribute("aria-expanded", "false");
  }
});

// Hero Auto-Cycle (5 Indonesian Plate Types incl. EV)
const HERO_PLATES = [
  { num: "BE 1234 AB", exp: "08 . 28", region: "Lampung (BE)", color: "Hitam / Pribadi", conf: "plate 0.96", cls: "plate-cycle-black" },
  { num: "B 2156 TQR", exp: "09 . 27", region: "DKI Jakarta (B)", color: "Putih / Pribadi", conf: "plate 0.94", cls: "plate-cycle-white" },
  { num: "B 1042 PQA", exp: "11 . 27", region: "DKI Jakarta (B)", color: "Merah / Dinas", conf: "plate 0.92", cls: "plate-cycle-red" },
  { num: "D 7710 AA",  exp: "04 . 29", region: "Bandung (D)", color: "Kuning / Umum", conf: "plate 0.95", cls: "plate-cycle-yellow" },
  { num: "B 1280 EVC", exp: "10 . 29", region: "DKI Jakarta (B)", color: "Putih / EV Listrik", conf: "plate 0.97", cls: "plate-cycle-ev" }
];
let heroIdx = 0;

function renderHeroPlate(idx) {
  const p = HERO_PLATES[idx];
  const mock = $("hero-plate-mock");
  if (!mock) return;
  mock.className = `plate-mock ${p.cls}`;
  $("hero-plate-num").textContent = p.num;
  $("hero-plate-exp").textContent = p.exp;
  $("hero-region").textContent = p.region;
  $("hero-color").textContent = p.color;
  $("hero-reticle-label").textContent = p.conf;
  document.querySelectorAll("#hero-cycle-dots .cycle-dot").forEach((dot, i) => {
    dot.classList.toggle("active", i === idx);
  });
}

if ($("hero-plate-mock")) {
  setInterval(() => {
    heroIdx = (heroIdx + 1) % HERO_PLATES.length;
    renderHeroPlate(heroIdx);
  }, 3500);
}

// Navigation
$("nav-brand").addEventListener("click", (e) => { e.preventDefault(); showView("home"); });
document.querySelectorAll(".nav-link").forEach(b => b.addEventListener("click", () => showView(b.dataset.nav)));
$("btn-go-image").addEventListener("click", () => showView("image"));
$("btn-go-video").addEventListener("click", () => showView("video"));
$("btn-go-camera").addEventListener("click", () => showView("camera"));

// Check Python Model Status & Populate Popover
async function checkModelStatus() {
  try {
    const res = await fetch("/api/model-status");
    const data = await res.json();
    const pill = $("model-status-pill");
    pill.textContent = data.isCustomModel ? "Model: best.pt (Custom Plat)" : "Model: YOLOv8 + EasyOCR Siap";
    pill.className = `pill model-pill-btn ${data.isCustomModel ? "pill-green" : "pill-blue"}`;

    if ($("pop-model-name")) {
      $("pop-model-name").textContent = data.modelName || (data.isCustomModel ? "models/best.pt" : "yolov8n.pt");
      $("pop-model-size").textContent = data.modelSizeMb ? `${data.modelSizeMb} MB` : "-";
      $("pop-device").textContent = data.device || "CPU";
      $("pop-imgsz").textContent = `${data.imgSize || 640} × ${data.imgSize || 640} px`;
      $("pop-ocr-status").textContent = data.ocrReady === false ? "Belum Siap" : "Siap (en + Regex RI)";
      $("pop-status-badge").textContent = "Online";
      $("pop-status-badge").className = "pill pill-green pill-sm";
    }

    if ($("strip-model-metric") && data.modelSizeMb) {
      $("strip-model-metric").textContent = `${data.modelSizeMb} MB`;
      $("strip-model-sub").textContent = `Custom best.pt • ${data.device || "CPU"}`;
    }
  } catch (_) {
    const pill = $("model-status-pill");
    pill.textContent = "Server Python Offline";
    if ($("pop-status-badge")) {
      $("pop-status-badge").textContent = "Offline";
      $("pop-status-badge").className = "pill pill-blue pill-sm";
    }
  }
}
checkModelStatus();

// ================= SAMPLE GALLERY (1-KLIK) =================
async function loadSamples() {
  const gallery = $("sample-gallery");
  if (!gallery) return;
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const samples = data.samples || [];
    if (samples.length === 0) {
      gallery.innerHTML = `<span class="muted">Belum ada contoh foto di folder samples/.</span>`;
      return;
    }
    gallery.innerHTML = "";
    samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.className = "sample-chip";
      btn.type = "button";
      btn.innerHTML = `<img src="${s.url}" alt="${s.label}" /><span>${s.label}</span>`;
      btn.addEventListener("click", async () => {
        showView("image");
        $("img-proc-time").textContent = `Memuat ${s.label}...`;
        const resp = await fetch(s.url);
        const blob = await resp.blob();
        const file = new File([blob], s.name, { type: blob.type || "image/jpeg" });
        processImageFile(file);
      });
      gallery.appendChild(btn);
    });
  } catch (err) {
    gallery.innerHTML = `<span class="muted">Gagal memuat contoh foto.</span>`;
  }
}
loadSamples();

// ================= IMAGE UPLOAD DETECTION =================
const fileInput = $("file-input");
const dropZone = $("drop-zone");

$("btn-trigger-upload").addEventListener("click", () => fileInput.click());
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); });
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) processImageFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", (e) => {
  if (e.target.files[0]) processImageFile(e.target.files[0]);
});

// ================= REAL-TIME DETECTION PARAMETERS =================
function getDetectParams() {
  return {
    conf: Number($("param-conf")?.value || 0.35),
    useClahe: $("param-clahe") ? $("param-clahe").checked : true,
    useRegex: $("param-regex") ? $("param-regex").checked : true
  };
}

function appendDetectParams(form) {
  const { conf, useClahe, useRegex } = getDetectParams();
  form.append("conf", String(conf));
  form.append("use_clahe", String(useClahe));
  form.append("use_regex", String(useRegex));
}

let lastImageFile = null;
$("param-conf")?.addEventListener("input", (e) => {
  $("param-conf-val").textContent = Number(e.target.value).toFixed(2);
});
$("param-conf")?.addEventListener("change", () => {
  if (lastImageFile && $("view-image").classList.contains("active")) {
    processImageFile(lastImageFile);
  }
});
$("param-clahe")?.addEventListener("change", () => {
  if (lastImageFile && $("view-image").classList.contains("active")) {
    processImageFile(lastImageFile);
  }
});
$("param-regex")?.addEventListener("change", () => {
  if (lastImageFile && $("view-image").classList.contains("active")) {
    processImageFile(lastImageFile);
  }
});

// ================= INFERENCE PROGRESS STEPPER =================
const stepperTimers = {};
function startInferStepper(prefix, stepMs = 450) {
  const wrap = $(`${prefix}-stepper`);
  if (!wrap) return;
  if (stepperTimers[prefix]) {
    stepperTimers[prefix].forEach(clearTimeout);
  }
  wrap.classList.remove("hidden", "error");
  const steps = wrap.querySelectorAll(".infer-step");
  steps.forEach((s, idx) => {
    s.classList.remove("done", "active");
    if (idx === 0) s.classList.add("active");
  });
  const t1 = setTimeout(() => {
    steps[0]?.classList.replace("active", "done");
    steps[1]?.classList.add("active");
  }, stepMs);
  const t2 = setTimeout(() => {
    steps[1]?.classList.replace("active", "done");
    steps[2]?.classList.add("active");
  }, stepMs * 2);
  stepperTimers[prefix] = [t1, t2];
}

function finishInferStepper(prefix, ok = true) {
  const wrap = $(`${prefix}-stepper`);
  if (!wrap) return;
  if (stepperTimers[prefix]) {
    stepperTimers[prefix].forEach(clearTimeout);
    stepperTimers[prefix] = [];
  }
  const steps = wrap.querySelectorAll(".infer-step");
  steps.forEach((s) => {
    s.classList.remove("active");
    if (ok) s.classList.add("done");
  });
  if (!ok) wrap.classList.add("error");
}

async function processImageFile(file) {
  lastImageFile = file;
  $("img-proc-time").textContent = "Memproses YOLOv8 + EasyOCR...";
  dropZone.classList.add("scanning");
  startInferStepper("img", 420);
  const form = new FormData();
  form.append("file", file);
  appendDetectParams(form);

  try {
    const res = await fetch("/api/detect", { method: "POST", body: form });
    const data = await res.json();

    if (data.annotatedImage) {
      const img = $("annotated-preview");
      img.src = data.annotatedImage;
      img.classList.remove("hidden");
      dropZone.querySelector("p")?.classList.add("hidden");
    }
    $("img-proc-time").textContent = `Selesai (${data.procMs} ms)`;
    finishInferStepper("img", true);
    renderPlatesList($("image-plates-list"), data.plates, "Upload Foto");
  } catch (err) {
    $("img-proc-time").textContent = "Gagal memproses";
    finishInferStepper("img", false);
    showToast("Gagal memproses gambar. Pastikan server Python aktif.", false);
    console.error(err);
  } finally {
    dropZone.classList.remove("scanning");
  }
}

function renderPlatesList(container, plates, sourceLabel) {
  if (!plates || plates.length === 0) {
    container.innerHTML = `<p class="muted">Tidak ada plat nomor yang terbaca jelas. Coba gambar dengan pencahayaan lebih terang atau sesuaikan Confidence Threshold.</p>`;
    return;
  }

  const detectTime = new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  container.innerHTML = "";
  plates.forEach((p) => {
    const item = document.createElement("div");
    item.className = "plate-result-item";

    const sliderHtml = (p.cropImage && p.preprocessedImage)
      ? `<div class="ba-slider" aria-label="Perbandingan Before After Preprocessing OpenCV">
           <img src="${p.cropImage}" class="ba-img" alt="Crop Plat Asli" />
           <div class="ba-after-wrap">
             <img src="${p.preprocessedImage}" class="ba-img" alt="Hasil Preprocessing OpenCV" />
           </div>
           <div class="ba-divider"></div>
           <input type="range" class="ba-range" min="0" max="100" value="50" aria-label="Geser perbandingan Asli vs OpenCV" />
           <span class="ba-tag before">Asli</span>
           <span class="ba-tag after">${p.claheApplied === false ? "Grayscale" : "OpenCV CLAHE"}</span>
         </div>`
      : (p.cropImage ? `<img src="${p.cropImage}" class="plate-crop" alt="Crop Plat" />` : "");

    const timeTag = p.timestampSec != null
      ? `Detik ke-${p.timestampSec}s`
      : `Pukul ${detectTime}`;

    const rawText = p.rawOcrText || p.plateNumber;
    const preprocLabel = p.claheApplied === false
      ? "Resize Bicubic + Grayscale (CLAHE Nonaktif)"
      : "Resize Bicubic + Grayscale + CLAHE + Bilateral Filter";
    const regexLabel = p.regexApplied === false
      ? `${p.plateNumber} (Regex Nonaktif)`
      : `${p.plateNumber} — ${p.region}`;

    const isEvPlate = /EV|Biru|Listrik/i.test(p.plateColor || "");
    const evPillHtml = isEvPlate ? `<span class="ev-badge">EV • Strip Biru</span>` : "";

    item.innerHTML = `
      <span class="feed-time-badge">${timeTag}</span>
      ${sliderHtml}
      <div class="plate-number-row">
        <div class="plate-number-big">${p.plateNumber}</div>
        ${evPillHtml}
      </div>
      <div class="plate-meta-row">
        <span><strong>Asal Wilayah:</strong> ${p.region}</span>
        <span><strong>Jenis/Warna:</strong> ${p.plateColor}</span>
        <span><strong>Akurasi:</strong> Deteksi ${p.detConfidence}% • OCR ${p.ocrConfidence}%</span>
      </div>
      <details class="pipeline-debug">
        <summary>Lihat Pipeline Step-by-Step</summary>
        <div class="pipeline-steps">
          <div class="pstep"><strong>1. Crop YOLO (BBox)</strong><code>[${(p.bbox || []).join(", ")}] (${p.detConfidence}%)</code></div>
          <div class="pstep"><strong>2. Enhancement OpenCV</strong><code>${preprocLabel}</code></div>
          <div class="pstep"><strong>3. Teks Mentah EasyOCR</strong><code>${rawText}</code></div>
          <div class="pstep"><strong>4. Hasil Koreksi Regex</strong><code>${regexLabel}</code></div>
        </div>
      </details>
    `;

    // Wire split-slider interaction
    const range = item.querySelector(".ba-range");
    const afterWrap = item.querySelector(".ba-after-wrap");
    const divider = item.querySelector(".ba-divider");
    if (range && afterWrap && divider) {
      range.addEventListener("input", () => {
        const val = Number(range.value);
        afterWrap.style.clipPath = `inset(0 0 0 ${val}%)`;
        divider.style.left = `${val}%`;
      });
    }

    container.appendChild(item);

    if (p.plateNumber && p.plateNumber !== "Tidak Terbaca") {
      const saved = saveLog({
        id: `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        time: new Date().toLocaleString("id-ID"),
        plateNumber: p.plateNumber,
        rawOcrText: p.rawOcrText || p.plateNumber,
        region: p.region,
        plateColor: p.plateColor,
        source: sourceLabel,
        ocrNum: Number(p.ocrConfidence) || 0,
        ocrConfidence: `${p.ocrConfidence}%`,
        cropImage: p.cropImage || ""
      });
      if (saved) showToast(`Plat ${p.plateNumber} dicatat ke Riwayat Log`);
    }
  });
}

// ================= VIDEO MP4 DETECTION =================
const videoInput = $("video-input");
const videoDropZone = $("video-drop-zone");

$("btn-trigger-video").addEventListener("click", () => videoInput.click());
videoDropZone.addEventListener("click", () => videoInput.click());
videoDropZone.addEventListener("dragover", (e) => { e.preventDefault(); });
videoDropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) processVideoFile(e.dataTransfer.files[0]);
});
videoInput.addEventListener("change", (e) => {
  if (e.target.files[0]) processVideoFile(e.target.files[0]);
});

async function processVideoFile(file) {
  const vidEl = $("video-preview");
  vidEl.src = URL.createObjectURL(file);
  vidEl.classList.remove("hidden");
  $("video-drop-hint").classList.add("hidden");

  $("vid-proc-time").textContent = "Menganalisis frame video...";
  videoDropZone.classList.add("scanning");
  startInferStepper("vid", 700);
  $("video-keyframes-wrap").classList.add("hidden");
  $("video-plates-list").innerHTML = `<p class="muted">Sedang mengekstrak &amp; mendeteksi plat nomor dari video. Mohon tunggu beberapa detik...</p>`;

  const form = new FormData();
  form.append("file", file);
  appendDetectParams(form);

  try {
    const res = await fetch("/api/detect-video", { method: "POST", body: form });
    const data = await res.json();
    $("vid-proc-time").textContent = `${data.totalFramesSampled} frame (${data.procMs} ms)`;
    finishInferStepper("vid", true);
    const vidHud = $("vid-hud");
    if (vidHud) {
      vidHud.classList.remove("hidden");
      const fpsVal = data.procMs > 0 ? ((data.totalFramesSampled / data.procMs) * 1000).toFixed(1) : "0.0";
      $("vid-hud-fps").textContent = fpsVal;
      $("vid-hud-ms").textContent = `${data.procMs} ms`;
      $("vid-hud-frames").textContent = String(data.totalFramesSampled || 0);
    }
    renderPlatesList($("video-plates-list"), data.uniquePlates, "Video MP4");

    const kfWrap = $("video-keyframes-wrap");
    const kfGrid = $("video-keyframes");
    if (data.sampleFrames && data.sampleFrames.length > 0) {
      kfGrid.innerHTML = data.sampleFrames.map(f => `
        <div class="keyframe-card">
          <img src="${f.annotatedImage}" alt="Frame ${f.timestampSec}s" />
          <span>Detik ke-${f.timestampSec}s</span>
        </div>
      `).join("");
      kfWrap.classList.remove("hidden");
    }
  } catch (err) {
    $("vid-proc-time").textContent = "Gagal memproses video";
    finishInferStepper("vid", false);
    showToast("Gagal memproses video MP4. Pastikan server Python aktif.", false);
    console.error(err);
  } finally {
    videoDropZone.classList.remove("scanning");
  }
}

// ================= LIVE CAMERA REAL-TIME DETECTION =================
let lastLivePlateKey = "";
let lastLiveOverlay = null;
let overlayHoldTimer = null;

function clearLiveOverlay() {
  lastLiveOverlay = null;
  if (overlayHoldTimer) {
    clearTimeout(overlayHoldTimer);
    overlayHoldTimer = null;
  }
  const cvs = $("cam-overlay-canvas");
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  ctx.clearRect(0, 0, cvs.width, cvs.height);
}

function drawLiveOverlay(plates, frameW, frameH) {
  const cvs = $("cam-overlay-canvas");
  const video = $("live-video");
  if (!cvs || !video) return;

  const rect = video.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  cvs.width = Math.round(rect.width);
  cvs.height = Math.round(rect.height);

  const ctx = cvs.getContext("2d");
  ctx.clearRect(0, 0, cvs.width, cvs.height);

  if (!$("chk-cam-overlay").checked || !plates || plates.length === 0) return;

  // Map frame coordinates accurately to video's object-fit: contain area
  const scale = Math.min(cvs.width / Math.max(frameW, 1), cvs.height / Math.max(frameH, 1));
  const drawW = frameW * scale;
  const drawH = frameH * scale;
  const offsetX = (cvs.width - drawW) / 2;
  const offsetY = (cvs.height - drawH) / 2;

  plates.forEach((p) => {
    const [bx1, by1, bx2, by2] = p.bbox || [];
    if (bx1 == null) return;
    const x = offsetX + bx1 * scale;
    const y = offsetY + by1 * scale;
    const w = (bx2 - bx1) * scale;
    const h = (by2 - by1) * scale;

    // Crisp green bounding box + subtle fill
    ctx.fillStyle = "rgba(22, 163, 74, 0.10)";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = "#22C55E";
    ctx.lineWidth = 3;
    ctx.strokeRect(x, y, w, h);

    // Corner accents
    const cLen = Math.min(18, w * 0.2, h * 0.35);
    ctx.strokeStyle = "#38BDF8";
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(x, y + cLen); ctx.lineTo(x, y); ctx.lineTo(x + cLen, y);
    ctx.moveTo(x + w - cLen, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + cLen);
    ctx.moveTo(x, y + h - cLen); ctx.lineTo(x, y + h); ctx.lineTo(x + cLen, y + h);
    ctx.moveTo(x + w - cLen, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - cLen);
    ctx.stroke();

    // Floating label pill
    const label = `${p.plateNumber} • ${p.ocrConfidence}%`;
    ctx.font = "700 14px 'Plus Jakarta Sans', 'Inter', sans-serif";
    const textW = ctx.measureText(label).width;
    const padX = 10;
    const boxH = 26;
    const lx = Math.max(4, Math.min(x, cvs.width - textW - padX * 2 - 4));
    const ly = y - boxH - 4 >= 4 ? y - boxH - 4 : y + 4;

    ctx.fillStyle = "#16A34A";
    ctx.beginPath();
    ctx.roundRect(lx, ly, textW + padX * 2, boxH, 6);
    ctx.fill();
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(label, lx + padX, ly + 18);
  });
}

function scheduleNextLiveScan(delayMs = 120) {
  if (autoScanTimer) { clearTimeout(autoScanTimer); autoScanTimer = null; }
  if (camStream && $("chk-auto-scan").checked) {
    autoScanTimer = setTimeout(() => captureAndDetect(), delayMs);
  }
}

$("btn-toggle-cam").addEventListener("click", async () => {
  if (camStream) {
    stopLiveCamera();
  } else {
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
      $("live-video").srcObject = camStream;
      await $("live-video").play();
      $("btn-toggle-cam").textContent = "Matikan Kamera";
      $("btn-capture-once").disabled = false;
      $("cam-proc-time").textContent = "Sensor Real-Time Aktif";
      $("cam-hud-live")?.classList.remove("hidden");
      lastLivePlateKey = "";

      // Start continuous real-time detection immediately when camera turns on
      if ($("chk-auto-scan").checked) {
        scheduleNextLiveScan(200);
      }
    } catch (e) {
      showToast("Gagal mengakses kamera. Pastikan izin webcam diberikan.", false);
    }
  }
});

function stopLiveCamera() {
  if (autoScanTimer) { clearTimeout(autoScanTimer); autoScanTimer = null; }
  if (camStream) { camStream.getTracks().forEach(t => t.stop()); camStream = null; }
  $("btn-toggle-cam").textContent = "Nyalakan Kamera";
  $("btn-capture-once").disabled = true;
  $("cam-proc-time").textContent = "Kamera Mati";
  $("cam-hud-live")?.classList.add("hidden");
  clearLiveOverlay();
}

$("btn-capture-once").addEventListener("click", () => {
  lastLivePlateKey = "";
  captureAndDetect();
});

$("chk-auto-scan").addEventListener("change", (e) => {
  if (e.target.checked && camStream) {
    $("cam-hud-live")?.classList.remove("hidden");
    scheduleNextLiveScan(80);
  } else {
    if (autoScanTimer) { clearTimeout(autoScanTimer); autoScanTimer = null; }
    $("cam-hud-live")?.classList.add("hidden");
  }
});

$("chk-cam-overlay").addEventListener("change", (e) => {
  if (!e.target.checked) {
    clearLiveOverlay();
  } else if (lastLiveOverlay) {
    drawLiveOverlay(lastLiveOverlay.plates, lastLiveOverlay.w, lastLiveOverlay.h);
  }
});

async function captureAndDetect() {
  const video = $("live-video");
  if (!camStream || video.readyState < 2 || isScanning) return;
  isScanning = true;
  $("cam-proc-time").textContent = "Memindai Live...";

  const srcW = video.videoWidth || 640;
  const srcH = video.videoHeight || 480;
  const maxW = 640;
  const scale = srcW > maxW ? maxW / srcW : 1;
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(srcW * scale);
  canvas.height = Math.round(srcH * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(async (blob) => {
    try {
      const form = new FormData();
      form.append("file", blob, "frame.jpg");
      appendDetectParams(form);
      form.append("live_mode", "true");
      const res = await fetch("/api/detect", { method: "POST", body: form });
      const data = await res.json();

      const ms = Number(data.procMs) || 0;
      $("cam-proc-time").textContent = `Live (${ms} ms)`;
      if ($("cam-hud-ms")) {
        const fpsVal = ms > 0 ? (1000 / ms).toFixed(1) : "0.0";
        $("cam-hud-fps").textContent = fpsVal;
        $("cam-hud-ms").textContent = `${ms} ms`;
      }

      const fw = data.frameWidth || canvas.width;
      const fh = data.frameHeight || canvas.height;
      if (data.plates && data.plates.length > 0) {
        lastLiveOverlay = { plates: data.plates, w: fw, h: fh };
        drawLiveOverlay(data.plates, fw, fh);
        if (overlayHoldTimer) clearTimeout(overlayHoldTimer);
        overlayHoldTimer = setTimeout(() => clearLiveOverlay(), 2200);

        const plateSig = data.plates.map(p => `${p.plateNumber}:${p.plateColor}`).join("|");
        if (plateSig !== lastLivePlateKey) {
          lastLivePlateKey = plateSig;
          renderPlatesList($("cam-plates-list"), data.plates, "Live Kamera");
        }
      } else if (!lastLiveOverlay) {
        const listEl = $("cam-plates-list");
        if (listEl && !listEl.querySelector(".plate-result-item")) {
          listEl.innerHTML = `<p class="muted">Arahkan kamera ke plat nomor dengan pencahayaan cukup — sistem sedang memindai otomatis secara real-time...</p>`;
        }
      }
    } catch (err) {
      console.error(err);
    } finally {
      isScanning = false;
      scheduleNextLiveScan(120);
    }
  }, "image/jpeg", 0.82);
}

// ================= EVALUASI MODEL PAGE =================
async function loadEvalPage() {
  renderEvalAnalyticsCharts();
  try {
    const res = await fetch("/api/eval-info");
    const data = await res.json();

    const badge = $("eval-model-badge");
    badge.textContent = data.modelExists ? "Custom best.pt Aktif" : "Mode Fallback";
    badge.className = `pill ${data.modelExists ? "pill-green" : "pill-blue"}`;

    $("eval-model-name").textContent = data.modelName;
    $("eval-model-size").textContent = data.modelExists ? `Ukuran bobot: ${data.modelSizeMb} MB` : "Letakkan best.pt di folder models/";
    $("eval-dataset-total").textContent = `${data.dataset.total} Gambar`;
    $("eval-dataset-splits").textContent = `Train: ${data.dataset.train} • Valid: ${data.dataset.valid} • Test: ${data.dataset.test}`;
    $("eval-arch").textContent = data.architecture;
    $("eval-classes").textContent = `${data.classes.length} Kelas (${data.classes.join(", ")})`;

    const grid = $("eval-charts-grid");
    grid.innerHTML = "";
    (data.charts || []).forEach((ch) => {
      const card = document.createElement("div");
      card.className = "eval-chart-card";

      if (ch.exists && ch.url) {
        card.innerHTML = `
          <div class="eval-chart-head">
            <h3>${ch.title}</h3>
            <span class="pill pill-green pill-sm">Tersedia</span>
          </div>
          <p class="muted">${ch.description}</p>
          <img src="${ch.url}?t=${Date.now()}" class="eval-chart-img" alt="${ch.title}" />
        `;
        card.querySelector("img").addEventListener("click", () => {
          $("chart-zoom-title").textContent = ch.title;
          $("chart-zoom-img").src = `${ch.url}?t=${Date.now()}`;
          $("chart-zoom-modal").classList.remove("hidden");
        });
      } else {
        card.innerHTML = `
          <div class="eval-chart-head">
            <h3>${ch.title}</h3>
            <span class="pill pill-blue pill-sm">Belum Diunggah</span>
          </div>
          <p class="muted">${ch.description}</p>
          <div class="eval-upload-box">
            <span class="muted">Unggah file <strong>${ch.filename}</strong> hasil training Google Colab Anda ke sini:</span>
            <input type="file" accept="image/png,image/jpeg" hidden />
            <button type="button" class="btn btn-primary btn-sm">Upload ${ch.filename}</button>
          </div>
        `;
        const inp = card.querySelector("input");
        const btn = card.querySelector("button");
        btn.addEventListener("click", () => inp.click());
        inp.addEventListener("change", async (e) => {
          const file = e.target.files[0];
          if (!file) return;
          const form = new FormData();
          form.append("chart_name", ch.filename);
          form.append("file", file);
          const upRes = await fetch("/api/upload-eval-chart", { method: "POST", body: form });
          const upData = await upRes.json();
          if (upData.ok) {
            showToast(`${ch.filename} berhasil disimpan ke halaman Evaluasi!`);
            loadEvalPage();
          }
        });
      }
      grid.appendChild(card);
    });
  } catch (err) {
    console.error(err);
  }
}

$("btn-close-zoom").addEventListener("click", () => $("chart-zoom-modal").classList.add("hidden"));
$("chart-zoom-modal").addEventListener("click", (e) => {
  if (e.target.id === "chart-zoom-modal") $("chart-zoom-modal").classList.add("hidden");
});

// ================= HISTORY, KPI STATS, CHARTS & QUICK-EDIT =================
let editingLogId = null;

function renderEvalAnalyticsCharts() {
  const distEl = $("eval-conf-dist");
  const regexEl = $("eval-regex-compare");
  if (!distEl || !regexEl) return;

  const logs = getLogs();
  const total = logs.length;
  const distBadge = $("chart-dist-badge");
  if (distBadge) {
    distBadge.textContent = total > 0 ? `${total} Data Log Live` : "Belum Ada Log";
  }

  // 1. OCR Confidence Distribution Histogram
  const buckets = [
    { label: "85–100% (Tinggi)", count: 0, cls: "green" },
    { label: "70–84% (Baik)", count: 0, cls: "" },
    { label: "50–69% (Sedang)", count: 0, cls: "amber" },
    { label: "< 50% (Rendah)", count: 0, cls: "red" }
  ];
  logs.forEach(l => {
    const val = Number(l.ocrNum ?? parseFloat(l.ocrConfidence)) || 0;
    if (val >= 85) buckets[0].count += 1;
    else if (val >= 70) buckets[1].count += 1;
    else if (val >= 50) buckets[2].count += 1;
    else buckets[3].count += 1;
  });

  if (total === 0) {
    distEl.innerHTML = `<p class="muted">Pindai beberapa foto atau video di tab <strong>Deteksi Foto / Video</strong> untuk melihat sebaran skor OCR nyata.</p>`;
  } else {
    distEl.innerHTML = buckets.map(b => {
      const pct = Math.round((b.count / total) * 100);
      return `
        <div class="bar-row">
          <span class="bar-row-label">${b.label}</span>
          <div class="bar-track"><div class="bar-fill ${b.cls}" style="width: ${pct}%"></div></div>
          <span class="bar-row-val">${b.count} (${pct}%)</span>
        </div>
      `;
    }).join("");
  }

  // 2. Raw OCR vs Regex RI Format Validity
  const tnkbRe = /^[A-Z]{1,2}\s+\d{1,4}(\s+[A-Z]{0,3})?$/;
  if (total === 0) {
    regexEl.innerHTML = `
      <div class="bar-row">
        <span class="bar-row-label">OCR Mentah</span>
        <div class="bar-track"><div class="bar-fill amber" style="width: 68%"></div></div>
        <span class="bar-row-val">Ilustrasi</span>
      </div>
      <div class="bar-row">
        <span class="bar-row-label">Sesudah Regex</span>
        <div class="bar-track"><div class="bar-fill green" style="width: 94%"></div></div>
        <span class="bar-row-val">Ilustrasi</span>
      </div>
      <p class="muted" style="font-size: 12px;">Angka ilustratif; otomatis dihitung dari data nyata setelah ada log pemindaian.</p>
    `;
  } else {
    const rawValid = logs.filter(l => tnkbRe.test((l.rawOcrText || "").trim())).length;
    const regValid = logs.filter(l => tnkbRe.test((l.plateNumber || "").trim())).length;
    const rawPct = Math.round((rawValid / total) * 100);
    const regPct = Math.round((regValid / total) * 100);
    regexEl.innerHTML = `
      <div class="bar-row">
        <span class="bar-row-label">OCR Mentah</span>
        <div class="bar-track"><div class="bar-fill amber" style="width: ${rawPct}%"></div></div>
        <span class="bar-row-val">${rawPct}%</span>
      </div>
      <div class="bar-row">
        <span class="bar-row-label">Sesudah Regex</span>
        <div class="bar-track"><div class="bar-fill green" style="width: ${regPct}%"></div></div>
        <span class="bar-row-val">${regPct}%</span>
      </div>
    `;
  }
}

function getLogs() {
  try { return JSON.parse(localStorage.getItem(LOG_KEY) || "[]"); } catch { return []; }
}

function writeLogs(logs) {
  const trimmed = logs.slice(0, 60);
  try {
    localStorage.setItem(LOG_KEY, JSON.stringify(trimmed));
  } catch (_) {
    // Fallback if localStorage quota is full: strip older thumbnails
    const light = trimmed.map((item, idx) => (idx < 10 ? item : { ...item, cropImage: "" }));
    try { localStorage.setItem(LOG_KEY, JSON.stringify(light)); } catch (__) {}
  }
}

function saveLog(entry) {
  const logs = getLogs();
  if (logs.length > 0 && logs[0].plateNumber === entry.plateNumber) return false;
  logs.unshift(entry);
  writeLogs(logs);
  return true;
}

function updateRegionFilterOptions(logs) {
  const sel = $("log-filter-region");
  if (!sel) return;
  const current = sel.value || "ALL";
  const regions = [...new Set(logs.map(l => l.region).filter(Boolean))].sort();
  sel.innerHTML = `<option value="ALL">Semua Wilayah</option>` +
    regions.map(r => `<option value="${r.replace(/"/g, "&quot;")}">${r}</option>`).join("");
  if (regions.includes(current)) sel.value = current;
}

function updateHistoryKpis(logs) {
  $("kpi-total").textContent = String(logs.length);
  if (logs.length === 0) {
    $("kpi-avg-ocr").textContent = "0%";
    $("kpi-top-region").textContent = "-";
    $("kpi-plate-types").textContent = "0 / 0";
    return;
  }

  const ocrVals = logs.map(l => Number(l.ocrNum ?? parseFloat(l.ocrConfidence)) || 0);
  const avg = ocrVals.reduce((a, b) => a + b, 0) / ocrVals.length;
  $("kpi-avg-ocr").textContent = `${avg.toFixed(1)}%`;

  const regCounts = {};
  let pribadi = 0, dinasUmum = 0;
  logs.forEach(l => {
    const r = l.region || "Lainnya";
    regCounts[r] = (regCounts[r] || 0) + 1;
    if ((l.plateColor || "").includes("Pribadi")) pribadi += 1;
    else dinasUmum += 1;
  });
  const topRegion = Object.entries(regCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || "-";
  $("kpi-top-region").textContent = topRegion;
  $("kpi-plate-types").textContent = `${pribadi} Pribadi / ${dinasUmum} Dinas·Umum`;
}

function renderHistory() {
  const tbody = $("log-tbody");
  const allLogs = getLogs().map((l, idx) => (l.id ? l : { ...l, id: `legacy_${idx}` }));
  updateHistoryKpis(allLogs);
  updateRegionFilterOptions(allLogs);

  const q = ($("log-search")?.value || "").trim().toLowerCase();
  const regionFilter = $("log-filter-region")?.value || "ALL";
  const typeFilter = $("log-filter-color")?.value || "ALL";

  const filtered = allLogs.filter(l => {
    const matchText = !q || l.plateNumber.toLowerCase().includes(q) || (l.region || "").toLowerCase().includes(q);
    const matchRegion = regionFilter === "ALL" || (l.region || "") === regionFilter;
    const matchType = typeFilter === "ALL" || (l.plateColor || "").includes(typeFilter);
    return matchText && matchRegion && matchType;
  });

  if (filtered.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">Tidak ada riwayat plat nomor yang cocok.</td></tr>`;
    return;
  }

  tbody.innerHTML = "";
  filtered.forEach((l) => {
    const tr = document.createElement("tr");
    const thumbHtml = l.cropImage
      ? `<img src="${l.cropImage}" class="log-thumb" alt="Thumbnail ${l.plateNumber}" />`
      : `<div class="log-thumb-empty">No Crop</div>`;

    const isEditing = editingLogId === l.id;
    const plateCell = isEditing
      ? `<input type="text" class="inline-edit-input" value="${l.plateNumber.replace(/"/g, "&quot;")}" />`
      : `<strong>${l.plateNumber}</strong>`;

    const actionCell = isEditing
      ? `<div class="row-actions">
           <button type="button" class="btn btn-primary btn-xs" data-action="save">Simpan</button>
           <button type="button" class="btn btn-secondary btn-xs" data-action="cancel">Batal</button>
         </div>`
      : `<button type="button" class="btn btn-secondary btn-xs" data-action="edit">Edit</button>`;

    const isEvRow = /EV|Biru|Listrik/i.test(l.plateColor || "");
    const colorCell = isEvRow
      ? `<span class="ev-cell">${l.plateColor} <span class="ev-badge">EV</span></span>`
      : l.plateColor;

    tr.innerHTML = `
      <td>${thumbHtml}</td>
      <td>${l.time}</td>
      <td>${plateCell}</td>
      <td>${l.region}</td>
      <td>${colorCell}</td>
      <td>${l.source}</td>
      <td><span class="pill pill-green pill-sm">${l.ocrConfidence}</span></td>
      <td class="no-print">${actionCell}</td>
    `;

    const saveEdit = () => {
      const inp = tr.querySelector(".inline-edit-input");
      const newVal = (inp?.value || "").trim().toUpperCase();
      if (!newVal) return;
      const updated = allLogs.map(item => (item.id === l.id ? { ...item, plateNumber: newVal } : item));
      writeLogs(updated);
      editingLogId = null;
      renderHistory();
      showToast(`Plat dikoreksi menjadi ${newVal}`);
    };

    tr.querySelector('[data-action="edit"]')?.addEventListener("click", () => {
      editingLogId = l.id;
      renderHistory();
    });
    tr.querySelector('[data-action="cancel"]')?.addEventListener("click", () => {
      editingLogId = null;
      renderHistory();
    });
    tr.querySelector('[data-action="save"]')?.addEventListener("click", saveEdit);

    const inp = tr.querySelector(".inline-edit-input");
    if (inp) {
      inp.focus();
      inp.select();
      inp.addEventListener("keydown", (e) => {
        if (e.key === "Enter") saveEdit();
        if (e.key === "Escape") { editingLogId = null; renderHistory(); }
      });
    }

    tbody.appendChild(tr);
  });
}

$("log-search").addEventListener("input", () => renderHistory());
$("log-filter-region")?.addEventListener("change", () => renderHistory());
$("log-filter-color").addEventListener("change", () => renderHistory());

$("btn-clear-log").addEventListener("click", () => {
  localStorage.removeItem(LOG_KEY);
  renderHistory();
  showToast("Seluruh riwayat log berhasil dihapus", false);
});

$("btn-print-log").addEventListener("click", () => {
  showToast("Menyiapkan laporan PDF riwayat plat nomor...");
  setTimeout(() => window.print(), 180);
});

$("btn-export-csv").addEventListener("click", () => {
  const logs = getLogs();
  if (logs.length === 0) return showToast("Belum ada data log untuk di-export.", false);
  const header = ["Waktu", "Nomor Plat", "Asal Wilayah", "Jenis Plat", "Sumber", "Akurasi OCR"];
  const rows = logs.map(l => [l.time, l.plateNumber, l.region, l.plateColor, l.source, l.ocrConfidence]);
  const csv = [header, ...rows].map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "riwayat_plat_nomor.csv";
  a.click();
  showToast("File CSV riwayat plat nomor berhasil diunduh");
});
