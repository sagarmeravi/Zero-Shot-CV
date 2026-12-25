(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const els = {
    modelStatus: $("modelStatus"),
    modelStatusText: $("modelStatusText"),
    productZone: $("productZone"),
    productInput: $("productInput"),
    shelfZone: $("shelfZone"),
    shelfInput: $("shelfInput"),
    autoLabel: $("autoLabel"),
    promptInput: $("promptInput"),
    promptHint: $("promptHint"),
    threshold: $("threshold"),
    thresholdNumber: $("thresholdNumber"),
    thresholdPresets: $("thresholdPresets"),
    detectBtn: $("detectBtn"),
    errorBox: $("errorBox"),
    viewerSub: $("viewerSub"),
    downloadBtn: $("downloadBtn"),
    canvasWrap: $("canvasWrap"),
    emptyState: $("emptyState"),
    canvas: $("canvas"),
    busyOverlay: $("busyOverlay"),
    summary: $("summary"),
    countStat: $("countStat"),
    labelStat: $("labelStat"),
    timeStat: $("timeStat"),
    detections: $("detections"),
  };

  const PALETTE = ["#d8ff5f", "#4ade80", "#38bdf8", "#fb923c", "#f472b6", "#facc15", "#a78bfa", "#2dd4bf"];

  function inkFor(hex) {
    const h = (hex || "").replace("#", "");
    if (h.length !== 6) return "#ffffff";
    const r = parseInt(h.slice(0, 2), 16);
    const g = parseInt(h.slice(2, 4), 16);
    const b = parseInt(h.slice(4, 6), 16);
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.6 ? "#0b0c0a" : "#ffffff";
  }

  // Threshold controls. The server gets the low floor once, then the slider
  // filters the returned candidates on this page without a new model run.
  const MIN_THRESHOLD = 0.05;
  const MAX_THRESHOLD = 0.95;
  const DEFAULT_THRESHOLD = 0.28;
  const SEARCH_FLOOR = MIN_THRESHOLD;

  const state = {
    productFile: null,
    shelfFile: null,
    shelfImg: null,
    allDetections: [],
    detections: [],
    lastResult: null,
    productLabel: "",
    lastAutoPrompt: "",
    busy: false,
    labelColors: new Map(),
  };

  /* ---------- Model status ---------- */

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.ready) {
        els.modelStatus.className = "status ready";
        els.modelStatusText.textContent = "Model ready";
        return;
      }
      els.modelStatusText.textContent = data.detail || "Model loading…";
    } catch (_) {
      els.modelStatus.className = "status error";
      els.modelStatusText.textContent = "Server offline";
    }
    setTimeout(checkHealth, 1500);
  }

  /* ---------- Error helpers ---------- */

  function showError(msg) {
    els.errorBox.textContent = msg;
    els.errorBox.hidden = false;
  }

  function clearError() {
    els.errorBox.hidden = true;
    els.errorBox.textContent = "";
  }

  function formatBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
    return `${(n / 1024 / 1024).toFixed(1)} MB`;
  }

  /* ---------- Threshold helpers ---------- */

  function clampThreshold(value) {
    const v = Number(value);
    if (!Number.isFinite(v)) return DEFAULT_THRESHOLD;
    return Math.round(Math.min(MAX_THRESHOLD, Math.max(MIN_THRESHOLD, v)) * 100) / 100;
  }

  function currentThreshold() {
    return clampThreshold(els.threshold.value);
  }

  function paintThreshold() {
    const v = currentThreshold();
    const pct = ((v - MIN_THRESHOLD) / (MAX_THRESHOLD - MIN_THRESHOLD)) * 100;
    els.threshold.style.setProperty("--p", `${pct}%`);
    for (const btn of els.thresholdPresets.querySelectorAll(".preset")) {
      btn.classList.toggle("is-active", Math.abs(Number(btn.dataset.value) - v) < 0.005);
    }
  }

  function setThreshold(value, source) {
    const v = clampThreshold(value);
    els.threshold.value = String(v);
    if (source !== "number") els.thresholdNumber.value = v.toFixed(2);
    paintThreshold();
    if (source !== "initial") applyThreshold();
  }

  function applyThreshold() {
    const thr = currentThreshold();
    if (!state.lastResult) return;
    state.detections = state.allDetections.filter((d) => d.score >= thr);
    renderResults(state.lastResult);
  }

  /* ---------- Dropzones ---------- */

  function wireDropzone(zone, input, onFile) {
    ["dragenter", "dragover"].forEach((ev) =>
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.add("dragging");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.remove("dragging");
      })
    );
    zone.addEventListener("drop", (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) onFile(file);
    });
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) onFile(input.files[0]);
      input.value = "";
    });
  }

  function isImage(file) {
    return file && file.type && file.type.startsWith("image/");
  }

  function updateZonePreview(zone, file) {
    const img = zone.querySelector(".dz-thumb");
    const name = zone.querySelector(".dz-name");
    const empty = zone.querySelector(".dz-empty");
    const filled = zone.querySelector(".dz-filled");
    if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
    const url = URL.createObjectURL(file);
    img.dataset.url = url;
    img.src = url;
    name.textContent = `${file.name} · ${formatBytes(file.size)}`;
    empty.hidden = true;
    filled.hidden = false;
  }

  function updateDetectButton() {
    els.detectBtn.disabled = state.busy || !state.shelfFile;
  }

  /* ---------- Product handling ---------- */

  function onProductFile(file) {
    if (!isImage(file)) {
      showError("Please choose an image file (JPG, PNG or WebP).");
      return;
    }
    clearError();
    state.productFile = file;
    updateZonePreview(els.productZone, file);
    analyzeProduct(file);
  }

  async function analyzeProduct(file) {
    els.autoLabel.hidden = false;
    els.autoLabel.textContent = "Reading the product image…";
    try {
      const fd = new FormData();
      fd.append("product", file);
      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not analyze the product image.");
      const caption = (data.caption || "").trim();
      const label = (data.label || "").trim();
      if (caption) {
        els.autoLabel.innerHTML = `Recognized product: <strong></strong>`;
        els.autoLabel.querySelector("strong").textContent = `“${caption}”`;
      } else {
        els.autoLabel.hidden = true;
      }
      if (label) {
        const current = els.promptInput.value.trim();
        if (!current || current === state.lastAutoPrompt) {
          els.promptInput.value = label;
          state.lastAutoPrompt = label;
        }
        els.promptHint.textContent = "Auto-filled from the product image. You can edit it or leave it empty.";
      }
    } catch (err) {
      els.autoLabel.hidden = true;
      els.promptHint.textContent = "Could not read the product image automatically. Type a product name, or detect with the image only.";
    }
  }

  /* ---------- Shelf handling ---------- */

  function onShelfFile(file) {
    if (!isImage(file)) {
      showError("Please choose an image file (JPG, PNG or WebP).");
      return;
    }
    clearError();
    state.shelfFile = file;
    state.detections = [];
    state.allDetections = [];
    state.lastResult = null;
    updateZonePreview(els.shelfZone, file);

    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      state.shelfImg = img;
      resetResults();
      els.emptyState.hidden = true;
      els.canvas.hidden = false;
      els.viewerSub.textContent = "Shelf image loaded. Click “Detect products in shelf”.";
      drawScene();
      updateDetectButton();
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      showError("This image could not be opened. Try a different file.");
    };
    img.src = url;
  }

  function resetResults() {
    els.summary.hidden = true;
    els.detections.hidden = true;
    els.detections.innerHTML = "";
    els.downloadBtn.disabled = true;
    els.timeStat.textContent = "—";
  }

  /* ---------- Drawing ---------- */

  function colorFor(label) {
    const key = (label || "").toLowerCase();
    if (!state.labelColors.has(key)) {
      state.labelColors.set(key, PALETTE[state.labelColors.size % PALETTE.length]);
    }
    return state.labelColors.get(key);
  }

  function drawScene() {
    const img = state.shelfImg;
    if (!img) return;
    const w = img.naturalWidth;
    const h = img.naturalHeight;
    const canvas = els.canvas;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);

    const base = Math.max(w, h);
    const lineWidth = Math.max(3, Math.round(base / 320));
    const fontSize = Math.max(13, Math.round(base / 72));

    for (const det of state.detections) {
      const [x1, y1, x2, y2] = det.box;
      const color = colorFor(det.label);
      ctx.lineWidth = lineWidth;
      ctx.strokeStyle = color;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const shortLabel = det.label.replace(
        /^(?:bottles?|cans?|boxes?|packs?|jars?|cups?|cartons?|bags?|pouches?|containers?|tubes?)\s+of\s+/i,
        ""
      );
      const text = `${shortLabel}  ${Math.round(det.score * 100)}%`;
      ctx.font = `700 ${fontSize}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif`;
      const paddingX = Math.round(fontSize * 0.45);
      const chipH = Math.round(fontSize * 1.55);
      const textW = ctx.measureText(text).width;
      const chipW = Math.min(w, Math.ceil(textW + paddingX * 2));
      let chipX = Math.min(Math.max(0, x1), Math.max(0, w - chipW));
      let chipY = y1 - chipH - 2;
      if (chipY < 0) chipY = Math.min(Math.max(0, y1), Math.max(0, h - chipH));

      ctx.fillStyle = color;
      const r = Math.min(7, chipH / 2);
      ctx.beginPath();
      ctx.moveTo(chipX + r, chipY);
      ctx.arcTo(chipX + chipW, chipY, chipX + chipW, chipY + chipH, r);
      ctx.arcTo(chipX + chipW, chipY + chipH, chipX, chipY + chipH, r);
      ctx.arcTo(chipX, chipY + chipH, chipX, chipY, r);
      ctx.arcTo(chipX, chipY, chipX + chipW, chipY, r);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = inkFor(color);
      ctx.textBaseline = "middle";
      ctx.fillText(text, chipX + paddingX, chipY + chipH / 2 + 1, chipW - paddingX * 2);
    }
  }

  /* ---------- Detection ---------- */

  async function runDetection() {
    if (!state.shelfFile || state.busy) return;
    clearError();
    state.busy = true;
    updateDetectButton();
    els.busyOverlay.hidden = false;
    els.viewerSub.textContent = "Analyzing the shelf image…";

    try {
      const fd = new FormData();
      fd.append("shelf", state.shelfFile);
      if (state.productFile) fd.append("product", state.productFile);
      const prompt = els.promptInput.value.trim();
      if (prompt) fd.append("prompt", prompt);
      fd.append("threshold", String(SEARCH_FLOOR));

      const res = await fetch("/api/detect", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Detection failed.");

      state.lastResult = data;
      state.allDetections = data.detections || [];
      state.productLabel = (data.product && data.product.label) || prompt || "product";
      state.labelColors = new Map();
      applyThreshold();
    } catch (err) {
      showError(err.message || "Detection failed. Check that the server is running.");
      els.viewerSub.textContent = "Detection failed.";
    } finally {
      state.busy = false;
      els.busyOverlay.hidden = true;
      updateDetectButton();
    }
  }

  function renderResults(data) {
    const dets = state.detections;
    const thr = currentThreshold();
    const thrText = thr.toFixed(2);
    drawScene();

    els.summary.hidden = false;
    els.countStat.textContent = String(dets.length);
    els.labelStat.textContent = state.productLabel;
    els.labelStat.title = state.productLabel;
    els.timeStat.textContent = `${(data.elapsed_ms / 1000).toFixed(1)} s`;

    els.detections.hidden = false;
    els.detections.innerHTML = "";
    els.downloadBtn.disabled = !state.shelfImg || dets.length === 0;

    if (dets.length === 0) {
      const box = document.createElement("div");
      box.className = "no-results";
      if (state.allDetections.length > 0) {
        box.textContent =
          `No matches at threshold ${thrText}. Lower the threshold to bring back up to ` +
          `${state.allDetections.length} weaker candidate${state.allDetections.length === 1 ? "" : "s"}.`;
      } else {
        box.textContent =
          `No matches at threshold ${thrText}. Try a lower threshold, a clearer product image, or a simple product name like “Coca-Cola bottle”.`;
      }
      els.detections.appendChild(box);
      els.viewerSub.textContent = `No matches at threshold ${thrText}.`;
      return;
    }

    const sorted = [...dets].sort((a, b) => b.score - a.score);
    for (const det of sorted) {
      const row = document.createElement("div");
      row.className = "det";

      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = colorFor(det.label);

      const textWrap = document.createElement("div");
      textWrap.className = "det-text";
      const label = document.createElement("span");
      label.className = "det-label";
      label.textContent = det.label;
      const coords = document.createElement("span");
      coords.className = "det-coords";
      const [x1, y1, x2, y2] = det.box.map((v) => Math.round(v));
      coords.textContent = `x ${x1}–${x2}, y ${y1}–${y2}`;
      textWrap.append(label, coords);

      const score = document.createElement("span");
      score.className = "score";
      score.textContent = `${Math.round(det.score * 100)}%`;

      row.append(swatch, textWrap, score);
      els.detections.appendChild(row);
    }
    els.viewerSub.textContent =
      `${dets.length} match${dets.length === 1 ? "" : "es"} at threshold ${thrText}, ` +
      `drawn on the shelf.`;
  }

  function downloadAnnotated() {
    if (!state.shelfImg || state.detections.length === 0) return;
    drawScene();
    els.canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "shelf-detections.png";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    }, "image/png");
  }

  /* ---------- Wiring ---------- */

  wireDropzone(els.productZone, els.productInput, onProductFile);
  wireDropzone(els.shelfZone, els.shelfInput, onShelfFile);

  els.promptInput.addEventListener("input", () => {
    // User edited the label; remember that it is no longer auto-generated.
    state.lastAutoPrompt = "";
  });

  els.threshold.addEventListener("input", () => {
    setThreshold(els.threshold.value, "slider");
  });

  els.thresholdNumber.addEventListener("input", () => {
    const v = Number(els.thresholdNumber.value);
    if (Number.isFinite(v) && v >= MIN_THRESHOLD && v <= MAX_THRESHOLD) {
      setThreshold(v, "number");
    }
  });
  els.thresholdNumber.addEventListener("change", () => {
    setThreshold(els.thresholdNumber.value, "number");
    els.thresholdNumber.value = currentThreshold().toFixed(2);
  });
  els.thresholdNumber.addEventListener("blur", () => {
    els.thresholdNumber.value = currentThreshold().toFixed(2);
  });

  els.thresholdPresets.addEventListener("click", (e) => {
    const btn = e.target.closest(".preset");
    if (!btn) return;
    setThreshold(btn.dataset.value, "preset");
  });

  els.detectBtn.addEventListener("click", runDetection);
  els.downloadBtn.addEventListener("click", downloadAnnotated);

  setThreshold(DEFAULT_THRESHOLD, "initial");
  checkHealth();
})();
