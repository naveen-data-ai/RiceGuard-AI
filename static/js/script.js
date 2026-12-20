/* ==========================================================================
   RiceGuard AI — front-end logic
   --------------------------------------------------------------------------
   Handles the leaf scanner (upload → preview → analyzing → result), the
   backend health indicator, scroll-reveal animations and small details.

   The page works without any inline scripts so the strict Content-Security-
   Policy set by the Flask backend can stay in place.
   ========================================================================== */
(function () {
  "use strict";

  document.documentElement.classList.add("js");

  var MAX_BYTES = 8 * 1024 * 1024; // must match MAX_UPLOAD_BYTES in app.py
  var MIN_ANALYZE_MS = 1500; // keep the scanning animation visible at least this long
  var LOW_CONFIDENCE = 60; // show the "not fully certain" note below this percentage
  var REQUEST_TIMEOUT_MS = 60000;
  var ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"];

  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // -- element lookup -------------------------------------------------------
  function $(id) {
    return document.getElementById(id);
  }

  var els = {
    modelStatus: $("modelStatus"),
    modelStatusText: $("modelStatusText"),
    dropzone: $("dropzone"),
    fileInput: $("fileInput"),
    errorAlert: $("errorAlert"),
    errorMessage: $("errorMessage"),
    errorClose: $("errorClose"),
    previewPanel: $("previewPanel"),
    previewImage: $("previewImage"),
    previewBadge: $("previewBadge"),
    fileName: $("fileName"),
    fileSize: $("fileSize"),
    changeBtn: $("changeBtn"),
    analyzeBtn: $("analyzeBtn"),
    analyzingPanel: $("analyzingPanel"),
    analyzingTitle: $("analyzingTitle"),
    analyzingStep: $("analyzingStep"),
    analyzingBarFill: $("analyzingBarFill"),
    resultPanel: $("resultPanel"),
    resultThumb: $("resultThumb"),
    resultDisease: $("resultDisease"),
    resultCategory: $("resultCategory"),
    resultGauge: $("resultGauge"),
    gaugeValue: $("gaugeValue"),
    confidenceValue: $("confidenceValue"),
    lowConfidenceNote: $("lowConfidenceNote"),
    resultSummary: $("resultSummary"),
    alternativesList: $("alternativesList"),
    resultDetails: $("resultDetails"),
    resultDetailsLabel: $("resultDetailsLabel"),
    resultPathogen: $("resultPathogen"),
    resultSymptoms: $("resultSymptoms"),
    resultAdvisory: $("resultAdvisory"),
    scanAgainBtn: $("scanAgainBtn"),
    resultDisclaimer: $("resultDisclaimer"),
    year: $("year")
  };

  // -- state ----------------------------------------------------------------
  var selectedFile = null;
  var previewUrl = null;
  var isAnalyzing = false;
  var healthOk = false;
  var progressTimer = null;
  var countFrame = null;
  var dragDepth = 0;

  // -- small helpers --------------------------------------------------------
  function clamp(value, min, max) {
    return Math.min(Math.max(value, min), max);
  }

  function wait(ms) {
    return new Promise(function (resolve) {
      window.setTimeout(resolve, ms);
    });
  }

  function extensionOf(name) {
    var clean = String(name || "");
    var dot = clean.lastIndexOf(".");
    return dot === -1 ? "" : clean.slice(dot + 1).toLowerCase();
  }

  function formatConfidence(value) {
    return (Math.round(value * 10) / 10).toFixed(1);
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(bytes < 10240 ? 1 : 0) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  // -- status pill & error banner -------------------------------------------
  function setStatus(state, text) {
    if (!els.modelStatus) return;
    els.modelStatus.setAttribute("data-state", state);
    els.modelStatusText.textContent = text;
  }

  function showError(message) {
    if (!els.errorAlert) return;
    els.errorMessage.textContent = message;
    els.errorAlert.hidden = false;
    els.errorAlert.classList.remove("is-shaking");
    // Force a reflow so the shake animation restarts on repeated errors.
    void els.errorAlert.offsetWidth;
    els.errorAlert.classList.add("is-shaking");
  }

  function hideError() {
    if (!els.errorAlert) return;
    els.errorAlert.hidden = true;
    els.errorAlert.classList.remove("is-shaking");
    els.errorMessage.textContent = "";
  }

  // -- panel switching ------------------------------------------------------
  function showPanel(name) {
    els.dropzone.hidden = name !== "idle";
    els.previewPanel.hidden = name !== "preview";
    els.resultPanel.hidden = name !== "result";
  }

  // -- file selection -------------------------------------------------------
  function openPicker() {
    if (isAnalyzing) return;
    els.fileInput.value = "";
    els.fileInput.click();
  }

  function validateFile(file) {
    if (!file) return "Please choose a rice leaf photo to analyze.";
    if (ALLOWED_EXTENSIONS.indexOf(extensionOf(file.name)) === -1) {
      return "Unsupported file type. Please upload a JPG, PNG or WEBP image.";
    }
    if (file.size === 0) {
      return "That file is empty. Please choose a different photo.";
    }
    if (file.size > MAX_BYTES) {
      return "That image is larger than 8 MB. Please choose a smaller photo and try again.";
    }
    return "";
  }

  function handleFile(file) {
    hideError();
    var problem = validateFile(file);
    if (problem) {
      showError(problem);
      els.fileInput.value = "";
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    previewUrl = URL.createObjectURL(file);
    selectedFile = file;

    els.previewImage.src = previewUrl;
    els.previewImage.alt = "Preview of " + file.name;
    els.resultThumb.src = previewUrl;
    els.fileName.textContent = file.name;
    els.fileSize.textContent = formatBytes(file.size);

    els.previewPanel.classList.remove("is-analyzing");
    els.previewBadge.textContent = "Ready to analyze";
    els.analyzingPanel.hidden = true;
    els.analyzeBtn.disabled = false;
    els.changeBtn.disabled = false;

    showPanel("preview");
    els.fileInput.value = "";
  }

  // -- analyzing progress ---------------------------------------------------
  var PROGRESS_STEPS = [
    { text: "Preparing the image", pct: 16 },
    { text: "Inspecting leaf colour and texture", pct: 42 },
    { text: "Comparing with three common diseases", pct: 68 },
    { text: "Finalising the confidence score", pct: 88 }
  ];

  function stopProgress() {
    if (progressTimer !== null) {
      window.clearInterval(progressTimer);
      progressTimer = null;
    }
  }

  function startProgress() {
    stopProgress();
    var index = 0;
    els.analyzingStep.textContent = PROGRESS_STEPS[0].text;
    els.analyzingBarFill.style.width = PROGRESS_STEPS[0].pct + "%";
    progressTimer = window.setInterval(function () {
      if (index < PROGRESS_STEPS.length - 1) index += 1;
      els.analyzingStep.textContent = PROGRESS_STEPS[index].text;
      els.analyzingBarFill.style.width = PROGRESS_STEPS[index].pct + "%";
      if (index === PROGRESS_STEPS.length - 1) stopProgress();
    }, 430);
  }

  // -- result rendering -----------------------------------------------------
  function fillList(listEl, items) {
    listEl.replaceChildren();
    if (!Array.isArray(items)) return;
    items.forEach(function (item) {
      var li = document.createElement("li");
      li.textContent = String(item);
      listEl.appendChild(li);
    });
  }

  function renderAlternatives(alternatives) {
    els.alternativesList.replaceChildren();
    alternatives.forEach(function (alt) {
      var confidence = clamp(Number(alt.confidence) || 0, 0, 100);

      var row = document.createElement("div");
      row.className = "alt";

      var name = document.createElement("span");
      name.className = "alt__name";
      name.textContent = alt.disease || "—";

      var value = document.createElement("span");
      value.className = "alt__value";
      value.textContent = formatConfidence(confidence) + "%";

      var track = document.createElement("div");
      track.className = "alt__track";
      track.setAttribute("aria-hidden", "true");

      var fill = document.createElement("span");
      fill.className = "alt__fill";
      fill.dataset.width = confidence + "%";
      track.appendChild(fill);

      row.appendChild(name);
      row.appendChild(value);
      row.appendChild(track);
      els.alternativesList.appendChild(row);
    });
  }

  function animateCounter(target) {
    if (countFrame !== null) {
      window.cancelAnimationFrame(countFrame);
      countFrame = null;
    }
    var finalText = formatConfidence(target);
    if (reduceMotion.matches) {
      els.confidenceValue.textContent = finalText;
      return;
    }
    var duration = 1400;
    var startedAt = null;
    function tick(now) {
      if (startedAt === null) startedAt = now;
      var progress = Math.min((now - startedAt) / duration, 1);
      var eased = 1 - Math.pow(1 - progress, 3);
      els.confidenceValue.textContent = formatConfidence(target * eased);
      if (progress < 1) {
        countFrame = window.requestAnimationFrame(tick);
      } else {
        countFrame = null;
        els.confidenceValue.textContent = finalText;
      }
    }
    countFrame = window.requestAnimationFrame(tick);
  }

  function finishWithError(message, markOffline) {
    stopProgress();
    isAnalyzing = false;
    if (markOffline) {
      healthOk = false;
      setStatus("offline", "Server offline");
    } else {
      setStatus(healthOk ? "online" : "offline", healthOk ? "Model ready" : "Server offline");
    }
    els.previewPanel.classList.remove("is-analyzing");
    els.previewBadge.textContent = "Ready to analyze";
    els.analyzingPanel.hidden = true;
    els.changeBtn.disabled = false;
    els.analyzeBtn.disabled = false;
    showError(message);
  }

  function finishWithResult(data) {
    stopProgress();
    isAnalyzing = false;
    healthOk = true;
    els.previewPanel.classList.remove("is-analyzing");
    els.analyzingPanel.hidden = true;
    setStatus("online", "Model ready");

    var prediction = data.prediction || {};
    var confidence = clamp(Number(prediction.confidence) || 0, 0, 100);
    var category = String(prediction.category || "");
    var isBacterial = /bacterial/i.test(category);

    els.resultThumb.src = previewUrl || "";
    els.resultThumb.alt = "The rice leaf that was analyzed";
    els.resultDisease.textContent = prediction.disease || "—";

    els.resultCategory.textContent = category || "Rice leaf condition";
    els.resultCategory.classList.toggle("chip--bacterial", isBacterial);
    els.resultCategory.classList.toggle("chip--fungal", !isBacterial);

    els.lowConfidenceNote.hidden = confidence >= LOW_CONFIDENCE;
    els.resultSummary.textContent = prediction.summary || "";

    els.resultDetailsLabel.textContent = "Learn more about " + (prediction.disease || "this condition");
    els.resultPathogen.textContent = prediction.pathogen ? "Caused by " + prediction.pathogen : "";
    fillList(els.resultSymptoms, prediction.symptoms);
    fillList(els.resultAdvisory, prediction.advisory);
    els.resultDetails.open = false;

    els.resultDisclaimer.textContent =
      data.disclaimer || "RiceGuard AI is a screening aid, not a laboratory diagnosis.";

    renderAlternatives(Array.isArray(data.alternatives) ? data.alternatives : []);

    // Reset the animated values before the panel becomes visible.
    els.gaugeValue.style.strokeDashoffset = "100";
    els.confidenceValue.textContent = formatConfidence(0);
    els.resultGauge.setAttribute(
      "aria-label",
      "Prediction confidence: " + formatConfidence(confidence) + " percent"
    );

    showPanel("result");

    // Wait two frames so the browser registers the reset before animating.
    window.requestAnimationFrame(function () {
      window.requestAnimationFrame(function () {
        els.gaugeValue.style.strokeDashoffset = String(100 - confidence);
        animateCounter(confidence);
        var fills = els.alternativesList.querySelectorAll(".alt__fill");
        Array.prototype.forEach.call(fills, function (fill) {
          fill.style.width = fill.dataset.width || "0%";
        });
      });
    });

    // Move keyboard / screen-reader focus to the result and keep it in view.
    try {
      els.resultPanel.focus({ preventScroll: true });
    } catch (err) {
      els.resultPanel.focus();
    }
    els.resultPanel.scrollIntoView({
      behavior: reduceMotion.matches ? "auto" : "smooth",
      block: "nearest"
    });
  }

  // -- analyze (POST /api/predict) ------------------------------------------
  async function analyze() {
    if (isAnalyzing || !selectedFile) return;

    hideError();
    isAnalyzing = true;
    setStatus("working", "Analyzing…");
    els.changeBtn.disabled = true;
    els.analyzeBtn.disabled = true;
    els.resultPanel.hidden = true;
    els.previewPanel.hidden = false;
    els.previewPanel.classList.add("is-analyzing");
    els.previewBadge.textContent = "Analyzing leaf…";
    els.analyzingPanel.hidden = false;
    startProgress();

    var formData = new FormData();
    formData.append("image", selectedFile, selectedFile.name);

    var controller = new AbortController();
    var timeoutId = window.setTimeout(function () {
      controller.abort();
    }, REQUEST_TIMEOUT_MS);
    var startedAt = performance.now();

    try {
      var response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
        headers: { Accept: "application/json" },
        signal: controller.signal
      });

      var data = null;
      try {
        data = await response.json();
      } catch (parseError) {
        data = null;
      }

      // Keep the scanning animation on screen for a moment so the
      // transition never feels abrupt on fast machines.
      var elapsed = performance.now() - startedAt;
      if (elapsed < MIN_ANALYZE_MS) {
        await wait(MIN_ANALYZE_MS - elapsed);
      }
      if (!isAnalyzing) return; // the user reset the scanner meanwhile

      if (!response.ok || !data || data.success !== true) {
        var message =
          (data && data.error && data.error.message) ||
          "We couldn't analyze that image right now. Please try again in a moment.";
        finishWithError(message, false);
        return;
      }

      finishWithResult(data);
    } catch (error) {
      var waited = performance.now() - startedAt;
      if (waited < MIN_ANALYZE_MS) {
        await wait(MIN_ANALYZE_MS - waited);
      }
      if (!isAnalyzing) return;

      if (error && error.name === "AbortError") {
        finishWithError("The analysis took too long. Please try again.", false);
      } else {
        finishWithError(
          "We couldn't reach the server. Please check your connection and try again.",
          true
        );
      }
    } finally {
      window.clearTimeout(timeoutId);
    }
  }

  // -- reset ----------------------------------------------------------------
  function resetScanner() {
    stopProgress();
    if (countFrame !== null) {
      window.cancelAnimationFrame(countFrame);
      countFrame = null;
    }
    isAnalyzing = false;
    selectedFile = null;

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    els.previewImage.removeAttribute("src");
    els.resultThumb.removeAttribute("src");
    els.fileInput.value = "";

    hideError();
    els.previewPanel.classList.remove("is-analyzing");
    els.analyzingPanel.hidden = true;
    els.analyzeBtn.disabled = false;
    els.changeBtn.disabled = false;
    els.resultDetails.open = false;

    setStatus(healthOk ? "online" : "offline", healthOk ? "Model ready" : "Server offline");
    showPanel("idle");

    try {
      els.dropzone.focus({ preventScroll: true });
    } catch (err) {
      els.dropzone.focus();
    }
  }

  // -- backend health indicator ---------------------------------------------
  async function checkHealth() {
    try {
      var response = await fetch("/api/health", {
        headers: { Accept: "application/json" },
        cache: "no-store"
      });
      var data = await response.json();
      healthOk = response.ok && !!data && data.model_loaded === true;
    } catch (error) {
      healthOk = false;
    }
    if (!isAnalyzing) {
      setStatus(healthOk ? "online" : "offline", healthOk ? "Model ready" : "Server offline");
    }
  }

  // -- events ---------------------------------------------------------------
  function bindEvents() {
    // Upload: click / keyboard on the drop zone
    els.dropzone.addEventListener("click", openPicker);
    els.dropzone.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " " || event.key === "Spacebar") {
        event.preventDefault();
        openPicker();
      }
    });

    // Upload: file picker
    els.fileInput.addEventListener("change", function () {
      var file = els.fileInput.files && els.fileInput.files[0];
      if (file) handleFile(file);
    });

    // Upload: drag & drop (counter avoids flicker over child elements)
    els.dropzone.addEventListener("dragenter", function (event) {
      event.preventDefault();
      event.stopPropagation();
      dragDepth += 1;
      els.dropzone.classList.add("is-dragover");
    });
    els.dropzone.addEventListener("dragover", function (event) {
      event.preventDefault();
      event.stopPropagation();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    });
    els.dropzone.addEventListener("dragleave", function (event) {
      event.preventDefault();
      event.stopPropagation();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) els.dropzone.classList.remove("is-dragover");
    });
    els.dropzone.addEventListener("drop", function (event) {
      event.preventDefault();
      event.stopPropagation();
      dragDepth = 0;
      els.dropzone.classList.remove("is-dragover");
      var files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length > 0) handleFile(files[0]);
    });
    els.dropzone.addEventListener("dragend", function () {
      dragDepth = 0;
      els.dropzone.classList.remove("is-dragover");
    });

    // Stop the browser from navigating away when a file is dropped elsewhere.
    window.addEventListener("dragover", function (event) {
      event.preventDefault();
    });
    window.addEventListener("drop", function (event) {
      event.preventDefault();
    });

    // Preview actions
    els.changeBtn.addEventListener("click", openPicker);
    els.analyzeBtn.addEventListener("click", analyze);
    els.scanAgainBtn.addEventListener("click", resetScanner);
    els.errorClose.addEventListener("click", hideError);

    // Release the in-memory preview when leaving the page
    window.addEventListener("pagehide", function () {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    });
  }

  // -- scroll reveal --------------------------------------------------------
  function initReveal() {
    // Hero elements animate in with CSS on page load, so only the sections
    // further down the page need the scroll-triggered reveal.
    var items = Array.prototype.slice
      .call(document.querySelectorAll(".reveal"))
      .filter(function (item) {
        return !item.closest(".hero");
      });
    if (!items.length) return;

    if (!("IntersectionObserver" in window) || reduceMotion.matches) {
      items.forEach(function (item) {
        item.classList.add("is-visible");
      });
      return;
    }

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -6% 0px" }
    );
    items.forEach(function (item) {
      observer.observe(item);
    });
  }

  // -- boot -----------------------------------------------------------------
  function init() {
    if (els.year) els.year.textContent = String(new Date().getFullYear());
    initReveal();
    bindEvents();
    checkHealth();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
