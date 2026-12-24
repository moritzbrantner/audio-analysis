import { createExampleFile } from "./example-audio.js";
import { buildFindings } from "./findings.js";
import { amplitudeToDb, errorMessage, fileStem } from "./format.js";
import { elements, isCurrentAnalysis, state } from "./inspector-state.js";
import { downloadJson, reducedMotion } from "./page-support.js";
import { renderReport, renderRhythm } from "./report-view.js";
import {
  CLIP_THRESHOLD,
  NEAR_SILENCE_THRESHOLD,
  chooseFftSize,
  monoCenterWindow,
  monoCenterWindowBySeconds,
  resampleLinear,
  scanAudioBuffer,
} from "./signal-statistics.js";
import { drawSpectralTimeline, wireSpectralInteraction } from "./spectral-timeline.js";
import {
  cancelWaveformPeaks,
  drawWaveform,
  drawWaveformOverview,
  loadWaveformKit,
  setWaveformViewport,
  startWaveformPeaks,
  stopPlaybackAnimation,
  wireWaveformInteraction,
  wireWaveformZoom,
} from "./waveform-view.js";
import { WHOLE_TRACK_MAX_SECONDS } from "./whole-track-analysis.js";

const MAX_SURFACE_SAMPLES = 192_000;
const REPRESENTATIVE_SAMPLES = 131_072;
const RHYTHM_SECONDS = 20;
const RHYTHM_RATE = 16_000;
const RHYTHM_FFT_SIZE = 1024;
const RHYTHM_HOP_SIZE = 128;
const WHOLE_TRACK_WORKER_URL = "./whole-track-worker.js";
const WHOLE_TRACK_MODULE_URL = "./whole-track-analysis.js";

const analyzerDefinitions = {
  core: {
    label: "audio-analysis-core",
    module: "./wasm/audio-analysis-core/index.js",
  },
  fourier: {
    label: "audio-analysis-fourier",
    module: "./wasm/audio-analysis-fourier/index.js",
  },
  pitch: {
    label: "audio-analysis-pitch",
    module: "./wasm/audio-analysis-pitch/index.js",
  },
  rhythm: {
    label: "audio-analysis-rhythm",
    module: "./wasm/audio-analysis-rhythm/index.js",
  },
};

const exampleButtons = Array.from(document.querySelectorAll("[data-example]"));
const reportNavLinks = Array.from(document.querySelectorAll(".report-nav a"));

wireUi();
const backendInitialization = initializeBackendBoundary();

function wireUi() {
  elements.chooseFile.addEventListener("click", () => {
    if (!state.analyzing) elements.fileInput.click();
  });

  elements.fileInput.addEventListener("change", () => {
    const file = elements.fileInput.files?.[0];
    if (file && !state.analyzing) void analyzeFile(file);
  });

  wireDropZone();

  for (const button of exampleButtons) {
    button.addEventListener("click", async () => {
      if (state.analyzing) return;
      clearError();
      const kind = button.getAttribute("data-example");
      const name = button.getAttribute("data-example-name") ?? "Example audio";
      if (!kind) return;
      try {
        const file = createExampleFile(kind, name);
        await analyzeFile(file);
      } catch (error) {
        showError(`Could not create the example: ${errorMessage(error)}`);
      }
    });
  }

  elements.exportJson.addEventListener("click", exportReport);
  elements.chooseAnother.addEventListener("click", resetInspector);

  wireWaveformInteraction();
  wireWaveformZoom();
  wireSpectralInteraction();
  wireReportNavigation();

  window.addEventListener("resize", () => {
    if (!state.audioBuffer || !state.report) return;
    drawWaveform(elements.waveform, state.audioBuffer);
    drawWaveformOverview();
    drawSpectralTimeline(elements.spectralTimeline, state.report.spectrogram);
  });
}

function wireDropZone() {
  for (const eventName of ["dragenter", "dragover"]) {
    elements.dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      if (!state.analyzing) elements.dropZone.classList.add("is-dragging");
    });
  }

  for (const eventName of ["dragleave", "drop"]) {
    elements.dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      elements.dropZone.classList.remove("is-dragging");
    });
  }

  elements.dropZone.addEventListener("drop", (event) => {
    if (state.analyzing) return;
    const file = event.dataTransfer?.files?.[0];
    if (file) void analyzeFile(file);
  });
}

function wireReportNavigation() {
  for (const link of reportNavLinks) {
    link.addEventListener("click", () => {
      if (link.getAttribute("href") === "#technical") {
        elements.technical.open = true;
      }
    });
  }
}

async function analyzeFile(file) {
  const generation = ++state.analysisGeneration;
  cancelWholeTrackAnalysis();
  cancelWaveformPeaks();
  setAnalyzing(true);
  clearError();
  setProgressStage("decode");
  setLoading(true, "Decoding audio…", "Your browser is decoding the selected file locally.");
  elements.report.hidden = true;

  try {
    const arrayBuffer = await file.arrayBuffer();
    if (!isCurrentAnalysis(generation)) return;

    const context = new AudioContext();
    let decoded;
    try {
      decoded = await context.decodeAudioData(arrayBuffer.slice(0));
    } finally {
      await context.close();
    }

    if (!isCurrentAnalysis(generation)) return;
    if (!decoded.length || !decoded.numberOfChannels) {
      throw new Error("The decoded audio buffer is empty.");
    }

    state.audioBuffer = decoded;
    state.waveformHoverTime = null;
    state.spectralFrameIndex = null;
    state.waveformViewport = null;
    state.waveformPeaks = null;
    replacePlayerSource(file);

    state.waveformKit ??= await loadWaveformKit();
    if (!isCurrentAnalysis(generation)) return;
    startWaveformPeaks(generation, decoded);

    setProgressStage("analyze");
    setLoading(true, "Analyzing the signal…", "Computing levels, spectrum, pitch, key, and rhythm with Rust/WASM.");
    const statistics = scanAudioBuffer(decoded);

    const analyzers = state.analyzers ?? (await loadAnalyzers());
    if (!isCurrentAnalysis(generation)) return;
    state.analyzers = analyzers;

    const representative = monoCenterWindow(decoded, REPRESENTATIVE_SAMPLES);
    const rhythmWindow = monoCenterWindowBySeconds(decoded, RHYTHM_SECONDS);
    const rhythmRate = Math.min(decoded.sampleRate, RHYTHM_RATE);
    const rhythmSamples = resampleLinear(rhythmWindow.samples, decoded.sampleRate, rhythmRate);
    const fftSize = chooseFftSize(representative.samples.length);

    const [coreResult, spectrumResult, spectrogramResult, featuresResult, pitchResult, keyResult, rhythmResult] =
      await Promise.all([
        safeRun(analyzers.core, "audio.levels", {
          samples: representative.samples,
          sampleRate: decoded.sampleRate,
          channels: 1,
          previewSamples: 64,
        }),
        safeRun(analyzers.fourier, "audio.fourier.spectrum", {
          samples: representative.samples,
          sampleRate: decoded.sampleRate,
          fftSize,
          maxBins: 64,
        }),
        safeRun(analyzers.fourier, "audio.fourier.spectrogram", {
          samples: representative.samples,
          sampleRate: decoded.sampleRate,
          fftSize,
          hopSize: Math.max(128, fftSize / 4),
          maxFrames: 16,
        }),
        safeRun(analyzers.fourier, "audio.fourier.features", {
          samples: representative.samples,
          sampleRate: decoded.sampleRate,
          fftSize,
          hopSize: Math.max(128, fftSize / 4),
          melBandCount: 24,
        }),
        safeRun(analyzers.pitch, "audio.pitch.estimate", {
          samples: representative.samples,
          sampleRate: decoded.sampleRate,
        }),
        safeRun(analyzers.pitch, "audio.pitch.key", {
          samples: rhythmSamples,
          sampleRate: rhythmRate,
          profile: "ensemble",
        }),
        safeRun(analyzers.rhythm, "audio.rhythm.analyze", {
          samples: rhythmSamples,
          sampleRate: rhythmRate,
          minBpm: 45,
          maxBpm: 220,
          fftSize: RHYTHM_FFT_SIZE,
          hopSize: RHYTHM_HOP_SIZE,
        }),
      ]);

    if (!isCurrentAnalysis(generation)) return;

    setProgressStage("report");
    setLoading(true, "Preparing your report…", "Turning the analyzer output into readable findings and visualizations.");
    await backendInitialization;
    if (!isCurrentAnalysis(generation)) return;

    const packageProvenance = Object.entries(analyzers).map(([id, analyzer]) => ({
      id,
      library: analyzer.surface?.library ?? analyzerDefinitions[id].label,
      version: analyzer.surface?.version ?? "unknown",
      runtime: "client-wasm",
      available: !analyzer.error,
      error: analyzer.error ?? null,
    }));

    const report = buildReport({
      file,
      buffer: decoded,
      statistics,
      representative,
      rhythmWindow: {
        startSample: rhythmWindow.startSample,
        sourceSampleCount: rhythmWindow.samples.length,
        analysisSampleRate: rhythmRate,
        analysisSampleCount: rhythmSamples.length,
      },
      packageProvenance,
      results: {
        core: coreResult,
        spectrum: spectrumResult,
        spectrogram: spectrogramResult,
        features: featuresResult,
        pitch: pitchResult,
        key: keyResult,
        rhythm: rhythmResult,
      },
    });

    if (!isCurrentAnalysis(generation)) return;
    state.report = report;
    renderReport(report, decoded);
    startWholeTrackAnalysis(generation, decoded);
  } catch (error) {
    if (isCurrentAnalysis(generation)) showError(errorMessage(error));
  } finally {
    if (isCurrentAnalysis(generation)) {
      setAnalyzing(false);
      setLoading(false);
    }
  }
}

function startWholeTrackAnalysis(generation, buffer) {
  cancelWholeTrackAnalysis();
  if (buffer.duration > WHOLE_TRACK_MAX_SECONDS + 0.001) {
    applyWholeTrack(generation, {
      status: "skipped",
      error: `Whole-track structure supports files up to ${WHOLE_TRACK_MAX_SECONDS / 60} minutes.`,
    });
    return;
  }

  // Yield once so the fast representative-window report paints first. Mixing, resampling and the
  // Rust analysis all run in the worker; the UI thread only copies the channel PCM for transfer.
  setTimeout(async () => {
    if (!isCurrentAnalysis(generation)) return;
    try {
      const result = await runWholeTrackAnalysis(generation, buffer);
      if (result) applyWholeTrack(generation, { status: "complete", ...result });
    } catch (error) {
      applyWholeTrack(generation, { status: "failed", error: errorMessage(error) });
    }
  }, 0);
}

// Resolves null when the analysis was superseded or cancelled.
async function runWholeTrackAnalysis(generation, buffer) {
  if (typeof Worker !== "function") return runWholeTrackOnMainThread(generation, buffer);
  let worker;
  try {
    worker = new Worker(WHOLE_TRACK_WORKER_URL, { type: "module" });
  } catch {
    // For example a content security policy that rejects module workers.
    return runWholeTrackOnMainThread(generation, buffer);
  }

  // Copies keep the AudioBuffer intact for playback and drawing; the copies are transferred.
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) => buffer.getChannelData(index).slice());
  return new Promise((resolve, reject) => {
    const finish = () => {
      worker.terminate();
      if (state.wholeTrackWorker?.worker === worker) state.wholeTrackWorker = null;
    };
    state.wholeTrackWorker = {
      worker,
      cancel: () => {
        finish();
        resolve(null);
      },
    };
    worker.addEventListener("message", (event) => {
      finish();
      const message = event.data ?? {};
      if (message.ok) {
        resolve({
          runtime: "client-wasm-worker",
          analysisSampleRate: message.analysisSampleRate,
          analyzedDurationSeconds: message.analyzedDurationSeconds,
          song: message.song,
          key: message.key,
        });
      } else reject(new Error(message.error || "Whole-track analysis failed."));
    });
    worker.addEventListener("error", (event) => {
      finish();
      reject(new Error(event.message || "The whole-track analysis worker failed to start."));
    });
    try {
      worker.postMessage(
        { id: generation, channels, sourceSampleRate: buffer.sampleRate },
        channels.map((channel) => channel.buffer),
      );
    } catch {
      finish();
      resolve(runWholeTrackOnMainThread(generation, buffer));
    }
  });
}

// Fallback without a usable worker: same pipeline on the main thread, abandoned between stages if a
// newer analysis or a reset superseded it.
async function runWholeTrackOnMainThread(generation, buffer) {
  const module = await import(WHOLE_TRACK_MODULE_URL);
  if (!isCurrentAnalysis(generation)) return null;
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) => buffer.getChannelData(index));
  const { samples, sampleRate } = module.prepareWholeTrackSamples(channels, buffer.sampleRate);
  if (!isCurrentAnalysis(generation)) return null;
  const result = await module.analyzeWholeTrack(samples, sampleRate);
  if (!isCurrentAnalysis(generation)) return null;
  return { runtime: "client-wasm-main-thread", analysisSampleRate: sampleRate, ...result };
}

function cancelWholeTrackAnalysis() {
  const active = state.wholeTrackWorker;
  state.wholeTrackWorker = null;
  active?.cancel();
}

function applyWholeTrack(generation, update) {
  if (!isCurrentAnalysis(generation) || !state.report) return;
  const previous = state.report.wholeTrack ?? {};
  state.report.wholeTrack = {
    ...previous,
    status: update.status,
    runtime: update.runtime ?? previous.runtime ?? null,
    analysisSampleRate: update.analysisSampleRate ?? previous.analysisSampleRate ?? null,
    analyzedDurationSeconds: update.analyzedDurationSeconds ?? null,
    song: update.song ?? null,
    key: update.key ?? null,
    error: update.error ?? null,
  };
  renderRhythm(state.report);
  elements.rawJson.textContent = JSON.stringify(state.report, null, 2);
}

function setAnalyzing(analyzing) {
  state.analyzing = analyzing;
  elements.fileInput.disabled = analyzing;
  elements.chooseFile.disabled = analyzing;
  elements.dropZone.setAttribute("aria-disabled", String(analyzing));
  elements.inputPanel.setAttribute("aria-busy", String(analyzing));
  for (const button of exampleButtons) button.disabled = analyzing;
}

function setProgressStage(stage) {
  const order = ["decode", "analyze", "report"];
  const activeIndex = order.indexOf(stage);
  const nodes = [elements.progressDecode, elements.progressAnalyze, elements.progressReport];
  nodes.forEach((node, index) => {
    const value = index < activeIndex ? "complete" : index === activeIndex ? "active" : "pending";
    node.setAttribute("data-state", value);
    if (index === activeIndex) node.setAttribute("aria-current", "step");
    else node.removeAttribute("aria-current");
  });
}

async function loadAnalyzers() {
  const entries = await Promise.all(
    Object.entries(analyzerDefinitions).map(async ([id, definition]) => {
      try {
        const module = await import(definition.module);
        await module.init();
        const surface = await module.packageSurface();
        return [id, { ...module, surface, error: null }];
      } catch (error) {
        return [id, { surface: null, runOperation: null, error: errorMessage(error) }];
      }
    }),
  );
  return Object.fromEntries(entries);
}

async function safeRun(analyzer, operation, input) {
  if (!analyzer?.runOperation) {
    return { operation, error: analyzer?.error ?? "WASM analyzer unavailable", value: null };
  }
  try {
    return await analyzer.runOperation({ operation, input });
  } catch (error) {
    return { operation, error: errorMessage(error), value: null };
  }
}

function buildReport({ file, buffer, statistics, representative, rhythmWindow, packageProvenance, results }) {
  const spectralValue = responseValue(results.features);
  const pitchValue = responseValue(results.pitch);
  const keyValue = responseValue(results.key);
  const rhythmValue = responseValue(results.rhythm);
  const findings = buildFindings(statistics, spectralValue, pitchValue, keyValue, rhythmValue);

  return {
    schemaVersion: "audio-analysis-inspector/v1",
    generatedAt: new Date().toISOString(),
    source: {
      name: file.name,
      mediaType: file.type || "unknown",
      byteLength: file.size,
      durationSeconds: buffer.duration,
      sampleRate: buffer.sampleRate,
      channels: buffer.numberOfChannels,
      framesPerChannel: buffer.length,
    },
    runtime: {
      defaultMode: "client-wasm",
      privacy: isGitHubPages()
        ? "Public Pages mode: decoded audio remains in the browser and is not uploaded."
        : "Browser-local analysis remains the default; a configured local backend may expose optional heavier capabilities.",
      backend: state.backend,
      packages: packageProvenance,
    },
    coverage: {
      fileStatistics: statistics.coverage,
      spectralPitchKey: {
        kind: "representative-center-window",
        startSeconds: representative.startSample / buffer.sampleRate,
        durationSeconds: representative.samples.length / buffer.sampleRate,
        sampleRate: buffer.sampleRate,
        sampleCount: representative.samples.length,
        packageSurfaceLimit: MAX_SURFACE_SAMPLES,
        key: {
          kind: "representative-center-window-resampled",
          startSeconds: rhythmWindow.startSample / buffer.sampleRate,
          sourceDurationSeconds: rhythmWindow.sourceSampleCount / buffer.sampleRate,
          analysisSampleRate: rhythmWindow.analysisSampleRate,
          analysisSampleCount: rhythmWindow.analysisSampleCount,
        },
      },
      structure: {
        kind: "whole-file",
        startSeconds: 0,
        durationSeconds: buffer.duration,
        contracts: ["audio-analysis-song/v1", "audio-analysis-key-track"],
        report: "wholeTrack",
      },
      rhythm: {
        kind: "representative-center-window-resampled",
        startSeconds: rhythmWindow.startSample / buffer.sampleRate,
        sourceDurationSeconds: rhythmWindow.sourceSampleCount / buffer.sampleRate,
        analysisSampleRate: rhythmWindow.analysisSampleRate,
        analysisSampleCount: rhythmWindow.analysisSampleCount,
      },
    },
    overview: {
      peak: statistics.peak,
      peakDbfs: amplitudeToDb(statistics.peak),
      rms: statistics.rms,
      rmsDbfs: amplitudeToDb(statistics.rms),
      meanAbsolute: statistics.meanAbsolute,
      dcOffset: statistics.dcOffset,
      crestFactorDb: statistics.rms > 0 ? 20 * Math.log10(statistics.peak / statistics.rms) : null,
    },
    quality: {
      clipThreshold: CLIP_THRESHOLD,
      clippedSampleCount: statistics.clippedSampleCount,
      clippedSamplePercent: statistics.clippedSamplePercent,
      firstClippedTimesSeconds: statistics.firstClippedTimesSeconds,
      nearSilenceThreshold: NEAR_SILENCE_THRESHOLD,
      nearSilentSamplePercent: statistics.nearSilentSamplePercent,
      stereoCorrelation: statistics.stereoCorrelation,
      channelRms: statistics.channelRms,
      stereoBalanceDb: statistics.stereoBalanceDb,
    },
    findings,
    spectrum: responseValue(results.spectrum),
    spectralFeatures: spectralValue,
    spectrogram: responseValue(results.spectrogram),
    pitch: pitchValue,
    musicalKey: keyValue,
    rhythm: rhythmValue,
    wholeTrack: {
      status: buffer.duration > WHOLE_TRACK_MAX_SECONDS + 0.001 ? "skipped" : "pending",
      authority: "rust-wasm",
      runtime: null,
      analysisSampleRate: null,
      analyzedDurationSeconds: null,
      song: null,
      key: null,
      error: null,
    },
    raw: {
      core: results.core,
      fourier: {
        spectrum: results.spectrum,
        spectrogram: results.spectrogram,
        features: results.features,
      },
      pitch: {
        estimate: results.pitch,
        key: results.key,
      },
      rhythm: results.rhythm,
    },
  };
}

async function initializeBackendBoundary() {
  const params = new URLSearchParams(window.location.search);
  const explicit = params.get("backend");
  const localHost = ["localhost", "127.0.0.1"].includes(window.location.hostname);
  const baseUrl = explicit || (localHost ? "http://127.0.0.1:3000" : null);

  if (!baseUrl || isGitHubPages()) {
    state.backend = {
      baseUrl: null,
      available: false,
      automaticUpload: false,
      reason: isGitHubPages() ? "github-pages-browser-only" : "not-configured",
    };
    elements.backendSummary.textContent = isGitHubPages()
      ? "Backend enrichment is off on GitHub Pages."
      : "Browser-local analysis; no backend configured.";
    return;
  }

  const normalized = baseUrl.replace(/\/$/, "");
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 1_800);
  try {
    const response = await fetch(`${normalized}/api/rust/packages/audio-analysis-transcription/api/package`, {
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const surface = await response.json();
    state.backend = {
      baseUrl: normalized,
      available: true,
      automaticUpload: false,
      transcription: {
        library: surface.library ?? "audio-analysis-transcription",
        version: surface.version ?? "unknown",
        operations: Array.isArray(surface.operations) ? surface.operations.map((operation) => operation.id).filter(Boolean) : [],
      },
    };
    elements.backendSummary.textContent = "Local backend discovered; heavier enrichment remains opt-in.";
  } catch (error) {
    state.backend = {
      baseUrl: normalized,
      available: false,
      automaticUpload: false,
      reason: errorMessage(error),
    };
    elements.backendSummary.textContent = "Browser-local analysis; configured backend is unavailable.";
  } finally {
    clearTimeout(timeout);
  }
}

function replacePlayerSource(file) {
  if (state.currentObjectUrl) URL.revokeObjectURL(state.currentObjectUrl);
  state.currentObjectUrl = URL.createObjectURL(file);
  elements.audioPlayer.src = state.currentObjectUrl;
}

function exportReport() {
  if (!state.report) return;
  downloadJson(state.report, `${fileStem(state.report.source.name)}.audio-analysis.json`);
}

function resetInspector() {
  state.analysisGeneration += 1;
  cancelWholeTrackAnalysis();
  cancelWaveformPeaks();
  setAnalyzing(false);
  stopPlaybackAnimation();
  elements.report.hidden = true;
  elements.inputPanel.hidden = false;
  elements.fileInput.value = "";
  state.audioBuffer = null;
  state.report = null;
  state.waveformPeaks = null;
  state.waveformGesture = null;
  state.overviewGesture = null;
  state.waveformPointers.clear();
  setWaveformViewport(null);
  state.waveformHoverTime = null;
  state.spectralFrameIndex = null;
  elements.audioPlayer.pause();
  elements.audioPlayer.removeAttribute("src");
  elements.audioPlayer.load();
  elements.technical.open = false;
  if (state.currentObjectUrl) {
    URL.revokeObjectURL(state.currentObjectUrl);
    state.currentObjectUrl = null;
  }
  elements.waveformReadout.textContent = "Click the waveform or use arrow keys to seek.";
  elements.spectralReadout.textContent = "Hover or focus the chart to inspect spectral frames.";
  elements.inputPanel.scrollIntoView?.({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
  elements.chooseFile.focus?.({ preventScroll: true });
}

function responseValue(response) {
  if (!response || response.error) return null;
  return response.value && typeof response.value === "object" ? response.value : null;
}

function setLoading(visible, title = "Analyzing audio…", detail = "") {
  elements.loadingPanel.hidden = !visible;
  elements.loadingTitle.textContent = title;
  elements.loadingDetail.textContent = detail;
}

function showError(message) {
  setLoading(false);
  setAnalyzing(false);
  elements.inputPanel.hidden = false;
  elements.inputError.hidden = false;
  elements.inputError.textContent = message;
}

function clearError() {
  elements.inputError.hidden = true;
  elements.inputError.textContent = "";
}

function isGitHubPages() {
  return window.location.hostname.endsWith("github.io");
}
