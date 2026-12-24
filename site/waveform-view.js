// The detailed waveform and its whole-file overview: drawing, seeking, playback, zoom and pan.

import { clamp, formatDuration } from "./format.js";
import { elements, isCurrentAnalysis, state } from "./inspector-state.js";
import { WAVEFORM_VIEWPORT_EVENT, prepareSizedCanvas } from "./page-support.js";

// Zoomable waveform (#140): pure viewport math and the min/max peak pyramid, built in a worker.
const WAVEFORM_VIEWPORT_MODULE_URL = "./waveform-viewport.js";
const WAVEFORM_PEAKS_MODULE_URL = "./waveform-peaks.js";
const WAVEFORM_PEAKS_WORKER_URL = "./waveform-peaks-worker.js";
const WAVEFORM_BUTTON_ZOOM_FACTOR = 2;
// One mouse-wheel notch (120 px) zooms by 1.25×; trackpad and pinch deltas scale continuously.
const WAVEFORM_WHEEL_ZOOM_PER_PIXEL = Math.log(1.25) / 120;
const WAVEFORM_MAX_WHEEL_FACTOR = 4;
const WAVEFORM_DRAG_THRESHOLD_PX = 4;
// Frames per chunk streamed to the peak worker (2 MiB per channel); a multiple of the peak bucket.
const WAVEFORM_PEAK_CHUNK_FRAMES = 1 << 19;
// While playing, a playhead that leaves the zoomed window pages the view to keep it in sight.
const WAVEFORM_FOLLOW_LEAD = 0.1;

export function wireWaveformInteraction() {
  elements.waveform.addEventListener("pointerdown", startWaveformGesture);
  elements.waveform.addEventListener("pointerup", endWaveformGesture);
  elements.waveform.addEventListener("pointercancel", endWaveformGesture);

  elements.waveform.addEventListener("pointermove", (event) => {
    if (!state.audioBuffer) return;
    if (moveWaveformGesture(event)) return;
    state.waveformHoverTime = canvasTimeFromEvent(event, elements.waveform, state.audioBuffer.duration);
    updateWaveformReadout(state.waveformHoverTime);
    drawWaveform(elements.waveform, state.audioBuffer);
  });

  elements.waveform.addEventListener("pointerleave", () => {
    state.waveformHoverTime = null;
    updateWaveformReadout(elements.audioPlayer.currentTime || 0, true);
    if (state.audioBuffer) drawWaveform(elements.waveform, state.audioBuffer);
  });

  elements.waveform.addEventListener("click", (event) => {
    if (!state.audioBuffer) return;
    // A drag or pinch pans/zooms the view; only a click without movement seeks.
    if (state.suppressWaveformClick) {
      state.suppressWaveformClick = false;
      return;
    }
    const time = canvasTimeFromEvent(event, elements.waveform, state.audioBuffer.duration);
    seekAudioToTime(time);
  });

  elements.waveform.addEventListener("keydown", (event) => {
    if (!state.audioBuffer) return;
    const current = Number(elements.audioPlayer.currentTime) || 0;
    const step = event.shiftKey ? 5 : 1;
    let next = null;
    if (event.key === "ArrowLeft") next = current - step;
    if (event.key === "ArrowRight") next = current + step;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = state.audioBuffer.duration;
    if ((event.key === "+" || event.key === "=") && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      zoomWaveformAroundPlayhead(WAVEFORM_BUTTON_ZOOM_FACTOR);
      return;
    }
    if ((event.key === "-" || event.key === "_") && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      zoomWaveformAroundPlayhead(1 / WAVEFORM_BUTTON_ZOOM_FACTOR);
      return;
    }
    if (next === null) return;
    event.preventDefault();
    seekAudioToTime(next);
    revealWaveformTime(Number(elements.audioPlayer.currentTime) || 0);
  });

  elements.waveform.addEventListener("focus", () => {
    updateWaveformReadout(elements.audioPlayer.currentTime || 0);
  });

  elements.audioPlayer.addEventListener("timeupdate", () => {
    updateWaveformAria();
    updateWaveformReadout(elements.audioPlayer.currentTime || 0, state.waveformHoverTime === null);
    if (state.audioBuffer) drawWaveform(elements.waveform, state.audioBuffer);
  });

  elements.audioPlayer.addEventListener("play", startPlaybackAnimation);
  elements.audioPlayer.addEventListener("pause", stopPlaybackAnimation);
  elements.audioPlayer.addEventListener("ended", stopPlaybackAnimation);
}

export function drawWaveform(canvas, buffer) {
  const { context, width, height } = prepareWaveformCanvas(canvas);
  const view = currentWaveformView(buffer);
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#111a1f";
  context.fillRect(0, 0, width, height);
  context.strokeStyle = "#2dd4bf";
  context.lineWidth = 1;
  const mid = height / 2;
  strokeWaveformColumns(context, waveformColumns(buffer, view, width), mid, height * 0.43);

  context.strokeStyle = "rgba(255,255,255,0.18)";
  context.beginPath();
  context.moveTo(0, mid + 0.5);
  context.lineTo(width, mid + 0.5);
  context.stroke();

  drawWaveformCursor(context, width, height, view, Number(elements.audioPlayer.currentTime) || 0, "rgba(255,255,255,0.9)");
  if (state.waveformHoverTime !== null) {
    drawWaveformCursor(context, width, height, view, state.waveformHoverTime, "rgba(251,191,36,0.9)");
  }
}

// The persistent whole-file overview: same peaks, always the complete file, no moving parts on the
// canvas (the playhead and the visible-window indicator are DOM elements above it).
export function drawWaveformOverview() {
  const buffer = state.audioBuffer;
  const canvas = elements.waveformOverviewCanvas;
  if (!buffer || !canvas?.getContext) return;
  const { context, width, height } = prepareSizedCanvas(canvas, 1, 1);
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#111a1f";
  context.fillRect(0, 0, width, height);
  context.strokeStyle = "rgba(45,212,191,0.8)";
  context.lineWidth = 1;
  strokeWaveformColumns(context, waveformColumns(buffer, { startSeconds: 0, endSeconds: buffer.duration }, width), height / 2, height * 0.45);
}

function strokeWaveformColumns(context, columns, mid, amplitude) {
  context.beginPath();
  for (let x = 0; x < columns.min.length; x += 1) {
    context.moveTo(x + 0.5, mid - columns.max[x] * amplitude);
    context.lineTo(x + 0.5, mid - columns.min[x] * amplitude);
  }
  context.stroke();
}

// One min/max pair per pixel column of the view: from the peak pyramid once the worker delivered
// it, otherwise from a bounded sparse scan (at most 64 frames per column) of the decoded PCM.
function waveformColumns(buffer, view, width) {
  const peaks = state.waveformPeaks;
  if (peaks?.buffer === buffer && state.waveformKit) {
    return state.waveformKit.peaks.viewportPeaks(peaks.pyramid, view.startSeconds, view.endSeconds, width);
  }
  const min = new Float32Array(width);
  const max = new Float32Array(width);
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) => buffer.getChannelData(index));
  const startFrame = Math.max(0, Math.floor(view.startSeconds * buffer.sampleRate));
  const frameCount = Math.max(1, Math.min(buffer.length - startFrame, Math.round((view.endSeconds - view.startSeconds) * buffer.sampleRate)));
  for (let x = 0; x < width; x += 1) {
    // Proportional column boundaries, so the last column ends at the view's final frame.
    const start = Math.min(buffer.length - 1, startFrame + Math.floor((x * frameCount) / width));
    const end = Math.min(buffer.length, Math.max(start + 1, startFrame + Math.floor(((x + 1) * frameCount) / width)));
    let low = 1;
    let high = -1;
    const sampleStride = Math.max(1, Math.floor((end - start) / 64));
    for (let frame = start; frame < end; frame += sampleStride) {
      let sample = 0;
      for (const channel of channels) sample += channel[frame] ?? 0;
      sample /= channels.length;
      low = Math.min(low, sample);
      high = Math.max(high, sample);
    }
    min[x] = low;
    max[x] = high;
  }
  return { min, max };
}

function drawWaveformCursor(context, width, height, view, time, color) {
  const span = view.endSeconds - view.startSeconds;
  if (!Number.isFinite(span) || span <= 0 || time < view.startSeconds || time > view.endSeconds) return;
  const x = Math.round(clamp(waveformTimeToX(view, time, width), 0, width)) + 0.5;
  context.strokeStyle = color;
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(x, 0);
  context.lineTo(x, height);
  context.stroke();
}

function prepareWaveformCanvas(canvas) {
  return prepareSizedCanvas(canvas, 320, 140);
}

function canvasTimeFromEvent(event, canvas, duration) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, rect.width);
  const x = clamp((Number(event.clientX) || 0) - (rect.left || 0), 0, width);
  const view = state.waveformKit && state.waveformViewport;
  const time = view ? state.waveformKit.viewport.xToTime(view, x, width) : (x / width) * duration;
  return clamp(time, 0, duration);
}

function waveformSampleAtTime(buffer, time) {
  if (!buffer?.length || !buffer.numberOfChannels) return null;
  const frame = clamp(Math.round(time * buffer.sampleRate), 0, buffer.length - 1);
  let sum = 0;
  for (let channel = 0; channel < buffer.numberOfChannels; channel += 1) {
    sum += buffer.getChannelData(channel)[frame] ?? 0;
  }
  return sum / buffer.numberOfChannels;
}

function seekAudioToTime(time) {
  if (!state.audioBuffer) return;
  const next = clamp(time, 0, state.audioBuffer.duration);
  elements.audioPlayer.currentTime = next;
  updateWaveformAria();
  updateWaveformReadout(next);
  drawWaveform(elements.waveform, state.audioBuffer);
}

export function updateWaveformAria() {
  const duration = state.audioBuffer?.duration ?? 0;
  const current = clamp(Number(elements.audioPlayer.currentTime) || 0, 0, duration || 0);
  if (elements.waveformOverviewPlayhead?.style) {
    elements.waveformOverviewPlayhead.style.left = `${duration > 0 ? (current / duration) * 100 : 0}%`;
  }
  elements.waveform.setAttribute("aria-valuemax", String(duration));
  elements.waveform.setAttribute("aria-valuenow", String(current));
  elements.waveform.setAttribute("aria-valuetext", `${formatDuration(current)} of ${formatDuration(duration)}`);
}

export function updateWaveformReadout(time, playbackOnly = false) {
  if (!state.audioBuffer) {
    elements.waveformReadout.textContent = "Click the waveform or use arrow keys to seek.";
    return;
  }
  const sample = waveformSampleAtTime(state.audioBuffer, time);
  const prefix = playbackOnly ? "Playback" : state.waveformHoverTime !== null ? "Pointer" : "Position";
  const amplitude = sample === null ? "—" : `${sample >= 0 ? "+" : ""}${sample.toFixed(3)}`;
  elements.waveformReadout.textContent = `${prefix}: ${formatDuration(time)} · sample amplitude ${amplitude}`;
}

function startPlaybackAnimation() {
  stopPlaybackAnimation();
  const tick = () => {
    if (!state.audioBuffer || elements.audioPlayer.paused) {
      state.playbackAnimationFrame = null;
      return;
    }
    updateWaveformAria();
    if (state.waveformHoverTime === null) updateWaveformReadout(elements.audioPlayer.currentTime || 0, true);
    followPlayback(Number(elements.audioPlayer.currentTime) || 0);
    drawWaveform(elements.waveform, state.audioBuffer);
    state.playbackAnimationFrame = requestAnimationFrame(tick);
  };
  state.playbackAnimationFrame = requestAnimationFrame(tick);
}

export function stopPlaybackAnimation() {
  if (state.playbackAnimationFrame !== null && typeof cancelAnimationFrame === "function") {
    cancelAnimationFrame(state.playbackAnimationFrame);
  }
  state.playbackAnimationFrame = null;
  if (state.audioBuffer) drawWaveform(elements.waveform, state.audioBuffer);
}

export async function loadWaveformKit() {
  try {
    const [viewport, peaks] = await Promise.all([import(WAVEFORM_VIEWPORT_MODULE_URL), import(WAVEFORM_PEAKS_MODULE_URL)]);
    return { viewport, peaks };
  } catch {
    // Without the modules the waveform stays a whole-file view drawn from a bounded scan.
    return null;
  }
}

// The peak pyramid is O(n) over the file, so it is built in a worker that receives the PCM in
// bounded chunks (one in flight), or in deferred chunks on the UI thread when a worker is unavailable
// or fails. Until it arrives the waveform is drawn from the bounded sparse scan.
export function startWaveformPeaks(generation, buffer) {
  cancelWaveformPeaks();
  const kit = state.waveformKit;
  if (!kit) return;
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) => buffer.getChannelData(index));
  const accept = (summary) => {
    if (!isCurrentAnalysis(generation) || state.audioBuffer !== buffer) return;
    state.waveformPeaks = { buffer, pyramid: kit.peaks.peakPyramidFromLevels(summary, channels) };
    drawWaveform(elements.waveform, buffer);
    drawWaveformOverview();
  };
  const fallback = () => buildWaveformPeaksDeferred(generation, buffer, channels, accept);

  if (typeof Worker !== "function") {
    fallback();
    return;
  }
  let worker;
  try {
    worker = new Worker(WAVEFORM_PEAKS_WORKER_URL, { type: "module" });
  } catch {
    // For example a content security policy that rejects module workers.
    fallback();
    return;
  }
  state.waveformPeaksWorker = worker;
  const current = () => state.waveformPeaksWorker === worker;
  const finish = () => {
    worker.terminate();
    if (current()) state.waveformPeaksWorker = null;
  };
  const fail = () => {
    const wasCurrent = current();
    finish();
    if (wasCurrent) fallback();
  };
  let offset = 0;
  const sendNext = () => {
    if (offset >= buffer.length) {
      worker.postMessage({ type: "finish" });
      return;
    }
    const end = Math.min(buffer.length, offset + WAVEFORM_PEAK_CHUNK_FRAMES);
    const chunk = channels.map((channel) => channel.slice(offset, end));
    offset = end;
    worker.postMessage({ type: "chunk", channels: chunk }, chunk.map((channel) => channel.buffer));
  };
  worker.addEventListener("message", (event) => {
    if (!current()) return;
    const message = event.data ?? {};
    if (message.type === "ack") {
      try {
        sendNext();
      } catch {
        fail();
      }
      return;
    }
    if (message.type !== "done") return;
    if (message.ok) {
      finish();
      accept(message.summary);
    } else fail();
  });
  worker.addEventListener("error", fail);
  try {
    worker.postMessage({ type: "start", channelCount: channels.length, length: buffer.length, sampleRate: buffer.sampleRate });
    sendNext();
  } catch {
    fail();
  }
}

// UI-thread fallback: one bounded chunk per task, abandoned when a newer analysis or a reset
// supersedes it.
function buildWaveformPeaksDeferred(generation, buffer, channels, accept) {
  const builder = state.waveformKit.peaks.createPeakBuilder(channels.length, buffer.length, buffer.sampleRate);
  let offset = 0;
  const step = () => {
    if (!isCurrentAnalysis(generation) || state.audioBuffer !== buffer) return;
    const end = Math.min(buffer.length, offset + WAVEFORM_PEAK_CHUNK_FRAMES);
    builder.append(channels.map((channel) => channel.subarray(offset, end)));
    offset = end;
    if (offset < buffer.length) setTimeout(step, 0);
    else accept(builder.finish());
  };
  setTimeout(step, 0);
}

export function cancelWaveformPeaks() {
  state.waveformPeaksWorker?.terminate();
  state.waveformPeaksWorker = null;
}

function currentWaveformView(buffer) {
  return state.waveformViewport ?? { startSeconds: 0, endSeconds: buffer.duration };
}

function waveformTimeToX(view, time, width) {
  return state.waveformKit
    ? state.waveformKit.viewport.timeToX(view, time, width)
    : ((time - view.startSeconds) / (view.endSeconds - view.startSeconds)) * width;
}

function waveformZoomAvailable() {
  return Boolean(state.audioBuffer && state.waveformKit && state.waveformViewport);
}

// Single entry point for every view change: redraws the canvas, moves the overview indicator and
// tells the overlays (beats, sections, HUD) about the new window.
export function setWaveformViewport(viewport) {
  state.waveformViewport = viewport;
  updateWaveformZoomUi();
  const duration = state.audioBuffer?.duration ?? 0;
  if (typeof CustomEvent === "function" && elements.waveform.dispatchEvent) {
    const detail = viewport ? { ...viewport, durationSeconds: duration } : null;
    elements.waveform.dispatchEvent(new CustomEvent(WAVEFORM_VIEWPORT_EVENT, { detail }));
  }
  if (viewport && state.audioBuffer) drawWaveform(elements.waveform, state.audioBuffer);
}

function updateWaveformZoomUi() {
  const kit = state.waveformKit;
  const viewport = state.waveformViewport;
  const duration = state.audioBuffer?.duration ?? 0;
  const ready = Boolean(kit && viewport && duration > 0);
  const whole = !ready || kit.viewport.isWholeFile(viewport, duration);
  elements.waveformZoomIn.setAttribute("aria-disabled", String(!ready || !kit.viewport.canZoomIn(viewport, duration)));
  elements.waveformZoomOut.setAttribute("aria-disabled", String(whole));

  const indicator = elements.waveformOverviewWindow;
  if (!ready || whole) {
    elements.waveformViewRange.textContent = ready ? `Showing the whole file (${formatDuration(duration)})` : "Showing the whole file";
    indicator.setAttribute("aria-label", "Visible window: the whole file");
    if (indicator.style) {
      indicator.style.left = "0%";
      indicator.style.width = "100%";
    }
    return;
  }
  const range = `${formatDuration(viewport.startSeconds)} to ${formatDuration(viewport.endSeconds)}`;
  const span = viewport.endSeconds - viewport.startSeconds;
  elements.waveformViewRange.textContent = `Showing ${range} (${formatSpan(span)}) of ${formatDuration(duration)}`;
  indicator.setAttribute("aria-label", `Visible window: ${range} of ${formatDuration(duration)}`);
  if (indicator.style) {
    // A very narrow window keeps a minimum visible width, centred on the window.
    const widthCss = `max(${(span / duration) * 100}%, 6px)`;
    const centre = ((viewport.startSeconds + span / 2) / duration) * 100;
    indicator.style.width = widthCss;
    indicator.style.left = `calc(${centre}% - ${widthCss} / 2)`;
  }
}

function formatSpan(seconds) {
  return seconds >= 10 ? `${seconds.toFixed(0)} s` : `${seconds.toFixed(seconds >= 1 ? 1 : 2)} s`;
}

function zoomWaveform(factor, anchorSeconds) {
  if (!waveformZoomAvailable()) return;
  const { viewport } = state.waveformKit;
  setWaveformViewport(viewport.zoomViewport(state.waveformViewport, factor, anchorSeconds, state.audioBuffer.duration));
}

// Button and keyboard zoom keep the playhead at its screen position (or the window's centre when the
// playhead is out of view).
function zoomWaveformAroundPlayhead(factor) {
  if (!waveformZoomAvailable()) return;
  const view = state.waveformViewport;
  const playhead = Number(elements.audioPlayer.currentTime) || 0;
  const inView = playhead >= view.startSeconds && playhead <= view.endSeconds;
  zoomWaveform(factor, inView ? playhead : (view.startSeconds + view.endSeconds) / 2);
}

function panWaveform(deltaSeconds, from = state.waveformViewport) {
  if (!waveformZoomAvailable()) return;
  setWaveformViewport(state.waveformKit.viewport.panViewport(from, deltaSeconds, state.audioBuffer.duration));
}

// Brings a time that left the zoomed window back into view (keyboard seeks).
function revealWaveformTime(time) {
  if (!waveformZoomAvailable()) return;
  const view = state.waveformViewport;
  if (time >= view.startSeconds && time <= view.endSeconds) return;
  const span = view.endSeconds - view.startSeconds;
  panWaveform(time - span / 2 - view.startSeconds);
}

function followPlayback(time) {
  if (!waveformZoomAvailable() || state.waveformGesture || state.overviewGesture) return;
  const view = state.waveformViewport;
  if (time >= view.startSeconds && time <= view.endSeconds) return;
  const span = view.endSeconds - view.startSeconds;
  panWaveform(time - span * WAVEFORM_FOLLOW_LEAD - view.startSeconds);
}

export function wireWaveformZoom() {
  elements.waveformZoomIn.addEventListener("click", () => {
    if (elements.waveformZoomIn.getAttribute("aria-disabled") !== "true") zoomWaveformAroundPlayhead(WAVEFORM_BUTTON_ZOOM_FACTOR);
  });
  elements.waveformZoomOut.addEventListener("click", () => {
    if (elements.waveformZoomOut.getAttribute("aria-disabled") !== "true") zoomWaveformAroundPlayhead(1 / WAVEFORM_BUTTON_ZOOM_FACTOR);
  });

  // Wheel and trackpad: vertical scroll and pinch (Chromium reports it as Ctrl+wheel) zoom around the
  // pointer; horizontal scroll or Shift+wheel pans. The page neither scrolls nor zooms meanwhile.
  elements.waveform.addEventListener(
    "wheel",
    (event) => {
      if (!waveformZoomAvailable()) return;
      event.preventDefault();
      const rect = elements.waveform.getBoundingClientRect();
      const width = Math.max(1, rect.width);
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height || 220 : 1;
      const deltaX = (Number(event.deltaX) || 0) * unit;
      const deltaY = (Number(event.deltaY) || 0) * unit;
      const view = state.waveformViewport;
      const span = view.endSeconds - view.startSeconds;
      if (!event.ctrlKey && (event.shiftKey || Math.abs(deltaX) > Math.abs(deltaY))) {
        panWaveform(((event.shiftKey && !deltaX ? deltaY : deltaX) / width) * span);
        return;
      }
      const factor = clamp(Math.exp(-deltaY * WAVEFORM_WHEEL_ZOOM_PER_PIXEL), 1 / WAVEFORM_MAX_WHEEL_FACTOR, WAVEFORM_MAX_WHEEL_FACTOR);
      const x = clamp((Number(event.clientX) || 0) - rect.left, 0, width);
      zoomWaveform(factor, state.waveformKit.viewport.xToTime(view, x, width));
    },
    { passive: false },
  );

  // The overview always shows the whole file: pressing or dragging on it centres the view there.
  const overview = elements.waveformOverview;
  const centreViewAt = (event) => {
    if (!waveformZoomAvailable()) return;
    const rect = overview.getBoundingClientRect();
    const time = (clamp((Number(event.clientX) || 0) - rect.left, 0, rect.width) / Math.max(1, rect.width)) * state.audioBuffer.duration;
    const view = state.waveformViewport;
    panWaveform(time - (view.startSeconds + view.endSeconds) / 2);
  };
  overview.addEventListener("pointerdown", (event) => {
    if (!waveformZoomAvailable() || (event.pointerType === "mouse" && event.button !== 0)) return;
    state.overviewGesture = { pointerId: event.pointerId };
    overview.setPointerCapture?.(event.pointerId);
    centreViewAt(event);
  });
  overview.addEventListener("pointermove", (event) => {
    if (state.overviewGesture?.pointerId === event.pointerId) centreViewAt(event);
  });
  for (const type of ["pointerup", "pointercancel"]) {
    overview.addEventListener(type, (event) => {
      if (state.overviewGesture?.pointerId === event.pointerId) state.overviewGesture = null;
    });
  }

  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => drawWaveformOverview()).observe(overview);
  }
}

// Pointer gestures on the detailed waveform: one pointer drags to pan (past a small threshold, so a
// plain click still seeks); two touch pointers pinch to zoom around the point between the fingers.
function startWaveformGesture(event) {
  state.suppressWaveformClick = false;
  if (!waveformZoomAvailable() || (event.pointerType === "mouse" && event.button !== 0)) return;
  state.waveformPointers.set(event.pointerId, { x: Number(event.clientX) || 0 });
  elements.waveform.setPointerCapture?.(event.pointerId);
  if (state.waveformPointers.size === 2) {
    const [first, second] = Array.from(state.waveformPointers.values());
    const rect = elements.waveform.getBoundingClientRect();
    const midX = (first.x + second.x) / 2;
    state.waveformGesture = {
      kind: "pinch",
      distance: Math.max(1, Math.abs(first.x - second.x)),
      midX,
      viewport: state.waveformViewport,
      anchor: state.waveformKit.viewport.xToTime(state.waveformViewport, midX - rect.left, Math.max(1, rect.width)),
    };
  } else if (state.waveformPointers.size === 1) {
    state.waveformGesture = { kind: "drag", pointerId: event.pointerId, originX: Number(event.clientX) || 0, viewport: state.waveformViewport, moved: false };
  }
}

// Returns true when the event belonged to an active pan or pinch.
function moveWaveformGesture(event) {
  const pointer = state.waveformPointers.get(event.pointerId);
  const gesture = state.waveformGesture;
  if (!pointer || !gesture || !waveformZoomAvailable()) return false;
  pointer.x = Number(event.clientX) || 0;
  const rect = elements.waveform.getBoundingClientRect();
  const width = Math.max(1, rect.width);
  const { viewport } = state.waveformKit;
  const duration = state.audioBuffer.duration;

  if (gesture.kind === "pinch") {
    if (state.waveformPointers.size < 2) return true;
    const [first, second] = Array.from(state.waveformPointers.values());
    const distance = Math.max(1, Math.abs(first.x - second.x));
    const midX = (first.x + second.x) / 2;
    const zoomed = viewport.zoomViewport(gesture.viewport, distance / gesture.distance, gesture.anchor, duration);
    const span = zoomed.endSeconds - zoomed.startSeconds;
    setWaveformViewport(viewport.panViewport(zoomed, ((gesture.midX - midX) / width) * span, duration));
    return true;
  }

  if (gesture.kind !== "drag" || gesture.pointerId !== event.pointerId) return gesture.kind !== "drag";
  const deltaX = pointer.x - gesture.originX;
  if (!gesture.moved && Math.abs(deltaX) < WAVEFORM_DRAG_THRESHOLD_PX) return false;
  if (!gesture.moved) {
    gesture.moved = true;
    elements.waveform.classList.add("is-panning");
  }
  const span = gesture.viewport.endSeconds - gesture.viewport.startSeconds;
  panWaveform((-deltaX / width) * span, gesture.viewport);
  return true;
}

function endWaveformGesture(event) {
  if (!state.waveformPointers.delete(event.pointerId)) return;
  const gesture = state.waveformGesture;
  if (gesture && event.type === "pointerup" && (gesture.kind === "pinch" || gesture.moved)) state.suppressWaveformClick = true;
  if (gesture?.kind === "pinch") {
    // The remaining finger does not turn into a drag; the gesture ends when all are lifted.
    state.waveformGesture = state.waveformPointers.size ? { kind: "pinch-ended" } : null;
  } else if (!state.waveformPointers.size) {
    state.waveformGesture = null;
  }
  if (!state.waveformGesture) elements.waveform.classList.remove("is-panning");
}
