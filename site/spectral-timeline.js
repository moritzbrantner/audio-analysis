// The spectral timeline chart and its frame-by-frame readout.

import { clamp, finiteNumber, formatDuration, formatHz } from "./format.js";
import { elements, state } from "./inspector-state.js";

export function wireSpectralInteraction() {
  elements.spectralTimeline.addEventListener("pointermove", (event) => {
    const frames = spectralFrames();
    if (!frames.length) return;
    const index = spectralFrameIndexFromPosition(
      event.clientX,
      elements.spectralTimeline.getBoundingClientRect(),
      frames.length,
    );
    selectSpectralFrame(index);
  });

  elements.spectralTimeline.addEventListener("pointerleave", () => {
    if (!spectralFrames().length) return;
    state.spectralFrameIndex = null;
    elements.spectralReadout.textContent = "Hover or focus the chart to inspect spectral frames.";
    drawSpectralTimeline(elements.spectralTimeline, state.report?.spectrogram);
  });

  elements.spectralTimeline.addEventListener("focus", () => {
    const frames = spectralFrames();
    if (!frames.length) return;
    if (state.spectralFrameIndex === null) {
      selectSpectralFrame(Math.floor((frames.length - 1) / 2));
    }
  });

  elements.spectralTimeline.addEventListener("keydown", (event) => {
    const frames = spectralFrames();
    if (!frames.length) return;
    let index = state.spectralFrameIndex ?? Math.floor((frames.length - 1) / 2);
    if (event.key === "ArrowLeft") index -= 1;
    else if (event.key === "ArrowRight") index += 1;
    else if (event.key === "Home") index = 0;
    else if (event.key === "End") index = frames.length - 1;
    else return;
    event.preventDefault();
    selectSpectralFrame(index);
  });
}

export function drawSpectralTimeline(canvas, spectrogram) {
  const context = prepareCanvas(canvas);
  const width = canvas.width;
  const height = canvas.height;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#111a1f";
  context.fillRect(0, 0, width, height);

  const frames = Array.isArray(spectrogram?.frames) ? spectrogram.frames : [];
  if (!frames.length) {
    context.fillStyle = "#8fa0a8";
    context.font = `${14 * (window.devicePixelRatio || 1)}px system-ui`;
    context.fillText("Spectral frame summary unavailable", 18, 34);
    return;
  }

  const nyquist = Math.max(1, Number(spectrogram.sampleRate ?? 48_000) / 2);
  const dpr = window.devicePixelRatio || 1;
  const padding = 18 * dpr;
  const plotWidth = width - padding * 2;
  const plotHeight = height - padding * 2;

  context.strokeStyle = "rgba(255,255,255,0.12)";
  context.lineWidth = dpr;
  for (let i = 0; i <= 4; i += 1) {
    const y = padding + (plotHeight * i) / 4;
    context.beginPath();
    context.moveTo(padding, y);
    context.lineTo(width - padding, y);
    context.stroke();
  }

  drawFrameSeries(context, frames, "dominantFrequencyHz", nyquist, padding, plotWidth, plotHeight, "#2dd4bf", dpr);
  drawFrameSeries(context, frames, "centroidHz", nyquist, padding, plotWidth, plotHeight, "#fbbf24", dpr);

  if (state.spectralFrameIndex !== null) {
    const index = clamp(state.spectralFrameIndex, 0, frames.length - 1);
    const x = padding + (frames.length === 1 ? plotWidth / 2 : (plotWidth * index) / (frames.length - 1));
    context.strokeStyle = "rgba(255,255,255,0.88)";
    context.lineWidth = dpr;
    context.beginPath();
    context.moveTo(x, padding);
    context.lineTo(x, padding + plotHeight);
    context.stroke();
  }

  context.fillStyle = "#2dd4bf";
  context.font = `${11 * dpr}px system-ui`;
  context.fillText("dominant", padding, 13 * dpr);
  context.fillStyle = "#fbbf24";
  context.fillText("centroid", padding + 68 * dpr, 13 * dpr);
}

function drawFrameSeries(context, frames, key, nyquist, padding, plotWidth, plotHeight, color, dpr) {
  context.strokeStyle = color;
  context.lineWidth = 1.6 * dpr;
  context.beginPath();
  let started = false;
  frames.forEach((frame, index) => {
    const value = finiteNumber(frame?.[key]);
    if (value === null) return;
    const x = padding + (frames.length === 1 ? plotWidth / 2 : (plotWidth * index) / (frames.length - 1));
    const normalized = Math.log10(1 + Math.max(0, value)) / Math.log10(1 + nyquist);
    const y = padding + plotHeight * (1 - normalized);
    if (!started) {
      context.moveTo(x, y);
      started = true;
    } else {
      context.lineTo(x, y);
    }
  });
  if (started) context.stroke();
}

function spectralFrames() {
  return Array.isArray(state.report?.spectrogram?.frames) ? state.report.spectrogram.frames : [];
}

function spectralFrameIndexFromPosition(clientX, rect, frameCount) {
  if (frameCount <= 1) return 0;
  const width = Math.max(1, rect?.width ?? 1);
  const x = clamp((Number(clientX) || 0) - (rect?.left || 0), 0, width);
  return clamp(Math.round((x / width) * (frameCount - 1)), 0, frameCount - 1);
}

function selectSpectralFrame(index) {
  const frames = spectralFrames();
  if (!frames.length) return;
  state.spectralFrameIndex = clamp(index, 0, frames.length - 1);
  const frame = frames[state.spectralFrameIndex];
  elements.spectralReadout.textContent = spectralFrameReadout(frame, state.spectralFrameIndex, frames.length);
  elements.spectralTimeline.setAttribute(
    "aria-label",
    `Spectral frame ${state.spectralFrameIndex + 1} of ${frames.length}. ${elements.spectralReadout.textContent}`,
  );
  drawSpectralTimeline(elements.spectralTimeline, state.report?.spectrogram);
}

function spectralFrameReadout(frame, index, total) {
  const time = finiteNumber(frame?.timestampSeconds ?? frame?.timeSeconds ?? frame?.startSeconds);
  const dominant = finiteNumber(frame?.dominantFrequencyHz);
  const centroid = finiteNumber(frame?.centroidHz);
  const pieces = [`Frame ${index + 1}/${total}`];
  if (time !== null) pieces.push(formatDuration(time));
  if (dominant !== null) pieces.push(`dominant ${formatHz(dominant)}`);
  if (centroid !== null) pieces.push(`centroid ${formatHz(centroid)}`);
  return pieces.join(" · ");
}

function prepareCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(320, Math.floor(rect.width * dpr));
  const height = Math.max(140, Math.floor(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return canvas.getContext("2d");
}
