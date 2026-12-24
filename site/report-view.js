// Renders a finished report into the page.

import { tempoFamilyCandidate } from "./findings.js";
import {
  amplitudeToDb,
  finiteNumber,
  formatBytes,
  formatDb,
  formatDuration,
  formatHz,
  formatNumber,
  formatPercent,
} from "./format.js";
import { elements, state } from "./inspector-state.js";
import { reducedMotion } from "./page-support.js";
import { drawSpectralTimeline } from "./spectral-timeline.js";
import {
  drawWaveform,
  drawWaveformOverview,
  setWaveformViewport,
  updateWaveformAria,
  updateWaveformReadout,
} from "./waveform-view.js";

export function renderReport(report, buffer) {
  elements.inputPanel.hidden = true;
  elements.report.hidden = false;
  elements.reportTitle.textContent = report.source.name;

  elements.summaryDuration.textContent = formatDuration(report.source.durationSeconds);
  elements.summaryRate.textContent = `${Math.round(report.source.sampleRate).toLocaleString()} Hz`;
  elements.summaryChannels.textContent = String(report.source.channels);
  elements.summaryPeak.textContent = formatDb(report.overview.peakDbfs);
  elements.summaryRms.textContent = formatDb(report.overview.rmsDbfs);
  elements.summarySize.textContent = formatBytes(report.source.byteLength);

  const statsCoverage = report.coverage.fileStatistics;
  const keyCoverage = report.coverage.spectralPitchKey.key;
  const fileCoverageText =
    statsCoverage.kind === "exact-whole-file"
      ? "Full file · exact scan"
      : `Full file · sampled every ${statsCoverage.frameStride} frames`;
  const spectralCoverageText = `Center ${report.coverage.spectralPitchKey.durationSeconds.toFixed(1)} s · spectrum & pitch; key ${keyCoverage.sourceDurationSeconds.toFixed(1)} s`;
  const rhythmCoverageText = `Center ${report.coverage.rhythm.sourceDurationSeconds.toFixed(1)} s · ${Math.round(report.coverage.rhythm.analysisSampleRate / 1000)} kHz rhythm analysis`;
  elements.statisticsCoverage.textContent = fileCoverageText;
  elements.spectralCoverage.textContent = spectralCoverageText;
  elements.rhythmCoverage.textContent = `Center ${report.coverage.rhythm.sourceDurationSeconds.toFixed(1)} s`;
  elements.coverageFile.textContent = fileCoverageText;
  elements.coverageSpectral.textContent = spectralCoverageText;
  elements.coverageRhythm.textContent = rhythmCoverageText;

  renderFindings(report.findings);
  renderMetricList(elements.levelsMetrics, [
    ["Peak", `${formatNumber(report.overview.peak, 4)} (${formatDb(report.overview.peakDbfs)})`, "Highest absolute sample value observed in the scan."],
    ["RMS", `${formatNumber(report.overview.rms, 4)} (${formatDb(report.overview.rmsDbfs)})`, "Root mean square: a measure of average signal energy."],
    ["Mean absolute", formatNumber(report.overview.meanAbsolute, 4), "Average absolute sample magnitude."],
    ["Crest factor", report.overview.crestFactorDb === null ? "—" : `${report.overview.crestFactorDb.toFixed(2)} dB`, "Difference between peak and RMS level; higher values indicate more transient headroom."],
    ["DC offset", formatNumber(report.overview.dcOffset, 5), "Average signed sample value. Values near zero are usually expected."],
  ]);

  const qualityRows = [
    ["Clipped samples", `${report.quality.clippedSampleCount.toLocaleString()} (${formatPercent(report.quality.clippedSamplePercent)})`, "Samples at or above the configured clipping threshold."],
    ["Near-silent samples", formatPercent(report.quality.nearSilentSamplePercent), "Share of scanned sample values close to zero; this is not a silence-duration detector."],
    ["Channel RMS", report.quality.channelRms.map((value, index) => `Ch ${index + 1}: ${formatDb(amplitudeToDb(value))}`).join(" · "), "Average energy measured independently for each channel."],
  ];
  if (report.quality.stereoCorrelation !== null) {
    qualityRows.push(["Stereo correlation", report.quality.stereoCorrelation.toFixed(3), "Similarity between left and right channels, from −1 to +1."]);
  }
  if (report.quality.stereoBalanceDb !== null) {
    qualityRows.push(["L/R RMS balance", `${report.quality.stereoBalanceDb.toFixed(2)} dB`, "Relative RMS level of the left channel compared with the right channel."]);
  }
  renderMetricList(elements.qualityMetrics, qualityRows);

  renderSpectrum(report);
  renderPitch(report);
  renderRhythm(report);
  renderBackend(report.runtime.backend);
  renderProvenance(report.runtime.packages);

  elements.rawJson.textContent = JSON.stringify(report, null, 2);
  setWaveformViewport(state.waveformKit ? state.waveformKit.viewport.wholeFileViewport(buffer.duration) : null);
  updateWaveformAria();
  updateWaveformReadout(0, true);
  elements.spectralReadout.textContent = "Hover or focus the chart to inspect spectral frames.";

  requestAnimationFrame(() => {
    drawWaveform(elements.waveform, buffer);
    drawWaveformOverview();
    drawSpectralTimeline(elements.spectralTimeline, report.spectrogram);
    elements.reportTitle.focus?.({ preventScroll: true });
    elements.report.scrollIntoView?.({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
  });
}

function renderFindings(findings) {
  elements.findings.replaceChildren();
  if (!findings.length) {
    const empty = document.createElement("p");
    empty.textContent = "The available analyzers did not produce enough evidence for headline findings.";
    elements.findings.append(empty);
    return;
  }

  for (const finding of findings) {
    const article = document.createElement("article");
    article.className = `finding finding-${finding.tone}`;
    const title = document.createElement("strong");
    title.textContent = finding.title;
    const detail = document.createElement("p");
    detail.textContent = finding.detail;
    article.append(title, detail);
    elements.findings.append(article);
  }
}

function renderMetricList(target, rows) {
  target.replaceChildren();
  for (const [label, value, help] of rows) {
    const wrapper = document.createElement("div");
    wrapper.className = "metric-row";
    const term = document.createElement("dt");
    const labelText = document.createElement("span");
    labelText.textContent = label;
    term.append(labelText);
    if (help) term.append(createInfoButton(label, help));
    const definition = document.createElement("dd");
    definition.textContent = value;
    wrapper.append(term, definition);
    target.append(wrapper);
  }
}

function renderSpectrum(report) {
  const spectral = report.spectralFeatures;
  const spectrum = report.spectrum;
  const metrics = [
    ["Dominant", finiteNumber(spectrum?.dominantFrequencyHz) === null ? "—" : formatHz(spectrum.dominantFrequencyHz), "Strongest frequency bin in the analyzed spectrum."],
    ["Centroid", finiteNumber(spectral?.centroidHz) === null ? "—" : formatHz(spectral.centroidHz), "Frequency-weighted center of the spectrum; often associated with brightness."],
    ["Bandwidth", finiteNumber(spectral?.bandwidthHz) === null ? "—" : formatHz(spectral.bandwidthHz), "Spread of spectral energy around the centroid."],
    ["Rolloff", finiteNumber(spectral?.rolloffHz) === null ? "—" : formatHz(spectral.rolloffHz), "Frequency below which most spectral energy is concentrated."],
  ];

  elements.spectrumMetrics.replaceChildren();
  for (const [label, value, help] of metrics) {
    const card = document.createElement("div");
    card.className = "mini-metric";
    const header = document.createElement("div");
    header.className = "mini-metric-header";
    const name = document.createElement("span");
    name.textContent = label;
    header.append(name, createInfoButton(label, help));
    const strong = document.createElement("strong");
    strong.textContent = value;
    card.append(header, strong);
    elements.spectrumMetrics.append(card);
  }
}

function createInfoButton(label, help) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "info-button";
  button.textContent = "i";
  button.setAttribute("data-tooltip", help);
  button.setAttribute("aria-label", `${label}: ${help}`);
  return button;
}

function renderPitch(report) {
  const pitch = report.pitch;
  const key = report.musicalKey;
  elements.pitchContent.replaceChildren();

  const lead = document.createElement("p");
  lead.className = "result-lead";
  if (finiteNumber(pitch?.frequencyHz) !== null) {
    lead.textContent = `${pitch.noteName ?? "Pitch"} · ${formatHz(pitch.frequencyHz)}`;
  } else {
    lead.textContent = "No stable monophonic pitch estimate was returned.";
  }

  const note = document.createElement("p");
  note.className = "result-note";
  note.textContent = "Pitch uses the short center preview; musical key uses the longer resampled music-analysis window.";

  const details = document.createElement("div");
  details.className = "result-meta";
  addResultRow(details, "Pitch confidence", finiteNumber(pitch?.confidence) === null ? "—" : formatPercent(pitch.confidence * 100));
  addResultRow(details, "Estimated key", typeof key?.key === "string" ? key.key : "—");
  addResultRow(details, "Key confidence", finiteNumber(key?.confidence) === null ? "—" : formatPercent(key.confidence * 100));
  addResultRow(details, "Tuning offset", finiteNumber(key?.tuningCents) === null ? "—" : `${key.tuningCents.toFixed(1)} cents`);
  elements.pitchContent.append(lead, note, details);
}

export function renderRhythm(report) {
  const rhythm = report.rhythm;
  elements.rhythmContent.replaceChildren();
  const bpm = finiteNumber(rhythm?.bpm);
  const alternative = bpm === null ? null : tempoFamilyCandidate(rhythm, bpm);

  const lead = document.createElement("p");
  lead.className = "result-lead";
  lead.textContent = bpm === null ? "No stable tempo estimate was returned." : `${bpm.toFixed(1)} BPM`;

  const note = document.createElement("p");
  note.className = "result-note";
  note.textContent =
    alternative === null
      ? "Tempo is estimated from a bounded, resampled center window."
      : `${alternative.toFixed(1)} BPM is also a plausible candidate. Half-time and double-time interpretations can both be musically valid.`;

  const details = document.createElement("div");
  details.className = "result-meta";
  addResultRow(details, "Tempo confidence", finiteNumber(rhythm?.confidence) === null ? "—" : formatPercent(rhythm.confidence * 100));
  addResultRow(details, "Detected beats", Array.isArray(rhythm?.beats) ? rhythm.beats.length.toLocaleString() : "—");
  addResultRow(details, "Detected downbeats", Array.isArray(rhythm?.downbeats) ? rhythm.downbeats.length.toLocaleString() : "—");
  addResultRow(details, "Downbeat confidence", finiteNumber(rhythm?.downbeatConfidence) === null ? "—" : formatPercent(rhythm.downbeatConfidence * 100));
  addResultRow(details, "Whole-track structure", wholeTrackStructureSummary(report.wholeTrack));
  elements.rhythmContent.append(lead, note, details);
}

function wholeTrackStructureSummary(wholeTrack) {
  if (wholeTrack?.status === "pending") return "Analyzing the full file…";
  if (wholeTrack?.status === "skipped") return "Not analyzed (file too long)";
  const sections = Array.isArray(wholeTrack?.song?.sections) ? wholeTrack.song.sections : [];
  if (wholeTrack?.status !== "complete" || !sections.length) return "Unavailable";
  const identities = sections.map((section) => section?.identity ?? "?").join(" · ");
  return `${sections.length.toLocaleString()} section${sections.length === 1 ? "" : "s"} (${identities})`;
}

function addResultRow(container, label, value) {
  const row = document.createElement("div");
  const name = document.createElement("span");
  const content = document.createElement("span");
  name.textContent = label;
  content.textContent = value;
  row.append(name, content);
  container.append(row);
}

function renderBackend(backend) {
  elements.backendContent.replaceChildren();
  const paragraph = document.createElement("p");
  const second = document.createElement("p");

  if (backend?.available) {
    elements.backendBadge.textContent = "local backend available";
    elements.backendBadge.className = "badge";
    paragraph.textContent = `A local backend was discovered at ${backend.baseUrl}. Browser/WASM remains the default analysis path.`;
    second.textContent =
      "The backend reports the transcription package surface as available for heavier model-backed enrichment. This inspector does not send the selected audio automatically; backend model execution remains an explicit opt-in boundary.";
  } else if (backend?.baseUrl) {
    elements.backendBadge.textContent = "backend unavailable";
    elements.backendBadge.className = "badge badge-muted";
    paragraph.textContent = `A backend was configured at ${backend.baseUrl}, but its transcription package surface could not be reached.`;
    second.textContent = "The report therefore used browser-local analysis only.";
  } else {
    elements.backendBadge.textContent = "browser only";
    elements.backendBadge.className = "badge badge-muted";
    paragraph.textContent = "This deployment is using the browser-local Rust/WASM path only. No audio was uploaded for analysis.";
    second.textContent =
      "When serving this site locally, a backend can be discovered at http://127.0.0.1:3000, or configured with ?backend=<base-url>. Heavy model capabilities stay separate from the public Pages boundary.";
  }

  elements.backendContent.append(paragraph, second);
}

function renderProvenance(packages) {
  elements.provenance.replaceChildren();
  for (const entry of packages) {
    const card = document.createElement("div");
    card.className = "provenance-card";
    const name = document.createElement("strong");
    name.textContent = entry.library;
    const detail = document.createElement("span");
    detail.textContent = entry.available ? `${entry.version} · ${entry.runtime}` : `unavailable · ${entry.error}`;
    card.append(name, detail);
    elements.provenance.append(card);
  }

  const inspector = document.createElement("div");
  inspector.className = "provenance-card";
  const name = document.createElement("strong");
  name.textContent = "Audio Inspector report schema";
  const detail = document.createElement("span");
  detail.textContent = "audio-analysis-inspector/v1";
  inspector.append(name, detail);
  elements.provenance.append(inspector);
}
