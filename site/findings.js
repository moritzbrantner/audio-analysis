// Turns measurements and analyzer results into the short findings at the top of the report.

import { finiteNumber, formatHz, formatPercent } from "./format.js";
import { CLIP_THRESHOLD, NEAR_SILENCE_THRESHOLD } from "./signal-statistics.js";

export function buildFindings(stats, spectral, pitch, key, rhythm) {
  const findings = [];

  if (stats.clippedSampleCount > 0) {
    findings.push({
      tone: "warning",
      title: "Possible clipping detected",
      detail: `${formatPercent(stats.clippedSamplePercent)} of scanned sample values reached |${CLIP_THRESHOLD}| or above.`,
    });
  } else {
    findings.push({
      tone: "good",
      title: "No sample-level clipping detected",
      detail: `No scanned sample value reached the ${CLIP_THRESHOLD} clipping threshold.`,
    });
  }

  const dominant = finiteNumber(spectral?.dominantFrequencyHz);
  const centroid = finiteNumber(spectral?.centroidHz);
  if (dominant !== null || centroid !== null) {
    findings.push({
      tone: "neutral",
      title: dominant !== null ? `Dominant frequency near ${formatHz(dominant)}` : "Spectral shape measured",
      detail:
        centroid !== null
          ? `The representative window has a spectral centroid near ${formatHz(centroid)}.`
          : "Frequency-domain analysis completed on the representative window.",
    });
  }

  const pitchFrequency = finiteNumber(pitch?.frequencyHz);
  const pitchConfidence = finiteNumber(pitch?.confidence);
  if (pitchFrequency !== null && pitchConfidence !== null && pitchConfidence >= 0.55) {
    findings.push({
      tone: "neutral",
      title: `Pitch estimate: ${pitch?.noteName ?? formatHz(pitchFrequency)}`,
      detail: `${formatHz(pitchFrequency)} with ${formatPercent(pitchConfidence * 100)} estimator confidence in the representative window.`,
    });
  }

  if (typeof key?.key === "string") {
    const keyConfidence = finiteNumber(key.confidence);
    findings.push({
      tone: "neutral",
      title: `Estimated musical key: ${key.key}`,
      detail:
        keyConfidence === null
          ? "Key analysis completed on the longer music-analysis window."
          : `Key confidence: ${formatPercent(keyConfidence * 100)}.`,
    });
  }

  const bpm = finiteNumber(rhythm?.bpm);
  if (bpm !== null) {
    const confidence = finiteNumber(rhythm?.confidence);
    const alternative = tempoFamilyCandidate(rhythm, bpm);
    findings.push({
      tone: "neutral",
      title: alternative === null ? `Estimated tempo: ${bpm.toFixed(1)} BPM` : `Tempo family: ${bpm.toFixed(1)} / ${alternative.toFixed(1)} BPM`,
      detail:
        alternative === null
          ? confidence === null
            ? "Rhythm analysis completed on a bounded representative window."
            : `Tempo confidence: ${formatPercent(confidence * 100)}; analysis uses a bounded, resampled window.`
          : `The analyzer selected ${bpm.toFixed(1)} BPM and also found ${alternative.toFixed(1)} BPM as a plausible candidate. Half-time and double-time ambiguity is common in tempo estimation.`,
    });
  }

  if (stats.nearSilentSamplePercent >= 50) {
    findings.push({
      tone: "neutral",
      title: "Large near-silent sample share",
      detail: `${formatPercent(stats.nearSilentSamplePercent)} of scanned sample values are at or below |${NEAR_SILENCE_THRESHOLD}|. This is a sample-level measure, not a silence-duration detector.`,
    });
  }

  if (stats.stereoCorrelation !== null && stats.stereoCorrelation < -0.2) {
    findings.push({
      tone: "warning",
      title: "Negative stereo correlation",
      detail: `The scanned stereo correlation is ${stats.stereoCorrelation.toFixed(2)}. Strongly negative values can indicate polarity or phase-sensitive material.`,
    });
  }

  return findings.slice(0, 6);
}

export function tempoFamilyCandidate(rhythm, primaryBpm) {
  const candidates = Array.isArray(rhythm?.tempoCandidates) ? rhythm.tempoCandidates : [];
  const relatedTargets = [primaryBpm * 2, primaryBpm / 2];
  for (const target of relatedTargets) {
    const match = candidates
      .map((candidate) => finiteNumber(candidate?.bpm))
      .filter((value) => value !== null)
      .find((value) => Math.abs(value - target) <= Math.max(2, target * 0.08));
    if (match !== undefined) return match;
  }
  return null;
}
