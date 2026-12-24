// Deterministic example recordings, synthesized in the browser.

import { slugify } from "./format.js";

export function createExampleFile(kind, name) {
  const sampleRate = 8_000;
  let samples;
  if (kind === "tone") {
    samples = synthesizeTone(sampleRate, 3, 440);
  } else if (kind === "clicks") {
    samples = synthesizeClicks(sampleRate, 8, 120);
  } else {
    throw new Error(`Unknown example kind: ${kind}`);
  }
  return new File([encodeMonoPcm16Wav(samples, sampleRate)], `${slugify(name)}.wav`, { type: "audio/wav" });
}

function synthesizeTone(sampleRate, seconds, frequencyHz) {
  const count = Math.floor(sampleRate * seconds);
  const fadeSamples = Math.floor(sampleRate * 0.02);
  const samples = new Float32Array(count);
  for (let index = 0; index < count; index += 1) {
    const fadeIn = Math.min(1, index / Math.max(1, fadeSamples));
    const fadeOut = Math.min(1, (count - 1 - index) / Math.max(1, fadeSamples));
    samples[index] = 0.45 * Math.min(fadeIn, fadeOut) * Math.sin((2 * Math.PI * frequencyHz * index) / sampleRate);
  }
  return samples;
}

function synthesizeClicks(sampleRate, seconds, bpm) {
  const count = Math.floor(sampleRate * seconds);
  const samples = new Float32Array(count);
  const beatSamples = Math.floor((sampleRate * 60) / bpm);
  const clickSamples = Math.floor(sampleRate * 0.025);
  let beat = 0;
  for (let start = 0; start < count; start += beatSamples, beat += 1) {
    const amplitude = beat % 4 === 0 ? 0.8 : 0.5;
    const frequencyHz = beat % 4 === 0 ? 1_500 : 1_000;
    for (let offset = 0; offset < clickSamples && start + offset < count; offset += 1) {
      const envelope = Math.exp(-offset / (sampleRate * 0.006));
      samples[start + offset] += amplitude * envelope * Math.sin((2 * Math.PI * frequencyHz * offset) / sampleRate);
    }
  }
  return samples;
}

function encodeMonoPcm16Wav(samples, sampleRate) {
  const bytesPerSample = 2;
  const dataLength = samples.length * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataLength);
  const view = new DataView(buffer);
  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataLength, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);
  view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataLength, true);
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index]));
    const pcm = sample < 0 ? Math.round(sample * 32768) : Math.round(sample * 32767);
    view.setInt16(44 + index * 2, pcm, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function writeAscii(view, offset, value) {
  for (let index = 0; index < value.length; index += 1) view.setUint8(offset + index, value.charCodeAt(index));
}
