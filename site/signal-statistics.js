// Whole-file sample statistics and the bounded mono windows handed to the WASM analyzers.

const MAX_STAT_FRAMES = 5_000_000;
export const CLIP_THRESHOLD = 0.999;
export const NEAR_SILENCE_THRESHOLD = 0.001;

export function scanAudioBuffer(buffer) {
  const stride = Math.max(1, Math.ceil(buffer.length / MAX_STAT_FRAMES));
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) => buffer.getChannelData(index));
  const channelSumsSq = new Array(channels.length).fill(0);
  let peak = 0;
  let sumSq = 0;
  let sumAbs = 0;
  let sum = 0;
  let clipped = 0;
  let nearSilent = 0;
  let visitedFrames = 0;
  const clippedFrames = [];

  let stereo = null;
  if (channels.length === 2) {
    stereo = { sumL: 0, sumR: 0, sumLL: 0, sumRR: 0, sumLR: 0 };
  }

  for (let frame = 0; frame < buffer.length; frame += stride) {
    visitedFrames += 1;
    let frameClipped = false;
    for (let channel = 0; channel < channels.length; channel += 1) {
      const sample = channels[channel][frame] ?? 0;
      const absolute = Math.abs(sample);
      peak = Math.max(peak, absolute);
      sumSq += sample * sample;
      sumAbs += absolute;
      sum += sample;
      channelSumsSq[channel] += sample * sample;
      if (absolute >= CLIP_THRESHOLD) {
        clipped += 1;
        frameClipped = true;
      }
      if (absolute <= NEAR_SILENCE_THRESHOLD) nearSilent += 1;
    }

    if (frameClipped && clippedFrames.length < 8) clippedFrames.push(frame);

    if (stereo) {
      const left = channels[0][frame] ?? 0;
      const right = channels[1][frame] ?? 0;
      stereo.sumL += left;
      stereo.sumR += right;
      stereo.sumLL += left * left;
      stereo.sumRR += right * right;
      stereo.sumLR += left * right;
    }
  }

  const visitedSamples = visitedFrames * channels.length;
  const rms = visitedSamples ? Math.sqrt(sumSq / visitedSamples) : 0;
  const channelRms = channelSumsSq.map((value) => (visitedFrames ? Math.sqrt(value / visitedFrames) : 0));
  const stereoCorrelation = stereo ? correlation(stereo, visitedFrames) : null;
  const stereoBalanceDb =
    channelRms.length === 2 && channelRms[0] > 0 && channelRms[1] > 0
      ? 20 * Math.log10(channelRms[0] / channelRms[1])
      : null;

  return {
    peak,
    rms,
    meanAbsolute: visitedSamples ? sumAbs / visitedSamples : 0,
    dcOffset: visitedSamples ? sum / visitedSamples : 0,
    clippedSampleCount: clipped,
    clippedSamplePercent: visitedSamples ? (clipped / visitedSamples) * 100 : 0,
    nearSilentSamplePercent: visitedSamples ? (nearSilent / visitedSamples) * 100 : 0,
    firstClippedTimesSeconds: clippedFrames.map((frame) => frame / buffer.sampleRate),
    channelRms,
    stereoCorrelation,
    stereoBalanceDb,
    coverage: {
      kind: stride === 1 ? "exact-whole-file" : "deterministic-stride-sample",
      frameStride: stride,
      visitedFrames,
      totalFrames: buffer.length,
      visitedSampleValues: visitedSamples,
    },
  };
}

function correlation(stereo, count) {
  if (count < 2) return null;
  const covariance = stereo.sumLR - (stereo.sumL * stereo.sumR) / count;
  const varianceL = stereo.sumLL - (stereo.sumL * stereo.sumL) / count;
  const varianceR = stereo.sumRR - (stereo.sumR * stereo.sumR) / count;
  const denominator = Math.sqrt(Math.max(0, varianceL) * Math.max(0, varianceR));
  return denominator > 0 ? Math.max(-1, Math.min(1, covariance / denominator)) : null;
}

export function monoCenterWindow(buffer, maxSamples) {
  const count = Math.min(maxSamples, buffer.length);
  const startSample = Math.max(0, Math.floor((buffer.length - count) / 2));
  return {
    startSample,
    samples: mixMono(buffer, startSample, count),
  };
}

export function monoCenterWindowBySeconds(buffer, seconds) {
  return monoCenterWindow(buffer, Math.min(buffer.length, Math.floor(buffer.sampleRate * seconds)));
}

function mixMono(buffer, startSample, count) {
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) => buffer.getChannelData(index));
  const output = new Array(count);
  for (let offset = 0; offset < count; offset += 1) {
    let sum = 0;
    for (const channel of channels) sum += channel[startSample + offset] ?? 0;
    output[offset] = sum / channels.length;
  }
  return output;
}

export function resampleLinear(samples, sourceRate, targetRate) {
  if (samples.length < 2 || sourceRate === targetRate) return samples;
  const outputLength = Math.max(1, Math.floor((samples.length * targetRate) / sourceRate));
  const output = new Array(outputLength);
  const scale = sourceRate / targetRate;

  if (targetRate < sourceRate) {
    for (let index = 0; index < outputLength; index += 1) {
      const start = index * scale;
      const end = Math.min(samples.length, (index + 1) * scale);
      const first = Math.floor(start);
      const last = Math.min(samples.length, Math.ceil(end));
      let weightedSum = 0;
      let weight = 0;
      for (let sourceIndex = first; sourceIndex < last; sourceIndex += 1) {
        const overlap = Math.min(end, sourceIndex + 1) - Math.max(start, sourceIndex);
        if (overlap <= 0) continue;
        weightedSum += samples[sourceIndex] * overlap;
        weight += overlap;
      }
      output[index] = weight > 0 ? weightedSum / weight : samples[Math.min(samples.length - 1, first)];
    }
    return output;
  }

  for (let index = 0; index < outputLength; index += 1) {
    const source = index * scale;
    const left = Math.min(samples.length - 1, Math.floor(source));
    const right = Math.min(samples.length - 1, left + 1);
    const fraction = source - left;
    output[index] = samples[left] * (1 - fraction) + samples[right] * fraction;
  }
  return output;
}

export function chooseFftSize(sampleCount) {
  let size = 2048;
  while (size > sampleCount && size > 256) size /= 2;
  return Math.max(256, size);
}
