// Value checks and text formatting shared by the Audio Inspector and the song page.

export function finiteNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

export function amplitudeToDb(value) {
  return value > 0 ? 20 * Math.log10(value) : Number.NEGATIVE_INFINITY;
}

export function formatDb(value) {
  if (value === Number.NEGATIVE_INFINITY) return "−∞ dBFS";
  return Number.isFinite(value) ? `${value.toFixed(2)} dBFS` : "—";
}

export function formatHz(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number >= 1000 ? `${(number / 1000).toFixed(number >= 10_000 ? 1 : 2)} kHz` : `${number.toFixed(1)} Hz`;
}

export function formatDuration(seconds, fractionDigits = 1) {
  const secondsWidth = fractionDigits + 3;
  if (!Number.isFinite(seconds)) return "—";
  const total = Math.max(0, seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remaining = total % 60;
  if (hours) return `${hours}:${String(minutes).padStart(2, "0")}:${remaining.toFixed(fractionDigits).padStart(secondsWidth, "0")}`;
  return `${minutes}:${remaining.toFixed(fractionDigits).padStart(secondsWidth, "0")}`;
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit === 0 ? 0 : value >= 10 ? 1 : 2)} ${units[unit]}`;
}

export function formatPercent(value) {
  return Number.isFinite(value) ? `${value.toFixed(value < 1 ? 3 : 1)}%` : "—";
}

export function formatNumber(value, digits) {
  return Number.isFinite(value) ? Number(value).toFixed(digits) : "—";
}

export function errorMessage(error) {
  return error instanceof Error ? error.message : String(error);
}

export function slugify(value) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

export function fileStem(name, fallback = "audio") {
  return name.replace(/\.[^.]+$/, "") || fallback;
}
