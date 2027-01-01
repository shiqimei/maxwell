export const num = (v: number | undefined, digits = 0) =>
  (v ?? 0).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const pct = (ratio: number | undefined, digits = 0) => `${num((ratio ?? 0) * 100, digits)}%`;

export const signed = (v: number | undefined, digits = 2) => {
  const x = v ?? 0;
  return `${x > 0 ? "+" : ""}${x.toFixed(digits)}`;
};

export function duration(seconds: number | undefined) {
  const s = Math.max(0, seconds ?? 0);
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${Math.floor(s % 60)}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

export function relativeTime(ms: number | undefined) {
  if (!ms) return "";
  const d = (Date.now() - ms) / 1000;
  if (d < 60) return "just now";
  if (d < 3600) return `${Math.floor(d / 60)}m ago`;
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`;
  return `${Math.floor(d / 86400)}d ago`;
}
