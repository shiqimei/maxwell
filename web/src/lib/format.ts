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

const rtf: Record<string, Intl.RelativeTimeFormat> = {};
export function relativeTime(ms: number | undefined, lang: "en" | "zh", now = Date.now()) {
  if (!ms) return "—";
  const f = (rtf[lang] ??= new Intl.RelativeTimeFormat(lang === "zh" ? "zh-CN" : "en", { numeric: "auto", style: "short" }));
  const d = Math.round((ms - now) / 1000);
  const a = Math.abs(d);
  if (a < 45) return f.format(d, "second");
  if (a < 2700) return f.format(Math.round(d / 60), "minute");
  if (a < 79200) return f.format(Math.round(d / 3600), "hour");
  return f.format(Math.round(d / 86400), "day");
}

export const absoluteTime = (ms: number | undefined) => (ms ? new Date(ms).toLocaleString() : "");

/** 842 → "842", 1195 → "1.2k", 12000 → "12k", 2_450_000 → "2.5M". */
export function compact(v: number | undefined) {
  const n = Math.max(0, v ?? 0);
  const short = (x: number, unit: string) => `${Number(x.toFixed(1))}${unit}`;
  if (n < 1000) return String(Math.round(n));
  if (n < 999_950) return short(n / 1000, "k");
  return short(n / 1_000_000, "M");
}
