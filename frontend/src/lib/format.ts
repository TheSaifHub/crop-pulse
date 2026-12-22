const tzName = (() => {
  try {
    const parts = new Intl.DateTimeFormat(undefined, { timeZoneName: "short" }).formatToParts(new Date());
    return parts.find((p) => p.type === "timeZoneName")?.value ?? "";
  } catch {
    return "";
  }
})();

export function fmtTime(iso: string | null | undefined, withSeconds = true) {
  if (!iso) return "—";
  const d = new Date(iso);
  const t = d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: withSeconds ? "2-digit" : undefined });
  return `${t} ${tzName}`.trim();
}

export function fmtDateTime(iso: string | null | undefined) {
  if (!iso) return "—";
  const d = new Date(iso);
  return `${d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })}, ${fmtTime(iso, false)}`;
}

export function fmtAge(seconds: number | null | undefined) {
  if (seconds == null) return "no data";
  if (seconds < 2) return "just now";
  if (seconds < 60) return `${Math.round(seconds)} s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  return `${Math.round(seconds / 3600)} h ago`;
}

export const fmtScore = (s: number) => s.toFixed(3);
export const fmtPct = (s: number, digits = 1) => `${(s * 100).toFixed(digits)}%`;
export const fmtMs = (ms: number) => (ms < 10 ? ms.toFixed(1) : Math.round(ms).toString()) + " ms";

export function fmtValue(v: number | null | undefined, unit: string, digits = 1) {
  return v == null ? "—" : `${v.toFixed(digits)}${unit === "°C" ? " °C" : unit === "%" ? "%" : ` ${unit}`}`;
}
