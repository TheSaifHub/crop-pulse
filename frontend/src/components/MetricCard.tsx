import { Area, AreaChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Reading, RuleStatus } from "../lib/types";
import { fmtTime } from "../lib/format";

type Metric = "temperature_c" | "humidity_pct" | "soil_moisture_pct";
const META: Record<Metric, { title: string; unit: string; domain: [number, number]; color: string }> = {
  temperature_c: { title: "Temperature", unit: "°C", domain: [10, 40], color: "#4b5d51" },
  humidity_pct: { title: "Relative humidity", unit: "%", domain: [40, 100], color: "#2e6f9e" },
  soil_moisture_pct: { title: "Soil moisture", unit: "%", domain: [0, 60], color: "#8a6a3b" },
};

export function MetricCard({ metric, readings, rule, stale }: { metric: Metric; readings: Reading[]; rule?: RuleStatus; stale: boolean }) {
  const m = META[metric];
  const last = [...readings].reverse().find((r) => r[metric] != null);
  const value = last?.[metric] ?? null;
  const data = readings.map((r) => ({ t: Date.parse(r.ts), v: r[metric], ts: r.ts }));
  const flagged = rule?.active;
  const counting = rule && !rule.active && rule.count > 0;
  return (
    <section className={`card metric ${flagged ? "flagged" : ""} ${stale ? "is-stale" : ""}`} aria-label={`${m.title} trend`}>
      <div className="metric-head">
        <span className="metric-title">{m.title}</span>
        {last && <span className="tiny faint">{fmtTime(last.ts)}</span>}
      </div>
      <div className="metric-value">
        <span className="num">{value == null ? "—" : value.toFixed(1)}</span>
        <span className="metric-unit">{m.unit}</span>
      </div>
      <div className="metric-chart">
        <ResponsiveContainer>
          <AreaChart data={data} margin={{ top: 6, right: 4, bottom: 0, left: 4 }}>
            <defs>
              <linearGradient id={`g-${metric}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={m.color} stopOpacity={0.18} />
                <stop offset="100%" stopColor={m.color} stopOpacity={0} />
              </linearGradient>
            </defs>
            <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} hide />
            <YAxis domain={m.domain} hide />
            {rule && (
              <ReferenceLine y={rule.threshold} stroke="#a5620a" strokeDasharray="4 4" strokeWidth={1.5}
                label={{ value: `${rule.comparator} ${rule.threshold}${m.unit}`, position: "insideTopRight", fill: "#8a5208", fontSize: 11 }} />
            )}
            <Tooltip
              cursor={{ stroke: "#7b877e", strokeWidth: 1 }}
              contentStyle={{ borderRadius: 10, border: "1px solid #e3ddcf", fontSize: 12, padding: "6px 10px" }}
              labelFormatter={(_, p) => (p?.[0]?.payload?.ts ? fmtTime(p[0].payload.ts) : "")}
              formatter={(v: number) => [`${v?.toFixed(1)} ${m.unit}`, m.title]}
            />
            <Area type="monotone" dataKey="v" stroke={m.color} strokeWidth={2} fill={`url(#g-${metric})`} connectNulls={false}
              isAnimationActive={false} dot={false} activeDot={{ r: 4, strokeWidth: 2, stroke: "#fffdf8" }} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      {rule ? (
        <div className={`metric-rule ${flagged ? "warn" : counting ? "counting" : ""}`}>
          <RuleDots count={rule.active ? rule.required : rule.count} required={rule.required} />
          <span className="tiny">
            {flagged
              ? `Alert: ${rule.required} consecutive readings ${rule.comparator === ">=" ? "≥" : "≤"} ${rule.threshold}${m.unit}`
              : counting
                ? `${rule.count} of ${rule.required} consecutive readings ${rule.comparator === ">=" ? "≥" : "≤"} ${rule.threshold}${m.unit} — not yet an alert`
                : `Alert after ${rule.required} consecutive readings ${rule.comparator === ">=" ? "≥" : "≤"} ${rule.threshold}${m.unit}`}
          </span>
        </div>
      ) : (
        <div className="metric-rule"><span className="tiny faint">Shown for context; no alert rule</span></div>
      )}
    </section>
  );
}

export function RuleDots({ count, required }: { count: number; required: number }) {
  return (
    <span className="rule-dots" aria-label={`${Math.min(count, required)} of ${required}`}>
      {Array.from({ length: required }).map((_, i) => (
        <span key={i} className={`rule-dot ${i < count ? "on" : ""}`} />
      ))}
    </span>
  );
}
