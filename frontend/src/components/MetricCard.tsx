import { Area, AreaChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Reading, RuleStatus } from "../lib/types";
import { fmtTime } from "../lib/format";

type Metric = "temperature_c" | "humidity_pct" | "soil_moisture_pct";
const META: Record<Metric, { title: string; unit: string; domain: [number, number]; ticks: number[]; color: string }> = {
  temperature_c: { title: "Temperature", unit: "°C", domain: [10, 40], ticks: [10, 20, 30, 40], color: "#c2571a" },
  humidity_pct: { title: "Relative humidity", unit: "%", domain: [40, 100], ticks: [40, 60, 80, 100], color: "#2a78b5" },
  soil_moisture_pct: { title: "Soil moisture", unit: "%", domain: [0, 60], ticks: [0, 20, 40, 60], color: "#8a6a14" },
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
        <span className="metric-title"><i className="metric-key" style={{ background: m.color }} aria-hidden="true" />{m.title}</span>
        {last && <span className="tiny faint">{fmtTime(last.ts)}</span>}
      </div>
      <div className="metric-value">
        <span className="num">{value == null ? "—" : value.toFixed(1)}</span>
        <span className="metric-unit">{m.unit}</span>
      </div>
      <div className="metric-chart">
        <ResponsiveContainer>
          <AreaChart data={data} margin={{ top: 8, right: 6, bottom: 0, left: 0 }}>
            <defs>
              <linearGradient id={`g-${metric}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={m.color} stopOpacity={0.18} />
                <stop offset="100%" stopColor={m.color} stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid vertical={false} stroke="#e8ece7" />
            <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickCount={3} minTickGap={50} height={18}
              tickFormatter={(t: number) => new Date(t).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })} tick={{ fontSize: 10.5, fill: "#69766d" }} axisLine={false} tickLine={false} />
            <YAxis domain={m.domain} ticks={m.ticks} width={28} tick={{ fontSize: 10.5, fill: "#69766d" }} axisLine={false} tickLine={false} />
            {rule && (
              <ReferenceLine y={rule.threshold} stroke="#a5620a" strokeDasharray="4 4" strokeWidth={1.5}
                label={{ value: `Alert ${rule.comparator === ">=" ? "≥" : "≤"} ${rule.threshold}${m.unit}`, position: "insideTopRight", fill: "#8a5208", fontSize: 11 }} />
            )}
            <Tooltip
              cursor={{ stroke: "#647168", strokeWidth: 1 }}
              contentStyle={{ borderRadius: 10, border: "1px solid #dfe5de", fontSize: 12, padding: "6px 10px" }}
              itemStyle={{ color: "#1c3326" }}
              labelFormatter={(_, p) => (p?.[0]?.payload?.ts ? fmtTime(p[0].payload.ts) : "")}
              formatter={(v: number) => [`${v?.toFixed(1)} ${m.unit}`, m.title]}
            />
            <Area type="monotone" dataKey="v" stroke={m.color} strokeWidth={2} fill={`url(#g-${metric})`} connectNulls={false}
              isAnimationActive={false} dot={false} activeDot={{ r: 4, strokeWidth: 2, stroke: "#ffffff" }} />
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
