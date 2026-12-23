import { useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Scatter,
  ComposedChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import { FlaskConical, Info } from "lucide-react";
import type { EvalResults } from "../pages/Evaluation";

const SERIES: Record<string, string> = { mobilenet_v3_small: "#2E7D4F", simple_cnn: "#7A5BB5" };
const SHORT: Record<string, string> = { mobilenet_v3_small: "MobileNetV3-Small", simple_cnn: "Compact CNN" };
const AXIS = { fontSize: 11, fill: "#647168" };
const TIP = { borderRadius: 10, border: "1px solid #dfe5de", fontSize: 12, padding: "6px 10px" };

type CI = { point: number; lo: number; hi: number };
type Research = {
  split: string; n: number; leaf_groups: number; statistics_note: string; runtime_s: number;
  bootstrap: { resamples: number; unit: string; models: Record<string, { accuracy: CI; macro_f1: CI }>;
    macro_f1_difference?: CI & { a: string; b: string } };
  mcnemar?: { a: string; b: string; both_correct: number; both_wrong: number; only_a: number; only_b: number; p_value: number; interpretation: string };
  risk_coverage: Record<string, { aurc: number; oracle_aurc: number; error_at_full_coverage: number; error_at_80_coverage: number;
    served_threshold: { threshold: number; coverage: number; accepted_error: number }; curve: { coverage: number; risk: number }[] }>;
  calibration: Record<string, { ece: number; nll: number; temperature: number; ece_temperature_scaled: number; nll_temperature_scaled: number;
    mean_confidence: number; accuracy: number; fit_on: string;
    bins: Bin[]; bins_temperature_scaled: Bin[] }>;
  robustness: { conditions: string[]; note: string; models: Record<string, Record<string, { accuracy: number; macro_f1: number; coverage: number; accepted_error: number | null }>> };
  attention?: { note: string; mask_method: string; models: Record<string, { n: number; flat_maps: number; mean_on_leaf_share: number; median_on_leaf_share: number;
    mean_leaf_area_share: number; mean_ratio: number; share_mostly_background: number; peak_on_leaf: number; layer: string }> };
};
type Bin = { lo: number; hi: number; count: number; confidence: number; accuracy: number };

const pct = (v: number | null | undefined, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);
const f3 = (v: number) => v.toFixed(3);

export function ResearchPanels({ r, archs }: { r: EvalResults; archs: string[] }) {
  const res = r.research as Research | undefined;
  if (!res) return null;
  const order = archs.filter((a) => res.bootstrap.models[a]);
  return (
    <section className="research" aria-labelledby="research-title">
      <div className="research-head">
        <div>
          <span className="eyebrow"><FlaskConical size={13} aria-hidden="true" /> Research analyses</span>
          <h2 id="research-title">How much should we trust these numbers?</h2>
        </div>
        <span className="tiny faint">{res.n} {res.split.replace("_", " ")} images · {res.leaf_groups} leaf groups · computed in {Math.round(res.runtime_s)} s</span>
      </div>
      <details className="notice stats-note">
        <summary><Info size={14} aria-hidden="true" /> Statistical limitations — read before quoting any number</summary>
        <p className="small">{res.statistics_note}</p>
      </details>

      <div className="eval-grid">
        <Uncertainty res={res} order={order} />
        <RiskCoverage res={res} order={order} />
        <Calibration res={res} order={order} />
        <Robustness res={res} order={order} />
      </div>
      {res.attention && <Attention res={res} order={order} />}
    </section>
  );
}

/* ---------- 1. bootstrap CIs + McNemar ---------- */
function Uncertainty({ res, order }: { res: Research; order: string[] }) {
  const all = order.flatMap((a) => [res.bootstrap.models[a].accuracy, res.bootstrap.models[a].macro_f1]);
  const lo = Math.max(0, Math.floor(Math.min(...all.map((c) => c.lo)) * 20) / 20);
  const scale = (v: number) => ((v - lo) / (1 - lo)) * 100;
  const m = res.mcnemar;
  const d = res.bootstrap.macro_f1_difference;
  return (
    <section className="card">
      <div className="card-head"><h2>Confidence intervals and paired test</h2></div>
      <div className="card-body stack">
        <p className="tiny faint">95% bootstrap intervals, {res.bootstrap.resamples.toLocaleString()} resamples of {res.bootstrap.unit}.</p>
        <div className="ci" role="table" aria-label="Bootstrap confidence intervals">
          {(["accuracy", "macro_f1"] as const).map((metric) => (
            <div key={metric} className="ci-group" role="rowgroup">
              <span className="upper">{metric === "accuracy" ? "Accuracy" : "Macro F1"}</span>
              {order.map((a) => {
                const c = res.bootstrap.models[a][metric];
                return (
                  <div key={a} className="ci-row" role="row" title={`${SHORT[a]}: ${f3(c.point)} [${f3(c.lo)}, ${f3(c.hi)}]`}>
                    <span className="ci-name small" role="cell"><i className="sw" style={{ background: SERIES[a] }} />{SHORT[a]}</span>
                    <span className="ci-track" role="cell" aria-label={`${f3(c.point)}, 95% interval ${f3(c.lo)} to ${f3(c.hi)}`}>
                      <span className="ci-bar" style={{ left: `${scale(c.lo)}%`, width: `${scale(c.hi) - scale(c.lo)}%`, background: SERIES[a] }} />
                      <span className="ci-dot" style={{ left: `${scale(c.point)}%`, borderColor: SERIES[a] }} />
                    </span>
                    <span className="num small ci-val" role="cell">{f3(c.point)} <span className="faint">[{f3(c.lo)}–{f3(c.hi)}]</span></span>
                  </div>
                );
              })}
            </div>
          ))}
          <div className="ci-axis tiny faint" aria-hidden="true"><span>{lo.toFixed(2)}</span><span>1.00</span></div>
        </div>
        {d && (
          <p className="small">
            Macro-F1 difference ({SHORT[d.b]} − {SHORT[d.a]}): <b className="num">{f3(-d.point)}</b>{" "}
            <span className="faint num">[{f3(-d.hi)}, {f3(-d.lo)}]</span>
            {d.hi < 0 || d.lo > 0 ? " — the interval excludes zero." : " — the interval includes zero."}
          </p>
        )}
        {m && (
          <div className="mcnemar">
            <span className="upper">McNemar exact test · same {m.both_correct + m.both_wrong + m.only_a + m.only_b} images</span>
            <div className="mc-grid">
              <div><span className="num mc-n">{m.both_correct}</span><span className="tiny faint">both right</span></div>
              <div><span className="num mc-n" style={{ color: SERIES[m.b] }}>{m.only_b}</span><span className="tiny faint">only {SHORT[m.b]} right</span></div>
              <div><span className="num mc-n" style={{ color: SERIES[m.a] }}>{m.only_a}</span><span className="tiny faint">only {SHORT[m.a]} right</span></div>
              <div><span className="num mc-n">{m.both_wrong}</span><span className="tiny faint">both wrong</span></div>
            </div>
            <p className="small"><b>p = {m.p_value < 0.001 ? m.p_value.toExponential(1) : m.p_value.toFixed(3)}</b>. {m.interpretation}</p>
          </div>
        )}
      </div>
    </section>
  );
}

/* ---------- 2. risk–coverage ---------- */
function RiskCoverage({ res, order }: { res: Research; order: string[] }) {
  const xs = new Map<number, Record<string, number>>();
  order.forEach((a) => res.risk_coverage[a].curve.forEach((p) => {
    const k = Math.round(p.coverage * 1000) / 1000;
    xs.set(k, { ...(xs.get(k) ?? { coverage: k }), [a]: p.risk });
  }));
  const data = [...xs.values()].sort((p, q) => p.coverage - q.coverage);
  const maxRisk = Math.max(...order.map((a) => res.risk_coverage[a].error_at_full_coverage));
  const yMax = Math.ceil(maxRisk * 20 + 0.5) / 20;
  return (
    <section className="card">
      <div className="card-head"><h2>Risk–coverage</h2><span className="spacer" /><span className="tiny faint">lower curve is better</span></div>
      <div className="card-body">
        <div style={{ height: 250 }} role="img" aria-label="Line chart: error among accepted images versus coverage, for each model">
          <ResponsiveContainer>
            <LineChart data={data} margin={{ top: 8, right: 14, bottom: 14, left: -8 }}>
              <CartesianGrid vertical={false} stroke="#e8ece7" />
              <XAxis dataKey="coverage" type="number" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v: number) => `${v * 100}%`}
                tick={AXIS} axisLine={{ stroke: "#c5cfc6" }} tickLine={false}
                label={{ value: "Coverage (decided without a person)", position: "insideBottom", offset: -8, fontSize: 11, fill: "#647168" }} />
              <YAxis domain={[0, yMax]} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} tick={AXIS} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={TIP} labelFormatter={(c: number) => `Coverage ${(c * 100).toFixed(0)}%`}
                formatter={(v: number, k: string) => [`${(v * 100).toFixed(1)}% error`, SHORT[k] ?? k]} />
              <Legend verticalAlign="top" height={28} formatter={(k: string) => <span style={{ color: "#4b5d51", fontSize: 12 }}>{SHORT[k]} · AURC {f3(res.risk_coverage[k].aurc)}</span>} iconType="plainline" />
              {order.map((a) => <Line key={a} dataKey={a} type="stepAfter" stroke={SERIES[a]} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />)}
              {order.map((a) => {
                const s = res.risk_coverage[a].served_threshold;
                return <ReferenceDot key={a} x={s.coverage} y={s.accepted_error} r={5} fill={SERIES[a]} stroke="#ffffff" strokeWidth={2} ifOverflow="visible" />;
              })}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="tiny faint">
          Images are accepted from most to least confident. Dots mark the served review thresholds
          ({order.map((a) => `${SHORT[a]}: ${pct(res.risk_coverage[a].served_threshold.coverage, 0)} coverage, ${pct(res.risk_coverage[a].served_threshold.accepted_error)} error`).join("; ")}).
          AURC = mean error over all coverages.
        </p>
      </div>
    </section>
  );
}

/* ---------- 3. calibration ---------- */
function Calibration({ res, order }: { res: Research; order: string[] }) {
  const [arch, setArch] = useState(order[0]); // served model first
  const [scaled, setScaled] = useState(false);
  const c = res.calibration[arch];
  const bins = (scaled ? c.bins_temperature_scaled : c.bins).filter((b) => b.count > 0);
  const data = bins.map((b) => ({ confidence: b.confidence, accuracy: b.accuracy, count: b.count }));
  return (
    <section className="card">
      <div className="card-head">
        <h2>Calibration</h2><span className="spacer" />
        <div className="seg" role="group" aria-label="Calibration model">
          {order.map((a) => <button key={a} aria-pressed={arch === a} onClick={() => setArch(a)}>{SHORT[a]}</button>)}
        </div>
      </div>
      <div className="card-body">
        <div className="row wrap" style={{ gap: 8, marginBottom: 6 }}>
          <div className="seg" role="group" aria-label="Scores">
            <button aria-pressed={!scaled} onClick={() => setScaled(false)}>Raw scores</button>
            <button aria-pressed={scaled} onClick={() => setScaled(true)}>Temperature-scaled (T = {c.temperature.toFixed(2)})</button>
          </div>
        </div>
        <div style={{ height: 210 }} role="img" aria-label={`Reliability diagram for ${SHORT[arch]}`}>
          <ResponsiveContainer>
            <ComposedChart data={data} margin={{ top: 8, right: 14, bottom: 14, left: -8 }}>
              <CartesianGrid stroke="#e8ece7" />
              <XAxis dataKey="confidence" type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={AXIS} tickLine={false} axisLine={{ stroke: "#c5cfc6" }}
                label={{ value: "Mean top score in bin", position: "insideBottom", offset: -8, fontSize: 11, fill: "#647168" }} />
              <YAxis dataKey="accuracy" type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={AXIS} axisLine={false} tickLine={false} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#b9b09b" strokeDasharray="4 4" ifOverflow="visible"
                label={{ value: "perfectly calibrated", position: "insideTopLeft", fontSize: 10.5, fill: "#647168" }} />
              <Tooltip contentStyle={TIP} cursor={false}
                formatter={(v: number, k: string) => [k === "count" ? v : v.toFixed(3), k === "accuracy" ? "Accuracy" : k === "confidence" ? "Mean score" : "Images"]}
                labelFormatter={() => ""} />
              <ZAxis dataKey="count" type="number" range={[24, 420]} name="Images" />
              <Scatter dataKey="accuracy" fill={SERIES[arch]} fillOpacity={0.75} stroke="#ffffff" strokeWidth={1.5} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <dl className="kv cal-kv">
          <dt>ECE (15 bins)</dt><dd className="num">{f3(scaled ? c.ece_temperature_scaled : c.ece)}</dd>
          <dt>NLL</dt><dd className="num">{f3(scaled ? c.nll_temperature_scaled : c.nll)}</dd>
          <dt>Mean score vs accuracy</dt><dd className="num">{pct(c.mean_confidence)} vs {pct(c.accuracy)}</dd>
        </dl>
        <p className="tiny faint">
          {c.mean_confidence > c.accuracy ? "Scores run higher than accuracy (over-confident)." : "Scores run lower than accuracy (under-confident)."}{" "}
          Dot area = images in the bin ({bins.map((b) => b.count).join(" · ")}); bins with one or two images are noise. Temperature fitted on the {c.fit_on}; analysis only — the app shows raw softmax scores.
        </p>
      </div>
    </section>
  );
}

/* ---------- 4. robustness ---------- */
function Robustness({ res, order }: { res: Research; order: string[] }) {
  const data = res.robustness.conditions.map((c) => ({
    condition: c, ...Object.fromEntries(order.map((a) => [a, res.robustness.models[a][c].macro_f1])),
    ...Object.fromEntries(order.map((a) => [`${a}__cov`, res.robustness.models[a][c].coverage])),
  }));
  return (
    <section className="card">
      <div className="card-head"><h2>Robustness to image quality</h2><span className="spacer" /><span className="tiny faint">macro F1 · synthetic perturbations</span></div>
      <div className="card-body">
        <div style={{ height: 300 }} role="img" aria-label="Grouped bar chart of macro F1 per perturbation for each model">
          <ResponsiveContainer>
            <BarChart data={data} layout="vertical" margin={{ top: 0, right: 14, bottom: 0, left: 4 }} barGap={2} barCategoryGap="22%">
              <CartesianGrid horizontal={false} stroke="#e8ece7" />
              <XAxis type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={AXIS} axisLine={{ stroke: "#c5cfc6" }} tickLine={false} />
              <YAxis type="category" dataKey="condition" width={128} tick={{ ...AXIS, fill: "#4b5d51" }} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={TIP} cursor={{ fill: "rgba(28,51,38,0.05)" }}
                formatter={(v: number, k: string, p: { payload?: Record<string, number> }) =>
                  [`${v.toFixed(3)} (coverage ${pct(p.payload?.[`${k}__cov`], 0)})`, SHORT[k] ?? k]} />
              <Legend formatter={(k: string) => <span style={{ color: "#4b5d51", fontSize: 12 }}>{SHORT[k]}</span>} />
              {order.map((a) => <Bar key={a} dataKey={a} fill={SERIES[a]} radius={[0, 4, 4, 0]} isAnimationActive={false} />)}
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="tiny faint">{res.robustness.note}</p>
      </div>
    </section>
  );
}

/* ---------- 5. attention ---------- */
function Attention({ res, order }: { res: Research; order: string[] }) {
  const at = res.attention!;
  return (
    <section className="card">
      <div className="card-head">
        <h2>Where does Grad-CAM attention fall?</h2>
        <span className="chip warn">Heuristic measure</span>
        <span className="spacer" />
      </div>
      <div className="card-body stack">
        <div className="table-wrap">
          <table className="table att-table">
            <thead><tr><th>Model (layer)</th><th className="r">Attention on leaf</th><th className="r">Leaf area</th><th className="r">Ratio</th>
              <th className="r">Peak on leaf</th><th className="r">Mostly off-leaf</th><th className="r">n</th></tr></thead>
            <tbody>
              {order.map((a) => {
                const v = at.models[a];
                return (
                  <tr key={a}>
                    <td><i className="sw" style={{ background: SERIES[a] }} /> {SHORT[a]} <span className="mono tiny faint">{v.layer}</span></td>
                    <td className="r num">{pct(v.mean_on_leaf_share)}</td>
                    <td className="r num">{pct(v.mean_leaf_area_share)}</td>
                    <td className={`r num ${v.mean_ratio < 1 ? "warn-text" : ""}`}>{v.mean_ratio.toFixed(2)}</td>
                    <td className="r num">{pct(v.peak_on_leaf)}</td>
                    <td className={`r num ${v.share_mostly_background > 0.5 ? "warn-text" : ""}`}>{pct(v.share_mostly_background)}</td>
                    <td className="r num">{v.n}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small">
          A ratio near 1 means attention is spread as if the leaf did not matter; above 1 means it concentrates on the leaf.
          {order.some((a) => at.models[a].share_mostly_background > 0.5) &&
            ` ${order.filter((a) => at.models[a].share_mostly_background > 0.5).map((a) => SHORT[a]).join(", ")} places most attention off the leaf on more than half the images — a warning sign that it may rely on background cues of these controlled photos.`}
        </p>
        <figure className="att-fig">
          <img src="/api/evaluation/figures/attention-masks.png" alt="Eight test images: heuristic leaf masks, then Grad-CAM overlays for each model" loading="lazy" />
          <figcaption className="tiny faint">
            Top row: heuristic leaf mask (background dimmed, boundary magenta). Below: each model's Grad-CAM for its predicted class.{" "}
            <a href="/api/evaluation/figures/attention-mask-check.png" target="_blank" rel="noreferrer">Mask check on 16 images</a>.
          </figcaption>
        </figure>
        <p className="tiny faint">{at.note}</p>
      </div>
    </section>
  );
}
