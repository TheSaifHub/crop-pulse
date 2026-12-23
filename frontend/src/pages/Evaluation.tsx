import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BookOpen, Cpu, Info, Loader2, ShieldCheck, Terminal, X } from "lucide-react";
import { getJSON } from "../lib/api";
import { fmtDateTime, fmtPct, fmtScore } from "../lib/format";
import { ResearchPanels } from "../components/ResearchPanels";
import { ValidatorPanel, type ValidatorResults } from "../components/ValidatorPanel";

export const SERIES: Record<string, string> = { mobilenet_v3_small: "#2E7D4F", simple_cnn: "#7A5BB5" };
const SHORT: Record<string, string> = { mobilenet_v3_small: "MobileNetV3-Small", simple_cnn: "Compact CNN" };

type PerClass = { label: string; precision: number; recall: number; f1: number; support: number };
type SplitResult = {
  metrics: {
    n: number; accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number;
    per_class: PerClass[]; confusion_matrix: number[][]; confusion_axes: { labels: string[] };
  };
  selective: { threshold: number; n: number; accepted: number; deferred: number; coverage: number; deferral_rate: number;
    accepted_error: number | null; deferred_error: number | null; overall_error: number | null };
  serving_consistency_max_abs_diff: number;
  latency?: { median_ms: number; p95_ms: number; mean_ms: number; samples: number; warmup: number; batch_size: number; includes: string };
  gradcam_latency?: { median_ms: number; p95_ms: number; samples: number; layer: string };
};
type ModelRes = {
  display_name: string; run_id: string; training_mode: string; parameters: number; size_mb: number; train_time_s: number;
  feature_extraction_s?: number | null; best_epoch: number; epochs_run: number; served: boolean;
  validation: { accuracy: number; macro_f1: number; n: number };
  review: { threshold: number; val_coverage: number; val_accepted_error: number; rule: string };
  splits: Record<string, SplitResult>;
  history?: { epoch: number; val_macro_f1: number; train_loss: number }[];
};
export type EvalResults = {
  status: "ready" | "missing";
  command?: string; alt_command?: string; profile: string; pilot?: boolean; generated_at?: string; primary_split?: string;
  splits?: Record<string, { n: number; description: string; per_class: Record<string, number> }>;
  hardware?: Record<string, string | number>;
  dataset?: { counts: Record<string, Record<string, number>>; audit: Record<string, unknown> };
  models?: Record<string, ModelRes>;
  notes?: string[];
  research?: Record<string, unknown>;
  validator?: ValidatorResults;
};

export default function EvaluationPage() {
  const q = useQuery({ queryKey: ["evaluation"], queryFn: () => getJSON<EvalResults>("/api/evaluation"), staleTime: 60_000 });
  if (q.isLoading) return <div className="card card-pad"><Loader2 className="spin" size={18} aria-label="Loading" /></div>;
  if (q.isError) return <div className="notice err">{(q.error as Error).message}</div>;
  const r = q.data!;
  if (r.status !== "ready" || !r.models) return <EvalEmpty r={r} />;
  return <EvalBody r={r} />;
}

function EvalEmpty({ r }: { r: EvalResults }) {
  return (
    <div className="empty" style={{ maxWidth: 720 }}>
      <h2>No evaluation results yet</h2>
      <p className="small muted">Results appear here only after a real evaluation run on held-out leaves. Nothing is estimated or typed in by hand.</p>
      <div className="code"><Terminal size={13} aria-hidden="true" style={{ verticalAlign: -2, marginRight: 8 }} />{r.command}</div>
      <p className="tiny faint">Evaluation only (models already trained): <span className="mono">{r.alt_command}</span></p>
    </div>
  );
}

function EvalBody({ r }: { r: EvalResults }) {
  const split = r.primary_split!;
  const archs = Object.keys(r.models!).sort((a, b) => Number(r.models![b].served) - Number(r.models![a].served));
  const served = archs.find((a) => r.models![a].served) ?? archs[0];
  const [cmArch, setCmArch] = useState(served);
  const sd = r.splits![split];
  return (
    <div className="eval">
      <section className={`eval-banner ${r.pilot ? "pilot" : ""}`}>
        <div className="row wrap" style={{ gap: 10 }}>
          {r.pilot ? <span className="chip pilot">Pilot results · quick profile</span> : <span className="chip ok">Full profile</span>}
          <span className="small"><strong>{sd.n}</strong> held-out leaf photos · {Object.entries(sd.per_class).map(([k, v]) => `${k} ${v}`).join(" · ")}</span>
        </div>
        <p className="small muted">{sd.description}.</p>
        <p className="tiny faint">
          <Cpu size={12} aria-hidden="true" style={{ verticalAlign: -2 }} /> {String(r.hardware?.cpu)} · {String(r.hardware?.cpu_physical_cores)} cores ·
          {" "}{String(r.hardware?.ram_gb)} GB RAM · torch {String(r.hardware?.torch)} · {String(r.hardware?.torch_threads)} threads · generated {fmtDateTime(r.generated_at)}
        </p>
      </section>

      <Headline r={r} arch={served} split={split} />

      <section className="card">
        <div className="card-head"><h2>Model comparison</h2><span className="spacer" />
          <span className="tiny faint">Same {sd.n} test images · batch size 1 · CPU</span></div>
        <div className="card-body table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Model</th><th className="r">Accuracy</th><th className="r">Macro P</th><th className="r">Macro R</th><th className="r">Macro F1</th>
                <th className="r">Accepted</th><th className="r">Error if accepted</th><th className="r">Latency median / p95</th>
                <th className="r">Grad-CAM</th><th className="r">Params</th><th className="r">Size</th><th className="r">Train time</th>
              </tr>
            </thead>
            <tbody>
              {archs.map((a) => {
                const m = r.models![a]; const s = m.splits[split];
                return (
                  <tr key={a}>
                    <td>
                      <div className="row" style={{ gap: 8 }}>
                        <span className="swatch" style={{ background: SERIES[a] }} aria-hidden="true" />
                        <div>
                          <div style={{ fontWeight: 600 }}>{m.display_name}</div>
                          <div className="tiny faint">{m.served ? "Served in the app · " : ""}val macro F1 {fmtScore(m.validation.macro_f1)}</div>
                        </div>
                      </div>
                    </td>
                    <td className="r">{fmtScore(s.metrics.accuracy)}</td>
                    <td className="r">{fmtScore(s.metrics.macro_precision)}</td>
                    <td className="r">{fmtScore(s.metrics.macro_recall)}</td>
                    <td className="r"><strong>{fmtScore(s.metrics.macro_f1)}</strong></td>
                    <td className="r">{fmtPct(s.selective.coverage)}</td>
                    <td className="r">{s.selective.accepted_error == null ? "—" : fmtPct(s.selective.accepted_error)}</td>
                    <td className="r">{s.latency ? `${s.latency.median_ms.toFixed(1)} / ${s.latency.p95_ms.toFixed(1)} ms` : "—"}</td>
                    <td className="r">{s.gradcam_latency ? `${s.gradcam_latency.median_ms.toFixed(0)} ms` : "—"}</td>
                    <td className="r">{(m.parameters / 1e6).toFixed(2)} M</td>
                    <td className="r">{m.size_mb.toFixed(1)} MB</td>
                    <td className="r">{m.train_time_s.toFixed(0)} s</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="tiny faint" style={{ marginTop: 8 }}>
            Latency includes preprocessing, forward pass and softmax ({r.models![served].splits[split].latency?.warmup} warm-up runs, then {r.models![served].splits[split].latency?.samples} timed runs).
            Grad-CAM is measured separately. Train time is wall-clock on this laptop, including feature extraction (cold-start time when cached features were reused).
          </p>
        </div>
      </section>

      <div className="eval-grid">
        <section className="card">
          <div className="card-head">
            <h2>Confusion matrix</h2><span className="spacer" />
            <div className="seg" role="group" aria-label="Model">
              {archs.map((a) => (
                <button key={a} aria-pressed={cmArch === a} onClick={() => setCmArch(a)}>{SHORT[a]}</button>
              ))}
            </div>
          </div>
          <div className="card-body">
            <Confusion arch={cmArch} split={split} res={r.models![cmArch].splits[split]} />
          </div>
        </section>
        <section className="card">
          <div className="card-head"><h2>F1 per class</h2><span className="spacer" /><span className="tiny faint">higher is better</span></div>
          <div className="card-body">
            <PerClassChart r={r} archs={archs} split={split} />
          </div>
        </section>
      </div>

      <ReviewTradeoff r={r} archs={archs} split={split} />
      {r.validator && <ValidatorPanel v={r.validator} />}
      <ResearchPanels r={r} archs={archs} />

      <div className="eval-grid">
        <section className="card">
          <div className="card-head"><h2>Validation macro F1 during training</h2></div>
          <div className="card-body"><HistoryChart r={r} archs={archs} /></div>
        </section>
        <section className="card">
          <div className="card-head"><BookOpen size={16} aria-hidden="true" /><h2>Model notes</h2></div>
          <div className="card-body small stack-s notes">
            {r.notes?.map((n) => <p key={n}>{n}</p>)}
            <p>
              Data: PlantVillage colour images (four tomato classes), CC BY-SA 3.0, via
              {" "}<span className="mono">mohanty/PlantVillage</span> and the original image repository. Study: Mohanty, Hughes &amp; Salathé (2016),
              “Using Deep Learning for Image-Based Plant Disease Detection”, <em>Frontiers in Plant Science</em> 7:1419,
              doi:10.3389/fpls.2016.01419.
            </p>
            <p>Grad-CAM: Selvaraju et al., arXiv:1610.02391. MobileNetV3: Howard et al., 2019 (torchvision ImageNet weights).</p>
          </div>
        </section>
      </div>
    </div>
  );
}

/** The served model's measured headline figures. Nothing here is typed in; it all comes from the results file. */
function Headline({ r, arch, split }: { r: EvalResults; arch: string; split: string }) {
  const s = r.models![arch].splits[split];
  const v = r.validator;
  const tiles: [string, string, string][] = [
    ["Accuracy", fmtPct(s.metrics.accuracy), `${r.models![arch].display_name}, ${r.splits![split].n} photos`],
    ["Macro F1", fmtScore(s.metrics.macro_f1), "Average over the four classes"],
    ["Decided without review", fmtPct(s.selective.coverage), s.selective.accepted_error == null ? "" : `${fmtPct(s.selective.accepted_error)} error on these`],
  ];
  if (v?.false_acceptance.all_unsupported.rate != null)
    tiles.push(["Unsupported photos stopped", fmtPct(1 - v.false_acceptance.all_unsupported.rate), `${v.false_acceptance.all_unsupported.n} photos of other plants, objects and scenes`]);
  return (
    <section className="tiles" aria-label="Headline results">
      {tiles.map(([k, val, note]) => (
        <div className="card tile" key={k}><span className="tile-k">{k}</span><span className="tile-v">{val}</span><span className="tiny faint">{note}</span></div>
      ))}
    </section>
  );
}

function cellColor(v: number) {
  // single-hue sequential ramp (green), light -> dark
  const stops = ["#f0f3ef", "#dcebdf", "#b5d6bf", "#7fb895", "#4b9468", "#2e7d4f", "#1f5c39"];
  return stops[Math.min(stops.length - 1, Math.round(v * (stops.length - 1)))];
}

function Confusion({ arch, split, res }: { arch: string; split: string; res: SplitResult }) {
  const cm = res.metrics.confusion_matrix;
  const labels = res.metrics.confusion_axes.labels;
  const [sel, setSel] = useState<{ ref: string; pred: string } | null>(null);
  const rowTotals = cm.map((row) => row.reduce((a, b) => a + b, 0));
  const errors = cm.flatMap((row, i) => row.map((v, j) => (i !== j ? v : 0))).reduce((a, b) => a + b, 0);
  return (
    <div>
      <div className="cm" role="grid" aria-label={`Confusion matrix for ${SHORT[arch]}: rows reference label, columns predicted label`}>
        <div className="cm-corner tiny faint">Reference ↓ / Predicted →</div>
        {labels.map((l) => <div key={l} className="cm-col tiny" role="columnheader">{l}</div>)}
        {cm.map((row, i) => (
          <div key={labels[i]} className="cm-row" role="row">
            <div className="cm-rowhead tiny" role="rowheader">{labels[i]}</div>
            {row.map((v, j) => {
              const frac = rowTotals[i] ? v / rowTotals[i] : 0;
              const diag = i === j;
              const isSel = sel?.ref === labels[i] && sel?.pred === labels[j];
              return (
                <button
                  key={j}
                  role="gridcell"
                  className={`cm-cell ${diag ? "diag" : v ? "err" : ""} ${isSel ? "sel" : ""}`}
                  style={{ background: diag ? cellColor(frac) : v ? "#fbefd6" : "#f7f5ef", color: diag && frac > 0.55 ? "#fff" : undefined }}
                  onClick={() => setSel({ ref: labels[i], pred: labels[j] })}
                  disabled={v === 0}
                  title={`${v} of ${rowTotals[i]} ${labels[i]} leaves predicted as ${labels[j]} (${fmtPct(frac)})`}
                  aria-label={`${labels[i]} predicted as ${labels[j]}: ${v} images`}
                >
                  <span className="num cm-v">{v}</span>
                  <span className="cm-f num">{fmtPct(frac, 0)}</span>
                </button>
              );
            })}
          </div>
        ))}
      </div>
      <p className="tiny faint" style={{ marginTop: 8 }}>
        Green diagonal = correct (shade = share of the row). Amber = mistakes ({errors} in total). Select a cell to open the actual images.
      </p>
      {sel && <Examples arch={arch} split={split} reference={sel.ref} predicted={sel.pred} onClose={() => setSel(null)} />}
    </div>
  );
}

function Examples({ arch, split, reference, predicted, onClose }: { arch: string; split: string; reference: string; predicted: string; onClose: () => void }) {
  const q = useQuery({
    queryKey: ["examples", arch, split, reference, predicted],
    queryFn: () => getJSON<{ total: number; examples: { sample_id: string; image_url: string; top_score: number; accepted: boolean; probs: number[] }[] }>(
      `/api/evaluation/examples?arch=${arch}&split=${split}&reference=${encodeURIComponent(reference)}&predicted=${encodeURIComponent(predicted)}&limit=12`),
  });
  const mistake = reference !== predicted;
  return (
    <div className={`examples appear ${mistake ? "mistake" : ""}`}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div className="small">
          <strong>{mistake ? "Mistakes" : "Correct"}</strong>: reference <strong>{reference}</strong>, predicted <strong>{predicted}</strong>
          {q.data && <span className="faint"> · {q.data.total} image{q.data.total === 1 ? "" : "s"}{q.data.total > 12 ? " (showing 12)" : ""}</span>}
        </div>
        <button className="btn ghost small" onClick={onClose} aria-label="Close examples"><X size={14} /></button>
      </div>
      {q.isLoading && <Loader2 className="spin" size={16} aria-label="Loading" />}
      <div className="example-grid">
        {q.data?.examples.map((e) => (
          <figure key={e.sample_id} className="example">
            <img src={e.image_url} alt={`Test leaf, reference ${reference}, predicted ${predicted}`} loading="lazy" />
            <figcaption className="tiny">
              <span className="num">score {fmtScore(e.top_score)}</span>
              <span className={`chip ${e.accepted ? "ok" : "warn"}`} style={{ height: 20, fontSize: 11 }}>{e.accepted ? "accepted" : "needs review"}</span>
            </figcaption>
          </figure>
        ))}
      </div>
      {mistake && (
        <p className="tiny muted" style={{ marginTop: 8 }}>
          Mistakes like these are why the app shows a review state and asks for expert confirmation. A high score on a wrong
          answer shows that confidence is not correctness.
        </p>
      )}
    </div>
  );
}

function PerClassChart({ r, archs, split }: { r: EvalResults; archs: string[]; split: string }) {
  const labels = r.models![archs[0]].splits[split].metrics.per_class.map((p) => p.label);
  const data = labels.map((l, i) => {
    const row: Record<string, number | string> = { label: l };
    archs.forEach((a) => { row[a] = Number(r.models![a].splits[split].metrics.per_class[i].f1.toFixed(3)); });
    return row;
  });
  return (
    <div style={{ height: 250 }} role="img" aria-label="Grouped bar chart of F1 per class for each model">
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -18 }} barGap={2} barCategoryGap="22%">
          <CartesianGrid vertical={false} stroke="#e8ece7" />
          <XAxis dataKey="label" tick={{ fontSize: 12, fill: "#4b5d51" }} axisLine={{ stroke: "#c5cfc6" }} tickLine={false} />
          <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={{ fontSize: 11, fill: "#647168" }} axisLine={false} tickLine={false} />
          <Tooltip cursor={{ fill: "rgba(28,51,38,0.05)" }} formatter={(v: number, k: string) => [v.toFixed(3), SHORT[k] ?? k]}
            contentStyle={{ borderRadius: 10, border: "1px solid #dfe5de", fontSize: 12 }} />
          <Legend formatter={(k: string) => <span style={{ color: "#4b5d51", fontSize: 12 }}>{SHORT[k] ?? k}</span>} iconType="circle" iconSize={8} />
          {archs.map((a) => <Bar key={a} dataKey={a} fill={SERIES[a]} radius={[4, 4, 0, 0]} maxBarSize={26} />)}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function HistoryChart({ r, archs }: { r: EvalResults; archs: string[] }) {
  const data = useMemo(() => {
    const maxE = Math.max(...archs.map((a) => r.models![a].history?.length ?? 0));
    return Array.from({ length: maxE }, (_, i) => {
      const row: Record<string, number | null> = { epoch: i + 1 };
      archs.forEach((a) => { row[a] = r.models![a].history?.[i]?.val_macro_f1 ?? null; });
      return row;
    });
  }, [r, archs]);
  return (
    <>
    <div style={{ height: 220 }} role="img" aria-label="Line chart of validation macro F1 by epoch for each model">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -18 }}>
          <CartesianGrid vertical={false} stroke="#e8ece7" />
          <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: "#647168" }} tickLine={false} axisLine={{ stroke: "#c5cfc6" }} />
          <YAxis domain={[0.4, 1]} ticks={[0.4, 0.6, 0.8, 1]} tickFormatter={(v: number) => v.toFixed(1)} tick={{ fontSize: 11, fill: "#647168" }} axisLine={false} tickLine={false} />
          <Tooltip formatter={(v: number, k: string) => [v?.toFixed(3), SHORT[k] ?? k]} labelFormatter={(e) => `Epoch ${e}`}
            contentStyle={{ borderRadius: 10, border: "1px solid #dfe5de", fontSize: 12 }} />
          <Legend formatter={(k: string) => <span style={{ color: "#4b5d51", fontSize: 12 }}>{SHORT[k] ?? k}</span>} iconType="plainline" />
          {archs.map((a) => <Line key={a} dataKey={a} stroke={SERIES[a]} strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} />)}
        </LineChart>
      </ResponsiveContainer>
    </div>
    <p className="tiny faint" style={{ marginTop: 8 }}>The selected checkpoint is the epoch with the highest validation macro F1 (MobileNet head epochs are fast because features are cached).</p>
    </>
  );
}

function ReviewTradeoff({ r, archs, split }: { r: EvalResults; archs: string[]; split: string }) {
  return (
    <section className="card">
      <div className="card-head"><ShieldCheck size={16} aria-hidden="true" /><h2>The review trade-off</h2></div>
      <div className="card-body tradeoff">
        {archs.map((a) => {
          const m = r.models![a]; const s = m.splits[split].selective;
          return (
            <div key={a} className="tradeoff-item">
              <div className="row" style={{ gap: 8 }}>
                <span className="swatch" style={{ background: SERIES[a] }} aria-hidden="true" /><strong>{SHORT[a]}</strong>
                <span className="tiny faint">threshold {fmtScore(s.threshold)}, fixed on validation</span>
              </div>
              <div className="cover-bar" aria-hidden="true">
                <span style={{ width: `${s.coverage * 100}%` }} className="acc" />
                <span style={{ width: `${s.deferral_rate * 100}%` }} className="def" />
              </div>
              <p className="small">
                The model decides alone on <strong>{fmtPct(s.coverage, 0)}</strong> of the {s.n} test leaves and hands{" "}
                <strong>{fmtPct(s.deferral_rate, 0)}</strong> ({s.deferred}) to a person. Error drops from{" "}
                <strong>{fmtPct(s.overall_error ?? 0)}</strong> on all leaves to{" "}
                <strong>{s.accepted_error == null ? "—" : fmtPct(s.accepted_error)}</strong> on the accepted ones
                {s.deferred_error != null && <> (the deferred group's error is {fmtPct(s.deferred_error)})</>}.
              </p>
            </div>
          );
        })}
        <p className="tiny muted" style={{ gridColumn: "1 / -1" }}>
          <Info size={12} aria-hidden="true" style={{ verticalAlign: -2 }} /> {r.models![archs[0]].review.rule} The cost of
          deferral is human inspection time; the benefit is fewer unchecked errors. Scores are softmax outputs and are not calibrated probabilities.
        </p>
      </div>
    </section>
  );
}
