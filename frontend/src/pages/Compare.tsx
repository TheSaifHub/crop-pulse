import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowRight, ArrowUp, CheckCircle2, FileDown, History, Lock, Save, ScanLine } from "lucide-react";
import { getJSON, postJSON } from "../lib/api";
import { useApp } from "../lib/context";
import { useScan } from "../lib/hooks";
import type { Recommendation, RuleStatus, Snapshot } from "../lib/types";
import { fmtDateTime, fmtScore, fmtTime } from "../lib/format";
import { ReviewChip, SourceBadge } from "../components/StatusChips";
import { ScenarioControl } from "../components/ScenarioControl";
import { RecommendationView } from "../components/Recommendation";
import { RuleDots } from "../components/MetricCard";
import { ValidationPanel } from "../components/ValidationResult";
import { usePlots } from "../lib/live";
import { useToast } from "../components/Toasts";

type Side = Snapshot & { recommendation: Recommendation };
type Live = { scan_id: string; before: Side; current: Side };
type Saved = { id: string; created_at: string; before: Side; after: Side; report_url: string };

const ROWS: { key: "temperature_c" | "humidity_pct" | "soil_moisture_pct"; label: string; unit: string }[] = [
  { key: "temperature_c", label: "Temperature", unit: "°C" },
  { key: "humidity_pct", label: "Relative humidity", unit: "%" },
  { key: "soil_moisture_pct", label: "Soil moisture", unit: "%" },
];

export default function ComparePage() {
  const { scanId: routeId } = useParams();
  const { scanId: ctxId, pinScan, plotId } = useApp();
  const plots = usePlots();
  const plot = plots.data?.plots.find((p) => p.id === plotId);
  // An explicit link wins; otherwise the selected plot's pinned scan, else its latest supported scan.
  const id = routeId ?? ctxId ?? plot?.latest_scan?.id ?? undefined;
  const navigate = useNavigate();
  const scan = useScan(id);
  const qc = useQueryClient();
  const toast = useToast();
  const opened = scan.data;
  const supported = opened?.kind === "scan";
  useEffect(() => {
    if (routeId && opened?.id === routeId) pinScan({ id: opened.id, plot_id: opened.plot_id });
  }, [routeId, opened?.id, opened?.plot_id, pinScan]);

  const live = useQuery({
    queryKey: ["compare-live", id],
    queryFn: () => getJSON<Live>(`/api/compare/live?scan_id=${id}`),
    enabled: !!id && supported,
    refetchInterval: 4000,
  });
  const saved = useQuery({
    queryKey: ["comparisons", id],
    queryFn: () => getJSON<{ comparisons: Saved[] }>(`/api/comparisons?scan_id=${id}`),
    enabled: !!id && supported,
  });
  const save = useMutation({
    mutationFn: () => postJSON<Saved>("/api/comparisons", { scan_id: id }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["comparisons", id] });
      toast({ tone: "ok", title: "Comparison saved", body: "Both snapshots and recommendations are stored unchanged." });
    },
    onError: (e: Error) => toast({ tone: "warn", title: "Not saved", body: e.message }),
  });

  // Briefly highlight the recommendation when its level changes.
  const lastLevel = useRef<string | undefined>();
  const [pulse, setPulse] = useState(false);
  const level = live.data?.current.recommendation.level;
  useEffect(() => {
    if (lastLevel.current && level && lastLevel.current !== level) {
      setPulse(true);
      const t = window.setTimeout(() => setPulse(false), 1300);
      return () => window.clearTimeout(t);
    }
    lastLevel.current = level;
  }, [level]);
  useEffect(() => { lastLevel.current = level; }, [level]);

  if (!id || scan.isError)
    return (
      <div className="empty" style={{ maxWidth: 640 }}>
        <h2>No scan pinned{plot ? ` in ${plot.name}` : ""}</h2>
        <p className="small muted">Compare conditions keeps one leaf scan fixed while the simulated sensor readings change. Analyse a leaf first.</p>
        <button className="btn primary" onClick={() => navigate("/scan")}><ScanLine size={16} aria-hidden="true" /> Go to Leaf scan</button>
      </div>
    );
  if (opened?.kind === "rejected")
    return (
      <div className="stack" style={{ maxWidth: 640 }}>
        <div className="card card-pad">
          <h2>Comparison unavailable</h2>
          <p className="small muted" style={{ marginBottom: 14 }}>
            Conditions are compared only for photos verified as a supported tomato leaf.{" "}
            {plot?.latest_scan && <Link to={`/compare/${plot.latest_scan.id}`}>Open the latest supported scan in {plot.name}</Link>}
          </p>
          <ValidationPanel scan={opened} />
        </div>
      </div>
    );
  const s = opened;
  const l = live.data;
  const lastSaved = saved.data?.comparisons[0];

  return (
    <div className="compare">
      <section className="card pinned">
        {s ? (
          <>
            <div className="pinned-img">
              <img src={s.gradcam ? s.gradcam.crop_url : s.image_url} alt="Pinned leaf photo" />
              {s.gradcam && !s.gradcam.flat && <img className="pinned-cam" src={s.gradcam.heatmap_url} alt="" aria-hidden="true" />}
            </div>
            <div className="pinned-body">
              <div className="row wrap" style={{ gap: 8 }}>
                <span className="upper"><Lock size={11} aria-hidden="true" style={{ verticalAlign: -1 }} /> Pinned scan{s && plots.data ? ` · ${plots.data.plots.find((p) => p.id === s.plot_id)?.name}` : ""} · image evidence frozen</span>
              </div>
              <div className="row wrap" style={{ gap: 10, alignItems: "baseline" }}>
                <span className="pinned-label">{s.predicted_label}</span>
                <span className="num muted">{fmtScore(s.top_score)}</span>
                <ReviewChip status={s.review_status} threshold={s.review_threshold} />
              </div>
              <div className="score-inline" aria-label="Model scores">
                {s.scores.map((x, i) => (
                  <span key={x.label} className={i === 0 ? "top" : ""}>{x.label} <b className="num">{fmtScore(x.score)}</b></span>
                ))}
              </div>
              <span className="tiny faint">Scanned {fmtDateTime(s.created_at)} · <span className="mono">{s.model.version}</span> · scores are never changed by sensor data</span>
            </div>
          </>
        ) : <div className="skeleton" style={{ height: 120, width: "100%" }} />}
        <div className="pinned-controls">
          <ScenarioControl plotId={s?.plot_id ?? plotId} compact />
        </div>
      </section>

      {live.isError && <div className="notice warn">{(live.error as Error).message}</div>}
      {l && (
        <div className="compare-grid">
          <SnapshotColumn title="At scan time" subtitle={`Frozen ${fmtTime(l.before.taken_at)}`} side={l.before} frozen />
          <div className="compare-arrow" aria-hidden="true"><ArrowRight size={20} /></div>
          <SnapshotColumn title="Now" subtitle="Updates with every reading" side={l.current} before={l.before} pulse={pulse} />
        </div>
      )}

      <section className="card card-pad compare-actions">
        <div className="row wrap" style={{ gap: 10 }}>
          <button className="btn primary" onClick={() => save.mutate()} disabled={save.isPending || !l}>
            <Save size={15} aria-hidden="true" /> Save comparison
          </button>
          {lastSaved && (
            <>
              <span className="chip ok appear"><CheckCircle2 size={13} aria-hidden="true" /> Saved {fmtTime(lastSaved.created_at)} ({saved.data!.comparisons.length})</span>
              <a className="btn" href={lastSaved.report_url} target="_blank" rel="noreferrer"><FileDown size={15} aria-hidden="true" /> Export PDF</a>
            </>
          )}
          <Link className="btn ghost" to="/history"><History size={15} aria-hidden="true" /> Scan history</Link>
        </div>
        <p className="tiny faint">
          Saving freezes a second timestamped snapshot next to the original. Sensor rules are evaluated separately from the image model; the simulator never changes or improves disease scores.
        </p>
      </section>
    </div>
  );
}

function SnapshotColumn({ title, subtitle, side, before, frozen, pulse }: {
  title: string; subtitle: string; side: Side; before?: Side; frozen?: boolean; pulse?: boolean;
}) {
  const latest = side.latest;
  return (
    <section className={`card snapcol ${frozen ? "frozen" : "live"}`} aria-label={`${title} sensor snapshot`}>
      <div className="card-head">
        <h2>{title}</h2>
        <span className="tiny faint">{subtitle}</span>
        <span className="spacer" />
        <SourceBadge source={side.source} />
      </div>
      <div className="card-body stack">
        <div className="row wrap" style={{ gap: 6 }}>
          {side.scenario && <span className="chip">Scenario: {side.scenario.replace(/_/g, " ")}</span>}
          <span className={`chip ${side.freshness === "live" ? "ok" : "stale"}`}>
            {side.freshness === "live" ? `Reading ${fmtTime(latest?.ts)}` : side.freshness === "stale" ? `Stale · last ${fmtTime(latest?.ts)}` : "No readings"}
          </span>
        </div>
        <table className="table readings-table">
          <tbody>
            {ROWS.map((r) => {
              const v = latest?.[r.key] ?? null;
              const b = before?.latest?.[r.key] ?? null;
              const delta = v != null && b != null ? v - b : null;
              const rule = side.rules.find((x) => x.metric === r.key);
              return (
                <tr key={r.key} className={rule?.active ? "row-flag" : ""}>
                  <td>{r.label}</td>
                  <td className="r"><span className="num reading-v">{v == null ? "—" : v.toFixed(1)}</span> <span className="faint">{r.unit}</span></td>
                  <td className="r delta">
                    {delta != null && Math.abs(delta) >= 0.5 && (
                      <span className={`num ${delta > 0 ? "up" : "down"}`}>
                        {delta > 0 ? <ArrowUp size={12} aria-hidden="true" /> : <ArrowDown size={12} aria-hidden="true" />}
                        {Math.abs(delta).toFixed(1)}
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {side.rules.map((r) => <RuleLine key={r.rule} rule={r} live={!frozen} />)}
        <RecommendationView rec={side.recommendation} title={frozen ? "Recommendation then" : "Recommendation now"} highlight={pulse} />
      </div>
    </section>
  );
}

function RuleLine({ rule, live }: { rule: RuleStatus; live: boolean }) {
  const sym = rule.comparator === ">=" ? "≥" : "≤";
  let text: string;
  if (rule.active) text = `${rule.title}: alert active — ${rule.required} consecutive readings ${sym} ${rule.threshold}${rule.unit}`;
  else if (rule.count === 1)
    text = `${rule.title}: 1 reading ${sym} ${rule.threshold}${rule.unit}. One outlying reading can be a sensor blip or an open door, so the rule waits for ${rule.required} in a row.`;
  else if (rule.count > 1) text = `${rule.title}: ${rule.count} of ${rule.required} consecutive readings ${sym} ${rule.threshold}${rule.unit} — ${rule.required - rule.count} more to confirm.`;
  else text = `${rule.title}: no reading ${sym} ${rule.threshold}${rule.unit} in the current run.`;
  return (
    <div className={`rule-line ${rule.active ? "warn" : rule.count > 0 ? "counting" : ""} ${live ? "" : "frozen"}`}>
      <RuleDots count={rule.active ? rule.required : rule.count} required={rule.required} />
      <span className="small">{text}</span>
    </div>
  );
}
