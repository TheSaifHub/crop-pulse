import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, FileDown, ImageOff, SplitSquareHorizontal } from "lucide-react";
import { getJSON } from "../lib/api";
import type { AnyScan, Recommendation, RejectedScan, Snapshot } from "../lib/types";
import { fmtDateTime, fmtScore, fmtTime } from "../lib/format";
import { ReviewChip } from "../components/StatusChips";
import { ValidationChip } from "../components/ValidationResult";
import { useApp } from "../lib/context";
import { LevelChip } from "../components/Recommendation";

const LABELS = ["Healthy", "Early blight", "Late blight", "Leaf mold"];
const PLOTS: Record<string, string> = { "gh-a": "Greenhouse A", "gh-b": "Greenhouse B" };
type Side = Snapshot & { recommendation: Recommendation };
type SavedComparison = { id: string; created_at: string; scan_id: string; before: Side; after: Side; report_url: string; withheld: boolean; scan: AnyScan | null };

function Seg<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: [T, string][]; onChange: (v: T) => void }) {
  const id = useId();
  return (
    <div className="filter">
      <label className="upper" htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value as T)}>
        {options.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
      </select>
    </div>
  );
}

function sensorSummary(snap: Snapshot | null): { text: string; warn: boolean } {
  if (!snap) return { text: "No snapshot", warn: false };
  if (snap.freshness !== "live") return { text: snap.freshness === "stale" ? "Sensors stale" : "No readings", warn: false };
  const active = snap.rules.filter((r) => r.active).map((r) => r.title);
  if (active.length) return { text: active.join(", "), warn: true };
  const rh = snap.latest?.humidity_pct;
  return { text: `No rule triggered${rh != null ? ` · RH ${rh.toFixed(0)}%` : ""}`, warn: false };
}

function RejectedRow({ s }: { s: RejectedScan }) {
  return (
    <li className="hist-row rejected">
      <Link to={`/scan/${s.id}`} className="hist-thumb" aria-label={`Open photo: ${s.validation.title}`}>
        {s.image_url && <img src={s.image_url} alt="" loading="lazy" decoding="async" width={56} height={56} />}
      </Link>
      <div className="hist-result">
        <Link to={`/scan/${s.id}`} className="hist-label">No disease result</Link>
        <div className="row wrap" style={{ gap: 6 }}><ValidationChip validation={s.validation} /></div>
      </div>
      <div className="hist-meta small">
        <strong>{PLOTS[s.plot_id] ?? s.plot_id}</strong>
        <span className="muted">{fmtDateTime(s.created_at)}</span>
        <span className="tiny faint">{s.origin === "sample" ? "Sample tray" : s.origin === "camera" ? "Camera" : "Upload"}</span>
      </div>
      <div className="hist-sensor small"><span className="muted">{s.validation.reasons[0] ?? "—"}</span></div>
      <div className="hist-actions">
        <a className="btn small" href={`${s.report_url}?download=1`} title="Download validation report" aria-label="Download validation report">
          <FileDown size={14} aria-hidden="true" /> <span className="hide-md">PDF</span>
        </a>
      </div>
    </li>
  );
}

export default function HistoryPage() {
  const [tab, setTab] = useState<"scans" | "comparisons">("scans");
  const { plotId, setPlotId } = useApp();
  const [plot, setPlot] = useState("all");
  // Header and filter agree: choosing a plot in either one selects it in both. "All plots" stays available.
  const lastPlot = useRef(plotId);
  useEffect(() => {
    if (lastPlot.current !== plotId) setPlot(plotId);
    lastPlot.current = plotId;
  }, [plotId]);
  const choosePlot = (p: string) => {
    setPlot(p);
    if (p !== "all") setPlotId(p);
  };
  const [check, setCheck] = useState("all");
  const [label, setLabel] = useState("all");
  const [status, setStatus] = useState("all");
  const [origin, setOrigin] = useState("all");
  const qs = useMemo(() => {
    const p = new URLSearchParams();
    if (plot !== "all") p.set("plot_id", plot);
    if (label !== "all") p.set("label", label);
    if (status !== "all") p.set("status", status);
    if (origin !== "all") p.set("origin", origin);
    if (check !== "all") p.set("check", check);
    return p.toString();
  }, [plot, label, status, origin, check]);
  const scans = useQuery({ queryKey: ["scans", qs], queryFn: () => getJSON<{ scans: AnyScan[] }>(`/api/scans?${qs}`), enabled: tab === "scans" });
  const comps = useQuery({ queryKey: ["comparisons", "all"], queryFn: () => getJSON<{ comparisons: SavedComparison[] }>("/api/comparisons"), enabled: tab === "comparisons" });
  const filtered = plot !== "all" || label !== "all" || status !== "all" || origin !== "all" || check !== "all";

  return (
    <div className="history">
      <div className="history-bar">
        <div className="seg" role="tablist" aria-label="History view">
          <button role="tab" aria-selected={tab === "scans"} aria-pressed={tab === "scans"} onClick={() => setTab("scans")}>Scans</button>
          <button role="tab" aria-selected={tab === "comparisons"} aria-pressed={tab === "comparisons"} onClick={() => setTab("comparisons")}>Saved comparisons</button>
        </div>
        {tab === "scans" && (
          <div className="filters">
            <Seg label="Plot" value={plot} onChange={choosePlot} options={[["all", "All plots"], ["gh-a", "Greenhouse A"], ["gh-b", "Greenhouse B"]]} />
            <Seg label="Input check" value={check} onChange={setCheck} options={[["all", "Any"], ["supported", "Supported"], ["rejected", "Not supported (all)"], ["unsupported_crop", "Unsupported crop"], ["invalid_image", "Invalid image"], ["poor_quality", "Poor quality"], ["unable_to_verify", "Unable to verify"]]} />
            <Seg label="Predicted" value={label} onChange={setLabel} options={[["all", "All classes"], ...LABELS.map((l) => [l, l] as [string, string])]} />
            <Seg label="Review" value={status} onChange={setStatus} options={[["all", "Any"], ["needs_review", "Needs review"], ["accepted", "Above threshold"]]} />
            <Seg label="Source" value={origin} onChange={setOrigin} options={[["all", "Any"], ["sample", "Sample tray"], ["upload", "Upload"], ["camera", "Camera"]]} />
            {filtered && <button className="btn small ghost" onClick={() => { setPlot("all"); setLabel("all"); setStatus("all"); setOrigin("all"); setCheck("all"); }}>Clear filters</button>}
          </div>
        )}
      </div>

      {tab === "scans" && (
        <section className="card" aria-label="Scan history">
          {scans.isLoading && <div className="skeleton" style={{ height: 200 }} />}
          {scans.data && scans.data.scans.length === 0 && (
            <div className="empty">
              <ImageOff size={22} aria-hidden="true" />
              <p className="small muted">{filtered ? "No scans match these filters." : "No scans yet. Analyse a leaf to start the record."}</p>
              {!filtered && <Link className="btn primary" to="/scan">Go to Leaf scan</Link>}
            </div>
          )}
          {scans.data && scans.data.scans.length > 0 && (
            <>
              <div className="hist-head" aria-hidden="true">
                <span />
                <span>Result</span>
                <span>Plot · time</span>
                <span>Sensors at scan time</span>
                <span />
              </div>
              <ul className="hist-list">
                {scans.data.scans.map((s) => {
                  if (s.kind === "rejected") return <RejectedRow key={s.id} s={s} />;
                  const sens = sensorSummary(s.snapshot);
                  return (
                    <li key={s.id} className="hist-row">
                      <Link to={`/scan/${s.id}`} className="hist-thumb" aria-label={`Open scan of ${s.predicted_label}`}>
                        <img src={s.image_url} alt="" loading="lazy" decoding="async" width={56} height={56} />
                      </Link>
                      <div className="hist-result">
                        <Link to={`/scan/${s.id}`} className="hist-label">{s.predicted_label} <span className="num muted">{fmtScore(s.top_score)}</span></Link>
                        <div className="row wrap" style={{ gap: 6 }}>
                          <ReviewChip status={s.review_status} />
                          {s.reference_label && <span className={`chip ${s.reference_label === s.predicted_label ? "ok" : "warn"}`}>Ref: {s.reference_label}</span>}
                        </div>
                      </div>
                      <div className="hist-meta small">
                        <strong>{PLOTS[s.plot_id] ?? s.plot_id}</strong>
                        <span className="muted">{fmtDateTime(s.created_at)}</span>
                        <span className="tiny faint">{s.origin === "sample" ? "Sample tray" : s.origin === "camera" ? "Camera" : "Upload"}</span>
                      </div>
                      <div className={`hist-sensor small ${sens.warn ? "warn" : ""}`}>
                        <span>{sens.text}</span>
                        {s.snapshot && <span className="tiny faint">{s.snapshot.source === "simulated" ? "Simulated" : "Device"}{s.snapshot.scenario ? ` · ${s.snapshot.scenario.replace(/_/g, " ")}` : ""}</span>}
                      </div>
                      <div className="hist-actions">
                        <Link className="btn small" to={`/compare/${s.id}`} title="Compare conditions">
                          <SplitSquareHorizontal size={14} aria-hidden="true" />
                          <span className="hide-md">Compare</span>
                          {!!s.comparison_count && <span className="count-badge num" aria-label={`${s.comparison_count} saved comparisons`}>{s.comparison_count}</span>}
                        </Link>
                        <a className="btn small" href={`${s.report_url}?download=1`} title="Download PDF report" aria-label="Download PDF report">
                          <FileDown size={14} aria-hidden="true" /> <span className="hide-md">PDF</span>
                        </a>
                      </div>
                    </li>
                  );
                })}
              </ul>
              <p className="tiny faint hist-foot">{scans.data.scans.length} scan{scans.data.scans.length === 1 ? "" : "s"} · newest first · times in your local time zone · stored scores are never recomputed</p>
            </>
          )}
        </section>
      )}

      {tab === "comparisons" && (
        <section className="card" aria-label="Saved comparisons">
          {comps.data && comps.data.comparisons.length === 0 && (
            <div className="empty"><p className="small muted">No saved comparisons yet. Use Compare conditions on a scan and choose Save comparison.</p></div>
          )}
          <ul className="hist-list">
            {comps.data?.comparisons.map((c) => (
              <li key={c.id} className="cmp-row">
                {c.scan && (
                  <Link to={`/compare/${c.scan_id}`} className="hist-thumb">{c.scan.image_url && <img src={c.scan.image_url} alt="" loading="lazy" />}</Link>
                )}
                <div className="hist-result">
                  {c.scan?.kind === "rejected" ? <span><ValidationChip validation={c.scan.validation} /></span> : (
                    <span className="hist-label">{c.scan?.predicted_label ?? "Scan removed"} {c.scan && <span className="num muted">{fmtScore(c.scan.top_score)}</span>}</span>
                  )}
                  <span className="tiny faint">Saved {fmtDateTime(c.created_at)} · {PLOTS[c.before.plot_id] ?? c.before.plot_id}</span>
                </div>
                <div className="cmp-flow">
                  <div><span className="tiny faint">{fmtTime(c.before.taken_at, false)} · {c.before.scenario?.replace(/_/g, " ") ?? "—"}</span><LevelChip level={c.before.recommendation.level} /></div>
                  <ArrowRight size={16} aria-hidden="true" className="faint" />
                  <div><span className="tiny faint">{fmtTime(c.after.taken_at, false)} · {c.after.scenario?.replace(/_/g, " ") ?? "—"}</span><LevelChip level={c.after.recommendation.level} /></div>
                </div>
                <div className="hist-actions">
                  <Link className="btn small" to={`/compare/${c.scan_id}`}>Open</Link>
                  {!c.withheld && <a className="btn small" href={`${c.report_url}?download=1`} aria-label="Download comparison PDF"><FileDown size={14} aria-hidden="true" /> <span className="hide-md">PDF</span></a>}
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
