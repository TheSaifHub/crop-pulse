import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, ScanLine } from "lucide-react";
import { getJSON } from "../lib/api";
import { useApp } from "../lib/context";
import { useScan } from "../lib/hooks";
import { useAge, usePlots } from "../lib/live";
import type { Reading } from "../lib/types";
import { MetricCard } from "../components/MetricCard";
import { AlertsPanel } from "../components/AlertsPanel";
import { ScenarioControl } from "../components/ScenarioControl";
import { ResetSession } from "../components/ResetSession";
import { LevelChip } from "../components/Recommendation";
import { FreshnessChip, freshnessOf } from "../components/Freshness";
import { ReviewChip, SourceBadge } from "../components/StatusChips";
import { ScoreBars } from "../components/ScoreBars";
import { fmtDateTime, fmtTime } from "../lib/format";

export function useReadings(plotId: string) {
  return useQuery({
    queryKey: ["readings", plotId],
    queryFn: () => getJSON<{ readings: Reading[] }>(`/api/plots/${plotId}/readings?limit=90`),
    refetchInterval: 15000,
  });
}

export default function OverviewPage() {
  const { plotId, setPlotId } = useApp();
  const plots = usePlots();
  const readings = useReadings(plotId);
  const plot = plots.data?.plots.find((p) => p.id === plotId);
  const age = useAge(plot?.latest?.ts);
  if (!plots.data || !plot) return <div className="skeleton" style={{ height: 320 }} />;
  const stale = freshnessOf(age, plots.data.stale_after_s) !== "live";
  const rows = readings.data?.readings ?? [];
  const ruleFor = (metric: string) => plot.rules.find((r) => r.metric === metric);
  const queue = [...plots.data.plots].sort((a, b) => a.queue_rank - b.queue_rank);

  return (
    <div className="overview">
      <section className="card plot-hero">
        <div className="plot-hero-main">
          <div className="row wrap" style={{ gap: 8 }}>
            <h2 className="plot-name">{plot.name}</h2>
            <span className="faint small">{plot.crop} · demo plot</span>
          </div>
          <div className="row wrap" style={{ gap: 8 }}>
            <SourceBadge source={plot.source} />
            <FreshnessChip ts={plot.latest?.ts} staleAfter={plots.data.stale_after_s} />
            {plot.scenario && <span className="chip">Scenario: {plots.data.scenarios[plot.scenario]}</span>}
          </div>
        </div>
        <Link to="/scan" className="btn accent large scan-cta">
          <ScanLine size={18} aria-hidden="true" /> Scan a leaf
        </Link>
      </section>

      {stale && (
        <div className="notice stale appear" role="status">
          <span>
            <strong>Current environment unknown.</strong>{" "}
            {plot.latest ? `The last reading arrived at ${fmtTime(plot.latest.ts)}; values below are not current.` : "No readings have arrived yet."}{" "}
            Missing readings are shown as gaps, never as zero.
          </span>
        </div>
      )}

      <div className="metrics">
        <MetricCard metric="temperature_c" readings={rows} stale={stale} />
        <MetricCard metric="humidity_pct" readings={rows} rule={ruleFor("humidity_pct")} stale={stale} />
        <MetricCard metric="soil_moisture_pct" readings={rows} rule={ruleFor("soil_moisture_pct")} stale={stale} />
      </div>
      <p className="tiny faint rules-note">{plots.data.rules_note} New simulated reading every {plots.data.interval_s} s; data is marked stale after {plots.data.stale_after_s} s without one.</p>

      <div className="overview-grid">
        <LatestScan scanId={plot.latest_scan?.id} plotName={plot.name} />
        <section className="card" aria-label="Inspection queue">
          <div className="card-head"><h2>Inspection queue</h2><span className="spacer" /><span className="tiny faint">photo + sensors</span></div>
          <div className="card-body queue">
            {queue.map((p) => (
              <button key={p.id} className={`queue-item ${p.id === plotId ? "current" : ""}`} onClick={() => setPlotId(p.id)}
                aria-label={`Select ${p.name}`}>
                <span className="queue-rank num">{p.queue_rank}</span>
                <span className="grow">
                  <span className="row" style={{ gap: 8, justifyContent: "space-between" }}>
                    <strong>{p.name}</strong>
                    <LevelChip level={p.recommendation.level} />
                  </span>
                  <span className="small muted queue-headline">{p.recommendation.headline}</span>
                  {p.recommendation.reasons.map((r, i) => <span key={i} className="tiny faint queue-reason">{r.text}</span>)}
                </span>
              </button>
            ))}
          </div>
        </section>
        <div className="overview-side">
        <section className="card card-pad" aria-label="Demo controls">
          <ScenarioControl plotId={plotId} />
          <p className="tiny faint" style={{ marginTop: 10 }}>
            Applies to {plot.name} only, the plot selected at the top. Controls change simulated readings only — never image scores.
          </p>
          <div className="demo-reset"><ResetSession /></div>
        </section>
          <AlertsPanel />
        </div>
      </div>
    </div>
  );
}

function LatestScan({ scanId, plotName }: { scanId?: string; plotName: string }) {
  const scan = useScan(scanId);
  const s = scan.data?.kind === "scan" ? scan.data : undefined;
  return (
    <section className="card" aria-label="Latest leaf scan">
      <div className="card-head"><h2>Latest leaf result</h2><span className="spacer" />{s && <span className="tiny faint">{fmtDateTime(s.created_at)}</span>}</div>
      <div className="card-body">
        {s ? (
          <div className="latest">
            <Link to={`/scan/${s.id}`} className="latest-img" aria-label="Open the latest scan"><img src={s.image_url} alt={`Leaf photo from ${plotName}`} /></Link>
            <div className="latest-body">
              <span className="latest-label">{s.predicted_label}</span>
              <ReviewChip status={s.review_status} threshold={s.review_threshold} />
              <ScoreBars scores={s.scores.slice(0, 2)} compact />
              <Link className="btn small" to={`/scan/${s.id}`}>Open result <ArrowRight size={14} aria-hidden="true" /></Link>
            </div>
          </div>
        ) : scanId ? <div className="skeleton" style={{ height: 150 }} /> : (
          <div className="latest-empty">
            <ScanLine size={24} strokeWidth={1.6} aria-hidden="true" />
            <p className="small muted">No verified leaf scan in {plotName} yet.</p>
            <Link className="btn small" to="/scan">Go to Leaf scan</Link>
          </div>
        )}
      </div>
    </section>
  );
}
