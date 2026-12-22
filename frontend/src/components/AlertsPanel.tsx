import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { BellRing, Check, CheckCircle2 } from "lucide-react";
import { getJSON, postJSON } from "../lib/api";
import type { AlertEvent } from "../lib/types";
import { fmtTime } from "../lib/format";

export function AlertsPanel({ plotId }: { plotId?: string }) {
  const qc = useQueryClient();
  const q = useQuery({
    queryKey: ["alerts", plotId ?? "all"],
    queryFn: () => getJSON<{ alerts: AlertEvent[] }>(`/api/alerts${plotId ? `?plot_id=${plotId}` : ""}`),
    refetchInterval: 15000,
  });
  const ack = useMutation({
    mutationFn: (id: number) => postJSON(`/api/alerts/${id}/ack`),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["alerts"] }); qc.invalidateQueries({ queryKey: ["plots"] }); },
  });
  const alerts = q.data?.alerts ?? [];
  const active = alerts.filter((a) => a.status === "active");
  const recent = alerts.filter((a) => a.status === "resolved").slice(0, 3);
  return (
    <section className="card" id="alerts" aria-label="Alerts">
      <div className="card-head">
        <BellRing size={16} aria-hidden="true" />
        <h2>Alerts</h2>
        <span className="spacer" />
        <span className={`chip ${active.length ? "warn" : "ok"}`}>{active.length ? `${active.length} active` : "None active"}</span>
      </div>
      <div className="card-body stack">
        {active.length === 0 && <p className="small muted">No sensor rule is currently triggered.</p>}
        {active.map((a) => (
          <div key={a.id} className="alert-item appear">
            <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start" }}>
              <div>
                <strong>{a.title}</strong> <span className="faint small">· {a.plot_name} · raised {fmtTime(a.raised_at)}</span>
                <div className="small muted">
                  {a.consecutive_required} consecutive readings {a.comparator === ">=" ? "≥" : "≤"} {a.threshold}{a.unit}:{" "}
                  <span className="num">{a.trigger_values.map((t) => `${t.value.toFixed(1)}${a.unit}`).join(" → ")}</span>
                </div>
                <div className="tiny faint">Illustrative threshold · {a.source === "simulated" ? "simulated sensors" : "device sensors"}</div>
              </div>
              {a.acknowledged_at ? (
                <span className="chip" title="Acknowledged: seen by a person. The condition is still active until readings recover.">
                  <Check size={13} aria-hidden="true" /> Acknowledged
                </span>
              ) : (
                <button className="btn small" onClick={() => ack.mutate(a.id)} disabled={ack.isPending}>Acknowledge</button>
              )}
            </div>
          </div>
        ))}
        {recent.length > 0 && (
          <div className="resolved">
            <span className="upper">Recently resolved</span>
            {recent.map((a) => (
              <div key={a.id} className="small muted row" style={{ gap: 6 }}>
                <CheckCircle2 size={13} aria-hidden="true" style={{ color: "var(--green)" }} />
                {a.title} · {a.plot_name} · {fmtTime(a.raised_at)}–{fmtTime(a.resolved_at)}
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
