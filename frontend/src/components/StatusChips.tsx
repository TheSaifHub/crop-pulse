import { AlertTriangle, CheckCircle2, CircleSlash, FlaskConical, Radio } from "lucide-react";
import { fmtScore } from "../lib/format";

export function ReviewChip({ status, threshold }: { status: "accepted" | "needs_review"; threshold?: number }) {
  if (status === "needs_review")
    return (
      <span className="chip warn" title={threshold != null ? `Top score below review threshold ${fmtScore(threshold)}` : undefined}>
        <AlertTriangle size={14} aria-hidden="true" /> Needs review
      </span>
    );
  return (
    <span className="chip ok" title={threshold != null ? `Top score at or above review threshold ${fmtScore(threshold)}` : undefined}>
      <CheckCircle2 size={14} aria-hidden="true" /> Above review threshold
    </span>
  );
}

export function SourceBadge({ source }: { source: "simulated" | "device" }) {
  return source === "simulated" ? (
    <span className="chip sim" title="Readings come from the built-in deterministic simulator, not physical sensors">
      <FlaskConical size={14} aria-hidden="true" /> Simulated sensors
    </span>
  ) : (
    <span className="chip device" title="Readings posted by registered field devices">
      <Radio size={14} aria-hidden="true" /> Device sensors
    </span>
  );
}

export function PilotChip() {
  return (
    <span className="chip pilot" title="Quick profile: small balanced subset; results are pilot results">
      Pilot model
    </span>
  );
}

export function UnknownChip({ text = "Environment unknown" }: { text?: string }) {
  return (
    <span className="chip stale">
      <CircleSlash size={14} aria-hidden="true" /> {text}
    </span>
  );
}
