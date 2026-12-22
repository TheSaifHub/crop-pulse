import { Activity, Camera, CircleHelp, ClipboardCheck, ListChecks } from "lucide-react";
import type { Recommendation } from "../lib/types";

const SRC_ICON = { photo: Camera, sensor: Activity, system: CircleHelp } as const;
const LEVEL_TEXT: Record<Recommendation["level"], string> = {
  routine: "Routine",
  unknown: "Check link",
  check: "Check",
  inspect: "Inspect",
  inspect_first: "Inspect first",
};

export function LevelChip({ level }: { level: Recommendation["level"] }) {
  const tone = level === "inspect_first" || level === "inspect" ? "warn" : level === "unknown" ? "stale" : "ok";
  return <span className={`chip ${tone}`}>{level === "routine" ? <ClipboardCheck size={13} aria-hidden="true" /> : <ListChecks size={13} aria-hidden="true" />} {LEVEL_TEXT[level]}</span>;
}

export function RecommendationView({ rec, title = "Next inspection steps", highlight }: { rec: Recommendation; title?: string; highlight?: boolean }) {
  return (
    <div className={`rec ${highlight ? "rec-highlight" : ""} rec-${rec.level}`}>
      <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
        <span className="upper">{title}</span>
        <LevelChip level={rec.level} />
      </div>
      <p className="rec-headline">{rec.headline}</p>
      {rec.reasons.length > 0 && (
        <ul className="rec-reasons">
          {rec.reasons.map((r, i) => {
            const Icon = SRC_ICON[r.source as keyof typeof SRC_ICON] ?? CircleHelp;
            return <li key={i}><Icon size={14} aria-hidden="true" /><span>{r.text}</span></li>;
          })}
        </ul>
      )}
      <ol className="rec-checklist">
        {rec.checklist.map((c) => <li key={c.id}><span className={`src src-${c.source}`}>{c.source}</span>{c.text}</li>)}
      </ol>
    </div>
  );
}
