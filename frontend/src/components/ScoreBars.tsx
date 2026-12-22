import type { Score } from "../lib/types";
import { fmtScore } from "../lib/format";

export function ScoreBars({ scores, threshold, compact = false }: { scores: Score[]; threshold?: number; compact?: boolean }) {
  return (
    <div className={`scorebars ${compact ? "compact" : ""}`} role="list" aria-label="Model scores per class">
      {scores.map((s, i) => (
        <div key={s.label} className={`scorebar ${i === 0 ? "top" : ""}`} role="listitem">
          <div className="scorebar-label">
            <span>{s.label}</span>
            <span className="num">{fmtScore(s.score)}</span>
          </div>
          <div className="scorebar-track" aria-hidden="true">
            <div className="scorebar-fill" style={{ width: `${Math.max(0.6, s.score * 100)}%` }} />
            {threshold != null && i === 0 && (
              <div className="scorebar-threshold" style={{ left: `${threshold * 100}%` }} title={`Review threshold ${fmtScore(threshold)}`} />
            )}
          </div>
        </div>
      ))}
    </div>
  );
}
