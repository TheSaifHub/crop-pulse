import { fmtScore } from "../lib/format";

/** The top model score as a ring, with the review threshold marked. A score, not a probability of disease. */
export function ScoreRing({ score, threshold, review }: { score: number; threshold: number; review: boolean }) {
  const r = 42;
  const c = 2 * Math.PI * r;
  const a = threshold * 2 * Math.PI - Math.PI / 2;
  const at = (d: number) => [50 + Math.cos(a) * d, 50 + Math.sin(a) * d];
  const [x1, y1] = at(35.5);
  const [x2, y2] = at(48.5);
  return (
    <div className={`ring ${review ? "review" : ""}`} title={`Top model score ${fmtScore(score)}; review threshold ${fmtScore(threshold)}`}>
      <svg viewBox="0 0 100 100" aria-hidden="true">
        <circle cx={50} cy={50} r={r} className="ring-track" />
        <circle cx={50} cy={50} r={r} className="ring-fill" strokeDasharray={`${c * score} ${c}`} transform="rotate(-90 50 50)" />
        <line x1={x1} y1={y1} x2={x2} y2={y2} className="ring-mark" />
      </svg>
      <div className="ring-text"><span className="result-score num">{fmtScore(score)}</span><span className="ring-cap">model score</span></div>
    </div>
  );
}
