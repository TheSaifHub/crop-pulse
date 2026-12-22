import type { EvalResults } from "../pages/Evaluation";

/** Research extensions (risk–coverage, McNemar, calibration, robustness, attention). Filled from research.json. */
export function ResearchPanels({ r }: { r: EvalResults; archs: string[] }) {
  if (!r.research) return null;
  return null;
}
