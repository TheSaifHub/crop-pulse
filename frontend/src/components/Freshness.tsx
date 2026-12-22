import { useAge } from "../lib/live";
import { fmtAge, fmtTime } from "../lib/format";

export function freshnessOf(age: number | null, staleAfter: number): "live" | "stale" | "none" {
  if (age == null) return "none";
  return age <= staleAfter ? "live" : "stale";
}

export function FreshnessChip({ ts, staleAfter }: { ts: string | null | undefined; staleAfter: number }) {
  const age = useAge(ts);
  const f = freshnessOf(age, staleAfter);
  if (f === "none")
    return <span className="chip stale"><span className="live-dot stale" aria-hidden="true" /> No readings yet</span>;
  if (f === "stale")
    return (
      <span className="chip stale" title={`No reading for more than ${staleAfter} s`}>
        <span className="live-dot stale" aria-hidden="true" /> Stale · last {fmtTime(ts)} ({fmtAge(age)})
      </span>
    );
  return (
    <span className="chip ok" title={`Latest reading ${fmtTime(ts)}`}>
      <span className="live-dot" aria-hidden="true" /> Live · {fmtTime(ts)}
    </span>
  );
}
