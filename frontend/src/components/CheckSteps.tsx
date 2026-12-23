import { Check, Minus, X } from "lucide-react";
import type { Validation } from "../lib/types";

const STEPS = [
  { key: "quality", label: "Photo quality", ask: "Sharp and well lit" },
  { key: "leaf", label: "Plant leaf", ask: "A leaf is visible" },
  { key: "crop", label: "Tomato", ask: "Looks like tomato" },
  { key: "domain", label: "Photo style", ask: "Like the validated photos" },
];
/** Which check decided. "uncertainty" is the last gate, so it is reported on the final step. */
const FAILED: Record<string, number> = { file: 0, quality: 0, leaf: 1, crop: 2, domain: 3, uncertainty: 3 };

/** The input checks in the order they ran: passed, failed, or not reached. */
export function CheckSteps({ validation: v }: { validation: Validation }) {
  const failed = v.accepted ? STEPS.length : FAILED[v.stage] ?? -1;
  return (
    <ol className="checks" aria-label="Input checks">
      {STEPS.map((s, i) => {
        const state = i < failed ? "pass" : i === failed ? "fail" : "skip";
        const Icon = state === "pass" ? Check : state === "fail" ? X : Minus;
        return (
          <li key={s.key} className={`check ${state}`}>
            <span className="check-dot"><Icon size={13} strokeWidth={2.6} aria-hidden="true" /></span>
            <span className="check-label">{s.label}</span>
            <span className="check-sub">{state === "pass" ? s.ask : state === "fail" ? "Not passed" : "Not reached"}</span>
          </li>
        );
      })}
    </ol>
  );
}
