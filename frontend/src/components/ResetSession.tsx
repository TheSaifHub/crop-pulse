import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { RotateCcw } from "lucide-react";
import { postJSON } from "../lib/api";
import { useToast } from "./Toasts";

/** Two-step reset of the simulated session. Scans, comparisons, devices and models are kept. */
export function ResetSession() {
  const [confirming, setConfirming] = useState(false);
  const qc = useQueryClient();
  const toast = useToast();
  const reset = useMutation({
    mutationFn: () => postJSON<{ readings_removed: number; alerts_removed: number }>("/api/simulator/reset"),
    onSuccess: (r) => {
      setConfirming(false);
      qc.invalidateQueries();
      toast({ tone: "ok", title: "Simulated session reset", body: `${r.readings_removed} readings and ${r.alerts_removed} alerts removed. Scans, comparisons and models kept.` });
    },
    onError: (e: Error) => toast({ tone: "warn", title: "Reset failed", body: e.message }),
  });
  if (!confirming)
    return (
      <button className="btn small ghost" onClick={() => setConfirming(true)}>
        <RotateCcw size={14} aria-hidden="true" /> Reset simulated session…
      </button>
    );
  return (
    <div className="reset-confirm appear" role="alertdialog" aria-label="Confirm reset">
      <span className="small">Clear simulated readings, alerts and rule counters? Scans, comparisons, devices and models are kept.</span>
      <div className="row" style={{ gap: 6 }}>
        <button className="btn small danger" onClick={() => reset.mutate()} disabled={reset.isPending}>Reset</button>
        <button className="btn small" onClick={() => setConfirming(false)} autoFocus>Cancel</button>
      </div>
    </div>
  );
}
