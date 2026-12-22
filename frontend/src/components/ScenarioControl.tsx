import { useMutation, useQueryClient } from "@tanstack/react-query";
import { CloudDrizzle, Droplets, RotateCcw, Sun, WifiOff } from "lucide-react";
import { postJSON } from "../lib/api";
import { usePlots } from "../lib/live";
import { useToast } from "./Toasts";

const ICONS: Record<string, typeof Sun> = { normal: Sun, high_humidity: CloudDrizzle, low_soil_moisture: Droplets, disconnected: WifiOff };

export function ScenarioControl({ plotId, compact = false }: { plotId: string; compact?: boolean }) {
  const plots = usePlots();
  const qc = useQueryClient();
  const toast = useToast();
  const plot = plots.data?.plots.find((p) => p.id === plotId);
  const set = useMutation({
    mutationFn: (scenario: string) => postJSON("/api/simulator/scenario", { plot_id: plotId, scenario }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["plots"] }),
    onError: (e: Error) => toast({ tone: "warn", title: "Scenario not changed", body: e.message }),
  });
  if (!plots.data || plots.data.source !== "simulated") return null;
  const current = plot?.scenario ?? "normal";
  return (
    <div className={`scenario ${compact ? "compact" : ""}`}>
      <span className="upper">Simulated scenario · {plot?.name}</span>
      <div className="seg scenario-seg" role="group" aria-label="Simulated scenario">
        {Object.entries(plots.data.scenarios).map(([key, label]) => {
          const Icon = ICONS[key] ?? Sun;
          return (
            <button key={key} aria-pressed={current === key} onClick={() => set.mutate(key)} disabled={set.isPending}>
              <Icon size={14} aria-hidden="true" /> {label}
            </button>
          );
        })}
      </div>
      {current !== "normal" && (
        <button className="btn small appear" style={{ alignSelf: "flex-start" }} onClick={() => set.mutate("normal")} disabled={set.isPending}>
          <RotateCcw size={14} aria-hidden="true" /> Restore normal readings
        </button>
      )}
    </div>
  );
}
