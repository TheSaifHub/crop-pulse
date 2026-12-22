import { Cpu, Terminal } from "lucide-react";
import type { ModelStatus } from "../lib/types";

export function ModelSetup({ status }: { status: ModelStatus }) {
  return (
    <div className="card card-pad setup appear" role="status">
      <div className="row" style={{ gap: 12 }}>
        <span className="setup-icon"><Cpu size={20} aria-hidden="true" /></span>
        <div>
          <h2>{status.status === "error" ? "Model could not be loaded" : "Model setup required"}</h2>
          <p className="small muted">{status.message}</p>
        </div>
      </div>
      <p className="small">
        No predictions, scores or heatmaps are shown until a trained crop model exists. Live sensor monitoring keeps working.
        Run this once from the project folder:
      </p>
      <div className="code"><Terminal size={13} aria-hidden="true" style={{ verticalAlign: -2, marginRight: 8 }} />{status.command}</div>
    </div>
  );
}
