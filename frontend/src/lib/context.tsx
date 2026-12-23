import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

/**
 * One selected plot for the whole app, and one pinned scan per plot. The pinned scan
 * always belongs to the selected plot, so the header, sensor readings, scenario
 * controls and recommendations cannot refer to different greenhouses.
 */
type Ctx = {
  plotId: string;
  setPlotId: (id: string) => void;
  /** Scan pinned in the selected plot. */
  scanId: string | null;
  /** Pin a scan and select the plot it was taken in. */
  pinScan: (scan: { id: string; plot_id: string }) => void;
  unpinScan: (id: string) => void;
};

const AppCtx = createContext<Ctx | null>(null);
const PINS_KEY = "cp.scans";

function read(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function readPins(): Record<string, string> {
  try {
    const v = JSON.parse(read(PINS_KEY) ?? "{}");
    return v && typeof v === "object" ? v : {};
  } catch {
    return {};
  }
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [plotId, setPlotId] = useState<string>(() => read("cp.plot") ?? "gh-a");
  const [pins, setPins] = useState<Record<string, string>>(readPins);
  useEffect(() => {
    try {
      localStorage.setItem("cp.plot", plotId);
      localStorage.setItem(PINS_KEY, JSON.stringify(pins));
    } catch {
      /* private mode */
    }
  }, [plotId, pins]);
  const pinScan = useCallback((s: { id: string; plot_id: string }) => {
    setPlotId(s.plot_id);
    setPins((p) => (p[s.plot_id] === s.id ? p : { ...p, [s.plot_id]: s.id }));
  }, []);
  const unpinScan = useCallback((id: string) => {
    setPins((p) => Object.fromEntries(Object.entries(p).filter(([, v]) => v !== id)));
  }, []);
  const scanId = pins[plotId] ?? null;
  const value = useMemo(() => ({ plotId, setPlotId, scanId, pinScan, unpinScan }), [plotId, scanId, pinScan, unpinScan]);
  return <AppCtx.Provider value={value}>{children}</AppCtx.Provider>;
}

export function useApp() {
  const c = useContext(AppCtx);
  if (!c) throw new Error("useApp outside provider");
  return c;
}
