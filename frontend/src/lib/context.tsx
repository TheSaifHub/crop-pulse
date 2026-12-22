import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

type Ctx = {
  plotId: string;
  setPlotId: (id: string) => void;
  scanId: string | null;
  setScanId: (id: string | null) => void;
};

const AppCtx = createContext<Ctx | null>(null);

function stored(key: string, fallback: string | null) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [plotId, setPlot] = useState<string>(() => stored("cp.plot", "gh-a") ?? "gh-a");
  const [scanId, setScan] = useState<string | null>(() => stored("cp.scan", null));
  useEffect(() => {
    try {
      localStorage.setItem("cp.plot", plotId);
      if (scanId) localStorage.setItem("cp.scan", scanId);
      else localStorage.removeItem("cp.scan");
    } catch {
      /* private mode */
    }
  }, [plotId, scanId]);
  const setPlotId = useCallback((id: string) => setPlot(id), []);
  const setScanId = useCallback((id: string | null) => setScan(id), []);
  const value = useMemo(() => ({ plotId, setPlotId, scanId, setScanId }), [plotId, setPlotId, scanId, setScanId]);
  return <AppCtx.Provider value={value}>{children}</AppCtx.Provider>;
}

export function useApp() {
  const c = useContext(AppCtx);
  if (!c) throw new Error("useApp outside provider");
  return c;
}
