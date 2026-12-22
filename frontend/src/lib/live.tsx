import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { getJSON } from "./api";
import type { AlertEvent, PlotSummary } from "./types";
import { useToast } from "../components/Toasts";

export type PlotsResponse = {
  source: "simulated" | "device";
  server_time: string;
  stale_after_s: number;
  interval_s: number;
  scenarios: Record<string, string>;
  rules_note: string;
  plots: PlotSummary[];
};

const LiveCtx = createContext<{ connected: boolean; now: number; skewMs: number }>({ connected: false, now: Date.now(), skewMs: 0 });

/** One EventSource for the whole app; falls back to polling when the stream is down. */
export function LiveProvider({ children }: { children: ReactNode }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [connected, setConnected] = useState(false);
  const [now, setNow] = useState(Date.now());
  const toastRef = useRef(toast);
  toastRef.current = toast;

  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);

  useEffect(() => {
    let es: EventSource | null = null;
    let retry: number | undefined;
    const open = () => {
      es = new EventSource("/api/stream");
      es.addEventListener("hello", () => setConnected(true));
      es.addEventListener("reading", (e) => {
        const d = JSON.parse((e as MessageEvent).data);
        qc.invalidateQueries({ queryKey: ["plots"] });
        qc.invalidateQueries({ queryKey: ["readings", d.plot_id] });
        qc.invalidateQueries({ queryKey: ["plot-state", d.plot_id] });
        qc.invalidateQueries({ queryKey: ["compare-live"] });
      });
      const refreshAlerts = () => {
        qc.invalidateQueries({ queryKey: ["plots"] });
        qc.invalidateQueries({ queryKey: ["alerts"] });
      };
      es.addEventListener("alert", (e) => {
        const a = JSON.parse((e as MessageEvent).data) as AlertEvent;
        refreshAlerts();
        toastRef.current({ tone: "warn", title: `${a.title} · ${a.plot_name}`, body: `${a.consecutive_required} consecutive readings ${a.comparator === ">=" ? "at or above" : "at or below"} ${a.threshold}${a.unit} (${a.source === "simulated" ? "simulated sensors" : "device"}).` });
      });
      es.addEventListener("alert_resolved", (e) => {
        const a = JSON.parse((e as MessageEvent).data) as AlertEvent;
        refreshAlerts();
        toastRef.current({ tone: "ok", title: `${a.title} cleared · ${a.plot_name}`, body: `Back on the safe side of the threshold for ${a.consecutive_required} readings.` });
      });
      es.addEventListener("alert_ack", refreshAlerts);
      es.addEventListener("scenario", () => qc.invalidateQueries({ queryKey: ["plots"] }));
      es.addEventListener("reset", () => qc.invalidateQueries());
      es.onerror = () => {
        setConnected(false);
        es?.close();
        retry = window.setTimeout(open, 3000);
      };
    };
    open();
    return () => {
      es?.close();
      window.clearTimeout(retry);
    };
  }, [qc]);

  const plots = useQuery({ queryKey: ["plots"], queryFn: () => getJSON<PlotsResponse>("/api/plots"), refetchInterval: connected ? 15000 : 3000 });
  const skewMs = useMemo(() => (plots.data ? Date.now() - Date.parse(plots.data.server_time) : 0), [plots.data]);
  return <LiveCtx.Provider value={{ connected, now, skewMs }}>{children}</LiveCtx.Provider>;
}

export function useLive() {
  return useContext(LiveCtx);
}

export function usePlots() {
  const { connected } = useLive();
  return useQuery({ queryKey: ["plots"], queryFn: () => getJSON<PlotsResponse>("/api/plots"), refetchInterval: connected ? 15000 : 3000 });
}

/** Client-side age so "stale" appears on time even without new events. */
export function useAge(ts: string | null | undefined): number | null {
  const { now, skewMs } = useLive();
  if (!ts) return null;
  return Math.max(0, (now - skewMs - Date.parse(ts)) / 1000);
}
