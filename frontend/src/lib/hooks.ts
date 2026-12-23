import { useQuery } from "@tanstack/react-query";
import { getJSON } from "./api";
import type { AnyScan, ModelStatus } from "./types";

export function useModelStatus() {
  return useQuery({ queryKey: ["model"], queryFn: () => getJSON<ModelStatus>("/api/model"), staleTime: 30_000 });
}

export function useScan(id: string | undefined) {
  return useQuery({
    queryKey: ["scan", id],
    queryFn: () => getJSON<AnyScan>(`/api/scans/${id}`),
    enabled: !!id,
  });
}

export function useSamples() {
  return useQuery({
    queryKey: ["samples"],
    queryFn: () => getJSON<{ samples: { sample_id: string; image_url: string }[]; note: string }>("/api/samples"),
    staleTime: 60_000,
  });
}
