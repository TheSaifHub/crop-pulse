import { useRef } from "react";
import { Camera, ImageUp, Loader2 } from "lucide-react";
import { useSamples } from "../lib/hooks";

const coarse = typeof window !== "undefined" && window.matchMedia?.("(pointer: coarse)").matches;

export function SourcePicker({
  busy,
  onSample,
  onFile,
  activeSampleId,
}: {
  busy: boolean;
  onSample: (id: string) => void;
  onFile: (f: File, origin: "upload" | "camera") => void;
  activeSampleId?: string | null;
}) {
  const samples = useSamples();
  const fileRef = useRef<HTMLInputElement>(null);
  const camRef = useRef<HTMLInputElement>(null);
  const list = samples.data?.samples ?? [];

  return (
    <div className="picker">
      <div className="picker-head">
        <div>
          <h3>Held-out sample tray</h3>
          <p className="tiny faint">Leaves reserved before training. Labels stay hidden until you reveal them.</p>
        </div>
        <div className="row picker-actions">
          <button className="btn small" onClick={() => fileRef.current?.click()} disabled={busy}>
            <ImageUp size={15} aria-hidden="true" /> Upload JPG/PNG
          </button>
          {coarse && (
            <button className="btn small" onClick={() => camRef.current?.click()} disabled={busy}>
              <Camera size={15} aria-hidden="true" /> Take photo
            </button>
          )}
        </div>
      </div>
      <div className="tray" role="list" aria-label="Sample leaves">
        {samples.isLoading &&
          Array.from({ length: 8 }).map((_, i) => <div key={i} className="tray-item skeleton" aria-hidden="true" />)}
        {!samples.isLoading && list.length === 0 && (
          <p className="small muted">No sample tray found. Run the prepare step to create one.</p>
        )}
        {list.map((s, i) => (
          <button
            key={s.sample_id}
            role="listitem"
            className={`tray-item ${activeSampleId === s.sample_id ? "active" : ""}`}
            onClick={() => onSample(s.sample_id)}
            disabled={busy}
            aria-label={`Analyse sample leaf ${i + 1}`}
            title={`Sample ${i + 1}`}
          >
            <img src={s.image_url} alt="" loading="lazy" />
            <span className="tray-num num">{i + 1}</span>
            {busy && activeSampleId === s.sample_id && (
              <span className="tray-busy"><Loader2 size={18} className="spin" aria-hidden="true" /></span>
            )}
          </button>
        ))}
      </div>
      <input ref={fileRef} type="file" accept="image/jpeg,image/png" hidden
        onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f, "upload"); e.target.value = ""; }} />
      <input ref={camRef} type="file" accept="image/jpeg,image/png" capture="environment" hidden
        onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f, "camera"); e.target.value = ""; }} />
    </div>
  );
}
