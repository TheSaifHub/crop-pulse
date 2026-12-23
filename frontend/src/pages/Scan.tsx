import { useEffect, useState, type DragEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Eye, FileDown, EyeOff, Info, Lightbulb, Loader2, ScanLine, Sparkles, SplitSquareHorizontal } from "lucide-react";
import { ApiError, postForm, postJSON } from "../lib/api";
import { useModelStatus, useScan } from "../lib/hooks";
import { useApp } from "../lib/context";
import type { AnyScan, Scan } from "../lib/types";
import { fmtDateTime, fmtMs, fmtScore } from "../lib/format";
import { ImageStage, HeatLegend, PlainPhoto, type StageMode } from "../components/ImageStage";
import { SourcePicker } from "../components/SourcePicker";
import { ScoreBars } from "../components/ScoreBars";
import { ScoreRing } from "../components/ScoreRing";
import { CheckSteps } from "../components/CheckSteps";
import { PilotChip, ReviewChip } from "../components/StatusChips";
import { ValidationPanel } from "../components/ValidationResult";
import { ModelSetup } from "../components/ModelSetup";
import { useToast } from "../components/Toasts";

export function nextAction(scan: Scan): { tone: "ok" | "warn"; title: string; text: string; steps: string[] } {
  if (scan.review_status === "needs_review")
    return {
      tone: "warn",
      title: "Model is unsure: review this leaf",
      text: `${scan.predicted_label} scored highest, but below the review threshold. Treat it as a lead, not a result.`,
      steps: ["Retake the photo: one leaf, plain background, even daylight.", "Ask an expert to look at the leaf itself."],
    };
  if (scan.predicted_label === "Healthy")
    return {
      tone: "ok",
      title: "No supported disease indicated",
      text: "None of the three supported diseases is indicated in this photo.",
      steps: ["Continue routine scouting.", "Check other leaves too: this photo says nothing about them or about other diseases."],
    };
  return {
    tone: "warn",
    title: `Inspect for ${scan.predicted_label.toLowerCase()}`,
    text: "This is a screening result and needs confirmation.",
    steps: ["Inspect this leaf and neighbouring plants in person.", "Seek expert confirmation before any treatment decision."],
  };
}

const TIPS = [
  "One leaf, filling most of the frame",
  "Plain, uncluttered background",
  "Even daylight — no harsh shadow or flash glare",
  "Hold steady so the veins are sharp",
];

export default function ScanPage() {
  const { scanId: routeId } = useParams();
  const { scanId: ctxId, pinScan, unpinScan, plotId } = useApp();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const toast = useToast();
  const model = useModelStatus();
  const id = routeId ?? ctxId ?? undefined;
  const scan = useScan(id);
  const [mode, setMode] = useState<StageMode>("photo");
  const [opacity, setOpacity] = useState(0.6);
  const [activeSample, setActiveSample] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);

  const opened = scan.data;
  useEffect(() => {
    if (routeId && opened?.id === routeId) pinScan({ id: opened.id, plot_id: opened.plot_id });
  }, [routeId, opened?.id, opened?.plot_id, pinScan]);
  useEffect(() => {
    if (scan.isError && !routeId && ctxId) unpinScan(ctxId);
  }, [scan.isError, routeId, ctxId, unpinScan]);
  const cam = opened?.kind === "scan" ? opened.gradcam : null;
  useEffect(() => {
    setMode((m) => (cam ? m : "photo"));
  }, [opened?.id, cam]);

  const done = (s: AnyScan) => {
    qc.setQueryData(["scan", s.id], s);
    qc.invalidateQueries({ queryKey: ["scans"] });
    qc.invalidateQueries({ queryKey: ["plots"] });
    pinScan(s);
    setMode("photo");
    navigate(`/scan/${s.id}`);
  };
  const onError = (e: Error) => {
    qc.invalidateQueries({ queryKey: ["scans"] });
    toast({ tone: "warn", title: (e instanceof ApiError && e.title) || "Photo not analysed", body: e.message });
  };

  const sampleMut = useMutation({
    mutationFn: (sample_id: string) => postJSON<AnyScan>("/api/scans/sample", { sample_id, plot_id: plotId }),
    onSuccess: done,
    onError,
  });
  const uploadMut = useMutation({
    mutationFn: ({ file, origin }: { file: File; origin: "upload" | "camera" }) => {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("plot_id", plotId);
      fd.append("origin", origin);
      return postForm<AnyScan>("/api/scans", fd);
    },
    onSuccess: done,
    onError,
  });
  const camMut = useMutation({
    mutationFn: (sid: string) => postJSON<Scan>(`/api/scans/${sid}/gradcam`),
    onSuccess: (s) => {
      qc.setQueryData(["scan", s.id], s);
      setMode("split");
    },
    onError: (e: Error) => toast({ tone: "warn", title: "Attention map unavailable", body: e.message }),
  });
  const revealMut = useMutation({
    mutationFn: (sid: string) => postJSON<{ reference_label: string }>(`/api/scans/${sid}/reveal`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["scan", id] }),
  });
  const busy = sampleMut.isPending || uploadMut.isPending;

  if (model.data && model.data.status !== "ready") return <ModelSetup status={model.data} />;

  const shown = scan.data;
  const s = shown?.kind === "scan" ? shown : undefined; // only validated photos have a model result
  const rejected = shown?.kind === "rejected" ? shown : undefined;
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDrag(false);
    const f = e.dataTransfer.files?.[0];
    if (f) uploadMut.mutate({ file: f, origin: "upload" });
  };
  const showAttention = () => {
    if (!s) return;
    if (s.gradcam) setMode("attention");
    else camMut.mutate(s.id);
  };

  return (
    <div className="scan-layout">
      <section className="card picker-card">
        <SourcePicker
          busy={busy}
          activeSampleId={activeSample}
          onSample={(sid) => { setActiveSample(sid); sampleMut.mutate(sid); }}
          onFile={(file, origin) => { setActiveSample(null); uploadMut.mutate({ file, origin }); }}
        />
      </section>
      <section
        className={`card stage-card ${drag ? "drag" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
        aria-label="Leaf photo"
      >
        <div className="stage-head">
          <div className="row" style={{ minWidth: 0 }}>
            <h2>Leaf photo</h2>
            {shown && <span className="tiny faint">{shown.origin === "sample" ? "Held-out sample" : shown.origin === "camera" ? "Camera" : "Upload"} · {fmtDateTime(shown.created_at)}</span>}
          </div>
          {s && (
            <div className="row wrap stage-tools">
              <div className="seg" role="group" aria-label="Image view">
                <button aria-pressed={mode === "photo"} onClick={() => setMode("photo")}>
                  <ScanLine size={14} aria-hidden="true" /> Photo
                </button>
                <button aria-pressed={mode === "attention"} onClick={showAttention} disabled={camMut.isPending}>
                  {camMut.isPending ? <Loader2 size={14} className="spin" aria-hidden="true" /> : <Sparkles size={14} aria-hidden="true" />}
                  {s.gradcam ? "Attention" : camMut.isPending ? "Computing…" : "Show model attention"}
                </button>
                {s.gradcam && (
                  <button aria-pressed={mode === "split"} onClick={() => setMode("split")}>
                    <SplitSquareHorizontal size={14} aria-hidden="true" /> Side by side
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
        <div className="stage">
          {s ? (
            <ImageStage scan={s} mode={mode} opacity={opacity} />
          ) : rejected ? (
            <PlainPhoto scan={rejected} />
          ) : (
            <div className="stage-empty">
              {scan.isLoading || busy ? (
                <Loader2 size={28} className="spin" aria-label="Analysing" />
              ) : (
                <>
                  <ScanLine size={30} strokeWidth={1.5} aria-hidden="true" />
                  <p><strong>Choose a held-out leaf</strong> from the tray above, upload a JPG or PNG, or drop a photo here.</p>
                </>
              )}
            </div>
          )}
          {busy && shown && <div className="stage-busy"><Loader2 size={26} className="spin" aria-label="Analysing" /></div>}
        </div>
        {s && mode !== "photo" && s.gradcam && (
          <div className="stage-foot appear">
            <label className="opacity-ctl">
              <span className="tiny muted">Overlay opacity</span>
              <input type="range" min={0} max={1} step={0.05} value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))} aria-label="Overlay opacity" />
              <span className="tiny num muted" style={{ width: 34 }}>{Math.round(opacity * 100)}%</span>
            </label>
            <HeatLegend />
          </div>
        )}
        {s && mode !== "photo" && s.gradcam && (
          <p className="cam-explain appear">
            <Info size={14} aria-hidden="true" />
            <span>{s.gradcam.explanation}</span>
          </p>
        )}
        {!rejected && (
          <details className="tips">
            <summary><Lightbulb size={14} aria-hidden="true" /> How to retake a poor photo</summary>
            <ul>{TIPS.map((t) => <li key={t}>{t}</li>)}</ul>
          </details>
        )}
      </section>

      <aside className="card result-card" aria-label="Model result">
        {s ? <ResultPanel scan={s} onReveal={() => revealMut.mutate(s.id)} revealing={revealMut.isPending} /> : rejected ? <ValidationPanel scan={rejected} /> : <ResultPlaceholder />}
      </aside>

    </div>
  );
}

function ResultPlaceholder() {
  return (
    <div className="result-empty">
      <h2>Model result</h2>
      <p className="small muted">The predicted class, ranked scores, review status and next step appear here after you analyse a photo.</p>
      <div className="skeleton" style={{ height: 22, width: "55%" }} />
      <div className="skeleton" style={{ height: 12, width: "90%" }} />
      <div className="skeleton" style={{ height: 12, width: "75%" }} />
      <div className="skeleton" style={{ height: 12, width: "60%" }} />
    </div>
  );
}

export function ResultPanel({ scan, onReveal, revealing, compact = false }: {
  scan: Scan; onReveal?: () => void; revealing?: boolean; compact?: boolean;
}) {
  const action = nextAction(scan);
  return (
    <div className="result appear" key={scan.id}>
      <div className="result-top">
        <span className="upper">Predicted class</span>
        <div className="result-label-row">
          <div className="col" style={{ gap: 10, minWidth: 0 }}>
            <span className="result-label">{scan.predicted_label}</span>
            <div className="row wrap" style={{ gap: 6 }}>
              <ReviewChip status={scan.review_status} threshold={scan.review_threshold} />
              {scan.model.pilot && <PilotChip />}
            </div>
          </div>
          <ScoreRing score={scan.top_score} threshold={scan.review_threshold} review={scan.review_status === "needs_review"} />
        </div>
      </div>

      <div className="result-section">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <span className="upper">Model scores</span>
          <span className="tiny faint">softmax outputs · review below {fmtScore(scan.review_threshold)}</span>
        </div>
        <ScoreBars scores={scan.scores} threshold={scan.review_threshold} compact={compact} />
      </div>

      {!compact && (
        <div className={`advice ${action.tone}`}>
          <span className="upper">Recommended next step</span>
          <strong className="advice-title">{action.title}</strong>
          <span className="small">{action.text}</span>
          <ol className="steps">{action.steps.map((t) => <li key={t}>{t}</li>)}</ol>
        </div>
      )}

      {!compact && (
        <div className="row wrap" style={{ gap: 8 }}>
          <Link className="btn primary" to={`/compare/${scan.id}`}>
            Compare conditions <ArrowRight size={15} aria-hidden="true" />
          </Link>
          <a className="btn" href={scan.report_url} target="_blank" rel="noreferrer" title="One-page PDF report (opens in a new tab)">
            <FileDown size={15} aria-hidden="true" /> PDF report
          </a>
        </div>
      )}

      {!compact && scan.has_reference && (
        <div className="reference">
          {scan.reference_label ? (
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="small"><span className="faint">Reference label</span> <strong>{scan.reference_label}</strong></span>
              <span className={`chip ${scan.reference_label === scan.predicted_label ? "ok" : "warn"}`}>
                {scan.reference_label === scan.predicted_label ? "Matches prediction" : "Differs from prediction"}
              </span>
            </div>
          ) : (
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="small faint"><EyeOff size={14} aria-hidden="true" style={{ verticalAlign: -2 }} /> Reference label hidden</span>
              <button className="btn small" onClick={onReveal} disabled={revealing}>
                <Eye size={14} aria-hidden="true" /> Reveal reference label
              </button>
            </div>
          )}
        </div>
      )}

      {!compact && (
        <CheckSteps validation={scan.validation} />
      )}

      {!compact && (
        <dl className="kv result-meta">
          <dt>Model</dt><dd><span className="mono">{scan.model.version}</span></dd>
          <dt>Input check</dt><dd>{scan.validation.title}{scan.validation.validation_ms != null ? ` · ${fmtMs(scan.validation.validation_ms)}` : ""}</dd>
          <dt>Inference</dt><dd>{fmtMs(scan.inference_ms)} on CPU{scan.gradcam ? ` · Grad-CAM ${fmtMs(scan.gradcam.ms)}` : ""}</dd>
          <dt>Scanned</dt><dd>{fmtDateTime(scan.created_at)}</dd>
        </dl>
      )}

      {!compact && (
        <details className="limits">
          <summary><Info size={13} aria-hidden="true" /> Scope: four tomato-leaf classes only · input checks can miss · not a diagnosis</summary>
          <ul>{scan.limitations.map((l) => <li key={l}>{l}</li>)}</ul>
        </details>
      )}
    </div>
  );
}
