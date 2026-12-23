import { useEffect, useId, useState } from "react";
import type { RejectedScan, Scan } from "../lib/types";

export type StageMode = "photo" | "attention" | "split";

/**
 * Renders the stored photo, the model's crop square and (optionally) the Grad-CAM
 * heatmap inside one SVG coordinate system (original-image pixels). Because the
 * heatmap is placed at the exact crop box the model saw, alignment is by construction.
 */
export function ImageStage({ scan, mode, opacity }: { scan: Scan; mode: StageMode; opacity: number }) {
  const [x0, y0, x1, y1] = scan.crop_box;
  const side = x1 - x0;
  const fullSquare = x0 === 0 && y0 === 0 && x1 === scan.width && y1 === scan.height;
  const cam = scan.gradcam;
  const maskId = useId().replace(/:/g, "");
  const [shown, setShown] = useState(false);
  useEffect(() => {
    setShown(false);
    if (mode !== "photo" && cam) {
      const t = window.setTimeout(() => setShown(true), 30);
      return () => window.clearTimeout(t);
    }
  }, [mode, cam, scan.id]);

  if (mode === "split" && cam) {
    return (
      <div className="stage-split">
        <figure>
          <svg viewBox={`${x0} ${y0} ${side} ${side}`} className="stage-svg" role="img" aria-label="Model view of the leaf photo">
            <image href={scan.image_url} x={0} y={0} width={scan.width} height={scan.height} preserveAspectRatio="none" />
          </svg>
          <figcaption>Original leaf</figcaption>
        </figure>
        <figure>
          <svg viewBox={`${x0} ${y0} ${side} ${side}`} className="stage-svg" role="img" aria-label={`Model view with Grad-CAM overlay for ${cam.target_label}`}>
            <image href={scan.image_url} x={0} y={0} width={scan.width} height={scan.height} preserveAspectRatio="none" />
            <image href={cam.heatmap_url} x={x0} y={y0} width={side} height={side} preserveAspectRatio="none"
              className="cam-layer" style={{ opacity: shown ? opacity : 0 }} />
          </svg>
          <figcaption>Grad-CAM for “{cam.target_label}”</figcaption>
        </figure>
      </div>
    );
  }

  return (
    <svg viewBox={`0 0 ${scan.width} ${scan.height}`} className="stage-svg" role="img"
      aria-label={mode === "attention" && cam ? `Leaf photo with Grad-CAM overlay for ${cam.target_label}` : "Leaf photo"}>
      <image href={scan.image_url} x={0} y={0} width={scan.width} height={scan.height} preserveAspectRatio="none" />
      {mode === "attention" && cam && (
        <image href={cam.heatmap_url} x={x0} y={y0} width={side} height={side} preserveAspectRatio="none"
          className="cam-layer" style={{ opacity: shown ? opacity : 0 }} />
      )}
      {!fullSquare && (
        <>
          <defs>
            <mask id={maskId}>
              <rect x={0} y={0} width={scan.width} height={scan.height} fill="white" />
              <rect x={x0} y={y0} width={side} height={side} fill="black" />
            </mask>
          </defs>
          <rect x={0} y={0} width={scan.width} height={scan.height} fill="rgba(243,245,241,0.62)" mask={`url(#${maskId})`} />
          <rect x={x0} y={y0} width={side} height={side} fill="none" stroke="#1c3326" strokeWidth={Math.max(2, side / 160)}
            strokeDasharray={`${side / 40} ${side / 60}`} vectorEffect="non-scaling-stroke" />
        </>
      )}
    </svg>
  );
}

/** Rejected photos are shown plainly: no model crop frame and no heat map. */
export function PlainPhoto({ scan }: { scan: RejectedScan }) {
  if (!scan.image_url) return <p className="stage-empty small muted">The file was not a readable image, so no photo was stored.</p>;
  return <img src={scan.image_url} alt="Submitted photo" className="stage-svg" style={{ objectFit: "contain" }} />;
}

export function HeatLegend() {
  return (
    <div className="heat-legend" aria-label="Colour scale: lower to higher influence on the predicted class">
      <span className="tiny faint">Lower</span>
      <span className="heat-ramp" aria-hidden="true" />
      <span className="tiny faint">Higher influence</span>
    </div>
  );
}
