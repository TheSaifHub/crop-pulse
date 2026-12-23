import { Link } from "react-router-dom";
import { Ban, Camera, CircleHelp, FileDown, ImageOff, Info, ShieldCheck, SunDim, type LucideIcon } from "lucide-react";
import type { RejectedScan, Validation, ValidationState } from "../lib/types";
import { fmtDateTime } from "../lib/format";
import { CheckSteps } from "./CheckSteps";

const LOOK: Record<ValidationState, { icon: LucideIcon; tone: string }> = {
  supported: { icon: ShieldCheck, tone: "ok" },
  unsupported_crop: { icon: Ban, tone: "err" },
  invalid_image: { icon: ImageOff, tone: "err" },
  poor_quality: { icon: SunDim, tone: "warn" },
  unable_to_verify: { icon: CircleHelp, tone: "stale" },
};

export function ValidationChip({ validation }: { validation: Validation }) {
  const { icon: Icon, tone } = LOOK[validation.state];
  return (
    <span className={`chip ${tone}`} title={validation.reasons.join(" ") || validation.message}>
      <Icon size={14} aria-hidden="true" /> {validation.title}
    </span>
  );
}

/** Plain-language reason, worded for the person holding the leaf. */
function explain(v: Validation): string {
  if (v.state === "unsupported_crop")
    return "The leaf looks closer to another plant than to tomato. If it is a tomato leaf, the check may be wrong: try a new photo of one leaf on a plain background.";
  if (v.state === "invalid_image") return v.stage === "file" ? "The file could not be used as a photo." : "No plant leaf could be found in the photo.";
  if (v.state === "poor_quality") return "Leaf detail is not visible enough for a reliable result.";
  if (v.stage === "domain" && v.reasons[0]?.startsWith("This may be a tomato leaf"))
    return "This may well be a tomato leaf, but the photo differs from the single-leaf, plain-background photos the disease model was validated on. In testing the model was usually wrong on field photos, so CropPulse does not guess.";
  return "There is not enough evidence that this is a photo CropPulse can judge.";
}

/** Shown instead of a model result. A rejected photo carries no class, score or heat map to display. */
export function ValidationPanel({ scan }: { scan: RejectedScan }) {
  const v = scan.validation;
  return (
    <div className="result appear" key={scan.id}>
      <div className="result-top">
        <span className="upper">Input check</span>
        <span className="result-label">{v.title}</span>
        <p className="result-lead">{explain(v)}</p>
      </div>
      <CheckSteps validation={v} />
      <div className={`notice ${LOOK[v.state].tone}`} role="status">
        <Info size={16} aria-hidden="true" />
        <div>
          <strong>{v.message}</strong>
          {(v.state === "poor_quality" || v.stage === "file") && v.reasons.map((r) => <div key={r}>{r}</div>)}
        </div>
      </div>
      {v.instructions.length > 0 && (
        <div className="result-section">
          <span className="upper"><Camera size={12} aria-hidden="true" style={{ verticalAlign: -1 }} /> Retake the photo</span>
          <ol className="steps">{v.instructions.map((t) => <li key={t}>{t}</li>)}</ol>
        </div>
      )}
      {v.original_result_preserved && (
        <p className="tiny faint">This scan has a stored model result that did not pass the current input check. The original record is preserved but not shown.</p>
      )}
      <dl className="kv result-meta">
        <dt>Submitted</dt><dd>{fmtDateTime(scan.created_at)}</dd>
        {v.validator_version && <><dt>Checked by</dt><dd><span className="mono">{v.validator_version}</span></dd></>}
      </dl>
      <div className="row wrap" style={{ gap: 8 }}>
        <a className="btn" href={scan.report_url} target="_blank" rel="noreferrer">
          <FileDown size={15} aria-hidden="true" /> Validation report
        </a>
        <Link className="btn ghost" to="/history">Scan history</Link>
      </div>
      <p className="tiny faint">No disease class, score or attention map is produced for a photo that fails a check.</p>
    </div>
  );
}
