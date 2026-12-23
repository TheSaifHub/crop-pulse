export type ModelStatus = {
  status: "ready" | "setup_required" | "error";
  profile: "quick" | "full";
  pilot: boolean;
  labels: string[];
  limitations: string[];
  message?: string;
  command?: string;
  architecture?: string;
  display_name?: string;
  run_id?: string;
  version?: string;
  trained_at?: string;
  review_threshold?: number;
  review_rule?: string;
  validation_macro_f1?: number;
};

export type Score = { label: string; score: number };

export type GradCam = {
  heatmap_url: string;
  crop_url: string;
  ms: number;
  layer: string;
  grid: [number, number];
  flat: boolean;
  peak: number;
  explanation: string;
  target_label: string;
};

export type Reading = {
  id: number;
  ts: string;
  temperature_c: number | null;
  humidity_pct: number | null;
  soil_moisture_pct: number | null;
  scenario?: string | null;
  event_id?: string;
};

export type RuleStatus = {
  rule: string;
  title: string;
  metric: "humidity_pct" | "soil_moisture_pct";
  comparator: ">=" | "<=";
  threshold: number;
  unit: string;
  required: number;
  clear_required: number;
  count: number;
  clear_count: number;
  active: boolean;
  alert_id: number | null;
  last_value: number | null;
};

export type ChecklistItem = { id: string; text: string; source: "photo" | "sensor" | "system" };
export type Recommendation = {
  priority: number;
  level: "routine" | "check" | "inspect" | "inspect_first" | "unknown";
  headline: string;
  reasons: { source: string; text: string }[];
  checklist: ChecklistItem[];
  environment_known: boolean;
};

export type Snapshot = {
  id: string;
  taken_at: string;
  plot_id: string;
  plot_name: string;
  source: "simulated" | "device";
  scenario: string | null;
  freshness: "live" | "stale" | "none";
  latest: Reading | null;
  age_s: number | null;
  rules: RuleStatus[];
  active_alerts: AlertEvent[];
  recent: Reading[];
};

export type ValidationState = "supported" | "unsupported_crop" | "invalid_image" | "poor_quality" | "unable_to_verify";
export type Validation = {
  state: ValidationState;
  title: string;
  message: string;
  accepted: boolean;
  stage: string;
  reasons: string[];
  instructions: string[];
  measurements: Record<string, unknown>;
  validator_version: string | null;
  validation_ms: number | null;
  checked_at: string | null;
  original_result_preserved: boolean;
};

/** A photo that did not pass input validation. It has no disease fields at all. */
export type RejectedScan = {
  id: string;
  kind: "rejected";
  created_at: string;
  plot_id: string;
  origin: "upload" | "sample" | "camera";
  image_url: string | null;
  width: number | null;
  height: number | null;
  validation: Validation;
  report_url: string;
};
export type AnyScan = Scan | RejectedScan;

export type Scan = {
  id: string;
  kind: "scan";
  validation: Validation;
  created_at: string;
  plot_id: string;
  origin: "upload" | "sample" | "camera";
  has_reference: boolean;
  reference_label: string | null;
  image_url: string;
  width: number;
  height: number;
  crop_box: [number, number, number, number];
  model: { run_id: string; version: string; architecture: string; display_name: string; profile: string; pilot: boolean };
  scores: Score[];
  predicted_label: string;
  top_score: number;
  review_status: "accepted" | "needs_review";
  review_threshold: number;
  inference_ms: number;
  gradcam: GradCam | null;
  snapshot: Snapshot | null;
  limitations: string[];
  report_url: string;
  comparison_count?: number;
};

export type AlertEvent = {
  id: number;
  plot_id: string;
  plot_name: string;
  source: "simulated" | "device";
  rule: string;
  title: string;
  status: "active" | "resolved";
  raised_at: string;
  resolved_at: string | null;
  acknowledged_at: string | null;
  metric: string;
  threshold: number;
  comparator: string;
  unit: string;
  consecutive_required: number;
  trigger_values: { reading_id: number; ts: string; value: number }[];
  message: string;
};

export type PlotSummary = {
  id: string;
  name: string;
  crop: string;
  source: "simulated" | "device";
  scenario: string | null;
  freshness: "live" | "stale" | "none";
  age_s: number | null;
  latest: Reading | null;
  rules: RuleStatus[];
  active_alerts: AlertEvent[];
  latest_scan: { id: string; predicted_label: string; review_status: string; created_at: string } | null;
  recommendation: Recommendation;
  queue_rank: number;
};
