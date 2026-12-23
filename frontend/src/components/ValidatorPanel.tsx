import { Info, ShieldCheck } from "lucide-react";
import { fmtPct } from "../lib/format";

type Rate = { k: number; n: number; rate: number | null; lo: number | null; hi: number | null };
type Auc = { point: number; lo: number; hi: number };
type Method = {
  id: string; title: string; selected: boolean; val_far: number; auroc_unsupported: Auc; auroc_field_tomato: Auc;
  false_acceptance: Rate; false_rejection: Rate; banana_false_acceptance: Rate; field_tomato_accepted: Rate;
};
type Disease = { accuracy_without_validation: Rate; coverage: Rate; accuracy_on_accepted: Rate };
export type ValidatorResults = {
  version: string; operating_rule: string; methods: Method[];
  false_acceptance: { all_unsupported: Rate; unseen_crops: Rate; groups: ({ group: string } & Rate)[] };
  false_rejection: Rate; other_tomato_conditions: Rate;
  field_tomato: Rate & { recognised_as_tomato: Rate; disease: Disease; by_source: Record<string, { accepted: Rate }> };
  end_to_end: Disease;
  latency: { validator_median_ms: number; validator_p95_ms: number; disease_model_median_ms: number; samples: number };
};

const ci = (r: Rate) => (r.rate == null ? "—" : `${fmtPct(r.lo ?? 0)}–${fmtPct(r.hi ?? 0)}`);
const pct = (r: Rate) => (r.rate == null ? "—" : fmtPct(r.rate));

function RateRow({ label, r, strong }: { label: string; r: Rate; strong?: boolean }) {
  return (
    <tr>
      <td>{strong ? <strong>{label}</strong> : label}</td>
      <td className="r num">{strong ? <strong>{pct(r)}</strong> : pct(r)}</td>
      <td className="r num faint">{ci(r)}</td>
      <td className="r num faint">{r.k} / {r.n}</td>
    </tr>
  );
}

export function ValidatorPanel({ v }: { v: ValidatorResults }) {
  return (
    <section className="card" aria-label="Input validation results">
      <div className="card-head">
        <ShieldCheck size={16} aria-hidden="true" /><h2>Input validation</h2><span className="spacer" />
        <span className="tiny faint">independent test images · 95% intervals</span>
      </div>
      <div className="card-body stack">
        <p className="small muted">
          Every photo is checked before the disease model runs. {v.operating_rule} Banana, mango, cherry, raspberry and soybean were never used for training or tuning.
        </p>
        <div className="vtable-wrap">
          <table className="table">
            <thead><tr><th>Wrongly accepted as a supported tomato leaf</th><th className="r">Rate</th><th className="r">95% CI</th><th className="r">Images</th></tr></thead>
            <tbody>
              <RateRow label="All unsupported images" r={v.false_acceptance.all_unsupported} strong />
              <RateRow label="Crops never seen before" r={v.false_acceptance.unseen_crops} strong />
              {v.false_acceptance.groups.map((g) => <RateRow key={g.group} label={g.group} r={g} />)}
              <RateRow label="Tomato leaves with unsupported diseases" r={v.other_tomato_conditions} strong />
            </tbody>
          </table>
        </div>
        <div className="vtable-wrap">
          <table className="table">
            <thead><tr><th>Valid tomato leaves</th><th className="r">Rate</th><th className="r">95% CI</th><th className="r">Images</th></tr></thead>
            <tbody>
              <RateRow label="Supported leaves wrongly rejected" r={v.false_rejection} strong />
              <RateRow label="Disease accuracy on accepted leaves" r={v.end_to_end.accuracy_on_accepted} />
              <RateRow label="Field tomato photos accepted" r={v.field_tomato} strong />
              {v.field_tomato.by_source.tomato_pakistan && <RateRow label="Field tomato photos accepted, unseen source only" r={v.field_tomato.by_source.tomato_pakistan.accepted} />}
              <RateRow label="Field photos recognised as tomato" r={v.field_tomato.recognised_as_tomato} />
              <RateRow label="Disease accuracy on field photos, if they were scored" r={v.field_tomato.disease.accuracy_without_validation} />
            </tbody>
          </table>
        </div>
        <div className="vtable-wrap">
          <table className="table">
            <thead><tr><th>Method compared</th><th className="r">AUROC</th><th className="r">Wrongly accepted</th><th className="r">Banana accepted</th><th className="r">Valid rejected</th></tr></thead>
            <tbody>
              {v.methods.map((m) => (
                <tr key={m.id}>
                  <td>{m.title} {m.selected && <span className="chip ok">In use</span>}</td>
                  <td className="r num">{m.auroc_unsupported.point.toFixed(3)}</td>
                  <td className="r num">{pct(m.false_acceptance)}</td>
                  <td className="r num">{pct(m.banana_false_acceptance)}</td>
                  <td className="r num">{pct(m.false_rejection)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="tiny muted">
          <Info size={12} aria-hidden="true" style={{ verticalAlign: -2 }} /> The method was chosen on validation images; this table shows test images.
          The check adds a median {v.latency.validator_median_ms.toFixed(0)} ms per photo on CPU ({v.latency.validator_p95_ms.toFixed(0)} ms at the 95th percentile, {v.latency.samples} photos). It reduces unsupported results; it does not eliminate them.
        </p>
      </div>
    </section>
  );
}
