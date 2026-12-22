"""Results sheet generated from actual run outputs: ``python -m croppulse_ml.report --profile quick``.

Writes ``docs/results-<profile>.md``. Every number comes from ``eval/results.json``,
``eval/research.json`` and ``data/data_report.json``; nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .paths import ProfilePaths, repo_root


def pct(x: float | None, d: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{d}f}%"


def f3(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def table(headers: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(headers) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def build(profile: str) -> str:
    paths = ProfilePaths(profile)
    res = json.loads((paths.eval_dir / "results.json").read_text(encoding="utf-8"))
    data = json.loads(paths.data_report.read_text(encoding="utf-8"))
    rp = paths.eval_dir / "research.json"
    research = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    split = res["primary_split"]
    archs = sorted(res["models"], key=lambda a: not res["models"][a]["served"])
    L: list[str] = []
    title = "Pilot results (quick profile)" if res["pilot"] else "Results (full profile)"
    L += [f"# CropPulse — {title}", ""]
    L += [f"_Generated from `artifacts/{profile}/eval/results.json` on {res['generated_at']}. "
          "Do not edit by hand: re-run `.\\prepare.ps1` to regenerate._", ""]
    if res["pilot"]:
        L += ["> **Pilot results.** The quick profile trains on ~100 images per class and evaluates on an independent "
              "pilot subset held out from the published training partition. The official PlantVillage test set is "
              "untouched and reserved for the full profile. Treat these numbers as indicative, with wide uncertainty.", ""]

    hw = res["hardware"]
    L += ["## Setup", "",
          f"- Hardware: {hw['cpu']} ({hw['cpu_physical_cores']} cores / {hw['cpu_logical_cores']} threads), "
          f"{hw['ram_gb']} GB RAM, {hw['os']}; Python {hw['python']}, torch {hw['torch']} ({hw['torch_threads']} threads), CPU only.",
          f"- Data: PlantVillage colour, Hugging Face `{data['revisions']['huggingface']['repo']}` @ "
          f"`{data['revisions']['huggingface']['sha'][:12]}`, images from GitHub `{data['revisions']['github']['repo']}` @ "
          f"`{str(data['revisions']['github']['sha'])[:12]}`. Seed {data['seed']}. Dataset fingerprint `{data['dataset_fingerprint'][:16]}`.",
          f"- Evaluation split: **{split}** — {res['splits'][split]['description']}.", ""]

    counts = data["counts"]
    classes = [c for c in counts["train"] if c != "total"]
    L += ["## Dataset counts (images actually used)", "",
          table(["Split", *classes, "Total"],
                [[s, *[str(counts[s][c]) for c in classes], str(counts[s]["total"])] for s in counts if counts[s]["total"] or s in ("train", "val")]),
          ""]
    a = data["audit"]
    L += ["Audit:", "",
          f"- Leaf groups shared by the published train and test lists: {a['published_train_test_shared_groups']} "
          f"(training-side images quarantined: {a['quarantined_images']}).",
          f"- Exact duplicate files across splits (quarantined): {a['exact_duplicates_quarantined_across_splits']}; "
          f"leaf-group overlap between splits: {a['group_overlap_between_splits']}.",
          "- Images without a published leaf ID (treated as separate leaves): " + ", ".join(
              f"{k.split('___')[1]} {v.get('unmapped', 0) + v.get('class_mismatch', 0)}" for k, v in a["leaf_id_status"].items()) + ".",
          *[f"- Limitation: {x}" for x in a["limitations"]], ""]

    L += ["## Model comparison", ""]
    rows = []
    for arch in archs:
        m = res["models"][arch]
        s = m["splits"][split]
        lat, cam = s.get("latency", {}), s.get("gradcam_latency", {})
        rows.append([
            m["display_name"] + (" **(served)**" if m["served"] else ""),
            f3(s["metrics"]["accuracy"]), f3(s["metrics"]["macro_precision"]), f3(s["metrics"]["macro_recall"]),
            f"**{f3(s['metrics']['macro_f1'])}**", f3(m["validation"]["macro_f1"]),
            f"{lat.get('median_ms', 0):.1f} / {lat.get('p95_ms', 0):.1f}", f"{cam.get('median_ms', 0):.0f}",
            f"{m['parameters'] / 1e6:.2f} M", f"{m['size_mb']:.1f} MB", f"{m['train_time_s']:.0f} s",
        ])
    L += [table(["Model", "Accuracy", "Macro P", "Macro R", "Macro F1", "Val macro F1", "Latency median/p95 (ms)",
                 "Grad-CAM (ms)", "Params", "Size", "Train time"], rows), ""]
    lat0 = res["models"][archs[0]]["splits"][split].get("latency", {})
    L += [f"Latency: batch size 1, {lat0.get('warmup')} warm-up runs then {lat0.get('samples')} timed runs, "
          f"{lat0.get('includes')}. Train time is wall-clock including feature extraction (cold start).", ""]

    L += ["## Per-class results", ""]
    for arch in archs:
        m = res["models"][arch]
        pc = m["splits"][split]["metrics"]["per_class"]
        L += [f"**{m['display_name']}**", "",
              table(["Class", "Precision", "Recall", "F1", "Support"],
                    [[p["label"], f3(p["precision"]), f3(p["recall"]), f3(p["f1"]), str(p["support"])] for p in pc]), ""]
        cm = m["splits"][split]["metrics"]["confusion_matrix"]
        labels = m["splits"][split]["metrics"]["confusion_axes"]["labels"]
        L += ["Confusion matrix (rows = reference, columns = predicted):", "",
              table(["", *labels], [[labels[i], *[str(v) for v in row]] for i, row in enumerate(cm)]), ""]

    L += ["## Needs-review trade-off (threshold fixed on validation)", ""]
    rows = []
    for arch in archs:
        m = res["models"][arch]
        s = m["splits"][split]["selective"]
        rows.append([m["display_name"], f3(s["threshold"]), pct(m["review"]["val_coverage"]), pct(s["coverage"]),
                     pct(s["deferral_rate"]), pct(s["overall_error"]), pct(s["accepted_error"]), pct(s["deferred_error"])])
    L += [table(["Model", "Threshold", "Val coverage", "Test coverage", "Deferred", "Error (all)", "Error (accepted)",
                 "Error (deferred)"], rows), "",
          f"Rule: {res['models'][archs[0]]['review']['rule']}", ""]

    if research:
        L += render_research(research, res)
    L += ["## Notes and limitations", ""]
    L += [f"- {n}" for n in res["notes"]]
    L += ["- Grad-CAM is a coarse indication of influential regions at one layer; it is not damaged-area segmentation, "
          "severity, or proof of disease.",
          "- Sensor readings in the demo are simulated; the sensor rules never change image scores, and no model was "
          "trained on photo–sensor pairs.", "",
          "Source: Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using Deep Learning for Image-Based Plant "
          "Disease Detection. Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419 — "
          "PlantVillage images, CC BY-SA 3.0.", ""]
    return "\n".join(L)


def render_research(r: dict, res: dict) -> list[str]:
    L = ["## Research analyses", ""]
    if r.get("statistics_note"):
        L += [f"> {r['statistics_note']}", ""]
    names = {a: res["models"][a]["display_name"] for a in res["models"]}
    if "bootstrap" in r:
        rows = [[names[a], f"{f3(v['accuracy']['point'])} [{f3(v['accuracy']['lo'])}, {f3(v['accuracy']['hi'])}]",
                 f"{f3(v['macro_f1']['point'])} [{f3(v['macro_f1']['lo'])}, {f3(v['macro_f1']['hi'])}]"]
                for a, v in r["bootstrap"]["models"].items()]
        L += ["### 95% bootstrap confidence intervals (resampling leaf groups)", "",
              table(["Model", "Accuracy [95% CI]", "Macro F1 [95% CI]"], rows), "",
              f"Resamples: {r['bootstrap']['resamples']}; unit: {r['bootstrap']['unit']}.", ""]
    if "mcnemar" in r:
        m = r["mcnemar"]
        L += ["### McNemar's exact test (paired, same test images)", "",
              f"- Both correct: {m['both_correct']}, both wrong: {m['both_wrong']}, only {names[m['a']]} correct: {m['only_a']}, "
              f"only {names[m['b']]} correct: {m['only_b']}.",
              f"- Exact two-sided p = {m['p_value']:.4g}. {m['interpretation']}", ""]
    if "risk_coverage" in r:
        rows = [[names[a], f3(v["aurc"]), pct(v["error_at_full_coverage"]),
                 pct(v.get("error_at_80_coverage"))] for a, v in r["risk_coverage"].items()]
        L += ["### Risk–coverage", "", table(["Model", "AURC (lower is better)", "Error @100% coverage", "Error @80% coverage"], rows), ""]
    if "calibration" in r:
        rows = [[names[a], f"{v['ece']:.3f}", f"{v['temperature']:.2f}", f"{v['ece_temperature_scaled']:.3f}",
                 f"{v['nll']:.3f}", f"{v['nll_temperature_scaled']:.3f}"] for a, v in r["calibration"].items()]
        L += ["### Calibration", "", table(["Model", "ECE (15 bins)", "Temperature (fit on val)", "ECE after scaling",
                                            "NLL", "NLL after scaling"], rows), "",
              "Temperature scaling is an analysis only; the app shows raw softmax scores.", ""]
    if "robustness" in r:
        rb = r["robustness"]
        conds = list(next(iter(rb["models"].values())).keys())
        rows = [[c, *[f3(rb["models"][a][c]["macro_f1"]) for a in rb["models"]]] for c in conds]
        L += ["### Robustness to image perturbations (macro F1)", "",
              table(["Condition", *[names[a] for a in rb["models"]]], rows), "",
              rb.get("note", ""), ""]
    if "attention" in r:
        at = r["attention"]
        rows = [[names[a], pct(v["mean_on_leaf_share"]), pct(v["mean_leaf_area_share"]), f"{v['mean_ratio']:.2f}",
                 pct(v["share_mostly_background"]), str(v["n"])] for a, v in at["models"].items()]
        L += ["### Grad-CAM attention analysis (heuristic)", "",
              table(["Model", "Attention on leaf mask", "Leaf area share", "Attention / area ratio",
                     "Images with >50% attention off-leaf", "n"], rows), "",
              at["note"], ""]
    return L


def fmt_ms(x: float | None) -> str:
    return "—" if x is None else (f"{x:.1f} ms" if x < 10 else f"{x:.0f} ms")


def fmt_s(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:.0f} s" if x < 120 else f"{x / 60:.1f} min"


def template_values(profile: str) -> dict[str, str]:
    """Every placeholder used by docs/templates/*.template.md, computed from run outputs."""
    paths = ProfilePaths(profile)
    res = json.loads((paths.eval_dir / "results.json").read_text(encoding="utf-8"))
    rp = paths.eval_dir / "research.json"
    rs = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    split = res["primary_split"]
    served = next(a for a, m in res["models"].items() if m["served"])
    other = next((a for a in res["models"] if a != served), served)
    v: dict[str, str] = {
        "PROFILE": profile, "SPLIT": split.replace("_", " "), "GENERATED": res["generated_at"][:19].replace("T", " ") + " UTC",
        "N": str(res["models"][served]["splits"][split]["metrics"]["n"]),
        "GROUPS": str(rs.get("leaf_groups", "—")),
        "CPU": res["hardware"]["cpu"], "RAM": f"{res['hardware']['ram_gb']:.1f} GB", "OS": res["hardware"]["os"],
        "TORCH": res["hardware"]["torch"],
        "PILOT_TEXT": ("pilot figures: 100 training images per class, evaluated on a held-out pilot subset; the official test "
                       "list was not used") if res.get("pilot") else "full profile: evaluated on the untouched official test list",
        "SELECT_REASON": (res.get("selected") or {}).get("reason", "—"),
    }
    split_rows = [f"| {k.replace('_', ' ')} | {c['total']} |" for k, c in res["dataset"]["counts"].items() if c.get("total")]
    v["SPLIT_ROWS"] = "\n".join(split_rows)
    for key, arch in (("MN", served), ("CNN", other)):
        m = res["models"][arch]
        sd = m["splits"][split]
        met, sel, lat = sd["metrics"], sd["selective"], sd.get("latency") or {}
        v.update({
            f"{key}_NAME": m["display_name"].split(" (")[0], f"{key}_VERSION": f"{arch}/{profile}/{m['run_id']}",
            f"{key}_ACC": f3(met["accuracy"]), f"{key}_F1": f3(met["macro_f1"]), f"{key}_ACC_PCT": pct(met["accuracy"]),
            f"{key}_VALF1": f3(m["validation"]["macro_f1"]), f"{key}_THR": f"{m['review']['threshold']:.3f}",
            f"{key}_COV": pct(sel["coverage"]), f"{key}_ACCERR": pct(sel["accepted_error"]), f"{key}_FULLERR": pct(sel["overall_error"]),
            f"{key}_LAT": fmt_ms(lat.get("median_ms")), f"{key}_P95": fmt_ms(lat.get("p95_ms")),
            f"{key}_TRAIN": fmt_s(m.get("train_time_s")), f"{key}_PARAMS": f"{m['parameters']:,}",
            f"{key}_SIZE": f"{m['size_mb']:.1f} MB", f"{key}_MODE": m.get("training_mode", "—"),
        })
        if rs:
            b = rs["bootstrap"]["models"][arch]
            cal = rs["calibration"][arch]
            v.update({
                f"{key}_ACC_CI": f"[{f3(b['accuracy']['lo'])}, {f3(b['accuracy']['hi'])}]",
                f"{key}_F1_CI": f"[{f3(b['macro_f1']['lo'])}, {f3(b['macro_f1']['hi'])}]",
                f"{key}_AURC": f3(rs["risk_coverage"][arch]["aurc"]),
                f"{key}_ECE": f3(cal["ece"]), f"{key}_ECE_T": f3(cal["ece_temperature_scaled"]),
                f"{key}_MEANCONF": pct(cal["mean_confidence"]),
                f"{key}_BLUR3": f3(rs["robustness"]["models"][arch].get("Blur (radius 3)", {}).get("macro_f1")),
            })
            at = (rs.get("attention") or {}).get("models", {}).get(arch)
            if at:
                v.update({f"{key}_ATT": pct(at["mean_on_leaf_share"], 0), f"{key}_AREA": pct(at["mean_leaf_area_share"], 0),
                          f"{key}_RATIO": f"{at['mean_ratio']:.2f}", f"{key}_PEAK": pct(at["peak_on_leaf"], 0),
                          f"{key}_OFFLEAF": pct(at["share_mostly_background"], 0)})
    if rs:
        mc = rs.get("mcnemar")
        if mc:
            v["MCN_P"] = f"{mc['p_value']:.3g}"
            v["MCN_ONLY_MN"] = str(mc["only_a"] if mc["a"] == served else mc["only_b"])
            v["MCN_ONLY_CNN"] = str(mc["only_b"] if mc["a"] == served else mc["only_a"])
        d = rs["bootstrap"].get("macro_f1_difference")
        if d:  # report as served minus other
            sign = 1 if d["a"] == served else -1
            lo, hi = sorted((sign * d["lo"], sign * d["hi"]))
            v["DIFF"] = f"{sign * d['point']:+.3f}"
            v["DIFF_CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
        rb = rs["robustness"]
        names = [res["models"][a]["display_name"].split(" (")[0] for a in (served, other)]
        rows = [[c, *[f3(rb["models"][a][c]["macro_f1"]) for a in (served, other)]] for c in rb["conditions"]]
        v["ROBUSTNESS_TABLE"] = table(["Condition", *names], rows)
    return v


def render_templates(profile: str) -> list[Path]:
    import re

    vals = template_values(profile)
    tdir = repo_root() / "docs" / "templates"
    if profile == "quick":  # the demo uses the quick model
        targets = {"DEMO.template.md": repo_root() / "DEMO.md", "model-card.template.md": repo_root() / "docs" / "model-card.md"}
    else:
        targets = {"model-card.template.md": repo_root() / "docs" / f"model-card-{profile}.md"}
    written = []
    for name, out in targets.items():
        src = tdir / name
        if not src.exists():
            continue
        text = src.read_text(encoding="utf-8")
        missing = sorted(set(re.findall(r"{{([A-Z0-9_]+)}}", text)) - set(vals))
        text = re.sub(r"{{([A-Z0-9_]+)}}", lambda m: vals.get(m.group(1), "n/a"), text)
        if missing:
            print(f"[report] {name}: no value for {', '.join(missing)} (written as n/a)")
        out.write_text(text, encoding="utf-8")
        written.append(out)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["quick", "full"], default="quick")
    args = ap.parse_args(argv)
    paths = ProfilePaths(args.profile)
    if not (paths.eval_dir / "results.json").exists():
        print("[report] results.json missing; run evaluation first")
        return 2
    out = repo_root() / "docs" / f"results-{args.profile}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(args.profile), encoding="utf-8")
    print(f"[report] wrote {out}")
    for p in render_templates(args.profile):
        print(f"[report] wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
