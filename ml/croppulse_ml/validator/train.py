"""Fit, compare and evaluate the input validator: ``python -m croppulse_ml.validator.train``.

* Fit on ``train``. Choose the regularisation, method and every threshold on ``val``.
* ``test`` is scored once, afterwards, for reporting only.
* The operating point is the lowest false acceptance on ``val`` that keeps false
  rejection of supported tomato leaves at or below ``MAX_FALSE_REJECTION``.

The disease checkpoint is read (for the confidence baselines), never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import v2 as T

from ..data.splits import SEED
from ..inference import Predictor
from ..labels import DISPLAY_LABELS
from ..paths import ProfilePaths
from ..review import review_status
from ..transforms import TransformSpec, _normalize, model_view, normalize_orientation
from .data import ROLES, build, load_manifest, local_path, validator_dir
from .runtime import (FILE_NAME, NOT_LEAF, OTHER_LEAF, SUPPORTED, TOMATO, InputValidator, decide, head_probs, knn_distance,
                      mahalanobis_distance, new_backbone, quality_measures, quality_problems, save_validator, unit)

MAX_FALSE_REJECTION = 0.05
AUG_VIEWS = 3
LABEL_PRECISION = 0.95
METHOD_TITLES = {
    "msp": "Softmax confidence (baseline)", "entropy": "Softmax entropy", "energy": "Energy score",
    "knn": "Nearest-neighbour distance", "mahalanobis": "Mahalanobis distance", "head": "Tomato/leaf classifier",
    "head+knn": "Classifier + nearest neighbour", "head+mahalanobis": "Classifier + Mahalanobis",
}


def log(msg: str) -> None:
    print(f"[validator] {msg}", flush=True)


# ------------------------------------------------------------------ features
def load_view(row: dict) -> Image.Image:
    with Image.open(local_path(row)) as im:
        im.draft("RGB", (1024, 1024))  # decode large JPEGs at reduced size; the view is only 224 px
        return model_view(normalize_orientation(im))


def _augment(view: Image.Image) -> Image.Image:
    aug = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.9, 1.1), antialias=True), T.RandomHorizontalFlip(),
                     T.RandomVerticalFlip(), T.RandomRotation(20), T.ColorJitter(0.25, 0.25, 0.2, 0.02)])
    return aug(view)


def imagenet_backbone():
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    net = new_backbone()
    net.load_state_dict(torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1)).state_dict())
    return net


@torch.inference_mode()
def run_model(fn, views: list[Image.Image], batch: int = 64) -> np.ndarray:
    norm = _normalize(TransformSpec())
    return np.concatenate([fn(torch.stack([norm(v) for v in views[i:i + batch]])).numpy() for i in range(0, len(views), batch)])


def extract(rows: list[dict], predictor: Predictor, backbone, cache, chunk: int = 256) -> dict[str, np.ndarray]:
    """Features, disease logits and quality per image, cached per image so changing the data only computes what is new."""
    tag = hashlib.sha256(f"{predictor.loaded.run_id}|v3|{AUG_VIEWS}".encode()).hexdigest()[:12]
    path = cache / f"validator_features_{tag}.npz"
    known: dict[str, tuple] = {}
    if path.exists():
        with np.load(path) as c:
            d = dict(c)
        known = {k: (d["feats"][i], d["logits"][i], d["quality"][i], d["aug"][i]) for i, k in enumerate(d["keys"])}
    keys = [f"{r['sha256'][:32]}{'+' if r['split'] == 'train' else ''}" for r in rows]
    todo = [i for i, k in enumerate(keys) if k not in known]
    log(f"features: {len(rows) - len(todo)} cached, {len(todo)} to compute")
    t0 = time.time()
    dim = backbone[0][-1].out_channels
    with ThreadPoolExecutor(6) as ex:
        for s in range(0, len(todo), chunk):
            part = todo[s:s + chunk]
            views = list(ex.map(lambda i: load_view(rows[i]), part))
            feats, logits = run_model(backbone, views), run_model(predictor.model, views)
            aug = np.zeros((len(part), AUG_VIEWS, dim), dtype=np.float32)
            tr = [j for j, i in enumerate(part) if rows[i]["split"] == "train"]
            if tr:
                extra = []
                for j in tr:
                    torch.manual_seed(int(rows[part[j]]["sha256"][:8], 16))
                    extra += [_augment(views[j]) for _ in range(AUG_VIEWS)]
                aug[tr] = run_model(backbone, extra).reshape(len(tr), AUG_VIEWS, dim)
            for j, i in enumerate(part):
                known[keys[i]] = (feats[j], logits[j], np.array([*quality_measures(views[j]).values()]), aug[j])
    if todo:
        cache.mkdir(parents=True, exist_ok=True)
        cols = list(zip(*known.values()))
        np.savez(path, keys=np.array(list(known)), feats=np.stack(cols[0]), logits=np.stack(cols[1]), quality=np.stack(cols[2]), aug=np.stack(cols[3]))
        log(f"computed in {time.time() - t0:.0f} s")
    got = [known[k] for k in keys]
    aug = np.concatenate([np.stack([g[3][v] for g, r in zip(got, rows) if r["split"] == "train"]) for v in range(AUG_VIEWS)])
    return {"feats": np.stack([g[0] for g in got]), "logits": np.stack([g[1] for g in got]), "quality": np.stack([g[2] for g in got]), "aug": aug}


# ------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "lo": None, "hi": None}
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": int(k), "n": int(n), "rate": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h)}


def auroc(pos: np.ndarray, neg: np.ndarray, resamples: int = 500) -> dict:
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    rng = np.random.default_rng(SEED)
    bs = [roc_auc_score(y, np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(resamples)]
    return {"point": float(roc_auc_score(y, np.r_[pos, neg])), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}


def groups_for(rows: list[dict]) -> dict[str, np.ndarray]:
    """Named evaluation groups (boolean masks) other than supported tomato leaves."""
    def m(fn):
        return np.array([fn(r) for r in rows])

    return {
        "Banana (never seen)": m(lambda r: r["crop"] == "banana"),
        "Mango (never seen)": m(lambda r: r["crop"] == "mango"),
        "Cherry, raspberry, soybean (never seen)": m(lambda r: r["crop"] in ("cherry", "raspberry", "soybean")),
        "Potato": m(lambda r: r["crop"] == "potato"),
        "Other crops seen in training": m(lambda r: r["role"] == "other_leaf" and r["crop"] not in
                                          ("banana", "mango", "cherry", "raspberry", "soybean", "potato")),
        "Objects": m(lambda r: r["crop"] == "object"),
        "Unrelated photographs": m(lambda r: r["crop"] == "unrelated photograph"),
        "Flowering plants, not leaves": m(lambda r: r["crop"].startswith("flowering")),
    }


# ------------------------------------------------------------------ threshold search (validation only)
def search(scores: list[np.ndarray], pos: np.ndarray, negs: list[np.ndarray], bad_quality: np.ndarray) -> dict:
    """Thresholds (accept if every score >= its threshold) with the lowest mean false acceptance over ``negs``."""
    n_pos = int(pos.sum())
    grids = [np.unique(np.r_[-np.inf, np.sort(s[pos])[: int(MAX_FALSE_REJECTION * n_pos) + 2]]) for s in scores]
    best = None
    combos = [(a,) for a in grids[0]] if len(grids) == 1 else [(a, b) for a in grids[0] for b in grids[1]]
    for combo in combos:
        ok = ~bad_quality
        for s, t in zip(scores, combo):
            ok = ok & (s >= t)
        frr = 1 - ok[pos].mean()
        if frr > MAX_FALSE_REJECTION:
            continue
        far = float(np.mean([ok[g].mean() for g in negs]))
        key = (round(far, 9), frr)
        if best is None or key < best[0]:
            best = (key, combo, far, float(frr))
    if best is None:
        raise RuntimeError("fixed rejections alone exceed the false-rejection budget")
    return {"thresholds": [float(x) for x in best[1]], "val_far": best[2], "val_frr": best[3]}


def label_threshold(p: np.ndarray, is_role: np.ndarray) -> float:
    """Lowest probability at which naming the reason ('other crop', 'no leaf') is right at least 95% of the time."""
    for t in np.arange(0.5, 1.0, 0.01):
        hit = p >= t
        if hit.any() and is_role[hit].mean() >= LABEL_PRECISION:
            return float(round(t, 2))
    return 0.99


def degradations() -> dict:
    return {
        "Blur, radius 2 px": lambda v: v.filter(ImageFilter.GaussianBlur(2)),
        "Blur, radius 4 px": lambda v: v.filter(ImageFilter.GaussianBlur(4)),
        "Blur, radius 8 px": lambda v: v.filter(ImageFilter.GaussianBlur(8)),
        "Very dark (12% brightness)": lambda v: ImageEnhance.Brightness(v).enhance(0.12),
        "Overexposed (3x)": lambda v: ImageEnhance.Brightness(v).enhance(3.0),
        "Low contrast (8%)": lambda v: ImageEnhance.Contrast(v).enhance(0.08),
    }


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["quick", "full"], default="quick")
    ap.add_argument("--reuse-data", action="store_true", help="use the existing manifest without checking downloads")
    args = ap.parse_args(argv)
    t0 = time.time()
    paths = ProfilePaths(args.profile)
    out_dir = validator_dir(args.profile)
    if not (args.reuse_data and (out_dir / "manifest.csv").exists()):
        build(args.profile)
    rows = load_manifest(args.profile)
    predictor = Predictor.from_selection(paths.models_dir)
    backbone = imagenet_backbone()
    F = extract(rows, predictor, backbone, paths.features_dir)
    f, z, qual = F["feats"].astype(np.float64), F["logits"].astype(np.float64), F["quality"]
    role = np.array([ROLES.index(r["role"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    tr, va, te = split == "train", split == "val", split == "test"
    sup = role == SUPPORTED

    # --- fit on train
    ref_rows = tr & sup
    reference = unit(f[ref_rows])
    cond = np.array([r["condition"] for r in rows])
    means = np.stack([reference[cond[ref_rows] == c].mean(axis=0) for c in DISPLAY_LABELS])
    centred = np.concatenate([reference[cond[ref_rows] == c] - means[i] for i, c in enumerate(DISPLAY_LABELS)])
    maha = {"means": means, "precision": LedoitWolf(assume_centered=True).fit(centred).precision_}
    xtr = np.concatenate([f[tr], F["aug"].astype(np.float64)])
    ytr = np.concatenate([role[tr]] * (1 + AUG_VIEWS))
    mean, scale = xtr.mean(axis=0), xtr.std(axis=0) + 1e-6
    best = None
    for c in (0.0003, 0.001, 0.003, 0.01, 0.03):
        lr = LogisticRegression(C=c, max_iter=600, class_weight="balanced").fit((xtr - mean) / scale, ytr)
        head = {"weights": lr.coef_, "bias": lr.intercept_, "mean": mean, "scale": scale}
        pv = head_probs(f[va], head)
        loss = float(np.mean([-np.log(np.maximum(pv[role[va] == k, k], 1e-12)).mean() for k in range(len(ROLES))]))
        log(f"classifier C={c}: balanced val log-loss {loss:.4f}")
        if best is None or loss < best[0]:
            best = (loss, c, head)
    val_loss, chosen_c, head = best

    # --- scores for every method (higher = more like a supported tomato leaf)
    p = head_probs(f, head)
    zz = z - z.max(axis=1, keepdims=True)
    soft = np.exp(zz) / np.exp(zz).sum(axis=1, keepdims=True)
    S = {
        "msp": soft.max(axis=1), "entropy": (soft * np.log(np.maximum(soft, 1e-12))).sum(axis=1),
        "energy": z.max(axis=1) + np.log(np.exp(zz).sum(axis=1)),
        "knn": -knn_distance(f, reference), "mahalanobis": -mahalanobis_distance(f, **maha), "head": p[:, SUPPORTED],
    }

    # --- quality limits: extremes of genuine validation tomato photos (lab and field together)
    clean = qual[va & np.isin(role, TOMATO)]
    limits = {"sharpness_min": np.percentile(clean[:, 0], 0.5), "contrast_min": np.percentile(clean[:, 1], 0.5),
              "brightness_min": np.percentile(clean[:, 2], 0.25), "brightness_max": np.percentile(clean[:, 2], 99.75)}
    limits = {k: float(v) for k, v in limits.items()}
    qd = [dict(zip(("sharpness", "contrast", "brightness"), q)) for q in qual]
    bad = np.array([bool(quality_problems(q, limits)) for q in qd])

    # --- choose method and thresholds on val. Each kind of unsupported input counts equally. Methods that use the
    # classifier also reject what it confidently names "other crop" or "no leaf", exactly as the server does.
    name_leaf = label_threshold(p[va, OTHER_LEAF], role[va] == OTHER_LEAF)
    name_not = label_threshold(p[va, NOT_LEAF], role[va] == NOT_LEAF)
    named = bad | (p[:, OTHER_LEAF] >= name_leaf) | (p[:, NOT_LEAF] >= name_not)
    negs = [va & (role == ROLES.index(r)) for r in ("other_leaf", "not_leaf", "tomato_field", "tomato_other_condition")]
    chosen: dict[str, dict] = {}
    for m in METHOD_TITLES:
        parts = m.split("+")
        chosen[m] = {"parts": parts, **search([S[k] for k in parts], va & sup, negs, named if "head" in parts else bad)}
        log(f"{m:18s} val false acceptance {chosen[m]['val_far']:.3f} at false rejection {chosen[m]['val_frr']:.3f}")
    deployable = ["head+knn", "head+mahalanobis"]  # the approved design needs a crop check and a domain check
    selected = min(deployable, key=lambda m: (round(chosen[m]["val_far"], 6), chosen[m]["val_frr"], len(m)))
    dist_method = selected.split("+")[1]
    thresholds = {"supported": chosen[selected]["thresholds"][0], "distance": -chosen[selected]["thresholds"][1],
                  "other_leaf": name_leaf, "not_leaf": name_not}
    if not math.isfinite(thresholds["supported"]):
        thresholds["supported"] = 0.0
    if not math.isfinite(thresholds["distance"]):
        thresholds["distance"] = 1e9
    log(f"selected {selected}: {thresholds}")

    data_report = json.loads((out_dir / "data_report.json").read_text(encoding="utf-8"))
    created = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    version = f"input-validator/{args.profile}/{created}-{data_report['fingerprint'][:6]}"
    meta = {"version": version, "created_at": created, "profile": args.profile, "method": selected, "seed": SEED,
            "data_fingerprint": data_report["fingerprint"], "disease_model_run_id": predictor.loaded.run_id}
    vpath = paths.models_dir / FILE_NAME
    save_validator(vpath, backbone=backbone, head=head, reference=reference, mahalanobis=maha, distance_method=dist_method,
                   thresholds=thresholds, quality_limits=limits, meta=meta)

    # --- test: once, through the saved file and the server's own decision function
    v = InputValidator.load(vpath)
    pt, dt = head_probs(f, v.head), v.distance(f)
    states = np.array([decide(pt[i], float(dt[i]), quality_problems(qd[i], v.quality), v.thresholds)[0] for i in range(len(rows))])
    ok = states == "supported"
    groups = {k: g & te for k, g in groups_for(rows).items()}
    unsupported = te & np.isin(role, [OTHER_LEAF, NOT_LEAF])
    other_cond, field_t = te & (role == ROLES.index("tomato_other_condition")), te & (role == ROLES.index("tomato_field"))
    pos = te & sup

    def acceptance(mask, accept=ok):
        return wilson(int(accept[mask].sum()), int(mask.sum()))

    def state_counts(mask):
        return {s: int((states[mask] == s).sum()) for s in ("supported", "unsupported_crop", "invalid_image", "poor_quality", "unable_to_verify")}

    methods = []
    for m, title in METHOD_TITLES.items():
        c = chosen[m]
        acc = ~(named if "head" in c["parts"] else bad)
        for k, t in zip(c["parts"], c["thresholds"]):
            acc = acc & (S[k] >= t)
        if len(c["parts"]) == 1:
            score = S[m]
        else:  # rank against validation tomato leaves; the weaker check decides
            score = np.min([np.searchsorted(np.sort(S[k][va & sup]), S[k]) / (va & sup).sum() + 1e-3 * p[:, SUPPORTED] for k in c["parts"]], axis=0)
        methods.append({
            "id": m, "title": title, "selected": m == selected, "val_far": c["val_far"], "val_frr": c["val_frr"],
            "auroc_unsupported": auroc(score[pos], score[unsupported]), "auroc_field_tomato": auroc(score[pos], score[field_t]),
            "auroc_other_condition": auroc(score[pos], score[other_cond]),
            "false_acceptance": acceptance(unsupported, acc), "false_rejection": wilson(int((~acc[pos]).sum()), int(pos.sum())),
            "banana_false_acceptance": acceptance(groups["Banana (never seen)"], acc),
            "field_tomato_accepted": acceptance(field_t, acc), "other_condition_accepted": acceptance(other_cond, acc),
        })

    labels = np.array([DISPLAY_LABELS.index(r["supported_label"]) if r["supported_label"] else -1 for r in rows])
    pred = soft.argmax(axis=1)
    thr = predictor.loaded.review_threshold
    reviewed_ok = np.array([review_status(float(s), thr) == "accepted" for s in soft.max(axis=1)])

    def disease(mask):
        n, a = int(mask.sum()), mask & ok
        final = a & reviewed_ok
        right = pred == labels
        return {"n": n, "accuracy_without_validation": wilson(int(right[mask].sum()), n), "coverage": wilson(int(a.sum()), n),
                "accuracy_on_accepted": wilson(int(right[a].sum()), int(a.sum())),
                "correct_and_shown": wilson(int((right & a).sum()), n),
                "coverage_after_review": wilson(int(final.sum()), n), "accuracy_after_review": wilson(int(right[final].sum()), int(final.sum()))}

    fl = field_t & (labels >= 0)
    src = np.array([r["source"] for r in rows])
    per_class_field = {DISPLAY_LABELS[k]: wilson(int((pred[fl & (labels == k)] == k).sum()), int((fl & (labels == k)).sum())) for k in range(4)}

    # Degraded copies of held-out tomato leaves, through the full server path.
    idx = np.where(pos & ok)[0][:100]
    views = [load_view(rows[i]) for i in idx]
    quality = []
    for name, fn in degradations().items():
        res = [v.validate(fn(w)) for w in views]
        wrong = int(sum(predictor.predict(fn(w)).predicted_index != labels[i] for w, i in zip(views, idx)))
        quality.append({"condition": name, "flagged_poor_quality": wilson(sum(r.state == "poor_quality" for r in res), len(res)),
                        "rejected_for_any_reason": wilson(sum(not r.accepted for r in res), len(res)),
                        "disease_model_error_if_scored": wilson(wrong, len(res))})

    # Latency, one image at a time, and agreement between batch evaluation and serving.
    lat_v, lat_d, agree = [], [], 0
    for n, i in enumerate(np.where(te)[0][:: max(1, int(te.sum()) // 70)][:70]):
        with Image.open(local_path(rows[i])) as im:
            im.draft("RGB", (1024, 1024))
            img = normalize_orientation(im)
        r = v.validate(img)
        d = predictor.predict(img)
        agree += r.state == states[i]
        if n >= 10:
            lat_v.append(r.ms)
            lat_d.append(d.inference_ms)

    tom_te = te & np.isin(role, TOMATO)
    crop_ok = p[:, TOMATO].sum(axis=1) >= 0.5
    results = {
        "version": version, "created_at": created, "profile": args.profile, "selected_method": selected,
        "max_false_rejection": MAX_FALSE_REJECTION, "thresholds": thresholds, "quality_limits": limits,
        "classifier": {"C": chosen_c, "val_balanced_log_loss": val_loss}, "n": {s: int((split == s).sum()) for s in ("train", "val", "test")},
        "operating_rule": f"Lowest mean false acceptance on validation images (other leaves, non-leaves, field tomato photos and unsupported tomato diseases weighted "
                          f"equally) with at most {MAX_FALSE_REJECTION:.0%} of supported validation leaves rejected.",
        "methods": methods,
        "false_acceptance": {"all_unsupported": acceptance(unsupported),
                             "unseen_crops": acceptance(te & np.array([r["crop"] in ("banana", "mango", "cherry", "raspberry", "soybean") for r in rows])),
                             "groups": [{"group": k, **acceptance(g), "states": state_counts(g)} for k, g in groups.items()]},
        "false_rejection": {**wilson(int((~ok[pos]).sum()), int(pos.sum())), "states": state_counts(pos),
                            "by_class": {c: wilson(int((~ok[pos & (cond == c)]).sum()), int((pos & (cond == c)).sum())) for c in DISPLAY_LABELS}},
        "other_tomato_conditions": {**acceptance(other_cond), "states": state_counts(other_cond),
                                    "by_condition": {c: acceptance(other_cond & (cond == c)) for c in sorted(set(cond[other_cond]))}},
        "field_tomato": {**acceptance(field_t), "states": state_counts(field_t),
                         "recognised_as_tomato": wilson(int(crop_ok[field_t].sum()), int(field_t.sum())),
                         "by_source": {s: {"accepted": acceptance(field_t & (src == s)), "disease": disease(fl & (src == s))}
                                       for s in sorted(set(src[field_t]))},
                         "disease": disease(fl), "per_class_accuracy_without_validation": per_class_field},
        "crop_identification": {"tomato_recognised": wilson(int(crop_ok[tom_te].sum()), int(tom_te.sum())),
                                "other_input_called_tomato": wilson(int(crop_ok[unsupported].sum()), int(unsupported.sum()))},
        "end_to_end": disease(pos),
        "undeserved_disease_results": {"before": wilson(int((unsupported | other_cond).sum()), int((unsupported | other_cond).sum())),
                                       "after": acceptance(unsupported | other_cond)},
        "quality_stress": quality,
        "latency": {"validator_median_ms": float(np.median(lat_v)), "validator_p95_ms": float(np.percentile(lat_v, 95)),
                    "disease_model_median_ms": float(np.median(lat_d)), "samples": len(lat_v), "torch_threads": torch.get_num_threads()},
        "serving_agreement": {"same_state": agree, "n": len(lat_v) + 10},
        "data": {k: data_report[k] for k in ("counts", "crops_per_split", "near_duplicates_removed", "sources", "downloaded_bytes")},
        "runtime_s": round(time.time() - t0, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (out_dir / "predictions_test.jsonl").open("w", encoding="utf-8") as fh:
        for i in np.where(te)[0]:
            fh.write(json.dumps({"sample_id": rows[i]["sample_id"], "source": rows[i]["source"], "role": rows[i]["role"], "crop": rows[i]["crop"],
                                 "condition": rows[i]["condition"], "state": states[i], "tomato": round(float(pt[i][TOMATO].sum()), 4),
                                 "supported": round(float(pt[i][SUPPORTED]), 4), "distance": round(float(dt[i]), 4)}) + "\n")
    fa, fr = results["false_acceptance"]["all_unsupported"], results["false_rejection"]
    log(f"test: unsupported accepted {fa['k']}/{fa['n']}, supported rejected {fr['k']}/{fr['n']}; {results['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
