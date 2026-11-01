#!/usr/bin/env python3
"""Post hoc miss / false-positive decomposition of the primary IoU endpoint.

Reads only the stored W x seed abnormal-class confusion counts of the 108
10,000-update runs (no checkpoint, prediction, training or new split).

For each model, condition, reference-positive W and seed, with union
U = TP + FP + FN:

    1 - IoU = FN/U + FP/U          (miss share + false-positive share)

Shares are averaged over seeds within W and then over the 45 reference-positive
W, exactly as the primary endpoint, so condition differences decompose
additively:  IoU_c1 - IoU_c2 = (miss_c2 - miss_c1) + (fp_c2 - fp_c1).
Pixel recall TP/(TP+FN) is reported alongside. Precision is not used because it
is undefined for W x seed cells with no predicted abnormal pixels.

Intervals: paired W-bootstrap percentile 95% (10,000 resamples, seed 20260804),
pointwise, post hoc, with no multiplicity-adjusted claim. The three
reference-zero W are summarized separately as predicted abnormal pixels per frame.

Run from /ssd1/choi/nia_develop in conda nia:
    PYTHONDONTWRITEBYTECODE=1 python icce_2027/revision_analysis_20261019/error_decomposition.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from leakage_72.src.statistics import w_cluster_bootstrap  # noqa: E402

SOURCES = {
    "deeplab_seed_W": ROOT / "icce_2027/long_budget_analysis_20260920/primary_seed_W.csv",
    "extension_seed_W": ROOT / "icce_2027/model_extension_analysis_20261007/primary_seed_W.csv",
    "deeplab_estimates": ROOT / "icce_2027/long_budget_analysis_20260920/primary_estimates.csv",
    "extension_estimates": ROOT / "icce_2027/model_extension_analysis_20261007/primary_estimates.csv",
}
MODELS = ("deeplabv3_resnet50", "segformer_b0", "unet_resnet50")
CONDITIONS = ("adjacent", "embargo_1000ms", "w_excluded")
LABELS = {"adjacent": "A", "embargo_1000ms": "E1000", "w_excluded": "X"}
CONTRASTS = (("adjacent", "w_excluded"), ("adjacent", "embargo_1000ms"), ("embargo_1000ms", "w_excluded"))
SEEDS = ("17", "29", "41")
METRICS = ("iou", "miss_share", "fp_share", "recall")
BOOT_SEED = 20260804


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_rows() -> list[dict]:
    rows = [dict(r, model=MODELS[0]) for r in read(SOURCES["deeplab_seed_W"])]
    rows += read(SOURCES["extension_seed_W"])
    require(len(rows) == 3 * 3 * 3 * 48, f"expected 1296 W x seed rows, got {len(rows)}")
    for r in rows:
        for k in ("frame_count", "abnormal_tp", "abnormal_fp", "abnormal_fn", "abnormal_gt_pixels"):
            r[k] = int(r[k])
        require(r["abnormal_tp"] + r["abnormal_fn"] == r["abnormal_gt_pixels"], "TP + FN != reference pixels")
    return rows


def stored_estimates() -> dict:
    out = {}
    for r in read(SOURCES["deeplab_estimates"]):
        out[MODELS[0], r["condition"]] = float(r["estimate_10k"])
    for r in read(SOURCES["extension_estimates"]):
        out[r["model"], r["condition"]] = float(r["IoU"])
    return out


def per_w(rows: list[dict]) -> tuple[dict, dict]:
    """Seed-first W means for reference-positive W; FP/frame for reference-zero W."""
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["model"], r["condition"], r["work_id"]), {})[r["seed"]] = r
    positive, zero = {}, {}
    for (model, condition, w), by_seed in cells.items():
        require(set(by_seed) == set(SEEDS), f"incomplete seeds for {model} {condition} {w}")
        gt = {s: by_seed[s]["abnormal_gt_pixels"] for s in SEEDS}
        require(len(set(gt.values())) == 1, "reference support differs across seeds")
        if gt[SEEDS[0]] == 0:
            zero.setdefault((model, condition), {})[w] = float(np.mean(
                [by_seed[s]["abnormal_fp"] / by_seed[s]["frame_count"] for s in SEEDS]))
            continue
        values = {m: [] for m in METRICS}
        for s in SEEDS:
            tp, fp, fn = (by_seed[s][k] for k in ("abnormal_tp", "abnormal_fp", "abnormal_fn"))
            union = tp + fp + fn
            values["iou"].append(tp / union)
            values["miss_share"].append(fn / union)
            values["fp_share"].append(fp / union)
            values["recall"].append(tp / (tp + fn))
        for m in METRICS:
            positive.setdefault((model, condition, m), {})[w] = float(np.mean(values[m]))
    return positive, zero


def main() -> None:
    require(os.environ.get("CONDA_DEFAULT_ENV") == "nia", "Activate conda nia before running this script")
    before = {k: sha256(p) for k, p in SOURCES.items()}
    positive, zero = per_w(load_rows())
    stored = stored_estimates()
    estimates, contrasts, zero_rows = [], [], []
    for model in MODELS:
        for condition in CONDITIONS:
            iou_w = positive[model, condition, "iou"]
            require(len(iou_w) == 45, "expected 45 reference-positive W")
            iou = float(np.mean(list(iou_w.values())))
            require(abs(iou - stored[model, condition]) < 1e-12, f"IoU recomputation mismatch {model} {condition}")
            for w in iou_w:
                total = (positive[model, condition, "iou"][w] + positive[model, condition, "miss_share"][w]
                         + positive[model, condition, "fp_share"][w])
                require(abs(total - 1) < 1e-12, "IoU + miss share + FP share != 1")
            for m in METRICS:
                stat = w_cluster_bootstrap(positive[model, condition, m], random_seed=BOOT_SEED)
                estimates.append({"model": model, "condition": LABELS[condition], "metric": m,
                                  "estimate": stat["estimate"], "ci95_low": stat["ci_95_percentile"][0],
                                  "ci95_high": stat["ci_95_percentile"][1], "reference_positive_W": 45})
            zero_w = zero[model, condition]
            require(sorted(zero_w) == ["W013", "W045", "W055"], "unexpected reference-zero W")
            zero_rows.append({"model": model, "condition": LABELS[condition],
                              "fp_pixels_per_frame_W_macro": float(np.mean(list(zero_w.values()))),
                              **{f"fp_pixels_per_frame_{w}": v for w, v in sorted(zero_w.items())}})
        for left, right in CONTRASTS:
            by_metric = {}
            for m in METRICS:
                a, b = positive[model, left, m], positive[model, right, m]
                diffs = {w: a[w] - b[w] for w in sorted(a)}
                stat = w_cluster_bootstrap(diffs, random_seed=BOOT_SEED)
                arr = np.array(list(diffs.values()))
                by_metric[m] = stat["estimate"]
                contrasts.append({"model": model, "contrast": f"{LABELS[left]}-{LABELS[right]}", "metric": m,
                                  "difference": stat["estimate"], "ci95_low": stat["ci_95_percentile"][0],
                                  "ci95_high": stat["ci_95_percentile"][1],
                                  "positive_W": int((arr > 0).sum()), "negative_W": int((arr < 0).sum()),
                                  "zero_W": int((arr == 0).sum())})
            # Exact additivity: Delta IoU = -(Delta miss share) - (Delta FP share).
            require(abs(by_metric["iou"] + by_metric["miss_share"] + by_metric["fp_share"]) < 1e-12,
                    "decomposition is not additive")
    require(before == {k: sha256(p) for k, p in SOURCES.items()}, "source changed during analysis")

    def save(name: str, rows: list[dict]) -> None:
        with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    save("error_decomposition_estimates.csv", estimates)
    save("error_decomposition_contrasts.csv", contrasts)
    save("reference_zero_fp_pixels.csv", zero_rows)
    summary = {
        "scope": "Post hoc descriptive decomposition of the stored primary endpoint; no checkpoint, prediction, "
                 "training, new split or new hypothesis test.",
        "identity": "1 - IoU = FN/U + FP/U with U = TP + FP + FN, per W x seed; seed-first within W, then mean "
                    "over 45 reference-positive W. Contrasts: Delta IoU = -Delta miss_share - Delta fp_share.",
        "recall": "TP/(TP+FN) per W x seed, same aggregation. Precision omitted: undefined in W x seed cells "
                  "with no predicted abnormal pixels.",
        "intervals": {"method": "paired W-bootstrap percentile 95%, pointwise", "resamples": 10000,
                      "seed": BOOT_SEED, "multiplicity_claim": None, "p_values": None},
        "reference_zero_W": "W013, W045, W055: predicted abnormal pixels per frame (all are false positives), "
                            "seed-first within W then W-macro; descriptive only.",
        "checks": {"rows": 1296, "iou_matches_stored_primary_estimates": True,
                   "per_W_identity_holds": True, "contrast_additivity_holds": True,
                   "sources_unchanged": True},
        "sources": {k: {"path": str(p.relative_to(ROOT)), "sha256": before[k]} for k, p in SOURCES.items()},
        "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha256(Path(__file__)),
    }
    (HERE / "error_decomposition_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pp = lambda v: f"{100 * v:+.2f}"
    print("model / contrast       dIoU    -dMiss   -dFP    dRecall   (pp; CI for each in CSV)")
    for model in MODELS:
        for left, right in CONTRASTS:
            c = {r["metric"]: r for r in contrasts
                 if r["model"] == model and r["contrast"] == f"{LABELS[left]}-{LABELS[right]}"}
            print(f"{model[:10]:10s} {LABELS[left]:>5s}-{LABELS[right]:<5s} {pp(c['iou']['difference'])}  "
                  f"{pp(-c['miss_share']['difference'])}  {pp(-c['fp_share']['difference'])}  "
                  f"{pp(c['recall']['difference'])}")


if __name__ == "__main__":
    main()
