"""Review saved RGB model-extension outputs without training or inference.

This analysis implementation was written after results existed. Its endpoints,
seed/W aggregation, bootstrap, sign-flip test and six-test Holm family were
frozen in model_extension_72/PROTOCOL.md before the new model runs.
"""
from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from icce_2027.model_extension_72.core import (
    PROJECT_ROOT, SUITE_ROOT, MODELS, CONDITIONS, SEEDS, PRIMARY_CONTRASTS, identities,
)
from leakage_72.src.io_utils import ordered_sequence_sha256, sha256_file, utc_now
from leakage_72.src.statistics import paired_w_analysis, holm_adjust, w_cluster_bootstrap

OUT = Path(__file__).resolve().parent
PAIRS = (("adjacent", "w_excluded"), ("adjacent", "embargo_1000ms"),
         ("embargo_1000ms", "w_excluded"))


def save_json(name, value):
    with (OUT / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def save_csv(name, rows):
    with (OUT / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    audit = json.loads((OUT / "integrity_audit.json").read_text())
    if audit["status"] != "PASS" or audit["summary"]["completed_and_verified"] != 72:
        raise ValueError("all 72 results must pass the completion/checkpoint audit first")
    frozen = json.loads((SUITE_ROOT / "decisions/freeze.json").read_text())
    for path in ("leakage_72/src/statistics.py", "icce_2027/model_extension_72/PROTOCOL.md"):
        if sha256_file(PROJECT_ROOT / path) != frozen["source_sha256"][path]:
            raise ValueError("analysis mechanics differ from the frozen source")
    inputs = {}
    rows = []
    frame_reference_by_fold = {}
    checks = Counter()

    def read_json(path):
        inputs[str(path.relative_to(PROJECT_ROOT))] = sha256_file(path)
        return json.loads(path.read_text())

    def require(value, label):
        if not value:
            raise ValueError(label)
        checks[label] += 1

    for identity in identities():
        attempts = sorted((SUITE_ROOT / "runs" / identity.relative_directory / "attempts").glob("attempt_*"))
        require(len(attempts) == 1, "one attempt per identity")
        directory = attempts[0]
        split = read_json(directory / "split_contract.json")
        metrics = read_json(directory / "evaluation/metrics.json")
        csv_path = directory / "evaluation/per_w.csv"
        inputs[str(csv_path.relative_to(PROJECT_ROOT))] = sha256_file(csv_path)
        with csv_path.open(newline="") as stream:
            wrows = list(csv.DictReader(stream))
        frame_path = directory / "evaluation/per_frame.jsonl.gz"
        inputs[str(frame_path.relative_to(PROJECT_ROOT))] = sha256_file(frame_path)
        with gzip.open(frame_path, "rt", encoding="utf-8") as stream:
            frames = [json.loads(line) for line in stream]
        require(len(frames) == split["test"]["frames"] == (1478, 1649, 1548, 1385)[identity.fold],
                "correct per-fold evaluation frame counts")
        keys = [frame["pair_key"] for frame in frames]
        require(len(set(keys)) == len(keys), "unique evaluation frame keys")
        require(ordered_sequence_sha256(keys) == split["test"]["ordered_pair_key_sha256"],
                "evaluation frame order matches frozen test manifest")
        support = sorted((frame["pair_key"], frame["work_id"], frame["valid_pixels"],
                          frame["reference_abnormal_pixels"]) for frame in frames)
        previous = frame_reference_by_fold.setdefault(identity.fold, support)
        require(support == previous, "identical frame/reference support across models conditions seeds")
        pooled = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
        frame_counts = Counter()
        for frame in frames:
            cm = np.asarray(frame["confusion_flat"], dtype=np.int64).reshape(3, 3)
            require(np.all(cm >= 0) and int(cm.sum()) == frame["valid_pixels"], "frame confusion counts valid")
            pooled[frame["work_id"]] += cm
            frame_counts[frame["work_id"]] += 1
        require(len(wrows) == len(pooled) == 12, "12 W per fold")
        require({r["work_id"] for r in wrows} == set(pooled), "saved W support equals pooled frame support")
        positive, zero, fold_iou = [], [], []
        for row in wrows:
            w = row["work_id"]
            cm = pooled[w]
            require(np.array_equal(cm, np.asarray(json.loads(row["confusion"]), dtype=np.int64)),
                    "frame confusion pools exactly to saved W confusion")
            tp = int(cm[2, 2])
            fp = int(cm[:, 2].sum() - tp)
            fn = int(cm[2, :].sum() - tp)
            require((tp, fp, fn) == tuple(int(row["abnormal_" + name]) for name in ("tp", "fp", "fn")),
                    "abnormal TP FP FN reconstruct")
            require(frame_counts[w] == int(row["frame_count"]), "per-W frame counts reconstruct")
            require(tp + fn == int(row["abnormal_gt_pixels"]), "reference-positive eligibility reconstructs")
            value = tp / (tp + fp + fn) if tp + fn else None
            if value is not None:
                require(np.isfinite(float(row["abnormal_iou"])) and abs(value - float(row["abnormal_iou"])) < 1e-12,
                        "reference-positive IoU reconstructs")
                positive.append(w)
                fold_iou.append(value)
            else:
                zero.append(w)
            rows.append({"model": identity.model_name, "condition": identity.variant,
                         "fold": identity.fold, "seed": identity.seed, "work_id": w,
                         "frame_count": frame_counts[w], "valid_pixels": int(cm.sum()),
                         "abnormal_tp": tp, "abnormal_fp": fp, "abnormal_fn": fn,
                         "abnormal_gt_pixels": tp + fn, "abnormal_iou": value})
        require(sorted(positive) == split["test"]["reference_positive_work_groups"], "positive W equals frozen support")
        require(sorted(zero) == split["test"]["zero_positive_work_groups"], "zero-positive W equals frozen support")
        require(abs(float(np.mean(fold_iou)) - metrics["summary"]["W_macro_pooled_abnormal_IoU"]) < 1e-12,
                "per-run primary summary reconstructs")

    grouped = defaultdict(dict)
    folds = {}
    for row in rows:
        if row["abnormal_iou"] is None:
            continue
        key = (row["model"], row["condition"], row["work_id"])
        require(row["seed"] not in grouped[key], "unique seed per model condition W")
        grouped[key][row["seed"]] = row["abnormal_iou"]
        require(folds.setdefault(row["work_id"], row["fold"]) == row["fold"], "W belongs to one fold")
    means = defaultdict(dict)
    for (model, condition, w), values in grouped.items():
        require(set(values) == set(SEEDS), "three seeds before W averaging")
        means[model, condition][w] = float(np.mean([values[seed] for seed in SEEDS]))
    estimates, contrasts, differences = [], [], []
    p_values = {}
    for model in MODELS:
        for condition in CONDITIONS:
            values = means[model, condition]
            require(len(values) == 45, "45 reference-positive W in primary endpoint")
            stat = w_cluster_bootstrap(values, random_seed=20260804)
            estimates.append({"model": model, "condition": condition, "positive_W": 45,
                              "IoU": stat["estimate"], "ci95_low": stat["ci_95_percentile"][0],
                              "ci95_high": stat["ci_95_percentile"][1]})
        for a, b in PAIRS:
            name = f"{a}_minus_{b}"
            stat = paired_w_analysis(means[model, a], means[model, b],
                                     bootstrap_random_seed=20260804, permutation_random_seed=20260805)
            p_values[f"{model}:{name}"] = stat["paired_permutation_two_sided_p"]
            contrasts.append({"model": model, "contrast": name, "positive_W": 45,
                              "mean_difference": stat["mean_difference"],
                              "ci95_low": stat["ci_95_W_cluster_bootstrap"][0],
                              "ci95_high": stat["ci_95_W_cluster_bootstrap"][1],
                              "raw_p": stat["paired_permutation_two_sided_p"],
                              "positive_difference_W": stat["positive_W"],
                              "negative_difference_W": stat["negative_W"],
                              "zero_difference_W": stat["zero_W"]})
            differences.extend({"model": model, "contrast": name, "fold": folds[r["work_id"]], **r}
                               for r in stat["per_work_difference"])
    require(set(p_values) == set(PRIMARY_CONTRASTS), "all six prespecified tests included in Holm family")
    adjusted = holm_adjust(p_values)
    for row in contrasts:
        row["holm_p_six_test_family"] = adjusted[f"{row['model']}:{row['contrast']}"]
    zero_W = sorted({r["work_id"] for r in rows if r["abnormal_gt_pixels"] == 0})
    require(zero_W == ["W013", "W045", "W055"], "zero-positive W inventory unchanged")
    save_csv("primary_seed_W.csv", rows)
    save_csv("primary_estimates.csv", estimates)
    save_csv("primary_contrasts.csv", contrasts)
    save_csv("per_W_contrasts.csv", differences)
    save_json("primary_review.json", {"status": "PASS", "created_at": utc_now(),
        "completed_runs": 72, "W_seed_rows": len(rows), "positive_W": 45, "zero_positive_W": zero_W,
        "evaluation_frames": sum(len(s) for s in frame_reference_by_fold.values()),
        "checks": dict(checks), "primary_estimates": estimates, "primary_contrasts": contrasts,
        "statistical_scope": "within-model; W intervals conditional on fitted models and fixed folds; six new tests Holm-adjusted together",
        "intervals": "pointwise paired W-bootstrap; not simultaneous intervals or independent external replication",
        "checkpoint_audit_sha256": sha256_file(OUT / "integrity_audit.json"),
        "training_freeze_sha256": sha256_file(SUITE_ROOT / "decisions/freeze.json"),
        "analysis_script_sha256": sha256_file(Path(__file__)), "inputs_sha256": inputs,
        "corpus_training": False, "inference": False, "original_results_modified": False})
    print(json.dumps({"estimates": estimates, "contrasts": contrasts}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
