"""Post hoc analyses A1-A3 for the IEEE Access manuscript.

Definitions are fixed in ``IEEE Access/01_POSTHOC_ANALYSIS_PLAN.md``. The script
refuses to run if that plan's SHA-256 differs from the value recorded at freeze.
It only reads stored run outputs and label-only manifests; it never writes into
any run directory.

Stages
------
integrity : plan section 1.2 checks. Prints pass/fail and identifiers only.
analysis  : A1 frame alarms (plan 3), A2 subgroups (plan 4), A3 global-pooled
            IoU (plan 5). Requires a passing integrity audit for the same plan
            hash and re-verifies every input hash while reading.

Run with the conda ``nia`` environment, CPU only::

    python "IEEE Access/analysis/posthoc/posthoc_analysis.py" --stage integrity
    python "IEEE Access/analysis/posthoc/posthoc_analysis.py" --stage analysis
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import platform
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/ssd1/choi/nia_develop")
PLAN = ROOT / "IEEE Access/01_POSTHOC_ANALYSIS_PLAN.md"
PLAN_SHA256 = "f8fd4e105e4716b924c313073d65f3a5148967e51e0796a834a468becccd430f"
OUT = ROOT / "IEEE Access/analysis/posthoc"
MANIFESTS = ROOT / "upstream/manifests"
OUTLINE = ROOT / "IEEE Access/00_JOURNAL_OUTLINE_KO.md"
STATISTICS_SRC = ROOT / "leakage_72/src/statistics.py"
REAGG_OUTPUT = ROOT / "icce_2027/evidence/reaggregation_output.txt"
METADATA_CONTRACT = ROOT / "upstream/configs/metadata_contract.yaml"

sys.path.insert(0, str(ROOT))
from leakage_72.src.statistics import w_cluster_bootstrap  # noqa: E402

BOOT_SEED = 20261201
RESAMPLES = 10_000

FOLDS = (0, 1, 2, 3)
SEEDS = (17, 29, 41)
READ_FILES = (
    "evaluation/per_frame.jsonl.gz",
    "evaluation/per_w.csv",
    "validation/per_frame.jsonl.gz",
    "validation/per_w.csv",
    "validation/frame_event_threshold.json",
    "split_lineage.json",
)

P1T_COND = {
    "adjacent": "A",
    "embargo_100ms": "E100",
    "embargo_500ms": "E500",
    "embargo_1000ms": "E1000",
    "w_excluded": "X",
}
P2_INPUT = {"rgb": "RGB", "rgb_meta5": "META5", "rgb_global_ir": "IR"}
MODEL_DIR = {"deeplabv3_resnet50_rgb": "DeepLab", "segformer_mit_b3_rgb": "SegFormer-B3"}

# (block, protocol, budget, model, root, sub-directories -> label, kind)
BLOCKS: list[tuple[str, str, int, str | None, str, dict[str, str], str]] = [
    ("p1t_matched_2k_core", "P1T_matched", 2000, "DeepLab", "leakage_72/runs/leakage",
     {k: P1T_COND[k] for k in ("adjacent", "embargo_1000ms", "w_excluded")}, "condition"),
    ("p1t_matched_2k_ext", "P1T_matched", 2000, "DeepLab", "experiment_extension_v2/runs/p1t_matched",
     {k: P1T_COND[k] for k in ("embargo_100ms", "embargo_500ms")}, "condition"),
    ("p1t_natural_2k", "P1T_natural", 2000, "DeepLab", "experiment_extension_v2/runs/p1t_natural",
     dict(P1T_COND), "condition"),
    ("p2_deeplab_2k", "P2", 2000, "DeepLab", "leakage_72/runs/corrected", dict(P2_INPUT), "input"),
    ("p2_segformer_b3_2k", "P2", 2000, "SegFormer-B3", "experiment_extension_v2/runs/p2_second_family",
     dict(P2_INPUT), "input"),
    ("p2s_2k", "P2S", 2000, None, "experiment_extension_v2/runs/p2s", dict(MODEL_DIR), "model"),
    ("p0_2k", "P0", 2000, None, "experiment_extension_v2/runs/p0", dict(MODEL_DIR), "model_p0"),
    ("p1t_matched_10k_deeplab", "P1T_matched", 10000, "DeepLab", "icce_2027/long_budget_36/runs",
     {k: P1T_COND[k] for k in ("adjacent", "embargo_1000ms", "w_excluded")}, "condition"),
    ("p1t_matched_10k_segformer_b0", "P1T_matched", 10000, "SegFormer-B0",
     "icce_2027/model_extension_72/runs/segformer_b0",
     {k: P1T_COND[k] for k in ("adjacent", "embargo_1000ms", "w_excluded")}, "condition"),
    ("p1t_matched_10k_unet", "P1T_matched", 10000, "U-Net", "icce_2027/model_extension_72/runs/unet_resnet50",
     {k: P1T_COND[k] for k in ("adjacent", "embargo_1000ms", "w_excluded")}, "condition"),
]
EXPECTED_BLOCK_RUNS = {
    "p1t_matched_2k_core": 36, "p1t_matched_2k_ext": 24, "p1t_natural_2k": 60,
    "p2_deeplab_2k": 36, "p2_segformer_b3_2k": 36, "p2s_2k": 24, "p0_2k": 6,
    "p1t_matched_10k_deeplab": 36, "p1t_matched_10k_segformer_b0": 36, "p1t_matched_10k_unet": 36,
}
EXPECTED_TOTAL = 330


# --------------------------------------------------------------------------- utils

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_plan() -> None:
    actual = sha256_file(PLAN)
    if actual != PLAN_SHA256:
        sys.exit(f"STOP: plan hash {actual} differs from frozen {PLAN_SHA256}")


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Copy of leakage_72.src.metrics.average_precision (non-interpolated AP)."""
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    cumulative_tp = np.cumsum(sorted_labels, dtype=np.int64)
    cumulative_fp = np.cumsum(~sorted_labels, dtype=np.int64)
    block_ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    tp = cumulative_tp[block_ends].astype(np.float64)
    fp = cumulative_fp[block_ends].astype(np.float64)
    recall = tp / positives
    precision = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def opt_float(text: str) -> float | None:
    if text in ("", "None", "none", "nan", "NaN"):
        return None
    return float(text)


def read_per_frame(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_per_w(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        return {row["work_id"]: row for row in csv.DictReader(handle)}


def development_w() -> set[str]:
    with (MANIFESTS / "v2_development_work_groups.csv").open(newline="") as handle:
        return {row["work_id"] for row in csv.DictReader(handle)}


# --------------------------------------------------------------------------- runs

def enumerate_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for block, protocol, budget, model, root, subdirs, kind in BLOCKS:
        for sub, label in subdirs.items():
            if kind == "model_p0":
                coords = [("all60", seed) for seed in SEEDS]
            else:
                coords = [(f"fold{fold}", seed) for fold in FOLDS for seed in SEEDS]
            for fold_dir, seed in coords:
                run_dir = ROOT / root / sub / fold_dir / f"seed{seed}"
                run = {
                    "block": block, "protocol": protocol, "budget": budget,
                    "model": model, "condition": None, "input": "RGB",
                    "fold": fold_dir, "seed": seed, "run_dir": str(run_dir),
                }
                if kind == "condition":
                    run["condition"] = label
                elif kind == "input":
                    run["input"] = label
                else:
                    run["model"] = label
                run["run_id"] = "|".join(
                    str(run[k]) for k in ("block", "model", "condition", "input", "fold", "seed")
                )
                runs.append(run)
    return runs


# --------------------------------------------------------------------------- per-run audit

def audit_run(run: dict[str, Any]) -> dict[str, Any]:
    """Return pass/fail flags and identifier-only failure notes for one run."""
    result: dict[str, Any] = {"run_id": run["run_id"], "fail": defaultdict(list), "info": {}}
    fail = result["fail"]
    run_dir = Path(run["run_dir"])
    attempts = run_dir / "attempts"
    entries = sorted(p.name for p in attempts.iterdir()) if attempts.is_dir() else []
    if entries != ["attempt_0001"]:
        fail["c1_single_attempt"].append(f"attempts={entries}")
        return _finalise(result)
    attempt = attempts / "attempt_0001"
    if not (attempt / "complete.json").is_file():
        fail["c1_complete_marker"].append("complete.json missing")

    # c2: hashes of every file this analysis reads
    listed: dict[str, tuple[int, str]] = {}
    with (attempt / "output_sha256.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            listed[row["path"]] = (int(row["size_bytes"]), row["sha256"])
    hashes = {}
    for rel in READ_FILES:
        path = attempt / rel
        if not path.is_file() or path.is_symlink():
            fail["c2_file_present"].append(rel)
            continue
        digest = sha256_file(path)
        hashes[rel] = digest
        if rel not in listed:
            fail["c2_listed_in_output_sha256"].append(rel)
        elif listed[rel] != (path.stat().st_size, digest):
            fail["c2_hash_match"].append(rel)
    result["info"]["sha256"] = hashes
    if fail:
        return _finalise(result)

    is_p0 = run["protocol"] == "P0"
    dev = development_w()
    threshold_json = json.loads((attempt / "validation/frame_event_threshold.json").read_text())
    lineage = json.loads((attempt / "split_lineage.json").read_text())
    eval_w = read_per_w(attempt / "evaluation/per_w.csv")
    val_w = read_per_w(attempt / "validation/per_w.csv")

    # c3: threshold fit contract (not P0)
    tau_json = threshold_json.get("threshold")
    if not is_p0:
        expected = {
            "fit_partition": "permanent_development_monitor_only",
            "work_group_count": 12,
            "comparison": "score_greater_than_or_equal_to_threshold",
            "tie_breaker": "higher_threshold",
        }
        for key, value in expected.items():
            if threshold_json.get(key) != value:
                fail["c3_threshold_contract"].append(key)
        if not isinstance(tau_json, (int, float)) or not math.isfinite(tau_json) or not 0 <= tau_json <= 1:
            fail["c3_threshold_contract"].append("threshold_range")

    # c4: evaluation per_w decision rule and threshold equal to the json
    decisions = {row["frame_event_decision"] for row in eval_w.values()}
    taus = {opt_float(row["frame_event_threshold"]) for row in eval_w.values()}
    result["info"]["p0_threshold_is_0.5"] = bool(is_p0 and taus == {0.5})
    if not is_p0:
        if decisions != {"validation_fitted_score_threshold"}:
            fail["c4_eval_decision_rule"].append("decision")
        if len(taus) != 1 or tau_json is None or abs(next(iter(taus)) - float(tau_json)) > 1e-12:
            fail["c4_eval_threshold_equals_json"].append("threshold")
    tau_eval = next(iter(taus)) if len(taus) == 1 else None
    if {row["frame_event_decision"] for row in val_w.values()} != {"pixel_argmax_any_abnormal"}:
        fail["c4_validation_decision_rule"].append("decision")

    # c5: validation W = development 12 W
    if set(val_w) != dev:
        fail["c5_validation_w_is_development"].append("per_w")
    if set(lineage.get("validation_monitor", {}).get("work_groups", [])) != dev:
        fail["c5_validation_w_is_development"].append("lineage")

    # c6: recount from per_frame equals stored per_w
    for partition, stored, threshold in (
        ("evaluation", eval_w, tau_eval),
        ("validation", val_w, None),
    ):
        frames = read_per_frame(attempt / f"{partition}/per_frame.jsonl.gz")
        keys = [row["pair_key"] for row in frames]
        if len(keys) != len(set(keys)):
            fail[f"c6_{partition}_unique_pair_key"].append("duplicates")
        if partition == "evaluation":
            result["info"]["eval_pair_key_sha256"] = hashlib.sha256(
                "\n".join(sorted(keys)).encode()
            ).hexdigest()
            result["info"]["eval_pair_keys"] = sorted(keys)
            result["info"]["eval_w"] = sorted(stored)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in frames:
            grouped[row["work_id"]].append(row)
            conf = np.asarray(row["confusion_flat"], dtype=np.int64).reshape(3, 3)
            if int(conf.sum()) != row["valid_pixels"]:
                fail[f"c6_{partition}_frame_internal"].append("valid_pixels")
            if int(conf[2, :].sum()) != row["reference_abnormal_pixels"]:
                fail[f"c6_{partition}_frame_internal"].append("reference_pixels")
            if int(conf[:, 2].sum()) != row["predicted_abnormal_pixels"]:
                fail[f"c6_{partition}_frame_internal"].append("predicted_pixels")
            if row["reference_abnormal_frame"] != (row["reference_abnormal_pixels"] > 0):
                fail[f"c6_{partition}_frame_internal"].append("reference_frame_flag")
            if row["predicted_abnormal_frame"] != (row["predicted_abnormal_pixels"] > 0):
                fail[f"c6_{partition}_frame_internal"].append("argmax_frame_flag")
            if not math.isfinite(row["abnormal_score"]):
                fail[f"c6_{partition}_frame_internal"].append("score_finite")
        if set(grouped) != set(stored):
            fail[f"c6_{partition}_w_set"].append("per_frame vs per_w")
            continue
        for work_id, rows in grouped.items():
            row_w = stored[work_id]
            ref = np.asarray([r["reference_abnormal_frame"] for r in rows], dtype=np.bool_)
            score = np.asarray([r["abnormal_score"] for r in rows], dtype=np.float64)
            if threshold is None:
                pred = np.asarray([r["predicted_abnormal_frame"] for r in rows], dtype=np.bool_)
            else:
                pred = score >= threshold
            conf = np.sum(
                [np.asarray(r["confusion_flat"], dtype=np.int64) for r in rows], axis=0
            ).reshape(3, 3)
            checks = {
                "frame_count": (len(rows), int(row_w["frame_count"])),
                "valid_pixels": (int(conf.sum()), int(row_w["valid_pixels"])),
                "reference_abnormal_frames": (int(ref.sum()), int(row_w["reference_abnormal_frames"])),
                "abnormal_frame_tp": (int((ref & pred).sum()), int(row_w["abnormal_frame_tp"])),
                "abnormal_frame_fp": (int((~ref & pred).sum()), int(row_w["abnormal_frame_fp"])),
                "abnormal_frame_fn": (int((ref & ~pred).sum()), int(row_w["abnormal_frame_fn"])),
            }
            stored_conf = np.asarray(json.loads(row_w["confusion"]), dtype=np.int64)
            if not np.array_equal(conf, stored_conf):
                fail[f"c6_{partition}_recount"].append(f"{work_id}:confusion")
            for name, (recount, stored_value) in checks.items():
                if recount != stored_value:
                    fail[f"c6_{partition}_recount"].append(f"{work_id}:{name}")
            ap = average_precision(ref, score)
            ap_stored = opt_float(row_w["abnormal_frame_pr_auc"])
            if (ap is None) != (ap_stored is None) or (
                ap is not None and abs(ap - ap_stored) > 1e-12
            ):
                fail[f"c6_{partition}_recount"].append(f"{work_id}:pr_auc")

    # lineage W sets for c7/c8
    result["info"]["train_w"] = sorted(lineage.get("train", {}).get("work_groups", []))
    result["info"]["test_w"] = sorted(lineage.get("test", {}).get("work_groups", []))
    result["info"]["lineage_test_pair_key_sha256"] = lineage.get("test", {}).get("pair_key_sha256")
    if set(result["info"]["test_w"]) != set(eval_w):
        fail["c6_evaluation_w_equals_lineage_test"].append("w_set")

    # c8: development W never trained (not P0)
    if not is_p0 and set(result["info"]["train_w"]) & dev:
        fail["c8_development_w_not_trained"].append("overlap")
    return _finalise(result)


def _finalise(result: dict[str, Any]) -> dict[str, Any]:
    result["fail"] = {key: value for key, value in result["fail"].items()}
    return result


# --------------------------------------------------------------------------- stage: integrity

def stage_integrity(workers: int) -> int:
    runs = enumerate_runs()
    report: dict[str, Any] = {
        "plan": str(PLAN.relative_to(ROOT)),
        "plan_sha256": PLAN_SHA256,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "checks": {},
    }
    checks = report["checks"]

    # c1: run counts
    per_block: dict[str, int] = defaultdict(int)
    for run in runs:
        per_block[run["block"]] += 1
    count_ok = dict(per_block) == EXPECTED_BLOCK_RUNS and len(runs) == EXPECTED_TOTAL
    present = [run for run in runs if (Path(run["run_dir"]) / "attempts").is_dir()]
    stray = []
    for block, _, _, _, root, _, _ in BLOCKS:
        found = {str(p.parent.parent.parent) for p in (ROOT / root).rglob("complete.json")}
        expected = {run["run_dir"] for run in runs if run["block"] == block}
        stray += sorted(found - expected)
    checks["c1_run_counts"] = {
        "pass": count_ok and len(present) == EXPECTED_TOTAL and not stray,
        "enumerated": len(runs), "present": len(present),
        "per_block": dict(per_block), "unexpected_complete_runs": stray,
    }

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(audit_run, runs, chunksize=2))
    by_id = {result["run_id"]: result for result in results}

    check_names = sorted({name for result in results for name in result["fail"]} | {
        "c1_single_attempt", "c1_complete_marker", "c2_file_present", "c2_listed_in_output_sha256",
        "c2_hash_match", "c3_threshold_contract", "c4_eval_decision_rule",
        "c4_eval_threshold_equals_json", "c4_validation_decision_rule",
        "c5_validation_w_is_development", "c6_evaluation_recount", "c6_validation_recount",
        "c6_evaluation_frame_internal", "c6_validation_frame_internal",
        "c6_evaluation_w_equals_lineage_test", "c8_development_w_not_trained",
    })
    for name in check_names:
        failed = {rid: res["fail"][name] for rid, res in by_id.items() if name in res["fail"]}
        checks[name] = {
            "pass": not failed,
            "runs_checked": len(results),
            "runs_failed": len(failed),
            "failures": {rid: notes[:5] for rid, notes in list(failed.items())[:20]},
        }

    # c7: identical evaluation frames within comparison families
    families: dict[tuple[str, str], list[str]] = defaultdict(list)
    for run in runs:
        info = by_id[run["run_id"]]["info"]
        if "eval_pair_key_sha256" not in info:
            continue
        protocol = run["protocol"]
        family = "P1T" if protocol.startswith("P1T") else protocol
        families[(family, run["fold"])].append(info["eval_pair_key_sha256"])
    c7 = {f"{fam}|{fold}": len(set(hashes)) == 1 for (fam, fold), hashes in sorted(families.items())}
    checks["c7_same_evaluation_frames"] = {
        "pass": all(c7.values()) and len(c7) == 4 + 4 + 4 + 1,
        "families": {key: ("identical" if ok else "DIFFERENT") for key, ok in c7.items()},
        "runs_per_family": {f"{fam}|{fold}": len(h) for (fam, fold), h in sorted(families.items())},
    }

    # supplementary sanity (not in plan 1.2; reported separately)
    def union(protocol: str) -> set[str]:
        keys: set[str] = set()
        for run in runs:
            if run["protocol"] == protocol and run["seed"] == 17:
                keys |= set(by_id[run["run_id"]]["info"].get("eval_pair_keys", []))
        return keys

    sanity: dict[str, Any] = {}
    sanity["P2_and_P2S_same_frames_over_folds"] = union("P2") == union("P2S")
    held_out_trained = []
    for run in runs:
        info = by_id[run["run_id"]]["info"]
        held_out = run["condition"] == "X" or run["protocol"] in ("P2", "P2S")
        if held_out and set(info.get("train_w", [])) & set(info.get("test_w", [])):
            held_out_trained.append(run["run_id"])
    sanity["X_P2_P2S_test_w_absent_from_training"] = not held_out_trained
    sanity["X_P2_P2S_violations"] = held_out_trained[:20]
    sanity["P0_threshold_is_0.5_all_runs"] = all(
        by_id[run["run_id"]]["info"].get("p0_threshold_is_0.5") for run in runs if run["protocol"] == "P0"
    )
    report["supplementary_sanity"] = sanity

    # input hashes for the later analysis manifest
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "input_sha256.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run_id", "path", "sha256"])
        for run in runs:
            for rel, digest in sorted(by_id[run["run_id"]]["info"].get("sha256", {}).items()):
                writer.writerow([run["run_id"], str(Path(run["run_dir"]).relative_to(ROOT)) + "/attempts/attempt_0001/" + rel, digest])

    report["all_pass"] = all(check["pass"] for check in checks.values()) and all(
        value for key, value in sanity.items() if not key.endswith("violations")
    )
    (OUT / "integrity_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    for name, check in checks.items():
        status = "PASS" if check["pass"] else "FAIL"
        extra = f" ({check['runs_failed']}/{check['runs_checked']} runs failed)" if "runs_failed" in check and not check["pass"] else ""
        print(f"{status}  {name}{extra}")
    for name, value in sanity.items():
        if not name.endswith("violations"):
            print(f"{'PASS' if value else 'FAIL'}  sanity:{name}")
    print("ALL PASS" if report["all_pass"] else "SOME CHECKS FAILED — see integrity_audit.json")
    return 0 if report["all_pass"] else 1


# --------------------------------------------------------------------------- stage: analysis

# A1 blocks -> (set, scope). Plan 3.3: main = 10k P1T and P2; 2k P1T matched = supplement.
A1_SETS = {
    "p1t_matched_10k_deeplab": ("P1T_10k", "main"),
    "p1t_matched_10k_segformer_b0": ("P1T_10k", "main"),
    "p1t_matched_10k_unet": ("P1T_10k", "main"),
    "p2_deeplab_2k": ("P2", "main"),
    "p2_segformer_b3_2k": ("P2", "main"),
    "p1t_matched_2k_core": ("P1T_2k_matched", "supplement"),
    "p1t_matched_2k_ext": ("P1T_2k_matched", "supplement"),
}
A1_CONTRASTS = {
    "P1T_10k": (("A", "X"), ("E1000", "X"), ("A", "E1000")),
    "P2": (("META5", "RGB"), ("IR", "RGB")),
}
MANIFEST_PROTOCOL = {"P1T_matched": "p1t", "P1T_natural": "p1t", "P2": "p2", "P2S": "p2s", "P0": "p0"}
EXPECTED_EVAL_W = {  # plan 3.2: (evaluation W, reference-zero W)
    "p1t": (48, {"W013", "W045", "W055"}),
    "p2": (48, {"W013"}),
}
METHOD = {"1": "MIG", "2": "arc", "3": "laser", "4": "oxygen"}
LOCATION = {"1": "indoor", "2": "outdoor"}
MATERIAL = {"1": "metal", "2": "non_metal"}
SUBGROUPS: list[tuple[str, str | None, str | None, str | None]] = (
    [("all", None, None, None)]
    + [("method", method, None, None) for method in METHOD.values()]
    + [("location_within_method", method, location, None)
       for method in ("arc", "laser", "oxygen") for location in LOCATION.values()]
    + [("material_within_method", method, None, material)
       for method in ("MIG", "arc") for material in MATERIAL.values()]
)
# plan 4.2, W+ only: subgroup -> (n_W, n_cell)
EXPECTED_SUBGROUP_W_PLUS = {
    "P1T_10k": {
        ("all", None, None, None): (45, None),
        ("method", "MIG", None, None): (10, 5), ("method", "arc", None, None): (18, 9),
        ("method", "laser", None, None): (7, 5), ("method", "oxygen", None, None): (10, 5),
        ("location_within_method", "arc", "indoor", None): (8, 4),
        ("location_within_method", "arc", "outdoor", None): (10, 5),
        ("location_within_method", "laser", "indoor", None): (3, 2),
        ("location_within_method", "laser", "outdoor", None): (4, 3),
        ("location_within_method", "oxygen", "indoor", None): (6, 3),
        ("location_within_method", "oxygen", "outdoor", None): (4, 2),
        ("material_within_method", "MIG", None, "metal"): (6, 3),
        ("material_within_method", "MIG", None, "non_metal"): (4, 2),
        ("material_within_method", "arc", None, "metal"): (8, 4),
        ("material_within_method", "arc", None, "non_metal"): (10, 5),
    },
}
EXPECTED_SUBGROUP_W_PLUS["P2_RGB"] = dict(EXPECTED_SUBGROUP_W_PLUS["P1T_10k"]) | {
    ("all", None, None, None): (47, None),
    ("method", "laser", None, None): (9, 5),
    ("location_within_method", "laser", "outdoor", None): (6, 3),
}
IMPLEMENTATION_NOTES = [
    "FAR W-macro uses the plan 3.2 W set (>=1 reference-negative frame, reference-zero W included); "
    "frame_alarm_reference_zero_W.csv additionally lists reference-zero W one by one without averaging them.",
    "Development W are the validation monitor of every fold, so within-W averaging for development-W rates "
    "uses all 12 runs (4 folds x 3 seeds) of one model x arm before the W-macro over the 12 development W.",
    "PR-AUC does not depend on the decision rule; it is reported once, on R1 rows.",
    "Every bootstrap interval calls leakage_72.src.statistics.w_cluster_bootstrap with a fresh "
    "numpy default_rng(20261201) and W sorted by work_id, so contrasts on the same W set share resamples.",
    "CSV values are unrounded; plan 2 rounding (per-1000 rates 1 decimal, percentages 2 decimals) is applied "
    "when tables are generated. IoU values are in percent; PR-AUC is a fraction.",
    "Quartiles (q25, q75) use numpy linear interpolation.",
    "R1 frame FP/FN are recomputed from per_frame scores at the stored threshold and must equal the stored "
    "per_w counts; R2 uses per_frame predicted_abnormal_frame.",
]


def _frames_by_w(raw: bytes) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    grouped: dict[str, tuple[list[bool], list[float], list[bool]]] = defaultdict(lambda: ([], [], []))
    for line in gzip.decompress(raw).decode().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ref, score, argmax = grouped[row["work_id"]]
        ref.append(bool(row["reference_abnormal_frame"]))
        score.append(float(row["abnormal_score"]))
        argmax.append(bool(row["predicted_abnormal_frame"]))
    return {
        w: (np.asarray(r, dtype=np.bool_), np.asarray(s, dtype=np.float64), np.asarray(a, dtype=np.bool_))
        for w, (r, s, a) in grouped.items()
    }


def extract_run(task: tuple[dict[str, Any], dict[str, str]]) -> dict[str, Any]:
    """Read one run (hash-verified) and return per-W scalars needed by A1-A3."""
    run, expected = task
    attempt = Path(run["run_dir"]) / "attempts" / "attempt_0001"

    def load(rel: str) -> bytes:
        data = (attempt / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected[rel]:
            raise RuntimeError(f"input changed since integrity audit: {run['run_id']} {rel}")
        return data

    in_a1 = run["block"] in A1_SETS
    tau = None
    if run["protocol"] != "P0":
        tau = float(json.loads(load("validation/frame_event_threshold.json"))["threshold"])
    eval_frames = _frames_by_w(load("evaluation/per_frame.jsonl.gz")) if in_a1 else {}
    eval_rows = []
    for row in csv.DictReader(io.StringIO(load("evaluation/per_w.csv").decode())):
        work_id = row["work_id"]
        rec: dict[str, Any] = {
            "work_id": work_id,
            "frame_count": int(row["frame_count"]),
            "n_pos": int(row["reference_abnormal_frames"]),
            "reference_positive": row["abnormal_reference_positive"] == "True",
            "tp": int(row["abnormal_tp"]),
            "fp": int(row["abnormal_fp"]),
            "fn": int(row["abnormal_fn"]),
            "gt_pixels": int(row["abnormal_gt_pixels"]),
            "iou": opt_float(row["abnormal_iou"]),
            "pr_auc": opt_float(row["abnormal_frame_pr_auc"]),
            "component_fp_per_1000": opt_float(
                row["component_connectivity_8_false_positive_components_per_1000_frames"]
            ),
        }
        if in_a1:
            ref, score, argmax = eval_frames[work_id]
            alarm = score >= tau
            rec.update(
                r1_fp=int((~ref & alarm).sum()), r1_fn=int((ref & ~alarm).sum()),
                r2_fp=int((~ref & argmax).sum()), r2_fn=int((ref & ~argmax).sum()),
            )
            stored = (int(row["abnormal_frame_fp"]), int(row["abnormal_frame_fn"]))
            if (rec["r1_fp"], rec["r1_fn"]) != stored:
                raise RuntimeError(f"R1 recount differs from per_w: {run['run_id']} {work_id}")
            if len(ref) != rec["frame_count"] or int(ref.sum()) != rec["n_pos"]:
                raise RuntimeError(f"frame counts differ from per_w: {run['run_id']} {work_id}")
        if rec["reference_positive"] != (rec["n_pos"] > 0):
            raise RuntimeError(f"reference flag inconsistent: {run['run_id']} {work_id}")
        eval_rows.append(rec)
    dev_rows = []
    if in_a1:
        for work_id, (ref, score, _) in sorted(_frames_by_w(load("validation/per_frame.jsonl.gz")).items()):
            alarm = score >= tau
            dev_rows.append({
                "work_id": work_id, "frame_count": len(ref), "n_pos": int(ref.sum()),
                "r1_fp": int((~ref & alarm).sum()), "r1_fn": int((ref & ~alarm).sum()),
            })
    return {"run_id": run["run_id"], "tau": tau, "eval": eval_rows, "dev": dev_rows}


def _arm(run: dict[str, Any]) -> str:
    return run["condition"] or run["input"]


def _seed_first(rows: list[dict[str, Any]], field: str, development: bool = False) -> dict[str, float | None]:
    """Average replicates within W. Evaluation: one fold x 3 seeds. Development: 4 folds x 3 seeds."""
    by_w: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_w[row["work_id"]].append(row)
    out: dict[str, float | None] = {}
    for work_id, items in sorted(by_w.items()):
        coords = sorted((row["fold"], row["seed"]) for row in items)
        if development:
            if coords != sorted((f"fold{f}", s) for f in FOLDS for s in SEEDS):
                raise RuntimeError(f"development replicate set incomplete: {work_id}")
        elif len({c[0] for c in coords}) != 1 or sorted(c[1] for c in coords) != list(SEEDS):
            raise RuntimeError(f"W not in exactly one fold with seeds {SEEDS}: {work_id}")
        values = [row[field] for row in items]
        if all(v is None for v in values):
            out[work_id] = None
        elif any(v is None for v in values):
            raise RuntimeError(f"{field} defined for some replicates only: {work_id}")
        else:
            out[work_id] = float(np.mean(values))
    return out


def _describe(values: dict[str, float | None]) -> dict[str, Any]:
    defined = np.asarray([values[w] for w in sorted(values) if values[w] is not None], dtype=np.float64)
    return {
        "n_W": int(defined.size),
        "n_W_undefined": len(values) - int(defined.size),
        "mean": float(defined.mean()),
        "median": float(np.median(defined)),
        "q25": float(np.percentile(defined, 25)),
        "q75": float(np.percentile(defined, 75)),
        "min": float(defined.min()),
        "max": float(defined.max()),
        "n_W_zero": int((defined == 0).sum()),
    }


def _contrast(first: dict[str, float | None], second: dict[str, float | None]) -> dict[str, Any]:
    if set(first) != set(second):
        raise RuntimeError("contrast arms cover different W")
    for work_id in first:
        if (first[work_id] is None) != (second[work_id] is None):
            raise RuntimeError(f"denominator differs between arms: {work_id}")
    diff = {w: first[w] - second[w] for w in first if first[w] is not None}
    boot = w_cluster_bootstrap(diff, resamples=RESAMPLES, random_seed=BOOT_SEED)
    arr = np.asarray(list(diff.values()))
    return {
        "n_W": len(diff),
        "n_W_undefined": len(first) - len(diff),
        "mean_first": float(np.mean([first[w] for w in diff])),
        "mean_second": float(np.mean([second[w] for w in diff])),
        "mean_diff": boot["estimate"],
        "ci95_low": boot["ci_95_percentile"][0],
        "ci95_high": boot["ci_95_percentile"][1],
        "median_diff": float(np.median(arr)),
        "n_W_positive": int((arr > 0).sum()),
        "n_W_negative": int((arr < 0).sum()),
        "n_W_zero": int((arr == 0).sum()),
        "bootstrap_seed": BOOT_SEED,
        "resamples": RESAMPLES,
    }


def _write_csv(name: str, rows: list[dict[str, Any]]) -> Path:
    path = OUT / name
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return path


def _load_labels() -> tuple[dict[str, dict[str, str]], dict[tuple[str, str], dict[str, bool]]]:
    with (MANIFESTS / "v2_confirmatory_work_groups.csv").open(newline="") as handle:
        work = {row["work_id"]: row for row in csv.DictReader(handle)}
    refpos: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    with (MANIFESTS / "v2_c2_reference_positive.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["sensor"] == "RGB":
                refpos[(row["protocol"], row["outer_fold"])][row["work_id"]] = row["reference_positive"] == "True"
    return work, refpos


def _check_labels(runs: list[dict[str, Any]], records: dict[str, dict[str, Any]],
                  refpos: dict[tuple[str, str], dict[str, bool]]) -> None:
    union: dict[str, dict[str, bool]] = defaultdict(dict)
    for run in runs:
        proto = MANIFEST_PROTOCOL[run["protocol"]]
        fold = "all" if run["fold"] == "all60" else run["fold"].removeprefix("fold")
        observed = {row["work_id"]: row["reference_positive"] for row in records[run["run_id"]]["eval"]}
        if observed != refpos[(proto, fold)]:
            raise RuntimeError(f"evaluation W / reference flags differ from manifest: {run['run_id']}")
        union[proto].update(observed)
    for proto, (n_w, zero) in EXPECTED_EVAL_W.items():
        if len(union[proto]) != n_w or {w for w, pos in union[proto].items() if not pos} != zero:
            raise RuntimeError(f"plan 3.2 evaluation W structure differs for {proto}")


# ---- A1

def analyse_a1(runs: list[dict[str, Any]], records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    alarm_rows: list[dict[str, Any]] = []
    taus: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for run in runs:
        if run["block"] not in A1_SETS:
            continue
        set_name, _ = A1_SETS[run["block"]]
        rec = records[run["run_id"]]
        taus[(set_name, run["model"], _arm(run))].append(rec["tau"])
        base = {"set": set_name, "block": run["block"], "model": run["model"], "arm": _arm(run),
                "fold": run["fold"], "seed": run["seed"], "tau": rec["tau"]}
        for e in rec["eval"]:
            n_neg = e["frame_count"] - e["n_pos"]
            for rule in ("R1", "R2"):
                fp, fn = e[f"{rule.lower()}_fp"], e[f"{rule.lower()}_fn"]
                alarm_rows.append({
                    **base, "partition": "evaluation", "rule": rule, "work_id": e["work_id"],
                    "frame_count": e["frame_count"], "n_pos": e["n_pos"], "n_neg": n_neg,
                    "fp_frames": fp, "fn_frames": fn,
                    "FAR_per_1000": 1000.0 * fp / n_neg if n_neg else None,
                    "MISS_pct": 100.0 * fn / e["n_pos"] if e["n_pos"] else None,
                    "PR_AUC": e["pr_auc"] if (rule == "R1" and e["n_pos"]) else None,
                    "component_fp_per_1000": e["component_fp_per_1000"],
                })
        for d in rec["dev"]:
            n_neg = d["frame_count"] - d["n_pos"]
            alarm_rows.append({
                **base, "partition": "development", "rule": "R1", "work_id": d["work_id"],
                "frame_count": d["frame_count"], "n_pos": d["n_pos"], "n_neg": n_neg,
                "fp_frames": d["r1_fp"], "fn_frames": d["r1_fn"],
                "FAR_per_1000": 1000.0 * d["r1_fp"] / n_neg if n_neg else None,
                "MISS_pct": 100.0 * d["r1_fn"] / d["n_pos"] if d["n_pos"] else None,
                "PR_AUC": None, "component_fp_per_1000": None,
            })

    cells: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in alarm_rows:
        cells[(row["set"], row["partition"], row["rule"], row["model"], row["arm"])].append(row)
    seed_mean: dict[tuple[str, ...], dict[str, dict[str, float | None]]] = {}
    for key, rows in cells.items():
        dev = key[1] == "development"
        metrics = ("FAR_per_1000", "MISS_pct") if (dev or key[2] == "R2") else ("FAR_per_1000", "MISS_pct", "PR_AUC")
        seed_mean[key] = {m: _seed_first(rows, m, development=dev) for m in metrics}

    estimates = []
    for key in sorted(seed_mean):
        set_name, partition, rule, model, arm = key
        scope = "main" if (set_name in ("P1T_10k", "P2") and rule == "R1" and partition == "evaluation") else "supplement"
        for metric, values in seed_mean[key].items():
            estimates.append({"scope": scope, "set": set_name, "partition": partition, "rule": rule,
                              "model": model, "arm": arm, "metric": metric, **_describe(values)})

    contrasts = []
    for set_name, pairs in A1_CONTRASTS.items():
        models = sorted({k[3] for k in seed_mean if k[0] == set_name})
        for rule in ("R1", "R2"):
            for model in models:
                for first, second in pairs:
                    for metric in ("FAR_per_1000", "MISS_pct"):
                        a = seed_mean[(set_name, "evaluation", rule, model, first)][metric]
                        b = seed_mean[(set_name, "evaluation", rule, model, second)][metric]
                        contrasts.append({
                            "scope": "main" if rule == "R1" else "supplement", "set": set_name,
                            "rule": rule, "model": model, "contrast": f"{first}-{second}", "metric": metric,
                            **_contrast(a, b),
                        })

    thresholds = []
    for (set_name, model, arm), values in sorted(taus.items()):
        arr = np.asarray(values)
        thresholds.append({"set": set_name, "model": model, "arm": arm, "n_runs": arr.size,
                           "median": float(np.median(arr)), "min": float(arr.min()), "max": float(arr.max()),
                           "mean": float(arr.mean())})

    reference_zero = []
    zero_rows: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in alarm_rows:
        if row["partition"] == "evaluation" and row["n_pos"] == 0:
            zero_rows[(row["set"], row["rule"], row["model"], row["arm"], row["work_id"])].append(row)
    for key in sorted(zero_rows):
        rows = sorted(zero_rows[key], key=lambda r: r["seed"])
        if [r["seed"] for r in rows] != list(SEEDS) or len({r["fold"] for r in rows}) != 1:
            raise RuntimeError(f"reference-zero replicate set incomplete: {key}")
        entry = {"set": key[0], "rule": key[1], "model": key[2], "arm": key[3], "work_id": key[4],
                 "fold": rows[0]["fold"], "n_neg": rows[0]["n_neg"],
                 "FAR_per_1000_seed_mean": float(np.mean([r["FAR_per_1000"] for r in rows]))}
        for r in rows:
            entry[f"FAR_per_1000_seed{r['seed']}"] = r["FAR_per_1000"]
            entry[f"fp_frames_seed{r['seed']}"] = r["fp_frames"]
        entry["component_fp_per_1000_seed_mean"] = float(np.mean([r["component_fp_per_1000"] for r in rows]))
        reference_zero.append(entry)

    denominators = []
    for (set_name, partition) in sorted({(r["set"], r["partition"]) for r in alarm_rows}):
        per_w: dict[str, tuple[int, int]] = {}
        for row in alarm_rows:
            if row["set"] == set_name and row["partition"] == partition:
                pair = (row["n_neg"], row["n_pos"])
                if per_w.setdefault(row["work_id"], pair) != pair:
                    raise RuntimeError(f"label-only denominators differ across runs: {row['work_id']}")
        for label, index in (("reference_negative_frames", 0), ("reference_positive_frames", 1)):
            arr = np.asarray([v[index] for v in per_w.values()], dtype=np.float64)
            denominators.append({"set": set_name, "partition": partition, "quantity": label, "n_W": arr.size,
                                 "n_W_zero": int((arr == 0).sum()), "min": arr.min(),
                                 "q25": float(np.percentile(arr, 25)), "median": float(np.median(arr)),
                                 "q75": float(np.percentile(arr, 75)), "max": arr.max(), "total": arr.sum()})

    per_w_out = [{k: v for k, v in row.items()} for row in alarm_rows]
    files = [
        _write_csv("frame_alarm_per_W.csv", per_w_out),
        _write_csv("frame_alarm_estimates.csv", estimates),
        _write_csv("frame_alarm_contrasts.csv", contrasts),
        _write_csv("frame_alarm_thresholds.csv", thresholds),
        _write_csv("frame_alarm_reference_zero_W.csv", reference_zero),
        _write_csv("frame_alarm_denominators.csv", denominators),
    ]
    return {"seed_mean": seed_mean, "files": files}


# ---- A2

def analyse_a2(runs: list[dict[str, Any]], records: dict[str, dict[str, Any]],
               a1: dict[str, Any], work: dict[str, dict[str, str]]) -> dict[str, Any]:
    def eval_rows(block: str, arm: str) -> list[dict[str, Any]]:
        out = []
        for run in runs:
            if run["block"] == block and _arm(run) == arm:
                for e in records[run["run_id"]]["eval"]:
                    # plan 4.5: IoU is defined on W+ only (reference-zero W have no target pixels)
                    defined = e["reference_positive"] and e["iou"] is not None
                    out.append({**e, "fold": run["fold"], "seed": run["seed"],
                                "iou_pct": 100.0 * e["iou"] if defined else None})
        return out

    analyses = {
        "P1T_10k": [("DeepLab", "p1t_matched_10k_deeplab"), ("SegFormer-B0", "p1t_matched_10k_segformer_b0"),
                    ("U-Net", "p1t_matched_10k_unet")],
        "P2_RGB": [("DeepLab", "p2_deeplab_2k"), ("SegFormer-B3", "p2_segformer_b3_2k")],
    }
    per_w_rows: list[dict[str, Any]] = []
    measures: dict[tuple[str, str, str], dict[str, float | None]] = {}
    support: dict[str, dict[str, int]] = {}
    for analysis, entries in analyses.items():
        support_here: dict[str, int] = {}
        for model, block in entries:
            arms = ("A", "X") if analysis == "P1T_10k" else ("RGB",)
            iou = {}
            for arm in arms:
                rows = eval_rows(block, arm)
                for row in rows:
                    if support_here.setdefault(row["work_id"], row["gt_pixels"]) != row["gt_pixels"]:
                        raise RuntimeError(f"label-only support differs across runs: {row['work_id']}")
                iou[arm] = _seed_first(rows, "iou_pct")
            a1_set = "P1T_10k" if analysis == "P1T_10k" else "P2"
            far_arm = "X" if analysis == "P1T_10k" else "RGB"
            far = a1["seed_mean"][(a1_set, "evaluation", "R1", model, far_arm)]["FAR_per_1000"]
            if analysis == "P1T_10k":
                measures[(analysis, model, "abnormal_iou_A_pct")] = iou["A"]
                measures[(analysis, model, "abnormal_iou_X_pct")] = iou["X"]
                measures[(analysis, model, "abnormal_iou_A_minus_X_pp")] = {
                    w: None if iou["A"][w] is None else iou["A"][w] - iou["X"][w] for w in iou["A"]}
                measures[(analysis, model, "FAR_X_R1_per_1000")] = far
            else:
                measures[(analysis, model, "abnormal_iou_RGB_pct")] = iou["RGB"]
                measures[(analysis, model, "FAR_RGB_R1_per_1000")] = far
        support[analysis] = support_here
        reference_positive = {w: s > 0 for w, s in support_here.items()}
        measures[(analysis, "label_only", "support_abnormal_pixels")] = {
            w: float(s) if s > 0 else None for w, s in support_here.items()}
        for (an, model, measure), values in measures.items():
            if an != analysis:
                continue
            for work_id, value in sorted(values.items()):
                if value is None:
                    continue
                meta = work[work_id]
                per_w_rows.append({
                    "analysis": analysis, "model": model, "measure": measure, "work_id": work_id,
                    "design_cell_id": meta["design_cell_id"], "work_method": METHOD[meta["work_method"]],
                    "work_location": LOCATION[meta["work_location"]], "material_type": MATERIAL[meta["material_type"]],
                    "reference_positive": reference_positive[work_id],
                    "support_abnormal_pixels": support_here[work_id], "value": value,
                })

    def members(values: dict[str, float | None], sub: tuple[str, str | None, str | None, str | None]) -> list[str]:
        _, method, location, material = sub
        out = []
        for work_id, value in values.items():
            meta = work[work_id]
            if value is None:
                continue
            if method and METHOD[meta["work_method"]] != method:
                continue
            if location and LOCATION[meta["work_location"]] != location:
                continue
            if material and MATERIAL[meta["material_type"]] != material:
                continue
            out.append(work_id)
        return sorted(out)

    summary = []
    for (analysis, model, measure), values in sorted(measures.items()):
        for sub in SUBGROUPS:
            ws = members(values, sub)
            n_cell = len({work[w]["design_cell_id"] for w in ws})
            if measure == "support_abnormal_pixels":
                expected_n, expected_cell = EXPECTED_SUBGROUP_W_PLUS[analysis][sub]
                if len(ws) != expected_n or (expected_cell is not None and n_cell != expected_cell):
                    raise RuntimeError(f"plan 4.2 sample structure differs: {analysis} {sub} {len(ws)}({n_cell})")
            if sub == ("method", "laser", None, None) and measure.startswith("FAR") and len(ws) != 10:
                raise RuntimeError(f"plan 4.3 laser FAR W count differs: {analysis} {model} {len(ws)}")
            if not ws:
                continue
            arr = np.asarray([values[w] for w in ws])
            summary.append({
                "analysis": analysis, "model": model, "measure": measure, "subgroup_type": sub[0],
                "work_method": sub[1] or "all", "work_location": sub[2] or "", "material_type": sub[3] or "",
                "n_W": len(ws), "n_cell": n_cell, "mean": float(arr.mean()), "median": float(np.median(arr)),
                "min": float(arr.min()), "max": float(arr.max()),
            })
    files = [_write_csv("subgroup_per_W.csv", per_w_rows), _write_csv("subgroup_summary.csv", summary)]
    return {"files": files}


# ---- A3

def analyse_a3(runs: list[dict[str, Any]], records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cells: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        group = "2k_core" if run["budget"] == 2000 else "10k"
        cells[(group, run["protocol"], run["model"], _arm(run))].append(run)
    counts = defaultdict(int)
    for key in cells:
        counts[key[0]] += 1
    if dict(counts) != {"2k_core": 20, "10k": 9}:
        raise RuntimeError(f"plan 5.2 cell count differs: {dict(counts)}")

    rows = []
    for key in sorted(cells):
        group, protocol, model, arm = key
        flat = []
        for run in cells[key]:
            for e in records[run["run_id"]]["eval"]:
                flat.append({**e, "fold": run["fold"], "seed": run["seed"],
                             "iou_pct": None if e["iou"] is None else 100.0 * e["iou"]})
        tp, fp, fn = (sum(r[k] for r in flat) for k in ("tp", "fp", "fn"))
        positive = [r for r in flat if r["reference_positive"]]
        w_macro = _seed_first(positive, "iou_pct")
        if any(v is None for v in w_macro.values()):
            raise RuntimeError(f"IoU undefined on a reference-positive W: {key}")
        global_pct = 100.0 * tp / (tp + fp + fn)
        macro_pct = float(np.mean(list(w_macro.values())))
        rows.append({
            "group": group, "protocol": protocol, "model": model, "arm": arm,
            "n_runs": len(cells[key]), "n_eval_W": len({r["work_id"] for r in flat}), "n_W_plus": len(w_macro),
            "abnormal_tp": tp, "abnormal_fp": fp, "abnormal_fn": fn,
            "global_pooled_iou_pct": global_pct, "w_macro_iou_pct": macro_pct,
            "gap_pp": global_pct - macro_pct,
        })

    # plan 5.3 reproduction check against the ICCE re-aggregation output
    reference = {}
    in_b = False
    for line in REAGG_OUTPUT.read_text().splitlines():
        if line.startswith("=== B."):
            in_b = True
            continue
        if in_b and line.startswith("==="):
            break
        match = re.match(r"^(adjacent|embargo_1000ms|w_excluded)\s+([\d.]+)\s+([\d.]+)\s+([-\d.]+)$", line)
        if in_b and match:
            reference[P1T_COND[match.group(1)]] = {"w_macro": 100 * float(match.group(2)),
                                                   "global": 100 * float(match.group(3))}
    reproduction = {}
    for arm, ref in sorted(reference.items()):
        row = next(r for r in rows if r["group"] == "2k_core" and r["protocol"] == "P1T_matched" and r["arm"] == arm)
        reproduction[arm] = {
            "reference_global_pct": ref["global"], "recomputed_global_pct": row["global_pooled_iou_pct"],
            "reference_w_macro_pct": ref["w_macro"], "recomputed_w_macro_pct": row["w_macro_iou_pct"],
            "match_2dp": round(ref["global"], 2) == round(row["global_pooled_iou_pct"], 2)
            and round(ref["w_macro"], 2) == round(row["w_macro_iou_pct"], 2),
        }
    ranges = {}
    for group in ("2k_core", "10k"):
        gaps = [r["gap_pp"] for r in rows if r["group"] == group]
        ranges[group] = {"min_gap_pp": min(gaps), "max_gap_pp": max(gaps), "cells": len(gaps)}
    return {"files": [_write_csv("global_pooled.csv", rows)], "reproduction": reproduction, "ranges": ranges}


def stage_analysis(workers: int) -> int:
    audit_path = OUT / "integrity_audit.json"
    audit = json.loads(audit_path.read_text())
    if not audit.get("all_pass") or audit.get("plan_sha256") != PLAN_SHA256:
        sys.exit("STOP: integrity audit missing, failing, or made under another plan hash")
    if PLAN_SHA256 not in OUTLINE.read_text():
        sys.exit("STOP: plan hash is not recorded in the outline progress log")
    expected: dict[str, dict[str, str]] = defaultdict(dict)
    with (OUT / "input_sha256.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            expected[row["run_id"]][row["path"].split("/attempts/attempt_0001/", 1)[1]] = row["sha256"]
    runs = enumerate_runs()
    if len(runs) != EXPECTED_TOTAL or any(len(expected[r["run_id"]]) != len(READ_FILES) for r in runs):
        sys.exit("STOP: input hash list does not cover every run and file")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = {rec["run_id"]: rec for rec in pool.map(
            extract_run, [(run, expected[run["run_id"]]) for run in runs], chunksize=2)}
    work, refpos = _load_labels()
    _check_labels(runs, records, refpos)

    a1 = analyse_a1(runs, records)
    a2 = analyse_a2(runs, records, a1, work)
    a3 = analyse_a3(runs, records)

    outputs = a1["files"] + a2["files"] + a3["files"]
    manifest = {
        "plan": str(PLAN.relative_to(ROOT)),
        "plan_sha256": PLAN_SHA256,
        "plan_sha256_verified": sha256_file(PLAN) == PLAN_SHA256,
        "plan_sha256_recorded_in_outline": True,
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "bootstrap_source": str(STATISTICS_SRC.relative_to(ROOT)),
        "bootstrap_source_sha256": sha256_file(STATISTICS_SRC),
        "integrity_audit_sha256": sha256_file(audit_path),
        "input_sha256_csv_sha256": sha256_file(OUT / "input_sha256.csv"),
        "input_files_audited": sum(len(v) for v in expected.values()),
        "files_read_in_this_stage_reverified_against_input_sha256_csv": True,
        "label_inputs_sha256": {
            str(p.relative_to(ROOT)): sha256_file(p) for p in (
                MANIFESTS / "v2_confirmatory_work_groups.csv", MANIFESTS / "v2_c2_reference_positive.csv",
                MANIFESTS / "v2_development_work_groups.csv", METADATA_CONTRACT)
        },
        "reproduction_reference": {str(REAGG_OUTPUT.relative_to(ROOT)): sha256_file(REAGG_OUTPUT)},
        "bootstrap": {"resamples": RESAMPLES, "random_seed": BOOT_SEED, "interval": "percentile 2.5/97.5"},
        "implementation_notes": IMPLEMENTATION_NOTES,
        "a3_reproduction_check": a3["reproduction"],
        "a3_gap_ranges_pp": a3["ranges"],
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "platform": platform.platform()},
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs_sha256": {p.name: sha256_file(p) for p in outputs},
    }
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    for arm, check in a3["reproduction"].items():
        print(f"{'PASS' if check['match_2dp'] else 'DIFF'}  A3 reproduction P1T matched 2k {arm}")
    for path in outputs + [OUT / "analysis_manifest.json"]:
        print(f"wrote {path.name}")
    return 0 if all(c["match_2dp"] for c in a3["reproduction"].values()) else 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("integrity", "analysis"), required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    verify_plan()
    if args.stage == "integrity":
        return stage_integrity(args.workers)
    if args.stage == "analysis":
        return stage_analysis(args.workers)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
