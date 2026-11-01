"""Aggregate only integrity-checked COMPLETE runs, separately by experiment family."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .io_utils import (
    atomic_write_csv,
    atomic_write_json,
    canonical_json_sha256,
    read_gzip_jsonl,
    sha256_file,
    utc_now,
)
from .lifecycle import verify_output_marker
from .common import ALLOWED_HOLM_HYPOTHESES, FROZEN_HOLM_HYPOTHESES
from .run_identity import RunIdentity, planned_identities
from .status import audit_attempt_history, inspect_run, resolve_complete_attempt
from .statistics import (
    derive_component_endpoints,
    derive_frame_event_endpoints,
    design_cell_cluster_bootstrap,
    holm_adjust,
    paired_w_analysis,
    seed_first_within_work,
    w_cluster_bootstrap,
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _load_bound_efficiency_profile(
    *,
    binding: Mapping[str, Any],
    freeze: Mapping[str, Any],
    provenance: Mapping[str, Any],
    common_record: Mapping[str, Any],
    descriptive_synthetic: bool,
) -> dict[str, Any] | None:
    """Re-read and semantically validate the shared hash-bound profile.

    The descriptive synthetic fixture deliberately has no external evidence
    file. Scientific run records have no such exemption.
    """

    if descriptive_synthetic:
        return None
    project_root = Path(__file__).resolve().parents[2]
    expected_path = (
        project_root / "leakage_72/evidence/cuda_efficiency_profile.json"
    ).resolve()
    raw_path = binding.get("path")
    if not isinstance(raw_path, str) or not Path(raw_path).is_absolute():
        raise ValueError("efficiency evidence binding path must be absolute")
    path = Path(raw_path)
    if path.resolve() != expected_path or path.is_symlink() or not path.is_file():
        raise ValueError("shared efficiency evidence path is missing or unsafe")
    expected_sha256 = binding.get("sha256")
    if not _is_sha256(expected_sha256) or sha256_file(path) != expected_sha256:
        raise ValueError("shared efficiency evidence SHA-256 has drifted")
    if type(binding.get("size_bytes")) is not int or path.stat().st_size != binding["size_bytes"]:
        raise ValueError("shared efficiency evidence size has drifted")
    profile = _load_json(path)
    scientific = freeze.get("scientific_decision")
    scientific_record = (
        scientific.get("record") if isinstance(scientific, Mapping) else None
    )
    configuration = provenance.get("configuration")
    expected_common_sha256 = canonical_json_sha256(dict(common_record))
    if (
        profile.get("schema_version") != "1.0"
        or profile.get("audit") != "leakage_72_synthetic_cuda_efficiency_profile"
        or not isinstance(scientific_record, Mapping)
        or profile.get("scientific_decision_sha256")
        != scientific_record.get("sha256")
        or not isinstance(configuration, Mapping)
        or configuration.get("common_canonical_sha256") != expected_common_sha256
        or profile.get("common_config_canonical_sha256") != expected_common_sha256
        or profile.get("logical_device") != "cuda:0"
        or profile.get("bf16_supported") is not True
        or profile.get("joint_publication_after_both_pass") is not True
    ):
        raise ValueError("shared efficiency evidence provenance differs")
    endpoint = common_record.get("evaluation")
    efficiency_contract = (
        endpoint.get("efficiency") if isinstance(endpoint, Mapping) else None
    )
    data = common_record.get("data")
    protocol = profile.get("protocol")
    if (
        not isinstance(efficiency_contract, Mapping)
        or not isinstance(data, Mapping)
        or not isinstance(protocol, Mapping)
        or protocol.get("synthetic_only") is not True
        or protocol.get("corpus_access") is not False
        or protocol.get("pretrained") is not False
        or protocol.get("optimizer_created") is not False
        or protocol.get("optimizer_update_performed") is not False
        or protocol.get("precision") != "bfloat16"
        or protocol.get("batch_size")
        != efficiency_contract.get("inference_batch_size")
        or protocol.get("warmup_iterations")
        != efficiency_contract.get("warmup_iterations")
        or protocol.get("measured_iterations")
        != efficiency_contract.get("measured_iterations")
        or protocol.get("input_shape")
        != [1, 3, int(data["height"]), int(data["width"])]
    ):
        raise ValueError("shared efficiency measurement protocol differs")
    results = profile.get("results")
    expected_modes = ("rgb", "rgb_meta5", "rgb_global_ir")
    if (
        not isinstance(results, list)
        or tuple(row.get("input_mode") for row in results if isinstance(row, Mapping))
        != expected_modes
        or len(results) != len(expected_modes)
    ):
        raise ValueError("shared efficiency profile must contain the three input modes")
    numeric_fields = (
        "parameter_count",
        "trainable_parameter_count",
        "macs_per_sample",
        "flops_per_sample",
        "inference_peak_vram_bytes",
        "latency_ms_p50",
        "latency_ms_p95",
        "throughput_frames_per_second",
    )
    for index, row in enumerate(results):
        if not isinstance(row, Mapping):
            raise ValueError("shared efficiency result must be an object")
        expected_dimension = 13 if row["input_mode"] == "rgb_meta5" else None
        if (
            row.get("metadata_dimension") != expected_dimension
            or row.get("flop_convention") != "FLOPs=2*MACs"
            or not isinstance(row.get("architecture"), str)
            or not row["architecture"]
        ):
            raise ValueError(f"invalid efficiency architecture row {index}")
        for field in numeric_fields:
            value = row.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"invalid shared efficiency field: {field}")
        if not math.isclose(
            float(row["flops_per_sample"]),
            2.0 * float(row["macs_per_sample"]),
            rel_tol=1e-12,
            abs_tol=0.0,
        ) or float(row["latency_ms_p95"]) < float(row["latency_ms_p50"]):
            raise ValueError("shared efficiency FLOP or latency relationship differs")
    return profile


def recompute_work_row(
    identity: RunIdentity,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    confusion = np.asarray(source.get("confusion"), dtype=np.int64)
    if confusion.shape != (3, 3) or (confusion < 0).any():
        raise ValueError(f"Invalid per-W confusion for {identity.name}")
    row: dict[str, Any] = {
        "run": identity.name,
        "family": identity.family,
        "variant": identity.variant,
        "fold": identity.fold,
        "seed": identity.seed,
        "work_id": str(source["work_id"]),
        "frame_count": int(source["frame_count"]),
        "valid_pixels": int(confusion.sum()),
        "confusion": confusion.tolist(),
    }
    for index, name in enumerate(("background", "normal", "abnormal")):
        true_positive = int(confusion[index, index])
        false_negative = int(confusion[index, :].sum() - true_positive)
        false_positive = int(confusion[:, index].sum() - true_positive)
        row[f"{name}_tp"] = true_positive
        row[f"{name}_fp"] = false_positive
        row[f"{name}_fn"] = false_negative
        row[f"{name}_iou"] = _ratio(
            true_positive, true_positive + false_positive + false_negative
        )
        row[f"{name}_dice"] = _ratio(
            2 * true_positive, 2 * true_positive + false_positive + false_negative
        )
        row[f"{name}_gt_pixels"] = true_positive + false_negative
        row[f"{name}_predicted_pixels"] = true_positive + false_positive
        row[f"{name}_reference_positive"] = row[f"{name}_gt_pixels"] > 0
    row["abnormal_reference_positive"] = (
        row["abnormal_tp"] + row["abnormal_fn"] > 0
    )
    # Within-W class macros use reference-positive classes only. Whether a
    # model emitted an absent class can change its score, never its support.
    foreground = [
        row[f"{name}_iou"]
        for name in ("normal", "abnormal")
        if row[f"{name}_reference_positive"]
    ]
    defined_all = [
        row[f"{name}_iou"]
        for name in ("background", "normal", "abnormal")
        if row[f"{name}_reference_positive"]
    ]
    row["spatter_reference_positive"] = bool(foreground)
    row["three_class_reference_positive"] = bool(defined_all)
    row["spatter_mIoU"] = float(np.mean(foreground)) if foreground else None
    row["three_class_mIoU"] = float(
        np.mean(defined_all)
    ) if defined_all else None
    row["abnormal_false_positive_pixels_per_million_valid"] = (
        1_000_000.0 * row["abnormal_predicted_pixels"] / row["valid_pixels"]
        if not row["abnormal_reference_positive"] and row["valid_pixels"]
        else None
    )
    return row


def _formal_endpoint_rows(
    directory: Path,
    identity: RunIdentity,
    lineage: Mapping[str, Any],
    evaluation: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Sequentially reduce one run's gzip summaries to scalar per-W endpoints."""

    common_path = directory / "common_config.json"
    frame_path = directory / "evaluation/per_frame.jsonl.gz"
    component_path = directory / "evaluation/per_component_frame.jsonl.gz"
    threshold_path = directory / "validation/frame_event_threshold.json"
    paths = (common_path, frame_path, component_path, threshold_path)
    evaluation_contract = evaluation.get("contract", {}).get("endpoint_mechanics")
    if evaluation_contract is None:
        # Descriptive-only synthetic/legacy records have no formal endpoint seal.
        return None
    if not all(path.is_file() for path in paths):
        raise ValueError(f"Incomplete endpoint summaries: {identity.name}")
    common = _load_json(common_path)
    endpoint = common.get("evaluation")
    if endpoint is None and common.get("schema_version") == "synthetic-descriptive-only":
        return None
    if not isinstance(endpoint, dict) or endpoint.get("decision_status") != "FROZEN":
        raise ValueError(f"Formal endpoint contract is not FROZEN: {identity.name}")
    if evaluation_contract != endpoint:
        raise ValueError(f"Evaluation endpoint contract drift: {identity.name}")
    threshold_record = _load_json(threshold_path)
    if threshold_record.get("evaluation_contract_status") != "FROZEN":
        raise ValueError(f"Validation threshold is not contract-bound: {identity.name}")
    threshold = float(threshold_record["threshold"])

    # Each raw list is released before the next run is loaded. The component file
    # contains one fixed-size count row per frame, never component geometry.
    frame_rows = read_gzip_jsonl(frame_path)
    if len(frame_rows) != int(lineage["test"]["frames"]):
        raise ValueError(f"Frame endpoint support changed: {identity.name}")
    frame_endpoints = derive_frame_event_endpoints(frame_rows, threshold=threshold)
    del frame_rows

    component_contract = endpoint["component"]
    size_rows = endpoint["size_strata"]["bins_inclusive_pixels"]
    size_strata = tuple(
        (
            str(row["name"]),
            int(row["minimum"]),
            int(row["maximum"]) if row["maximum"] is not None else None,
        )
        for row in size_rows
    )
    component_rows = read_gzip_jsonl(component_path)
    if len(component_rows) != int(lineage["test"]["frames"]):
        raise ValueError(f"Component endpoint support changed: {identity.name}")
    tolerances = [
        float(component_contract["primary_tolerance_px"]),
        *(float(value) for value in component_contract["tolerance_sensitivity_px"]),
    ]
    component_by_tolerance = {
        format(tolerance, ".12g"): derive_component_endpoints(
            component_rows,
            connectivity=int(component_contract["connectivity"]),
            centroid_tolerance_pixels=tolerance,
            size_strata=size_strata,
        )
        for tolerance in tolerances
    }
    del component_rows

    work_ids = list(lineage["test"]["work_groups"])
    frame_by_work = {row["work_id"]: row for row in frame_endpoints["per_work"]}
    primary_key = format(float(component_contract["primary_tolerance_px"]), ".12g")
    component_primary = {
        row["work_id"]: row
        for row in component_by_tolerance[primary_key]["per_work"]
    }
    if set(frame_by_work) != set(work_ids) or set(component_primary) != set(work_ids):
        raise ValueError(f"Secondary endpoint W support changed: {identity.name}")
    output: list[dict[str, Any]] = []
    for work_id in sorted(work_ids):
        frame = frame_by_work[work_id]
        component = component_primary[work_id]
        row: dict[str, Any] = {
            "run": identity.name,
            "family": identity.family,
            "variant": identity.variant,
            "fold": identity.fold,
            "seed": identity.seed,
            "work_id": work_id,
            "frame_pr_auc": frame["pr_auc"],
            "frame_reference_positive": frame["reference_abnormal_frames"] > 0,
            "frame_precision": frame["precision"],
            "frame_recall": frame["recall"],
            "false_positive_frames": frame["false_positive_frames"],
            "missed_frames": frame["missed_frames"],
            "zero_positive_false_positive_frames_per_1000": frame[
                "false_positive_frames_per_1000"
            ],
            "component_recall": component["component_recall"],
            "component_reference_positive": component["reference_components"] > 0,
            "component_overlap_recall": component["component_overlap_recall"],
            "centroid_f1": component["centroid_f1"],
            "centroid_precision": component["centroid_precision"],
            "centroid_recall": component["centroid_recall"],
            "zero_positive_false_positive_components_per_1000_frames": component[
                "false_positive_component_burden_per_1000_frames"
            ],
        }
        for name, _, _ in size_strata:
            row[f"size_{name}_recall"] = component[f"size_{name}_recall"]
            row[f"size_{name}_reference_components"] = component[
                f"size_{name}_reference_components"
            ]
        for tolerance_key, result in component_by_tolerance.items():
            if tolerance_key == primary_key:
                continue
            sensitivity = {
                item["work_id"]: item for item in result["per_work"]
            }[work_id]
            row[f"centroid_f1_tolerance_{tolerance_key}px"] = sensitivity[
                "centroid_f1"
            ]
            row[f"centroid_recall_tolerance_{tolerance_key}px"] = sensitivity[
                "centroid_recall"
            ]
        output.append(row)
    return endpoint, output


def load_complete_run(runs_root: Path, identity: RunIdentity) -> dict[str, Any]:
    status = inspect_run(runs_root, identity)
    if status.status != "COMPLETE":
        raise ValueError(f"Run is not COMPLETE: {identity.name} ({status.status})")
    directory = resolve_complete_attempt(runs_root, identity)
    verify_output_marker(directory)
    provenance = _load_json(directory / "provenance.json")
    lineage = _load_json(directory / "split_lineage.json")
    model_provenance = _load_json(directory / "model_provenance.json")
    common_record = _load_json(directory / "common_config.json")
    descriptive_synthetic = (
        common_record.get("schema_version") == "synthetic-descriptive-only"
    )
    expected_identity = {
        "name": identity.name,
        "family": identity.family,
        "variant": identity.variant,
        "fold": identity.fold,
        "seed": identity.seed,
    }
    if provenance.get("run_identity") != expected_identity:
        raise ValueError(f"Provenance identity mismatch: {identity.name}")
    execution_attempt = provenance.get("execution_attempt")
    if (
        not isinstance(execution_attempt, Mapping)
        or execution_attempt.get("suite_id") != identity.suite_id
        or execution_attempt.get("attempt_id") != directory.name
        or execution_attempt.get("fresh_initialization") is not True
        or execution_attempt.get("resume") is not False
        or execution_attempt.get("warm_start") is not False
    ):
        raise ValueError(f"Execution-attempt provenance mismatch: {identity.name}")
    budget = provenance.get("budget_freeze_evidence")
    freeze = budget.get("confirmatory_freeze") if isinstance(budget, Mapping) else None
    cuda_evidence = freeze.get("cuda_evidence") if isinstance(freeze, Mapping) else None
    smoke = cuda_evidence.get("cuda_smoke") if isinstance(cuda_evidence, Mapping) else None
    efficiency = (
        cuda_evidence.get("efficiency_profile")
        if isinstance(cuda_evidence, Mapping)
        else None
    )
    if (
        not isinstance(cuda_evidence, Mapping)
        or cuda_evidence.get("status") != "PASS"
        or not isinstance(smoke, Mapping)
        or not str(smoke.get("path", "")).endswith(
            "/leakage_72/evidence/cuda_synthetic_smoke.json"
        )
        or not isinstance(efficiency, Mapping)
        or not str(efficiency.get("path", "")).endswith(
            "/leakage_72/evidence/cuda_efficiency_profile.json"
        )
        or any(
            not _is_sha256(record.get("sha256"))
            for record in (smoke, efficiency)
        )
    ):
        raise ValueError(f"Shared CUDA/efficiency evidence is unbound: {identity.name}")
    assert isinstance(freeze, Mapping) and isinstance(efficiency, Mapping)
    efficiency_profile = _load_bound_efficiency_profile(
        binding=efficiency,
        freeze=freeze,
        provenance=provenance,
        common_record=common_record,
        descriptive_synthetic=descriptive_synthetic,
    )
    if provenance.get("split_lineage") != lineage:
        raise ValueError(f"Provenance/split lineage mismatch: {identity.name}")
    expected_mode = "rgb" if identity.family == "leakage" else identity.variant
    if model_provenance.get("input_mode") != expected_mode:
        raise ValueError(f"Model input mode mismatch: {identity.name}")
    evaluation = _load_json(directory / "evaluation/metrics.json")
    raw_rows = evaluation.get("per_work")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError(f"No per-W evaluation rows: {identity.name}")
    rows = [recompute_work_row(identity, row) for row in raw_rows]
    observed_work = [row["work_id"] for row in rows]
    expected_work = list(lineage.get("test", {}).get("work_groups", []))
    if len(observed_work) != len(set(observed_work)) or sorted(observed_work) != sorted(
        expected_work
    ):
        raise ValueError(f"Per-W evaluation support mismatch: {identity.name}")
    if sum(int(row["frame_count"]) for row in rows) != int(
        lineage["test"]["frames"]
    ):
        raise ValueError(f"Evaluation frame count mismatch: {identity.name}")
    positives = [row for row in rows if row["abnormal_reference_positive"]]
    zero_positive = [row for row in rows if not row["abnormal_reference_positive"]]
    if sorted(row["work_id"] for row in positives) != sorted(
        lineage["test"].get("reference_positive_work_groups", [])
    ) or sorted(row["work_id"] for row in zero_positive) != sorted(
        lineage["test"].get("zero_positive_work_groups", [])
    ):
        raise ValueError(f"Evaluation primary denominator mismatch: {identity.name}")
    if not positives:
        raise ValueError(f"Primary endpoint undefined: {identity.name}")
    metric = float(np.mean([row["abnormal_iou"] for row in positives]))
    recorded = evaluation.get("summary", {}).get("W_macro_pooled_abnormal_IoU")
    if recorded is None or not np.isclose(metric, float(recorded), rtol=0.0, atol=1e-12):
        raise ValueError(f"Recorded metric disagrees with confusion: {identity.name}")
    formal = _formal_endpoint_rows(
        directory, identity, lineage, evaluation
    )
    endpoint_contract: dict[str, Any] | None = None
    endpoint_rows: list[dict[str, Any]] | None = None
    if formal is not None:
        endpoint_contract, endpoint_rows = formal
        secondary_by_work = {row["work_id"]: row for row in endpoint_rows}
        for row in rows:
            if row["work_id"] not in secondary_by_work:
                raise ValueError(f"Secondary endpoint row missing: {identity.name}")
            row.update(
                {
                    key: value
                    for key, value in secondary_by_work[row["work_id"]].items()
                    if key not in row
                }
            )
    return {
        "identity": identity,
        "suite_id": identity.suite_id,
        "attempt_id": directory.name,
        "attempt_history": audit_attempt_history(runs_root, identity),
        "metric": metric,
        "per_work": rows,
        "completed_at": _load_json(directory / "complete.json").get("completed_at"),
        "checkpoint_sha256": sha256_file(directory / "checkpoint/terminal.pt"),
        "provenance": provenance,
        "lineage": lineage,
        "model_provenance": model_provenance,
        "endpoint_contract": endpoint_contract,
        "formal_endpoint_rows": endpoint_rows,
        "efficiency_profile": efficiency_profile,
        "efficiency_profile_binding": dict(efficiency),
    }


def _support_signature(lineage: Mapping[str, Any], role: str) -> tuple[Any, ...]:
    section = lineage.get(role)
    if not isinstance(section, Mapping):
        raise ValueError(f"Missing split lineage role: {role}")
    work_groups = section.get("work_groups")
    if not isinstance(work_groups, list):
        raise ValueError(f"Invalid W lineage role: {role}")
    return (
        section.get("frames"),
        section.get("pair_key_sha256"),
        tuple(work_groups),
        tuple(sorted((section.get("design_cell_by_work") or {}).items())),
        tuple(section.get("reference_positive_work_groups", [])),
        tuple(section.get("zero_positive_work_groups", [])),
    )


def validate_cohort_consistency(loaded: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Enforce the frozen only-exposure/only-input comparison at aggregation."""

    if not loaded:
        raise ValueError("Cohort consistency requires at least one complete run")
    global_anchors: list[dict[str, Any]] = []
    for item in loaded:
        provenance = item["provenance"]
        model = item["model_provenance"]
        configuration = provenance.get("configuration", {})
        source = provenance.get("source", {})
        frozen = provenance.get("frozen_assets", {})
        initialization = model.get("initialization", {})
        anchor = {
            "common_canonical_sha256": configuration.get(
                "common_canonical_sha256"
            ),
            "source_git_commit": source.get("git_commit"),
            "source_files_sha256": source.get("files_sha256"),
            "frozen_upstream_head": frozen.get("upstream_head"),
            "frozen_asset_spec_sha256": frozen.get("asset_spec_sha256"),
            "frozen_assets": frozen.get("assets"),
            "imagenet_sha256": initialization.get("sha256"),
            "budget_freeze_evidence": provenance.get("budget_freeze_evidence"),
        }
        if any(value in (None, "") for value in anchor.values()):
            raise ValueError(f"Incomplete cohort provenance: {item['identity'].name}")
        global_anchors.append(anchor)
    if any(anchor != global_anchors[0] for anchor in global_anchors[1:]):
        raise ValueError("Completed runs have incompatible recipe/source/frozen provenance")

    monitor_signatures = {
        _support_signature(item["lineage"], "validation_monitor") for item in loaded
    }
    if len(monitor_signatures) != 1:
        raise ValueError("Permanent-development monitor support differs across runs")

    for family in ("leakage", "corrected"):
        for fold in range(4):
            block = [
                item
                for item in loaded
                if item["identity"].family == family
                and item["identity"].fold == fold
            ]
            if not block:
                continue
            test_signatures = {
                _support_signature(item["lineage"], "test") for item in block
            }
            if len(test_signatures) != 1:
                raise ValueError(f"{family} fold {fold} test support differs")
            if family == "leakage":
                train_counts = {
                    int(item["lineage"]["train"]["frames"]) for item in block
                }
                if len(train_counts) != 1:
                    raise ValueError(f"leakage fold {fold} matched train count differs")
            else:
                train_signatures = {
                    _support_signature(item["lineage"], "train") for item in block
                }
                if len(train_signatures) != 1:
                    raise ValueError(f"corrected fold {fold} paired train support differs")

    initialization_groups: dict[tuple[str, int, int], set[str]] = {}
    for item in loaded:
        identity = item["identity"]
        digest = item["model_provenance"].get("rgb_common_initialization_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"Missing common RGB initialization digest: {identity.name}")
        key = (identity.family, identity.fold, identity.seed)
        initialization_groups.setdefault(key, set()).add(digest)
    if any(len(values) != 1 for values in initialization_groups.values()):
        raise ValueError("Compared variants do not share the same RGB initialization")
    return {
        "status": "PASS",
        "runs_checked": len(loaded),
        "global_anchor_sha256": canonical_json_sha256(global_anchors[0]),
        "monitor_support_sha256": canonical_json_sha256(
            list(next(iter(monitor_signatures)))
        ),
        "only_exposure_or_input_contract_enforced": True,
    }


def _reference_eligibility(
    metric: str, row: Mapping[str, Any]
) -> tuple[bool, str]:
    """Return a result-independent W eligibility decision for one endpoint."""

    if metric == "abnormal_false_positive_pixels_per_million_valid":
        return (
            not bool(row.get("abnormal_reference_positive", False)),
            "requires_reference_zero_abnormal_pixels",
        )
    if metric == "zero_positive_false_positive_frames_per_1000":
        return (
            not bool(row.get("frame_reference_positive", False)),
            "requires_reference_zero_abnormal_frames",
        )
    if metric == "zero_positive_false_positive_components_per_1000_frames":
        return (
            not bool(row.get("component_reference_positive", False)),
            "requires_reference_zero_abnormal_components",
        )
    if metric in ("abnormal_iou", "abnormal_dice"):
        return (
            bool(row.get("abnormal_reference_positive", False)),
            "requires_reference_positive_abnormal_pixels",
        )
    if metric == "normal_iou":
        return (
            bool(row.get("normal_reference_positive", False)),
            "requires_reference_positive_normal_pixels",
        )
    if metric == "spatter_mIoU":
        return (
            bool(row.get("spatter_reference_positive", False)),
            "requires_at_least_one_reference_positive_spatter_class",
        )
    if metric == "three_class_mIoU":
        return (
            bool(row.get("three_class_reference_positive", False)),
            "requires_at_least_one_reference_positive_class",
        )
    if metric in ("frame_pr_auc", "frame_precision", "frame_recall"):
        return (
            bool(row.get("frame_reference_positive", False)),
            "requires_reference_positive_abnormal_frames",
        )
    if metric.startswith("size_") and metric.endswith("_recall"):
        name = metric[len("size_") : -len("_recall")]
        return (
            int(row.get(f"size_{name}_reference_components", 0)) > 0,
            f"requires_reference_components_in_{name}_stratum",
        )
    if (
        metric.startswith("centroid_")
        or metric in ("component_recall", "component_overlap_recall")
    ):
        return (
            bool(row.get("component_reference_positive", False)),
            "requires_reference_positive_abnormal_components",
        )
    return True, "defined_on_all_W"


def _formal_family_analysis(
    family: str, family_runs: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Run formal inference only after all 36 integrity-checked runs exist."""

    if len(family_runs) != 36:
        raise ValueError("formal family analysis requires exactly 36 runs")
    contracts = [item.get("endpoint_contract") for item in family_runs]
    if any(not isinstance(value, Mapping) for value in contracts):
        raise ValueError(f"{family} lacks frozen endpoint summaries")
    if any(value != contracts[0] for value in contracts[1:]):
        raise ValueError(f"{family} endpoint contracts differ")
    endpoint = dict(contracts[0])
    if endpoint.get("decision_status") != "FROZEN":
        raise ValueError(f"{family} endpoint contract is not FROZEN")
    statistics = endpoint["statistics"]
    bootstrap_resamples = int(statistics["bootstrap_replicates"])
    bootstrap_seed = int(statistics["bootstrap_seed"])
    permutation_resamples = int(statistics["permutation_replicates"])
    permutation_seed = int(statistics["permutation_seed"])

    design_cells: dict[str, str] = {}
    for item in family_runs:
        mapping = item["lineage"]["test"].get("design_cell_by_work")
        if not isinstance(mapping, Mapping):
            raise ValueError(f"{family} lineage lacks design_cell_by_work")
        for work_id, cell in mapping.items():
            if work_id in design_cells and design_cells[work_id] != cell:
                raise ValueError(f"{family} design-cell mapping changed for {work_id}")
            design_cells[str(work_id)] = str(cell)

    size_names = [
        str(row["name"])
        for row in endpoint["size_strata"]["bins_inclusive_pixels"]
    ]
    component = endpoint["component"]
    primary_tolerance = format(float(component["primary_tolerance_px"]), ".12g")
    sensitivity_metrics: list[str] = []
    for tolerance in component["tolerance_sensitivity_px"]:
        key = format(float(tolerance), ".12g")
        if key != primary_tolerance:
            sensitivity_metrics.extend(
                (f"centroid_f1_tolerance_{key}px", f"centroid_recall_tolerance_{key}px")
            )
    metric_fields = [
        "abnormal_iou",
        "normal_iou",
        "spatter_mIoU",
        "three_class_mIoU",
        "abnormal_dice",
        "abnormal_false_positive_pixels_per_million_valid",
        "frame_pr_auc",
        "frame_precision",
        "frame_recall",
        "false_positive_frames",
        "missed_frames",
        "zero_positive_false_positive_frames_per_1000",
        "component_recall",
        "component_overlap_recall",
        "centroid_f1",
        "centroid_precision",
        "centroid_recall",
        "zero_positive_false_positive_components_per_1000_frames",
        *(f"size_{name}_recall" for name in size_names),
        *sensitivity_metrics,
    ]
    if family == "leakage":
        comparisons = (
            ("adjacent_minus_w_excluded", "adjacent", "w_excluded"),
            ("embargo_1000ms_minus_w_excluded", "embargo_1000ms", "w_excluded"),
            ("adjacent_minus_embargo_1000ms", "adjacent", "embargo_1000ms"),
        )
    else:
        comparisons = (
            ("rgb_meta5_minus_rgb", "rgb_meta5", "rgb"),
            ("rgb_global_ir_minus_rgb", "rgb_global_ir", "rgb"),
            ("rgb_global_ir_minus_rgb_meta5", "rgb_global_ir", "rgb_meta5"),
        )

    metric_results: dict[str, Any] = {}
    hypothesis_p_values: dict[str, float] = {}
    for metric in metric_fields:
        observations: dict[
            str, dict[str, dict[int, tuple[float | None, bool, str]]]
        ] = {}
        for item in family_runs:
            identity = item["identity"]
            for row in item["per_work"]:
                value = row.get(metric)
                eligible, omission_reason = _reference_eligibility(metric, row)
                if eligible and value is None:
                    raise ValueError(
                        f"eligible endpoint became undefined for {identity.name}/"
                        f"{row.get('work_id')}/{metric}; result-dependent omission is prohibited"
                    )
                if not eligible:
                    value = None
                bucket = observations.setdefault(identity.variant, {}).setdefault(
                    str(row["work_id"]), {}
                )
                if identity.seed in bucket:
                    raise ValueError(f"duplicate seed/W endpoint: {identity.name}/{metric}")
                bucket[identity.seed] = (
                    float(value) if value is not None else None,
                    eligible,
                    omission_reason,
                )
        raw: list[dict[str, Any]] = []
        omitted: list[dict[str, Any]] = []
        for variant, work_rows in sorted(observations.items()):
            for work_id, seed_values in sorted(work_rows.items()):
                if set(seed_values) != {17, 29, 41}:
                    raise ValueError(
                        f"{variant}/{work_id}/{metric} lacks the three planned seeds"
                    )
                eligibility = {record[1] for record in seed_values.values()}
                reasons = {record[2] for record in seed_values.values()}
                if len(eligibility) != 1 or len(reasons) != 1:
                    raise ValueError(
                        f"reference-defined endpoint support changed across seeds: "
                        f"{variant}/{work_id}/{metric}"
                    )
                if not next(iter(eligibility)):
                    omitted.append(
                        {
                            "variant": variant,
                            "work_id": work_id,
                            "reason": next(iter(reasons)),
                            "defined_seeds": [],
                        }
                    )
                    continue
                defined = {
                    seed: record[0] for seed, record in seed_values.items()
                }
                if any(value is None for value in defined.values()):
                    raise ValueError("eligible endpoint has a null seed value")
                fold = next(
                    int(item["identity"].fold)
                    for item in family_runs
                    if item["identity"].variant == variant
                    and any(row["work_id"] == work_id for row in item["per_work"])
                )
                for seed, value in defined.items():
                    assert value is not None
                    raw.append(
                        {
                            "family": family,
                            "variant": variant,
                            "fold": fold,
                            "seed": seed,
                            "work_id": work_id,
                            "value": value,
                        }
                    )
        if not raw:
            metric_results[metric] = {
                "status": "UNAVAILABLE",
                "reason": "no W has this endpoint defined for all three seeds",
                "omitted_undefined_W": omitted,
            }
            continue
        seed_first = seed_first_within_work(raw, value_field="value")
        by_variant: dict[str, dict[str, float]] = {}
        for row in seed_first:
            by_variant.setdefault(str(row["variant"]), {})[str(row["work_id"])] = float(
                row["value"]
            )
        estimates: dict[str, Any] = {}
        for variant, values in sorted(by_variant.items()):
            cells = {work_id: design_cells[work_id] for work_id in values}
            estimates[variant] = {
                "W_cluster_bootstrap": w_cluster_bootstrap(
                    values,
                    resamples=bootstrap_resamples,
                    random_seed=bootstrap_seed,
                ),
                "design_cell_cluster_sensitivity": (
                    design_cell_cluster_bootstrap(
                        values,
                        cells,
                        resamples=bootstrap_resamples,
                        random_seed=bootstrap_seed,
                    )
                    if len(set(cells.values())) >= 2
                    else {
                        "status": "UNAVAILABLE",
                        "reason": "defined endpoint support spans fewer than two design cells",
                        "work_group_count": len(values),
                        "design_cell_count": len(set(cells.values())),
                    }
                ),
            }
        contrasts: dict[str, Any] = {}
        for comparison_id, comparator, reference in comparisons:
            if comparator not in by_variant or reference not in by_variant:
                raise ValueError(f"{family} lacks variant for {comparison_id}")
            comparator_support = set(by_variant[comparator])
            reference_support = set(by_variant[reference])
            if comparator_support != reference_support or not comparator_support:
                contrasts[comparison_id] = {
                    "status": "UNAVAILABLE",
                    "reason": "paired contrast requires identical non-empty defined W support",
                    "comparator_W": sorted(comparator_support),
                    "reference_W": sorted(reference_support),
                }
                continue
            analysis = paired_w_analysis(
                by_variant[comparator],
                by_variant[reference],
                bootstrap_resamples=bootstrap_resamples,
                permutation_resamples=permutation_resamples,
                bootstrap_random_seed=bootstrap_seed,
                permutation_random_seed=permutation_seed,
            )
            analysis["status"] = "AVAILABLE"
            contrasts[comparison_id] = analysis
            hypothesis_id = f"{family}:{comparison_id}:{metric}"
            hypothesis_p_values[hypothesis_id] = float(
                analysis["paired_permutation_two_sided_p"]
            )
        metric_results[metric] = {
            "status": "AVAILABLE",
            "seed_first_per_W": seed_first,
            "omitted_undefined_W": omitted,
            "variant_estimates": estimates,
            "paired_contrasts": contrasts,
        }

    requested_holm = statistics["secondary_holm_family"]
    if (
        not isinstance(requested_holm, list)
        or tuple(requested_holm) != FROZEN_HOLM_HYPOTHESES
        or len(requested_holm) != len(set(requested_holm))
        or any(value not in ALLOWED_HOLM_HYPOTHESES for value in requested_holm)
    ):
        raise ValueError("frozen Holm family differs from the two approved hypotheses")
    family_holm = [
        hypothesis for hypothesis in requested_holm if hypothesis.startswith(f"{family}:")
    ]
    missing = [hypothesis for hypothesis in family_holm if hypothesis not in hypothesis_p_values]
    if not family_holm:
        holm = {
            "status": "UNAVAILABLE",
            "reason": "no pre-specified Holm hypotheses belong to this experiment family",
            "missing_hypotheses": [],
        }
    elif missing:
        holm: dict[str, Any] = {
            "status": "UNAVAILABLE",
            "reason": "one or more pre-specified hypotheses lacks a valid paired p-value",
            "missing_hypotheses": missing,
        }
    else:
        holm = {
            "status": "AVAILABLE",
            "adjusted_p": holm_adjust(
                {key: hypothesis_p_values[key] for key in family_holm}
            ),
        }
    return {
        "schema_version": "1.0",
        "family": family,
        "statistical_unit": "W",
        "aggregation_order": "average_seeds_within_W_then_W_inference",
        "endpoint_contract_sha256": canonical_json_sha256(endpoint),
        "metrics": metric_results,
        "secondary_holm_family": family_holm,
        "secondary_holm_analysis": holm,
    }


def _csv_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        value = dict(row)
        value["confusion"] = json.dumps(value["confusion"], separators=(",", ":"))
        output.append(value)
    return output


def aggregate_completed(runs_root: Path, output_root: Path | None = None) -> Path:
    planned = planned_identities()
    attempted_histories: dict[str, dict[str, Any]] = {}
    for identity in planned:
        history = audit_attempt_history(runs_root, identity)
        if history["attempts"]:
            status = inspect_run(runs_root, identity)
            history.update(
                {
                    "file_status": status.status,
                    "process_state_at_aggregation": status.process_state,
                    "latest_attempt": status.latest_attempt,
                    "attempt_phase": status.attempt_phase,
                    "last_update": status.last_update,
                    "latest_reason": status.reason,
                }
            )
            attempted_histories[identity.name] = history
    complete_identities = [
        identity
        for identity in planned
        if inspect_run(runs_root, identity).status == "COMPLETE"
    ]
    if not complete_identities:
        raise RuntimeError("No COMPLETE leakage_72 runs are available to aggregate")
    loaded = [load_complete_run(runs_root, identity) for identity in complete_identities]
    cohort_consistency = validate_cohort_consistency(loaded)
    base = output_root or runs_root / "aggregates"
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    destination = base / f"aggregate_{timestamp}"
    os.mkdir(destination)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "complete_runs": len(loaded),
        "expected_runs": 72,
        "attempt_policy": {
            "scientific_attempts_per_identity_maximum": 1,
            "pre_scientific_attempts_require_explicit_exclusion": True,
            "resume": False,
            "warm_start": False,
            "attempted_suites": attempted_histories,
        },
        "families": {},
        "cohort_consistency": cohort_consistency,
    }
    profiles = [item.get("efficiency_profile") for item in loaded]
    if any(profile is None for profile in profiles) and not all(
        profile is None for profile in profiles
    ):
        raise ValueError("completed runs mix bound and descriptive-only efficiency evidence")
    if profiles and profiles[0] is not None:
        shared_profile = profiles[0]
        assert isinstance(shared_profile, Mapping)
        shared_profile_sha256 = canonical_json_sha256(dict(shared_profile))
        if any(
            not isinstance(profile, Mapping)
            or canonical_json_sha256(dict(profile)) != shared_profile_sha256
            for profile in profiles[1:]
        ):
            raise ValueError("completed runs do not bind identical efficiency evidence")
        bindings = [item["efficiency_profile_binding"] for item in loaded]
        if any(binding != bindings[0] for binding in bindings[1:]):
            raise ValueError("completed runs bind different efficiency evidence records")
        profile_copy = destination / "shared_efficiency_profile.json"
        table_path = destination / "shared_efficiency.csv"
        atomic_write_json(profile_copy, dict(shared_profile))
        protocol = shared_profile["protocol"]
        table_rows = [
            {
                "input_mode": row["input_mode"],
                "metadata_dimension": row["metadata_dimension"],
                "architecture": row["architecture"],
                "parameter_count": row["parameter_count"],
                "trainable_parameter_count": row["trainable_parameter_count"],
                "macs_per_sample": row["macs_per_sample"],
                "flops_per_sample": row["flops_per_sample"],
                "flop_convention": row["flop_convention"],
                "inference_peak_vram_bytes": row["inference_peak_vram_bytes"],
                "latency_ms_p50": row["latency_ms_p50"],
                "latency_ms_p95": row["latency_ms_p95"],
                "throughput_frames_per_second": row[
                    "throughput_frames_per_second"
                ],
                "device_name": shared_profile["device_name"],
                "physical_gpu_argument": shared_profile["physical_gpu_argument"],
                "precision": protocol["precision"],
                "batch_size": protocol["batch_size"],
                "input_shape": json.dumps(
                    protocol["input_shape"], separators=(",", ":")
                ),
                "warmup_iterations": protocol["warmup_iterations"],
                "measured_iterations": protocol["measured_iterations"],
                "evidence_sha256": bindings[0]["sha256"],
            }
            for row in shared_profile["results"]
        ]
        atomic_write_csv(table_path, tuple(table_rows[0]), table_rows)
        manifest["efficiency"] = {
            "status": "AVAILABLE",
            "shared_across_all_runs": True,
            "source_binding": bindings[0],
            "profile_copy_path": profile_copy.name,
            "profile_copy_sha256": sha256_file(profile_copy),
            "table_path": table_path.name,
            "table_sha256": sha256_file(table_path),
            "input_modes": [row["input_mode"] for row in table_rows],
            "peak_vram_scope": "synthetic_inference_only",
        }
    else:
        manifest["efficiency"] = {
            "status": "UNAVAILABLE",
            "reason": "descriptive synthetic fixture has no external efficiency artifact",
        }
    for family in ("leakage", "corrected"):
        family_runs = [item for item in loaded if item["identity"].family == family]
        run_rows = [
            {
                "run": item["identity"].name,
                "suite_id": item["suite_id"],
                "attempt_id": item["attempt_id"],
                "excluded_pre_scientific_attempts": item["attempt_history"][
                    "excluded_attempts"
                ],
                "variant": item["identity"].variant,
                "fold": item["identity"].fold,
                "seed": item["identity"].seed,
                "W_macro_pooled_abnormal_IoU": item["metric"],
                "completed_at": item["completed_at"],
                "terminal_checkpoint_sha256": item["checkpoint_sha256"],
            }
            for item in family_runs
        ]
        per_work = [row for item in family_runs for row in item["per_work"]]
        formal_analysis: dict[str, Any] | None = None
        formal_unavailable_reason: str | None = None
        if len(family_runs) == 36:
            formal_analysis = _formal_family_analysis(family, family_runs)
            atomic_write_json(
                destination / f"{family}_formal_analysis.json",
                formal_analysis,
            )
        else:
            formal_unavailable_reason = (
                f"requires all 36 integrity-checked {family} runs; "
                f"observed {len(family_runs)}"
            )
        family_payload = {
            "family": family,
            "expected_runs": 36,
            "complete_runs": len(family_runs),
            "partial": len(family_runs) != 36,
            "formal_contrasts_ready": formal_analysis is not None,
            "formal_analysis_path": (
                f"{family}_formal_analysis.json" if formal_analysis is not None else None
            ),
            "formal_unavailable_reason": formal_unavailable_reason,
            "runs": run_rows,
            "per_work": per_work,
            "note": (
                "Seeds/folds are repeated measurements, not independent sample units; "
                "formal W-level contrasts are deferred until the complete family is present."
            ),
        }
        atomic_write_json(destination / f"{family}_summary.json", family_payload)
        if run_rows:
            atomic_write_csv(
                destination / f"{family}_runs.csv",
                tuple(run_rows[0]),
                run_rows,
            )
        if per_work:
            csv_work = _csv_rows(per_work)
            atomic_write_csv(
                destination / f"{family}_per_w.csv",
                tuple(csv_work[0]),
                csv_work,
            )
        manifest["families"][family] = {
            "complete_runs": len(family_runs),
            "expected_runs": 36,
            "formal_contrasts_ready": formal_analysis is not None,
            "formal_analysis_sha256": (
                sha256_file(destination / f"{family}_formal_analysis.json")
                if formal_analysis is not None
                else None
            ),
        }
    atomic_write_json(destination / "aggregate_manifest.json", manifest)
    return destination


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_runs = Path(__file__).resolve().parents[1] / "runs"
    parser.add_argument("--runs-root", type=Path, default=default_runs)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    destination = aggregate_completed(
        arguments.runs_root.resolve(),
        arguments.output_root.resolve() if arguments.output_root else None,
    )
    print(f"AGGREGATE COMPLETE {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
