"""Semantic evidence and Gate-G freeze checks for confirmatory execution."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Mapping

from .io_utils import canonical_json_sha256, sha256_file
from .common import FROZEN_HOLM_HYPOTHESES, FROZEN_UNDEFINED_ENDPOINTS


DEVELOPMENT_ARTIFACT_ROOT = Path(
    "/ssd1/choi/nia_paper/artifacts/experiments/phase_e_development_only/"
    "development_6/run_001"
)
DEVELOPMENT_REVIEW = Path("leakage_72/evidence/development_6_run_001_review.json")
CONFIRMATORY_FREEZE = Path("leakage_72/decisions/confirmatory_freeze.json")
SCIENTIFIC_DECISION = Path("leakage_72/decisions/scientific_decision.json")
CUDA_SMOKE_EVIDENCE = Path("leakage_72/evidence/cuda_synthetic_smoke.json")
CUDA_EFFICIENCY_EVIDENCE = Path("leakage_72/evidence/cuda_efficiency_profile.json")
EXPECTED_SUITE_MARKER_SHA256 = (
    "9d10d1e5e0f1904d628f152f191b1206d6b3754e339bf5463d82845f9100b6d3"
)
VALIDATION_UPDATES = tuple(range(250, 2001, 250))
MEMBER_IDS = tuple(
    f"d_p2_rotation_{rotation}_replicate_{replicate}"
    for rotation in range(2)
    for replicate in range(3)
)
MEMBER_MARKERS = tuple(
    Path(f"members/{member}/attempt_1/member_output_sha256.csv")
    for member in MEMBER_IDS
)
SUITE_MARKERS = (Path("suite_output_sha256.csv"), Path("suite_complete.json"))
LOCAL_BUDGET_INPUTS = (
    Path("development_6/settings.sh"),
    Path("development_6/configs/split_a.yaml"),
    Path("development_6/configs/split_b.yaml"),
    Path("development_6/aggregate_results.sh"),
)
MATRIX_IDS = {
    "minimal72",
    "minimal72_plus_rgb_full12",
    "full_paper_design",
}
IMPLEMENTED_RUNNER_MATRIX_ID = "minimal72"
FROZEN_SESOI_DECISION = {
    "result_independent": True,
    "rule": "no_SESOI_no_equivalence_claim_report_effects_and_95pct_CI_only",
}
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class BudgetEvidenceError(RuntimeError):
    """Development or freeze evidence is absent, malformed, or has drifted."""


def _file_record(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise BudgetEvidenceError(f"missing/non-regular budget evidence: {path}")
    return {
        "path": path.resolve().as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BudgetEvidenceError(f"invalid JSON budget evidence: {path}") from error
    if not isinstance(value, dict):
        raise BudgetEvidenceError(f"budget evidence must be a JSON object: {path}")
    return value


def _parse_marker(root: Path, marker: Path) -> dict[str, dict[str, Any]]:
    try:
        with marker.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["relative_path", "size_bytes", "sha256"]:
                raise BudgetEvidenceError(f"invalid marker columns: {marker}")
            raw_rows = list(reader)
    except OSError as error:
        raise BudgetEvidenceError(f"cannot read suite marker: {marker}") from error
    if not raw_rows:
        raise BudgetEvidenceError(f"empty suite marker: {marker}")
    rows: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        relative = row.get("relative_path", "")
        if relative in rows or not relative or Path(relative).is_absolute():
            raise BudgetEvidenceError(f"duplicate/unsafe marker path: {relative}")
        candidate = root / relative
        try:
            candidate.resolve().relative_to(root.resolve())
        except ValueError as error:
            raise BudgetEvidenceError(f"marker escapes suite root: {relative}") from error
        if candidate.is_symlink() or not candidate.is_file():
            raise BudgetEvidenceError(f"marked output absent/unsafe: {candidate}")
        try:
            size = int(row["size_bytes"])
        except (TypeError, ValueError) as error:
            raise BudgetEvidenceError(f"invalid marker size: {relative}") from error
        digest = row.get("sha256", "")
        if size < 0 or SHA256_PATTERN.fullmatch(digest) is None:
            raise BudgetEvidenceError(f"invalid marker seal: {relative}")
        if candidate.stat().st_size != size or sha256_file(candidate) != digest:
            raise BudgetEvidenceError(f"suite marker content drift: {candidate}")
        rows[relative] = {"size_bytes": size, "sha256": digest}
    if list(rows) != sorted(rows):
        raise BudgetEvidenceError("suite marker rows are not in canonical path order")
    return rows


def verify_development_suite_marker(
    artifact_root: Path,
    *,
    expected_marker_sha256: str | None = EXPECTED_SUITE_MARKER_SHA256,
) -> dict[str, Any]:
    """Verify every sealed byte plus suite/member completion semantics."""

    root = artifact_root.resolve()
    marker = root / "suite_output_sha256.csv"
    marker_record = _file_record(marker)
    if expected_marker_sha256 and marker_record["sha256"] != expected_marker_sha256:
        raise BudgetEvidenceError("development suite marker differs from reviewed run_001")
    rows = _parse_marker(root, marker)
    required_aggregates = [
        f"aggregates/d_p2_canonical_update_{update:04d}.json"
        for update in VALIDATION_UPDATES
    ]
    required = {"suite_complete.json", *required_aggregates}
    required.update(path.as_posix() for path in MEMBER_MARKERS)
    if not required.issubset(rows):
        raise BudgetEvidenceError(
            f"suite marker omits required records: {sorted(required - set(rows))}"
        )

    completion = _json_object(root / "suite_complete.json")
    if (
        completion.get("record_id") != "V2-E1-SIMPLE-DEVELOPMENT-SUITE-COMPLETION"
        or completion.get("status") != "COMPLETE_DEVELOPMENT_ONLY"
        or completion.get("members_required_and_consumed") != 6
        or completion.get("aggregate_records") != required_aggregates
        or completion.get("all_six_members_consumed_without_favorable_selection") is not True
        or completion.get("structurally_complete_development_candidate_when_suite_marker_valid")
        is not True
        or completion.get("development_decision_evidence_eligible") is not False
        or completion.get("development_decision_evidence_status")
        != "pending_reviewed_implementation_and_separate_project_record"
        or completion.get("paper_performance_eligible") is not False
        or completion.get("confirmatory_rows_used_for_fit_or_metric") is not False
        or completion.get("confirmatory_raw_asset_decoded") is not False
        or completion.get("confirmatory_model_output_accessed") is not False
        or completion.get("incomplete_attempts_excluded") != []
    ):
        raise BudgetEvidenceError("development suite completion semantics differ")
    selected = completion.get("selected_completed_attempts")
    if not isinstance(selected, list) or len(selected) != 6:
        raise BudgetEvidenceError("development suite must bind six selected members")
    selected_by_id: dict[str, Mapping[str, Any]] = {}
    for item in selected:
        if not isinstance(item, dict) or item.get("member_id") in selected_by_id:
            raise BudgetEvidenceError("invalid/duplicate selected development member")
        member_id = item.get("member_id")
        if member_id not in MEMBER_IDS or item.get("attempt") != 1:
            raise BudgetEvidenceError("development selected-member identity differs")
        selected_by_id[str(member_id)] = item
    if set(selected_by_id) != set(MEMBER_IDS):
        raise BudgetEvidenceError("development selected-member set differs")

    for member_id in MEMBER_IDS:
        prefix = f"members/{member_id}/attempt_1"
        selected_item = selected_by_id[member_id]
        marker_relative = f"{prefix}/member_output_sha256.csv"
        if rows[marker_relative]["sha256"] != selected_item.get("member_marker_sha256"):
            raise BudgetEvidenceError(f"selected member marker binding differs: {member_id}")
        member_rows = _parse_marker(root / prefix, root / marker_relative)
        expected_member_rows = {
            relative.removeprefix(prefix + "/"): seal
            for relative, seal in rows.items()
            if relative.startswith(prefix + "/")
            and relative != marker_relative
        }
        if member_rows != expected_member_rows:
            raise BudgetEvidenceError(f"suite/member marker disagreement: {member_id}")
        member_complete = _json_object(root / prefix / "member_complete.json")
        checkpoint_relative = "checkpoints/terminal_candidate_update_2000.pt"
        if (
            member_complete.get("record_id") != "V2-E1-SIMPLE-MEMBER-COMPLETION"
            or member_complete.get("status") != "COMPLETE_DEVELOPMENT_MEMBER"
            or member_complete.get("member_id") != member_id
            or member_complete.get("attempt") != 1
            or member_complete.get("terminal_update") != 2000
            or member_complete.get("terminal_checkpoint") != checkpoint_relative
            or member_complete.get("terminal_checkpoint_validation_selected") is not False
            or member_complete.get("paper_performance_eligible") is not False
            or member_complete.get("confirmatory_rows_used_for_fit_or_metric") is not False
            or member_complete.get("confirmatory_raw_asset_decoded") is not False
            or member_complete.get("confirmatory_model_output_accessed") is not False
            or member_complete.get("terminal_checkpoint_sha256")
            != member_rows[checkpoint_relative]["sha256"]
            or selected_item.get("terminal_checkpoint_sha256")
            != member_rows[checkpoint_relative]["sha256"]
        ):
            raise BudgetEvidenceError(f"member completion semantics differ: {member_id}")

    return {
        "status": "PASS",
        "semantic_contract": "development_6_run_001_suite_and_member_markers_v1",
        "suite_marker": marker_record,
        "sealed_output_count": len(rows),
        "sealed_output_bytes": sum(int(row["size_bytes"]) for row in rows.values()),
        "member_completion": "6/6",
        "terminal_update": 2000,
        "validation_updates": list(VALIDATION_UPDATES),
        "paper_performance_eligible": False,
        "favorable_attempt_selection": False,
        "suite_complete_sha256": rows["suite_complete.json"]["sha256"],
    }


def _verify_development_review(
    project_root: Path,
    review_path: Path,
    *,
    expected_marker_sha256: str,
) -> dict[str, Any]:
    resolved = project_root.resolve() / review_path
    record = _file_record(resolved)
    review = _json_object(resolved)
    try:
        from .development_review import validate_review

        validation = validate_review(review)
    except (ImportError, RuntimeError, TypeError, ValueError) as error:
        raise BudgetEvidenceError("development review validation failed") from error
    source = review.get("source", {})
    observed = review.get("semantic_verification", {}).get("observed_result", {})
    if (
        source.get("suite_marker_sha256") != expected_marker_sha256
        or observed.get("marker_sha256") != expected_marker_sha256
    ):
        raise BudgetEvidenceError("development review does not bind the reviewed suite marker")
    return {
        **record,
        "semantic_status": validation["status"],
        "members": validation["members"],
        "terminal_update": 2000,
        "paper_performance_eligible": validation["paper_performance_eligible"],
    }


def capture_budget_evidence(
    project_root: Path,
    artifact_root: Path = DEVELOPMENT_ARTIFACT_ROOT,
    *,
    review_path: Path = DEVELOPMENT_REVIEW,
    expected_suite_marker_sha256: str | None = EXPECTED_SUITE_MARKER_SHA256,
) -> dict[str, Any]:
    """Semantically verify the six-member suite and bind its separate review."""

    suite = verify_development_suite_marker(
        artifact_root,
        expected_marker_sha256=expected_suite_marker_sha256,
    )
    local_records = [
        _file_record(project_root.resolve() / relative)
        for relative in LOCAL_BUDGET_INPUTS
    ]
    marker_sha256 = suite["suite_marker"]["sha256"]
    review = _verify_development_review(
        project_root,
        review_path,
        expected_marker_sha256=marker_sha256,
    )
    payload: dict[str, Any] = {
        "schema_version": "2.0",
        "source": "development_6_learning_curve_review",
        "development_run": "run_001",
        "artifact_root": artifact_root.resolve().as_posix(),
        "completed_member_markers": 6,
        "suite_aggregate_required": True,
        "semantic_suite_verification": suite,
        "development_review": review,
        "local_runner_inputs": local_records,
        "user_supplied_hash_or_authorization": False,
        "paper_performance_eligible": False,
    }
    payload["evidence_canonical_sha256"] = canonical_json_sha256(payload)
    return payload


def _git_value(project_root: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=project_root, check=True,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise BudgetEvidenceError("cannot verify source-freeze git identity") from error
    return result.stdout.strip()


def _git_blob_sha256(project_root: Path, commit: str, relative: str) -> str:
    try:
        result = subprocess.run(
            ["git", "show", f"{commit}:{relative}"], cwd=project_root, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise BudgetEvidenceError(
            f"source-freeze commit does not contain leakage_72 input: {relative}"
        ) from error
    return hashlib.sha256(result.stdout).hexdigest()


def _nonempty(value: Any) -> bool:
    if value is None or value == "":
        return False
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return True


def _validate_evaluation_contract(evaluation: Any) -> None:
    """Fail closed until all result-dependent endpoint mechanics are frozen."""

    if not isinstance(evaluation, dict) or evaluation.get("decision_status") != "FROZEN":
        raise BudgetEvidenceError("common evaluation contract is not FROZEN")
    component = evaluation.get("component")
    size_strata = evaluation.get("size_strata")
    frame = evaluation.get("frame_event")
    undefined = evaluation.get("undefined_endpoints")
    statistics = evaluation.get("statistics")
    efficiency = evaluation.get("efficiency")
    if (
        not isinstance(component, dict)
        or component.get("connectivity") not in (4, 8)
        or component.get("matching")
        != "Hungarian_minimum_centroid_distance_then_filter_by_tolerance"
        or not isinstance(component.get("primary_tolerance_px"), (int, float))
        or component["primary_tolerance_px"] <= 0
        or not isinstance(component.get("tolerance_sensitivity_px"), list)
        or not component["tolerance_sensitivity_px"]
        or component.get("overlap_matching_rule")
        != "reference_component_has_at_least_one_predicted_overlap_pixel"
        or component.get("component_recall_rule")
        != "reference_component_has_any_valid_predicted_overlap"
        or not _nonempty(component.get("zero_positive_burden"))
        or not isinstance(size_strata, dict)
        or size_strata.get("fit_partition")
        != "none_result_independent_fixed_candidate"
        or size_strata.get("source_measure")
        != "raster_component_area_pixels_at_640x480"
        or not isinstance(size_strata.get("bins_inclusive_pixels"), list)
        or not size_strata["bins_inclusive_pixels"]
        or not isinstance(frame, dict)
        or not all(
            _nonempty(frame.get(key))
            for key in (
                "target", "score", "threshold_fit_partition", "threshold_rule",
                "threshold_balance", "threshold_tie_breaker", "pr_auc_aggregation",
            )
        )
        or not isinstance(statistics, dict)
        or statistics.get("seed_first_within_W") is not True
        or statistics.get("bootstrap_unit") != "W"
        or statistics.get("bootstrap_replicates") != 10_000
        or statistics.get("bootstrap_seed") != 20260804
        or statistics.get("bootstrap_resampling_order")
        != "seed_mean_within_W_then_resample_W"
        or statistics.get("paired_analysis") != "sign_and_sign_flip_permutation"
        or type(statistics.get("permutation_replicates")) is not int
        or statistics["permutation_replicates"] <= 0
        or statistics.get("permutation_seed") != 20260805
        or statistics.get("design_cell_cluster_sensitivity") is not True
        or statistics.get("design_cell_cluster_unit") != "design_cell"
        or statistics.get("multiplicity_adjustment") != "Holm"
        or tuple(statistics.get("secondary_holm_family", ()))
        != FROZEN_HOLM_HYPOTHESES
        or undefined != FROZEN_UNDEFINED_ENDPOINTS
        or not isinstance(efficiency, dict)
        or efficiency.get("synthetic_input_only") is not True
        or efficiency.get("inference_batch_size") != 1
        or type(efficiency.get("warmup_iterations")) is not int
        or efficiency["warmup_iterations"] <= 0
        or type(efficiency.get("measured_iterations")) is not int
        or efficiency["measured_iterations"] <= 0
        or efficiency.get("synchronize_each_iteration") is not True
    ):
        raise BudgetEvidenceError("evaluation endpoint/statistics/efficiency mechanics differ")


def _bound_json_artifact(
    project_root: Path,
    binding: Any,
    expected_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if (
        not isinstance(binding, dict)
        or binding.get("path") != expected_path.as_posix()
        or SHA256_PATTERN.fullmatch(str(binding.get("sha256", ""))) is None
    ):
        raise BudgetEvidenceError(f"decision lacks artifact binding: {expected_path}")
    path = project_root.resolve() / expected_path
    record = _file_record(path)
    if record["sha256"] != binding["sha256"]:
        raise BudgetEvidenceError(f"approved evidence artifact drifted: {expected_path}")
    return _json_object(path), record


def _runtime_signature(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        record.get(key)
        for key in (
            "physical_gpu_argument",
            "cuda_visible_devices",
            "logical_device",
            "device_name",
            "device_uuid",
            "python",
            "torch",
            "torchvision",
            "torch_build_cuda",
            "cudnn",
        )
    )


def _verify_cuda_evidence(
    project_root: Path,
    decision: Mapping[str, Any],
    common_config: Mapping[str, Any],
    scientific_decision_sha256: str,
) -> dict[str, Any]:
    smoke, smoke_record = _bound_json_artifact(
        project_root, decision.get("cuda_synthetic_audit"), CUDA_SMOKE_EVIDENCE
    )
    efficiency, efficiency_record = _bound_json_artifact(
        project_root, decision.get("efficiency_profile"), CUDA_EFFICIENCY_EVIDENCE
    )
    expected_modes = ["rgb", "rgb_meta5", "rgb_global_ir"]
    common_config_sha256 = canonical_json_sha256(dict(common_config))
    reviewed = smoke.get("reviewed_warn_only_results")
    strict = smoke.get("strict_results")
    transaction_id = smoke.get("gate_transaction_id")
    smoke_occupancy = smoke.get("occupancy_check")
    efficiency_occupancy = efficiency.get("occupancy_check")
    strict_error_observed = any(
        isinstance(row, Mapping) and row.get("status") == "RUNTIME_ERROR"
        for row in strict
    ) if isinstance(strict, list) else False
    if (
        smoke.get("schema_version") != "1.0"
        or smoke.get("audit") != "leakage_72_synthetic_cuda_forward_loss_backward"
        or smoke.get("scientific_decision_sha256") != scientific_decision_sha256
        or smoke.get("common_config_canonical_sha256") != common_config_sha256
        or smoke.get("logical_device") != "cuda:0"
        or smoke.get("bf16_supported") is not True
        or smoke.get("training") is not False
        or smoke.get("inference_on_corpus") is not False
        or smoke.get("optimizer_update_performed") is not False
        or not isinstance(reviewed, list)
        or not isinstance(strict, list)
        or any(not isinstance(row, dict) for row in reviewed)
        or any(not isinstance(row, dict) for row in strict)
        or [row.get("input_mode") for row in reviewed] != expected_modes
        or [row.get("input_mode") for row in strict] != expected_modes
        or not isinstance(transaction_id, str)
        or re.fullmatch(
            r"[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
            transaction_id,
        )
        is None
        or efficiency.get("gate_transaction_id") != transaction_id
        or smoke.get("joint_publication_after_both_pass") is not True
        or efficiency.get("joint_publication_after_both_pass") is not True
        or smoke.get("append_only_no_overwrite") is not True
        or efficiency.get("append_only_no_overwrite") is not True
        or smoke.get("strict_runtime_error_observed") is not strict_error_observed
        or not isinstance(smoke_occupancy, dict)
        or efficiency_occupancy != smoke_occupancy
        or smoke_occupancy.get("physical_gpu") != smoke.get("physical_gpu_argument")
        or smoke_occupancy.get("compute_processes") != "EMPTY"
        or smoke_occupancy.get("checked_by") != "leakage_72/run_cuda_smoke.sh"
        or not isinstance(smoke_occupancy.get("snapshot"), str)
        or not smoke_occupancy["snapshot"].strip()
    ):
        raise BudgetEvidenceError("synthetic CUDA audit semantics differ")
    for row in strict:
        if row.get("policy") != "deterministic_strict":
            raise BudgetEvidenceError("strict deterministic CUDA probe is unbound")
        if row.get("status") == "PASS":
            if (
                row.get("pretrained") is not False
                or row.get("optimizer_created") is not False
                or row.get("optimizer_update_performed") is not False
                or type(row.get("gradient_tensor_count")) is not int
                or row["gradient_tensor_count"] <= 0
            ):
                raise BudgetEvidenceError("strict deterministic CUDA PASS row differs")
        elif row.get("status") == "RUNTIME_ERROR":
            if (
                row.get("deterministic_runtime_error") is not True
                or not isinstance(row.get("message"), str)
                or not row["message"].strip()
            ):
                raise BudgetEvidenceError("strict deterministic CUDA error row differs")
        else:
            raise BudgetEvidenceError("strict deterministic CUDA probe status differs")
    for row in reviewed:
        loss = row.get("loss")
        if (
            row.get("policy") != "deterministic_warn_only"
            or row.get("status") != "PASS"
            or row.get("pretrained") is not False
            or row.get("optimizer_created") is not False
            or row.get("optimizer_update_performed") is not False
            or type(row.get("gradient_tensor_count")) is not int
            or row["gradient_tensor_count"] <= 0
            or not isinstance(loss, (int, float))
            or not math.isfinite(float(loss))
            or row.get("output_shape") != [1, 3, 64, 64]
        ):
            raise BudgetEvidenceError("warn-only CUDA forward/loss/backward audit failed")

    protocol = efficiency.get("protocol")
    results = efficiency.get("results")
    approved_efficiency = common_config["evaluation"]["efficiency"]
    if (
        efficiency.get("schema_version") != "1.0"
        or efficiency.get("audit") != "leakage_72_synthetic_cuda_efficiency_profile"
        or efficiency.get("scientific_decision_sha256")
        != scientific_decision_sha256
        or efficiency.get("common_config_canonical_sha256") != common_config_sha256
        or _runtime_signature(efficiency) != _runtime_signature(smoke)
        or not isinstance(protocol, dict)
        or protocol.get("synthetic_only") is not True
        or protocol.get("corpus_access") is not False
        or protocol.get("pretrained") is not False
        or protocol.get("optimizer_created") is not False
        or protocol.get("optimizer_update_performed") is not False
        or protocol.get("precision") != "bfloat16"
        or protocol.get("batch_size") != 1
        or protocol.get("batch_size") != approved_efficiency["inference_batch_size"]
        or type(protocol.get("warmup_iterations")) is not int
        or protocol["warmup_iterations"] <= 0
        or protocol.get("warmup_iterations") != approved_efficiency["warmup_iterations"]
        or type(protocol.get("measured_iterations")) is not int
        or protocol["measured_iterations"] <= 0
        or protocol.get("measured_iterations") != approved_efficiency["measured_iterations"]
        or not isinstance(protocol.get("timing_and_synchronization_rule"), str)
        or not isinstance(results, list)
        or [row.get("input_mode") for row in results] != expected_modes
    ):
        raise BudgetEvidenceError("synthetic CUDA efficiency protocol differs")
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
    for row in results:
        if row.get("flop_convention") != "FLOPs=2*MACs":
            raise BudgetEvidenceError("efficiency FLOP convention differs")
        for field in numeric_fields:
            value = row.get(field)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
                raise BudgetEvidenceError(f"invalid efficiency field: {field}")
        if not math.isclose(
            float(row["flops_per_sample"]),
            2.0 * float(row["macs_per_sample"]),
            rel_tol=1e-12,
            abs_tol=0.0,
        ):
            raise BudgetEvidenceError("efficiency FLOPs/MACs relationship differs")
    return {
        "status": "PASS",
        "cuda_smoke": smoke_record,
        "efficiency_profile": efficiency_record,
        "input_modes": expected_modes,
        "gate_transaction_id": transaction_id,
        "occupancy_check": smoke_occupancy,
        "joint_publication_after_both_pass": True,
        "append_only_no_overwrite": True,
        "runtime_signature_sha256": canonical_json_sha256(_runtime_signature(smoke)),
        "optimizer_update_performed": False,
        "corpus_access": False,
    }


def _verify_scientific_decision(
    project_root: Path,
    freeze: Mapping[str, Any],
    common_config: Mapping[str, Any],
    optimizer_updates: int,
) -> dict[str, Any]:
    record, file_record = _bound_json_artifact(
        project_root, freeze.get("scientific_decision"), SCIENTIFIC_DECISION
    )
    evaluation = common_config["evaluation"]
    training = common_config.get("training")
    loss = common_config.get("loss")
    if not isinstance(training, Mapping) or not isinstance(loss, Mapping):
        raise BudgetEvidenceError("common training/loss recipe is absent")
    if (
        record.get("schema_version") != "1.0"
        or record.get("record_id") != "LEAKAGE72-SCIENTIFIC-DECISION"
        or record.get("decision_status") != "APPROVED"
        or record.get("approved_by_user") is not True
        or record.get("matrix_id") != freeze.get("matrix_id")
        or record.get("optimizer_updates") != optimizer_updates
        or type(record.get("scheduler_horizon_updates")) is not int
        or record["scheduler_horizon_updates"] <= 0
        or record.get("scheduler_horizon_updates")
        != training.get("scheduler_horizon_updates")
        or not isinstance(record.get("class_weight_policy"), str)
        or record.get("class_weight_policy") != loss.get("class_weight_policy")
        or record.get("class_weights") != loss.get("class_weights")
        or record.get("evaluation_contract") != evaluation
        or record.get("sesoi") != FROZEN_SESOI_DECISION
    ):
        raise BudgetEvidenceError("scientific decision does not bind the approved recipe")
    return {
        "status": "PASS",
        "record": file_record,
        "matrix_id": record["matrix_id"],
        "optimizer_updates": optimizer_updates,
        "scheduler_horizon_updates": record["scheduler_horizon_updates"],
        "class_weight_policy": record["class_weight_policy"],
        "sesoi_result_independent": True,
        "sesoi_rule": FROZEN_SESOI_DECISION["rule"],
    }


def verify_confirmatory_freeze(
    project_root: Path,
    *,
    optimizer_updates: int,
    common_config: Mapping[str, Any],
    budget_evidence: Mapping[str, Any],
    decision_path: Path = CONFIRMATORY_FREEZE,
) -> dict[str, Any]:
    """Require an explicit approved Gate-G record and recoverable source freeze."""

    path = project_root.resolve() / decision_path
    decision_record = _file_record(path)
    decision = _json_object(path)
    from .run_identity import planned_identities

    identity_manifest = [identity.as_dict() for identity in planned_identities()]
    identity_manifest_sha256 = canonical_json_sha256(identity_manifest)
    evaluation = common_config.get("evaluation")
    _validate_evaluation_contract(evaluation)
    scientific_decision = _verify_scientific_decision(
        project_root, decision, common_config, optimizer_updates
    )
    cuda_evidence = _verify_cuda_evidence(
        project_root,
        decision,
        common_config,
        scientific_decision["record"]["sha256"],
    )
    required_true = (
        "development_review_complete",
        "recipe_frozen",
        "sesoi_frozen_result_independent",
        "matrix_and_analysis_frozen",
        "execution_and_review_order_frozen",
        "full_run_approved_by_user",
    )
    checks = decision.get("gate_g_checks")
    prohibitions = decision.get("prohibitions")
    if (
        decision.get("schema_version") != "1.0"
        or decision.get("record_id") != "LEAKAGE72-CONFIRMATORY-FREEZE"
        or decision.get("decision_status") != "APPROVED"
        or decision.get("gate_g_status") != "PASS"
        or decision.get("matrix_id") not in MATRIX_IDS
        or decision.get("planned_run_count") != 72
        or decision.get("identity_manifest_sha256") != identity_manifest_sha256
        or decision.get("optimizer_updates") != optimizer_updates
        or decision.get("common_config_canonical_sha256")
        != canonical_json_sha256(dict(common_config))
        or decision.get("evaluation_contract") != evaluation
        or not isinstance(checks, dict)
        or any(checks.get(key) is not True for key in required_true)
        or prohibitions != {"resume": False, "warm_start": False}
    ):
        raise BudgetEvidenceError("Gate G/full-run decision is absent or not APPROVED")
    if decision.get("matrix_id") != IMPLEMENTED_RUNNER_MATRIX_ID:
        raise BudgetEvidenceError(
            "approved matrix is not implemented by this 72-run runner; expansion is required"
        )
    budget_digest = budget_evidence.get("evidence_canonical_sha256")
    if decision.get("budget_evidence_canonical_sha256") != budget_digest:
        raise BudgetEvidenceError("Gate G decision does not bind current budget evidence")
    review_binding = decision.get("development_review")
    actual_review = budget_evidence.get("development_review")
    if (
        not isinstance(review_binding, dict)
        or not isinstance(actual_review, Mapping)
        or review_binding.get("path") != DEVELOPMENT_REVIEW.as_posix()
        or review_binding.get("sha256") != actual_review.get("sha256")
    ):
        raise BudgetEvidenceError("Gate G decision does not bind the reviewed development record")
    fresh = decision.get("fresh_upstream_semantic_verification")
    suite = budget_evidence.get("semantic_suite_verification")
    suite_marker = suite.get("suite_marker") if isinstance(suite, Mapping) else None
    if (
        not isinstance(fresh, dict)
        or fresh.get("status") != "SEMANTICALLY_VERIFIED_DEVELOPMENT_REVIEW"
        or fresh.get("review_sha256") != actual_review.get("sha256")
        or not isinstance(suite_marker, Mapping)
        or fresh.get("suite_marker_sha256") != suite_marker.get("sha256")
        or fresh.get("paper_performance_eligible") is not False
    ):
        raise BudgetEvidenceError("Gate G lacks fresh upstream semantic verification binding")

    from .provenance import project_source_hashes

    source_hashes = project_source_hashes(project_root)
    source_identity = canonical_json_sha256(source_hashes)
    source_freeze = decision.get("source_freeze")
    if (
        not isinstance(source_freeze, dict)
        or source_freeze.get("status") != "FROZEN"
        or source_freeze.get("source_identity_sha256") != source_identity
    ):
        raise BudgetEvidenceError("current leakage_72 source is not bound to the freeze record")
    method = source_freeze.get("method")
    if method == "git_commit":
        commit = source_freeze.get("git_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise BudgetEvidenceError("invalid source-freeze git commit")
        if _git_value(project_root, "rev-parse", "HEAD") != commit:
            raise BudgetEvidenceError("current HEAD differs from approved source freeze")
        for relative, current_sha256 in source_hashes.items():
            if _git_blob_sha256(project_root, commit, relative) != current_sha256:
                raise BudgetEvidenceError(
                    f"working-tree source differs from approved commit: {relative}"
                )
    elif method == "immutable_snapshot":
        manifest_path = source_freeze.get("snapshot_manifest_path")
        archive_path = source_freeze.get("snapshot_archive_path")
        if (
            not isinstance(manifest_path, str)
            or Path(manifest_path).is_absolute()
            or not isinstance(archive_path, str)
            or Path(archive_path).is_absolute()
            or source_freeze.get("archive_format") != "tar"
        ):
            raise BudgetEvidenceError("invalid recoverable source snapshot paths/format")
        manifest_file = project_root.resolve() / manifest_path
        archive_file = project_root.resolve() / archive_path
        manifest_record = _file_record(manifest_file)
        archive_record = _file_record(archive_file)
        if (
            manifest_record["sha256"] != source_freeze.get("snapshot_manifest_sha256")
            or archive_record["sha256"] != source_freeze.get("snapshot_archive_sha256")
        ):
            raise BudgetEvidenceError("recoverable source snapshot has drifted")
        manifest = _json_object(manifest_file)
        if (
            manifest.get("schema_version") != "1.0"
            or manifest.get("source_files_sha256") != source_hashes
            or manifest.get("source_identity_sha256") != source_identity
            or manifest.get("archive_path") != archive_path
            or manifest.get("archive_sha256") != archive_record["sha256"]
        ):
            raise BudgetEvidenceError("source snapshot manifest does not bind current source")
        try:
            with tarfile.open(archive_file, mode="r:*") as archive:
                member_list = archive.getmembers()
                members = {member.name: member for member in member_list}
                if len(members) != len(member_list) or any(
                    Path(member.name).is_absolute() or ".." in Path(member.name).parts
                    for member in member_list
                ):
                    raise BudgetEvidenceError("source snapshot archive inventory is unsafe")
                if set(members) != set(source_hashes):
                    raise BudgetEvidenceError(
                        "source snapshot archive inventory differs from current source"
                    )
                for relative, expected_sha256 in source_hashes.items():
                    member = members.get(relative)
                    if member is None or not member.isfile() or member.issym() or member.islnk():
                        raise BudgetEvidenceError(
                            f"source snapshot archive lacks regular file: {relative}"
                        )
                    handle = archive.extractfile(member)
                    if handle is None:
                        raise BudgetEvidenceError(
                            f"cannot read source snapshot member: {relative}"
                        )
                    digest = hashlib.sha256()
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                    if digest.hexdigest() != expected_sha256:
                        raise BudgetEvidenceError(
                            f"source snapshot member differs: {relative}"
                        )
        except (OSError, tarfile.TarError) as error:
            raise BudgetEvidenceError("cannot verify recoverable source archive") from error
    else:
        raise BudgetEvidenceError("source freeze must use git_commit or immutable_snapshot")
    return {
        "status": "PASS",
        "decision": decision_record,
        "matrix_id": decision["matrix_id"],
        "identity_manifest_sha256": identity_manifest_sha256,
        "optimizer_updates": optimizer_updates,
        "source_identity_sha256": source_identity,
        "source_freeze_method": method,
        "full_run_approved_by_user": True,
        "cuda_evidence": cuda_evidence,
        "scientific_decision": scientific_decision,
    }


__all__ = [
    "BudgetEvidenceError",
    "CONFIRMATORY_FREEZE",
    "DEVELOPMENT_REVIEW",
    "EXPECTED_SUITE_MARKER_SHA256",
    "FROZEN_SESOI_DECISION",
    "LOCAL_BUDGET_INPUTS",
    "MEMBER_MARKERS",
    "SUITE_MARKERS",
    "capture_budget_evidence",
    "verify_confirmatory_freeze",
    "verify_development_suite_marker",
]
