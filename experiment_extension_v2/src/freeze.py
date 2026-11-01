"""Create and verify the isolated extension source/Gate freeze.

No function in this module enumerates or reads ``leakage_72/runs``, logs,
checkpoints, aggregates, or performance outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import re
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from leakage_72.src.io_utils import canonical_json_sha256, sha256_file, utc_now

from .common import COMMON_PATH, CORE_ROOT, PROJECT_ROOT, load_core_common
from .configuration import discover_config_paths, validate_config_catalog
from .identity import (
    SUITE_NAMESPACE,
    expected_selector_definitions,
    planned_extension_identities,
    source_only_minimal72_identity_tuples,
)
from .launch_manifest import verify_launch_manifest
from .models import PINNED_SEGFORMER_CHECKPOINT_SHA256
from .provenance import project_source_hashes, source_inventory


EVIDENCE_ROOT = CORE_ROOT / "evidence"
DECISION_ROOT = CORE_ROOT / "decisions"
SOURCE_ARCHIVE = EVIDENCE_ROOT / "source_snapshot_v2.tar"
SOURCE_MANIFEST = EVIDENCE_ROOT / "source_snapshot_manifest.json"
CPU_EVIDENCE = EVIDENCE_ROOT / "cpu_contract_smoke.json"
CUDA_EVIDENCE = EVIDENCE_ROOT / "cuda_contract_and_efficiency.json"
PYTEST_EVIDENCE = EVIDENCE_ROOT / "pytest_junit.xml"
FREEZE_RECORD = DECISION_ROOT / "core222_extension_v2_freeze.json"


class FreezeError(RuntimeError):
    pass


APPROVAL_BASIS = (
    "2026-08-24 user explicitly approved an independent Core222 extension v2 "
    "after the v1 implementation failure; v1 checkpoints are not reused"
)
SOURCE_SCOPE = (
    "core222_extension_v2 executable/scientific contracts plus upstream-binding "
    "and explicitly imported leakage_72 source/contracts; mutable operator commands "
    "and live governance documents are excluded"
)
EXPECTED_CONDA_PREFIX = "/home/choi/anaconda3/envs/nia"
EXPECTED_CONDA_PYTHON = (
    Path(EXPECTED_CONDA_PREFIX) / "bin/python"
).resolve().as_posix()


def _scientific_closure() -> dict[str, Any]:
    return {
        "suite_namespace": SUITE_NAMESPACE,
        "matrix": "protected minimal72 source inventory plus isolated extension150",
        "scientific_matrix_changed_from_v1": False,
        "v1_checkpoint_resume_warm_start_or_output_mixing": False,
        "fresh_v2_extension_runs_required": 150,
        "second_family": "segformer_mit_b3",
        "second_family_interpretation": (
            "architecture_pretraining_bundle_not_pure_architecture_effect"
        ),
        "p2s_conditions": [
            "deeplabv3_resnet50:rgb",
            "segformer_mit_b3:rgb",
        ],
        "p0_references": [
            "deeplabv3_resnet50:rgb",
            "segformer_mit_b3:rgb",
        ],
        "p0_thresholded_frame_endpoint_analysis_eligible": False,
        "SESOI": "none_no_equivalence_claim",
    }


def _operations() -> dict[str, Any]:
    return {
        "gate_preparation_scientific_training_performed": False,
        "synthetic_cuda_optimizer_step_required": True,
        "corpus_inference_performed": False,
        "minimal72_results_modified_deleted_aggregated_or_viewed": False,
        "gpu_assignment_order_concurrency": "user_managed_for_future_training",
        "operator_commands_scientific_source": False,
    }


def _json_object(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FreezeError(f"freeze artifact is missing or unsafe: {path}")

    def reject_constant(value: str) -> None:
        raise FreezeError(f"non-finite JSON constant in {path}: {value}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in pairs:
            if key in output:
                raise FreezeError(f"duplicate JSON key in {path}: {key!r}")
            output[key] = value
        return output

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise FreezeError(f"cannot read freeze artifact {path}: {error}") from error
    if type(value) is not dict:
        raise FreezeError(f"freeze artifact must be one object: {path}")
    return value


def _write_json_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as error:
        raise FileExistsError(f"freeze artifact is append-only: {path}") from error
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _require_exact_keys(
    value: object, expected: set[str], label: str
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != expected:
        raise FreezeError(f"{label} schema changed")
    return value


def _require_sha256(value: object, label: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise FreezeError(f"invalid SHA-256 for {label}")
    return value


def _require_positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise FreezeError(f"{label} must be a positive integer")
    return value


def _require_positive_finite(value: object, label: str) -> float:
    if type(value) not in (int, float) or isinstance(value, bool):
        raise FreezeError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise FreezeError(f"{label} must be finite and positive")
    return number


def _require_nonempty_text(value: object, label: str) -> str:
    if type(value) is not str or not value:
        raise FreezeError(f"{label} must be non-empty text")
    return value


def _safe_relative_path(value: object, label: str) -> str:
    if type(value) is not str or not value:
        raise FreezeError(f"invalid path for {label}")
    pure = PurePosixPath(value)
    if pure.is_absolute() or ".." in pure.parts or pure.as_posix() != value:
        raise FreezeError(f"unsafe path for {label}: {value!r}")
    candidate = PROJECT_ROOT / value
    try:
        candidate.resolve().relative_to(PROJECT_ROOT.resolve())
    except (OSError, ValueError) as error:
        raise FreezeError(f"path escapes project for {label}: {value!r}") from error
    return value


def _bound_file(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FreezeError(f"bound file is missing or unsafe: {path}")
    try:
        relative = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError as error:
        raise FreezeError(f"bound file is outside project: {path}") from error
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if path.is_symlink() or not path.is_file() or any(
        getattr(before, field) != getattr(after, field) for field in stable_fields
    ):
        raise FreezeError(f"bound file changed while hashing: {path}")
    return {
        "path": relative,
        "size_bytes": after.st_size,
        "sha256": digest,
    }


def identity_inventory() -> dict[str, Any]:
    extension = planned_extension_identities()
    extension_tuples = {row.full_tuple for row in extension}
    protected = source_only_minimal72_identity_tuples()
    overlap = extension_tuples & protected
    if (
        len(extension) != 150
        or len(protected) != 72
        or overlap
        or len(extension_tuples | protected) != 222
    ):
        raise FreezeError("source-only Core222 identity composition failed")
    rows = [row.as_dict() for row in extension]
    scientific_rows = [row.as_scientific_dict() for row in extension]
    scientific_sha256 = canonical_json_sha256(scientific_rows)
    if scientific_sha256 != (
        "9a30c741c75964e36d2e4b079be37c6815137dc91906ce7f8327be44bbd38d4f"
    ):
        raise FreezeError("v2 scientific identity coordinates differ from v1 design")
    suite_ids = {row.suite_id for row in extension}
    if len(suite_ids) != 150 or any(
        not suite_id.startswith("c222xv2-") for suite_id in suite_ids
    ):
        raise FreezeError("v2 execution suite ids are not independently namespaced")
    by_block: dict[str, int] = {}
    for identity in extension:
        by_block[identity.block] = by_block.get(identity.block, 0) + 1
    return {
        "suite_namespace": SUITE_NAMESPACE,
        "extension_count": len(extension),
        "protected_minimal72_source_inventory_count": len(protected),
        "core_total": len(extension_tuples | protected),
        "cross_suite_overlap": 0,
        "extension_by_block": dict(sorted(by_block.items())),
        "scientific_identity_sha256": scientific_sha256,
        "execution_identity_sha256": canonical_json_sha256(rows),
        "protected_identity_basis": "source_declaration_only_no_result_tree_access",
    }


def selector_inventory() -> dict[str, Any]:
    paths = discover_config_paths(CORE_ROOT / "configs")
    configs = validate_config_catalog(paths)
    rows = []
    for config in configs:
        assert config.source_path is not None
        path = config.source_path
        rows.append(
            {
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "selector": config.as_selector(),
            }
        )
    rows.sort(key=lambda row: row["path"])
    semantic_sha256 = canonical_json_sha256(
        [definition.as_selector() for definition in expected_selector_definitions()]
    )
    if semantic_sha256 != (
        "6b65c4d274f5015c03a5221c156712165c7cf62a1c25a210dcafddbfe55f8535"
    ):
        raise FreezeError("selector semantics differ from the approved Core222 design")
    return {
        "selector_count": len(rows),
        "catalog_sha256": canonical_json_sha256(rows),
        "semantic_sha256": semantic_sha256,
        "selectors": rows,
    }


def create_source_snapshot() -> dict[str, Any]:
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    current_hashes = project_source_hashes()
    members = []
    for path in source_inventory():
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        members.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": current_hashes[relative],
            }
        )
    members.sort(key=lambda row: row["path"])
    manifest_payload = {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "source_scope": SOURCE_SCOPE,
        "protected_result_paths_enumerated_or_read": False,
        "members": members,
        "members_canonical_sha256": canonical_json_sha256(members),
    }
    if SOURCE_ARCHIVE.exists() or SOURCE_MANIFEST.exists():
        raise FileExistsError("source snapshot is append-only and already exists")
    with SOURCE_ARCHIVE.open("xb") as raw:
        with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for row in members:
                path = PROJECT_ROOT / row["path"]
                payload = path.read_bytes()
                info = tarfile.TarInfo(row["path"])
                info.size = len(payload)
                info.mode = 0o644
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                archive.addfile(info, io.BytesIO(payload))
    try:
        _write_json_exclusive(SOURCE_MANIFEST, manifest_payload)
    except BaseException:
        SOURCE_ARCHIVE.unlink(missing_ok=True)
        raise
    return verify_source_snapshot()


def verify_source_snapshot() -> dict[str, Any]:
    if SOURCE_ARCHIVE.is_symlink() or not SOURCE_ARCHIVE.is_file():
        raise FreezeError("source archive is missing or unsafe")
    if SOURCE_MANIFEST.is_symlink() or not SOURCE_MANIFEST.is_file():
        raise FreezeError("source manifest is missing or unsafe")
    initial_archive_record = _bound_file(SOURCE_ARCHIVE)
    initial_manifest_record = _bound_file(SOURCE_MANIFEST)
    manifest = _require_exact_keys(
        _json_object(SOURCE_MANIFEST),
        {
            "schema_version",
            "created_at",
            "source_scope",
            "protected_result_paths_enumerated_or_read",
            "members",
            "members_canonical_sha256",
        },
        "source manifest",
    )
    if (
        manifest["schema_version"] != "1.0"
        or type(manifest["created_at"]) is not str
        or not manifest["created_at"]
        or manifest["source_scope"] != SOURCE_SCOPE
        or manifest["protected_result_paths_enumerated_or_read"] is not False
    ):
        raise FreezeError("source manifest protection assertion changed")
    members = manifest.get("members")
    if (
        type(members) is not list
        or not members
        or manifest.get("members_canonical_sha256")
        != canonical_json_sha256(members)
    ):
        raise FreezeError("source manifest member digest changed")
    expected: dict[str, dict[str, Any]] = {}
    for index, raw_row in enumerate(members):
        row = _require_exact_keys(
            raw_row,
            {"path", "size_bytes", "sha256"},
            f"source manifest member {index}",
        )
        relative = _safe_relative_path(row["path"], f"source member {index}")
        if relative in expected:
            raise FreezeError(f"duplicate source manifest member: {relative}")
        if type(row["size_bytes"]) is not int or row["size_bytes"] < 0:
            raise FreezeError(f"invalid source member size: {relative}")
        _require_sha256(row["sha256"], f"source member {relative}")
        expected[relative] = row
    current = project_source_hashes()
    if set(expected) != set(current):
        raise FreezeError("current source inventory differs from frozen snapshot")
    for relative, row in expected.items():
        path = PROJECT_ROOT / relative
        if path.is_symlink() or not path.is_file():
            raise FreezeError(f"current source became unsafe: {relative}")
        if (
            path.stat().st_size != row["size_bytes"]
            or current[relative] != row["sha256"]
        ):
            raise FreezeError(f"current source drift: {relative}")
    with tarfile.open(SOURCE_ARCHIVE, mode="r") as archive:
        archive_members = archive.getmembers()
        names = [member.name for member in archive_members]
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise FreezeError("source archive member set changed")
        for member in archive_members:
            name = _safe_relative_path(member.name, "source archive member")
            if not member.isfile() or member.issym() or member.islnk():
                raise FreezeError(f"source archive member is not regular: {name}")
            extracted = archive.extractfile(member)
            if extracted is None:
                raise FreezeError(f"source archive member is not regular: {name}")
            payload = extracted.read()
            observed = hashlib.sha256(payload).hexdigest()
            if len(payload) != expected[name]["size_bytes"] or observed != expected[name]["sha256"]:
                raise FreezeError(f"source archive content drift: {name}")
    archive_record = _bound_file(SOURCE_ARCHIVE)
    manifest_record = _bound_file(SOURCE_MANIFEST)
    if (
        archive_record != initial_archive_record
        or manifest_record != initial_manifest_record
    ):
        raise FreezeError("source snapshot changed during verification")
    return {
        "archive_path": archive_record["path"],
        "archive_size_bytes": archive_record["size_bytes"],
        "archive_sha256": archive_record["sha256"],
        "manifest_path": manifest_record["path"],
        "manifest_size_bytes": manifest_record["size_bytes"],
        "manifest_sha256": manifest_record["sha256"],
        "member_count": len(expected),
        "members_canonical_sha256": manifest["members_canonical_sha256"],
    }


def _validate_no_training_boundary(
    value: Mapping[str, Any], expected_kind: str
) -> None:
    cuda_optimizer_probe = expected_kind == "cuda_contract_and_efficiency"
    if (
        value.get("schema_version") != ("2.0" if cuda_optimizer_probe else "1.0")
        or value.get("status") != "PASS"
        or value.get("evidence_kind") != expected_kind
        or type(value.get("created_at")) is not str
        or not value.get("created_at")
        or value.get("source_files_canonical_sha256")
        != canonical_json_sha256(project_source_hashes())
        or value.get("synthetic_inputs_only") is not True
        or value.get("training_performed") is not False
        or value.get("optimizer_created") is not cuda_optimizer_probe
        or value.get("optimizer_step_performed") is not cuda_optimizer_probe
        or value.get("corpus_inference_performed") is not False
        or value.get("image_decode_performed") is not False
        or value.get("protected_minimal72_results_accessed") is not False
    ):
        raise FreezeError(f"invalid no-training boundary in {expected_kind} evidence")


def _validate_runtime_versions(value: object, *, cuda: bool) -> dict[str, Any]:
    common = {
        "python",
        "torch",
        "torchvision",
        "transformers",
        "conda_default_env",
        "conda_prefix",
        "python_executable",
    }
    expected = common | (
        {
            "torch_build_cuda",
            "cudnn",
            "physical_gpu_argument",
            "cuda_visible_devices",
            "logical_device",
            "logical_device_count",
            "gpu_name",
            "gpu_total_memory_bytes",
            "bf16_supported",
            "autocast_dtype",
            "deterministic_algorithms",
            "deterministic_warn_only",
        }
        if cuda
        else {"device"}
    )
    runtime = _require_exact_keys(value, expected, "evidence runtime")
    for key in ("python", "torch", "torchvision", "transformers"):
        _require_nonempty_text(runtime[key], f"runtime {key}")
    if (
        runtime["conda_default_env"] != "nia"
        or runtime["conda_prefix"] != EXPECTED_CONDA_PREFIX
        or runtime["python_executable"] != EXPECTED_CONDA_PYTHON
    ):
        raise FreezeError("evidence did not use the canonical nia Python environment")
    if not cuda:
        if runtime["device"] != "cpu":
            raise FreezeError("CPU evidence runtime device changed")
        return runtime
    physical = runtime["physical_gpu_argument"]
    if type(physical) is not int or physical not in (0, 1, 2, 3):
        raise FreezeError("invalid CUDA evidence physical GPU")
    if (
        runtime["cuda_visible_devices"] != str(physical)
        or runtime["logical_device"] != "cuda:0"
        or runtime["logical_device_count"] != 1
        or runtime["bf16_supported"] is not True
        or runtime["autocast_dtype"] != "torch.bfloat16"
        or runtime["deterministic_algorithms"] is not True
        or runtime["deterministic_warn_only"] is not True
    ):
        raise FreezeError("CUDA runtime isolation/BF16/determinism contract changed")
    _require_nonempty_text(runtime["torch_build_cuda"], "CUDA build version")
    _require_positive_int(runtime["cudnn"], "cuDNN version")
    _require_nonempty_text(runtime["gpu_name"], "GPU name")
    _require_positive_int(runtime["gpu_total_memory_bytes"], "GPU memory")
    return runtime


def _verify_current_runtime_versions() -> dict[str, str]:
    import torch
    import torchvision
    import transformers

    current = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "transformers": str(transformers.__version__),
    }
    for path, label in ((CPU_EVIDENCE, "CPU"), (CUDA_EVIDENCE, "CUDA")):
        runtime = _json_object(path).get("runtime")
        if not isinstance(runtime, Mapping):
            raise FreezeError(f"{label} evidence runtime is missing")
        observed = {key: runtime.get(key) for key in current}
        if observed != current:
            raise FreezeError(
                f"current Python/model-library versions differ from {label} evidence"
            )
    return current


def _validate_cpu_evidence(value: dict[str, Any]) -> None:
    _require_exact_keys(
        value,
        {
            "schema_version",
            "evidence_kind",
            "status",
            "created_at",
            "runtime",
            "matrix",
            "split_consumer_contract",
            "frozen_assets",
            "manifest_audit_sha256",
            "materialized_branch_samples",
            "models",
            "segformer_common_rgb_initialization_equal_across_modes",
            "production_segformer_source_classifier_discarded",
            "production_segformer_initialization",
            "source_files_canonical_sha256",
            "synthetic_inputs_only",
            "training_performed",
            "optimizer_created",
            "optimizer_step_performed",
            "corpus_inference_performed",
            "image_decode_performed",
            "protected_minimal72_results_accessed",
        },
        "CPU evidence",
    )
    _validate_no_training_boundary(value, "cpu_contract_smoke")
    _validate_runtime_versions(value["runtime"], cuda=False)
    if value["matrix"] != {"selectors": 50, "identities": 150}:
        raise FreezeError("CPU evidence matrix changed")
    split_contract = _require_exact_keys(
        value["split_consumer_contract"],
        {
            "schema_version",
            "consumer",
            "identities_validated",
            "required_evaluation_roles",
            "required_denominator_fields",
            "rows_canonical_sha256",
            "support_fingerprint_sha256",
            "all_pass",
            "validated_before_attempt_claim",
        },
        "CPU split-consumer contract",
    )
    if (
        split_contract["schema_version"] != "2.0"
        or split_contract["consumer"] != "leakage_72.src.training.run_training"
        or split_contract["identities_validated"] != 150
        or split_contract["required_evaluation_roles"]
        != ["validation_monitor", "test"]
        or split_contract["required_denominator_fields"]
        != ["reference_positive_work_groups", "zero_positive_work_groups"]
        or split_contract["all_pass"] is not True
        or split_contract["validated_before_attempt_claim"] is not True
    ):
        raise FreezeError("CPU split-consumer contract coverage changed")
    _require_sha256(
        split_contract["rows_canonical_sha256"], "CPU split-contract rows"
    )
    if split_contract["support_fingerprint_sha256"] != (
        "c81fb686be37d3a2dd8d53f49a263b439157d1750d26df1945cf3d3597f4b9af"
    ):
        raise FreezeError("CPU support fingerprint differs from the approved design")
    frozen = _require_exact_keys(
        value["frozen_assets"],
        {
            "direct_assets_verified",
            "extension_pretrained_assets_verified",
            "extension_pretrained_spec_sha256",
        },
        "CPU frozen-assets evidence",
    )
    if (
        frozen["direct_assets_verified"] != 24
        or frozen["extension_pretrained_assets_verified"] != 2
        or frozen["extension_pretrained_spec_sha256"]
        != sha256_file(CORE_ROOT / "pretrained_assets.json")
    ):
        raise FreezeError("CPU evidence asset verification changed")
    _require_sha256(value["manifest_audit_sha256"], "CPU manifest audit")

    expected_branches = {
        "p1t_matched",
        "p1t_natural",
        "p2_second_family",
        "p2s",
        "p0",
    }
    branches = _require_exact_keys(
        value["materialized_branch_samples"],
        expected_branches,
        "CPU materialized branch samples",
    )
    for branch, raw_row in branches.items():
        row = _require_exact_keys(
            raw_row,
            {"train", "validation_monitor", "test", "lineage_sha256"},
            f"CPU branch sample {branch}",
        )
        for key in ("train", "validation_monitor", "test"):
            _require_positive_int(row[key], f"{branch} {key} rows")
        _require_sha256(row["lineage_sha256"], f"{branch} lineage")

    rows = value["models"]
    expected_models = (
        ("deeplabv3_resnet50", "rgb"),
        ("segformer_mit_b3", "rgb"),
        ("segformer_mit_b3", "rgb_meta5"),
        ("segformer_mit_b3", "rgb_global_ir"),
    )
    if type(rows) is not list or len(rows) != len(expected_models):
        raise FreezeError("CPU model smoke inventory changed")
    segformer_hashes: set[str] = set()
    for raw_row, expected_identity in zip(rows, expected_models):
        row = _require_exact_keys(
            raw_row,
            {
                "model_family",
                "input_mode",
                "model_mode",
                "rgb_input_shape",
                "target_shape",
                "logit_shape",
                "output_dtype",
                "loss",
                "finite_gradient_tensors",
                "total_parameters",
                "common_rgb_initialization_sha256",
                "model_state_tensor_versions_unchanged",
                "synthetic_input_only",
                "optimizer_created",
                "optimizer_step_performed",
            },
            "CPU model smoke row",
        )
        if (
            (row["model_family"], row["input_mode"]) != expected_identity
            or row["model_mode"] != "eval_backward_contract_only"
            or row["rgb_input_shape"] != [1, 3, 64, 64]
            or row["target_shape"] != [1, 64, 64]
            or row["logit_shape"] != [1, 3, 64, 64]
            or row["output_dtype"] != "torch.float32"
            or row["model_state_tensor_versions_unchanged"] is not True
            or row["synthetic_input_only"] is not True
            or row["optimizer_created"] is not False
            or row["optimizer_step_performed"] is not False
        ):
            raise FreezeError("CPU model shape/state/no-optimizer contract changed")
        _require_positive_finite(row["loss"], "CPU synthetic loss")
        _require_positive_int(row["finite_gradient_tensors"], "CPU gradients")
        _require_positive_int(row["total_parameters"], "CPU parameters")
        common_hash = _require_sha256(
            row["common_rgb_initialization_sha256"], "CPU common RGB state"
        )
        if row["model_family"] == "segformer_mit_b3":
            segformer_hashes.add(common_hash)
    if (
        len(segformer_hashes) != 1
        or value["segformer_common_rgb_initialization_equal_across_modes"] is not True
    ):
        raise FreezeError("CPU SegFormer common initialization evidence changed")

    initialization = _require_exact_keys(
        value["production_segformer_initialization"],
        {
            "kind",
            "sha256",
            "offline_load",
            "network_download_allowed",
            "source_classifier_classes",
            "fresh_classifier_classes",
        },
        "production SegFormer initialization evidence",
    )
    if (
        value["production_segformer_source_classifier_discarded"] is not True
        or initialization["kind"]
        != "nvidia_segformer_mit_b3_ade20k_local_hash_verified"
        or initialization["sha256"] != PINNED_SEGFORMER_CHECKPOINT_SHA256
        or initialization["offline_load"] is not True
        or initialization["network_download_allowed"] is not False
        or initialization["source_classifier_classes"] != 150
        or initialization["fresh_classifier_classes"] != 3
    ):
        raise FreezeError("production SegFormer offline initialization evidence changed")


def _validate_cuda_backward_rows(value: object) -> None:
    expected_rows = (
        ("deeplabv3_resnet50", "rgb", 1),
        ("segformer_mit_b3", "rgb", 1),
        ("segformer_mit_b3", "rgb_meta5", 1),
        ("segformer_mit_b3", "rgb_global_ir", 1),
        ("segformer_mit_b3", "rgb_global_ir", 16),
    )
    if type(value) is not list or len(value) != len(expected_rows):
        raise FreezeError("CUDA full-resolution backward inventory changed")
    segformer_hashes: set[str] = set()
    for raw_row, (family, mode, batch) in zip(value, expected_rows):
        row = _require_exact_keys(
            raw_row,
            {
                "model_family",
                "input_mode",
                "model_mode",
                "batch_size",
                "geometry",
                "rgb_input_shape",
                "target_shape",
                "output_shape",
                "input_dtype",
                "output_dtype",
                "autocast_dtype",
                "loss",
                "loss_dtype",
                "gradient_tensors",
                "peak_memory_bytes",
                "total_parameters",
                "common_rgb_initialization_sha256",
                "model_state_tensor_versions_unchanged",
                "synthetic_input_only",
                "optimizer_created",
                "optimizer_step_performed",
            },
            "CUDA backward row",
        )
        if (
            (row["model_family"], row["input_mode"], row["batch_size"])
            != (family, mode, batch)
            or row["model_mode"] != "eval_backward_contract_only"
            or row["geometry"] != [480, 640]
            or row["rgb_input_shape"] != [batch, 3, 480, 640]
            or row["target_shape"] != [batch, 480, 640]
            or row["output_shape"] != [batch, 3, 480, 640]
            or row["input_dtype"] != "torch.float32"
            or row["output_dtype"] != "torch.bfloat16"
            or row["autocast_dtype"] != "torch.bfloat16"
            or row["loss_dtype"] not in {"torch.float32", "torch.bfloat16"}
            or row["model_state_tensor_versions_unchanged"] is not True
            or row["synthetic_input_only"] is not True
            or row["optimizer_created"] is not False
            or row["optimizer_step_performed"] is not False
        ):
            raise FreezeError("CUDA backward batch/shape/BF16/state contract changed")
        _require_positive_finite(row["loss"], "CUDA synthetic loss")
        _require_positive_int(row["gradient_tensors"], "CUDA gradients")
        _require_positive_int(row["peak_memory_bytes"], "CUDA backward peak memory")
        _require_positive_int(row["total_parameters"], "CUDA parameters")
        common_hash = _require_sha256(
            row["common_rgb_initialization_sha256"], "CUDA common RGB state"
        )
        if family == "segformer_mit_b3":
            segformer_hashes.add(common_hash)
    if len(segformer_hashes) != 1:
        raise FreezeError("CUDA SegFormer common initialization differs across probes")


def _validate_cuda_training_optimizer_step(value: object) -> None:
    row = _require_exact_keys(
        value,
        {
            "model_family",
            "input_mode",
            "model_mode",
            "batch_size",
            "geometry",
            "output_shape",
            "output_dtype",
            "autocast_dtype",
            "loss",
            "gradient_tensors",
            "gradient_clip_norm",
            "gradient_norm_finite",
            "optimizer",
            "learning_rate",
            "weight_decay",
            "optimizer_parameter_coverage_complete",
            "optimizer_state_tensors",
            "optimizer_step_performed",
            "changed_model_state_tensors",
            "parameters_finite_after_step",
            "peak_memory_bytes",
            "total_parameters",
            "synthetic_input_only",
            "corpus_image_decode",
        },
        "CUDA training-mode optimizer step",
    )
    if (
        row["model_family"] != "segformer_mit_b3"
        or row["input_mode"] != "rgb_global_ir"
        or row["model_mode"] != "train"
        or row["batch_size"] != 16
        or row["geometry"] != [480, 640]
        or row["output_shape"] != [16, 3, 480, 640]
        or row["output_dtype"] != "torch.bfloat16"
        or row["autocast_dtype"] != "torch.bfloat16"
        or row["gradient_clip_norm"] != 1.0
        or row["gradient_norm_finite"] is not True
        or row["optimizer"] != "AdamW"
        or row["learning_rate"] != 0.0001
        or row["weight_decay"] != 0.0001
        or row["optimizer_parameter_coverage_complete"] is not True
        or row["optimizer_step_performed"] is not True
        or row["parameters_finite_after_step"] is not True
        or row["synthetic_input_only"] is not True
        or row["corpus_image_decode"] is not False
    ):
        raise FreezeError("CUDA training-mode optimizer contract changed")
    _require_positive_finite(row["loss"], "CUDA training-mode loss")
    for key in (
        "gradient_tensors",
        "optimizer_state_tensors",
        "changed_model_state_tensors",
        "peak_memory_bytes",
        "total_parameters",
    ):
        _require_positive_int(row[key], f"CUDA training-mode {key}")


def _validate_cuda_efficiency_rows(value: object) -> None:
    expected_rows = (
        ("deeplabv3_resnet50", "rgb"),
        ("segformer_mit_b3", "rgb"),
        ("segformer_mit_b3", "rgb_meta5"),
        ("segformer_mit_b3", "rgb_global_ir"),
    )
    if type(value) is not list or len(value) != len(expected_rows):
        raise FreezeError("CUDA efficiency inventory changed")
    for raw_row, expected_identity in zip(value, expected_rows):
        row = _require_exact_keys(
            raw_row,
            {
                "model_family",
                "input_mode",
                "batch_size",
                "geometry",
                "input_shape",
                "output_shape",
                "output_dtype",
                "precision",
                "warmup_iterations",
                "measured_iterations",
                "synchronize_each_iteration",
                "latency_ms_p50",
                "latency_ms_p95",
                "latency_ms_mean",
                "throughput_frames_per_second_from_mean",
                "total_parameters",
                "macs_per_frame",
                "flops_per_frame",
                "peak_vram_bytes",
                "peak_vram_scope",
                "model_mode",
                "model_state_tensor_versions_unchanged",
                "synthetic_input_only",
                "optimizer_created",
                "optimizer_step_performed",
            },
            "CUDA efficiency row",
        )
        if (
            (row["model_family"], row["input_mode"]) != expected_identity
            or row["batch_size"] != 1
            or row["geometry"] != [480, 640]
            or row["input_shape"] != [1, 3, 480, 640]
            or row["output_shape"] != [1, 3, 480, 640]
            or row["output_dtype"] != "torch.bfloat16"
            or row["precision"] != "bfloat16_autocast"
            or row["warmup_iterations"] != 100
            or row["measured_iterations"] != 1000
            or row["synchronize_each_iteration"] is not True
            or row["peak_vram_scope"]
            != "synthetic_batch1_inference_after_model_allocation"
            or row["model_mode"] != "eval_inference_only"
            or row["model_state_tensor_versions_unchanged"] is not True
            or row["synthetic_input_only"] is not True
            or row["optimizer_created"] is not False
            or row["optimizer_step_performed"] is not False
        ):
            raise FreezeError("CUDA efficiency shape/BF16/timing contract changed")
        p50 = _require_positive_finite(row["latency_ms_p50"], "latency p50")
        p95 = _require_positive_finite(row["latency_ms_p95"], "latency p95")
        mean = _require_positive_finite(row["latency_ms_mean"], "latency mean")
        throughput = _require_positive_finite(
            row["throughput_frames_per_second_from_mean"], "throughput"
        )
        if p95 < p50 or not math.isclose(throughput, 1000.0 / mean, rel_tol=1e-12):
            raise FreezeError("CUDA efficiency latency/throughput relation changed")
        _require_positive_int(row["total_parameters"], "efficiency parameters")
        macs = _require_positive_int(row["macs_per_frame"], "MACs per frame")
        if row["flops_per_frame"] != 2 * macs:
            raise FreezeError("efficiency FLOPs must equal two times MACs")
        _require_positive_int(row["peak_vram_bytes"], "efficiency peak VRAM")


def _validate_cuda_evidence(value: dict[str, Any]) -> None:
    _require_exact_keys(
        value,
        {
            "schema_version",
            "evidence_kind",
            "status",
            "created_at",
            "runtime",
            "full_resolution_forward_loss_backward",
            "frozen_batch_size_16_worst_mode_pass",
            "training_mode_full_resolution_optimizer_step",
            "synthetic_efficiency",
            "source_files_canonical_sha256",
            "synthetic_inputs_only",
            "training_performed",
            "optimizer_created",
            "optimizer_step_performed",
            "corpus_inference_performed",
            "image_decode_performed",
            "protected_minimal72_results_accessed",
        },
        "CUDA evidence",
    )
    _validate_no_training_boundary(value, "cuda_contract_and_efficiency")
    _validate_runtime_versions(value["runtime"], cuda=True)
    _validate_cuda_backward_rows(value["full_resolution_forward_loss_backward"])
    if value["frozen_batch_size_16_worst_mode_pass"] is not True:
        raise FreezeError("frozen batch-size-16 worst-mode evidence is absent")
    _validate_cuda_training_optimizer_step(
        value["training_mode_full_resolution_optimizer_step"]
    )
    _validate_cuda_efficiency_rows(value["synthetic_efficiency"])


def _evidence_record(path: Path, expected_kind: str) -> dict[str, Any]:
    initial_bound = _bound_file(path)
    value = _json_object(path)
    if expected_kind == "cpu_contract_smoke":
        _validate_cpu_evidence(value)
    elif expected_kind == "cuda_contract_and_efficiency":
        _validate_cuda_evidence(value)
    else:
        raise FreezeError(f"unknown evidence kind: {expected_kind}")
    bound = _bound_file(path)
    if bound != initial_bound or _json_object(path) != value:
        raise FreezeError(f"evidence changed during verification: {path}")
    return {
        **bound,
        "payload_canonical_sha256": canonical_json_sha256(value),
    }


def _recipe_record(common: Any) -> dict[str, Any]:
    return {
        **_bound_file(COMMON_PATH),
        "combined_canonical_sha256": canonical_json_sha256(common.raw),
        "optimizer_updates": common.require_frozen_budget(),
    }


def _asset_spec_records() -> dict[str, Any]:
    upstream_binding = _bound_file(PROJECT_ROOT / "protocol/upstream_binding.json")
    upstream = _bound_file(PROJECT_ROOT / "leakage_72" / "frozen_assets.json")
    pretrained = _bound_file(CORE_ROOT / "pretrained_assets.json")
    return {
        "upstream_binding_path": upstream_binding["path"],
        "upstream_binding_size_bytes": upstream_binding["size_bytes"],
        "upstream_binding_sha256": upstream_binding["sha256"],
        "upstream_frozen_spec_path": upstream["path"],
        "upstream_frozen_spec_size_bytes": upstream["size_bytes"],
        "upstream_frozen_spec_sha256": upstream["sha256"],
        "pretrained_spec_path": pretrained["path"],
        "pretrained_spec_size_bytes": pretrained["size_bytes"],
        "pretrained_spec_sha256": pretrained["sha256"],
    }


def _pytest_evidence_record() -> dict[str, Any]:
    initial = _bound_file(PYTEST_EVIDENCE)
    try:
        root = ET.parse(PYTEST_EVIDENCE).getroot()
    except (OSError, ET.ParseError) as error:
        raise FreezeError(f"cannot parse pytest JUnit evidence: {error}") from error
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    if not suites:
        raise FreezeError("pytest JUnit evidence has no test suite")
    totals = {
        key: sum(int(suite.attrib.get(key, "0")) for suite in suites)
        for key in ("tests", "failures", "errors", "skipped")
    }
    if totals["tests"] < 37 or totals["failures"] != 0 or totals["errors"] != 0:
        raise FreezeError("pytest Gate evidence is incomplete or failed")
    bound = _bound_file(PYTEST_EVIDENCE)
    if bound != initial:
        raise FreezeError("pytest evidence changed during verification")
    return {**bound, **totals, "status": "PASS"}


def finalize_freeze() -> dict[str, Any]:
    common = load_core_common()
    identities = identity_inventory()
    selectors = selector_inventory()
    source = verify_source_snapshot()
    cpu = _evidence_record(CPU_EVIDENCE, "cpu_contract_smoke")
    cuda = _evidence_record(CUDA_EVIDENCE, "cuda_contract_and_efficiency")
    launch_manifest = verify_launch_manifest()
    pytest_evidence = _pytest_evidence_record()
    record = {
        "schema_version": "2.0",
        "status": "PASS",
        "gate": "CORE222_EXTENSION_V2_G",
        "created_at": utc_now(),
        "approval_basis": APPROVAL_BASIS,
        "scientific_closure": _scientific_closure(),
        "identity_inventory": identities,
        "selector_inventory": {
            "selector_count": selectors["selector_count"],
            "catalog_sha256": selectors["catalog_sha256"],
            "semantic_sha256": selectors["semantic_sha256"],
        },
        "launch_manifest": launch_manifest,
        "recipe": _recipe_record(common),
        "assets": _asset_spec_records(),
        "source_snapshot": source,
        "cpu_evidence": cpu,
        "cuda_evidence": cuda,
        "pytest_evidence": pytest_evidence,
        "operations": _operations(),
    }
    _write_json_exclusive(FREEZE_RECORD, record)
    return verify_extension_freeze()


def verify_extension_freeze() -> dict[str, Any]:
    initial_frozen_record = _bound_file(FREEZE_RECORD)
    record = _require_exact_keys(
        _json_object(FREEZE_RECORD),
        {
            "schema_version",
            "status",
            "gate",
            "created_at",
            "approval_basis",
            "scientific_closure",
            "identity_inventory",
            "selector_inventory",
            "launch_manifest",
            "recipe",
            "assets",
            "source_snapshot",
            "cpu_evidence",
            "cuda_evidence",
            "pytest_evidence",
            "operations",
        },
        "extension freeze record",
    )
    if (
        record["schema_version"] != "2.0"
        or record["status"] != "PASS"
        or record["gate"] != "CORE222_EXTENSION_V2_G"
        or type(record["created_at"]) is not str
        or not record["created_at"]
        or record["approval_basis"] != APPROVAL_BASIS
        or record["scientific_closure"] != _scientific_closure()
    ):
        raise FreezeError("extension freeze is not PASS")
    if record.get("identity_inventory") != identity_inventory():
        raise FreezeError("extension identity freeze drift")
    selectors = selector_inventory()
    expected_selector = {
        "selector_count": selectors["selector_count"],
        "catalog_sha256": selectors["catalog_sha256"],
        "semantic_sha256": selectors["semantic_sha256"],
    }
    if record.get("selector_inventory") != expected_selector:
        raise FreezeError("selector catalogue freeze drift")
    common = load_core_common()
    if record["recipe"] != _recipe_record(common):
        raise FreezeError("common recipe freeze drift")
    if record["launch_manifest"] != verify_launch_manifest():
        raise FreezeError("GPU-independent launch manifest drift")
    source = verify_source_snapshot()
    if record.get("source_snapshot") != source:
        raise FreezeError("source snapshot freeze drift")
    if record.get("cpu_evidence") != _evidence_record(CPU_EVIDENCE, "cpu_contract_smoke"):
        raise FreezeError("CPU evidence freeze drift")
    if record.get("cuda_evidence") != _evidence_record(
        CUDA_EVIDENCE, "cuda_contract_and_efficiency"
    ):
        raise FreezeError("CUDA evidence freeze drift")
    if record.get("pytest_evidence") != _pytest_evidence_record():
        raise FreezeError("pytest evidence freeze drift")
    if record["assets"] != _asset_spec_records():
        raise FreezeError("asset-spec freeze drift")
    if record["operations"] != _operations():
        raise FreezeError("freeze operation boundary changed")
    runtime_versions = _verify_current_runtime_versions()
    frozen_record = _bound_file(FREEZE_RECORD)
    if frozen_record != initial_frozen_record or _json_object(FREEZE_RECORD) != record:
        raise FreezeError("extension freeze changed during verification")
    return {
        "status": "PASS",
        "gate": record["gate"],
        "record_path": frozen_record["path"],
        "record_size_bytes": frozen_record["size_bytes"],
        "record_sha256": frozen_record["sha256"],
        "extension_identity_count": 150,
        "core_total": 222,
        "source_snapshot_sha256": source["archive_sha256"],
        "runtime_versions": runtime_versions,
        "gate_preparation_training_performed": False,
        "protected_minimal72_results_accessed": False,
    }


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--create-source-snapshot", action="store_true")
    group.add_argument("--finalize", action="store_true")
    group.add_argument("--verify", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    if arguments.create_source_snapshot:
        result = create_source_snapshot()
    elif arguments.finalize:
        result = finalize_freeze()
    else:
        result = verify_extension_freeze()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
