"""Source-scoped provenance that never enumerates protected result directories."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Iterable, Mapping

from leakage_72.src.io_utils import (
    canonical_json_sha256,
    sha256_file,
    snapshot_hashes,
    utc_now,
)
from leakage_72.src.provenance import capture_cuda_runtime

from .common import CORE_ROOT, PROJECT_ROOT


SHARED_SOURCE_FILES = (
    PROJECT_ROOT / "protocol" / "upstream_binding.json",
    PROJECT_ROOT / "leakage_72" / "__init__.py",
    PROJECT_ROOT / "leakage_72" / "configs" / "common.yaml",
    PROJECT_ROOT / "leakage_72" / "frozen_assets.json",
    PROJECT_ROOT / "leakage_72" / "decisions" / "scientific_decision.json",
    PROJECT_ROOT / "leakage_72" / "decisions" / "confirmatory_freeze.json",
)
PROTECTED_SOURCE_MARKERS = tuple(
    f"/{suite}/{namespace}/"
    for suite in ("leakage_72", "core222_extension", "core222_extension_v2")
    for namespace in (
        "runs",
        "logs",
        "checkpoints",
        "aggregate",
        "aggregates",
        "results",
        "outputs",
        "evidence",
    )
)


def _git_value(*arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


def source_inventory() -> tuple[Path, ...]:
    """Return executable/contracts only; never walk leakage_72 runs or evidence."""

    paths: list[Path] = []
    for root, patterns in (
        (CORE_ROOT / "src", ("*.py",)),
        (CORE_ROOT / "tests", ("*.py",)),
        (CORE_ROOT / "configs", ("*.yaml",)),
        (CORE_ROOT / "contracts", ("*.json",)),
    ):
        if not root.exists():
            continue
        for pattern in patterns:
            paths.extend(root.rglob(pattern))
    for name in (
        "__init__.py",
        "ANALYSIS_LOCK.md",
        "pretrained_assets.json",
    ):
        path = CORE_ROOT / name
        if path.is_file():
            paths.append(path)
    paths.extend(SHARED_SOURCE_FILES)
    shared_src = PROJECT_ROOT / "leakage_72" / "src"
    paths.extend(shared_src.rglob("*.py"))
    unique: set[Path] = set()
    project_root = PROJECT_ROOT.resolve()
    for candidate in paths:
        # Check the directory entry before resolving it; resolve() erases the
        # information needed to reject a source-file symlink.
        if candidate.is_symlink() or not candidate.is_file():
            raise RuntimeError(f"unsafe source inventory member: {candidate}")
        # Explicitly refuse protected scientific output namespaces.
        raw_text = candidate.as_posix()
        if any(marker in raw_text for marker in PROTECTED_SOURCE_MARKERS):
            raise RuntimeError(
                f"protected result path entered source inventory: {candidate}"
            )
        resolved = candidate.resolve()
        try:
            resolved.relative_to(project_root)
        except ValueError as error:
            raise RuntimeError(f"source inventory member escapes project: {candidate}") from error
        resolved_text = resolved.as_posix()
        if any(marker in resolved_text for marker in PROTECTED_SOURCE_MARKERS):
            raise RuntimeError(
                f"protected result path entered source inventory: {candidate}"
            )
        unique.add(resolved)
    v1_root = (PROJECT_ROOT / "core222_extension").resolve()
    if any(path == v1_root or v1_root in path.parents for path in unique):
        raise RuntimeError("v1 source entered the independent v2 source inventory")
    return tuple(sorted(unique))


def project_source_hashes() -> dict[str, str]:
    return snapshot_hashes(source_inventory(), relative_to=PROJECT_ROOT)


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def foreground_command(config_path: Path, identity: Any, physical_gpu: int) -> str:
    return (
        f"CUDA_VISIBLE_DEVICES={physical_gpu} CUBLAS_WORKSPACE_CONFIG=:4096:8 "
        "PYTHONDONTWRITEBYTECODE=1 python -u -m core222_extension_v2.src.runner "
        f"--config {_relative(config_path)} --seed {identity.seed} "
        f"--physical-gpu {physical_gpu}"
    )


def nohup_command(config_path: Path, identity: Any, physical_gpu: int) -> str:
    return (
        f"CUDA_VISIBLE_DEVICES={physical_gpu} CUBLAS_WORKSPACE_CONFIG=:4096:8 "
        "PYTHONDONTWRITEBYTECODE=1 nohup python -u -m "
        "core222_extension_v2.src.runner "
        f"--config {_relative(config_path)} --seed {identity.seed} "
        f"--physical-gpu {physical_gpu} >> {identity.log_path.as_posix()} 2>&1 &"
    )


def build_pre_run_provenance(
    *,
    identity: Any,
    config_path: Path,
    config_raw: Mapping[str, Any],
    common: Any,
    frozen_verification: Mapping[str, Any],
    split_lineage: Mapping[str, Any],
    split_contract: Mapping[str, Any],
    launch_manifest_verification: Mapping[str, Any],
    launch_manifest_row: Mapping[str, Any],
    freeze_evidence: Mapping[str, Any],
    physical_gpu: int,
) -> dict[str, Any]:
    scoped_status = _git_value(
        "status",
        "--short",
        "--",
        "core222_extension_v2/src",
        "core222_extension_v2/tests",
        "core222_extension_v2/configs",
        "core222_extension_v2/contracts",
        "core222_extension_v2/ANALYSIS_LOCK.md",
        "core222_extension_v2/pretrained_assets.json",
        "leakage_72/src",
        "leakage_72/configs/common.yaml",
        "leakage_72/frozen_assets.json",
    )
    return {
        "schema_version": "2.0",
        "created_at": utc_now(),
        "run_identity": identity.as_dict(),
        "configuration": {
            "selector_path": config_path.resolve().as_posix(),
            "selector_sha256": sha256_file(config_path),
            "selector_canonical_sha256": canonical_json_sha256(dict(config_raw)),
            "common_path": common.path.resolve().as_posix(),
            "common_sha256": sha256_file(common.path),
            "combined_common_canonical_sha256": canonical_json_sha256(common.raw),
        },
        "source": {
            "git_commit": _git_value("rev-parse", "HEAD"),
            "git_status_scope": "source_and_contract_paths_only",
            "git_dirty_in_scope": bool(scoped_status),
            "git_status_short": scoped_status.splitlines(),
            "files_sha256": project_source_hashes(),
        },
        "frozen_assets": dict(frozen_verification),
        "split_lineage": dict(split_lineage),
        "split_consumer_contract": dict(split_contract),
        "launch_manifest": {
            "verification": dict(launch_manifest_verification),
            "row": dict(launch_manifest_row),
        },
        "extension_v2_freeze": dict(freeze_evidence),
        "runtime": {
            "python": platform.python_version(),
            "torch": importlib_metadata.version("torch"),
            "torchvision": importlib_metadata.version("torchvision"),
            "transformers": importlib_metadata.version("transformers"),
            "python_executable": str(Path(sys.executable).resolve()),
            "platform": platform.platform(),
            "physical_gpu_argument": physical_gpu,
            "logical_device": "cuda:0",
            "conda_environment_expected": "nia",
            "conda_environment_observed": os.environ.get("CONDA_DEFAULT_ENV"),
            "process_argv": list(sys.argv),
        },
        "execution": {
            "working_directory": PROJECT_ROOT.as_posix(),
            "foreground_python": foreground_command(config_path, identity, physical_gpu),
            "nohup_python": nohup_command(config_path, identity, physical_gpu),
            "stdout_stderr_destination": identity.log_path.as_posix(),
            "gpu_assignment_order_concurrency": "user_managed",
            "automatic_gpu_scheduler": False,
            "operator_schedule_path": None,
            "operator_schedule_scientific_source": False,
        },
        "prohibitions": {
            "protected_minimal72_result_tree_enumerated_or_read": False,
            "optionc_used": False,
            "nia_v0_checkpoint_or_score_used": False,
            "warm_start": False,
            "resume": False,
            "outer_test_checkpoint_selection": False,
            "outer_test_early_stopping": False,
            "weld_progress_input_or_target": False,
            "spatial_rgb_ir_fusion": False,
        },
    }


__all__ = [
    "build_pre_run_provenance",
    "capture_cuda_runtime",
    "foreground_command",
    "nohup_command",
    "project_source_hashes",
    "source_inventory",
]
