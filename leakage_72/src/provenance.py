"""Automatic source, configuration, data, and runtime provenance."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from .io_utils import canonical_json_sha256, sha256_file, snapshot_hashes, utc_now
from .run_identity import RunIdentity


def _git_value(root: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


def project_source_hashes(project_root: Path) -> dict[str, str]:
    leakage_root = project_root / "leakage_72"
    # ``python -m leakage_72...`` executes the package initializer before the
    # requested module.  It is therefore executable source, even though the
    # current initializer contains only a docstring, and must not sit outside
    # the source-freeze boundary.
    package_initializer = leakage_root / "__init__.py"
    if package_initializer.is_symlink() or not package_initializer.is_file():
        raise RuntimeError("leakage_72 package initializer is missing or unsafe")
    paths = [package_initializer]
    paths.extend((leakage_root / "src").rglob("*.py"))
    paths.extend((leakage_root / "configs").rglob("*.yaml"))
    paths.extend(leakage_root.rglob("*.sh"))
    paths.extend(
        leakage_root / name
        for name in (
            "frozen_assets.json",
        )
        if (leakage_root / name).is_file()
    )
    if not paths:
        raise RuntimeError("No leakage_72 source files found for provenance")
    return snapshot_hashes(paths, relative_to=project_root)


def capture_cuda_runtime(physical_gpu: int) -> dict[str, Any]:
    """Capture the selected CUDA runtime after the wrapper exposes one device."""

    import torch
    import torchvision

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("runtime provenance requires exactly one logical CUDA device")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    uuid = getattr(properties, "uuid", None)
    return {
        "python": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_build_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "physical_gpu_argument": physical_gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": "cuda:0",
        "logical_device_index": int(torch.cuda.current_device()),
        "gpu_name": properties.name,
        "gpu_uuid": str(uuid) if uuid is not None else None,
        "gpu_total_memory_bytes": int(properties.total_memory),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "deterministic_algorithms_warn_only": bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),
    }


def canonical_launch_command(
    project_root: Path,
    config_path: Path,
    identity: RunIdentity,
    physical_gpu: int,
) -> str:
    """Return the documented copy-ready command bound to this identity."""

    try:
        selector = config_path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        selector = config_path.resolve().as_posix()
    return (
        f"nohup bash leakage_72/run_experiment.sh {selector} {identity.seed} "
        f"{physical_gpu} >> {identity.log_path.as_posix()} 2>&1 &"
    )


def build_pre_run_provenance(
    *,
    project_root: Path,
    identity: RunIdentity,
    config_path: Path,
    config_raw: Mapping[str, Any],
    common_path: Path,
    common_raw: Mapping[str, Any],
    frozen_verification: Mapping[str, Any],
    split_lineage: Mapping[str, Any],
    budget_evidence: Mapping[str, Any],
    physical_gpu: int,
) -> dict[str, Any]:
    status = _git_value(project_root, "status", "--short")
    return {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "run_identity": {
            "name": identity.name,
            "family": identity.family,
            "variant": identity.variant,
            "fold": identity.fold,
            "seed": identity.seed,
        },
        "configuration": {
            "selector_path": config_path.resolve().as_posix(),
            "selector_sha256": sha256_file(config_path),
            "selector_canonical_sha256": canonical_json_sha256(dict(config_raw)),
            "common_path": common_path.resolve().as_posix(),
            "common_sha256": sha256_file(common_path),
            "common_canonical_sha256": canonical_json_sha256(dict(common_raw)),
        },
        "source": {
            "git_commit": _git_value(project_root, "rev-parse", "HEAD"),
            "git_dirty": bool(status),
            "git_status_short": status.splitlines(),
            "files_sha256": project_source_hashes(project_root),
        },
        "frozen_assets": dict(frozen_verification),
        "split_lineage": dict(split_lineage),
        "budget_freeze_evidence": dict(budget_evidence),
        "runtime": {
            "python": platform.python_version(),
            "python_executable": str(Path(sys.executable).resolve()),
            "platform": platform.platform(),
            "physical_gpu_argument": physical_gpu,
            "logical_device": "cuda:0",
            "conda_environment": "nia",
            "process_argv": list(sys.argv),
        },
        "execution": {
            "canonical_user_command": canonical_launch_command(
                project_root, config_path, identity, physical_gpu
            ),
            "wrapper": "leakage_72/run_experiment.sh",
            "stdout_stderr_destination": identity.log_path.as_posix(),
        },
        "prohibitions": {
            "optionc_used": False,
            "nia_v0_checkpoint_or_score_used": False,
            "warm_start": False,
            "resume": False,
            "outer_test_checkpoint_selection": False,
            "outer_test_early_stopping": False,
            "weld_progress_input_or_target": False,
        },
    }


__all__ = [
    "build_pre_run_provenance",
    "canonical_launch_command",
    "capture_cuda_runtime",
    "project_source_hashes",
]
