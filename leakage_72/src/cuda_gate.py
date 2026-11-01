"""Stage and jointly publish the synthetic CUDA smoke and efficiency evidence.

This is a pre-confirmatory gate only.  It accepts no corpus or checkpoint path,
creates no optimizer, and performs no optimizer update.  The shell wrapper owns
the fail-closed physical-GPU occupancy check immediately before this module is
allowed to touch CUDA.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from .budget import (
    CUDA_EFFICIENCY_EVIDENCE,
    CUDA_SMOKE_EVIDENCE,
    IMPLEMENTED_RUNNER_MATRIX_ID,
    SCIENTIFIC_DECISION,
    _verify_scientific_decision,
)
from .common import CommonConfig, load_common_config
from .io_utils import atomic_write_json, canonical_json_sha256, sha256_file, utc_now


COMMON_CONFIG = Path("leakage_72/configs/common.yaml")


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--describe", action="store_true")
    return parser.parse_args(argv)


def _safe_regular(path: Path, *, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} is missing or unsafe: {path}")


def _require_absent(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"CUDA gate evidence already exists: {path}")


def preflight(project_root: Path) -> dict[str, Any]:
    """Validate approved inputs and destinations without importing torch."""

    root = project_root.resolve()
    common_path = root / COMMON_CONFIG
    scientific_path = root / SCIENTIFIC_DECISION
    _safe_regular(common_path, label="common config")
    _safe_regular(scientific_path, label="scientific decision")
    common = load_common_config(common_path)
    optimizer_updates = common.require_frozen_budget()
    common.require_frozen_evaluation_contract()
    decision_sha256 = sha256_file(scientific_path)
    decision_binding = {
        "matrix_id": IMPLEMENTED_RUNNER_MATRIX_ID,
        "scientific_decision": {
            "path": SCIENTIFIC_DECISION.as_posix(),
            "sha256": decision_sha256,
        }
    }
    _verify_scientific_decision(
        root,
        decision_binding,
        common.raw,
        optimizer_updates,
    )
    smoke_path = root / CUDA_SMOKE_EVIDENCE
    efficiency_path = root / CUDA_EFFICIENCY_EVIDENCE
    if smoke_path.parent != efficiency_path.parent:
        raise RuntimeError("CUDA gate evidence outputs must share one directory")
    smoke_path.parent.mkdir(parents=True, exist_ok=True)
    _require_absent(smoke_path)
    _require_absent(efficiency_path)
    return {
        "project_root": root,
        "common": common,
        "scientific_decision_sha256": decision_sha256,
        "common_config_canonical_sha256": canonical_json_sha256(common.raw),
        "smoke_path": smoke_path,
        "efficiency_path": efficiency_path,
        "optimizer_updates": optimizer_updates,
    }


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


def _validate_pair(
    smoke: Mapping[str, Any],
    efficiency: Mapping[str, Any],
    *,
    scientific_decision_sha256: str,
    common_config_canonical_sha256: str,
) -> None:
    modes = ["rgb", "rgb_meta5", "rgb_global_ir"]
    reviewed = smoke.get("reviewed_warn_only_results")
    strict = smoke.get("strict_results")
    results = efficiency.get("results")
    transaction_id = smoke.get("gate_transaction_id")
    occupancy = smoke.get("occupancy_check")
    if (
        smoke.get("audit") != "leakage_72_synthetic_cuda_forward_loss_backward"
        or efficiency.get("audit")
        != "leakage_72_synthetic_cuda_efficiency_profile"
        or smoke.get("scientific_decision_sha256") != scientific_decision_sha256
        or efficiency.get("scientific_decision_sha256")
        != scientific_decision_sha256
        or smoke.get("common_config_canonical_sha256")
        != common_config_canonical_sha256
        or efficiency.get("common_config_canonical_sha256")
        != common_config_canonical_sha256
        or _runtime_signature(smoke) != _runtime_signature(efficiency)
        or smoke.get("optimizer_update_performed") is not False
        or smoke.get("inference_on_corpus") is not False
        or not isinstance(reviewed, list)
        or any(not isinstance(row, Mapping) for row in reviewed)
        or [row.get("input_mode") for row in reviewed] != modes
        or any(row.get("status") != "PASS" for row in reviewed)
        or any(row.get("optimizer_created") is not False for row in reviewed)
        or any(row.get("optimizer_update_performed") is not False for row in reviewed)
        or not isinstance(strict, list)
        or any(not isinstance(row, Mapping) for row in strict)
        or [row.get("input_mode") for row in strict] != modes
        or not isinstance(results, list)
        or any(not isinstance(row, Mapping) for row in results)
        or [row.get("input_mode") for row in results] != modes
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
        or not isinstance(occupancy, Mapping)
        or efficiency.get("occupancy_check") != occupancy
        or occupancy.get("physical_gpu") != smoke.get("physical_gpu_argument")
        or occupancy.get("compute_processes") != "EMPTY"
        or occupancy.get("checked_by") != "leakage_72/run_cuda_smoke.sh"
        or not isinstance(occupancy.get("snapshot"), str)
        or not occupancy["snapshot"].strip()
    ):
        raise RuntimeError("staged CUDA smoke/efficiency evidence is inconsistent")
    strict_error_observed = False
    for row in strict:
        if row.get("policy") != "deterministic_strict":
            raise RuntimeError("staged strict deterministic CUDA probe is unbound")
        if row.get("status") == "RUNTIME_ERROR":
            strict_error_observed = True
            if (
                row.get("deterministic_runtime_error") is not True
                or not isinstance(row.get("message"), str)
                or not row["message"].strip()
            ):
                raise RuntimeError("staged strict deterministic CUDA error differs")
        elif row.get("status") == "PASS":
            if (
                row.get("pretrained") is not False
                or row.get("optimizer_created") is not False
                or row.get("optimizer_update_performed") is not False
                or type(row.get("gradient_tensor_count")) is not int
                or row["gradient_tensor_count"] <= 0
            ):
                raise RuntimeError("staged strict deterministic CUDA PASS differs")
        else:
            raise RuntimeError("staged strict deterministic CUDA status differs")
    if smoke.get("strict_runtime_error_observed") is not strict_error_observed:
        raise RuntimeError("staged strict deterministic CUDA summary differs")
    protocol = efficiency.get("protocol")
    if (
        not isinstance(protocol, Mapping)
        or protocol.get("synthetic_only") is not True
        or protocol.get("corpus_access") is not False
        or protocol.get("pretrained") is not False
        or protocol.get("optimizer_created") is not False
        or protocol.get("optimizer_update_performed") is not False
    ):
        raise RuntimeError("staged CUDA efficiency evidence violates the no-training contract")


def _publish_pair_no_overwrite(
    staged_and_final: Sequence[tuple[Path, Path]],
) -> None:
    """Publish staged regular files without replacing any existing evidence."""

    published: list[tuple[Path, tuple[int, int]]] = []
    try:
        for staged, destination in staged_and_final:
            if staged.is_symlink() or not staged.is_file():
                raise RuntimeError(f"staged CUDA evidence is unsafe: {staged}")
            identity = (staged.stat().st_dev, staged.stat().st_ino)
            os.link(staged, destination)
            published.append((destination, identity))
        directory_descriptor = os.open(staged_and_final[0][1].parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        for destination, identity in reversed(published):
            try:
                observed = destination.stat()
                if (observed.st_dev, observed.st_ino) == identity:
                    destination.unlink()
            except FileNotFoundError:
                pass
        raise


def run_gate(project_root: Path) -> dict[str, Any]:
    """Run both synthetic audits, verify both, then publish both evidence files."""

    prepared = preflight(project_root)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    physical = os.environ.get("LEAKAGE72_PHYSICAL_GPU", "")
    occupancy = os.environ.get("LEAKAGE72_GPU_OCCUPANCY_SNAPSHOT", "")
    if not physical.isdigit() or visible != physical:
        raise RuntimeError("wrapper physical-GPU/CUDA visibility binding is absent")
    if not occupancy or os.environ.get("LEAKAGE72_GPU_COMPUTE_PROCESSES") != "EMPTY":
        raise RuntimeError("fail-closed wrapper occupancy attestation is absent")

    # Lazy imports keep --describe and --preflight CPU-only and CUDA-free.
    from .cuda_smoke import run_synthetic_cuda_audit
    from .efficiency import profile_all_synthetic_architectures

    common = prepared["common"]
    assert isinstance(common, CommonConfig)
    scientific_sha256 = str(prepared["scientific_decision_sha256"])
    common_sha256 = str(prepared["common_config_canonical_sha256"])
    transaction_id = str(uuid.uuid4())
    created_at = utc_now()
    smoke = run_synthetic_cuda_audit(
        scientific_decision_sha256=scientific_sha256,
        common_config_canonical_sha256=common_sha256,
    )
    endpoint = common.require_frozen_evaluation_contract()
    efficiency_contract = endpoint["efficiency"]
    efficiency = profile_all_synthetic_architectures(
        metadata_dimension=13,
        physical_gpu_argument=int(physical),
        scientific_decision_sha256=scientific_sha256,
        common_config_canonical_sha256=common_sha256,
        height=int(common.data["height"]),
        width=int(common.data["width"]),
        warmup_iterations=int(efficiency_contract["warmup_iterations"]),
        measured_iterations=int(efficiency_contract["measured_iterations"]),
    )
    shared = {
        "gate_transaction_id": transaction_id,
        "created_at": created_at,
        "occupancy_check": {
            "physical_gpu": int(physical),
            "snapshot": occupancy,
            "compute_processes": "EMPTY",
            "checked_by": "leakage_72/run_cuda_smoke.sh",
        },
        "joint_publication_after_both_pass": True,
        "append_only_no_overwrite": True,
    }
    smoke.update(shared)
    efficiency.update(shared)
    _validate_pair(
        smoke,
        efficiency,
        scientific_decision_sha256=scientific_sha256,
        common_config_canonical_sha256=common_sha256,
    )

    smoke_path = prepared["smoke_path"]
    efficiency_path = prepared["efficiency_path"]
    assert isinstance(smoke_path, Path) and isinstance(efficiency_path, Path)
    with tempfile.TemporaryDirectory(
        prefix=".cuda_gate.", dir=smoke_path.parent
    ) as staging_name:
        staging = Path(staging_name)
        staged_smoke = staging / smoke_path.name
        staged_efficiency = staging / efficiency_path.name
        atomic_write_json(staged_smoke, smoke)
        atomic_write_json(staged_efficiency, efficiency)
        staged_smoke_payload = json.loads(staged_smoke.read_text(encoding="utf-8"))
        staged_efficiency_payload = json.loads(
            staged_efficiency.read_text(encoding="utf-8")
        )
        _validate_pair(
            staged_smoke_payload,
            staged_efficiency_payload,
            scientific_decision_sha256=scientific_sha256,
            common_config_canonical_sha256=common_sha256,
        )
        _publish_pair_no_overwrite(
            (
                (staged_smoke, smoke_path),
                (staged_efficiency, efficiency_path),
            )
        )

    return {
        "status": "PASS",
        "transaction_id": transaction_id,
        "smoke": {
            "path": CUDA_SMOKE_EVIDENCE.as_posix(),
            "sha256": sha256_file(smoke_path),
        },
        "efficiency": {
            "path": CUDA_EFFICIENCY_EVIDENCE.as_posix(),
            "sha256": sha256_file(efficiency_path),
        },
        "training": False,
        "corpus_access": False,
        "optimizer_update_performed": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    project_root = Path(__file__).resolve().parents[2]
    if arguments.describe:
        print(
            json.dumps(
                {
                    "single_wrapper_occupancy_check": True,
                    "smoke_and_efficiency_staged_before_publication": True,
                    "no_overwrite": True,
                    "synthetic_only": True,
                    "training": False,
                    "corpus_access": False,
                    "optimizer_update_performed": False,
                    "cuda_access": False,
                },
                sort_keys=True,
            )
        )
        return 0
    if arguments.preflight:
        prepared = preflight(project_root)
        print(
            "CUDA_GATE_PREFLIGHT PASS "
            f"optimizer_updates={prepared['optimizer_updates']} cuda_access=false"
        )
        return 0
    result = run_gate(project_root)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["preflight", "run_gate"]
