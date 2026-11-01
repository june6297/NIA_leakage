"""Run one isolated Core222-extension identity from CONFIG + SEED + physical GPU."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from leakage_72.src.io_utils import atomic_write_json
from leakage_72.src.lifecycle import (
    RunLifecycle,
    record_claimed_prepare_failure,
    write_complete,
    write_output_marker,
)
from leakage_72.src.run_identity import claim_run_attempt

from .common import CORE_ROOT, PROJECT_ROOT, CoreCommonConfigError, load_core_common
from .configuration import (
    ConfigurationError,
    discover_config_paths,
    load_experiment_config,
    validate_config_catalog,
)
from .freeze import FreezeError, verify_extension_freeze
from .identity import RunIdentity, SEEDS, planned_extension_identities
from .launch_manifest import (
    LaunchManifestError,
    launch_row,
    verify_launch_manifest,
)
from .manifests import CoreFrozenRepository
from .provenance import build_pre_run_provenance
from .split_contract import (
    TrainingSplitContractError,
    validate_training_split_contract,
)
from .training import run_training


EXPECTED_CONDA_PREFIX = Path("/home/choi/anaconda3/envs/nia")
PHYSICAL_GPUS = (0, 1, 2, 3)


def _seed(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("seed must be 17, 29, or 41") from error
    if parsed not in SEEDS:
        raise argparse.ArgumentTypeError("seed must be 17, 29, or 41")
    return parsed


def _gpu(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("physical GPU must be one of 0, 1, 2, or 3") from error
    if parsed not in PHYSICAL_GPUS:
        raise argparse.ArgumentTypeError("physical GPU must be one of 0, 1, 2, or 3")
    return parsed


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=_seed, required=True)
    parser.add_argument("--physical-gpu", type=_gpu, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _catalog() -> tuple[object, ...]:
    paths = discover_config_paths(CORE_ROOT / "configs")
    return validate_config_catalog(paths)


def _canonical_config(config: object) -> Path:
    expected = (CORE_ROOT / "configs" / config.relative_config_path).resolve()
    observed = config.source_path
    if observed is None or observed.resolve() != expected:
        raise ConfigurationError(
            "--config must be an exact member of the canonical 50-file catalogue"
        )
    return expected


def _validate_runtime_environment(physical_gpu: int) -> None:
    if type(physical_gpu) is not int or physical_gpu not in PHYSICAL_GPUS:
        raise RuntimeError("physical GPU must be one of 0, 1, 2, or 3")
    if os.environ.get("CONDA_DEFAULT_ENV") != "nia":
        raise RuntimeError("runner must execute inside conda environment nia")
    if os.environ.get("CONDA_PREFIX") != EXPECTED_CONDA_PREFIX.as_posix():
        raise RuntimeError("CONDA_PREFIX must be the canonical nia environment")
    if Path(sys.executable).resolve() != (EXPECTED_CONDA_PREFIX / "bin/python").resolve():
        raise RuntimeError("runner must use the canonical nia Python executable")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_gpu):
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be exactly the same integer as --physical-gpu"
        )
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be exactly :4096:8")


def _validate_cuda_device() -> None:
    """Reject an unavailable/non-isolated logical device before attempt claim."""

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("selected physical GPU is unavailable as exactly cuda:0")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("selected physical GPU does not support bfloat16")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    catalog = _catalog()
    if len(catalog) != 50 or len(planned_extension_identities()) != 150:
        raise RuntimeError("extension matrix inventory changed")
    config = load_experiment_config(arguments.config)
    canonical_config = _canonical_config(config)
    identity = RunIdentity.from_selector(config.definition, arguments.seed)
    common = load_core_common()
    if not arguments.dry_run:
        # Reject a spoofed/mismatched Python or GPU environment before the costly
        # manifest audit, before creating an attempt, and before CUDA access.
        _validate_runtime_environment(arguments.physical_gpu)

    repository = CoreFrozenRepository()
    print(f"PREPARE_VALIDATE run={identity.name}", flush=True)
    verification = repository.verify()
    audit = repository.audit_all()
    split = repository.materialize(config, arguments.seed)
    split_contract = validate_training_split_contract(split)
    print(
        f"MANIFEST PASS train={len(split.train)} "
        f"validation={len(split.validation_monitor)} test={len(split.test)}",
        flush=True,
    )
    launch_manifest_verification = verify_launch_manifest()
    selected_launch_row = launch_row(identity, canonical_config)
    freeze_evidence = verify_extension_freeze()

    if arguments.dry_run:
        print(
            f"DRY_RUN PASS run={identity.name} selectors=50 identities=150 "
            f"core_total=222 gate={freeze_evidence['gate']}",
            flush=True,
        )
        print(
            "DRY_RUN GUARANTEE cuda_access=false image_decode=false training=false "
            "inference=false checkpoint=false run_output_write=false "
            "protected_minimal72_results_access=false",
            flush=True,
        )
        return 0

    total_updates = common.require_frozen_budget()
    _validate_cuda_device()
    runs_root = CORE_ROOT / "runs"
    reservation = claim_run_attempt(
        runs_root,
        identity,
        physical_gpu=arguments.physical_gpu,
    )
    run_directory = reservation.attempt_directory
    lifecycle: RunLifecycle | None = None
    try:
        lifecycle = RunLifecycle(run_directory, identity, total_updates)
        atomic_write_json(run_directory / "selector.json", config.as_selector())
        atomic_write_json(run_directory / "common_config.json", common.raw)
        atomic_write_json(run_directory / "split_contract.json", split_contract)
        atomic_write_json(run_directory / "launch_manifest_row.json", selected_launch_row)
        provenance = build_pre_run_provenance(
            identity=identity,
            config_path=canonical_config,
            config_raw=config.as_selector(),
            common=common,
            frozen_verification=verification,
            split_lineage=split.lineage,
            split_contract=split_contract,
            launch_manifest_verification=launch_manifest_verification,
            launch_manifest_row=selected_launch_row,
            freeze_evidence=freeze_evidence,
            physical_gpu=arguments.physical_gpu,
        )
        provenance["execution_attempt"] = {
            "suite_id": identity.suite_id,
            "attempt_id": reservation.attempt_id,
            "attempt_relative_path": run_directory.relative_to(runs_root).as_posix(),
            "fresh_initialization": True,
            "resume": False,
            "warm_start": False,
            "scientific_identity_consumption_boundary": (
                "immediately_before_first_optimizer_step"
            ),
        }
        atomic_write_json(run_directory / "preflight_audit.json", audit)
        atomic_write_json(run_directory / "split_lineage.json", split.lineage)
        atomic_write_json(run_directory / "provenance.json", provenance)
        print(f"RESULT {run_directory}", flush=True)

        lifecycle.transition("CUDA_PREFLIGHT")
        produced = run_training(
            run_directory=run_directory,
            identity=identity,
            split=split,
            common=common,
            lifecycle=lifecycle,
            pre_run_provenance=provenance,
        )
        produced.extend(
            (
                "attempt.json",
                "scientific_start.json",
                "selector.json",
                "common_config.json",
                "split_contract.json",
                "launch_manifest_row.json",
                "preflight_audit.json",
            )
        )
        write_output_marker(run_directory, produced)
        write_complete(run_directory, lifecycle)
    except BaseException as error:
        if lifecycle is None:
            record_claimed_prepare_failure(run_directory, identity, total_updates, error)
        else:
            lifecycle.fail(error)
        raise
    finally:
        reservation.release()
    print(f"RUN COMPLETE {identity.name}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ConfigurationError,
        CoreCommonConfigError,
        FreezeError,
        LaunchManifestError,
        TrainingSplitContractError,
    ) as error:
        print(f"BLOCKED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(3) from error
