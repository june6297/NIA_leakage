"""One-run CLI behind the simple CONFIG + SEED + GPU shell interface."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from .budget import (
    BudgetEvidenceError,
    capture_budget_evidence,
    verify_confirmatory_freeze,
)
from .common import CommonConfigError, load_common_config
from .configuration import load_experiment_config, validate_config_catalog
from .constants import LEAKAGE_ROOT, PROJECT_ROOT, SEEDS
from .io_utils import atomic_write_json
from .lifecycle import (
    RunLifecycle,
    record_claimed_prepare_failure,
    write_complete,
    write_output_marker,
)
from .manifests import FrozenRepository
from .provenance import build_pre_run_provenance
from .run_identity import RunIdentity, claim_run_attempt, planned_identities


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
        raise argparse.ArgumentTypeError("physical GPU must be a non-negative integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("physical GPU must be a non-negative integer")
    return parsed


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=_seed, required=True)
    parser.add_argument("--physical-gpu", type=_gpu, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _validate_catalog() -> None:
    paths = sorted((LEAKAGE_ROOT / "configs/leakage").glob("*.yaml"))
    paths.extend(sorted((LEAKAGE_ROOT / "configs/corrected").glob("*.yaml")))
    validate_config_catalog(paths)
    if len(planned_identities()) != 72:
        raise RuntimeError("72-run identity matrix changed")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    _validate_catalog()
    config = load_experiment_config(arguments.config)
    identity = RunIdentity(
        family=config.family,
        variant=config.variant,
        fold=config.fold,
        seed=arguments.seed,
    )
    common_path = LEAKAGE_ROOT / "configs/common.yaml"
    common = load_common_config(common_path)

    # A real run is refused before any result directory or CUDA access until the
    # single pending budget is frozen. Structural dry-run intentionally continues.
    if not arguments.dry_run:
        common.require_frozen_budget()

    if arguments.dry_run:
        print(f"PREPARE_VALIDATE run={identity.name}", flush=True)
        repository = FrozenRepository()
        verification = repository.verify()
        repository.audit_all()
        split = repository.materialize(config, arguments.seed)
        print(
            f"MANIFEST PASS train={len(split.train)} "
            f"validation={len(split.validation_monitor)} test={len(split.test)}",
            flush=True,
        )
        budget = common.optimizer_updates
        print(
            f"DRY_RUN PASS run={identity.name} identities=72 frozen_assets="
            f"{verification['direct_assets_verified']} budget="
            f"{'PENDING_DEVELOPMENT_6_FREEZE' if budget is None else budget}",
            flush=True,
        )
        print(
            "DRY_RUN GUARANTEE cuda_access=false image_decode=false training=false "
            "inference=false checkpoint=false output_write=false",
            flush=True,
        )
        return 0

    # These are automatic read-only checks; users never enter hashes or tokens.
    # All Gate-G decisions are checked before an attempt or CUDA access exists.
    budget_evidence = capture_budget_evidence(PROJECT_ROOT)
    total_updates = common.require_frozen_budget()
    freeze_evidence = verify_confirmatory_freeze(
        PROJECT_ROOT,
        optimizer_updates=total_updates,
        common_config=common.raw,
        budget_evidence=budget_evidence,
    )
    budget_evidence = {
        **budget_evidence,
        "confirmatory_freeze": freeze_evidence,
    }
    runs_root = LEAKAGE_ROOT / "runs"
    # A suite contains append-only attempts. Only failures before the first
    # optimizer-step boundary may produce a fresh later attempt.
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
        print(f"PREPARE_VALIDATE run={identity.name}", flush=True)
        repository = FrozenRepository()
        verification = repository.verify()
        audit = repository.audit_all()
        split = repository.materialize(config, arguments.seed)
        print(
            f"MANIFEST PASS train={len(split.train)} "
            f"validation={len(split.validation_monitor)} test={len(split.test)}",
            flush=True,
        )
        provenance = build_pre_run_provenance(
            project_root=PROJECT_ROOT,
            identity=identity,
            config_path=config.source_path or arguments.config,
            config_raw=config.as_selector(),
            common_path=common.path,
            common_raw=common.raw,
            frozen_verification=verification,
            split_lineage=split.lineage,
            budget_evidence=budget_evidence,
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
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible != str(arguments.physical_gpu):
            raise RuntimeError(
                "CUDA_VISIBLE_DEVICES must expose exactly the user-selected physical GPU"
            )
        # Heavy runtime imports and CUDA checks occur only after the identity is claimed.
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("The selected GPU is unavailable as logical cuda:0")
        from .training import run_training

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
                "preflight_audit.json",
            )
        )
        write_output_marker(run_directory, produced)
        write_complete(run_directory, lifecycle)
    except BaseException as error:
        if lifecycle is None:
            record_claimed_prepare_failure(
                run_directory, identity, total_updates, error
            )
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
    except (BudgetEvidenceError, CommonConfigError) as error:
        print(f"BLOCKED: {error}", file=sys.stderr, flush=True)
        raise SystemExit(3) from error
