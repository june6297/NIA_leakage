"""Run one new-model 10,000-update matched P1T identity, in the foreground."""
from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

from leakage_72.src.io_utils import atomic_write_json, canonical_json_sha256, sha256_file, utc_now
from leakage_72.src.lifecycle import RunLifecycle, record_claimed_prepare_failure, write_complete, write_output_marker
from leakage_72.src.manifests import FrozenRepository
from leakage_72.src.provenance import _git_value
from leakage_72.src.run_identity import claim_run_attempt

from .core import PROJECT_ROOT, SUITE_ROOT, GPUS, SEEDS, UPDATES, Identity, load_common, load_selector, model_for_selector, split_signature
from .freeze import FREEZE_PATH, read_json, runtime_signature, verify_freeze

CONDA_PREFIX = Path("/home/choi/anaconda3/envs/nia")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=GPUS, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def validate_environment(gpu: int) -> None:
    if os.environ.get("CONDA_DEFAULT_ENV") != "nia" or os.environ.get("CONDA_PREFIX") != str(CONDA_PREFIX):
        raise ValueError("activate the canonical conda nia environment")
    if Path(sys.executable).resolve() != (CONDA_PREFIX / "bin/python").resolve():
        raise ValueError("use the canonical nia Python executable")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise ValueError("CUDA_VISIBLE_DEVICES must equal --physical-gpu")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("CUBLAS_WORKSPACE_CONFIG must be :4096:8")


def main(argv=None) -> int:
    args = parse_arguments(argv)
    config = load_selector(args.config)
    model_name = model_for_selector(args.config)
    identity = Identity(model_name, config.variant, config.fold, args.seed)
    common = load_common(model_name)
    if not args.dry_run:
        validate_environment(args.physical_gpu)
    # Everything through the dry-run exit reads manifests/source only. No run
    # directories, image decoding, trained model, or CUDA context is created.
    frozen = verify_freeze()
    print(f"PREPARE_VALIDATE run={identity.name} updates={UPDATES}", flush=True)
    repository = FrozenRepository()
    verification = repository.verify()
    preflight = read_json(SUITE_ROOT / "evidence/preflight.json")
    if verification != preflight["frozen_assets"]:
        raise ValueError("upstream manifest verification differs from preparation")
    split = repository.materialize(config, args.seed)
    signature = split_signature(split)
    if signature != preflight["runs"][identity.name]["split"]:
        raise ValueError("selected pool/endpoint support differs from all-72 audit")
    print(f"MANIFEST PASS train={len(split.train)} validation={len(split.validation_monitor)} test={len(split.test)}", flush=True)
    if args.dry_run:
        print("DRY_RUN PASS identities=72 updates=10000 processed_examples=160000 "
              "cuda_access=false image_decode=false training=false inference=false run_output_write=false", flush=True)
        return 0

    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("selected GPU must be available as one BF16-capable cuda:0")
    from .training import run_training

    reservation = claim_run_attempt(SUITE_ROOT / "runs", identity, physical_gpu=args.physical_gpu)
    run_directory = reservation.attempt_directory
    lifecycle = None
    try:
        lifecycle = RunLifecycle(run_directory, identity, UPDATES)
        atomic_write_json(run_directory / "selector.json", config.as_selector())
        atomic_write_json(run_directory / "common_config.json", common.raw)
        atomic_write_json(run_directory / "split_contract.json", signature)
        atomic_write_json(run_directory / "preflight_audit.json", repository.audit_all())
        atomic_write_json(run_directory / "split_lineage.json", split.lineage)
        atomic_write_json(run_directory / "model_extension_freeze.json", frozen)
        relative_config = args.config.resolve().relative_to(PROJECT_ROOT).as_posix()
        provenance = {
            "schema_version": "1.0", "created_at": utc_now(),
            "run_identity": identity.as_dict(),
            "scientific_status": "post_result_planned_model_replication",
            "configuration": {"selector_path": str(args.config.resolve()), "selector_sha256": sha256_file(args.config),
                              "common_path": str(common.path), "common_sha256": sha256_file(common.path),
                              "common_canonical_sha256": canonical_json_sha256(common.raw)},
            "source": {"git_commit": _git_value(PROJECT_ROOT, "rev-parse", "HEAD"),
                       "git_dirty": bool(_git_value(PROJECT_ROOT, "status", "--porcelain")),
                       "files_sha256": frozen["source_sha256"],
                       "source_snapshot_sha256": frozen["evidence_sha256"]["evidence/source_snapshot.tar.gz"]},
            "frozen_assets": verification, "split_lineage": dict(split.lineage),
            "freeze_sha256": sha256_file(FREEZE_PATH),
            "runtime": {**runtime_signature(), "platform": platform.platform(),
                        "physical_gpu_argument": args.physical_gpu, "process_argv": sys.argv},
            "execution": {"module": "icce_2027.model_extension_72.runner", "config": relative_config,
                          "stdout_stderr_destination": identity.log_path.as_posix(), "automatic_gpu_scheduling": False},
            "execution_attempt": {"suite_id": identity.suite_id, "attempt_id": reservation.attempt_id,
                                  "fresh_initialization": True, "resume": False, "warm_start": False},
            "prohibitions": {"original_results_modified": False, "old_checkpoint_reused": False,
                             "test_based_selection": False, "automatic_suite_aggregation": False},
        }
        atomic_write_json(run_directory / "provenance.json", provenance)
        print(f"RESULT {run_directory}", flush=True)
        lifecycle.transition("CUDA_PREFLIGHT")
        produced = run_training(run_directory=run_directory, identity=identity, split=split,
                                common=common, lifecycle=lifecycle, pre_run_provenance=provenance)
        produced.extend(("attempt.json", "scientific_start.json", "selector.json", "common_config.json",
                         "split_contract.json", "preflight_audit.json", "model_extension_freeze.json"))
        write_output_marker(run_directory, produced)
        write_complete(run_directory, lifecycle)
    except BaseException as error:
        if lifecycle is None:
            record_claimed_prepare_failure(run_directory, identity, UPDATES, error)
        else:
            lifecycle.fail(error)
        raise
    finally:
        reservation.release()
    print(f"RUN COMPLETE {identity.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
