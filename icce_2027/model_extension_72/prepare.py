"""Maintainer checks only: manifests and synthetic tensors, never corpus training."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tarfile
import time
import warnings

from leakage_72.src.io_utils import atomic_write_json, sha256_file, utc_now
from .core import (PROJECT_ROOT, SUITE_ROOT, MODELS, CONDITIONS, FOLDS, SEEDS, UPDATES,
                   Identity, config_catalog, load_common, split_signature, common_hashes)
from .freeze import (FREEZE_PATH, EVIDENCE_PATHS, read_json, runtime_signature,
                     source_hashes, verify_freeze, verify_snapshot)


def execution_hashes() -> dict:
    return {path: digest for path, digest in source_hashes().items()
            if (path.endswith(".py") and "/tests/" not in path and
                not path.endswith(("/commands.py", "/status.py"))) or
            path.endswith((".yaml", "assets/manifest.json", "frozen_assets.json", "upstream_binding.json"))}


def _record(name: str, value: dict) -> None:
    if FREEZE_PATH.exists():
        raise ValueError("preparation is sealed; no evidence may be overwritten")
    atomic_write_json(SUITE_ROOT / "evidence" / name, value)


def _audit_fold(fold: int) -> dict:
    """Rebuild nine unique pools; bind each identical selector to both models."""
    import numpy as np
    from leakage_72.src.constants import A2_P1T_SAMPLER_CONTRACT_ID
    from leakage_72.src.manifests import FrozenRepository
    from leakage_72.src.sampler import FixedUpdateSampler, SamplerBinding
    from .core import load_selector

    repository = FrozenRepository()
    verification = repository.verify()
    original_audit = repository.audit_all()
    ancestor = read_json(PROJECT_ROOT / "icce_2027/long_budget_36/evidence/preflight.json")
    if ancestor["frozen_assets"] != verification:
        raise ValueError("public assets differ from the completed DeepLab block")
    runs = {}
    positive_w, test_w, test_keys = set(), set(), set()
    for seed in SEEDS:
        reference = None
        for condition in CONDITIONS:
            selectors = [load_selector(SUITE_ROOT / "configs" / name / f"{condition}_fold{fold}.yaml")
                         for name in MODELS]
            if any(config.as_selector() != selectors[0].as_selector() for config in selectors):
                raise ValueError("model selectors disagree on model-independent data")
            # FrozenRepository uses the family/condition/fold payload, not the
            # model directory. Its unchanged source is included in the freeze.
            split = repository.materialize(selectors[0], seed)
            signature = split_signature(split)
            sampler = FixedUpdateSampler(len(split.train), 16, UPDATES,
                SamplerBinding.for_seed(A2_P1T_SAMPLER_CONTRACT_ID, fold, seed))
            order, remaining, epoch = [], UPDATES, 0
            while remaining:
                batches = list(sampler.epoch(epoch, remaining))
                values = [index for batch in batches for index in batch]
                if len(values) != len(set(values)):
                    raise ValueError("within-epoch samples must be without replacement")
                order.extend(values)
                remaining -= len(batches)
                epoch += 1
            if len(order) != 160_000 or epoch != 5:
                raise ValueError("10k schedule must process 160k examples in five touched epochs")
            digest = hashlib.sha256(np.asarray(order, dtype="<i8").tobytes()).hexdigest()
            layout = signature["sampling_layout"]
            matched = (digest, layout["common_base_ordered_pair_key_sha256"],
                       layout["exposure_owner_ordered_sha256"], signature["test"], signature["validation_monitor"])
            if reference is None:
                reference = matched
            elif reference != matched:
                raise ValueError("matched schedule/support differs across conditions")
            previous = ancestor["runs"][f"long10k_{condition}_fold{fold}_seed{seed}"]
            if previous["split"] != signature or previous["scheduled_index_sha256_le_int64"] != digest:
                raise ValueError("new suite does not reproduce previous pools and schedules")
            positive_w.update(signature["test"]["reference_positive_work_groups"])
            test_w.update(r.work_id for r in split.test)
            test_keys.update(r.pair_key for r in split.test)
            for model_name in MODELS:
                identity = Identity(model_name, condition, fold, seed)
                runs[identity.name] = {"identity": identity.as_dict(), "split": signature,
                    "sampler": sampler.provenance(), "scheduled_index_sha256_le_int64": digest,
                    "same_as_completed_deeplab_pool_and_schedule": True,
                    "model_independent_selector_payload_verified": True}
                print(f"AUDIT PASS {identity.name}", flush=True)
    return {"runs": runs, "positive_w": positive_w, "test_w": test_w, "test_keys": test_keys,
            "frozen_assets": verification, "ancestor_audit": original_audit}


def audit() -> None:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from .assets import verify_assets

    config_catalog()
    source_before = execution_hashes()
    assets_before = verify_assets()
    runs, positive_w, test_w, test_keys = {}, set(), set(), set()
    verification = original_audit = None
    # CPU-only manifest reconstruction. This never schedules GPU training.
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as executor:
        for result in executor.map(_audit_fold, FOLDS):
            if verification is None:
                verification, original_audit = result["frozen_assets"], result["ancestor_audit"]
            elif verification != result["frozen_assets"] or original_audit != result["ancestor_audit"]:
                raise ValueError("manifest audit differs between fold workers")
            if runs.keys() & result["runs"].keys():
                raise ValueError("duplicate audited identity")
            runs.update(result["runs"])
            positive_w.update(result["positive_w"])
            test_w.update(result["test_w"])
            test_keys.update(result["test_keys"])
    if (len(runs), len(test_w), len(positive_w), len(test_keys)) != (72, 48, 45, 6060):
        raise ValueError("72-run / 48-W / 45-positive-W / 6060-frame support mismatch")
    if execution_hashes() != source_before or verify_assets() != assets_before:
        raise ValueError("source/assets changed during data preparation")
    _record("preflight.json", {"status": "PASS", "created_at": utc_now(), "runs": runs,
        "frozen_assets": verification, "ancestor_audit": original_audit,
        "unique_model_independent_pools_materialized": 36,
        "model_selector_bindings_verified": 72, "cpu_manifest_workers": 4,
        "common_canonical_sha256": common_hashes(), "execution_source_sha256": source_before,
        "runtime": runtime_signature(), "model_assets": assets_before,
        "training_performed": False, "inference_performed": False, "image_decoded": False})


def cuda_smoke(gpu: int) -> None:
    import torch
    from leakage_72.src.losses import SafeCrossEntropyDiceLoss
    from leakage_72.src.training import (seed_everything, _assert_optimizer_complete,
        _assert_finite_gradients, _assert_finite_parameters, _state_digest)
    from .models import build_model
    from .assets import verify_assets
    from .runner import validate_environment

    validate_environment(gpu)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("one BF16 CUDA device required for synthetic preparation")
    rows = {}
    for model_name in MODELS:
        common = load_common(model_name)
        initialization = {}
        # Construct every seed twice; conditions/folds never reach the builder.
        # These CPU checks produce hashes only and do not decode source data.
        for seed in SEEDS:
            hashes = []
            for _ in range(2):
                seed_everything(seed, deterministic_warn_only=True)
                probe, _ = build_model(model_name, pretrained=True)
                hashes.append(_state_digest(probe))
                del probe
            if hashes[0] != hashes[1]:
                raise ValueError("same-seed initialization is not repeatable")
            initialization[str(seed)] = hashes[0]
        if len(set(initialization.values())) != len(SEEDS):
            raise ValueError("fresh decoder initialization does not vary across seeds")
        seed_everything(17, deterministic_warn_only=True)
        model, provenance = build_model(model_name, pretrained=True)
        if _state_digest(model) != initialization["17"]:
            raise ValueError("CUDA smoke initialization differs from the checked source")
        model.to("cuda:0").train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        _assert_optimizer_complete(model, optimizer)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0., 1.-step/UPDATES)**0.9)
        criterion = SafeCrossEntropyDiceLoss(class_weights=torch.ones(3)).to("cuda:0")
        rgb = torch.randn(16, 3, 480, 640, device="cuda:0")
        target = torch.zeros(16, 480, 640, dtype=torch.long, device="cuda:0")
        target[:, 20:80, 30:90] = 1
        target[:, 110:115, 220:225] = 2
        target[:, :4] = 255
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(rgb)
                loss = criterion(logits, target)
            if logits.shape != (16, 3, 480, 640) or not torch.isfinite(loss):
                raise ValueError("invalid synthetic output or loss")
            loss.backward()
            _assert_finite_gradients(model)
            if any(parameter.grad is None for parameter in model.parameters() if parameter.requires_grad):
                raise ValueError("a trainable model parameter received no synthetic gradient")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise ValueError("non-finite synthetic gradient norm")
            optimizer.step()
            scheduler.step()
            _assert_finite_parameters(model)
            model.eval()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                evaluation_logits = model(rgb[:1])
            if evaluation_logits.shape != (1, 3, 480, 640) or not torch.isfinite(evaluation_logits).all():
                raise ValueError("synthetic evaluation forward failed")
        torch.cuda.synchronize()
        rows[model_name] = {"status": "PASS", "shape": [16, 3, 480, 640],
            "precision": "bfloat16", "model_training_mode": True, "synthetic_optimizer_updates": 1,
            "corpus_access": False, "corpus_training": False, "corpus_inference": False,
            "checkpoint_written": False, "synthetic_loss": float(loss.detach().cpu()),
            "gradient_tensors": sum(p.grad is not None for p in model.parameters()),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            "smoke_wall_seconds_not_training_runtime_estimate": time.perf_counter() - started,
            "model_provenance": provenance, "initialization_by_seed": initialization,
            "warnings": sorted({str(w.message) for w in captured})}
        print(f"SYNTHETIC CUDA PASS {model_name} batch=16 shape=480x640 corpus_training=false", flush=True)
        del model, optimizer, scheduler, criterion, rgb, target, logits, loss, evaluation_logits
        gc.collect()
        torch.cuda.empty_cache()
    _record("cuda_smoke.json", {"status": "PASS", "created_at": utc_now(),
        "physical_gpu": gpu, "gpu_name": torch.cuda.get_device_name(), "models": rows,
        "runtime": runtime_signature(), "model_assets": verify_assets(),
        "common_canonical_sha256": common_hashes(), "execution_source_sha256": execution_hashes()})


def seal() -> None:
    if FREEZE_PATH.exists():
        verify_freeze()
        print("EXISTING FREEZE PASS; unchanged")
        return
    from .assets import verify_assets
    from .commands import main as check_commands
    config_catalog()
    check_commands(["--check"])
    preflight = read_json(SUITE_ROOT / "evidence/preflight.json")
    smoke = read_json(SUITE_ROOT / "evidence/cuda_smoke.json")
    tests = read_json(SUITE_ROOT / "evidence/tests.json")
    for evidence in (preflight, smoke):
        if evidence.get("status") != "PASS" or evidence.get("execution_source_sha256") != execution_hashes():
            raise ValueError("execution source changed after preparation checks")
        if evidence.get("runtime") != runtime_signature() or evidence.get("common_canonical_sha256") != common_hashes():
            raise ValueError("recipe/runtime changed after preparation")
        if evidence.get("model_assets") != verify_assets():
            raise ValueError("model assets changed after preparation")
    hashes = source_hashes()
    if tests.get("status") != "PASS" or tests.get("source_sha256") != hashes:
        raise ValueError("tests must pass against final scientific source")
    if any((SUITE_ROOT / "runs").rglob("scientific_start.json")):
        raise ValueError("cannot first freeze a suite after scientific training starts")
    snapshot = SUITE_ROOT / "evidence/source_snapshot.tar.gz"
    with tarfile.open(snapshot, "x:gz") as archive:
        for relative in sorted(hashes):
            archive.add(PROJECT_ROOT / relative, arcname=relative, recursive=False)
    verify_snapshot(snapshot, hashes)
    record = {"schema_version": "1.0", "gate": "PASS", "created_at": utc_now(),
        "scientific_status": "post_result_planned_model_replication",
        "user_authorization": "2026-09-27: add two RGB models, each A/E1000/X x 4 folds x 3 seeds; prepare code and manual commands; user launches training",
        "models": list(MODELS), "optimizer_updates": UPDATES, "scheduler_horizon_updates": UPDATES,
        "run_count": 72, "source_sha256": hashes, "common_canonical_sha256": common_hashes(),
        "runtime": runtime_signature(), "model_assets": verify_assets(),
        "evidence_sha256": {p: sha256_file(SUITE_ROOT / p) for p in sorted(EVIDENCE_PATHS)},
        "training_started_by_preparation": False, "commands_excluded_from_scientific_freeze": True}
    FREEZE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FREEZE_PATH.open("x", encoding="utf-8") as output:
        json.dump(record, output, ensure_ascii=False, indent=2, sort_keys=True)
        output.write("\n")
    verify_freeze()
    print("FREEZE PASS: 72 identities ready for user launch; corpus training not started", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit", action="store_true")
    group.add_argument("--cuda-smoke", action="store_true")
    group.add_argument("--freeze", action="store_true")
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1, 2, 3), default=3)
    args = parser.parse_args(argv)
    if FREEZE_PATH.exists() and not args.freeze:
        raise ValueError("this preparation is already sealed")
    if args.audit:
        audit()
    elif args.cuda_smoke:
        cuda_smoke(args.physical_gpu)
    else:
        seal()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
