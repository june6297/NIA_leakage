"""Maintainer preparation: manifests, synthetic CUDA, then a sealed source freeze.

Never runs corpus training/inference or reads existing performance results.
The user does not need to invoke this module to start a prepared experiment.
"""
from __future__ import annotations

import argparse
import json
import os
import tarfile
import warnings
from pathlib import Path

from leakage_72.src.io_utils import atomic_write_json, canonical_json_sha256, sha256_file, utc_now
from .core import (PROJECT_ROOT, SUITE_ROOT, CONDITIONS, FOLDS, SEEDS, UPDATES,
                   Identity, config_catalog, expected_common, load_common, split_signature)
from .freeze import FREEZE_PATH, read_json, runtime_signature, source_hashes, verify_freeze, verify_snapshot


def execution_hashes() -> dict:
    values = source_hashes()
    return {p: h for p, h in values.items() if p.startswith("leakage_72/") or p in
            ("icce_2027/__init__.py", "icce_2027/long_budget_36/__init__.py",
             "icce_2027/long_budget_36/core.py", "icce_2027/long_budget_36/runner.py",
             "icce_2027/long_budget_36/prepare.py", "icce_2027/long_budget_36/freeze.py")}


def _record(name: str, value: dict) -> None:
    if FREEZE_PATH.exists():
        raise ValueError("preparation is sealed; existing freeze/evidence will not be overwritten")
    atomic_write_json(SUITE_ROOT / "evidence" / name, value)


def audit() -> None:
    import hashlib
    import numpy as np
    from leakage_72.src.constants import A2_P1T_SAMPLER_CONTRACT_ID
    from leakage_72.src.manifests import FrozenRepository
    from leakage_72.src.sampler import FixedUpdateSampler, SamplerBinding
    from leakage_72.src.models import PINNED_IMAGENET_CHECKPOINT, PINNED_IMAGENET_SHA256

    common = load_common()
    configs = {(c.variant, c.fold): c for c in config_catalog()}
    repository = FrozenRepository()
    verification = repository.verify()
    original_audit = repository.audit_all()
    pretrained = sha256_file(PINNED_IMAGENET_CHECKPOINT)
    if pretrained != PINNED_IMAGENET_SHA256:
        raise ValueError("pinned ImageNet asset drift")
    runs = {}
    positive_w, test_w, test_keys = set(), set(), set()
    for fold in FOLDS:
        for seed in SEEDS:
            reference = None
            for condition in CONDITIONS:
                identity = Identity(condition, fold, seed)
                split = repository.materialize(configs[(condition, fold)], seed)
                signature = split_signature(split)
                sampler = FixedUpdateSampler(len(split.train), 16, UPDATES,
                    SamplerBinding.for_seed(A2_P1T_SAMPLER_CONTRACT_ID, fold, seed))
                order = []
                remaining, epoch = UPDATES, 0
                while remaining:
                    batches = list(sampler.epoch(epoch, remaining))
                    values = [index for batch in batches for index in batch]
                    if len(values) != len(set(values)):
                        raise ValueError("within-epoch sampling must be without replacement")
                    order.extend(values)
                    remaining -= len(batches)
                    epoch += 1
                if len(order) != 160_000 or epoch != 5:
                    raise ValueError("10k schedule must process 160,000 examples across five epochs")
                old_sampler = FixedUpdateSampler(len(split.train), 16, 2000, sampler.binding)
                old_prefix = [i for batch in old_sampler.epoch(0, 2000) for i in batch]
                if order[:32000] != old_prefix:
                    raise ValueError("first 2,000 sampled batches changed from the original contract")
                digest = hashlib.sha256(np.asarray(order, dtype="<i8").tobytes()).hexdigest()
                layout = signature["sampling_layout"]
                matched = (digest, layout["common_base_ordered_pair_key_sha256"],
                           layout["exposure_owner_ordered_sha256"], signature["test"], signature["validation_monitor"])
                if reference is None:
                    reference = matched
                elif matched != reference:
                    raise ValueError("condition-independent multiepoch matched schedule drift")
                positive_w.update(signature["test"]["reference_positive_work_groups"])
                test_w.update(r.work_id for r in split.test)
                test_keys.update(r.pair_key for r in split.test)
                runs[identity.name] = {"identity": identity.as_dict(), "split": signature,
                    "sampler": sampler.provenance(), "scheduled_index_sha256_le_int64": digest,
                    "first_2000_sampler_prefix_preserved": True}
                print(f"AUDIT PASS {identity.name} train={len(split.train)} test={len(split.test)} epochs=5", flush=True)
    if (len(runs), len(test_w), len(positive_w), len(test_keys)) != (36, 48, 45, 6060):
        raise ValueError("36-run / 48-W / 45-positive-W / 6060-frame support mismatch")
    _record("preflight.json", {"status": "PASS", "created_at": utc_now(), "runs": runs,
        "frozen_assets": verification, "ancestor_audit": original_audit,
        "common_canonical_sha256": canonical_json_sha256(common.raw),
        "execution_source_sha256": execution_hashes(), "runtime": runtime_signature(),
        "pretrained": {"path": str(PINNED_IMAGENET_CHECKPOINT), "sha256": pretrained},
        "training_performed": False, "inference_performed": False, "image_decoded": False})


def cuda_smoke(gpu: int) -> None:
    import torch
    from leakage_72.src.models import build_model
    from leakage_72.src.losses import SafeCrossEntropyDiceLoss
    from leakage_72.src.training import seed_everything, _assert_optimizer_complete, _assert_finite_gradients, _assert_finite_parameters
    from .runner import validate_environment

    validate_environment(gpu)
    common = load_common()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("one BF16 CUDA device required for the preparation smoke")
    seed_everything(17, deterministic_warn_only=True)
    model, provenance = build_model("rgb", pretrained=True)
    model.to("cuda:0").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    _assert_optimizer_complete(model, optimizer)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0., 1.-step/UPDATES)**0.9)
    criterion = SafeCrossEntropyDiceLoss(class_weights=torch.ones(3)).to("cuda:0")
    # Full configured shape verifies BatchNorm training, BF16, loss, gradient,
    # clipping and one synthetic optimizer update. No source image is opened.
    rgb = torch.randn(16, 3, 480, 640, device="cuda:0")
    target = torch.zeros(16, 480, 640, dtype=torch.long, device="cuda:0")
    target[:, 20:80, 30:90] = 1
    target[:, 110:115, 220:225] = 2
    target[:, :4] = 255
    torch.cuda.reset_peak_memory_stats()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(rgb)
            loss = criterion(logits, target)
        if logits.shape != (16, 3, 480, 640) or not torch.isfinite(loss):
            raise ValueError("invalid synthetic output or loss")
        loss.backward()
        _assert_finite_gradients(model)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not torch.isfinite(norm):
            raise ValueError("non-finite synthetic gradient norm")
        optimizer.step()
        scheduler.step()
        _assert_finite_parameters(model)
    torch.cuda.synchronize()
    _record("cuda_smoke.json", {"status": "PASS", "created_at": utc_now(),
        "physical_gpu": gpu, "gpu_name": torch.cuda.get_device_name(), "shape": [16, 3, 480, 640],
        "precision": "bfloat16", "model_training_mode": True, "synthetic_optimizer_updates": 1,
        "corpus_access": False, "corpus_training": False, "corpus_inference": False, "checkpoint_written": False,
        "synthetic_loss": float(loss.detach().cpu()), "gradient_tensors": sum(p.grad is not None for p in model.parameters()),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(), "pretrained": provenance["initialization"],
        "warnings": sorted({str(w.message) for w in captured}), "runtime": runtime_signature(),
        "common_canonical_sha256": canonical_json_sha256(common.raw), "execution_source_sha256": execution_hashes()})
    print("SYNTHETIC CUDA PASS batch=16 shape=480x640 corpus_training=false", flush=True)


def seal() -> None:
    if FREEZE_PATH.exists():
        verify_freeze()
        print("EXISTING FREEZE PASS; unchanged")
        return
    from .commands import main as check_commands
    common = load_common()
    config_catalog()
    check_commands(["--check"])
    preflight = read_json(SUITE_ROOT / "evidence/preflight.json")
    smoke = read_json(SUITE_ROOT / "evidence/cuda_smoke.json")
    tests = read_json(SUITE_ROOT / "evidence/tests.json")
    for evidence in (preflight, smoke):
        if evidence.get("status") != "PASS" or evidence.get("execution_source_sha256") != execution_hashes() or evidence.get("runtime") != runtime_signature():
            raise ValueError("execution source/runtime changed after preparation checks")
        if evidence.get("common_canonical_sha256") != canonical_json_sha256(common.raw):
            raise ValueError("recipe changed after preparation")
    hashes = source_hashes()
    if tests.get("status") != "PASS" or tests.get("source_sha256") != hashes:
        raise ValueError("tests must pass against the final scientific source")
    if any((SUITE_ROOT / "runs").rglob("scientific_start.json")):
        raise ValueError("cannot first freeze a suite after scientific training starts")
    snapshot = SUITE_ROOT / "evidence/source_snapshot.tar.gz"
    with tarfile.open(snapshot, "x:gz") as archive:
        for relative in sorted(hashes):
            archive.add(PROJECT_ROOT / relative, arcname=relative, recursive=False)
    verify_snapshot(snapshot, hashes)
    evidence_paths = ("evidence/preflight.json", "evidence/cuda_smoke.json", "evidence/tests.json", "evidence/source_snapshot.tar.gz")
    record = {"schema_version": "1.0", "gate": "PASS", "created_at": utc_now(),
        "scientific_status": "post_result_planned_budget_and_scheduler_sensitivity",
        "user_authorization": "2026-09-12: implement the proposed 36 fresh 10000-update runs and all manual nohup commands; user launches training",
        "optimizer_updates": UPDATES, "scheduler_horizon_updates": UPDATES, "run_count": 36,
        "source_sha256": hashes, "common_canonical_sha256": canonical_json_sha256(common.raw),
        "runtime": runtime_signature(), "evidence_sha256": {p: sha256_file(SUITE_ROOT / p) for p in evidence_paths},
        "training_started_by_preparation": False, "commands_excluded_from_scientific_freeze": True}
    FREEZE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FREEZE_PATH.open("x", encoding="utf-8") as output:
        json.dump(record, output, ensure_ascii=False, indent=2, sort_keys=True)
        output.write("\n")
    verify_freeze()
    print("FREEZE PASS: 36 identities ready for user launch; training not started", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit", action="store_true")
    group.add_argument("--cuda-smoke", action="store_true")
    group.add_argument("--freeze", action="store_true")
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1, 2, 3), default=1)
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
