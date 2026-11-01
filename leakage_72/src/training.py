"""Fixed-update, terminal-checkpoint training and terminal-only evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .common import CommonConfig
from .data import (
    Leakage72Dataset,
    SynchronizedRGBIRMaskTransform,
    TransformConfig,
)
from .io_utils import (
    AtomicGzipJsonlWriter,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    ordered_sequence_sha256,
    read_gzip_jsonl,
    sha256_file,
    utc_now,
)
from .lifecycle import RunLifecycle
from .losses import SafeCrossEntropyDiceLoss
from .metadata import MetadataPreprocessor
from .metrics import WorkGroupConfusion
from .models import build_model
from .provenance import capture_cuda_runtime
from .run_identity import RunIdentity
from .sampler import FixedUpdateSampler, SamplerBinding
from .statistics import fit_w_balanced_f1_threshold


def seed_everything(seed: int, *, deterministic_warn_only: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(
        True, warn_only=bool(deterministic_warn_only)
    )
    torch.backends.cudnn.benchmark = False
    if (
        torch.are_deterministic_algorithms_enabled() is not True
        or torch.is_deterministic_algorithms_warn_only_enabled()
        is not bool(deterministic_warn_only)
    ):
        raise RuntimeError("requested deterministic algorithm policy was not applied")


def _augmentation_base_seed(*values: Any) -> int:
    payload = "|".join(str(value) for value in values).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _seed_worker(_: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _state_digest(module: nn.Module, prefixes: Sequence[str] | None = None) -> str:
    digest = hashlib.sha256()
    selected = 0
    for name, tensor in sorted(module.state_dict().items()):
        if prefixes is not None and not any(name.startswith(prefix) for prefix in prefixes):
            continue
        selected += 1
        name_payload = name.encode("utf-8")
        digest.update(len(name_payload).to_bytes(8, "big"))
        digest.update(name_payload)
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    if selected == 0:
        raise RuntimeError("No model state matched the initialization digest")
    return digest.hexdigest()


def _transform(common: CommonConfig, *, training: bool) -> SynchronizedRGBIRMaskTransform:
    data = common.data
    return SynchronizedRGBIRMaskTransform(
        TransformConfig(
            width=int(data["width"]),
            height=int(data["height"]),
            training=training,
            horizontal_flip_probability=(
                float(data["horizontal_flip_probability"]) if training else 0.0
            ),
            brightness_jitter=float(data["rgb_brightness_jitter"]) if training else 0.0,
            contrast_jitter=float(data["rgb_contrast_jitter"]) if training else 0.0,
            rgb_mean=tuple(float(value) for value in data["rgb_mean"]),
            rgb_std=tuple(float(value) for value in data["rgb_std"]),
            ir_mean=tuple(float(value) for value in data["ir_mean"]),
            ir_std=tuple(float(value) for value in data["ir_std"]),
        )
    )


def _model_inputs(
    batch: Mapping[str, Any], input_mode: str, device: torch.device
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    rgb = batch.get("rgb")
    target = batch.get("mask")
    if not isinstance(rgb, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("Batch must contain RGB and mask tensors")
    if not torch.isfinite(rgb).all():
        raise FloatingPointError("Non-finite RGB input")
    arguments: dict[str, torch.Tensor] = {}
    if input_mode == "rgb_meta5":
        metadata = batch.get("metadata")
        if not isinstance(metadata, torch.Tensor) or metadata.ndim != 2:
            raise TypeError("rgb_meta5 batch lacks a metadata matrix")
        if not torch.isfinite(metadata).all():
            raise FloatingPointError("Non-finite metadata input")
        arguments["metadata"] = metadata.to(device, non_blocking=True)
    elif input_mode == "rgb_global_ir":
        ir = batch.get("ir")
        if not isinstance(ir, torch.Tensor) or ir.ndim != 4:
            raise TypeError("rgb_global_ir batch lacks an IR tensor")
        if not torch.isfinite(ir).all():
            raise FloatingPointError("Non-finite IR input")
        arguments["ir"] = ir.to(device, non_blocking=True)
    return (
        rgb.to(device, non_blocking=True),
        arguments,
        target.to(device, non_blocking=True),
    )


def _assert_finite_gradients(model: nn.Module) -> None:
    observed = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        observed += 1
        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Non-finite gradient: {name}")
    if observed == 0:
        raise RuntimeError("No trainable parameter received a gradient")


def _assert_finite_parameters(model: nn.Module) -> None:
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(f"Non-finite model parameter: {name}")


def _assert_optimizer_complete(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    observed = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    if expected != observed:
        raise RuntimeError("Optimizer parameter set differs from trainable model parameters")


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _per_work_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("Per-W result cannot be empty")
    output: list[dict[str, Any]] = []
    for row in rows:
        value = dict(row)
        value["confusion"] = json.dumps(value["confusion"], separators=(",", ":"))
        output.append(value)
    atomic_write_csv(path, tuple(output[0]), output)


@torch.inference_mode()
def _evaluate(
    *,
    model: nn.Module,
    records: Sequence[Any],
    common: CommonConfig,
    input_mode: str,
    metadata_preprocessor: MetadataPreprocessor | None,
    device: torch.device,
    seed: int,
    label: str,
    summary_directory: Path,
    component_connectivity: int,
    frame_event_threshold: float | None,
    primary_centroid_tolerance_pixels: float,
    centroid_sensitivity_tolerances_pixels: Sequence[float],
    component_size_strata: Sequence[tuple[str, int, int | None]],
    expected_reference_positive_work_groups: Sequence[str],
    expected_zero_positive_work_groups: Sequence[str],
) -> dict[str, Any]:
    dataset = Leakage72Dataset(
        records,
        _transform(common, training=False),
        input_mode=input_mode,
        metadata_preprocessor=metadata_preprocessor,
        base_seed=seed,
    )
    batch_size = int(common.training["evaluation_batch_size"])
    workers = int(common.training["num_workers"])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=False,
        drop_last=False,
    )
    class_weights = torch.tensor(common.loss["class_weights"], dtype=torch.float32)
    loss_function = SafeCrossEntropyDiceLoss(
        ignore_index=int(common.loss["ignore_index"]),
        cross_entropy_weight=float(common.loss["cross_entropy_weight"]),
        dice_weight=float(common.loss["dice_weight"]),
        class_weights=class_weights,
    ).to(device)
    model.eval()
    losses: list[float] = []
    examples = 0
    started = time.perf_counter()
    print(f"{label} START frames={len(dataset)} W={len({record.work_id for record in dataset.records})}", flush=True)
    frame_summary_path = summary_directory / "per_frame.jsonl.gz"
    component_summary_path = summary_directory / "per_component_frame.jsonl.gz"
    with AtomicGzipJsonlWriter(frame_summary_path) as frame_writer, AtomicGzipJsonlWriter(
        component_summary_path
    ) as component_writer:
        accumulator = WorkGroupConfusion(
            ignore_index=int(common.loss["ignore_index"]),
            component_connectivity=component_connectivity,
            frame_event_threshold=frame_event_threshold,
            primary_centroid_tolerance_pixels=primary_centroid_tolerance_pixels,
            centroid_sensitivity_tolerances_pixels=centroid_sensitivity_tolerances_pixels,
            size_strata=component_size_strata,
            retain_compact_summaries=False,
            frame_summary_sink=frame_writer.write,
            component_summary_sink=component_writer.write,
        )
        for batch_index, batch in enumerate(loader, start=1):
            rgb, context, target = _model_inputs(batch, input_mode, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(rgb, **context)
                loss = loss_function(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {label.lower()} loss")
            accumulator.update(
                logits,
                target,
                list(batch["work_id"]),
                list(batch["pair_key"]),
            )
            losses.append(float(loss.detach().cpu()))
            examples += int(rgb.shape[0])
            if batch_index % 100 == 0 or examples == len(dataset):
                print(
                    f"{label} batch={batch_index} frames={examples}/{len(dataset)}",
                    flush=True,
                )
        if frame_writer.rows_written != examples or component_writer.rows_written != examples:
            raise RuntimeError(f"{label} compact summary row count changed")
    if examples != len(dataset) or not losses:
        raise RuntimeError(f"{label} did not consume its exact fixed support")
    result = accumulator.compute()
    result["raw_confusion_state"] = accumulator.state_dict()
    result["summary"].update(
        {
            "mean_loss": float(np.mean(losses)),
            "frame_count": examples,
            "batch_count": len(losses),
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    expected_work_ids = {str(record.work_id) for record in records}
    observed_work_ids = {str(row["work_id"]) for row in result["per_work"]}
    if expected_work_ids != observed_work_ids:
        raise RuntimeError(f"{label} W support changed during evaluation")
    observed_positive = sorted(
        str(row["work_id"])
        for row in result["per_work"]
        if bool(row["abnormal_reference_positive"])
    )
    observed_zero = sorted(
        str(row["work_id"])
        for row in result["per_work"]
        if not bool(row["abnormal_reference_positive"])
    )
    if observed_positive != sorted(expected_reference_positive_work_groups):
        raise RuntimeError(
            f"{label} reference-positive W disagree with frozen split lineage"
        )
    if observed_zero != sorted(expected_zero_positive_work_groups):
        raise RuntimeError(
            f"{label} zero-positive W disagree with frozen split lineage"
        )
    print(
        f"{label} DONE frames={examples} "
        f"W_macro_abnormal_IoU={result['summary']['W_macro_pooled_abnormal_IoU']:.8f}",
        flush=True,
    )
    return result


def run_training(
    *,
    run_directory: Path,
    identity: RunIdentity,
    split: Any,
    common: CommonConfig,
    lifecycle: RunLifecycle,
    pre_run_provenance: Mapping[str, Any],
) -> list[str]:
    """Execute one already-authorized member; caller owns failures and completion."""

    updates = common.require_frozen_budget()
    endpoint_contract = common.require_frozen_evaluation_contract()
    component_contract = endpoint_contract["component"]
    component_size_strata = tuple(
        (
            str(row["name"]),
            int(row["minimum"]),
            int(row["maximum"]) if row["maximum"] is not None else None,
        )
        for row in endpoint_contract["size_strata"]["bins_inclusive_pixels"]
    )
    if lifecycle.total_updates != updates:
        raise RuntimeError("Lifecycle/common update budget mismatch")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The selected physical GPU is not exposed as exactly cuda:0")
    device = torch.device("cuda:0")
    seed_everything(
        identity.seed,
        deterministic_warn_only=bool(
            common.training["deterministic_algorithms_warn_only"]
        ),
    )

    input_mode = "rgb" if identity.family == "leakage" else identity.variant
    metadata_preprocessor: MetadataPreprocessor | None = None
    metadata_dimension: int | None = None
    produced: list[str] = ["provenance.json", "split_lineage.json"]
    if input_mode == "rgb_meta5":
        metadata_preprocessor = MetadataPreprocessor().fit(split.train)
        metadata_dimension = metadata_preprocessor.output_dimension
        atomic_write_json(
            run_directory / "metadata_preprocessing.json",
            metadata_preprocessor.state_dict(),
        )
        produced.append("metadata_preprocessing.json")

    model, model_provenance = build_model(
        input_mode,
        metadata_dim=metadata_dimension,
        pretrained=True,
    )
    model_provenance.update(
        {
            "created_at": utc_now(),
            "torch_version": torch.__version__,
            "rgb_common_initialization_sha256": _state_digest(
                model, prefixes=("backbone.", "classifier.")
            ),
            "full_initialization_sha256": _state_digest(model),
            "fresh_initialization": True,
            "warm_start": False,
        }
    )
    atomic_write_json(run_directory / "model_provenance.json", model_provenance)
    produced.append("model_provenance.json")
    model.to(device)

    training = common.training
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    _assert_optimizer_complete(model, optimizer)
    power = float(training["polynomial_power"])
    scheduler_horizon = int(training["scheduler_horizon_updates"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda update: max(
            0.0, 1.0 - update / scheduler_horizon
        ) ** power,
    )
    loss_function = SafeCrossEntropyDiceLoss(
        ignore_index=int(common.loss["ignore_index"]),
        cross_entropy_weight=float(common.loss["cross_entropy_weight"]),
        dice_weight=float(common.loss["dice_weight"]),
        class_weights=torch.tensor(common.loss["class_weights"], dtype=torch.float32),
    ).to(device)

    namespace = str(
        training[
            "sampler_namespace_leakage"
            if identity.family == "leakage"
            else "sampler_namespace_corrected"
        ]
    )
    replicate = (
        int(split.replicate)
        if split.replicate is not None
        else {17: 0, 29: 1, 41: 2}[identity.seed]
    )
    binding = SamplerBinding.for_seed(namespace, identity.fold, identity.seed)
    if binding.replicate != replicate:
        raise RuntimeError("Split pool replicate differs from model-seed binding")
    augmentation_seed = _augmentation_base_seed(
        namespace, identity.fold, replicate, identity.seed, "augmentation"
    )
    dataset = Leakage72Dataset(
        split.train,
        _transform(common, training=True),
        input_mode=input_mode,
        metadata_preprocessor=metadata_preprocessor,
        base_seed=augmentation_seed,
    )
    batch_size = int(training["batch_size"])
    sampler = FixedUpdateSampler(
        pool_size=len(dataset),
        batch_size=batch_size,
        total_updates=updates,
        binding=binding,
    )
    sampler_provenance = sampler.provenance()
    sampler_provenance.update(
        {
            "model_seed": identity.seed,
            "fold": identity.fold,
            "replicate": replicate,
            "augmentation_base_seed": augmentation_seed,
            "augmentation_seed_derivation": (
                "sha256(namespace|fold|replicate|model_seed|augmentation) first 64 bits"
            ),
        }
    )
    sampling_layout = dict(split.lineage["sampling_layout"])
    sampler_provenance["record_layout"] = sampling_layout
    if identity.family == "leakage":
        common_base_frames = int(sampling_layout["common_base_frames"])
        observed_common_hash = ordered_sequence_sha256(
            record.pair_key for record in dataset.records[:common_base_frames]
        )
        if observed_common_hash != sampling_layout["common_base_ordered_pair_key_sha256"]:
            raise RuntimeError("Dataset reordered the C3 common-base sampler prefix")
    else:
        observed_train_order = ordered_sequence_sha256(
            record.pair_key for record in dataset.records
        )
        if observed_train_order != sampling_layout["ordered_pair_key_sha256"]:
            raise RuntimeError("Dataset reordered the corrected paired sampler support")
    atomic_write_json(run_directory / "sampler_provenance.json", sampler_provenance)
    produced.append("sampler_provenance.json")

    # Complete the pre-run record only after logical cuda:0 is known and the
    # deterministic policy has been applied. This is still before the first
    # optimizer update, and it records no model result.
    physical_gpu = int(pre_run_provenance["runtime"]["physical_gpu_argument"])
    runtime_provenance = capture_cuda_runtime(physical_gpu)
    if runtime_provenance["bf16_supported"] is not True:
        raise RuntimeError("selected GPU does not support the frozen bfloat16 recipe")
    if (
        runtime_provenance["deterministic_algorithms"] is not True
        or runtime_provenance["deterministic_algorithms_warn_only"] is not True
    ):
        raise RuntimeError("runtime deterministic warn-only policy drifted")
    provenance_payload = dict(pre_run_provenance)
    provenance_payload["runtime"] = {
        **dict(pre_run_provenance["runtime"]),
        **runtime_provenance,
    }
    provenance_payload["run_binding"] = {
        "seed": identity.seed,
        "fold": identity.fold,
        "replicate": replicate,
        "sampler_contract_id": binding.contract_id,
        "sampler_seed_derivation": sampler_provenance["seed_binding"][
            "derivation"
        ],
        "augmentation_base_seed": augmentation_seed,
        "augmentation_seed_derivation": sampler_provenance[
            "augmentation_seed_derivation"
        ],
    }
    atomic_write_json(run_directory / "provenance.json", provenance_payload)
    pre_run_provenance = provenance_payload
    workers = int(training["num_workers"])
    log_interval = int(training["log_interval_updates"])
    history_path = run_directory / "training/history.jsonl"
    lifecycle.transition("TRAINING")
    print(
        f"TRAINING START run={identity.name} frames={len(dataset)} updates={updates} "
        f"batch={batch_size}",
        flush=True,
    )
    update = 0
    epoch = 0
    interval_losses: list[float] = []
    started = time.perf_counter()
    while update < updates:
        remaining = updates - update
        dataset.set_epoch(epoch)
        batch_sampler = sampler.epoch(epoch, remaining)
        epoch_batches = len(batch_sampler)
        loader_generator = torch.Generator().manual_seed(batch_sampler.seed)
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=False,
            worker_init_fn=_seed_worker,
            generator=loader_generator,
        )
        produced_batches = 0
        for batch in loader:
            produced_batches += 1
            rgb, context, target = _model_inputs(batch, input_mode, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(rgb, **context)
                loss = loss_function(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            _assert_finite_gradients(model)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["gradient_clip_norm"])
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError("Non-finite gradient norm")
            if update == 0:
                # This durable boundary distinguishes retryable pre-update/CUDA
                # attempts from the one scientific attempt. It is written before
                # the first parameter mutation, so an ambiguous crash fails closed.
                lifecycle.mark_scientific_start()
            optimizer.step()
            scheduler.step()
            update += 1
            interval_losses.append(float(loss.detach().cpu()))
            if update % log_interval == 0 or update == updates:
                _assert_finite_parameters(model)
                mean_loss = float(np.mean(interval_losses))
                learning_rate = float(optimizer.param_groups[0]["lr"])
                row = {
                    "event": "update",
                    "run": identity.name,
                    "update": update,
                    "total_updates": updates,
                    "epoch": epoch,
                    "mean_loss": mean_loss,
                    "learning_rate": learning_rate,
                    "gradient_norm": float(gradient_norm.detach().cpu()),
                    "recorded_at": utc_now(),
                }
                append_jsonl(history_path, row)
                lifecycle.update(
                    update,
                    mean_loss=mean_loss,
                    learning_rate=learning_rate,
                )
                print(
                    f"update {update}/{updates} loss={mean_loss:.6f} lr={learning_rate:.8g}",
                    flush=True,
                )
                interval_losses.clear()
        if produced_batches != epoch_batches:
            raise RuntimeError("DataLoader silently changed the fixed epoch batch count")
        epoch += 1
    if update != updates or lifecycle.last_update != updates:
        raise RuntimeError("Training did not end at the exact optimizer update budget")
    atomic_write_json(
        run_directory / "training/summary.json",
        {
            "run": identity.name,
            "optimizer_updates": update,
            "epochs_started": epoch,
            "training_frames_unique": len(dataset),
            "batch_size": batch_size,
            "elapsed_seconds": time.perf_counter() - started,
            "terminal_learning_rate": float(optimizer.param_groups[0]["lr"]),
            "silent_batch_skip": False,
            "sampler_contract_id": binding.contract_id,
            "processed_samples": updates * batch_size,
        },
    )
    produced.extend(("training/history.jsonl", "training/summary.json"))

    lifecycle.transition("CHECKPOINT")
    checkpoint_path = run_directory / "checkpoint/terminal.pt"
    _atomic_torch_save(
        checkpoint_path,
        {
            "schema_version": "1.0",
            "run": identity.name,
            "terminal_update": updates,
            "checkpoint_rule": "fixed_update_terminal_checkpoint",
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "sampler_provenance": sampler_provenance,
            "sampler_terminal_state": {
                "epochs_started": epoch,
                "updates_completed": update,
            },
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
            "pre_run_provenance": dict(pre_run_provenance),
            "model_provenance": model_provenance,
            "metadata_preprocessing": (
                metadata_preprocessor.state_dict()
                if metadata_preprocessor is not None
                else None
            ),
        },
    )
    produced.append("checkpoint/terminal.pt")
    print(
        f"CHECKPOINT terminal update={updates} sha256={sha256_file(checkpoint_path)}",
        flush=True,
    )

    lifecycle.transition("VALIDATION")
    validation = _evaluate(
        model=model,
        records=split.validation_monitor,
        common=common,
        input_mode=input_mode,
        metadata_preprocessor=metadata_preprocessor,
        device=device,
        seed=augmentation_seed,
        label="VALIDATION_MONITOR",
        summary_directory=run_directory / "validation",
        component_connectivity=int(endpoint_contract["component"]["connectivity"]),
        frame_event_threshold=None,
        primary_centroid_tolerance_pixels=float(
            component_contract["primary_tolerance_px"]
        ),
        centroid_sensitivity_tolerances_pixels=tuple(
            float(value) for value in component_contract["tolerance_sensitivity_px"]
        ),
        component_size_strata=component_size_strata,
        expected_reference_positive_work_groups=split.lineage[
            "validation_monitor"
        ]["reference_positive_work_groups"],
        expected_zero_positive_work_groups=split.lineage[
            "validation_monitor"
        ]["zero_positive_work_groups"],
    )
    validation["contract"] = {
        "population": "permanent_development_12w_paired",
        "terminal_only": True,
        "checkpoint_selection": False,
        "included_in_confirmatory_estimate": False,
        "endpoint_mechanics": endpoint_contract,
    }
    atomic_write_json(run_directory / "validation/metrics.json", validation)
    _per_work_csv(run_directory / "validation/per_w.csv", validation["per_work"])
    frame_event_threshold = fit_w_balanced_f1_threshold(
        read_gzip_jsonl(run_directory / "validation/per_frame.jsonl.gz")
    )
    frame_event_threshold["evaluation_contract_status"] = endpoint_contract[
        "decision_status"
    ]
    atomic_write_json(
        run_directory / "validation/frame_event_threshold.json",
        frame_event_threshold,
    )
    produced.extend(
        (
            "validation/metrics.json",
            "validation/per_w.csv",
            "validation/per_frame.jsonl.gz",
            "validation/per_component_frame.jsonl.gz",
            "validation/frame_event_threshold.json",
        )
    )

    lifecycle.transition("EVALUATION")
    evaluation = _evaluate(
        model=model,
        records=split.test,
        common=common,
        input_mode=input_mode,
        metadata_preprocessor=metadata_preprocessor,
        device=device,
        seed=augmentation_seed,
        label="EVALUATION",
        summary_directory=run_directory / "evaluation",
        component_connectivity=int(endpoint_contract["component"]["connectivity"]),
        frame_event_threshold=float(frame_event_threshold["threshold"]),
        primary_centroid_tolerance_pixels=float(
            component_contract["primary_tolerance_px"]
        ),
        centroid_sensitivity_tolerances_pixels=tuple(
            float(value) for value in component_contract["tolerance_sensitivity_px"]
        ),
        component_size_strata=component_size_strata,
        expected_reference_positive_work_groups=split.lineage["test"][
            "reference_positive_work_groups"
        ],
        expected_zero_positive_work_groups=split.lineage["test"][
            "zero_positive_work_groups"
        ],
    )
    evaluation["contract"] = {
        "population": "confirmatory_48w_fold_test",
        "terminal_checkpoint_only": True,
        "checkpoint_selection": False,
        "statistical_unit": "W",
        "endpoint_mechanics": endpoint_contract,
        "frame_event_threshold_source": "validation/frame_event_threshold.json",
        "size_strata_source": "approved_common_evaluation_block",
    }
    atomic_write_json(run_directory / "evaluation/metrics.json", evaluation)
    _per_work_csv(run_directory / "evaluation/per_w.csv", evaluation["per_work"])
    produced.extend(
        (
            "evaluation/metrics.json",
            "evaluation/per_w.csv",
            "evaluation/per_frame.jsonl.gz",
            "evaluation/per_component_frame.jsonl.gz",
        )
    )
    return produced
