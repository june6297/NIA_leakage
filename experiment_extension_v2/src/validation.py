"""No-training CPU/CUDA contract and efficiency evidence for the extension."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from leakage_72.src.efficiency import count_conv_linear_macs
from leakage_72.src.io_utils import (
    canonical_json_sha256,
    ordered_sequence_sha256,
    sequence_sha256,
    utc_now,
)
from leakage_72.src.losses import SafeCrossEntropyDiceLoss

from .common import CORE_ROOT, PROJECT_ROOT, load_core_common
from .configuration import discover_config_paths, validate_config_catalog
from .identity import planned_extension_identities
from .manifests import CoreFrozenRepository
from .models import build_model
from .provenance import project_source_hashes
from .split_contract import (
    SPLIT_CONTRACT_VERSION,
    validate_lineage_support_contract,
    validate_training_split_contract,
)


CPU_OUTPUT = CORE_ROOT / "evidence" / "cpu_contract_smoke.json"
CUDA_OUTPUT = CORE_ROOT / "evidence" / "cuda_contract_and_efficiency.json"
EXPECTED_CONDA_PREFIX = Path("/home/choi/anaconda3/envs/nia")
PHYSICAL_GPUS = (0, 1, 2, 3)


def _write_once(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as error:
        raise FileExistsError(f"evidence is append-only: {path}") from error
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _source_digest() -> str:
    return canonical_json_sha256(project_source_hashes())


def _require_canonical_nia() -> None:
    if os.environ.get("CONDA_DEFAULT_ENV") != "nia":
        raise RuntimeError("validation must execute inside conda environment nia")
    if os.environ.get("CONDA_PREFIX") != EXPECTED_CONDA_PREFIX.as_posix():
        raise RuntimeError("validation requires the canonical nia CONDA_PREFIX")
    expected_python = (EXPECTED_CONDA_PREFIX / "bin/python").resolve()
    if Path(sys.executable).resolve() != expected_python:
        raise RuntimeError("validation requires the canonical nia Python executable")


def _finite_loss(logits: Any, target: Any) -> Any:
    import torch

    loss_function = SafeCrossEntropyDiceLoss(
        ignore_index=255,
        cross_entropy_weight=1.0,
        dice_weight=1.0,
        class_weights=torch.ones(3, dtype=torch.float32),
    ).to(logits.device)
    loss = loss_function(logits, target)
    if not torch.isfinite(loss):
        raise FloatingPointError("synthetic loss is non-finite")
    return loss


def _state_tensor_versions(model: Any) -> tuple[int, ...]:
    """Track in-place model-state mutation without copying large checkpoints."""

    return tuple(
        tensor._version
        for tensor in (*tuple(model.parameters()), *tuple(model.buffers()))
    )


def cpu_contract_smoke() -> dict[str, Any]:
    import torch
    import torchvision
    import transformers

    _require_canonical_nia()
    common = load_core_common()
    configs = validate_config_catalog(discover_config_paths(CORE_ROOT / "configs"))
    identities = planned_extension_identities()
    repository = CoreFrozenRepository()
    verification = repository.verify()
    audit = repository.audit_all()
    # Materialize every selector/seed and validate the exact sealed-consumer seam
    # without decoding an image or claiming an execution attempt.
    samples: dict[str, Any] = {}
    split_contract_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    config_by_tuple = {config.full_tuple: config for config in configs}
    for identity in identities:
        config = config_by_tuple[identity.full_tuple[:-1]]
        support = repository.support_keys(config, identity.seed)
        lineage = repository.lineage(config, identity.seed)
        contract = validate_lineage_support_contract(lineage, support)
        split_contract_rows.append(
            {
                "config_id": config.config_id,
                "seed": identity.seed,
                "lineage_sha256": canonical_json_sha256(dict(lineage)),
                "contract_sha256": contract["canonical_sha256"],
            }
        )
        support_rows.append(
            {
                "identity": identity.as_scientific_dict(),
                "replicate": support.replicate,
                "support_contract": support.support_contract,
                "monitor_contract": support.monitor_contract,
                "sampling_layout": dict(support.sampling_layout),
                "train_count": len(support.train_keys),
                "train_set_sha256": sequence_sha256(support.train_keys),
                "train_ordered_sha256": ordered_sequence_sha256(support.train_keys),
                "monitor_count": len(support.monitor_keys),
                "monitor_set_sha256": sequence_sha256(support.monitor_keys),
                "monitor_ordered_sha256": ordered_sequence_sha256(
                    support.monitor_keys
                ),
                "test_count": len(support.test_keys),
                "test_set_sha256": sequence_sha256(support.test_keys),
                "test_ordered_sha256": ordered_sequence_sha256(support.test_keys),
            }
        )
    if len(split_contract_rows) != 150:
        raise RuntimeError("sealed-consumer split audit did not cover 150 identities")
    support_fingerprint = canonical_json_sha256(support_rows)
    if support_fingerprint != (
        "c81fb686be37d3a2dd8d53f49a263b439157d1750d26df1945cf3d3597f4b9af"
    ):
        raise RuntimeError("v2 support fingerprint differs from the approved v1 design")
    for block in ("p1t_matched", "p1t_natural", "p2_second_family", "p2s", "p0"):
        config = next(row for row in configs if row.block == block)
        split = repository.materialize(config, 17)
        validate_training_split_contract(split)
        samples[block] = {
            "train": len(split.train),
            "validation_monitor": len(split.validation_monitor),
            "test": len(split.test),
            "lineage_sha256": canonical_json_sha256(dict(split.lineage)),
        }

    torch.set_num_threads(1)
    model_rows: list[dict[str, Any]] = []
    common_rgb_hashes: dict[str, str] = {}
    for model_family, modes in (
        ("deeplabv3_resnet50", ("rgb",)),
        ("segformer_mit_b3", ("rgb", "rgb_meta5", "rgb_global_ir")),
    ):
        for mode in modes:
            torch.manual_seed(20260821)
            model, provenance = build_model(
                model_family,
                mode,
                metadata_dim=9 if mode == "rgb_meta5" else None,
                pretrained=False,
            )
            model.eval()
            state_versions = _state_tensor_versions(model)
            rgb = torch.randn(1, 3, 64, 64, requires_grad=False)
            kwargs: dict[str, Any] = {}
            if mode == "rgb_meta5":
                kwargs["metadata"] = torch.randn(1, 9)
            elif mode == "rgb_global_ir":
                kwargs["ir"] = torch.randn(1, 3, 48, 64)
            logits = model(rgb, **kwargs)
            if logits.shape != (1, 3, 64, 64) or not torch.isfinite(logits).all():
                raise RuntimeError("CPU synthetic model output contract failed")
            target = torch.randint(0, 3, (1, 64, 64), dtype=torch.long)
            loss = _finite_loss(logits, target)
            loss.backward()
            gradient_count = 0
            for parameter in model.parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    gradient_count += 1
                    if not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError("CPU smoke produced a non-finite gradient")
            if gradient_count == 0:
                raise RuntimeError("CPU smoke produced no gradients")
            if _state_tensor_versions(model) != state_versions:
                raise RuntimeError("CPU smoke mutated model state without an optimizer")
            common_hash = provenance["common_rgb_initialization"]["sha256"]
            if model_family == "segformer_mit_b3":
                common_rgb_hashes[mode] = common_hash
            model_rows.append(
                {
                    "model_family": model_family,
                    "input_mode": mode,
                    "model_mode": "eval_backward_contract_only",
                    "rgb_input_shape": list(rgb.shape),
                    "target_shape": list(target.shape),
                    "logit_shape": list(logits.shape),
                    "output_dtype": str(logits.dtype),
                    "loss": float(loss.detach()),
                    "finite_gradient_tensors": gradient_count,
                    "total_parameters": provenance["total_parameter_count"],
                    "common_rgb_initialization_sha256": common_hash,
                    "model_state_tensor_versions_unchanged": True,
                    "synthetic_input_only": True,
                    "optimizer_created": False,
                    "optimizer_step_performed": False,
                }
            )
            del model, logits, loss
    if len(set(common_rgb_hashes.values())) != 1:
        raise RuntimeError("SegFormer three-mode common RGB initialization differs")

    # Production checkpoint loading is tested without corpus inference.
    torch.manual_seed(20260821)
    production_model, production_provenance = build_model(
        "segformer_mit_b3", "rgb", pretrained=True
    )
    production_initialization = production_provenance["initialization"]
    if production_initialization.get("source_classifier_discarded") is not True:
        raise RuntimeError("ADE20K classifier-discard contract failed")
    extension_pretrained = audit["core222_extension_v2"]["pretrained_assets"]
    extension_pretrained_count = len(
        extension_pretrained["models"]["segformer_mit_b3"]["files"]
    )
    if extension_pretrained_count != 2:
        raise RuntimeError("SegFormer frozen config/checkpoint inventory changed")
    del production_model
    return {
        "schema_version": "1.0",
        "evidence_kind": "cpu_contract_smoke",
        "status": "PASS",
        "created_at": utc_now(),
        "runtime": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "transformers": str(transformers.__version__),
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
            "python_executable": str(Path(sys.executable).resolve()),
            "device": "cpu",
        },
        "matrix": {"selectors": len(configs), "identities": len(identities)},
        "split_consumer_contract": {
            "schema_version": SPLIT_CONTRACT_VERSION,
            "consumer": "leakage_72.src.training.run_training",
            "identities_validated": len(split_contract_rows),
            "required_evaluation_roles": ["validation_monitor", "test"],
            "required_denominator_fields": [
                "reference_positive_work_groups",
                "zero_positive_work_groups",
            ],
            "rows_canonical_sha256": canonical_json_sha256(split_contract_rows),
            "support_fingerprint_sha256": support_fingerprint,
            "all_pass": True,
            "validated_before_attempt_claim": True,
        },
        "frozen_assets": {
            "direct_assets_verified": verification["direct_assets_verified"],
            "extension_pretrained_assets_verified": extension_pretrained_count,
            "extension_pretrained_spec_sha256": extension_pretrained[
                "asset_spec_sha256"
            ],
        },
        "manifest_audit_sha256": canonical_json_sha256(audit),
        "materialized_branch_samples": samples,
        "models": model_rows,
        "segformer_common_rgb_initialization_equal_across_modes": True,
        "production_segformer_source_classifier_discarded": True,
        "production_segformer_initialization": {
            "kind": production_initialization["kind"],
            "sha256": production_initialization["sha256"],
            "offline_load": production_initialization["offline_load"],
            "network_download_allowed": production_initialization[
                "network_download_allowed"
            ],
            "source_classifier_classes": production_initialization[
                "source_classifier_classes"
            ],
            "fresh_classifier_classes": production_initialization[
                "fresh_classifier_classes"
            ],
        },
        "source_files_canonical_sha256": _source_digest(),
        "synthetic_inputs_only": True,
        "training_performed": False,
        "optimizer_created": False,
        "optimizer_step_performed": False,
        "corpus_inference_performed": False,
        "image_decode_performed": False,
        "protected_minimal72_results_accessed": False,
    }


def _cuda_inputs(
    mode: str, batch: int, height: int, width: int, device: Any
) -> tuple[Any, dict[str, Any], Any]:
    import torch

    rgb = torch.randn(batch, 3, height, width, device=device)
    target = torch.randint(0, 3, (batch, height, width), device=device, dtype=torch.long)
    kwargs: dict[str, Any] = {}
    if mode == "rgb_meta5":
        kwargs["metadata"] = torch.randn(batch, 9, device=device)
    elif mode == "rgb_global_ir":
        kwargs["ir"] = torch.randn(batch, 3, height, width, device=device)
    return rgb, kwargs, target


def _cuda_backward_probe(model_family: str, mode: str, batch: int, device: Any) -> dict[str, Any]:
    import torch

    torch.manual_seed(20260821)
    torch.cuda.manual_seed_all(20260821)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model, provenance = build_model(
        model_family,
        mode,
        metadata_dim=9 if mode == "rgb_meta5" else None,
        pretrained=True,
    )
    model.to(device).eval()
    state_versions = _state_tensor_versions(model)
    rgb, kwargs, target = _cuda_inputs(mode, batch, 480, 640, device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(rgb, **kwargs)
        if logits.shape != (batch, 3, 480, 640):
            raise RuntimeError("CUDA synthetic segmentation output shape changed")
        if logits.dtype != torch.bfloat16:
            raise RuntimeError(
                f"CUDA synthetic output did not use bfloat16 autocast: {logits.dtype}"
            )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite CUDA synthetic logits")
        loss = _finite_loss(logits, target)
    loss.backward()
    gradient_tensors = 0
    for parameter in model.parameters():
        if parameter.grad is not None:
            gradient_tensors += 1
            if not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("non-finite CUDA synthetic gradient")
    if gradient_tensors == 0:
        raise RuntimeError("CUDA probe produced no gradients")
    if _state_tensor_versions(model) != state_versions:
        raise RuntimeError("CUDA probe mutated model state without an optimizer")
    torch.cuda.synchronize(device)
    row = {
        "model_family": model_family,
        "input_mode": mode,
        "model_mode": "eval_backward_contract_only",
        "batch_size": batch,
        "geometry": [480, 640],
        "rgb_input_shape": list(rgb.shape),
        "target_shape": list(target.shape),
        "output_shape": list(logits.shape),
        "input_dtype": str(rgb.dtype),
        "output_dtype": str(logits.dtype),
        "autocast_dtype": "torch.bfloat16",
        "loss": float(loss.detach().cpu()),
        "loss_dtype": str(loss.dtype),
        "gradient_tensors": gradient_tensors,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "total_parameters": provenance["total_parameter_count"],
        "common_rgb_initialization_sha256": provenance["common_rgb_initialization"]["sha256"],
        "model_state_tensor_versions_unchanged": True,
        "synthetic_input_only": True,
        "optimizer_created": False,
        "optimizer_step_performed": False,
    }
    del model, rgb, kwargs, target, logits, loss
    torch.cuda.empty_cache()
    gc.collect()
    return row


def _cuda_training_optimizer_probe(device: Any) -> dict[str, Any]:
    """Run one synthetic full-resolution update through the worst v2 model path."""

    import torch

    common = load_core_common()
    training = common.training
    batch = int(training["batch_size"])
    torch.manual_seed(20260824)
    torch.cuda.manual_seed_all(20260824)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model, provenance = build_model(
        "segformer_mit_b3",
        "rgb_global_ir",
        metadata_dim=None,
        pretrained=True,
    )
    model.to(device).train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    optimizer_parameter_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    if optimizer_parameter_ids != {id(parameter) for parameter in parameters}:
        raise RuntimeError("synthetic optimizer does not own every trainable parameter")
    versions_before = _state_tensor_versions(model)
    rgb, kwargs, target = _cuda_inputs("rgb_global_ir", batch, 480, 640, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(rgb, **kwargs)
        if logits.shape != (batch, 3, 480, 640) or logits.dtype != torch.bfloat16:
            raise RuntimeError("training-mode CUDA output shape/BF16 contract failed")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("training-mode CUDA logits are non-finite")
        loss = _finite_loss(logits, target)
    loss.backward()
    gradient_tensors = 0
    for parameter in parameters:
        if parameter.grad is not None:
            gradient_tensors += 1
            if not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("training-mode CUDA gradient is non-finite")
    if gradient_tensors == 0:
        raise RuntimeError("training-mode CUDA probe produced no gradients")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        parameters, float(training["gradient_clip_norm"])
    )
    if not torch.isfinite(gradient_norm):
        raise FloatingPointError("training-mode CUDA gradient norm is non-finite")
    optimizer.step()
    changed_state_tensors = sum(
        before != after
        for before, after in zip(versions_before, _state_tensor_versions(model))
    )
    if changed_state_tensors <= 0:
        raise RuntimeError("synthetic optimizer step did not mutate model state")
    optimizer_state_tensors = 0
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                optimizer_state_tensors += 1
                if not torch.isfinite(value).all():
                    raise FloatingPointError("optimizer state contains NaN or Inf")
    if optimizer_state_tensors == 0:
        raise RuntimeError("AdamW optimizer state was not created")
    if any(not torch.isfinite(parameter).all() for parameter in parameters):
        raise FloatingPointError("optimizer step produced non-finite parameters")
    torch.cuda.synchronize(device)
    row = {
        "model_family": "segformer_mit_b3",
        "input_mode": "rgb_global_ir",
        "model_mode": "train",
        "batch_size": batch,
        "geometry": [480, 640],
        "output_shape": list(logits.shape),
        "output_dtype": str(logits.dtype),
        "autocast_dtype": "torch.bfloat16",
        "loss": float(loss.detach().cpu()),
        "gradient_tensors": gradient_tensors,
        "gradient_clip_norm": float(training["gradient_clip_norm"]),
        "gradient_norm_finite": True,
        "optimizer": "AdamW",
        "learning_rate": float(training["learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "optimizer_parameter_coverage_complete": True,
        "optimizer_state_tensors": optimizer_state_tensors,
        "optimizer_step_performed": True,
        "changed_model_state_tensors": changed_state_tensors,
        "parameters_finite_after_step": True,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "total_parameters": provenance["total_parameter_count"],
        "synthetic_input_only": True,
        "corpus_image_decode": False,
    }
    del model, optimizer, parameters, rgb, kwargs, target, logits, loss
    torch.cuda.empty_cache()
    gc.collect()
    return row


def _efficiency_probe(model_family: str, mode: str, device: Any) -> dict[str, Any]:
    import numpy as np
    import torch

    warmup = 100
    measured = 1000
    torch.manual_seed(20260821)
    model, provenance = build_model(
        model_family,
        mode,
        metadata_dim=9 if mode == "rgb_meta5" else None,
        pretrained=True,
    )
    model.to(device).eval()
    state_versions = _state_tensor_versions(model)
    rgb, kwargs, _target = _cuda_inputs(mode, 1, 480, 640, device)
    macs = count_conv_linear_macs(
        model,
        input_mode=mode,
        metadata_dimension=9 if mode == "rgb_meta5" else None,
        height=480,
        width=640,
        device=device,
    )
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(warmup):
            output = model(rgb, **kwargs)
        torch.cuda.synchronize(device)
        if output.shape != (1, 3, 480, 640) or output.dtype != torch.bfloat16:
            raise RuntimeError("CUDA efficiency warmup shape/BF16 contract failed")
        if not torch.isfinite(output).all():
            raise FloatingPointError("CUDA efficiency warmup produced NaN or Inf")
        timings: list[float] = []
        for _ in range(measured):
            torch.cuda.synchronize(device)
            started = time.perf_counter_ns()
            output = model(rgb, **kwargs)
            torch.cuda.synchronize(device)
            timings.append((time.perf_counter_ns() - started) / 1_000_000.0)
        if output.shape != (1, 3, 480, 640) or output.dtype != torch.bfloat16:
            raise RuntimeError("CUDA efficiency measured shape/BF16 contract failed")
        if not torch.isfinite(output).all():
            raise FloatingPointError("CUDA efficiency timing produced NaN or Inf")
    if _state_tensor_versions(model) != state_versions:
        raise RuntimeError("CUDA efficiency probe mutated model state")
    values = np.asarray(timings, dtype=np.float64)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise RuntimeError("invalid CUDA efficiency timings")
    row = {
        "model_family": model_family,
        "input_mode": mode,
        "batch_size": 1,
        "geometry": [480, 640],
        "input_shape": list(rgb.shape),
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype),
        "precision": "bfloat16_autocast",
        "warmup_iterations": warmup,
        "measured_iterations": measured,
        "synchronize_each_iteration": True,
        "latency_ms_p50": float(np.percentile(values, 50)),
        "latency_ms_p95": float(np.percentile(values, 95)),
        "latency_ms_mean": float(values.mean()),
        "throughput_frames_per_second_from_mean": float(1000.0 / values.mean()),
        "total_parameters": provenance["total_parameter_count"],
        "macs_per_frame": int(macs),
        "flops_per_frame": int(2 * macs),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_vram_scope": "synthetic_batch1_inference_after_model_allocation",
        "model_mode": "eval_inference_only",
        "model_state_tensor_versions_unchanged": True,
        "synthetic_input_only": True,
        "optimizer_created": False,
        "optimizer_step_performed": False,
    }
    del model, rgb, kwargs, _target
    torch.cuda.empty_cache()
    gc.collect()
    return row


def cuda_contract_and_efficiency(physical_gpu: int) -> dict[str, Any]:
    import torch
    import torchvision
    import transformers

    _require_canonical_nia()
    if type(physical_gpu) is not int or physical_gpu not in PHYSICAL_GPUS:
        raise RuntimeError("CUDA evidence physical GPU must be one of 0, 1, 2, or 3")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_gpu):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must equal --physical-gpu")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be :4096:8")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one logical CUDA device is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("selected CUDA device lacks bfloat16 support")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)

    backward = []
    for model_family, mode, batch in (
        ("deeplabv3_resnet50", "rgb", 1),
        ("segformer_mit_b3", "rgb", 1),
        ("segformer_mit_b3", "rgb_meta5", 1),
        ("segformer_mit_b3", "rgb_global_ir", 1),
        # Worst extension mode at the exact frozen training batch size.
        ("segformer_mit_b3", "rgb_global_ir", 16),
    ):
        backward.append(_cuda_backward_probe(model_family, mode, batch, device))

    training_optimizer_step = _cuda_training_optimizer_probe(device)

    efficiency = []
    for model_family, mode in (
        ("deeplabv3_resnet50", "rgb"),
        ("segformer_mit_b3", "rgb"),
        ("segformer_mit_b3", "rgb_meta5"),
        ("segformer_mit_b3", "rgb_global_ir"),
    ):
        efficiency.append(_efficiency_probe(model_family, mode, device))

    return {
        "schema_version": "2.0",
        "evidence_kind": "cuda_contract_and_efficiency",
        "status": "PASS",
        "created_at": utc_now(),
        "runtime": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "transformers": str(transformers.__version__),
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
            "python_executable": str(Path(sys.executable).resolve()),
            "torch_build_cuda": str(torch.version.cuda),
            "cudnn": torch.backends.cudnn.version(),
            "physical_gpu_argument": physical_gpu,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_device": "cuda:0",
            "logical_device_count": int(torch.cuda.device_count()),
            "gpu_name": properties.name,
            "gpu_total_memory_bytes": int(properties.total_memory),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "autocast_dtype": "torch.bfloat16",
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "deterministic_warn_only": bool(
                torch.is_deterministic_algorithms_warn_only_enabled()
            ),
        },
        "full_resolution_forward_loss_backward": backward,
        "frozen_batch_size_16_worst_mode_pass": True,
        "training_mode_full_resolution_optimizer_step": training_optimizer_step,
        "synthetic_efficiency": efficiency,
        "source_files_canonical_sha256": _source_digest(),
        "synthetic_inputs_only": True,
        "training_performed": False,
        "optimizer_created": True,
        "optimizer_step_performed": True,
        "corpus_inference_performed": False,
        "image_decode_performed": False,
        "protected_minimal72_results_accessed": False,
    }


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cpu", action="store_true")
    group.add_argument("--cuda", action="store_true")
    parser.add_argument("--physical-gpu", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    if arguments.cpu:
        if arguments.physical_gpu is not None:
            raise ValueError("--physical-gpu is invalid for CPU evidence")
        result = cpu_contract_smoke()
        output = CPU_OUTPUT
    else:
        if arguments.physical_gpu not in PHYSICAL_GPUS:
            raise ValueError("CUDA evidence requires --physical-gpu 0, 1, 2, or 3")
        result = cuda_contract_and_efficiency(arguments.physical_gpu)
        output = CUDA_OUTPUT
    _write_once(output, result)
    print(json.dumps({"status": "PASS", "output": output.as_posix()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
