"""Synthetic fixed-shape complexity and CUDA efficiency measurement.

This module never reads corpus frames. Gate G builds fresh ``pretrained=False``
instances of the three frozen architectures and profiles deterministic zero
tensors; it performs no backward pass and creates no optimizer. The pending
common evaluation block carries the candidate batch size 1, 100 warmups, and
1,000 synchronized timed iterations.
"""

from __future__ import annotations

import gc
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from .statistics import validate_efficiency_record


SUPPORTED_INPUT_MODES = ("rgb", "rgb_meta5", "rgb_global_ir")


def _synthetic_inputs(
    *,
    input_mode: str,
    metadata_dimension: int | None,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if input_mode not in SUPPORTED_INPUT_MODES:
        raise ValueError(f"unsupported efficiency input mode: {input_mode}")
    if batch_size <= 0 or height <= 0 or width <= 0:
        raise ValueError("synthetic efficiency geometry must be positive")
    rgb = torch.zeros(batch_size, 3, height, width, device=device)
    context: dict[str, torch.Tensor] = {}
    if input_mode == "rgb_meta5":
        if type(metadata_dimension) is not int or metadata_dimension <= 0:
            raise ValueError("rgb_meta5 efficiency requires a positive metadata dimension")
        context["metadata"] = torch.zeros(
            batch_size, metadata_dimension, device=device
        )
    elif metadata_dimension is not None:
        raise ValueError("metadata dimension is allowed only for rgb_meta5")
    if input_mode == "rgb_global_ir":
        context["ir"] = torch.zeros(batch_size, 3, height, width, device=device)
    return rgb, context


def count_conv_linear_macs(
    model: nn.Module,
    *,
    input_mode: str,
    metadata_dimension: int | None,
    height: int = 480,
    width: int = 640,
    device: torch.device | None = None,
) -> int:
    """Count multiply-accumulates for Conv2d/Linear under one batch-1 forward."""

    selected_device = device or next(model.parameters()).device
    rgb, context = _synthetic_inputs(
        input_mode=input_mode,
        metadata_dimension=metadata_dimension,
        batch_size=1,
        height=height,
        width=width,
        device=selected_device,
    )
    totals: list[int] = []
    handles: list[Any] = []

    def convolution_hook(module: nn.Conv2d, inputs: tuple[Any, ...], output: Any) -> None:
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise RuntimeError("Conv2d produced an unsupported output")
        kernel_height, kernel_width = module.kernel_size
        multiply_accumulates = (
            int(output.numel())
            * kernel_height
            * kernel_width
            * module.in_channels
            // module.groups
        )
        totals.append(multiply_accumulates)

    def linear_hook(module: nn.Linear, inputs: tuple[Any, ...], output: Any) -> None:
        if not isinstance(output, torch.Tensor):
            raise RuntimeError("Linear produced an unsupported output")
        vectors = output.numel() // module.out_features
        totals.append(int(vectors * module.in_features * module.out_features))

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(convolution_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
    if not handles:
        raise RuntimeError("model has no supported Conv2d/Linear operations")
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), torch.autocast(
            device_type=selected_device.type,
            dtype=torch.bfloat16,
            enabled=selected_device.type == "cuda",
        ):
            output = model(rgb, **context)
        if not isinstance(output, torch.Tensor) or output.shape != (1, 3, height, width):
            raise RuntimeError("complexity forward violated the segmentation output contract")
        if not torch.isfinite(output).all():
            raise FloatingPointError("complexity forward produced NaN or Inf")
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    total = sum(totals)
    if total <= 0:
        raise RuntimeError("MAC counter observed no supported operations")
    return total


def measure_cuda_efficiency(
    model: nn.Module,
    *,
    input_mode: str,
    metadata_dimension: int | None,
    height: int = 480,
    width: int = 640,
    warmup_iterations: int = 100,
    measured_iterations: int = 1_000,
) -> dict[str, Any]:
    """Measure one caller-provided synthetic architecture on logical ``cuda:0``."""

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("efficiency measurement requires exactly logical cuda:0")
    if type(warmup_iterations) is not int or warmup_iterations <= 0:
        raise ValueError("warmup_iterations must be positive")
    if type(measured_iterations) is not int or measured_iterations <= 0:
        raise ValueError("measured_iterations must be positive")
    device = torch.device("cuda:0")
    if next(model.parameters()).device != device:
        raise RuntimeError("terminal model must already reside on logical cuda:0")
    rgb, context = _synthetic_inputs(
        input_mode=input_mode,
        metadata_dimension=metadata_dimension,
        batch_size=1,
        height=height,
        width=width,
        device=device,
    )
    macs = count_conv_linear_macs(
        model,
        input_mode=input_mode,
        metadata_dimension=metadata_dimension,
        height=height,
        width=width,
        device=device,
    )
    was_training = model.training
    model.eval()
    latencies_ms: list[float] = []
    torch.cuda.reset_peak_memory_stats(device)
    try:
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            for _ in range(warmup_iterations):
                output = model(rgb, **context)
            torch.cuda.synchronize(device)
            if not torch.isfinite(output).all():
                raise FloatingPointError("efficiency warmup produced NaN or Inf")
            for _ in range(measured_iterations):
                torch.cuda.synchronize(device)
                started = time.perf_counter_ns()
                output = model(rgb, **context)
                torch.cuda.synchronize(device)
                latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
            if not torch.isfinite(output).all():
                raise FloatingPointError("efficiency timing produced NaN or Inf")
    finally:
        model.train(was_training)
    latency = np.asarray(latencies_ms, dtype=np.float64)
    if latency.shape != (measured_iterations,) or not np.isfinite(latency).all():
        raise RuntimeError("efficiency timing did not produce the fixed sample count")
    mean_seconds = float(latency.mean()) / 1000.0
    record: dict[str, Any] = {
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "macs_per_frame": int(macs),
        "flops_per_frame": int(2 * macs),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_vram_scope": "synthetic_model_inference_only",
        "batch1_latency_ms_p50": float(np.quantile(latency, 0.50)),
        "batch1_latency_ms_p95": float(np.quantile(latency, 0.95)),
        "throughput_frames_per_second": 1.0 / mean_seconds,
        "warmup_iterations": warmup_iterations,
        "measured_iterations": measured_iterations,
        "measurement_device": torch.cuda.get_device_name(device),
        "input_shape": [1, 3, height, width],
        "precision": "bfloat16",
        "synchronize_cuda_each_iteration": True,
    }
    validated = validate_efficiency_record(record)
    validated.update(
        {
            "schema_version": "1.0",
            "input_mode": input_mode,
            "metadata_dimension": metadata_dimension,
            "synthetic_input_only": True,
            "outer_data_access": False,
            "optimizer_update": False,
            "operation_count_method": "forward_hooks",
            "operation_count_scope": "Conv2d_and_Linear_MACs; FLOPs_equals_2x_MACs",
            "latency_scope": "synthetic_architecture_forward_only",
            "efficiency_contract_source": "approved_common_evaluation_block",
        }
    )
    return validated


def profile_all_synthetic_architectures(
    *,
    metadata_dimension: int,
    physical_gpu_argument: int,
    scientific_decision_sha256: str,
    common_config_canonical_sha256: str,
    height: int = 480,
    width: int = 640,
    warmup_iterations: int = 100,
    measured_iterations: int = 1_000,
) -> dict[str, Any]:
    """One-time shared CUDA profile for all three ``pretrained=False`` modes.

    The caller owns the occupancy check, physical-to-logical GPU binding, atomic
    evidence write, and Gate-G hash binding. No corpus path is accepted here.
    """

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("shared efficiency profile requires exactly logical cuda:0")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("selected profile GPU does not support bfloat16")
    from torchvision import __version__ as torchvision_version

    from .models import build_model

    results: list[dict[str, Any]] = []
    for index, input_mode in enumerate(SUPPORTED_INPUT_MODES):
        torch.manual_seed(20_260_817 + index)
        torch.cuda.manual_seed_all(20_260_817 + index)
        dimension = metadata_dimension if input_mode == "rgb_meta5" else None
        model, model_contract = build_model(
            input_mode,
            metadata_dim=dimension,
            pretrained=False,
        )
        try:
            model.to(torch.device("cuda:0"))
            measurement = measure_cuda_efficiency(
                model,
                input_mode=input_mode,
                metadata_dimension=dimension,
                height=height,
                width=width,
                warmup_iterations=warmup_iterations,
                measured_iterations=measured_iterations,
            )
            if measurement["parameter_count"] != model_contract["total_parameter_count"]:
                raise RuntimeError("efficiency parameter count disagrees with model contract")
            results.append(
                {
                    "input_mode": input_mode,
                    "metadata_dimension": dimension,
                    "architecture": model_contract["architecture"],
                    "parameter_count": measurement["parameter_count"],
                    "trainable_parameter_count": sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ),
                    "macs_per_sample": measurement["macs_per_frame"],
                    "flops_per_sample": measurement["flops_per_frame"],
                    "flop_convention": "FLOPs=2*MACs",
                    "inference_peak_vram_bytes": measurement["peak_vram_bytes"],
                    "latency_ms_p50": measurement["batch1_latency_ms_p50"],
                    "latency_ms_p95": measurement["batch1_latency_ms_p95"],
                    "throughput_frames_per_second": measurement[
                        "throughput_frames_per_second"
                    ],
                    "operation_count_scope": measurement[
                        "operation_count_scope"
                    ],
                }
            )
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    properties = torch.cuda.get_device_properties(0)
    uuid = getattr(properties, "uuid", None)
    return {
        "schema_version": "1.0",
        "audit": "leakage_72_synthetic_cuda_efficiency_profile",
        "scientific_decision_sha256": scientific_decision_sha256,
        "common_config_canonical_sha256": common_config_canonical_sha256,
        "physical_gpu_argument": physical_gpu_argument,
        "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": "cuda:0",
        "device_name": properties.name,
        "device_uuid": str(uuid) if uuid is not None else None,
        "python": __import__("platform").python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision_version,
        "torch_build_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "protocol": {
            "synthetic_only": True,
            "corpus_access": False,
            "pretrained": False,
            "optimizer_created": False,
            "optimizer_update_performed": False,
            "precision": "bfloat16",
            "batch_size": 1,
            "input_shape": [1, 3, height, width],
            "warmup_iterations": warmup_iterations,
            "measured_iterations": measured_iterations,
            "timing_and_synchronization_rule": "CUDA synchronize before and after every measured forward",
        },
        "results": results,
    }
