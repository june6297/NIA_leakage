"""Synthetic CUDA backward audit for the three leakage_72 model inputs.

This module never opens corpus assets, creates a checkpoint, or performs an
optimizer update.  The shell wrapper checks the user-selected physical GPU before
exposing it as the single logical ``cuda:0`` device.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import warnings
from typing import Any, Sequence

import torch
import torchvision

from .losses import SafeCrossEntropyDiceLoss
from .models import build_model


INPUT_MODES = ("rgb", "rgb_meta5", "rgb_global_ir")
METADATA_DIMENSION = 13


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--describe",
        action="store_true",
        help="print the no-training contract without accessing CUDA",
    )
    parser.add_argument("--scientific-decision-sha256")
    parser.add_argument("--common-config-canonical-sha256")
    return parser.parse_args(argv)


def _inputs(mode: str, device: torch.device) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(17029)
    rgb = torch.randn(1, 3, 64, 64, generator=generator).to(device)
    context: dict[str, torch.Tensor] = {}
    if mode == "rgb_meta5":
        context["metadata"] = torch.randn(
            1, METADATA_DIMENSION, generator=generator
        ).to(device)
    elif mode == "rgb_global_ir":
        context["ir"] = torch.randn(1, 3, 64, 64, generator=generator).to(device)
    return rgb, context


def _target(device: torch.device) -> torch.Tensor:
    target = torch.zeros((1, 64, 64), dtype=torch.long, device=device)
    target[:, 8:32, 8:32] = 1
    target[:, 36:56, 36:56] = 2
    target[:, :2, :] = 255
    return target


def _exercise(mode: str, *, warn_only: bool) -> dict[str, Any]:
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    metadata_dimension = METADATA_DIMENSION if mode == "rgb_meta5" else None
    model, provenance = build_model(
        mode, metadata_dim=metadata_dimension, pretrained=False
    )
    model.eval()
    model.to(device)
    criterion = SafeCrossEntropyDiceLoss(class_weights=torch.ones(3)).to(device)
    rgb, context = _inputs(mode, device)
    target = _target(device)
    torch.cuda.reset_peak_memory_stats(device)
    captured: list[str] = []
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(rgb, **context)
            loss = criterion(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite synthetic CUDA loss for {mode}")
        loss.backward()
        captured = [str(item.message) for item in observed]
    gradient_tensors = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        gradient_tensors += 1
        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"non-finite synthetic CUDA gradient: {mode}/{name}")
    if gradient_tensors == 0:
        raise RuntimeError(f"no synthetic CUDA gradients observed for {mode}")
    result = {
        "input_mode": mode,
        "policy": "deterministic_warn_only" if warn_only else "deterministic_strict",
        "status": "PASS",
        "loss": float(loss.detach().cpu()),
        "gradient_tensor_count": gradient_tensors,
        "output_shape": list(logits.shape),
        "warning_count": len(captured),
        "warnings": captured,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
        "parameter_count": provenance["total_parameter_count"],
        "pretrained": False,
        "optimizer_created": False,
        "optimizer_update_performed": False,
    }
    del criterion, context, loss, logits, model, rgb, target
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _strict_probe(mode: str) -> dict[str, Any]:
    try:
        return _exercise(mode, warn_only=False)
    except RuntimeError as error:
        message = str(error)
        deterministic = "determin" in message.lower()
        if not deterministic:
            raise
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "input_mode": mode,
            "policy": "deterministic_strict",
            "status": "RUNTIME_ERROR",
            "deterministic_runtime_error": True,
            "message": message,
        }


def run_synthetic_cuda_audit(
    *,
    scientific_decision_sha256: str,
    common_config_canonical_sha256: str,
) -> dict[str, Any]:
    """Return the bound audit payload without writing any evidence file."""

    if re.fullmatch(r"[0-9a-f]{64}", scientific_decision_sha256) is None:
        raise ValueError("scientific decision SHA-256 is invalid")
    if re.fullmatch(r"[0-9a-f]{64}", common_config_canonical_sha256) is None:
        raise ValueError("common config canonical SHA-256 is invalid")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or visible.count(",") != 0:
        raise RuntimeError("CUDA smoke requires exactly one visible physical GPU")
    physical_gpu = os.environ.get("LEAKAGE72_PHYSICAL_GPU", "")
    if not physical_gpu.isdigit() or visible != physical_gpu:
        raise RuntimeError("physical GPU argument and CUDA visibility binding differ")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("selected physical GPU is not available as logical cuda:0")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("selected GPU does not support the frozen bfloat16 recipe")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    strict = [_strict_probe(mode) for mode in INPUT_MODES]
    reviewed = [_exercise(mode, warn_only=True) for mode in INPUT_MODES]
    payload = {
        "schema_version": "1.0",
        "audit": "leakage_72_synthetic_cuda_forward_loss_backward",
        "scientific_decision_sha256": scientific_decision_sha256,
        "common_config_canonical_sha256": common_config_canonical_sha256,
        "physical_gpu_argument": int(physical_gpu),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": "cuda:0",
        "device_name": properties.name,
        "device_uuid": str(getattr(properties, "uuid", "")) or None,
        "bf16_supported": True,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_build_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "strict_results": strict,
        "reviewed_warn_only_results": reviewed,
        "strict_runtime_error_observed": any(
            row["status"] == "RUNTIME_ERROR" for row in strict
        ),
        "training": False,
        "inference_on_corpus": False,
        "optimizer_update_performed": False,
        "output_written": False,
    }
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    if args.describe:
        print(
            json.dumps(
                {
                    "inputs": list(INPUT_MODES),
                    "synthetic_only": True,
                    "pretrained": False,
                    "optimizer_created": False,
                    "optimizer_update_performed": False,
                    "corpus_access": False,
                    "checkpoint_or_output_write": False,
                    "strict_probe_then_reviewed_warn_only": True,
                },
                sort_keys=True,
            )
        )
        return 0
    if not args.scientific_decision_sha256 or not args.common_config_canonical_sha256:
        raise ValueError(
            "actual CUDA audit requires scientific-decision and common-config hashes"
        )
    payload = run_synthetic_cuda_audit(
        scientific_decision_sha256=args.scientific_decision_sha256,
        common_config_canonical_sha256=args.common_config_canonical_sha256,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["INPUT_MODES", "METADATA_DIMENSION", "run_synthetic_cuda_audit"]
