"""Leakage-72 model family with a shared canonical RGB segmentation trunk.

The metadata and thermal variants add only global, non-spatial context after the
ResNet-50 backbone.  Thermal pixels are never registered to or concatenated with
RGB pixels/features.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.segmentation import deeplabv3_resnet50


INPUT_MODES: tuple[str, ...] = ("rgb", "rgb_meta5", "rgb_global_ir")
NUM_CLASSES = 3
BACKBONE_CHANNELS = 2048
CONTEXT_DIMENSION = 128
PINNED_IMAGENET_CHECKPOINT = Path(
    "/home/choi/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
)
PINNED_IMAGENET_SHA256 = (
    "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
)


class ModelContractError(ValueError):
    """A model input or initialization request violates the fixed contract."""


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not value.is_floating_point():
        raise ModelContractError(f"{name} must be a floating-point tensor")
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"non-finite {name}")


class _MetadataContext(nn.Module):
    def __init__(self, metadata_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(metadata_dim, CONTEXT_DIMENSION),
            nn.ReLU(inplace=True),
            nn.Linear(CONTEXT_DIMENSION, CONTEXT_DIMENSION),
            nn.ReLU(inplace=True),
        )

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        return self.encoder(metadata)


class _GlobalIRContext(nn.Module):
    """Encode native IR independently, then discard all spatial coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(32, CONTEXT_DIMENSION),
            nn.ReLU(inplace=True),
        )

    def forward(self, ir: torch.Tensor) -> torch.Tensor:
        return self.encoder(ir)


class _LateGlobalFiLM(nn.Module):
    """Modulate the terminal RGB feature map using one global context vector."""

    def __init__(self) -> None:
        super().__init__()
        self.affine = nn.Linear(CONTEXT_DIMENSION, 2 * BACKBONE_CHANNELS)
        # All corrected models begin with the same RGB function. Context becomes
        # learnable without changing the seed-matched RGB initialization.
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        scale, shift = self.affine(context).chunk(2, dim=1)
        return features * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class Leakage72DeepLabV3(nn.Module):
    """Tensor-returning DeepLabV3-R50 with optional late global context."""

    def __init__(self, base: nn.Module, input_mode: str, metadata_dim: int | None) -> None:
        super().__init__()
        self.input_mode = input_mode
        self.metadata_dim = metadata_dim
        self.backbone = base.backbone
        self.classifier = base.classifier
        if input_mode == "rgb_meta5":
            assert metadata_dim is not None
            self.context_encoder: nn.Module | None = _MetadataContext(metadata_dim)
            self.context_fusion: nn.Module | None = _LateGlobalFiLM()
        elif input_mode == "rgb_global_ir":
            self.context_encoder = _GlobalIRContext()
            self.context_fusion = _LateGlobalFiLM()
        else:
            # No dummy parameters: this is the canonical RGB DeepLabV3-R50.
            self.context_encoder = None
            self.context_fusion = None

    def _context(
        self,
        rgb: torch.Tensor,
        metadata: torch.Tensor | None,
        ir: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.input_mode == "rgb":
            if metadata is not None or ir is not None:
                raise ModelContractError("rgb model does not accept metadata or IR")
            return None
        if self.input_mode == "rgb_meta5":
            if metadata is None or ir is not None:
                raise ModelContractError("rgb_meta5 requires metadata and forbids IR")
            if metadata.ndim != 2 or metadata.shape != (
                rgb.shape[0],
                self.metadata_dim,
            ):
                raise ModelContractError(
                    "metadata must have shape [N, fitted_metadata_dimension]"
                )
            _require_finite("metadata", metadata)
            assert self.context_encoder is not None
            return self.context_encoder(metadata)
        if ir is None or metadata is not None:
            raise ModelContractError("rgb_global_ir requires IR and forbids metadata")
        if ir.ndim != 4 or ir.shape[0] != rgb.shape[0] or ir.shape[1] != 3:
            raise ModelContractError("IR must have shape [N,3,H,W]")
        _require_finite("IR", ir)
        assert self.context_encoder is not None
        return self.context_encoder(ir)

    def forward(
        self,
        rgb: torch.Tensor,
        metadata: torch.Tensor | None = None,
        ir: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.shape[0] <= 0:
            raise ModelContractError("RGB must have shape [N,3,H,W] with N > 0")
        _require_finite("RGB", rgb)
        context = self._context(rgb, metadata, ir)
        features = self.backbone(rgb)["out"]
        if context is not None:
            if not torch.isfinite(context).all():
                raise FloatingPointError("non-finite global context")
            assert self.context_fusion is not None
            features = self.context_fusion(features, context)
        if not torch.isfinite(features).all():
            raise FloatingPointError("non-finite RGB/context features")
        logits = self.classifier(features)
        logits = F.interpolate(
            logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False
        )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite segmentation logits")
        return logits


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_pinned_imagenet(base: nn.Module, source: bool | str | Path) -> dict[str, Any]:
    if source is False or source is None:
        return {
            "kind": "none_cpu_synthetic_or_explicit_random_initialization",
            "path": None,
            "sha256": None,
        }
    path = (
        PINNED_IMAGENET_CHECKPOINT
        if source is True or source == "imagenet1k_v1_pinned_cache"
        else Path(source)
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"pinned ImageNet checkpoint is unavailable; no network download is allowed: {path}"
        )
    observed_hash = _sha256(path)
    if observed_hash != PINNED_IMAGENET_SHA256:
        raise ModelContractError(
            "ImageNet initialization hash differs from the single frozen source: "
            f"{observed_hash}"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ModelContractError("ImageNet checkpoint state must be a mapping")
    backbone_state = {
        key: value for key, value in state.items() if key not in {"fc.weight", "fc.bias"}
    }
    base.backbone.load_state_dict(backbone_state, strict=True)
    return {
        "kind": "torchvision_resnet50_imagenet1k_v1_local_hash_verified",
        "path": str(path.resolve()),
        "sha256": observed_hash,
    }


def _parameter_count(module: nn.Module | None) -> int:
    return 0 if module is None else sum(parameter.numel() for parameter in module.parameters())


def build_model(
    input_mode: str,
    metadata_dim: int | None = None,
    pretrained: bool | str | Path = False,
) -> tuple[Leakage72DeepLabV3, dict[str, Any]]:
    """Build one model and its architecture/initialization provenance.

    ``pretrained=False`` is solely for CPU synthetic contract tests. Production
    configs should all request the same hash-verified local ImageNet checkpoint.
    No code path downloads weights.
    """

    if input_mode not in INPUT_MODES:
        raise ModelContractError(f"input_mode must be one of {INPUT_MODES}")
    if input_mode == "rgb_meta5":
        if isinstance(metadata_dim, bool) or not isinstance(metadata_dim, int) or metadata_dim <= 0:
            raise ModelContractError("rgb_meta5 requires a positive metadata_dim")
    elif metadata_dim not in (None, 0):
        raise ModelContractError("metadata_dim is allowed only for rgb_meta5")

    # Construct the entire common RGB path before any condition-specific module so
    # a fixed torch seed yields identical RGB/classifier initialization.
    base = deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        num_classes=NUM_CLASSES,
        aux_loss=False,
    )
    initialization = _load_pinned_imagenet(base, pretrained)
    model = Leakage72DeepLabV3(base, input_mode, metadata_dim)
    component_parameters = {
        "rgb_backbone": _parameter_count(model.backbone),
        "segmentation_classifier": _parameter_count(model.classifier),
        "context_encoder": _parameter_count(model.context_encoder),
        "late_global_film": _parameter_count(model.context_fusion),
    }
    provenance: dict[str, Any] = {
        "architecture": "DeepLabV3-ResNet50",
        "input_mode": input_mode,
        "num_classes": NUM_CLASSES,
        "metadata_dimension": metadata_dim if input_mode == "rgb_meta5" else None,
        "rgb_path_shared": True,
        "fusion": {
            "rgb": "none",
            "rgb_meta5": "train-fitted META5 MLP -> global late FiLM on terminal RGB features",
            "rgb_global_ir": "independent IR CNN -> global average pooling -> late FiLM on terminal RGB features",
        }[input_mode],
        "spatial_registration_assumed": False,
        "pixel_or_early_spatial_fusion": False,
        "initialization": initialization,
        "component_parameter_counts": component_parameters,
        "total_parameter_count": sum(component_parameters.values()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
    return model, provenance
