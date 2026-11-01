"""Frozen model families for the Core222 extension suite.

The canonical CNN is built by the already reviewed ``leakage_72`` source
builder.  The second family is an offline SegFormer-MiT-B3 reference.  Its
metadata and thermal variants use only global context and a zero-initialized
FiLM transform on the fused 768-channel decoder representation; RGB and IR
feature maps are never spatially registered or concatenated.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from leakage_72.src import models as leakage_models


MODEL_FAMILIES: tuple[str, ...] = (
    "deeplabv3_resnet50",
    "segformer_mit_b3",
)
INPUT_MODES: tuple[str, ...] = leakage_models.INPUT_MODES
NUM_CLASSES = 3
CONTEXT_DIMENSION = 128
SEGFORMER_FUSED_CHANNELS = 768

# Use regular cache blobs directly.  Snapshot entries are symlinks and are not
# accepted as scientific initialization assets.
PINNED_SEGFORMER_CONFIG = Path(
    "/home/choi/.cache/huggingface/hub/"
    "models--nvidia--segformer-b3-finetuned-ade-512-512/blobs/"
    "d7a69e5f619b5f31ab62f7aca127d293adb4ff86"
)
PINNED_SEGFORMER_CONFIG_SHA256 = (
    "584a43ba145025239709d377404311f3ca4f4633e122b0266047106907557ccc"
)
PINNED_SEGFORMER_CHECKPOINT = Path(
    "/home/choi/.cache/huggingface/hub/"
    "models--nvidia--segformer-b3-finetuned-ade-512-512/blobs/"
    "31d778ef37ffcb5fad6f8d4a41a6cb15e0f1eafac38077e5ba3aa7a5b55b5c33"
)
PINNED_SEGFORMER_CHECKPOINT_SHA256 = (
    "31d778ef37ffcb5fad6f8d4a41a6cb15e0f1eafac38077e5ba3aa7a5b55b5c33"
)
SEGFORMER_PRETRAINED_ALIASES = frozenset(
    {
        "ade20k_pinned_cache",
        "segformer_b3_ade20k_pinned_cache",
        "nvidia_segformer_b3_ade512_pinned_cache",
    }
)

ModelContractError = leakage_models.ModelContractError


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_pinned_asset(path: Path, expected_sha256: str, label: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(
            f"pinned {label} is unavailable or unsafe; network download is disabled: {path}"
        )
    observed = _sha256(path)
    if observed != expected_sha256:
        raise ModelContractError(
            f"pinned {label} hash drift: expected {expected_sha256}, observed {observed}"
        )
    return observed


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not value.is_floating_point():
        raise ModelContractError(f"{name} must be a floating-point tensor")
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"non-finite {name}")


def _parameter_count(module: nn.Module | None) -> int:
    if module is None:
        return 0
    return sum(parameter.numel() for parameter in module.parameters())


def _modules_state_sha256(modules: Mapping[str, nn.Module]) -> str:
    """Hash only the common RGB path, excluding every context-only module."""

    digest = hashlib.sha256()
    for module_name, module in sorted(modules.items()):
        for state_name, tensor in sorted(module.state_dict().items()):
            value = tensor.detach().cpu().contiguous().reshape(-1)
            header = (
                f"{module_name}\0{state_name}\0{tensor.dtype}\0"
                f"{','.join(str(item) for item in tensor.shape)}\0"
            )
            digest.update(header.encode("utf-8"))
            digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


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
    """Encode IR independently and discard all spatial coordinates."""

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
    def __init__(self, feature_channels: int) -> None:
        super().__init__()
        self.feature_channels = feature_channels
        self.affine = nn.Linear(CONTEXT_DIMENSION, 2 * feature_channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        scale, shift = self.affine(context).chunk(2, dim=1)
        return features * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class Core222SegFormerB3(nn.Module):
    """Tensor-returning SegFormer-B3 with optional late global context."""

    def __init__(
        self,
        base: SegformerForSemanticSegmentation,
        input_mode: str,
        metadata_dim: int | None,
    ) -> None:
        super().__init__()
        self.input_mode = input_mode
        self.metadata_dim = metadata_dim
        # The sealed training engine binds the common RGB initialization using
        # exactly the ``backbone.`` and ``classifier.`` state-dict prefixes.
        # Register the SegFormer RGB path under those names; the semantic aliases
        # below are properties and therefore do not register duplicate modules.
        self.backbone = base.segformer
        self.classifier = base.decode_head
        if input_mode == "rgb_meta5":
            assert metadata_dim is not None
            self.context_encoder: nn.Module | None = _MetadataContext(metadata_dim)
            self.context_fusion: nn.Module | None = _LateGlobalFiLM(
                SEGFORMER_FUSED_CHANNELS
            )
        elif input_mode == "rgb_global_ir":
            self.context_encoder = _GlobalIRContext()
            self.context_fusion = _LateGlobalFiLM(SEGFORMER_FUSED_CHANNELS)
        else:
            self.context_encoder = None
            self.context_fusion = None

    @property
    def segformer(self) -> nn.Module:
        """Non-registering semantic alias for the MiT-B3 encoder."""

        return self.backbone

    @property
    def decode_head(self) -> nn.Module:
        """Non-registering semantic alias for the SegFormer decoder/head."""

        return self.classifier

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

    def _fused_decoder_features(
        self, encoder_hidden_states: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        if len(encoder_hidden_states) != len(self.classifier.linear_c):
            raise RuntimeError("SegFormer encoder/decode stage count changed")
        batch_size = encoder_hidden_states[-1].shape[0]
        projected: list[torch.Tensor] = []
        for hidden, mlp in zip(encoder_hidden_states, self.classifier.linear_c):
            if self.classifier.config.reshape_last_stage is False and hidden.ndim == 3:
                side = int(math.sqrt(hidden.shape[-1]))
                if side * side != hidden.shape[-1]:
                    raise RuntimeError("non-square unreshaped SegFormer stage")
                hidden = (
                    hidden.reshape(batch_size, side, side, -1)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
            height, width = hidden.shape[2:]
            hidden = mlp(hidden).permute(0, 2, 1)
            hidden = hidden.reshape(batch_size, -1, height, width)
            hidden = F.interpolate(
                hidden,
                size=encoder_hidden_states[0].shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            projected.append(hidden)
        fused = self.classifier.linear_fuse(torch.cat(projected[::-1], dim=1))
        fused = self.classifier.batch_norm(fused)
        fused = self.classifier.activation(fused)
        if fused.shape[1] != SEGFORMER_FUSED_CHANNELS:
            raise RuntimeError("SegFormer fused decoder width changed")
        return fused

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
        encoded = self.backbone(
            pixel_values=rgb,
            output_hidden_states=True,
            return_dict=True,
        )
        if encoded.hidden_states is None:
            raise RuntimeError("SegFormer did not return decoder hidden states")
        features = self._fused_decoder_features(tuple(encoded.hidden_states))
        if context is not None:
            if not torch.isfinite(context).all():
                raise FloatingPointError("non-finite global context")
            assert self.context_fusion is not None
            features = self.context_fusion(features, context)
        if not torch.isfinite(features).all():
            raise FloatingPointError("non-finite RGB/context features")
        logits = self.classifier.classifier(self.classifier.dropout(features))
        logits = F.interpolate(
            logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False
        )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite segmentation logits")
        return logits


def _validate_request(input_mode: str, metadata_dim: int | None) -> None:
    if input_mode not in INPUT_MODES:
        raise ModelContractError(f"input_mode must be one of {INPUT_MODES}")
    if input_mode == "rgb_meta5":
        if (
            isinstance(metadata_dim, bool)
            or not isinstance(metadata_dim, int)
            or metadata_dim <= 0
        ):
            raise ModelContractError("rgb_meta5 requires a positive metadata_dim")
    elif metadata_dim not in (None, 0):
        raise ModelContractError("metadata_dim is allowed only for rgb_meta5")


def _segformer_config() -> tuple[SegformerConfig, dict[str, Any]]:
    observed = _require_pinned_asset(
        PINNED_SEGFORMER_CONFIG,
        PINNED_SEGFORMER_CONFIG_SHA256,
        "SegFormer-B3 config",
    )
    config = SegformerConfig.from_json_file(str(PINNED_SEGFORMER_CONFIG))
    if (
        tuple(config.depths) != (3, 4, 18, 3)
        or tuple(config.hidden_sizes) != (64, 128, 320, 512)
        or config.decoder_hidden_size != SEGFORMER_FUSED_CHANNELS
    ):
        raise ModelContractError("pinned SegFormer config is not MiT-B3/768")
    config.num_labels = NUM_CLASSES
    config.id2label = {0: "background", 1: "distance-normal", 2: "distance-abnormal"}
    config.label2id = {value: key for key, value in config.id2label.items()}
    config.semantic_loss_ignore_index = 255
    return config, {
        "path": str(PINNED_SEGFORMER_CONFIG.resolve()),
        "sha256": observed,
    }


def _segformer_pretrained_requested(source: bool | str | Path | None) -> bool:
    if source is False or source is None:
        return False
    if source is True:
        return True
    if isinstance(source, str) and source in SEGFORMER_PRETRAINED_ALIASES:
        return True
    raise ModelContractError(
        "SegFormer production initialization must use the single pinned ADE20K cache"
    )


def _load_segformer_initialization(
    base: SegformerForSemanticSegmentation,
    source: bool | str | Path | None,
) -> dict[str, Any]:
    if not _segformer_pretrained_requested(source):
        return {
            "kind": "none_cpu_synthetic_or_explicit_random_initialization",
            "path": None,
            "sha256": None,
            "offline_load": True,
            "source_classifier_discarded": False,
            "fresh_classifier_classes": NUM_CLASSES,
        }
    observed = _require_pinned_asset(
        PINNED_SEGFORMER_CHECKPOINT,
        PINNED_SEGFORMER_CHECKPOINT_SHA256,
        "SegFormer-B3 checkpoint",
    )
    state = torch.load(
        PINNED_SEGFORMER_CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(state, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ModelContractError("SegFormer checkpoint state must be tensor mapping")
    classifier_keys = {
        "decode_head.classifier.weight",
        "decode_head.classifier.bias",
    }
    if set(state).isdisjoint(classifier_keys) or any(
        key not in state for key in classifier_keys
    ):
        raise ModelContractError("SegFormer source classifier is absent")
    if tuple(state["decode_head.classifier.weight"].shape) != (
        150,
        SEGFORMER_FUSED_CHANNELS,
        1,
        1,
    ):
        raise ModelContractError("SegFormer source classifier is not ADE20K-150")
    filtered = {key: value for key, value in state.items() if key not in classifier_keys}
    incompatible = base.load_state_dict(filtered, strict=False)
    if set(incompatible.missing_keys) != classifier_keys or incompatible.unexpected_keys:
        raise ModelContractError(
            "SegFormer checkpoint differs outside the deliberately discarded classifier"
        )
    return {
        "kind": "nvidia_segformer_mit_b3_ade20k_local_hash_verified",
        "path": str(PINNED_SEGFORMER_CHECKPOINT.resolve()),
        "sha256": observed,
        "offline_load": True,
        "network_download_allowed": False,
        "trust_remote_code": False,
        "source_classifier_classes": 150,
        "source_classifier_discarded": True,
        "fresh_classifier_classes": NUM_CLASSES,
    }


def _build_segformer(
    input_mode: str,
    metadata_dim: int | None,
    pretrained: bool | str | Path | None,
) -> tuple[Core222SegFormerB3, dict[str, Any]]:
    _validate_request(input_mode, metadata_dim)
    config, config_record = _segformer_config()
    # The complete RGB path, including the fresh 3-class classifier, is created
    # before any input-specific module. Resetting the same torch seed therefore
    # gives every mode an identical RGB initialization.
    base = SegformerForSemanticSegmentation(config)
    initialization = _load_segformer_initialization(base, pretrained)
    model = Core222SegFormerB3(base, input_mode, metadata_dim)
    classifier_parameters = _parameter_count(model.classifier.classifier)
    decoder_parameters = _parameter_count(model.classifier) - classifier_parameters
    component_parameters = {
        "rgb_encoder": _parameter_count(model.backbone),
        "segmentation_decoder": decoder_parameters,
        "segmentation_classifier": classifier_parameters,
        "context_encoder": _parameter_count(model.context_encoder),
        "late_global_film": _parameter_count(model.context_fusion),
    }
    rgb_initialization_sha256 = _modules_state_sha256(
        {"backbone": model.backbone, "classifier": model.classifier}
    )
    provenance: dict[str, Any] = {
        "model_family": "segformer_mit_b3",
        "architecture": "SegFormer-MiT-B3",
        "input_mode": input_mode,
        "num_classes": NUM_CLASSES,
        "metadata_dimension": metadata_dim if input_mode == "rgb_meta5" else None,
        "rgb_path_shared": True,
        "common_rgb_initialization": {
            "sha256": rgb_initialization_sha256,
            "context_modules_excluded": True,
            "expected_equal_across_input_modes_for_same_seed_and_source": True,
            "fresh_three_class_classifier_included": True,
        },
        "decoder_fused_channels": SEGFORMER_FUSED_CHANNELS,
        "fusion": {
            "rgb": "none",
            "rgb_meta5": (
                "train-fitted META5 MLP -> zero-init global late FiLM on fused "
                "768-channel decoder features"
            ),
            "rgb_global_ir": (
                "independent IR CNN -> global average pooling -> zero-init global "
                "late FiLM on fused 768-channel decoder features"
            ),
        }[input_mode],
        "spatial_registration_assumed": False,
        "pixel_or_early_spatial_fusion": False,
        "architecture_config": config_record,
        "initialization": initialization,
        "pretraining_confound": {
            "present": bool(initialization["sha256"]),
            "source": (
                "official NVIDIA SegFormer-B3 checkpoint fine-tuned for ADE20K "
                "semantic segmentation"
                if initialization["sha256"]
                else "none_synthetic_path"
            ),
            "cross_family_initialization_strength_matched": False,
            "required_disclosure": (
                "SegFormer uses ADE20K segmentation pretraining whereas the canonical "
                "DeepLab reference uses ImageNet-1K ResNet-50 initialization; family "
                "differences are not attributable to architecture alone."
            ),
        },
        "component_parameter_counts": component_parameters,
        "total_parameter_count": sum(component_parameters.values()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
    return model, provenance


def _build_deeplab(
    input_mode: str,
    metadata_dim: int | None,
    pretrained: bool | str | Path | None,
) -> tuple[nn.Module, dict[str, Any]]:
    _validate_request(input_mode, metadata_dim)
    model, inherited = leakage_models.build_model(
        input_mode=input_mode,
        metadata_dim=metadata_dim,
        pretrained=pretrained,
    )
    source_path = Path(leakage_models.__file__).resolve()
    provenance = dict(inherited)
    provenance.update(
        {
            "model_family": "deeplabv3_resnet50",
            "builder_reuse": {
                "module": "leakage_72.src.models",
                "path": str(source_path),
                "sha256": _sha256(source_path),
            },
            "common_rgb_initialization": {
                "sha256": _modules_state_sha256(
                    {"backbone": model.backbone, "classifier": model.classifier}
                ),
                "context_modules_excluded": True,
                "expected_equal_across_input_modes_for_same_seed_and_source": True,
                "fresh_three_class_classifier_included": True,
            },
            "pretraining_confound": {
                "present": bool(provenance["initialization"]["sha256"]),
                "source": (
                    "torchvision ResNet-50 ImageNet-1K V1 backbone"
                    if provenance["initialization"]["sha256"]
                    else "none_synthetic_path"
                ),
                "cross_family_initialization_strength_matched": False,
            },
        }
    )
    return model, provenance


def build_model(
    model_family: str,
    input_mode: str,
    metadata_dim: int | None = None,
    pretrained: bool | str | Path | None = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build one frozen model family without any network access.

    ``pretrained=False`` exists for synthetic CPU/CUDA contract tests. Production
    execution must pass ``True`` (or the family's exact pinned-source alias).
    """

    if model_family == "deeplabv3_resnet50":
        return _build_deeplab(input_mode, metadata_dim, pretrained)
    if model_family == "segformer_mit_b3":
        return _build_segformer(input_mode, metadata_dim, pretrained)
    raise ModelContractError(f"model_family must be one of {MODEL_FAMILIES}")


__all__ = [
    "Core222SegFormerB3",
    "INPUT_MODES",
    "MODEL_FAMILIES",
    "ModelContractError",
    "PINNED_SEGFORMER_CHECKPOINT",
    "PINNED_SEGFORMER_CHECKPOINT_SHA256",
    "PINNED_SEGFORMER_CONFIG",
    "PINNED_SEGFORMER_CONFIG_SHA256",
    "SEGFORMER_FUSED_CHANNELS",
    "build_model",
]
