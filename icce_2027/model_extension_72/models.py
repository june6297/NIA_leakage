"""Offline, RGB-only model references for the ICCE architecture replication.

SegFormer-B0 uses NVIDIA's ImageNet-1K MiT-B0 encoder and a completely fresh
Hugging Face segmentation decoder. U-Net-R50 follows the default SMP v0.5.0
five-stage decoder topology, implemented locally using torchvision's encoder.
See assets/MODEL_ASSETS.md for sources, initialization, and interpretation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from transformers import SegformerConfig, SegformerForSemanticSegmentation


MODEL_NAMES = ("segformer_b0", "unet_resnet50")
MODEL_FAMILIES = MODEL_NAMES
ASSET_ROOT = Path(__file__).resolve().parent / "assets"
PINNED_MIT_CONFIG = ASSET_ROOT / "mit_b0_config.json"
PINNED_MIT_CONFIG_SHA256 = "e2378ac7c7a6981d6bdd1d9ccf29b611264c382afce89c561f39c9291164ff91"
PINNED_MIT_CHECKPOINT = ASSET_ROOT / "mit_b0_imagenet1k.bin"
PINNED_MIT_SHA256 = "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc"
PINNED_MIT_REVISION = "80983a413c30d36a39c20203974ae7807835e2b4"
PINNED_RESNET_CHECKPOINT = Path("/home/choi/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth")
PINNED_RESNET_SHA256 = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
NUM_CLASSES = 3


class ModelContractError(ValueError):
    """The frozen RGB model or initialization contract was violated."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_asset(path: Path, expected: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Pinned regular asset is unavailable; no runtime download: {path}")
    observed = _sha256(path)
    if observed != expected:
        raise ModelContractError(f"Pinned asset hash drift: {path}; expected {expected}, got {observed}")
    return observed


def _state_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(f"{key}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _load_tensor_mapping(path: Path, expected: str) -> Mapping[str, torch.Tensor]:
    _verified_asset(path, expected)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not state or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ModelContractError("Pretrained asset must be a nonempty tensor state mapping")
    return state


def _strict_encoder_load(
    encoder: nn.Module, state: Mapping[str, torch.Tensor], *, legacy_batch_counters: bool = False,
) -> dict[str, Any]:
    """Verify complete source coverage, explicitly handling old ResNet BN counters."""
    expected = encoder.state_dict()
    missing = set(expected) - set(state)
    extra = set(state) - set(expected)
    permitted = {key for key in expected if key.endswith(".num_batches_tracked")} if legacy_batch_counters else set()
    if extra or missing - permitted:
        raise ModelContractError(f"Encoder key mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    complete = dict(state)
    for key in sorted(missing):
        # The frozen torchvision V1 checkpoint predates these bookkeeping buffers.
        complete[key] = torch.zeros_like(expected[key])
    encoder.load_state_dict(complete, strict=True)
    return {"source_encoder_key_count": len(state), "encoder_state_key_count": len(expected),
            "zero_initialized_legacy_batch_counters": sorted(missing)}


def _validate_input(rgb: torch.Tensor, metadata: Any, ir: Any) -> None:
    if metadata is not None or ir is not None:
        raise ModelContractError("These RGB-only models reject metadata and IR inputs")
    if rgb.ndim != 4 or rgb.shape[0] < 1 or rgb.shape[1] != 3 or min(rgb.shape[-2:]) < 32:
        raise ModelContractError("RGB must have shape [N,3,H,W], N > 0, H/W >= 32")
    if not rgb.is_floating_point():
        raise ModelContractError("RGB must be floating point")
    if not torch.isfinite(rgb).all():
        raise FloatingPointError("Non-finite RGB input")


def _validate_logits(logits: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
    if logits.shape != (rgb.shape[0], NUM_CLASSES, *rgb.shape[-2:]):
        raise ModelContractError("Output must contain full-resolution three-class logits")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite segmentation logits")
    return logits


class SegFormerB0(nn.Module):
    def __init__(self, base: SegformerForSemanticSegmentation) -> None:
        super().__init__()
        self.backbone = base.segformer
        self.classifier = base.decode_head

    def forward(self, rgb: torch.Tensor, metadata: Any = None, ir: Any = None) -> torch.Tensor:
        _validate_input(rgb, metadata, ir)
        features = self.backbone(rgb, output_hidden_states=True, return_dict=True).hidden_states
        logits = self.classifier(features)
        logits = F.interpolate(logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        return _validate_logits(logits, rgb)


class _ResNet50Encoder(nn.Module):
    """Torchvision ResNet-50, standard classification strides, output stride 32."""

    def __init__(self) -> None:
        super().__init__()
        base = resnet50(weights=None)
        for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"):
            setattr(self, name, getattr(base, name))

    def forward(self, rgb: torch.Tensor) -> list[torch.Tensor]:
        stem = self.relu(self.bn1(self.conv1(rgb)))
        stage1 = self.layer1(self.maxpool(stem))
        stage2 = self.layer2(stage1)
        stage3 = self.layer3(stage2)
        stage4 = self.layer4(stage3)
        return [rgb, stem, stage1, stage2, stage3, stage4]


class _UNetBlock(nn.Module):
    def __init__(self, incoming: int, skip: int, outgoing: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(incoming + skip, outgoing, 3, padding=1, bias=False),
            nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, size: tuple[int, int], skip: torch.Tensor | None) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="nearest")
        if skip is not None:
            x = torch.cat((x, skip), dim=1)
        return self.conv2(self.conv1(x))


class _UNetDecoder(nn.Module):
    """SMP-style default topology; no attention, auxiliary head, or center block."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            _UNetBlock(incoming, skip, outgoing)
            for incoming, skip, outgoing in zip(
                (2048, 256, 128, 64, 32), (1024, 512, 256, 64, 0), (256, 128, 64, 32, 16)
            )
        ])
        self.segmentation_head = nn.Conv2d(16, NUM_CLASSES, 3, padding=1)
        # Match the documented reference's decoder/head initialization policy.
        for module in self.blocks.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.segmentation_head.weight)
        nn.init.zeros_(self.segmentation_head.bias)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        x = features[-1]
        skips = list(reversed(features[1:-1]))
        target_sizes = [feature.shape[-2:] for feature in reversed(features[:-1])]
        for index, block in enumerate(self.blocks):
            x = block(x, target_sizes[index], skips[index] if index < len(skips) else None)
        return self.segmentation_head(x)


class UNetResNet50(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _ResNet50Encoder()
        self.classifier = _UNetDecoder()

    def forward(self, rgb: torch.Tensor, metadata: Any = None, ir: Any = None) -> torch.Tensor:
        _validate_input(rgb, metadata, ir)
        return _validate_logits(self.classifier(self.backbone(rgb)), rgb)


def build_model(
    model_name: str,
    input_mode: str = "rgb",
    metadata_dim: int | None = None,
    pretrained: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build with hash-verified local weights; False is for synthetic tests only.

    The caller sets the seed before construction. All A/E1000/X conditions for
    the same model and seed must start from the same complete state hash.
    No path invokes from_pretrained or performs a network request.
    """
    if model_name not in MODEL_NAMES:
        raise ModelContractError(f"model_name must be one of {MODEL_NAMES}")
    if input_mode != "rgb" or metadata_dim not in (None, 0):
        raise ModelContractError("Only RGB without metadata dimensions is supported")
    if not isinstance(pretrained, bool):
        raise ModelContractError("pretrained must be a bool; arbitrary asset sources are forbidden")

    architecture_config: dict[str, Any]
    loading_record: dict[str, Any] = {}
    if model_name == "segformer_b0":
        config_hash = _verified_asset(PINNED_MIT_CONFIG, PINNED_MIT_CONFIG_SHA256)
        config = SegformerConfig.from_json_file(str(PINNED_MIT_CONFIG))
        if (tuple(config.hidden_sizes), tuple(config.depths), config.decoder_hidden_size) != (
            (32, 64, 160, 256), (2, 2, 2, 2), 256
        ):
            raise ModelContractError("Pinned config is not the frozen MiT-B0/256 topology")
        config.num_labels = NUM_CLASSES
        config.id2label = {0: "background", 1: "distance-normal", 2: "distance-abnormal"}
        config.label2id = {value: key for key, value in config.id2label.items()}
        config.semantic_loss_ignore_index = 255
        base = SegformerForSemanticSegmentation(config)
        model: nn.Module = SegFormerB0(base)
        architecture_config = {"path": str(PINNED_MIT_CONFIG), "sha256": config_hash,
                               "depths": [2, 2, 2, 2], "hidden_sizes": [32, 64, 160, 256],
                               "decoder_hidden_size": 256, "encoder_output_stride": 32,
                               "native_logit_stride": 4, "full_resolution_upsampling": "bilinear_align_corners_false"}
        source_path, source_hash = PINNED_MIT_CHECKPOINT, PINNED_MIT_SHA256
        discarded_keys = {"classifier.weight", "classifier.bias"}
        if pretrained:
            state = _load_tensor_mapping(source_path, source_hash)
            if set(key for key in state if not key.startswith("segformer.")) != discarded_keys:
                raise ModelContractError("MiT source must contain only its encoder and ImageNet classifier")
            if tuple(state["classifier.weight"].shape) != (1000, 256) or tuple(state["classifier.bias"].shape) != (1000,):
                raise ModelContractError("MiT source does not have the expected ImageNet-1000 classifier")
            encoder = {key.removeprefix("segformer."): value for key, value in state.items()
                       if key.startswith("segformer.")}
            loading_record = _strict_encoder_load(model.backbone, encoder)
    else:
        model = UNetResNet50()
        architecture_config = {"encoder": "torchvision_resnet50", "encoder_output_stride": 32,
                               "decoder_channels": [256, 128, 64, 32, 16], "decoder_depth": 5,
                               "upsampling": "nearest", "normalization": "batchnorm", "attention": None,
                               "segmentation_head_kernel": 3,
                               "reference": "https://github.com/qubvel-org/segmentation_models.pytorch/tree/v0.5.0/segmentation_models_pytorch/decoders/unet",
                               "difference_from_deeplab_encoder": "standard_stride32_instead_of_dilated_stride8"}
        source_path, source_hash = PINNED_RESNET_CHECKPOINT, PINNED_RESNET_SHA256
        discarded_keys = {"fc.weight", "fc.bias"}
        if pretrained:
            state = _load_tensor_mapping(source_path, source_hash)
            if not discarded_keys.issubset(state) or tuple(state["fc.weight"].shape) != (1000, 2048):
                raise ModelContractError("ResNet source does not have the expected ImageNet classifier")
            encoder = {key: value for key, value in state.items() if key not in discarded_keys}
            loading_record = _strict_encoder_load(model.backbone, encoder, legacy_batch_counters=True)

    encoder_parameters = sum(parameter.numel() for parameter in model.backbone.parameters())
    decoder_parameters = sum(parameter.numel() for parameter in model.classifier.parameters())
    provenance = {
        "model_family": model_name,
        "architecture": "SegFormer-MiT-B0" if model_name == "segformer_b0" else "U-Net-ResNet50-SMP-style",
        "input_mode": "rgb", "num_classes": NUM_CLASSES, "metadata_dimension": None,
        "architecture_config": architecture_config,
        "initialization": {
            "kind": "imagenet1k_encoder_only_hash_verified" if pretrained else "none_synthetic_test_only",
            "path": str(source_path) if pretrained else None, "sha256": source_hash if pretrained else None,
            "source_classifier_discarded": pretrained, "source_classifier_classes": 1000 if pretrained else None,
            "discarded_keys": sorted(discarded_keys) if pretrained else [],
            "all_encoder_keys_strictly_loaded": pretrained,
            "encoder_loading": loading_record,
            "encoder_pretraining": "ImageNet-1K classification" if pretrained else "none",
            "segmentation_pretraining": False, "decoder_initialization": "entire_decoder_fresh_seeded",
            "offline_load": True, "network_download_allowed": False,
            "repository_id": "nvidia/mit-b0" if model_name == "segformer_b0" else "torchvision/ResNet50_Weights.IMAGENET1K_V1",
            "revision": PINNED_MIT_REVISION if model_name == "segformer_b0" else None,
        },
        "common_rgb_initialization": {"sha256": _state_sha256(model),
                                      "expected_equal_across_conditions_for_same_model_and_seed": True},
        "encoder_initialization_sha256": _state_sha256(model.backbone),
        "decoder_initialization_sha256": _state_sha256(model.classifier),
        "component_parameter_counts": {"rgb_encoder": encoder_parameters, "segmentation_decoder_and_head": decoder_parameters},
        "total_parameter_count": encoder_parameters + decoder_parameters,
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "cross_model_interpretation": "within_model_exposure_contrast_replication_not_architecture_only_effect",
        "pretraining_corpus_matched_at_dataset_level_only": True,
    }
    return model, provenance


__all__ = ["MODEL_NAMES", "MODEL_FAMILIES", "ModelContractError", "SegFormerB0", "UNetResNet50", "build_model"]
