"""Exact-pair RGB/IR records, RGB targets, and synchronized safe transforms."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import Dataset

from .metadata import MetadataPreprocessor, normalize_meta5_mapping


INPUT_MODES: tuple[str, ...] = ("rgb", "rgb_meta5", "rgb_global_ir")
MASK_VALUES: frozenset[int] = frozenset({0, 1, 2, 255})
PAIR_KEY_PATTERN = re.compile(r"^(W[0-9]{3})_(.+)$")


class DataContractError(ValueError):
    """A record, asset, label, or transform violates the leakage_72 contract."""


@dataclass(frozen=True)
class DataRecord:
    pair_key: str
    work_id: str
    rgb_image: Path
    rgb_label: Path
    ir_image: Path
    rgb_image_size_bytes: int | None
    rgb_image_sha256: str | None
    rgb_label_size_bytes: int | None
    rgb_label_sha256: str | None
    ir_image_size_bytes: int | None
    ir_image_sha256: str | None
    rgb_source_class2_pixels: int | None
    rgb_target_class2_pixels: int | None
    metadata: Mapping[str, Any]
    role: str


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        if name not in record:
            raise DataContractError(f"record lacks {name!r}")
        return record[name]
    if not hasattr(record, name):
        raise DataContractError(f"record lacks {name!r}")
    return getattr(record, name)


def _optional_field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _optional_nonnegative_integer(record: Any, name: str) -> int | None:
    value = _optional_field(record, name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DataContractError(f"{name} must be a non-negative integer when present")
    return value


def _optional_sha256(record: Any, name: str) -> str | None:
    value = _optional_field(record, name)
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise DataContractError(f"{name} must be a lowercase SHA-256 when present")
    return value


def coerce_record(record: Any) -> DataRecord:
    """Coerce any duck-typed record with the documented seven fields."""

    pair_key = _field(record, "pair_key")
    work_id = _field(record, "work_id")
    role = _field(record, "role")
    metadata = _field(record, "metadata")
    if not isinstance(pair_key, str) or PAIR_KEY_PATTERN.fullmatch(pair_key) is None:
        raise DataContractError(f"invalid pair_key: {pair_key!r}")
    if not isinstance(work_id, str) or not work_id:
        raise DataContractError("work_id must be a non-empty string")
    if not isinstance(role, str) or role not in {
        "train",
        "validation_monitor",
        "test",
        "evaluation",
    }:
        raise DataContractError(
            "role must be train, validation_monitor, test, or evaluation"
        )
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise DataContractError("record metadata must be a mapping or null when unused")
    value = DataRecord(
        pair_key=pair_key,
        work_id=work_id,
        rgb_image=Path(_field(record, "rgb_image")),
        rgb_label=Path(_field(record, "rgb_label")),
        ir_image=Path(_field(record, "ir_image")),
        rgb_image_size_bytes=_optional_nonnegative_integer(
            record, "rgb_image_size_bytes"
        ),
        rgb_image_sha256=_optional_sha256(record, "rgb_image_sha256"),
        rgb_label_size_bytes=_optional_nonnegative_integer(
            record, "rgb_label_size_bytes"
        ),
        rgb_label_sha256=_optional_sha256(record, "rgb_label_sha256"),
        ir_image_size_bytes=_optional_nonnegative_integer(
            record, "ir_image_size_bytes"
        ),
        ir_image_sha256=_optional_sha256(record, "ir_image_sha256"),
        rgb_source_class2_pixels=_optional_nonnegative_integer(
            record, "rgb_source_class2_pixels"
        ),
        rgb_target_class2_pixels=_optional_nonnegative_integer(
            record, "rgb_target_class2_pixels"
        ),
        metadata=metadata,
        role=role,
    )
    _validate_pair_paths(value)
    return value


def _validate_pair_paths(record: DataRecord) -> None:
    match = PAIR_KEY_PATTERN.fullmatch(record.pair_key)
    if match is None:
        raise DataContractError(f"invalid pair_key: {record.pair_key}")
    work_id, suffix = match.groups()
    if record.work_id != work_id:
        raise DataContractError(
            f"pair_key/work_id mismatch: {record.pair_key} versus {record.work_id}"
        )
    expected = {
        "rgb_image": f"{work_id}_RGB_{suffix}",
        "rgb_label": f"{work_id}_RGB_{suffix}",
        "ir_image": f"{work_id}_IR_{suffix}",
    }
    observed = {
        "rgb_image": record.rgb_image.stem,
        "rgb_label": record.rgb_label.stem,
        "ir_image": record.ir_image.stem,
    }
    if observed != expected:
        raise DataContractError(
            "RGB image/label and IR image are not the exact pair_key timestamp: "
            f"expected={expected}, observed={observed}"
        )
    if record.rgb_image.suffix.lower() != ".png" or record.ir_image.suffix.lower() != ".png":
        raise DataContractError("RGB and IR assets must be PNG files")
    if record.rgb_label.suffix.lower() != ".json":
        raise DataContractError("RGB target asset must be JSON")


def validate_exact_pairing(records: Sequence[Any]) -> tuple[DataRecord, ...]:
    """Validate exact pairing without changing the caller's sampler layout."""

    if not records:
        raise DataContractError("record support is empty")
    converted = tuple(coerce_record(record) for record in records)
    keys = [record.pair_key for record in converted]
    if len(keys) != len(set(keys)):
        raise DataContractError("record support contains duplicate pair_key")
    return converted


def _verified_bytes(
    path: Path,
    *,
    expected_size_bytes: int | None,
    expected_sha256: str | None,
) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise DataContractError(f"asset is missing, non-regular, or a symlink: {path}")
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise DataContractError(f"cannot read asset bytes: {path}") from error
    if expected_size_bytes is not None and len(payload) != expected_size_bytes:
        raise DataContractError(f"asset size differs from frozen G1 index: {path}")
    if (
        expected_sha256 is not None
        and hashlib.sha256(payload).hexdigest() != expected_sha256
    ):
        raise DataContractError(f"asset SHA-256 differs from frozen G1 index: {path}")
    return payload


def _strict_json(
    path: Path,
    *,
    expected_size_bytes: int | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in items:
            if key in output:
                raise DataContractError(f"duplicate JSON key in {path}: {key}")
            output[key] = value
        return output

    def constant(value: str) -> None:
        raise DataContractError(f"non-finite JSON constant in {path}: {value}")

    try:
        payload = _verified_bytes(
            path,
            expected_size_bytes=expected_size_bytes,
            expected_sha256=expected_sha256,
        )
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DataContractError(f"cannot read strict label JSON: {path}") from error
    if not isinstance(value, dict):
        raise DataContractError(f"label JSON root must be an object: {path}")
    return value


Point = tuple[float, float]


def _points(raw: Any, label: str) -> list[Point]:
    if not isinstance(raw, list) or len(raw) < 3:
        raise DataContractError(f"{label} must contain at least three points")
    output: list[Point] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping) or not {"x", "y"}.issubset(item):
            raise DataContractError(f"{label} point {index} is malformed")
        try:
            x, y = float(item["x"]), float(item["y"])
        except (TypeError, ValueError) as error:
            raise DataContractError(f"{label} point {index} is non-numeric") from error
        if not math.isfinite(x) or not math.isfinite(y):
            raise DataContractError(f"{label} point {index} is non-finite")
        output.append((x, y))
    return output


def _clip_polygon(points: Sequence[Point]) -> list[Point]:
    """Sutherland-Hodgman clip to the normalized unit square."""

    def clip(
        polygon: Sequence[Point], inside: Any, intersection: Any
    ) -> list[Point]:
        if not polygon:
            return []
        result: list[Point] = []
        previous = polygon[-1]
        previous_inside = inside(previous)
        for current in polygon:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    result.append(intersection(previous, current))
                result.append(current)
            elif previous_inside:
                result.append(intersection(previous, current))
            previous, previous_inside = current, current_inside
        return result

    def vertical(a: Point, b: Point, x: float) -> Point:
        if b[0] == a[0]:
            return (x, a[1])
        ratio = (x - a[0]) / (b[0] - a[0])
        return (x, a[1] + ratio * (b[1] - a[1]))

    def horizontal(a: Point, b: Point, y: float) -> Point:
        if b[1] == a[1]:
            return (a[0], y)
        ratio = (y - a[1]) / (b[1] - a[1])
        return (a[0] + ratio * (b[0] - a[0]), y)

    clipped = list(points)
    clipped = clip(clipped, lambda p: p[0] >= 0.0, lambda a, b: vertical(a, b, 0.0))
    clipped = clip(clipped, lambda p: p[0] <= 1.0, lambda a, b: vertical(a, b, 1.0))
    clipped = clip(clipped, lambda p: p[1] >= 0.0, lambda a, b: horizontal(a, b, 0.0))
    clipped = clip(clipped, lambda p: p[1] <= 1.0, lambda a, b: horizontal(a, b, 1.0))
    deduplicated: list[Point] = []
    for point in clipped:
        bounded = (min(1.0, max(0.0, point[0])), min(1.0, max(0.0, point[1])))
        if not deduplicated or bounded != deduplicated[-1]:
            deduplicated.append(bounded)
    if len(deduplicated) > 1 and deduplicated[0] == deduplicated[-1]:
        deduplicated.pop()
    area = abs(
        sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(
                deduplicated, deduplicated[1:] + deduplicated[:1]
            )
        )
    ) / 2.0
    if len(deduplicated) < 3 or area <= 1e-12:
        raise DataContractError("polygon is empty/degenerate after unit-square clipping")
    return deduplicated


def _pixel_points(points: Sequence[Point], width: int, height: int) -> list[tuple[int, int]]:
    return [(round(x * (width - 1)), round(y * (height - 1))) for x, y in points]


def rasterize_rgb_label(
    document: Mapping[str, Any], width: int, height: int, *, ignore_index: int = 255
) -> Image.Image:
    """Rasterize the RGB distance target with exact ``255 > 2 > 1 > 0`` priority."""

    if not isinstance(document, Mapping) or width <= 0 or height <= 0:
        raise DataContractError("invalid RGB label document or geometry")
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    objects = document.get("spatter_annotations") or []
    if not isinstance(objects, list):
        raise DataContractError("spatter_annotations must be a list")
    # Drawing normal first and abnormal second implements abnormal-over-normal.
    for class_value in (1, 2):
        for index, item in enumerate(objects):
            if not isinstance(item, Mapping):
                raise DataContractError(f"spatter annotation {index} is not an object")
            observed_class = item.get("spatter_type")
            if observed_class not in (1, 2):
                raise DataContractError(
                    f"spatter annotation {index} has invalid raw spatter_type {observed_class!r}"
                )
            if observed_class != class_value:
                continue
            polygon = _clip_polygon(_points(item.get("points"), f"spatter {index}"))
            draw.polygon(_pixel_points(polygon, width, height), fill=class_value)
    annotations = document.get("annotations") or {}
    if not isinstance(annotations, Mapping):
        raise DataContractError("annotations must be an object")
    weld = _clip_polygon(_points(annotations.get("weld_zone"), "weld_zone"))
    draw.polygon(_pixel_points(weld, width, height), fill=ignore_index)
    values = set(np.unique(np.asarray(mask, dtype=np.uint8)).tolist())
    if not values.issubset(MASK_VALUES):
        raise DataContractError(f"rasterizer produced invalid classes: {sorted(values)}")
    return mask


@dataclass(frozen=True)
class TransformConfig:
    width: int = 640
    height: int = 480
    training: bool = False
    horizontal_flip_probability: float = 0.0
    brightness_jitter: float = 0.0
    contrast_jitter: float = 0.0
    rgb_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    rgb_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    ir_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    ir_std: tuple[float, float, float] = (0.229, 0.224, 0.225)


class SynchronizedRGBIRMaskTransform:
    """Synchronize geometry; resize RGB bilinearly, mask nearest, never resize IR."""

    def __init__(self, config: TransformConfig | None = None):
        self.config = config or TransformConfig()
        cfg = self.config
        if cfg.width <= 0 or cfg.height <= 0:
            raise DataContractError("transform dimensions must be positive")
        if not 0.0 <= cfg.horizontal_flip_probability <= 1.0:
            raise DataContractError("horizontal_flip_probability must be in [0,1]")
        if cfg.brightness_jitter < 0 or cfg.contrast_jitter < 0:
            raise DataContractError("photometric jitter radii must be non-negative")
        if any(value <= 0 for value in (*cfg.rgb_std, *cfg.ir_std)):
            raise DataContractError("normalization standard deviations must be positive")

    @staticmethod
    def _rand(generator: torch.Generator | None) -> float:
        return float(torch.rand((), generator=generator).item())

    @staticmethod
    def _tensor(image: Image.Image, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean_tensor) / std_tensor
        if not torch.isfinite(tensor).all():
            raise FloatingPointError("non-finite image tensor after transform")
        return tensor

    def __call__(
        self,
        rgb: Image.Image,
        mask: Image.Image,
        ir: Image.Image | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        cfg = self.config
        if rgb.size != mask.size:
            raise DataContractError("RGB image and source RGB mask geometry differ")
        source_values = set(np.unique(np.asarray(mask.convert("L"), dtype=np.uint8)).tolist())
        if not source_values.issubset(MASK_VALUES):
            raise DataContractError(
                f"source mask contains invalid classes: {sorted(source_values)}"
            )
        if ir is not None and ir.size != (cfg.width, cfg.height):
            raise DataContractError(
                f"IR must remain native {cfg.width}x{cfg.height}; observed {ir.size}"
            )
        generator: torch.Generator | None = None
        if seed is not None:
            if not isinstance(seed, int) or seed < 0:
                raise DataContractError("augmentation seed must be a non-negative integer")
            generator = torch.Generator().manual_seed(seed)

        rgb = rgb.convert("RGB").resize(
            (cfg.width, cfg.height), resample=Image.Resampling.BILINEAR
        )
        mask = mask.convert("L").resize(
            (cfg.width, cfg.height), resample=Image.Resampling.NEAREST
        )
        # Conversion is mode-only. Spatial resampling of native IR is prohibited.
        ir = ir.convert("RGB") if ir is not None else None
        flip = cfg.training and self._rand(generator) < cfg.horizontal_flip_probability
        if flip:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if ir is not None:
                ir = ir.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # Photometric jitter is RGB-only; geometry remains shared by all three tensors.
        if cfg.training and cfg.brightness_jitter:
            factor = 1.0 + (2.0 * self._rand(generator) - 1.0) * cfg.brightness_jitter
            rgb = ImageEnhance.Brightness(rgb).enhance(factor)
        if cfg.training and cfg.contrast_jitter:
            factor = 1.0 + (2.0 * self._rand(generator) - 1.0) * cfg.contrast_jitter
            rgb = ImageEnhance.Contrast(rgb).enhance(factor)

        mask_array = np.asarray(mask, dtype=np.uint8).copy()
        values = set(np.unique(mask_array).tolist())
        if not values.issubset(MASK_VALUES):
            raise DataContractError(f"mask resize introduced invalid classes: {sorted(values)}")
        rgb_tensor = self._tensor(rgb, cfg.rgb_mean, cfg.rgb_std)
        ir_tensor = self._tensor(ir, cfg.ir_mean, cfg.ir_std) if ir is not None else None
        mask_tensor = torch.from_numpy(mask_array).to(dtype=torch.long)
        return rgb_tensor, ir_tensor, mask_tensor


class PairedRGBDataset(Dataset[dict[str, Any]]):
    """RGB-target dataset over one already-frozen exact paired support."""

    def __init__(
        self,
        records: Sequence[Any],
        transform: SynchronizedRGBIRMaskTransform,
        *,
        input_mode: str,
        metadata_preprocessor: MetadataPreprocessor | None = None,
        base_seed: int = 0,
    ) -> None:
        if input_mode not in INPUT_MODES:
            raise DataContractError(f"input_mode must be one of {INPUT_MODES}")
        if not isinstance(base_seed, int) or base_seed < 0:
            raise DataContractError("base_seed must be a non-negative integer")
        self.records = validate_exact_pairing(records)
        self.transform = transform
        self.input_mode = input_mode
        self.metadata_preprocessor = metadata_preprocessor
        self.base_seed = base_seed
        self.epoch = 0
        if input_mode == "rgb_meta5":
            if metadata_preprocessor is None:
                raise DataContractError("rgb_meta5 requires a fitted MetadataPreprocessor")
            metadata_preprocessor._require_state()
            for record in self.records:
                normalize_meta5_mapping(record.metadata)
        elif metadata_preprocessor is not None:
            raise DataContractError("metadata preprocessor is allowed only for rgb_meta5")

    def set_epoch(self, epoch: int) -> None:
        if not isinstance(epoch, int) or epoch < 0:
            raise DataContractError("epoch must be a non-negative integer")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def _augmentation_seed(self, pair_key: str) -> int:
        payload = f"leakage72|{self.base_seed}|{self.epoch}|{pair_key}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")

    @staticmethod
    def _open_png(
        path: Path,
        sensor: str,
        *,
        expected_size_bytes: int | None,
        expected_sha256: str | None,
    ) -> Image.Image:
        try:
            payload = _verified_bytes(
                path,
                expected_size_bytes=expected_size_bytes,
                expected_sha256=expected_sha256,
            )
            with Image.open(io.BytesIO(payload)) as handle:
                if handle.format != "PNG":
                    raise DataContractError(f"{sensor} asset is not PNG: {path}")
                image = handle.convert("RGB")
                image.load()
                return image
        except OSError as error:
            raise DataContractError(f"cannot decode {sensor} asset: {path}") from error

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        rgb = self._open_png(
            record.rgb_image,
            "RGB",
            expected_size_bytes=record.rgb_image_size_bytes,
            expected_sha256=record.rgb_image_sha256,
        )
        document = _strict_json(
            record.rgb_label,
            expected_size_bytes=record.rgb_label_size_bytes,
            expected_sha256=record.rgb_label_sha256,
        )
        mask = rasterize_rgb_label(document, rgb.width, rgb.height, ignore_index=255)
        source_class2_pixels = int(
            np.count_nonzero(np.asarray(mask, dtype=np.uint8) == 2)
        )
        if (
            record.rgb_source_class2_pixels is not None
            and source_class2_pixels != record.rgb_source_class2_pixels
        ):
            raise DataContractError(
                "source RGB abnormal pixels disagree with frozen G2/frame support"
            )
        ir = (
            self._open_png(
                record.ir_image,
                "IR",
                expected_size_bytes=record.ir_image_size_bytes,
                expected_sha256=record.ir_image_sha256,
            )
            if self.input_mode == "rgb_global_ir"
            else None
        )
        rgb_tensor, ir_tensor, mask_tensor = self.transform(
            rgb, mask, ir, seed=self._augmentation_seed(record.pair_key)
        )
        target_class2_pixels = int(torch.count_nonzero(mask_tensor == 2).item())
        if (
            record.rgb_target_class2_pixels is not None
            and target_class2_pixels != record.rgb_target_class2_pixels
        ):
            raise DataContractError(
                "640x480 RGB abnormal pixels disagree with frozen G2/frame support"
            )
        if self.input_mode == "rgb_meta5":
            assert self.metadata_preprocessor is not None
            metadata = torch.from_numpy(
                np.array(self.metadata_preprocessor.transform(record.metadata), copy=True)
            )
        else:
            metadata = torch.empty(0, dtype=torch.float32)
        if ir_tensor is None:
            ir_tensor = torch.empty(0, dtype=torch.float32)
        return {
            "rgb": rgb_tensor,
            "image": rgb_tensor,
            "mask": mask_tensor,
            "metadata": metadata,
            "ir": ir_tensor,
            "pair_key": record.pair_key,
            "work_id": record.work_id,
            "role": record.role,
        }


# Short compatibility alias for the runner.
Leakage72Dataset = PairedRGBDataset
