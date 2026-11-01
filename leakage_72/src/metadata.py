"""Leakage-safe preprocessing for the five allowed process metadata fields.

The fitted state is a property of one outer-fold training partition.  Validation,
test, work identifiers, timestamps, labels, and the withheld process/environment
fields are never accepted by this module.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


META5_CATEGORICAL_FIELDS: tuple[str, ...] = (
    "work_method",
    "work_location",
    "material_type",
)
META5_CONTINUOUS_FIELDS: tuple[str, ...] = (
    "material_max_thickness",
    "material_min_thickness",
)
META5_FIELDS: tuple[str, ...] = META5_CATEGORICAL_FIELDS + META5_CONTINUOUS_FIELDS

# The public G3 table stores canonical values under ``work_process.<field>``.
# Accept that source spelling, but always serialize the short names fixed by the
# leakage_72 protocol.
META5_ALIASES: Mapping[str, str] = {
    **{field: field for field in META5_FIELDS},
    **{f"work_process.{field}": field for field in META5_FIELDS},
}

FORBIDDEN_METADATA_FIELDS: frozenset[str] = frozenset(
    {
        "work_id",
        "work_process.work_id",
        "filename",
        "file_name",
        "path",
        "image_path",
        "label_path",
        "datetime",
        "timestamp",
        "work_datetime",
        "work_process.work_datetime",
        "weld_progress",
        "weld_zone",
        "spatter_type",
        "spatter_distance",
        "spatter_temp",
        "annotations_auto",
        "image_caption",
        "label",
        "target",
        "pm2_5",
        "environment.pm2_5",
        "input_current",
        "work_process.input_current",
    }
)

UNKNOWN_CATEGORY = "__UNKNOWN__"


class MetadataContractError(ValueError):
    """A metadata mapping or fit population violates the frozen META5 contract."""


@dataclass(frozen=True)
class MetadataState:
    category_vocabulary: dict[str, tuple[str, ...]]
    categorical_imputer: dict[str, str]
    continuous_median: dict[str, float]
    continuous_mean: dict[str, float]
    continuous_std: dict[str, float]
    fitted_pair_key_sha256: str
    fitted_pair_count: int
    fitted_work_ids: tuple[str, ...]


def _record_value(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        if name not in record:
            raise MetadataContractError(f"metadata fit record lacks {name!r}")
        return record[name]
    if not hasattr(record, name):
        raise MetadataContractError(f"metadata fit record lacks {name!r}")
    return getattr(record, name)


def _forbidden_reason(field: str) -> bool:
    lowered = field.strip().lower()
    if lowered in FORBIDDEN_METADATA_FIELDS:
        return True
    tokens = tuple(token for token in lowered.replace("-", "_").split(".") if token)
    forbidden_tokens = {
        "work_id",
        "filename",
        "file_name",
        "path",
        "datetime",
        "timestamp",
        "weld_progress",
        "weld_zone",
        "spatter_type",
        "spatter_distance",
        "spatter_temp",
        "annotations_auto",
        "image_caption",
        "pm2_5",
        "input_current",
        "label",
        "target",
    }
    return any(token in forbidden_tokens for token in tokens)


def normalize_meta5_mapping(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return the five canonical short fields, rejecting every non-allowlisted key.

    Missing allowed fields remain missing and are handled only by state fitted on the
    training partition.  Passing an entire source JSON or G3 row is deliberately an
    error: callers must select the allowlist explicitly.
    """

    if not isinstance(metadata, Mapping):
        raise MetadataContractError("metadata must be a mapping")
    normalized: dict[str, Any] = {}
    for raw_key, value in metadata.items():
        if not isinstance(raw_key, str) or not raw_key:
            raise MetadataContractError("metadata keys must be non-empty strings")
        canonical = META5_ALIASES.get(raw_key)
        if canonical is None:
            if _forbidden_reason(raw_key):
                raise MetadataContractError(f"forbidden metadata field: {raw_key}")
            raise MetadataContractError(
                f"metadata field is outside the exact META5 allowlist: {raw_key}"
            )
        if canonical in normalized:
            raise MetadataContractError(
                f"duplicate META5 aliases supplied for {canonical}: {raw_key}"
            )
        normalized[canonical] = value
    return normalized


def _is_missing(value: Any) -> bool:
    # Pandas materializes empty numeric CSV cells as NaN.  They are the values the
    # train-fitted imputer is meant to handle; infinities remain hard failures.
    return (
        value is None
        or (isinstance(value, str) and not value.strip())
        or (
            isinstance(value, (float, np.floating))
            and math.isnan(float(value))
        )
    )


def _categorical_token(value: Any, field: str) -> str | None:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        raise MetadataContractError(f"boolean categorical metadata is invalid: {field}")
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise FloatingPointError(f"non-finite categorical metadata: {field}={value!r}")
    token = str(value).strip()
    if not token or token == UNKNOWN_CATEGORY:
        raise MetadataContractError(f"reserved/empty categorical value: {field}={value!r}")
    return token


def _continuous_value(value: Any, field: str) -> float | None:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        raise MetadataContractError(f"boolean continuous metadata is invalid: {field}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise MetadataContractError(
            f"continuous metadata is not numeric: {field}={value!r}"
        ) from error
    if not math.isfinite(parsed):
        raise FloatingPointError(f"non-finite continuous metadata: {field}={value!r}")
    return parsed


class MetadataPreprocessor:
    """One-hot/standardization state fitted exclusively on ``role == 'train'`` rows."""

    def __init__(self) -> None:
        self.state: MetadataState | None = None

    def _require_state(self) -> MetadataState:
        if self.state is None:
            raise RuntimeError("metadata preprocessor has not been fit")
        return self.state

    @property
    def output_dimension(self) -> int:
        state = self._require_state()
        return sum(len(state.category_vocabulary[field]) for field in META5_CATEGORICAL_FIELDS) + len(
            META5_CONTINUOUS_FIELDS
        )

    def fit(self, records: Sequence[Any]) -> "MetadataPreprocessor":
        if self.state is not None:
            raise MetadataContractError("metadata preprocessor may be fit only once")
        if not records:
            raise MetadataContractError("cannot fit metadata preprocessing on an empty partition")

        normalized_rows: list[dict[str, Any]] = []
        pair_keys: list[str] = []
        work_ids: list[str] = []
        for record in records:
            role = _record_value(record, "role")
            if role != "train":
                raise MetadataContractError(
                    "metadata vocabulary/imputer/scaler may be fit only on role='train'"
                )
            pair_key = _record_value(record, "pair_key")
            work_id = _record_value(record, "work_id")
            metadata = _record_value(record, "metadata")
            if not isinstance(pair_key, str) or not pair_key:
                raise MetadataContractError("fit pair_key must be a non-empty string")
            if not isinstance(work_id, str) or not work_id:
                raise MetadataContractError("fit work_id must be a non-empty string")
            normalized_rows.append(normalize_meta5_mapping(metadata))
            pair_keys.append(pair_key)
            work_ids.append(work_id)
        if len(pair_keys) != len(set(pair_keys)):
            raise MetadataContractError("metadata fit partition contains duplicate pair_key")

        vocabularies: dict[str, tuple[str, ...]] = {}
        categorical_imputer: dict[str, str] = {}
        for field in META5_CATEGORICAL_FIELDS:
            observed = [
                token
                for row in normalized_rows
                if (token := _categorical_token(row.get(field), field)) is not None
            ]
            if not observed:
                raise MetadataContractError(f"no observed training value for {field}")
            counts = Counter(observed)
            # Deterministic tie break independent of input row order.
            imputed = min(counts, key=lambda token: (-counts[token], token))
            vocabulary = tuple(sorted(counts)) + (UNKNOWN_CATEGORY,)
            vocabularies[field] = vocabulary
            categorical_imputer[field] = imputed

        medians: dict[str, float] = {}
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for field in META5_CONTINUOUS_FIELDS:
            observed = [
                value
                for row in normalized_rows
                if (value := _continuous_value(row.get(field), field)) is not None
            ]
            if not observed:
                raise MetadataContractError(f"no observed training value for {field}")
            array = np.asarray(observed, dtype=np.float64)
            median = float(np.median(array))
            mean = float(array.mean())
            std = float(array.std(ddof=0))
            medians[field] = median
            means[field] = mean
            stds[field] = std if std > 0.0 else 1.0

        relation = "\n".join(sorted(pair_keys)).encode("utf-8")
        self.state = MetadataState(
            category_vocabulary=vocabularies,
            categorical_imputer=categorical_imputer,
            continuous_median=medians,
            continuous_mean=means,
            continuous_std=stds,
            fitted_pair_key_sha256=hashlib.sha256(relation).hexdigest(),
            fitted_pair_count=len(pair_keys),
            fitted_work_ids=tuple(sorted(set(work_ids))),
        )
        return self

    def transform(self, metadata: Mapping[str, Any]) -> np.ndarray:
        state = self._require_state()
        row = normalize_meta5_mapping(metadata)
        encoded: list[float] = []
        for field in META5_CATEGORICAL_FIELDS:
            token = _categorical_token(row.get(field), field)
            if token is None:
                token = state.categorical_imputer[field]
            vocabulary = state.category_vocabulary[field]
            if token not in vocabulary[:-1]:
                token = UNKNOWN_CATEGORY
            encoded.extend(float(token == level) for level in vocabulary)
        for field in META5_CONTINUOUS_FIELDS:
            value = _continuous_value(row.get(field), field)
            if value is None:
                value = state.continuous_median[field]
            encoded.append((value - state.continuous_mean[field]) / state.continuous_std[field])
        output = np.asarray(encoded, dtype=np.float32)
        if output.shape != (self.output_dimension,) or not np.isfinite(output).all():
            raise FloatingPointError("metadata encoding is non-finite or has the wrong shape")
        return output

    # Compatibility with the earlier framework spelling.
    transform_mapping = transform

    def state_dict(self) -> dict[str, Any]:
        state = self._require_state()
        return {
            "schema_version": "1.0",
            "fields": list(META5_FIELDS),
            "categorical_fields": list(META5_CATEGORICAL_FIELDS),
            "continuous_fields": list(META5_CONTINUOUS_FIELDS),
            "category_vocabulary": {
                field: list(state.category_vocabulary[field])
                for field in META5_CATEGORICAL_FIELDS
            },
            "categorical_imputer": dict(state.categorical_imputer),
            "continuous_median": dict(state.continuous_median),
            "continuous_mean": dict(state.continuous_mean),
            "continuous_std": dict(state.continuous_std),
            "fitted_pair_key_sha256": state.fitted_pair_key_sha256,
            "fitted_pair_count": state.fitted_pair_count,
            "fitted_work_ids": list(state.fitted_work_ids),
            "output_dimension": self.output_dimension,
            "fit_scope": "outer_fold_train_partition_only",
            "unknown_category_policy": "explicit_unknown_level",
        }

    def state_sha256(self) -> str:
        payload = json.dumps(
            self.state_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


# Backward-readable name for callers familiar with the upstream module.
ConfirmatoryMetadataPreprocessor = MetadataPreprocessor
