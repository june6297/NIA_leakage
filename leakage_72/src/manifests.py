"""Read-only access to the frozen public-corpus manifests.

This module materializes identifiers and lineage only.  It never decodes an image,
creates a mask, imports torch, selects a checkpoint, or writes outside a run output.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
import subprocess
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

import pandas as pd

from .configuration import ExperimentConfig, load_experiment_config
from .constants import (
    EXPECTED_CONFIRMATORY_WORK_GROUPS,
    EXPECTED_CORRECTED_PAIRED_FRAMES,
    EXPECTED_DEVELOPMENT_MONITOR_FRAMES,
    EXPECTED_DEVELOPMENT_WORK_GROUPS,
    EXPECTED_P1T_TEST_BY_FOLD,
    EXPECTED_P1T_TRAIN_BY_FOLD,
    EXPECTED_P2_TEST_BY_FOLD,
    EXPECTED_P2_TRAIN_BY_FOLD,
    EXPECTED_PUBLIC_PAIRS,
    FROZEN_ASSET_SPEC,
    LEAKAGE_CONDITIONS,
    META5_CANONICAL_COLUMNS,
    META5_CATEGORICAL_FIELDS,
    META5_CONTINUOUS_FIELDS,
    META5_FIELDS,
    SEED_TO_POOL_REPLICATE,
    UPSTREAM_BINDING,
    UPSTREAM_ROOT,
)
from .io_utils import ordered_sequence_sha256, sequence_sha256, sha256_file


class FrozenManifestError(RuntimeError):
    """A frozen byte, schema, role, support, or pairing invariant changed."""


@dataclass(frozen=True, slots=True)
class FrameRecord:
    pair_key: str
    work_id: str
    allocation: str
    rgb_image: str
    rgb_label: str
    ir_image: str
    rgb_image_size_bytes: int
    rgb_image_sha256: str
    rgb_label_size_bytes: int
    rgb_label_sha256: str
    ir_image_size_bytes: int
    ir_image_sha256: str
    rgb_source_class2_pixels: int
    rgb_target_class2_pixels: int
    metadata: Mapping[str, int | float] | None
    role: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "pair_key": self.pair_key,
            "work_id": self.work_id,
            "allocation": self.allocation,
            "rgb_image": self.rgb_image,
            "rgb_label": self.rgb_label,
            "ir_image": self.ir_image,
            "rgb_image_size_bytes": self.rgb_image_size_bytes,
            "rgb_image_sha256": self.rgb_image_sha256,
            "rgb_label_size_bytes": self.rgb_label_size_bytes,
            "rgb_label_sha256": self.rgb_label_sha256,
            "ir_image_size_bytes": self.ir_image_size_bytes,
            "ir_image_sha256": self.ir_image_sha256,
            "rgb_source_class2_pixels": self.rgb_source_class2_pixels,
            "rgb_target_class2_pixels": self.rgb_target_class2_pixels,
            "metadata": None if self.metadata is None else dict(self.metadata),
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class SplitBundle:
    config: ExperimentConfig
    seed: int
    replicate: int | None
    train: tuple[FrameRecord, ...]
    validation_monitor: tuple[FrameRecord, ...]
    test: tuple[FrameRecord, ...]
    lineage: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _AssetFile:
    path: str
    size_bytes: int
    sha256: str


@dataclass(slots=True)
class _AssetPair:
    allocation: str
    work_id: str
    rgb_image: _AssetFile | None = None
    rgb_label: _AssetFile | None = None
    ir_image: _AssetFile | None = None
    ir_label: _AssetFile | None = None


def _reject_constant(value: str) -> None:
    raise FrozenManifestError(f"non-finite JSON constant is prohibited: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise FrozenManifestError(f"duplicate JSON key: {key}")
        output[key] = value
    return output


def _read_strict_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except (OSError, json.JSONDecodeError) as error:
        raise FrozenManifestError(f"cannot read strict JSON {path}: {error}") from error
    if type(value) is not dict:
        raise FrozenManifestError(f"JSON root must be an object: {path}")
    return value


def _git_head(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise FrozenManifestError(f"cannot resolve upstream git HEAD: {error}") from error
    return result.stdout.strip()


def _bool_series(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    if values.dtype == bool:
        return values
    mapped = values.map({True: True, False: False, "True": True, "False": False})
    if mapped.isna().any():
        bad = values[mapped.isna()].iloc[0]
        raise FrozenManifestError(f"invalid boolean in {column}: {bad!r}")
    return mapped.astype(bool)


def _int_value(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise FrozenManifestError(f"{label} is boolean, not integer")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise FrozenManifestError(f"invalid integer {label}: {value!r}") from error
    if not math.isfinite(number) or not number.is_integer():
        raise FrozenManifestError(f"invalid integer {label}: {value!r}")
    return int(number)


class FrozenRepository:
    """Verified, immutable view of the frozen V2 manifests and public assets."""

    def __init__(
        self,
        upstream_root: str | Path = UPSTREAM_ROOT,
        binding_path: str | Path = UPSTREAM_BINDING,
        asset_spec_path: str | Path = FROZEN_ASSET_SPEC,
    ) -> None:
        self.root = Path(upstream_root).resolve()
        self.binding_path = Path(binding_path).resolve()
        self.asset_spec_path = Path(asset_spec_path).resolve()
        self._verification: dict[str, Any] | None = None
        self._audit: dict[str, Any] | None = None

    @cached_property
    def _spec(self) -> dict[str, Any]:
        spec = _read_strict_json(self.asset_spec_path)
        if set(spec) != {"schema_version", "upstream_root", "upstream_head", "assets"}:
            raise FrozenManifestError("frozen asset spec has unexpected root keys")
        if spec["schema_version"] != "1.0" or spec["upstream_root"] != str(self.root):
            raise FrozenManifestError("frozen asset spec root/schema mismatch")
        if type(spec["assets"]) is not list or not spec["assets"]:
            raise FrozenManifestError("frozen asset list is empty or invalid")
        roles: set[str] = set()
        paths: set[str] = set()
        for entry in spec["assets"]:
            if type(entry) is not dict or set(entry) != {
                "role",
                "path",
                "size_bytes",
                "sha256",
            }:
                raise FrozenManifestError("invalid frozen asset entry schema")
            if type(entry["role"]) is not str or entry["role"] in roles:
                raise FrozenManifestError(f"duplicate/invalid asset role {entry['role']!r}")
            if type(entry["path"]) is not str or entry["path"] in paths:
                raise FrozenManifestError(f"duplicate/invalid asset path {entry['path']!r}")
            if type(entry["size_bytes"]) is not int or entry["size_bytes"] <= 0:
                raise FrozenManifestError("invalid frozen asset size")
            if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                raise FrozenManifestError("invalid frozen asset sha256")
            roles.add(entry["role"])
            paths.add(entry["path"])
        return spec

    @cached_property
    def _assets_by_role(self) -> dict[str, dict[str, Any]]:
        return {entry["role"]: entry for entry in self._spec["assets"]}

    def _asset_path(self, role: str) -> Path:
        try:
            raw = self._assets_by_role[role]["path"]
        except KeyError as error:
            raise FrozenManifestError(f"unknown frozen asset role: {role}") from error
        source = Path(raw)
        if source.is_absolute():
            return source
        pure = PurePosixPath(raw)
        if pure.is_absolute() or ".." in pure.parts:
            raise FrozenManifestError(f"unsafe frozen relative path: {raw}")
        path = (self.root / source).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as error:
            raise FrozenManifestError(f"frozen path escapes upstream root: {raw}") from error
        return path

    def verify(self) -> dict[str, Any]:
        """Hash every directly consumed byte; no authorization value is consulted."""

        if self._verification is not None:
            return dict(self._verification)
        binding = _read_strict_json(self.binding_path)
        if binding.get("upstream_root") != str(self.root):
            raise FrozenManifestError("upstream binding root mismatch")
        expected_head = self._spec["upstream_head"]
        if binding.get("upstream_head") != expected_head:
            raise FrozenManifestError("binding and frozen asset HEAD disagree")
        observed_head = _git_head(self.root)
        if observed_head != expected_head:
            raise FrozenManifestError(
                f"upstream HEAD drift: expected {expected_head}, observed {observed_head}"
            )

        binding_entries: dict[str, Mapping[str, Any]] = {}
        for group in ("required_files", "external_files"):
            rows = binding.get(group)
            if type(rows) is not list:
                raise FrozenManifestError(f"binding {group} is invalid")
            for row in rows:
                if type(row) is not dict or "path" not in row:
                    raise FrozenManifestError(f"binding {group} entry is invalid")
                binding_entries[str(row["path"])] = row

        verified: dict[str, dict[str, Any]] = {}
        overlap = 0
        for role, entry in sorted(self._assets_by_role.items()):
            path = self._asset_path(role)
            if path.is_symlink() or not path.is_file():
                raise FrozenManifestError(f"frozen asset is missing/non-regular: {path}")
            observed_size = path.stat().st_size
            observed_sha = sha256_file(path)
            if observed_size != entry["size_bytes"] or observed_sha != entry["sha256"]:
                raise FrozenManifestError(
                    f"frozen asset drift for {role}: size={observed_size}, sha256={observed_sha}"
                )
            binding_key = entry["path"]
            if binding_key in binding_entries:
                bound = binding_entries[binding_key]
                if (
                    bound.get("size_bytes") != entry["size_bytes"]
                    or bound.get("sha256") != entry["sha256"]
                ):
                    raise FrozenManifestError(f"binding declaration differs for {binding_key}")
                overlap += 1
            verified[role] = {
                "path": path.as_posix(),
                "size_bytes": observed_size,
                "sha256": observed_sha,
            }
        self._verification = {
            "schema_version": "1.0",
            "upstream_root": self.root.as_posix(),
            "upstream_head": observed_head,
            "binding_path": self.binding_path.as_posix(),
            "binding_sha256": sha256_file(self.binding_path),
            "asset_spec_path": self.asset_spec_path.as_posix(),
            "asset_spec_sha256": sha256_file(self.asset_spec_path),
            "direct_assets_verified": len(verified),
            "binding_overlap_verified": overlap,
            "assets": verified,
        }
        return dict(self._verification)

    def _read_csv(self, role: str, usecols: Iterable[str] | None = None) -> pd.DataFrame:
        path = self._asset_path(role)
        try:
            return pd.read_csv(path, usecols=usecols, low_memory=False)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            raise FrozenManifestError(f"cannot read {role}: {error}") from error

    @cached_property
    def _frame_support(self) -> pd.DataFrame:
        columns = [
            "pair_key",
            "work_id",
            "allocation",
            "rgb_primary_eligible",
            "ir_secondary_eligible",
            "paired_phenotype_eligible",
            "design_cell_id",
            "population",
            "rgb_source_class2_pixels",
            "rgb_target_class2_pixels",
        ]
        frame = self._read_csv("frame_support", columns)
        if len(frame) != EXPECTED_PUBLIC_PAIRS or frame.pair_key.nunique() != len(frame):
            raise FrozenManifestError("frame support is not 68,844 unique pairs")
        for column in (
            "rgb_primary_eligible",
            "ir_secondary_eligible",
            "paired_phenotype_eligible",
        ):
            frame[column] = _bool_series(frame, column)
        if not set(frame.allocation).issubset({"training", "validation"}):
            raise FrozenManifestError("unknown public allocation")
        if set(frame.population) != {"development", "confirmatory"}:
            raise FrozenManifestError("unknown V2 population")
        return frame.set_index("pair_key", drop=False)

    @cached_property
    def _development_w(self) -> frozenset[str]:
        rows = self._read_csv("development_work_groups", ["work_id"])
        values = frozenset(rows.work_id.astype(str))
        if len(rows) != len(values) or len(values) != EXPECTED_DEVELOPMENT_WORK_GROUPS:
            raise FrozenManifestError("development W manifest is not 12 unique W")
        return values

    @cached_property
    def _confirmatory_w(self) -> frozenset[str]:
        rows = self._read_csv("confirmatory_work_groups", ["work_id"])
        values = frozenset(rows.work_id.astype(str))
        if len(rows) != len(values) or len(values) != EXPECTED_CONFIRMATORY_WORK_GROUPS:
            raise FrozenManifestError("confirmatory W manifest is not 48 unique W")
        return values

    @cached_property
    def _p2_fold_by_w(self) -> dict[str, int]:
        rows = self._read_csv("p2_folds", ["work_id", "p2_fold", "role"])
        if len(rows) != 48 or rows.work_id.nunique() != 48 or set(rows.role) != {"test"}:
            raise FrozenManifestError("invalid P2 fold manifest")
        mapping = {str(row.work_id): _int_value(row.p2_fold, "p2_fold") for row in rows.itertuples()}
        if set(mapping) != self._confirmatory_w:
            raise FrozenManifestError("P2 W do not equal confirmatory W")
        if {fold: sum(value == fold for value in mapping.values()) for fold in range(4)} != {
            0: 12,
            1: 12,
            2: 12,
            3: 12,
        }:
            raise FrozenManifestError("P2 folds are not 12 W each")
        return mapping

    @cached_property
    def _design_cell_by_w(self) -> dict[str, str]:
        """Frozen reporting clusters; never exposed to a model or sampler seed."""

        rows = self._read_csv("p2_folds", ["work_id", "design_cell_id"])
        if len(rows) != 48 or rows.work_id.nunique() != 48:
            raise FrozenManifestError("invalid P2 design-cell mapping")
        mapping = {
            str(row.work_id): str(row.design_cell_id)
            for row in rows.itertuples(index=False)
        }
        if set(mapping) != self._confirmatory_w or any(
            not re.fullmatch(r"C[0-9]{3}", value) for value in mapping.values()
        ):
            raise FrozenManifestError("P2 design-cell reporting clusters changed")
        cell_counts = pd.Series(tuple(mapping.values())).value_counts()
        if len(cell_counts) != 24 or set(cell_counts.astype(int)) != {2}:
            raise FrozenManifestError("confirmatory design cells must be 24 paired W clusters")
        return mapping

    @cached_property
    def _p2s_fold_by_w(self) -> dict[str, int]:
        rows = self._read_csv("p2s_folds", ["work_id", "p2s_fold", "role"])
        if len(rows) != 48 or rows.work_id.nunique() != 48 or set(rows.role) != {"test"}:
            raise FrozenManifestError("invalid P2S fold manifest")
        mapping = {str(row.work_id): _int_value(row.p2s_fold, "p2s_fold") for row in rows.itertuples()}
        if set(mapping) != self._confirmatory_w:
            raise FrozenManifestError("P2S W do not equal confirmatory W")
        if {fold: sum(value == fold for value in mapping.values()) for fold in range(4)} != {
            0: 12,
            1: 12,
            2: 12,
            3: 12,
        }:
            raise FrozenManifestError("P2S folds are not 12 W each")
        return mapping

    @cached_property
    def _p1t_test_keys(self) -> dict[int, tuple[str, ...]]:
        rows = self._read_csv(
            "p1t_candidates",
            ["outer_fold", "pair_key", "work_id", "allocation", "work_role", "test_support"],
        )
        rows["test_support"] = _bool_series(rows, "test_support")
        output: dict[int, tuple[str, ...]] = {}
        for fold in range(4):
            selected = rows[(rows.outer_fold == fold) & rows.test_support]
            keys = tuple(sorted(selected.pair_key.astype(str)))
            if len(keys) != len(set(keys)) or len(keys) != EXPECTED_P1T_TEST_BY_FOLD[fold]:
                raise FrozenManifestError(f"P1T fold {fold} test support count changed")
            if set(selected.allocation) != {"validation"} or set(selected.work_role) != {"test"}:
                raise FrozenManifestError(f"P1T fold {fold} test role/allocation changed")
            output[fold] = keys
        return output

    @cached_property
    def _reference_positive_rows(self) -> pd.DataFrame:
        rows = self._read_csv("reference_positive")
        required = {
            "protocol",
            "outer_fold",
            "sensor",
            "work_id",
            "evaluation_support",
            "eligible_frames",
            "source_class2_pixels",
            "target_class2_pixels",
            "reference_positive",
        }
        if set(rows.columns) != required or len(rows) != 420:
            raise FrozenManifestError("reference-positive manifest schema/count changed")
        rows["reference_positive"] = _bool_series(rows, "reference_positive")
        if rows.duplicated(["protocol", "outer_fold", "sensor", "work_id"]).any():
            raise FrozenManifestError("duplicate frozen reference-positive row")
        for column in ("eligible_frames", "source_class2_pixels", "target_class2_pixels"):
            values = pd.to_numeric(rows[column], errors="coerce")
            if values.isna().any() or (values < 0).any() or (values % 1 != 0).any():
                raise FrozenManifestError(f"invalid frozen reference-positive {column}")
            rows[column] = values.astype("int64")
        if not (
            rows.reference_positive
            == (rows.target_class2_pixels > 0)
        ).all():
            raise FrozenManifestError("frozen reference-positive flag disagrees with pixels")
        return rows

    def _rgb_reference_rows(self, protocol: str, fold: int) -> pd.DataFrame:
        rows = self._reference_positive_rows
        selected = rows[
            (rows.protocol == protocol)
            & (rows.outer_fold.astype(str) == str(fold))
            & (rows.sensor == "RGB")
        ].copy()
        if len(selected) != 12 or selected.work_id.nunique() != 12:
            raise FrozenManifestError(
                f"frozen {protocol} RGB fold {fold} denominator is not 12 unique W"
            )
        return selected.set_index("work_id", drop=False).sort_index()

    def _audit_reference_positive(self) -> dict[str, Any]:
        """Bind live selected supports to the frozen W-level primary denominator."""

        p1t_positive = 0
        p1t_zero = 0
        p1t_by_fold: dict[int, dict[str, int]] = {}
        for fold in range(4):
            keys = list(self._p1t_test_keys[fold])
            selected = self._frame_support.loc[
                keys,
                [
                    "work_id",
                    "rgb_source_class2_pixels",
                    "rgb_target_class2_pixels",
                ],
            ].copy()
            grouped = selected.groupby("work_id").agg(
                eligible_frames=("work_id", "size"),
                source_class2_pixels=("rgb_source_class2_pixels", "sum"),
                target_class2_pixels=("rgb_target_class2_pixels", "sum"),
            ).sort_index()
            frozen = self._rgb_reference_rows("p1t", fold)
            if not grouped.index.equals(frozen.index):
                raise FrozenManifestError(f"P1T fold {fold} frozen denominator W changed")
            for column in (
                "eligible_frames",
                "source_class2_pixels",
                "target_class2_pixels",
            ):
                observed = grouped[column].astype("int64").to_numpy()
                expected = frozen[column].astype("int64").to_numpy()
                if not (observed == expected).all():
                    raise FrozenManifestError(
                        f"P1T fold {fold} differs from frozen {column}"
                    )
            observed_positive = grouped.target_class2_pixels > 0
            if not (
                observed_positive.to_numpy()
                == frozen.reference_positive.to_numpy()
            ).all():
                raise FrozenManifestError(f"P1T fold {fold} denominator status changed")
            positives = int(observed_positive.sum())
            zeros = int((~observed_positive).sum())
            p1t_positive += positives
            p1t_zero += zeros
            p1t_by_fold[fold] = {
                "reference_positive_work_groups": positives,
                "zero_positive_work_groups": zeros,
            }

        paired = self._frame_support[
            (self._frame_support.population == "confirmatory")
            & self._frame_support.paired_phenotype_eligible
        ]
        paired_by_w = paired.groupby("work_id").rgb_target_class2_pixels.sum()
        p2_positive = 0
        p2_zero = 0
        p2_by_fold: dict[int, dict[str, int]] = {}
        for fold in range(4):
            frozen = self._rgb_reference_rows("p2", fold)
            expected_w = sorted(
                work for work, assigned in self._p2_fold_by_w.items() if assigned == fold
            )
            if list(frozen.index) != expected_w:
                raise FrozenManifestError(f"P2 fold {fold} frozen denominator W changed")
            observed_positive = paired_by_w.loc[expected_w] > 0
            if not (
                observed_positive.to_numpy()
                == frozen.reference_positive.to_numpy()
            ).all():
                raise FrozenManifestError(
                    f"paired P2 fold {fold} denominator disagrees with frozen RGB status"
                )
            positives = int(observed_positive.sum())
            zeros = int((~observed_positive).sum())
            p2_positive += positives
            p2_zero += zeros
            p2_by_fold[fold] = {
                "reference_positive_work_groups": positives,
                "zero_positive_work_groups": zeros,
            }
        if (p1t_positive, p1t_zero) != (45, 3):
            raise FrozenManifestError("P1T frozen primary denominator is not 45/3")
        if (p2_positive, p2_zero) != (47, 1):
            raise FrozenManifestError("paired corrected primary denominator is not 47/1")
        return {
            "asset_role": "reference_positive",
            "p1t": {
                "reference_positive_work_groups": p1t_positive,
                "zero_positive_work_groups": p1t_zero,
                "folds": p1t_by_fold,
            },
            "corrected_paired": {
                "reference_positive_work_groups": p2_positive,
                "zero_positive_work_groups": p2_zero,
                "folds": p2_by_fold,
                "status_cross_check": "frozen_p2_RGB_rows_on_paired_support",
            },
        }

    @cached_property
    def _common_base(self) -> pd.DataFrame:
        rows = self._read_csv("matched_common_base")
        required = {"outer_fold", "replicate", "pair_key", "work_id"}
        if set(rows.columns) != required or len(rows) != 397_083:
            raise FrozenManifestError("C3 common-base schema/count changed")
        return rows

    @cached_property
    def _exposure_slots(self) -> pd.DataFrame:
        rows = self._read_csv("matched_exposure_slots")
        required = {
            "outer_fold",
            "replicate",
            "condition",
            "pair_key",
            "work_id",
            "test_work_id",
            "slot_source",
        }
        if set(rows.columns) != required or len(rows) != 254_460:
            raise FrozenManifestError("C3 exposure-slot schema/count changed")
        return rows

    @cached_property
    def _pool_summary(self) -> pd.DataFrame:
        rows = self._read_csv("matched_pool_summary")
        required = {
            "outer_fold",
            "replicate",
            "condition",
            "exposure_slot_source",
            "common_base_size",
            "exposure_slot_size",
            "unique_pool_size",
            "test_support_frames",
            "test_w_frames_in_pool",
        }
        if set(rows.columns) != required or len(rows) != 60:
            raise FrozenManifestError("C3 summary schema/count changed")
        return rows

    @cached_property
    def _exact_pairs(self) -> pd.DataFrame:
        rows = self._read_csv(
            "exact_pair_index",
            ["pair_key", "work_id", "allocation", "complete_exact_pair"],
        )
        rows["complete_exact_pair"] = _bool_series(rows, "complete_exact_pair")
        if (
            len(rows) != EXPECTED_PUBLIC_PAIRS
            or rows.pair_key.nunique() != len(rows)
            or not rows.complete_exact_pair.all()
        ):
            raise FrozenManifestError("G1 exact pair contract changed")
        return rows.set_index("pair_key", drop=False)

    def _iter_asset_rows(
        self, *, check_exists: bool
    ) -> Iterable[tuple[str, str, str, str, str, str, int, str]]:
        path = self._asset_path("raw_asset_index")
        required = {
            "relative_path",
            "content_kind",
            "work_path",
            "sensor_path",
            "pair_key",
            "decode_or_parse_ok",
            "archive_allocations",
            "archive_origin_count",
            "archive_roles",
            "size_bytes",
            "sha256",
        }
        row_count = 0
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise FrozenManifestError("G1 asset index schema changed")
            for row in reader:
                row_count += 1
                if row["decode_or_parse_ok"] != "True":
                    raise FrozenManifestError("G1 contains a decode/parse failure")
                pair_key = row["pair_key"]
                work_id = row["work_path"]
                allocation = row["archive_allocations"]
                sensor = row["sensor_path"]
                kind = row["content_kind"]
                size_bytes = _int_value(row["size_bytes"], "raw asset size_bytes")
                content_sha256 = row["sha256"]
                if sensor not in {"RGB", "IR"} or kind not in {"image", "label"}:
                    raise FrozenManifestError(f"unknown asset sensor/kind for {pair_key}")
                if size_bytes <= 0 or not re.fullmatch(r"[0-9a-f]{64}", content_sha256):
                    raise FrozenManifestError(f"invalid raw asset digest for {pair_key}")
                expected_archive_role = {
                    ("training", "image"): "TS",
                    ("training", "label"): "TL",
                    ("validation", "image"): "VS",
                    ("validation", "label"): "VL",
                }.get((allocation, kind))
                if (
                    expected_archive_role is None
                    or _int_value(row["archive_origin_count"], "archive_origin_count") != 1
                    or row["archive_roles"] != expected_archive_role
                ):
                    raise FrozenManifestError(
                        f"raw asset archive origin changed for {pair_key}/{sensor}/{kind}"
                    )
                if not pair_key.startswith(f"{work_id}_"):
                    raise FrozenManifestError(f"pair/work basename mismatch for {pair_key}")
                suffix = pair_key[len(work_id) + 1 :]
                extension = "png" if kind == "image" else "json"
                expected = (
                    f"dataset/{kind}/{work_id}/{sensor}/"
                    f"{work_id}_{sensor}_{suffix}.{extension}"
                )
                if row["relative_path"] != expected:
                    raise FrozenManifestError(
                        f"non-canonical asset path for {pair_key}: {row['relative_path']}"
                    )
                absolute = self.root / row["relative_path"]
                if check_exists:
                    absolute = absolute.resolve()
                    try:
                        absolute.relative_to(self.root)
                    except ValueError as error:
                        raise FrozenManifestError("raw asset escapes public root") from error
                    if absolute.is_symlink() or not absolute.is_file():
                        raise FrozenManifestError(f"raw asset missing/non-regular: {absolute}")
                    if absolute.stat().st_size != size_bytes:
                        raise FrozenManifestError(f"raw asset size drift: {absolute}")
                yield (
                    pair_key,
                    work_id,
                    allocation,
                    sensor,
                    kind,
                    absolute.as_posix(),
                    size_bytes,
                    content_sha256,
                )
        if row_count != 275_376:
            raise FrozenManifestError("G1 asset index row count changed")

    def _asset_pairs_for(self, required_keys: set[str]) -> dict[str, _AssetPair]:
        output: dict[str, _AssetPair] = {}
        for (
            pair_key,
            work_id,
            allocation,
            sensor,
            kind,
            absolute,
            size_bytes,
            content_sha256,
        ) in self._iter_asset_rows(check_exists=False):
            if pair_key not in required_keys:
                continue
            bundle = output.get(pair_key)
            if bundle is None:
                bundle = _AssetPair(allocation=allocation, work_id=work_id)
                output[pair_key] = bundle
            elif bundle.allocation != allocation or bundle.work_id != work_id:
                raise FrozenManifestError(f"asset work/allocation mismatch for {pair_key}")
            attribute = f"{sensor.lower()}_{kind}"
            if getattr(bundle, attribute) is not None:
                raise FrozenManifestError(f"duplicate {sensor}/{kind} asset for {pair_key}")
            setattr(
                bundle,
                attribute,
                _AssetFile(absolute, size_bytes, content_sha256),
            )
        if set(output) != required_keys:
            missing = sorted(required_keys - set(output))[:5]
            raise FrozenManifestError(f"asset index misses materialized pairs: {missing}")
        for pair_key, bundle in output.items():
            if not all((bundle.rgb_image, bundle.rgb_label, bundle.ir_image, bundle.ir_label)):
                raise FrozenManifestError(f"asset pairing is not exact for {pair_key}")
        return output

    def _audit_asset_rows_compact(self) -> dict[str, list[Any]]:
        bits = {("RGB", "image"): 1, ("RGB", "label"): 2, ("IR", "image"): 4, ("IR", "label"): 8}
        output: dict[str, list[Any]] = {}
        for (
            pair_key,
            work_id,
            allocation,
            sensor,
            kind,
            _absolute,
            _size_bytes,
            _content_sha256,
        ) in self._iter_asset_rows(check_exists=True):
            bit = bits[(sensor, kind)]
            bundle = output.get(pair_key)
            if bundle is None:
                output[pair_key] = [work_id, allocation, bit]
            else:
                if bundle[0] != work_id or bundle[1] != allocation:
                    raise FrozenManifestError(f"asset work/allocation mismatch for {pair_key}")
                if bundle[2] & bit:
                    raise FrozenManifestError(f"duplicate {sensor}/{kind} asset for {pair_key}")
                bundle[2] |= bit
        if len(output) != EXPECTED_PUBLIC_PAIRS:
            raise FrozenManifestError("asset index does not cover all 68,844 pairs")
        for pair_key, bundle in output.items():
            if bundle[2] != 15:
                raise FrozenManifestError(f"asset pairing is not exact for {pair_key}")
        return output

    @cached_property
    def _metadata_by_pair(self) -> dict[str, dict[str, int | float]]:
        columns = ["pair_key", "work_id", "allocation", "paired_eligible"] + list(
            META5_CANONICAL_COLUMNS
        )
        rows = self._read_csv("pair_metadata", columns)
        rows["paired_eligible"] = _bool_series(rows, "paired_eligible")
        if len(rows) != EXPECTED_PUBLIC_PAIRS or rows.pair_key.nunique() != len(rows):
            raise FrozenManifestError("metadata rows are not one-to-one with pairs")
        output: dict[str, dict[str, int | float]] = {}
        for row in rows.itertuples(index=False, name=None):
            pair_key, _work_id, _allocation, paired, *values = row
            if not paired:
                continue
            metadata: dict[str, int | float] = {}
            for field, value in zip(META5_FIELDS, values):
                if pd.isna(value):
                    raise FrozenManifestError(f"missing META5 field {field} for {pair_key}")
                number = float(value)
                if not math.isfinite(number):
                    raise FrozenManifestError(f"non-finite META5 field {field} for {pair_key}")
                if field in META5_CATEGORICAL_FIELDS:
                    if not number.is_integer():
                        raise FrozenManifestError(f"non-integral category {field} for {pair_key}")
                    metadata[field] = int(number)
                elif field in META5_CONTINUOUS_FIELDS:
                    metadata[field] = number
                else:  # pragma: no cover - guarded by constants
                    raise FrozenManifestError(f"unexpected META5 field {field}")
            if tuple(metadata) != META5_FIELDS:
                raise FrozenManifestError("META5 projection order/allowlist changed")
            output[str(pair_key)] = metadata
        return output

    def _records(
        self,
        keys: Iterable[str],
        *,
        role: str,
        include_metadata: bool,
        assets: Mapping[str, _AssetPair],
    ) -> tuple[FrameRecord, ...]:
        records: list[FrameRecord] = []
        seen: set[str] = set()
        # Ordering is a scientific input to the fixed-update sampler.  Callers provide
        # a validated canonical order; exact-pair validation must not silently sort it
        # again (which would destroy the cross-condition common-base positions).
        for key in (str(value) for value in keys):
            if key in seen:
                raise FrozenManifestError(f"duplicate materialized pair key: {key}")
            seen.add(key)
            try:
                support = self._frame_support.loc[key]
                pair = self._exact_pairs.loc[key]
                asset = assets[key]
            except KeyError as error:
                raise FrozenManifestError(f"materialized key missing from frozen index: {key}") from error
            if (
                str(pair.work_id) != str(support.work_id)
                or str(pair.allocation) != str(support.allocation)
                or asset.allocation != str(support.allocation)
            ):
                raise FrozenManifestError(f"pair/work/allocation lineage mismatch for {key}")
            if asset.rgb_image is None or asset.rgb_label is None or asset.ir_image is None:
                raise FrozenManifestError(f"materialized asset bundle incomplete for {key}")
            metadata: Mapping[str, int | float] | None = None
            if include_metadata:
                try:
                    metadata = dict(self._metadata_by_pair[key])
                except KeyError as error:
                    raise FrozenManifestError(f"paired META5 row missing for {key}") from error
            records.append(
                FrameRecord(
                    pair_key=key,
                    work_id=str(support.work_id),
                    allocation=str(support.allocation),
                    rgb_image=asset.rgb_image.path,
                    rgb_label=asset.rgb_label.path,
                    ir_image=asset.ir_image.path,
                    rgb_image_size_bytes=asset.rgb_image.size_bytes,
                    rgb_image_sha256=asset.rgb_image.sha256,
                    rgb_label_size_bytes=asset.rgb_label.size_bytes,
                    rgb_label_sha256=asset.rgb_label.sha256,
                    ir_image_size_bytes=asset.ir_image.size_bytes,
                    ir_image_sha256=asset.ir_image.sha256,
                    rgb_source_class2_pixels=_int_value(
                        support.rgb_source_class2_pixels,
                        "rgb_source_class2_pixels",
                    ),
                    rgb_target_class2_pixels=_int_value(
                        support.rgb_target_class2_pixels,
                        "rgb_target_class2_pixels",
                    ),
                    metadata=metadata,
                    role=role,
                )
            )
        return tuple(records)

    def _reference_positive_work_groups(
        self, keys: Iterable[str]
    ) -> tuple[list[str], list[str]]:
        selected = self._frame_support.loc[list(keys), ["work_id", "rgb_target_class2_pixels"]].copy()
        selected["rgb_target_class2_pixels"] = pd.to_numeric(
            selected["rgb_target_class2_pixels"], errors="coerce"
        )
        if selected.rgb_target_class2_pixels.isna().any():
            raise FrozenManifestError("eligible RGB support has non-numeric class-2 pixels")
        totals = selected.groupby("work_id").rgb_target_class2_pixels.sum()
        positive = sorted(str(work) for work, value in totals.items() if value > 0)
        zero = sorted(str(work) for work, value in totals.items() if value <= 0)
        return positive, zero

    def _audit_roles_and_folds(self) -> dict[str, Any]:
        if self._development_w & self._confirmatory_w or len(
            self._development_w | self._confirmatory_w
        ) != 60:
            raise FrozenManifestError("development/confirmatory W boundary failed")
        roles = self._read_csv("confirmatory_roles")
        if len(roles) != 576 or set(roles.analysis_id) != {"p1t", "p2", "p2s"}:
            raise FrozenManifestError("confirmatory role manifest schema/count changed")
        for analysis, mapping in (
            ("p1t", self._p2_fold_by_w),
            ("p2", self._p2_fold_by_w),
            ("p2s", self._p2s_fold_by_w),
        ):
            subset = roles[roles.analysis_id == analysis]
            for fold in range(4):
                block = subset[subset.outer_fold == fold]
                expected_test = {work for work, value in mapping.items() if value == fold}
                observed_test = set(block.loc[block.role == "test", "work_id"])
                observed_non_test = set(block.loc[block.role == "non_test", "work_id"])
                if observed_test != expected_test or observed_non_test != self._confirmatory_w - expected_test:
                    raise FrozenManifestError(f"{analysis} fold {fold} role lineage changed")
        work_index = self._read_csv(
            "work_index", ["work_id", "population", "twin_work_id"]
        ).set_index("work_id")
        if len(work_index) != 60:
            raise FrozenManifestError("work index count changed")
        p2_twins_same = 0
        p2s_twins_same = 0
        for work in self._confirmatory_w:
            twin = str(work_index.loc[work, "twin_work_id"])
            p2_twins_same += self._p2_fold_by_w[work] == self._p2_fold_by_w[twin]
            p2s_twins_same += self._p2s_fold_by_w[work] == self._p2s_fold_by_w[twin]
        if p2_twins_same != 0 or p2s_twins_same != 48:
            raise FrozenManifestError("P2/P2S twin placement changed")
        return {
            "development_work_groups": len(self._development_w),
            "confirmatory_work_groups": len(self._confirmatory_w),
            "development_confirmatory_overlap": 0,
            "p2_test_work_groups_per_fold": 12,
            "p2_train_work_groups_per_fold": 36,
            "p2_twins_same_fold": p2_twins_same,
            "p2s_twins_same_fold": p2s_twins_same,
        }

    def _audit_paired_support(self) -> dict[str, Any]:
        frame = self._frame_support
        paired = frame[frame.paired_phenotype_eligible]
        confirmatory = paired[paired.population == "confirmatory"]
        development = paired[paired.population == "development"]
        if len(confirmatory) != EXPECTED_CORRECTED_PAIRED_FRAMES:
            raise FrozenManifestError("corrected paired support is not 55,642")
        if len(development) != EXPECTED_DEVELOPMENT_MONITOR_FRAMES:
            raise FrozenManifestError("development monitor support is not 12,863")
        if not confirmatory.rgb_primary_eligible.all() or not confirmatory.ir_secondary_eligible.all():
            raise FrozenManifestError("paired confirmatory support is not sensor-eligible")
        if set(development.work_id) != self._development_w or set(confirmatory.work_id) != self._confirmatory_w:
            raise FrozenManifestError("paired support crosses population boundary")
        fold_counts: dict[int, dict[str, int]] = {}
        for fold in range(4):
            test_w = {work for work, value in self._p2_fold_by_w.items() if value == fold}
            test = confirmatory[confirmatory.work_id.isin(test_w)]
            train = confirmatory[~confirmatory.work_id.isin(test_w)]
            if len(test) != EXPECTED_P2_TEST_BY_FOLD[fold] or len(train) != EXPECTED_P2_TRAIN_BY_FOLD[fold]:
                raise FrozenManifestError(f"paired P2 fold {fold} count changed")
            if set(test.work_id) & set(train.work_id):
                raise FrozenManifestError(f"paired P2 fold {fold} W overlap")
            fold_counts[fold] = {"train_frames": len(train), "test_frames": len(test)}
        return {
            "paired_confirmatory_frames": len(confirmatory),
            "paired_development_monitor_frames": len(development),
            "development_monitor_pair_key_sha256": sequence_sha256(development.pair_key),
            "folds": fold_counts,
        }

    def _p1t_pool_components(
        self, fold: int, replicate: int, condition: str
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Return canonical ``B_f``, aligned exposure keys, and exposure owners.

        C3 stores the common base and exposure slots separately.  The training layout
        keeps that boundary: sorted common-base keys first, followed by exposure rows
        sorted by ``(test_work_id, pair_key)``.  Since every condition has the same
        per-test-W quota, exposure indices have the same owning W across conditions.
        """

        base = self._common_base[
            (self._common_base.outer_fold == fold) & (self._common_base.replicate == replicate)
        ].sort_values("pair_key", kind="mergesort")
        slot = self._exposure_slots[
            (self._exposure_slots.outer_fold == fold)
            & (self._exposure_slots.replicate == replicate)
            & (self._exposure_slots.condition == condition)
        ].sort_values(["test_work_id", "pair_key"], kind="mergesort")
        base_keys = tuple(base.pair_key.astype(str))
        slot_keys = tuple(slot.pair_key.astype(str))
        slot_owners = tuple(slot.test_work_id.astype(str))
        keys = base_keys + slot_keys
        if len(keys) != len(set(keys)):
            raise FrozenManifestError(f"duplicate in C3 pool f{fold}/r{replicate}/{condition}")
        summary = self._pool_summary[
            (self._pool_summary.outer_fold == fold)
            & (self._pool_summary.replicate == replicate)
            & (self._pool_summary.condition == condition)
        ]
        if len(summary) != 1:
            raise FrozenManifestError(f"C3 pool summary row mismatch f{fold}/r{replicate}/{condition}")
        row = summary.iloc[0]
        if (
            len(base_keys) != _int_value(row.common_base_size, "common_base_size")
            or len(slot_keys) != _int_value(row.exposure_slot_size, "exposure_slot_size")
            or len(keys) != _int_value(row.unique_pool_size, "unique_pool_size")
        ):
            raise FrozenManifestError(f"C3 pool summary mismatch f{fold}/r{replicate}/{condition}")
        return base_keys, slot_keys, slot_owners

    def _p1t_pool_keys(self, fold: int, replicate: int, condition: str) -> tuple[str, ...]:
        base, slot, _owners = self._p1t_pool_components(fold, replicate, condition)
        return base + slot

    def _audit_p1t(self) -> dict[str, Any]:
        frame = self._frame_support
        output: dict[int, dict[str, int]] = {}
        for fold in range(4):
            test_keys = self._p1t_test_keys[fold]
            test = frame.loc[list(test_keys)]
            test_w = {work for work, value in self._p2_fold_by_w.items() if value == fold}
            if (
                set(test.work_id) != test_w
                or not test.rgb_primary_eligible.all()
                or set(test.allocation) != {"validation"}
                or set(test.population) != {"confirmatory"}
            ):
                raise FrozenManifestError(f"P1T fold {fold} test support changed")
            for replicate in range(3):
                observed_sizes: set[int] = set()
                common_base_reference: tuple[str, ...] | None = None
                exposure_owner_reference: tuple[str, ...] | None = None
                for condition in LEAKAGE_CONDITIONS:
                    base_keys, slot_keys, slot_owners = self._p1t_pool_components(
                        fold, replicate, condition
                    )
                    keys = base_keys + slot_keys
                    train = frame.loc[list(keys)]
                    observed_sizes.add(len(keys))
                    if common_base_reference is None:
                        common_base_reference = base_keys
                        exposure_owner_reference = slot_owners
                    elif (
                        base_keys != common_base_reference
                        or slot_owners != exposure_owner_reference
                    ):
                        raise FrozenManifestError(
                            f"C3 sampling layout is not paired f{fold}/r{replicate}/{condition}"
                        )
                    if (
                        set(keys) & set(test_keys)
                        or not train.rgb_primary_eligible.all()
                        or set(train.allocation) != {"training"}
                        or set(train.population) != {"confirmatory"}
                        or set(train.work_id) & self._development_w
                    ):
                        raise FrozenManifestError(
                            f"P1T pool contract failed f{fold}/r{replicate}/{condition}"
                        )
                    if condition == "w_excluded" and set(train.work_id) & test_w:
                        raise FrozenManifestError("w_excluded contains a test W")
                if observed_sizes != {EXPECTED_P1T_TRAIN_BY_FOLD[fold]}:
                    raise FrozenManifestError(f"P1T matched count differs by condition in fold {fold}")
            output[fold] = {
                "train_frames": EXPECTED_P1T_TRAIN_BY_FOLD[fold],
                "test_frames": len(test_keys),
            }
        return {
            "conditions": list(LEAKAGE_CONDITIONS),
            "folds": output,
            "record_layout": (
                "sorted_common_base_then_exposure_sorted_by_test_work_id_pair_key"
            ),
            "cross_condition_common_base_indices_identical": True,
            "cross_condition_exposure_owner_indices_identical": True,
        }

    def _audit_exact_asset_pairing(self) -> dict[str, Any]:
        pairs = self._exact_pairs
        assets = self._audit_asset_rows_compact()
        if set(pairs.index) != set(assets):
            raise FrozenManifestError("G1 pair and asset key sets differ")
        for key, row in pairs.iterrows():
            asset = assets[str(key)]
            if asset[0] != str(row.work_id) or asset[1] != str(row.allocation):
                raise FrozenManifestError(f"G1 allocation differs for {key}")
        return {
            "exact_pair_keys": len(pairs),
            "assets_checked": len(assets) * 4,
            "missing_assets": 0,
            "decoded_or_parsed_by_frozen_g1": True,
            "raw_asset_decode_performed_now": False,
        }

    def audit_all(self) -> dict[str, Any]:
        """Recompute support invariants without decoding data or producing output."""

        if self._audit is not None:
            return dict(self._audit)
        verification = self.verify()
        roles = self._audit_roles_and_folds()
        paired = self._audit_paired_support()
        p1t = self._audit_p1t()
        reference_positive = self._audit_reference_positive()
        self.__dict__.pop("_common_base", None)
        self.__dict__.pop("_exposure_slots", None)
        assets = self._audit_exact_asset_pairing()
        self._audit = {
            "schema_version": "1.0",
            "verification": {
                "upstream_head": verification["upstream_head"],
                "direct_assets_verified": verification["direct_assets_verified"],
            },
            "roles": roles,
            "paired_support": paired,
            "p1t_matched": p1t,
            "reference_positive": reference_positive,
            "asset_pairing": assets,
            "training_performed": False,
            "inference_performed": False,
            "image_decoded": False,
        }
        # These two immutable C3 tables are intentionally released after the global
        # audit.  A run reloads only long enough to select its own pool, keeping the
        # preflight memory bound well below the raw-asset index size.
        self.__dict__.pop("_common_base", None)
        self.__dict__.pop("_exposure_slots", None)
        return dict(self._audit)

    def materialize(
        self, config: ExperimentConfig | str | Path, seed: int
    ) -> SplitBundle:
        """Materialize one run's frozen train/monitor/test identity relation."""

        if not isinstance(config, ExperimentConfig):
            config = load_experiment_config(config)
        if type(seed) is not int or seed not in SEED_TO_POOL_REPLICATE:
            raise FrozenManifestError("seed must be one of 17, 29, 41")
        audit = self.audit_all()
        frame = self._frame_support
        monitor_rows = frame[
            (frame.population == "development") & frame.paired_phenotype_eligible
        ]
        monitor_keys = tuple(sorted(monitor_rows.pair_key.astype(str)))
        include_metadata = config.family == "corrected" and config.input_mode == "rgb_meta5"

        if config.family == "leakage":
            replicate: int | None = SEED_TO_POOL_REPLICATE[seed]
            assert config.condition is not None
            base_keys, exposure_keys, exposure_owners = self._p1t_pool_components(
                config.fold, replicate, config.condition
            )
            train_keys = base_keys + exposure_keys
            test_keys = self._p1t_test_keys[config.fold]
            support_contract = "P1T_RGB_primary_official_TS_to_official_VS_C3_matched"
            sampling_layout: dict[str, Any] = {
                "record_layout": (
                    "sorted_common_base_then_exposure_sorted_by_test_work_id_pair_key"
                ),
                "common_base_frames": len(base_keys),
                "common_base_index_range": [0, len(base_keys) - 1],
                "common_base_ordered_pair_key_sha256": ordered_sequence_sha256(base_keys),
                "exposure_slot_frames": len(exposure_keys),
                "exposure_slot_index_range": [len(base_keys), len(train_keys) - 1],
                "exposure_slot_ordered_pair_key_sha256": ordered_sequence_sha256(
                    exposure_keys
                ),
                "exposure_owner_ordered_sha256": ordered_sequence_sha256(exposure_owners),
                "cross_condition_common_base_indices_identical": True,
                "cross_condition_exposure_owner_indices_identical": True,
            }
        else:
            replicate = None
            paired = frame[(frame.population == "confirmatory") & frame.paired_phenotype_eligible]
            test_w = {work for work, value in self._p2_fold_by_w.items() if value == config.fold}
            train_keys = tuple(sorted(paired.loc[~paired.work_id.isin(test_w), "pair_key"].astype(str)))
            test_keys = tuple(sorted(paired.loc[paired.work_id.isin(test_w), "pair_key"].astype(str)))
            support_contract = "P2_confirmatory_paired_eligible_TS_plus_VS"
            sampling_layout = {
                "record_layout": "sorted_pair_key",
                "paired_across_inputs": True,
                "pair_key_sha256": sequence_sha256(train_keys),
                "ordered_pair_key_sha256": ordered_sequence_sha256(train_keys),
            }

        self.__dict__.pop("_common_base", None)
        self.__dict__.pop("_exposure_slots", None)
        required_asset_keys = set(train_keys) | set(monitor_keys) | set(test_keys)
        assets = self._asset_pairs_for(required_asset_keys)
        train = self._records(
            train_keys,
            role="train",
            include_metadata=include_metadata,
            assets=assets,
        )
        monitor = self._records(
            monitor_keys,
            role="validation_monitor",
            include_metadata=include_metadata,
            assets=assets,
        )
        test = self._records(
            test_keys,
            role="test",
            include_metadata=include_metadata,
            assets=assets,
        )
        train_w = sorted({row.work_id for row in train})
        test_w = sorted({row.work_id for row in test})
        monitor_w = sorted({row.work_id for row in monitor})
        test_positive_w, test_zero_w = self._reference_positive_work_groups(test_keys)
        monitor_positive_w, monitor_zero_w = self._reference_positive_work_groups(
            monitor_keys
        )
        frozen_protocol = "p1t" if config.family == "leakage" else "p2"
        frozen_test = self._rgb_reference_rows(frozen_protocol, config.fold)
        frozen_positive_w = sorted(
            str(work)
            for work, value in frozen_test.reference_positive.items()
            if bool(value)
        )
        frozen_zero_w = sorted(
            str(work)
            for work, value in frozen_test.reference_positive.items()
            if not bool(value)
        )
        if test_positive_w != frozen_positive_w or test_zero_w != frozen_zero_w:
            raise FrozenManifestError(
                "materialized test denominator disagrees with frozen reference-positive W"
            )
        if set(train_w) & set(test_w):
            if config.family != "leakage" or config.condition != "w_excluded":
                # P1T temporal conditions deliberately contain test-W TS frames; pair
                # keys remain disjoint.  Corrected and W-excluded must be W-disjoint.
                if config.family == "corrected":
                    raise FrozenManifestError("corrected train/test W overlap")
            elif set(train_w) & set(test_w):
                raise FrozenManifestError("w_excluded train/test W overlap")
        if set(monitor_w) != self._development_w or set(monitor_w) & self._confirmatory_w:
            raise FrozenManifestError("development monitor crossed population boundary")

        lineage: dict[str, Any] = {
            "schema_version": "1.0",
            "config_id": config.config_id,
            "family": config.family,
            "variant": config.variant,
            "fold": config.fold,
            "seed": seed,
            "pool_replicate": replicate,
            "support_contract": support_contract,
            "sampling_layout": sampling_layout,
            "train": {
                "frames": len(train),
                "work_groups": train_w,
                "pair_key_sha256": sequence_sha256(train_keys),
            },
            "validation_monitor": {
                "frames": len(monitor),
                "work_groups": monitor_w,
                "pair_key_sha256": sequence_sha256(monitor_keys),
                "population": "permanent_development_12_W",
                "support": "paired_phenotype_eligible_TS_plus_VS",
                "timing": "terminal_only",
                "checkpoint_selection": False,
                "early_stopping": False,
                "paper_performance_eligible": False,
                "reference_positive_work_groups": monitor_positive_w,
                "zero_positive_work_groups": monitor_zero_w,
            },
            "test": {
                "frames": len(test),
                "work_groups": test_w,
                "design_cell_by_work": {
                    work_id: self._design_cell_by_w[work_id] for work_id in test_w
                },
                "pair_key_sha256": sequence_sha256(test_keys),
                "checkpoint_selection": False,
                "early_stopping": False,
                "reference_positive_work_groups": test_positive_w,
                "zero_positive_work_groups": test_zero_w,
                "reference_positive_source": {
                    "asset_role": "reference_positive",
                    "protocol": frozen_protocol,
                    "sensor": "RGB",
                    "paired_support_recheck": config.family == "corrected",
                },
            },
            "metadata": {
                "enabled": include_metadata,
                "fields": list(META5_FIELDS) if include_metadata else [],
                "fit_scope": "outer_train_partition_only" if include_metadata else None,
            },
            "frozen_audit": {
                "direct_assets_verified": audit["verification"]["direct_assets_verified"],
                "corrected_paired_frames": audit["paired_support"][
                    "paired_confirmatory_frames"
                ],
                "development_monitor_frames": audit["paired_support"][
                    "paired_development_monitor_frames"
                ],
            },
        }
        return SplitBundle(
            config=config,
            seed=seed,
            replicate=replicate,
            train=train,
            validation_monitor=monitor,
            test=test,
            lineage=lineage,
        )


__all__ = [
    "FrameRecord",
    "FrozenManifestError",
    "FrozenRepository",
    "SplitBundle",
]
