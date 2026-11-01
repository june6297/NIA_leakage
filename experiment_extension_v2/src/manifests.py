"""Read-only manifest expansion for the additional Core222 150 runs.

The protected :mod:`leakage_72` repository remains the byte-verifying source of
truth.  This module subclasses it without modifying that package and adds only the
support relations absent from minimal72: all five matched P1T conditions, the five
natural pools, second-family P2, P2S, and released-allocation P0.

No method in this module reads a run, log, checkpoint, evidence record, aggregate,
prediction, or performance metric.  ``audit_all`` and ``support_keys`` do not decode
images and never write files.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from leakage_72.src.constants import (
    EXPECTED_CORRECTED_PAIRED_FRAMES,
    EXPECTED_DEVELOPMENT_MONITOR_FRAMES,
    EXPECTED_P1T_TRAIN_BY_FOLD,
    META5_FIELDS,
)
from leakage_72.src.io_utils import (
    ordered_sequence_sha256,
    sequence_sha256,
    sha256_file,
)
from leakage_72.src.manifests import (
    FrameRecord,
    FrozenManifestError,
    FrozenRepository as Leakage72FrozenRepository,
    SplitBundle,
)

from .constants import (
    EXPECTED_P0_RGB,
    EXPECTED_P1T_CANDIDATE_ROWS,
    EXPECTED_P1T_CANDIDATE_ROWS_PER_FOLD,
    EXPECTED_P1T_NATURAL,
    EXPECTED_P1T_TEST,
    EXPECTED_P2_PAIRED,
    EXPECTED_P2S_PAIRED,
    EXPECTED_RGB_REFERENCE_POSITIVE,
    FOLDS,
    P1T_BOOLEAN_COLUMNS,
    P1T_CANDIDATE_COLUMNS,
    P1T_CONDITIONS,
    P1T_NATURAL_COLUMN_BY_CONDITION,
    PRETRAINED_ASSET_SPEC,
    SEEDS,
    SEED_TO_POOL_REPLICATE,
)
from .identity import SelectorDefinition


class CoreManifestError(FrozenManifestError):
    """An extension selector or frozen support relation changed."""


@dataclass(frozen=True, slots=True)
class SupportKeyBundle:
    """Source-only pair-key relation used before raw assets are materialized."""

    selector: SelectorDefinition
    seed: int
    replicate: int | None
    train_keys: tuple[str, ...]
    monitor_keys: tuple[str, ...]
    test_keys: tuple[str, ...]
    support_contract: str
    monitor_contract: str
    sampling_layout: Mapping[str, Any]


def _strict_bool(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    if values.dtype == bool:
        return values
    mapped = values.map({True: True, False: False, "True": True, "False": False})
    if mapped.isna().any():
        raise CoreManifestError(f"invalid boolean in {column}: {values[mapped.isna()].iloc[0]!r}")
    return mapped.astype(bool)


def _require_sha256(value: object, label: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise CoreManifestError(f"invalid SHA-256 for {label}: {value!r}")
    return value


def _read_strict_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise CoreManifestError(f"non-finite JSON constant in {path}: {value}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in pairs:
            if key in output:
                raise CoreManifestError(f"duplicate JSON key in {path}: {key!r}")
            output[key] = value
        return output

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
    except (OSError, json.JSONDecodeError) as error:
        raise CoreManifestError(f"cannot read pretrained asset spec {path}: {error}") from error
    if type(value) is not dict:
        raise CoreManifestError("pretrained asset spec root must be an object")
    return value


def verify_pretrained_assets(
    path: str | Path = PRETRAINED_ASSET_SPEC,
) -> dict[str, Any]:
    """Verify the two explicitly disclosed architecture-pretraining bundles."""

    source = Path(path).resolve()
    spec = _read_strict_json(source)
    if set(spec) != {
        "schema_version",
        "comparison_interpretation",
        "network_download_allowed",
        "models",
    }:
        raise CoreManifestError("pretrained asset spec root keys changed")
    if (
        spec["schema_version"] != "1.0"
        or spec["comparison_interpretation"]
        != "architecture_pretraining_bundle_comparison_not_architecture_only"
        or spec["network_download_allowed"] is not False
    ):
        raise CoreManifestError("pretrained comparison disclosure changed")
    models = spec["models"]
    if type(models) is not dict or set(models) != {
        "deeplabv3_resnet50",
        "segformer_mit_b3",
    }:
        raise CoreManifestError("pretrained model-family inventory changed")

    verified: dict[str, Any] = {}
    roles: set[str] = set()
    paths: set[str] = set()
    for family, declaration in sorted(models.items()):
        if type(declaration) is not dict or type(declaration.get("files")) is not list:
            raise CoreManifestError(f"invalid pretrained declaration for {family}")
        if not declaration["files"]:
            raise CoreManifestError(f"empty pretrained file list for {family}")
        family_files: list[dict[str, Any]] = []
        for row in declaration["files"]:
            if type(row) is not dict or set(row) != {
                "role",
                "path",
                "size_bytes",
                "sha256",
            }:
                raise CoreManifestError(f"invalid pretrained file schema for {family}")
            role = row["role"]
            raw_path = row["path"]
            size = row["size_bytes"]
            expected_hash = _require_sha256(row["sha256"], str(role))
            if type(role) is not str or not role or role in roles:
                raise CoreManifestError(f"duplicate/invalid pretrained role: {role!r}")
            if type(raw_path) is not str or not Path(raw_path).is_absolute() or raw_path in paths:
                raise CoreManifestError(f"duplicate/invalid pretrained path: {raw_path!r}")
            if type(size) is not int or size <= 0:
                raise CoreManifestError(f"invalid pretrained size for {role}")
            asset = Path(raw_path)
            if asset.is_symlink() or not asset.is_file():
                raise CoreManifestError(f"pretrained asset missing or non-regular: {asset}")
            observed_size = asset.stat().st_size
            observed_hash = sha256_file(asset)
            if observed_size != size or observed_hash != expected_hash:
                raise CoreManifestError(
                    f"pretrained asset drift for {role}: size={observed_size}, sha256={observed_hash}"
                )
            roles.add(role)
            paths.add(raw_path)
            family_files.append(
                {
                    "role": role,
                    "path": asset.as_posix(),
                    "resolved_path": asset.resolve().as_posix(),
                    "size_bytes": observed_size,
                    "sha256": observed_hash,
                }
            )
        verified[family] = {
            "bundle_label": declaration.get("bundle_label"),
            "encoder_pretraining": declaration.get("encoder_pretraining"),
            "decoder_initialization": declaration.get("decoder_initialization"),
            "files": family_files,
        }
    return {
        "schema_version": "1.0",
        "asset_spec_path": source.as_posix(),
        "asset_spec_sha256": sha256_file(source),
        "comparison_interpretation": spec["comparison_interpretation"],
        "network_download_allowed": False,
        "models": verified,
    }


def _selector(config: Any) -> SelectorDefinition:
    if isinstance(config, SelectorDefinition):
        return config
    definition = getattr(config, "definition", None)
    if isinstance(definition, SelectorDefinition):
        return definition
    if isinstance(config, Mapping):
        try:
            return SelectorDefinition(
                block=config["block"],
                protocol=config["protocol"],
                pool=config["pool"],
                model_family=config["model_family"],
                input_mode=config["input_mode"],
                condition=config["condition"],
                fold=config["fold"],
                fold_scope=config["fold_scope"],
            )
        except KeyError as error:
            raise CoreManifestError(f"selector mapping misses {error.args[0]!r}") from error
    try:
        return SelectorDefinition(
            block=config.block,
            protocol=config.protocol,
            pool=config.pool,
            model_family=config.model_family,
            input_mode=config.input_mode,
            condition=config.condition,
            fold=config.fold,
            fold_scope=config.fold_scope,
        )
    except AttributeError as error:
        raise CoreManifestError("unsupported extension selector object") from error


class FrozenRepository(Leakage72FrozenRepository):
    """Verified immutable V2 view expanded for the Core222 additional blocks."""

    @cached_property
    def _v2_asset_pairs(self) -> Mapping[str, Any]:
        """Index the frozen public asset rows once for repeated 150-way audits."""

        all_keys = {str(value) for value in self._exact_pairs.index}
        assets = self._asset_pairs_for(all_keys)
        if set(assets) != all_keys:
            raise CoreManifestError("cached v2 asset index is incomplete")
        return assets

    @cached_property
    def _extended_p1t_candidates(self) -> pd.DataFrame:
        rows = self._read_csv("p1t_candidates")
        if tuple(rows.columns) != P1T_CANDIDATE_COLUMNS:
            raise CoreManifestError("P1T candidate column order/schema changed")
        if len(rows) != EXPECTED_P1T_CANDIDATE_ROWS:
            raise CoreManifestError("P1T candidate row count changed")
        for column in P1T_BOOLEAN_COLUMNS:
            rows[column] = _strict_bool(rows, column)
        folds = pd.to_numeric(rows.outer_fold, errors="coerce")
        epochs = pd.to_numeric(rows.epoch_ms, errors="coerce")
        if (
            folds.isna().any()
            or (folds % 1 != 0).any()
            or set(folds.astype(int)) != set(FOLDS)
            or epochs.isna().any()
            or (epochs % 1 != 0).any()
        ):
            raise CoreManifestError("P1T fold/timestamp columns are invalid")
        rows["outer_fold"] = folds.astype(int)
        rows["epoch_ms"] = epochs.astype("int64")
        if not set(rows.allocation).issubset({"training", "validation"}):
            raise CoreManifestError("P1T candidate allocation changed")
        if not set(rows.work_role).issubset({"test", "non_test"}):
            raise CoreManifestError("P1T candidate work role changed")
        return rows

    @cached_property
    def _all_design_cell_by_w(self) -> dict[str, str]:
        rows = self._frame_support[["work_id", "design_cell_id"]].drop_duplicates()
        if len(rows) != 60 or rows.work_id.nunique() != 60:
            raise CoreManifestError("all-W design-cell mapping is not one-to-one by W")
        mapping = dict(zip(rows.work_id.astype(str), rows.design_cell_id.astype(str)))
        if any(re.fullmatch(r"C[0-9]{3}", value) is None for value in mapping.values()):
            raise CoreManifestError("invalid all-W design-cell id")
        return mapping

    def _rgb_reference_table(self, protocol: str, fold: int | str) -> pd.DataFrame:
        rows = self._reference_positive_rows
        selected = rows[
            (rows.protocol == protocol)
            & (rows.outer_fold.astype(str) == str(fold))
            & (rows.sensor == "RGB")
        ].copy()
        expected = 60 if protocol == "p0" else 12
        if len(selected) != expected or selected.work_id.nunique() != expected:
            raise CoreManifestError(
                f"frozen {protocol} RGB {fold} denominator is not {expected} unique W"
            )
        return selected.set_index("work_id", drop=False).sort_index()

    def _paired_keys(self, fold: int, *, protocol: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        mapping = self._p2_fold_by_w if protocol == "p2" else self._p2s_fold_by_w
        test_w = {work for work, value in mapping.items() if value == fold}
        paired = self._frame_support[
            (self._frame_support.population == "confirmatory")
            & self._frame_support.paired_phenotype_eligible
        ]
        train = tuple(sorted(paired.loc[~paired.work_id.isin(test_w), "pair_key"].astype(str)))
        test = tuple(sorted(paired.loc[paired.work_id.isin(test_w), "pair_key"].astype(str)))
        return train, test

    def _p0_keys(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        eligible = self._frame_support[self._frame_support.rgb_primary_eligible]
        train = tuple(sorted(eligible.loc[eligible.allocation == "training", "pair_key"].astype(str)))
        test = tuple(sorted(eligible.loc[eligible.allocation == "validation", "pair_key"].astype(str)))
        monitor = tuple(
            sorted(
                eligible.loc[
                    (eligible.allocation == "training")
                    & eligible.work_id.isin(self._development_w),
                    "pair_key",
                ].astype(str)
            )
        )
        return train, monitor, test

    def _natural_keys(self, fold: int, condition: str) -> tuple[str, ...]:
        rows = self._extended_p1t_candidates
        block = rows[rows.outer_fold == fold]
        mask = block.non_test_training_source.copy()
        condition_column = P1T_NATURAL_COLUMN_BY_CONDITION[condition]
        if condition_column is not None:
            mask |= block[condition_column]
        return tuple(sorted(block.loc[mask, "pair_key"].astype(str)))

    def _audit_five_condition_matched(self) -> dict[str, Any]:
        summary = self._pool_summary
        if set(summary.condition) != set(P1T_CONDITIONS):
            raise CoreManifestError("C3 summary does not contain exactly five conditions")
        frame = self._frame_support
        output: dict[int, dict[int, dict[str, Any]]] = {}
        for fold in FOLDS:
            output[fold] = {}
            test_keys = self._p1t_test_keys[fold]
            test_w = {work for work, value in self._p2_fold_by_w.items() if value == fold}
            for replicate in range(3):
                reference_base: tuple[str, ...] | None = None
                reference_owners: tuple[str, ...] | None = None
                condition_rows: dict[str, Any] = {}
                for condition in P1T_CONDITIONS:
                    base, exposure, owners = self._p1t_pool_components(
                        fold, replicate, condition
                    )
                    keys = base + exposure
                    if len(keys) != EXPECTED_P1T_TRAIN_BY_FOLD[fold]:
                        raise CoreManifestError(
                            f"matched count changed f{fold}/r{replicate}/{condition}"
                        )
                    if reference_base is None:
                        reference_base = base
                        reference_owners = owners
                    elif base != reference_base or owners != reference_owners:
                        raise CoreManifestError(
                            f"five-condition matched layout is not paired f{fold}/r{replicate}"
                        )
                    selected = frame.loc[list(keys)]
                    if (
                        set(keys) & set(test_keys)
                        or not selected.rgb_primary_eligible.all()
                        or set(selected.allocation) != {"training"}
                        or set(selected.population) != {"confirmatory"}
                    ):
                        raise CoreManifestError(
                            f"matched support contract failed f{fold}/r{replicate}/{condition}"
                        )
                    overlap_w = set(selected.work_id.astype(str)) & test_w
                    if condition == "w_excluded":
                        if overlap_w:
                            raise CoreManifestError("matched w_excluded contains a test W")
                    elif overlap_w != test_w:
                        raise CoreManifestError(
                            f"matched temporal condition misses a test W: {condition}"
                        )
                    condition_rows[condition] = {
                        "train_frames": len(keys),
                        "train_pair_key_sha256": sequence_sha256(keys),
                        "common_base_frames": len(base),
                        "common_base_ordered_sha256": ordered_sequence_sha256(base),
                        "exposure_frames": len(exposure),
                        "exposure_ordered_sha256": ordered_sequence_sha256(exposure),
                        "owner_ordered_sha256": ordered_sequence_sha256(owners),
                    }
                output[fold][replicate] = condition_rows
        self.__dict__.pop("_common_base", None)
        self.__dict__.pop("_exposure_slots", None)
        return {
            "conditions": list(P1T_CONDITIONS),
            "fold_replicate_condition": output,
            "common_base_identical_across_five_conditions": True,
            "exposure_owners_identical_across_five_conditions": True,
        }

    def _audit_natural(self) -> dict[str, Any]:
        rows = self._extended_p1t_candidates
        confirmatory_rgb = self._frame_support[
            (self._frame_support.population == "confirmatory")
            & self._frame_support.rgb_primary_eligible
        ]
        expected_pair_set = set(confirmatory_rgb.pair_key.astype(str))
        output: dict[int, dict[str, Any]] = {}
        for fold in FOLDS:
            block = rows[rows.outer_fold == fold]
            if (
                len(block) != EXPECTED_P1T_CANDIDATE_ROWS_PER_FOLD
                or block.pair_key.nunique() != len(block)
                or set(block.pair_key.astype(str)) != expected_pair_set
            ):
                raise CoreManifestError(f"P1T natural candidate universe changed in fold {fold}")
            base = block[block.non_test_training_source]
            if set(base.allocation) != {"training"} or set(base.work_role) != {"non_test"}:
                raise CoreManifestError(f"natural common base role changed in fold {fold}")
            temporal_columns = [
                P1T_NATURAL_COLUMN_BY_CONDITION[name]
                for name in P1T_CONDITIONS
                if P1T_NATURAL_COLUMN_BY_CONDITION[name] is not None
            ]
            for column in temporal_columns:
                selected = block[block[column]]
                if set(selected.allocation) != {"training"} or set(selected.work_role) != {"test"}:
                    raise CoreManifestError(f"natural candidate role changed for {column}/fold{fold}")
                if (selected.non_test_training_source).any():
                    raise CoreManifestError(f"natural candidate overlaps common base for {column}")
            if not (
                (~block.same_w_embargo_1000ms_candidate | block.same_w_embargo_500ms_candidate).all()
                and (~block.same_w_embargo_500ms_candidate | block.same_w_embargo_100ms_candidate).all()
                and (~block.same_w_embargo_100ms_candidate | block.same_w_adjacent_candidate).all()
            ):
                raise CoreManifestError(f"natural embargo candidate nesting changed in fold {fold}")

            test_keys = tuple(sorted(block.loc[block.test_support, "pair_key"].astype(str)))
            expected_test_count, expected_test_hash = EXPECTED_P1T_TEST[fold]
            if len(test_keys) != expected_test_count or sequence_sha256(test_keys) != expected_test_hash:
                raise CoreManifestError(f"natural P1T test support changed in fold {fold}")
            condition_rows: dict[str, Any] = {}
            for condition in P1T_CONDITIONS:
                keys = self._natural_keys(fold, condition)
                expected_count, expected_hash, expected_w = EXPECTED_P1T_NATURAL[fold][condition]
                selected = self._frame_support.loc[list(keys)]
                observed_w = selected.work_id.nunique()
                if (
                    len(keys) != expected_count
                    or sequence_sha256(keys) != expected_hash
                    or observed_w != expected_w
                    or len(keys) != len(set(keys))
                    or set(keys) & set(test_keys)
                    or not selected.rgb_primary_eligible.all()
                    or set(selected.allocation) != {"training"}
                    or set(selected.population) != {"confirmatory"}
                ):
                    raise CoreManifestError(f"natural pool changed f{fold}/{condition}")
                condition_rows[condition] = {
                    "train_frames": len(keys),
                    "train_work_groups": int(observed_w),
                    "train_pair_key_sha256": expected_hash,
                    "test_frames": len(test_keys),
                    "test_pair_key_sha256": expected_test_hash,
                    "support_is_seed_invariant": True,
                }
            output[fold] = condition_rows
        return {
            "candidate_rows": len(rows),
            "candidate_columns": list(P1T_CANDIDATE_COLUMNS),
            "condition_column_mapping": dict(P1T_NATURAL_COLUMN_BY_CONDITION),
            "folds": output,
        }

    def _assert_reference_denominator(
        self,
        *,
        protocol: str,
        fold: int | str,
        test_keys: tuple[str, ...],
        exact_counts: bool,
    ) -> dict[str, Any]:
        frozen = self._rgb_reference_table(protocol, fold)
        selected = self._frame_support.loc[
            list(test_keys),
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
        if not grouped.index.equals(frozen.index):
            raise CoreManifestError(f"{protocol} {fold} frozen denominator W changed")
        if exact_counts:
            for column in (
                "eligible_frames",
                "source_class2_pixels",
                "target_class2_pixels",
            ):
                if not (
                    grouped[column].astype("int64").to_numpy()
                    == frozen[column].astype("int64").to_numpy()
                ).all():
                    raise CoreManifestError(
                        f"{protocol} {fold} differs from frozen {column}"
                    )
        observed_positive = grouped.target_class2_pixels > 0
        if not (
            observed_positive.to_numpy() == frozen.reference_positive.to_numpy()
        ).all():
            raise CoreManifestError(f"{protocol} {fold} reference-positive status changed")
        positive = int(observed_positive.sum())
        zero = int((~observed_positive).sum())
        expected = EXPECTED_RGB_REFERENCE_POSITIVE[protocol][fold]
        if (positive, zero) != expected:
            raise CoreManifestError(f"{protocol} {fold} positive/zero denominator changed")
        return {
            "reference_positive_work_groups": positive,
            "zero_positive_work_groups": zero,
            "eligible_frame_counts_exactly_bound": exact_counts,
        }

    def _audit_paired_protocol(self, protocol: str) -> dict[str, Any]:
        expected_map = EXPECTED_P2_PAIRED if protocol == "p2" else EXPECTED_P2S_PAIRED
        mapping = self._p2_fold_by_w if protocol == "p2" else self._p2s_fold_by_w
        output: dict[int, Any] = {}
        for fold in FOLDS:
            train, test = self._paired_keys(fold, protocol=protocol)
            train_count, train_hash, test_count, test_hash = expected_map[fold]
            train_w = set(self._frame_support.loc[list(train), "work_id"].astype(str))
            test_w = set(self._frame_support.loc[list(test), "work_id"].astype(str))
            expected_test_w = {work for work, assigned in mapping.items() if assigned == fold}
            if (
                len(train) != train_count
                or sequence_sha256(train) != train_hash
                or len(test) != test_count
                or sequence_sha256(test) != test_hash
                or len(train_w) != 36
                or test_w != expected_test_w
                or train_w & test_w
            ):
                raise CoreManifestError(f"{protocol.upper()} paired support changed in fold {fold}")
            denominator = self._assert_reference_denominator(
                protocol=protocol,
                fold=fold,
                test_keys=test,
                # The frozen denominator was sensor-specific. The modality
                # comparison intentionally evaluates on the paired subset, whose
                # positive-W status is identical but whose frame counts can differ.
                exact_counts=False,
            )
            output[fold] = {
                "train_frames": len(train),
                "train_pair_key_sha256": train_hash,
                "test_frames": len(test),
                "test_pair_key_sha256": test_hash,
                **denominator,
            }
        result: dict[str, Any] = {"folds": output}
        if protocol == "p2s":
            work_index = self._read_csv("work_index", ["work_id", "twin_work_id"])
            twin_by_w = dict(zip(work_index.work_id.astype(str), work_index.twin_work_id.astype(str)))
            twins_same = sum(
                self._p2s_fold_by_w[work] == self._p2s_fold_by_w[twin_by_w[work]]
                for work in self._confirmatory_w
            )
            if twins_same != 48:
                raise CoreManifestError("P2S twin W are not all assigned to the same fold")
            result["twins_same_fold"] = twins_same
            result["test_design_cells_per_fold"] = 6
        return result

    def _audit_p0(self) -> dict[str, Any]:
        train, monitor, test = self._p0_keys()
        expected_train = EXPECTED_P0_RGB["train"]
        expected_test = EXPECTED_P0_RGB["test"]
        expected_monitor = EXPECTED_P0_RGB["development_ts_monitor"]
        train_w = set(self._frame_support.loc[list(train), "work_id"].astype(str))
        test_w = set(self._frame_support.loc[list(test), "work_id"].astype(str))
        monitor_w = set(self._frame_support.loc[list(monitor), "work_id"].astype(str))
        if (
            (len(train), sequence_sha256(train), len(train_w)) != expected_train
            or (len(test), sequence_sha256(test), len(test_w)) != expected_test
            or (len(monitor), sequence_sha256(monitor), len(monitor_w)) != expected_monitor
            or set(train) & set(test)
            or not set(monitor).issubset(train)
            or set(monitor) & set(test)
            or monitor_w != self._development_w
        ):
            raise CoreManifestError("P0 released RGB support changed")
        if (
            set(self._frame_support.loc[list(train), "allocation"]) != {"training"}
            or set(self._frame_support.loc[list(test), "allocation"]) != {"validation"}
            or set(self._frame_support.loc[list(monitor), "allocation"]) != {"training"}
        ):
            raise CoreManifestError("P0 allocation role changed")
        denominator = self._assert_reference_denominator(
            protocol="p0", fold="all", test_keys=test, exact_counts=True
        )
        return {
            "train_frames": len(train),
            "train_pair_key_sha256": expected_train[1],
            "test_frames": len(test),
            "test_pair_key_sha256": expected_test[1],
            "development_TS_monitor_frames": len(monitor),
            "development_TS_monitor_pair_key_sha256": expected_monitor[1],
            "monitor_is_subset_of_training": True,
            "official_VS_used_for_monitor_or_selection": False,
            **denominator,
        }

    def audit_extension(self) -> dict[str, Any]:
        """Audit every new support relation without materializing or decoding assets."""

        cached = self.__dict__.get("_core222_extension_v2_audit")
        if cached is not None:
            return dict(cached)
        # First retain every protected repository invariant and direct-byte hash.
        super().audit_all()
        pretrained = verify_pretrained_assets()
        audit = {
            "schema_version": "1.0",
            "p1t_matched_five_condition": self._audit_five_condition_matched(),
            "p1t_natural": self._audit_natural(),
            "p2_second_family_paired": self._audit_paired_protocol("p2"),
            "p2s_paired": self._audit_paired_protocol("p2s"),
            "p0_released_rgb": self._audit_p0(),
            "pretrained_assets": pretrained,
            "training_performed": False,
            "inference_performed": False,
            "image_decoded": False,
            "minimal72_output_artifacts_read": False,
        }
        self.__dict__["_core222_extension_v2_audit"] = audit
        return dict(audit)

    def audit_all(self) -> dict[str, Any]:
        protected = super().audit_all()
        return {**protected, "core222_extension_v2": self.audit_extension()}

    def _support_keys_no_audit(
        self, selector: SelectorDefinition, seed: int
    ) -> SupportKeyBundle:
        if type(seed) is not int or seed not in SEEDS:
            raise CoreManifestError(f"seed must be one of {SEEDS}: {seed!r}")
        paired_monitor = tuple(
            sorted(
                self._frame_support.loc[
                    (self._frame_support.population == "development")
                    & self._frame_support.paired_phenotype_eligible,
                    "pair_key",
                ].astype(str)
            )
        )

        if selector.block == "p1t_matched":
            assert selector.fold is not None and selector.condition is not None
            replicate = SEED_TO_POOL_REPLICATE[seed]
            base, exposure, owners = self._p1t_pool_components(
                selector.fold, replicate, selector.condition
            )
            train = base + exposure
            test = self._p1t_test_keys[selector.fold]
            support_contract = "P1T_RGB_primary_official_TS_to_official_VS_C3_matched"
            sampling_layout = {
                "record_layout": "sorted_common_base_then_exposure_sorted_by_test_work_id_pair_key",
                "common_base_frames": len(base),
                "common_base_ordered_pair_key_sha256": ordered_sequence_sha256(base),
                "exposure_slot_frames": len(exposure),
                "exposure_slot_ordered_pair_key_sha256": ordered_sequence_sha256(exposure),
                "exposure_owner_ordered_sha256": ordered_sequence_sha256(owners),
                "cross_condition_common_base_indices_identical": True,
                "cross_condition_exposure_owner_indices_identical": True,
            }
            monitor = paired_monitor
            monitor_contract = "permanent_development_12W_paired_terminal_only"
        elif selector.block == "p1t_natural":
            assert selector.fold is not None and selector.condition is not None
            replicate = None
            train = self._natural_keys(selector.fold, selector.condition)
            test = self._p1t_test_keys[selector.fold]
            support_contract = "P1T_RGB_primary_official_TS_to_official_VS_natural_pool"
            sampling_layout = {
                "record_layout": "sorted_pair_key",
                "natural_pool": True,
                "pool_size_intentionally_varies_by_condition": True,
                "support_is_seed_invariant": True,
                "ordered_pair_key_sha256": ordered_sequence_sha256(train),
            }
            monitor = paired_monitor
            monitor_contract = "permanent_development_12W_paired_terminal_only"
        elif selector.block in {"p2_second_family", "p2s"}:
            assert selector.fold is not None
            replicate = None
            protocol = "p2" if selector.block == "p2_second_family" else "p2s"
            train, test = self._paired_keys(selector.fold, protocol=protocol)
            support_contract = (
                "P2_confirmatory_paired_eligible_TS_plus_VS"
                if protocol == "p2"
                else "P2S_design_cell_disjoint_paired_eligible_TS_plus_VS"
            )
            sampling_layout = {
                "record_layout": "sorted_pair_key",
                "paired_across_inputs_and_model_families": True,
                "ordered_pair_key_sha256": ordered_sequence_sha256(train),
            }
            monitor = paired_monitor
            monitor_contract = "permanent_development_12W_paired_terminal_only"
        elif selector.block == "p0":
            replicate = None
            train, monitor, test = self._p0_keys()
            support_contract = "P0_RGB_primary_official_TS_to_official_VS_all60"
            monitor_contract = "P0_development_12W_RGB_primary_official_TS_training_overlap_monitor"
            sampling_layout = {
                "record_layout": "sorted_pair_key",
                "released_allocation": True,
                "train_allocation": "training",
                "test_allocation": "validation",
                "ordered_pair_key_sha256": ordered_sequence_sha256(train),
            }
        else:  # pragma: no cover - SelectorDefinition is fail-closed
            raise CoreManifestError(f"unsupported extension block: {selector.block}")

        return SupportKeyBundle(
            selector=selector,
            seed=seed,
            replicate=replicate,
            train_keys=train,
            monitor_keys=monitor,
            test_keys=test,
            support_contract=support_contract,
            monitor_contract=monitor_contract,
            sampling_layout=sampling_layout,
        )

    def support_keys(self, config: Any, seed: int) -> SupportKeyBundle:
        """Return one selector's exact keys after the complete source-only audit."""

        selector = _selector(config)
        self.audit_all()
        bundle = self._support_keys_no_audit(selector, seed)
        if len(bundle.train_keys) != len(set(bundle.train_keys)):
            raise CoreManifestError("duplicate train pair key")
        if len(bundle.test_keys) != len(set(bundle.test_keys)):
            raise CoreManifestError("duplicate test pair key")
        if set(bundle.train_keys) & set(bundle.test_keys):
            raise CoreManifestError("train/test pair-key overlap")
        return bundle

    def _lineage_from_support(
        self,
        selector: SelectorDefinition,
        support: SupportKeyBundle,
        seed: int,
    ) -> dict[str, Any]:
        """Build the exact consumer lineage without materializing image records."""

        include_metadata = selector.input_mode == "rgb_meta5"

        def work_groups(keys: tuple[str, ...]) -> list[str]:
            return sorted(
                set(self._frame_support.loc[list(keys), "work_id"].astype(str))
            )

        train_w = work_groups(support.train_keys)
        monitor_w = work_groups(support.monitor_keys)
        test_w = work_groups(support.test_keys)
        monitor_positive_w, monitor_zero_w = self._reference_positive_work_groups(
            support.monitor_keys
        )
        test_positive_w, test_zero_w = self._reference_positive_work_groups(
            support.test_keys
        )
        reference_fold: int | str = (
            "all" if selector.protocol == "p0" else selector.fold  # type: ignore[assignment]
        )
        denominator = self._assert_reference_denominator(
            protocol=selector.protocol,
            fold=reference_fold,
            test_keys=support.test_keys,
            exact_counts=selector.protocol in {"p0", "p1t"},
        )
        if (
            len(test_positive_w) != denominator["reference_positive_work_groups"]
            or len(test_zero_w) != denominator["zero_positive_work_groups"]
        ):
            raise CoreManifestError("materialized W denominator differs from frozen status")
        if selector.protocol in {"p2", "p2s"} and set(train_w) & set(test_w):
            raise CoreManifestError(f"{selector.protocol.upper()} train/test W overlap")
        if (
            selector.protocol == "p1t"
            and selector.condition == "w_excluded"
            and set(train_w) & set(test_w)
        ):
            raise CoreManifestError("P1T w_excluded train/test W overlap")
        if selector.protocol == "p0":
            if set(monitor_w) != self._development_w or not set(
                support.monitor_keys
            ).issubset(support.train_keys):
                raise CoreManifestError("P0 train-only development monitor changed")
        elif set(monitor_w) != self._development_w or set(monitor_w) & self._confirmatory_w:
            raise CoreManifestError("permanent-development monitor crossed population boundary")

        design_cells = (
            self._all_design_cell_by_w
            if selector.protocol == "p0"
            else self._design_cell_by_w
        )
        audit = self.audit_extension()
        return {
            "schema_version": "2.0",
            "config_id": selector.config_id,
            "selector": selector.as_selector(),
            "block": selector.block,
            "protocol": selector.protocol,
            "pool": selector.pool,
            "model_family": selector.model_family,
            "input_mode": selector.input_mode,
            "condition": selector.condition,
            "fold": selector.fold,
            "fold_scope": selector.fold_scope,
            "seed": seed,
            "pool_replicate": support.replicate,
            "support_contract": support.support_contract,
            "sampling_layout": dict(support.sampling_layout),
            "train": {
                "frames": len(support.train_keys),
                "work_groups": train_w,
                "pair_key_sha256": sequence_sha256(support.train_keys),
            },
            "validation_monitor": {
                "frames": len(support.monitor_keys),
                "work_groups": monitor_w,
                "pair_key_sha256": sequence_sha256(support.monitor_keys),
                "reference_positive_work_groups": monitor_positive_w,
                "zero_positive_work_groups": monitor_zero_w,
                "contract": support.monitor_contract,
                "timing": "terminal_only",
                "checkpoint_selection": False,
                "early_stopping": False,
                "paper_performance_eligible": False,
                "official_VS_used": False if selector.protocol == "p0" else None,
                "overlaps_training": selector.protocol == "p0",
            },
            "test": {
                "frames": len(support.test_keys),
                "work_groups": test_w,
                "design_cell_by_work": {work: design_cells[work] for work in test_w},
                "pair_key_sha256": sequence_sha256(support.test_keys),
                "checkpoint_selection": False,
                "early_stopping": False,
                "reference_positive_work_groups": test_positive_w,
                "zero_positive_work_groups": test_zero_w,
                "reference_positive_source": {
                    "asset_role": "reference_positive",
                    "protocol": selector.protocol,
                    "outer_fold": reference_fold,
                    "sensor": "RGB",
                    "paired_support_status_only_recheck": selector.protocol
                    in {"p2", "p2s"},
                },
            },
            "metadata": {
                "enabled": include_metadata,
                "fields": list(META5_FIELDS) if include_metadata else [],
                "fit_scope": "train_partition_only" if include_metadata else None,
            },
            "frozen_audit": {
                "extension_schema_version": audit["schema_version"],
                "corrected_paired_frames": EXPECTED_CORRECTED_PAIRED_FRAMES,
                "paired_development_monitor_frames": EXPECTED_DEVELOPMENT_MONITOR_FRAMES,
                "training_performed": False,
                "inference_performed": False,
                "minimal72_output_artifacts_read": False,
            },
        }

    def lineage(self, config: Any, seed: int) -> dict[str, Any]:
        """Return the all-150-auditable lineage using only frozen support tables."""

        selector = _selector(config)
        support = self.support_keys(selector, seed)
        return self._lineage_from_support(selector, support, seed)

    def materialize(self, config: Any, seed: int) -> SplitBundle:
        """Materialize raw-asset records for one new-suite selector, read-only."""

        selector = _selector(config)
        support = self.support_keys(selector, seed)
        include_metadata = selector.input_mode == "rgb_meta5"
        required = set(support.train_keys) | set(support.monitor_keys) | set(support.test_keys)
        try:
            assets = {key: self._v2_asset_pairs[key] for key in required}
        except KeyError as error:
            raise CoreManifestError(
                f"cached asset index misses materialized key: {error.args[0]}"
            ) from error
        train = self._records(
            support.train_keys,
            role="train",
            include_metadata=include_metadata,
            assets=assets,
        )
        monitor = self._records(
            support.monitor_keys,
            role="validation_monitor",
            include_metadata=include_metadata,
            assets=assets,
        )
        test = self._records(
            support.test_keys,
            role="test",
            include_metadata=include_metadata,
            assets=assets,
        )
        lineage = self._lineage_from_support(selector, support, seed)
        for role, records in (
            ("train", train),
            ("validation_monitor", monitor),
            ("test", test),
        ):
            if sorted({record.work_id for record in records}) != lineage[role][
                "work_groups"
            ]:
                raise CoreManifestError(f"{role} record W differ from lineage")
        return SplitBundle(
            config=config,
            seed=seed,
            replicate=support.replicate,
            train=train,
            validation_monitor=monitor,
            test=test,
            lineage=lineage,
        )


Core222Repository = FrozenRepository
CoreFrozenRepository = FrozenRepository


__all__ = [
    "Core222Repository",
    "CoreFrozenRepository",
    "CoreManifestError",
    "FrameRecord",
    "FrozenRepository",
    "SplitBundle",
    "SupportKeyBundle",
    "verify_pretrained_assets",
]
