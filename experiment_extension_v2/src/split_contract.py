"""Versioned producer-to-consumer contract for the sealed training engine.

This module is deliberately small and is called before an execution attempt is
claimed.  It prevents a materialized split from reaching the 2,000-update engine
unless every lineage field consumed after the terminal checkpoint is present and
consistent with the materialized records.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

from leakage_72.src.io_utils import (
    canonical_json_sha256,
    ordered_sequence_sha256,
    sequence_sha256,
)


SPLIT_CONTRACT_VERSION = "2.0"
EVALUATION_ROLES = ("validation_monitor", "test")


class TrainingSplitContractError(RuntimeError):
    """Raised before attempt claim when producer and sealed consumer disagree."""


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TrainingSplitContractError(f"{label} must be a mapping")
    return value


def _sorted_unique_strings(value: object, label: str) -> list[str]:
    if type(value) is not list or any(type(item) is not str or not item for item in value):
        raise TrainingSplitContractError(f"{label} must be a plain list of work ids")
    if value != sorted(value) or len(value) != len(set(value)):
        raise TrainingSplitContractError(f"{label} must be sorted and unique")
    return list(value)


def _record_summary(records: object, role: str) -> dict[str, Any]:
    if not isinstance(records, tuple) or not records:
        raise TrainingSplitContractError(f"{role} records must be one non-empty tuple")
    pair_keys: list[str] = []
    target_pixels_by_work: dict[str, int] = defaultdict(int)
    for index, record in enumerate(records):
        try:
            pair_key = record.pair_key
            work_id = record.work_id
            target_pixels = record.rgb_target_class2_pixels
            record_role = record.role
        except AttributeError as error:
            raise TrainingSplitContractError(
                f"{role} record {index} does not expose the sealed-engine fields"
            ) from error
        if type(pair_key) is not str or not pair_key:
            raise TrainingSplitContractError(f"{role} record has an invalid pair key")
        if type(work_id) is not str or not work_id:
            raise TrainingSplitContractError(f"{role} record has an invalid work id")
        if type(target_pixels) is not int or target_pixels < 0:
            raise TrainingSplitContractError(
                f"{role} record has invalid RGB target class-2 pixels"
            )
        if record_role != role:
            raise TrainingSplitContractError(
                f"{role} record role mismatch: {record_role!r}"
            )
        pair_keys.append(pair_key)
        target_pixels_by_work[work_id] += target_pixels
    if len(pair_keys) != len(set(pair_keys)):
        raise TrainingSplitContractError(f"{role} contains duplicate pair keys")
    work_groups = sorted(target_pixels_by_work)
    positive = sorted(
        work for work, target_pixels in target_pixels_by_work.items() if target_pixels > 0
    )
    zero = sorted(
        work for work, target_pixels in target_pixels_by_work.items() if target_pixels <= 0
    )
    return {
        "frames": len(pair_keys),
        "work_groups": work_groups,
        "pair_keys": tuple(pair_keys),
        "pair_key_sha256": sequence_sha256(pair_keys),
        "ordered_pair_key_sha256": ordered_sequence_sha256(pair_keys),
        "reference_positive_work_groups": positive,
        "zero_positive_work_groups": zero,
    }


def _validate_role(
    *,
    lineage: Mapping[str, Any],
    records: object,
    role: str,
    require_denominator: bool,
) -> dict[str, Any]:
    row = _mapping(lineage.get(role), f"lineage.{role}")
    observed = _record_summary(records, role)
    if row.get("frames") != observed["frames"]:
        raise TrainingSplitContractError(f"{role} frame count differs from records")
    work_groups = _sorted_unique_strings(
        row.get("work_groups"), f"lineage.{role}.work_groups"
    )
    if work_groups != observed["work_groups"]:
        raise TrainingSplitContractError(f"{role} work groups differ from records")
    if row.get("pair_key_sha256") != observed["pair_key_sha256"]:
        raise TrainingSplitContractError(f"{role} pair-key digest differs from records")
    if require_denominator:
        positive = _sorted_unique_strings(
            row.get("reference_positive_work_groups"),
            f"lineage.{role}.reference_positive_work_groups",
        )
        zero = _sorted_unique_strings(
            row.get("zero_positive_work_groups"),
            f"lineage.{role}.zero_positive_work_groups",
        )
        if set(positive) & set(zero) or sorted(positive + zero) != work_groups:
            raise TrainingSplitContractError(
                f"{role} reference-positive and zero-positive W do not partition support"
            )
        if positive != observed["reference_positive_work_groups"]:
            raise TrainingSplitContractError(
                f"{role} reference-positive W differ from materialized targets"
            )
        if zero != observed["zero_positive_work_groups"]:
            raise TrainingSplitContractError(
                f"{role} zero-positive W differ from materialized targets"
            )
    return observed


def validate_training_split_contract(split: object) -> dict[str, Any]:
    """Validate every split field read by the sealed engine before attempt claim."""

    try:
        lineage = _mapping(split.lineage, "split.lineage")
        train_records = split.train
        monitor_records = split.validation_monitor
        test_records = split.test
    except AttributeError as error:
        raise TrainingSplitContractError("materialized split is incomplete") from error
    if lineage.get("schema_version") != SPLIT_CONTRACT_VERSION:
        raise TrainingSplitContractError("split lineage schema version changed")

    train = _validate_role(
        lineage=lineage,
        records=train_records,
        role="train",
        require_denominator=False,
    )
    monitor = _validate_role(
        lineage=lineage,
        records=monitor_records,
        role="validation_monitor",
        require_denominator=True,
    )
    test = _validate_role(
        lineage=lineage,
        records=test_records,
        role="test",
        require_denominator=True,
    )

    layout = _mapping(lineage.get("sampling_layout"), "lineage.sampling_layout")
    if lineage.get("block") == "p1t_matched":
        common_frames = layout.get("common_base_frames")
        if type(common_frames) is not int or common_frames <= 0 or common_frames > train["frames"]:
            raise TrainingSplitContractError("matched common-base frame count is invalid")
        observed_common = ordered_sequence_sha256(train["pair_keys"][:common_frames])
        if layout.get("common_base_ordered_pair_key_sha256") != observed_common:
            raise TrainingSplitContractError("matched common-base ordered digest differs")
    elif layout.get("ordered_pair_key_sha256") != train["ordered_pair_key_sha256"]:
        raise TrainingSplitContractError("ordered training support digest differs")

    input_mode = lineage.get("input_mode")
    metadata_expected = input_mode == "rgb_meta5"
    for role, records in (
        ("train", train_records),
        ("validation_monitor", monitor_records),
        ("test", test_records),
    ):
        for record in records:
            if metadata_expected != isinstance(record.metadata, Mapping):
                raise TrainingSplitContractError(
                    f"{role} metadata presence differs from input-mode contract"
                )

    summary = {
        "schema_version": SPLIT_CONTRACT_VERSION,
        "config_id": lineage.get("config_id"),
        "seed": lineage.get("seed"),
        "roles": {
            "train": {key: train[key] for key in ("frames", "work_groups")},
            "validation_monitor": {
                key: monitor[key]
                for key in (
                    "frames",
                    "work_groups",
                    "reference_positive_work_groups",
                    "zero_positive_work_groups",
                )
            },
            "test": {
                key: test[key]
                for key in (
                    "frames",
                    "work_groups",
                    "reference_positive_work_groups",
                    "zero_positive_work_groups",
                )
            },
        },
        "consumer": "leakage_72.src.training.run_training",
        "validated_before_attempt_claim": True,
    }
    return {**summary, "canonical_sha256": canonical_json_sha256(summary)}


def validate_lineage_support_contract(
    lineage_value: object, support: object
) -> dict[str, Any]:
    """Audit all 150 producer lineages without constructing image-record objects."""

    lineage = _mapping(lineage_value, "lineage")
    if lineage.get("schema_version") != SPLIT_CONTRACT_VERSION:
        raise TrainingSplitContractError("split lineage schema version changed")
    try:
        role_keys = {
            "train": support.train_keys,
            "validation_monitor": support.monitor_keys,
            "test": support.test_keys,
        }
    except AttributeError as error:
        raise TrainingSplitContractError("support bundle is incomplete") from error
    for role, keys in role_keys.items():
        row = _mapping(lineage.get(role), f"lineage.{role}")
        if row.get("frames") != len(keys):
            raise TrainingSplitContractError(f"{role} lineage/support frame mismatch")
        if row.get("pair_key_sha256") != sequence_sha256(keys):
            raise TrainingSplitContractError(f"{role} lineage/support digest mismatch")
        work_groups = _sorted_unique_strings(
            row.get("work_groups"), f"lineage.{role}.work_groups"
        )
        if role in EVALUATION_ROLES:
            positive = _sorted_unique_strings(
                row.get("reference_positive_work_groups"),
                f"lineage.{role}.reference_positive_work_groups",
            )
            zero = _sorted_unique_strings(
                row.get("zero_positive_work_groups"),
                f"lineage.{role}.zero_positive_work_groups",
            )
            if set(positive) & set(zero) or sorted(positive + zero) != work_groups:
                raise TrainingSplitContractError(
                    f"{role} positive/zero W do not partition lineage support"
                )
    layout = _mapping(lineage.get("sampling_layout"), "lineage.sampling_layout")
    if lineage.get("block") == "p1t_matched":
        common_frames = layout.get("common_base_frames")
        if type(common_frames) is not int or not (0 < common_frames <= len(role_keys["train"])):
            raise TrainingSplitContractError("matched common-base frame count is invalid")
        if layout.get("common_base_ordered_pair_key_sha256") != ordered_sequence_sha256(
            role_keys["train"][:common_frames]
        ):
            raise TrainingSplitContractError("matched common-base order differs")
    elif layout.get("ordered_pair_key_sha256") != ordered_sequence_sha256(
        role_keys["train"]
    ):
        raise TrainingSplitContractError("ordered training support differs")
    summary = {
        "schema_version": SPLIT_CONTRACT_VERSION,
        "config_id": lineage.get("config_id"),
        "seed": lineage.get("seed"),
        "frames": {role: len(keys) for role, keys in role_keys.items()},
        "consumer_required_fields_present": True,
        "positive_zero_partition_valid": True,
    }
    return {**summary, "canonical_sha256": canonical_json_sha256(summary)}


__all__ = [
    "EVALUATION_ROLES",
    "SPLIT_CONTRACT_VERSION",
    "TrainingSplitContractError",
    "validate_lineage_support_contract",
    "validate_training_split_contract",
]
