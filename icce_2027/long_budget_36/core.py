"""Strict configuration and identities; reuse the original numerical recipe."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

from leakage_72.src.common import CommonConfig, load_common_config
from leakage_72.src.configuration import (
    ConfigurationError, ExperimentConfig, _load_yaml_mapping, load_experiment_config,
)
from leakage_72.src.io_utils import canonical_json_sha256
from leakage_72.src.run_identity import RunIdentity

SUITE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SUITE_ROOT.parents[1]
UPDATES = 10_000
CONDITIONS = ("adjacent", "embargo_1000ms", "w_excluded")
FOLDS = (0, 1, 2, 3)
SEEDS = (17, 29, 41)
GPUS = (0, 1, 2, 3)
ANCESTOR_COMMON = PROJECT_ROOT / "leakage_72/configs/common.yaml"
PRIMARY_CONTRASTS = (
    "adjacent_minus_w_excluded",
    "adjacent_minus_embargo_1000ms",
    "embargo_1000ms_minus_w_excluded",
)
BUDGET_SOURCE = "post_result_fivefold_budget_sensitivity_user_authorized_20260912"


class Identity(RunIdentity):
    def __init__(self, condition: str, fold: int, seed: int):
        if type(fold) is not int or type(seed) is not int:
            raise ValueError("fold and seed must be integers")
        super().__init__("leakage", condition, fold, seed)

    @property
    def name(self) -> str:
        return f"long10k_{self.variant}_fold{self.fold}_seed{self.seed}"

    @property
    def suite_id(self) -> str:
        return "icce-long10k-" + canonical_json_sha256(self.as_dict())[:16]

    @property
    def relative_directory(self) -> Path:
        return Path(self.variant) / f"fold{self.fold}" / f"seed{self.seed}"

    @property
    def log_path(self) -> Path:
        return Path("icce_2027/long_budget_36/logs") / f"{self.name}.out"

    def as_dict(self) -> dict:
        return {**super().as_dict(), "experiment_suite": "icce_long_budget_36",
                "optimizer_updates": UPDATES, "scheduler_horizon_updates": UPDATES}


def identities() -> tuple[Identity, ...]:
    return tuple(Identity(c, f, s) for c in CONDITIONS for f in FOLDS for s in SEEDS)


def expected_common() -> dict:
    original = load_common_config(ANCESTOR_COMMON)
    if original.optimizer_updates != 2000 or original.training["scheduler_horizon_updates"] != 2000:
        raise ValueError("the preserved ancestor must remain the 2,000-update recipe")
    raw = copy.deepcopy(original.raw)
    raw["optimizer_updates"] = UPDATES
    raw["training"]["scheduler_horizon_updates"] = UPDATES
    raw["budget_freeze_source"] = BUDGET_SOURCE
    # The unchanged training routine consumes endpoint mechanics, not this
    # analysis metadata. Do not mislabel the original P2 family as a P1T family.
    raw["evaluation"]["statistics"]["secondary_holm_family"] = []
    raw["evaluation"]["statistics"]["primary_holm_family"] = list(PRIMARY_CONTRASTS)
    return raw


class LongBudgetCommon(CommonConfig):
    def require_frozen_budget(self) -> int:
        if self.raw != expected_common():
            raise ValueError("long-budget numerical recipe drift")
        return UPDATES

    def require_frozen_evaluation_contract(self) -> dict:
        self.require_frozen_budget()
        return self.raw["evaluation"]


def load_common(path: Path | None = None) -> LongBudgetCommon:
    path = SUITE_ROOT / "configs/common.yaml" if path is None else Path(path)
    raw = _load_yaml_mapping(path)
    if raw != expected_common():
        raise ValueError("only the frozen 10,000-update follow-up recipe is permitted")
    return LongBudgetCommon(path.resolve(), raw)


def load_selector(path: Path) -> ExperimentConfig:
    path = Path(path)
    if path.is_symlink():
        raise ConfigurationError("selector symlinks are prohibited")
    config = load_experiment_config(path)
    if config.family != "leakage" or config.variant not in CONDITIONS:
        raise ConfigurationError("only the three matched RGB conditions are permitted")
    expected = SUITE_ROOT / "configs" / f"{config.variant}_fold{config.fold}.yaml"
    if path.resolve() != expected.resolve():
        raise ConfigurationError("config must belong to the canonical 12-selector catalogue")
    return config


def config_catalog() -> tuple[ExperimentConfig, ...]:
    paths = sorted((SUITE_ROOT / "configs").glob("*.yaml"))
    paths = [p for p in paths if p.name != "common.yaml"]
    configs = tuple(load_selector(p) for p in paths)
    if {(c.variant, c.fold) for c in configs} != {(c, f) for c in CONDITIONS for f in FOLDS} or len(configs) != 12:
        raise ConfigurationError("expected exactly 12 canonical selectors / 36 identities")
    return configs


def split_signature(split) -> dict:
    """Validate endpoint support before any CUDA access or scientific attempt."""
    from leakage_72.src.constants import EXPECTED_P1T_TEST_BY_FOLD, EXPECTED_P1T_TRAIN_BY_FOLD
    from leakage_72.src.io_utils import ordered_sequence_sha256
    fold = split.config.fold
    if len(split.train) != EXPECTED_P1T_TRAIN_BY_FOLD[fold] or len(split.test) != EXPECTED_P1T_TEST_BY_FOLD[fold]:
        raise ValueError("P1T frame support drift")
    output = {}
    for role, records in (("train", split.train), ("validation_monitor", split.validation_monitor), ("test", split.test)):
        keys = [r.pair_key for r in records]
        if len(keys) != len(set(keys)) or any(r.metadata is not None for r in records):
            raise ValueError(f"duplicate keys or metadata leaked into RGB role {role}")
        positive = sorted({r.work_id for r in records if r.rgb_target_class2_pixels > 0})
        zero = sorted({r.work_id for r in records} - set(positive))
        if role != "train":
            expected = split.lineage[role]
            if positive != sorted(expected["reference_positive_work_groups"]) or zero != sorted(expected["zero_positive_work_groups"]):
                raise ValueError(f"{role} reference-support lineage mismatch")
        output[role] = {"frames": len(records), "ordered_pair_key_sha256": ordered_sequence_sha256(keys),
                        "reference_positive_work_groups": positive, "zero_positive_work_groups": zero}
    train_w = {r.work_id for r in split.train}
    test_w = {r.work_id for r in split.test}
    dev_w = {r.work_id for r in split.validation_monitor}
    if train_w & dev_w or test_w & dev_w or len(dev_w) != 12 or len(test_w) != 12:
        raise ValueError("permanent development / evaluation W separation drift")
    if split.config.variant == "w_excluded" and train_w & test_w:
        raise ValueError("W-excluded training contains evaluation W")
    if set(r.pair_key for r in split.train) & set(r.pair_key for r in split.test):
        raise ValueError("training/evaluation exact pair overlap")
    output["sampling_layout"] = dict(split.lineage["sampling_layout"])
    return output
