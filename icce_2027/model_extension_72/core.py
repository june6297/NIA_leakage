"""Frozen identities and numerical recipe for two new RGB models."""
from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from pathlib import Path

from leakage_72.src.common import CommonConfig
from leakage_72.src.configuration import (
    ConfigurationError, ExperimentConfig, _load_yaml_mapping, load_experiment_config,
)
from leakage_72.src.io_utils import canonical_json_sha256
from leakage_72.src.run_identity import RunIdentity
from icce_2027.long_budget_36.core import (
    expected_common as parent_common, split_signature,
)

SUITE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SUITE_ROOT.parents[1]
MODELS = ("segformer_b0", "unet_resnet50")
UPDATES = 10_000
CONDITIONS = ("adjacent", "embargo_1000ms", "w_excluded")
FOLDS = (0, 1, 2, 3)
SEEDS = (17, 29, 41)
GPUS = (0, 1, 2, 3)
CONTRASTS = (
    "adjacent_minus_w_excluded", "adjacent_minus_embargo_1000ms",
    "embargo_1000ms_minus_w_excluded",
)
PRIMARY_CONTRASTS = tuple(f"{model}:{contrast}" for model in MODELS for contrast in CONTRASTS)
BUDGET_SOURCE = "post_result_model_replication_user_authorized_20260927"


def require_model(model_name: str) -> str:
    if model_name not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    return model_name


class Identity(RunIdentity):
    def __init__(self, model_name: str, condition: str, fold: int, seed: int):
        require_model(model_name)
        if type(fold) is not int or type(seed) is not int:
            raise ValueError("fold and seed must be integers")
        super().__init__("leakage", condition, fold, seed)
        object.__setattr__(self, "model_name", model_name)

    def __setattr__(self, name, value):
        raise FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name):
        raise FrozenInstanceError(f"cannot delete field {name!r}")

    def __eq__(self, other):
        if not isinstance(other, Identity):
            return NotImplemented
        return self.as_dict() == other.as_dict()

    def __hash__(self):
        return hash((self.model_name, self.variant, self.fold, self.seed))

    @property
    def name(self) -> str:
        return f"rgb10k_{self.model_name}_{self.variant}_fold{self.fold}_seed{self.seed}"

    @property
    def suite_id(self) -> str:
        return "icce-model10k-" + canonical_json_sha256(self.as_dict())[:16]

    @property
    def relative_directory(self) -> Path:
        return Path(self.model_name) / self.variant / f"fold{self.fold}" / f"seed{self.seed}"

    @property
    def log_path(self) -> Path:
        return Path("icce_2027/model_extension_72/logs") / f"{self.name}.out"

    def as_dict(self) -> dict:
        return {**super().as_dict(), "model_name": self.model_name,
                "experiment_suite": "icce_model_extension_72",
                "optimizer_updates": UPDATES, "scheduler_horizon_updates": UPDATES}


def identities() -> tuple[Identity, ...]:
    return tuple(Identity(m, c, f, s) for m in MODELS for c in CONDITIONS for f in FOLDS for s in SEEDS)


def expected_common(model_name: str) -> dict:
    require_model(model_name)
    raw = copy.deepcopy(parent_common())
    raw["budget_freeze_source"] = BUDGET_SOURCE
    raw["model"] = {
        "name": model_name, "backbone_initialization": "imagenet1k_encoder_only_hash_verified",
        "num_classes": 3, "auxiliary_head": False, "fresh_decoder": True,
    }
    raw["evaluation"]["statistics"]["primary_holm_family"] = list(PRIMARY_CONTRASTS)
    return raw


class ModelCommon(CommonConfig):
    def require_frozen_budget(self) -> int:
        if self.raw != expected_common(self.raw["model"]["name"]):
            raise ValueError("model replication numerical recipe drift")
        return UPDATES

    def require_frozen_evaluation_contract(self) -> dict:
        self.require_frozen_budget()
        return self.raw["evaluation"]


def load_common(model_name: str, path: Path | None = None) -> ModelCommon:
    require_model(model_name)
    path = SUITE_ROOT / "configs" / model_name / "common.yaml" if path is None else Path(path)
    if path.is_symlink():
        raise ConfigurationError("common config symlinks are prohibited")
    raw = _load_yaml_mapping(path)
    if raw != expected_common(model_name):
        raise ValueError("only the frozen model-specific 10,000-update recipe is permitted")
    return ModelCommon(path.resolve(), raw)


def model_for_selector(path: Path) -> str:
    path = Path(path)
    if path.is_symlink() or path.parent.is_symlink():
        raise ConfigurationError("selector symlinks are prohibited")
    model_name = require_model(path.parent.name)
    if path.resolve().parent != (SUITE_ROOT / "configs" / model_name).resolve():
        raise ConfigurationError("selector must be inside the canonical model directory")
    return model_name


def load_selector(path: Path) -> ExperimentConfig:
    path = Path(path)
    model_name = model_for_selector(path)
    config = load_experiment_config(path)
    if config.family != "leakage" or config.variant not in CONDITIONS:
        raise ConfigurationError("only the three matched RGB conditions are permitted")
    expected = SUITE_ROOT / "configs" / model_name / f"{config.variant}_fold{config.fold}.yaml"
    if path.resolve() != expected.resolve():
        raise ConfigurationError("selector is outside the canonical 24-selector catalogue")
    return config


def config_catalog() -> tuple[ExperimentConfig, ...]:
    paths = sorted((SUITE_ROOT / "configs").rglob("*.yaml"))
    configs = tuple(load_selector(p) for p in paths if p.name != "common.yaml")
    observed = {(model_for_selector(c.source_path), c.variant, c.fold) for c in configs}
    if observed != {(m, c, f) for m in MODELS for c in CONDITIONS for f in FOLDS} or len(configs) != 24:
        raise ConfigurationError("expected exactly 24 selectors / 72 identities")
    return configs


def common_hashes() -> dict:
    return {model: canonical_json_sha256(load_common(model).raw) for model in MODELS}
