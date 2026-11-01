"""Strict binding of the extension to the already frozen numerical recipe."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from leakage_72.src.common import CommonConfig as MinimalCommonConfig
from leakage_72.src.common import load_common_config as load_minimal_common_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = PROJECT_ROOT / "core222_extension_v2"
COMMON_PATH = CORE_ROOT / "configs" / "common.yaml"


class CoreCommonConfigError(ValueError):
    """The extension recipe or its immutable anchor changed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain_mapping(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise CoreCommonConfigError(f"{label} must be one plain mapping")
    return value


@dataclass(frozen=True)
class CoreCommonConfig:
    path: Path
    core_raw: dict[str, Any]
    inherited: MinimalCommonConfig
    sampler_namespace: str | None = None

    @property
    def raw(self) -> dict[str, Any]:
        return {
            "core222_extension_v2": copy.deepcopy(self.core_raw),
            "inherited_numerical_recipe": copy.deepcopy(self.inherited.raw),
        }

    @property
    def optimizer_updates(self) -> int | None:
        return self.inherited.optimizer_updates

    @property
    def data(self) -> Mapping[str, Any]:
        return self.inherited.data

    @property
    def model(self) -> Mapping[str, Any]:
        return self.core_raw["models"]

    @property
    def training(self) -> Mapping[str, Any]:
        training = dict(self.inherited.training)
        if self.sampler_namespace is not None:
            # Compatibility seam for the sealed minimal72 training engine.  The
            # extension selects the namespace explicitly from its scientific block.
            training["sampler_namespace_leakage"] = self.sampler_namespace
            training["sampler_namespace_corrected"] = self.sampler_namespace
        return training

    @property
    def loss(self) -> Mapping[str, Any]:
        return self.inherited.loss

    @property
    def evaluation(self) -> Mapping[str, Any]:
        evaluation = copy.deepcopy(dict(self.inherited.evaluation))
        evaluation["statistics"]["secondary_holm_family"] = list(
            self.core_raw["analysis_lock"]["secondary_holm_family"]
        )
        return evaluation

    def require_frozen_budget(self) -> int:
        updates = self.inherited.require_frozen_budget()
        declared = self.core_raw["inherited_recipe"]
        if updates != declared["optimizer_updates"]:
            raise CoreCommonConfigError("inherited optimizer budget drift")
        if self.inherited.training["scheduler_horizon_updates"] != declared[
            "scheduler_horizon_updates"
        ]:
            raise CoreCommonConfigError("inherited scheduler horizon drift")
        return updates

    def require_frozen_evaluation_contract(self) -> Mapping[str, Any]:
        self.inherited.require_frozen_evaluation_contract()
        return self.evaluation

    def bind(self, identity: Any) -> "CoreCommonConfig":
        protocol = str(identity.protocol)
        pool = str(identity.pool)
        key = "p1t_matched" if protocol == "p1t" and pool == "matched" else (
            "p1t_natural" if protocol == "p1t" and pool == "natural" else protocol
        )
        contracts = self.core_raw["sampler_contracts"]
        if key not in contracts:
            raise CoreCommonConfigError(f"no sampler contract for {key}")
        return CoreCommonConfig(
            path=self.path,
            core_raw=self.core_raw,
            inherited=self.inherited,
            sampler_namespace=str(contracts[key]),
        )


def load_core_common(path: Path = COMMON_PATH) -> CoreCommonConfig:
    source = path.resolve()
    if source != COMMON_PATH.resolve() or source.is_symlink() or not source.is_file():
        raise CoreCommonConfigError("common config must be the regular canonical suite file")
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise CoreCommonConfigError(f"cannot parse core common config: {error}") from error
    raw = _plain_mapping(raw, "core common config")
    expected = {
        "schema_version",
        "suite_id",
        "matrix",
        "inherited_recipe",
        "models",
        "sampler_contracts",
        "p0_policy",
        "analysis_lock",
        "execution",
    }
    if set(raw) != expected or raw["schema_version"] != "2.0":
        raise CoreCommonConfigError("core common root schema changed")
    if raw["suite_id"] != "core222_extension150_v2":
        raise CoreCommonConfigError("suite id changed")
    matrix = _plain_mapping(raw["matrix"], "matrix")
    if matrix != {
        "protected_minimal72_source_inventory": 72,
        "extension_runs": 150,
        "core_total": 222,
        "selector_count": 50,
        "seeds": [17, 29, 41],
        "blocks": {
            "p1t_matched": 24,
            "p1t_natural": 60,
            "p2_second_family": 36,
            "p2s": 24,
            "p0": 6,
        },
    }:
        raise CoreCommonConfigError("Core222 matrix declaration drift")
    inherited_spec = _plain_mapping(raw["inherited_recipe"], "inherited_recipe")
    inherited_path = (PROJECT_ROOT / inherited_spec["path"]).resolve()
    if inherited_path != (PROJECT_ROOT / "leakage_72/configs/common.yaml").resolve():
        raise CoreCommonConfigError("inherited recipe path changed")
    if _sha256(inherited_path) != inherited_spec["sha256"]:
        raise CoreCommonConfigError("inherited numerical recipe hash changed")
    for path_key, hash_key in (
        ("scientific_decision_path", "scientific_decision_sha256"),
        ("confirmatory_freeze_path", "confirmatory_freeze_sha256"),
    ):
        anchor = (PROJECT_ROOT / inherited_spec[path_key]).resolve()
        if _sha256(anchor) != inherited_spec[hash_key]:
            raise CoreCommonConfigError(f"inherited decision anchor changed: {path_key}")
    models = _plain_mapping(raw["models"], "models")
    if set(models) != {"deeplabv3_resnet50", "segformer_mit_b3"}:
        raise CoreCommonConfigError("model-family closure changed")
    if models["segformer_mit_b3"].get("interpretation") != (
        "architecture_pretraining_bundle_not_pure_architecture_effect"
    ):
        raise CoreCommonConfigError("SegFormer pretraining-confound disclosure changed")
    contracts = _plain_mapping(raw["sampler_contracts"], "sampler_contracts")
    if contracts != {
        "p1t_matched": "nia_spatter_p1t_matched_pool_v2_a2",
        "p1t_natural": "nia_spatter_p1t_natural_pool_v2",
        "p2": "nia_spatter_p2_paired_v1",
        "p2s": "nia_spatter_p2s_paired_v1",
        "p0": "nia_spatter_p0_rgb_primary_v1",
    }:
        raise CoreCommonConfigError("sampler namespace closure changed")
    p0 = _plain_mapping(raw["p0_policy"], "p0_policy")
    if (
        p0.get("frame_event_threshold") != 0.5
        or p0.get("threshold_rule") != "fixed_result_independent"
        or p0.get("thresholded_frame_endpoint_analysis_eligible") is not False
        or p0.get("checkpoint_selection_from_VS") is not False
        or p0.get("threshold_selection_from_VS") is not False
    ):
        raise CoreCommonConfigError("P0 non-selection policy changed")
    execution = _plain_mapping(raw["execution"], "execution")
    if (
        execution.get("conda_environment") != "nia"
        or execution.get("direct_python_module")
        != "core222_extension_v2.src.runner"
        or execution.get("launch_manifest")
        != "core222_extension_v2/contracts/launch_manifest.json"
        or execution.get("operator_commands_directory")
        != "core222_extension_v2/operator_commands"
        or execution.get("operator_commands_scientific_source") is not False
        or execution.get("gpu_is_scientific_coordinate") is not False
        or execution.get("automatic_gpu_scheduling") is not False
        or execution.get("resume") is not False
        or execution.get("warm_start") is not False
    ):
        raise CoreCommonConfigError("execution boundary changed")
    inherited = load_minimal_common_config(inherited_path)
    config = CoreCommonConfig(path=source, core_raw=raw, inherited=inherited)
    config.require_frozen_budget()
    config.require_frozen_evaluation_contract()
    return config


__all__ = [
    "COMMON_PATH",
    "CORE_ROOT",
    "CoreCommonConfig",
    "CoreCommonConfigError",
    "PROJECT_ROOT",
    "load_core_common",
]
