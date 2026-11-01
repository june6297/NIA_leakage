"""Strict parsing for the 24 minimal experiment selector files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from .constants import CORRECTED_INPUTS, FOLDS, LEAKAGE_CONDITIONS


class ConfigurationError(ValueError):
    """Raised when a selector could alter more than family/variant/fold."""


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    output: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in output:
            raise ConfigurationError(f"Duplicate YAML key: {key!r}")
        output[key] = loader.construct_object(value_node, deep=deep)
    return output


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """One of the 24 seed/GPU-free selector identities."""

    family: str
    fold: int
    condition: str | None = None
    input_mode: str | None = None
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if type(self.fold) is not int or self.fold not in FOLDS:
            raise ConfigurationError(f"fold must be one of {FOLDS}: {self.fold!r}")
        if self.family == "leakage":
            if self.condition not in LEAKAGE_CONDITIONS or self.input_mode is not None:
                raise ConfigurationError("leakage requires one frozen condition and no input")
        elif self.family == "corrected":
            if self.input_mode not in CORRECTED_INPUTS or self.condition is not None:
                raise ConfigurationError("corrected requires one frozen input and no condition")
        else:
            raise ConfigurationError(f"unknown suite: {self.family!r}")

    @property
    def suite(self) -> str:
        return self.family

    @property
    def variant(self) -> str:
        value = self.condition if self.family == "leakage" else self.input_mode
        assert value is not None
        return value

    @property
    def config_id(self) -> str:
        return f"{self.variant}_fold{self.fold}"

    def as_selector(self) -> dict[str, object]:
        if self.family == "leakage":
            return {"suite": self.family, "condition": self.condition, "fold": self.fold}
        return {"suite": self.family, "input": self.input_mode, "fold": self.fold}


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ConfigurationError(f"cannot parse selector {path}: {error}") from error
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ConfigurationError("selector must be one plain string-keyed mapping")
    return value


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load a selector and reject every key beyond suite/variant/fold."""

    source = Path(path)
    payload = _load_yaml_mapping(source)
    suite = payload.get("suite")
    if suite == "leakage":
        expected = {"suite", "condition", "fold"}
        if set(payload) != expected:
            raise ConfigurationError(
                f"leakage selector keys must be exactly {sorted(expected)}"
            )
        config = ExperimentConfig(
            family="leakage",
            condition=payload["condition"],
            fold=payload["fold"],
            source_path=source.resolve(),
        )
    elif suite == "corrected":
        expected = {"suite", "input", "fold"}
        if set(payload) != expected:
            raise ConfigurationError(
                f"corrected selector keys must be exactly {sorted(expected)}"
            )
        config = ExperimentConfig(
            family="corrected",
            input_mode=payload["input"],
            fold=payload["fold"],
            source_path=source.resolve(),
        )
    else:
        raise ConfigurationError(f"suite must be leakage or corrected: {suite!r}")
    if source.stem != config.config_id:
        raise ConfigurationError(
            f"selector filename {source.stem!r} does not match {config.config_id!r}"
        )
    return config


def expected_config_identities() -> tuple[tuple[str, str, int], ...]:
    rows = [
        ("leakage", condition, fold)
        for condition in LEAKAGE_CONDITIONS
        for fold in FOLDS
    ]
    rows.extend(
        ("corrected", input_mode, fold)
        for input_mode in CORRECTED_INPUTS
        for fold in FOLDS
    )
    return tuple(rows)


def validate_config_catalog(paths: Iterable[str | Path]) -> tuple[ExperimentConfig, ...]:
    configs = tuple(load_experiment_config(path) for path in paths)
    identities = tuple((item.family, item.variant, item.fold) for item in configs)
    if len(configs) != 24 or len(set(identities)) != 24:
        raise ConfigurationError("catalog must contain 24 unique selector identities")
    expected = set(expected_config_identities())
    if set(identities) != expected:
        missing = sorted(expected - set(identities))
        extra = sorted(set(identities) - expected)
        raise ConfigurationError(f"catalog mismatch; missing={missing}, extra={extra}")
    return tuple(sorted(configs, key=lambda item: (item.family, item.variant, item.fold)))


__all__ = [
    "ConfigurationError",
    "ExperimentConfig",
    "expected_config_identities",
    "load_experiment_config",
    "validate_config_catalog",
]
