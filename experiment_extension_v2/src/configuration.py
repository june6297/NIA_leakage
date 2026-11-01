"""Strict parsing and exact-catalog validation for the 50 extension selectors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from .identity import BLOCKS, SelectorDefinition, expected_selector_definitions


SELECTOR_KEYS = {
    "block",
    "protocol",
    "pool",
    "model_family",
    "input_mode",
    "condition",
    "fold",
    "fold_scope",
}


class ConfigurationError(ValueError):
    """Raised when a selector can alter or omit a frozen identity coordinate."""


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    output: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in output:
            raise ConfigurationError(f"duplicate YAML key: {key!r}")
        output[key] = loader.construct_object(value_node, deep=deep)
    return output


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """A fully explicit, seed/GPU-free selector loaded from one YAML file."""

    block: str
    protocol: str
    pool: str
    model_family: str
    input_mode: str
    condition: str | None
    fold: int | None
    fold_scope: str
    source_path: Path | None = None

    def __post_init__(self) -> None:
        try:
            SelectorDefinition(*self.full_tuple)
        except ValueError as error:
            raise ConfigurationError(str(error)) from error

    @property
    def full_tuple(self) -> tuple[str, str, str, str, str, str | None, int | None, str]:
        return (
            self.block,
            self.protocol,
            self.pool,
            self.model_family,
            self.input_mode,
            self.condition,
            self.fold,
            self.fold_scope,
        )

    @property
    def definition(self) -> SelectorDefinition:
        return SelectorDefinition(*self.full_tuple)

    @property
    def variant(self) -> str:
        return self.definition.variant

    @property
    def config_id(self) -> str:
        return self.definition.config_id

    @property
    def relative_config_path(self) -> Path:
        return self.definition.relative_config_path

    def as_selector(self) -> dict[str, object]:
        return self.definition.as_selector()


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except ConfigurationError:
        raise
    except (OSError, yaml.YAMLError) as error:
        raise ConfigurationError(f"cannot parse selector {path}: {error}") from error
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ConfigurationError("selector must be one plain string-keyed mapping")
    if set(value) != SELECTOR_KEYS:
        missing = sorted(SELECTOR_KEYS - set(value))
        extra = sorted(set(value) - SELECTOR_KEYS)
        raise ConfigurationError(
            f"selector keys must be exact; missing={missing}, extra={extra}"
        )
    return value


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ConfigurationError(f"selector must be one regular non-symlink file: {source}")
    payload = _load_yaml_mapping(source)
    config = ExperimentConfig(
        block=payload["block"],
        protocol=payload["protocol"],
        pool=payload["pool"],
        model_family=payload["model_family"],
        input_mode=payload["input_mode"],
        condition=payload["condition"],
        fold=payload["fold"],
        fold_scope=payload["fold_scope"],
        source_path=source.resolve(),
    )
    if source.stem != config.config_id:
        raise ConfigurationError(
            f"selector filename {source.stem!r} does not match {config.config_id!r}"
        )
    if source.parent.name != config.block:
        raise ConfigurationError(
            f"selector directory {source.parent.name!r} does not match block {config.block!r}"
        )
    return config


def expected_config_paths(config_root: str | Path) -> tuple[Path, ...]:
    root = Path(config_root)
    return tuple(
        root / definition.relative_config_path
        for definition in expected_selector_definitions()
    )


def discover_config_paths(config_root: str | Path) -> tuple[Path, ...]:
    """Return only selector YAMLs in the five declared block directories."""

    root = Path(config_root)
    paths: list[Path] = []
    for block in BLOCKS:
        paths.extend(sorted((root / block).glob("*.yaml")))
    return tuple(paths)


def validate_config_catalog(paths: Iterable[str | Path]) -> tuple[ExperimentConfig, ...]:
    configs = tuple(load_experiment_config(path) for path in paths)
    tuples = tuple(config.full_tuple for config in configs)
    expected = {row.full_tuple for row in expected_selector_definitions()}
    observed = set(tuples)
    if len(configs) != 50 or len(observed) != 50:
        raise ConfigurationError("catalog must contain 50 unique selector identities")
    if observed != expected:
        missing = sorted(expected - observed, key=repr)
        extra = sorted(observed - expected, key=repr)
        raise ConfigurationError(f"catalog mismatch; missing={missing}, extra={extra}")
    return tuple(sorted(configs, key=lambda row: row.full_tuple))


__all__ = [
    "ConfigurationError",
    "ExperimentConfig",
    "SELECTOR_KEYS",
    "discover_config_paths",
    "expected_config_paths",
    "load_experiment_config",
    "validate_config_catalog",
]
