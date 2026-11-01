"""Canonical scientific identities for the isolated Core222 extension.

The extension contains only the 150 runs that were not part of minimal72.  The
source-defined minimal72 tuples below are declarations, not reads of its results,
logs, checkpoints, evidence, or aggregate outputs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SEEDS = (17, 29, 41)
FOLDS = (0, 1, 2, 3)
SUITE_NAMESPACE = "core222_extension150_v2"

CNN_FAMILY = "deeplabv3_resnet50"
SECOND_FAMILY = "segformer_mit_b3"
MODEL_FAMILIES = (CNN_FAMILY, SECOND_FAMILY)

INPUT_MODES = ("rgb", "rgb_meta5", "rgb_global_ir")
MATCHED_EXTENSION_CONDITIONS = ("embargo_100ms", "embargo_500ms")
NATURAL_CONDITIONS = (
    "adjacent",
    "embargo_100ms",
    "embargo_500ms",
    "embargo_1000ms",
    "w_excluded",
)
MINIMAL72_MATCHED_CONDITIONS = ("adjacent", "embargo_1000ms", "w_excluded")

BLOCKS = (
    "p1t_matched",
    "p1t_natural",
    "p2_second_family",
    "p2s",
    "p0",
)


class IdentityError(ValueError):
    """Raised when a selector or run does not belong to the frozen matrix."""


def _validate_fields(
    *,
    block: str,
    protocol: str,
    pool: str,
    model_family: str,
    input_mode: str,
    condition: str | None,
    fold: int | None,
    fold_scope: str,
) -> None:
    fields = (block, protocol, pool, model_family, input_mode, fold_scope)
    if any(type(value) is not str or not value for value in fields):
        raise IdentityError("identity string fields must be non-empty plain strings")
    if condition is not None and (type(condition) is not str or not condition):
        raise IdentityError("condition must be null or one non-empty plain string")
    if fold is not None and (type(fold) is not int or fold not in FOLDS):
        raise IdentityError(f"fold must be null or one of {FOLDS}: {fold!r}")

    if block == "p1t_matched":
        expected = (
            protocol == "p1t"
            and pool == "matched"
            and model_family == CNN_FAMILY
            and input_mode == "rgb"
            and condition in MATCHED_EXTENSION_CONDITIONS
            and fold in FOLDS
            and fold_scope == "outer4"
        )
    elif block == "p1t_natural":
        expected = (
            protocol == "p1t"
            and pool == "natural"
            and model_family == CNN_FAMILY
            and input_mode == "rgb"
            and condition in NATURAL_CONDITIONS
            and fold in FOLDS
            and fold_scope == "outer4"
        )
    elif block == "p2_second_family":
        expected = (
            protocol == "p2"
            and pool == "paired"
            and model_family == SECOND_FAMILY
            and input_mode in INPUT_MODES
            and condition is None
            and fold in FOLDS
            and fold_scope == "outer4"
        )
    elif block == "p2s":
        expected = (
            protocol == "p2s"
            and pool == "paired"
            and model_family in MODEL_FAMILIES
            and input_mode == "rgb"
            and condition is None
            and fold in FOLDS
            and fold_scope == "outer4"
        )
    elif block == "p0":
        expected = (
            protocol == "p0"
            and pool == "released"
            and model_family in MODEL_FAMILIES
            and input_mode == "rgb"
            and condition is None
            and fold is None
            and fold_scope == "all60"
        )
    else:
        raise IdentityError(f"unknown extension block: {block!r}")
    if not expected:
        raise IdentityError(
            "selector fields do not match the frozen contract for " f"block {block!r}"
        )


@dataclass(frozen=True, order=True, slots=True)
class SelectorDefinition:
    """One seed-free selector in the 50-file extension catalogue."""

    block: str
    protocol: str
    pool: str
    model_family: str
    input_mode: str
    condition: str | None
    fold: int | None
    fold_scope: str

    def __post_init__(self) -> None:
        _validate_fields(
            block=self.block,
            protocol=self.protocol,
            pool=self.pool,
            model_family=self.model_family,
            input_mode=self.input_mode,
            condition=self.condition,
            fold=self.fold,
            fold_scope=self.fold_scope,
        )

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
    def variant(self) -> str:
        if self.condition is not None:
            return self.condition
        if self.block == "p2_second_family":
            return self.input_mode
        return f"{self.model_family}_{self.input_mode}"

    @property
    def config_id(self) -> str:
        suffix = "all60" if self.fold is None else f"fold{self.fold}"
        return f"{self.variant}_{suffix}"

    @property
    def relative_config_path(self) -> Path:
        return Path(self.block) / f"{self.config_id}.yaml"

    def as_selector(self) -> dict[str, object]:
        return {
            "block": self.block,
            "protocol": self.protocol,
            "pool": self.pool,
            "model_family": self.model_family,
            "input_mode": self.input_mode,
            "condition": self.condition,
            "fold": self.fold,
            "fold_scope": self.fold_scope,
        }


def expected_selector_definitions() -> tuple[SelectorDefinition, ...]:
    rows: list[SelectorDefinition] = []
    rows.extend(
        SelectorDefinition(
            "p1t_matched", "p1t", "matched", CNN_FAMILY, "rgb", condition, fold, "outer4"
        )
        for condition in MATCHED_EXTENSION_CONDITIONS
        for fold in FOLDS
    )
    rows.extend(
        SelectorDefinition(
            "p1t_natural", "p1t", "natural", CNN_FAMILY, "rgb", condition, fold, "outer4"
        )
        for condition in NATURAL_CONDITIONS
        for fold in FOLDS
    )
    rows.extend(
        SelectorDefinition(
            "p2_second_family", "p2", "paired", SECOND_FAMILY, input_mode, None, fold, "outer4"
        )
        for input_mode in INPUT_MODES
        for fold in FOLDS
    )
    rows.extend(
        SelectorDefinition(
            "p2s", "p2s", "paired", model_family, "rgb", None, fold, "outer4"
        )
        for model_family in MODEL_FAMILIES
        for fold in FOLDS
    )
    rows.extend(
        SelectorDefinition(
            "p0", "p0", "released", model_family, "rgb", None, None, "all60"
        )
        for model_family in MODEL_FAMILIES
    )
    definitions = tuple(rows)
    if len(definitions) != 50 or len({row.full_tuple for row in definitions}) != 50:
        raise RuntimeError("the extension must contain 50 unique seed-free selectors")
    return definitions


@dataclass(frozen=True, order=True, slots=True)
class RunIdentity:
    """One full scientific identity, including the externally selected seed."""

    block: str
    protocol: str
    pool: str
    model_family: str
    input_mode: str
    condition: str | None
    fold: int | None
    fold_scope: str
    seed: int

    def __post_init__(self) -> None:
        _validate_fields(
            block=self.block,
            protocol=self.protocol,
            pool=self.pool,
            model_family=self.model_family,
            input_mode=self.input_mode,
            condition=self.condition,
            fold=self.fold,
            fold_scope=self.fold_scope,
        )
        if type(self.seed) is not int or self.seed not in SEEDS:
            raise IdentityError(f"seed must be one of {SEEDS}: {self.seed!r}")

    @classmethod
    def from_selector(cls, selector: SelectorDefinition, seed: int) -> "RunIdentity":
        return cls(*selector.full_tuple, seed)

    @property
    def full_tuple(
        self,
    ) -> tuple[str, str, str, str, str, str | None, int | None, str, int]:
        return (
            self.block,
            self.protocol,
            self.pool,
            self.model_family,
            self.input_mode,
            self.condition,
            self.fold,
            self.fold_scope,
            self.seed,
        )

    @property
    def selector(self) -> SelectorDefinition:
        return SelectorDefinition(*self.full_tuple[:-1])

    @property
    def name(self) -> str:
        return f"{self.block}_{self.selector.config_id}_seed{self.seed}"

    @property
    def suite_id(self) -> str:
        payload = json.dumps(
            {
                "suite_namespace": SUITE_NAMESPACE,
                "scientific_coordinates": self.as_scientific_dict(include_name=False),
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"c222xv2-{hashlib.sha256(payload).hexdigest()[:16]}"

    @property
    def relative_directory(self) -> Path:
        scope = "all60" if self.fold is None else f"fold{self.fold}"
        return Path(self.block) / self.selector.variant / scope / f"seed{self.seed}"

    @property
    def log_path(self) -> Path:
        return Path("core222_extension_v2/logs") / f"{self.name}.out"

    def as_dict(self, *, include_name: bool = True) -> dict[str, Any]:
        output = {
            "suite_namespace": SUITE_NAMESPACE,
            **self.as_scientific_dict(include_name=False),
        }
        if include_name:
            return {"name": self.name, **output}
        return output

    def as_scientific_dict(self, *, include_name: bool = True) -> dict[str, Any]:
        """Return the version-independent coordinates preserved from v1."""

        output: dict[str, Any] = {
            "block": self.block,
            "protocol": self.protocol,
            "pool": self.pool,
            "model_family": self.model_family,
            "input_mode": self.input_mode,
            "condition": self.condition,
            "fold": self.fold,
            "fold_scope": self.fold_scope,
            "seed": self.seed,
        }
        if include_name:
            return {"name": self.name, **output}
        return output


def planned_extension_identities() -> tuple[RunIdentity, ...]:
    identities = tuple(
        RunIdentity.from_selector(selector, seed)
        for selector in expected_selector_definitions()
        for seed in SEEDS
    )
    if len(identities) != 150 or len({row.full_tuple for row in identities}) != 150:
        raise RuntimeError("the extension must contain 150 unique run identities")
    return identities


def source_only_minimal72_identity_tuples() -> frozenset[tuple[object, ...]]:
    """Declare minimal72's 72 identities in the same full-tuple coordinate system."""

    rows: set[tuple[object, ...]] = set()
    for condition in MINIMAL72_MATCHED_CONDITIONS:
        for fold in FOLDS:
            for seed in SEEDS:
                rows.add(
                    (
                        "p1t_matched",
                        "p1t",
                        "matched",
                        CNN_FAMILY,
                        "rgb",
                        condition,
                        fold,
                        "outer4",
                        seed,
                    )
                )
    for input_mode in INPUT_MODES:
        for fold in FOLDS:
            for seed in SEEDS:
                rows.add(
                    (
                        "p2_first_family",
                        "p2",
                        "paired",
                        CNN_FAMILY,
                        input_mode,
                        None,
                        fold,
                        "outer4",
                        seed,
                    )
                )
    if len(rows) != 72:
        raise RuntimeError("the source-defined minimal72 declaration must contain 72 tuples")
    return frozenset(rows)


def assert_unique_identities(identities: Iterable[RunIdentity]) -> None:
    values = tuple(identities)
    if len(values) != len({row.full_tuple for row in values}):
        raise IdentityError("duplicate scientific run identity")


__all__ = [
    "BLOCKS",
    "CNN_FAMILY",
    "FOLDS",
    "INPUT_MODES",
    "IdentityError",
    "MATCHED_EXTENSION_CONDITIONS",
    "MODEL_FAMILIES",
    "NATURAL_CONDITIONS",
    "RunIdentity",
    "SECOND_FAMILY",
    "SEEDS",
    "SUITE_NAMESPACE",
    "SelectorDefinition",
    "assert_unique_identities",
    "expected_selector_definitions",
    "planned_extension_identities",
    "source_only_minimal72_identity_tuples",
]
