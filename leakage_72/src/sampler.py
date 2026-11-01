"""Frozen fixed-update sampler semantics for the 72-run suite.

For P1T, the authoritative A2 YAML freezes a five-item epoch seed tuple::

    (contract_id, fold, replicate, model_seed, epoch)

The leakage condition is intentionally absent.  C3 pools are laid out as the same
canonical common-base prefix followed by condition-specific exposure slots, so one
shared permutation makes every common-base index refer to the same frame across the
three conditions.  Only exposure-slot contents differ.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterator, Mapping

import numpy as np

from .constants import MODEL_SEED_SCHEDULE, SEED_TO_POOL_REPLICATE


SEED_INPUTS: tuple[str, ...] = (
    "contract_id",
    "fold",
    "replicate",
    "model_seed",
    "epoch",
)
SEED_BITS = 64
PERMUTATION_ALGORITHM = "numpy.random.Generator(PCG64).permutation"


class SamplerContractError(ValueError):
    """A sampler input would change the frozen stochastic design."""


def _non_negative_int(name: str, value: object) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise SamplerContractError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if result < 0:
        raise SamplerContractError(f"{name} must be non-negative, got {result}")
    return result


def _canonical_schedule(
    schedule: Mapping[int, int] | tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    items = tuple(schedule.items()) if isinstance(schedule, Mapping) else tuple(schedule)
    checked = tuple(
        sorted(
            (
                _non_negative_int("replicate", replicate),
                _non_negative_int("model_seed", seed),
            )
            for replicate, seed in items
        )
    )
    if checked != MODEL_SEED_SCHEDULE:
        raise SamplerContractError(
            "model-seed schedule must be exactly 0->17, 1->29, 2->41"
        )
    return checked


def _schedule_sha256(schedule: tuple[tuple[int, int], ...]) -> str:
    payload = "|".join(f"{replicate}:{seed}" for replicate, seed in schedule)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def derive_epoch_seed(
    contract_id: str,
    fold: int,
    replicate: int,
    model_seed: int,
    epoch: int,
) -> int:
    """Derive the A2 full-width 64-bit seed without Python ``hash`` or truncation."""

    if not isinstance(contract_id, str) or not contract_id:
        raise SamplerContractError("contract_id must be a non-empty string")
    values = (
        contract_id,
        str(_non_negative_int("fold", fold)),
        str(_non_negative_int("replicate", replicate)),
        str(_non_negative_int("model_seed", model_seed)),
        str(_non_negative_int("epoch", epoch)),
    )
    digest = hashlib.sha256("|".join(values).encode("utf-8")).digest()
    return int.from_bytes(digest[: SEED_BITS // 8], "big")


@dataclass(frozen=True, slots=True)
class SamplerBinding:
    contract_id: str
    fold: int
    replicate: int
    model_seed: int
    schedule: tuple[tuple[int, int], ...] = MODEL_SEED_SCHEDULE

    def __post_init__(self) -> None:
        if not isinstance(self.contract_id, str) or not self.contract_id:
            raise SamplerContractError("contract_id must be a non-empty string")
        fold = _non_negative_int("fold", self.fold)
        replicate = _non_negative_int("replicate", self.replicate)
        model_seed = _non_negative_int("model_seed", self.model_seed)
        schedule = _canonical_schedule(self.schedule)
        if fold not in range(4):
            raise SamplerContractError("fold must be in 0..3")
        if dict(schedule).get(replicate) != model_seed:
            raise SamplerContractError(
                f"replicate {replicate} is not bound to model seed {model_seed}"
            )

    @classmethod
    def for_seed(cls, contract_id: str, fold: int, model_seed: int) -> "SamplerBinding":
        if type(model_seed) is not int or model_seed not in SEED_TO_POOL_REPLICATE:
            raise SamplerContractError("model_seed must be one of 17, 29, 41")
        return cls(
            contract_id=contract_id,
            fold=fold,
            replicate=SEED_TO_POOL_REPLICATE[model_seed],
            model_seed=model_seed,
        )

    def seed_for_epoch(self, epoch: int) -> int:
        return derive_epoch_seed(
            self.contract_id,
            self.fold,
            self.replicate,
            self.model_seed,
            epoch,
        )

    def provenance(self) -> dict[str, object]:
        return {
            "contract_id": self.contract_id,
            "seed_inputs": list(SEED_INPUTS),
            "condition_in_seed": False,
            "derivation": "sha256 ordered five-item tuple, first 64 bits unsigned big-endian",
            "python_hash_used": False,
            "fold": self.fold,
            "replicate": self.replicate,
            "model_seed": self.model_seed,
            "model_seed_schedule": {str(key): value for key, value in self.schedule},
            "model_seed_schedule_sha256": _schedule_sha256(self.schedule),
        }


class EpochBatchSampler:
    """One full A2 epoch, optionally cut at the terminal update budget."""

    def __init__(
        self,
        *,
        pool_size: int,
        batch_size: int,
        epoch: int,
        binding: SamplerBinding,
        maximum_batches: int | None = None,
    ) -> None:
        self.pool_size = _non_negative_int("pool_size", pool_size)
        self.batch_size = _non_negative_int("batch_size", batch_size)
        self.epoch = _non_negative_int("epoch", epoch)
        if self.pool_size == 0 or self.batch_size == 0:
            raise SamplerContractError("pool_size and batch_size must be positive")
        if self.batch_size > self.pool_size:
            raise SamplerContractError("training support is smaller than one full batch")
        if type(binding) is not SamplerBinding:
            raise SamplerContractError("binding must be an exact SamplerBinding")
        self.binding = binding
        available = self.pool_size // self.batch_size
        requested = available if maximum_batches is None else _non_negative_int(
            "maximum_batches", maximum_batches
        )
        if requested <= 0 or requested > available:
            raise SamplerContractError("maximum_batches is outside the full-batch epoch")
        self._batch_count = requested

    @property
    def seed(self) -> int:
        return self.binding.seed_for_epoch(self.epoch)

    def __iter__(self) -> Iterator[list[int]]:
        order = np.random.default_rng(self.seed).permutation(self.pool_size)
        usable = self._batch_count * self.batch_size
        for start in range(0, usable, self.batch_size):
            yield [int(index) for index in order[start : start + self.batch_size]]

    def __len__(self) -> int:
        return self._batch_count


@dataclass(frozen=True, slots=True)
class FixedUpdateSampler:
    pool_size: int
    batch_size: int
    total_updates: int
    binding: SamplerBinding

    def __post_init__(self) -> None:
        pool_size = _non_negative_int("pool_size", self.pool_size)
        batch_size = _non_negative_int("batch_size", self.batch_size)
        updates = _non_negative_int("total_updates", self.total_updates)
        if pool_size == 0 or batch_size == 0 or updates == 0:
            raise SamplerContractError(
                "pool_size, batch_size, and total_updates must all be positive"
            )
        if batch_size > pool_size:
            raise SamplerContractError("training support is smaller than one full batch")
        if type(self.binding) is not SamplerBinding:
            raise SamplerContractError("binding must be an exact SamplerBinding")

    @property
    def batches_per_epoch(self) -> int:
        return self.pool_size // self.batch_size

    def epoch(self, epoch: int, remaining_updates: int) -> EpochBatchSampler:
        remaining = _non_negative_int("remaining_updates", remaining_updates)
        if remaining <= 0:
            raise SamplerContractError("remaining_updates must be positive")
        return EpochBatchSampler(
            pool_size=self.pool_size,
            batch_size=self.batch_size,
            epoch=epoch,
            binding=self.binding,
            maximum_batches=min(self.batches_per_epoch, remaining),
        )

    def provenance(self) -> dict[str, object]:
        epochs_touched = -(-self.total_updates // self.batches_per_epoch)
        return {
            "schema_version": "1.0",
            "scheme": "uniform_without_replacement_within_epoch",
            "reshuffle_between_epochs": True,
            "permutation_algorithm": PERMUTATION_ALGORITHM,
            "seed_binding": self.binding.provenance(),
            "pool_size": self.pool_size,
            "batch_size": self.batch_size,
            "drop_last": True,
            "partial_batches": False,
            "batches_per_epoch": self.batches_per_epoch,
            "optimizer_updates": self.total_updates,
            "processed_samples": self.total_updates * self.batch_size,
            "epochs_touched": epochs_touched,
            "world_size": 1,
        }


__all__ = [
    "EpochBatchSampler",
    "FixedUpdateSampler",
    "PERMUTATION_ALGORITHM",
    "SEED_BITS",
    "SEED_INPUTS",
    "SamplerBinding",
    "SamplerContractError",
    "derive_epoch_seed",
]
