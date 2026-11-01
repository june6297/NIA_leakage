"""Extension training adapter around the sealed minimal72 numerical engine.

The original 72-run package is never edited.  This adapter supplies an explicit
model family, protocol-specific sampler namespace, and the released-allocation P0
policy while preserving the tested fixed-update/fail-fast implementation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from leakage_72.src.io_utils import atomic_write_json
import leakage_72.src.training as sealed_training

from .common import CoreCommonConfig
from .models import build_model
from .split_contract import validate_training_split_contract


P0_FIXED_FRAME_THRESHOLD = 0.5


@dataclass(frozen=True)
class _SealedTrainingIdentity:
    """Compatibility view; the scientific identity remains the outer full tuple."""

    name: str
    seed: int
    fold: int
    family: str
    variant: str


def _sealed_identity_for(identity: Any) -> _SealedTrainingIdentity:
    """Map the full extension identity onto the sealed numerical-engine seam."""

    matched = identity.protocol == "p1t" and identity.pool == "matched"
    return _SealedTrainingIdentity(
        name=identity.name,
        seed=identity.seed,
        # P0 remains scientifically no-fold/all60. Zero is only a deterministic
        # coordinate required by the sealed sampler under its distinct namespace.
        fold=0 if identity.fold is None else identity.fold,
        # Only matched P1T has the fixed common-base/exposure-slot record layout.
        # Every other block uses the sealed ordered-support path.
        family="leakage" if matched else "corrected",
        variant=identity.condition if matched else identity.input_mode,
    )


def _fixed_p0_threshold(rows: Any) -> dict[str, Any]:
    # Consume no model-dependent statistic.  ``rows`` is accepted only to match the
    # sealed engine's function seam; it cannot influence the returned threshold.
    try:
        frame_count = len(rows)
    except TypeError:
        frame_count = None
    return {
        "threshold": P0_FIXED_FRAME_THRESHOLD,
        "objective": None,
        "objective_value": None,
        "comparison": "score_greater_than_or_equal_to_threshold",
        "tie_breaker": None,
        "fit_partition": "none_result_independent_fixed_threshold",
        "frame_count_observed_but_not_used": frame_count,
        "work_group_count": None,
        "candidate_count": 0,
        "thresholded_frame_endpoint_analysis_eligible": False,
        "official_VS_used": False,
    }


def _rewrite_p0_contracts(run_directory: Path) -> None:
    validation_path = run_directory / "validation" / "metrics.json"
    evaluation_path = run_directory / "evaluation" / "metrics.json"
    threshold_path = run_directory / "validation" / "frame_event_threshold.json"

    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    validation["contract"] = {
        "population": "development_12_W_RGB_primary_eligible_public_TS_only",
        "role": "training_overlap_monitor_not_independent_validation",
        "terminal_only": True,
        "checkpoint_selection": False,
        "included_in_p0_segmentation_estimate": False,
        "official_VS_used": False,
        "frame_threshold_selection": False,
    }
    atomic_write_json(validation_path, validation)

    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold.update(
        {
            "threshold": P0_FIXED_FRAME_THRESHOLD,
            "objective": None,
            "objective_value": None,
            "fit_partition": "none_result_independent_fixed_threshold",
            "thresholded_frame_endpoint_analysis_eligible": False,
            "official_VS_used": False,
        }
    )
    atomic_write_json(threshold_path, threshold)

    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    evaluation["contract"] = {
        "population": "released_public_VS_RGB_primary_eligible_all_60_W",
        "status": "non_confirmatory_descriptive",
        "terminal_checkpoint_only": True,
        "checkpoint_selection": False,
        "official_VS_checkpoint_or_threshold_selection": False,
        "statistical_unit": "W",
        "formal_endpoints": "segmentation_only",
        "frame_event_threshold": P0_FIXED_FRAME_THRESHOLD,
        "frame_event_threshold_rule": "fixed_result_independent",
        "thresholded_frame_endpoint_analysis_eligible": False,
        "p0_minus_p2_formal_contrast": False,
    }
    atomic_write_json(evaluation_path, evaluation)


def run_training(
    *,
    run_directory: Path,
    identity: Any,
    split: Any,
    common: CoreCommonConfig,
    lifecycle: Any,
    pre_run_provenance: Mapping[str, Any],
) -> list[str]:
    """Run one new-suite identity without changing the protected suite source."""

    validate_training_split_contract(split)
    bound_common = common.bind(identity) if common.sampler_namespace is None else common
    training_identity = _sealed_identity_for(identity)
    original_builder = sealed_training.build_model
    original_threshold_fit = sealed_training.fit_w_balanced_f1_threshold

    def selected_builder(
        input_mode: str,
        metadata_dim: int | None = None,
        pretrained: bool | str | Path = False,
    ) -> tuple[Any, dict[str, Any]]:
        return build_model(
            identity.model_family,
            input_mode,
            metadata_dim=metadata_dim,
            pretrained=pretrained,
        )

    sealed_training.build_model = selected_builder
    if identity.protocol == "p0":
        sealed_training.fit_w_balanced_f1_threshold = _fixed_p0_threshold
    try:
        produced = sealed_training.run_training(
            run_directory=run_directory,
            identity=training_identity,
            split=split,
            common=bound_common,
            lifecycle=lifecycle,
            pre_run_provenance=pre_run_provenance,
        )
    finally:
        sealed_training.build_model = original_builder
        sealed_training.fit_w_balanced_f1_threshold = original_threshold_fit

    if identity.protocol == "p0":
        _rewrite_p0_contracts(run_directory)
    return produced


__all__ = ["P0_FIXED_FRAME_THRESHOLD", "run_training"]
