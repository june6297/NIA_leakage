"""Strict loader for the one shared 72-run scientific recipe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .constants import (
    A2_P1T_SAMPLER_CONTRACT_ID,
    CORRECTED_SAMPLER_CONTRACT_ID,
)


class CommonConfigError(ValueError):
    pass


REQUIRED_TOP_LEVEL = {
    "schema_version",
    "optimizer_updates",
    "budget_freeze_source",
    "data",
    "model",
    "training",
    "loss",
    "checkpoint",
    "validation",
    "evaluation",
}

FROZEN_HOLM_HYPOTHESES = (
    "corrected:rgb_meta5_minus_rgb:abnormal_iou",
    "corrected:rgb_global_ir_minus_rgb:abnormal_iou",
)
ALLOWED_HOLM_HYPOTHESES = frozenset(FROZEN_HOLM_HYPOTHESES)
FROZEN_UNDEFINED_ENDPOINTS = {
    "eligibility_basis": "reference_support_only_never_prediction_or_score",
    "positive_W_precision_zero_denominator": "set_to_0",
    "class_macro_empty_reference_class": "exclude_class_from_within_W_macro",
    "size_stratum_zero_reference": "report_null_and_omit_W_with_explicit_reason",
    "zero_positive_burden_support": "reference_zero_W_only",
    "seed_rule": "include_W_only_if_endpoint_defined_for_all_three_seeds",
    "paired_support_rule": "require_identical_defined_W_support_no_intersection",
    "omission_rule": "only_mathematically_undefined_values_report_every_omission",
    "insufficient_cluster_rule": "mark_sensitivity_UNAVAILABLE_do_not_abort_family",
}


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise CommonConfigError(f"{name} must be a mapping")
    return value


@dataclass(frozen=True)
class CommonConfig:
    path: Path
    raw: dict[str, Any]

    @property
    def optimizer_updates(self) -> int | None:
        value = self.raw["optimizer_updates"]
        return value if type(value) is int else None

    @property
    def data(self) -> Mapping[str, Any]:
        return self.raw["data"]

    @property
    def model(self) -> Mapping[str, Any]:
        return self.raw["model"]

    @property
    def training(self) -> Mapping[str, Any]:
        return self.raw["training"]

    @property
    def loss(self) -> Mapping[str, Any]:
        return self.raw["loss"]

    @property
    def evaluation(self) -> Mapping[str, Any]:
        return self.raw["evaluation"]

    def require_frozen_budget(self) -> int:
        value = self.raw["optimizer_updates"]
        if value is None:
            raise CommonConfigError(
                "optimizer update budget is pending development_6 review; "
                "set leakage_72/configs/common.yaml:optimizer_updates once"
            )
        if type(value) is not int or value <= 0:
            raise CommonConfigError("optimizer_updates must be one positive integer")
        horizon = self.raw["training"].get("scheduler_horizon_updates")
        if type(horizon) is not int or horizon <= 0:
            raise CommonConfigError(
                "training.scheduler_horizon_updates must be one positive frozen integer"
            )
        return value

    def require_frozen_evaluation_contract(self) -> Mapping[str, Any]:
        evaluation = self.raw["evaluation"]
        if evaluation.get("decision_status") != "FROZEN":
            raise CommonConfigError(
                "endpoint mechanics are pending user approval; Gate G requires "
                "evaluation.decision_status=FROZEN"
            )
        family = evaluation["statistics"].get("secondary_holm_family")
        if not isinstance(family, list) or tuple(family) != FROZEN_HOLM_HYPOTHESES:
            raise CommonConfigError("frozen endpoint contract has the wrong Holm family")
        return evaluation


def load_common_config(path: Path) -> CommonConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise CommonConfigError(f"cannot read shared config: {path}") from error
    if type(raw) is not dict or set(raw) != REQUIRED_TOP_LEVEL:
        raise CommonConfigError(
            f"common config keys must be exactly {sorted(REQUIRED_TOP_LEVEL)}"
        )
    if raw["schema_version"] != "1.0":
        raise CommonConfigError("common schema_version must be '1.0'")
    if raw["budget_freeze_source"] != "development_6_learning_curve_review":
        raise CommonConfigError("budget_freeze_source must remain development_6 review")
    for section in ("data", "model", "training", "loss", "checkpoint", "validation", "evaluation"):
        _mapping(raw[section], section)
    data = raw["data"]
    if data.get("width") != 640 or data.get("height") != 480:
        raise CommonConfigError("training/evaluation geometry is frozen to 640x480")
    if data.get("mask_interpolation") != "nearest":
        raise CommonConfigError("mask interpolation must be nearest")
    model = raw["model"]
    if model != {
        "name": "deeplabv3_resnet50",
        "backbone_initialization": "imagenet1k_v1_pinned_cache",
        "num_classes": 3,
        "auxiliary_head": False,
        "global_context_dimension": 128,
    }:
        raise CommonConfigError("model recipe drift")
    training = raw["training"]
    if training.get("batch_size") != 16:
        raise CommonConfigError("training batch_size is frozen to 16")
    if training.get("drop_last") is not True:
        raise CommonConfigError("drop_last must remain exactly true")
    if training.get("gradient_accumulation_steps") != 1:
        raise CommonConfigError("gradient accumulation is frozen to one")
    if training.get("precision") != "bfloat16":
        raise CommonConfigError("precision must be bfloat16")
    scheduler_horizon = training.get("scheduler_horizon_updates")
    if scheduler_horizon is not None and (
        type(scheduler_horizon) is not int or scheduler_horizon <= 0
    ):
        raise CommonConfigError(
            "scheduler_horizon_updates must be null or a positive integer"
        )
    if training.get("deterministic_algorithms") is not True:
        raise CommonConfigError("deterministic algorithms must remain enabled")
    if training.get("deterministic_algorithms_warn_only") is not True:
        raise CommonConfigError(
            "DeepLab CUDA requires the reviewed deterministic warn-only policy"
        )
    if training.get("sampler_namespace_leakage") != A2_P1T_SAMPLER_CONTRACT_ID:
        raise CommonConfigError("leakage sampler must use the frozen A2 contract id")
    if training.get("sampler_namespace_corrected") != CORRECTED_SAMPLER_CONTRACT_ID:
        raise CommonConfigError("corrected sampler namespace drift")
    loss = raw["loss"]
    if (
        loss.get("class_weight_policy") != "fixed_uniform"
        or loss.get("ignore_index") != 255
        or loss.get("class_weights") != [1.0, 1.0, 1.0]
    ):
        raise CommonConfigError("loss target/weights drift")
    checkpoint = raw["checkpoint"]
    if checkpoint.get("rule") != "fixed_update_terminal_checkpoint":
        raise CommonConfigError("only the fixed terminal checkpoint is allowed")
    if checkpoint.get("resume") is not False or checkpoint.get("warm_start") is not False:
        raise CommonConfigError("resume/warm-start are prohibited")
    if checkpoint.get("selection_metric") is not None or checkpoint.get("early_stopping") is not False:
        raise CommonConfigError("checkpoint selection and early stopping are prohibited")
    validation = raw["validation"]
    if validation.get("source") != "permanent_development_12w_paired":
        raise CommonConfigError("validation may use only the permanent-development monitor")
    if validation.get("timing") != "terminal_only" or validation.get("checkpoint_selection") is not False:
        raise CommonConfigError("validation is terminal-only and non-selecting")
    evaluation = raw["evaluation"]
    if evaluation.get("timing") != "terminal_checkpoint_only":
        raise CommonConfigError("outer evaluation may run only at the terminal checkpoint")
    expected_evaluation_keys = {
        "timing",
        "primary",
        "save_per_w_confusion",
        "decision_status",
        "component",
        "size_strata",
        "frame_event",
        "undefined_endpoints",
        "statistics",
        "efficiency",
    }
    if set(evaluation) != expected_evaluation_keys:
        raise CommonConfigError("evaluation endpoint-contract keys changed")
    if evaluation["decision_status"] not in ("PENDING_USER_APPROVAL", "FROZEN"):
        raise CommonConfigError("evaluation decision_status is invalid")
    component = _mapping(evaluation["component"], "evaluation.component")
    if set(component) != {
        "connectivity",
        "matching",
        "primary_tolerance_px",
        "tolerance_sensitivity_px",
        "overlap_matching_rule",
        "component_recall_rule",
        "zero_positive_burden",
    }:
        raise CommonConfigError("evaluation component mechanics changed")
    if component["connectivity"] not in (4, 8):
        raise CommonConfigError("component connectivity must be 4 or 8")
    if component["matching"] != "Hungarian_minimum_centroid_distance_then_filter_by_tolerance":
        raise CommonConfigError("unsupported component matching algorithm")
    if type(component["primary_tolerance_px"]) not in (int, float) or component["primary_tolerance_px"] <= 0:
        raise CommonConfigError("component primary tolerance must be positive")
    sensitivities = component["tolerance_sensitivity_px"]
    if not isinstance(sensitivities, list) or len(sensitivities) != 2 or any(
        type(value) not in (int, float) or value <= 0 for value in sensitivities
    ):
        raise CommonConfigError("component tolerance sensitivity must have two positive values")
    if component["component_recall_rule"] != "reference_component_has_any_valid_predicted_overlap":
        raise CommonConfigError("unsupported component recall rule")
    if component["overlap_matching_rule"] != "reference_component_has_at_least_one_predicted_overlap_pixel":
        raise CommonConfigError("unsupported component overlap rule")
    if component["zero_positive_burden"] != "predicted_components_per_1000_frames":
        raise CommonConfigError("unsupported zero-positive component burden")
    size_strata = _mapping(evaluation["size_strata"], "evaluation.size_strata")
    if size_strata != {
        "fit_partition": "none_result_independent_fixed_candidate",
        "source_measure": "raster_component_area_pixels_at_640x480",
        "bins_inclusive_pixels": [
            {"name": "tiny", "minimum": 1, "maximum": 4},
            {"name": "small", "minimum": 5, "maximum": 16},
            {"name": "medium", "minimum": 17, "maximum": 64},
            {"name": "large", "minimum": 65, "maximum": None},
        ],
    }:
        raise CommonConfigError("unsupported size-strata candidate")
    frame_event = _mapping(evaluation["frame_event"], "evaluation.frame_event")
    if frame_event != {
        "target": "valid_mask_contains_class_2",
        "score": "max_class_2_softmax_probability_over_valid_pixels",
        "threshold_fit_partition": "permanent_development_monitor_only",
        "threshold_rule": "maximize_W_balanced_F1",
        "threshold_balance": "inverse_frame_count_per_W_then_pooled_F1",
        "threshold_tie_breaker": "higher_threshold",
        "pr_auc_aggregation": "W_macro",
    }:
        raise CommonConfigError("unsupported frame-event candidate")
    undefined = _mapping(
        evaluation["undefined_endpoints"], "evaluation.undefined_endpoints"
    )
    if undefined != FROZEN_UNDEFINED_ENDPOINTS:
        raise CommonConfigError("undefined endpoint handling contract changed")
    statistics = _mapping(evaluation["statistics"], "evaluation.statistics")
    if set(statistics) != {
        "seed_first_within_W",
        "bootstrap_unit",
        "bootstrap_replicates",
        "bootstrap_seed",
        "bootstrap_resampling_order",
        "paired_analysis",
        "permutation_replicates",
        "permutation_seed",
        "design_cell_cluster_sensitivity",
        "design_cell_cluster_unit",
        "multiplicity_adjustment",
        "secondary_holm_family",
    }:
        raise CommonConfigError("evaluation statistics keys changed")
    if statistics["seed_first_within_W"] is not True or statistics["bootstrap_unit"] != "W":
        raise CommonConfigError("statistics must average seeds before W resampling")
    if statistics["bootstrap_replicates"] != 10_000 or statistics["bootstrap_seed"] != 20260804:
        raise CommonConfigError("W bootstrap contract changed")
    if statistics["bootstrap_resampling_order"] != "seed_mean_within_W_then_resample_W":
        raise CommonConfigError("W bootstrap aggregation order changed")
    if statistics["paired_analysis"] != "sign_and_sign_flip_permutation":
        raise CommonConfigError("paired analysis contract changed")
    if statistics["permutation_replicates"] != 100_000 or statistics["permutation_seed"] != 20260805:
        raise CommonConfigError("paired permutation contract changed")
    if statistics["design_cell_cluster_sensitivity"] is not True:
        raise CommonConfigError("design-cell sensitivity must remain enabled")
    if statistics["design_cell_cluster_unit"] != "design_cell":
        raise CommonConfigError("design-cell cluster unit changed")
    if statistics["multiplicity_adjustment"] != "Holm":
        raise CommonConfigError("multiplicity adjustment must be Holm")
    efficiency = _mapping(evaluation["efficiency"], "evaluation.efficiency")
    if efficiency != {
        "synthetic_input_only": True,
        "inference_batch_size": 1,
        "warmup_iterations": 100,
        "measured_iterations": 1000,
        "synchronize_each_iteration": True,
    }:
        raise CommonConfigError("efficiency measurement contract changed")
    if evaluation["decision_status"] == "PENDING_USER_APPROVAL":
        if statistics["secondary_holm_family"] is not None:
            raise CommonConfigError("pending endpoint contract cannot freeze a Holm family")
    else:
        family = statistics["secondary_holm_family"]
        if (
            not isinstance(family, list)
            or tuple(family) != FROZEN_HOLM_HYPOTHESES
        ):
            raise CommonConfigError(
                "frozen Holm family must be exactly the two pre-specified corrected abnormal-IoU hypotheses"
            )
    if raw["optimizer_updates"] is not None and (
        type(raw["optimizer_updates"]) is not int or raw["optimizer_updates"] <= 0
    ):
        raise CommonConfigError("optimizer_updates must be null or a positive integer")
    return CommonConfig(path=path.resolve(), raw=raw)
