"""Streaming, W-pooled segmentation and compact event/component summaries.

The primary endpoint needs only a 3x3 confusion matrix per W. Several
pre-specified secondary endpoints do not: frame PR-AUC needs a continuous
score and object endpoints need connected-component geometry. This module
captures compact JSON-ready summaries during the first terminal evaluation.
It never stores logits or dense prediction masks.

Production callers choose one pre-approved 4/8 connectivity and stream its
summaries directly to gzip, bounding memory by the score/label triples needed
for W-level AP. The old 8-connectivity/10 px mechanics are a candidate, not a
decision in the currently bound V2 endpoint asset.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

try:
    from scipy import ndimage
    from scipy.optimize import linear_sum_assignment
except ImportError as error:  # pragma: no cover - fail closed in production
    raise RuntimeError("scipy is required for connected-component summaries") from error


CLASS_NAMES: tuple[str, ...] = ("background", "normal", "abnormal")
SUPPORTED_COMPONENT_CONNECTIVITIES: tuple[int, ...] = (4, 8)


def _safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator / denominator) if denominator else None


def average_precision(labels: Sequence[bool], scores: Sequence[float]) -> float | None:
    """Non-interpolated binary average precision with deterministic tie blocks."""

    label_array = np.asarray(labels, dtype=np.bool_)
    score_array = np.asarray(scores, dtype=np.float64)
    if label_array.ndim != 1 or score_array.ndim != 1 or label_array.shape != score_array.shape:
        raise ValueError("labels and scores must be matching one-dimensional arrays")
    if not np.isfinite(score_array).all():
        raise FloatingPointError("frame scores contain NaN or Inf")
    positives = int(label_array.sum())
    if positives == 0:
        return None
    order = np.argsort(-score_array, kind="mergesort")
    sorted_labels = label_array[order]
    sorted_scores = score_array[order]
    cumulative_tp = np.cumsum(sorted_labels, dtype=np.int64)
    cumulative_fp = np.cumsum(~sorted_labels, dtype=np.int64)
    block_ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    tp = cumulative_tp[block_ends].astype(np.float64)
    fp = cumulative_fp[block_ends].astype(np.float64)
    recall = tp / positives
    precision = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _components(binary: np.ndarray, connectivity: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if connectivity not in SUPPORTED_COMPONENT_CONNECTIVITIES:
        raise ValueError("component connectivity must be 4 or 8")
    if binary.ndim != 2 or binary.dtype != np.bool_:
        raise ValueError("component input must be a two-dimensional bool array")
    structure = (
        np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        if connectivity == 4
        else np.ones((3, 3), dtype=np.uint8)
    )
    labels, count = ndimage.label(binary, structure=structure)
    labels = np.asarray(labels, dtype=np.int32)
    if count == 0:
        return labels, []
    y_coordinates, x_coordinates = np.nonzero(labels)
    identifiers = labels[y_coordinates, x_coordinates]
    area = np.bincount(identifiers, minlength=count + 1)[1:]
    y_sum = np.bincount(
        identifiers, weights=y_coordinates.astype(np.float64), minlength=count + 1
    )[1:]
    x_sum = np.bincount(
        identifiers, weights=x_coordinates.astype(np.float64), minlength=count + 1
    )[1:]
    output = [
        {
            "id": index + 1,
            "area_pixels": int(area[index]),
            "centroid_y_pixels": float(y_sum[index] / area[index]),
            "centroid_x_pixels": float(x_sum[index] / area[index]),
        }
        for index in range(count)
    ]
    return labels, output


def _component_frame_summary(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    pair_key: str,
    work_id: str,
    ignore_index: int,
    connectivity: int,
) -> dict[str, Any]:
    valid = target != ignore_index
    reference_labels, reference = _components(valid & (target == 2), connectivity)
    prediction_labels, predicted = _components(valid & (prediction == 2), connectivity)
    joint = (reference_labels > 0) & (prediction_labels > 0)
    intersections: list[dict[str, int]] = []
    if joint.any():
        stride = len(predicted) + 1
        encoded = (
            reference_labels[joint].astype(np.int64) * stride
            + prediction_labels[joint].astype(np.int64)
        )
        codes, counts = np.unique(encoded, return_counts=True)
        intersections = [
            {
                "reference_id": int(code // stride),
                "prediction_id": int(code % stride),
                "pixels": int(count),
            }
            for code, count in zip(codes, counts)
        ]
    return {
        "pair_key": pair_key,
        "work_id": work_id,
        "height": int(target.shape[0]),
        "width": int(target.shape[1]),
        "connectivity": connectivity,
        "reference_components": reference,
        "predicted_components": predicted,
        "intersections": intersections,
    }


def _centroid_reference_matches(
    summary: Mapping[str, Any], tolerance_pixels: float
) -> set[int]:
    reference = list(summary["reference_components"])
    predicted = list(summary["predicted_components"])
    if not reference or not predicted:
        return set()
    distances = np.asarray(
        [
            [
                np.hypot(
                    float(first["centroid_y_pixels"])
                    - float(second["centroid_y_pixels"]),
                    float(first["centroid_x_pixels"])
                    - float(second["centroid_x_pixels"]),
                )
                for second in predicted
            ]
            for first in reference
        ],
        dtype=np.float64,
    )
    reference_indices, prediction_indices = linear_sum_assignment(distances)
    return {
        int(reference_index)
        for reference_index, prediction_index in zip(
            reference_indices, prediction_indices
        )
        if distances[reference_index, prediction_index] <= tolerance_pixels
    }


def _fixed_component_counts(
    summary: Mapping[str, Any],
    *,
    primary_tolerance_pixels: float,
    sensitivity_tolerances_pixels: Sequence[float],
    size_strata: Sequence[tuple[str, int, int | None]],
) -> dict[str, Any]:
    tolerances = tuple(
        sorted(
            {
                float(primary_tolerance_pixels),
                *(float(value) for value in sensitivity_tolerances_pixels),
            }
        )
    )
    matches = {
        format(tolerance, ".12g"): _centroid_reference_matches(summary, tolerance)
        for tolerance in tolerances
    }
    overlap_reference_ids = {
        int(edge["reference_id"]) for edge in summary["intersections"]
    }
    strata: list[dict[str, Any]] = []
    for name, lower, upper in size_strata:
        indices = {
            index
            for index, component in enumerate(summary["reference_components"])
            if int(component["area_pixels"]) >= lower
            and (upper is None or int(component["area_pixels"]) <= upper)
        }
        strata.append(
            {
                "name": name,
                "reference_count": len(indices),
                "overlap_recalled_count": sum(
                    1 for index in indices if index + 1 in overlap_reference_ids
                ),
            }
        )
    return {
        "summary_schema": "fixed_endpoint_component_counts_v1",
        "pair_key": summary["pair_key"],
        "work_id": summary["work_id"],
        "connectivity": summary["connectivity"],
        "reference_count": len(summary["reference_components"]),
        "prediction_count": len(summary["predicted_components"]),
        "overlap_recalled_count": len(overlap_reference_ids),
        "centroid_matched_count_by_tolerance_px": {
            key: len(value) for key, value in matches.items()
        },
        "primary_tolerance_px": float(primary_tolerance_pixels),
        "size_strata_overlap_recall": strata,
    }


class WorkGroupConfusion:
    """Accumulate primary confusion plus non-reconstructible summaries per W."""

    def __init__(
        self,
        *,
        ignore_index: int = 255,
        component_connectivity: int = 8,
        frame_event_threshold: float | None = None,
        retain_compact_summaries: bool = True,
        frame_summary_sink: Callable[[Mapping[str, Any]], None] | None = None,
        component_summary_sink: Callable[[Mapping[str, Any]], None] | None = None,
        primary_centroid_tolerance_pixels: float | None = None,
        centroid_sensitivity_tolerances_pixels: Sequence[float] = (),
        size_strata: Sequence[tuple[str, int, int | None]] = (),
    ) -> None:
        self.ignore_index = ignore_index
        if component_connectivity not in SUPPORTED_COMPONENT_CONNECTIVITIES:
            raise ValueError("component connectivity must be 4 or 8")
        self.component_connectivity = component_connectivity
        if frame_event_threshold is not None and (
            not np.isfinite(frame_event_threshold) or not 0.0 <= frame_event_threshold <= 1.0
        ):
            raise ValueError("frame event threshold must be null or finite in [0,1]")
        self.frame_event_threshold = frame_event_threshold
        self.retain_compact_summaries = retain_compact_summaries
        self.frame_summary_sink = frame_summary_sink
        self.component_summary_sink = component_summary_sink
        self.primary_centroid_tolerance_pixels = primary_centroid_tolerance_pixels
        self.centroid_sensitivity_tolerances_pixels = tuple(
            float(value) for value in centroid_sensitivity_tolerances_pixels
        )
        self.size_strata = tuple(size_strata)
        if not retain_compact_summaries and (
            frame_summary_sink is None or component_summary_sink is None
        ):
            raise ValueError(
                "streaming mode requires both frame and component summary sinks"
            )
        if component_summary_sink is not None:
            if (
                primary_centroid_tolerance_pixels is None
                or not np.isfinite(primary_centroid_tolerance_pixels)
                or primary_centroid_tolerance_pixels <= 0
                or not self.size_strata
            ):
                raise ValueError("streamed component summaries require the approved fixed protocol")
        self.confusion: dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros((3, 3), dtype=np.int64)
        )
        self.frame_counts: dict[str, int] = defaultdict(int)
        self.frame_summaries: list[dict[str, Any]] = []
        self.component_summaries: list[dict[str, Any]] = []
        self._frame_events: dict[str, list[tuple[bool, bool, float]]] = defaultdict(list)
        self._component_totals: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "reference": 0,
                "prediction": 0,
                "overlap_recalled": 0,
                "connectivity": self.component_connectivity,
            }
        )
        self._pair_keys: set[str] = set()

    @staticmethod
    def _prediction_and_score_maps(
        predictions_or_logits: torch.Tensor | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(predictions_or_logits, torch.Tensor):
            source = predictions_or_logits.detach()
            if source.is_floating_point() and not torch.isfinite(source).all():
                raise FloatingPointError("non-finite predictions/logits")
            if source.ndim == 4:
                if source.shape[1] != 3 or not source.is_floating_point():
                    raise ValueError("logits must have exactly three floating channels")
                prediction_array = source.argmax(dim=1).cpu().numpy()
                score_array = torch.softmax(source.float(), dim=1)[:, 2].cpu().numpy()
            elif source.ndim == 3 and not source.is_floating_point():
                prediction_array = source.cpu().numpy()
                score_array = (prediction_array == 2).astype(np.float64)
            else:
                raise ValueError("predictions must be integer [N,H,W] or logits [N,3,H,W]")
        else:
            source_array = np.asarray(predictions_or_logits)
            if np.issubdtype(source_array.dtype, np.floating) and not np.isfinite(source_array).all():
                raise FloatingPointError("non-finite predictions/logits")
            if source_array.ndim == 4:
                if source_array.shape[1] != 3 or not np.issubdtype(source_array.dtype, np.floating):
                    raise ValueError("logits must have exactly three floating channels")
                prediction_array = source_array.argmax(axis=1)
                shifted = source_array.astype(np.float64) - source_array.max(axis=1, keepdims=True)
                probability = np.exp(shifted)
                probability /= probability.sum(axis=1, keepdims=True)
                score_array = probability[:, 2]
            elif source_array.ndim == 3 and np.issubdtype(source_array.dtype, np.integer):
                prediction_array = source_array
                score_array = (prediction_array == 2).astype(np.float64)
            else:
                raise ValueError("predictions must be integer [N,H,W] or logits [N,3,H,W]")
        return np.asarray(prediction_array), np.asarray(score_array, dtype=np.float64)

    def update(
        self,
        predictions_or_logits: torch.Tensor | np.ndarray,
        targets: torch.Tensor | np.ndarray,
        work_ids: Sequence[str],
        pair_keys: Sequence[str] | None = None,
    ) -> None:
        prediction_array, score_array = self._prediction_and_score_maps(predictions_or_logits)
        if isinstance(targets, torch.Tensor):
            if targets.is_floating_point() or targets.is_complex() or targets.dtype == torch.bool:
                raise ValueError("targets must use an integer class-index dtype")
            target_array = targets.detach().cpu().numpy()
        else:
            target_array = np.asarray(targets)
            if not np.issubdtype(target_array.dtype, np.integer):
                raise ValueError("targets must use an integer class-index dtype")
        if prediction_array.ndim != 3 or target_array.ndim != 3 or prediction_array.shape != target_array.shape:
            raise ValueError("expected matching prediction and target shapes [N,H,W]")
        if len(work_ids) != prediction_array.shape[0]:
            raise ValueError("work_ids length does not match batch size")
        if score_array.shape != prediction_array.shape or not np.isfinite(score_array).all():
            raise FloatingPointError("invalid frame abnormal scores")
        if not np.isin(prediction_array, [0, 1, 2]).all():
            raise ValueError("predictions must contain only class indices 0, 1, 2")
        if not np.isin(target_array, [0, 1, 2, self.ignore_index]).all():
            raise ValueError("targets contain values outside 0, 1, 2, ignore")
        if pair_keys is None:
            pair_keys = tuple(
                f"{work_id}__in_memory_{len(self._pair_keys) + index:08d}"
                for index, work_id in enumerate(work_ids)
            )
        if len(pair_keys) != prediction_array.shape[0]:
            raise ValueError("pair_keys length does not match batch size")

        for prediction, target, raw_work_id, raw_pair_key, abnormal_score_map in zip(
            prediction_array, target_array, work_ids, pair_keys, score_array
        ):
            if not isinstance(raw_work_id, str) or not raw_work_id:
                raise ValueError("every work_id must be a non-empty string")
            if not isinstance(raw_pair_key, str) or not raw_pair_key:
                raise ValueError("every pair_key must be a non-empty string")
            if raw_pair_key in self._pair_keys:
                raise ValueError(f"duplicate evaluation pair_key: {raw_pair_key}")
            self._pair_keys.add(raw_pair_key)
            valid = target != self.ignore_index
            if not valid.any():
                raise ValueError(f"all pixels are ignored for work group {raw_work_id}")
            abnormal_score = float(np.max(abnormal_score_map[valid]))
            encoded = target[valid].astype(np.int64) * 3
            encoded += prediction[valid].astype(np.int64)
            frame_confusion = np.bincount(encoded, minlength=9).reshape(3, 3)
            self.confusion[raw_work_id] += frame_confusion
            self.frame_counts[raw_work_id] += 1
            reference_pixels = int(np.count_nonzero(valid & (target == 2)))
            predicted_pixels = int(np.count_nonzero(valid & (prediction == 2)))
            frame_row = {
                "pair_key": raw_pair_key,
                "work_id": raw_work_id,
                "valid_pixels": int(valid.sum()),
                "reference_abnormal_pixels": reference_pixels,
                "predicted_abnormal_pixels": predicted_pixels,
                "reference_abnormal_frame": reference_pixels > 0,
                "predicted_abnormal_frame": predicted_pixels > 0,
                "abnormal_score": abnormal_score,
                "confusion_flat": frame_confusion.ravel().astype(int).tolist(),
            }
            self._frame_events[raw_work_id].append(
                (reference_pixels > 0, predicted_pixels > 0, abnormal_score)
            )
            if self.retain_compact_summaries:
                self.frame_summaries.append(frame_row)
            if self.frame_summary_sink is not None:
                self.frame_summary_sink(frame_row)

            component_row = _component_frame_summary(
                prediction,
                target,
                pair_key=raw_pair_key,
                work_id=raw_work_id,
                ignore_index=self.ignore_index,
                connectivity=self.component_connectivity,
            )
            reference_ids = {
                int(edge["reference_id"]) for edge in component_row["intersections"]
            }
            totals = self._component_totals[raw_work_id]
            totals["reference"] += len(component_row["reference_components"])
            totals["prediction"] += len(component_row["predicted_components"])
            totals["overlap_recalled"] += len(reference_ids)
            if self.retain_compact_summaries:
                self.component_summaries.append(component_row)
            if self.component_summary_sink is not None:
                self.component_summary_sink(
                    _fixed_component_counts(
                        component_row,
                        primary_tolerance_pixels=float(
                            self.primary_centroid_tolerance_pixels
                        ),
                        sensitivity_tolerances_pixels=self.centroid_sensitivity_tolerances_pixels,
                        size_strata=self.size_strata,
                    )
                )

    @staticmethod
    def _work_metrics(
        work_id: str,
        confusion: np.ndarray,
        frames: Sequence[tuple[bool, bool, float]],
        component_totals: Mapping[str, int],
        frame_event_threshold: float | None,
    ) -> dict[str, Any]:
        frame_count = len(frames)
        valid_pixels = int(confusion.sum())
        row: dict[str, Any] = {
            "work_id": work_id,
            "frame_count": frame_count,
            "valid_pixels": valid_pixels,
            "confusion": confusion.tolist(),
        }
        class_ious: list[float | None] = []
        for class_index, class_name in enumerate(CLASS_NAMES):
            true_positive = int(confusion[class_index, class_index])
            false_negative = int(confusion[class_index, :].sum() - true_positive)
            false_positive = int(confusion[:, class_index].sum() - true_positive)
            ground_truth = true_positive + false_negative
            predicted = true_positive + false_positive
            iou = _safe_ratio(true_positive, true_positive + false_positive + false_negative)
            dice = _safe_ratio(2 * true_positive, 2 * true_positive + false_positive + false_negative)
            row[f"{class_name}_tp"] = true_positive
            row[f"{class_name}_fp"] = false_positive
            row[f"{class_name}_fn"] = false_negative
            row[f"{class_name}_gt_pixels"] = ground_truth
            row[f"{class_name}_predicted_pixels"] = predicted
            row[f"{class_name}_iou"] = iou
            row[f"{class_name}_dice"] = dice
            class_ious.append(iou)
        foreground = [value for value in class_ious[1:] if value is not None]
        all_defined = [value for value in class_ious if value is not None]
        row["spatter_mIoU"] = float(np.mean(foreground)) if foreground else None
        row["three_class_mIoU"] = float(np.mean(all_defined)) if all_defined else None
        row["abnormal_reference_positive"] = row["abnormal_gt_pixels"] > 0

        reference_events = np.asarray([item[0] for item in frames], dtype=np.bool_)
        scores = [item[2] for item in frames]
        predicted_events = (
            np.asarray([item[1] for item in frames], dtype=np.bool_)
            if frame_event_threshold is None
            else np.asarray(scores, dtype=np.float64) >= frame_event_threshold
        )
        frame_tp = int(np.count_nonzero(reference_events & predicted_events))
        frame_fp = int(np.count_nonzero(~reference_events & predicted_events))
        frame_fn = int(np.count_nonzero(reference_events & ~predicted_events))
        row.update(
            {
                "reference_abnormal_frames": int(reference_events.sum()),
                "predicted_abnormal_frames": int(predicted_events.sum()),
                "abnormal_frame_tp": frame_tp,
                "abnormal_frame_fp": frame_fp,
                "abnormal_frame_fn": frame_fn,
                "abnormal_frame_recall": _safe_ratio(frame_tp, frame_tp + frame_fn),
                "abnormal_frame_precision": _safe_ratio(frame_tp, frame_tp + frame_fp),
                "abnormal_frame_pr_auc": average_precision(reference_events, scores),
                "false_positive_frames": frame_fp,
                "missed_abnormal_frames": frame_fn,
                "frame_event_threshold": frame_event_threshold,
                "frame_event_decision": (
                    "pixel_argmax_any_abnormal"
                    if frame_event_threshold is None
                    else "validation_fitted_score_threshold"
                ),
            }
        )
        row["abnormal_false_positive_pixels_per_million_valid"] = (
            1_000_000.0 * row["abnormal_predicted_pixels"] / valid_pixels
            if not row["abnormal_reference_positive"] and valid_pixels
            else None
        )
        row["abnormal_false_positive_frames_per_1000"] = (
            1000.0 * row["predicted_abnormal_frames"] / frame_count
            if not row["abnormal_reference_positive"] and frame_count
            else None
        )

        reference_count = int(component_totals["reference"])
        prediction_count = int(component_totals["prediction"])
        recalled_count = int(component_totals["overlap_recalled"])
        connectivity = int(component_totals["connectivity"])
        prefix = f"component_connectivity_{connectivity}"
        row[f"{prefix}_reference_count"] = reference_count
        row[f"{prefix}_prediction_count"] = prediction_count
        row[f"{prefix}_overlap_recalled_count"] = recalled_count
        row[f"{prefix}_overlap_recall"] = _safe_ratio(recalled_count, reference_count)
        row[f"{prefix}_false_positive_components_per_1000_frames"] = (
            1000.0 * prediction_count / frame_count
            if not row["abnormal_reference_positive"] and frame_count
            else None
        )
        return row

    def compute(self) -> dict[str, Any]:
        if not self.confusion:
            raise ValueError("no metric observations have been accumulated")
        per_work = [
            self._work_metrics(
                work_id,
                self.confusion[work_id],
                self._frame_events[work_id],
                self._component_totals[work_id],
                self.frame_event_threshold,
            )
            for work_id in sorted(self.confusion)
        ]
        reference_positive = [row for row in per_work if row["abnormal_reference_positive"]]
        zero_positive = [row for row in per_work if not row["abnormal_reference_positive"]]
        if not reference_positive:
            raise ValueError("no reference-abnormal-positive W group; primary endpoint is undefined")

        def mean_defined(field: str, rows: Sequence[Mapping[str, Any]]) -> float | None:
            values = [float(row[field]) for row in rows if row.get(field) is not None]
            return float(np.mean(values)) if values else None

        summary: dict[str, Any] = {
            "work_group_count": len(per_work),
            "reference_abnormal_positive_work_count": len(reference_positive),
            "zero_reference_abnormal_work_count": len(zero_positive),
            "W_macro_pooled_abnormal_IoU": mean_defined("abnormal_iou", reference_positive),
            "W_macro_pooled_normal_IoU": mean_defined("normal_iou", per_work),
            "W_macro_spatter_mIoU": mean_defined("spatter_mIoU", per_work),
            "W_macro_three_class_mIoU": mean_defined("three_class_mIoU", per_work),
            "W_macro_pooled_abnormal_Dice": mean_defined("abnormal_dice", reference_positive),
            "W_macro_abnormal_frame_PR_AUC": mean_defined("abnormal_frame_pr_auc", reference_positive),
            "W_macro_abnormal_frame_recall": mean_defined("abnormal_frame_recall", reference_positive),
            "W_macro_abnormal_frame_precision": mean_defined("abnormal_frame_precision", reference_positive),
            "zero_positive_W_mean_false_positive_pixels_per_million": mean_defined(
                "abnormal_false_positive_pixels_per_million_valid", zero_positive
            ),
            "zero_positive_W_mean_false_positive_frames_per_1000": mean_defined(
                "abnormal_false_positive_frames_per_1000", zero_positive
            ),
        }
        prefix = f"component_connectivity_{self.component_connectivity}"
        summary[f"W_macro_{prefix}_overlap_recall"] = mean_defined(
            f"{prefix}_overlap_recall", reference_positive
        )
        summary[f"zero_positive_W_mean_{prefix}_false_positive_components_per_1000_frames"] = mean_defined(
            f"{prefix}_false_positive_components_per_1000_frames", zero_positive
        )
        return {
            "summary": summary,
            "per_work": per_work,
            "non_reconstructible_summary_contract": {
                "schema_version": "1.0",
                "frame_score": "max_pixel_softmax_probability_for_class_2_abnormal",
                "hard_frame_event": "any_valid_pixel_argmax_class_2",
                "component_connectivity": self.component_connectivity,
                "component_overlap_recall": "reference_component_has_at_least_one_predicted_overlap_pixel",
                "endpoint_mechanics": "bound_by_approved_common_evaluation_block",
                "dense_logits_or_masks_stored": False,
            },
        }

    def compact_summaries(self) -> dict[str, Sequence[Mapping[str, Any]]]:
        """Return sufficient non-dense summaries for all pre-specified endpoints."""

        return {
            "per_frame": tuple(self.frame_summaries),
            "per_component_frame": tuple(self.component_summaries),
        }

    def state_dict(self) -> dict[str, Any]:
        """JSON-ready raw primary state retained in every run."""

        return {
            "ignore_index": self.ignore_index,
            "confusion_by_work": {
                work_id: self.confusion[work_id].tolist() for work_id in sorted(self.confusion)
            },
            "frame_counts_by_work": {
                work_id: self.frame_counts[work_id] for work_id in sorted(self.frame_counts)
            },
            "pair_key_count": len(self._pair_keys),
            "component_connectivity": self.component_connectivity,
            "compact_summaries_retained_in_memory": self.retain_compact_summaries,
            "frame_event_threshold": self.frame_event_threshold,
        }


WorkGroupSegmentationMetrics = WorkGroupConfusion
