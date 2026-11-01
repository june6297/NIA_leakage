"""Pre-specified W-level endpoint derivation and confirmatory statistics.

All public functions operate on saved scalar/component summaries. They do not
load images, checkpoints, or logits and therefore never require re-inference.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def _finite(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise FloatingPointError(f"{label} contains NaN or Inf")
    return result


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator / denominator) if denominator else None


def _hungarian_centroid_matching(
    reference: Sequence[Mapping[str, Any]],
    predicted: Sequence[Mapping[str, Any]],
    tolerance_pixels: float,
) -> set[int]:
    """Apply a caller-approved Hungarian minimum-distance contract."""

    if not math.isfinite(tolerance_pixels) or tolerance_pixels <= 0:
        raise ValueError("centroid tolerance must be positive finite pixels")
    if not reference or not predicted:
        return set()
    distances = np.asarray(
        [
            [
                math.hypot(
                    _finite(first["centroid_y_pixels"], "reference centroid")
                    - _finite(second["centroid_y_pixels"], "predicted centroid"),
                    _finite(first["centroid_x_pixels"], "reference centroid")
                    - _finite(second["centroid_x_pixels"], "predicted centroid"),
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


def derive_component_endpoints(
    rows: Sequence[Mapping[str, Any]],
    *,
    connectivity: int,
    centroid_tolerance_pixels: float,
    size_strata: Sequence[tuple[str, int, int | None]],
) -> dict[str, Any]:
    """Derive component recall/F1/size recall from compact frame summaries.

    Size bounds are inclusive pixel counts and must form a contiguous partition
    from one pixel to an open terminal upper bound.
    """

    if connectivity not in (4, 8):
        raise ValueError("component connectivity must be 4 or 8")
    if not rows:
        raise ValueError("component summaries cannot be empty")
    expected_lower = 1
    names: set[str] = set()
    for index, (name, lower, upper) in enumerate(size_strata):
        if not name or name in names:
            raise ValueError("size stratum names must be unique and non-empty")
        names.add(name)
        if lower != expected_lower or lower <= 0:
            raise ValueError("size strata must be contiguous")
        if upper is None:
            if index != len(size_strata) - 1:
                raise ValueError("only the terminal size stratum may be open-ended")
        elif upper < lower:
            raise ValueError("size stratum upper bound precedes lower bound")
        expected_lower = upper + 1 if upper is not None else -1
    if not size_strata or size_strata[-1][2] is not None:
        raise ValueError("size strata must end with an open upper bound")

    selected = [row for row in rows if int(row.get("connectivity", -1)) == connectivity]
    if not selected:
        raise ValueError(f"no connectivity-{connectivity} component summaries")
    pair_keys = [str(row.get("pair_key", "")) for row in selected]
    if any(not value for value in pair_keys) or len(pair_keys) != len(set(pair_keys)):
        raise ValueError("selected component rows require unique non-empty pair_key values")

    by_work: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in selected:
        work_id = str(row.get("work_id", ""))
        if not work_id:
            raise ValueError("component summary lacks work_id")
        by_work[work_id].append(row)

    per_work: list[dict[str, Any]] = []
    for work_id in sorted(by_work):
        reference_count = 0
        prediction_count = 0
        overlap_recalled = 0
        centroid_matched = 0
        size_counts = {name: [0, 0] for name, _, _ in size_strata}
        for row in by_work[work_id]:
            if row.get("summary_schema") == "fixed_endpoint_component_counts_v1":
                reference_count += int(row["reference_count"])
                prediction_count += int(row["prediction_count"])
                overlap_recalled += int(row["overlap_recalled_count"])
                tolerance_key = format(float(centroid_tolerance_pixels), ".12g")
                matches = row["centroid_matched_count_by_tolerance_px"]
                if tolerance_key not in matches:
                    raise ValueError("stored component counts lack primary tolerance")
                centroid_matched += int(matches[tolerance_key])
                stored_strata = {
                    str(item["name"]): item
                    for item in row["size_strata_overlap_recall"]
                }
                if set(stored_strata) != set(size_counts):
                    raise ValueError("stored component size strata differ from contract")
                for name in size_counts:
                    size_counts[name][0] += int(stored_strata[name]["reference_count"])
                    size_counts[name][1] += int(
                        stored_strata[name]["overlap_recalled_count"]
                    )
                continue
            if row.get("summary_schema") is not None:
                raise ValueError("unknown component summary schema")
            reference = list(row.get("reference_components", []))
            predicted = list(row.get("predicted_components", []))
            edges = list(row.get("intersections", []))
            reference_ids = {int(item["id"]) for item in reference}
            predicted_ids = {int(item["id"]) for item in predicted}
            if reference_ids != set(range(1, len(reference) + 1)):
                raise ValueError("reference component IDs are not canonical")
            if predicted_ids != set(range(1, len(predicted) + 1)):
                raise ValueError("predicted component IDs are not canonical")
            hit_ids: set[int] = set()
            seen_edges: set[tuple[int, int]] = set()
            for edge in edges:
                key = (int(edge["reference_id"]), int(edge["prediction_id"]))
                if key in seen_edges or key[0] not in reference_ids or key[1] not in predicted_ids:
                    raise ValueError("invalid or duplicate component intersection edge")
                seen_edges.add(key)
                if int(edge["pixels"]) <= 0:
                    raise ValueError("component intersection must be positive")
                hit_ids.add(key[0])
            reference_count += len(reference)
            prediction_count += len(predicted)
            overlap_recalled += len(hit_ids)
            centroid_reference_indices = _hungarian_centroid_matching(
                reference, predicted, centroid_tolerance_pixels
            )
            centroid_matched += len(centroid_reference_indices)
            for component in reference:
                area = int(component["area_pixels"])
                if area <= 0:
                    raise ValueError("component area must be positive")
                for name, lower, upper in size_strata:
                    if area >= lower and (upper is None or area <= upper):
                        size_counts[name][0] += 1
                        size_counts[name][1] += int(component["id"] in hit_ids)
                        break

        row_output: dict[str, Any] = {
            "work_id": work_id,
            "frame_count": len(by_work[work_id]),
            "reference_components": reference_count,
            "predicted_components": prediction_count,
            "overlap_recalled_components": overlap_recalled,
            "component_overlap_recall": _ratio(overlap_recalled, reference_count),
            "centroid_matched_components": centroid_matched,
            # On a reference-positive W, predicting no components is a complete
            # miss, not a result-dependent reason to drop that W from analysis.
            "centroid_precision": (
                _ratio(centroid_matched, prediction_count)
                if prediction_count
                else (0.0 if reference_count else None)
            ),
            "centroid_recall": _ratio(centroid_matched, reference_count),
            "component_recall": _ratio(overlap_recalled, reference_count),
            "centroid_f1": _ratio(2 * centroid_matched, reference_count + prediction_count),
            "false_positive_component_burden_per_1000_frames": (
                1000.0 * prediction_count / len(by_work[work_id])
                if reference_count == 0
                else None
            ),
        }
        for name, counts in size_counts.items():
            row_output[f"size_{name}_reference_components"] = counts[0]
            row_output[f"size_{name}_recalled_components"] = counts[1]
            row_output[f"size_{name}_recall"] = _ratio(counts[1], counts[0])
        per_work.append(row_output)

    positive = [row for row in per_work if int(row["reference_components"]) > 0]
    zero_positive = [row for row in per_work if int(row["reference_components"]) == 0]
    if not positive:
        raise ValueError("component endpoints have no reference-positive W")

    def macro(field: str, source: Sequence[Mapping[str, Any]]) -> float | None:
        values = [float(row[field]) for row in source if row.get(field) is not None]
        return float(np.mean(values)) if values else None

    summary: dict[str, Any] = {
        "connectivity": connectivity,
        "centroid_tolerance_pixels": centroid_tolerance_pixels,
        "reference_positive_work_count": len(positive),
        "zero_positive_work_count": len(zero_positive),
        "W_macro_component_overlap_recall": macro("component_overlap_recall", positive),
        "W_macro_component_recall": macro("component_recall", positive),
        "W_macro_centroid_f1": macro("centroid_f1", positive),
        "W_macro_centroid_precision": macro("centroid_precision", positive),
        "W_macro_centroid_recall": macro("centroid_recall", positive),
        "zero_positive_W_mean_false_positive_components_per_1000_frames": macro(
            "false_positive_component_burden_per_1000_frames", zero_positive
        ),
    }
    for name, _, _ in size_strata:
        summary[f"W_macro_size_{name}_recall"] = macro(f"size_{name}_recall", positive)
    return {
        "contract": {
            "connectivity": connectivity,
            "centroid_tolerance_pixels": centroid_tolerance_pixels,
            "size_strata": [
                {"name": name, "minimum_pixels": lower, "maximum_pixels": upper}
                for name, lower, upper in size_strata
            ],
            "component_recall_rule": "reference_component_has_any_valid_predicted_overlap",
            "overlap_recall_rule": "any_predicted_overlap_pixel",
            "centroid_matching": "Hungarian_minimum_centroid_distance_then_filter_by_tolerance",
        },
        "summary": summary,
        "per_work": per_work,
    }


def _frame_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        pair_key = str(row.get("pair_key", ""))
        work_id = str(row.get("work_id", ""))
        if not pair_key or pair_key in seen or not work_id:
            raise ValueError("frame summaries require unique pair_key and non-empty work_id")
        seen.add(pair_key)
        score = _finite(row["abnormal_score"], "frame abnormal score")
        if not 0.0 <= score <= 1.0:
            raise ValueError("frame abnormal scores must be in [0,1]")
        output.append(
            {
                "pair_key": pair_key,
                "work_id": work_id,
                "reference": bool(row["reference_abnormal_frame"]),
                "score": score,
            }
        )
    if not output:
        raise ValueError("frame summaries cannot be empty")
    return output


def fit_w_balanced_f1_threshold(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fit the pending candidate validation threshold with an exact tie rule.

    Every frame receives weight ``1 / frames_in_its_W``. Thus each W contributes
    total weight one to a pooled binary F1. All observed scores are candidate
    ``>=`` thresholds and the numerically higher threshold wins exact ties.
    """

    frames = _frame_rows(rows)
    if not any(row["reference"] for row in frames):
        raise ValueError("threshold fitting requires reference-positive frames")
    counts: dict[str, int] = defaultdict(int)
    for row in frames:
        counts[row["work_id"]] += 1
    best_threshold: float | None = None
    best_f1 = -1.0
    candidates = sorted({float(row["score"]) for row in frames}, reverse=True)
    for threshold in candidates:
        true_positive = false_positive = false_negative = 0.0
        for row in frames:
            weight = 1.0 / counts[row["work_id"]]
            predicted = row["score"] >= threshold
            if row["reference"] and predicted:
                true_positive += weight
            elif not row["reference"] and predicted:
                false_positive += weight
            elif row["reference"] and not predicted:
                false_negative += weight
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = 2 * true_positive / denominator if denominator else 0.0
        if f1 > best_f1 + 1e-15 or (
            abs(f1 - best_f1) <= 1e-15
            and (best_threshold is None or threshold > best_threshold)
        ):
            best_threshold, best_f1 = threshold, f1
    assert best_threshold is not None
    return {
        "threshold": best_threshold,
        "objective": "inverse_W_frame_count_weighted_pooled_F1",
        "objective_value": best_f1,
        "comparison": "score_greater_than_or_equal_to_threshold",
        "tie_breaker": "higher_threshold",
        "fit_partition": "permanent_development_monitor_only",
        "frame_count": len(frames),
        "work_group_count": len(counts),
        "candidate_count": len(candidates),
    }


def derive_frame_event_endpoints(
    rows: Sequence[Mapping[str, Any]], *, threshold: float
) -> dict[str, Any]:
    """Derive per-W PR-AUC and validation-thresholded event endpoints."""

    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("frame threshold must be finite in [0,1]")
    frames = _frame_rows(rows)
    by_work: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frames:
        by_work[row["work_id"]].append(row)
    # Local import avoids coupling the streaming accumulator to this analysis module.
    from .metrics import average_precision

    per_work: list[dict[str, Any]] = []
    for work_id in sorted(by_work):
        selected = by_work[work_id]
        reference = np.asarray([row["reference"] for row in selected], dtype=np.bool_)
        scores = np.asarray([row["score"] for row in selected], dtype=np.float64)
        predicted = scores >= threshold
        tp = int(np.count_nonzero(reference & predicted))
        fp = int(np.count_nonzero(~reference & predicted))
        fn = int(np.count_nonzero(reference & ~predicted))
        per_work.append(
            {
                "work_id": work_id,
                "frame_count": len(selected),
                "reference_abnormal_frames": int(reference.sum()),
                "predicted_abnormal_frames": int(predicted.sum()),
                "true_positive_frames": tp,
                "false_positive_frames": fp,
                "missed_frames": fn,
                # The reference-positive support is fixed before predictions
                # are seen. No predicted event therefore has precision zero;
                # it may not silently make this W undefined.
                "precision": (
                    _ratio(tp, tp + fp)
                    if tp + fp
                    else (0.0 if reference.any() else None)
                ),
                "recall": _ratio(tp, tp + fn),
                "pr_auc": average_precision(reference, scores),
                "false_positive_frames_per_1000": (
                    1000.0 * fp / len(selected) if not reference.any() else None
                ),
            }
        )
    positive = [row for row in per_work if row["reference_abnormal_frames"] > 0]
    zero = [row for row in per_work if row["reference_abnormal_frames"] == 0]

    def macro(field: str, source: Sequence[Mapping[str, Any]]) -> float | None:
        values = [float(row[field]) for row in source if row.get(field) is not None]
        return float(np.mean(values)) if values else None

    return {
        "contract": {
            "threshold": threshold,
            "score": "max_class_2_softmax_probability_over_valid_pixels",
            "threshold_source": "permanent_development_monitor_only",
        },
        "summary": {
            "W_macro_PR_AUC": macro("pr_auc", positive),
            "W_macro_thresholded_precision": macro("precision", positive),
            "W_macro_thresholded_recall": macro("recall", positive),
            "zero_positive_W_mean_false_positive_frames_per_1000": macro(
                "false_positive_frames_per_1000", zero
            ),
        },
        "per_work": per_work,
    }


def seed_first_within_work(
    rows: Sequence[Mapping[str, Any]],
    *,
    value_field: str,
    group_fields: Sequence[str] = ("family", "variant"),
    expected_seeds: Sequence[int] = (17, 29, 41),
) -> list[dict[str, Any]]:
    """Average replicate seeds inside W before any W-level inference."""

    expected = tuple(int(seed) for seed in expected_seeds)
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("expected seeds must be unique and non-empty")
    buckets: dict[tuple[Any, ...], dict[int, float]] = defaultdict(dict)
    folds: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for row in rows:
        work_id = str(row.get("work_id", ""))
        if not work_id:
            raise ValueError("seed-first row lacks work_id")
        key = tuple(row.get(field) for field in group_fields) + (work_id,)
        seed = int(row["seed"])
        if seed not in expected or seed in buckets[key]:
            raise ValueError("unexpected or duplicate seed within W")
        buckets[key][seed] = _finite(row[value_field], value_field)
        if "fold" in row:
            folds[key].add(int(row["fold"]))
    output: list[dict[str, Any]] = []
    for key in sorted(buckets, key=lambda item: tuple(str(value) for value in item)):
        if tuple(sorted(buckets[key])) != tuple(sorted(expected)):
            raise ValueError(f"incomplete seed support for {key}")
        if key in folds and len(folds[key]) != 1:
            raise ValueError(f"one W appears in multiple outer folds: {key}")
        row = {field: value for field, value in zip(group_fields, key[:-1])}
        row.update(
            {
                "work_id": key[-1],
                "fold": next(iter(folds[key])) if folds[key] else None,
                "seeds": list(expected),
                "seed_count": len(expected),
                value_field: float(np.mean([buckets[key][seed] for seed in expected])),
            }
        )
        output.append(row)
    return output


def w_cluster_bootstrap(
    values_by_work: Mapping[str, float],
    *,
    resamples: int = 10_000,
    random_seed: int,
) -> dict[str, Any]:
    """Percentile CI resampling W units, never frames, folds, or seeds."""

    if type(resamples) is not int or resamples <= 0:
        raise ValueError("resamples must be one positive integer")
    if not values_by_work:
        raise ValueError("W bootstrap requires observations")
    work_ids = sorted(values_by_work)
    values = np.asarray([_finite(values_by_work[key], "W value") for key in work_ids])
    rng = np.random.default_rng(random_seed)
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    estimates = values[indices].mean(axis=1)
    return {
        "estimand": "arithmetic_mean_across_W_after_seed_first_averaging",
        "work_group_count": len(values),
        "resamples": resamples,
        "random_seed": int(random_seed),
        "estimate": float(values.mean()),
        "ci_95_percentile": [
            float(np.quantile(estimates, 0.025)),
            float(np.quantile(estimates, 0.975)),
        ],
    }


def design_cell_cluster_bootstrap(
    values_by_work: Mapping[str, float],
    design_cell_by_work: Mapping[str, str],
    *,
    resamples: int = 10_000,
    random_seed: int,
) -> dict[str, Any]:
    """Sensitivity CI that resamples complete design cells as dependence clusters."""

    if set(values_by_work) != set(design_cell_by_work):
        raise ValueError("design-cell mapping must cover exactly the W support")
    cells: dict[str, list[float]] = defaultdict(list)
    for work_id, value in values_by_work.items():
        cell = str(design_cell_by_work[work_id])
        if not cell:
            raise ValueError("design-cell identifiers must be non-empty")
        cells[cell].append(_finite(value, "W value"))
    if len(cells) < 2:
        raise ValueError("design-cell sensitivity requires at least two cells")
    if type(resamples) is not int or resamples <= 0:
        raise ValueError("resamples must be one positive integer")
    cell_ids = sorted(cells)
    rng = np.random.default_rng(random_seed)
    estimates = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sampled = rng.integers(0, len(cell_ids), size=len(cell_ids))
        values = [value for position in sampled for value in cells[cell_ids[position]]]
        estimates[index] = float(np.mean(values))
    all_values = [value for values in cells.values() for value in values]
    return {
        "estimand": "W_mean_with_design_cell_resampling_sensitivity",
        "work_group_count": len(all_values),
        "design_cell_count": len(cells),
        "resamples": resamples,
        "random_seed": int(random_seed),
        "estimate": float(np.mean(all_values)),
        "ci_95_percentile": [
            float(np.quantile(estimates, 0.025)),
            float(np.quantile(estimates, 0.975)),
        ],
    }


def _exact_sign_pvalue(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0]
    count = len(nonzero)
    if count == 0:
        return 1.0
    successes = int(np.count_nonzero(nonzero > 0))
    tail = min(successes, count - successes)
    probability = sum(math.comb(count, index) for index in range(tail + 1)) / 2**count
    return min(1.0, 2.0 * probability)


def _paired_permutation_pvalue(
    differences: np.ndarray,
    *,
    random_seed: int,
    permutations: int,
) -> tuple[float, str, int]:
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 1.0, "degenerate_all_zero", 1
    observed = abs(float(nonzero.mean()))
    if len(nonzero) <= 20:
        statistics = (
            abs(float(np.mean(nonzero * np.asarray(signs, dtype=np.int8))))
            for signs in itertools.product((-1, 1), repeat=len(nonzero))
        )
        values = np.fromiter(statistics, dtype=np.float64, count=2 ** len(nonzero))
        return float(np.mean(values >= observed - 1e-15)), "exact_sign_flip", len(values)
    if type(permutations) is not int or permutations <= 0:
        raise ValueError("permutations must be one positive integer")
    rng = np.random.default_rng(random_seed)
    exceed = 0
    remaining = permutations
    while remaining:
        block = min(remaining, 4096)
        signs = rng.integers(0, 2, size=(block, len(nonzero)), dtype=np.int8) * 2 - 1
        statistics = np.abs((signs * nonzero).mean(axis=1))
        exceed += int(np.count_nonzero(statistics >= observed - 1e-15))
        remaining -= block
    return (exceed + 1) / (permutations + 1), "monte_carlo_sign_flip", permutations


def paired_w_analysis(
    comparator_by_work: Mapping[str, float],
    reference_by_work: Mapping[str, float],
    *,
    bootstrap_resamples: int = 10_000,
    permutation_resamples: int = 100_000,
    random_seed: int | None = None,
    bootstrap_random_seed: int | None = None,
    permutation_random_seed: int | None = None,
) -> dict[str, Any]:
    """Paired effect, W-bootstrap CI, exact sign test, and sign permutation."""

    if set(comparator_by_work) != set(reference_by_work) or not comparator_by_work:
        raise ValueError("paired analysis requires identical non-empty W support")
    if random_seed is not None:
        if bootstrap_random_seed is not None or permutation_random_seed is not None:
            raise ValueError("use legacy random_seed or the two explicit seeds, not both")
        bootstrap_random_seed = random_seed
        permutation_random_seed = random_seed + 1
    if bootstrap_random_seed is None or permutation_random_seed is None:
        raise ValueError("paired analysis requires explicit bootstrap/permutation seeds")
    work_ids = sorted(comparator_by_work)
    differences = np.asarray(
        [
            _finite(comparator_by_work[key], "comparator")
            - _finite(reference_by_work[key], "reference")
            for key in work_ids
        ],
        dtype=np.float64,
    )
    bootstrap = w_cluster_bootstrap(
        dict(zip(work_ids, differences)),
        resamples=bootstrap_resamples,
        random_seed=bootstrap_random_seed,
    )
    permutation_p, permutation_method, permutation_count = _paired_permutation_pvalue(
        differences,
        random_seed=permutation_random_seed,
        permutations=permutation_resamples,
    )
    return {
        "estimand": "paired_comparator_minus_reference_after_seed_first_within_W",
        "work_group_count": len(work_ids),
        "mean_difference": float(differences.mean()),
        "median_difference": float(np.median(differences)),
        "positive_W": int(np.count_nonzero(differences > 0)),
        "negative_W": int(np.count_nonzero(differences < 0)),
        "zero_W": int(np.count_nonzero(differences == 0)),
        "ci_95_W_cluster_bootstrap": bootstrap["ci_95_percentile"],
        "bootstrap_resamples": bootstrap_resamples,
        "exact_two_sided_sign_p": _exact_sign_pvalue(differences),
        "paired_permutation_two_sided_p": permutation_p,
        "paired_permutation_method": permutation_method,
        "paired_permutation_samples": permutation_count,
        "bootstrap_random_seed": int(bootstrap_random_seed),
        "permutation_random_seed": int(permutation_random_seed),
        "per_work_difference": [
            {"work_id": work_id, "difference": float(value)}
            for work_id, value in zip(work_ids, differences)
        ],
    }


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values for one pre-specified family."""

    if not p_values:
        raise ValueError("Holm correction requires at least one hypothesis")
    ordered: list[tuple[str, float]] = []
    for name, value in p_values.items():
        probability = _finite(value, f"p-value {name}")
        if not 0.0 <= probability <= 1.0:
            raise ValueError("p-values must be in [0, 1]")
        ordered.append((str(name), probability))
    ordered.sort(key=lambda item: (item[1], item[0]))
    count = len(ordered)
    running = 0.0
    adjusted: dict[str, float] = {}
    for rank, (name, probability) in enumerate(ordered):
        running = max(running, (count - rank) * probability)
        adjusted[name] = min(1.0, running)
    return {name: adjusted[name] for name in p_values}


def validate_efficiency_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate measured compute fields; estimates may not masquerade as measures."""

    required = {
        "parameter_count",
        "macs_per_frame",
        "flops_per_frame",
        "peak_vram_bytes",
        "peak_vram_scope",
        "batch1_latency_ms_p50",
        "batch1_latency_ms_p95",
        "throughput_frames_per_second",
        "warmup_iterations",
        "measured_iterations",
        "measurement_device",
        "input_shape",
        "precision",
        "synchronize_cuda_each_iteration",
    }
    if set(record) != required:
        raise ValueError(f"efficiency fields must be exactly {sorted(required)}")
    integer_positive = (
        "parameter_count",
        "macs_per_frame",
        "flops_per_frame",
        "peak_vram_bytes",
        "warmup_iterations",
        "measured_iterations",
    )
    for field in integer_positive:
        if type(record[field]) is not int or record[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    for field in ("batch1_latency_ms_p50", "batch1_latency_ms_p95", "throughput_frames_per_second"):
        if _finite(record[field], field) <= 0:
            raise ValueError(f"{field} must be positive")
    if float(record["batch1_latency_ms_p95"]) < float(record["batch1_latency_ms_p50"]):
        raise ValueError("latency p95 cannot be below p50")
    if record["synchronize_cuda_each_iteration"] is not True:
        raise ValueError("CUDA timing must synchronize every measured iteration")
    if record["peak_vram_scope"] != "synthetic_model_inference_only":
        raise ValueError("peak VRAM must be labelled as synthetic inference-only")
    shape = record["input_shape"]
    if not isinstance(shape, list) or len(shape) != 4 or any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError("input_shape must contain four positive integers")
    if not isinstance(record["measurement_device"], str) or not record["measurement_device"]:
        raise ValueError("measurement_device must be non-empty")
    if record["precision"] not in ("float32", "bfloat16"):
        raise ValueError("unsupported efficiency precision")
    return dict(record)
