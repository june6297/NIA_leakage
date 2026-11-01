"""Validate the bound development-only learning-curve review.

The default mode is deliberately local and fast.  ``--verify-upstream`` also
invokes the upstream production ``verify_suite`` implementation and rechecks
every aggregate/member metric referenced by the review.  Neither mode writes
to the read-only upstream result tree.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REVIEW = PROJECT_ROOT / "leakage_72/evidence/development_6_run_001_review.json"
DEFAULT_UPSTREAM_ROOT = Path("/ssd1/choi/nia_paper")
EXPECTED_UPDATES = [250, 500, 750, 1000, 1250, 1500, 1750, 2000]
EXPECTED_IDENTITIES = {
    ("A", 0, 0, 17),
    ("A", 0, 1, 29),
    ("A", 0, 2, 43),
    ("B", 1, 0, 17),
    ("B", 1, 1, 29),
    ("B", 1, 2, 43),
}


class DevelopmentReviewError(RuntimeError):
    """Raised when review evidence is incomplete or differs from its source."""


def _load_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise DevelopmentReviewError(f"required regular file is absent: {path}")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise DevelopmentReviewError(f"cannot parse JSON: {path}") from error
    if type(value) is not dict:
        raise DevelopmentReviewError(f"JSON root must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise DevelopmentReviewError(f"cannot hash source: {path}") from error
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DevelopmentReviewError(message)


def validate_review(review: Mapping[str, Any]) -> dict[str, Any]:
    """Validate decision-safety and the complete 6 x 8 curve shape."""

    _require(review.get("schema_version") == "1.0", "review schema differs")
    _require(
        review.get("record_id") == "LEAKAGE72-DEVELOPMENT6-RUN001-REVIEW",
        "review record_id differs",
    )
    eligibility = review.get("eligibility")
    _require(type(eligibility) is dict, "eligibility is absent")
    _require(
        eligibility.get("paper_performance_eligible") is False,
        "development evidence must be paper-performance-ineligible",
    )
    _require(
        eligibility.get("confirmatory_estimate_or_hypothesis_eligible") is False,
        "development evidence must not be a confirmatory estimate",
    )
    decision = review.get("decision")
    _require(type(decision) is dict, "decision section is absent")
    _require(
        decision.get("status") == "PENDING_USER_SCIENTIFIC_APPROVAL",
        "review must remain pending until the user freezes the recipe",
    )
    for field in (
        "optimizer_updates",
        "scheduler_horizon_updates",
        "class_weight_policy",
        "sesoi",
    ):
        _require(decision.get(field) is None, f"pending decision field must be null: {field}")

    semantic = review.get("semantic_verification")
    _require(type(semantic) is dict, "semantic verification is absent")
    result = semantic.get("observed_result")
    _require(type(result) is dict, "semantic verification result is absent")
    _require(
        result.get("status") == "STRUCTURALLY_COMPLETE_DEVELOPMENT_CANDIDATE"
        and result.get("members") == 6,
        "upstream semantic completion differs",
    )
    _require(
        result.get("paper_performance_eligible") is False,
        "upstream semantic result changed eligibility",
    )

    completion = review.get("member_completion")
    _require(type(completion) is dict, "member completion is absent")
    _require(
        completion.get("required") == 6
        and completion.get("completed") == 6
        and completion.get("terminal_update") == 2000
        and completion.get("terminal_checkpoint_validation_selected") is False,
        "member completion summary differs",
    )
    completed_members = completion.get("members")
    _require(
        type(completed_members) is list and len(completed_members) == 6,
        "six completed member records are required",
    )
    completed_identities = {
        (item.get("split"), item.get("rotation"), item.get("replicate"), item.get("seed"))
        for item in completed_members
        if type(item) is dict
    }
    _require(completed_identities == EXPECTED_IDENTITIES, "completed identities differ")
    for item in completed_members:
        _require(item.get("attempt") == 1, "reviewed suite must bind attempt 1")
        for field in ("member_marker_sha256", "terminal_checkpoint_sha256"):
            value = item.get(field)
            _require(
                type(value) is str and len(value) == 64,
                f"completed member hash differs: {field}",
            )

    curve = review.get("learning_curve")
    _require(type(curve) is dict, "learning curve is absent")
    _require(curve.get("updates") == EXPECTED_UPDATES, "learning-curve cadence differs")
    members = curve.get("per_split_seed")
    _require(type(members) is list and len(members) == 6, "six member curves are required")
    identities = {
        (item.get("split"), item.get("rotation"), item.get("replicate"), item.get("seed"))
        for item in members
        if type(item) is dict
    }
    _require(identities == EXPECTED_IDENTITIES, "member curve identities differ")
    for item in members:
        _require(
            type(item.get("w_macro_abnormal_iou")) is list
            and len(item["w_macro_abnormal_iou"]) == len(EXPECTED_UPDATES),
            "member W-macro curve is incomplete",
        )
        _require(
            type(item.get("mean_validation_loss_frame_weighted")) is list
            and len(item["mean_validation_loss_frame_weighted"]) == len(EXPECTED_UPDATES),
            "member validation-loss curve is incomplete",
        )
    overall = curve.get("overall_canonical")
    _require(type(overall) is dict, "canonical aggregate curve is absent")
    values = overall.get("w_macro_abnormal_iou")
    _require(type(values) is list and len(values) == 8, "canonical aggregate curve differs")
    peak_index = max(range(len(values)), key=values.__getitem__)
    observation = curve.get("observation")
    _require(type(observation) is dict, "curve observation is absent")
    _require(
        observation.get("observed_argmax_update") == EXPECTED_UPDATES[peak_index]
        and observation.get("observed_argmax_value") == values[peak_index],
        "recorded aggregate argmax differs from the bound curve",
    )
    _require(
        observation.get("checkpoint_or_budget_selected_by_this_record") is False,
        "review must not silently select a checkpoint or budget",
    )
    return {
        "status": "VALID_LOCAL_DEVELOPMENT_REVIEW",
        "members": 6,
        "curve_points_per_member": 8,
        "optimizer_updates": None,
        "paper_performance_eligible": False,
    }


def _upstream_paths(review: Mapping[str, Any], upstream_root: Path) -> tuple[Path, Path]:
    source = review["source"]
    relative = source["suite_run_relative_path"]
    _require(type(relative) is str, "suite relative path is absent")
    run_root = (upstream_root / relative).resolve()
    try:
        run_root.relative_to(upstream_root.resolve())
    except ValueError as error:
        raise DevelopmentReviewError("suite path escapes upstream root") from error
    return upstream_root.resolve(), run_root


def _load_upstream_verifier(upstream_root: Path) -> Any:
    expected = upstream_root / "src/nia_spatter/phase_e/simple_runner.py"
    reviewed_stdlib = {
        "/home/choi/anaconda3/envs/nia/lib/python310.zip",
        "/home/choi/anaconda3/envs/nia/lib/python3.10",
        "/home/choi/anaconda3/envs/nia/lib/python3.10/lib-dynload",
    }
    standard_library = [entry for entry in sys.path if entry in reviewed_stdlib]
    _require(set(standard_library) == reviewed_stdlib, "reviewed nia stdlib paths differ")
    sys.path[:] = [
        *standard_library,
        str(upstream_root),
        str(upstream_root / "src"),
    ]
    module = importlib.import_module("src.nia_spatter.phase_e.simple_runner")
    origin = getattr(module, "__file__", None)
    _require(
        origin is not None and Path(origin).resolve() == expected.resolve(),
        "unexpected upstream verifier module origin",
    )
    verifier = getattr(module, "verify_suite", None)
    _require(callable(verifier), "upstream verify_suite is unavailable")
    return verifier


def verify_upstream(review: Mapping[str, Any], upstream_root: Path) -> dict[str, Any]:
    """Run production semantic verification and compare every reviewed curve value."""

    validate_review(review)
    upstream_root, run_root = _upstream_paths(review, upstream_root)
    verifier = _load_upstream_verifier(upstream_root)
    observed = verifier(upstream_root, run_root)
    expected = review["semantic_verification"]["observed_result"]
    _require(observed == expected, "fresh upstream verify_suite result differs from review")

    source = review["source"]
    marker = run_root / "suite_output_sha256.csv"
    completion = run_root / "suite_complete.json"
    _require(_sha256(marker) == source["suite_marker_sha256"], "suite marker hash differs")
    _require(
        _sha256(completion) == source["suite_complete_sha256"],
        "suite completion hash differs",
    )
    for relative, expected_hash in source["source_files_sha256"].items():
        _require(
            _sha256(upstream_root / relative) == expected_hash,
            f"reviewed upstream source hash differs: {relative}",
        )

    suite_complete = _load_json(completion)
    selected = {
        item["member_id"]: item for item in suite_complete["selected_completed_attempts"]
    }
    reviewed_members = {
        item["member_id"]: item for item in review["member_completion"]["members"]
    }
    _require(set(selected) == set(reviewed_members), "suite selected members differ")
    for member_id, reviewed in reviewed_members.items():
        upstream = selected[member_id]
        _require(upstream.get("attempt") == reviewed["attempt"], "member attempt differs")
        _require(
            upstream.get("member_marker_sha256") == reviewed["member_marker_sha256"],
            "member marker hash differs",
        )
        _require(
            upstream.get("terminal_checkpoint_sha256")
            == reviewed["terminal_checkpoint_sha256"],
            "terminal checkpoint hash differs",
        )
        member_complete = _load_json(
            run_root / upstream["relative_path"] / "member_complete.json"
        )
        _require(member_complete.get("terminal_update") == 2000, "terminal update differs")
        _require(
            member_complete.get("terminal_checkpoint_validation_selected") is False,
            "terminal checkpoint became validation-selected",
        )
        _require(
            member_complete.get("paper_performance_eligible") is False,
            "member became paper-performance-eligible",
        )
        _require(
            member_complete.get("elapsed_seconds") == reviewed["elapsed_seconds"],
            "member elapsed-time evidence differs",
        )

    aggregate_by_update = {item["update"]: item for item in source["aggregate_records"]}
    curve = review["learning_curve"]
    overall = curve["overall_canonical"]
    for index, update in enumerate(EXPECTED_UPDATES):
        record = aggregate_by_update[update]
        aggregate_path = run_root / record["relative_path"]
        _require(_sha256(aggregate_path) == record["sha256"], "aggregate hash differs")
        payload = _load_json(aggregate_path)
        _require(payload.get("update") == update, "aggregate update differs")
        _require(
            payload.get("W_macro_pooled_RGB_distance_abnormal_IoU_on_reference_positive_W")
            == overall["w_macro_abnormal_iou"][index],
            "aggregate W-macro curve differs",
        )
        _require(
            payload.get(
                "zero_positive_W_macro_seed_mean_false_positive_pixels_per_million_valid"
            )
            == overall["zero_positive_w_fp_pixels_per_million"][index],
            "aggregate zero-positive pixel burden differs",
        )
        _require(
            payload.get("zero_positive_W_macro_seed_mean_false_positive_frame_fraction")
            == overall["zero_positive_w_fp_frame_fraction"][index],
            "aggregate zero-positive frame burden differs",
        )

    for item in curve["per_split_seed"]:
        attempt = run_root / (
            f"members/d_p2_rotation_{item['rotation']}_replicate_{item['replicate']}"
            "/attempt_1"
        )
        for index, update in enumerate(EXPECTED_UPDATES):
            payload = _load_json(attempt / f"metrics/validation_update_{update:04d}.json")
            _require(payload.get("candidate_seed") == item["seed"], "member seed differs")
            _require(
                payload.get("summary", {}).get("W_macro_pooled_abnormal_IoU")
                == item["w_macro_abnormal_iou"][index],
                "member W-macro curve differs",
            )
            _require(
                payload.get("mean_validation_loss_frame_weighted")
                == item["mean_validation_loss_frame_weighted"][index],
                "member validation-loss curve differs",
            )
    return {
        "status": "SEMANTICALLY_VERIFIED_DEVELOPMENT_REVIEW",
        "members": observed["members"],
        "marker_sha256": observed["marker_sha256"],
        "optimizer_updates": None,
        "paper_performance_eligible": False,
    }


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--verify-upstream", action="store_true")
    parser.add_argument("--upstream-root", type=Path, default=DEFAULT_UPSTREAM_ROOT)
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> int:
    parsed = parse_arguments(arguments)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    review = _load_json(parsed.review.resolve())
    result = (
        verify_upstream(review, parsed.upstream_root)
        if parsed.verify_upstream
        else validate_review(review)
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
