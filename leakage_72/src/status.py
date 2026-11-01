"""Display scientific file state and owner-process state for all 72 suites."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .lifecycle import verify_output_marker
from .io_utils import sha256_file
from .run_identity import (
    RunIdentity,
    attempt_directories,
    owner_process_state,
    planned_identities,
)


REQUIRED_COMPLETE_PATHS = (
    "attempt.json",
    "scientific_start.json",
    "complete.json",
    "common_config.json",
    "provenance.json",
    "split_lineage.json",
    "model_provenance.json",
    "sampler_provenance.json",
    "checkpoint/terminal.pt",
    "validation/metrics.json",
    "validation/per_w.csv",
    "validation/per_frame.jsonl.gz",
    "validation/per_component_frame.jsonl.gz",
    "validation/frame_event_threshold.json",
    "evaluation/metrics.json",
    "evaluation/per_w.csv",
    "evaluation/per_frame.jsonl.gz",
    "evaluation/per_component_frame.jsonl.gz",
    "output_sha256.csv",
)


@dataclass(frozen=True)
class StatusRow:
    identity: RunIdentity
    status: str
    process_state: str
    latest_attempt: str
    attempt_phase: str
    exclusions: int
    last_update: str
    updated_at: str
    reason: str


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _valid_attempt_descriptor(path: Path, identity: RunIdentity) -> dict[str, Any] | None:
    value = _read_json(path / "attempt.json")
    if (
        value is None
        or value.get("suite_id") != identity.suite_id
        or value.get("attempt_id") != path.name
        or value.get("run_identity") != identity.as_dict()
        or value.get("fresh_initialization_required") is not True
        or value.get("resume") is not False
        or value.get("warm_start") is not False
    ):
        return None
    return value


def _valid_exclusion(path: Path) -> bool:
    exclusion = _read_json(path / "exclusion.json")
    failure = _read_json(path / "failure.json")
    state = _read_json(path / "state.json")
    return bool(
        exclusion
        and failure
        and state
        and state.get("phase") == "EXCLUDED"
        and exclusion.get("excluded_from_analysis") is True
        and exclusion.get("scientific_identity_consumed") is False
        and exclusion.get("retry_eligible_from_scratch") is True
        and failure.get("scientific_identity_consumed") is False
        and not (path / "scientific_start.json").exists()
    )


def audit_attempt_history(runs_root: Path, identity: RunIdentity) -> dict[str, Any]:
    """Reject any history that could support favorable scientific retry selection."""

    suite = runs_root / identity.relative_directory
    if not suite.exists():
        return {
            "attempts": 0,
            "scientific_attempts": 0,
            "excluded_attempts": 0,
            "scientific_attempt_id": None,
            "active_pre_scientific_attempt_id": None,
            "exclusion_reasons": [],
        }
    attempts = attempt_directories(suite)
    for attempt in attempts:
        if _valid_attempt_descriptor(attempt, identity) is None:
            raise ValueError(f"Attempt descriptor mismatch for {identity.name}: {attempt.name}")
    consumed = [path for path in attempts if (path / "scientific_start.json").is_file()]
    if len(consumed) > 1:
        raise ValueError(f"Scientific retry/cherry-pick detected: {identity.name}")
    if consumed and attempts.index(consumed[0]) != len(attempts) - 1:
        raise ValueError(f"Attempt exists after scientific identity consumption: {identity.name}")
    scientific_index = attempts.index(consumed[0]) if consumed else len(attempts)
    active_pre_scientific: Path | None = None
    exclusion_end = scientific_index
    if not consumed and attempts and not _valid_exclusion(attempts[-1]):
        active_pre_scientific = attempts[-1]
        active_state = _read_json(active_pre_scientific / "state.json") or {}
        if active_state.get("phase") in {"COMPLETE", "FAILED", "EXCLUDED"}:
            raise ValueError(
                f"Invalid unconsumed terminal attempt: {active_pre_scientific}"
            )
        if any(
            (active_pre_scientific / name).exists()
            for name in ("checkpoint", "evaluation", "validation")
        ):
            raise ValueError(
                f"Pre-scientific active attempt contains selectable output: "
                f"{active_pre_scientific}"
            )
        exclusion_end -= 1
    for prior in attempts[:exclusion_end]:
        if not _valid_exclusion(prior):
            raise ValueError(f"Unjustified pre-scientific attempt exclusion: {prior}")
        if any((prior / name).exists() for name in ("checkpoint", "evaluation", "validation")):
            raise ValueError(f"Excluded attempt contains selectable output: {prior}")
    exclusion_reasons = []
    for prior in attempts[:exclusion_end]:
        exclusion = _read_json(prior / "exclusion.json") or {}
        exclusion_reasons.append(
            {
                "attempt_id": prior.name,
                "reason_code": exclusion.get("reason_code"),
                "reason_detail": exclusion.get("reason_detail"),
                "excluded_at": exclusion.get("excluded_at"),
            }
        )
    return {
        "attempts": len(attempts),
        "scientific_attempts": len(consumed),
        "excluded_attempts": exclusion_end,
        "scientific_attempt_id": consumed[0].name if consumed else None,
        "active_pre_scientific_attempt_id": (
            active_pre_scientific.name if active_pre_scientific else None
        ),
        "exclusion_reasons": exclusion_reasons,
    }


def resolve_complete_attempt(runs_root: Path, identity: RunIdentity) -> Path:
    """Return the sole admissible result, rejecting scientific retries/cherry-picks."""

    suite = runs_root / identity.relative_directory
    attempts = attempt_directories(suite)
    if not attempts:
        raise ValueError(f"No attempts exist for {identity.name}")
    history = audit_attempt_history(runs_root, identity)
    consumed = [path for path in attempts if (path / "scientific_start.json").is_file()]
    if len(consumed) != 1:
        raise ValueError(
            f"Scientific attempt count must be exactly one for {identity.name}: {len(consumed)}"
        )
    selected = consumed[0]
    if history["scientific_attempt_id"] != selected.name:
        raise ValueError(f"Scientific-attempt history mismatch: {identity.name}")
    state = _read_json(selected / "state.json")
    completion = _read_json(selected / "complete.json")
    if not all((selected / relative).is_file() for relative in REQUIRED_COMPLETE_PATHS):
        raise ValueError(f"Complete output set is incomplete: {identity.name}")
    if (
        state is None
        or state.get("phase") != "COMPLETE"
        or state.get("scientific_identity_consumed") is not True
        or completion is None
        or completion.get("scientific_identity_consumed") is not True
        or completion.get("attempt_id") != selected.name
        or completion.get("suite_id") != identity.suite_id
        or completion.get("output_marker_path") != "output_sha256.csv"
        or completion.get("output_marker_size_bytes")
        != (selected / "output_sha256.csv").stat().st_size
        or completion.get("output_marker_sha256")
        != sha256_file(selected / "output_sha256.csv")
        or (selected / "failure.json").exists()
    ):
        raise ValueError(f"Scientific attempt is not uniquely COMPLETE: {identity.name}")
    verify_output_marker(selected)
    return selected


def inspect_run(runs_root: Path, identity: RunIdentity) -> StatusRow:
    suite = runs_root / identity.relative_directory
    if not suite.exists():
        return StatusRow(identity, "NOT_STARTED", "NONE", "-", "-", 0, "-", "-", "-")
    suite_record = _read_json(suite / "suite.json")
    if (
        suite_record is None
        or suite_record.get("suite_id") != identity.suite_id
        or suite_record.get("run_identity") != identity.as_dict()
    ):
        return StatusRow(
            identity, "FAILED", "UNKNOWN", "-", "CORRUPT_SUITE", 0, "-", "-",
            "SUITE_DESCRIPTOR_INVALID",
        )
    try:
        attempts = attempt_directories(suite)
    except RuntimeError:
        return StatusRow(
            identity, "FAILED", "UNKNOWN", "-", "CORRUPT_ATTEMPTS", 0, "-", "-",
            "ATTEMPT_TREE_INVALID",
        )
    lock = _read_json(suite / ".launch_lock.json")
    lock_process = owner_process_state(lock.get("owner", {})) if lock else "NONE"
    if not attempts:
        return StatusRow(
            identity, "NOT_STARTED", lock_process, "-", "-", 0, "-", "-", "-"
        )

    latest = attempts[-1]
    descriptor = _valid_attempt_descriptor(latest, identity)
    state = _read_json(latest / "state.json") or {}
    progress = _read_json(latest / "progress.json") or {}
    phase = str(state.get("phase", "CLAIMED"))
    last_update = str(progress.get("last_update", state.get("last_update", 0)))
    updated_at = str(progress.get("updated_at", state.get("updated_at", "-")))
    exclusions = sum(_valid_exclusion(path) for path in attempts)
    reason = str(state.get("reason_code", "-"))
    if descriptor is None:
        return StatusRow(
            identity, "FAILED", lock_process, latest.name, "CORRUPT_ATTEMPT",
            exclusions, last_update, updated_at, "ATTEMPT_DESCRIPTOR_INVALID",
        )
    # The launch lock, not a possibly still-live/reused Python PID in attempt.json,
    # is the current ownership authority.
    process_state = lock_process if lock else "NOT_RUNNING"
    consumed = [path for path in attempts if (path / "scientific_start.json").is_file()]
    if len(consumed) > 1:
        return StatusRow(
            identity, "FAILED", process_state, latest.name, phase, exclusions,
            last_update, updated_at, "MULTIPLE_SCIENTIFIC_ATTEMPTS",
        )
    if not consumed:
        if all(_valid_exclusion(path) for path in attempts):
            process_state = "NOT_RUNNING" if not lock else lock_process
            return StatusRow(
                identity, "NOT_STARTED", process_state, latest.name, phase,
                exclusions, last_update, updated_at, reason,
            )
        # A live preflight is not yet a scientific STARTED file state. A dead,
        # unterminated owner is exposed explicitly instead of guessed as active.
        if phase in {"COMPLETE", "FAILED", "EXCLUDED"}:
            file_state = "FAILED"
            reason = reason if reason != "-" else "INVALID_PRE_SCIENTIFIC_TERMINAL_STATE"
        else:
            file_state = "NOT_STARTED"
        return StatusRow(
            identity, file_state, process_state, latest.name, phase, exclusions,
            last_update, updated_at, reason,
        )

    scientific = consumed[0]
    scientific_state = _read_json(scientific / "state.json") or {}
    phase = str(scientific_state.get("phase", "SCIENTIFIC_STARTED"))
    progress = _read_json(scientific / "progress.json") or {}
    last_update = str(progress.get("last_update", scientific_state.get("last_update", 0)))
    updated_at = str(progress.get("updated_at", scientific_state.get("updated_at", "-")))
    failure = _read_json(scientific / "failure.json")
    if failure is not None or phase == "FAILED":
        return StatusRow(
            identity, "FAILED", "NOT_RUNNING" if not lock else lock_process,
            scientific.name, phase, exclusions, last_update,
            str((failure or {}).get("failed_at", updated_at)),
            str((failure or {}).get("reason_code", scientific_state.get("reason_code", "-"))),
        )
    if phase == "COMPLETE":
        try:
            selected = resolve_complete_attempt(runs_root, identity)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            return StatusRow(
                identity, "FAILED", "NOT_RUNNING", scientific.name, phase,
                exclusions, last_update, updated_at,
                f"COMPLETE_INTEGRITY_ERROR:{type(error).__name__}",
            )
        completion = _read_json(selected / "complete.json") or {}
        return StatusRow(
            identity, "COMPLETE", "NOT_RUNNING", selected.name, phase, exclusions,
            last_update, str(completion.get("completed_at", updated_at)), "-",
        )
    return StatusRow(
        identity, "STARTED", process_state, scientific.name, phase, exclusions,
        last_update, updated_at, "-",
    )


def status_rows(runs_root: Path) -> tuple[StatusRow, ...]:
    return tuple(inspect_run(runs_root, identity) for identity in planned_identities())


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[1] / "runs"
    parser.add_argument("--runs-root", type=Path, default=default_root)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    rows = status_rows(arguments.runs_root.resolve())
    print(
        f"{'RUN':<52} {'FILE_STATUS':<12} {'PROCESS':<14} {'ATTEMPT':<12} "
        f"{'PHASE':<16} {'EXCL':<5} {'UPDATE':<9} {'UPDATED_AT':<25} REASON"
    )
    print(
        f"{'-' * 52} {'-' * 12} {'-' * 14} {'-' * 12} {'-' * 16} "
        f"{'-' * 5} {'-' * 9} {'-' * 25} {'-' * 30}"
    )
    counts = {state: 0 for state in ("NOT_STARTED", "STARTED", "COMPLETE", "FAILED")}
    for row in rows:
        counts[row.status] += 1
        print(
            f"{row.identity.name:<52} {row.status:<12} {row.process_state:<14} "
            f"{row.latest_attempt:<12} {row.attempt_phase:<16} {row.exclusions:<5} "
            f"{row.last_update:<9} {row.updated_at:<25} {row.reason}"
        )
    print()
    print("TOTAL 72 | " + " | ".join(f"{state} {counts[state]}" for state in counts))
    print(f"RESULTS {arguments.runs_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
