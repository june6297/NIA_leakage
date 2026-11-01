"""Fail-closed run phases, progress, failure records, and completion markers."""

from __future__ import annotations

import csv
import json
import os
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping

from .io_utils import (
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    sha256_file,
    utc_now,
)
from .run_identity import RunIdentity


ALLOWED_TRANSITIONS = {
    None: {"PREPARE"},
    "PREPARE": {"CUDA_PREFLIGHT", "FAILED", "EXCLUDED"},
    "CUDA_PREFLIGHT": {"TRAINING", "FAILED", "EXCLUDED"},
    "TRAINING": {"CHECKPOINT", "FAILED", "EXCLUDED"},
    "CHECKPOINT": {"VALIDATION", "FAILED"},
    "VALIDATION": {"EVALUATION", "FAILED"},
    "EVALUATION": {"COMPLETE", "FAILED"},
    "COMPLETE": set(),
    "FAILED": set(),
    "EXCLUDED": set(),
}


def _read_attempt_record(directory: Path, identity: RunIdentity) -> dict[str, Any]:
    path = directory / "attempt.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Missing or invalid immutable attempt record: {path}") from error
    if (
        not isinstance(value, dict)
        or value.get("run_identity") != identity.as_dict()
        or value.get("suite_id") != identity.suite_id
        or value.get("attempt_id") != directory.name
        or value.get("resume") is not False
        or value.get("warm_start") is not False
    ):
        raise ValueError(f"Attempt identity/prohibition mismatch: {path}")
    return value


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


class RunLifecycle:
    def __init__(self, directory: Path, identity: RunIdentity, total_updates: int):
        if not directory.is_dir():
            raise ValueError("Run directory must be atomically claimed before lifecycle start")
        if total_updates <= 0:
            raise ValueError("total_updates must be positive")
        self.directory = directory
        self.identity = identity
        attempt = _read_attempt_record(directory, identity)
        self.suite_id = str(attempt["suite_id"])
        self.attempt_id = str(attempt["attempt_id"])
        self.total_updates = total_updates
        self.phase: str | None = None
        self.last_update = 0
        self.transition("PREPARE")

    def transition(self, phase: str, **extra: Any) -> None:
        if phase not in ALLOWED_TRANSITIONS.get(self.phase, set()):
            raise RuntimeError(f"Invalid run phase transition: {self.phase} -> {phase}")
        now = utc_now()
        state: dict[str, Any] = {
            "schema_version": "2.0",
            "run": self.identity.name,
            "suite_id": self.suite_id,
            "attempt_id": self.attempt_id,
            "phase": phase,
            "last_update": self.last_update,
            "total_updates": self.total_updates,
            "updated_at": now,
            "scientific_identity_consumed": self.scientific_started,
        }
        state.update(extra)
        atomic_write_json(self.directory / "state.json", state)
        atomic_write_json(
            self.directory / "progress.json",
            {
                "run": self.identity.name,
                "suite_id": self.suite_id,
                "attempt_id": self.attempt_id,
                "phase": phase,
                "last_update": self.last_update,
                "total_updates": self.total_updates,
                "updated_at": now,
                "scientific_identity_consumed": self.scientific_started,
            },
        )
        append_jsonl(
            self.directory / "events.jsonl",
            {
                "event": "phase",
                **state,
            },
        )
        # In-memory phase advances only after both durable state files exist.  A
        # write failure therefore remains eligible for transition to FAILED.
        self.phase = phase

    def update(self, update: int, **extra: Any) -> None:
        if self.phase != "TRAINING":
            raise RuntimeError("Optimizer progress is valid only during TRAINING")
        if update <= self.last_update or update > self.total_updates:
            raise ValueError(f"Invalid optimizer update progression: {update}")
        self.last_update = update
        now = utc_now()
        payload: dict[str, Any] = {
            "run": self.identity.name,
            "suite_id": self.suite_id,
            "attempt_id": self.attempt_id,
            "phase": self.phase,
            "last_update": update,
            "total_updates": self.total_updates,
            "updated_at": now,
            "scientific_identity_consumed": self.scientific_started,
        }
        payload.update(extra)
        atomic_write_json(self.directory / "progress.json", payload)
        append_jsonl(
            self.directory / "events.jsonl",
            {"event": "progress", **payload},
        )

    @property
    def scientific_started(self) -> bool:
        return (self.directory / "scientific_start.json").is_file()

    def mark_scientific_start(self) -> None:
        """Consume the identity immediately before the first optimizer step."""

        if self.phase != "TRAINING" or self.last_update != 0:
            raise RuntimeError("Scientific start is valid only before optimizer update one")
        marker = {
            "schema_version": "1.0",
            "run": self.identity.name,
            "suite_id": self.suite_id,
            "attempt_id": self.attempt_id,
            "consumed_at": utc_now(),
            "consumption_boundary": "immediately_before_first_optimizer_step",
            "first_optimizer_update": 1,
            "resume": False,
            "warm_start": False,
        }
        _exclusive_json(self.directory / "scientific_start.json", marker)
        append_jsonl(
            self.directory / "events.jsonl",
            {"event": "scientific_identity_consumed", **marker},
        )

    def fail(self, error: BaseException, *, reason_code: str | None = None) -> None:
        if self.phase in {"COMPLETE", "FAILED", "EXCLUDED"}:
            return
        previous = self.phase
        consumed = self.scientific_started
        outcome = "FAILED" if consumed else "EXCLUDED"
        if reason_code is None:
            if previous == "PREPARE":
                reason_code = "PREPARE_PREFLIGHT_FAILURE"
            elif previous == "CUDA_PREFLIGHT":
                reason_code = "CUDA_PREFLIGHT_FAILURE"
            elif previous == "TRAINING" and not consumed:
                reason_code = "BEFORE_FIRST_OPTIMIZER_UPDATE_FAILURE"
            else:
                reason_code = "SCIENTIFIC_RUN_FAILURE"
        self.transition(
            outcome,
            failed_from=previous,
            error_type=type(error).__name__,
            reason_code=reason_code,
            retry_eligible_from_scratch=not consumed,
            excluded_from_analysis=not consumed,
        )
        failure = {
            "schema_version": "2.0",
            "run": self.identity.name,
            "suite_id": self.suite_id,
            "attempt_id": self.attempt_id,
            "failed_at": utc_now(),
            "failed_from": previous,
            "last_update": self.last_update,
            "error_type": type(error).__name__,
            "message": str(error),
            "reason_code": reason_code,
            "scientific_identity_consumed": consumed,
            "retry_eligible_from_scratch": not consumed,
            "excluded_from_analysis": not consumed,
            "traceback": "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        }
        _exclusive_json(
            self.directory / "failure.json",
            failure,
        )
        if not consumed:
            _exclusive_json(
                self.directory / "exclusion.json",
                {
                    "schema_version": "1.0",
                    "run": self.identity.name,
                    "suite_id": self.suite_id,
                    "attempt_id": self.attempt_id,
                    "excluded_at": failure["failed_at"],
                    "reason_code": reason_code,
                    "reason_detail": str(error),
                    "scientific_identity_consumed": False,
                    "retry_eligible_from_scratch": True,
                    "excluded_from_analysis": True,
                },
            )


def write_output_marker(directory: Path, relative_paths: Iterable[str]) -> None:
    rows: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for relative in sorted(relative_paths):
        if relative in seen:
            raise ValueError(f"Duplicate output marker path: {relative}")
        seen.add(relative)
        path = directory / relative
        try:
            path.resolve().relative_to(directory.resolve())
        except ValueError as error:
            raise ValueError(f"Unsafe output path: {relative}") from error
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Cannot complete without output: {path}")
        rows.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    atomic_write_csv(
        directory / "output_sha256.csv",
        ("path", "size_bytes", "sha256"),
        rows,
    )


def verify_output_marker(directory: Path) -> None:
    """Fail closed if a completion marker or any marked output has drifted."""

    marker = directory / "output_sha256.csv"
    with marker.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or set(rows[0]) != {"path", "size_bytes", "sha256"}:
        raise ValueError(f"Invalid output marker: {marker}")
    seen: set[str] = set()
    for row in rows:
        relative = row["path"]
        if relative in seen:
            raise ValueError(f"Duplicate marker path in {marker}: {relative}")
        seen.add(relative)
        candidate = directory / relative
        try:
            candidate.resolve().relative_to(directory.resolve())
        except ValueError as error:
            raise ValueError(f"Unsafe marker path: {relative}") from error
        if not candidate.is_file() or candidate.is_symlink():
            raise ValueError(f"Missing or unsafe marked output: {candidate}")
        if candidate.stat().st_size != int(row["size_bytes"]):
            raise ValueError(f"Output size drift: {candidate}")
        if sha256_file(candidate) != row["sha256"]:
            raise ValueError(f"Output hash drift: {candidate}")
    required = {
        "attempt.json",
        "scientific_start.json",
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
    }
    if not required.issubset(seen):
        raise ValueError(f"Output marker lacks required files: {sorted(required - seen)}")


def write_complete(directory: Path, lifecycle: RunLifecycle) -> None:
    if lifecycle.phase != "EVALUATION" or lifecycle.last_update != lifecycle.total_updates:
        raise RuntimeError("Completion requires terminal update and finished EVALUATION")
    if not lifecycle.scientific_started:
        raise RuntimeError("Completion requires a durable scientific-start marker")
    output_marker = directory / "output_sha256.csv"
    if output_marker.is_symlink() or not output_marker.is_file():
        raise RuntimeError("Completion requires the durable output hash marker first")
    _exclusive_json(
        directory / "complete.json",
        {
            "schema_version": "2.0",
            "run": lifecycle.identity.name,
            "suite_id": lifecycle.suite_id,
            "attempt_id": lifecycle.attempt_id,
            "completed_at": utc_now(),
            "terminal_update": lifecycle.total_updates,
            "checkpoint_rule": "fixed_update_terminal_checkpoint",
            "output_marker_path": "output_sha256.csv",
            "output_marker_size_bytes": output_marker.stat().st_size,
            "output_marker_sha256": sha256_file(output_marker),
            "scientific_identity_consumed": True,
            "resume": False,
            "warm_start": False,
        },
    )
    # Keep the lifecycle fail-able until the durable completion marker exists.
    lifecycle.transition("COMPLETE")


def record_claimed_prepare_failure(
    directory: Path,
    identity: RunIdentity,
    total_updates: int,
    error: BaseException,
) -> None:
    """Best-effort terminal record when lifecycle construction itself fails."""

    now = utc_now()
    attempt_id = directory.name
    state = {
        "schema_version": "2.0",
        "run": identity.name,
        "suite_id": identity.suite_id,
        "attempt_id": attempt_id,
        "phase": "EXCLUDED",
        "failed_from": "CLAIMED",
        "last_update": 0,
        "total_updates": total_updates,
        "updated_at": now,
        "error_type": type(error).__name__,
        "reason_code": "ATTEMPT_INITIALIZATION_FAILURE",
        "scientific_identity_consumed": False,
        "retry_eligible_from_scratch": True,
        "excluded_from_analysis": True,
    }
    atomic_write_json(directory / "state.json", state)
    atomic_write_json(directory / "progress.json", state)
    _exclusive_json(
        directory / "failure.json",
        {
            "schema_version": "2.0",
            "run": identity.name,
            "suite_id": identity.suite_id,
            "attempt_id": attempt_id,
            "failed_at": now,
            "failed_from": "CLAIMED",
            "last_update": 0,
            "error_type": type(error).__name__,
            "message": str(error),
            "reason_code": "ATTEMPT_INITIALIZATION_FAILURE",
            "scientific_identity_consumed": False,
            "retry_eligible_from_scratch": True,
            "excluded_from_analysis": True,
            "traceback": "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        },
    )
    _exclusive_json(
        directory / "exclusion.json",
        {
            "schema_version": "1.0",
            "run": identity.name,
            "suite_id": identity.suite_id,
            "attempt_id": attempt_id,
            "excluded_at": now,
            "reason_code": "ATTEMPT_INITIALIZATION_FAILURE",
            "reason_detail": str(error),
            "scientific_identity_consumed": False,
            "retry_eligible_from_scratch": True,
            "excluded_from_analysis": True,
        },
    )
