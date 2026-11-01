"""Canonical suite identities and append-only execution-attempt ownership."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import uuid
import fcntl
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .io_utils import atomic_write_json, utc_now


SEEDS = (17, 29, 41)
LEAKAGE_CONDITIONS = ("adjacent", "embargo_1000ms", "w_excluded")
CORRECTED_INPUTS = ("rgb", "rgb_meta5", "rgb_global_ir")
FOLDS = (0, 1, 2, 3)
ATTEMPT_PATTERN = re.compile(r"attempt_(\d{4})$")


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    """Create one immutable control record; never replace an existing record."""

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


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid append-only control record: {path}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected object control record: {path}")
    return value


def _process_start_ticks(pid: int) -> str | None:
    """Return Linux process start ticks, which disambiguate PID reuse."""

    try:
        # Everything after the final ')' begins at proc-stat field 3;
        # starttime is field 22, hence offset 19 in this tail.
        tail = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1]
        fields = tail.split()
        return fields[19]
    except (OSError, IndexError):
        return None


def owner_process_state(owner: Mapping[str, Any]) -> str:
    """Report process state independently from file/scientific run state."""

    if owner.get("hostname") != socket.gethostname():
        return "UNKNOWN_REMOTE"
    pid = owner.get("pid")
    expected = owner.get("process_start_ticks")
    if type(pid) is not int or not isinstance(expected, str):
        return "UNKNOWN"
    observed = _process_start_ticks(pid)
    return "RUNNING" if observed == expected else "NOT_RUNNING"


@dataclass(frozen=True, order=True)
class RunIdentity:
    family: str
    variant: str
    fold: int
    seed: int

    def __post_init__(self) -> None:
        variants = {
            "leakage": LEAKAGE_CONDITIONS,
            "corrected": CORRECTED_INPUTS,
        }
        if self.family not in variants:
            raise ValueError(f"Unknown run family: {self.family}")
        if self.variant not in variants[self.family]:
            raise ValueError(f"Invalid {self.family} variant: {self.variant}")
        if self.fold not in FOLDS:
            raise ValueError(f"Fold must be one of {FOLDS}: {self.fold}")
        if self.seed not in SEEDS:
            raise ValueError(f"Seed must be one of {SEEDS}: {self.seed}")

    @property
    def name(self) -> str:
        return f"{self.family}_{self.variant}_fold{self.fold}_seed{self.seed}"

    @property
    def suite_id(self) -> str:
        digest = hashlib.sha256(
            json.dumps(
                {
                    "family": self.family,
                    "variant": self.variant,
                    "fold": self.fold,
                    "seed": self.seed,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
        return f"l72-{digest}"

    @property
    def relative_directory(self) -> Path:
        """Human-readable scientific suite path (attempts live beneath it)."""

        return Path(self.family) / self.variant / f"fold{self.fold}" / f"seed{self.seed}"

    @property
    def log_path(self) -> Path:
        return Path("leakage_72/logs") / f"{self.name}.out"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "variant": self.variant,
            "fold": self.fold,
            "seed": self.seed,
        }


@dataclass
class AttemptReservation:
    """Exclusive launch ownership for one new, from-scratch attempt."""

    identity: RunIdentity
    suite_directory: Path
    attempt_directory: Path
    attempt_id: str
    lock_path: Path
    lock_token: str
    released: bool = False

    def release(self) -> None:
        if self.released:
            return
        guard_path = self.suite_directory / ".launch_guard"
        with guard_path.open("a+b") as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
            try:
                current = _read_json(self.lock_path)
            except RuntimeError:
                current = {}
            if current.get("lock_token") == self.lock_token:
                self.lock_path.unlink(missing_ok=True)
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
        self.released = True

    def __enter__(self) -> "AttemptReservation":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


def planned_identities() -> tuple[RunIdentity, ...]:
    rows: list[RunIdentity] = []
    for family, variants in (
        ("leakage", LEAKAGE_CONDITIONS),
        ("corrected", CORRECTED_INPUTS),
    ):
        for variant in variants:
            for fold in FOLDS:
                for seed in SEEDS:
                    rows.append(RunIdentity(family, variant, fold, seed))
    identities = tuple(rows)
    if len(identities) != 72 or len(set(identities)) != 72:
        raise RuntimeError("The frozen experiment matrix must contain 72 unique runs")
    return identities


def attempt_directories(suite_directory: Path) -> tuple[Path, ...]:
    attempts_root = suite_directory / "attempts"
    if not attempts_root.is_dir():
        return ()
    rows: list[tuple[int, Path]] = []
    for path in attempts_root.iterdir():
        match = ATTEMPT_PATTERN.fullmatch(path.name)
        if match is None or path.is_symlink() or not path.is_dir():
            raise RuntimeError(f"Unsafe or unexpected attempt entry: {path}")
        rows.append((int(match.group(1)), path))
    rows.sort()
    return tuple(path for _, path in rows)


def _terminal_phase(attempt: Path) -> str | None:
    state_path = attempt / "state.json"
    if not state_path.is_file():
        return None
    try:
        phase = _read_json(state_path).get("phase")
    except RuntimeError:
        return "CORRUPT"
    return phase if isinstance(phase, str) else "CORRUPT"


def _exclude_abandoned_pre_scientific(attempt: Path) -> None:
    """Preserve a dead pre-update attempt and make its exclusion explicit."""

    if (attempt / "scientific_start.json").exists():
        return
    now = utc_now()
    reason = {
        "schema_version": "1.0",
        "attempt_id": attempt.name,
        "excluded_at": now,
        "reason_code": "ABANDONED_BEFORE_FIRST_OPTIMIZER_UPDATE",
        "reason_detail": "owner process ended before scientific identity consumption",
        "scientific_identity_consumed": False,
        "retry_eligible_from_scratch": True,
        "excluded_from_analysis": True,
    }
    try:
        _exclusive_json(attempt / "exclusion.json", reason)
    except FileExistsError:
        pass
    if not (attempt / "failure.json").exists():
        _exclusive_json(
            attempt / "failure.json",
            {
                **reason,
                "failed_at": now,
                "error_type": "AbandonedProcess",
                "message": reason["reason_detail"],
            },
        )
    atomic_write_json(
        attempt / "state.json",
        {
            "schema_version": "2.0",
            "attempt_id": attempt.name,
            "phase": "EXCLUDED",
            "last_update": 0,
            "updated_at": now,
            "reason_code": reason["reason_code"],
            "scientific_identity_consumed": False,
        },
    )


def _acquire_lock(suite_directory: Path, identity: RunIdentity) -> tuple[Path, str]:
    lock_path = suite_directory / ".launch_lock.json"
    token = uuid.uuid4().hex
    owner = {
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "process_start_ticks": _process_start_ticks(os.getpid()),
    }
    payload = {
        "schema_version": "1.0",
        "suite_id": identity.suite_id,
        "lock_token": token,
        "created_at": utc_now(),
        "owner": owner,
    }
    guard_path = suite_directory / ".launch_guard"
    with guard_path.open("a+b") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        for _ in range(2):
            try:
                _exclusive_json(lock_path, payload)
                fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
                return lock_path, token
            except FileExistsError:
                lock = _read_json(lock_path)
                stale_token = lock.get("lock_token")
                if owner_process_state(lock.get("owner", {})) == "RUNNING":
                    raise FileExistsError(
                        f"Run launch already active and will not be duplicated: {suite_directory}"
                    )
                active_attempt = lock.get("attempt_id")
                if isinstance(active_attempt, str):
                    candidate = suite_directory / "attempts" / active_attempt
                    if candidate.is_dir() and not (candidate / "scientific_start.json").exists():
                        _exclude_abandoned_pre_scientific(candidate)
                else:
                    # Cover the narrow crash window between immutable attempt creation
                    # and binding its id into the lock record.
                    candidates = attempt_directories(suite_directory)
                    if candidates:
                        candidate = candidates[-1]
                        descriptor = _read_json(candidate / "attempt.json")
                        if (
                            owner_process_state(descriptor.get("owner", {})) != "RUNNING"
                            and not (candidate / "scientific_start.json").exists()
                        ):
                            _exclude_abandoned_pre_scientific(candidate)
                # Guard locking serializes stale recovery. Re-read the token as a
                # second fail-closed check before removing the dead owner's record.
                current = _read_json(lock_path)
                if current.get("lock_token") != stale_token:
                    raise RuntimeError("launch lock changed during stale-owner recovery")
                lock_path.unlink(missing_ok=True)
    raise RuntimeError(f"Could not acquire launch ownership: {suite_directory}")


def claim_run_attempt(
    runs_root: Path,
    identity: RunIdentity,
    *,
    physical_gpu: int,
) -> AttemptReservation:
    """Claim a new append-only attempt without permitting scientific retries.

    Pre-update excluded attempts do not consume the scientific identity. Once
    ``scientific_start.json`` exists, every later launch is refused regardless of
    whether that attempt completed or failed. Resume and warm-start have no seam.
    """

    suite_directory = runs_root.resolve() / identity.relative_directory
    suite_directory.mkdir(parents=True, exist_ok=True)
    suite_record = suite_directory / "suite.json"
    expected_identity = identity.as_dict()
    if not suite_record.exists():
        try:
            _exclusive_json(
                suite_record,
                {
                    "schema_version": "1.0",
                    "suite_id": identity.suite_id,
                    "run_identity": expected_identity,
                    "attempt_policy": "fresh_attempt_until_first_optimizer_update",
                    "scientific_identity_consumption": "before_first_optimizer_step",
                    "resume": False,
                    "warm_start": False,
                    "created_at": utc_now(),
                },
            )
        except FileExistsError:
            pass
    descriptor = _read_json(suite_record)
    if (
        descriptor.get("suite_id") != identity.suite_id
        or descriptor.get("run_identity") != expected_identity
        or descriptor.get("resume") is not False
        or descriptor.get("warm_start") is not False
    ):
        raise RuntimeError(f"Suite identity descriptor mismatch: {suite_record}")

    attempts_root = suite_directory / "attempts"
    attempts_root.mkdir(exist_ok=True)
    lock_path, lock_token = _acquire_lock(suite_directory, identity)
    try:
        existing = attempt_directories(suite_directory)
        consumed = [path for path in existing if (path / "scientific_start.json").is_file()]
        if consumed:
            raise FileExistsError(
                "Scientific run identity is already consumed; resume/retry is prohibited: "
                f"{consumed[0]}"
            )
        unterminated = [
            path for path in existing if _terminal_phase(path) not in {"EXCLUDED"}
        ]
        if unterminated:
            raise RuntimeError(f"Unresolved prior attempt blocks a new launch: {unterminated[0]}")
        next_number = (
            max(int(ATTEMPT_PATTERN.fullmatch(path.name).group(1)) for path in existing) + 1
            if existing
            else 1
        )
        attempt_id = f"attempt_{next_number:04d}"
        attempt_directory = attempts_root / attempt_id
        os.mkdir(attempt_directory)
        owner = {
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "process_start_ticks": _process_start_ticks(os.getpid()),
        }
        _exclusive_json(
            attempt_directory / "attempt.json",
            {
                "schema_version": "1.0",
                "suite_id": identity.suite_id,
                "attempt_id": attempt_id,
                "run_identity": expected_identity,
                "created_at": utc_now(),
                "physical_gpu_argument": physical_gpu,
                "fresh_initialization_required": True,
                "resume": False,
                "warm_start": False,
                "owner": owner,
            },
        )
        # Bind the active lock to its attempt after the attempt record is durable.
        lock = _read_json(lock_path)
        lock["attempt_id"] = attempt_id
        atomic_write_json(lock_path, lock)
        return AttemptReservation(
            identity=identity,
            suite_directory=suite_directory,
            attempt_directory=attempt_directory,
            attempt_id=attempt_id,
            lock_path=lock_path,
            lock_token=lock_token,
        )
    except BaseException:
        try:
            current = _read_json(lock_path)
        except RuntimeError:
            current = {}
        if current.get("lock_token") == lock_token:
            lock_path.unlink(missing_ok=True)
        raise


def assert_unique_identities(identities: Iterable[RunIdentity]) -> None:
    values = tuple(identities)
    if len(values) != len(set(values)):
        raise ValueError("Duplicate run identity")


__all__ = [
    "AttemptReservation",
    "RunIdentity",
    "assert_unique_identities",
    "attempt_directories",
    "claim_run_attempt",
    "owner_process_state",
    "planned_identities",
]
