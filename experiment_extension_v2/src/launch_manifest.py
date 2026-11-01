"""GPU-independent immutable launch inventory for all v2 identities."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from leakage_72.src.io_utils import canonical_json_sha256, sha256_file, utc_now

from .common import CORE_ROOT, PROJECT_ROOT
from .configuration import discover_config_paths, validate_config_catalog
from .identity import SUITE_NAMESPACE, RunIdentity, planned_extension_identities


LAUNCH_MANIFEST = CORE_ROOT / "contracts" / "launch_manifest.json"
RUNNER_MODULE = "core222_extension_v2.src.runner"


class LaunchManifestError(RuntimeError):
    """Raised when immutable identity/config/output binding drifts."""


def _strict_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise LaunchManifestError(f"non-finite JSON constant in {path}: {value}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in pairs:
            if key in output:
                raise LaunchManifestError(f"duplicate JSON key in {path}: {key!r}")
            output[key] = value
        return output

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise LaunchManifestError(f"cannot read launch manifest: {error}") from error
    if type(value) is not dict:
        raise LaunchManifestError("launch manifest root must be one object")
    return value


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _row(identity: RunIdentity, config_path: Path) -> dict[str, Any]:
    base: dict[str, Any] = {
        "suite_id": identity.suite_id,
        "name": identity.name,
        "identity": identity.as_dict(),
        "config_path": _relative(config_path),
        "config_sha256": sha256_file(config_path),
        "run_relative_path": (
            Path("core222_extension_v2/runs") / identity.relative_directory
        ).as_posix(),
        "log_relative_path": identity.log_path.as_posix(),
    }
    return {**base, "row_canonical_sha256": canonical_json_sha256(base)}


def expected_launch_payload(*, created_at: str) -> dict[str, Any]:
    configs = validate_config_catalog(discover_config_paths(CORE_ROOT / "configs"))
    by_selector = {config.full_tuple: config for config in configs}
    rows: list[dict[str, Any]] = []
    for identity in planned_extension_identities():
        config = by_selector.get(identity.full_tuple[:-1])
        if config is None or config.source_path is None:
            raise LaunchManifestError(f"canonical config missing for {identity.name}")
        rows.append(_row(identity, config.source_path))
    if len(rows) != 150 or len({row["suite_id"] for row in rows}) != 150:
        raise LaunchManifestError("launch inventory must contain 150 unique suite ids")
    if len({row["log_relative_path"] for row in rows}) != 150:
        raise LaunchManifestError("launch inventory must contain 150 unique logs")
    payload = {
        "schema_version": "2.0",
        "suite_namespace": SUITE_NAMESPACE,
        "created_at": created_at,
        "runner_module": RUNNER_MODULE,
        "identity_count": len(rows),
        "gpu_is_scientific_coordinate": False,
        "operator_schedule_is_scientific_source": False,
        "rows": rows,
        "rows_canonical_sha256": canonical_json_sha256(rows),
    }
    return payload


def write_launch_manifest(path: Path = LAUNCH_MANIFEST) -> Path:
    target = path.resolve()
    if target != LAUNCH_MANIFEST.resolve():
        raise LaunchManifestError("launch manifest must use the canonical v2 path")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = expected_launch_payload(created_at=utc_now())
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    try:
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as error:
        raise FileExistsError(f"launch manifest is append-only: {target}") from error
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    verify_launch_manifest(target)
    return target


def verify_launch_manifest(path: Path = LAUNCH_MANIFEST) -> dict[str, Any]:
    source = path.resolve()
    if source != LAUNCH_MANIFEST.resolve() or source.is_symlink() or not source.is_file():
        raise LaunchManifestError("canonical launch manifest is missing or unsafe")
    observed = _strict_json(source)
    if set(observed) != {
        "schema_version",
        "suite_namespace",
        "created_at",
        "runner_module",
        "identity_count",
        "gpu_is_scientific_coordinate",
        "operator_schedule_is_scientific_source",
        "rows",
        "rows_canonical_sha256",
    }:
        raise LaunchManifestError("launch manifest root schema changed")
    created_at = observed.get("created_at")
    if type(created_at) is not str or not created_at:
        raise LaunchManifestError("launch manifest timestamp is invalid")
    expected = expected_launch_payload(created_at=created_at)
    if observed != expected:
        raise LaunchManifestError("launch manifest differs from code/config identities")
    return {
        "path": _relative(source),
        "size_bytes": source.stat().st_size,
        "sha256": sha256_file(source),
        "identity_count": 150,
        "rows_canonical_sha256": observed["rows_canonical_sha256"],
        "gpu_is_scientific_coordinate": False,
        "operator_schedule_is_scientific_source": False,
    }


def launch_row(identity: RunIdentity, config_path: Path) -> dict[str, Any]:
    manifest = _strict_json(LAUNCH_MANIFEST)
    expected = _row(identity, config_path.resolve())
    matches = [row for row in manifest.get("rows", []) if row.get("suite_id") == identity.suite_id]
    if matches != [expected]:
        raise LaunchManifestError(f"launch row mismatch for {identity.name}")
    return dict(matches[0])


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    if arguments.write:
        print(write_launch_manifest())
    else:
        print(json.dumps(verify_launch_manifest(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LAUNCH_MANIFEST",
    "LaunchManifestError",
    "launch_row",
    "verify_launch_manifest",
    "write_launch_manifest",
]
