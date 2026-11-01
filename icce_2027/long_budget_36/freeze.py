"""Automatic integrity checks for the isolated, approved follow-up."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import hashlib
import tarfile
from pathlib import Path

from leakage_72.src.io_utils import canonical_json_sha256, sha256_file, snapshot_hashes
from .core import PROJECT_ROOT, SUITE_ROOT, UPDATES, config_catalog, load_common

FREEZE_PATH = SUITE_ROOT / "decisions/freeze.json"


def runtime_signature() -> dict:
    return {
        "python": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "torch", "torchvision", "pandas", "scipy", "Pillow", "PyYAML")},
    }


def source_hashes() -> dict:
    paths = [PROJECT_ROOT / "icce_2027/__init__.py", PROJECT_ROOT / "leakage_72/__init__.py",
             PROJECT_ROOT / "leakage_72/frozen_assets.json", PROJECT_ROOT / "protocol/upstream_binding.json",
             SUITE_ROOT / "PROTOCOL.md", SUITE_ROOT / "README.md"]
    paths += list(SUITE_ROOT.glob("*.py"))
    paths += list((SUITE_ROOT / "tests").rglob("*.py"))
    paths += list((SUITE_ROOT / "configs").rglob("*.yaml"))
    paths += list((PROJECT_ROOT / "leakage_72/src").rglob("*.py"))
    paths += list((PROJECT_ROOT / "leakage_72/configs").rglob("*.yaml"))
    for p in paths:
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"unsafe/missing scientific source: {p}")
    return snapshot_hashes(sorted(set(paths)), relative_to=PROJECT_ROOT)


def read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or unsafe evidence: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected evidence object: {path}")
    return value


def verify_snapshot(path: Path, expected: dict) -> None:
    """Check the exact archived file inventory and bytes, without extracting."""
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != set(expected):
            raise ValueError("source archive inventory mismatch")
        for member in members:
            if not member.isfile():
                raise ValueError("source archive may contain only regular files")
            stream = archive.extractfile(member)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != expected[member.name]:
                raise ValueError(f"source archive content mismatch: {member.name}")


def verify_freeze() -> dict:
    config_catalog()
    common = load_common()
    record = read_json(FREEZE_PATH)
    if record.get("gate") != "PASS" or record.get("optimizer_updates") != UPDATES or record.get("run_count") != 36:
        raise ValueError("long-budget preparation freeze is incomplete")
    if record.get("source_sha256") != source_hashes():
        raise ValueError("scientific source/config drift since long-budget freeze")
    if record.get("common_canonical_sha256") != canonical_json_sha256(common.raw):
        raise ValueError("common recipe differs from freeze")
    if record.get("runtime") != runtime_signature():
        raise ValueError("Python/package runtime differs from verified preparation")
    expected_paths = {"evidence/preflight.json", "evidence/cuda_smoke.json", "evidence/tests.json", "evidence/source_snapshot.tar.gz"}
    if set(record.get("evidence_sha256", {})) != expected_paths:
        raise ValueError("preparation evidence inventory is incomplete")
    for relative, digest in record["evidence_sha256"].items():
        path = SUITE_ROOT / relative
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"preparation evidence drift: {relative}")
    verify_snapshot(SUITE_ROOT / "evidence/source_snapshot.tar.gz", record["source_sha256"])
    preflight = read_json(SUITE_ROOT / "evidence/preflight.json")
    smoke = read_json(SUITE_ROOT / "evidence/cuda_smoke.json")
    tests = read_json(SUITE_ROOT / "evidence/tests.json")
    if preflight.get("status") != "PASS" or len(preflight.get("runs", {})) != 36:
        raise ValueError("all 36 preflight identities must pass")
    if smoke.get("status") != "PASS" or smoke.get("corpus_access") is not False or smoke.get("shape") != [16, 3, 480, 640]:
        raise ValueError("production-shape synthetic CUDA evidence is required")
    if tests.get("status") != "PASS" or tests.get("failures") != 0 or tests.get("errors") != 0 or tests.get("tests", 0) < 1:
        raise ValueError("contract tests did not pass")
    return record
