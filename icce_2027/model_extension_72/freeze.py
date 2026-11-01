"""Bind the new model suite to checked assets, source, runtime and evidence."""
from __future__ import annotations

import importlib.metadata
import platform
import sys
from pathlib import Path

from leakage_72.src.io_utils import canonical_json_sha256, sha256_file, snapshot_hashes
from icce_2027.long_budget_36.freeze import read_json, verify_snapshot
from .core import PROJECT_ROOT, SUITE_ROOT, MODELS, UPDATES, config_catalog, common_hashes

FREEZE_PATH = SUITE_ROOT / "decisions/freeze.json"
EVIDENCE_PATHS = {
    "evidence/preflight.json", "evidence/cuda_smoke.json", "evidence/tests.json",
    "evidence/source_snapshot.tar.gz",
}


def runtime_signature() -> dict:
    return {
        "python": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "packages": {name: importlib.metadata.version(name) for name in (
            "numpy", "torch", "torchvision", "pandas", "scipy", "Pillow", "PyYAML",
            "transformers", "safetensors", "huggingface-hub", "tokenizers",
        )},
    }


def source_hashes() -> dict:
    paths = [PROJECT_ROOT / "icce_2027/__init__.py", PROJECT_ROOT / "leakage_72/__init__.py",
             PROJECT_ROOT / "leakage_72/frozen_assets.json", PROJECT_ROOT / "protocol/upstream_binding.json",
             SUITE_ROOT / "PROTOCOL.md", SUITE_ROOT / "README.md", SUITE_ROOT / "assets/manifest.json"]
    paths += list(SUITE_ROOT.glob("*.py"))
    paths += list((SUITE_ROOT / "tests").rglob("*.py"))
    paths += list((SUITE_ROOT / "configs").rglob("*.yaml"))
    paths += list((SUITE_ROOT / "assets").glob("*.md"))
    paths += list((SUITE_ROOT / "assets").glob("*.json"))
    paths += list((SUITE_ROOT / "assets").glob("*LICENSE*"))
    paths += list((PROJECT_ROOT / "leakage_72/src").rglob("*.py"))
    paths += list((PROJECT_ROOT / "leakage_72/configs").rglob("*.yaml"))
    paths += list((PROJECT_ROOT / "icce_2027/long_budget_36").glob("*.py"))
    paths += [PROJECT_ROOT / "icce_2027/long_budget_36/evidence/preflight.json"]
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"unsafe/missing scientific source: {path}")
    return snapshot_hashes(sorted(set(paths)), relative_to=PROJECT_ROOT)


def verify_freeze() -> dict:
    from .assets import verify_assets
    config_catalog()
    record = read_json(FREEZE_PATH)
    if (record.get("gate"), record.get("optimizer_updates"), record.get("run_count")) != ("PASS", UPDATES, 72):
        raise ValueError("model-suite preparation freeze is incomplete")
    if record.get("models") != list(MODELS):
        raise ValueError("model inventory differs from freeze")
    if record.get("source_sha256") != source_hashes():
        raise ValueError("scientific source/config drift since model-suite freeze")
    if record.get("common_canonical_sha256") != common_hashes():
        raise ValueError("common recipes differ from freeze")
    if record.get("runtime") != runtime_signature():
        raise ValueError("Python/package runtime differs from verified preparation")
    if record.get("model_assets") != verify_assets():
        raise ValueError("model initialization assets differ from freeze")
    if set(record.get("evidence_sha256", {})) != EVIDENCE_PATHS:
        raise ValueError("preparation evidence inventory is incomplete")
    for relative, digest in record["evidence_sha256"].items():
        path = SUITE_ROOT / relative
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"preparation evidence drift: {relative}")
    verify_snapshot(SUITE_ROOT / "evidence/source_snapshot.tar.gz", record["source_sha256"])
    preflight = read_json(SUITE_ROOT / "evidence/preflight.json")
    smoke = read_json(SUITE_ROOT / "evidence/cuda_smoke.json")
    tests = read_json(SUITE_ROOT / "evidence/tests.json")
    if preflight.get("status") != "PASS" or len(preflight.get("runs", {})) != 72:
        raise ValueError("all 72 preflight identities must pass")
    if smoke.get("status") != "PASS" or set(smoke.get("models", {})) != set(MODELS):
        raise ValueError("both models require synthetic CUDA evidence")
    for row in smoke["models"].values():
        if row.get("status") != "PASS" or row.get("corpus_access") is not False or row.get("shape") != [16, 3, 480, 640]:
            raise ValueError("production-shape synthetic CUDA evidence is required")
        if set(row.get("initialization_by_seed", {})) != {str(s) for s in (17, 29, 41)}:
            raise ValueError("seed initialization evidence is incomplete")
    if tests.get("status") != "PASS" or tests.get("failures") != 0 or tests.get("errors") != 0 or tests.get("tests", 0) < 1:
        raise ValueError("contract tests did not pass")
    return record
