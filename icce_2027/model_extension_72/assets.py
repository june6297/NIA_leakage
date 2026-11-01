"""Lightweight offline asset verification; deliberately does not import torch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ASSET_ROOT = Path(__file__).resolve().parent / "assets"
MANIFEST_PATH = ASSET_ROOT / "manifest.json"


def verify_assets() -> dict[str, dict[str, Any]]:
    """Return verified per-model provenance or fail on missing/drifting assets.

    Relative asset paths resolve against assets/, absolute paths refer to the
    already pinned local pretrained cache. No remote fetching is performed.
    """
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "1.0" or manifest.get("network_download_allowed") is not False:
        raise ValueError("Unexpected model asset manifest contract")
    if set(manifest["models"]) != {"segformer_b0", "unet_resnet50"}:
        raise ValueError("Expected exactly the two frozen RGB model families")
    verified: dict[str, dict[str, Any]] = {}
    for name, spec in manifest["models"].items():
        record = {key: value for key, value in spec.items() if key != "files"}
        record["files"] = []
        for source in spec["files"]:
            path = Path(source["path"])
            path = path if path.is_absolute() else ASSET_ROOT / path
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Pinned regular model asset missing; no runtime download: {path}")
            if path.stat().st_size != source["size_bytes"]:
                raise ValueError(f"Model asset size drift: {path}")
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != source["sha256"]:
                raise ValueError(f"Model asset SHA256 drift: {path}")
            record["files"].append({**source, "path": str(path.resolve()), "verified": True})
        verified[name] = record
    return verified


__all__ = ["ASSET_ROOT", "MANIFEST_PATH", "verify_assets"]
