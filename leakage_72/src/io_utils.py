"""Small deterministic I/O helpers used by the experiment runner."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sequence_sha256(values: Iterable[str]) -> str:
    """Hash a support as a canonical order-insensitive set-like sequence."""

    digest = hashlib.sha256()
    for value in sorted(str(item) for item in values):
        payload = value.encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def ordered_sequence_sha256(values: Iterable[str]) -> str:
    """Hash values in their supplied order for sampler-layout provenance."""

    digest = hashlib.sha256()
    for item in values:
        payload = str(item).encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_gzip_jsonl(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    compresslevel: int = 6,
) -> None:
    """Atomically write deterministic gzip-compressed JSON Lines.

    ``mtime=0`` prevents a wall-clock timestamp from changing the artifact hash.
    The caller retains only compact summaries, never logits or dense masks.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as raw_handle:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                compresslevel=compresslevel,
                fileobj=raw_handle,
                mtime=0,
            ) as compressed:
                for row in rows:
                    payload = json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    compressed.write(payload + b"\n")
            raw_handle.flush()
            os.fsync(raw_handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_gzip_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load an integrity-checked gzip JSONL artifact containing JSON objects."""

    output: list[dict[str, Any]] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL row {line_number} is not an object")
                output.append(value)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read gzip JSONL: {path}") from error
    if not output:
        raise ValueError(f"gzip JSONL is empty: {path}")
    return output


class AtomicGzipJsonlWriter:
    """Incremental deterministic JSONL writer with atomic publication.

    This is used for per-frame/component evaluation summaries so memory remains
    bounded by one evaluation batch even on the full confirmatory support.
    """

    def __init__(self, path: Path, *, compresslevel: int = 6) -> None:
        self.path = path
        self.compresslevel = compresslevel
        self._temporary: Path | None = None
        self._raw: Any = None
        self._gzip: gzip.GzipFile | None = None
        self.rows_written = 0

    def __enter__(self) -> "AtomicGzipJsonlWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
        )
        self._temporary = Path(temporary_name)
        self._raw = os.fdopen(descriptor, "wb")
        self._gzip = gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=self.compresslevel,
            fileobj=self._raw,
            mtime=0,
        )
        return self

    def write(self, row: Mapping[str, Any]) -> None:
        if self._gzip is None:
            raise RuntimeError("gzip JSONL writer is not open")
        payload = json.dumps(
            row,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self._gzip.write(payload + b"\n")
        self.rows_written += 1

    def __exit__(self, error_type: Any, error: Any, traceback: Any) -> None:
        assert self._temporary is not None and self._raw is not None
        try:
            if self._gzip is not None:
                self._gzip.close()
            if error_type is None:
                self._raw.flush()
                os.fsync(self._raw.fileno())
        finally:
            self._raw.close()
        if error_type is None:
            self._temporary.replace(self.path)
        else:
            self._temporary.unlink(missing_ok=True)
        self._gzip = None
        self._raw = None


def atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def snapshot_hashes(paths: Iterable[Path], *, relative_to: Path) -> dict[str, str]:
    output: dict[str, str] = {}
    for path in sorted((item.resolve() for item in paths), key=lambda item: str(item)):
        output[path.relative_to(relative_to.resolve()).as_posix()] = sha256_file(path)
    return output
