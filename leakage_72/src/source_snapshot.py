"""Create a recoverable, no-overwrite snapshot of the exact runner source.

The archive contains exactly the paths returned by
``provenance.project_source_hashes``.  The manifest is deliberately outside the
archive, so it can bind the completed archive SHA-256 without a circular hash.
Neither output is published until the staged archive and manifest have both
been verified.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from .io_utils import canonical_json_sha256, sha256_file
from .provenance import project_source_hashes


DEFAULT_ARCHIVE = Path("leakage_72/evidence/source_snapshot.tar")
DEFAULT_MANIFEST = Path("leakage_72/evidence/source_snapshot_manifest.json")


def _project_relative(project_root: Path, path: Path, *, label: str) -> str:
    try:
        relative = path.resolve().relative_to(project_root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} must be inside the project root") from error
    if not relative.parts or ".." in relative.parts:
        raise ValueError(f"unsafe {label}: {path}")
    return relative.as_posix()


def _regular_source(project_root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"unsafe source snapshot member: {relative}")
    source = project_root / relative
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"source snapshot member is not a regular file: {relative}")
    try:
        source.resolve().relative_to(project_root.resolve())
    except ValueError as error:
        raise ValueError(f"source snapshot member escapes project root: {relative}") from error
    return source


def _write_archive(
    path: Path,
    *,
    project_root: Path,
    source_hashes: Mapping[str, str],
) -> None:
    """Write a deterministic uncompressed tar containing only regular files."""

    with path.open("xb") as raw:
        with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for relative, expected_sha256 in sorted(source_hashes.items()):
                source = _regular_source(project_root, relative)
                payload = source.read_bytes()
                if hashlib.sha256(payload).hexdigest() != expected_sha256:
                    raise RuntimeError(f"source changed while snapshotting: {relative}")
                member = tarfile.TarInfo(name=relative)
                member.size = len(payload)
                member.mode = 0o444
                member.mtime = 0
                member.uid = 0
                member.gid = 0
                member.uname = ""
                member.gname = ""
                archive.addfile(member, io.BytesIO(payload))
        raw.flush()
        os.fsync(raw.fileno())


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def verify_snapshot_pair(
    project_root: Path,
    *,
    archive_path: Path,
    manifest_path: Path,
    expected_source_hashes: Mapping[str, str] | None = None,
    expected_archive_relative: str | None = None,
) -> dict[str, Any]:
    """Verify the same immutable-snapshot contract consumed by ``budget.py``."""

    root = project_root.resolve()
    if archive_path.is_symlink():
        raise ValueError("source snapshot archive is missing or unsafe")
    if manifest_path.is_symlink():
        raise ValueError("source snapshot manifest is missing or unsafe")
    archive = archive_path.resolve()
    manifest_file = manifest_path.resolve()
    if not archive.is_file():
        raise ValueError("source snapshot archive is missing or unsafe")
    if not manifest_file.is_file():
        raise ValueError("source snapshot manifest is missing or unsafe")
    observed_archive_relative = _project_relative(root, archive, label="archive")
    archive_relative = expected_archive_relative or observed_archive_relative
    _project_relative(root, manifest_file, label="manifest")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("source snapshot manifest is invalid JSON") from error
    if not isinstance(manifest, dict):
        raise ValueError("source snapshot manifest must be an object")
    source_hashes = (
        dict(expected_source_hashes)
        if expected_source_hashes is not None
        else project_source_hashes(root)
    )
    source_identity = canonical_json_sha256(source_hashes)
    archive_sha256 = sha256_file(archive)
    if (
        manifest.get("schema_version") != "1.0"
        or manifest.get("source_files_sha256") != source_hashes
        or manifest.get("source_identity_sha256") != source_identity
        or manifest.get("archive_path") != archive_relative
        or manifest.get("archive_sha256") != archive_sha256
    ):
        raise ValueError("source snapshot manifest/archive binding differs")

    with tarfile.open(archive, mode="r:*") as handle:
        member_list = handle.getmembers()
        members = {member.name: member for member in member_list}
        if len(members) != len(member_list) or set(members) != set(source_hashes):
            raise ValueError("source snapshot archive must contain exactly the source inventory")
        for relative, expected_sha256 in source_hashes.items():
            member = members[relative]
            if (
                Path(member.name).is_absolute()
                or ".." in Path(member.name).parts
                or not member.isfile()
                or member.issym()
                or member.islnk()
            ):
                raise ValueError(f"unsafe source snapshot archive member: {relative}")
            extracted = handle.extractfile(member)
            if extracted is None:
                raise ValueError(f"cannot read source snapshot archive member: {relative}")
            digest = hashlib.sha256()
            for block in iter(lambda: extracted.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != expected_sha256:
                raise ValueError(f"source snapshot member hash differs: {relative}")
    return {
        "status": "PASS",
        "source_files_sha256": source_hashes,
        "source_identity_sha256": source_identity,
        "archive_path": archive_relative,
        "archive_sha256": archive_sha256,
        "manifest_path": _project_relative(root, manifest_file, label="manifest"),
        "manifest_sha256": sha256_file(manifest_file),
    }


def _publish_no_overwrite(staged: Path, destination: Path) -> None:
    """Hard-link a staged file so an existing destination is never replaced."""

    os.link(staged, destination)


def create_source_snapshot(
    project_root: Path,
    *,
    archive_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Stage, verify, and publish one coherent source archive/manifest pair."""

    root = project_root.resolve()
    if archive_path.is_symlink() or manifest_path.is_symlink():
        raise ValueError("source snapshot destinations must not be symbolic links")
    archive = archive_path.parent.resolve() / archive_path.name
    manifest_file = manifest_path.parent.resolve() / manifest_path.name
    archive_relative = _project_relative(root, archive, label="archive")
    _project_relative(root, manifest_file, label="manifest")
    if archive == manifest_file:
        raise ValueError("archive and manifest paths must differ")
    if archive.parent != manifest_file.parent:
        raise ValueError("archive and manifest must share one publication directory")
    archive.parent.mkdir(parents=True, exist_ok=True)
    for output in (archive, manifest_file):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"source snapshot output already exists: {output}")

    source_hashes = project_source_hashes(root)
    source_identity = canonical_json_sha256(source_hashes)
    published: list[tuple[Path, tuple[int, int]]] = []
    with tempfile.TemporaryDirectory(prefix=".source_snapshot.", dir=archive.parent) as name:
        staging = Path(name)
        staged_archive = staging / archive.name
        staged_manifest = staging / manifest_file.name
        _write_archive(
            staged_archive,
            project_root=root,
            source_hashes=source_hashes,
        )
        archive_sha256 = sha256_file(staged_archive)
        manifest = {
            "schema_version": "1.0",
            "source_files_sha256": source_hashes,
            "source_identity_sha256": source_identity,
            "archive_path": archive_relative,
            "archive_sha256": archive_sha256,
        }
        _write_manifest(staged_manifest, manifest)
        verify_snapshot_pair(
            root,
            archive_path=staged_archive,
            manifest_path=staged_manifest,
            expected_source_hashes=source_hashes,
            expected_archive_relative=archive_relative,
        )
        if project_source_hashes(root) != source_hashes:
            raise RuntimeError("project source changed before snapshot publication")
        try:
            for staged, destination in (
                (staged_archive, archive),
                (staged_manifest, manifest_file),
            ):
                identity = (staged.stat().st_dev, staged.stat().st_ino)
                _publish_no_overwrite(staged, destination)
                published.append((destination, identity))
            directory_descriptor = os.open(archive.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        except BaseException:
            # Roll back only links proven to have been created from this private
            # staging directory. Never unlink a pre-existing or raced-in file.
            for destination, identity in reversed(published):
                try:
                    observed = destination.stat()
                    if (observed.st_dev, observed.st_ino) == identity:
                        destination.unlink()
                except FileNotFoundError:
                    pass
            raise

    verified = verify_snapshot_pair(
        root,
        archive_path=archive,
        manifest_path=manifest_file,
        expected_source_hashes=source_hashes,
    )
    verified["source_freeze"] = {
        "status": "FROZEN",
        "method": "immutable_snapshot",
        "source_identity_sha256": verified["source_identity_sha256"],
        "archive_format": "tar",
        "snapshot_manifest_path": verified["manifest_path"],
        "snapshot_manifest_sha256": verified["manifest_sha256"],
        "snapshot_archive_path": verified["archive_path"],
        "snapshot_archive_sha256": verified["archive_sha256"],
    }
    return verified


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--describe",
        action="store_true",
        help="describe the contract without writing an archive or manifest",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    if arguments.describe:
        print(
            json.dumps(
                {
                    "archive_members": "exact_project_source_hashes",
                    "archive_format": "tar",
                    "manifest_outside_archive": True,
                    "no_overwrite": True,
                    "training": False,
                    "cuda_access": False,
                    "corpus_access": False,
                },
                sort_keys=True,
            )
        )
        return 0
    root = arguments.project_root.resolve()
    archive = arguments.archive
    manifest = arguments.manifest
    if not archive.is_absolute():
        archive = root / archive
    if not manifest.is_absolute():
        manifest = root / manifest
    result = create_source_snapshot(
        root,
        archive_path=archive,
        manifest_path=manifest,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_ARCHIVE",
    "DEFAULT_MANIFEST",
    "create_source_snapshot",
    "verify_snapshot_pair",
]
