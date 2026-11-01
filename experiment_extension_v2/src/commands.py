"""Generate literal direct-Python command catalogues; never launch a process."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence

from .common import CORE_ROOT, PROJECT_ROOT
from .identity import RunIdentity, planned_extension_identities
from .launch_manifest import launch_row, verify_launch_manifest


GPUS = (0, 1, 2, 3)
CONDA_SETUP = "source /home/choi/anaconda3/etc/profile.d/conda.sh && conda activate nia"


def _config(identity: RunIdentity) -> str:
    return (
        Path("core222_extension_v2/configs") / identity.selector.relative_config_path
    ).as_posix()


def foreground(identity: RunIdentity, gpu: int) -> str:
    return (
        f"cd {PROJECT_ROOT.as_posix()} && {CONDA_SETUP} && "
        f"CUDA_VISIBLE_DEVICES={gpu} CUBLAS_WORKSPACE_CONFIG=:4096:8 "
        "PYTHONDONTWRITEBYTECODE=1 python -u -m core222_extension_v2.src.runner "
        f"--config {_config(identity)} --seed {identity.seed} --physical-gpu {gpu}"
    )


def nohup(identity: RunIdentity, gpu: int) -> str:
    return (
        f"cd {PROJECT_ROOT.as_posix()} && {CONDA_SETUP} && "
        "mkdir -p core222_extension_v2/logs && "
        f"CUDA_VISIBLE_DEVICES={gpu} CUBLAS_WORKSPACE_CONFIG=:4096:8 "
        "PYTHONDONTWRITEBYTECODE=1 nohup python -u -m "
        "core222_extension_v2.src.runner "
        f"--config {_config(identity)} --seed {identity.seed} --physical-gpu {gpu} "
        f">> {identity.log_path.as_posix()} 2>&1 &"
    )


def catalog(mode: str, gpu: int) -> tuple[str, ...]:
    verify_launch_manifest()
    if gpu not in GPUS:
        raise ValueError(f"gpu must be one of {GPUS}")
    renderer = foreground if mode == "foreground" else nohup if mode == "nohup" else None
    if renderer is None:
        raise ValueError("mode must be foreground or nohup")
    rows = tuple(renderer(identity, gpu) for identity in planned_extension_identities())
    if len(rows) != 150 or len(set(rows)) != 150:
        raise RuntimeError("command catalogue must contain 150 unique literal commands")
    forbidden = ("GPU_ID", "<GPU>", "--physical-gpu N", "CUDA_VISIBLE_DEVICES=N")
    if any(token in row for token in forbidden for row in rows):
        raise RuntimeError("placeholder entered a literal command catalogue")
    for identity, row in zip(planned_extension_identities(), rows):
        config_path = PROJECT_ROOT / _config(identity)
        launch_row(identity, config_path)
        if (
            f"CUDA_VISIBLE_DEVICES={gpu}" not in row
            or f"--physical-gpu {gpu}" not in row
            or f"--seed {identity.seed}" not in row
        ):
            raise RuntimeError("GPU/seed command binding changed")
    return rows


def validate_operator_schedule(rows: Sequence[str]) -> dict[str, object]:
    """Validate an editable mixed-GPU nohup worklist without freezing its bytes."""

    verify_launch_manifest()
    identities = {identity.name: identity for identity in planned_extension_identities()}
    expected_suite_ids = {identity.suite_id for identity in identities.values()}
    observed: list[str] = []
    gpu_counts = {gpu: 0 for gpu in GPUS}
    pattern = re.compile(
        r"CUDA_VISIBLE_DEVICES=(?P<visible>[0-3]).*?"
        r"--config (?P<config>\S+) --seed (?P<seed>17|29|41) "
        r"--physical-gpu (?P<physical>[0-3]) >> (?P<log>\S+) 2>&1 &$"
    )
    for index, raw in enumerate(rows, start=1):
        row = raw.strip()
        if not row:
            continue
        match = pattern.search(row)
        if match is None:
            raise ValueError(f"invalid nohup operator command at line {index}")
        visible = int(match.group("visible"))
        physical = int(match.group("physical"))
        if visible != physical:
            raise ValueError(f"GPU mismatch at line {index}")
        log_path = Path(match.group("log"))
        name = log_path.stem
        identity = identities.get(name)
        if identity is None:
            raise ValueError(f"unknown identity log at line {index}: {log_path}")
        expected_config = _config(identity)
        if (
            match.group("config") != expected_config
            or int(match.group("seed")) != identity.seed
            or log_path.as_posix() != identity.log_path.as_posix()
        ):
            raise ValueError(f"config/seed/log binding mismatch at line {index}")
        launch_row(identity, PROJECT_ROOT / expected_config)
        if row != nohup(identity, physical):
            raise ValueError(
                f"only the paired GPU numbers may differ from the canonical "
                f"nohup command at line {index}"
            )
        observed.append(identity.suite_id)
        gpu_counts[physical] += 1
    if len(observed) != len(set(observed)):
        raise ValueError("operator schedule identities must be unique")
    if len(observed) != 150 or set(observed) != expected_suite_ids:
        missing = len(expected_suite_ids - set(observed))
        raise ValueError(
            "operator schedule must contain the complete canonical 150-identity "
            f"set (observed={len(observed)}, missing={missing})"
        )
    return {
        "status": "PASS",
        "identity_count": len(observed),
        "gpu_counts": gpu_counts,
        "scientific_source": False,
    }


def write_catalogues(
    output_root: Path = CORE_ROOT / "operator_commands",
) -> tuple[Path, ...]:
    root = output_root.resolve()
    if root != (CORE_ROOT / "operator_commands").resolve():
        raise ValueError(
            "command output must remain in core222_extension_v2/operator_commands"
        )
    root.mkdir(parents=True, exist_ok=True)
    produced: list[Path] = []
    for mode in ("foreground", "nohup"):
        for gpu in GPUS:
            path = root / f"python_{mode}_gpu{gpu}_150.txt"
            payload = "\n".join(catalog(mode, gpu)) + "\n"
            if path.exists() and path.read_text(encoding="utf-8") != payload:
                raise FileExistsError(f"refusing to overwrite drifted command catalogue: {path}")
            path.write_text(payload, encoding="utf-8")
            produced.append(path)
    editable = root / "python_nohup_editable_150.txt"
    editable_payload = "\n".join(catalog("nohup", 0)) + "\n"
    if editable.exists() and editable.read_text(encoding="utf-8") != editable_payload:
        raise FileExistsError(
            "editable operator worklist already exists; preserving user GPU assignments"
        )
    if not editable.exists():
        editable.write_text(editable_payload, encoding="utf-8")
    produced.append(editable)
    return tuple(produced)


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--validate", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    if arguments.write:
        for path in write_catalogues():
            print(path)
    elif arguments.validate is not None:
        path = arguments.validate.resolve()
        operator_root = (CORE_ROOT / "operator_commands").resolve()
        if path.parent != operator_root or path.is_symlink() or not path.is_file():
            raise ValueError("operator schedule must be one regular file in operator_commands")
        result = validate_operator_schedule(path.read_text(encoding="utf-8").splitlines())
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            "DRY COMMAND GENERATOR: 8 catalogues plus one editable worklist; "
            "operator files are outside scientific freeze; training=false"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
