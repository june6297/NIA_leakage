"""Generate and check manual direct-Python catalogues without launching training."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUITE_ROOT = Path(__file__).resolve().parent
COMMAND_ROOT = SUITE_ROOT / "operator_commands"
CONDITIONS = ("adjacent", "embargo_1000ms", "w_excluded")
FOLDS = (0, 1, 2, 3)
SEEDS = (17, 29, 41)
GPUS = (0, 1, 2, 3)
MODES = ("foreground", "nohup")
CONDA_SETUP = "source /home/choi/anaconda3/etc/profile.d/conda.sh && conda activate nia"
RUNNER = "icce_2027.long_budget_36.runner"
RELATIVE_ROOT = "icce_2027/long_budget_36"


def planned_identities() -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (condition, fold, seed)
        for condition in CONDITIONS
        for fold in FOLDS
        for seed in SEEDS
    )


def command(condition: str, fold: int, seed: int, gpu: int, mode: str) -> str:
    if (condition, fold, seed) not in planned_identities():
        raise ValueError("identity must belong to the fixed 36-run matrix")
    if type(gpu) is not int or gpu not in GPUS:
        raise ValueError(f"gpu must be one of {GPUS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    basename = f"long10k_{condition}_fold{fold}_seed{seed}"
    setup = f"cd {PROJECT_ROOT.as_posix()} && {CONDA_SETUP} && "
    if mode == "nohup":
        setup += f"mkdir -p {RELATIVE_ROOT}/logs && "
    environment = (
        f"CUDA_VISIBLE_DEVICES={gpu} CUBLAS_WORKSPACE_CONFIG=:4096:8 "
        "PYTHONDONTWRITEBYTECODE=1 "
    )
    launcher = "nohup python" if mode == "nohup" else "python"
    result = (
        f"{setup}{environment}{launcher} -u -m {RUNNER} "
        f"--config {RELATIVE_ROOT}/configs/{condition}_fold{fold}.yaml "
        f"--seed {seed} --physical-gpu {gpu}"
    )
    if mode == "nohup":
        result += f" >> {RELATIVE_ROOT}/logs/{basename}.out 2>&1 < /dev/null &"
    return result


def catalog(mode: str, gpu: int) -> tuple[str, ...]:
    return tuple(command(*identity, gpu, mode) for identity in planned_identities())


def validate_catalog(payload: str, mode: str, gpu: int | None = None) -> dict[str, int]:
    """Accept reordered worklists and GPU edits, requiring each identity exactly once."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if gpu is not None and (type(gpu) is not int or gpu not in GPUS):
        raise ValueError(f"gpu must be one of {GPUS}")
    rows = [row.strip() for row in payload.splitlines() if row.strip() and not row.startswith("#")]
    if len(rows) != 36:
        raise ValueError(f"expected 36 commands, found {len(rows)}")
    identities: set[tuple[str, int, int]] = set()
    logs: set[str] = set()
    for row in rows:
        parsed = re.search(
            r"--config icce_2027/long_budget_36/configs/"
            r"(adjacent|embargo_1000ms|w_excluded)_fold([0-3])\.yaml "
            r"--seed (17|29|41) --physical-gpu ([0-3])(?: |$)",
            row,
        )
        if parsed is None:
            raise ValueError("invalid config, seed, or numeric physical GPU binding")
        condition, fold_text, seed_text, gpu_text = parsed.groups()
        identity = (condition, int(fold_text), int(seed_text))
        selected_gpu = int(gpu_text)
        if gpu is not None and selected_gpu != gpu:
            raise ValueError(f"expected physical GPU {gpu}")
        if row != command(*identity, selected_gpu, mode):
            raise ValueError("command drift: only row order and matching GPU numbers are editable")
        if identity in identities:
            raise ValueError(f"duplicate identity: {identity}")
        identities.add(identity)
        if mode == "nohup":
            log_path = row.split(" >> ", 1)[1].split(" 2>&1", 1)[0]
            if log_path in logs:
                raise ValueError(f"duplicate log path: {log_path}")
            logs.add(log_path)
    if identities != set(planned_identities()):
        raise ValueError("command matrix does not match the frozen 36 identities")
    return {"commands": len(rows), "identities": len(identities), "log_paths": len(logs)}


def _payload(mode: str, gpu: int, *, editable: bool = False) -> str:
    comment = (
        "# MANUAL COMMAND CATALOGUE: copy ONE selected line into a terminal.\n"
        "# Do not execute/source this entire file. No automatic scheduling is provided.\n"
        "# Each command sets /ssd1/choi/nia_develop and activates conda nia.\n"
        "# GPU allocation, ordering, and concurrency are managed by the operator.\n"
    )
    if editable:
        comment += (
            "# Editable worklist: default GPU 0. Change BOTH CUDA_VISIBLE_DEVICES and\n"
            "# --physical-gpu to the same integer 0, 1, 2, or 3; keep one row per identity.\n"
        )
    else:
        comment += f"# Complete 36-run {mode} examples for physical GPU {gpu}.\n"
    return comment + "\n" + "\n".join(catalog(mode, gpu)) + "\n"


def write_catalogues(output_root: Path = COMMAND_ROOT) -> tuple[Path, ...]:
    """Write canonical examples; preserve and validate existing operator worklists."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    produced: list[Path] = []
    for mode in MODES:
        for gpu in GPUS:
            path = output_root / f"python_{mode}_gpu{gpu}_36.txt"
            payload = _payload(mode, gpu)
            validate_catalog(payload, mode, gpu)
            if path.exists() and path.read_text(encoding="utf-8") != payload:
                raise FileExistsError(f"refusing to overwrite a modified catalogue: {path}")
            if not path.exists():
                path.write_text(payload, encoding="utf-8")
            produced.append(path)
        worklist = output_root / f"python_{mode}_36.txt"
        if worklist.exists():
            validate_catalog(worklist.read_text(encoding="utf-8"), mode)
        else:
            worklist.write_text(_payload(mode, 0, editable=True), encoding="utf-8")
        produced.append(worklist)
    return tuple(produced)


def check_catalogues(output_root: Path = COMMAND_ROOT) -> dict[str, dict[str, int]]:
    checked: dict[str, dict[str, int]] = {}
    for mode in MODES:
        for gpu in GPUS:
            path = Path(output_root) / f"python_{mode}_gpu{gpu}_36.txt"
            checked[path.name] = validate_catalog(path.read_text(encoding="utf-8"), mode, gpu)
        path = Path(output_root) / f"python_{mode}_36.txt"
        checked[path.name] = validate_catalog(path.read_text(encoding="utf-8"), mode)
    return checked


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="write command text files only")
    action.add_argument("--check", action="store_true", help="validate command files without running them")
    arguments = parser.parse_args(argv)
    if arguments.write:
        for path in write_catalogues():
            print(path)
    elif arguments.check:
        for name, counts in check_catalogues().items():
            print(f"PASS {name}: {counts['identities']} identities")
    else:
        print("Manual command generator: --write or --check; training=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
