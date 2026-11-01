"""Write and validate manual Python command lists; never launch a process."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUITE_ROOT = Path(__file__).resolve().parent
COMMAND_ROOT = SUITE_ROOT / "operator_commands"
MODELS = ("segformer_b0", "unet_resnet50")
CONDITIONS = ("adjacent", "embargo_1000ms", "w_excluded")
FOLDS = (0, 1, 2, 3)
SEEDS = (17, 29, 41)
GPUS = (0, 1, 2, 3)
MODES = ("foreground", "nohup")
CONDA_SETUP = "source /home/choi/anaconda3/etc/profile.d/conda.sh && conda activate nia"
RUNNER = "icce_2027.model_extension_72.runner"
RELATIVE_ROOT = "icce_2027/model_extension_72"


def planned_identities(model_name: str | None = None) -> tuple[tuple[str, str, int, int], ...]:
    if model_name is not None and model_name not in MODELS:
        raise ValueError(f"model_name must be one of {MODELS}")
    models = MODELS if model_name is None else (model_name,)
    return tuple(
        (model, condition, fold, seed)
        for model in models
        for condition in CONDITIONS
        for fold in FOLDS
        for seed in SEEDS
    )


def command(model_name: str, condition: str, fold: int, seed: int, gpu: int, mode: str) -> str:
    if type(fold) is not int or type(seed) is not int:
        raise ValueError("fold and seed must be literal integers")
    if (model_name, condition, fold, seed) not in planned_identities():
        raise ValueError("identity must belong to the fixed 72-run matrix")
    if type(gpu) is not int or gpu not in GPUS:
        raise ValueError(f"gpu must be one of {GPUS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    basename = f"rgb10k_{model_name}_{condition}_fold{fold}_seed{seed}"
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
        f"--config {RELATIVE_ROOT}/configs/{model_name}/{condition}_fold{fold}.yaml "
        f"--seed {seed} --physical-gpu {gpu}"
    )
    if mode == "nohup":
        result += f" >> {RELATIVE_ROOT}/logs/{basename}.out 2>&1 < /dev/null &"
    return result


def catalog(mode: str, gpu: int, model_name: str | None = None) -> tuple[str, ...]:
    return tuple(command(*identity, gpu, mode) for identity in planned_identities(model_name))


def validate_catalog(
    payload: str, mode: str, gpu: int | None = None, model_name: str | None = None,
) -> dict[str, int]:
    """Allow row reordering and matching GPU edits; require the complete matrix."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if gpu is not None and (type(gpu) is not int or gpu not in GPUS):
        raise ValueError(f"gpu must be one of {GPUS}")
    expected = set(planned_identities(model_name))
    rows = [
        row.strip() for row in payload.splitlines()
        if row.strip() and not row.lstrip().startswith("#")
    ]
    if len(rows) != len(expected):
        raise ValueError(f"expected {len(expected)} commands, found {len(rows)}")
    identities: set[tuple[str, str, int, int]] = set()
    logs: set[str] = set()
    for row in rows:
        parsed = re.search(
            r"--config icce_2027/model_extension_72/configs/"
            r"(segformer_b0|unet_resnet50)/"
            r"(adjacent|embargo_1000ms|w_excluded)_fold([0-3])\.yaml "
            r"--seed (17|29|41) --physical-gpu ([0-3])(?: |$)",
            row,
        )
        if parsed is None:
            raise ValueError("invalid model, selector, seed, or physical GPU binding")
        model, condition, fold_text, seed_text, gpu_text = parsed.groups()
        identity = (model, condition, int(fold_text), int(seed_text))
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
    if identities != expected:
        raise ValueError("command matrix does not match the frozen identities")
    return {"commands": len(rows), "identities": len(identities), "log_paths": len(logs)}


def _payload(mode: str, gpu: int, model_name: str | None = None, *, editable: bool = False) -> str:
    size = len(planned_identities(model_name))
    comment = (
        "# MANUAL COMMAND CATALOGUE: copy ONE selected line into a terminal.\n"
        "# Do not execute/source this entire file. No automatic scheduling is provided.\n"
        "# Every row sets /ssd1/choi/nia_develop and activates conda nia.\n"
        "# The operator chooses GPU allocation, ordering, and concurrency.\n"
        "# The combined 72-run list and per-model 36-run lists contain the SAME identities.\n"
    )
    if editable:
        comment += (
            "# Editable worklist: default GPU 0. Change BOTH CUDA_VISIBLE_DEVICES and\n"
            "# --physical-gpu to the same integer 0, 1, 2, or 3; keep one row per identity.\n"
        )
    else:
        comment += f"# Complete {size}-run {mode} examples for physical GPU {gpu}.\n"
    return comment + "\n" + "\n".join(catalog(mode, gpu, model_name)) + "\n"


def _catalogue_groups(output_root: Path) -> tuple[tuple[Path, str | None, int], ...]:
    return ((output_root, None, 72),) + tuple(
        (output_root / model_name, model_name, 36) for model_name in MODELS
    )


def write_catalogues(output_root: Path = COMMAND_ROOT) -> tuple[Path, ...]:
    """Preserve operator worklists and refuse to overwrite modified fixed examples."""
    produced: list[Path] = []
    for directory, model_name, size in _catalogue_groups(Path(output_root)):
        directory.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            for gpu in GPUS:
                path = directory / f"python_{mode}_gpu{gpu}_{size}.txt"
                payload = _payload(mode, gpu, model_name)
                validate_catalog(payload, mode, gpu, model_name)
                if path.exists() and path.read_text(encoding="utf-8") != payload:
                    raise FileExistsError(f"refusing to overwrite a modified catalogue: {path}")
                if not path.exists():
                    path.write_text(payload, encoding="utf-8")
                produced.append(path)
            worklist = directory / f"python_{mode}_{size}.txt"
            if worklist.exists():
                validate_catalog(worklist.read_text(encoding="utf-8"), mode, model_name=model_name)
            else:
                worklist.write_text(_payload(mode, 0, model_name, editable=True), encoding="utf-8")
            produced.append(worklist)
    return tuple(produced)


def check_catalogues(output_root: Path = COMMAND_ROOT) -> dict[str, dict[str, int]]:
    output_root = Path(output_root)
    checked: dict[str, dict[str, int]] = {}
    for directory, model_name, size in _catalogue_groups(output_root):
        for mode in MODES:
            for gpu in GPUS:
                path = directory / f"python_{mode}_gpu{gpu}_{size}.txt"
                checked[path.relative_to(output_root).as_posix()] = validate_catalog(
                    path.read_text(encoding="utf-8"), mode, gpu, model_name,
                )
            path = directory / f"python_{mode}_{size}.txt"
            checked[path.relative_to(output_root).as_posix()] = validate_catalog(
                path.read_text(encoding="utf-8"), mode, model_name=model_name,
            )
    return checked


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="write command text files only")
    action.add_argument("--check", action="store_true", help="validate command files without executing")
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
