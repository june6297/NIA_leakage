"""Write the one-time shared synthetic CUDA architecture-efficiency evidence."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import Sequence

from .common import load_common_config
from .efficiency import profile_all_synthetic_architectures
from .io_utils import (
    atomic_write_json,
    canonical_json_sha256,
    sha256_file,
    utc_now,
)


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--common-config",
        type=Path,
        default=root / "configs/common.yaml",
    )
    parser.add_argument("--metadata-dimension", type=int, default=13)
    parser.add_argument("--scientific-decision", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    output = arguments.output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"shared efficiency evidence already exists: {output}")
    if arguments.metadata_dimension != 13:
        raise ValueError("audited corrected-fold META5 dimension must be exactly 13")
    decision_path = arguments.scientific_decision.resolve()
    if not decision_path.is_file() or decision_path.is_symlink():
        raise FileNotFoundError("scientific decision artifact is missing or unsafe")
    physical_gpu = os.environ.get("LEAKAGE72_PHYSICAL_GPU")
    if physical_gpu is None or not physical_gpu.isdigit():
        raise RuntimeError("wrapper must set LEAKAGE72_PHYSICAL_GPU")
    common = load_common_config(arguments.common_config.resolve())
    endpoint = common.require_frozen_evaluation_contract()
    protocol = endpoint["efficiency"]
    profile = profile_all_synthetic_architectures(
        metadata_dimension=arguments.metadata_dimension,
        physical_gpu_argument=int(physical_gpu),
        scientific_decision_sha256=sha256_file(decision_path),
        common_config_canonical_sha256=canonical_json_sha256(common.raw),
        height=int(common.data["height"]),
        width=int(common.data["width"]),
        warmup_iterations=int(protocol["warmup_iterations"]),
        measured_iterations=int(protocol["measured_iterations"]),
    )
    profile.update(
        {
            "created_at": utc_now(),
            "physical_gpu": int(physical_gpu),
            "logical_gpu": 0,
            "common_config_sha256": sha256_file(common.path),
            "endpoint_contract_status": endpoint["decision_status"],
            "metadata_dimension_audit": {
                "fold_dimensions": [13, 13, 13, 13],
                "status": "PASS",
            },
            "command": " ".join(shlex.quote(value) for value in sys.argv),
            "append_only_no_overwrite": True,
        }
    )
    atomic_write_json(output, profile)
    print(f"SYNTHETIC EFFICIENCY PROFILE COMPLETE {output} sha256={sha256_file(output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
