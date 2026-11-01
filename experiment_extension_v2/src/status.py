"""File-backed status for the 150 extension identities only."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from leakage_72.src.status import inspect_run

from .common import CORE_ROOT
from .identity import planned_extension_identities


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=CORE_ROOT / "runs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    runs_root = arguments.runs_root.resolve()
    canonical = (CORE_ROOT / "runs").resolve()
    if runs_root != canonical:
        raise ValueError("status may inspect only core222_extension_v2/runs")
    rows = tuple(inspect_run(runs_root, identity) for identity in planned_extension_identities())
    counts = {state: 0 for state in ("NOT_STARTED", "STARTED", "COMPLETE", "FAILED")}
    print(
        f"{'RUN':<78} {'FILE_STATUS':<12} {'PROCESS':<14} {'ATTEMPT':<12} "
        f"{'PHASE':<18} {'UPDATE':<9} REASON"
    )
    for row in rows:
        counts[row.status] += 1
        print(
            f"{row.identity.name:<78} {row.status:<12} {row.process_state:<14} "
            f"{row.latest_attempt:<12} {row.attempt_phase:<18} "
            f"{row.last_update:<9} {row.reason}"
        )
    print(
        "TOTAL 150 | "
        + " | ".join(f"{state} {counts[state]}" for state in counts)
    )
    print(f"RESULTS {runs_root}")
    print("PROTECTED_MINIMAL72_RESULTS_ACCESSED false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
