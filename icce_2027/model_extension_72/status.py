"""Read-only attempt and process status; no score aggregation or interpretation."""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Sequence

from leakage_72.src.status import inspect_run

from .core import MODELS, SUITE_ROOT, UPDATES, identities


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, help="show one model's 36 identities")
    arguments = parser.parse_args(argv)
    selected = tuple(
        identity for identity in identities()
        if arguments.model is None or identity.model_name == arguments.model
    )
    counts: Counter[str] = Counter()
    for identity in selected:
        row = inspect_run(SUITE_ROOT / "runs", identity)
        counts[row.status] += 1
        print(
            f"{identity.name:<66} {row.status:<12} {row.process_state:<13} "
            f"{row.last_update:>5}/{UPDATES} {row.attempt_phase:<15} {row.reason}"
        )
    print(
        f"TOTAL {len(selected)} | "
        + " | ".join(f"{status} {counts[status]}" for status in ("NOT_STARTED", "STARTED", "COMPLETE", "FAILED"))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
