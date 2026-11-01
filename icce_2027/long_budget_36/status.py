"""Read-only run/progress status; no performance aggregation."""
from __future__ import annotations
from collections import Counter
from leakage_72.src.status import inspect_run
from .core import SUITE_ROOT, UPDATES, identities


def main() -> int:
    counts = Counter()
    for identity in identities():
        row = inspect_run(SUITE_ROOT / "runs", identity)
        counts[row.status] += 1
        print(f"{identity.name:<51} {row.status:<12} {row.process_state:<13} "
              f"{row.last_update:>5}/{UPDATES} {row.attempt_phase:<15} {row.reason}")
    print("TOTAL 36 | " + " | ".join(f"{k} {counts[k]}" for k in ("NOT_STARTED", "STARTED", "COMPLETE", "FAILED")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
