"""Read-only verification of the 72 completed model-replication runs.

Creates only a new analysis audit JSON. The completion API hashes every marked
output, including each terminal checkpoint, once per identity. CPU mmap loading
then inspects checkpoint metadata without model execution or GPU access.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch

from icce_2027.model_extension_72.core import PROJECT_ROOT, SUITE_ROOT, UPDATES, identities, load_common
from icce_2027.model_extension_72.freeze import FREEZE_PATH, verify_freeze
from leakage_72.src.io_utils import canonical_json_sha256, sha256_file
from leakage_72.src.manifests import FrozenRepository
from leakage_72.src.status import audit_attempt_history, resolve_complete_attempt


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    started = time.monotonic()
    frozen = verify_freeze()
    freeze_digest = sha256_file(FREEZE_PATH)
    preflight = read(SUITE_ROOT / "evidence/preflight.json")
    assets = FrozenRepository().verify()
    require(assets == preflight["frozen_assets"], "current upstream assets differ from frozen preflight")
    runs_root = SUITE_ROOT / "runs"
    report = {
        "schema_version": "1.0",
        "audit": "completed_icce_model_extension_72_integrity",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "freeze_verified": True,
        "freeze_created_at": frozen["created_at"],
        "freeze_sha256": freeze_digest,
        "frozen_source_files": len(frozen["source_sha256"]),
        "upstream_assets_verified": assets,
        "method": {
            "completion_api": "leakage_72.src.status.resolve_complete_attempt",
            "all_marked_output_sha256_checks_per_run": 1,
            "checkpoint_load": "torch.load CPU mmap; metadata/optimizer step inspection only",
            "training": False, "inference": False, "cuda_access": False,
            "original_results_modified": False,
        },
        "runs": [],
        "errors": [],
    }
    matched = {}
    expected_suite_paths = {runs_root / item.relative_directory for item in identities()}
    observed_suite_paths = {path.parent for path in runs_root.rglob("suite.json")}
    require(expected_suite_paths == observed_suite_paths, "unexpected or missing suite identities")
    for identity in identities():
        common = load_common(identity.model_name)
        try:
            # This is the ONLY whole-output hash pass for this identity.
            directory = resolve_complete_attempt(runs_root, identity)
            history = audit_attempt_history(runs_root, identity)
            suite = read(directory.parents[1] / "suite.json")
            require(suite["run_identity"] == identity.as_dict(), "suite identity drift")
            require(suite["suite_id"] == identity.suite_id, "suite id drift")
            completion = read(directory / "complete.json")
            state = read(directory / "state.json")
            progress = read(directory / "progress.json")
            summary = read(directory / "training/summary.json")
            sampler = read(directory / "sampler_provenance.json")
            model = read(directory / "model_provenance.json")
            provenance = read(directory / "provenance.json")
            split = read(directory / "split_contract.json")
            attempt = read(directory / "attempt.json")
            require(read(directory / "common_config.json") == common.raw, "common recipe drift")
            require(read(directory / "model_extension_freeze.json") == frozen, "per-run freeze drift")
            require(split == preflight["runs"][identity.name]["split"], "audited split drift")
            require(completion["terminal_update"] == state["last_update"] == progress["last_update"] == UPDATES, "terminal updates mismatch")
            require(summary["optimizer_updates"] == sampler["optimizer_updates"] == UPDATES, "training/sampler updates mismatch")
            require(summary["processed_samples"] == sampler["processed_samples"] == 160_000, "processed sample mismatch")
            require(summary["batch_size"] == sampler["batch_size"] == 16, "batch mismatch")
            require(summary["epochs_started"] == sampler["epochs_touched"] == 5, "epoch mismatch")
            require(summary["silent_batch_skip"] is False, "silent batch skip detected")
            require(summary["terminal_learning_rate"] == 0, "terminal learning rate mismatch")
            require(model["fresh_initialization"] is True and model["warm_start"] is False, "model initialization drift")
            require(attempt["fresh_initialization_required"] is True and attempt["resume"] is False and attempt["warm_start"] is False, "attempt initialization drift")
            require(completion["resume"] is False and completion["warm_start"] is False, "completion restart drift")
            require(provenance["run_identity"] == identity.as_dict(), "run provenance identity drift")
            require(provenance["freeze_sha256"] == freeze_digest, "run freeze hash mismatch")
            require(provenance["source"]["files_sha256"] == frozen["source_sha256"], "execution source drift")
            require(provenance["source"]["source_snapshot_sha256"] == frozen["evidence_sha256"]["evidence/source_snapshot.tar.gz"], "snapshot binding drift")
            require(provenance["configuration"]["common_canonical_sha256"] == canonical_json_sha256(common.raw), "recipe provenance drift")
            require(provenance["configuration"]["selector_sha256"] == sha256_file(Path(provenance["configuration"]["selector_path"])), "selector provenance drift")
            require(provenance["runtime"]["packages"] == frozen["runtime"]["packages"], "package version drift")
            require(provenance["runtime"]["python"] == frozen["runtime"]["python"], "Python version drift")
            require(provenance["runtime"]["cuda_visible_devices"] == str(provenance["runtime"]["physical_gpu_argument"]), "GPU binding mismatch")
            require(provenance["execution_attempt"]["fresh_initialization"] is True and provenance["execution_attempt"]["resume"] is False and provenance["execution_attempt"]["warm_start"] is False, "execution attempt provenance drift")
            require(model["initialization"]["sha256"] == next(asset["sha256"] for asset in preflight["model_assets"][identity.model_name]["files"] if "pretrained_weights" in asset["role"]), "ImageNet initialization hash drift")
            require(sampler["seed_binding"]["condition_in_seed"] is False, "condition enters sampler seed")
            require(sampler["seed_binding"]["model_seed"] == identity.seed and sampler["seed_binding"]["fold"] == identity.fold, "sampler seed/fold mismatch")
            checkpoint = torch.load(directory / "checkpoint/terminal.pt", map_location="cpu", mmap=True, weights_only=False)
            require(checkpoint["run"] == identity.name and checkpoint["terminal_update"] == UPDATES, "checkpoint identity/update mismatch")
            require(checkpoint["checkpoint_rule"] == "fixed_update_terminal_checkpoint", "checkpoint selection drift")
            require(checkpoint["pre_run_provenance"] == provenance, "checkpoint provenance mismatch")
            require(checkpoint["model_provenance"] == model and checkpoint["sampler_provenance"] == sampler, "checkpoint model/sampler provenance mismatch")
            require(checkpoint["sampler_terminal_state"] == {"epochs_started": 5, "updates_completed": UPDATES}, "checkpoint sampler terminal mismatch")
            require(checkpoint["scheduler_state"]["last_epoch"] == UPDATES and checkpoint["scheduler_state"]["_last_lr"] == [0.0], "checkpoint scheduler mismatch")
            optimizer_steps = {int(item["step"].item()) for item in checkpoint["optimizer_state"]["state"].values()}
            require(optimizer_steps == {UPDATES}, "optimizer state steps mismatch")
            require(checkpoint["metadata_preprocessing"] is None, "RGB-only checkpoint contains metadata preprocessing")
            del checkpoint
            training_rows = [json.loads(line) for line in (directory / "training/history.jsonl").read_text().splitlines()]
            require([row["update"] for row in training_rows] == list(range(50, 10_001, 50)), "training history progression mismatch")
            require(all(math.isfinite(row["mean_loss"]) and math.isfinite(row["gradient_norm"]) for row in training_rows), "non-finite recorded training signal")
            with (directory / "output_sha256.csv").open(newline="") as stream:
                markers = list(csv.DictReader(stream))
            checkpoint_marker = next(row for row in markers if row["path"] == "checkpoint/terminal.pt")
            group_key = (identity.model_name, identity.fold, identity.seed)
            matched.setdefault(group_key, []).append({
                "initialization": model["full_initialization_sha256"],
                "base": sampler["record_layout"]["common_base_ordered_pair_key_sha256"],
                "owner": sampler["record_layout"]["exposure_owner_ordered_sha256"],
                "seed_binding": sampler["seed_binding"],
                "augmentation_seed": sampler["augmentation_base_seed"],
                "test": split["test"],
                "validation": split["validation_monitor"],
            })
            start_time = datetime.fromisoformat(attempt["created_at"])
            stop_time = datetime.fromisoformat(completion["completed_at"])
            report["runs"].append({
                "identity": identity.as_dict(), "status": "COMPLETE_INTEGRITY_PASS",
                "relative_attempt": directory.relative_to(PROJECT_ROOT).as_posix(),
                "history": history,
                "output_files_verified": len(markers),
                "output_bytes_verified": sum(int(row["size_bytes"]) for row in markers),
                "output_marker_sha256": completion["output_marker_sha256"],
                "checkpoint_sha256": checkpoint_marker["sha256"],
                "checkpoint_bytes": int(checkpoint_marker["size_bytes"]),
                "terminal_update": UPDATES, "processed_samples": 160_000,
                "epochs_started": 5, "optimizer_parameter_state_steps": sorted(optimizer_steps),
                "fresh_initialization": True,
                "initialization_sha256": model["full_initialization_sha256"],
                "physical_gpu": provenance["runtime"]["physical_gpu_argument"],
                "gpu_name": provenance["runtime"]["gpu_name"],
                "started_at": start_time.isoformat(), "completed_at": stop_time.isoformat(),
                "training_elapsed_seconds": summary["elapsed_seconds"],
                "total_elapsed_seconds": (stop_time - start_time).total_seconds(),
                "training_history_rows": len(training_rows),
                "fold_test_frames": split["test"]["frames"],
                "fold_test_positive_work_groups": split["test"]["reference_positive_work_groups"],
                "fold_test_zero_work_groups": split["test"]["zero_positive_work_groups"],
            })
            print(f"PASS {identity.name}: checkpoint/output hashes, 10000 steps, 160000 samples, fresh init", flush=True)
        except Exception as error:
            report["errors"].append({"identity": identity.name, "error": repr(error)})
            print(f"FAIL {identity.name}: {error!r}", flush=True)
    for key, rows in matched.items():
        if len(rows) != 3 or not all(row == rows[0] for row in rows):
            report["errors"].append({"matched_group": list(key), "error": "initialization/sampler/support differ across conditions"})
    rows = report["runs"]
    if rows:
        starts = [datetime.fromisoformat(row["started_at"]) for row in rows]
        stops = [datetime.fromisoformat(row["completed_at"]) for row in rows]
        report["summary"] = {
            "completed_and_verified": len(rows),
            "models": dict(Counter(row["identity"]["model_name"] for row in rows)),
            "conditions": dict(Counter(row["identity"]["variant"] for row in rows)),
            "total_attempts": sum(row["history"]["attempts"] for row in rows),
            "scientific_attempts": sum(row["history"]["scientific_attempts"] for row in rows),
            "excluded_attempts": sum(row["history"]["excluded_attempts"] for row in rows),
            "failed_attempt_files": len(list(runs_root.rglob("failure.json"))),
            "duplicate_scientific_attempts": sum(row["history"]["scientific_attempts"] > 1 for row in rows),
            "output_files_verified": sum(row["output_files_verified"] for row in rows),
            "output_bytes_verified": sum(row["output_bytes_verified"] for row in rows),
            "checkpoint_bytes_verified": sum(row["checkpoint_bytes"] for row in rows),
            "total_updates": len(rows) * UPDATES,
            "total_processed_samples": len(rows) * 160_000,
            "matched_fold_seed_groups_verified": len(matched),
            "physical_gpu_counts": dict(Counter(row["physical_gpu"] for row in rows)),
            "earliest_start_utc": min(starts).isoformat(),
            "latest_completion_utc": max(stops).isoformat(),
            "calendar_span_hours": (max(stops) - min(starts)).total_seconds() / 3600,
            "training_elapsed_hours_sum": sum(row["training_elapsed_seconds"] for row in rows) / 3600,
            "training_elapsed_hours_min_median_max": [function(row["training_elapsed_seconds"] / 3600 for row in rows) for function in (min, statistics.median, max)],
            "total_elapsed_hours_min_median_max": [function(row["total_elapsed_seconds"] / 3600 for row in rows) for function in (min, statistics.median, max)],
        }
    report["status"] = "PASS" if len(rows) == 72 and not report["errors"] else "FAIL"
    report["audit_elapsed_seconds"] = time.monotonic() - started
    output = Path(__file__).resolve().parent / "integrity_audit.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "summary": report.get("summary"), "errors": report["errors"], "audit_elapsed_seconds": report["audit_elapsed_seconds"]}, ensure_ascii=False), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
