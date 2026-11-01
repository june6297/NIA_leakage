"""Read-only re-analysis of saved ICCE 10k outputs; no images/models/inference.

Run from /ssd1/choi/nia_develop in conda nia:
  PYTHONDONTWRITEBYTECODE=1 python -u icce_2027/long_budget_analysis_20260920/build_analysis.py
Frozen training sources and v3/v4 artifacts are inputs only. This analysis script
was written after outputs existed; the 10k primary analysis plan predates runs.
Full output/checkpoint integrity is audited separately in integrity_audit.json.
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", "/tmp/icce_long10k_analysis_matplotlib")
import numpy as np
from leakage_72.src.statistics import (
    w_cluster_bootstrap, paired_w_analysis, design_cell_cluster_bootstrap,
    holm_adjust, derive_component_endpoints,
)

SUITE = ROOT / "icce_2027/long_budget_36"
OLD = ROOT / "icce_2027/v3/companion/data"
CONDITIONS = ("adjacent", "embargo_1000ms", "w_excluded")
LABEL = dict(zip(CONDITIONS, ("A", "E1000", "X")))
PAIRS = (("adjacent", "w_excluded"), ("adjacent", "embargo_1000ms"),
         ("embargo_1000ms", "w_excluded"))
SEEDS = (17, 29, 41)
inputs = {}
checks = defaultdict(int)


def track(path):
    path = Path(path)
    data = path.read_bytes()
    inputs[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return data


def read_json(path):
    return json.loads(track(path))


def read_csv(path):
    return list(csv.DictReader(track(path).decode().splitlines()))


def read_gzip(path):
    return [json.loads(s) for s in gzip.decompress(track(path)).decode().splitlines()]


def check(value, message):
    if not value:
        raise AssertionError(message)
    checks[message] += 1


def close(a, b, message, tol=1e-12):
    check(bool(np.isfinite(float(a))) and abs(float(a) - float(b)) <= tol, message)


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def save_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return float(np.mean(list(values)))


def paired(a, b):
    return paired_w_analysis(a, b, bootstrap_random_seed=20260804,
                             permutation_random_seed=20260805)


def seed_means(rows, field, positive=True):
    grouped = defaultdict(list)
    for r in rows:
        if (int(r["abnormal_gt_pixels"]) > 0) == positive:
            grouped[r["condition"], r["work_id"]].append(r)
    result = {c: {} for c in CONDITIONS}
    for (c, w), group in sorted(grouped.items()):
        check(sorted(int(r["seed"]) for r in group) == list(SEEDS), "three unique seeds per condition W")
        result[c][w] = mean(float(r[field]) for r in sorted(group, key=lambda r: int(r["seed"])))
    return result


freeze = read_json(SUITE / "decisions/freeze.json")
for relative in ("leakage_72/src/statistics.py", "leakage_72/src/metrics.py",
                 "icce_2027/long_budget_36/PROTOCOL.md"):
    check(hashlib.sha256(track(ROOT / relative)).hexdigest() == freeze["source_sha256"][relative],
          "analysis mechanics match frozen source")

old_rows = [r for r in read_csv(OLD / "primary_seed_W.csv")
            if r["pool"] == "matched" and r["condition"] in CONDITIONS]
old = seed_means(old_rows, "abnormal_iou")
old_by_key = {(r["condition"], int(r["fold"]), int(r["seed"]), r["work_id"]): r for r in old_rows}
old_estimates = [r for r in read_csv(OLD / "stats_primary_estimates.csv")
                if r["cohort"] == "P1T_matched" and r["condition_or_input"] in CONDITIONS]
old_contrasts = [r for r in read_csv(OLD / "stats_primary_contrasts.csv")
                if r["cohort"] == "P1T_matched" and r["inferential_role"] == "frozen_primary"]
for r in old_estimates:
    d = w_cluster_bootstrap(old[r["condition_or_input"]], random_seed=20260804)
    for observed, key in ((d["estimate"], "estimate"), (d["ci_95_percentile"][0], "ci95_W_low"),
                          (d["ci_95_percentile"][1], "ci95_W_high")):
        close(observed, r[key], "reproduce original 2k estimate and CI", 5.1e-10)
for r in old_contrasts:
    a, b = r["contrast"].split("_minus_")
    d = paired(old[a], old[b])
    for observed, key in ((d["mean_difference"], "mean_difference"),
                          (d["ci_95_W_cluster_bootstrap"][0], "ci95_W_low"),
                          (d["ci_95_W_cluster_bootstrap"][1], "ci95_W_high"),
                          (d["paired_permutation_two_sided_p"], "paired_sign_flip_raw_p")):
        close(observed, r[key], "reproduce original 2k contrast CI and p", 5.1e-10)

rows, runtime, histories = [], [], []
frame_support = {}
for condition in CONDITIONS:
    for fold in range(4):
        for seed in SEEDS:
            base = SUITE / "runs" / condition / f"fold{fold}" / f"seed{seed}" / "attempts"
            attempts = sorted(base.glob("attempt_*"))
            check(len(attempts) == 1, "one attempt per new identity")
            p = attempts[0]
            completion = read_json(p / "complete.json")
            attempt = read_json(p / "attempt.json")
            training = read_json(p / "training/summary.json")
            split = read_json(p / "split_contract.json")
            check(completion["terminal_update"] == training["optimizer_updates"] == 10000,
                  "all identities reached 10000 updates")
            check(training["processed_samples"] == 160000 and not training["silent_batch_skip"],
                  "160000 samples and no silent batch skipping")
            wrows = read_csv(p / "evaluation/per_w.csv")
            frames = read_gzip(p / "evaluation/per_frame.jsonl.gz")
            components = read_gzip(p / "evaluation/per_component_frame.jsonl.gz")
            metrics = read_json(p / "evaluation/metrics.json")
            threshold = read_json(p / "validation/frame_event_threshold.json")
            contract = metrics["contract"]["endpoint_mechanics"]
            derived = derive_component_endpoints(components, connectivity=8,
                centroid_tolerance_pixels=contract["component"]["primary_tolerance_px"],
                size_strata=[(s["name"], s["minimum"], s["maximum"])
                             for s in contract["size_strata"]["bins_inclusive_pixels"]])
            component_by_w = {r["work_id"]: r for r in derived["per_work"]}
            pooled = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
            support = []
            for f in frames:
                cm = np.asarray(f["confusion_flat"], dtype=np.int64).reshape(3, 3)
                pooled[f["work_id"]] += cm
                support.append((f["pair_key"], f["work_id"], f["valid_pixels"], f["reference_abnormal_pixels"]))
            check(len({s[0] for s in support}) == len(support), "unique evaluation frame keys")
            check(len(frames) == split["test"]["frames"] == [1478, 1649, 1548, 1385][fold],
                  "expected evaluation frame count")
            check(sorted(f["pair_key"] for f in frames) == sorted(f["pair_key"] for f in components),
                  "frame and component support match")
            if fold in frame_support:
                check(sorted(support) == frame_support[fold], "identical frame reference support across condition seed")
            else:
                frame_support[fold] = sorted(support)
            check(len(wrows) == 12, "12 W per evaluation fold")
            positive_scores = []
            for r in wrows:
                w = r["work_id"]
                cm = pooled[w]
                check(np.array_equal(cm, np.asarray(json.loads(r["confusion"]))), "frame confusion pools to saved W confusion")
                tp, fp, fn = int(cm[2, 2]), int(cm[:, 2].sum() - cm[2, 2]), int(cm[2, :].sum() - cm[2, 2])
                check((tp, fp, fn) == tuple(int(r["abnormal_" + k]) for k in ("tp", "fp", "fn")),
                      "W abnormal TP FP FN reconstruct")
                previous = old_by_key[condition, fold, seed, w]
                for field in ("frame_count", "valid_pixels", "abnormal_gt_pixels"):
                    check(int(r[field]) == int(previous[field]), "same reference counts in 2k and 10k")
                if tp + fn:
                    close(tp / (tp + fp + fn), r["abnormal_iou"], "positive W IoU from pooled confusion")
                    positive_scores.append(float(r["abnormal_iou"]))
                comp = component_by_w[w]
                check(comp["reference_components"] == int(r["component_connectivity_8_reference_count"]),
                      "component reference counts reconstruct")
                for field in ("centroid_f1", "component_overlap_recall"):
                    r[field] = comp[field]
                r["frame_pr_auc"] = r["abnormal_frame_pr_auc"]
                r["zero_components_per_1000"] = comp["false_positive_component_burden_per_1000_frames"]
                r["zero_frames_per_1000"] = r["abnormal_false_positive_frames_per_1000"]
                r.update(condition=condition, fold=fold, seed=seed)
                rows.append(r)
            close(mean(positive_scores), metrics["summary"]["W_macro_pooled_abnormal_IoU"],
                  "per-run headline metric reconstructs")
            history = [json.loads(line) for line in track(p / "training/history.jsonl").decode().splitlines()]
            updates = [r for r in history if r.get("event") == "update"]
            check(updates[-1]["update"] == 10000 and updates[-1]["learning_rate"] == 0,
                  "history terminal checkpoint and LR")
            check(all(np.isfinite([r[k] for k in ("mean_loss", "gradient_norm", "learning_rate")]).all()
                      for r in updates), "finite recorded losses gradients learning rates")
            for h in updates:
                histories.append(dict(condition=condition, fold=fold, seed=seed,
                    update=h["update"], mean_loss=h["mean_loss"], gradient_norm=h["gradient_norm"]))
            started = dt.datetime.fromisoformat(attempt["created_at"])
            finished = dt.datetime.fromisoformat(completion["completed_at"])
            runtime.append(dict(condition=condition, fold=fold, seed=seed,
                physical_gpu=attempt["physical_gpu_argument"], started_at=started.isoformat(),
                completed_at=finished.isoformat(), training_hours=training["elapsed_seconds"] / 3600,
                attempt_hours=(finished - started).total_seconds() / 3600,
                test_evaluation_seconds=metrics["summary"]["elapsed_seconds"],
                initial_recorded_loss=updates[0]["mean_loss"], terminal_recorded_loss=updates[-1]["mean_loss"],
                epochs_started=training["epochs_started"]))
            print(f"verified saved evaluation {condition} fold{fold} seed{seed}", flush=True)

v = seed_means(rows, "abnormal_iou")
positive = sorted(v["adjacent"])
zero = sorted({r["work_id"] for r in rows if int(r["abnormal_gt_pixels"]) == 0})
check(len(positive) == 45 and zero == ["W013", "W045", "W055"], "fixed 45 positive and three zero W")
check(all(sorted(d) == positive for d in v.values()), "common primary W support")
mapping_rows = read_csv(OLD / "stats_primary_per_w.csv")
mapping = {r["work_id"]: r["design_cell"] for r in mapping_rows}
fold_by_w = {r["work_id"]: int(r["fold"]) for r in mapping_rows}
support_by_w = {r["work_id"]: int(r["reference_abnormal_pixels"]) for r in mapping_rows}

estimates = []
for c in CONDITIONS:
    d = w_cluster_bootstrap(v[c], random_seed=20260804)
    oldr = next(r for r in old_estimates if r["condition_or_input"] == c)
    estimates.append(dict(condition=c, label=LABEL[c], estimate_2k=float(oldr["estimate"]),
        estimate_10k=d["estimate"], ci95_low_10k=d["ci_95_percentile"][0],
        ci95_high_10k=d["ci_95_percentile"][1], change_10k_minus_2k_descriptive=d["estimate"]-float(oldr["estimate"])))
contrasts, details, heterogeneity, per_w_differences = [], {}, [], []
for a, b in PAIRS:
    name = a + "_minus_" + b
    d = paired(v[a], v[b])
    delta = {w: v[a][w] - v[b][w] for w in positive}
    cell = design_cell_cluster_bootstrap(delta, mapping, random_seed=20260804)
    oldr = next(r for r in old_contrasts if r["contrast"] == name)
    contrasts.append(dict(contrast=name, label=LABEL[a] + " - " + LABEL[b],
        difference_2k=float(oldr["mean_difference"]), difference_10k=d["mean_difference"],
        ci95_low=d["ci_95_W_cluster_bootstrap"][0], ci95_high=d["ci_95_W_cluster_bootstrap"][1],
        raw_p=d["paired_permutation_two_sided_p"], holm_p=None,
        positive_W=d["positive_W"], negative_W=d["negative_W"], zero_W=d["zero_W"],
        median_difference=d["median_difference"], design_cell_ci_low=cell["ci_95_percentile"][0],
        design_cell_ci_high=cell["ci_95_percentile"][1],
        difference_change_descriptive=d["mean_difference"]-float(oldr["mean_difference"])))
    details[name] = dict(primary=d, design_cell_sensitivity=cell)
    for fold in range(4):
        ws = [w for w in positive if fold_by_w[w] == fold]
        heterogeneity.append(dict(contrast=name, grouping="fold", group=fold, W_count=len(ws),
                                  difference=mean(delta[w] for w in ws)))
    for seed in SEEDS:
        sv = {c: {r["work_id"]: float(r["abnormal_iou"]) for r in rows
                  if r["condition"] == c and r["seed"] == seed and r["work_id"] in positive}
              for c in CONDITIONS}
        heterogeneity.append(dict(contrast=name, grouping="seed", group=seed, W_count=45,
                                  difference=mean(sv[a][w] - sv[b][w] for w in positive)))
    per_w_differences.extend(dict(contrast=name, work_id=w, fold=fold_by_w[w],
        reference_abnormal_pixels=support_by_w[w], difference=delta[w]) for w in positive)
adjusted = holm_adjust({r["contrast"]: r["raw_p"] for r in contrasts})
for r in contrasts:
    r["holm_p"] = adjusted[r["contrast"]]

secondary = []
for metric in ("centroid_f1", "frame_pr_auc", "component_overlap_recall"):
    sv = seed_means(rows, metric)
    for a, b in PAIRS:
        d = paired(sv[a], sv[b])
        secondary.append(dict(endpoint=metric, contrast=a+"_minus_"+b,
            comparator=mean(sv[a].values()), reference=mean(sv[b].values()),
            difference=d["mean_difference"], ci95_low=d["ci_95_W_cluster_bootstrap"][0],
            ci95_high=d["ci_95_W_cluster_bootstrap"][1],
            role="posthoc_selected_secondary_pointwise_CI_no_multiplicity_claim"))
burden = []
for metric in ("zero_components_per_1000", "zero_frames_per_1000"):
    sv = seed_means(rows, metric, positive=False)
    for c in CONDITIONS:
        burden.append(dict(endpoint=metric, condition=c, W_count=3, estimate=mean(sv[c].values()),
                           per_W=json.dumps(sv[c], sort_keys=True), role="descriptive_only"))
delta = {w: v["adjacent"][w] - v["w_excluded"][w] for w in positive}
sensitivity = [dict(minimum_reference_pixels=n, W_count=sum(support_by_w[w] >= n for w in positive),
                   difference=mean(delta[w] for w in positive if support_by_w[w] >= n))
               for n in (1, 100, 500, 1000)]
loo = [mean(delta[u] for u in positive if u != w) for w in positive]
runtime_summary = {key: dict(min=min(r[key] for r in runtime), median=float(np.median([r[key] for r in runtime])),
                   max=max(r[key] for r in runtime), sum=sum(r[key] for r in runtime))
                   for key in ("training_hours", "attempt_hours")}
runtime_summary["first_start"] = min(r["started_at"] for r in runtime)
runtime_summary["last_completion"] = max(r["completed_at"] for r in runtime)
runtime_summary["calendar_span_hours"] = (dt.datetime.fromisoformat(runtime_summary["last_completion"]) -
    dt.datetime.fromisoformat(runtime_summary["first_start"])).total_seconds() / 3600
runtime_summary["interpretation"] = "Sum of process elapsed times under concurrent shared resources; not exclusive GPU-hours."

save_csv("primary_estimates.csv", estimates)
save_csv("primary_contrasts.csv", contrasts)
save_csv("primary_seed_W.csv", [{k: r[k] for k in ("condition", "fold", "seed", "work_id", "frame_count",
    "valid_pixels", "abnormal_tp", "abnormal_fp", "abnormal_fn", "abnormal_gt_pixels", "abnormal_iou")}
    for r in rows])
save_csv("per_W_contrasts.csv", per_w_differences)
save_csv("heterogeneity.csv", heterogeneity)
save_csv("selected_secondary.csv", secondary)
save_csv("zero_positive_burden.csv", burden)
save_csv("support_sensitivity.csv", sensitivity)
save_csv("runtime_per_run.csv", runtime)
save_csv("recorded_training_history.csv", histories)
summary = dict(analysis_date="2026-09-20", scientific_role="post_result_budget_and_scheduler_sensitivity",
    run_count=36, total_updates=360000, total_processed_examples=5760000, unique_test_frames=6060,
    positive_W=positive, zero_W=zero, estimates=estimates, contrasts=contrasts, contrast_details=details,
    heterogeneity=heterogeneity, selected_secondary=secondary, zero_burden=burden,
    support_sensitivity_posthoc=sensitivity, leave_one_W_out_range_posthoc=[min(loo), max(loo)],
    runtime=runtime_summary, checks=dict(checks),
    interpretation_limits=["pointwise CIs conditional on fitted models and folds",
        "three seeds are averaged within W, not independent sample units",
        "budget and LR decay horizon changed together; no convergence/equivalence claim",
        "10k-minus-2k contrast changes are descriptive; no interaction test performed",
        "same corpus and folds; not an independent external replication",
        "p=1/100001 is Monte Carlo resolution floor, not exact probability"])
save_json("summary.json", summary)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1, 1.15]})
colors = ("#777777", "#0072B2")
for idx, (budget, color, offset) in enumerate(((2000, colors[0], -.06), (10000, colors[1], .06))):
    ys, lows, highs = [], [], []
    for c in CONDITIONS:
        if budget == 2000:
            r = next(r for r in old_estimates if r["condition_or_input"] == c)
            y, low, high = map(float, (r["estimate"], r["ci95_W_low"], r["ci95_W_high"]))
        else:
            r = next(r for r in estimates if r["condition"] == c)
            y, low, high = r["estimate_10k"], r["ci95_low_10k"], r["ci95_high_10k"]
        ys.append(y); lows.append(y-low); highs.append(high-y)
    axes[0].errorbar(np.arange(3)+offset, ys, yerr=[lows, highs], fmt="o-", color=color,
                     capsize=3, label=f"{budget:,} updates")
    for i, r in enumerate(contrasts):
        if budget == 2000:
            previous = next(o for o in old_contrasts if o["contrast"] == r["contrast"])
            y, low, high = map(float, (previous["mean_difference"], previous["ci95_W_low"], previous["ci95_W_high"]))
        else:
            y, low, high = r["difference_10k"], r["ci95_low"], r["ci95_high"]
        axes[1].errorbar(y, 2-i + (-.09 if idx == 0 else .09), xerr=[[y-low], [high-y]],
                         fmt="o", color=color, capsize=3)
axes[0].set_xticks(range(3), [LABEL[c] for c in CONDITIONS])
axes[0].set_ylabel("W-macro distance-abnormal IoU")
axes[0].set_title("Matched pools: primary endpoint")
axes[0].legend(frameon=False, fontsize=9)
axes[1].set_yticks([2, 1, 0], [r["label"] for r in contrasts])
axes[1].axvline(0, color=".5", linestyle="--", linewidth=.8)
axes[1].set_xlabel("Paired difference in IoU")
axes[1].set_title("Same 45 reference-positive W")
axes[1].set_ylim(-.5, 2.5)
for ax in axes:
    ax.grid(alpha=.15)
fig.subplots_adjust(left=.08, right=.98, bottom=.22, top=.86, wspace=.35)
fig.text(.08, .055, "Bars: pointwise 95% W-bootstrap CIs. Budget and decay horizon change together.\n"
         "Between-budget comparisons are descriptive; intervals condition on fitted models/folds.", fontsize=8)
for ext in ("png", "pdf"):
    fig.savefig(OUT / ("budget_comparison." + ext), dpi=220)
plt.close(fig)

track(Path(__file__))
for relative, expected in inputs.items():
    check(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, "analysis inputs unchanged")
save_json("analysis_manifest.json", dict(created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
    python=platform.python_version(), numpy=np.__version__, source_and_input_sha256=inputs,
    checks=dict(checks), no_training_or_inference=True,
    outputs_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir())
                   if p.name in ("summary.json", "budget_comparison.png", "budget_comparison.pdf") or p.suffix == ".csv"}))
print(json.dumps(dict(estimates=estimates, contrasts=contrasts, runtime=runtime_summary,
                     checks_passed=sum(checks.values())), indent=2))
