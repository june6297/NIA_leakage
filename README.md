# NIA_leakage

**Leakage-aware evaluation of RGB–thermal–process data for spatter segmentation in welding and cutting.**

The public AI-Hub Welding and Cutting Spark Scattering dataset (`용접·용단 불티 비산 데이터`) ships a training and a validation allocation that both contain every work-process group, recorded on the same dates and interleaved in time. This repository contains the code, frozen inputs, and final results of a controlled study that measures how much that overlap inflates segmentation scores, and re-evaluates RGB, process-metadata, and thermal inputs under work-group-disjoint evaluation.

## Key findings

1. **Excluding the held-out work group, not a temporal embargo, changes the score.** With identical test frames and a matched training-set size, removing the held-out work group from training lowered the work-group-macro abnormal-spatter IoU by **2.05 percentage points** (95% CI 0.98–3.27, p = 1.4 × 10⁻⁴). A ±1 s embargo around every test frame changed it by **0.02 points** (95% CI −1.06 to 0.97).
2. **No dose–response for millisecond embargoes.** Embargoes of 100 ms, 500 ms, and 1 s did not produce a monotonic decline. The exclusion gap persisted with a 5× longer training budget (3.33 points) and in two further architectures (SegFormer-B0 5.01, U-Net-ResNet50 4.06 points).
3. **Context inputs show no supported gain under corrected evaluation.** On unseen work groups, neither five process-metadata fields (META5) nor a global thermal-context path improved on RGB alone in either model bundle (all four Holm-adjusted p ≥ 0.33).

## Background

The public download contains 68,844 exact-timestamp RGB–thermal pair candidates from 60 work-process groups (W001–W060): 61,344 in the training allocation (TS) and 7,500 in the validation allocation (VS). Both allocations cover all 60 groups on the same capture dates. For a VS RGB frame, the nearest TS frame of the same group and date is a median of **32 ms** away; 76.84% are within 100 ms and 97.85% within 1 s. A model scored on VS has therefore seen near-identical frames and the same scene context during training.

## Study design


**Populations.** Twelve work groups (six process-design cells) are permanently reserved for development. The remaining 48 groups (24 cells) form the confirmatory population, split into four folds of 12 held-out groups and trained with seeds 17, 29, and 41.

**Target and endpoint.** RGB-view three-class segmentation (background, normal spatter, distance-abnormal spatter; weld zone ignored). The primary endpoint is the abnormal-spatter IoU, computed per work group and averaged over work groups (W-macro).

| Protocol | Question | Training data | Test data |
|---|---|---|---|
| **P1T matched** (primary) | How much does training exposure to the held-out group inflate the score? | Common base plus a fixed-size exposure slot, filled per condition: A (adjacent frames allowed), E100 / E500 / E1000 (same-group frames within ±100 ms, ±500 ms, ±1 s of any test frame removed), W (held-out group removed; slot filled from its design-cell twin group) | The same 6,060 VS frames of the 48 groups in every condition |
| P1T natural | Sensitivity without slot matching | All eligible frames under each condition (training size differs) | Same as above |
| **P2** | Corrected performance on unseen work groups; value of context inputs | Four-fold work-group-disjoint cross-validation on TS + VS of the 48 groups | Held-out groups |
| P2S | Sensitivity to unseen process-design cells | Four-fold design-cell-disjoint cross-validation | Held-out cells |
| P0 | Descriptive anchor: released split as distributed | TS, all 60 groups | VS, all 60 groups |

**Training recipe (shared by all runs; the follow-up suites change only the budget, to 10,000 updates).** 640 × 480 input, AdamW (learning rate 1e-4, weight decay 1e-4), batch 16, polynomial decay (power 0.9), 2,000 updates, bfloat16, cross-entropy plus soft Dice with uniform class weights, horizontal flip and mild brightness/contrast jitter. Every run starts from pretrained weights and is evaluated at its fixed terminal update; no checkpoint is selected on test data.

**Models.** DeepLabV3-ResNet50 (ImageNet-1K) in all protocols; SegFormer-MiT-B3 (ADE20K) in P2, P2S, and P0. The follow-up suites add DeepLabV3-ResNet50 at 10,000 updates, SegFormer-B0, and U-Net-ResNet50.

**Context inputs.** META5 is `work_method`, `work_location`, `material_type`, `material_max_thickness`, and `material_min_thickness`, with encoders fitted on each fold's training records. Global IR is a small thermal CNN with global pooling, so it carries no pixel alignment. Both modulate the final RGB features through a late FiLM layer initialized to identity.

**Statistics.** For each work group and seed, frame-level confusion counts are summed before computing IoU. Seeds are averaged within each group, and groups are the unit of inference. 95% confidence intervals come from a work-group cluster bootstrap (10,000 resamples), and paired p-values from a sign-flip test (100,000 permutations). The four P2 context hypotheses are Holm-adjusted jointly. Groups with no abnormal reference pixels (3 in P1T, 1 in P2) are reported separately.

## Results

### Split dependence (P1T matched, DeepLabV3-ResNet50, 2,000 updates)


| Condition | W-macro abnormal IoU, % (95% CI) |
|---|---|
| A — adjacent allowed | 30.42 (26.62–33.96) |
| E100 | 30.73 (27.08–34.15) |
| E500 | 30.36 (26.60–33.84) |
| E1000 | 30.40 (26.71–33.80) |
| W — held-out group excluded | 28.38 (24.72–31.78) |

| Paired contrast | Δ, percentage points (95% CI) | p |
|---|---|---|
| A − W | +2.05 (0.98 to 3.27) | 0.00014 |
| A − E1000 | +0.02 (−1.06 to 0.97) | 0.97 |
| E1000 − W | +2.03 (0.74 to 3.62) | 0.00092 |

In the natural-pool sensitivity analysis, where the training set shrinks when frames are removed, A − W was +3.82 points (2.17 to 5.83) and A − E1000 was +0.85 (0.29 to 1.42).

### Replication across training budget and architecture


The 10,000-update and two-architecture suites (108 runs) were planned after the 2,000-update results and frozen before their own results. Absolute scores rose with the longer budget (A: 30.42 → 37.60), although these suites also ran on a different software environment (see Reproducing), so the change is descriptive. The pattern held: excluding the held-out group lowered the score in every setting, whereas the confidence interval of the ±1 s embargo contrast included zero in every setting.

### Corrected evaluation on unseen work groups (P2)


| Model bundle | RGB | RGB + META5 | RGB + global IR |
|---|---|---|---|
| DeepLabV3-ResNet50 / ImageNet | 28.78 | 29.21 | 28.79 |
| SegFormer-MiT-B3 / ADE20K | 36.53 | 36.86 | 37.28 |

W-macro abnormal IoU, %. The two bundles differ in both architecture and pretraining, so their gap is not an architecture effect. For reference, P2S gave 30.51 (DeepLab) and 37.99 (SegFormer), and the descriptive P0 gave 31.25 and 38.81 on all 60 groups. P0 and P2 differ in population and support, so no P0 − P2 difference is reported as a leakage effect.

## Repository layout

| Path | Contents |
|---|---|
| `leakage_72/` | 72-run confirmatory suite: P1T matched A / E1000 / W, and P2 DeepLab inputs |
| `experiment_extension_v2/` | 150-run extension: P1T matched E100 / E500, P1T natural, P2 SegFormer-MiT-B3, P2S, P0 |
| `core222_analysis/` | Official aggregate of the 72-run suite and joint tables for all 222 runs |
| `icce_2027/long_budget_36/`, `icce_2027/model_extension_72/` | Follow-ups: DeepLab at 10,000 updates (36 runs); SegFormer-B0 and U-Net-ResNet50 at 10,000 updates (72 runs) |
| `icce_2027/*_analysis_*/`, `icce_2027/evidence/` | Integrity audits, estimates, and re-aggregation of the follow-ups |
| `upstream/` | Frozen inputs at the work-group level (roles, design cells, twins, P2 and P2S folds, matched-pool sizes) and the label, metadata, and evaluation contracts. Frame-level manifests and P1T slot lists are not included because they list file identifiers of the AI-Hub release; every frozen input, included or not, is SHA-256-pinned in `leakage_72/frozen_assets.json` |
| `04_PAPER_DESIGN.md` | Study design specification (Korean) |
| `IEEE Access/analysis/` | Journal extension: post hoc analyses (frame-level alarms, process-condition summaries, global-pooled IoU, FLOPs and latency) with integrity audit and input hashes; recording-structure and slot-composition summaries |
| `IEEE Access/01_POSTHOC_ANALYSIS_PLAN.md` | Written plan of the post hoc analyses (Korean), SHA-256-pinned, with its change log |
| `IEEE Access/figures/make_figures.py` | Script that regenerates the journal figures from the stored outputs |
| `icce_2027/v3/evidence/consumed_exposure_*` | Reconstruction of the frames processed by every 2,000-update P1T run |

Each suite's `configs/`, `contracts/`, and `decisions/` hold the frozen run identities and the pre-result freeze records; `experiment_extension_v2/ANALYSIS_LOCK.md` and the follow-up `PROTOCOL.md` files fix the analysis order before results.

## Versions

- Tag `icce2027`: code, frozen inputs, and results as used for the ICCE 2027 conference paper.
- `main`: adds the post hoc analyses, their written plan, and the figure script of the extended journal version (`IEEE Access/`). The training runs and results are unchanged. The journal version calls the group-exclusion condition X, written W in this README.

## Reproducing

- **Data.** Not included. Download the training and validation allocations from AI-Hub; use is subject to the AI-Hub terms.
- **Environment.** Python 3.10 with `requirements.txt`, on NVIDIA H100 PCIe GPUs. The 222 Core222 runs used PyTorch 2.9.1+cu128 and torchvision 0.24.1. The 108 follow-up runs used PyTorch 2.5.1+cu121 and torchvision 0.20.1.
- **Frozen inputs.** The runners read the files in `upstream/` from `upstream_root` in `leakage_72/frozen_assets.json`, which records the original workspace path. Place `upstream/` there or update that field. The frame-level manifests (frame keys, timestamps, label-derived support, and P1T common bases and slots) are available from the authors to users of the AI-Hub data; every file is verified against its pinned hash before use, so received files can be checked against those used here. Pretrained weights (torchvision ResNet-50, Hugging Face SegFormer) are downloaded separately and also hash-checked.
- **Directory name.** The extension suite was executed as `core222_extension_v2` and its code still uses that name. Create a link before running it: `ln -s experiment_extension_v2 core222_extension_v2`.

## Scope

- The contrasts estimate split dependence for this dataset, training budget, and set of models. They are not causal estimates of a "work-group identity" or "temporal" effect.
- A work-process group is a documented process number, not an independent recording session; the original video or run IDs cannot be recovered from the public file names.
- The public download did not include the test allocation described in the AI-Hub guide. All held-out sets here are researcher-defined folds.
- Context models have additional parameters, so P2 increments are not pure information effects. No smallest effect size of interest was pre-specified, so a non-significant result is not evidence of equivalence.

## Related repositories

- **NIA_v0** — journal paper comparing six RGB / thermal / metadata configurations under the earlier frame-level split.

## License

The code is released under the MIT License (see `LICENSE`). The frame manifests and other files derived from the AI-Hub dataset are provided only to reproduce this study and remain subject to the AI-Hub terms of use; no image or annotation file of the dataset is included.
