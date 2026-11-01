# Core222 pre-result analysis lock

This lock was defined without reading, aggregating, modifying, or deleting any
minimal72 performance result.

## v2 implementation amendment

The 2026-08-24 v2 amendment changes only the execution namespace and the
producer-to-consumer validation-lineage contract. It does not change the 50
selectors, 150 scientific coordinate tuples, support, sampler namespaces, RNG
inputs, numerical recipe, endpoints, or analysis families. All 150 v2 extension
runs require fresh initialization. No v1 checkpoint, resume, warm-start, metric,
or mixed v1/v2 extension output is eligible.

GPU assignment, launch order, and concurrency are operator-controlled and are
not scientific identity coordinates. The immutable GPU-independent launch
manifest binds config, seed, identity, run directory, and unique log; generated
operator command files are intentionally outside the source freeze.

## Composition

- P1T matched: five conditions × four folds × seeds 17/29/41 = 60.  The extension
  supplies E100/E500; the protected source inventory supplies A/E1000/W.
- P1T natural sensitivity: five conditions × four folds × three seeds = 60.
- P2: two model families × three paired input conditions × four folds × three
  seeds = 72.  The extension supplies the SegFormer family.
- P2S: DeepLab-RGB and SegFormer-RGB × four folds × three seeds = 24.
- P0: the same two RGB references × three seeds on released all-60-W TS→VS = 6.

## Estimands and review order

The primary endpoint remains W-macro pooled RGB distance-abnormal IoU on
reference-positive W.  Seeds are averaged within W before W-level inference.
Frames, folds, and seeds are not independent inferential units.  Effects and 95%
confidence intervals are reported without an SESOI or equivalence claim.

Matched-pool P1T is primary for split-dependence; natural pool is sensitivity.
E100/E500 are non-monotonicity-permitted dose-response points.  P2 estimates
unseen-W performance with a same-cell twin potentially in training.  P2S is the
stronger unseen-design-cell sensitivity and non-significance is never
equivalence.  P0 is descriptive, outside the confirmatory family, not a formal
P0−P2 contrast, and its metrics are reviewed last after the confirmatory analysis
is locked.

The frozen secondary Holm family is exactly:

1. P2 DeepLab META5 − RGB abnormal IoU
2. P2 DeepLab global-IR − RGB abnormal IoU
3. P2 SegFormer META5 − RGB abnormal IoU
4. P2 SegFormer global-IR − RGB abnormal IoU

Architecture-family differences are labeled architecture–pretraining bundle
effects because the pinned SegFormer source includes ADE20K fine-tuning while the
DeepLab backbone uses ImageNet-1K V1 classification pretraining.

## Result-access boundary

Implementation tests, manifest audits, command generation, CPU/CUDA synthetic
checks, source freezing, and the Gate record may use only source/configuration,
frozen public-data manifests, raw-asset existence/size/hash contracts, and pinned
pretrained files.  They may not enumerate or read minimal72 runs, logs,
checkpoints, aggregates, or performance evidence.  Joint Core222 aggregation and
performance interpretation are deferred until the user explicitly requests them.
