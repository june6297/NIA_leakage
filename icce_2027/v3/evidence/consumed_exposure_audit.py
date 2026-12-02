"""Reconstruct completed P1T schedules from sealed run provenance; no inference.

Run from the repository with conda nia:
python icce_2027/v3/evidence/consumed_exposure_audit.py
Writes only consumed_exposure* files alongside this script.
"""
from __future__ import annotations

import bisect
import csv
import gzip
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
UPSTREAM = Path('/ssd1/choi/nia_paper')
sys.path.insert(0, str(ROOT))
from leakage_72.src.sampler import FixedUpdateSampler, SamplerBinding
from leakage_72.src.io_utils import ordered_sequence_sha256, sequence_sha256

CONDITIONS = ['adjacent', 'embargo_100ms', 'embargo_500ms', 'embargo_1000ms', 'w_excluded']
SEEDS = [17, 29, 41]
THRESHOLDS = [100, 500, 1000]
SOURCES: dict[str, dict] = {}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def register(path: Path, expected: str | None = None) -> None:
    key = str(path.resolve())
    if key not in SOURCES:
        SOURCES[key] = {'path': key, 'size_bytes': path.stat().st_size, 'sha256': digest(path)}
    if expected is not None:
        assert SOURCES[key]['sha256'] == expected, f'hash mismatch: {path}'


def read_json(path: Path) -> dict:
    register(path)
    return json.loads(path.read_text())


def read_csv(path: Path) -> list[dict]:
    register(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as f:
        return list(csv.DictReader(f))


def nearest_gaps(query: list[str], reference: list[str], frames: dict) -> list[int | None]:
    by_group = defaultdict(list)
    for key in reference:
        r = frames[key]
        by_group[r['work_id'], r['capture_date']].append(int(r['epoch_ms']))
    for values in by_group.values():
        values.sort()
    result = []
    for key in query:
        r = frames[key]
        t = int(r['epoch_ms'])
        values = by_group[r['work_id'], r['capture_date']]
        if not values:
            result.append(None)
            continue
        at = bisect.bisect_left(values, t)
        d = []
        if at:
            d.append(t - values[at - 1])
        if at < len(values):
            d.append(values[at] - t)
        result.append(min(d))
    return result


def gap_summary(prefix: str, gaps: list[int | None]) -> dict:
    finite = [v for v in gaps if v is not None]
    result = {
        prefix + '_count': len(gaps),
        prefix + '_no_same_W_date_neighbor': len(gaps) - len(finite),
        prefix + '_min_gap_ms': min(finite) if finite else None,
        prefix + '_median_gap_ms_finite': statistics.median(finite) if finite else None,
    }
    for threshold in THRESHOLDS:
        count = sum(gap <= threshold for gap in finite)
        result[f'{prefix}_le_{threshold}ms_count'] = count
        result[f'{prefix}_le_{threshold}ms_fraction'] = count / len(gaps) if gaps else None
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sealed_run(pool: str, condition: str, fold: int, seed: int) -> tuple[Path, dict, dict]:
    family = 'leakage_72/runs/leakage' if pool == 'matched' and condition in ['adjacent', 'embargo_1000ms', 'w_excluded'] else f'experiment_extension_v2/runs/p1t_{pool}'
    root = ROOT / family / condition / f'fold{fold}' / f'seed{seed}' / 'attempts'
    completed = [p.parent for p in root.glob('attempt_*/complete.json')]
    assert len(completed) == 1, f'need exactly one completed attempt: {root}'
    run = completed[0]
    complete = read_json(run / 'complete.json')
    assert complete['terminal_update'] == 2000 and not complete['resume'] and not complete['warm_start']
    marker = run / complete['output_marker_path']
    register(marker, complete['output_marker_sha256'])
    hashes = {r['path']: r for r in read_csv(marker)}
    records = {}
    for rel in ['sampler_provenance.json', 'split_lineage.json', 'training/summary.json', 'provenance.json']:
        assert rel in hashes
        register(run / rel, hashes[rel]['sha256'])
        assert (run / rel).stat().st_size == int(hashes[rel]['size_bytes'])
        records[rel] = read_json(run / rel)
    summary = records['training/summary.json']
    assert summary['processed_samples'] == 32000 and summary['optimizer_updates'] == 2000
    assert summary['batch_size'] == 16 and summary['epochs_started'] == 1 and summary['silent_batch_skip'] is False
    provenance = records['provenance.json']
    for source in ['leakage_72/src/sampler.py', 'leakage_72/src/io_utils.py', 'leakage_72/src/manifests.py', 'leakage_72/src/training.py']:
        register(ROOT / source, provenance['source']['files_sha256'][source])
    for role, asset in provenance['frozen_assets']['assets'].items():
        if role in ['frame_support', 'matched_common_base', 'matched_exposure_slots', 'matched_pool_summary', 'p1t_candidates']:
            name = asset['path']
            p = Path(name) if Path(name).is_absolute() else UPSTREAM / name
            register(p, asset['sha256'])
    return run, records['sampler_provenance.json'], records['split_lineage.json']


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    register(Path(__file__))
    assets = read_json(ROOT / 'leakage_72/frozen_assets.json')
    used_roles = ['frame_support', 'matched_common_base', 'matched_exposure_slots', 'matched_pool_summary', 'p1t_candidates']
    paths = {}
    for asset in assets['assets']:
        if asset['role'] in used_roles:
            p = UPSTREAM / asset['path']
            register(p, asset['sha256'])
            paths[asset['role']] = p
    frames = {r['pair_key']: r for r in read_csv(paths['frame_support'])}
    bases = defaultdict(list)
    for r in read_csv(paths['matched_common_base']):
        bases[int(r['outer_fold']), int(r['replicate'])].append(r['pair_key'])
    for keys in bases.values():
        keys.sort()
    slots = defaultdict(list)
    for r in read_csv(paths['matched_exposure_slots']):
        slots[int(r['outer_fold']), int(r['replicate']), r['condition']].append(r)
    for values in slots.values():
        values.sort(key=lambda r: (r['test_work_id'], r['pair_key']))
    candidates = defaultdict(list)
    for r in read_csv(paths['p1t_candidates']):
        candidates[int(r['outer_fold'])].append(r)
    test_by_fold = {f: sorted(r['pair_key'] for r in rows if r['test_support'] == 'True') for f, rows in candidates.items()}
    assert [len(test_by_fold[f]) for f in range(4)] == [1478, 1649, 1548, 1385]
    rows_out, per_w, sealed_checks = [], [], []
    condition_gaps = defaultdict(lambda: {'same': [], 'test': []})
    aligned = {}
    for pool in ['matched', 'natural']:
        for fold in range(4):
            test = test_by_fold[fold]
            test_w = sorted({frames[k]['work_id'] for k in test})
            for replicate, seed in enumerate(SEEDS):
                for condition in CONDITIONS:
                    run, sampler, lineage = sealed_run(pool, condition, fold, seed)
                    assert sampler['optimizer_updates'] == 2000 and sampler['processed_samples'] == 32000
                    assert sampler['permutation_algorithm'] == 'numpy.random.Generator(PCG64).permutation'
                    assert sampler['scheme'] == 'uniform_without_replacement_within_epoch'
                    assert sampler['epochs_touched'] == 1 and sampler['world_size'] == 1
                    assert sampler['fold'] == fold and sampler['model_seed'] == seed and sampler['replicate'] == replicate
                    assert lineage['test']['frames'] == len(test) and sequence_sha256(test) == lineage['test']['pair_key_sha256']
                    layout = sampler['record_layout']
                    if pool == 'matched':
                        base = bases[fold, replicate]
                        slot_rows = slots[fold, replicate, condition]
                        slot_keys = [r['pair_key'] for r in slot_rows]
                        owners = [r['test_work_id'] for r in slot_rows]
                        keys = base + slot_keys
                        assert len(base) == layout['common_base_frames'] and len(slot_keys) == layout['exposure_slot_frames']
                        assert ordered_sequence_sha256(base) == layout['common_base_ordered_pair_key_sha256']
                        assert ordered_sequence_sha256(slot_keys) == layout['exposure_slot_ordered_pair_key_sha256']
                        assert ordered_sequence_sha256(owners) == layout['exposure_owner_ordered_sha256']
                    else:
                        base, slot_keys, owners = [], [], []
                        col = 'same_w_' + condition + '_candidate'
                        keys = sorted(r['pair_key'] for r in candidates[fold] if r['non_test_training_source'] == 'True' or (condition != 'w_excluded' and r[col] == 'True'))
                        assert ordered_sequence_sha256(keys) == layout['ordered_pair_key_sha256']
                    assert len(keys) == len(set(keys)) == sampler['pool_size'] == lineage['train']['frames']
                    assert len(keys) > 32000 and sequence_sha256(keys) == lineage['train']['pair_key_sha256']
                    assert all(frames[k]['rgb_primary_eligible'] == 'True' and frames[k]['population'] == 'confirmatory' and frames[k]['allocation'] == 'training' for k in keys)
                    binding = SamplerBinding.for_seed(sampler['seed_binding']['contract_id'], fold, seed)
                    assert binding.provenance() == sampler['seed_binding']
                    fixed = FixedUpdateSampler(len(keys), 16, 2000, binding)
                    indices = [i for batch in fixed.epoch(0, 2000) for i in batch]
                    assert len(indices) == len(set(indices)) == 32000
                    consumed = [keys[i] for i in indices]
                    consumed_same = [k for k in consumed if frames[k]['work_id'] in test_w]
                    same_gaps = nearest_gaps(consumed_same, test, frames)
                    test_gaps = nearest_gaps(test, consumed, frames)
                    threshold = int(condition.removeprefix('embargo_').removesuffix('ms')) if condition.startswith('embargo_') else None
                    if threshold is not None:
                        assert all(g is None or g > threshold for g in same_gaps)
                        assert all(g is None or g > threshold for g in test_gaps)
                    if condition == 'w_excluded':
                        assert not consumed_same and all(g is None for g in test_gaps)
                    row = {'pool': pool, 'fold': fold, 'seed': seed, 'replicate': replicate, 'condition': condition,
                           'candidate_pool_size': len(keys), 'common_base_size': len(base) if pool == 'matched' else None,
                           'candidate_exposure_slots': len(slot_keys) if pool == 'matched' else None,
                           'consumed_examples': 32000, 'consumed_same_W': len(consumed_same),
                           'consumed_same_W_fraction': len(consumed_same) / 32000,
                           'consumed_exposure_slots': sum(i >= len(base) for i in indices) if pool == 'matched' else None,
                           'sampler_epoch_seed': binding.seed_for_epoch(0),
                           'consumed_ordered_pair_key_sha256': ordered_sequence_sha256(consumed),
                           **gap_summary('train_to_test', same_gaps), **gap_summary('test_to_train', test_gaps)}
                    if pool == 'matched':
                        consumed_base = [keys[i] for i in indices if i < len(base)]
                        consumed_owners = [owners[i - len(base)] for i in indices if i >= len(base)]
                        check = (ordered_sequence_sha256(consumed_base), ordered_sequence_sha256(consumed_owners), tuple(indices))
                        key = fold, seed
                        if key in aligned:
                            assert check == aligned[key], 'cross-condition consumption lost common-base/owner alignment'
                        else:
                            aligned[key] = check
                    for w in test_w:
                        wt = [k for k in test if frames[k]['work_id'] == w]
                        ws = [k for k in consumed_same if frames[k]['work_id'] == w]
                        roww = {'pool': pool, 'fold': fold, 'seed': seed, 'condition': condition, 'test_work_id': w,
                                'matched_quota': owners.count(w) if pool == 'matched' else None,
                                'consumed_owner_slots': consumed_owners.count(w) if pool == 'matched' else None,
                                'consumed_same_W': len(ws), **gap_summary('train_to_test', nearest_gaps(ws, wt, frames)),
                                **gap_summary('test_to_train', nearest_gaps(wt, consumed, frames))}
                        per_w.append(roww)
                    rows_out.append(row)
                    condition_gaps[pool, condition]['same'].extend(same_gaps)
                    condition_gaps[pool, condition]['test'].extend(test_gaps)
                    sealed_checks.append({'pool': pool, 'fold': fold, 'seed': seed, 'condition': condition,
                                          'attempt_path': str(run), 'status': 'PASS',
                                          'verified': ['completion_marker_chain', 'sampler_split_training_provenance_hashes',
                                                       'source_sampler_hash', 'frozen_manifests', 'candidate_support_hash',
                                                       'candidate_order_hashes', 'terminal_updates_no_silent_skip', 'embargo_compliance']})
    assert len(rows_out) == 120 and len(per_w) == 1440
    summaries = []
    for pool in ['matched', 'natural']:
        for condition in CONDITIONS:
            group = [r for r in rows_out if r['pool'] == pool and r['condition'] == condition]
            g = condition_gaps[pool, condition]
            summaries.append({'pool': pool, 'condition': condition, 'runs': len(group),
                              'consumed_examples_total': sum(r['consumed_examples'] for r in group),
                              'consumed_same_W_total': sum(r['consumed_same_W'] for r in group),
                              'consumed_same_W_fraction': sum(r['consumed_same_W'] for r in group) / 384000,
                              'consumed_same_W_min_run': min(r['consumed_same_W'] for r in group),
                              'consumed_same_W_max_run': max(r['consumed_same_W'] for r in group),
                              **gap_summary('train_to_test', g['same']), **gap_summary('test_to_train', g['test'])})
    write_csv(OUT / 'consumed_exposure_per_run.csv', rows_out)
    write_csv(OUT / 'consumed_exposure_per_W.csv', per_w)
    write_csv(OUT / 'consumed_exposure_summary.csv', summaries)
    report = {'schema_version': '1.0', 'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'PASS', 'analysis_type': 'post_result_descriptive_manipulation_audit',
              'training_performed': False, 'inference_performed': False, 'metrics_or_labels_used_for_selection': False,
              'numpy_version_for_reconstruction': np.__version__,
              'reconstruction_boundary': 'Exact frozen candidate order and prescribed PCG64 sampler schedule, checked against sealed completion/no-skip records. No original per-example trace or consumed-order digest was persisted; this is deterministic reconstruction, not a separately logged consumption trace. Original provenance does not record NumPy version; current conda nia version is recorded here.',
              'gap_definition': 'Absolute timestamp difference in integer milliseconds, restricted to identical W and capture date. Reference is fixed eligible held-out P1T VS support. Missing same-W/date neighbor remains undefined and counts as uncovered at every finite threshold.',
              'summary_weighting': 'Pooled scheduled examples or pooled test-frame evaluations across four folds and three seeds. Test frames repeat once per seed; these are descriptive exposure fractions, not independent statistical observations.',
              'verified_runs': len(sealed_checks), 'matched_cross_condition_consumption_alignment': True,
              'matched_per_W_quota_min': min(r['matched_quota'] for r in per_w if r['pool'] == 'matched'),
              'matched_per_W_quota_max': max(r['matched_quota'] for r in per_w if r['pool'] == 'matched'),
              'matched_zero_quota_W': sorted({r['test_work_id'] for r in per_w if r['pool'] == 'matched' and r['matched_quota'] == 0}),
              'condition_summaries': summaries, 'run_verification': sealed_checks,
              'sources': list(SOURCES.values()),
              'outputs': [{'path': p.name, 'sha256': digest(p), 'size_bytes': p.stat().st_size} for p in sorted(OUT.glob('consumed_exposure_*.csv'))]}
    (OUT / 'consumed_exposure_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'verified_runs': 120, 'condition_summaries': summaries}, indent=2))


if __name__ == '__main__':
    main()
