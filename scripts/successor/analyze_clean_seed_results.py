#!/usr/bin/env python3
"""Descriptive clean-validation subgroup audit; no fitting or test access."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.thesis_experiments.jobs import aggregate, load_plan, inputs, completed_case
from src.thesis_experiments.detector_cache import iter_cache
from src.thesis_experiments.metrics import sequence_scores
from src.thesis_experiments.provenance import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    aggregate(args.run)  # revalidate all completed artifacts before analysis
    plan = load_plan(args.run)
    _, data, _ = inputs(args.run, plan)
    rows = list(iter_cache(args.cache))
    assert all(r['split'] == 'val' and r['condition'] == 'clean' for r in rows)
    assert [r['key'] for r in rows] == data['ids'].tolist()
    y, available = data['label'], data['available']
    rgb = np.array([r['rgb']['candidate'] is not None for r in rows])
    thermal = np.array([r['thermal']['candidate'] is not None for r in rows])
    masks = {'all': np.ones(len(y), bool), 'present': y, 'absent': ~y,
             'available': available, 'missing_both': ~available,
             'both_candidates': rgb & thermal, 'rgb_only': rgb & ~thermal,
             'thermal_only': thermal & ~rgb}
    for tag in sorted({t for tags in data['attributes'] for t in tags}):
        masks['attribute_' + tag] = np.array([tag in tags for tags in data['attributes']])
    for state in ['available', 'missing_both']:
        for label in ['present', 'absent']:
            masks[state + '_' + label] = masks[state] & masks[label]
    support = {name: {'frames': int(m.sum()), 'sequences': int(len(np.unique(data['inverse'][m]))),
                      'present': int(y[m].sum()), 'absent': int((~y[m]).sum())} for name, m in masks.items()}
    def stats(v):
        return {'mean': float(np.mean(v)), 'seed_std': float(np.std(v, ddof=1))} if v else None
    predictions, selected_thresholds = {}, {}
    for i, case in enumerate(plan['plan']['cases']):
        marker, folder = completed_case(args.run, i)
        path = folder / marker['result']
        result = json.loads(path.read_text())
        with np.load(path.parent / 'predictions.npz', allow_pickle=False) as a:
            predictions[case['kind'], case['seed']] = a['probability'].copy()
        selected_thresholds[case['kind'], case['seed']] = result['selected_threshold']
    models = {}
    kinds = ['mlp', 'vqc', 'svm', 'forest']
    seeds = [11, 22, 33, 44, 55]
    for kind in kinds:
        models[kind] = {}
        for name, mask in masks.items():
            if not mask.any():
                models[kind][name] = None
                continue
            records = []
            for seed in seeds:
                p = predictions[kind, seed]
                record = {'brier': float(np.mean((p[mask] - y[mask])**2)),
                          'mean_probability': float(p[mask].mean()),
                          'presence_error_count': int(((p > .5) != y)[mask].sum())}
                for mode in ['reference', 'selected']:
                    threshold = .5 if mode == 'reference' else selected_thresholds[kind, seed]
                    accepted = available & (p > .5) & (p >= threshold)
                    record[mode + '_accepted'] = int(accepted[mask].sum())
                    record[mode + '_absent_outputs'] = int((accepted & ~y & mask).sum())
                    record[mode + '_present_no_output'] = int((~accepted & y & mask).sum())
                    if name == 'all' or name.startswith('attribute_'):
                        seq, inverse = np.unique(data['inverse'][mask], return_inverse=True)
                        subset = {'label': y[mask], 'available': available[mask], 'iou': data['iou'][mask], 'inverse': inverse}
                        record[mode + '_edtc'] = float(sequence_scores(subset, p[mask], threshold)[0].mean())
                records.append(record)
            models[kind][name] = {key: stats([r[key] for r in records]) for key in records[0]}
        models[kind]['class_balanced_brier'] = stats([
            .5 * (np.mean((predictions[kind,s][y]-1)**2) + np.mean(predictions[kind,s][~y]**2)) for s in seeds])
    pairs = {}
    for first, second in itertools.combinations(kinds, 2):
        pairs[first + '_vs_' + second] = {}
        for mode in ['reference', 'selected']:
            counts, differences = [], []
            for seed in seeds:
                a, b = predictions[first, seed], predictions[second, seed]
                ta, tb = (.5,.5) if mode == 'reference' else (selected_thresholds[first,seed], selected_thresholds[second,seed])
                aa = available & (a > .5) & (a >= ta)
                bb = available & (b > .5) & (b >= tb)
                counts.append(int((aa != bb).sum()))
                differences.append(float(np.mean(np.abs(a-b))))
            pairs[first + '_vs_' + second][mode] = {'acceptance_disagreements': stats(counts),
                'mean_absolute_probability_difference': stats(differences), 'counts_by_seed': dict(zip(seeds,counts))}
    report = {'scope': 'Descriptive clean validation; five fixed selected fits; not test or significance evidence',
              'attribute_warning': 'Sequence-level tags overlap; frames are not independent; no causal attribution',
              'aggregation': 'Frame-pooled subgroup metrics per seed, then seed mean/sample standard deviation; EDTC sequence mean within attribute subset',
              'source_run_completion_sha256': sha256_file(args.run/'COMPLETED.json'),
              'analysis_source_sha256': sha256_file(Path(__file__)), 'support': support, 'models': models, 'pairs': pairs}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(args.output/'report.json')

if __name__ == '__main__':
    main()
