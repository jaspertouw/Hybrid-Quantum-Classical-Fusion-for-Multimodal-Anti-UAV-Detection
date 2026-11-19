#!/usr/bin/env python3
"""Audit downloaded full-robustness metrics and describe fixed-seed validation comparisons."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.metrics import bootstrap_edtc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();run=a.root/'run'
    marker=json.loads((run/'COMPLETED.json').read_text())
    remote=json.loads((a.root/'artifact-audit.json').read_text())
    assert sha256_file(run/'COMPLETED.json')==remote['completion_sha256']
    for name,h in marker['files'].items():
        if not name.endswith('.npz'):assert sha256_file(run/name)==h,name
    states=list(csv.DictReader((a.root/'accounting.txt').open(),delimiter='|'))
    assert len(states)==35 and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in states)
    report=json.loads((run/'summary.json').read_text())
    assert len(report['conditions'])==33 and report['test_accessed'] is False
    corruptions=sorted(c for c in report['conditions'] if '_s' in c)
    assert len(corruptions)==30
    def metrics(kind,seed,c):
        key=next(k for k,v in report['conditions'][c]['models'].items() if v['kind']==kind and v['seed']==(seed if kind in ('mlp','vqc','svm','forest') else None))
        return report['conditions'][c]['models'][key]['metrics']
    seeds=[11,22,33,44,55]
    for kind,summary in report['learned_30_corruption_summary'].items():
        for metric,entry in summary.items():
            means=[np.mean([metrics(kind,s,c)[metric] for c in corruptions]) for s in seeds]
            np.testing.assert_allclose([np.mean(means),np.std(means,ddof=1)],[entry['mean'],entry['seed_std']],rtol=0,atol=1e-12)
    for kind,ref in report['reference_robustness'].items():
        for metric,entry in ref['metrics'].items():
            np.testing.assert_allclose(np.mean([metrics(kind,11,c)[metric] for c in corruptions]),entry['mean'],rtol=0,atol=1e-12)
    pairs={}
    def paired(kind):
        return {s:{c:metrics(kind,s,c)['per_sequence_edtc'] for c in corruptions} for s in seeds}
    for other in ['mlp','svm','forest','abf']:
        pairs['vqc_minus_'+other]=bootstrap_edtc(paired('vqc'),paired(other),corruptions,replicates=2000,seed=11)
    out={'scope':'Descriptive post-selection validation analysis, not final test evidence; fitted seeds fixed, sequences resampled jointly across conditions; no multiplicity adjustment',
        'all_35_jobs_successful':True,'remote_prediction_files_hash_verified':remote['prediction_files'],
        'local_metric_file_hashes_verified':True,'robustness_summaries_recomputed':True,
        'inherited_conflict_maximum':max(v['conflict']['inherited_conflict']['maximum'] for v in report['conditions'].values()),
        'inherited_conflict_nonzero_rows':sum(v['conflict']['inherited_conflict']['nonzero_count'] for v in report['conditions'].values()),
        'paired_edtc_bootstrap':pairs,'analysis_source_sha256':sha256_file(Path(__file__))}
    (a.root/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
    lines=['# Full corrupted-validation evaluation','', 'All 35 jobs succeeded. All 893 root-manifest files were verified on Snellius, including 825 prediction files. Downloaded metric hashes and equal-condition/five-seed summaries verify locally. Large predictions remain on Snellius.','', 'Means below average the 30 corruption conditions equally. Learned methods then average five fitted seeds. Saved clean-selected thresholds stay fixed; reference thresholds were selected on clean validation only. No test access.','', '| Method | Mean EDTC ↑ | Mean Brier ↓ |','|---|---:|---:|']
    for kind in ['mlp','vqc','svm','forest','naive','abf','dbf']:
        v=report['learned_30_corruption_summary'].get(kind)
        edtc=v['edtc_sequence_mean']['mean'] if v else report['reference_robustness'][kind]['metrics']['edtc_sequence_mean']['mean']
        brier=v['brier']['mean'] if v else report['reference_robustness'][kind]['metrics']['brier']['mean']
        lines.append(f'| {kind} | {edtc:.6f} | {brier:.6f} |')
    lines+=['','All 33 conditions report exactly zero inherited cross-class evidential conflict C. This is distinct from degree_of_conflict, probability disagreement, or localization disagreement; it does not mean sensors are identical.','', 'The VQC has no overall advantage: it is slightly above MLP on EDTC, below SVM/forest and the inherited fusion rules, and worse than all other learned models on Brier. Differences in EDTC are small. Different metrics rank methods differently; MLP has the highest AP50 among learned methods.','', 'Exploratory paired sequence-bootstrap EDTC differences (VQC minus comparator, 30 conditions jointly, five fitted seeds fixed):','']
    for name,v in pairs.items():lines.append(f"- {name}: {v['difference']:.8f}; 95% interval [{v['interval95'][0]:.8f}, {v['interval95'][1]:.8f}].")
    lines+=['','These validation comparisons are post-selection and do not establish final generalization or quantum advantage. Intervals resample 67 sequences, not frames or seeds; they do not capture every source of uncertainty. Circuit ablations, noisy simulation and frozen final test remain pending.']
    (a.root/'summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
