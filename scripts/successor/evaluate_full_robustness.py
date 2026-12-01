#!/usr/bin/env python3
"""Frozen full-validation robustness evaluation, one condition per CPU task."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.thesis_experiments.jobs import verify_files, task_lock
from src.thesis_experiments.detector_cache import digest, immutable_json, iter_cache, sensor_record
from src.thesis_experiments.features import transform_features
from src.thesis_experiments.metrics import evaluation_data,evaluate,select_threshold,robustness_summary
from src.thesis_experiments.fusion import predict_reference,disagreement
from src.thesis_experiments.models import ClassicalModel
from src.thesis_experiments.neural_fusion import NeuralFusion
from src.thesis_experiments.provenance import sha256_file
from src.thesis_experiments.io import atomic_write_json


def condition_ids():
    """List clean, corruption and dropout IDs in job-array order without image dependencies."""
    from src.thesis_experiments.detector_contract import EXPECTED_PROTOCOL_SHA256

    path = ROOT / "experiments/protocol/v1.json"
    if sha256_file(path) != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("frozen protocol changed")
    settings = json.loads(path.read_text())["corruptions"]
    families = (
        ("rgb_gaussian_noise", "gaussian_noise_sigma"),
        ("thermal_gaussian_noise", "gaussian_noise_sigma"),
        ("rgb_gaussian_blur", "gaussian_blur_sigma"),
        ("thermal_gaussian_blur", "gaussian_blur_sigma"),
        ("rgb_illumination", "rgb_illumination_multiplier"),
        ("thermal_contrast", "thermal_contrast_multiplier"),
    )
    corruptions = [
        f"{family}_s{severity}"
        for family, key in families
        for severity in range(1, len(settings[key]) + 1)
    ]
    return ["clean", *corruptions, "rgb_dropout", "thermal_dropout"]


def verified_run(run):
    """Require a completed seed plan and the same scientific source used during fitting."""
    marker=json.loads((run/'COMPLETED.json').read_text())
    verify_files(run,marker)
    plan=json.loads((run/'PLAN.json').read_text())
    if digest(plan['plan']) != marker['plan_id'] or plan['plan_id'] != marker['plan_id'] or plan['plan']['mode']!='seeds':
        raise ValueError('completed seed-plan identity mismatch')
    for name in ['features.py','metrics.py','fusion.py','models.py','neural_fusion.py']:
        relative='src/thesis_experiments/'+name
        if sha256_file(ROOT/relative)!=plan['plan']['source_sha256'][relative]:
            raise ValueError('scientific implementation differs from fitted source: '+name)
    return plan


def contract(a):
    """Bind this evaluation to the fit, cache verification record and source digests."""
    return {'run_completion_sha256':sha256_file(a.run/'COMPLETED.json'),
            'verified_caches_sha256':sha256_file(a.cache_root/'corrupted_validation_full/FULL_VALIDATION_VERIFIED.json'),
            'source_sha256':sha256_file(Path(__file__)),
            'scientific_sources':{str(p.relative_to(ROOT)):sha256_file(p) for p in sorted((ROOT/'src/thesis_experiments').glob('*.py'))}}


def prepare(a):
    """Freeze reference-model thresholds on the clean validation parent."""
    plan=verified_run(a.run)
    rows=list(iter_cache(a.cache_root/'clean/val'))
    metadata=json.loads((a.run/'caches/prepared/data.json').read_text())
    if {r['context_id'] for r in rows}!={metadata['input_context_ids'][1]}:
        raise ValueError('wrong clean validation parent')
    verification=json.loads((a.cache_root/'corrupted_validation_full/FULL_VALIDATION_VERIFIED.json').read_text())
    cs=[c for c in condition_ids() if c not in ('clean','rgb_dropout','thermal_dropout')]
    if {x['condition'] for x in verification['conditions']}!=set(cs) or verification['clean_parent_context_id']!=metadata['input_context_ids'][1]:
        raise ValueError('wrong full-cache verification coverage/parent')
    expected=contract(a)
    refs={}
    for method in ['rgb','thermal','naive','abf','dbf']:
        p,u=predict_reference(rows,method,exponent=1.)
        d=evaluation_data(rows,method if method in ('rgb','thermal') else None)
        refs[method]={'threshold':select_threshold(d,p),'exponent':1.,'policy':'fixed protocol grid on clean validation only'}
    a.output.mkdir(parents=True,exist_ok=False)
    document={'contract':expected,'conditions':condition_ids(),
        'references':refs,'test_accessed':False,'training_performed':False,
        'threshold_policy':'saved per-fit clean-selected thresholds; reference thresholds selected on clean only, before full-condition evaluation'}
    atomic_write_json(a.output/'PLAN.json',document)
    print('Frozen evaluation plan:',len(document['conditions']),'conditions, 20 learned fits + five inherited references',flush=True)


def worker(a):
    """Score one validation condition with the frozen fits and references."""
    plan=verified_run(a.run)
    frozen=json.loads((a.output/'PLAN.json').read_text())
    if contract(a)!=frozen['contract']:raise ValueError('evaluation inputs/source drift')
    if not 0<=a.index<33:raise ValueError('condition index out of range')
    cid=frozen['conditions'][a.index]
    folder=a.output/'conditions'/cid
    folder.mkdir(parents=True,exist_ok=True)
    with task_lock(folder/'.lock',digest(frozen)):
        if (folder/'COMPLETED.json').exists():
            marker=json.loads((folder/'COMPLETED.json').read_text());verify_files(folder,marker)
            if marker['plan_id']!=digest(frozen):raise ValueError('completion belongs to different plan')
            print(cid,'verified/reused');return
        started=time.perf_counter()
        metadata=json.loads((a.run/'caches/prepared/data.json').read_text())
        clean=list(iter_cache(a.cache_root/'clean/val'))
        if cid=='clean':rows=clean
        elif cid.endswith('_dropout'):
            sensor=cid.split('_')[0]
            rows=[{**r,'condition':cid,sensor:sensor_record(None,omitted=True,source_condition=cid)} for r in clean]
        else:
            path=a.cache_root/'corrupted_validation_full'/cid
            verification=json.loads((a.cache_root/'corrupted_validation_full/FULL_VALIDATION_VERIFIED.json').read_text())
            expected=next(x['completion_sha256'] for x in verification['conditions'] if x['condition']==cid)
            if sha256_file(path/'COMPLETED.json')!=expected:raise ValueError('cache completion changed')
            rows=list(iter_cache(path))
        if any(r['split']!='val' or r['condition']!=cid for r in rows):raise ValueError('validation-only single condition required')
        if [r['key'] for r in rows]!=[r['key'] for r in clean]:raise ValueError('paired membership/order mismatch')
        raw,norm,clipping=transform_features(rows,metadata['features'])
        data=evaluation_data(rows)
        all_metrics={}
        torch.set_num_threads(2)
        for case in plan['plan']['cases']:
            cfolder=a.run/'models'/case['id']
            marker=json.loads((cfolder/'COMPLETED.json').read_text())
            result_path=cfolder/marker['result'];r=json.loads(result_path.read_text())
            classical=case['kind'] in ('svm','forest')
            model=ClassicalModel.load(result_path.parent/'model.joblib') if classical else NeuralFusion.load(result_path.parent/'model.pt')
            p,u=model.predict(raw if classical else norm)
            m=evaluate(data,p,u,threshold=r['selected_threshold'])
            if cid=='clean':
                for key in ('edtc_sequence_mean','brier','ap50','map50_95'):
                    np.testing.assert_allclose(m[key],r['validation_selected_threshold'][key],rtol=0,atol=1e-12)
            all_metrics[case['id']]={'kind':case['kind'],'seed':case['seed'],'metrics':m}
            np.savez_compressed(folder/(case['id']+'.npz'),probability=p,**({'uncertainty':u} if u is not None else {}))
            print(cid,case['id'],'completed',flush=True)
        for method,setting in frozen['references'].items():
            p,u=predict_reference(rows,method,exponent=setting['exponent'])
            d=evaluation_data(rows,method if method in ('rgb','thermal') else None)
            all_metrics['reference_'+method]={'kind':method,'seed':None,'metrics':evaluate(d,p,u,threshold=setting['threshold'])}
            np.savez_compressed(folder/('reference_'+method+'.npz'),probability=p,uncertainty=u)
        conflict=disagreement(rows)
        report={'condition':cid,'frames':len(rows),'sequences':len(data['sequences']),'clipping':clipping,
            'seconds':time.perf_counter()-started,'models':all_metrics,
            'conflict':{k:{'mean':float(v.mean()),'maximum':float(v.max()),'nonzero_count':int(np.count_nonzero(v))} for k,v in conflict.items()},
            'plan_id':digest(frozen),'test_accessed':False}
        atomic_write_json(folder/'report.json',report)
        files=[folder/'report.json',*sorted(folder.glob('*.npz'))]
        atomic_write_json(folder/'COMPLETED.json',{'plan_id':digest(frozen),'files':{p.name:sha256_file(p) for p in files}})
        print(cid,'COMPLETED',flush=True)


def aggregate(a):
    """Check completed conditions and summarize the full validation comparison."""
    frozen=json.loads((a.output/'PLAN.json').read_text())
    if contract(a)!=frozen['contract']:raise ValueError('source/input drift')
    reports={}
    files=[a.output/'PLAN.json']
    for cid in frozen['conditions']:
        folder=a.output/'conditions'/cid;marker=json.loads((folder/'COMPLETED.json').read_text())
        if marker['plan_id']!=digest(frozen):raise ValueError('condition belongs to another plan')
        verify_files(folder,marker)
        reports[cid]=json.loads((folder/'report.json').read_text())
        files += [folder/'COMPLETED.json',*(folder/name for name in marker['files'])]
    corruptions=[c for c in condition_ids() if c not in ('clean','rgb_dropout','thermal_dropout')]
    summaries={}
    for kind in ('mlp','vqc','svm','forest'):
        by_seed=[]
        for seed in (11,22,33,44,55):
            metrics={cid:next(r['metrics'] for r in report['models'].values() if r['kind']==kind and r['seed']==seed) for cid,report in reports.items()}
            by_seed.append(robustness_summary(metrics,corruptions))
        summaries[kind]={metric:{'mean':float(np.mean([x['metrics'][metric]['mean'] for x in by_seed])),
            'seed_std':float(np.std([x['metrics'][metric]['mean'] for x in by_seed],ddof=1))} for metric in ('edtc_sequence_mean','brier','ece','ap50','map50_95')}
    refs={method:robustness_summary({cid:report['models']['reference_'+method]['metrics'] for cid,report in reports.items()},corruptions) for method in frozen['references']}
    atomic_write_json(a.output/'summary.json',{'conditions':reports,'learned_30_corruption_summary':summaries,'reference_robustness':refs,'test_accessed':False,'training_performed':False})
    files.append(a.output/'summary.json')
    atomic_write_json(a.output/'COMPLETED.json',{'plan_id':digest(frozen),'files':{str(p.relative_to(a.output)):sha256_file(p) for p in files}})
    print('All 33 conditions verified and aggregated',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','worker','aggregate'])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--cache-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--index',type=int)
    a=p.parse_args()
    {'prepare':prepare,'worker':worker,'aggregate':aggregate}[a.stage](a)

if __name__=='__main__':main()
