#!/usr/bin/env python3
"""Evaluate frozen selected fits on full validation dropouts and sampled corruption pilot."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.thesis_experiments.jobs import aggregate,load_plan,completed_case
from src.thesis_experiments.detector_cache import iter_cache,sensor_record
from src.thesis_experiments.features import transform_features
from src.thesis_experiments.metrics import evaluation_data,evaluate
from src.thesis_experiments.models import ClassicalModel
from src.thesis_experiments.neural_fusion import NeuralFusion
from src.thesis_experiments.provenance import sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--cache-root',type=Path,default=Path('outputs/caches/v1'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    aggregate(a.run)
    plan=load_plan(a.run)
    metadata=json.loads((a.run/'caches/prepared/data.json').read_text())
    clean=list(iter_cache(a.cache_root/'clean/val'))
    pilot=list(iter_cache(a.cache_root/'pilot/val_3_per_sequence'))
    assert all(r['split']=='val' for r in clean+pilot)
    assert len({r['key'] for r in clean})==61999 and len({r['key'] for r in pilot})==201
    clean_record=json.loads((a.cache_root/'clean/val/CACHE.json').read_text())
    pilot_record=json.loads((a.cache_root/'pilot/val_3_per_sequence/CACHE.json').read_text())
    for field in ('phase2_manifest_sha256','development_manifest_sha256','corruption_specification_sha256'):
        assert clean_record['context'][field]==pilot_record['context'][field]
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    models=[]
    for i,c in enumerate(plan['plan']['cases']):
        marker,folder=completed_case(a.run,i)
        result_path=folder/marker['result'];result=json.loads(result_path.read_text())
        classical=c['kind'] in ('svm','forest')
        model=ClassicalModel.load(result_path.parent/'model.joblib') if classical else NeuralFusion.load(result_path.parent/'model.pt')
        models.append((c,model,classical,result['selected_threshold']))
    conditions={('pilot',cid):[r for r in pilot if r['condition']==cid] for cid in sorted({r['condition'] for r in pilot})}
    assert len(conditions)==33
    conditions['full_validation','clean']=clean
    for sensor in ('rgb','thermal'):
        cid=sensor+'_dropout'
        conditions['full_validation',cid]=[{**r,'condition':cid,sensor:sensor_record(None,omitted=True,source_condition=cid)} for r in clean]
    report={'scope':'Development only; full clean/dropouts plus 201-pair-per-condition pilot; no test, fitting or threshold tuning',
            'threshold_policy':'Freeze each clean-validation-selected threshold; do not reselect under corruption',
            'source_run_completion_sha256':sha256_file(a.run/'COMPLETED.json'),
            'analysis_source_sha256':sha256_file(Path(__file__)),
            'cache_context_ids':{'clean':clean_record['context_id'],'pilot':pilot_record['context_id']},'conditions':{}}
    for (scope,cid),rows in conditions.items():
        print(scope,cid,len(rows),flush=True)
        raw,norm,clipping=transform_features(rows,metadata['features'])
        data=evaluation_data(rows)
        entry={'frames':len(rows),'sequences':len(data['sequences']),'clipping':clipping,'models':{}}
        for c,model,classical,threshold in models:
            probability,u=model.predict(raw if classical else norm)
            metrics=evaluate(data,probability,u,threshold=threshold)
            entry['models'][c['id']]={'kind':c['kind'],'seed':c['seed'],'threshold':threshold,
                **{k:metrics[k] for k in ('edtc_sequence_mean','brier','ece','balanced_accuracy','ap50','map50_95','brier_support','accepted','absent_outputs','present_no_output')}}
        entry['summary']={}
        for kind in ('mlp','vqc','svm','forest'):
            records=[v for v in entry['models'].values() if v['kind']==kind]
            entry['summary'][kind]={}
            for metric in ('edtc_sequence_mean','brier','ece','balanced_accuracy','ap50','map50_95'):
                values=[r[metric] for r in records if r[metric] is not None]
                entry['summary'][kind][metric]={'mean':float(np.mean(values)),'seed_std':float(np.std(values,ddof=1))} if values else None
        report['conditions'][scope+'/'+cid]=entry
        (a.output/'PARTIAL.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (a.output/'PARTIAL.json').unlink()
    (a.output/'COMPLETED.json').write_text(json.dumps({'report_sha256':sha256_file(a.output/'report.json'),'conditions':len(conditions)},indent=2)+'\n')

if __name__=='__main__':main()
