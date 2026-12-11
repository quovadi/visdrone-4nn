"""Validation reproduction identities and Square record invariants; no new attack."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import torch
from attacks.data import selected_validation, canonical_hash
from defenses.artifacts import create, complete, verify
from training.checkpoint import write_json
from training.consistency import file_digest
from training.storage import check_separate

COHORT = 'validation-reproduction-v1'


def import_validation_subset(index,historical_subset,output,expected_index_sha,expected_subset_sha,*,seed=42,size=256,synthetic=False):
    for path in (Path(index).parent,historical_subset):check_separate(output,path)
    before=file_digest(Path(historical_subset))
    saved=json.loads(Path(historical_subset).read_text())
    records,expected=selected_validation(index,seed,size)
    if (expected['index_sha256']!=expected_index_sha or expected['subset_sha256']!=expected_subset_sha
            or canonical_hash(saved)!=canonical_hash(expected)
            or any(not r.image.startswith('VisDrone2019-DET-val/images/') for r in records)):
        raise ValueError('Historical frozen validation identities/index/protocol mismatch')
    if file_digest(Path(historical_subset))!=before:raise ValueError('Historical subset changed')
    run=create(output,'validation-cohorts',{'synthetic':synthetic,'historical_subset_sha256':before,
        'historical_subset':str(Path(historical_subset).resolve()),'seed':seed,'size':size,
        'expected_index_sha256':expected_index_sha,'expected_subset_sha256':expected_subset_sha})
    write_json(run/'subset.json',{**saved,'cohort_type':COHORT,'validation_index_sha256':expected_index_sha,'exclusion_sha256':None})
    complete(run)
    return run


def read_validation_cohort(run,index,research=True):
    cfg=verify(run,'validation-cohorts',research)
    records,current=selected_validation(index,cfg['seed'],cfg['size'])
    expected={**current,'cohort_type':COHORT,'validation_index_sha256':current['index_sha256'],'exclusion_sha256':None}
    saved=json.loads((Path(run)/'subset.json').read_text())
    if (canonical_hash(saved)!=canonical_hash(expected) or current['index_sha256']!=cfg['expected_index_sha256']
            or current['subset_sha256']!=cfg['expected_subset_sha256']
            or any(not r.image.startswith('VisDrone2019-DET-val/images/') for r in records)):
        raise ValueError('Validation reproduction cohort/index mismatch')
    return records,saved


@contextmanager
def square_precision():
    precision=torch.get_float32_matmul_precision()
    cudnn=torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32=False
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32=cudnn


def square_records(result,identities,labels,seeds):
    return [{'sample_id':o['sample_id'],'true_class':int(labels[i]),'attack_seed':seeds[i],
        'clean_prediction':int(result['clean_prediction'][i]),'final_prediction':int(result['prediction'][i]),
        'queries':int(result['queries'][i]),'success':bool(result['success'][i]),
        'first_success_query':result['first_success_query'][i],'final_margin':float(result['margin'][i]),
        'accepted_updates':result['accepted_updates'][i],'stop_reason':result['stop_reason'][i],
        'linf':float(result['linf'][i])} for i,o in enumerate(identities)]


def validate_square_records(records,objects,params,norms,clean,fixed):
    if len(records)!=len(objects) or len(norms)!=len(objects):raise ValueError('Square query coverage mismatch')
    for i,(r,o,distance) in enumerate(zip(records,objects,norms)):
        if type(r['true_class']) is not int or type(r['attack_seed']) is not int or r['sample_id']!=o['sample_id'] or r['true_class']!=o['label'] or r['attack_seed']!=o['attack_seed']:
            raise ValueError('Square query identities/seeds mismatch')
        if any(type(r[k]) is not int or not 0<=r[k]<10 for k in ('clean_prediction','final_prediction')):
            raise ValueError('Invalid Square predictions')
        q=r['queries'];success=r['success'];correct=r['clean_prediction']==o['label'];reason=r['stop_reason']
        if (type(q) is not int or not 1<=q<=params['max_queries'] or type(success) is not bool
                or success!=(correct and r['final_prediction']!=o['label'])
                or type(r['accepted_updates']) is not int or not 0<=r['accepted_updates']<=max(0,q-2)
                or type(r['final_margin']) not in (int,float) or type(r['linf']) not in (int,float)
                or not math.isfinite(r['final_margin']) or not math.isfinite(r['linf']) or r['linf']!=distance
                or reason not in ('clean_incorrect','epsilon_zero','success','budget','no_effective_proposal')
                or (correct and params['epsilon']>0 and params['max_queries']>1 and q<2)
                or (reason=='no_effective_proposal' and q>=params['max_queries'])
                or (reason=='success')!=success or (reason=='budget' and q!=params['max_queries'])
                or (not correct and (q!=1 or reason!='clean_incorrect' or r['final_prediction']!=r['clean_prediction']))
                or (params['epsilon']==0 and correct and (q!=1 or reason!='epsilon_zero'))
                or (reason=='clean_incorrect' and correct)
                or (reason=='epsilon_zero' and (not correct or params['epsilon']!=0))
                or (r['final_prediction']==o['label'] and r['final_margin']<0)
                or (r['final_prediction']!=o['label'] and r['final_margin']>0)):
            raise ValueError('Square query/success/margin inconsistency')
        first=r['first_success_query']
        if success:
            if type(first) is not int or not 1<first==q or params['epsilon']==0:raise ValueError('Invalid Square first-success query')
        elif first is not None:raise ValueError('Unsuccessful Square sample has first success')
        if not correct or params['epsilon']==0:
            if distance!=0 or not torch.equal(clean[i],fixed[i]):raise ValueError('Unattacked Square sample changed')
