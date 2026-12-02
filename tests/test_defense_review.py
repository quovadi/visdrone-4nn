"""Independent-review regressions: provenance, verified constraints and chunks."""
import csv
import json
from pathlib import Path
import pytest
import torch
from defenses.__main__ import validate_indices
from defenses.data import prepare, read_cohort
from defenses.smoke import fixture, run_smoke
from defenses.examples import validate_attack
from defenses.metrics import summarize
from defenses.evaluation import snapshot_state
from defenses.results import read_results
from defenses.artifacts import complete, backup
from training.consistency import file_digest
from training.checkpoint import write_json


def test_alternative_validation_cohort_and_missing_baseline_metadata(tmp_path):
    train,val=fixture(tmp_path/'inputs')
    info={'training_metadata':{'data':{'index_sha256':{'train':file_digest(train),'validation':file_digest(val)}}}}
    run=prepare(train,val,tmp_path/'results',target=5)
    _,cohort=read_cohort(run,train,val)
    validate_indices(cohort,info)
    raw=json.loads(val.read_text());raw[0]['label']=9;val.write_text(json.dumps(raw))
    alternative=prepare(train,val,tmp_path/'results',target=5)
    _,valid_alternative=read_cohort(alternative,train,val)
    with pytest.raises(ValueError,match='validation'): validate_indices(valid_alternative,info)
    for bad in ({},{'training_metadata':{'data':{'index_sha256':{'train':file_digest(train)}}}}):
        with pytest.raises(ValueError): validate_indices(cohort,bad)


def tensors():
    clean=torch.full((2,3,4,4),.5)
    return {'clean':clean,'fixed':clean+1/255}


def metadata():
    return {'name':'pgd','norm':'linf','epsilon':1/255,'targeted':False,
            'checkpoint_sha256':'test-checkpoint','producer_provenance':{'commit':'external-producer'}}


def test_verified_linf_and_arbitrary_metadata():
    result=validate_attack(tensors(),metadata(),'test-checkpoint')
    assert result['verification']['status']=='verified_linf_constraints'
    assert result['verification']['algorithm_authenticated'] is False
    assert result['verification']['linf_per_example']==[float((tensors()['fixed']-tensors()['clean']).abs().max())]*2
    arbitrary=validate_attack(tensors(),{'name':'custom transform','targeted':False,'checkpoint_sha256':'test-checkpoint'})
    assert arbitrary['verification']['status']=='unverified_fixed_transformation'
    assert validate_attack(tensors(),None) is None


@pytest.mark.parametrize('field,value',[('name',''),('norm','l2'),('epsilon',float('nan')),
    ('epsilon',float('inf')),('epsilon',-.1),('epsilon',.1),('producer_provenance',{}),('targeted',True)])
def test_bad_linf_configuration(field,value):
    attack=metadata();attack[field]=value
    with pytest.raises(ValueError): validate_attack(tensors(),attack)


@pytest.mark.parametrize('field',['name','norm','epsilon','producer_provenance'])
def test_missing_linf_claim_fields(field):
    attack=metadata();del attack[field]
    with pytest.raises(ValueError): validate_attack(tensors(),attack)


def test_linf_constraint_and_verification_spoof_rejected():
    pair=tensors();pair['fixed']+=.01
    with pytest.raises(ValueError,match='budget'): validate_attack(pair,metadata())
    attack=metadata();attack['verification']={'status':'verified_linf_constraints'}
    with pytest.raises(ValueError,match='differs'): validate_attack(tensors(),attack)


def test_attack_specific_recovery_and_unverified_asr():
    rows=[dict(true_class=0,baseline_clean=0,defended_clean=0,baseline_fixed=1,defended_fixed=0),
          dict(true_class=1,baseline_clean=2,defended_clean=1,baseline_fixed=2,defended_fixed=1),
          dict(true_class=2,baseline_clean=2,defended_clean=2,baseline_fixed=3,defended_fixed=3)]
    metrics=summarize(rows,'fixed-example',{'targeted':False},version=2)
    assert metrics['fixed_transitions']['recovery_rate']==2/3
    assert metrics['attack_recovery']=={'numerator':1,'denominator':2,'rate':.5}
    assert metrics['asr_available'] is False and metrics['baseline_asr'] is None
    verified=validate_attack(tensors(),metadata())
    metrics=summarize(rows,'fixed-example',verified,version=2)
    assert metrics['asr_available'] and metrics['baseline_asr']==1
    assert summarize(rows[1:2],'fixed-example',version=2)['attack_recovery']=={'numerator':0,'denominator':0,'rate':None}


def test_cpu_snapshot_is_independent():
    model=torch.nn.BatchNorm1d(2)
    original=snapshot_state(model)
    assert all(t.device.type=='cpu' for t in original.values())
    model.running_mean.add_(3)
    assert torch.equal(original['running_mean'],torch.zeros(2))
    model.load_state_dict(original)
    assert torch.equal(model.running_mean,torch.zeros(2))


@pytest.mark.parametrize('damage',['missing','changed','duplicate','order'])
def test_chunks_integrity(tmp_path,damage):
    clean,_=run_smoke(tmp_path/'output')
    chunks=sorted((clean/'predictions').glob('*.csv'))
    if damage=='missing': chunks[1].unlink()
    else:
        with chunks[1].open() as stream: rows=list(csv.DictReader(stream))
        if damage=='changed': rows[0]['baseline_clean']='9'
        if damage=='duplicate': rows[1]=rows[0].copy()
        if damage=='order': rows.reverse()
        with chunks[1].open('w',newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    (clean/'run_manifest.json').unlink();complete(clean)
    with pytest.raises(ValueError): read_results(clean,research=False)


def test_legacy_completed_results_remain_readable(tmp_path):
    clean,fixed=run_smoke(tmp_path/'output')
    for run in (clean,fixed):
        config=json.loads((run/'config.json').read_text())
        config.pop('prediction_layout');config.pop('metrics_version')
        if config['attack']: config['attack'].pop('verification',None)
        write_json(run/'config.json',config)
        # Simulate the original persisted formulas; no historical artifact is changed.
        with (run/'predictions.csv').open() as stream: rows=list(csv.DictReader(stream))
        for r in rows:
            for k in ('true_class','baseline_clean','defended_clean','baseline_fixed','defended_fixed'):
                if k in r:r[k]=int(r[k])
        write_json(run/'metrics.json',summarize(rows,config['mode'],config['attack'],version=1))
        import shutil
        shutil.rmtree(run/'predictions')
        (run/'run_manifest.json').unlink();complete(run)
        assert len(read_results(run,research=False)[1])==6


def test_linear_csv_writes_and_failed_run_chunks(tmp_path,monkeypatch):
    import defenses.evaluation as evaluation
    writes=[]
    real=evaluation.write_csv
    def record(path,rows,fields):
        writes.append((Path(path).name,len(rows)))
        return real(path,rows,fields)
    monkeypatch.setattr(evaluation,'write_csv',record)
    run_smoke(tmp_path/'output')
    assert [n for name,n in writes if name=='predictions.csv']==[6,6]
    assert [n for name,n in writes if name.startswith('batch-')]==[2]*6
    call=[0]
    transform=evaluation.transform
    def fail(x,defense):
        call[0]+=1
        if call[0]==2:raise RuntimeError('synthetic interruption')
        return transform(x,defense)
    monkeypatch.setattr(evaluation,'transform',fail)
    with pytest.raises(RuntimeError,match='interruption'): run_smoke(tmp_path/'failed')
    run=next((tmp_path/'failed'/'stage6'/'evaluations').iterdir())
    assert json.loads((run/'status.json').read_text())['state']=='failed'
    assert len(list((run/'predictions').glob('*.csv')))==1
    assert not (run/'predictions.csv').exists() and not (run/'run_manifest.json').exists()


def test_verified_linf_import_evaluation_and_backup(tmp_path):
    from defenses.examples import import_examples
    from defenses.data import read_cohort
    from defenses.evaluation import evaluate
    from defenses.preprocessing import Defense
    from attacks.data import dataset
    from data.visdrone import ClassificationTransform
    train,val=fixture(tmp_path/'inputs')
    cohort=prepare(train,val,tmp_path/'results',target=5,synthetic=True)
    records,subset=read_cohort(cohort,train,val,research=False)
    ds=dataset(tmp_path/'inputs',records,ClassificationTransform())
    clean=torch.stack([x for x,y in ds])
    pair={'clean':clean,'fixed':(clean+1/255).clamp(0,1),'sample_ids':[o['sample_id'] for o in subset['objects']]}
    tensor=tmp_path/'rgb.pt';torch.save(pair,tensor)
    model=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,10))
    checkpoint=tmp_path/'toy.pt';torch.save(model.state_dict(),checkpoint)
    attack={**metadata(),'checkpoint_sha256':file_digest(checkpoint)}
    examples=import_examples(tensor,cohort,tmp_path/'results',attack)
    info={'checkpoint':str(checkpoint),'checkpoint_sha256':file_digest(checkpoint),'synthetic':True}
    run=evaluate(model,ds,subset,info,Defense(),tmp_path/'results',2,'fixed-example',examples)
    cfg,rows,metrics=read_results(run,research=False)
    assert metrics['asr_available'] is True
    diagnostic=json.loads((run/'perturbation_verification.json').read_text())
    assert diagnostic['status']=='verified_linf_constraints' and len(diagnostic['linf_per_example'])==6
    destination=backup(run,tmp_path/'backup')
    assert read_results(destination,research=False)[2]==metrics
