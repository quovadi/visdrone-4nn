"""CPU-only synthetic generation, stream integrity, and screening regression tests."""
import json
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from attacks.core import AttackConfig
from defenses.generation import generate_examples, ShardedExamples, sample_seed, disk_requirement
from defenses.generation_smoke import setup, run_smoke
from defenses.evaluation import evaluate
from defenses.preprocessing import Defense
from defenses.results import read_results
from defenses.artifacts import complete, backup, verify
from defenses.screening import screen
from training.consistency import tensor_digest


def fixture(tmp_path,name='pgd',batch=2):
    model,data,subset,info,cohort=setup(tmp_path/'inputs',tmp_path/'results')
    bundle=generate_examples(model,data,subset,info,AttackConfig(name,1/255,2,42),tmp_path/'results',batch,0)
    return model,data,subset,info,bundle


@pytest.mark.parametrize('name',['fgsm','pgd'])
def test_generation_parameters_and_identity(tmp_path,name):
    model,data,subset,info,bundle=fixture(tmp_path,name)
    state=tensor_digest(model.state_dict())
    reader=ShardedExamples(bundle,subset,info['checkpoint_sha256'],False)
    assert reader.attack['iterations']==(1 if name=='fgsm' else 2)
    assert reader.attack['alpha']==(1/255 if name=='fgsm' else 1/255/4)
    pair=reader.batch(0,6)
    assert pair['clean'].dtype==pair['fixed'].dtype==torch.float32
    assert (pair['clean']-pair['fixed']).abs().max()<=1/255+1e-6
    assert pair['fixed'].min()>=0 and pair['fixed'].max()<=1
    run=evaluate(model,data,subset,info,Defense(),tmp_path/'results',3,'fixed-example',bundle)
    _,rows,m=read_results(run,False)
    assert [r['sample_id'] for r in rows]==[o['sample_id'] for o in subset['objects']]
    assert m['baseline_clean']==m['defended_clean'] and m['baseline_fixed']==m['defended_fixed']
    assert state==tensor_digest(model.state_dict()) and all(p.grad is None for p in model.parameters())
    assert read_results(backup(run,tmp_path/'backup'),False)[2]==m


def test_seed_assignment_and_batch_boundaries(tmp_path):
    model,data,subset,info,bundle=fixture(tmp_path)
    seeds=[sample_seed(42,o['sample_id']) for o in subset['objects']]
    assert seeds==[sample_seed(42,o['sample_id']) for o in subset['objects'][::-1]][::-1]
    second=generate_examples(model,data,subset,info,AttackConfig('pgd',1/255,2,42),tmp_path/'results',3,0)
    a=ShardedExamples(bundle,subset,info['checkpoint_sha256'],False)
    b=ShardedExamples(second,subset,info['checkpoint_sha256'],False)
    assert torch.allclose(a.batch(0,6)['fixed'],b.batch(0,6)['fixed'],atol=1e-7)
    assert torch.equal(a.batch(1,4)['fixed'],a.batch(0,6)['fixed'][1:5])


@pytest.mark.parametrize('damage',['checkpoint','cohort','index','exclusion'])
def test_wrong_identities(tmp_path,damage):
    _,_,subset,info,bundle=fixture(tmp_path)
    subset=json.loads(json.dumps(subset));sha=info['checkpoint_sha256']
    if damage=='checkpoint':sha='foreign'
    elif damage=='cohort':subset['objects'].reverse()
    elif damage=='index':subset['validation_index_sha256']='foreign'
    else:subset['exclusion_sha256']='foreign'
    with pytest.raises(ValueError):ShardedExamples(bundle,subset,sha,False)


@pytest.mark.parametrize('damage',['corrupt','missing','duplicate','offset','order','extra','dtype','range','norm','seeds','partial'])
def test_shard_integrity(tmp_path,damage):
    _,_,subset,info,bundle=fixture(tmp_path)
    index=json.loads((bundle/'shards.json').read_text());first=bundle/index['shards'][0]['path']
    if damage=='corrupt':first.write_bytes(b'broken')
    elif damage=='missing':first.unlink()
    elif damage=='duplicate':index['shards'].append(index['shards'][0])
    elif damage=='offset':index['shards'][1]['offset']=0
    elif damage=='order':index['shards'].reverse()
    elif damage=='extra':torch.save({},bundle/'tensors'/'extra.pt')
    elif damage=='partial':(bundle/'status.json').write_text('{"state":"failed"}')
    else:
        pair=torch.load(first,weights_only=True)
        if damage=='dtype':pair['fixed']=pair['fixed'].half()
        elif damage=='range':pair['fixed'].fill_(2)
        elif damage=='norm':pair['fixed'].fill_(1)
        else:pair['sample_seeds'][0]+=1
        torch.save(pair,first)
    (bundle/'shards.json').write_text(json.dumps(index))
    # Test semantic checks too, not only published checksums.
    if damage not in ('corrupt','missing','partial'):
        (bundle/'run_manifest.json').unlink();complete(bundle)
    with pytest.raises((ValueError,FileNotFoundError)):ShardedExamples(bundle,subset,info['checkpoint_sha256'],False)


def test_disk_input_protection_and_failed_generation(tmp_path):
    assert disk_requirement(6,2,0)==10597172
    model,data,subset,info,_=setup(tmp_path/'inputs',tmp_path/'results')
    attack=AttackConfig('fgsm',1/255)
    with patch('defenses.generation.shutil.disk_usage',return_value=type('Disk',(),{'free':0})()):
        with pytest.raises(OSError,match='disk'):generate_examples(model,data,subset,info,attack,tmp_path/'results',2,0)
    assert not (tmp_path/'results'/'stage6'/'generated-examples').exists()
    with pytest.raises(ValueError):generate_examples(model,data,subset,info,attack,tmp_path/'inputs',2,0)
    info['input_files'][str(tmp_path/'inputs'/'exclusion.json')]='foreign'
    with pytest.raises(ValueError,match='input'):generate_examples(model,data,subset,info,attack,tmp_path/'results',2,0)
    info['input_files'].pop(str(tmp_path/'inputs'/'exclusion.json'))
    from defenses import generation
    actual=generation.generate;calls=[]
    def interrupted(*args,**kwargs):
        calls.append(1)
        if len(calls)>1:raise RuntimeError('interruption')
        return actual(*args,**kwargs)
    with patch('defenses.generation.generate',side_effect=interrupted):
        with pytest.raises(RuntimeError):generate_examples(model,data,subset,info,attack,tmp_path/'results',2,0)
    run=next((tmp_path/'results'/'stage6'/'generated-examples').iterdir())
    assert json.loads((run/'status.json').read_text())['state']=='failed'
    assert len(list((run/'tensors').glob('*.pt')))==1 and not (run/'run_manifest.json').exists()
    with pytest.raises(FileNotFoundError):ShardedExamples(run,subset,info['checkpoint_sha256'],False)


def test_gradients_and_frozen_files_are_preserved(tmp_path):
    model,data,subset,info,_=setup(tmp_path/'inputs',tmp_path/'results')
    for p in model.parameters():p.grad=torch.ones_like(p)
    original=[p.grad.clone() for p in model.parameters()]
    generate_examples(model,data,subset,info,AttackConfig('pgd',1/255,2),tmp_path/'results',2,0)
    assert all(torch.equal(p.grad,g) for p,g in zip(model.parameters(),original))


def test_screen_and_compatible_reuse(tmp_path):
    model,data,subset,info,bundle=fixture(tmp_path,'fgsm')
    inventory=screen(model,data,subset,info,bundle,tmp_path/'results',2)
    verify(inventory,'screenings')
    from defenses.screening import read_screening
    assert len(read_screening(inventory,False)[1])==15
    entries=json.loads((inventory/'inventory.json').read_text())['evaluations']
    assert len(entries)==15 and len({e['manifest_sha256'] for e in entries})==15
    runs=[e['run'] for e in entries]
    again=screen(model,data,subset,info,bundle,tmp_path/'results',2,runs)
    assert all(e['reused'] for e in json.loads((again/'inventory.json').read_text())['evaluations'])
    with pytest.raises(ValueError,match='duplicate'):screen(model,data,subset,info,bundle,tmp_path/'results',2,runs+[runs[0]])
    with pytest.raises(ValueError,match='Incompatible'):screen(model,data,subset,info,bundle,tmp_path/'results',3,runs)


def test_generation_smoke(tmp_path):
    bundles,runs=run_smoke(tmp_path/'results')
    assert len(bundles)==2 and len(runs)==4


def test_diagnostic_events_and_mutation_recovery(tmp_path):
    model,data,subset,info,_=setup(tmp_path/'inputs',tmp_path/'results')
    with torch.no_grad():model.classifier[-1].weight.zero_()
    torch.save(model.classifier.state_dict(),info['checkpoint'])
    from training.consistency import file_digest
    info['checkpoint_sha256']=file_digest(Path(info['checkpoint']))
    run=generate_examples(model,data,subset,info,AttackConfig('fgsm',1/255),tmp_path/'results',2,0)
    assert any(json.loads(line)['kind']=='zero_input_gradient' for line in (run/'diagnostics.jsonl').read_text().splitlines())
    state=tensor_digest(model.state_dict())
    from defenses import generation
    actual=generation.generate
    def mutate(*args,**kwargs):
        result=actual(*args,**kwargs)
        with torch.no_grad():model.mean.add_(1)
        return result
    with patch('defenses.generation.generate',side_effect=mutate):
        with pytest.raises(ValueError,match='state'):generate_examples(model,data,subset,info,AttackConfig('fgsm',1/255),tmp_path/'results',6,0)
    assert tensor_digest(model.state_dict())==state
    assert verify(run,'generated-examples')['layout']=='rgb-paired-shards-v1'


def test_post_generation_input_mutation_rejected(tmp_path):
    model,data,subset,info,_=setup(tmp_path/'inputs',tmp_path/'results')
    from defenses import generation
    actual=generation.generate
    def mutate(*args,**kwargs):
        result=actual(*args,**kwargs)
        (tmp_path/'inputs'/'exclusion.json').write_text('{"changed":true}')
        return result
    with patch('defenses.generation.generate',side_effect=mutate):
        with pytest.raises(ValueError,match='input changed'):generate_examples(model,data,subset,info,AttackConfig('fgsm',1/255),tmp_path/'results',6,0)


def test_code_provenance_reuse_is_strict(tmp_path):
    model,data,subset,info,bundle=fixture(tmp_path,'fgsm')
    inventory=screen(model,data,subset,info,bundle,tmp_path/'results',2)
    runs=[e['run'] for e in json.loads((inventory/'inventory.json').read_text())['evaluations']]
    from defenses.artifacts import current_provenance
    changed=current_provenance();changed['git_commit']='foreign'
    with patch('defenses.screening.current_provenance',return_value=changed):
        with pytest.raises(ValueError,match='Incompatible'):screen(model,data,subset,info,bundle,tmp_path/'results',2,runs)
