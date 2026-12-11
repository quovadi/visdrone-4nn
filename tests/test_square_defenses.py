"""CPU Square reproduction/cohort/query/selected-grid regressions."""
import json
from pathlib import Path
import shutil
from unittest.mock import patch
import pytest
import torch
from torch import nn
from attacks.square import SquareConfig
from attacks.data import selected_validation
from defenses.square_support import import_validation_subset, read_validation_cohort
from defenses.square_smoke import setup, run_smoke
from defenses.generation import generate_examples, ShardedExamples
from defenses.square_comparison import compare_history
from defenses.square_cli import SQUARE_GRID
from defenses.screening import selected_grid, screen, read_screening
from defenses.preprocessing import Defense
from defenses.artifacts import complete
from attacks.square_evaluation import evaluate_square
from training.checkpoint import write_json
from training.consistency import file_digest, tensor_digest


def bundle_fixture(tmp_path):
    model,data,subset,info,cfg,old,cohort=setup(tmp_path/'inputs',tmp_path/'results')
    bundle=generate_examples(model,data,subset,info,SquareConfig(4/255,4,.05,42),tmp_path/'results',2,0)
    return model,data,subset,info,cfg,old,cohort,bundle


def test_frozen_validation_import_and_mismatches(tmp_path):
    model,data,subset,info,cfg,old,cohort,bundle=bundle_fixture(tmp_path)
    index=Path(info['validation_index']);source=tmp_path/'inputs'/'historical-subset.json'
    assert read_validation_cohort(cohort,index,False)[1]['objects']==subset['objects']
    for key in ('attack_seed','label','index_row','image','box'):
        changed=json.loads(source.read_text())
        value=changed['objects'][0][key]
        changed['objects'][0][key]=([0,0,1,1] if key=='box' else value+'changed' if key=='image' else value+1)
        write_json(source,changed)
        with pytest.raises(ValueError):import_validation_subset(index,source,tmp_path/'results',old['index_sha256'],old['subset_sha256'],size=6,synthetic=True)
        write_json(source,old)
    with pytest.raises(ValueError):import_validation_subset(index,source,tmp_path/'results','foreign',old['subset_sha256'],size=6,synthetic=True)
    index.write_text(index.read_text()+' ')
    with pytest.raises(ValueError):read_validation_cohort(cohort,index,False)


def test_query_accounting_unsuccessful_and_clean_incorrect(tmp_path):
    model,data,subset,info,cfg,old,cohort,bundle=bundle_fixture(tmp_path)
    reader=ShardedExamples(bundle,subset,info['checkpoint_sha256'],False)
    records=reader.square_queries
    assert [r['queries'] for r in records]==[4 if o['label']==0 else 1 for o in subset['objects']]
    for r in records:
        assert r['success'] is False and r['first_success_query'] is None
        assert r['stop_reason']==('budget' if r['true_class']==0 else 'clean_incorrect')
        if r['true_class']!=0:assert r['linf']==0
    assert reader.cfg['reproduction'] is True and reader.cfg['tf32'] is False
    assert reader.attack['rng']=='numpy.PCG64_per_sample'
    assert reader.cfg['cohort_type']=='validation-reproduction-v1'


def test_initialization_success_exact_two_queries_no_autograd(tmp_path):
    model,data,subset,info,*_=setup(tmp_path/'inputs',tmp_path/'results')
    class Oracle(nn.Module):
        def __init__(self):
            super().__init__();self.dummy=nn.Parameter(torch.zeros(1));self.calls=[]
        def forward(self,x):
            assert not torch.is_grad_enabled()
            self.calls.append(len(x))
            logits=torch.full((len(x),10),-10.)
            logits[:,0 if len(self.calls)==1 else 1]=10
            return logits
    model.classifier=Oracle()
    with patch('torch.autograd.grad',side_effect=AssertionError('Black box only')):
        run=generate_examples(model,data,subset,info,SquareConfig(4/255,4,.05,42),tmp_path/'results',6,0)
    records=ShardedExamples(run,subset,info['checkpoint_sha256'],False).square_queries
    assert model.classifier.calls==[6,2]
    assert sum(r['queries'] for r in records)==8
    assert [r['first_success_query'] for r in records]==[2 if o['label']==0 else None for o in subset['objects']]
    assert all(r['stop_reason']=='success' for r in records if r['true_class']==0)


@pytest.mark.parametrize('field,value',[('queries',0),('first_success_query',2),('accepted_updates',99),('stop_reason','success'),('final_margin',float('inf')),('attack_seed',0)])
def test_corrupt_query_metadata_is_rejected(tmp_path,field,value):
    *_,subset,info,cfg,old,cohort,bundle=bundle_fixture(tmp_path)
    path=bundle/'tensors'/'batch-0000000.pt'
    data=torch.load(path,weights_only=True);data['square_queries'][0][field]=value;torch.save(data,path)
    (bundle/'run_manifest.json').unlink();complete(bundle)
    with pytest.raises(ValueError):ShardedExamples(bundle,subset,info['checkpoint_sha256'],False)


def test_historical_agreement_difference_and_identity_rejection(tmp_path):
    model,data,subset,info,cfg,old,cohort,bundle=bundle_fixture(tmp_path)
    historical=evaluate_square(model,data,old,info,cfg,SquareConfig(4/255,4,.05,42),tmp_path/'history',batch_size=2)
    result=compare_history(bundle,historical,tmp_path/'results',False)
    assert json.loads((result/'agreement.json').read_text())['exact_agreement']
    query=historical/'queries'/'batch-0000000.json'
    records=json.loads(query.read_text());records[0]['final_margin']+=.25;write_json(query,records)
    changed=compare_history(bundle,historical,tmp_path/'results',False)
    agreement=json.loads((changed/'agreement.json').read_text())
    assert not agreement['exact_agreement'] and agreement['mismatches_by_field']['final_margin']==1
    assert 'final_margin' in (changed/'comparison.csv').read_text()
    conf=json.loads((historical/'config.json').read_text());conf['checkpoint_sha256']='foreign';write_json(historical/'config.json',conf)
    with pytest.raises(ValueError):compare_history(bundle,historical,tmp_path/'results',False)


@pytest.mark.parametrize('grid',[[],[Defense('median',5)],[Defense(),Defense()], [Defense(),Defense('jpeg',quality=90)],['identity']])
def test_invalid_selected_grid(grid):
    with pytest.raises(ValueError):selected_grid(grid)


def test_five_grid_inventory_portability_and_metrics(tmp_path):
    model,data,subset,info,cfg,old,cohort,bundle=bundle_fixture(tmp_path)
    inventory=screen(model,data,subset,info,bundle,tmp_path/'results',2,defenses=SQUARE_GRID)
    saved,summary=read_screening(inventory,False)
    assert len(summary)==5 and saved['selected_grid']==[d.record() for d in SQUARE_GRID]
    assert summary[0]['metrics']['baseline_clean']==summary[0]['metrics']['defended_clean']
    assert summary[0]['metrics']['baseline_fixed']==summary[0]['metrics']['defended_fixed']
    assert summary[0]['shared_asr_difference']==0
    copy=tmp_path/'copy';shutil.copytree(tmp_path/'results'/'stage6',copy/'stage6')
    shutil.rmtree(tmp_path/'results')
    assert read_screening(copy/'stage6'/'screenings'/inventory.name,False,relocated_root=copy)[1]==summary


def test_square_state_gradients_precision_restored_and_failure_not_published(tmp_path):
    model,data,subset,info,*_=setup(tmp_path/'inputs',tmp_path/'results')
    for p in model.parameters():p.grad=torch.ones_like(p)
    state=tensor_digest(model.state_dict());grads=[p.grad.clone() for p in model.parameters()]
    before=(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    run=generate_examples(model,data,subset,info,SquareConfig(4/255,3,.05,42),tmp_path/'results',2,0)
    assert tensor_digest(model.state_dict())==state and all(torch.equal(p.grad,g) for p,g in zip(model.parameters(),grads))
    assert before==(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    with patch('defenses.generation.validate_staged_bundle',side_effect=ValueError('bad Square finalization')):
        with pytest.raises(ValueError):generate_examples(model,data,subset,info,SquareConfig(4/255,3,.05,42),tmp_path/'failed',2,0)
    failed=next((tmp_path/'failed'/'stage6'/'generated-examples').iterdir())
    assert not (failed/'run_manifest.json').exists() and json.loads((failed/'status.json').read_text())['state']=='failed'
    assert (run/'run_manifest.json').exists()


def test_square_defense_smoke(tmp_path):
    bundle,comparison,inventory=run_smoke(tmp_path/'results')
    assert json.loads((comparison/'agreement.json').read_text())['exact_agreement']
    assert len(read_screening(inventory,False)[1])==5


def test_square_rejects_dev_cohort_and_conflicting_seed(tmp_path):
    model,data,subset,info,*_=setup(tmp_path/'inputs',tmp_path/'results')
    changed={**subset,'cohort_type':'defense-dev'}
    with pytest.raises(ValueError,match='validation-reproduction'):
        generate_examples(model,data,changed,info,SquareConfig(4/255,3,.05,42),tmp_path/'results',2,0)
    with pytest.raises(ValueError,match='seeds'):
        generate_examples(model,data,subset,info,SquareConfig(4/255,3,.05,43),tmp_path/'results',2,0)


def test_selected_inventory_rejects_duplicate_grid_metadata(tmp_path):
    model,data,subset,info,cfg,old,cohort,bundle=bundle_fixture(tmp_path)
    inventory=screen(model,data,subset,info,bundle,tmp_path/'results',2,defenses=SQUARE_GRID)
    config=json.loads((inventory/'config.json').read_text())
    config['selected_grid'][1]=config['selected_grid'][0]
    write_json(inventory/'config.json',config)
    (inventory/'run_manifest.json').unlink();complete(inventory)
    with pytest.raises(ValueError,match='Duplicate'):read_screening(inventory,False)


@pytest.mark.parametrize('precision',['highest','high','medium'])
def test_square_precision_restores_all_supported_modes(precision):
    from defenses.square_support import square_precision
    original=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(precision)
        before=torch.backends.cudnn.allow_tf32
        with square_precision():
            assert torch.get_float32_matmul_precision()=='highest'
            assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert torch.get_float32_matmul_precision()==precision and torch.backends.cudnn.allow_tf32==before
    finally:torch.set_float32_matmul_precision(original)
