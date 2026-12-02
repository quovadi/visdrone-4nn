"""CPU numerical, cohort isolation, and result integrity regression tests."""
import json
from pathlib import Path
import pytest
import torch
from torch import nn
from attacks.preprocessing import PixelModel
from defenses.preprocessing import Defense, GRID, transform, DefendedModel
from defenses.data import prepare, read_cohort, select
from defenses.smoke import fixture, run_smoke
from defenses.results import read_results
from defenses.artifacts import verify, complete, backup
from defenses.metrics import summarize
from training.checkpoint import write_json


@pytest.mark.parametrize('cfg',GRID)
def test_transform_contract(cfg):
    x=torch.linspace(0,1,3*8*9).reshape(1,3,8,9)
    original=x.clone()
    y=transform(x,cfg)
    assert y.shape==x.shape and y.dtype==torch.float32 and y.device==x.device
    assert torch.isfinite(y).all() and y.min()>=0 and y.max()<=1
    assert torch.equal(x,original) and torch.equal(y,transform(x,cfg))
    batch=torch.cat([x,1-x])
    assert torch.allclose(transform(batch,cfg),torch.cat([transform(x,cfg),transform(1-x,cfg)]),atol=1e-7)


def test_known_numerics_and_single_normalization():
    x=torch.zeros(1,3,7,7); x[:,:,3,3]=1
    sigma=.8
    y=transform(x,Defense('gaussian',3,sigma))
    v=torch.exp(-torch.arange(-1,2).float().square()/(2*sigma**2)); v/=v.sum()
    assert torch.allclose(y[0,0,2:5,2:5],v[:,None]*v[None,:])
    assert torch.allclose(y.sum((2,3)),torch.ones(1,3))
    assert torch.equal(transform(x,Defense('median',3)),torch.zeros_like(x))
    x=torch.tensor([0.,.1,.5,.9,1.]).reshape(1,1,1,5).expand(1,3,1,5)
    q=transform(x,Defense('bitdepth',bits=2))
    assert torch.allclose(q[0,0,0],torch.tensor([0.,0.,2/3,1.,1.]))
    pixel=PixelModel(nn.Identity(),{'mean':[.1,.2,.3],'std':[.5,.4,.3]})
    wrapper=DefendedModel(pixel,Defense())
    assert torch.equal(wrapper(x),pixel(x))
    assert torch.allclose(wrapper(x),(x-pixel.mean)/pixel.std)


@pytest.mark.parametrize('kwargs',[{'name':'unknown'},{'name':'median','kernel_size':2},
    {'name':'gaussian','kernel_size':3,'sigma':0},{'name':'bitdepth','bits':9},
    {'name':'jpeg','quality':101},{'name':'identity','bits':4},{'name':'median'}])
def test_bad_parameters(kwargs):
    with pytest.raises(ValueError): Defense(**kwargs)


@pytest.mark.parametrize('x',[torch.zeros(1,3,4,4,dtype=torch.float64),torch.ones(1,3,4,4)*2,
    torch.full((1,3,4,4),float('nan')),torch.zeros(1,1,4,4)])
def test_bad_rgb(x):
    with pytest.raises(ValueError): transform(x,Defense())


def test_selection_disjoint_excluded_and_frozen(tmp_path):
    train,val=fixture(tmp_path/'inputs')
    before=train.read_bytes(),val.read_bytes()
    records,s=select(train,val,target=5)
    assert len(records)==6
    assert s==select(train,val,target=5)[1]
    assert not set(s['dev_images']) & set(s['defense_train_images'])
    exclusion=tmp_path/'exclude.json'
    exclusion.write_text(json.dumps({'sample_ids':[s['objects'][0]['sample_id']]}))
    excluded_image=s['objects'][0]['image']
    _,excluded=select(train,val,target=5,exclusion=exclusion)
    assert excluded_image not in excluded['dev_images']+excluded['defense_train_images']
    with pytest.raises(ValueError,match='Insufficient'): select(train,val,target=99,exclusion=exclusion)
    run=prepare(train,val,tmp_path/'results',target=5)
    read_cohort(run,train,val)
    train.write_bytes(train.read_bytes()+b' ')
    with pytest.raises(ValueError): read_cohort(run,train,val)
    train.write_bytes(before[0])
    assert before==(train.read_bytes(),val.read_bytes())


def test_metrics_exact_and_undefined():
    rows=[dict(true_class=0,baseline_clean=0,defended_clean=0,baseline_fixed=1,defended_fixed=0),
          dict(true_class=1,baseline_clean=2,defended_clean=1,baseline_fixed=2,defended_fixed=1)]
    m=summarize(rows,'fixed-example',{'targeted':False,'verification':{'status':'verified_linf_constraints'}})
    assert m['baseline_clean']['accuracy']==.5 and m['defended_clean']['accuracy']==1
    assert m['baseline_clean']['macro_f1']==.1
    assert m['baseline_asr']==1 and m['defended_asr']==0 and m['baseline_shared_asr']==1
    assert m['fixed_transitions']['recovery_rate']==1 and m['fixed_transitions']['preservation_rate'] is None
    rows=[dict(true_class=0,baseline_clean=1,defended_clean=1,baseline_fixed=1,defended_fixed=1)]
    m=summarize(rows,'fixed-example',{'targeted':False,'verification':{'status':'verified_linf_constraints'}})
    assert m['baseline_asr'] is None and m['shared_clean_correct_count']==0
    assert summarize(rows,'fixed-example')['asr_available'] is False


def test_end_to_end_and_integrity(tmp_path):
    clean,fixed=run_smoke(tmp_path/'output')
    cfg,rows,m=read_results(clean,research=False)
    assert m['clean_accuracy_change']==0 and len(rows)==6
    assert m['baseline_clean']==m['defended_clean']
    with pytest.raises(ValueError): read_results(clean)
    copied=backup(clean,tmp_path/'backup')
    assert read_results(copied,research=False)[2]==m
    with pytest.raises(FileExistsError): backup(clean,tmp_path/'backup')
    with pytest.raises(FileExistsError): complete(clean)
    assert len(read_results(fixed,research=False)[1])==6
    path=clean/'predictions.csv'
    original=path.read_text(); path.write_text(original+'bad')
    with pytest.raises(ValueError,match='checksum'): read_results(clean,research=False)
    path.write_text(original)
    write_json(clean/'status.json',{'state':'running'})
    with pytest.raises(ValueError): verify(clean)


@pytest.mark.parametrize('damage',['sample','metrics','config','missing'])
def test_semantic_result_corruption_even_with_new_digest(tmp_path,damage):
    clean,_=run_smoke(tmp_path/'output')
    if damage=='sample':
        p=clean/'predictions.csv'; p.write_text(p.read_text().replace('train-', 'foreign-'))
    elif damage=='metrics':
        write_json(clean/'metrics.json',{})
    elif damage=='config':
        cfg=json.loads((clean/'config.json').read_text());cfg['mode']='adaptive';write_json(clean/'config.json',cfg)
    else:
        (clean/'performance.json').unlink()
    (clean/'run_manifest.json').unlink();complete(clean)
    with pytest.raises((ValueError,FileNotFoundError)): read_results(clean,research=False)


def test_image_overlap_and_unknown_exclusions(tmp_path):
    train,val=fixture(tmp_path/'inputs')
    exclusion=tmp_path/'exclude.json'
    exclusion.write_text('{"images":["foreign"]}')
    with pytest.raises(ValueError,match='Unknown'): select(train,val,5,exclusion=exclusion)
    raw=json.loads(val.read_text())
    raw[0]['image']='VisDrone2019-DET-val/images/train-0.png'
    val.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='overlap'): select(train,val,5)


def test_state_immutability_and_missing_fixed_inputs(tmp_path):
    from attacks.data import dataset
    from data.visdrone import ClassificationTransform
    from defenses.evaluation import evaluate
    from training.consistency import file_digest, tensor_digest
    train,val=fixture(tmp_path/'inputs')
    records,subset=select(train,val,5)
    ds=dataset(tmp_path/'inputs',records,ClassificationTransform())
    class Mutating(nn.Module):
        def __init__(self):
            super().__init__()
            self.p=nn.Parameter(torch.zeros(10))
            self.register_buffer('counter',torch.zeros(1))
        def forward(self,x):
            self.counter.add_(1)
            return self.p.expand(len(x),10)
    model=Mutating().train()
    saved=tensor_digest(model.state_dict())
    checkpoint=tmp_path/'toy.pt';torch.save(model.state_dict(),checkpoint)
    info={'checkpoint':str(checkpoint),'checkpoint_sha256':file_digest(checkpoint),'synthetic':True}
    with pytest.raises(ValueError,match='mutated'):
        evaluate(model,ds,subset,info,Defense(),tmp_path/'results')
    assert tensor_digest(model.state_dict())==saved and model.training
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(ValueError,match='precomputed'):
        evaluate(model,ds,subset,info,Defense(),tmp_path/'results',mode='fixed-example')


def test_jpeg_constant_endpoints_and_absent_tensor_diagnostic(tmp_path):
    from defenses.examples import import_examples
    train,val=fixture(tmp_path/'inputs')
    cohort=prepare(train,val,tmp_path/'results',target=5,synthetic=True)
    rgb=torch.stack([torch.zeros(3,8,8),torch.ones(3,8,8)])
    assert torch.equal(transform(rgb,Defense('jpeg',quality=95)),rgb)
    bad=tmp_path/'missing.pt';torch.save({'predictions':[1,2]},bad)
    with pytest.raises(ValueError,match='Missing clean/fixed'):
        import_examples(bad,cohort,tmp_path/'results')


def test_wrong_fixed_example_checkpoint_and_order(tmp_path):
    from defenses.examples import read_examples
    clean,fixed=run_smoke(tmp_path/'output')
    examples=next((tmp_path/'output'/'stage6'/'examples').iterdir())
    subset=json.loads((fixed/'subset.json').read_text())
    with pytest.raises(ValueError,match='checkpoint'):
        read_examples(examples,subset,'foreign',research=False)
    subset['objects'].reverse()
    with pytest.raises(ValueError,match='cohort'):
        read_examples(examples,subset,'foreign',research=False)


def test_cannot_nest_results_inside_completed_artifact(tmp_path):
    from defenses.artifacts import create
    run=create(tmp_path/'results','cohorts',{'synthetic':True})
    write_json(run/'subset.json',{})
    complete(run)
    with pytest.raises(ValueError,match='published'):
        create(run/'nested','cohorts',{'synthetic':True})
