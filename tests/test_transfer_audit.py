"""Focused parity gate, linear diagnostic I/O and paired common-delta regressions."""
import copy
import csv
import json
from pathlib import Path
import pytest
import torch
from torch import nn
from PIL import Image
from attacks.data import selected_validation, canonical_hash, dataset
from attacks.preprocessing import PixelModel, rgb_transform
from attacks.adversarial_patch import MODELS, patch_side
from defenses.preprocessing import GRID
from defenses.transfer_parity import validate_clean_caches, read_cache_parity, runtime_record, CacheParityMismatch
from defenses.transfer_predictions import DiagnosticPrefix, read_prefix
from defenses.transfer_protocol import make_protocol
from defenses.transfer_artifacts import seal
from defenses.transfer_matrix import evaluate_matrix
from defenses.transfer_evaluation import evaluate_fixed, publish_cache, read_cell
from defenses.transfer_report import statistics
from defenses.transfer_metrics import summarize
from training.checkpoint import write_json
from training.consistency import file_digest
from training.run import seed_everything


class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.bias=nn.Parameter(torch.tensor([2.]+[0.]*9));self.calls=0
    def forward(self,x):
        assert not torch.is_grad_enabled() and x.dtype==torch.float32 and not self.training
        self.calls+=1
        return self.bias[None].expand(len(x),-1)+x.mean((1,2,3))[:,None]*0


def context_fixture(root,count=2):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    images=root/'images';path=images/'VisDrone2019-DET-val/images/toy.png'
    path.parent.mkdir(parents=True);Image.new('RGB',(16,16),(111,130,155)).save(path)
    index=root/'validation.json'
    write_json(index,[{'image':str(path.relative_to(images)),'box':[0,0,16,16],'label':i%2,'line':i+1} for i in range(count)])
    records,selection=selected_validation(index,42)
    cfg={'input_size':[3,224,224],'mean':[.5]*3,'std':[.5]*3,'crop_pct':1.,'crop_mode':'center','interpolation':'bicubic'}
    settings={'samples':count,'batch_size':4,'root':str(images),'device':'cpu','synthetic':True,
              'subset_sha256':selection['subset_sha256'],'validation_index_sha256':file_digest(index)}
    targets={};cached={};origins={};infos={};queries={}
    for name in MODELS:
        folder=root/'models'/name;folder.mkdir(parents=True)
        checkpoint=folder/'best_weights.pt';torch.save(Toy().state_dict(),checkpoint)
        info={'model':name,'model_id':'SYNTHETIC','checkpoint_sha256':file_digest(checkpoint)}
        infos[name]=info
        targets[name]={'model_run':str(folder),'checkpoint':str(checkpoint),'info':info,'data_config':cfg}
        for i in (3,4,6,14):
            cached[(name,i)]=[{'sample_id':o['sample_id'],'true_class':o['label'],'baseline_clean':0,'defended_clean':0} for o in selection['objects']]
            origins[(name,i)]=[]
    baseline={'settings':settings,'targets':targets,'synthetic':True,'patches':{}}
    inputs={'baseline':baseline,'source_image_sha256':{records[0].image:file_digest(path)},
            'historical_grid':[d.record() for d in GRID],'cache_hardware':{m:'CPU' for m in MODELS},
            'historical_evaluations':{}}
    context={'settings':settings,'options':{'bootstrap_repeats':8},'inputs':inputs,'original':{},
        'baseline':{'targets':targets,'descriptor':baseline,'selection':selection,'records':records},
        'cache_rows':cached,'cache_origins':origins,'historical_root':'SYNTHETIC','screening_root':'SYNTHETIC'}
    def loader(model_run,checkpoint,device):
        name=Path(model_run).name;model=Toy()
        model.load_state_dict(torch.load(checkpoint,weights_only=True))
        model.register_forward_hook(lambda m,a,b:queries.__setitem__(name,queries.get(name,0)+len(a[0])))
        return PixelModel(model,cfg).to(device),cfg,infos[name].copy()
    return context,loader,queries


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    import defenses.transfer_parity as module
    context,loader,queries=context_fixture(tmp_path/'input')
    # Source publication verification is tested end-to-end in test_transfer_defense;
    # these explicitly synthetic unit fixtures isolate live parity inference.
    monkeypatch.setattr(module,'verify_current',lambda *args,**kwargs:None)
    return context,loader,queries


def test_full_16_condition_cpu_parity_and_sealing(prepared,tmp_path):
    context,loader,queries=prepared
    before=canonical_hash(context['cache_rows'][('tinyvit',6)])
    result=validate_clean_caches(context,tmp_path/'results',loader)
    assert result['passed'] and result['conditions']==16 and result['predictions']==32 and result['synthetic']
    assert queries=={name:8 for name in MODELS}
    cfg,summary=read_cache_parity(result['cache_parity'],make_protocol(context),actual_runtime=runtime_record('cpu'))
    assert summary['matches']==32 and summary['mismatches']==0 and summary['model_state_unchanged']
    assert cfg['cache_contracts']==make_protocol(context)['descriptor']['clean_contracts']
    assert before==canonical_hash(context['cache_rows'][('tinyvit',6)])
    with (Path(result['cache_parity'])/'predictions.csv').open() as stream:rows=list(csv.DictReader(stream))
    assert [r['sample_id'] for r in rows[:2]]==[o['sample_id'] for o in context['baseline']['selection']['objects']]


def test_16384_prediction_accounting_explicit_synthetic_fixture(tmp_path,monkeypatch):
    import defenses.transfer_parity as module
    context,loader,queries=context_fixture(tmp_path/'input',1024)
    monkeypatch.setattr(module,'verify_current',lambda *args,**kwargs:None)
    # Count/coverage test only: avoid 16384 PIL decodes/filter operations on CPU.
    # Other tests use all REAL transforms; this is NOT CUDA/research validation.
    image=torch.zeros(3,224,224)
    monkeypatch.setattr(module,'dataset',lambda root,records,transform:[(image,r.label) for r in records])
    monkeypatch.setattr(module,'transform',lambda rgb,defense:rgb)
    result=validate_clean_caches(context,tmp_path/'results',loader)
    assert result['predictions']==16384 and result['matches']==16384 and result['synthetic'] is True
    assert queries=={name:4096 for name in MODELS}


def test_prediction_mismatches_fail_even_with_equal_accuracy(prepared,tmp_path):
    context,loader,queries=prepared
    def wrong(*args):
        model,cfg,info=loader(*args)
        if info['model']=='tinyvit':
            with torch.no_grad():model.classifier.bias[1]=3
        return model,cfg,info
    with pytest.raises(CacheParityMismatch) as error:validate_clean_caches(context,tmp_path/'results',wrong)
    run=error.value.run
    cfg,summary=read_cache_parity(run,make_protocol(context),require_pass=False)
    assert summary['predictions']==32 and summary['mismatches']==8 and summary['passed'] is False
    assert (run/'run_manifest.json').exists()
    bad=json.loads((run/'mismatches.json').read_text())
    assert {r['sample_id'] for r in bad}=={o['sample_id'] for o in context['baseline']['selection']['objects']}
    assert all(r['prediction']=='1' and r['historical_prediction']=='0' for r in bad)
    with pytest.raises(ValueError,match='100%'):read_cache_parity(run,make_protocol(context))


def test_model_mutation_fails_parity(prepared,tmp_path):
    context,loader,_=prepared
    def changed(*args):
        model,cfg,info=loader(*args)
        def hook(m,a,b):m.bias.add_(.01)
        model.classifier.register_forward_hook(hook)
        return model,cfg,info
    with pytest.raises(CacheParityMismatch) as error:validate_clean_caches(context,tmp_path/'results',changed)
    summary=read_cache_parity(error.value.run,make_protocol(context),require_pass=False)[1]
    assert summary['matches']==32 and not summary['model_state_unchanged'] and not summary['passed']


def test_incomplete_parity_retains_prefix_but_cannot_be_a_proof(prepared,tmp_path):
    context,loader,_=prepared
    def interrupted(*args):
        if Path(args[0]).name=='tinyvit':raise OSError('second target interrupted')
        return loader(*args)
    with pytest.raises(OSError,match='second target'):
        validate_clean_caches(context,tmp_path/'results',interrupted)
    run=next((tmp_path/'results/cache-parities').iterdir())
    assert not (run/'run_manifest.json').exists()
    from defenses.transfer_parity import FIELDS
    assert len(read_prefix(run,FIELDS))==8
    assert json.loads((run/'status.json').read_text())['state']=='failed'
    with pytest.raises(FileNotFoundError):read_cache_parity(run,make_protocol(context))


def test_synthetic_cpu_proof_cannot_authorize_real_protocol(prepared,tmp_path):
    context,loader,_=prepared
    result=validate_clean_caches(context,tmp_path/'results',loader)
    protocol=make_protocol(context)
    protocol['descriptor']['synthetic']=False
    protocol['sha256']=canonical_hash(protocol['descriptor'])
    with pytest.raises(ValueError):read_cache_parity(result['cache_parity'],protocol)


@pytest.mark.parametrize('field',('protocol','checkpoint','contract','runtime'))
def test_parity_rejects_foreign_bindings(prepared,tmp_path,field):
    context,loader,_=prepared
    result=validate_clean_caches(context,tmp_path/'results',loader)
    run=Path(result['cache_parity']);cfg=json.loads((run/'config.json').read_text())
    if field=='protocol':cfg['protocol_sha256']='0'*64
    elif field=='checkpoint':cfg['checkpoints']['tinyvit']='0'*64
    elif field=='contract':cfg['cache_contracts']['tinyvit|6']['precision']='fp16'
    else:cfg['runtime']['device_name']='OTHER'
    write_json(run/'config.json',cfg);(run/'run_manifest.json').unlink();seal(run)
    with pytest.raises(ValueError):read_cache_parity(run,make_protocol(context),actual_runtime=runtime_record('cpu'))


def test_matrix_gate_rejects_missing_or_failed_parity_before_session(prepared,tmp_path,monkeypatch):
    import defenses.transfer_matrix as module
    context,loader,_=prepared;out=tmp_path/'matrix'
    monkeypatch.setattr(module,'protect',lambda *args:None)
    monkeypatch.setattr(module,'preflight',lambda *args:context)
    with pytest.raises(ValueError,match='parity is required'):
        evaluate_matrix(context['settings'],{},context['options'],out,tmp_path/'backup',loader=loader)
    assert not (out/'sessions').exists()
    result=validate_clean_caches(context,tmp_path/'parity',loader)
    run=Path(result['cache_parity']);summary=json.loads((run/'summary.json').read_text())
    summary['passed']=False;write_json(run/'summary.json',summary);(run/'run_manifest.json').unlink();seal(run)
    with pytest.raises(ValueError):
        evaluate_matrix(context['settings'],{},context['options'],out,tmp_path/'backup',loader=loader,cache_parity=run)
    assert not (out/'sessions').exists()


def test_atomic_prefix_trusts_only_committed_bytes(tmp_path,monkeypatch):
    import defenses.transfer_predictions as module
    fields=('sample_id','prediction')
    with DiagnosticPrefix(tmp_path,fields) as prefix:
        prefix.append([{'sample_id':'first','prediction':0}])
        original=module.write_json
        monkeypatch.setattr(module,'write_json',lambda *args:(_ for _ in ()).throw(OSError('pointer failure')))
        with pytest.raises(OSError,match='pointer failure'):prefix.append([{'sample_id':'uncommitted','prediction':1}])
        monkeypatch.setattr(module,'write_json',original)
    assert read_prefix(tmp_path,fields)==[{'sample_id':'first','prediction':'0'}]
    with pytest.raises(ValueError,match='Uncommitted'):read_prefix(tmp_path,fields,require_eof=True)
    value=bytearray((tmp_path/'predictions.partial.csv').read_bytes());value[0]^=1
    (tmp_path/'predictions.partial.csv').write_bytes(value)
    with pytest.raises(ValueError,match='SHA'):read_prefix(tmp_path,fields)


def fixed_context(context):
    context=copy.deepcopy(context)
    key=('convnext_nano','tinyvit',.05,6)
    records=context['baseline']['selection']['objects']
    old=[{**{k:o[k] for k in ('sample_id','index_row','image','line')},'box':json.dumps(o['box']),
          'true_class':o['label'],'clean_prediction':0,'adversarial_prediction':0,'top':7,'left':9,'patch_side':patch_side(.05)} for o in records]
    context['original'][key[:3]]={'rows':old}
    context['inputs']['historical_evaluations']['convnext_nano|tinyvit|0.05|0']='1'*64
    context['inputs']['baseline']['patches']['convnext_nano|0.05']={'metadata':{'patch_sha256':'2'*64}}
    return context,key


def test_fixed_evaluation_linear_prefix_and_one_final_csv(tmp_path,monkeypatch):
    import defenses.transfer_evaluation as module
    context,loader,_=context_fixture(tmp_path/'input',6)
    context,key=fixed_context(context);protocol=make_protocol(context);seed_everything(42)
    cache=publish_cache(tmp_path/'cache',protocol,key[1],key[3],context['cache_rows'][(key[1],key[3])])
    target=context['baseline']['targets'][key[1]];model,cfg,_=loader(target['model_run'],target['checkpoint'],'cpu')
    data=dataset(context['settings']['root'],context['baseline']['records'],rgb_transform(cfg))
    actual=module.write_csv;writes=[]
    def count(path,rows,fields):writes.append((Path(path).name,len(rows)));return actual(path,rows,fields)
    monkeypatch.setattr(module,'write_csv',count)
    run=evaluate_fixed(key,model,data,context,protocol,cache,torch.ones(3,patch_side(.05),patch_side(.05)),tmp_path/'cells')
    assert writes==[('predictions.csv',6)] # two batches, ONE final CSV write
    rows=read_cell(run,protocol)[1]
    assert [r['sample_id'] for r in rows]==[o['sample_id'] for o in context['baseline']['selection']['objects']]
    assert len(read_prefix(run,module.FIELDS,require_eof=True))==6


def test_fixed_interruption_retains_first_batch_and_never_seals(tmp_path):
    import defenses.transfer_evaluation as module
    context,loader,_=context_fixture(tmp_path/'input',6)
    context,key=fixed_context(context);protocol=make_protocol(context);seed_everything(42)
    cache=publish_cache(tmp_path/'cache',protocol,key[1],key[3],context['cache_rows'][(key[1],key[3])])
    target=context['baseline']['targets'][key[1]];model,cfg,_=loader(target['model_run'],target['checkpoint'],'cpu')
    original_modes=[m.training for m in model.modules()]
    def fail_second(module,args):
        if module.calls==1:raise OSError('second batch interrupted')
    model.classifier.register_forward_pre_hook(fail_second)
    data=dataset(context['settings']['root'],context['baseline']['records'],rgb_transform(cfg))
    with pytest.raises(OSError,match='second batch'):
        evaluate_fixed(key,model,data,context,protocol,cache,torch.ones(3,patch_side(.05),patch_side(.05)),tmp_path/'cells')
    run=next((tmp_path/'cells/cells').iterdir())
    assert not (run/'run_manifest.json').exists() and not (run/'predictions.csv').exists()
    rows=read_prefix(run,module.FIELDS)
    assert [r['sample_id'] for r in rows]==[o['sample_id'] for o in context['baseline']['selection']['objects'][:4]]
    assert json.loads((run/'status.json').read_text())['samples']==4
    assert [m.training for m in model.modules()]==original_modes


def test_common_delta_contrasts_remain_paired_and_secondary():
    from defenses.transfer_inputs import plan
    cells=[]
    for key in plan():
        rows=[dict(sample_id=str(i),image='A' if i<2 else 'B',true_class=0,
            baseline_clean=0,baseline_fixed=1 if i<2 else 0,
            defended_clean=0 if key[3]!=4 or i<2 else 1,
            defended_fixed=0 if key[3]!=0 else (1 if i<2 else 0)) for i in range(4)]
        cells.append({'key':key,'rows':rows,'metrics':summarize(rows)})
    _,contrasts,_,_=statistics(cells,8)
    row=next(r for r in contrasts if r['group']=='overall' and r['metric']=='common_asr_delta' and r['defense_a']==3 and r['defense_b']==4)
    assert row['difference_a_minus_b']==pytest.approx(.5)
    assert len(contrasts)==78*10*4


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual CUDA required for complete clean-cache parity')
def test_full_synthetic_parity_on_cuda(prepared,tmp_path):
    context,loader,_=prepared;context['settings']['device']='cuda'
    result=validate_clean_caches(context,tmp_path/'cuda',loader)
    assert result['passed'] and read_cache_parity(result['cache_parity'],make_protocol(context))[0]['runtime']['device']=='cuda'
