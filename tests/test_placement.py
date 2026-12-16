"""Synthetic placement pipeline; external published artifacts are explicit stand-ins."""
import copy
import json
from pathlib import Path
import zipfile
import pytest
import torch
from torch import nn
from PIL import Image
from attacks.adversarial_patch import MODELS,AREAS,placements,patch_side
from attacks.data import canonical_hash
from attacks.preprocessing import PixelModel
from defenses.placement_inputs import plan
from defenses import placement_evaluation as ev,placement_storage as store
from defenses.placement_report import analysis
from training.consistency import file_digest
from training.checkpoint import write_json

class Toy(nn.Module):
    def __init__(self):super().__init__();self.bias=nn.Parameter(torch.tensor([2.]+[0.]*9))
    def forward(self,x):
        assert not torch.is_grad_enabled() and x.dtype==torch.float32 and not self.training
        return self.bias[None].expand(len(x),-1)+x.mean((1,2,3))[:,None]*0

@pytest.fixture
def context(tmp_path,monkeypatch):
    from types import SimpleNamespace
    root=tmp_path/'input';root.mkdir();image=root/'val.png';Image.new('RGB',(16,16),(111,130,155)).save(image)
    cfg={'input_size':[3,224,224],'mean':[.5]*3,'std':[.5]*3,'crop_pct':1.,'crop_mode':'center','interpolation':'bicubic'}
    hist={};targets={};patches={};queries=[]
    for t in MODELS:
        weights=root/(t+'.pt');torch.save(Toy().state_dict(),weights)
        targets[t]={'model_run':t,'checkpoint':str(weights),'data_config':cfg,'info':{'model':t,'checkpoint_sha256':file_digest(weights)}}
        for a in AREAS:
            p=root/f'{t}_{a}';p.mkdir();write_json(p/'run_manifest.json',{'patch':'synthetic'})
            patches[(t,a)]=p
    for s in MODELS:
        for t in MODELS:
            for a in AREAS:
                for d in (0,3,4,6,14):
                    coords=placements(['sample0','sample1'],a,42)
                    rows=[dict(sample_id=f'sample{i}',index_row=i,image='val.png',box=[0,0,16,16],line=i+1,true_class=i,
                               top=xy[0],left=xy[1],patch_side=patch_side(a),baseline_clean=0,baseline_fixed=0,defended_clean=0,defended_fixed=0) for i,xy in enumerate(coords)]
                    hist[(s,t,a,d)]={'rows':rows,'manifest_sha256':canonical_hash([s,t,a,d]),'timing':{'historical':True}}
    history=root/'publication';history.mkdir();write_json(history/'manifest.json',{'synthetic':True})
    proofs={}
    for name in ('identity','cache'):
        p=root/name;p.mkdir();write_json(p/'run_manifest.json',{'synthetic':name,'sha256':{}});proofs[name]=p
    d={'samples':2,'synthetic':True,'batch_size':4,'bootstrap':{'repeats':8,'seed':42},'settings':{'root':str(root),'device':'cpu'},
       'proof_sha':{k:file_digest(p/'run_manifest.json') for k,p in proofs.items()},'pins':{'synthetic':True},
       'historical_protocol':{'descriptor':{'inputs':{'source_image_sha256':{'val.png':file_digest(image)},'baseline':{'targets':targets,'patches':{f'{s}|{a:.2f}':{'manifest_sha256':file_digest(p/'run_manifest.json'),'metadata':{}} for (s,a),p in patches.items()}}}}}}
    ctx={'authorized':True,'protocol':{'descriptor':d,'sha256':canonical_hash(d)},'cells':hist,'targets':targets,'patches':patches,'root':history,'proofs':proofs,
         'records':[SimpleNamespace(image='val.png',box=(0,0,16,16),label=i,line=i+1) for i in range(2)]}
    def loader(model_run,checkpoint,device):
        model=PixelModel(Toy(),cfg).to(device)
        model.register_forward_hook(lambda m,a,b:queries.append(len(a[0])))
        return model,cfg,targets[model_run]['info']
    monkeypatch.setattr(ev,'load_patch',lambda path:(torch.ones(3,patch_side(float(Path(path).name.rsplit('_',1)[1])),patch_side(float(Path(path).name.rsplit('_',1)[1]))),{}))
    monkeypatch.setattr(ev,'history',lambda root,pins:(None,hist,None))
    # ONLY external historical proof readers are stand-ins. New cell/journal,
    # baseline, metrics, manifest/backup/archive and report verification are real.
    import defenses.transfer_identity as identity
    import defenses.transfer_parity as cache
    monkeypatch.setattr(identity,'read_identity_parity',lambda *a,**k:None)
    monkeypatch.setattr(cache,'read_cache_parity',lambda *a,**k:None)
    return ctx,loader,queries


def test_grid_coordinates_and_source_independence():
    keys=plan();assert len(keys)==432 and len(set(keys))==432
    assert sum(k[4]==42 for k in keys)==144 and sum(k[4]!=42 for k in keys)==288
    for a in AREAS:
        for seed in (42,43,44):
            c=placements(['a','b'],a,seed)
            assert c==placements(['b','a'],a,seed)[::-1]
            assert all(0<=x<=224-patch_side(a) and 0<=y<=224-patch_side(a) for x,y in c)
    assert placements(['a'],.05,42)!=placements(['a'],.05,43)


def test_import_preserves_history_and_new_seed_baseline(context,tmp_path):
    ctx,loader,_=context;key=plan()[0]
    p=ev.evaluate(key,None,None,ctx,None,tmp_path/'results')
    rows=ev.validate_cell(p,ctx['protocol'],ctx['cells'])
    assert [{k:v for k,v in r.items() if k!='placement_seed'} for r in rows]==ctx['cells'][key[:4]]['rows']
    from training.run import seed_everything
    from attacks.data import dataset
    from attacks.preprocessing import rgb_transform
    seed_everything(42);key=(*key[:3],0,43);info=ctx['targets'][key[1]];model,cfg,_=loader(key[1],info['checkpoint'],'cpu')
    data=dataset(ctx['protocol']['descriptor']['settings']['root'],ctx['records'],rgb_transform(cfg))
    baseline=ev.evaluate(key,model,data,ctx,None,tmp_path/'results');identity=ev.read_rows(baseline)
    active=ev.evaluate((*key[:3],4,43),model,data,ctx,identity,tmp_path/'results')
    wrong=copy.deepcopy(identity);wrong[0]['defended_fixed']=1
    with pytest.raises(ValueError,match='seed baseline'):ev.validate_cell(active,ctx['protocol'],ctx['cells'],wrong)
    raw=ev.read_rows(active);raw[0]['left']+=1;ev.write_rows(active,raw)
    with pytest.raises(ValueError):ev.validate_cell(active,ctx['protocol'],ctx['cells'],identity)


def test_full_resume_backup_archive_portable(context,tmp_path):
    ctx,loader,queries=context;out=tmp_path/'output';backup=tmp_path/'backup'
    with pytest.raises(InterruptedError):ev.run(ctx,out,backup,loader=loader,limit=1)
    session=next((out/'sessions').iterdir());assert not (session/'manifest.json').exists()
    saved=len(queries)
    import shutil
    shutil.rmtree(session)
    shutil.copytree(backup/'sessions'/session.name,session)
    result=ev.run(ctx,out,backup,session,loader)
    assert saved==1 and sum(queries)==288*2
    protocol,cells=ev.verify_session(result)
    import csv
    with (session/'report/per_class.csv').open() as f:assert len(list(csv.DictReader(f)))==4320
    with (session/'report/predictions.csv').open() as f:assert len(list(csv.DictReader(f)))==864
    assert len(cells)==432 and len([c for c in cells if c['key'][4]==42])==144
    assert len(list((session/'report').glob('*.png')))==12
    assert len(list((session/'report').glob('*.pdf')))==12
    assert ev.run(ctx,out,backup,session,loader)==session
    assert sum(queries)==576
    mirror=backup/'sessions'/session.name
    ev.verify_session(mirror)
    archive=tmp_path/'archive';archive.mkdir();sha=store.package(archive,[session])
    unpack=tmp_path/'unpacked'
    with zipfile.ZipFile(archive/'results.zip') as z:z.extractall(unpack)
    store.unpacked(unpack,sha);ev.verify_session(unpack/'sessions'/session.name)
    (unpack/'sessions'/session.name/'identity_parity/run_manifest.json').write_text('{}')
    with pytest.raises(ValueError):store.unpacked(unpack,sha)


def test_decomposition_and_paired_contrasts():
    from defenses.transfer_metrics import summarize
    cells=[]
    for key in plan():
        seed=key[4];d=key[3]
        rows=[dict(sample_id=str(i),image='A' if i<2 else 'B',true_class=0,baseline_clean=0,defended_clean=0,
                   baseline_fixed=1 if i<2 else 0,defended_fixed=(0 if seed==43 and d else (1 if i<2 else 0))) for i in range(4)]
        cells.append({'key':key,'rows':rows})
    m=summarize(next(c['rows'] for c in cells if c['key'][3:]==(4,43)))
    assert m['recovery_numerator']==2 and m['new_induced_failures']==0 and m['shared_asr_delta']==-.5
    result=analysis(cells,32)
    contrast=next(r for r in result['seed_contrasts'] if r['group']=='overall' and r['defense']==4 and r['contrast']=='43-42' and r['metric']=='shared_asr_delta')
    assert contrast['value']==-.5 and contrast['valid_replicates']==32
    assert next(r for r in result['seed_ranges'] if r['group']=='overall' and r['defense']==4 and r['metric']=='shared_asr_delta')['range']==.5


def test_historical_manifest_rejection(tmp_path):
    from defenses.placement_inputs import history,PINS
    with pytest.raises(ValueError):history(tmp_path)
    assert PINS['matrix']=='cf78a142a3e54dccba80574f9962c45e'


def test_unapproved_context_cannot_start(context,tmp_path):
    ctx,loader,_=context;ctx['authorized']=False
    with pytest.raises(ValueError,match='proofs required'):ev.run(ctx,tmp_path/'out',tmp_path/'backup',loader=loader)


def test_cache_reproduction_against_historical_protocol(tmp_path,monkeypatch):
    from test_transfer_audit import context_fixture
    import defenses.transfer_parity as parity
    from defenses.transfer_protocol import make_protocol
    from defenses.placement_diagnostics import reproduce
    old,loader,_=context_fixture(tmp_path/'original')
    monkeypatch.setattr(parity,'verify_current',lambda *a,**k:None)
    original=parity.validate_clean_caches(old,tmp_path/'oldproof',loader)
    hp=make_protocol(old)
    ctx={'targets':old['baseline']['targets'],'records':old['baseline']['records'],'patches':{},
         'proofs':{'cache':Path(original['cache_parity'])},'protocol':{'descriptor':{
             'settings':old['settings'],'samples':2,'historical_protocol':hp,'implementation':{'test':'synthetic'}}}}
    result=reproduce(ctx,tmp_path/'replayed','cache',loader)
    assert result['passed'] and result['predictions']==32
    parity.read_cache_parity(result['proof'],hp)


@pytest.mark.parametrize('box_type',(tuple,list))
def test_preflight_rejects_cache_and_checkpoint_changes(context,tmp_path,monkeypatch,box_type):
    import defenses.placement_inputs as mod
    ctx,loader,_=context;d=ctx['protocol']['descriptor'];root=Path(d['settings']['root'])
    train=root/'train.json';val=root/'validation.json';train.write_text('[]');val.write_text('[]')
    objects=[dict(sample_id=f'sample{i}',index_row=i,image='val.png',box=box_type([0,0,16,16]),line=i+1,label=i) for i in range(2)]
    selection={'objects':objects,'subset_sha256':canonical_hash(objects),'size':2}
    first=ctx['cells'][(MODELS[0],MODELS[0],AREAS[0],0)];bundle=root/'first';bundle.mkdir();write_json(bundle/'subset.json',selection);first['run']=str(bundle)
    for t,info in ctx['targets'].items():info['info'].update(model_id='synthetic',variant='baseline-v1',training_metadata={})
    settings={'root':str(root),'device':'cpu','train_index':str(train),'validation_index':str(val)}
    old={'settings':{'samples':2,'subset_sha256':selection['subset_sha256'],'train_index_sha256':file_digest(train),'validation_index_sha256':file_digest(val)},'targets':ctx['targets'],'patches':{}}
    registry={'models':{t:{'model_run':info['checkpoint'],'checkpoint':info['checkpoint']} for t,info in ctx['targets'].items()},'patches':[]}
    metas={}
    for s,a in ctx['patches']:
        p=root/f'p_{s}_{a}';p.mkdir();write_json(p/'run_manifest.json',{'patch':'synthetic'})
        meta={'source_model':s,'area_fraction':a};metas[str(p)]=meta
        old['patches'][f'{s}|{a:.2f}']={'metadata':meta,'manifest_sha256':file_digest(p/'run_manifest.json')};registry['patches'].append(str(p))
    hp={'descriptor':{'inputs':{'baseline':old,'source_image_sha256':d['historical_protocol']['descriptor']['inputs']['source_image_sha256']},'synthetic':True}}
    def load(model_run,checkpoint,device):
        t=next(t for t,x in ctx['targets'].items() if x['checkpoint']==checkpoint)
        return loader(t,checkpoint,device)
    monkeypatch.setattr(mod,'history',lambda *a:(hp,ctx['cells'],root/'matrix'))
    monkeypatch.setattr(mod,'validation_population',lambda *a:(ctx['records'],{'objects':objects}))
    monkeypatch.setattr(mod,'load_patch',lambda p:(None,metas[str(p)]))
    monkeypatch.setattr(mod,'read_identity_parity',lambda *a,**k:None)
    monkeypatch.setattr(mod,'read_cache_parity',lambda *a,**k:None)
    output=tmp_path/'out';backup=tmp_path/'backup'
    valid=mod.preflight(ctx['root'],settings,output,backup,registry,load,pins={'test':True},proofs=ctx['proofs'])
    assert valid['authorized']
    # subset.json has JSON lists; population may retain tuple coordinates.
    assert isinstance(json.loads((bundle/'subset.json').read_text())['objects'][0]['box'],list)
    for field,value in [('box',box_type([0,0,15,16])),('sample_id','foreign'),('label',9),
                        ('image','other.png'),('line',99),('index_row',1)]:
        previous=objects[0][field];objects[0][field]=value
        with pytest.raises(ValueError,match='Frozen object differs'):
            mod.preflight(ctx['root'],settings,output,backup,registry,load,pins={},proofs=ctx['proofs'])
        objects[0][field]=previous
    monkeypatch.setattr(mod,'read_cache_parity',lambda *a,**k:(_ for _ in ()).throw(ValueError('incompatible cache')))
    with pytest.raises(ValueError,match='incompatible cache'):mod.preflight(ctx['root'],settings,output,backup,registry,load,pins={},proofs=ctx['proofs'])
    changed=copy.deepcopy(registry);changed['models'][MODELS[0]]['checkpoint']=str(train)
    with pytest.raises((ValueError,StopIteration)):mod.preflight(ctx['root'],settings,output,backup,changed,load,pins={},proofs=ctx['proofs'])


def test_cpu_smoke_without_downloads(context,tmp_path,monkeypatch):
    import defenses.placement_cli as cli
    ctx,loader,queries=context
    monkeypatch.setattr(cli,'load_patch',ev.load_patch)
    result=cli.smoke(ctx,tmp_path/'smoke-results',loader)
    data=json.loads((Path(result['smoke'])/'smoke.json').read_text())
    assert result['diagnostic_only'] and result['protocol_sha256']==ctx['protocol']['sha256']
    assert data['device']=='cpu' and data['samples']==2 and data['seed']==43
    assert set(data['predictions'])=={'0','4','6'} and sum(queries)==6
