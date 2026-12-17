"""CPU toy-only Stage7 invariants, epoch transactions and paired analysis."""
import copy,json
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
import numpy as np
from adversarial_training import cohorts,storage,core,evaluation,training
from adversarial_training.config import Config
from adversarial_training.smoke import fixtures,Toy
from training.consistency import file_digest

@pytest.fixture
def setup(tmp_path):
    bundle,root,cfg,info,entry,loader=fixtures(tmp_path/'input');_,objects=cohorts.verify(bundle)
    def contract(config):return {'configuration':config.record(),'synthetic':True,'baseline':info,'preprocessing':cfg,'inputs':{},'cohorts_sha256':file_digest(bundle/'manifest.json'),'catalog':{},'runtime':{},'implementation':{}}
    return bundle,root,cfg,info,entry,loader,objects,contract


def test_cohorts_whole_images_roundtrip_no_holdout(setup,tmp_path):
    bundle,root,_,_,_,_,objects,_=setup;cfg=storage.verify(bundle)
    for a,b in [('train','development'),('train','evaluation'),('development','evaluation'),('development','square')]:assert not {o['image'] for o in objects[a]}&{o['image'] for o in objects[b]}
    from attacks.data import canonical_hash
    item=objects['train'][0];assert canonical_hash(item)==canonical_hash({**item,'box':tuple(item['box'])})
    pop=root.parent;subset=next((pop/'historical/subsets').glob('*/subset.json'))
    second=cohorts.prepare(cfg['train_index'],cfg['validation_index'],subset,pop/'square.json',tmp_path/'second',4,2,synthetic=True)
    assert cohorts.verify(second)[1]==objects
    with pytest.raises(ValueError,match='holdout'):cohorts.prepare(cfg['train_index'],tmp_path/'holdout.json',subset,pop/'square.json',tmp_path/'bad')
    with pytest.raises(ValueError,match='Synthetic'):cohorts.verify(bundle,research=True)
    with pytest.raises(ValueError,match='Insufficient'):cohorts.prepare(cfg['train_index'],cfg['validation_index'],subset,pop/'square.json',tmp_path/'insufficient',4,10000,synthetic=True)


def test_shared_baseline_augmentation_loss(setup):
    _,_,cfg,info,entry,loader,_,_=setup;a,_,_=loader(**entry,device='cpu');b,_,_=loader(**entry,device='cpu')
    assert all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values()))
    rgb=torch.rand(3,3,8,8);ids=['c','a','b'];state=torch.get_rng_state().clone();perm=[2,0,1]
    assert torch.equal(core.augment(rgb,ids,2)[perm],core.augment(rgb[perm],[ids[i] for i in perm],2))
    assert torch.equal(state,torch.get_rng_state())
    logits=torch.randn(6,10);y=torch.tensor([0,2,1])
    assert torch.equal(core.mixed_loss(logits,y,'adversarial-ft-v1'),.5*F.cross_entropy(logits[:3],y)+.5*F.cross_entropy(logits[3:],y))
    assert torch.equal(core.mixed_loss(logits[:3],y,'clean-ft-v1'),F.cross_entropy(logits[:3],y))


def test_pgd_state_flags_gradients_rng_bounds(setup):
    _,_,_,_,entry,loader,_,_=setup;model,_,_=loader(**entry,device='cpu');model.train();model.classifier.fc.eval()
    for p in model.parameters():p.grad=torch.ones_like(p)
    flags=[m.training for m in model.modules()];before={k:v.clone() for k,v in model.state_dict().items()};grads=[p.grad.clone() for p in model.parameters()]
    rgb=torch.rand(2,3,8,8);y=torch.tensor([0,1]);state=torch.get_rng_state().clone();seeds=[core.sample_seed(42,1,s) for s in ('a','b')]
    adv=core.adversaries(model,rgb,y,4,4/255,seeds)
    assert adv.shape==rgb.shape and not adv.requires_grad and adv.dtype==torch.float32
    assert (adv-rgb).abs().max()<=4/255+1e-6 and 0<=adv.min()<=adv.max()<=1
    assert flags==[m.training for m in model.modules()] and torch.equal(state,torch.get_rng_state())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    assert all(torch.equal(p.grad,g) for p,g in zip(model.parameters(),grads))
    separate=torch.cat([core.adversaries(model,rgb[i:i+1],y[i:i+1],4,4/255,seeds[i:i+1]) for i in range(2)])
    assert torch.allclose(adv,separate,atol=1e-7)

@pytest.mark.parametrize('group',['clean-ft-v1','adversarial-ft-v1'])
def test_outer_update_preserves_baseline(setup,group):
    _,_,_,info,entry,loader,_,_=setup;model,_,_=loader(**entry,device='cpu');before=[p.clone() for p in model.parameters()]
    c=Config(group=group,mode='synthetic',epochs=1,train_samples=4);opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.05);scaler=torch.amp.GradScaler('cpu',enabled=False)
    r=core.train_batch(model,torch.rand(4,3,8,8),torch.tensor([0,1,0,1]),list('abcd'),opt,scaler,c,1)
    assert r['optimizer_steps']==1 and r['amp_skipped_steps']==0
    assert any(not torch.equal(p,b) for p,b in zip(model.parameters(),before))
    assert file_digest(Path(entry['checkpoint']))==info['checkpoint_sha256'] and all(m.training for m in model.modules())


def test_selection():
    a={'robust_accuracy':.5,'clean_macro_f1':.4};b={'robust_accuracy':.5,'clean_macro_f1':.5}
    assert core.selection(b,2)>core.selection(a,1)>core.selection(a,2)


def test_resume_backup_restore_identity(setup,tmp_path):
    _,root,cfg,info,entry,loader,objects,make=setup;c=Config(mode='synthetic',epochs=2,train_samples=4,group='adversarial-ft-v1');contract=make(c)
    full=training.train(c,contract,objects,root,entry,tmp_path/'full','cpu',loader=loader,prune=True)
    with pytest.raises(InterruptedError):training.train(c,contract,objects,root,entry,tmp_path/'interrupted','cpu',loader=loader,stop_after_epoch=1)
    run=next((tmp_path/'interrupted/runs').iterdir())
    bad=Config(mode='synthetic',epochs=2,train_samples=4)
    with pytest.raises(ValueError):training.train(bad,make(bad),objects,root,entry,tmp_path/'interrupted','cpu',run=run,loader=loader)
    proof=storage.create(tmp_path/'evidence','gpu-smokes',{'mode':'cuda-smoke','synthetic':True})
    from training.checkpoint import write_json
    write_json(proof/'gpu_smoke.json',{'test':'synthetic evidence copy only'})
    storage.seal(proof);storage.copy_verified(proof,run/'amp-proof')
    saved=storage.backup(run,tmp_path/'backup');sha=storage.manifest_publication(tmp_path/'backup');storage.verify_publication(tmp_path/'backup',sha)
    dest=storage.restore(saved,tmp_path/'restored')
    assert file_digest(dest/'amp-proof/manifest.json')==file_digest(proof/'manifest.json')
    resumed=training.train(c,contract,objects,root,entry,tmp_path/'restored','cpu',run=dest,loader=loader,prune=True)
    a=torch.load(storage.current(full)/'last_weights.pt',weights_only=True);b=torch.load(storage.current(resumed)/'last_weights.pt',weights_only=True)
    assert all(torch.equal(v,b[k]) for k,v in a.items()) and len(list((full/'generations').iterdir()))==1
    with pytest.raises(ValueError,match='Pilot/smoke'):training.load_finetuned(full,builder=lambda *a,**k:(Toy(),cfg))
    _,_,identity=training.load_finetuned(full,allow_nonresearch=True,builder=lambda *a,**k:(Toy(),cfg))
    assert identity['group']=='adversarial-ft-v1' and identity['baseline_sha256']==info['checkpoint_sha256']
    (storage.current(saved)/'last_weights.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError):storage.current(saved)


def test_atomic_pointer(setup,tmp_path,monkeypatch):
    _,_,_,_,entry,loader,_,make=setup;c=Config(mode='synthetic',epochs=1,train_samples=4);model,_,_=loader(**entry,device='cpu');opt=torch.optim.AdamW(model.parameters());scaler=torch.amp.GradScaler('cpu',enabled=False)
    run=storage.create(tmp_path,'runs',{'contract':make(c)});training.commit_epoch(run,model,opt,scaler,0,[],None,make(c));before=storage.current(run);original=training.write_json
    def fail(path,value):
        if Path(path).name=='current.json':raise OSError('interrupted pointer')
        return original(path,value)
    monkeypatch.setattr(training,'write_json',fail)
    with pytest.raises(OSError):training.commit_epoch(run,model,opt,scaler,1,[],None,make(c))
    assert storage.current(run)==before


def test_checkpoint_specific_attacks_multistart_asr(setup,monkeypatch):
    _,root,cfg,_,entry,loader,objects,_=setup;model,_,_=loader(**entry,device='cpu');called=[];actual=evaluation.generate
    def spy(target,*args,**kwargs):called.append(target);return actual(target,*args,**kwargs)
    monkeypatch.setattr(evaluation,'generate',spy);r=evaluation.evaluate(model,objects['development'],root,cfg,'cpu')
    assert len(r['conditions'])==8 and all(m is model for m in called)
    starts=[v['rows'] for v in r['conditions'].values() if v['rows'][0]['attack']=='pgd' and v['rows'][0]['epsilon']==4/255]
    expected=[row['clean_prediction']==row['label'] and all(s[i]['prediction']==row['label'] for s in starts) for i,row in enumerate(starts[0])]
    assert len(starts)==3 and r['joint_robust_correct']==expected and r['joint_robust_accuracy']==sum(expected)/len(expected)
    rows=[dict(sample_id=str(i),label=0,clean_prediction=c,prediction=a,clean_loss=1.,loss=1.) for i,(c,a) in enumerate([(0,1),(1,1),(0,0)])]
    m=evaluation.metrics(rows,rows)
    assert m['asr_numerator']==1 and m['asr_denominator']==2 and m['asr']==.5 and m['robust_accuracy']==1/3 and m['adversarial']['accuracy']==1/3
    assert len(m['adversarial']['per_class'])==10 and evaluation.metrics([{**r,'clean_prediction':1} for r in rows])['asr'] is None


def test_plan_freeze(setup,tmp_path):
    *_,make=setup;c=Config(mode='research');contract=make(c);training.freeze_plan(tmp_path,c,contract)
    with pytest.raises(ValueError):training.freeze_plan(tmp_path,Config(mode='research',epochs=4),contract)


def test_mid_epoch_interruption_repeats_only_uncommitted_epoch(setup,tmp_path,monkeypatch):
    bundle,root,cfg,info,entry,loader,objects,make=setup;parent=root.parent;cc=storage.verify(bundle)
    subset=next((parent/'historical/subsets').glob('*/subset.json'))
    larger=cohorts.prepare(cc['train_index'],cc['validation_index'],subset,parent/'square.json',tmp_path/'larger',8,2,synthetic=True)
    _,objects=cohorts.verify(larger);c=Config(mode='synthetic',epochs=1,train_samples=8);contract=make(c);contract['cohorts_sha256']=file_digest(larger/'manifest.json')
    full=training.train(c,contract,objects,root,entry,tmp_path/'full','cpu',loader=loader)
    actual=training.train_batch;calls=[0]
    def interrupted(*a,**k):
        calls[0]+=1
        if calls[0]==2:raise OSError('disconnect within epoch')
        return actual(*a,**k)
    monkeypatch.setattr(training,'train_batch',interrupted)
    with pytest.raises(OSError):training.train(c,contract,objects,root,entry,tmp_path/'partial','cpu',loader=loader)
    run=next((tmp_path/'partial/runs').iterdir());assert storage.verify(storage.current(run))['epoch']==0
    monkeypatch.setattr(training,'train_batch',actual)
    training.train(c,contract,objects,root,entry,tmp_path/'partial','cpu',run=run,loader=loader)
    a=torch.load(storage.current(full)/'last_weights.pt',weights_only=True);b=torch.load(storage.current(run)/'last_weights.pt',weights_only=True)
    assert all(torch.equal(v,b[k]) for k,v in a.items())
    rc=json.loads((run/'config.json').read_text());rc['group']='adversarial-ft-v1';(run/'config.json').write_text(json.dumps(rc))
    with pytest.raises(ValueError,match='identity'):storage.current(run)


def test_paired_bootstrap_and_report(tmp_path):
    from adversarial_training.report import statistics,build,GROUPS
    from attacks.adversarial_patch import MODELS
    from attacks.data import canonical_hash
    evs={};paths=[];objects=[dict(sample_id=str(i),image='A' if i<2 else 'B',box=[0,0,8,8],line=i+1,index_row=i,label=0) for i in range(4)]
    for m in MODELS:
        for g in GROUPS:
            conditions={}
            for name,epsilon,steps,seed in evaluation.conditions():
                key=f'{name}:{epsilon:.12g}:{steps}:{seed}'
                rows=[{**o,'clean_prediction':0,'prediction':0 if g=='adversarial-ft-v1' or name=='clean' else (1 if i<2 else 0),
                       'clean_loss':.5,'loss':1.,'linf':0.,'attack':name,'epsilon':epsilon,'steps':steps,'seed':seed} for i,o in enumerate(objects)]
                conditions[key]={'rows':rows,'parameters':{},'metrics':evaluation.metrics(rows)}
            value={'conditions':conditions,'joint_robust_correct':[g=='adversarial-ft-v1' or i>=2 for i in range(4)],'joint_robust_accuracy':1. if g=='adversarial-ft-v1' else .5,'seconds':1.}
            ident={'model':m,'group':g,'checkpoint_sha256':m+g,'baseline_sha256':m+'baseline-v1','synthetic':True,'mode':'synthetic'}
            evs[(m,g)]={'result':value,'identity':ident};paths.append(evaluation.save_evaluation(tmp_path,value,ident,canonical_hash(objects),objects=objects))
    result=statistics(evs,32)
    row=next(r for r in result['contrasts'] if r['contrast']=='adversarial-ft-v1 - baseline-v1' and r['metric']=='robust_accuracy' and r['condition'].startswith('pgd:'))
    assert row['difference']==.5 and row['valid_replicates']==32
    report=build(paths,tmp_path/'reports',8,synthetic=True)
    storage.verify(report);assert len(list(report.glob('*.png')))==20 and len(list(report.glob('*.pdf')))==20
    with pytest.raises(ValueError,match='Nonresearch'):build(paths,tmp_path/'badreport',8)
    paths[0].joinpath('predictions.csv').write_text('tampered')
    with pytest.raises(ValueError):build(paths,tmp_path/'tampered',8,synthetic=True)


def test_amp_skip_counter_without_cuda(setup):
    *_,entry,loader,objects,make=setup
    model,_,_=loader(**entry,device='cpu');opt=torch.optim.AdamW(model.parameters());before=[p.clone() for p in model.parameters()]
    class Skipped:
        scale_value=65536.
        def scale(self,loss):return loss
        def get_scale(self):return self.scale_value
        def step(self,optimizer):return None
        def update(self):self.scale_value/=2
    c=Config(mode='synthetic',epochs=1,train_samples=4)
    value=core.train_batch(model,torch.rand(4,3,8,8),torch.tensor([0,1,0,1]),list('abcd'),opt,Skipped(),c,1)
    assert value['optimizer_steps']==0 and value['amp_skipped_steps']==1
    assert all(torch.equal(p,b) for p,b in zip(model.parameters(),before))


def test_catalogue_preflight_rejects_foreign_baseline_and_synthetic_promotion(setup,tmp_path):
    from adversarial_training.preflight import prepare
    from attacks.adversarial_patch import MODELS
    bundle,root,cfg,info,entry,loader,objects,make=setup
    registry={};infos={}
    for name in MODELS:
        folder=tmp_path/'baselines'/name;folder.mkdir(parents=True)
        checkpoint=folder/'best.pt';checkpoint.write_bytes(Path(entry['checkpoint']).read_bytes())
        registry[name]={'model_run':str(folder),'checkpoint':str(checkpoint)}
        infos[name]={**copy.deepcopy(info),'model':name}
    def load(model_run,checkpoint,device):
        model,config,_=loader(model_run,checkpoint,device);return model,config,infos[Path(model_run).name]
    c=Config(mode='synthetic',epochs=1,train_samples=4)
    contract,_=prepare(c,bundle,root,registry,tmp_path/'results','cpu',loader=load)
    assert len(contract['catalog'])==4 and contract['baseline']['checkpoint_sha256']==info['checkpoint_sha256']
    owned=tmp_path/'owned-output'/'cohorts'/bundle.name
    storage.copy_verified(bundle,owned)
    assert prepare(c,owned,root,registry,tmp_path/'owned-output','cpu',loader=load)[0]['cohorts_sha256']==file_digest(bundle/'manifest.json')
    infos['tinyvit']['variant']='convnext-base-v2'
    with pytest.raises(ValueError,match='Baseline'):prepare(c,bundle,root,registry,tmp_path/'results','cpu',loader=load)
    with pytest.raises(ValueError,match='Synthetic'):prepare(Config(),bundle,root,registry,tmp_path/'results','cpu',loader=load)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual CUDA required; CPU cannot establish AMP/VRAM compatibility')
def test_cuda_pgd_and_concat_amp_step(setup):
    *_,entry,loader,objects,make=setup
    model,_,_=loader(**entry,device='cuda');opt=torch.optim.AdamW(model.parameters(),lr=1e-5);scaler=torch.amp.GradScaler('cuda')
    c=Config(mode='cuda-smoke',group='adversarial-ft-v1',epochs=1,train_samples=128,amp=True)
    result=core.train_batch(model,torch.rand(4,3,16,16,device='cuda'),torch.tensor([0,1,0,1],device='cuda'),list('abcd'),opt,scaler,c,1)
    assert result['optimizer_steps']+result['amp_skipped_steps']==1


def test_planned_pause_restore_resume(setup,tmp_path):
    _,root,cfg,_,entry,loader,objects,make=setup
    c=Config(mode='synthetic',epochs=2,train_samples=4,group='adversarial-ft-v1');contract=make(c)
    full=training.train(c,contract,objects,root,entry,tmp_path/'full','cpu',loader=loader)
    run=training.train(c,contract,objects,root,entry,tmp_path/'paused','cpu',loader=loader,until_epoch=1,backup_root=tmp_path/'backup')
    assert json.loads((run/'status.json').read_text())['status']=='paused'
    assert not (run/'completed.json').exists()
    assert storage.verify(storage.current(run))['epoch']==1
    with pytest.raises(ValueError,match='No new-epoch'):
        training.load_finetuned(run,allow_nonresearch=True,builder=lambda *a,**k:(Toy(),cfg))
    sha=storage.manifest_publication(tmp_path/'backup');storage.verify_publication(tmp_path/'backup',sha)
    saved=tmp_path/'backup/runs'/run.name
    dest=storage.restore(saved,tmp_path/'restored')
    training.train(c,contract,objects,root,entry,tmp_path/'restored','cpu',run=dest,loader=loader,until_epoch=2,backup_root=tmp_path/'backup2')
    assert json.loads((dest/'status.json').read_text())['status']=='completed'
    a=torch.load(storage.current(full)/'last.pt',weights_only=False)
    b=torch.load(storage.current(dest)/'last.pt',weights_only=False)
    assert all(torch.equal(v,b['model'][k]) for k,v in a['model'].items())
    assert a['best']==b['best'] and a['scaler']==b['scaler'] and a['contract']==b['contract']
    assert torch.equal(a['rng']['torch'],b['rng']['torch'])
    with pytest.raises(ValueError,match='backup_root'):
        training.train(c,contract,objects,root,entry,tmp_path/'invalid','cpu',loader=loader,until_epoch=1)


@pytest.mark.parametrize('successful',[0,1,32])
def test_cuda_smoke_update_diagnostics(tmp_path,monkeypatch,capsys,successful):
    from adversarial_training import cli
    assert cli.CUDA_SMOKE_SAMPLES==128
    gen=tmp_path/'generation';gen.mkdir()
    counts={'planned_updates':32,'optimizer_steps':successful,'amp_skipped_steps':32-successful}
    (gen/'history.json').write_text(json.dumps([{'training':counts}]))
    monkeypatch.setattr(cli.storage,'current',lambda run:gen)
    if successful:
        assert cli.check_smoke_updates(tmp_path)==counts
    else:
        with pytest.raises(ValueError,match='No successful CUDA update'):
            cli.check_smoke_updates(tmp_path)
    assert json.loads(capsys.readouterr().out)['cuda_smoke_updates']==counts
