"""One model/group at a time; verified generation commits at epoch boundaries."""
import json
from pathlib import Path
import shutil
import time
import torch
from attacks.patch_cli import classifier
from attacks.data import dataset,canonical_hash
from attacks.preprocessing import rgb_transform,PixelModel
from training.models import build_model
from training.checkpoint import write_json,atomic_save,rng_state,restore_rng,export_weights
from training.consistency import file_digest
from training.run import seed_everything
from training.storage import check_separate
from adversarial_training.config import Config
from adversarial_training.core import train_batch,epoch_order,selection
from adversarial_training.evaluation import evaluate,records
from adversarial_training import storage,cohorts


def identity(cfg,baseline,checkpoint):
    return {'model':cfg.model,'group':cfg.group,'mode':cfg.mode,'baseline_sha256':baseline['checkpoint_sha256'],
        'checkpoint_sha256':file_digest(Path(checkpoint)),'schema':storage.SCHEMA}

def freeze_plan(output,config,contract):
    p=Path(output)/'research_plan.json';p.parent.mkdir(parents=True,exist_ok=True)
    plan={'configuration':config.common(),'cohorts_sha256':contract['cohorts_sha256'],'catalog':contract['catalog'],
          'runtime':contract['runtime'],'implementation':contract['implementation']}
    if p.exists():
        if json.loads(p.read_text())!=plan:raise ValueError('Research matrix already frozen to a different configuration')
    else:write_json(p,plan)
    return canonical_hash(plan)

def resources(model,output,amp=False):
    p=sum(x.numel() for x in model.parameters());full=12*p
    estimate=2*(full+8*p)+128*1024**2
    disk=shutil.disk_usage(Path(output)).free
    if disk<estimate:raise OSError(f'Need approximately {estimate} free bytes for atomic full+compact generations; available {disk}')
    result={'parameters':p,'estimated_full_resume_bytes':full,'minimum_free_disk_bytes':estimate,'free_disk_bytes':disk,
            'note':'Estimate excludes activations; CUDA smoke measures actual peak. No automatic batch reduction.'}
    if next(model.parameters()).is_cuda:
        free,total=torch.cuda.mem_get_info();result.update(gpu_free_bytes=free,gpu_total_bytes=total)
        if free<16*p:raise MemoryError('Insufficient conservative GPU weight/optimizer/gradient reserve; run CUDA smoke')
    try:
        import os
        result['host_available_bytes']=os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
        if result['host_available_bytes']<20*p+128*1024**2:raise MemoryError('Insufficient conservative host RAM reserve')
    except (ValueError,OSError):pass
    return result

def commit_epoch(run,model,optimizer,scaler,epoch,history,best,contract,best_source=None,prune=False):
    run=Path(run);previous=storage.current(run) if (run/'current.json').exists() else None
    p=storage.create(run,'generations',{'epoch':epoch,'contract':contract,'best':best})
    state={'schema':storage.SCHEMA,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
           'epoch':epoch,'history':history,'best':best,'contract':contract,'rng':rng_state()}
    atomic_save(p/'last.pt',lambda q:torch.save(state,q))
    export_weights(p/'last_weights.pt',model)
    if best_source is None:export_weights(p/'best_weights.pt',model)
    else:atomic_save(p/'best_weights.pt',lambda q:shutil.copyfile(best_source,q))
    write_json(p/'history.json',history);storage.seal(p);storage.verify(p)
    write_json(run/'current.json',{'generation':p.name,'sha256':file_digest(p/'manifest.json')})
    storage.current(run)
    if prune and previous is not None:
        # Only this owned run's previous generation, AFTER verifying new full+best copy.
        if previous.parent!=run/'generations':raise ValueError('Unsafe prune target')
        shutil.rmtree(previous)
    return p

def restore_epoch(run,model,optimizer,scaler,contract):
    p=storage.current(run)
    # Full resume files contain RNG Python/numpy objects; only trusted owned or
    # externally SHA-verified restored artifacts may be passed here.
    state=torch.load(p/'last.pt',map_location='cpu',weights_only=False)
    if state['schema']!=storage.SCHEMA or state['contract']!=contract:raise ValueError('Resume group/model/config/baseline/cohort/runtime mismatch')
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
    for parameter,values in optimizer.state.items():
        for k,v in values.items():
            if isinstance(v,torch.Tensor) and k!='step':values[k]=v.to(parameter.device)
    restore_rng(state['rng']);return state

def train(config,contract,objects,root,entry,output,device='cuda',**kwargs):
    from attacks.matrix_storage import exclusive_lock
    output=Path(output).resolve()
    for value in (root,entry['model_run'],entry['checkpoint']):check_separate(output,Path(value))
    if kwargs.get('run') is not None and Path(kwargs['run']).resolve().parent!=output/'runs':raise ValueError('Restore run under output/runs before resume')
    with exclusive_lock(output/'.stage7.lock'):
        return _train(config,contract,objects,root,entry,output,device,**kwargs)

def _train(config,contract,objects,root,entry,output,device='cuda',*,run=None,backup_root=None,prune=False,loader=classifier,development=evaluate,stop_after_epoch=None,amp_proof_path=None,until_epoch=None):
    if until_epoch is not None and (isinstance(until_epoch,bool) or not isinstance(until_epoch,int) or not 1<=until_epoch<=config.epochs):raise ValueError('until_epoch must be within planned epochs')
    if until_epoch is not None and backup_root is None:raise ValueError('until_epoch requires verified backup_root')
    if contract['configuration']!=config.record():raise ValueError('Training contract differs')
    if config.mode=='research' and (contract['synthetic'] or torch.device(device).type!='cuda'):raise ValueError('Research requires real CUDA inputs')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    for value in (root,entry['model_run'],entry['checkpoint']):check_separate(output,Path(value))
    seed_everything(config.seed)
    model,cfg,baseline=loader(entry['model_run'],entry['checkpoint'],device)
    if baseline['checkpoint_sha256']!=contract['baseline']['checkpoint_sha256'] or cfg!=contract['preprocessing']:raise ValueError('Starting baseline changed')
    for p in model.parameters():p.requires_grad_(True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.lr,weight_decay=config.weight_decay)
    scaler=torch.amp.GradScaler(torch.device(device).type,enabled=config.amp)
    if config.amp and torch.device(device).type!='cuda':raise ValueError('AMP only permitted on confirmed CUDA')
    if run is None:
        if config.mode=='research':
            existing=[p for p in (output/'runs').glob('*') if (p/'config.json').exists() and json.loads((p/'config.json').read_text()).get('contract')==contract]
            if existing:raise ValueError(f'Existing research run; use resume: {existing}')
        run=storage.create(output,'runs',{'contract':contract,'group':config.group,'model':config.model,'mode':config.mode})
        if config.mode=='research':
            plan=output/'research_plan.json'
            if canonical_hash(json.loads(plan.read_text()))!=contract['research_plan_sha256']:raise ValueError('Research plan changed')
            storage.atomic_save(run/'research_plan.json',lambda p:shutil.copyfile(plan,p))
        if config.amp and config.mode in ('research','pilot'):
            if amp_proof_path is None:raise ValueError('Persisted AMP proof required')
            if file_digest(Path(amp_proof_path)/'manifest.json')!=contract['amp_proof_sha256']:raise ValueError('AMP proof changed')
            storage.verify(amp_proof_path);storage.copy_verified(amp_proof_path,run/'amp-proof')
        write_json(run/'resources.json',resources(model,run,config.amp));history=[];best=None;epoch=0
        metric=development(model,objects['development'],root,cfg,device,development=True)
        history.append({'epoch':0,'development':metric,'training':None})
        commit_epoch(run,model,optimizer,scaler,0,history,best,contract)
    else:
        run=Path(run)
        if json.loads((run/'config.json').read_text())['contract']!=contract:raise ValueError('Foreign run contract')
        state=restore_epoch(run,model,optimizer,scaler,contract);history=state['history'];best=state['best'];epoch=state['epoch']
    training_objects=objects['train']
    if len(training_objects)<config.train_samples:raise ValueError('Training cohort too small')
    # Pilot/smoke use an explicit deterministic subset, never research weights.
    if len(training_objects)!=config.train_samples:
        import random
        idx=sorted(random.Random(42).sample(range(len(training_objects)),config.train_samples))
        training_objects=[training_objects[i] for i in idx]
    data=dataset(root,records(training_objects),rgb_transform(cfg))
    from adversarial_training.preflight import verify_inputs
    limit=config.epochs if until_epoch is None else until_epoch
    if limit<epoch:raise ValueError('until_epoch precedes committed epoch')
    backed_up=False
    for epoch in range(epoch+1,limit+1):
        verify_inputs(contract,epoch=True)
        if (not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled() or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or torch.backends.cudnn.benchmark):raise ValueError('Training numerical policy changed')
        resources(model,run,config.amp)
        if torch.device(device).type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        tick=time.perf_counter();rows=[];order=epoch_order(len(data),epoch,config.seed)
        for offset in range(0,len(order),config.batch_size):
            ids=order[offset:offset+config.batch_size];batch=[data[i] for i in ids]
            rgb=torch.stack([x for x,_ in batch]).to(device,dtype=torch.float32)
            y=torch.tensor([v for _,v in batch],device=device)
            rows.append(train_batch(model,rgb,y,[training_objects[i]['sample_id'] for i in ids],optimizer,scaler,config,epoch))
            if offset%(config.batch_size*64)==0:print(f'{config.model}/{config.group} epoch{epoch} batch{offset//config.batch_size+1}/{(len(order)+3)//4} elapsed={time.perf_counter()-tick:.1f}s',flush=True)
        total={k:sum(r[k] for r in rows) for k in ('optimizer_steps','amp_skipped_steps','pgd_seconds','outer_seconds')}
        total['order_sha256']=canonical_hash([training_objects[i]['sample_id'] for i in order])
        import random
        from adversarial_training.core import sample_seed
        total['flip_sha256']=canonical_hash([random.Random(sample_seed(config.seed,epoch,training_objects[i]['sample_id'],'flip')).random()<.5 for i in order])
        total['clean_loss']=sum(r['clean_loss']*r['samples'] for r in rows)/len(data)
        total['adversarial_loss']=sum(r['adversarial_loss']*r['samples'] for r in rows)/len(data) if config.group=='adversarial-ft-v1' else None
        total.update(loss=sum(r['loss']*r['samples'] for r in rows)/len(data),epoch_seconds=time.perf_counter()-tick,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if torch.device(device).type=='cuda' else None,
            planned_updates=len(rows),seconds_per_batch=(time.perf_counter()-tick)/len(rows),
            estimated_research_seconds=(time.perf_counter()-tick)*8192/len(data)*3)
        dev_tick=time.perf_counter()
        metric=development(model,objects['development'],root,cfg,device,development=True)
        total['development_seconds']=time.perf_counter()-dev_tick;total['total_epoch_seconds']=time.perf_counter()-tick
        improved=best is None or selection(metric,epoch)>tuple(best['rank'])
        old=storage.current(run)
        if improved:best={'epoch':epoch,'rank':list(selection(metric,epoch))}
        history.append({'epoch':epoch,'development':metric,'training':total})
        commit_epoch(run,model,optimizer,scaler,epoch,history,best,contract,None if improved else old/'best_weights.pt',prune)
        if backup_root:
            storage.backup(run,backup_root,prune=prune);backed_up=True
        print(f'COMMITTED epoch{epoch} robust={metric["robust_accuracy"]:.6f} best={best["epoch"]}',flush=True)
        if stop_after_epoch==epoch:raise InterruptedError('Controlled epoch boundary stop')
    storage.current(run)
    if limit<config.epochs:
        if not backed_up:storage.backup(run,backup_root,prune=prune)
        write_json(Path(run)/'status.json',{'status':'paused','epoch':limit,'planned_epochs':config.epochs})
        return Path(run)
    write_json(Path(run)/'status.json',{'status':'completed','epoch':config.epochs})
    write_json(Path(run)/'completed.json',{'epoch':config.epochs,'best':best})
    return Path(run)

def load_finetuned(run,device='cpu',*,which='best',allow_nonresearch=False,builder=build_model):
    run=Path(run);cfg=json.loads((run/'config.json').read_text());contract=cfg['contract'];generation=storage.current(run)
    if cfg['group'] not in ('clean-ft-v1','adversarial-ft-v1') or (not allow_nonresearch and (cfg['mode']!='research' or contract['synthetic'])):raise ValueError('Pilot/smoke/synthetic cannot be research models')
    state_cfg=storage.verify(generation)
    if state_cfg['contract']!=contract or state_cfg['best'] is None or state_cfg['epoch']!=contract['configuration']['epochs']:raise ValueError('No new-epoch checkpoint selection')
    history=json.loads((generation/'history.json').read_text())
    candidates=[r for r in history if r['epoch']>0]
    if not candidates or max(candidates,key=lambda r:selection(r['development'],r['epoch']))['epoch']!=state_cfg['best']['epoch']:raise ValueError('Best-checkpoint selection mismatch')
    raw,resolved=builder(contract['baseline']['model_id'],pretrained=False)
    from attacks.models import json_value
    if json_value(resolved)!=json_value(contract['preprocessing']):raise ValueError('Fine-tuned preprocessing mismatch')
    model=PixelModel(raw,resolved);path=generation/f'{which}_weights.pt'
    if which not in ('best','last'):raise ValueError('Unknown compact weights')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True);model.float().eval()
    model=model.to(device)
    info={'model':cfg['model'],'group':cfg['group'],'mode':cfg['mode'],'schema':storage.SCHEMA,'baseline_sha256':contract['baseline']['checkpoint_sha256'],
        'checkpoint_sha256':file_digest(path),'generation_manifest_sha256':file_digest(generation/'manifest.json'),'synthetic':contract['synthetic'],'research_plan_sha256':contract.get('research_plan_sha256'),'cohorts_sha256':contract['cohorts_sha256'],
        'training_seconds':sum(r['training'].get('total_epoch_seconds',r['training']['epoch_seconds']) for r in json.loads((generation/'history.json').read_text()) if r['training'] is not None)}
    return model,resolved,info
