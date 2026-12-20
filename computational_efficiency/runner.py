"""Sequential atomic blocks; strict resume identity and mandatory approved pilot."""
import gc
import json
from pathlib import Path
import time
import traceback
import torch
from attacks.data import canonical_hash
from training.checkpoint import write_json
from training.consistency import file_digest
from training.run import seed_everything
from attacks.matrix_storage import exclusive_lock
from defenses.transfer_parity import runtime_record
from computational_efficiency import storage,inputs
from computational_efficiency.protocol import schedule,pilot_schedule,combinations,SPEC
from computational_efficiency.measurement import run_block,validate_block


def resolve(path,mapping):
    p=Path(path)
    matches=[(Path(a),Path(b)) for a,b in mapping.items() if p.is_relative_to(Path(a))]
    if len(matches)>1:raise ValueError('Ambiguous explicit path mapping')
    if not matches:return p
    old,new=matches[0];relative=p.relative_to(old)
    if '..' in relative.parts or not old.is_absolute() or not new.is_absolute():raise ValueError('Unsafe mapping')
    resolved=(new/relative).resolve()
    if not resolved.is_relative_to(new.resolve()):raise ValueError('Unsafe relocated path')
    return resolved

def verify_runtime(protocol):
    d=protocol['descriptor']
    from adversarial_training.cohorts import EVAL_SHA
    from defenses.preprocessing import GRID
    if d['spec']!=SPEC or d['samples']!=1024 or canonical_hash(d['objects'])!=EVAL_SHA or d['grid']!=[g.record() for g in GRID]:raise ValueError('Research protocol/cohort/grid differs')
    if runtime_record('cuda')!=d['runtime']:raise ValueError('GPU/runtime identity mismatch')
    root=Path(__file__).parents[1]
    if any(file_digest(root/p)!=sha for p,sha in d['sources'].items()):raise ValueError('Implementation changed')

def check_parity(cell,result,reference,catalogue,objects):
    mismatch=[];pred=result['predictions']
    if cell['precision']=='fp32' and cell['batch_size']==4:
        expected=None
        if cell['group']!='baseline-v1' or cell['defense'] in (None,0):expected=catalogue['historical_predictions']
        else:expected=catalogue['defense_parity'].get(str(cell['defense']))
        if expected is not None:
            mismatch=[{'sample_id':o['sample_id'],'expected':e,'actual':p} for o,e,p in zip(objects,expected,pred) if e!=p]
        result['historical_parity']='unavailable' if expected is None else ('failed' if mismatch else 'passed')
    else:result['historical_parity']='not_applicable_fp16' if cell['precision']=='fp16' else 'not_applicable_batch1'
    result['fp32_agreement']=sum(a==b for a,b in zip(pred,reference))/len(pred)
    result['clean_accuracy']=sum(p==o['label'] for p,o in zip(pred,objects))/len(pred)
    if mismatch:raise ParityError(mismatch)

class ParityError(ValueError):
    def __init__(self,mismatches):
        self.mismatches=mismatches;super().__init__('Historical FP32 prediction mismatch')

def estimate(blocks):
    # Conservative maximum measured representative block, including warmup and
    # all four passes. No optimistic extrapolation from average nano latency.
    maximum=max(b['elapsed_seconds']+b.get('cache_seconds',0) for b in blocks)
    seconds=maximum*len(schedule())*1.5
    return {'measured_max_block_seconds':maximum,'projected_seconds_with_margin':seconds,
            'margin':1.5,'blocks':len(schedule()),'target_hours':6,'maximum_hours':10,
            'within_budget':seconds<=36000,'pilot_seconds':sum(b['elapsed_seconds'] for b in blocks)}

def execute(protocol,registry,root,output,mode,*,run=None,pilot=None,approve=False,path_map=None):
    validation_started=time.perf_counter()
    if canonical_hash(protocol['descriptor'])!=protocol['sha256']:raise ValueError('Protocol hash differs')
    seed_everything(42);verify_runtime(protocol);mapping=path_map or {}
    from training.storage import check_separate
    for p in protocol['descriptor'].get('protected_roots',[]):check_separate(Path(output),resolve(p,mapping))
    check_separate(Path(output),Path(root))
    for p,sha in protocol['descriptor']['inputs'].items():
        if file_digest(resolve(p,mapping))!=sha:raise ValueError(f'Input checksum mismatch: {p}')
    if mode=='benchmark':
        if not approve or pilot is None:raise ValueError('Explicit --approve-pilot and verified pilot required')
        pp=storage.verify_run(pilot)
        status=json.loads((Path(pilot)/'completed.json').read_text())
        blocks=[json.loads((p/'block.json').read_text()) for p in (Path(pilot)/'blocks').iterdir()]
        calculated=estimate([b for b in blocks if b['position']=='main'])
        if pp!=protocol or status['mode']!='pilot' or status['estimate']!=calculated or not calculated['within_budget']:raise ValueError('Pilot protocol/budget incompatible')
    with exclusive_lock(Path(output)/'.stage8.lock'):
        return _execute(protocol,registry,root,output,mode,run=run,path_map=mapping,_validation_seconds=time.perf_counter()-validation_started)

def _execute(protocol,registry,root,output,mode,*,run=None,path_map=None,_device='cuda',_validation_seconds=0.):
    start=time.perf_counter();d=protocol['descriptor']
    if mode not in ('smoke','pilot','benchmark'):raise ValueError('Unknown mode')
    cells=schedule() if mode=='benchmark' else pilot_schedule() if mode=='pilot' else [
        {**c,'repetition':0,'position':'smoke','key':canonical_hash(['smoke',c])} for c in combinations()]
    if run is None:
        run=storage.new(output,'runs');write_json(run/'protocol.json',protocol);write_json(run/'mode.json',{'mode':mode})
    else:
        run=Path(run)
        if storage.verify_run(run)!=protocol or json.loads((run/'mode.json').read_text())['mode']!=mode:raise ValueError('Resume protocol/mode differs')
        if (run/'completed.json').exists():return run
    # Seal abandoned diagnostic prefixes left by a process/session death. Never
    # alter a previously sealed session or claim it completed.
    for abandoned in (run/'sessions').glob('*'):
        if not (abandoned/'manifest.json').exists():
            write_json(abandoned/'interrupted_recovery.json',{'status':'interrupted','recovered_at':time.time()});storage.seal(abandoned)
    session=storage.new(run,'sessions');write_json(session/'session.json',{'runtime':runtime_record('cuda'),'started':time.time(),'id':session.name,'mode':mode,'input_verification_seconds':_validation_seconds})
    n=8 if mode=='smoke' else 1024;objects=d['objects'][:n];allblocks=[]
    # Each session takes new baseline controls; never reuse old controls as evidence
    # that a new physical session has no clock/temperature drift.
    try:
        for a in dict.fromkeys(c['model'] for c in cells):
            selected=[c for c in cells if c['model']==a]
            for b in (1,4):
                for precision in ('fp32','fp16'):
                    c={'model':a,'group':'baseline-v1','defense':None,'batch_size':b,'precision':precision,'diagnostic':True,'position':'session-control','repetition':0}
                    c['key']=canonical_hash([session.name,c]);selected.insert(0,c)
            model=None;loaded=None;cache=None;cpu_models={}
            for c in selected:
                dest=run/'blocks'/c['key']
                if dest.exists():
                    storage.verify(dest);old=json.loads((dest/'block.json').read_text());validate_block(old,n);allblocks.append(old);continue
                preparation=time.perf_counter()
                g=c['group'];catalogue=d['catalogue'][a][g]
                if loaded!=g:
                    if model is not None:model.to('cpu')
                    gc.collect();torch.cuda.empty_cache()
                    if g not in cpu_models:cpu_models[g]=inputs.load(registry,a,g,'cpu')
                    model,cfg,info=cpu_models[g];model.to(_device);loaded=g
                    if info['checkpoint_sha256']!=catalogue['identity']['checkpoint_sha256'] or canonical_hash(cfg)!=canonical_hash(catalogue['preprocessing']):raise ValueError('Loaded model differs from protocol')
                if cache is None:
                    cache=inputs.cache_rgb(objects,root,cfg)
                    if cache.shape!=(n,3,224,224):raise ValueError('Geometry must be RGB 224x224')
                cache_seconds=time.perf_counter()-preparation
                print(f'STAGE8 {mode} {a}/{g} defense={c["defense"]} {c["precision"]} batch={c["batch_size"]} rep={c["repetition"]}',flush=True)
                value=run_block(model,cache,c,_device,warmup=2 if mode=='smoke' else 100)
                from defenses.preprocessing import transform,GRID
                reference=[]
                with torch.inference_mode(),torch.autocast(torch.device(_device).type,enabled=False):
                    for i in range(0,n,c['batch_size']):
                        x=cache[i:i+c['batch_size']].to(_device)
                        if c['defense'] is not None:x=transform(x,GRID[c['defense']])
                        logits=model(x)
                        if not torch.isfinite(logits).all():raise ValueError('FP32 reference nonfinite')
                        reference.extend(logits.argmax(1).cpu().tolist())
                del x,logits
                check_parity(c,value,reference,catalogue,objects)
                row={**c,**value,'protocol_sha256':protocol['sha256'],'session':session.name,
                    'parameters':catalogue['parameters'],'checkpoint_bytes':catalogue['checkpoint_bytes'],
                    'checkpoint_sha256':info['checkpoint_sha256'],'cache_seconds':cache_seconds,'samples':n,'mode':mode}
                validate_block(row,n);storage.publish_block(run,c['key'],row);allblocks.append(row)
            del model,cache,cpu_models;gc.collect();torch.cuda.empty_cache()
        for p,sha in d['inputs'].items():
            if file_digest(resolve(p,path_map or {}))!=sha:raise ValueError('Input changed before finalization')
        write_json(session/'result.json',{'status':'completed','elapsed_seconds':time.perf_counter()-start});storage.seal(session)
        completed={'mode':mode,'status':'completed','elapsed_seconds':time.perf_counter()-start+_validation_seconds,'input_verification_seconds':_validation_seconds,'peak_gpu_allocated_bytes':max(b['memory_peak']['allocated'] for b in allblocks),'peak_gpu_reserved_bytes':max(b['memory_peak']['reserved'] for b in allblocks),'model_loading_cache_seconds':sum(b['cache_seconds'] for b in allblocks),'required_keys':[c['key'] for c in cells]}
        if mode=='pilot':completed['estimate']=estimate([b for b in allblocks if b['position']=='main'])
        write_json(run/'completed.json',completed);storage.verify_run(run)
        return run
    except BaseException as e:
        if (session/'manifest.json').exists():session=storage.new(run,'sessions')
        write_json(session/'failure.json',{'type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc(),
            'mismatches':getattr(e,'mismatches',None),'elapsed_seconds':time.perf_counter()-start,
            'oom':isinstance(e,torch.cuda.OutOfMemoryError)})
        storage.seal(session);raise
