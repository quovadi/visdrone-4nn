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
from computational_efficiency.protocol import schedule,pilot_schedule,combinations,SPEC,verify_timing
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
    verify_timing(d)
    from defenses.preprocessing import GRID
    if d['grid']!=[g.record() for g in GRID]:raise ValueError('Research protocol/cohort/grid differs')
    if runtime_record('cuda')!=d['runtime']:raise ValueError('GPU/runtime identity mismatch')
    root=Path(__file__).parents[1]
    from computational_efficiency.session_compat import compatible_source
    for name, expected in d['sources'].items():
        if not compatible_source(name, expected, file_digest(root/name)):
            raise ValueError(f'Implementation changed: {name}')

def check_parity(cell,result,reference,catalogue,objects):
    mismatch=[];pred=result['predictions']
    if cell['precision']=='fp32' and cell['batch_size']==4:
        expected=None
        if cell['group']!='baseline-v1' or cell['defense'] in (None,0):expected=catalogue['historical_predictions']
        else:expected=catalogue['defense_parity'].get(str(cell['defense']))
        if expected is not None:
            expected=[expected[o['sample_id']] for o in objects]
            mismatch=[{'sample_id':o['sample_id'],'expected':e,'actual':p} for o,e,p in zip(objects,expected,pred) if e!=p]
        result['historical_parity']='unavailable' if expected is None else ('failed' if mismatch else 'passed')
    else:result['historical_parity']='not_applicable_fp16' if cell['precision']=='fp16' else 'not_applicable_batch1'
    result['fp32_agreement']=sum(a==b for a,b in zip(pred,reference))/len(pred)
    result['clean_accuracy']=sum(p==o['label'] for p,o in zip(pred,objects))/len(pred)
    if mismatch:raise ParityError(mismatch)

class ParityError(ValueError):
    def __init__(self,mismatches):
        self.mismatches=mismatches;super().__init__('Historical FP32 prediction mismatch')

def estimate(blocks, verification_seconds):
    from collections import Counter
    from math import fsum, isfinite
    from defenses.preprocessing import GRID

    def stratum(row):
        defense = row['defense']
        family = 'none' if defense is None else GRID[defense].name
        return row['model'], row['group'], row['batch_size'], row['precision'], family

    cells = schedule()
    # Include the 16 fresh session controls for one uninterrupted research session.
    controls = [r for r in cells if r['position']=='before' and r['repetition']==0]
    projected = controls + cells
    counts = Counter(map(stratum, projected))
    rates = {}
    switches = {}
    setup = []
    for row in blocks:
        timing = row['pilot_timing']
        if any(not isfinite(v) or v<0 for v in timing.values()):
            raise ValueError('Invalid pilot duration')
        setup.append(timing['setup'])
        if timing['switch']:
            model = row['model']
            switches[model] = max(switches.get(model,0), timing['switch'])
        if row['position']=='main':
            key = stratum(row)
            if key in rates: raise ValueError('Duplicate pilot stratum')
            rates[key] = timing['steady']
    if set(rates)!=set(counts): raise ValueError('Incomplete pilot strata')
    steady = fsum(count*rates[k] for k,count in counts.items())
    switch_cost = 0.
    for model in sorted({r['model'] for r in cells}):
        last = None
        for row in projected:
            if row['model']==model and row['group']!=last:
                switch_cost += switches[model]
                last = row['group']
    overhead = fsum(setup) + verification_seconds
    seconds = (steady + switch_cost + overhead)*1.5
    return {'projected_seconds_with_margin':seconds,'weighted_block_seconds':steady,
            'switch_seconds':switch_cost,'setup_and_verification_seconds':overhead,
            'blocks':len(projected),'margin':1.5,'target_hours':6,'maximum_hours':10,
            'within_budget':seconds<=36000}


def pilot_estimate(run, blocks):
    timings = []
    verification = 0.
    for session in sorted((Path(run)/'sessions').iterdir()):
        storage.verify(session)
        metadata = session/'session.json'
        if metadata.exists():
            verification += json.loads(metadata.read_text())['input_verification_seconds']
        result = session/'result.json'
        if result.exists():
            verification += json.loads(result.read_text())['final_verification_seconds']
    for row in blocks:
        receipt = Path(run)/'sessions'/row['session']/(row['key']+'.timing.json')
        timings.append({**row,'pilot_timing':json.loads(receipt.read_text())})
    return estimate(timings,verification)

def verify_pilot(pilot, protocol):
    pp=storage.verify_run(pilot)
    status=json.loads((Path(pilot)/'completed.json').read_text())
    blocks=[json.loads((p/'block.json').read_text()) for p in (Path(pilot)/'blocks').iterdir()]
    calculated=pilot_estimate(pilot,blocks)
    if pp!=protocol or status['mode']!='pilot' or status['estimate']!=calculated or not calculated['within_budget']:raise ValueError('Pilot protocol/budget incompatible')

def execute(protocol,registry,root,output,mode,*,run=None,pilot=None,approve=False,path_map=None,max_new_blocks=None,max_session_minutes=None):
    validation_started=time.perf_counter()
    if canonical_hash(protocol['descriptor'])!=protocol['sha256']:raise ValueError('Protocol hash differs')
    import math
    if max_new_blocks is not None and (type(max_new_blocks)!=int or max_new_blocks<=0):
        raise ValueError('max-new-blocks must be a positive integer')
    if max_session_minutes is not None and (not math.isfinite(max_session_minutes) or max_session_minutes<=0):
        raise ValueError('max-session-minutes must be positive and finite')
    if mode!='benchmark' and (max_new_blocks is not None or max_session_minutes is not None):
        raise ValueError('Chunk limits apply to benchmark runs')
    seed_everything(42);verify_runtime(protocol);mapping=path_map or {}
    from training.storage import check_separate
    for p in protocol['descriptor'].get('protected_roots',[]):check_separate(Path(output),resolve(p,mapping))
    check_separate(Path(output),Path(root))
    for p,sha in protocol['descriptor']['inputs'].items():
        if file_digest(resolve(p,mapping))!=sha:raise ValueError(f'Input checksum mismatch: {p}')
    if mode=='benchmark':
        if pilot is None and run is not None and (Path(run)/'pilot').is_dir():pilot=Path(run)/'pilot'
        if not approve or pilot is None:raise ValueError('Explicit --approve-pilot and verified pilot required')
        verify_pilot(pilot, protocol)
    with exclusive_lock(Path(output)/'.stage8.lock'):
        return _execute(protocol,registry,root,output,mode,run=run,path_map=mapping,pilot=pilot,_validation_seconds=time.perf_counter()-validation_started,max_new_blocks=max_new_blocks,max_session_minutes=max_session_minutes)

def _execute(protocol,registry,root,output,mode,*,run=None,path_map=None,pilot=None,_device='cuda',_validation_seconds=0.,max_new_blocks=None,max_session_minutes=None):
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
    if mode=='benchmark' and pilot is not None and not (run/'pilot').exists():
        import tempfile
        import shutil
        with tempfile.TemporaryDirectory(dir=run) as staging:
            copy=Path(staging)/'pilot'
            shutil.copytree(pilot,copy)
            verify_pilot(copy,protocol)
            copy.rename(run/'pilot')
    # Seal abandoned diagnostic prefixes left by a process/session death. Never
    # alter a previously sealed session or claim it completed.
    for abandoned in (run/'sessions').glob('*'):
        if not (abandoned/'manifest.json').exists():
            write_json(abandoned/'interrupted_recovery.json',{'status':'interrupted','recovered_at':time.time()});storage.seal(abandoned)
    session=storage.new(run,'sessions');write_json(session/'session.json',{'runtime':runtime_record('cuda'),'started':time.time(),'id':session.name,'mode':mode,'input_verification_seconds':_validation_seconds})
    (run/'paused.json').unlink(missing_ok=True)
    remaining={c['key'] for c in cells if not (run/'blocks'/c['key']).exists()}
    new_blocks=0
    positions=d['timing_cohort']['positions']
    if mode=='smoke':positions=positions[:8]
    objects=[d['objects'][i] for i in positions]
    n=len(objects);allblocks=[]
    # Each session takes new baseline controls; never reuse old controls as evidence
    # that a new physical session has no clock/temperature drift.
    try:
        for a in dict.fromkeys(c['model'] for c in cells):
            selected=[c for c in cells if c['model']==a]
            if not any(c['key'] in remaining for c in selected):
                allblocks.extend(json.loads((run/'blocks'/c['key']/'block.json').read_text()) for c in selected)
                continue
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
                setup_seconds=0.
                switch_seconds=0.
                if loaded!=g:
                    if model is not None:model.to('cpu')
                    gc.collect();torch.cuda.empty_cache()
                    if g not in cpu_models:
                        load_start=time.perf_counter()
                        cpu_models[g]=inputs.load(registry,a,g,'cpu')
                        setup_seconds=time.perf_counter()-load_start
                    model,cfg,info=cpu_models[g];model.to(_device);loaded=g
                    if info['checkpoint_sha256']!=catalogue['identity']['checkpoint_sha256'] or canonical_hash(cfg)!=canonical_hash(catalogue['preprocessing']):raise ValueError('Loaded model differs from protocol')
                    switch_seconds=time.perf_counter()-preparation-setup_seconds
                if cache is None:
                    cache_start=time.perf_counter()
                    cache=inputs.cache_rgb(objects,root,cfg)
                    if cache.shape!=(n,3,224,224):raise ValueError('Geometry must be RGB 224x224')
                    setup_seconds+=time.perf_counter()-cache_start
                cache_seconds=time.perf_counter()-preparation
                print(f'STAGE8 {mode} {a}/{g} defense={c["defense"]} {c["precision"]} batch={c["batch_size"]} rep={c["repetition"]}',flush=True)
                value=run_block(model,cache,c,_device,warmup=2 if mode=='smoke' else SPEC['warmup'])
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
                if c['key'] in remaining:
                    remaining.remove(c['key'])
                    new_blocks+=1
                    elapsed=time.perf_counter()-start+_validation_seconds
                    count_limit=max_new_blocks is not None and new_blocks>=max_new_blocks
                    time_limit=max_session_minutes is not None and elapsed>=60*max_session_minutes
                    if remaining and (count_limit or time_limit):
                        status={'mode':mode,'status':'paused','session':session.name,
                                'new_blocks':new_blocks,'remaining_blocks':len(remaining),'elapsed_seconds':elapsed}
                        write_json(session/'result.json',status)
                        storage.seal(session)
                        write_json(run/'paused.json',status)
                        return run
                if mode=='pilot':
                    wall=time.perf_counter()-preparation
                    write_json(session/(c['key']+'.timing.json'),{'steady':max(0.,wall-setup_seconds-switch_seconds),
                               'setup':setup_seconds,'switch':switch_seconds})
            del model,cache,cpu_models;gc.collect();torch.cuda.empty_cache()
        verification_start=time.perf_counter()
        for p,sha in d['inputs'].items():
            if file_digest(resolve(p,path_map or {}))!=sha:raise ValueError('Input changed before finalization')
        write_json(session/'result.json',{'final_verification_seconds':time.perf_counter()-verification_start,'status':'completed','elapsed_seconds':time.perf_counter()-start});storage.seal(session)
        completed={'mode':mode,'status':'completed','elapsed_seconds':time.perf_counter()-start+_validation_seconds,'input_verification_seconds':_validation_seconds,'peak_gpu_allocated_bytes':max(b['memory_peak']['allocated'] for b in allblocks),'peak_gpu_reserved_bytes':max(b['memory_peak']['reserved'] for b in allblocks),'model_loading_cache_seconds':sum(b['cache_seconds'] for b in allblocks),'required_keys':[c['key'] for c in cells]}
        if mode=='pilot':completed['estimate']=pilot_estimate(run,[json.loads((p/'block.json').read_text()) for p in (run/'blocks').iterdir()])
        write_json(run/'completed.json',completed);storage.verify_run(run)
        return run
    except BaseException as e:
        if (session/'manifest.json').exists():session=storage.new(run,'sessions')
        write_json(session/'failure.json',{'type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc(),
            'mismatches':getattr(e,'mismatches',None),'elapsed_seconds':time.perf_counter()-start,
            'oom':isinstance(e,torch.cuda.OutOfMemoryError)})
        storage.seal(session);raise
