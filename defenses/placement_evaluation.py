"""Seed-specific Identity baselines, patched-only FP32 evaluation and portable verification."""
import csv
import json
import shutil
import time
from pathlib import Path
import torch
from attacks.data import canonical_hash, dataset
from attacks.adversarial_patch import placements, patch_side, apply_patch, frozen_classifier, MODELS, AREAS
from attacks.preprocessing import rgb_transform
from attacks.patch_cli import classifier
from attacks.patch_training import load_patch
from attacks.patch_io import write_csv, now
from defenses.preprocessing import GRID, transform
from defenses.patch_evaluation import FIELDS as OLD_FIELDS, model_fingerprint
from defenses.transfer_metrics import summarize, per_class
from defenses.transfer_predictions import DiagnosticPrefix, read_prefix
from defenses.transfer_artifacts import copy_publication
from defenses.placement_inputs import plan, history, DEFENSES
from defenses import placement_storage as store
from attacks.matrix_storage import exclusive_lock, same_file
from training.checkpoint import write_json, atomic_save
from training.consistency import file_digest
from training.run import seed_everything

FIELDS=(*OLD_FIELDS,'placement_seed')

def read_rows(p):
    with (Path(p)/'predictions.csv').open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=list(FIELDS):raise ValueError('Placement CSV schema differs')
        rows=list(reader)
    for r in rows:
        for k in FIELDS:
            if k not in ('sample_id','image','box'):r[k]=int(r[k])
        r['box']=json.loads(r['box'])
    return rows

def write_rows(p,rows):
    write_csv(Path(p)/'predictions.csv',[{**r,'box':json.dumps(r['box'])} for r in rows],FIELDS)

def validate_cell(p,protocol,hist,identity=None,sealed=True):
    cfg=store.verify(p) if sealed else json.loads((Path(p)/'config.json').read_text())
    key=tuple(cfg['key']);s,t,a,d,seed=key;old=hist[key[:4]];rows=read_rows(p)
    if key not in plan() or cfg['protocol_sha256']!=protocol['sha256'] or len(rows)!=protocol['descriptor']['samples']:
        raise ValueError('Placement cell binding/coverage differs')
    coords=placements([r['sample_id'] for r in old['rows']],a,seed)
    for i,(r,h,xy) in enumerate(zip(rows,old['rows'],coords)):
        if any(r[k]!=h[k] for k in ('sample_id','index_row','image','box','line','true_class','baseline_clean','defended_clean')):
            raise ValueError('Frozen/clean cache changed')
        if r['placement_seed']!=seed or (r['top'],r['left'])!=xy or r['patch_side']!=patch_side(a):raise ValueError('Coordinates changed')
        if seed==42:
            if {k:r[k] for k in OLD_FIELDS}!=h:raise ValueError('Historical predictions changed')
        elif d==0:
            if r['baseline_fixed']!=r['defended_fixed'] or r['baseline_clean']!=r['defended_clean']:raise ValueError('Identity mismatch')
        elif identity is None or r['baseline_fixed']!=identity[i]['defended_fixed']:raise ValueError('Wrong placement-seed baseline')
    if seed!=42:
        with (Path(p)/'predictions.csv').open(newline='') as f:raw=list(csv.DictReader(f))
        if read_prefix(p,FIELDS,require_eof=True)!=raw:raise ValueError('Journal mismatch')
    metrics=summarize(rows)
    if metrics!=json.loads((Path(p)/'metrics.json').read_text()) or per_class(rows)!=json.loads((Path(p)/'per_class.json').read_text()):
        raise ValueError('Metrics differ')
    timing=json.loads((Path(p)/'timing.json').read_text())
    if (seed==42 and timing!={'kind':'historical','manifest_sha256':old['manifest_sha256'],'measurement':old['timing']}
            or seed!=42 and (timing['kind']!='new_patched_only' or timing['before']!=timing['after'] or timing['clean_seconds'] is not None)):
        raise ValueError('Invalid timing/model state provenance')
    return rows

def finish(p,rows,timing,protocol,hist,identity):
    write_rows(p,rows);write_json(p/'metrics.json',summarize(rows));write_json(p/'per_class.json',per_class(rows));write_json(p/'timing.json',timing)
    validate_cell(p,protocol,hist,identity,sealed=False);store.seal(p)
    return p

def evaluate(key,model,data,ctx,identity,output):
    s,t,a,d,seed=key;protocol=ctx['protocol'];old=ctx['cells'][key[:4]]
    p=store.create(output,'cells',{'key':list(key),'protocol_sha256':protocol['sha256']})
    if seed==42:
        return finish(p,[{**r,'placement_seed':42} for r in old['rows']],
            {'kind':'historical','manifest_sha256':old['manifest_sha256'],'measurement':old['timing']},protocol,ctx['cells'],identity)
    rows=[];before=model_fingerprint(model);modes=[m.training for m in model.modules()];started=time.perf_counter()
    device=next(model.parameters()).device
    try:
        source=Path(ctx['patches'][(s,a)])
        reference=protocol['descriptor']['historical_protocol']['descriptor']['inputs']['baseline']['patches'][f'{s}|{a:.2f}']
        same_file(source/'run_manifest.json',reference['manifest_sha256'])
        patch,metadata=load_patch(source)
        if metadata!=reference['metadata']:raise ValueError('Patch changed after preflight')
        patch=patch.to(device=device,dtype=torch.float32)
        coords=placements([r['sample_id'] for r in old['rows']],a,seed)
        with DiagnosticPrefix(p,FIELDS) as prefix,frozen_classifier(model),torch.inference_mode(),torch.autocast(device_type=device.type,enabled=False):
            for offset in range(0,len(data),4):
                refs=old['rows'][offset:offset+4];batch=[data[i] for i in range(offset,offset+len(refs))]
                if any(y!=r['true_class'] for (_,y),r in zip(batch,refs)):raise ValueError('Labels changed')
                rgb=torch.stack([x for x,_ in batch]).to(device=device,dtype=torch.float32)
                logits=model(transform(apply_patch(rgb,patch,coords[offset:offset+len(refs)],a),GRID[d]))
                if logits.shape!=(len(refs),10) or logits.dtype!=torch.float32 or not torch.isfinite(logits).all():raise ValueError('Invalid FP32 logits')
                out=[]
                for j,(r,pred) in enumerate(zip(refs,logits.argmax(1).tolist())):
                    top,left=coords[offset+j]
                    out.append({**r,'top':top,'left':left,'placement_seed':seed,'defended_fixed':pred,
                                'baseline_fixed':pred if d==0 else identity[offset+j]['defended_fixed']})
                prefix.append([{**r,'box':json.dumps(r['box'])} for r in out]);rows.extend(out)
        if modes!=[m.training for m in model.modules()]:raise ValueError('Model modes changed')
        if (not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled()
                or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or torch.backends.cudnn.benchmark):
            raise ValueError('Numerical policy changed')
        return finish(p,rows,{'kind':'new_patched_only','before':before,'after':model_fingerprint(model),
            'seconds':time.perf_counter()-started,'clean_seconds':None},protocol,ctx['cells'],identity)
    except BaseException as e:
        if not (p/'manifest.json').exists():write_json(p/'status.json',{'state':'failed','error':str(e),'rows':len(rows)})
        raise

def verify_session(session,*,sealed=True):
    session=Path(session);cfg=store.verify(session) if sealed else json.loads((session/'config.json').read_text());protocol=cfg['protocol'];d=protocol['descriptor']
    if canonical_hash(d)!=protocol['sha256']:raise ValueError('Protocol hash differs')
    _,hist,_=history(session/'history',d['pins'])
    from defenses.transfer_identity import read_identity_parity
    from defenses.transfer_parity import read_cache_parity
    for name,reader in (('identity',read_identity_parity),('cache',read_cache_parity)):
        same_file(session/f'{name}_parity'/'run_manifest.json',d['proof_sha'][name])
        reader(session/f'{name}_parity',d['historical_protocol'])
    entries=json.loads((session/'inventory.json').read_text())
    if [tuple(e['key']) for e in entries]!=plan():raise ValueError('Incomplete/reordered 432-cell coverage')
    bykey={};cells=[]
    for e in entries:
        key=tuple(e['key']);p=session/'cells'/e['id']
        if len(e['id'])!=32 or any(x not in '0123456789abcdef' for x in e['id']):raise ValueError('Unsafe cell ID')
        same_file(p/'manifest.json',e['sha256'])
        rows=validate_cell(p,protocol,hist,bykey.get((*key[:3],0,key[4])))
        if tuple(store.verify(p)['key'])!=key:raise ValueError('Wrong inventory condition')
        bykey[key]=rows;cells.append({'key':key,'rows':rows,'run':p})
    from defenses.placement_report import verify_report
    verify_report(session/'report',cells,d['bootstrap']['repeats'])
    return protocol,cells

def run(ctx,output,backup,session=None,loader=classifier,limit=None):
    if not ctx.get('authorized'):raise ValueError('Compatible proofs required')
    output=Path(output).resolve();backup=Path(backup).resolve();protocol=ctx['protocol']
    with exclusive_lock(output/'.placement.lock'):
        if session is None:
            matches=[p for p in (output/'sessions').glob('*') if json.loads((p/'config.json').read_text())['protocol']==protocol]
            if len(matches)>1:raise ValueError('Ambiguous sessions; specify --session')
            session=matches[0] if matches else store.create(output,'sessions',{'protocol':protocol})
        session=Path(session)
        if session.resolve().parent!=output/'sessions':raise ValueError('Session must be restored under the configured output root')
        if json.loads((session/'config.json').read_text())['protocol']!=protocol:raise ValueError('Resume protocol/proofs differ')
        if (session/'manifest.json').exists():verify_session(session);store.backup(session,backup);return session
        store.copy(ctx['root'],session/'history')
        for name,path in ctx['proofs'].items():copy_publication(path,session/f'{name}_parity')
        staged=backup/'sessions'/session.name;staged.mkdir(parents=True,exist_ok=True)
        if (staged/'manifest.json').exists():raise ValueError('Completed backup cannot be reused as partial')
        if (staged/'config.json').exists():same_file(staged/'config.json',file_digest(session/'config.json'))
        else:atomic_save(staged/'config.json',lambda p:shutil.copyfile(session/'config.json',p))
        for name in ('history','identity_parity','cache_parity'):store.copy(session/name,staged/name)
        completed={};paths={};model=None;target=None;seed_everything(42);new_count=0
        for p in (session/'cells').glob('*'):
            if (p/'manifest.json').exists():
                key=tuple(store.verify(p)['key'])
                if key in paths:raise ValueError('Duplicate cell')
                paths[key]=p
        if (session/'progress.json').exists():
            for e in json.loads((session/'progress.json').read_text()):
                key=tuple(e['key']);p=session/'cells'/e['id']
                if not p.exists():store.copy(backup/'cells'/e['id'],p)
                same_file(p/'manifest.json',e['sha256']);paths[key]=p
        try:
            for key in plan():
                candidates=[paths[key]] if key in paths else []
                identity=completed.get((*key[:3],0,key[4]))
                if candidates:p=candidates[0];rows=validate_cell(p,protocol,ctx['cells'],identity)
                else:
                    if key[4]!=42 and target!=key[1]:
                        del model
                        if torch.cuda.is_available():torch.cuda.empty_cache()
                        target=key[1];info=ctx['targets'][target]
                        model,cfg,metadata=loader(info['model_run'],info['checkpoint'],protocol['descriptor']['settings']['device'])
                        if cfg!=info['data_config'] or metadata!=info['info']:raise ValueError('Target changed after preflight')
                        data=dataset(protocol['descriptor']['settings']['root'],ctx['records'],rgb_transform(cfg))
                    # Validate actual source bytes again before each new condition.
                    for m,info in ctx['targets'].items():
                        same_file(info['checkpoint'],protocol['descriptor']['historical_protocol']['descriptor']['inputs']['baseline']['targets'][m]['info']['checkpoint_sha256'])
                    for image,sha in protocol['descriptor']['historical_protocol']['descriptor']['inputs']['source_image_sha256'].items():
                        same_file(Path(protocol['descriptor']['settings']['root'])/image,sha)
                    p=evaluate(key,model,data if key[4]!=42 else None,ctx,identity,session)
                    rows=validate_cell(p,protocol,ctx['cells'],identity);new_count+=key[4]!=42
                completed[key]=rows;paths[key]=p
                store.backup(p,backup)
                write_json(session/'progress.json',[{'key':list(k),'id':v.name,'sha256':file_digest(v/'manifest.json')} for k,v in paths.items()])
                write_json(staged/'progress.json',json.loads((session/'progress.json').read_text()))
                write_json(staged/'status.json',{'state':'running'})
                if limit is not None and new_count>=limit:raise InterruptedError('Explicit diagnostic interruption')
            entries=[]
            for key in plan():
                p=paths[key]
                entries.append({'key':list(key),'id':p.name,'sha256':file_digest(p/'manifest.json')})
            write_json(session/'inventory.json',entries)
            from defenses.placement_report import build_report
            cells=[{'key':k,'rows':completed[k],'run':paths[k]} for k in plan()]
            build_report(session/'report',cells,protocol['descriptor']['bootstrap']['repeats'])
            verify_session(session,sealed=False);store.seal(session);verify_session(session);store.backup(session,backup)
            return session
        except BaseException as e:
            if not (session/'manifest.json').exists():write_json(session/'status.json',{'state':'failed','error':str(e)})
            raise
        finally:
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
