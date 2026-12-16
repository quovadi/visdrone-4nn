"""Explicit proof reproduction against the unchanged historical protocol.

New diagnostics cannot relax that protocol's hardware/version requirements.
A changed numerical environment may therefore produce failed evidence only.
"""
import csv
import json
from pathlib import Path
import torch
from attacks.data import dataset
from attacks.preprocessing import rgb_transform
from attacks.adversarial_patch import frozen_classifier, apply_patch, MODELS
from attacks.patch_training import load_patch
from attacks.patch_cli import classifier
from attacks.patch_io import write_csv, now
from defenses.preprocessing import transform, GRID
from defenses.patch_evaluation import model_fingerprint
from defenses.transfer_parity import FIELDS as CACHE_FIELDS, runtime_record, validate_contents
from defenses.transfer_identity import FIELDS as ID_FIELDS, read_identity_parity
from defenses.transfer_artifacts import create, seal
from defenses.transfer_predictions import DiagnosticPrefix, read_prefix
from training.checkpoint import write_json
from training.consistency import file_digest
from training.run import seed_everything


def reproduce(ctx,output,kind,loader=classifier):
    old=Path(ctx['proofs'][kind]);cfg=json.loads((old/'config.json').read_text());cfg={k:v for k,v in cfg.items() if k not in ('run_id','schema','kind','started_utc','provenance')}
    cfg['runtime']=runtime_record(ctx['protocol']['descriptor']['settings']['device'])
    cfg['placement_producer_sha256']=ctx['protocol']['descriptor']['implementation']
    p=create(output,'identity-parities' if kind=='identity' else 'cache-parities',cfg)
    for name in (('references.json','diagonals.json') if kind=='identity' else ('subset.json',)):
        write_json(p/name,json.loads((old/name).read_text()))
    with (old/'predictions.csv').open(newline='') as f:templates=list(csv.DictReader(f))
    fields=ID_FIELDS if kind=='identity' else CACHE_FIELDS;d=ctx['protocol']['descriptor'];device=d['settings']['device'];n=d['samples']
    rows=[];models=[];seed_everything(42)
    try:
        with DiagnosticPrefix(p,fields) as prefix:
            for target in MODELS:
                info=ctx['targets'][target];model,cfg2,meta=loader(info['model_run'],info['checkpoint'],device)
                if cfg2!=info['data_config'] or meta!=info['info']:raise ValueError('Diagnostic model changed')
                before=model_fingerprint(model);modes=[m.training for m in model.modules()]
                data=dataset(d['settings']['root'],ctx['records'],rgb_transform(cfg2))
                selected=[r for r in templates if r['target' if kind=='identity' else 'target_model']==target]
                with frozen_classifier(model),torch.inference_mode(),torch.autocast(device_type=torch.device(device).type,enabled=False):
                    for block in range(0,len(selected),n):
                        group=selected[block:block+n];patch=None;coords=None
                        if kind=='identity' and group[0]['kind']=='patched':
                            source=group[0]['source'];area=float(group[0]['area']);patch,_=load_patch(ctx['patches'][(source,area)])
                            patch=patch.to(device=device,dtype=torch.float32)
                            refs=json.loads((old/'references.json').read_text())[f'{source}|{target}|{area:.2f}|0']
                            coords=[(r['top'],r['left']) for r in refs]
                        for offset in range(0,n,4):
                            batch=group[offset:offset+4];rgb=torch.stack([data[i][0] for i in range(offset,offset+len(batch))]).to(device,dtype=torch.float32)
                            if patch is not None:rgb=apply_patch(rgb,patch,coords[offset:offset+len(batch)],area)
                            if kind=='cache':rgb=transform(rgb,GRID[int(group[0]['defense_index'])])
                            logits=model(rgb)
                            if logits.dtype!=torch.float32 or not torch.isfinite(logits).all():raise ValueError('Invalid diagnostic logits')
                            out=[{**r,'prediction':pred,'match':pred==int(r['historical_prediction'])} for r,pred in zip(batch,logits.argmax(1).tolist())]
                            prefix.append(out);rows.extend(out)
                models.append({'target' if kind=='identity' else 'target_model':target,'checkpoint_sha256':meta['checkpoint_sha256'],
                    'before':before,'after':model_fingerprint(model),'modes_before':modes,'modes_after':[m.training for m in model.modules()],
                    'predictions':len(selected)})
                del model
                if torch.device(device).type=='cuda':torch.cuda.empty_cache()
        if (not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled() or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or torch.backends.cudnn.benchmark):raise ValueError('Diagnostic policy changed')
        write_csv(p/'predictions.csv',rows,fields);bad=[r for r in read_prefix(p,fields,require_eof=True) if r['match']=='False']
        unchanged=all(m['before']==m['after'] and m['modes_before']==m['modes_after'] for m in models)
        summary=({'passed':not bad and unchanged,'diagonal_conditions_verified':12,'off_diagonal_conditions':36,'clean_predictions':4*n,'patched_predictions':36*n,'mismatches':len(bad),'model_state_unchanged':unchanged} if kind=='identity' else {'passed':not bad and unchanged,'conditions':16,'predictions':16*n,'matches':16*n-len(bad),'mismatches':len(bad),'model_state_unchanged':unchanged})
        for name,value in [('models',models),('summary',summary),('mismatches',bad)]:write_json(p/f'{name}.json',value)
        hp=d['historical_protocol']
        if kind=='identity':read_identity_parity(p,hp,sealed=False,require_pass=False,actual_runtime=cfg['runtime'])
        else:validate_contents(p,hp,require_pass=False,actual_runtime=cfg['runtime'])
        seal(p)
        if not summary['passed']:raise ValueError(f'Failed diagnostic: {p}')
        return {'proof':str(p),'manifest_sha256':file_digest(p/'run_manifest.json'),**summary}
    except BaseException as e:
        if not (p/'run_manifest.json').exists():write_json(p/'status.json',{'state':'failed','error':str(e),'finished_utc':now(),'rows':len(rows)})
        raise
