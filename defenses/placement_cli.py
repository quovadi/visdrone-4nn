"""Frozen Stage5 placement sensitivity; explicit paths, no automatic experiments."""
import argparse
import json
from pathlib import Path
import uuid
import torch
from attacks.patch_matrix import DEFAULT_CONFIG, discover_registry
from attacks.patch_cli import classifier
from attacks.data import dataset
from attacks.preprocessing import rgb_transform
from attacks.adversarial_patch import placements, apply_patch, frozen_classifier
from attacks.patch_training import load_patch
from defenses.preprocessing import transform, GRID
from defenses.patch_evaluation import model_fingerprint
from defenses.placement_inputs import preflight
from defenses.placement_evaluation import run, verify_session
from defenses import placement_storage as store
from training.checkpoint import write_json
from training.consistency import file_digest
from training.run import seed_everything

OUTPUT=Path('/kaggle/working/stage5-placement-sensitivity')

def archive(session,backup):
    p=Path(session).parent.parent/'archives'/Path(session).name;p.mkdir(parents=True,exist_ok=True)
    sha=store.package(p,[session]);result={'session':str(session),'archive':str(p/'results.zip'),
        'archive_sha256':file_digest(p/'results.zip'),'unpacked_manifest_sha256':sha}
    write_json(p/'publication.json',result)
    store.copy(p,Path(backup)/'archives'/p.name)
    return result

def smoke(ctx,output,loader=classifier):
    d=ctx['protocol']['descriptor'];key=('convnext_nano','tinyvit',.05);n=min(4,d['samples'])
    info=ctx['targets'][key[1]];seed_everything(42)
    model,cfg,meta=loader(info['model_run'],info['checkpoint'],d['settings']['device'])
    if cfg!=info['data_config'] or meta!=info['info']:raise ValueError('Smoke model changed')
    data=dataset(d['settings']['root'],ctx['records'][:n],rgb_transform(cfg));device=next(model.parameters()).device
    before=model_fingerprint(model);ids=[r['sample_id'] for r in ctx['cells'][(*key,0)]['rows'][:n]]
    coords=placements(ids,key[2],43);patch,_=load_patch(ctx['patches'][(key[0],key[2])]);patch=patch.to(device)
    with frozen_classifier(model),torch.inference_mode(),torch.autocast(device_type=device.type,enabled=False):
        rgb=torch.stack([data[i][0] for i in range(n)]).to(device);fixed=apply_patch(rgb,patch,coords,key[2])
        values={}
        for i in (0,4,6):
            logits=model(transform(fixed,GRID[i]))
            if logits.dtype!=torch.float32 or not torch.isfinite(logits).all():raise ValueError('Invalid smoke FP32 logits')
            values[str(i)]=logits.argmax(1).tolist()
    if before!=model_fingerprint(model):raise ValueError('Smoke mutated model')
    p=store.create(output,'smokes',{'diagnostic_only':True,'protocol_sha256':ctx['protocol']['sha256']})
    write_json(p/'smoke.json',{'samples':n,'sample_ids':ids,'coordinates':coords,'seed':43,'predictions':values,'device':str(device)})
    store.seal(p);return {'smoke':str(p),'diagnostic_only':True,'protocol_sha256':ctx['protocol']['sha256']}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);jobs=parser.add_subparsers(dest='job',required=True)
    for name in ('preflight','smoke','matrix','resume','identity-parity','cache-parity'):
        p=jobs.add_parser(name);p.add_argument('--history-root',type=Path,required=True)
        p.add_argument('--data-config',type=Path,default=DEFAULT_CONFIG);p.add_argument('--registry',type=Path)
        p.add_argument('--output',type=Path,default=OUTPUT);p.add_argument('--backup-root',type=Path,default=OUTPUT.parent/(OUTPUT.name+'-backup'))
        p.add_argument('--identity-proof',type=Path);p.add_argument('--cache-proof',type=Path)
        if name=='resume':p.add_argument('--session',type=Path,required=True)
    for name in ('verify','report','backup'):
        p=jobs.add_parser(name);p.add_argument('--session',type=Path,required=True)
        if name in ('report','backup'):p.add_argument('--output',type=Path,required=True)
    p=jobs.add_parser('verify-unpacked');p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest-sha256',required=True)
    args=parser.parse_args(argv)
    if args.job in ('preflight','smoke','matrix','resume','identity-parity','cache-parity'):
        settings=json.loads(args.data_config.read_text())
        if settings['synthetic']:raise ValueError('Research CLI refuses synthetic settings')
        registry=json.loads(args.registry.read_text()) if args.registry else discover_registry(settings)
        proofs=None
        if bool(args.identity_proof)!=bool(args.cache_proof):raise ValueError('Specify both proof paths')
        if args.identity_proof:proofs={'identity':args.identity_proof,'cache':args.cache_proof}
        ctx=preflight(args.history_root,settings,args.output,args.backup_root,registry,proofs=proofs,
                      diagnostic=args.job.endswith('-parity'))
        if args.job=='preflight':result={'preflight':'passed','cells':432,'reused':144,'new':288,'samples':ctx['protocol']['descriptor']['samples'],'protocol_sha256':ctx['protocol']['sha256']}
        elif args.job=='smoke':result=smoke(ctx,args.output)
        elif args.job.endswith('-parity'):
            from defenses.placement_diagnostics import reproduce
            result=reproduce(ctx,args.output,args.job.split('-')[0])
        else:result=archive(run(ctx,args.output,args.backup_root,session=getattr(args,'session',None)),args.backup_root)
    elif args.job=='verify-unpacked':
        m=store.unpacked(args.root,args.manifest_sha256)
        roots={Path(n).parts[1] for n in m['sha256'] if n.startswith('sessions/')}
        if len(roots)!=1:raise ValueError('Expected single session')
        verify_session(args.root/'sessions'/next(iter(roots)));result={'verified':True,'cells':432}
    else:
        protocol,cells=verify_session(args.session)
        if args.job=='verify':result={'verified':True,'cells':432,'rows':432*protocol['descriptor']['samples']}
        elif args.job=='backup':
            result={'backup':str(store.backup(args.session,args.output)),**archive(args.session,args.output)}
        else:
            from defenses.placement_report import build_report
            p=store.create(args.output,'reports',{'protocol_sha256':protocol['sha256'],'session_manifest_sha256':file_digest(args.session/'manifest.json')})
            build_report(p/'report',cells,protocol['descriptor']['bootstrap']['repeats']);store.seal(p);result={'report':str(p)}
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
