"""Explicit inference-only Stage8 operations; no automatic research or publication."""
import argparse
import json
from pathlib import Path
import torch
from training.checkpoint import write_json
from computational_efficiency import storage,inputs
from computational_efficiency.protocol import SPEC
from computational_efficiency.runner import execute

DEFAULT=Path('/kaggle/working/stage8-computational-efficiency')

def synthetic(output):
    from computational_efficiency.measurement import run_block,validate_block
    from attacks.preprocessing import PixelModel
    from training.run import seed_everything
    seed_everything(42)
    model=PixelModel(torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,10)),{'mean':[.5]*3,'std':[.2]*3}).eval()
    cache=torch.rand(8,3,12,12);rows=[]
    for index in (None,0,6,14):
        c={'batch_size':4,'precision':'fp32','defense':index}
        r=run_block(model,cache,c,'cpu',warmup=1);validate_block({**c,**r},8);rows.append({**c,**r})
    p=storage.new(output,'synthetic');write_json(p/'result.json',{'synthetic':True,'research_authorized':False,'blocks':rows});storage.seal(p)
    return {'synthetic':str(p),'research_authorized':False}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);jobs=parser.add_subparsers(dest='job',required=True)
    p=jobs.add_parser('preflight');p.add_argument('--registry',type=Path,required=True);p.add_argument('--cohorts',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--index-paths',type=Path);p.add_argument('--output',type=Path,default=DEFAULT)
    for name in ('smoke','pilot','benchmark','resume'):
        p=jobs.add_parser(name);p.add_argument('--protocol',type=Path);p.add_argument('--registry',type=Path);p.add_argument('--root',type=Path);p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--path-map',type=Path)
        if name in ('benchmark','resume'):
            p.add_argument('--max-new-blocks',type=int);p.add_argument('--max-session-minutes',type=float)
        if name=='smoke':p.add_argument('--synthetic',action='store_true')
        if name=='resume':
            p.add_argument('--run',type=Path,required=True)
            p.add_argument('--restore-manifest-sha256',help='Verify and copy immutable published backup before resume')
        p.add_argument('--pilot',type=Path);p.add_argument('--approve-pilot',action='store_true')
    p=jobs.add_parser('report');p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,default=DEFAULT)
    p=jobs.add_parser('verify');p.add_argument('--run',type=Path,required=True)
    p=jobs.add_parser('backup');p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--archive',type=Path);p.add_argument('--pilot',type=Path)
    p=jobs.add_parser('verify-unpacked');p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest-sha256',required=True)
    a=parser.parse_args(argv)
    if a.job=='smoke' and a.synthetic:result=synthetic(a.output)
    elif a.job=='preflight':
        from training.run import seed_everything
        seed_everything(42)
        protocol,seconds=inputs.prepare(json.loads(a.registry.read_text()),a.cohorts,a.root,a.output,json.loads(a.index_paths.read_text()) if a.index_paths else None)
        p=storage.new(a.output,'preflights');write_json(p/'protocol.json',protocol);write_json(p/'preparation.json',{'seconds':seconds});storage.seal(p)
        result={'preflight':str(p),'protocol':str(p/'protocol.json'),'sha256':protocol['sha256'],'preparation_seconds':seconds}
    elif a.job in ('smoke','pilot','benchmark','resume'):
        if not a.registry or not a.root or not a.protocol:parser.error('Explicit --registry --root --protocol required')
        protocol=json.loads(a.protocol.read_text());mode=a.job
        if mode=='resume':
            if a.restore_manifest_sha256:
                import shutil
                storage.verify(a.run,a.restore_manifest_sha256);storage.verify_run(a.run)
                dest=storage.new(a.output,'runs')
                shutil.copytree(a.run,dest,dirs_exist_ok=True);(dest/'manifest.json').unlink();a.run=dest
            elif (a.run/'manifest.json').exists():raise ValueError('Immutable backup requires --restore-manifest-sha256')
            if a.run.resolve().parent!=(a.output/'runs').resolve():raise ValueError('Resume only owned runs or explicitly restored backup')
            mode=json.loads((a.run/'mode.json').read_text())['mode']
        result={'run':str(execute(protocol,json.loads(a.registry.read_text()),a.root,a.output,mode,run=a.run if a.job=='resume' else None,pilot=a.pilot,approve=a.approve_pilot,max_new_blocks=getattr(a,'max_new_blocks',None),max_session_minutes=getattr(a,'max_session_minutes',None),path_map=json.loads(a.path_map.read_text()) if a.path_map else None))}
        run=Path(result['run']);status=run/'completed.json'
        result.update(json.loads((status if status.exists() else run/'paused.json').read_text()))
    elif a.job=='report':
        from computational_efficiency.report import build
        result={'report':str(build(a.run,a.output))}
    elif a.job=='verify':result={'protocol_sha256':storage.verify_run(a.run)['sha256'],'verified':True}
    elif a.job=='backup':
        sha=storage.backup(a.run,a.output,a.pilot);result={'backup':str(a.output),'manifest_sha256':sha}
        if a.archive:result['archive_sha256']=storage.archive(a.output,a.archive)
    else:
        storage.verify(a.root,a.manifest_sha256);storage.verify_run(a.root);result={'verified':True}
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
