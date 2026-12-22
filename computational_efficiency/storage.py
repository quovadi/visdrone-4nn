"""Atomic block publication, immutable manifests and portable backups."""
import json
from pathlib import Path
import shutil
import tarfile
import uuid
from training.checkpoint import write_json,atomic_save
from training.consistency import file_digest
from defenses.transfer_artifacts import tree_inventory
from training.storage import check_separate

SCHEMA='computational-efficiency-v1'

def seal(path):
    path=Path(path)
    if (path/'manifest.json').exists():raise FileExistsError('Already sealed')
    write_json(path/'manifest.json',{'schema':SCHEMA,'files':tree_inventory(path)})
    verify(path)

def verify(path,expected=None):
    path=Path(path)
    if expected and file_digest(path/'manifest.json')!=expected:raise ValueError('Manifest SHA mismatch')
    m=json.loads((path/'manifest.json').read_text());files=tree_inventory(path);files.pop('manifest.json',None)
    if m['schema']!=SCHEMA or m['files']!=files:raise ValueError('Inventory/checksum mismatch')
    return m

def new(root,kind):
    p=Path(root)/kind/uuid.uuid4().hex;p.mkdir(parents=True,exist_ok=False);return p

def publish_block(run,key,value):
    if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):raise ValueError('Unsafe block key')
    dest=Path(run)/'blocks'/key
    if dest.exists():raise FileExistsError('Block already completed')
    temp=new(Path(run),'partial')
    write_json(temp/'block.json',value);seal(temp)
    dest.parent.mkdir(parents=True,exist_ok=True);temp.rename(dest)
    return dest

def backup(run,output,pilot=None):
    run,output=Path(run),Path(output);check_separate(run,output)
    verify_run(run)
    if output.exists():raise FileExistsError('New backup destination required')
    temp=output.with_name(output.name+'.partial-'+uuid.uuid4().hex)
    shutil.copytree(run,temp)
    if json.loads((run/'mode.json').read_text())['mode']=='benchmark':
        from computational_efficiency.runner import verify_pilot
        bundled=temp/'pilot'
        if not bundled.exists():
            if pilot is None:raise ValueError('Supply --pilot for a portable research snapshot')
            shutil.copytree(pilot,bundled)
        verify_pilot(bundled,verify_run(temp))
    seal(temp);verify(temp);temp.rename(output)
    return file_digest(output/'manifest.json')

def archive(root,dest):
    root,dest=Path(root),Path(dest);check_separate(root,dest)
    verify(root)
    if dest.exists():raise FileExistsError('Archive exists')
    def save(p):
        with tarfile.open(p,'w:gz') as f:f.add(root,arcname='results')
    atomic_save(dest,save)
    return file_digest(dest)

def verify_run(run):
    run=Path(run);protocol=json.loads((run/'protocol.json').read_text())
    from attacks.data import canonical_hash
    from computational_efficiency.measurement import validate_block
    if canonical_hash(protocol['descriptor'])!=protocol['sha256']:raise ValueError('Protocol hash differs')
    if protocol['descriptor'].get('spec',{}).get('version')==2:
        from computational_efficiency.protocol import verify_timing
        verify_timing(protocol['descriptor'])
    for session in (run/'sessions').glob('*'):
        if (session/'manifest.json').exists():verify(session)
        elif (run/'completed.json').exists():raise ValueError('Unsealed session in completed run')
    for p in (run/'blocks').glob('*'):
        verify(p);b=json.loads((p/'block.json').read_text())
        if b['key']!=p.name or b['protocol_sha256']!=protocol['sha256']:raise ValueError('Foreign block')
        validate_block(b,8 if b['mode']=='smoke' else protocol['descriptor']['samples'])
        if 'catalogue' in protocol['descriptor']:
            expected=protocol['descriptor']['catalogue'][b['model']][b['group']]
            if b['checkpoint_sha256']!=expected['identity']['checkpoint_sha256'] or b['parameters']!=expected['parameters'] or b['checkpoint_bytes']!=expected['checkpoint_bytes']:raise ValueError('Block checkpoint identity differs')
    if (run/'completed.json').exists():
        completed=json.loads((run/'completed.json').read_text())
        from computational_efficiency.protocol import schedule,pilot_schedule,combinations
        mode=completed['mode']
        expected=[c['key'] for c in schedule()] if mode=='benchmark' else [c['key'] for c in pilot_schedule()] if mode=='pilot' else [canonical_hash(['smoke',c]) for c in combinations()]
        if completed['required_keys']!=expected:raise ValueError('Missing completed block or altered completion grid')
        for key in completed['required_keys']:
            if not (run/'blocks'/key/'manifest.json').exists():raise ValueError('Missing completed block')
    return protocol
