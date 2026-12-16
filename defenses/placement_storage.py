"""Independent 432-cell storage; no changes to protected-transfer schemas."""
import hashlib
import json
import shutil
import uuid
import zipfile
from pathlib import Path
from attacks.patch_io import now
from defenses.patch_artifacts import safe_path
from defenses.transfer_artifacts import tree_inventory
from attacks.matrix_storage import same_file, verify_zip
from training.checkpoint import write_json, atomic_save
from training.storage import check_separate
from training.consistency import file_digest
from attacks.evaluation import code_provenance

SCHEMA='patch-placement-v1'

def create(root,kind,cfg):
    p=Path(root)/kind/uuid.uuid4().hex;p.mkdir(parents=True,exist_ok=False)
    write_json(p/'config.json',{**cfg,'schema':SCHEMA,'kind':kind,'run_id':p.name,'started_utc':now(),'provenance':code_provenance()})
    write_json(p/'status.json',{'state':'running'})
    return p

def seal(p):
    p=Path(p)
    if (p/'manifest.json').exists():raise FileExistsError('Immutable publication')
    write_json(p/'status.json',{'state':'completed','finished_utc':now()})
    write_json(p/'manifest.json',{'schema':SCHEMA,'sha256':tree_inventory(p)})

def verify(p):
    p=Path(p);cfg=json.loads((p/'config.json').read_text());m=json.loads((p/'manifest.json').read_text())
    files=tree_inventory(p);files.pop('manifest.json')
    if cfg['schema']!=SCHEMA or m['schema']!=SCHEMA or files!=m['sha256'] or json.loads((p/'status.json').read_text())['state']!='completed':
        raise ValueError('Corrupt/incomplete placement publication')
    return cfg

def copy(source,dest):
    source,dest=Path(source),Path(dest)
    for name,digest in tree_inventory(source).items():
        target=safe_path(dest,name);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():same_file(target,digest)
        else:atomic_save(target,lambda p:shutil.copyfile(source/name,p))

def backup(source,root):
    source=Path(source);check_separate(source,Path(root));cfg=verify(source)
    dest=Path(root)/cfg['kind']/cfg['run_id']
    if dest.exists() and not (dest/'manifest.json').exists():
        same_file(dest/'config.json',file_digest(source/'config.json'))
        for name in ('status.json','progress.json'):
            if (source/name).exists():atomic_save(dest/name,lambda p:shutil.copyfile(source/name,p))
    copy(source,dest);verify(dest);return dest

def package(session,bundles):
    session=Path(session);entries={}
    for p in bundles:
        p=Path(p);cfg=verify(p)
        for name in tree_inventory(p):entries[f'{cfg["kind"]}/{cfg["run_id"]}/{name}']=p/name
    hashes={n:file_digest(p) for n,p in entries.items()}
    payload=json.dumps({'schema':SCHEMA,'sha256':hashes},sort_keys=True,indent=2).encode()
    hashes['manifest.json']=hashlib.sha256(payload).hexdigest()
    path=session/'results.zip'
    def writer(tmp):
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for name,p in entries.items():z.write(p,name)
            z.writestr('manifest.json',payload)
        verify_zip(tmp,hashes)
    if path.exists():verify_zip(path,hashes)
    else:atomic_save(path,writer)
    return hashes['manifest.json']

def unpacked(root,sha):
    root=Path(root);same_file(root/'manifest.json',sha)
    m=json.loads((root/'manifest.json').read_text());files=tree_inventory(root);files.pop('manifest.json')
    if m['schema']!=SCHEMA or m['sha256']!=files:raise ValueError('Unpacked inventory mismatch')
    return m
