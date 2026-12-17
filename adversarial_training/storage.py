"""Owned generation commits, trusted resume and compact-only evaluation loading."""
import json
from pathlib import Path
import shutil
import uuid
from training.checkpoint import write_json,atomic_save
from training.consistency import file_digest
from training.storage import check_separate
from defenses.transfer_artifacts import tree_inventory
from attacks.matrix_storage import same_file
from attacks.evaluation import code_provenance

SCHEMA='adversarial-training-v1'

def create(root,kind,config):
    root=Path(root).resolve()
    if any((parent/name).exists() for parent in (root,*root.parents) for name in ('manifest.json','run_manifest.json','commit.json','publication.json')):raise ValueError('Output cannot be inside a sealed publication')
    p=root/kind/uuid.uuid4().hex;p.mkdir(parents=True,exist_ok=False)
    write_json(p/'config.json',{'schema':SCHEMA,'kind':kind,'id':p.name,**config,'provenance':code_provenance()})
    return p

def seal(p):
    p=Path(p)
    if (p/'manifest.json').exists():raise FileExistsError('Immutable artifact')
    write_json(p/'manifest.json',{'schema':SCHEMA,'sha256':tree_inventory(p)})

def verify(p):
    p=Path(p);m=json.loads((p/'manifest.json').read_text());files=tree_inventory(p);files.pop('manifest.json')
    if m['schema']!=SCHEMA or m['sha256']!=files:raise ValueError('Artifact checksum/inventory differs')
    return json.loads((p/'config.json').read_text())

def current(run):
    run=Path(run);pointer=json.loads((run/'current.json').read_text());name=pointer['generation']
    if len(name)!=32 or any(c not in '0123456789abcdef' for c in name):raise ValueError('Unsafe generation pointer')
    p=run/'generations'/name;same_file(p/'manifest.json',pointer['sha256']);gc=verify(p)
    rc=json.loads((run/'config.json').read_text())
    if rc['schema']!=SCHEMA or rc['contract']!=gc['contract']:raise ValueError('Run/generation contract differs')
    for key in ('model','group','mode'):
        if key in rc and rc[key]!=rc['contract']['configuration'][key]:raise ValueError('Run identity differs from committed configuration')
    return p

def copy_verified(source,dest):
    source,dest=Path(source),Path(dest)
    for name,sha in tree_inventory(source).items():
        p=dest/name;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():same_file(p,sha)
        else:atomic_save(p,lambda q:shutil.copyfile(source/name,q))

def backup(run,root,prune=False):
    run=Path(run);root=Path(root);check_separate(run,root);gen=current(run)
    dest=root/'runs'/run.name;dest.mkdir(parents=True,exist_ok=True)
    config=run/'config.json'
    if (dest/'config.json').exists():same_file(dest/'config.json',file_digest(config))
    else:atomic_save(dest/'config.json',lambda p:shutil.copyfile(config,p))
    if (run/'research_plan.json').exists():
        for p in (dest/'research_plan.json',root/'research_plan.json'):
            if p.exists():same_file(p,file_digest(run/'research_plan.json'))
            else:atomic_save(p,lambda q:shutil.copyfile(run/'research_plan.json',q))
    if (run/'amp-proof').exists():verify(run/'amp-proof');copy_verified(run/'amp-proof',dest/'amp-proof')
    copy_verified(gen,dest/'generations'/gen.name)
    verify(dest/'generations'/gen.name)
    write_json(dest/'current.json',json.loads((run/'current.json').read_text()))
    current(dest)
    if prune:
        for p in (dest/'generations').iterdir():
            if p.name!=gen.name and (p/'manifest.json').exists():
                old=verify(p)
                if old.get('contract')==json.loads((gen/'config.json').read_text())['contract'] and old['kind']=='generations':shutil.rmtree(p)
    return dest

def restore(source,output):
    source=Path(source);current(source);dest=Path(output)/'runs'/source.name
    if dest.exists():raise FileExistsError('Restore requires empty destination; never overwrites')
    return backup(source,output)

def manifest_publication(root):
    root=Path(root)
    # Exclude only the root inventory, retaining nested manifests.
    files=tree_inventory(root);files.pop('publication.json',None)
    write_json(root/'publication.json',{'schema':SCHEMA,'sha256':files})
    return file_digest(root/'publication.json')

def verify_publication(root,sha):
    root=Path(root);same_file(root/'publication.json',sha)
    m=json.loads((root/'publication.json').read_text());files=tree_inventory(root);files.pop('publication.json')
    if m['schema']!=SCHEMA or m['sha256']!=files:raise ValueError('Published inventory mismatch')
    for p in (root/'runs').glob('*'):current(p)
    return m
