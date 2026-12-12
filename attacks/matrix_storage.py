"""Owned progress, idempotent verified backups and offline archive packaging."""
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path
import shutil
import zipfile
from training.checkpoint import atomic_save, write_json
from training.consistency import file_digest
from training.storage import check_separate
from attacks.patch_io import verify


@contextmanager
def exclusive_lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('Another matrix writer holds the lock') from error
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def same_file(path,digest):
    if not Path(path).is_file() or file_digest(Path(path))!=digest:
        raise ValueError(f'Checksum mismatch: {path}')


def verified_backup(source,root):
    """Repair ONLY owned missing files; never replace any existing file blindly."""
    source,root=Path(source),Path(root)
    cfg=verify(source);check_separate(source,root)
    destination=root/cfg['kind']/cfg['run_id']
    identity={'kind':cfg['kind'],'run_id':cfg['run_id'],'manifest_sha256':file_digest(source/'run_manifest.json')}
    with exclusive_lock(root/'.matrix-backup.lock'):
        claim=root/f'.matrix-backup-{cfg["kind"]}-{cfg["run_id"]}.json'
        if destination.exists() and not claim.exists():
            verify(destination)
            same_file(destination/'run_manifest.json',identity['manifest_sha256'])
            return destination  # Existing verified legacy backup, no writes.
        if claim.exists():
            if json.loads(claim.read_text())!=identity:raise ValueError('Backup belongs to another publication')
        else:write_json(claim,identity)
        destination.mkdir(parents=True,exist_ok=True)
        files=json.loads((source/'run_manifest.json').read_text())['sha256']
        for name,digest in files.items():
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():same_file(target,digest)
            else:
                atomic_save(target,lambda p:shutil.copyfile(source/name,p))
                same_file(target,digest)
        manifest=destination/'run_manifest.json'
        if manifest.exists():same_file(manifest,identity['manifest_sha256'])
        else:atomic_save(manifest,lambda p:shutil.copyfile(source/'run_manifest.json',p))
        verify(destination);same_file(manifest,identity['manifest_sha256'])
    return destination


def export_manifest(run):
    run=Path(run)
    files={p.relative_to(run).as_posix():file_digest(p) for p in sorted(run.rglob('*'))
           if p.is_file() and p.name!='export_manifest.json'}
    write_json(run/'export_manifest.json',{'schema':'stage5-matrix-export-v1','sha256':files})


def verify_export(run):
    run=Path(run);manifest=json.loads((run/'export_manifest.json').read_text())
    if manifest['schema']!='stage5-matrix-export-v1':raise ValueError('Foreign matrix export')
    required={'predictions.csv','per_class.csv','comparison.csv','matrix.json'}
    if not required<=manifest['sha256'].keys():raise ValueError('Incomplete matrix export')
    for name,digest in manifest['sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe export path')
        same_file(run/name,digest)
    matrix=json.loads((run/'matrix.json').read_text())
    from attacks.adversarial_patch import MODELS,AREAS
    expected={(source,target,area) for source in MODELS for target in MODELS for area in AREAS}
    if (matrix.get('schema')!='stage5-patch-transfer-matrix-v1' or matrix.get('state')!='completed'
            or matrix.get('cells')!=48 or matrix.get('predictions')!=49152 or matrix.get('class_rows')!=480
            or matrix.get('models')!=list(MODELS) or set(matrix.get('coverage',{}))!={str(a) for a in AREAS}
            or any(len(m)!=4 or any(len(row)!=4 or any(v is not True for v in row) for row in m) for m in matrix['coverage'].values())):
        raise ValueError('Incomplete matrix export coverage')
    counts={k:0 for k in expected}
    with (run/'predictions.csv').open() as stream:
        for row in csv.DictReader(stream):
            key=(row['source_model'],row['target_model'],float(row['area_fraction']))
            if key not in counts:raise ValueError('Unexpected consolidated prediction cell')
            counts[key]+=1
    if any(n!=1024 for n in counts.values()):raise ValueError('Consolidated prediction coverage mismatch')
    with (run/'comparison.csv').open() as stream:rows=list(csv.DictReader(stream))
    if len(rows)!=48 or {(r['source_model'],r['target_model'],float(r['area_fraction'])) for r in rows}!=expected:
        raise ValueError('Consolidated comparison coverage mismatch')
    with (run/'per_class.csv').open() as stream:rows=list(csv.DictReader(stream))
    if len(rows)!=480 or {(r['source_model'],r['target_model'],float(r['area_fraction']),int(r['label'])) for r in rows}!={(*k,label) for k in expected for label in range(10)}:
        raise ValueError('Consolidated class coverage mismatch')
    return manifest


def backup_export(source,destination):
    source,destination=Path(source),Path(destination)
    manifest=verify_export(source)
    destination.mkdir(parents=True,exist_ok=True)
    for name,digest in {**manifest['sha256'],'export_manifest.json':file_digest(source/'export_manifest.json')}.items():
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():same_file(target,digest)
        else:
            atomic_save(target,lambda p:shutil.copyfile(source/name,p))
            same_file(target,digest)
    verify_export(destination)


def package_results(path,bundles,export,ledger_files):
    """Allowlist only result publications and matrix files, never datasets/weights."""
    path=Path(path);entries={}
    for bundle in bundles:
        bundle=Path(bundle);cfg=verify(bundle)
        manifest=json.loads((bundle/'run_manifest.json').read_text())['sha256']
        for name in [*manifest,'run_manifest.json']:
            entries[f'{cfg["kind"]}/{cfg["run_id"]}/{name}']=bundle/name
    export=Path(export);manifest=verify_export(export)
    for name in [*manifest['sha256'],'export_manifest.json']:entries['matrix_export/'+name]=export/name
    entries.update({f'matrix/{Path(p).name}':Path(p) for p in ledger_files})
    expected={name:file_digest(p) for name,p in entries.items()}
    if path.exists():
        verify_zip(path,expected)
        return expected
    def writer(temporary):
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for name,p in entries.items():archive.write(p,name)
        verify_zip(temporary,expected)
    atomic_save(path,writer)
    return expected


def verify_zip(path,expected):
    import hashlib
    with zipfile.ZipFile(path) as archive:
        if len(archive.namelist())!=len(set(archive.namelist())) or set(archive.namelist())!=set(expected):raise ValueError('Archive coverage mismatch')
        if archive.testzip() is not None:raise ValueError('Archive CRC failure')
        for name,digest in expected.items():
            state=hashlib.sha256()
            with archive.open(name) as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):state.update(block)
            if state.hexdigest()!=digest:raise ValueError('Archive SHA mismatch')
