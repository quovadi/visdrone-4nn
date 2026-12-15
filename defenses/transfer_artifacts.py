"""Protected-transfer publications, including nested immutable historical bundles."""
import hashlib
import json
from pathlib import Path
import shutil
import uuid
import zipfile
from attacks.data import canonical_hash
from attacks.evaluation import code_provenance
from attacks.patch_io import now
from attacks.matrix_storage import exclusive_lock, same_file, verify_zip
from defenses.patch_artifacts import safe_path, extract_archive
from training.checkpoint import write_json, atomic_save
from training.consistency import file_digest
from training.storage import check_separate

SCHEMA = 'protected-patch-transfer-v1'
REQUIRED = {
    'identity-parities': {'diagonals.json','references.json','predictions.csv','summary.json','mismatches.json','models.json',
                          'predictions.partial.csv','diagnostic_prefix.json'},
    'cache-parities': {'predictions.csv', 'subset.json', 'summary.json', 'mismatches.json', 'models.json',
                       'predictions.partial.csv', 'diagnostic_prefix.json'},
    'smokes': {'diagnostics.json'},
    'cells': {'predictions.csv', 'baseline.json', 'subset.json', 'metrics.json', 'per_class.json', 'timing.json'},
    'clean-caches': {'predictions.json'},
    'matrices': {'inventory.json', 'cache_inventory.json'},
    'reports': {'summary.csv', 'predictions.csv', 'per_class.csv', 'aggregates.csv', 'bootstrap.json',
                'contrasts.csv', 'architecture_effects.csv', 'ranking.csv', 'reuse.csv', 'README.md',
                'plot_inventory.json'},
}


def tree_inventory(root):
    """All regular files, no exclusions; symlinks and aliased/unsafe paths fail."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Missing unpacked artifact root: {root}')
    records = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlink in published file tree')
        if path.is_file():
            name = path.relative_to(root).as_posix()
            safe_path(root, name)
            records[name] = file_digest(path)
        elif not path.is_dir():
            raise ValueError('Non-regular artifact file')
    return records


def tree_digest(records):
    # This serialization is explicitly pinned by the independently supplied digest.
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=True).encode('utf-8')).hexdigest()


def verify_tree(root, expected_sha, count=None):
    records = tree_inventory(root)
    if (count is not None and len(records) != count) or tree_digest(records) != expected_sha:
        raise ValueError('Original file inventory/tree SHA-256 mismatch')
    return records


def create(output, kind, config):
    if kind not in (*REQUIRED, 'sessions'):
        raise ValueError('Unknown protected transfer kind')
    run = safe_path(output, f'{kind}/{uuid.uuid4().hex}')
    run.mkdir(parents=True, exist_ok=False)
    write_json(run/'config.json', {**config, 'schema': SCHEMA, 'kind': kind, 'run_id': run.name,
                                   'started_utc': now(), 'provenance': code_provenance()})
    write_json(run/'status.json', {'state': 'running'})
    return run


def files_in(run):
    return {name: digest for name, digest in tree_inventory(run).items() if name != 'run_manifest.json'}


def seal(run):
    """Call semantic validator first. Never omit NESTED historical manifests."""
    run = Path(run)
    if (run/'run_manifest.json').exists():
        raise FileExistsError('Refusing to overwrite a publication')
    cfg = json.loads((run/'config.json').read_text())
    if not REQUIRED[cfg['kind']] <= set(files_in(run)):
        raise ValueError('Incomplete protected publication')
    write_json(run/'status.json', {'state': 'completed', 'finished_utc': now()})
    write_json(run/'run_manifest.json', {'schema': SCHEMA, 'run_id': cfg['run_id'],
                                        'kind': cfg['kind'], 'sha256': files_in(run)})


def verify(run, kind=None):
    run = Path(run)
    cfg = json.loads((run/'config.json').read_text())
    manifest = json.loads((run/'run_manifest.json').read_text())
    if (cfg['schema'] != SCHEMA or manifest['schema'] != SCHEMA or cfg['kind'] not in REQUIRED
            or kind is not None and cfg['kind'] != kind or manifest['kind'] != cfg['kind']
            or manifest['run_id'] != cfg['run_id'] or len(cfg['run_id']) != 32
            or any(c not in '0123456789abcdef' for c in cfg['run_id'])
            or json.loads((run/'status.json').read_text())['state'] != 'completed'
            or not REQUIRED[cfg['kind']] | {'config.json', 'status.json'} <= manifest['sha256'].keys()
            or files_in(run) != manifest['sha256']):
        raise ValueError(f'Incomplete/foreign/corrupt protected publication: {run}')
    return cfg


def copy_publication(source, destination, manifest_name='run_manifest.json'):
    """Verbatim historical files; existing mismatched bytes are never replaced."""
    source, destination = Path(source), Path(destination)
    manifest = json.loads((source/manifest_name).read_text())
    for name in [*manifest['sha256'], manifest_name]:
        src, dst = safe_path(source, name), safe_path(destination, name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        digest = file_digest(src)
        if dst.exists():
            same_file(dst, digest)
        else:
            atomic_save(dst, lambda p: shutil.copyfile(src, p))
            same_file(dst, digest)


def backup_bundle(source, root):
    source, root = Path(source), Path(root)
    cfg = verify(source)
    check_separate(source, root)
    target = safe_path(root, f'{cfg["kind"]}/{cfg["run_id"]}')
    identity = {'manifest_sha256': file_digest(source/'run_manifest.json')}
    with exclusive_lock(root/'.protected-backup.lock'):
        claim = root/f'.{cfg["kind"]}-{cfg["run_id"]}.json'
        if target.exists() and not claim.exists():
            verify(target)
            same_file(target/'run_manifest.json', identity['manifest_sha256'])
            return target
        if claim.exists():
            if json.loads(claim.read_text()) != identity:
                raise ValueError('Foreign partial backup')
        else:
            write_json(claim, identity)
        copy_publication(source, target)
        verify(target)
    return target


def package(path, bundles):
    entries, counts = {}, {k: 0 for k in ('cells','clean-caches','matrices','reports')}
    for run in map(Path, bundles):
        cfg = verify(run)
        counts[cfg['kind']] += 1
        for name in [*files_in(run), 'run_manifest.json']:
            if Path(name).suffix not in ('.json','.csv','.png','.pdf','.md') or 'images' in Path(name).parts:
                raise ValueError('Weights/source pixel files are not allowed in result archives')
            key = f'{cfg["kind"]}/{cfg["run_id"]}/{name}'
            if key in entries:
                raise ValueError('Duplicate ZIP entry')
            entries[key] = run/name
    if counts != {'cells': 240, 'clean-caches': 16, 'matrices': 1, 'reports': 1}:
        raise ValueError('Cannot package an incomplete protected matrix')
    expected = {name: file_digest(p) for name, p in entries.items()}
    payload = json.dumps({'schema': SCHEMA, 'cells': 240, 'reused': 96, 'new': 144,
                          'sha256': expected}, sort_keys=True, indent=2).encode()
    expected['manifest.json'] = hashlib.sha256(payload).hexdigest()
    path = Path(path)
    if path.exists():
        verify_zip(path, expected)
        return expected
    def writer(temporary):
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as out:
            for name, source in entries.items():
                out.write(source, name)
            out.writestr('manifest.json', payload)
        verify_zip(temporary, expected)
    atomic_save(path, writer)
    return expected


def verify_unpacked(root, expected_manifest_sha):
    """Explicit root + externally retained trust anchor, no directory searches."""
    root = Path(root)
    same_file(root/'manifest.json', expected_manifest_sha)
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest.get('schema') != SCHEMA or manifest.get('cells') != 240:
        raise ValueError('Foreign unpacked dataset')
    actual = tree_inventory(root)
    actual.pop('manifest.json')
    if actual != manifest['sha256']:
        raise ValueError('Unpacked publication inventory/hash mismatch')
    return manifest
