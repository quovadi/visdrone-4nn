"""Independent immutable patch-defense publications; no historical writes."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import stat
import uuid
import zipfile
from attacks.evaluation import code_provenance
from attacks.patch_io import now
from attacks.matrix_storage import exclusive_lock, same_file, verify_zip
from training.checkpoint import atomic_save, write_json
from training.consistency import file_digest
from training.storage import check_separate

SCHEMA = 'stage5-patch-defense-v1'


def safe_path(root, name):
    root = Path(root).resolve()
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts or '\\' in name:
        raise ValueError('Unsafe artifact path')
    target = (root / relative).resolve()
    if root not in target.parents:
        raise ValueError('Artifact path escapes root')
    return target


def create(output, kind, config):
    run = safe_path(output, f'{kind}/{uuid.uuid4().hex}')
    run.mkdir(parents=True, exist_ok=False)
    provenance = code_provenance()
    provenance['versions'].update({name: importlib.metadata.version(name) for name in ('numpy', 'matplotlib', 'Pillow')})
    write_json(run / 'config.json', {**config, 'schema': SCHEMA, 'kind': kind,
                                    'run_id': run.name, 'started_utc': now(),
                                    'provenance': provenance})
    write_json(run / 'status.json', {'state': 'running'})
    return run


def seal(run):
    """Caller MUST perform semantic validation first; manifest is the commit point."""
    run = Path(run)
    if (run / 'run_manifest.json').exists():
        raise FileExistsError('Refusing to rewrite a sealed artifact')
    write_json(run / 'status.json', {'state': 'completed', 'finished_utc': now()})
    cfg = json.loads((run / 'config.json').read_text())
    files = {p.relative_to(run).as_posix(): file_digest(p) for p in sorted(run.rglob('*'))
             if p.is_file() and p.name != 'run_manifest.json'}
    write_json(run / 'run_manifest.json', {'schema': SCHEMA, 'kind': cfg['kind'],
                                          'run_id': cfg['run_id'], 'sha256': files})


def verify_bundle(run, kind=None):
    run = Path(run)
    manifest = json.loads((run / 'run_manifest.json').read_text())
    cfg = json.loads((run / 'config.json').read_text())
    if (cfg['schema'] != SCHEMA or manifest['schema'] != SCHEMA
            or cfg['kind'] not in ('evaluations', 'screenings', 'reports')
            or manifest['kind'] != cfg['kind'] or kind is not None and cfg['kind'] != kind
            or cfg['run_id'] != manifest['run_id'] or len(cfg['run_id']) != 32
            or any(c not in '0123456789abcdef' for c in cfg['run_id'])
            or json.loads((run / 'status.json').read_text())['state'] != 'completed'):
        raise ValueError('Incomplete or foreign patch-defense artifact')
    required = {'config.json', 'status.json'}
    required |= {'evaluations': {'predictions.csv', 'subset.json', 'baseline.json', 'metrics.json',
                                 'per_class.json', 'timing.json'},
                 'screenings': {'inventory.json'},
                 'reports': {'summary.csv', 'predictions.csv', 'per_class.csv', 'bootstrap.json',
                             'paired_contrasts.csv', 'ranking.csv', 'README.md',
                             'effectiveness.png', 'effectiveness.pdf', 'pareto.png', 'pareto.pdf'}}[cfg['kind']]
    if not required <= manifest['sha256'].keys():
        raise ValueError('Publication lacks required files')
    actual = {p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file() and p.name != 'run_manifest.json'}
    if actual != set(manifest['sha256']):
        raise ValueError('Publication file inventory differs')
    for name, digest in manifest['sha256'].items():
        same_file(safe_path(run, name), digest)
    return cfg


def backup_bundle(source, root):
    source, root = Path(source), Path(root)
    cfg = verify_bundle(source)
    check_separate(source, root)
    target = safe_path(root, f'{cfg["kind"]}/{cfg["run_id"]}')
    identity = {'source_manifest_sha256': file_digest(source / 'run_manifest.json')}
    with exclusive_lock(root / '.backup.lock'):
        claim = root / f'.{cfg["kind"]}-{cfg["run_id"]}.json'
        if target.exists() and not claim.exists():
            verify_bundle(target)
            same_file(target / 'run_manifest.json', identity['source_manifest_sha256'])
            return target
        if claim.exists():
            if json.loads(claim.read_text()) != identity:
                raise ValueError('Foreign backup ownership')
        else:
            write_json(claim, identity)
        target.mkdir(parents=True, exist_ok=True)
        files = json.loads((source / 'run_manifest.json').read_text())['sha256']
        for name, digest in {**files, 'run_manifest.json': identity['source_manifest_sha256']}.items():
            path = safe_path(target, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                same_file(path, digest)
            else:
                atomic_save(path, lambda p: shutil.copyfile(source / name, p))
                same_file(path, digest)
        verify_bundle(target)
    return target


def extract_archive(archive, expected_sha, cache):
    """Explicit pinned archive only; never searches for or alters an old run."""
    archive, cache = Path(archive), Path(cache)
    same_file(archive, expected_sha)
    target = cache / expected_sha
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        if len(set(names)) != len(names) or not names or sum(i.file_size for i in source.infolist()) > 4 * 1024**3:
            raise ValueError('Duplicate/empty/oversized archive')
        for item in source.infolist():
            safe_path(target, item.filename)
            if item.is_dir() or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError('Only regular archive files are supported')
        expected = {}
        for name in names:
            digest = hashlib.sha256()
            with source.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            expected[name] = digest.hexdigest()
        if target.exists():
            for name, digest in expected.items():
                same_file(safe_path(target, name), digest)
            return target
        temporary = cache / (expected_sha + '.' + uuid.uuid4().hex + '.partial')
        temporary.mkdir(parents=True, exist_ok=False)
        # Failed extraction is retained as a unique diagnostic partial directory.
        for name in names:
            path = safe_path(temporary, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.open(name) as stream, path.open('xb') as output:
                shutil.copyfileobj(stream, output)
            same_file(path, expected[name])
        temporary.rename(target)
    return target


def package(path, bundles):
    entries = {}
    counts = {'evaluations': 0, 'screenings': 0, 'reports': 0}
    for run in bundles:
        run = Path(run)
        cfg = verify_bundle(run)
        counts[cfg['kind']] += 1
        manifest = json.loads((run / 'run_manifest.json').read_text())
        for name in [*manifest['sha256'], 'run_manifest.json']:
            key = f'{cfg["kind"]}/{cfg["run_id"]}/{name}'
            if key in entries:
                raise ValueError('Duplicate archive entry')
            entries[key] = run / name
    if counts != {'evaluations': 180, 'screenings': 1, 'reports': 1}:
        raise ValueError('Final archive requires 180 evaluations, one screening and one report')
    expected = {name: file_digest(p) for name, p in entries.items()}
    readme = (b'Stage 5 non-adaptive patch preprocessing screening\n'
              b'180 evaluations; see screenings/*/config.json for protocol and reports/*/README.md for statistics.\n'
              b'Verify manifest.json SHA entries and every bundle manifest; no source images or weights are included.\n')
    expected['README.md'] = hashlib.sha256(readme).hexdigest()
    manifest = json.dumps({'schema': SCHEMA, 'state': 'completed', 'cells': 180,
                           'sha256': expected}, sort_keys=True, indent=2).encode()
    expected['manifest.json'] = hashlib.sha256(manifest).hexdigest()
    path = Path(path)
    if path.exists():
        verify_zip(path, expected)
        return expected
    def writer(temporary):
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as out:
            for name, source in entries.items():
                out.write(source, name)
            out.writestr('README.md', readme)
            out.writestr('manifest.json', manifest)
        verify_zip(temporary, expected)
    atomic_save(path, writer)
    return expected
