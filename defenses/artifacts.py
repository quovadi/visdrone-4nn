"""Versioned Stage 6 bundles; reuse atomic writes and published SHA primitives."""
import importlib.metadata
import re
import json
from pathlib import Path
import shutil
import uuid
from attacks.patch_io import now, write_csv
from attacks.evaluation import code_provenance
from training.checkpoint import write_json, atomic_save
from training.consistency import file_digest
from training.storage import check_separate

SCHEMA = 'visdrone-defense-v1'
REQUIRED = {'validation-cohorts': {'subset.json'}, 'square-comparisons': {'comparison.csv','agreement.json'}, 'generated-examples': {'subset.json','shards.json','attack.json','performance.json','diagnostics.jsonl'},
    'screenings': {'inventory.json','summary.json'}, 'cohorts': {'subset.json'}, 'examples': {'subset.json','examples.pt','attack.json'},
    'evaluations': {'defense.json','subset.json','predictions.csv','metrics.json',
                    'per_class_metrics.csv','performance.json'}}


def current_provenance():
    provenance = code_provenance()
    provenance['versions'].update({name:importlib.metadata.version(name) for name in ('numpy','Pillow')})
    provenance['defense_source_sha256'] = {p.name:file_digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    return provenance


def create(output, kind, config):
    output = Path(output).resolve()
    for parent in (output,*output.parents):
        if (parent/'run_manifest.json').exists() or (parent/'commit.json').exists():
            raise ValueError('Cannot write inside a published experiment')
    run = output/'stage6'/kind/uuid.uuid4().hex
    run.mkdir(parents=True,exist_ok=False)
    provenance = current_provenance()
    write_json(run/'config.json',{**config,'schema':SCHEMA,'kind':kind,'run_id':run.name,
                                 'started_utc':now(),'provenance':provenance})
    write_json(run/'status.json',{'state':'running'})
    return run


def complete(run, *, validated_files=None):
    if (run/'run_manifest.json').exists():
        raise FileExistsError('Completed artifact is immutable')
    if validated_files is not None and json.loads((run/'status.json').read_text())['state']!='running':
        raise ValueError('Validated publication requires running status')
    files={p.relative_to(run).as_posix():file_digest(p) for p in sorted(run.rglob('*')) if p.is_file()}
    if validated_files is not None and {k:v for k,v in files.items() if k!='status.json'} != {k:v for k,v in validated_files.items() if k!='status.json'}:
        raise ValueError('Artifact changed after final semantic verification')
    write_json(run/'status.json',{'state':'completed','completed_utc':now()})
    files['status.json']=file_digest(run/'status.json')
    write_json(run/'run_manifest.json',{'schema':SCHEMA,'sha256':files})


def verify(run, kind=None, research=False):
    run = Path(run)
    cfg = json.loads((run/'config.json').read_text())
    manifest = json.loads((run/'run_manifest.json').read_text())
    if (not re.fullmatch(r'[0-9a-f]{32}',cfg['run_id'])
            or type(cfg.get('synthetic')) is not bool or cfg['schema'] != SCHEMA or manifest['schema'] != SCHEMA or cfg['kind'] not in REQUIRED
            or kind is not None and cfg['kind'] != kind
            or research and cfg.get('synthetic',False)
            or json.loads((run/'status.json').read_text())['state'] != 'completed'):
        raise ValueError('Incomplete, synthetic research or foreign Stage 6 artifact')
    needed = REQUIRED[cfg['kind']] | {'config.json','status.json'}
    if cfg.get('metrics_version',1)>=2 and cfg.get('mode')=='fixed-example':
        needed |= {'perturbation_verification.json'}
    if not needed <= manifest['sha256'].keys():
        raise ValueError('Missing required artifacts')
    for name, digest in manifest['sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or file_digest(run/name) != digest:
            raise ValueError('Artifact checksum mismatch')
    return cfg


def backup(run, output):
    cfg = verify(run)
    check_separate(run,output)
    dest = Path(output)/'stage6'/cfg['kind']/cfg['run_id']
    dest.mkdir(parents=True,exist_ok=False)
    manifest = json.loads((Path(run)/'run_manifest.json').read_text())
    for name, digest in manifest['sha256'].items():
        (dest/name).parent.mkdir(parents=True,exist_ok=True)
        atomic_save(dest/name,lambda p:shutil.copyfile(Path(run)/name,p))
        if file_digest(dest/name) != digest:
            raise ValueError('Backup checksum mismatch')
    atomic_save(dest/'run_manifest.json',lambda p:shutil.copyfile(Path(run)/'run_manifest.json',p))
    verify(dest)
    return dest
