"""Strict completed-result reader: manifest, identities and recomputed metrics."""
import csv
import json
from pathlib import Path
from attacks.data import canonical_hash
from defenses.artifacts import verify
from defenses.preprocessing import Defense
from defenses.metrics import summarize, per_class


def read_results(run, research=True):
    run = Path(run)
    cfg = verify(run,'evaluations',research)
    record = json.loads((run/'defense.json').read_text())
    Defense(**{k:record[k] for k in ('name','kernel_size','sigma','bits','quality')})
    if cfg['defense'] != record or cfg['mode'] not in ('clean','fixed-example') or cfg['precision']!='fp32':
        raise ValueError('Invalid defense/mode configuration')
    subset = json.loads((run/'subset.json').read_text())
    objects = subset['objects']
    if (canonical_hash(objects)!=subset['subset_sha256'] or subset['subset_sha256']!=cfg['subset_sha256']
            or subset['index_sha256']!=cfg['index_sha256'] or len(objects)!=subset['size']
            or len({o['sample_id'] for o in objects})!=len(objects)):
        raise ValueError('Invalid cohort identity')
    with (run/'predictions.csv').open() as f:
        rows = list(csv.DictReader(f))
    version = cfg.get('metrics_version',1)
    if version not in (1,2):
        raise ValueError('Unknown metrics version')
    if cfg.get('prediction_layout') == 'chunks-v1':
        size = cfg['batch_size']
        if type(size) is not int or size<1:
            raise ValueError('Invalid batch size')
        count = (len(objects)+size-1)//size
        expected_chunks = [f'predictions/batch-{i:07d}.csv' for i in range(count)]
        manifest = json.loads((run/'run_manifest.json').read_text())['sha256']
        if sorted(k for k in manifest if k.startswith('predictions/')) != expected_chunks or sorted(p.relative_to(run).as_posix() for p in (run/'predictions').glob('*.csv')) != expected_chunks:
            raise ValueError('Missing or unordered prediction chunks')
        for i,name in enumerate(expected_chunks):
            with (run/name).open() as stream:
                chunk = list(csv.DictReader(stream))
            if chunk != rows[i*size:(i+1)*size]:
                raise ValueError('Prediction chunks differ from final predictions')
    elif cfg.get('prediction_layout') is not None or version>=2:
        raise ValueError('Invalid prediction layout')
    names = ['baseline_clean','defended_clean'] + (['baseline_fixed','defended_fixed'] if cfg['mode']=='fixed-example' else [])
    expected = {'sample_id','index_row','image','box','line','true_class','width','height','area',*names}
    if len(rows)!=len(objects) or not rows or set(rows[0])!=expected:
        raise ValueError('Incomplete predictions or invalid columns')
    for r,o in zip(rows,objects):
        for k in ('index_row','line','true_class','width','height','area',*names):
            r[k] = int(r[k])
        if (r['sample_id']!=o['sample_id'] or r['image']!=o['image'] or r['index_row']!=o['index_row']
                or r['line']!=o['line'] or r['true_class']!=o['label'] or json.loads(r['box'])!=o['box']):
            raise ValueError('Prediction object identity mismatch')
        x1,y1,x2,y2=o['box']
        if (r['width'],r['height'],r['area'])!=(x2-x1,y2-y1,(x2-x1)*(y2-y1)):
            raise ValueError('Box size metadata mismatch')
    metrics = summarize(rows,cfg['mode'],cfg['attack'],version=version)
    if version>=2 and cfg['mode']=='fixed-example':
        diagnostic = cfg['attack']['verification'] if cfg['attack'] else {'status':'arbitrary_fixed_transformation'}
        if json.loads((run/'perturbation_verification.json').read_text()) != diagnostic:
            raise ValueError('Perturbation verification mismatch')
        if diagnostic['status']=='verified_linf_constraints':
            import math
            attack = cfg['attack']
            from attacks.evaluation import PROTOCOL_EPSILONS
            distances = diagnostic['linf_per_example']
            if (attack.get('norm')!='linf' or attack.get('epsilon') not in PROTOCOL_EPSILONS
                    or not attack.get('name') or not attack.get('producer_provenance')
                    or len(distances)!=len(objects) or any(not math.isfinite(v) or not 0<=v<=attack['epsilon']+1e-6 for v in distances)):
                raise ValueError('Invalid verified perturbation diagnostics')
    if metrics != json.loads((run/'metrics.json').read_text()):
        raise ValueError('Stored metrics differ from predictions')
    with (run/'per_class_metrics.csv').open() as f:
        stored=list(csv.DictReader(f))
    if stored != [{k:str(v) for k,v in r.items()} for r in per_class(metrics)]:
        raise ValueError('Per-class metrics mismatch')
    performance=json.loads((run/'performance.json').read_text())
    if performance['classifier_state_before']!=performance['classifier_state_after']:
        raise ValueError('Classifier state integrity failure')
    if version==1 and cfg['mode']=='fixed-example':
        cfg = {**cfg,'legacy_metric_interpretation':'Historical ASR; perturbation constraints unverified'}
    return cfg,rows,metrics
