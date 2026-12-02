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
    metrics = summarize(rows,cfg['mode'],cfg['attack'])
    if metrics != json.loads((run/'metrics.json').read_text()):
        raise ValueError('Stored metrics differ from predictions')
    with (run/'per_class_metrics.csv').open() as f:
        stored=list(csv.DictReader(f))
    if stored != [{k:str(v) for k,v in r.items()} for r in per_class(metrics)]:
        raise ValueError('Per-class metrics mismatch')
    performance=json.loads((run/'performance.json').read_text())
    if performance['classifier_state_before']!=performance['classifier_state_after']:
        raise ValueError('Classifier state integrity failure')
    return cfg,rows,metrics
