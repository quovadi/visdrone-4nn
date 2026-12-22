"""Immutable research grid and reproducible block order."""
import random
from defenses.preprocessing import GRID
from attacks.data import canonical_hash

MODELS=('convnext_nano','tinyvit','convnext_base','vit_base')
GROUPS=('baseline-v1','clean-ft-v1','adversarial-ft-v1')
SPEC={'version':2,'samples':256,'parent_samples':1024,'parent_images':349,'warmup':50,'repetitions':3,
      'batch_sizes':[1,4],'precisions':['fp32','fp16'],'seed':42,
      'timing':'perf_counter+CUDA synchronize; separate defense,classifier,combined,continuous',
      'input':'FP32 GPU RGB; defense FP32; autocast only PixelModel',
      'cache':'host RGB only; no cached defense outputs','tf32':False,'deterministic':True}

def timing_cohort(objects):
    """Sample parent row positions uniformly, then restore their frozen order."""
    if len(objects) != SPEC['parent_samples'] or len({o['sample_id'] for o in objects}) != len(objects):
        raise ValueError('Expected 1024 unique evaluation objects')
    positions = sorted(random.Random(SPEC['seed']).sample(range(len(objects)), SPEC['samples']))
    selected = [objects[i] for i in positions]
    return {
        'seed': SPEC['seed'], 'parent_sha256': canonical_hash(objects),
        'positions': positions, 'sample_ids': [o['sample_id'] for o in selected],
        'sha256': canonical_hash(selected), 'size': len(selected),
        'class_counts': {str(i): sum(o['label'] == i for o in selected) for i in range(10)},
        'source_images': len({o['image'] for o in selected}),
    }


def verify_timing(descriptor):
    from adversarial_training.cohorts import EVAL_SHA
    if (descriptor['spec'] != SPEC or descriptor['samples'] != SPEC['samples']
            or descriptor['cohort_sha256'] != EVAL_SHA
            or canonical_hash(descriptor['objects']) != EVAL_SHA
            or descriptor['timing_cohort'] != timing_cohort(descriptor['objects'])):
        raise ValueError('Research protocol/timing cohort differs')


def methods(model):
    return [{'model':model,'group':g,'defense':None,'diagnostic':False} for g in GROUPS]+[
        {'model':model,'group':'baseline-v1','defense':i,'diagnostic':i==0} for i in range(len(GRID))]

def combinations():
    return [{**m,'batch_size':b,'precision':p} for a in MODELS for m in methods(a)
            for b in SPEC['batch_sizes'] for p in SPEC['precisions']]

def schedule():
    rows=[]
    for a in MODELS:
        for rep in range(3):
            cells=[c for c in combinations() if c['model']==a]
            random.Random(int(canonical_hash([42,a,rep])[:15],16)).shuffle(cells)
            # Paired baseline controls bracket each balanced randomized block.
            controls=[{**methods(a)[0],'batch_size':b,'precision':p} for b in (1,4) for p in ('fp32','fp16')]
            for position,cell in [('before',c) for c in controls]+[('main',c) for c in cells]+[('after',c) for c in controls]:
                row={**cell,'repetition':rep,'position':position}
                row['key']=canonical_hash(row);rows.append(row)
    return rows

def pilot_schedule():
    return [r for r in schedule() if r['repetition']==0 and r['position']=='main'
            and r['defense'] in (None,0,4,6,10,14)]
