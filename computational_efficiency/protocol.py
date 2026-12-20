"""Immutable research grid and reproducible block order."""
import random
from defenses.preprocessing import GRID
from attacks.data import canonical_hash

MODELS=('convnext_nano','tinyvit','convnext_base','vit_base')
GROUPS=('baseline-v1','clean-ft-v1','adversarial-ft-v1')
SPEC={'version':1,'samples':1024,'images':349,'warmup':100,'repetitions':3,
      'batch_sizes':[1,4],'precisions':['fp32','fp16'],'seed':42,
      'timing':'perf_counter+CUDA synchronize; separate defense,classifier,combined,continuous',
      'input':'FP32 GPU RGB; defense FP32; autocast only PixelModel',
      'cache':'host RGB only; no cached defense outputs','tf32':False,'deterministic':True}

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
    return [r for r in schedule() if r['model'] in ('convnext_nano','vit_base') and r['repetition']==0
            and r['position']=='main' and r['group']=='baseline-v1' and r['defense'] in (None,6,14)]
