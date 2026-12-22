"""Explicit locations, original loaders and checksum-bound historical parity."""
import json
from pathlib import Path
import tempfile
import shutil
import gc
import time
import torch
from attacks.patch_cli import classifier
from attacks.data import canonical_hash,dataset
from attacks.preprocessing import rgb_transform
from adversarial_training import cohorts,storage as stage7
from adversarial_training.training import load_finetuned
from adversarial_training.evaluation import records,metrics
from training.checkpoint import write_json
from training.consistency import file_digest
from training.storage import check_separate
from defenses.transfer_parity import runtime_record
from defenses.preprocessing import GRID
from computational_efficiency.protocol import MODELS,GROUPS,SPEC,timing_cohort


def relocated_cohorts(path,index_paths):
    """Verify original inventory, then ephemeral explicit path-only view for old verifier."""
    path=Path(path);cfg=stage7.verify(path)
    if not index_paths:return cohorts.verify(path,research=True)
    if set(index_paths)!={'train','validation'}:raise ValueError('Explicit train/validation mapping required')
    for name,p in index_paths.items():
        if Path(p).name!=name+'.json' or file_digest(Path(p))!=cfg['index_sha'][name]:raise ValueError('Relocated frozen index mismatch')
    with tempfile.TemporaryDirectory() as temp:
        view=Path(temp)/'cohort';shutil.copytree(path,view);(view/'manifest.json').unlink()
        for name,p in index_paths.items():cfg[name+'_index']=str(Path(p).resolve())
        write_json(view/'config.json',cfg);stage7.seal(view)
        return cohorts.verify(view,research=True)

def load(registry,model,group,device='cpu'):
    entry=registry[model]
    if group=='baseline-v1':
        m,cfg,info=classifier(**entry['baseline'],device=device)
        if info['model']!=model or info['variant']!='baseline-v1':raise ValueError('Baseline alias mismatch')
    else:
        m,cfg,info=load_finetuned(entry[group],device,which='best')
        if info['model']!=model or info['group']!=group:raise ValueError('Fine-tuned alias mismatch')
    m.float().eval()
    return m,cfg,info

def historical_stage7(path,objects,info):
    path=Path(path);cfg=stage7.verify(path);identity=cfg['identity']
    if cfg['square'] or cfg['cohort_sha256']!=canonical_hash(objects) or identity['checkpoint_sha256']!=info['checkpoint_sha256'] or identity['model']!=info['model'] or identity['group']!=info.get('group','baseline-v1'):raise ValueError('Historical parity identity mismatch')
    if canonical_hash(json.loads((path/'cohort.json').read_text()))!=canonical_hash(objects):raise ValueError('Historical cohort mismatch')
    result=json.loads((path/'result.json').read_text());conditions=list(result['conditions'].values())
    for value in conditions:
        rows=value['rows']
        if len(rows)!=len(objects) or any(any(r.get(k)!=o[k] for k in ('sample_id','image','box','line','index_row','label')) for r,o in zip(rows,objects)) or value['metrics']!=metrics(rows):raise ValueError('Historical prediction/metric mismatch')
    clean=[r['clean_prediction'] for r in conditions[0]['rows']]
    if any([r['clean_prediction'] for r in v['rows']]!=clean for v in conditions):raise ValueError('Unstable historical clean predictions')
    return clean

def prepare(registry,cohort_path,root,output,index_paths=None):
    started=time.perf_counter();root=Path(root);output=Path(output)
    if set(registry)!=set(MODELS):raise ValueError('Exactly four architectures required')
    _,co=relocated_cohorts(cohort_path,index_paths);objects=co['evaluation']
    if canonical_hash(objects)!=cohorts.EVAL_SHA or len(objects)!=1024 or len({o['image'] for o in objects})!=349:raise ValueError('Stage7 evaluation identity mismatch')
    catalogue={};files={};plans=set();protected={str(root.resolve())}
    def track_tree(p):
        p=Path(p);check_separate(output,p);protected.add(str(p.resolve()))
        if p.is_file():files[str(p.resolve())]=file_digest(p)
        else:
            from defenses.transfer_artifacts import tree_inventory
            files.update({str((p/k).resolve()):v for k,v in tree_inventory(p).items()})
    track_tree(cohort_path)
    cc=stage7.verify(cohort_path)
    for split in ('train','validation'):track_tree((index_paths or {}).get(split,cc[split+'_index']))
    for a in MODELS:
        catalogue[a]={}
        track_tree(registry[a]['baseline']['model_run']);track_tree(registry[a]['baseline']['checkpoint'])
        for g in GROUPS:
            if g!='baseline-v1':track_tree(registry[a][g])
            model,cfg,info=load(registry,a,g)
            if any(p.dtype!=torch.float32 for p in model.parameters() if p.is_floating_point()):raise ValueError('FP32 model required')
            baseline=catalogue[a].get('baseline-v1')
            if g=='baseline-v1':
                if any(info['training_metadata']['data']['index_sha256'][s]!=cc['index_sha'][s] for s in ('train','validation')):raise ValueError('Baseline index mismatch')
                checkpoint=Path(registry[a]['baseline']['checkpoint'])
            else:
                if info['baseline_sha256']!=baseline['identity']['checkpoint_sha256'] or canonical_hash(cfg)!=canonical_hash(baseline['preprocessing']):raise ValueError('Baseline provenance/preprocessing mismatch')
                rc=json.loads((Path(registry[a][g])/'config.json').read_text())['contract']
                if rc['cohorts_sha256']!=file_digest(Path(cohort_path)/'manifest.json'):raise ValueError('Training cohort mismatch')
                plans.add(info['research_plan_sha256'])
                checkpoint=stage7.current(registry[a][g])/'best_weights.pt'
            parity_path=registry[a]['stage7_evaluations'][g];track_tree(parity_path)
            predictions=historical_stage7(parity_path,objects,{**info,'group':g})
            catalogue[a][g]={'identity':info,'preprocessing':cfg,'parameters':sum(p.numel() for p in model.parameters()),
                'checkpoint_bytes':checkpoint.stat().st_size,'historical_predictions':{o['sample_id']:v for o,v in zip(objects,predictions,strict=True)},'historical_metrics':{k:v['metrics'] for k,v in json.loads((Path(parity_path)/'result.json').read_text())['conditions'].items()},'defense_parity':{},'patch_metrics':{}}
            del model;gc.collect()
        # Optional native Stage5 Patch Defense v2 clean predictions. No path discovery.
        for index,path in registry[a].get('defense_evaluations',{}).items():
            from defenses.patch_evaluation import read_evaluation
            cfg,rows,patch_metrics,timing=read_evaluation(path);i=int(index)
            if i not in range(15) or cfg['defense']!=GRID[i].record() or cfg.get('precision')!='fp32' or cfg.get('batch_size')!=4 or canonical_hash(cfg.get('data_config'))!=canonical_hash(catalogue[a]['baseline-v1']['preprocessing']):raise ValueError('Historical defense configuration differs')
            # Native config carries target classifier info under model; require explicit exact SHA.
            if cfg.get('checkpoint_sha256')!=catalogue[a]['baseline-v1']['identity']['checkpoint_sha256']:raise ValueError('Historical defense checkpoint missing/mismatched')
            if len(rows)!=len(objects) or any(any(r[k]!=o[k] for k in ('sample_id','image','box','line','index_row')) or r['true_class']!=o['label'] for r,o in zip(rows,objects)):raise ValueError('Historical defense cohort differs')
            if not timing.get('deterministic_algorithms') or timing.get('cudnn_benchmark') or timing.get('cuda_matmul_allow_tf32') or timing.get('cudnn_allow_tf32'):raise ValueError('Historical defense numerical policy mismatch')
            track_tree(path);catalogue[a]['baseline-v1']['defense_parity'][str(i)]={r['sample_id']:r['defended_clean'] for r in rows}
            catalogue[a]['baseline-v1']['patch_metrics'][str(i)]={'metrics':patch_metrics,'config':cfg,'manifest_sha256':file_digest(Path(path)/'run_manifest.json')}
    if len(plans)!=1 or None in plans:raise ValueError('Incompatible Stage7 research plans')
    for image in sorted({o['image'] for o in objects}):
        p=(root/image).resolve()
        if not p.is_relative_to(root.resolve()):raise ValueError('Unsafe image path')
        track_tree(p)
    sources={str(p.relative_to(Path(__file__).parents[1])):file_digest(p) for d in ('computational_efficiency','attacks','training','data','defenses','adversarial_training') for p in (Path(__file__).parents[1]/d).glob('*.py')}
    import importlib.metadata
    if importlib.metadata.version('timm')!='1.0.22':raise ValueError('Requires timm1.0.22')
    from attacks.evaluation import code_provenance
    descriptor={'provenance':code_provenance(),'spec':SPEC,'samples':SPEC['samples'],'timing_cohort':timing_cohort(objects),'cohort_sha256':canonical_hash(objects),'objects':objects,
        'cohort_manifest_sha256':file_digest(Path(cohort_path)/'manifest.json'),'catalogue':catalogue,
        'grid':[d.record() for d in GRID],'sources':sources,'runtime':runtime_record('cuda'),
        'inputs':files,'protected_roots':sorted(protected),'preparation_seconds':time.perf_counter()-started}
    if descriptor['runtime']['device_name']!='Tesla T4':raise ValueError('Research protocol requires Tesla T4')
    available=torch.cuda.mem_get_info()[0]
    if available<2*1024**3:raise MemoryError('Need at least 2 GiB free GPU reserve before smoke; no automatic reduction')
    import os
    host=os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    if host<3*1024**3:raise MemoryError('Need at least 3 GiB available host RAM for caches and loaders')
    output.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output).free<512*1024**2:raise OSError('Need at least 512 MiB result disk reserve')
    # Timing is recorded separately, never contributes to identity.
    elapsed=descriptor.pop('preparation_seconds')
    return {'descriptor':descriptor,'sha256':canonical_hash(descriptor)},elapsed

def verify_inputs(protocol):
    for p,sha in protocol['descriptor']['inputs'].items():
        if file_digest(Path(p))!=sha:raise ValueError(f'Input changed: {p}')

def cache_rgb(objects,root,cfg):
    data=dataset(root,records(objects),rgb_transform(cfg))
    return torch.stack([data[i][0] for i in range(len(data))]).float()
