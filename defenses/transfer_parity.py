"""Full 16-condition clean-cache parity, separately sealed from research results."""
import csv
import gc
import importlib.metadata
import json
from pathlib import Path
import sys
import torch
from attacks.adversarial_patch import MODELS, frozen_classifier
from attacks.data import canonical_hash, dataset
from attacks.preprocessing import rgb_transform
from attacks.patch_cli import classifier
from attacks.patch_io import write_csv, now
from defenses.patch_evaluation import model_fingerprint
from defenses.preprocessing import GRID, transform
from defenses.transfer_artifacts import create, seal, verify
from defenses.transfer_inputs import INDICES, verify_current
from defenses.transfer_protocol import make_protocol
from defenses.transfer_predictions import DiagnosticPrefix, read_prefix
from training.checkpoint import write_json
from training.run import seed_everything
from training.consistency import file_digest

ACTIVE = tuple(i for i in INDICES if i)
FIELDS = ('target_model','defense_index','sample_id','index_row','image','box','line','true_class',
          'baseline_clean','historical_prediction','prediction','match')


class CacheParityMismatch(ValueError):
    def __init__(self, run):
        self.run = Path(run)
        super().__init__(f'Clean-cache parity failed; sealed diagnostics: {run}')


def runtime_record(device):
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Actual CUDA required for research cache parity')
    properties = torch.cuda.get_device_properties(device) if device.type == 'cuda' else None
    return {'device': device.type, 'device_name': torch.cuda.get_device_name(device) if properties else 'CPU',
            'compute_capability': [properties.major,properties.minor] if properties else None,
            'device_memory': properties.total_memory if properties else None,
            'cuda_runtime': torch.version.cuda, 'cudnn_version': torch.backends.cudnn.version(),
            'python': sys.version, 'versions': {p:importlib.metadata.version(p)
                for p in ('torch','torchvision','timm','numpy','Pillow')}}


def validate_contents(run, protocol, *, require_pass=True, actual_runtime=None):
    run = Path(run)
    cfg = json.loads((run/'config.json').read_text())
    descriptor = protocol['descriptor']; settings = descriptor['inputs']['baseline']['settings']
    spec = descriptor.get('clean_cache_validation')
    if not spec or spec['version'] != 1: raise ValueError('Protocol does not define comprehensive clean-cache parity')
    n = settings['samples']
    checkpoints = {m:descriptor['inputs']['baseline']['targets'][m]['info']['checkpoint_sha256'] for m in MODELS}
    if (cfg['protocol_sha256'] != protocol['sha256'] or cfg['synthetic'] is not descriptor['synthetic']
            or cfg['cache_contracts'] != descriptor['clean_contracts'] or cfg['checkpoints'] != checkpoints
            or cfg['batch_size'] != settings['batch_size'] or cfg['expected_predictions'] != 16*n
            or cfg['conditions'] != [[m,i] for m in MODELS for i in ACTIVE]
            or spec['conditions'] != 16 or spec['predictions'] != 16*n or spec['samples_per_condition'] != n
            or cfg['precision'] != 'fp32' or cfg['deterministic'] is not True or cfg['warn_only'] is not False
            or cfg['tf32'] is not False or cfg['cudnn_benchmark'] is not False):
        raise ValueError('Clean-cache parity protocol/checkpoint/contract mismatch')
    runtime = cfg['runtime']
    if actual_runtime is not None and runtime != actual_runtime:
        raise ValueError('Clean-cache parity hardware/runtime differs from current execution')
    if not descriptor['synthetic'] and (n != 1024 or runtime['device'] != 'cuda' or cfg['batch_size'] != 4):
        raise ValueError('Real cache parity requires CUDA, batch4 and exactly 16384 predictions')
    for contract in descriptor['clean_contracts'].values():
        numerics = contract['numerics']
        if (runtime['versions'] != numerics['runtime'] or runtime['cuda_runtime'] != numerics['cuda_runtime']
                or not descriptor['synthetic'] and runtime['device_name'] != numerics['device_name']):
            raise ValueError('Clean-cache parity numerical components differ')
    subset = json.loads((run/'subset.json').read_text())
    if (len(subset['objects']) != n or subset['size'] != n
            or subset['subset_sha256'] != settings['subset_sha256']
            or canonical_hash(subset['objects']) != settings['subset_sha256']
            or subset['index_sha256'] != settings['validation_index_sha256']
            or len({o['sample_id'] for o in subset['objects']}) != n):
        raise ValueError('Clean-cache parity frozen cohort mismatch')
    with (run/'predictions.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS): raise ValueError('Parity prediction schema mismatch')
        rows = list(reader)
    if len(rows) != n*16 or rows != read_prefix(run,FIELDS,require_eof=True):
        raise ValueError('Incomplete parity prediction coverage or diagnostic prefix')
    mismatches = []
    for k,(model,index) in enumerate((m,i) for m in MODELS for i in ACTIVE):
        group = rows[k*n:(k+1)*n]; historical = []
        for row,obj in zip(group,subset['objects']):
            if (row['target_model'] != model or int(row['defense_index']) != index
                    or row['sample_id'] != obj['sample_id'] or int(row['true_class']) != obj['label']
                    or int(row['index_row']) != obj['index_row'] or row['image'] != obj['image']
                    or int(row['line']) != obj['line'] or json.loads(row['box']) != obj['box']):
                raise ValueError('Parity prediction order/identity mismatch')
            predicted,expected,baseline = (int(row[name]) for name in ('prediction','historical_prediction','baseline_clean'))
            if not all(0 <= value < 10 for value in (predicted,expected,baseline)):
                raise ValueError('Invalid parity class prediction')
            equal = predicted == expected
            if row['match'] != str(equal): raise ValueError('Parity correctness flag mismatch')
            if not equal: mismatches.append(row)
            historical.append({'sample_id':row['sample_id'],'true_class':int(row['true_class']),
                               'baseline_clean':baseline,'defended_clean':expected})
        if canonical_hash(historical) != descriptor['clean_contracts'][f'{model}|{index}']['prediction_sha256']:
            raise ValueError('Parity reference predictions differ from historical cache')
    models = json.loads((run/'models.json').read_text())
    if [m['target_model'] for m in models] != list(MODELS): raise ValueError('Parity model coverage mismatch')
    model_ok = True
    for model in models:
        if model['checkpoint_sha256'] != checkpoints[model['target_model']] or model['predictions'] != 4*n:
            raise ValueError('Parity model/checkpoint prediction count mismatch')
        model_ok &= model['before'] == model['after'] and model['modes_before'] == model['modes_after']
    summary = {'passed':not mismatches and bool(model_ok),'conditions':16,'predictions':16*n,
               'matches':16*n-len(mismatches),'mismatches':len(mismatches),'model_state_unchanged':bool(model_ok)}
    if summary != json.loads((run/'summary.json').read_text()) or mismatches != json.loads((run/'mismatches.json').read_text()):
        raise ValueError('Parity summary/mismatch diagnostics disagree with predictions')
    if require_pass and not summary['passed']: raise ValueError('Clean-cache parity did not achieve 100% agreement and unchanged state')
    return cfg,summary


def read_cache_parity(run, protocol, *, actual_runtime=None, require_pass=True):
    verify(run,'cache-parities')
    return validate_contents(run,protocol,require_pass=require_pass,actual_runtime=actual_runtime)


def validate_clean_caches(context, output, loader=classifier):
    """All 4 targets × 4 defenses × FULL frozen cohort. Never edits old caches."""
    protocol = make_protocol(context)
    device = context['settings']['device']
    runtime = runtime_record(device)
    if not context['settings']['synthetic'] and (device != 'cuda' or context['settings']['samples'] != 1024):
        raise ValueError('Research parity requires actual CUDA and the full frozen 1024 cohort')
    seed_everything(42)
    run = create(output,'cache-parities', {'protocol_sha256':protocol['sha256'],
        'synthetic':context['settings']['synthetic'],'cache_contracts':protocol['descriptor']['clean_contracts'],
        'checkpoints':{m:context['baseline']['targets'][m]['info']['checkpoint_sha256'] for m in MODELS},
        'batch_size':context['settings']['batch_size'],'expected_predictions':16*context['settings']['samples'],
        'conditions':[[m,i] for m in MODELS for i in ACTIVE], 'runtime':runtime,'precision':'fp32',
        'deterministic':True,'warn_only':False,'tf32':False,'cudnn_benchmark':False})
    write_json(run/'subset.json',context['baseline']['selection'])
    rows=[];models=[];mismatches=[]
    try:
        with DiagnosticPrefix(run,FIELDS) as prefix:
            for name in MODELS:
                model=None
                try:
                    verify_current(context,images=True)
                    target=context['baseline']['targets'][name]
                    model,cfg,info=loader(target['model_run'],target['checkpoint'],device)
                    if cfg!=target['data_config'] or info!=target['info']: raise ValueError('Parity target changed after preflight')
                    before=model_fingerprint(model); modes_before=[m.training for m in model.modules()]
                    data=dataset(context['settings']['root'],context['baseline']['records'],rgb_transform(cfg))
                    if len(data)!=context['settings']['samples']: raise ValueError('Parity dataset size differs')
                    with frozen_classifier(model),torch.inference_mode(),torch.autocast(device_type=device,enabled=False):
                        for index in ACTIVE:
                            cached=context['cache_rows'][(name,index)]
                            if len(cached)!=len(data): raise ValueError('Parity cache is incomplete')
                            for offset in range(0,len(data),context['settings']['batch_size']):
                                objects=context['baseline']['selection']['objects'][offset:offset+context['settings']['batch_size']]
                                batch=[data[i] for i in range(offset,offset+len(objects))]
                                if any(y!=obj['label'] for (_,y),obj in zip(batch,objects)): raise ValueError('Parity dataset label differs')
                                rgb=torch.stack([x for x,_ in batch]).to(device,dtype=torch.float32)
                                if rgb.shape[1:]!=(3,224,224): raise ValueError('Parity RGB geometry differs')
                                logits=model(transform(rgb,GRID[index]))
                                if (logits.dtype!=torch.float32 or logits.shape!=(len(objects),10)
                                        or not torch.isfinite(logits).all()): raise ValueError('Invalid FP32 parity logits')
                                predictions=logits.argmax(1).tolist(); batch_rows=[]
                                for j,(obj,prediction) in enumerate(zip(objects,predictions)):
                                    old=cached[offset+j]
                                    if (old['sample_id'],old['true_class'])!=(obj['sample_id'],obj['label']):
                                        raise ValueError('Parity historical cache identity differs')
                                    row={'target_model':name,'defense_index':index,'sample_id':obj['sample_id'],
                                        'index_row':obj['index_row'],'image':obj['image'],'box':json.dumps(obj['box']),
                                        'line':obj['line'],'true_class':obj['label'],'baseline_clean':old['baseline_clean'],
                                        'historical_prediction':old['defended_clean'],'prediction':prediction,
                                        'match':prediction==old['defended_clean']}
                                    batch_rows.append(row)
                                prefix.append(batch_rows); rows.extend(batch_rows)
                    models.append({'target_model':name,'checkpoint_sha256':info['checkpoint_sha256'],
                        'before':before,'after':model_fingerprint(model),'modes_before':modes_before,
                        'modes_after':[m.training for m in model.modules()],'predictions':4*len(data)})
                    if (not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled()
                            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or torch.backends.cudnn.benchmark):
                        raise ValueError('Parity numerical policy changed during inference')
                    verify_current(context,images=True)
                finally:
                    del model; gc.collect()
                    if device=='cuda': torch.cuda.empty_cache()
        # Match the saved CSV representation, including booleans/integers.
        write_csv(run/'predictions.csv',rows,FIELDS)
        normalized=read_prefix(run,FIELDS,require_eof=True)
        mismatches=[r for r in normalized if r['match']=='False']
        model_ok=all(m['before']==m['after'] and m['modes_before']==m['modes_after'] for m in models)
        summary={'passed':not mismatches and model_ok,'conditions':16,'predictions':len(rows),
                 'matches':len(rows)-len(mismatches),'mismatches':len(mismatches),'model_state_unchanged':model_ok}
        write_json(run/'models.json',models); write_json(run/'mismatches.json',mismatches); write_json(run/'summary.json',summary)
        validate_contents(run,protocol,require_pass=False,actual_runtime=runtime)
        seal(run); read_cache_parity(run,protocol,require_pass=False,actual_runtime=runtime)
        if not summary['passed']: raise CacheParityMismatch(run)
        return {'cache_parity':str(run.resolve()),'manifest_sha256':file_digest(run/'run_manifest.json'),
                'protocol_sha256':protocol['sha256'],'synthetic':context['settings']['synthetic'],**summary}
    except BaseException as error:
        if not (run/'run_manifest.json').exists():
            write_json(run/'mismatches.json',[{**r,'match':False} for r in rows if r['match'] is False])
            write_json(run/'models.json',models)
            write_json(run/'status.json',{'state':'failed','finished_utc':now(),'error':str(error),'predictions':len(rows)})
        raise
