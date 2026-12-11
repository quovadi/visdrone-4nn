"""Clean/fixed-example paired FP32 evaluation, never adaptive attacks."""
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
from attacks.core import evaluation_mode
from attacks.data import canonical_hash
from defenses.preprocessing import transform, validate_rgb
from defenses.square_support import square_precision
from defenses.artifacts import create, complete, write_csv, now
from defenses.examples import read_examples
from defenses.metrics import summarize, per_class
from training.checkpoint import write_json
from training.consistency import file_digest, tensor_digest
from training.storage import check_separate


def snapshot_state(model):
    return {k:v.detach().to('cpu',copy=True) for k,v in model.state_dict().items()}


def evaluate(model, data, subset, info, defense, output, batch_size=8, mode='clean', examples=None):
    if mode not in ('clean','fixed-example') or (mode=='fixed-example') != (examples is not None):
        raise ValueError('fixed-example requires verified precomputed RGB examples; clean accepts none')
    if type(batch_size) is not int or batch_size<1 or len(data)!=subset['size']:
        raise ValueError('Invalid batch size or dataset length')
    for p in (info['checkpoint'], *([data.root] if hasattr(data,'root') else []), *([examples] if examples else []), *info.get('protected_paths',[])):
        check_separate(Path(output)/'stage6'/'evaluations',p)
    if canonical_hash(subset['objects']) != subset['subset_sha256']:
        raise ValueError('Invalid subset hash')
    if hasattr(data,'records') and [asdict(r) for r in data.records] != [
            {k:o[k] for k in ('image','box','label','line')} | {'box':tuple(o['box'])} for o in subset['objects']]:
        raise ValueError('Dataset object identities differ from cohort')
    device = next(model.parameters()).device
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in model.state_dict().values()):
        raise ValueError('FP32 model required')
    example_sha=file_digest(Path(examples)/'run_manifest.json') if examples else None
    fixed, attack = read_examples(examples,subset,info['checkpoint_sha256'],not info.get('synthetic',False)) if examples else (None,None)
    state = snapshot_state(model)
    before = tensor_digest(state)
    run = create(output,'evaluations',{'synthetic':info.get('synthetic',False),'model':info,'mode':mode,
        'defense':defense.record(),'subset_sha256':subset['subset_sha256'],'index_sha256':subset['index_sha256'],
        **({'tf32':False,'query_interpretation':'original_undefended_attack_only'} if attack and attack.get('name')=='square' else {}),
        'device':str(device),'precision':'fp32','batch_size':batch_size,'attack':attack,'metrics_version':2,'prediction_layout':'chunks-v1',
        'example_manifest_sha256':example_sha})
    write_json(run/'subset.json',subset)
    write_json(run/'defense.json',defense.record())
    if mode=='fixed-example':
        write_json(run/'perturbation_verification.json',attack['verification'] if attack else {'status':'arbitrary_fixed_transformation'})
    sync = lambda: torch.cuda.synchronize(device) if device.type=='cuda' else None
    rows, preprocess = [], 0.
    (run/'predictions').mkdir()
    sync(); started = time.perf_counter()
    try:
        with (square_precision() if attack and attack.get('name')=='square' else nullcontext()), evaluation_mode(model), torch.inference_mode(), torch.autocast(device_type=device.type,enabled=False):
            for rgb, labels in DataLoader(data,batch_size=batch_size,shuffle=False):
                offset = len(rows)
                objects = subset['objects'][offset:offset+len(labels)]
                if labels.tolist() != [o['label'] for o in objects]:
                    raise ValueError('Dataset labels differ from cohort')
                pair = fixed.batch(offset,len(labels)) if fixed is not None and hasattr(fixed,'batch') else (
                    {k:fixed[k][offset:offset+len(labels)] for k in ('clean','fixed')} if fixed is not None else None)
                if pair is not None and not torch.equal(rgb,pair['clean']):
                    raise ValueError('Precomputed clean RGB does not match current geometry/crops')
                rgb = rgb.to(device)
                validate_rgb(rgb)
                if rgb.shape[1:] != (3,224,224):
                    raise ValueError('Expected existing 224x224 evaluation geometry')
                values = {}
                inputs = [('clean',rgb)] + ([('fixed',pair['fixed'].to(device))] if pair is not None else [])
                for name,x in inputs:
                    logits = model(x)
                    sync(); start = time.perf_counter()
                    defended = transform(x,defense)
                    sync(); preprocess += time.perf_counter()-start
                    other = model(defended)
                    for key,v in [('baseline_'+name,logits),('defended_'+name,other)]:
                        if v.shape != (len(labels),10) or not torch.isfinite(v).all():
                            raise ValueError('Expected finite [N,10] logits')
                        values[key] = v.argmax(1).tolist()
                batch_rows = []
                for i,o in enumerate(objects):
                    x1,y1,x2,y2 = o['box']
                    batch_rows.append({'sample_id':o['sample_id'],'index_row':o['index_row'],'image':o['image'],
                        'box':json.dumps(o['box']),'line':o['line'],'true_class':o['label'],
                        'width':x2-x1,'height':y2-y1,'area':(x2-x1)*(y2-y1),
                        **{k:v[i] for k,v in values.items()}})
                write_csv(run/'predictions'/f'batch-{offset//batch_size:07d}.csv',batch_rows,list(batch_rows[0]))
                rows.extend(batch_rows)
        after = tensor_digest(model.state_dict())
        if before != after:
            model.load_state_dict(state)
            raise ValueError('Classifier parameters/buffers mutated; original state restored')
        if file_digest(Path(info['checkpoint'])) != info['checkpoint_sha256']:
            raise ValueError('Checkpoint changed')
        if examples and file_digest(Path(examples)/'run_manifest.json')!=example_sha:
            raise ValueError('Fixed example manifest changed during evaluation')
        for path, digest in info.get('index_files',{}).items():
            if file_digest(Path(path)) != digest:
                raise ValueError('Frozen index changed during evaluation')
        sync(); elapsed = time.perf_counter()-started
        write_csv(run/'predictions.csv',rows,list(rows[0]))
        metrics = summarize(rows,mode,attack,version=2)
        write_json(run/'metrics.json',metrics)
        per = per_class(metrics)
        write_csv(run/'per_class_metrics.csv',per,list(per[0]))
        write_json(run/'performance.json',{'evaluation_seconds':elapsed,'preprocessing_seconds':preprocess,
            'timing':'wall perf_counter; synchronize CUDA before/after transform; includes JPEG CPU transfers; no warmup; paired forwards and loading included in total',
            'classifier_state_before':before,'classifier_state_after':after})
        complete(run)
    except BaseException as error:
        if tensor_digest(model.state_dict()) != before:
            model.load_state_dict(state)
        write_json(run/'status.json',{'state':'failed','finished_utc':now(),'error':str(error)})
        raise
    return run
