"""Empirical original-Identity runtime bridge, independent of research/cache parity."""
import csv
import gc
import json
from pathlib import Path
import torch
from attacks.adversarial_patch import MODELS, AREAS, apply_patch, frozen_classifier
from attacks.data import canonical_hash, dataset
from attacks.preprocessing import rgb_transform
from attacks.patch_cli import classifier
from attacks.patch_training import load_patch
from attacks.patch_io import write_csv, now
from defenses.patch_evaluation import model_fingerprint
from defenses.transfer_artifacts import create, seal, verify
from defenses.transfer_inputs import verify_current, key_string
from defenses.transfer_protocol import make_protocol
from defenses.transfer_parity import runtime_record
from defenses.transfer_predictions import DiagnosticPrefix, read_prefix
from training.checkpoint import write_json
from training.consistency import file_digest
from training.run import seed_everything

FIELDS=('source','target','area','kind','sample_id','historical_prediction','prediction','match')


def groups():
    for target in MODELS:
        yield ('',target,0.,'clean')
        for source in MODELS:
            if source!=target:
                for area in AREAS:yield (source,target,area,'patched')


def references(context):
    return {key_string((*key,0)):value['rows'] for key,value in context['original'].items()}


def expected_groups(refs):
    for source,target,area,kind in groups():
        if kind=='clean':
            rows=refs[key_string((target,target,AREAS[0],0))]
            for s in MODELS:
                for a in AREAS:
                    other=refs[key_string((s,target,a,0))]
                    if [(r['sample_id'],r['true_class'],r['clean_prediction']) for r in other] != [
                            (r['sample_id'],r['true_class'],r['clean_prediction']) for r in rows]:
                        raise ValueError('Historical original clean references disagree')
        else:rows=refs[key_string((source,target,area,0))]
        yield (source,target,area,kind), rows


def config(protocol,runtime):
    return {'protocol':protocol, 'protocol_sha256':protocol['sha256'],'runtime':runtime,
            'synthetic':protocol['descriptor']['synthetic'],'batch_size':protocol['descriptor']['inputs']['baseline']['settings']['batch_size'],
            'precision':'fp32','deterministic':True,'warn_only':False,'tf32':False,'cudnn_benchmark':False}


def read_identity_parity(run,protocol,*,actual_runtime=None,require_pass=True,sealed=True):
    run=Path(run);cfg=verify(run,'identity-parities') if sealed else json.loads((run/'config.json').read_text())
    d=protocol['descriptor'];settings=d['inputs']['baseline']['settings'];n=settings['samples']
    spec={'version':1,'diagonal_conditions':12,'off_diagonal_conditions':36,
          'clean_predictions':4*n,'patched_predictions':36*n}
    if d.get('identity_validation')!=spec or protocol['sha256']!=canonical_hash(d):raise ValueError('Identity protocol invalid')
    if any(cfg.get(k)!=v for k,v in config(protocol,cfg['runtime']).items()):raise ValueError('Identity proof binding differs')
    runtime=cfg['runtime']
    if actual_runtime is not None and runtime!=actual_runtime:raise ValueError('Identity hardware/runtime changed')
    if not d['synthetic'] and (n!=1024 or settings['batch_size']!=4 or runtime['device']!='cuda'):
        raise ValueError('Identity research parity requires full CUDA batch4 cohort')
    for c in d['clean_contracts'].values():
        if (runtime['versions']!=c['numerics']['runtime'] or runtime['cuda_runtime']!=c['numerics']['cuda_runtime']
                or not d['synthetic'] and runtime['device_name']!=c['numerics']['device_name']):
            raise ValueError('Identity runtime incompatible with Defense v2')
    refs=json.loads((run/'references.json').read_text())
    if {k:canonical_hash(v) for k,v in refs.items()}!=d['original_rows_sha256'] or len(refs)!=48:
        raise ValueError('Identity historical reference hashes differ')
    diagonals=json.loads((run/'diagonals.json').read_text())
    if {k:canonical_hash(v) for k,v in diagonals.items()}!=d['inputs']['identity_diagonal_sha256'] or len(diagonals)!=12:
        raise ValueError('Identity diagonal evidence differs')
    for target in MODELS:
        for area in AREAS:
            original=refs[key_string((target,target,area,0))]
            diagonal=diagonals[f'{target}|{area:.2f}']
            if len(diagonal)!=n:raise ValueError('Incomplete Identity diagonal')
            for row,old in zip(diagonal,original):
                if (any(row[k]!=old[k] for k in ('sample_id','true_class','image','index_row','line','top','left','patch_side'))
                        or row['box']!=json.loads(old['box'])
                        or row['baseline_clean']!=old['clean_prediction'] or row['baseline_fixed']!=old['adversarial_prediction']
                        or row['baseline_clean']!=row['defended_clean'] or row['baseline_fixed']!=row['defended_fixed']):
                    raise ValueError('Identity diagonal agreement failed')
    with (run/'predictions.csv').open(newline='') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=list(FIELDS):raise ValueError('Identity prediction schema differs')
        rows=list(reader)
    if len(rows)!=40*n or rows!=read_prefix(run,FIELDS,require_eof=True):raise ValueError('Incomplete Identity coverage')
    for k,(key,old) in enumerate(expected_groups(refs)):
        if len(old)!=n:raise ValueError('Incomplete Identity references')
        for row,reference in zip(rows[k*n:(k+1)*n],old):
            source,target,area,kind=key
            expected=reference['clean_prediction' if kind=='clean' else 'adversarial_prediction']
            if (row['source']!=source or row['target']!=target or float(row['area'])!=area or row['kind']!=kind
                    or row['sample_id']!=reference['sample_id'] or int(row['historical_prediction'])!=expected
                    or not 0<=int(row['prediction'])<10
                    or row['match']!=str(int(row['prediction'])==expected)):
                raise ValueError('Identity reference/order/prediction mismatch')
    models=json.loads((run/'models.json').read_text())
    if [m['target'] for m in models]!=list(MODELS):raise ValueError('Identity model coverage differs')
    for m in models:
        if (m['checkpoint_sha256']!=d['inputs']['baseline']['targets'][m['target']]['info']['checkpoint_sha256']
                or m['predictions']!=10*n):raise ValueError('Identity model binding/count differs')
    unchanged=all(m['before']==m['after'] and m['modes_before']==m['modes_after'] for m in models)
    bad=[r for r in rows if r['match']=='False']
    summary={'passed':not bad and unchanged,'diagonal_conditions_verified':12,'off_diagonal_conditions':36,
             'clean_predictions':4*n,'patched_predictions':36*n,'mismatches':len(bad),'model_state_unchanged':unchanged}
    if summary!=json.loads((run/'summary.json').read_text()) or bad!=json.loads((run/'mismatches.json').read_text()):
        raise ValueError('Identity summary disagrees with comparisons')
    if require_pass and not summary['passed']:raise ValueError('Identity parity requires 100% agreement and unchanged models')
    return cfg,summary


def validate_identity(context,output,loader=classifier):
    protocol=make_protocol(context);device=context['settings']['device'];runtime=runtime_record(device)
    if not context['settings']['synthetic'] and (runtime['device']!='cuda' or context['settings']['samples']!=1024):
        raise ValueError('Identity research diagnostic requires full CUDA cohort')
    seed_everything(42)
    run=create(output,'identity-parities',config(protocol,runtime))
    refs=references(context);write_json(run/'references.json',refs)
    write_json(run/'diagonals.json',context['identity_diagonals'])
    # Full pinned diagonal/v2 agreement is established by structural preflight;
    # all original clean references must also agree before any live inference.
    rows=[];models=[]
    try:
        conditions=list(expected_groups(refs))
        with DiagnosticPrefix(run,FIELDS) as prefix:
            for target in MODELS:
                model=None
                try:
                    verify_current(context,images=True)
                    info=context['baseline']['targets'][target]
                    model,cfg,metadata=loader(info['model_run'],info['checkpoint'],device)
                    if cfg!=info['data_config'] or metadata!=info['info']:raise ValueError('Identity target changed')
                    before=model_fingerprint(model);modes=[m.training for m in model.modules()]
                    data=dataset(context['settings']['root'],context['baseline']['records'],rgb_transform(cfg))
                    if len(data)!=context['settings']['samples']:raise ValueError('Identity cohort differs')
                    with frozen_classifier(model),torch.inference_mode(),torch.autocast(device_type=torch.device(device).type,enabled=False):
                        for (source,t,a,kind),old in conditions:
                            if t!=target:continue
                            patch=None
                            if kind=='patched':
                                patch,meta=load_patch(context['baseline']['patches'][(source,a)]['path'])
                                expected=context['baseline']['patches'][(source,a)]['metadata']
                                if meta!=expected:raise ValueError('Identity source patch changed')
                                patch=patch.to(device=device,dtype=torch.float32)
                            for offset in range(0,len(data),context['settings']['batch_size']):
                                records=old[offset:offset+context['settings']['batch_size']]
                                batch=[data[i] for i in range(offset,offset+len(records))]
                                if any(y!=r['true_class'] for (_,y),r in zip(batch,records)):raise ValueError('Identity labels differ')
                                rgb=torch.stack([x for x,_ in batch]).to(device=device,dtype=torch.float32)
                                if kind=='patched':rgb=apply_patch(rgb,patch,[(r['top'],r['left']) for r in records],a)
                                logits=model(rgb) # Identity before existing PixelModel normalization.
                                if logits.dtype!=torch.float32 or logits.shape!=(len(records),10) or not torch.isfinite(logits).all():
                                    raise ValueError('Invalid Identity FP32 logits')
                                batch_rows=[]
                                for old_row,pred in zip(records,logits.argmax(1).tolist()):
                                    expected=old_row['clean_prediction' if kind=='clean' else 'adversarial_prediction']
                                    batch_rows.append(dict(source=source,target=t,area=a,kind=kind,sample_id=old_row['sample_id'],
                                        historical_prediction=expected,prediction=pred,match=pred==expected))
                                prefix.append(batch_rows);rows.extend(batch_rows)
                    models.append(dict(target=target,checkpoint_sha256=metadata['checkpoint_sha256'],before=before,
                        after=model_fingerprint(model),modes_before=modes,modes_after=[m.training for m in model.modules()],predictions=10*len(data)))
                    if (not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled()
                            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32 or torch.backends.cudnn.benchmark):
                        raise ValueError('Identity numerical policy changed')
                    verify_current(context,images=True)
                finally:
                    del model;gc.collect()
                    if torch.device(device).type=='cuda':torch.cuda.empty_cache()
        write_csv(run/'predictions.csv',rows,FIELDS)
        bad=[r for r in read_prefix(run,FIELDS,require_eof=True) if r['match']=='False']
        unchanged=all(m['before']==m['after'] and m['modes_before']==m['modes_after'] for m in models)
        n=context['settings']['samples']
        summary=dict(passed=not bad and unchanged,diagonal_conditions_verified=12,off_diagonal_conditions=36,
                     clean_predictions=4*n,patched_predictions=36*n,mismatches=len(bad),model_state_unchanged=unchanged)
        write_json(run/'models.json',models);write_json(run/'summary.json',summary);write_json(run/'mismatches.json',bad)
        read_identity_parity(run,protocol,require_pass=False,sealed=False,actual_runtime=runtime)
        seal(run);read_identity_parity(run,protocol,require_pass=False)
        if not summary['passed']:raise ValueError(f'Identity parity failed; sealed diagnostics: {run}')
        return {'identity_parity':str(run.resolve()),'manifest_sha256':file_digest(run/'run_manifest.json'),
                'protocol_sha256':protocol['sha256'],'synthetic':context['settings']['synthetic'],**summary}
    except BaseException as error:
        if not (run/'run_manifest.json').exists():
            write_json(run/'status.json',dict(state='failed',finished_utc=now(),error=str(error),predictions=len(rows)))
        raise
