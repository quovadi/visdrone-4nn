"""Synthetic matrix orchestration; no real models/data or training."""
import csv
import json
from pathlib import Path
import shutil
from unittest.mock import patch
import pytest
import torch
from torch import nn
from PIL import Image
from attacks.adversarial_patch import MODELS,AREAS,PatchConfig,patch_side
from attacks.patch_data import read_train,prepare_subset,read_subset
from attacks.patch_io import new_run,finish,write_csv,verify
from attacks.patch_evaluation import FIELDS,CLASS_FIELDS,metrics_for
from attacks.patch_training import save_patch_image
from attacks.patch_matrix import plan,preflight,collect_existing,required_existing,run_matrix,validate_cell
from attacks.matrix_storage import verified_backup,verify_zip,verify_export
from training.checkpoint import write_json
from training.consistency import file_digest


def inputs(tmp_path,count=6):
    root=tmp_path/'images';indices=tmp_path/'indices';indices.mkdir()
    for split,official in [('train','VisDrone2019-DET-train'),('validation','VisDrone2019-DET-val')]:
        path=root/official/'images'/'toy.png';path.parent.mkdir(parents=True);Image.new('RGB',(16,16),(128,128,128)).save(path)
        rows=[{'image':f'{official}/images/toy.png','box':[0,0,16,16],'label':i%2,'line':i+1} for i in range(6 if split=='train' else count)]
        write_json(indices/f'{split}.json',rows)
    output=tmp_path/'results';backup=tmp_path/'backup'
    subset=prepare_subset(indices/'validation.json',output,count,42)
    _,selection=read_subset(indices/'validation.json',subset)
    _,train=read_train(indices/'train.json',6,42)
    cfg={'input_size':[3,224,224],'mean':[.5]*3,'std':[.5]*3,'crop_pct':1.,'crop_mode':'center','interpolation':'bicubic'}
    targets={};registry={'models':{},'patches':[]}
    for name in MODELS:
        folder=tmp_path/'models'/name;folder.mkdir(parents=True)
        weights=folder/'best_weights.pt';torch.save({'synthetic':torch.tensor(MODELS.index(name))},weights)
        info={'model':name,'model_id':'toy','variant':'baseline-v1','synthetic':True,'checkpoint':str(weights),
              'checkpoint_sha256':file_digest(weights),'training_metadata':{'data':{'index_sha256':{'train':file_digest(indices/'train.json'),'validation':file_digest(indices/'validation.json')}}}}
        registry['models'][name]={'model_run':str(folder),'checkpoint':str(weights)}
        targets[name]=info
        for area in AREAS:
            optimization=PatchConfig(area).to_dict()
            run=new_run(tmp_path/'patch-inputs','patches',{'source':info,'optimization':optimization,'data_config':cfg,'train_selection_sha256':train['subset_sha256']})
            write_json(run/'train_subset.json',train)
            side=patch_side(area);tensor=torch.full((3,side,side),.25)
            torch.save(tensor,run/'patch.pt');save_patch_image(run/'patch.png',tensor)
            torch.save({'synthetic':True},run/'last_patch.pt')
            (run/'training_loss.csv').write_text('step,loss\n')
            write_json(run/'metadata.json',{'source_model':name,'source_variant':'baseline-v1','synthetic':True,
                'source_checkpoint_sha256':info['checkpoint_sha256'],'area_fraction':area,'native_resolution':[224,224],
                'patch_side':side,'realized_area_fraction':side*side/(224*224),'train_index_sha256':train['index_sha256'],
                'train_subset_sha256':train['subset_sha256'],'seed':42,'optimizer_updates':500,'patch_sha256':file_digest(run/'patch.pt'),
                'optimization':optimization})
            finish(run);registry['patches'].append(str(run))
    settings={'synthetic':True,'root':str(root),'validation_index':str(indices/'validation.json'),
        'validation_index_sha256':file_digest(indices/'validation.json'),'subset':str(subset),
        'subset_sha256':selection['subset_sha256'],'subset_file_sha256':file_digest(subset),'samples':count,
        'train_index_sha256':train['index_sha256'],'train_subset_sha256':train['subset_sha256'],'train_samples':6,
        'placement_seed':42,'batch_size':4,'device':'cpu','kaggle_dataset':'synthetic/no-publish'}
    def loader(model_run,checkpoint,device):
        name=Path(model_run).name
        assert device=='cpu'
        return nn.Linear(1,1),cfg,targets[name].copy()
    context=preflight(settings,registry,output,backup,loader)
    original=published_evaluation(context,('convnext_nano','convnext_nano',.05),output)
    _,_,metrics=__import__('attacks.patch_evaluation',fromlist=['read_evaluation']).read_evaluation(original)
    settings['required_existing']={'path':str(original),'key':['convnext_nano','convnext_nano',.05],
        'patch_sha256':context['patches'][('convnext_nano',.05)]['metadata']['patch_sha256'],
        'metrics':{k:metrics[k] for k in ('clean_accuracy','asr','clean_correct_count','attack_success_count')}}
    return settings,registry,output,backup,loader


def published_evaluation(context,key,output):
    from attacks.adversarial_patch import placements
    source,target,area=key;s=context['descriptor']['settings'];patch=context['patches'][(source,area)];baseline=context['targets'][target]
    run=new_run(output,'evaluations',{'source_patch_run':patch['path'],'patch_sha256':patch['metadata']['patch_sha256'],
        'source':patch['metadata'],'target':baseline['info'],'data_config':baseline['data_config'],
        'subset_sha256':s['subset_sha256'],'subset_file_sha256':s['subset_file_sha256'],'placement_seed':42,'batch_size':4})
    write_json(run/'subset.json',context['selection']);rows=[]
    for obj in context['selection']['objects']:
        top,left=placements([obj['sample_id']],area,42)[0]
        clean,adv=0,0;truth=obj['label'];correct=clean==truth
        rows.append({'run_id':run.name,'sample_id':obj['sample_id'],'index_row':obj['index_row'],'image':obj['image'],
            'box':json.dumps(obj['box']),'line':obj['line'],'true_class':truth,'clean_prediction':clean,'adversarial_prediction':adv,
            'clean_correct':correct,'attack_success':False if correct else None,'source_model':source,'target_model':target,
            'source_checkpoint_sha256':patch['metadata']['source_checkpoint_sha256'],'target_checkpoint_sha256':baseline['info']['checkpoint_sha256'],
            'patch_sha256':patch['metadata']['patch_sha256'],'area_fraction':area,'top':top,'left':left,
            'patch_side':patch_side(area),'placement_seed':42})
    write_csv(run/'predictions.csv',rows,FIELDS)
    metrics,per=metrics_for(rows);write_json(run/'metrics.json',metrics);write_csv(run/'per_class_metrics.csv',per,CLASS_FIELDS)
    write_json(run/'metadata.json',{'source_model':source,'target_model':target,'area_fraction':area,
        'source_checkpoint_sha256':patch['metadata']['source_checkpoint_sha256'],'target_checkpoint_sha256':baseline['info']['checkpoint_sha256'],
        'patch_sha256':patch['metadata']['patch_sha256'],'subset_sha256':s['subset_sha256'],
        'validation_index_sha256':s['validation_index_sha256'],'placement_seed':42})
    finish(run);return run


def test_plan_and_existing_cell_reuse(tmp_path):
    assert len(plan())==48 and len(set(plan()))==48
    s,r,o,b,loader=inputs(tmp_path)
    context=preflight(s,r,o,b,loader)
    original=required_existing(context)
    cells,_=collect_existing([original],context)
    assert len(cells)==1 and len([k for k in plan() if k not in cells])==47
    before={p:p.read_bytes() for p in original.rglob('*') if p.is_file()}
    result=run_matrix(s,r,o,b,preflight_only=True,loader=loader)
    assert result['completed']==1 and len(result['missing'])==47
    assert before=={p:p.read_bytes() for p in original.rglob('*') if p.is_file()}


@pytest.mark.parametrize('field,value',[('patch_sha256','foreign'),('subset_file_sha256','foreign'),('subset_sha256','foreign'),('placement_seed',43)])
def test_incompatible_completed_cell_rejected(tmp_path,field,value):
    s,r,o,b,loader=inputs(tmp_path)
    context=preflight(s,r,o,b,loader);run=Path(s['required_existing']['path'])
    config=json.loads((run/'config.json').read_text());config[field]=value;write_json(run/'config.json',config)
    (run/'run_manifest.json').unlink();finish(run)
    with pytest.raises(ValueError):collect_existing([run],context)


def test_duplicate_cells_and_backups(tmp_path):
    s,r,o,b,loader=inputs(tmp_path);context=preflight(s,r,o,b,loader)
    original=Path(s['required_existing']['path']);duplicate=published_evaluation(context,('convnext_nano','convnext_nano',.05),o)
    with pytest.raises(ValueError,match='Duplicate'):collect_existing([original,duplicate],context)
    copy=verified_backup(original,b)
    manifest=(copy/'run_manifest.json').read_bytes()
    assert verified_backup(original,b)==copy and (copy/'run_manifest.json').read_bytes()==manifest
    (copy/'predictions.csv').unlink() # Owned interrupted backup can restore missing files.
    assert verified_backup(original,b)==copy
    (copy/'metrics.json').write_text('{}')
    with pytest.raises(ValueError):verified_backup(original,b)


def test_resume_after_interruption_without_repeating_completed_cells(tmp_path):
    s,r,o,b,loader=inputs(tmp_path);context=preflight(s,r,o,b,loader)
    calls=[]
    def evaluator(model,data,selection,info,cfg,patch_run,output,**kwargs):
        source=json.loads((Path(patch_run)/'metadata.json').read_text())
        key=(source['source_model'],info['model'],source['area_fraction']);calls.append(key)
        if len(calls)==2:raise RuntimeError('interrupted')
        return published_evaluation(context,key,output)
    with pytest.raises(RuntimeError):run_matrix(s,r,o,b,loader=loader,evaluator=evaluator)
    progress=json.loads(next((o/'matrix-runs').glob('*/progress.json')).read_text())
    assert len(progress['cells'])==2 # Existing + one new, both backed up.
    completed=calls[0]
    calls.clear()
    def second(model,data,selection,info,cfg,patch_run,output,**kwargs):
        source=json.loads((Path(patch_run)/'metadata.json').read_text());key=(source['source_model'],info['model'],source['area_fraction'])
        assert key!=completed and key!=('convnext_nano','convnext_nano',.05)
        calls.append(key)
        raise RuntimeError('second controlled stop')
    with pytest.raises(RuntimeError):run_matrix(s,r,o,b,loader=loader,evaluator=second)
    assert calls


def test_full_synthetic_matrix_aggregation_archive_and_restart(tmp_path):
    s,r,o,b,loader=inputs(tmp_path,1024);context=preflight(s,r,o,b,loader)
    calls=[]
    def evaluator(model,data,selection,info,cfg,patch_run,output,**kwargs):
        source=json.loads((Path(patch_run)/'metadata.json').read_text());key=(source['source_model'],info['model'],source['area_fraction'])
        assert key!=('convnext_nano','convnext_nano',.05)
        calls.append(key);return published_evaluation(context,key,output)
    result=run_matrix(s,r,o,b,loader=loader,evaluator=evaluator)
    assert len(calls)==47 and result['cells']==48
    export=Path(result['export']);verify_export(export);verify_zip(result['archive'],result['archive_entries'])
    with (export/'predictions.csv').open() as f:assert sum(1 for _ in csv.DictReader(f))==49152
    with (export/'per_class.csv').open() as f:assert sum(1 for _ in csv.DictReader(f))==480
    matrices=json.loads((Path(result['report'])/'transfer_matrices.json').read_text())
    assert matrices['models']==list(MODELS) and all(len(m)==4 for m in matrices['matrices'].values())
    (b/'matrix-runs'/Path(result['archive']).parent.name/'matrix_manifest.json').unlink() # Interrupted last backup publication.
    assert run_matrix(s,r,o,b,loader=loader,evaluator=lambda *a,**k:pytest.fail('Must reuse all completed cells'))['archive_sha256']==result['archive_sha256']


def test_undefined_asr_and_incomplete_export_rejected(tmp_path):
    metrics,classes=metrics_for([{'true_class':0,'clean_prediction':1,'adversarial_prediction':1}])
    assert metrics['asr'] is None and classes[0]['asr'] is None
    root=tmp_path/'bad';root.mkdir();write_json(root/'export_manifest.json',{'schema':'stage5-matrix-export-v1','sha256':{}})
    with pytest.raises(ValueError,match='Incomplete'):verify_export(root)


def test_required_nano_result_cannot_be_substituted(tmp_path):
    s,r,o,b,loader=inputs(tmp_path)
    s['required_existing']['metrics']['attack_success_count']=99
    with pytest.raises(ValueError,match='Required Nano evaluation metrics'):
        run_matrix(s,r,o,b,loader=loader,preflight_only=True)
    assert not (o/'matrix-runs').exists()


def test_preflight_training_and_checkpoint_identity(tmp_path):
    s,r,o,b,loader=inputs(tmp_path)
    def wrong_loader(*args):
        model,cfg,info=loader(*args)
        info['checkpoint_sha256']='foreign'
        return model,cfg,info
    with pytest.raises(ValueError,match='source checkpoint'):preflight(s,r,o,b,wrong_loader)
    run=Path(r['patches'][0]);meta=json.loads((run/'metadata.json').read_text())
    meta['optimizer_updates']=499;write_json(run/'metadata.json',meta)
    (run/'run_manifest.json').unlink();finish(run)
    with pytest.raises(ValueError,match='training protocol'):preflight(s,r,o,b,loader)


def test_frozen_file_and_backup_path_mismatch(tmp_path):
    s,r,o,b,loader=inputs(tmp_path)
    s['subset_file_sha256']='foreign'
    with pytest.raises(ValueError,match='Checksum'):preflight(s,r,o,b,loader)
    with pytest.raises(ValueError,match='separate'):preflight(s,r,o,o/'backup',loader)


def test_discovery_rejects_ambiguous_baselines(tmp_path):
    from attacks.patch_matrix import discover_registry
    for folder in ('one','two'):
        path=tmp_path/folder;path.mkdir();(path/'best_weights.pt').write_bytes(b'toy')
        for name in ('config','data','preprocessing','provenance','commit'):write_json(path/f'{name}.json',{})
    with pytest.raises(ValueError,match='exactly one baseline'):
        discover_registry({'model_datasets':{'convnext_nano':str(tmp_path)},'patch_datasets':[]})


def test_source_patch_preprocessing_must_match_baseline(tmp_path):
    s,r,o,b,loader=inputs(tmp_path)
    def changed(*args):
        model,cfg,info=loader(*args)
        return model,{**cfg,'mean':[.6]*3},info
    with pytest.raises(ValueError,match='source preprocessing'):preflight(s,r,o,b,changed)
