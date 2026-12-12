"""Preflight, sequential execution, verified reuse and resumable Stage 5 matrix."""
import argparse
import gc
import shutil
import os
import json
from pathlib import Path
import traceback
import uuid
import torch
from PIL import Image
from attacks.adversarial_patch import MODELS,AREAS,PatchConfig
from attacks.data import canonical_hash,dataset
from attacks.preprocessing import rgb_transform
from attacks.patch_cli import classifier
from attacks.patch_data import read_subset
from attacks.patch_evaluation import evaluate_patch,read_evaluation
from attacks.patch_report import validate_patch_protocol
from attacks.patch_io import verify,now
from attacks.matrix_storage import exclusive_lock,verified_backup,backup_export,package_results,verify_zip,verify_export,same_file
from attacks.matrix_report import build_report
from attacks.evaluation import code_provenance
from training.checkpoint import write_json,atomic_save
from training.consistency import file_digest
from training.storage import check_separate
from training.run import seed_everything

DEFAULT_CONFIG=Path(__file__).resolve().parents[1]/'configs'/'stage5_matrix.json'


def plan():
    return [(source,target,area) for target in MODELS for source in MODELS for area in AREAS]


def key_string(key):return f'{key[0]}|{key[1]}|{key[2]:.2f}'


def discover_registry(settings):
    """Search ONLY the explicitly named attached dataset roots, reject ambiguity."""
    registry={'models':{},'patches':[]}
    for name,folder in settings['model_datasets'].items():
        root=Path(folder)
        candidates=[p for p in root.rglob('best_weights.pt') if all((p.parent/f'{n}.json').is_file() for n in ('config','data','preprocessing','provenance','commit'))]
        if len(candidates)!=1:raise ValueError(f'Expected exactly one baseline MODEL_RUN in {root}; provide --registry explicitly')
        registry['models'][name]={'model_run':str(candidates[0].parent),'checkpoint':str(candidates[0])}
    for item in settings['patch_datasets']:
        root=Path(item['root']);candidates=[]
        for p in root.rglob('run_manifest.json'):
            if json.loads((p.parent/'config.json').read_text()).get('kind')=='patches':candidates.append(p.parent)
        if len(candidates)!=1:raise ValueError(f'Expected exactly one patch bundle in {root}; provide --registry explicitly')
        meta=json.loads((candidates[0]/'metadata.json').read_text())
        if (meta['source_model'],meta['area_fraction'])!=(item['model'],item['area']):raise ValueError(f'Wrong source/area in {root}')
        registry['patches'].append(str(candidates[0]))
    return registry


def preflight(settings,registry,output,backup_root,loader=classifier):
    output,backup_root=Path(output).resolve(),Path(backup_root).resolve()
    check_separate(output,backup_root)
    for directory in (output,backup_root):
        if any((p/'run_manifest.json').exists() or (p/'commit.json').exists() for p in (directory,*directory.parents)):
            raise ValueError('Output cannot be inside a published input/result bundle')
    protected=[Path(settings['root']),Path(settings['validation_index']).parent,Path(settings['subset']).parent]
    protected += [Path(p) for p in registry['patches']]
    protected += [Path(r[k]) for r in registry['models'].values() for k in ('model_run','checkpoint')]
    for directory in (output,backup_root):
        for value in protected:
            # Output may contain the existing subset as a sibling, but never surround input datasets/models.
            if value==Path(settings['subset']).parent:
                for category in ('evaluations','reports','matrix-runs'):check_separate(directory/category,value)
            else:check_separate(directory,value)
    if set(registry['models'])!=set(MODELS) or len(registry['patches'])!=12:raise ValueError('Need four models and twelve patches')
    if settings['placement_seed']!=42 or settings['batch_size']!=4 or settings['device']!='cuda' and not settings['synthetic']:
        raise ValueError('Full matrix requires placement42/batch4/CUDA')
    index,subset_path=Path(settings['validation_index']),Path(settings['subset'])
    same_file(index,settings['validation_index_sha256']);same_file(subset_path,settings['subset_file_sha256'])
    records,selection=read_subset(index,subset_path)
    if selection['subset_sha256']!=settings['subset_sha256'] or selection['size']!=settings['samples'] or selection['seed']!=42:
        raise ValueError('Frozen matrix cohort mismatch')
    if not Path(settings['root']).is_dir():raise ValueError('Missing VisDrone root')
    for image in {r.image for r in records}:
        path=Path(settings['root'])/image
        if not path.is_file():raise ValueError(f'Missing source image: {path}')
        with Image.open(path) as im:width,height=im.size
        if any(r.box[2]>width or r.box[3]>height for r in records if r.image==image):raise ValueError('Crop outside source image')
    _,patch_meta=validate_patch_protocol(registry['patches'],allow_partial=False)
    patches={}
    for path in registry['patches']:
        cfg=verify(path,'patches');meta=json.loads((Path(path)/'metadata.json').read_text())
        train=json.loads((Path(path)/'train_subset.json').read_text())
        expected=PatchConfig(meta['area_fraction']).to_dict()
        if (meta['train_index_sha256']!=settings['train_index_sha256']
                or meta['train_subset_sha256']!=settings['train_subset_sha256'] or train['size']!=settings['train_samples']
                or train['seed']!=42 or cfg['optimization']!=expected or meta['optimizer_updates']!=500
                or meta['realized_area_fraction']!=meta['patch_side']**2/(224*224)
                or meta['source_variant']!='baseline-v1' or bool(meta.get('synthetic',False))!=settings['synthetic']):
            raise ValueError(f'Patch research training protocol mismatch: {path}; observed updates={meta.get("optimizer_updates")}, size={train.get("size")}, train_index={meta.get("train_index_sha256")}, train_subset={meta.get("train_subset_sha256")}, optimization={cfg.get("optimization")}')
        patches[(meta['source_model'],meta['area_fraction'])]={'path':str(Path(path).resolve()),'metadata':meta,
            'manifest_sha256':file_digest(Path(path)/'run_manifest.json'),'data_config':cfg['data_config']}
    targets={}
    for name in MODELS:
        r=registry['models'][name]
        model=None
        try:
            model,cfg,info=loader(r['model_run'],r['checkpoint'],'cpu')
            expected=info['training_metadata']['data']['index_sha256']
            if (info['model']!=name or info['variant']!='baseline-v1' or bool(info.get('synthetic',False))!=settings['synthetic']
                    or expected['train']!=settings['train_index_sha256'] or expected['validation']!=settings['validation_index_sha256']
                    or tuple(cfg['input_size'])!=(3,224,224)):
                raise ValueError(f'Baseline identity/frozen index/preprocessing mismatch: {name}')
            for area in AREAS:
                if patches[(name,area)]['data_config']!=cfg:raise ValueError(f'Patch source preprocessing differs from baseline {name}')
                if patches[(name,area)]['metadata']['source_checkpoint_sha256']!=info['checkpoint_sha256']:
                    raise ValueError(f'Patch source checkpoint differs from baseline {name}')
            targets[name]={'model_run':str(Path(r['model_run']).resolve()),'checkpoint':str(Path(r['checkpoint']).resolve()),'info':info,'data_config':cfg}
        finally:
            del model;gc.collect()
    descriptor={'schema':'stage5-transfer-matrix-v1','synthetic':settings['synthetic'],'settings':settings,
        'targets':targets,'patches':{f'{name}|{area:.2f}':p for (name,area),p in patches.items()},
        'output':str(output),'backup_root':str(backup_root),'subset_objects_sha256':canonical_hash(selection['objects']),
        'subset_manifest_sha256':file_digest(subset_path.parent/'run_manifest.json')}
    return {'descriptor':descriptor,'records':records,'selection':selection,'patches':patches,'targets':targets}


def validate_cell(run,context):
    cfg,rows,metrics=read_evaluation(run)
    key=(cfg['source']['source_model'],cfg['target']['model'],cfg['source']['area_fraction'])
    if key not in plan():raise ValueError('Unexpected matrix cell')
    source,target,area=key;settings=context['descriptor']['settings']
    patch=context['patches'][(source,area)];baseline=context['targets'][target]
    if (cfg['source']!=patch['metadata'] or cfg['patch_sha256']!=patch['metadata']['patch_sha256']
            or cfg['source']['source_checkpoint_sha256']!=context['targets'][source]['info']['checkpoint_sha256']
            or cfg['target']['checkpoint_sha256']!=baseline['info']['checkpoint_sha256']
            or cfg['target']['variant']!='baseline-v1' or cfg['target'].get('model_id')!=baseline['info'].get('model_id') or cfg['data_config']!=baseline['data_config']
            or cfg['subset_sha256']!=settings['subset_sha256'] or cfg['subset_file_sha256']!=settings['subset_file_sha256']
            or cfg['placement_seed']!=settings['placement_seed'] or cfg['batch_size']!=settings['batch_size']
            or bool(cfg['target'].get('synthetic',False))!=settings['synthetic']
            or json.loads((Path(run)/'subset.json').read_text())!=context['selection']):
        raise ValueError(f'Incompatible completed matrix cell {key}: {run}')
    recorded_indices=cfg['target'].get('training_metadata',{}).get('data',{}).get('index_sha256',{})
    if recorded_indices!={'train':settings['train_index_sha256'],'validation':settings['validation_index_sha256']}:
        raise ValueError('Recorded target frozen index metadata mismatch')
    if not settings['synthetic'] and cfg['target'].get('training_metadata',{}).get('commit',{}).get('sha256',{}).get('best_weights.pt')!=baseline['info']['checkpoint_sha256']:
        raise ValueError('Recorded target checkpoint publication mismatch')
    metadata=json.loads((Path(run)/'metadata.json').read_text())
    for field,value in {'source_model':source,'target_model':target,'area_fraction':area,
        'source_checkpoint_sha256':patch['metadata']['source_checkpoint_sha256'],
        'target_checkpoint_sha256':baseline['info']['checkpoint_sha256'],'patch_sha256':patch['metadata']['patch_sha256'],
        'subset_sha256':settings['subset_sha256'],'validation_index_sha256':settings['validation_index_sha256'],
        'placement_seed':settings['placement_seed']}.items():
        if metadata[field]!=value:raise ValueError('Evaluation metadata mismatch')
    return key,cfg,rows,metrics


def collect_existing(paths,context):
    cells={};clean={};skipped=[]
    for path in sorted({Path(p).resolve() for p in paths}):
        if not (path/'status.json').exists() and not (path/'run_manifest.json').exists():
            skipped.append(str(path));continue
        status=json.loads((path/'status.json').read_text())['state']
        if status in ('running','failed'):skipped.append(str(path));continue
        if status!='completed':raise ValueError(f'Unknown evaluation status: {path}')
        key,cfg,rows,metrics=validate_cell(path,context)
        if key in cells:raise ValueError(f'Duplicate completed cell {key}: {cells[key]} and {path}')
        signature=[(r['sample_id'],r['true_class'],r['clean_prediction']) for r in rows]
        target=key[1]
        if target in clean and clean[target]!=signature:raise ValueError('Target clean predictions changed across patches')
        clean[target]=signature;cells[key]=path
    return cells,skipped


def required_existing(context):
    expected=context['descriptor']['settings']['required_existing'];path=Path(expected['path'])
    key,cfg,_,metrics=validate_cell(path,context)
    if list(key)!=expected['key'] or cfg['run_id']!=path.name or cfg['patch_sha256']!=expected['patch_sha256']:
        raise ValueError('Required Nano evaluation identity mismatch')
    differences={k:{'expected':v,'actual':metrics.get(k)} for k,v in expected['metrics'].items() if metrics.get(k)!=v}
    if differences:raise ValueError(f'Required Nano evaluation metrics mismatch: {differences}')
    return path


def verify_inputs(context):
    d=context['descriptor'];s=d['settings']
    same_file(Path(s['validation_index']),s['validation_index_sha256']);same_file(Path(s['subset']),s['subset_file_sha256'])
    same_file(Path(s['subset']).parent/'run_manifest.json',d['subset_manifest_sha256'])
    verify(Path(s['subset']).parent,'subsets')
    for p in context['patches'].values():
        same_file(Path(p['path'])/'run_manifest.json',p['manifest_sha256']);verify(p['path'],'patches')
    for t in context['targets'].values():
        same_file(Path(t['checkpoint']),t['info']['checkpoint_sha256'])
        if t['info'].get('model_run_commit_sha256'):same_file(Path(t['model_run'])/'commit.json',t['info']['model_run_commit_sha256'])


def open_ledger(output,descriptor,matrix_run=None):
    identity=canonical_hash(descriptor);base=Path(output)/'matrix-runs';base.mkdir(parents=True,exist_ok=True)
    if matrix_run is None:
        candidates=[p for p in base.iterdir() if p.is_dir() and (p/'config.json').exists()
                    and json.loads((p/'config.json').read_text()).get('protocol_sha256')==identity]
        if len(candidates)>1:raise ValueError('Ambiguous matrix ledgers; pass --matrix-run')
        matrix_run=candidates[0] if candidates else None
    if matrix_run is not None:
        run=Path(matrix_run).resolve()
        cfg=json.loads((run/'config.json').read_text())
        if cfg['protocol_sha256']!=identity or cfg['protocol']!=descriptor:raise ValueError('Resume protocol differs')
        return run
    run=base/uuid.uuid4().hex;run.mkdir(exist_ok=False)
    write_json(run/'config.json',{'schema':'stage5-matrix-ledger-v1','protocol_sha256':identity,'protocol':descriptor,'provenance':code_provenance()})
    write_json(run/'progress.json',{'cells':{},'skipped_partial_runs':[]})
    write_json(run/'status.json',{'state':'prepared','started_utc':now()})
    return run


def complete_mirror(ledger,backup_root):
    """Finish an interrupted final backup from an already sealed source publication."""
    ledger=Path(ledger);backup_root=Path(backup_root)
    seal=json.loads((ledger/'matrix_manifest.json').read_text())
    if seal['schema']!='stage5-matrix-ledger-v1':raise ValueError('Foreign matrix publication')
    for name,digest in seal['sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe matrix manifest')
        same_file(ledger/name,digest)
    result=json.loads((ledger/'result.json').read_text())
    for path in [*result['evaluation_manifests'],result['report'],result['subset_bundle']]:verified_backup(path,backup_root)
    backup_export(result['export'],backup_root/'matrix-runs'/ledger.name/'exports'/Path(result['export']).name)
    mirror=backup_root/'matrix-runs'/ledger.name
    for name,digest in {**seal['sha256'],'matrix_manifest.json':file_digest(ledger/'matrix_manifest.json')}.items():
        target=mirror/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():same_file(target,digest)
        else:atomic_save(target,lambda p:shutil.copyfile(ledger/name,p))


def verify_finished(ledger,backup_root):
    ledger=Path(ledger)
    seal=json.loads((ledger/'matrix_manifest.json').read_text())
    for name,digest in seal['sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe matrix manifest')
        same_file(ledger/name,digest)
        same_file(Path(backup_root)/'matrix-runs'/ledger.name/name,digest)
    same_file(Path(backup_root)/'matrix-runs'/ledger.name/'matrix_manifest.json',file_digest(ledger/'matrix_manifest.json'))
    result=json.loads((ledger/'result.json').read_text())
    if json.loads((ledger/'status.json').read_text())['state']!='completed':raise ValueError('Matrix not completed')
    subset=Path(result['subset_bundle'])
    for path in (subset,Path(backup_root)/'subsets'/subset.name):
        same_file(path/'run_manifest.json',result['subset_manifest_sha256']);verify(path,'subsets')
    if len(result['evaluation_manifests'])!=48:raise ValueError('Completed matrix is missing cells')
    for run,digest in result['evaluation_manifests'].items():
        same_file(Path(run)/'run_manifest.json',digest);read_evaluation(run)
        destination=Path(backup_root)/'evaluations'/Path(run).name
        same_file(destination/'run_manifest.json',digest);read_evaluation(destination)
    report=Path(result['report']);same_file(report/'run_manifest.json',result['report_manifest_sha256']);verify(report,'reports')
    saved_report=Path(backup_root)/'reports'/report.name
    same_file(saved_report/'run_manifest.json',result['report_manifest_sha256']);verify(saved_report,'reports')
    verify_export(result['export']);verify_export(Path(backup_root)/'matrix-runs'/ledger.name/'exports'/Path(result['export']).name)
    same_file(Path(result['archive']),result['archive_sha256']);verify_zip(result['archive'],result['archive_entries'])
    same_file(Path(backup_root)/'matrix-runs'/ledger.name/'results.zip',result['archive_sha256'])
    same_file(ledger/'upload'/'results.zip',result['archive_sha256'])
    return result


def run_matrix(settings,registry,output,backup_root,*,matrix_run=None,preflight_only=False,loader=classifier,evaluator=evaluate_patch,reporter=build_report):
    output,backup_root=Path(output).resolve(),Path(backup_root).resolve()
    context=preflight(settings,registry,output,backup_root,loader)
    # Lock only output bookkeeping AFTER read-only input/path validation.
    with exclusive_lock(output/'.matrix.lock'):
        required=required_existing(context)
        paths=list((output/'evaluations').iterdir()) if (output/'evaluations').exists() else []
        paths=[p for p in paths if p.is_dir()]+[required]
        cells,partial=collect_existing(paths,context)
        if preflight_only:return {'preflight':'passed','completed':len(cells),'missing':[key_string(k) for k in plan() if k not in cells]}
        if settings['device']=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required for execution; CPU preflight is available')
        ledger=open_ledger(output,context['descriptor'],matrix_run)
        if json.loads((ledger/'status.json').read_text())['state']=='completed' and (ledger/'matrix_manifest.json').exists():
            complete_mirror(ledger,backup_root)
            return verify_finished(ledger,backup_root)
        seed_everything(settings['placement_seed'])  # Match the existing Stage 5 evaluate/transfer CLI.
        progress=json.loads((ledger/'progress.json').read_text())
        # A committed cell may not disappear silently: restore only an entirely missing local copy.
        for item in progress['cells'].values():
            path=Path(item['run'])
            if not path.exists():
                saved=backup_root/'evaluations'/path.name
                same_file(saved/'run_manifest.json',item['manifest_sha256'])
                verified_backup(saved,output);paths.append(path)
            else:same_file(path/'run_manifest.json',item['manifest_sha256'])
        cells,partial=collect_existing(paths,context)
        progress['skipped_partial_runs']=partial
        def persist(key,run):
            validate_cell(run,context)
            destination=verified_backup(run,backup_root)
            progress['cells'][key_string(key)]={'run':str(Path(run).resolve()),'manifest_sha256':file_digest(Path(run)/'run_manifest.json'),'backup':str(destination.resolve())}
            write_json(ledger/'progress.json',progress)
            # Durable prefix: only owned bookkeeping files are atomically refreshed.
            mirror=backup_root/'matrix-runs'/ledger.name;mirror.mkdir(parents=True,exist_ok=True)
            for name in ('config.json','progress.json','status.json'):
                if name=='config.json' and (mirror/name).exists():same_file(mirror/name,file_digest(ledger/name))
                else:atomic_save(mirror/name,lambda p:shutil.copyfile(ledger/name,p))
        try:
            write_json(ledger/'status.json',{'state':'running','updated_utc':now()})
            subset_bundle=Path(settings['subset']).parent
            verified_backup(subset_bundle,backup_root)
            for key,run in cells.items():persist(key,run)
            for target in MODELS:
                missing=[k for k in plan() if k[1]==target and k not in cells]
                if not missing:continue
                model=None
                try:
                    expected=context['targets'][target]
                    model,cfg,info=loader(expected['model_run'],expected['checkpoint'],settings['device'])
                    if cfg!=expected['data_config'] or info!=expected['info']:raise ValueError('Model metadata changed after preflight')
                    info={**info,'validation_index':str(Path(settings['validation_index']).resolve()),'stage5_subset':str(Path(settings['subset']).resolve())}
                    data=dataset(settings['root'],context['records'],rgb_transform(cfg))
                    for key in missing:
                        verify_inputs(context)
                        patch=context['patches'][(key[0],key[2])]['path']
                        run=evaluator(model,data,context['selection'],info,cfg,patch,output,batch_size=settings['batch_size'],placement_seed=settings['placement_seed'],subset_file_sha256=settings['subset_file_sha256'])
                        actual,_,rows,_=validate_cell(run,context)
                        if actual!=key:raise ValueError('Evaluator returned another cell')
                        signature=[(r['sample_id'],r['true_class'],r['clean_prediction']) for r in rows]
                        for other,other_path in cells.items():
                            if other[1]==target:
                                _,_,previous,_=validate_cell(other_path,context)
                                if signature!=[(r['sample_id'],r['true_class'],r['clean_prediction']) for r in previous]:raise ValueError('Clean target predictions changed')
                                break
                        cells[key]=Path(run);persist(key,run)
                        print(f'COMPLETED {key_string(key)} {len(cells)}/48 {run}',flush=True)
                finally:
                    del model;gc.collect()
                    if settings['device']=='cuda':torch.cuda.empty_cache()
            if set(cells)!=set(plan()):raise ValueError('Matrix coverage incomplete')
            verify_inputs(context)
            ordered=[cells[k] for k in plan()]
            # Reuse an already verified final export if interruption occurred during packaging.
            final_path=ledger/'final.json'
            if final_path.exists():
                final=json.loads(final_path.read_text());report_run,export=Path(final['report']),Path(final['export'])
                verify(report_run,'reports');verify_export(export)
                same_file(report_run/'run_manifest.json',final['report_manifest_sha256'])
                same_file(export/'export_manifest.json',final['export_manifest_sha256'])
            else:
                report_run,export=reporter(ordered,[p['path'] for p in context['patches'].values()],output,ledger,context['descriptor'])
                write_json(final_path,{'report':str(report_run),'export':str(export),'report_manifest_sha256':file_digest(report_run/'run_manifest.json'),'export_manifest_sha256':file_digest(export/'export_manifest.json')})
            verified_backup(report_run,backup_root)
            backup_export(export,backup_root/'matrix-runs'/ledger.name/'exports'/export.name)
            archive=ledger/'results.zip'
            snapshot={'cells':{k:progress['cells'][k] for k in sorted(progress['cells'])}}
            snapshot_path=ledger/'completed_progress.json'
            if snapshot_path.exists():
                if json.loads(snapshot_path.read_text())!=snapshot:raise ValueError('Committed progress snapshot differs')
            else:write_json(snapshot_path,snapshot)
            entries=package_results(archive,[subset_bundle,*ordered,report_run],export,[ledger/'config.json',snapshot_path,final_path])
            result={'state':'completed','cells':48,'subset_bundle':str(subset_bundle),'subset_manifest_sha256':file_digest(subset_bundle/'run_manifest.json'),'report':str(report_run),'report_manifest_sha256':file_digest(report_run/'run_manifest.json'),
                'export':str(export),'archive':str(archive),'archive_sha256':file_digest(archive),'archive_entries':entries,
                'evaluation_manifests':{str(p):file_digest(p/'run_manifest.json') for p in ordered}}
            write_json(ledger/'result.json',result)
            write_json(ledger/'status.json',{'state':'completed','finished_utc':now()})
            mirror=backup_root/'matrix-runs'/ledger.name
            for name in ('config.json','progress.json','completed_progress.json','final.json','result.json','status.json','results.zip'):
                target=mirror/name
                if target.exists() and name not in ('status.json',):same_file(target,file_digest(ledger/name))
                else:atomic_save(target,lambda p:shutil.copyfile(ledger/name,p))
            package=ledger/'upload';package.mkdir(exist_ok=True)
            # A hard link adds no second local archive payload; uploads remain explicit/user-controlled.
            if not (package/'results.zip').exists():os.link(archive,package/'results.zip')
            metadata={'id':settings['kaggle_dataset'],'title':'VisDrone Stage 5 Patch Transfer Matrix v1','licenses':[{'name':'other'}],'isPrivate':True}
            if (package/'dataset-metadata.json').exists():
                if json.loads((package/'dataset-metadata.json').read_text())!=metadata:raise ValueError('Upload metadata changed; refusing overwrite')
            else:write_json(package/'dataset-metadata.json',metadata)
            names=['config.json','progress.json','completed_progress.json','final.json','result.json','status.json','results.zip','upload/dataset-metadata.json']
            write_json(ledger/'matrix_manifest.json',{'schema':'stage5-matrix-ledger-v1','sha256':{name:file_digest(ledger/name) for name in names}})
            for name in ('upload/dataset-metadata.json','matrix_manifest.json'):
                (mirror/name).parent.mkdir(parents=True,exist_ok=True)
                if (mirror/name).exists():same_file(mirror/name,file_digest(ledger/name))
                else:atomic_save(mirror/name,lambda p:shutil.copyfile(ledger/name,p))
            return verify_finished(ledger,backup_root)
        except BaseException as error:
            if (ledger/'matrix_manifest.json').exists():raise  # Published results stay immutable; fail closed.
            write_json(ledger/'status.json',{'state':'failed','finished_utc':now(),'error':str(error),'completed_cells':len(cells)})
            (ledger/'traceback.txt').write_text(traceback.format_exc())
            mirror=backup_root/'matrix-runs'/ledger.name;mirror.mkdir(parents=True,exist_ok=True)
            for name in ('status.json','traceback.txt'):
                atomic_save(mirror/name,lambda p:shutil.copyfile(ledger/name,p))
            raise


def add_arguments(parser):
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--registry',type=Path)
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/stage5-transfer'))
    parser.add_argument('--backup-root',type=Path,default=Path('/kaggle/working/stage5-transfer-backup'))
    parser.add_argument('--matrix-run',type=Path)
    parser.add_argument('--preflight-only',action='store_true')


def execute(args):
    settings=json.loads(args.config.read_text())
    registry=json.loads(args.registry.read_text()) if args.registry else discover_registry(settings)
    result=run_matrix(settings,registry,args.output,args.backup_root,matrix_run=args.matrix_run,preflight_only=args.preflight_only)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);add_arguments(parser);execute(parser.parse_args())
