"""240-cell assembly: 96 verified imports, 144 patched-only target evaluations."""
import gc
import json
from pathlib import Path
import shutil
import traceback
import torch
from attacks.data import dataset
from attacks.preprocessing import rgb_transform
from attacks.patch_cli import classifier
from attacks.patch_training import load_patch
from attacks.patch_io import now
from attacks.matrix_storage import exclusive_lock, same_file
from defenses.patch_artifacts import safe_path
from defenses.transfer_artifacts import create, seal, verify, copy_publication, backup_bundle, package
from defenses.transfer_inputs import preflight, protect, plan, key_string, provenance_kind, verify_current, INDICES
from defenses.transfer_protocol import make_protocol, cell_record, validate_matrix
from defenses.transfer_evaluation import publish_cache, read_cache, import_cell, evaluate_fixed
from defenses.transfer_report import build_report, validate_report
from defenses.transfer_parity import read_cache_parity, runtime_record
from defenses.transfer_identity import read_identity_parity
from training.checkpoint import write_json, atomic_save
from training.consistency import file_digest
from training.run import seed_everything
from training.storage import check_separate


def collect(output,protocol):
    cells={};caches={}
    for kind in ('cells','clean-caches'):
        for path in sorted((Path(output)/kind).glob('*')):
            if not (path/'config.json').is_file():continue
            cfg=json.loads((path/'config.json').read_text())
            if cfg.get('protocol_sha256')!=protocol['sha256']:continue
            status=json.loads((path/'status.json').read_text())['state']
            if status in ('running','failed') and not (path/'run_manifest.json').exists():continue
            if kind=='cells':
                cell=cell_record(path,protocol);key=cell['key']
                if key in cells:raise ValueError('Duplicate compatible completed condition')
                cells[key]=cell
            else:
                cfg,_=read_cache(path,protocol);key=(cfg['target_model'],cfg['defense_index'])
                if key in caches:raise ValueError('Duplicate compatible clean cache')
                caches[key]=path
    return cells,caches


def open_session(output,protocol,requested=None,cache_parity_sha256=None,identity_parity_sha256=None):
    base=Path(output)/'sessions'
    if requested is None:
        candidates=[p for p in base.glob('*') if (p/'config.json').is_file()
            and json.loads((p/'config.json').read_text()).get('protocol_sha256')==protocol['sha256']]
        if len(candidates)>1:raise ValueError('Ambiguous protected sessions; pass --session')
        requested=candidates[0] if candidates else None
    if requested is not None:
        run=Path(requested).resolve()
        cfg=json.loads((run/'config.json').read_text())
        if (run.parent!=base or cfg['protocol']!=protocol
                or cfg.get('cache_parity_manifest_sha256')!=cache_parity_sha256
                or cfg.get('identity_parity_manifest_sha256')!=identity_parity_sha256):
            raise ValueError('Resume protocol/path/cache-parity/Identity parity result differs')
        return run
    return create(output,'sessions',{'protocol':protocol,'protocol_sha256':protocol['sha256'],
                                     'cache_parity_manifest_sha256':cache_parity_sha256,
                                     'identity_parity_manifest_sha256':identity_parity_sha256})


def verify_session(session,root=None,recompute=True):
    session=Path(session);root=Path(root) if root is not None else session.parent.parent
    seal_data=json.loads((session/'final_manifest.json').read_text())
    required={'config.json','progress.json','publications.json','result.json','status.json'}
    if seal_data.get('schema')!='protected-session-v1' or set(seal_data['sha256'])!=required:
        raise ValueError('Incomplete protected session seal')
    for name,digest in seal_data['sha256'].items():same_file(safe_path(session,name),digest)
    if json.loads((session/'status.json').read_text())['state']!='completed':raise ValueError('Session not completed')
    result=json.loads((session/'result.json').read_text());cfg=json.loads((session/'config.json').read_text())
    matrix=safe_path(root,result['matrix']);same_file(matrix/'run_manifest.json',result['matrix_manifest_sha256'])
    protocol,cells,caches=validate_matrix(matrix,root)
    if 'clean_cache_validation' in protocol['descriptor']:
        matrix_cfg=json.loads((matrix/'config.json').read_text())
        if (cfg.get('cache_parity_manifest_sha256')!=matrix_cfg['cache_parity_manifest_sha256']
                or result.get('cache_parity_manifest_sha256')!=matrix_cfg['cache_parity_manifest_sha256']):
            raise ValueError('Session/cache-parity publication binding differs')
    if 'identity_validation' in protocol['descriptor']:
        identity_sha=json.loads((matrix/'config.json').read_text())['identity_parity_manifest_sha256']
        if cfg.get('identity_parity_manifest_sha256')!=identity_sha or result.get('identity_parity_manifest_sha256')!=identity_sha:
            raise ValueError('Session Identity parity binding differs')
    samples=protocol['descriptor']['inputs']['baseline']['settings']['samples']
    if (cfg['protocol']!=protocol or cfg['protocol_sha256']!=protocol['sha256'] or result.get('cells')!=240
            or result.get('state')!='completed' or result.get('reused')!=96 or result.get('new')!=144
            or result.get('predictions')!=240*samples or result.get('new_predictions')!=144*samples
            or result.get('per_class_rows')!=2400 or result.get('session')!=f'sessions/{cfg["run_id"]}'
            or result.get('archive')!=f'sessions/{cfg["run_id"]}/results.zip'):
        raise ValueError('Session points to another protocol/matrix')
    report=safe_path(root,result['report']);same_file(report/'run_manifest.json',result['report_manifest_sha256'])
    report_cfg=verify(report,'reports')
    if report_cfg['protocol_sha256']!=protocol['sha256']:raise ValueError('Foreign report')
    validate_report(report,cells,recompute=recompute)
    publications=json.loads((session/'publications.json').read_text())
    if (set(publications)!={'matrix','matrix_manifest_sha256','report','report_manifest_sha256'}
            or any(result.get(k)!=v for k,v in publications.items())):raise ValueError('Publication pointers differ')
    progress=json.loads((session/'progress.json').read_text())
    expected_cells={key_string(c['key']):{'path':f'cells/{Path(c["run"]).name}',
        'manifest_sha256':c['manifest_sha256']} for c in cells}
    expected_caches={f'{json.loads((p/"config.json").read_text())["target_model"]}|{json.loads((p/"config.json").read_text())["defense_index"]}':
        {'path':f'clean-caches/{p.name}','manifest_sha256':file_digest(p/'run_manifest.json')} for p in caches}
    if progress!={'cells':expected_cells,'caches':expected_caches}:raise ValueError('Final progress coverage differs')
    same_file(session/'results.zip',result['archive_sha256'])
    expected=package(session/'results.zip',[Path(c['run']) for c in cells]+caches+[matrix,report])
    if expected!=result['archive_entries'] or result['unpacked_manifest_sha256']!=expected['manifest.json']:
        raise ValueError('ZIP contents differ from publications')
    return result


def mirror_session(session,backup):
    session=Path(session);backup=Path(backup)
    check_separate(session,backup)
    result=verify_session(session,recompute=False)
    root=session.parent.parent
    protocol,cells,caches=validate_matrix(root/result['matrix'])
    for source in [Path(c['run']) for c in cells]+caches+[root/result['matrix'],root/result['report']]:backup_bundle(source,backup)
    destination=safe_path(backup,f'sessions/{session.name}')
    if destination.exists():
        if (destination/'config.json').exists():same_file(destination/'config.json',file_digest(session/'config.json'))
        elif any(destination.iterdir()):raise ValueError('Unowned partial session mirror')
    destination.mkdir(parents=True,exist_ok=True)
    final=json.loads((session/'final_manifest.json').read_text())
    for name,digest in {**final['sha256'],'results.zip':result['archive_sha256'],
                        'final_manifest.json':file_digest(session/'final_manifest.json')}.items():
        path=destination/name
        if path.exists():same_file(path,digest)
        else:atomic_save(path,lambda p:shutil.copyfile(session/name,p))
    verify_session(destination,root=backup,recompute=False)
    return destination


def evaluate_matrix(settings,registry,options,output,backup,*,session=None,loader=classifier,evaluator=evaluate_fixed,
                    cache_parity=None,identity_parity=None):
    output,backup=Path(output).resolve(),Path(backup).resolve()
    protect(settings,registry,options,output,backup)
    with exclusive_lock(output/'.protected.lock'):
        context=preflight(settings,registry,options,output,backup,loader)
        protocol=make_protocol(context)
        if cache_parity is None:
            raise ValueError('Full compatible clean-cache parity is required before matrix/resume; run cache-parity')
        read_cache_parity(cache_parity,protocol,actual_runtime=runtime_record(settings['device']))
        parity_sha=file_digest(Path(cache_parity)/'run_manifest.json')
        if identity_parity is None:raise ValueError('Successful Identity parity is required before matrix/resume')
        read_identity_parity(identity_parity,protocol,actual_runtime=runtime_record(settings['device']))
        identity_sha=file_digest(Path(identity_parity)/'run_manifest.json')
        session=open_session(output,protocol,session,parity_sha,identity_sha)
        if (session/'final_manifest.json').exists():
            result=verify_session(session);mirror_session(session,backup);return result
        try:
            backup_bundle(cache_parity,backup)
            backup_bundle(identity_parity,backup)
            write_json(session/'status.json',{'state':'running','updated_utc':now()})
            # Missing whole committed bundles can be restored; existing corruption is never replaced.
            if (session/'progress.json').exists():
                progress=json.loads((session/'progress.json').read_text())
                for entry in [*progress['cells'].values(),*progress['caches'].values()]:
                    path=safe_path(output,entry['path'])
                    if not path.exists():
                        saved=safe_path(backup,entry['path']);same_file(saved/'run_manifest.json',entry['manifest_sha256'])
                        backup_bundle(saved,output)
                    same_file(path/'run_manifest.json',entry['manifest_sha256'])
            cells,caches=collect(output,protocol)
            progress={'cells':{},'caches':{}}
            def persist(kind,key,path):
                backup_bundle(path,backup)
                progress[kind][key]={'path':f'{"cells" if kind=="cells" else "clean-caches"}/{Path(path).name}',
                                     'manifest_sha256':file_digest(Path(path)/'run_manifest.json')}
                write_json(session/'progress.json',progress)
                mirror=backup/'sessions'/session.name;mirror.mkdir(parents=True,exist_ok=True)
                if (mirror/'config.json').exists():same_file(mirror/'config.json',file_digest(session/'config.json'))
                else:
                    if any(mirror.iterdir()):raise ValueError('Unowned partial session backup')
                    atomic_save(mirror/'config.json',lambda p:shutil.copyfile(session/'config.json',p))
                write_json(mirror/'progress.json',progress)
            for key,cell in cells.items():persist('cells',key_string(key),cell['run'])
            for key,run in caches.items():persist('caches',f'{key[0]}|{key[1]}',run)
            for key,rows in context['cache_rows'].items():
                if key not in caches:
                    caches[key]=publish_cache(output,protocol,*key,rows);persist('caches',f'{key[0]}|{key[1]}',caches[key])
            # Import ALL 96 required histories before any new model evaluation.
            for key in plan():
                if provenance_kind(key)=='new_off_diagonal_defense' or key in cells:continue
                run=import_cell(key,context,protocol,output);cells[key]=cell_record(run,protocol)
                persist('cells',key_string(key),run)
            seed_everything(42)
            device=settings['device']
            if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required for new research evaluations')
            for target in ('convnext_nano','tinyvit','convnext_base','vit_base'):
                missing=[k for k in plan() if k[1]==target and k not in cells]
                if not missing:continue
                info=context['baseline']['targets'][target];model=None
                try:
                    verify_current(context,images=True)
                    model,cfg,metadata=loader(info['model_run'],info['checkpoint'],device)
                    if cfg!=info['data_config'] or metadata!=info['info']:raise ValueError('Target changed after preflight')
                    data=dataset(settings['root'],context['baseline']['records'],rgb_transform(cfg))
                    for key in missing:
                        if provenance_kind(key)!='new_off_diagonal_defense':raise ValueError('Missing required historical cell cannot be recomputed')
                        verify_current(context)
                        patch,source=load_patch(context['baseline']['patches'][(key[0],key[2])]['path'])
                        if source['source_model']!=key[0]:raise ValueError('Wrong source patch selected')
                        run=evaluator(key,model,data,context,protocol,caches[(target,key[3])],patch,output)
                        verify_current(context)
                        cell=cell_record(run,protocol)
                        if cell['key']!=key:raise ValueError('Evaluator returned another directed condition')
                        cells[key]=cell;persist('cells',key_string(key),run)
                        print(f'COMPLETED {key_string(key)} {len(cells)}/240',flush=True)
                finally:
                    del model;gc.collect()
                    if device=='cuda':torch.cuda.empty_cache()
            if set(cells)!=set(plan()):raise ValueError('Incomplete protected matrix')
            verify_current(context,images=True)
            ordered=[cells[k] for k in plan()]
            if (session/'publications.json').exists():
                publications=json.loads((session/'publications.json').read_text())
                matrix=safe_path(output,publications['matrix']);report=safe_path(output,publications['report'])
                same_file(matrix/'run_manifest.json',publications['matrix_manifest_sha256']);validate_matrix(matrix)
                same_file(report/'run_manifest.json',publications['report_manifest_sha256']);verify(report,'reports')
                validate_report(report,ordered)
            else:
                matrix=create(output,'matrices',{'protocol':protocol,'cache_parity_manifest_sha256':parity_sha,
                    'identity_parity_manifest_sha256':identity_sha})
                copy_publication(identity_parity,matrix/'identity_parity')
                copy_publication(cache_parity,matrix/'cache_parity')
                write_json(matrix/'inventory.json',[{'key':list(c['key']),'path':f'cells/{Path(c["run"]).name}',
                    'manifest_sha256':c['manifest_sha256'],'provenance_kind':provenance_kind(c['key'])} for c in ordered])
                write_json(matrix/'cache_inventory.json',[{'target_model':k[0],'defense_index':k[1],
                    'path':f'clean-caches/{p.name}','manifest_sha256':file_digest(p/'run_manifest.json')} for k,p in sorted(caches.items())])
                source_screen=Path(context['screening_root'])/'screenings'/options['screening_id']
                copy_publication(source_screen,matrix/'history_screening')
                source_manifest=Path(context['screening_root'])/'reports'/options['report_id']/'run_manifest.json'
                atomic_save(matrix/'history_report_manifest.json',lambda p:shutil.copyfile(source_manifest,p))
                validate_matrix(matrix,sealed=False);seal(matrix);validate_matrix(matrix)
                report=build_report(ordered,output,protocol)
                publications={'matrix':f'matrices/{matrix.name}','matrix_manifest_sha256':file_digest(matrix/'run_manifest.json'),
                              'report':f'reports/{report.name}','report_manifest_sha256':file_digest(report/'run_manifest.json')}
                write_json(session/'publications.json',publications)
            backup_bundle(matrix,backup);backup_bundle(report,backup)
            entries=package(session/'results.zip',[Path(c['run']) for c in ordered]+list(caches.values())+[matrix,report])
            result={**publications,'state':'completed','cells':240,'reused':96,'new':144,
                'cache_parity_manifest_sha256':parity_sha,'identity_parity_manifest_sha256':identity_sha,
                'predictions':240*settings['samples'],'per_class_rows':2400,'new_predictions':144*settings['samples'],
                'session':f'sessions/{session.name}','archive':f'sessions/{session.name}/results.zip',
                'archive_sha256':file_digest(session/'results.zip'),'archive_entries':entries,
                'unpacked_manifest_sha256':entries['manifest.json']}
            write_json(session/'result.json',result);write_json(session/'status.json',{'state':'completed','finished_utc':now()})
            write_json(session/'final_manifest.json',{'schema':'protected-session-v1','sha256':{
                name:file_digest(session/name) for name in ('config.json','progress.json','publications.json','result.json','status.json')}})
            verify_session(session,recompute=False);mirror_session(session,backup)
            return result
        except BaseException as error:
            if not (session/'final_manifest.json').exists():
                write_json(session/'status.json',{'state':'failed','finished_utc':now(),'error':str(error)})
                write_json(session/'failure.json',{'traceback':traceback.format_exc()})
            raise


def generate_report(matrix,output,root=None):
    """New unique report publication, no model/checkpoint/data access or GPU inference."""
    protocol,cells,_=validate_matrix(matrix,root)
    return build_report(cells,output,protocol)
