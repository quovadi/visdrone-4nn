"""Explicit compatibility contracts and portable assembled matrix verification."""
import json
import importlib.metadata
from pathlib import Path
import torch
from attacks.data import canonical_hash
from attacks.adversarial_patch import MODELS
from attacks.matrix_storage import same_file
from defenses.patch_artifacts import verify_bundle
from defenses.transfer_inputs import INDICES, plan, key_string, provenance_kind
from defenses.transfer_artifacts import verify, tree_digest
from defenses.transfer_evaluation import read_cell, read_cache
from training.consistency import file_digest
from defenses.patch_artifacts import safe_path


def make_protocol(context):
    inputs = context['inputs']
    contracts = {}
    for (target,index), rows in context['cache_rows'].items():
        info = context['baseline']['targets'][target]
        contracts[f'{target}|{index}'] = {'target_model': target, 'checkpoint_sha256': info['info']['checkpoint_sha256'],
            'model_id': info['info']['model_id'], 'data_config': info['data_config'],
            'subset_sha256': context['settings']['subset_sha256'],
            'source_images_sha256': canonical_hash(inputs['source_image_sha256']),
            'defense': inputs['historical_grid'][index], 'precision': 'fp32',
            'preprocessing_sha256': file_digest(Path(__file__).parent/'preprocessing.py'),
            'prediction_sha256': canonical_hash(rows), 'historical_origins': context['cache_origins'][(target,index)],
            'numerics': {'runtime': {p: importlib.metadata.version(p) for p in ('torch','torchvision','timm','numpy','Pillow')},
                         'cuda_runtime': torch.version.cuda, 'deterministic': True, 'tf32': False,
                         'device_name': inputs['cache_hardware'][target]}}
    descriptor = {'schema': 'protected-patch-transfer-protocol-v1', 'evaluation_version': 3,
        'clean_cache_validation': {'version': 1, 'conditions': 16, 'samples_per_condition': context['settings']['samples'],
            'predictions': 16*context['settings']['samples'], 'batch_size': context['settings']['batch_size'],
            'precision': 'fp32', 'deterministic': True, 'warn_only': False, 'tf32': False},
        'prediction_diagnostics': 'committed-csv-prefix-v1',
        'identity_validation': {'version':1,'diagonal_conditions':12,'off_diagonal_conditions':36,
            'clean_predictions':4*context['settings']['samples'],'patched_predictions':36*context['settings']['samples']},
        'reused_evaluation_version': 2, 'inputs': inputs, 'defense_indices': list(INDICES),
        'synthetic': context['settings']['synthetic'], 'clean_contracts': contracts,
        'original_rows_sha256': {key_string((*k,0)): canonical_hash(v['rows']) for k,v in context['original'].items()},
        'bootstrap': {'seed':42,'repeats':context['options']['bootstrap_repeats'],'confidence':.95,
            'unit':'source image','weights':'same multinomial image weights across all 240 conditions',
            'aggregate':'equal weight per constituent source-target-area scenario, no undefined scenarios dropped'},
        'metric_definition':'primary baseline-clean-correct; common-correct is secondary; delta=defended-minus-baseline',
        'implementation_sha256': {p.name:file_digest(p) for p in sorted(Path(__file__).parent.glob('transfer_*.py'))},
        'read_locations': {'original':context['historical_root'],'screening':context['screening_root']}}
    return {'descriptor': descriptor, 'sha256': canonical_hash(descriptor)}


def cell_record(run, protocol):
    cfg,rows,metrics,timing = read_cell(run,protocol)
    return {'run':str(Path(run).resolve()), 'key':tuple(cfg['key']), 'config':cfg, 'rows':rows,
            'metrics':metrics,'timing':timing,'manifest_sha256':file_digest(Path(run)/'run_manifest.json')}


def validate_matrix(run, root=None, sealed=True):
    run=Path(run)
    cfg=verify(run,'matrices') if sealed else json.loads((run/'config.json').read_text())
    protocol=cfg['protocol'];d=protocol['descriptor']
    if protocol['sha256']!=canonical_hash(d) or d['evaluation_version']!=3 or tuple(d['defense_indices'])!=INDICES:
        raise ValueError('Protected matrix protocol mismatch')
    root=Path(root) if root is not None else run.parent.parent
    if 'clean_cache_validation' in d:
        from defenses.transfer_parity import read_cache_parity
        same_file(run/'cache_parity'/'run_manifest.json',cfg['cache_parity_manifest_sha256'])
        read_cache_parity(run/'cache_parity',protocol)
    if 'identity_validation' in d:
        from defenses.transfer_identity import read_identity_parity
        same_file(run/'identity_parity'/'run_manifest.json',cfg['identity_parity_manifest_sha256'])
        read_identity_parity(run/'identity_parity',protocol)
    entries=json.loads((run/'inventory.json').read_text())
    if [tuple(e['key']) for e in entries]!=plan():
        raise ValueError('Incomplete/reordered 240-cell grid')
    original_files=d['inputs']['original_files']
    if tree_digest(original_files)!=d['inputs']['original_tree_sha256']:
        raise ValueError('Original input inventory digest differs')
    if not d['synthetic']:
        from defenses.transfer_inputs import DEFAULT_CONFIG
        pins=json.loads(DEFAULT_CONFIG.read_text())
        if (d['inputs']['original_tree_sha256']!=pins['matrix_tree_sha256'] or len(original_files)!=pins['matrix_files']
                or d['inputs']['screening_protocol_sha256']!=pins['screening_protocol_sha256']
                or d['inputs']['screening_manifest_sha256']!=pins['screening_manifest_sha256']
                or d['inputs']['report_manifest_sha256']!=pins['report_manifest_sha256']):
            raise ValueError('Published research historical pins differ')
    history_cfg=verify_bundle(run/'history_screening','screenings')
    original_screen_sha=d['inputs']['screening_manifest_sha256']
    same_file(run/'history_screening'/'run_manifest.json',original_screen_sha)
    old=history_cfg['protocol']
    if old['sha256']!=d['inputs']['screening_protocol_sha256'] or canonical_hash(old['descriptor'])!=old['sha256']:
        raise ValueError('Embedded screening protocol mismatch')
    same_file(run/'history_report_manifest.json',d['inputs']['report_manifest_sha256'])
    old_entries=json.loads((run/'history_screening'/'inventory.json').read_text())
    expected_old=[(f'{name}|{area:.2f}',index) for name in MODELS for area in (.05,.10,.15) for index in range(15)]
    if [(e['scenario'],e['defense_index']) for e in old_entries]!=expected_old:
        raise ValueError('Embedded v2 inventory is incomplete/ambiguous')
    old_refs={(r['scenario'],r['defense_index']):r['manifest_sha256'] for r in old_entries}
    caches={};cache_entries=json.loads((run/'cache_inventory.json').read_text())
    expected={(name,i) for name in MODELS for i in INDICES if i}
    if len(cache_entries)!=16 or {(r['target_model'],r['defense_index']) for r in cache_entries}!=expected:
        raise ValueError('Incomplete or duplicate clean cache inventory')
    for e in cache_entries:
        path=safe_path(root,e['path'])
        if Path(e['path']).parts!=('clean-caches',path.name):raise ValueError('Unsafe cache layout')
        same_file(path/'run_manifest.json',e['manifest_sha256'])
        cache_cfg,rows=read_cache(path,protocol)
        key=(e['target_model'],e['defense_index'])
        if (cache_cfg['target_model'],cache_cfg['defense_index'])!=key:raise ValueError('Cache inventory identity mismatch')
        caches[key]=(e,rows)
    cells=[];counts={k:0 for k in ('historical_identity','historical_diagonal_defense','new_off_diagonal_defense')}
    clean_signatures={};baseline_signatures={};diagonal_rows={}
    for e in entries:
        path=safe_path(root,e['path'])
        if Path(e['path']).parts!=('cells',path.name):raise ValueError('Unsafe cell inventory layout')
        same_file(path/'run_manifest.json',e['manifest_sha256'])
        cell=cell_record(path,protocol);key=cell['key'];cc=cell['config']
        if list(key)!=e['key'] or e['provenance_kind']!=provenance_kind(key):raise ValueError('Cell inventory mismatch')
        counts[e['provenance_kind']]+=1
        signature=[(r['sample_id'],r['true_class'],r['baseline_clean'],r['baseline_fixed']) for r in cell['rows']]
        if key[:3] in baseline_signatures and signature!=baseline_signatures[key[:3]]:
            raise ValueError('Cross-defense baselines differ')
        baseline_signatures[key[:3]]=signature
        cs=[(r['sample_id'],r['true_class'],r['baseline_clean'],r['defended_clean']) for r in cell['rows']]
        if key[3]:
            cache_ref,cache_rows=caches[(key[1],key[3])]
            if cs!=[(r['sample_id'],r['true_class'],r['baseline_clean'],r['defended_clean']) for r in cache_rows]:
                raise ValueError('Defended-clean cache differs across source/area')
            if key[0]!=key[1] and cc['cache_manifest_sha256']!=cache_ref['manifest_sha256']:
                raise ValueError('Cell references another cache publication')
        if key[3]==0:
            history=json.loads((path/'history'/'config.json').read_text())
            name=f'evaluations/{history["run_id"]}/run_manifest.json'
            if original_files.get(name)!=cc['original_manifest_sha256']:
                raise ValueError('Reused Identity not bound to pinned original file tree')
        elif key[0]==key[1]:
            expected_sha=old_refs.get((f'{key[1]}|{key[2]:.2f}',key[3]))
            same_file(path/'history'/'run_manifest.json',expected_sha)
            diagonal_rows[(key[1],key[2],key[3])]=cell['rows']
        cells.append(cell)
    if counts!={'historical_identity':48,'historical_diagonal_defense':48,'new_off_diagonal_defense':144}:
        raise ValueError('Protected reuse/new accounting differs')
    for (target,index),(entry,cache_rows) in caches.items():
        origins=d['clean_contracts'][f'{target}|{index}']['historical_origins']
        if len(origins)!=3 or {o['cell'][2] for o in origins}!={.05,.10,.15}:raise ValueError('Incomplete cache origins')
        for origin in origins:
            s,t,a,i=origin['cell']
            if s!=t or (t,i)!=(target,index):raise ValueError('Foreign cache origin')
            referenced=next(c for c in cells if c['key']==(s,t,a,i))
            historical_sha=d['inputs']['historical_defenses']['|'.join((s,t,f'{a:.2f}',str(i)))]
            if origin['manifest_sha256']!=historical_sha:
                raise ValueError('Cache historical origin SHA mismatch')
            previous=json.loads((Path(referenced['run'])/'history'/'config.json').read_text())
            if previous['run_id']!=origin['run_id']:raise ValueError('Cache references another historical run UUID')
    return protocol,cells,[safe_path(root,e['path']) for e in cache_entries]
