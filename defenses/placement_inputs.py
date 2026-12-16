"""Pinned historical publication, frozen cohort and current classifier compatibility."""
import copy
import json
import torch
from pathlib import Path
from PIL import Image
from attacks.data import canonical_hash
from attacks.patch_data import validation_population
from attacks.patch_matrix import discover_registry
from attacks.patch_cli import classifier
from attacks.patch_training import load_patch
from attacks.adversarial_patch import MODELS, AREAS, placements
from defenses.preprocessing import GRID
from defenses.transfer_artifacts import verify_unpacked, verify
from defenses.transfer_protocol import validate_matrix
from defenses.transfer_parity import read_cache_parity, runtime_record
from defenses.transfer_identity import read_identity_parity
from training.consistency import file_digest
from training.storage import check_separate

PINS={'session':'65ba651c25494399852e7f131b6792b7','matrix':'cf78a142a3e54dccba80574f9962c45e',
 'matrix_sha':'aae8330f7d6160d1d74d0d78f19d0063533ae43a4132f1987a0025a5ce69341e',
 'report_sha':'5537408cfc7ea0087558cbfa1d554f547c4360ed7fb2c76082df3034454d6c00',
 'unpacked_sha':'a22deaf3fad3eff294a27a257bb754f4c099efb7cd4affc134619d09456a7316',
 'archive_sha':'e18cc883f11ff626e56833416da1f0ec1a23bc87e9671c80b51364981e06b9f8'}
DEFENSES=(0,4,6);SEEDS=(42,43,44)

def plan():return [(s,t,a,d,seed) for seed in SEEDS for t in MODELS for s in MODELS for a in AREAS for d in DEFENSES]

def history(root,pins=PINS):
    root=Path(root);m=verify_unpacked(root,pins['unpacked_sha'])
    matrix=root/'matrices'/pins['matrix']
    if file_digest(matrix/'run_manifest.json')!=pins['matrix_sha']:raise ValueError('Historical matrix SHA differs')
    protocol,cells,_=validate_matrix(matrix,root)
    reports={Path(n).parts[1] for n in m['sha256'] if n.startswith('reports/')}
    if len(reports)!=1:raise ValueError('Ambiguous historical report')
    report=root/'reports'/next(iter(reports))
    if file_digest(report/'run_manifest.json')!=pins['report_sha'] or verify(report,'reports')['protocol_sha256']!=protocol['sha256']:
        raise ValueError('Historical report mismatch')
    for i in DEFENSES:
        if protocol['descriptor']['inputs']['historical_grid'][i]!=GRID[i].record():raise ValueError('Historical GRID incompatible')
    bykey={c['key']:c for c in cells}
    for key,c in bykey.items():
        coords=placements([r['sample_id'] for r in c['rows']],key[2],42)
        if coords!=[(r['top'],r['left']) for r in c['rows']]:raise ValueError('Historical placements differ')
    return protocol,bykey,matrix

def preflight(root,settings,output,backup,registry=None,loader=classifier,*,pins=PINS,proofs=None,diagnostic=False):
    root=Path(root).resolve();output=Path(output).resolve();backup=Path(backup).resolve()
    check_separate(root,output);check_separate(root,backup);check_separate(output,backup)
    protocol,cells,matrix=history(root,pins);d=protocol['descriptor'];old=d['inputs']['baseline'];n=old['settings']['samples']
    synthetic=bool(d['synthetic'])
    if not synthetic and pins!=PINS:raise ValueError('Research historical pins cannot be overridden')
    if not synthetic and (n!=1024 or len(d['inputs']['source_image_sha256'])!=349 or torch.device(settings['device']).type!='cuda'):
        raise ValueError('Research requires full CUDA cohort')
    for field in ('validation_index','train_index'):
        p=Path(settings[field]);check_separate(p.parent,output);check_separate(p.parent,backup)
        if file_digest(p)!=old['settings'][field+'_sha256']:raise ValueError('Frozen index changed')
    first=cells[(MODELS[0],MODELS[0],AREAS[0],0)]
    selection=json.loads((Path(first['run'])/'subset.json').read_text())
    pop,population=validation_population(settings['validation_index'],42)
    if selection['subset_sha256']!=old['settings']['subset_sha256'] or canonical_hash(selection['objects'])!=selection['subset_sha256'] or selection['size']!=n:
        raise ValueError('Frozen cohort mismatch')
    for o in selection['objects']:
        if canonical_hash(o)!=canonical_hash(population['objects'][o['index_row']]):raise ValueError('Frozen object differs')
    records=[pop[o['index_row']] for o in selection['objects']]
    check_separate(Path(settings['root']),output);check_separate(Path(settings['root']),backup)
    for name,sha in d['inputs']['source_image_sha256'].items():
        if file_digest(Path(settings['root'])/name)!=sha:raise ValueError('Source pixels changed')
    registry=registry or discover_registry(settings);targets={};patches={}
    for m in MODELS:
        entry=registry['models'][m]
        for p in entry.values():check_separate(Path(p),output);check_separate(Path(p),backup)
        model,cfg,info=loader(entry['model_run'],entry['checkpoint'],'cpu')
        expected=old['targets'][m]
        if cfg!=expected['data_config'] or any(info[k]!=expected['info'][k] for k in ('model','model_id','variant','checkpoint_sha256','training_metadata')):
            raise ValueError('Target checkpoint/configuration changed')
        del model
        targets[m]={**entry,'data_config':cfg,'info':info}
    for p in registry['patches']:
        check_separate(Path(p),output);check_separate(Path(p),backup)
        tensor,meta=load_patch(p);key=(meta['source_model'],meta['area_fraction'])
        expected=old['patches'][f'{key[0]}|{key[1]:.2f}']
        if meta!=expected['metadata'] or file_digest(Path(p)/'run_manifest.json')!=expected['manifest_sha256'] or key in patches:
            raise ValueError('Source patch changed/duplicated')
        patches[key]=str(Path(p).resolve())
    if len(patches)!=12:raise ValueError('Need twelve patches')
    chosen=proofs or {'identity':matrix/'identity_parity','cache':matrix/'cache_parity'}
    runtime=runtime_record(settings['device'])
    # No bypass: incompatible proofs require explicit diagnostic production.
    read_identity_parity(chosen['identity'],protocol,actual_runtime=None if diagnostic else runtime)
    read_cache_parity(chosen['cache'],protocol,actual_runtime=None if diagnostic else runtime)
    cfg={'historical_protocol':protocol,'pins':pins,'samples':n,'synthetic':synthetic,'batch_size':4,'runtime':runtime,
         'selection':selection,'targets':targets,'patches':{f'{s}|{a:.2f}':p for (s,a),p in patches.items()},
         'settings':settings,'proof_sha':{k:file_digest(Path(p)/'run_manifest.json') for k,p in chosen.items()},
         'implementation':{p.name:file_digest(p) for p in sorted(Path(__file__).parent.glob('placement_*.py'))},
         'base_commit':'d2e1f6e888d4172f799b4cc173920b88f0af7c5e','bootstrap':{'repeats':2000,'seed':42,'unit':'source image'}}
    return {'authorized':not diagnostic,'protocol':{'descriptor':cfg,'sha256':canonical_hash(cfg)},'cells':cells,'records':records,
            'targets':targets,'patches':patches,'root':root,'proofs':chosen}
