"""Synthetic fixtures and a small live diagnostic, never automatic research inference."""
import json
from pathlib import Path
import torch
from attacks.data import dataset
from attacks.adversarial_patch import apply_patch, frozen_classifier
from attacks.preprocessing import rgb_transform
from attacks.patch_training import load_patch
from defenses.patch_smoke import fixtures as original_fixtures
from defenses.patch_screening import screen as screen_v2
from defenses.preprocessing import GRID, transform
from defenses.patch_evaluation import model_fingerprint
from defenses.transfer_artifacts import create, seal, verify, tree_inventory, tree_digest
from defenses.transfer_inputs import plan, provenance_kind, verify_current
from defenses.transfer_protocol import make_protocol
from training.checkpoint import write_json
from training.consistency import file_digest
from training.run import seed_everything


def fixtures(root, count=2):
    root=Path(root)
    settings,registry,archive,loader=original_fixtures(root/'fixtures',count)
    old_output,old_backup=root/'v2',root/'v2-backup'
    result=screen_v2(settings,registry,archive,old_output,old_backup,loader=loader,
                     archive_sha256=file_digest(archive),repeats=8)
    screening=old_output/result['screening'];report=old_output/result['report']
    old_protocol=json.loads((screening/'config.json').read_text())['protocol']
    original=root/'fixtures'/'historical'
    files=tree_inventory(original)
    options={'matrix_root':str(original),'matrix_archive':None,'matrix_archive_sha256':file_digest(archive),
        'matrix_tree_sha256':tree_digest(files),'matrix_files':len(files),'screening_root':str(old_output),
        'screening_id':screening.name,'screening_manifest_sha256':file_digest(screening/'run_manifest.json'),
        'report_id':report.name,'report_manifest_sha256':file_digest(report/'run_manifest.json'),
        'screening_protocol_sha256':old_protocol['sha256'],'train_index':str(root/'fixtures'/'indices'/'train.json'),
        'images':len(old_protocol['descriptor']['inputs']['source_image_sha256']),
        'defense_indices':[0,3,4,6,14],'bootstrap_repeats':8,'bootstrap_seed':42}
    return settings,registry,options,loader


def live_smoke(context,output,loader,key=None,max_samples=4):
    """Recheck a clean-cache prefix and query one off-diagonal patched prefix.

    Published ONLY as a diagnostic; never accepted as a full matrix cell.
    """
    if type(max_samples) is not int or not 1<=max_samples<=16:raise ValueError('Smoke samples must be 1..16')
    key=key or ('convnext_nano','tinyvit',.05,6)
    if key not in plan() or provenance_kind(key)!='new_off_diagonal_defense':raise ValueError('Smoke requires an off-diagonal defense')
    seed_everything(42);protocol=make_protocol(context)
    target=context['baseline']['targets'][key[1]];model=None
    run=create(output,'smokes',{'purpose':'diagnostic only, not a matrix condition','protocol_sha256':protocol['sha256'],
        'key':list(key),'max_samples':max_samples,'synthetic':context['settings']['synthetic']})
    try:
        device=context['settings']['device']
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; GPU smoke not confirmed')
        model,cfg,info=loader(target['model_run'],target['checkpoint'],device)
        if cfg!=target['data_config'] or info!=target['info']:raise ValueError('Smoke target identity differs')
        verify_current(context,images=True)
        records=context['baseline']['records'][:max_samples]
        data=dataset(context['settings']['root'],records,rgb_transform(cfg))
        old=context['original'][key[:3]]['rows'][:len(data)]
        cached=context['cache_rows'][(key[1],key[3])][:len(data)]
        patch,meta=load_patch(context['baseline']['patches'][(key[0],key[2])]['path'])
        before=model_fingerprint(model)
        with frozen_classifier(model),torch.inference_mode(),torch.autocast(device_type=device,enabled=False):
            rgb=torch.stack([data[i][0] for i in range(len(data))]).to(device,dtype=torch.float32)
            clean=model(transform(rgb,GRID[key[3]]))
            patched=apply_patch(rgb,patch.to(device),[(r['top'],r['left']) for r in old],key[2])
            fixed=model(transform(patched,GRID[key[3]]))
            if (clean.shape!=(len(data),10) or fixed.shape!=clean.shape or clean.dtype!=torch.float32
                    or fixed.dtype!=torch.float32 or not torch.isfinite(clean).all() or not torch.isfinite(fixed).all()):
                raise ValueError('Invalid/nonfinite smoke logits')
        if clean.argmax(1).tolist()!=[r['defended_clean'] for r in cached]:raise ValueError('Live smoke clean predictions differ from historical cache')
        if model_fingerprint(model)!=before:raise ValueError('Smoke modified model state')
        verify_current(context,images=True)
        diagnostics={'diagnostic_only':True,'samples':len(data),'key':list(key),'sample_ids':[r['sample_id'] for r in old],
            'clean_predictions':clean.argmax(1).tolist(),'patched_predictions':fixed.argmax(1).tolist(),
            'positions':[[r['top'],r['left']] for r in old],'patch_sha256':meta['patch_sha256'],
            'target_checkpoint_sha256':info['checkpoint_sha256'],'device':device,
            'device_name':torch.cuda.get_device_name() if device=='cuda' else 'CPU',
            'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'strict_deterministic':True,'tf32':False}
        write_json(run/'diagnostics.json',diagnostics);seal(run);verify(run,'smokes')
        return {'smoke':str(run),'samples':len(data),'diagnostic_only':True,'protocol_sha256':protocol['sha256']}
    finally:
        del model
        if context['settings']['device']=='cuda' and torch.cuda.is_available():torch.cuda.empty_cache()
