"""One verified baseline catalogue and cohort contract for the eight-run matrix."""
import importlib.metadata
import json
from pathlib import Path
import shutil
import torch
from attacks.patch_cli import classifier
from attacks.adversarial_patch import MODELS
from attacks.data import canonical_hash
from training.consistency import file_digest
from training.storage import check_separate
from adversarial_training import cohorts,storage
from defenses.transfer_parity import runtime_record


def verify_inputs(contract,*,epoch=False):
    import os
    for name,sha in contract['inputs'].items():
        p=Path(name)
        immutable=False
        try:immutable=p.resolve().is_relative_to('/kaggle/input') and bool(os.statvfs(p).f_flag&os.ST_RDONLY)
        except OSError:pass
        if epoch and immutable:continue
        if file_digest(p)!=sha:raise ValueError(f'Input changed: {p}')

def prepare(config,cohort_path,root,registry,output,device='cuda',*,amp_proof=None,loader=classifier):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    cc,objects=cohorts.verify(cohort_path,research=config.mode!='synthetic')
    if config.mode!='synthetic' and importlib.metadata.version('timm')!='1.0.22':raise ValueError('Stage7 requires timm1.0.22')
    if config.mode!='synthetic' and torch.device(device).type!='cuda':raise ValueError('Real training diagnostics require CUDA')
    if set(registry)!=set(MODELS):raise ValueError('Registry must name exactly four baselines')
    inputs={str(Path(cc[k]).resolve()):cc['index_sha'][name] for name,k in [('train','train_index'),('validation','validation_index')]}
    check_separate(output/'runs',Path(cohort_path));check_separate(output,Path(root))
    catalogue={}
    for name in MODELS:
        entry=registry[name]
        for p in (entry['model_run'],entry['checkpoint']):check_separate(output,Path(p))
        model,cfg,info=loader(entry['model_run'],entry['checkpoint'],'cpu')
        if info['model']!=name or info['variant']!='baseline-v1' or any(info['training_metadata']['data']['index_sha256'][s]!=cc['index_sha'][s] for s in ('train','validation')):raise ValueError('Baseline identity/index mismatch')
        if any(p.dtype!=torch.float32 for p in model.parameters() if p.is_floating_point()):raise ValueError('FP32 baseline required')
        catalogue[name]={'info':info,'preprocessing':cfg,'parameters':sum(p.numel() for p in model.parameters())}
        inputs[str(Path(entry['checkpoint']).resolve())]=info['checkpoint_sha256']
        for meta in ('config','data','preprocessing','provenance','commit'):
            path=Path(entry['model_run'])/f'{meta}.json'
            if path.exists():inputs[str(path.resolve())]=file_digest(path)
        del model
    dimensions={}
    for obj in [*objects['train'],*objects['development'],*objects['evaluation'],*objects['square']]:
        path=Path(root)/obj['image']
        if str(path.resolve()) not in inputs:
            inputs[str(path.resolve())]=file_digest(path)
            from PIL import Image
            with Image.open(path) as image:dimensions[str(path.resolve())]=image.size
        w,h=dimensions[str(path.resolve())]
        if obj['box'][2]>w or obj['box'][3]>h:raise ValueError('Frozen crop exceeds source image')
    runtime=runtime_record(device)
    repository=Path(__file__).resolve().parents[1]
    sources=list(Path(__file__).parent.glob('*.py'))+[repository/p for p in ('attacks/core.py','attacks/data.py','attacks/patch_data.py','attacks/patch_cli.py','training/run.py','training/data.py','training/config.py','attacks/models.py','attacks/preprocessing.py','training/models.py','training/checkpoint.py','training/consistency.py','training/storage.py','data/visdrone.py')]
    implementation={str(p.relative_to(repository)):file_digest(p) for p in sorted(sources)}
    contract={'schema':storage.SCHEMA,'configuration':config.record(),'synthetic':cc['synthetic'],'cohorts_sha256':file_digest(Path(cohort_path)/'manifest.json'),
        'cohort_objects_sha':{k:canonical_hash(v) for k,v in objects.items()},'baseline':catalogue[config.model]['info'],
        'preprocessing':catalogue[config.model]['preprocessing'],'catalog':catalogue,'runtime':runtime,'implementation':implementation,'inputs':inputs}
    if config.mode=='research' and len(objects['train'])!=config.train_samples:raise ValueError('Research train size must match finalized cohort')
    if config.amp and config.mode in ('research','pilot'):
        if amp_proof is None:raise ValueError('AMP requires successful architecture/group CUDA smoke proof')
        proof=Path(amp_proof);cfg=storage.verify(proof);record=json.loads((proof/'gpu_smoke.json').read_text())
        if cfg['mode']!='cuda-smoke' or record!={'model':config.model,'group':config.group,'amp':True,'batch_size':4,'runtime':runtime,'baseline_sha256':contract['baseline']['checkpoint_sha256'],'implementation':implementation,'passed':True}:raise ValueError('AMP smoke proof incompatible')
        contract['amp_proof_sha256']=file_digest(proof/'manifest.json')
    verify_inputs(contract)
    return contract,objects
