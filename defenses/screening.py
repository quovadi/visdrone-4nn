"""One fixed bundle, 15 defenses, explicit compatible reuse and verified inventory."""
import re
import json
from pathlib import Path
from defenses.artifacts import create, complete, current_provenance
from defenses.examples import read_examples
from defenses.evaluation import evaluate
from defenses.preprocessing import GRID
from defenses.results import read_results
from training.checkpoint import write_json
from training.consistency import file_digest
from training.storage import check_separate


def paired_signature(rows, defense, reference=None):
    signature=[(r['sample_id'],r['true_class'],r['baseline_clean'],r['baseline_fixed']) for r in rows]
    if defense['name']=='identity' and any(r['baseline_clean']!=r['defended_clean'] or
            r['baseline_fixed']!=r['defended_fixed'] for r in rows):
        raise ValueError('Identity predictions differ per example')
    if reference is not None and signature!=reference:
        raise ValueError('Cross-configuration baseline predictions/identities differ')
    return signature


def read_path_mapping(path):
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('Ambiguous duplicate JSON mapping key')
            result[key]=value
        return result
    return json.loads(Path(path).read_text(),object_pairs_hook=unique)


def resolve_artifact(original, expected_sha, *, relocated_root=None, path_map=None):
    """Explicit kind/UUID relocation OR complete exact path mapping. Never search."""
    if relocated_root is not None and path_map is not None:
        raise ValueError('Ambiguous relocation: choose root OR path mapping')
    if path_map is not None and not isinstance(path_map,dict):raise ValueError('Path mapping must be a dictionary')
    old=Path(original)
    if not old.is_absolute() or '..' in old.parts:
        raise ValueError('Unsafe original artifact path')
    if relocated_root is not None:
        root=Path(relocated_root)
        if '..' in root.parts:raise ValueError('Unsafe relocation root')
        root=root.resolve()
        if (len(old.parts)<4 or old.parts[-3]!='stage6'
                or old.parts[-2] not in ('examples','generated-examples','evaluations')
                or not re.fullmatch(r'[0-9a-f]{32}',old.name)):
            raise ValueError('Artifact path lacks expected Stage 6 kind/UUID layout')
        target=(root/'stage6'/old.parts[-2]/old.name).resolve()
        if root not in target.parents:raise ValueError('Relocated artifact escapes root')
    elif path_map is not None:
        destinations=[];sources=[]
        for source,destination in path_map.items():
            source,destination=Path(source),Path(destination)
            if not source.is_absolute() or not destination.is_absolute() or '..' in source.parts or '..' in destination.parts:
                raise ValueError('Unsafe artifact path mapping')
            sources.append(str(source))
            destinations.append(destination.resolve())
        if len(set(sources))!=len(sources) or len(set(destinations))!=len(destinations):raise ValueError('Ambiguous path mapping sources/destinations')
        if str(old) not in path_map:raise ValueError('Artifact is missing from explicit path mapping')
        target=Path(path_map[str(old)]).resolve()
    else:
        target=old
    if file_digest(target/'run_manifest.json')!=expected_sha:
        raise ValueError('Resolved artifact manifest SHA-256 mismatch')
    return target


def screen(model,data,subset,info,examples,output,batch_size=8,reuse_runs=()):
    for path in (examples,info['checkpoint'],data.root,*info.get('protected_paths',[])):
        check_separate(Path(output)/'stage6'/'screenings',path)
    _,attack=read_examples(examples,subset,info['checkpoint_sha256'],not info.get('synthetic',False))
    manifest_sha=file_digest(Path(examples)/'run_manifest.json')
    expected={'model':info,'mode':'fixed-example','subset_sha256':subset['subset_sha256'],
              'index_sha256':subset['index_sha256'],'precision':'fp32','batch_size':batch_size,
              'attack':attack,'example_manifest_sha256':manifest_sha,'device':str(next(model.parameters()).device),
              'metrics_version':2,'prediction_layout':'chunks-v1','provenance':current_provenance()}
    candidates={};reference=None
    for run in reuse_runs:
        check_separate(Path(output)/'stage6'/'screenings',run)
        cfg,rows,_=read_results(run,research=not info.get('synthetic',False))
        reference=paired_signature(rows,cfg['defense'],reference)
        if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('Incompatible completed screening result')
        key=json.dumps(cfg['defense'],sort_keys=True)
        if key in candidates:raise ValueError('Ambiguous duplicate completed results')
        if cfg['defense'] not in [d.record() for d in GRID]:raise ValueError('Defense outside screening grid')
        candidates[key]=Path(run)
    inventory=[];summary=[]
    for defense in GRID:
        key=json.dumps(defense.record(),sort_keys=True)
        reused=key in candidates
        run=candidates[key] if reused else evaluate(model,data,subset,info,defense,output,batch_size,'fixed-example',examples)
        cfg,rows,metrics=read_results(run,research=not info.get('synthetic',False))
        reference=paired_signature(rows,cfg['defense'],reference)
        if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('Protocol or code provenance changed during screening')
        if file_digest(Path(examples)/'run_manifest.json')!=manifest_sha:raise ValueError('Example manifest changed')
        inventory.append({'run':str(run.resolve()),'manifest_sha256':file_digest(run/'run_manifest.json'),
                          'defense':defense.record(),'reused':reused})
        summary.append({'run':str(run.resolve()),'defense':defense.record(),'metrics':metrics})
    run=create(output,'screenings',{'synthetic':info.get('synthetic',False),'compatibility':expected})
    write_json(run/'inventory.json',{'example_run':str(Path(examples).resolve()),'example_manifest_sha256':manifest_sha,'evaluations':inventory})
    write_json(run/'summary.json',summary)
    complete(run)
    return run


def read_screening(run,research=True, *, relocated_root=None, path_map=None):
    from defenses.artifacts import verify
    run=Path(run)
    cfg=verify(run,'screenings',research)
    inventory=json.loads((run/'inventory.json').read_text())
    entries=inventory['evaluations']
    if len(entries)!=len(GRID) or [e['defense'] for e in entries]!=[d.record() for d in GRID]:
        raise ValueError('Incomplete, duplicate or reordered screening inventory')
    example_path=resolve_artifact(inventory['example_run'],inventory['example_manifest_sha256'],relocated_root=relocated_root,path_map=path_map)
    verify(example_path,research=research)
    if inventory['example_manifest_sha256']!=cfg['compatibility']['example_manifest_sha256']:
        raise ValueError('Screening example manifest mismatch')
    summary=[];reference=None
    for e in entries:
        path=resolve_artifact(e['run'],e['manifest_sha256'],relocated_root=relocated_root,path_map=path_map)
        result,rows,metrics=read_results(path,research)
        reference=paired_signature(rows,result['defense'],reference)
        if any(result.get(k)!=v for k,v in cfg['compatibility'].items()) or result['defense']!=e['defense']:
            raise ValueError('Incompatible screening result')
        summary.append({'run':e['run'],'defense':e['defense'],'metrics':metrics})
    if json.loads((run/'summary.json').read_text())!=summary:raise ValueError('Screening summary differs from results')
    return inventory,summary
