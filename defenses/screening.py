"""One fixed bundle, 15 defenses, explicit compatible reuse and verified inventory."""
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


def screen(model,data,subset,info,examples,output,batch_size=8,reuse_runs=()):
    for path in (examples,info['checkpoint'],data.root,*info.get('protected_paths',[])):
        check_separate(Path(output)/'stage6'/'screenings',path)
    _,attack=read_examples(examples,subset,info['checkpoint_sha256'],not info.get('synthetic',False))
    manifest_sha=file_digest(Path(examples)/'run_manifest.json')
    expected={'model':info,'mode':'fixed-example','subset_sha256':subset['subset_sha256'],
              'index_sha256':subset['index_sha256'],'precision':'fp32','batch_size':batch_size,
              'attack':attack,'example_manifest_sha256':manifest_sha,'device':str(next(model.parameters()).device),
              'metrics_version':2,'prediction_layout':'chunks-v1','provenance':current_provenance()}
    candidates={}
    for run in reuse_runs:
        check_separate(Path(output)/'stage6'/'screenings',run)
        cfg,_,_=read_results(run,research=not info.get('synthetic',False))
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
        cfg,_,metrics=read_results(run,research=not info.get('synthetic',False))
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


def read_screening(run,research=True):
    from defenses.artifacts import verify
    run=Path(run)
    cfg=verify(run,'screenings',research)
    inventory=json.loads((run/'inventory.json').read_text())
    entries=inventory['evaluations']
    if len(entries)!=len(GRID) or [e['defense'] for e in entries]!=[d.record() for d in GRID]:
        raise ValueError('Incomplete, duplicate or reordered screening inventory')
    if file_digest(Path(inventory['example_run'])/'run_manifest.json')!=inventory['example_manifest_sha256'] or inventory['example_manifest_sha256']!=cfg['compatibility']['example_manifest_sha256']:
        raise ValueError('Screening example manifest mismatch')
    summary=[]
    for e in entries:
        path=Path(e['run'])
        if file_digest(path/'run_manifest.json')!=e['manifest_sha256']:raise ValueError('Screening result manifest changed')
        result,_,metrics=read_results(path,research)
        if any(result.get(k)!=v for k,v in cfg['compatibility'].items()) or result['defense']!=e['defense']:
            raise ValueError('Incompatible screening result')
        summary.append({'run':str(path.resolve()),'defense':e['defense'],'metrics':metrics})
    if json.loads((run/'summary.json').read_text())!=summary:raise ValueError('Screening summary differs from results')
    return inventory,summary
