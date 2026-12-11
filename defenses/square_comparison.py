"""Explicit trajectory comparison; differing numerical outcomes are not corruption."""
import json
from pathlib import Path
from attacks.square_results import read_square_predictions
from defenses.generation import ShardedExamples
from defenses.artifacts import create, complete, write_csv
from training.checkpoint import write_json
from training.consistency import file_digest
from training.storage import check_separate


def compare_history(bundle,historical_run,output,research=True):
    bundle,historical_run=Path(bundle),Path(historical_run)
    for p in (bundle,historical_run):check_separate(Path(output)/'stage6'/'square-comparisons',p)
    files=[historical_run/p for p in ('config.json','subset.json','status.json','metrics.json','query_metrics.json')]
    files+=sorted((historical_run/'queries').glob('batch-*.json'))+sorted((historical_run/'predictions').glob('batch-*.csv'))
    before={str(p.relative_to(historical_run)):file_digest(p) for p in files}
    manifest_sha=file_digest(bundle/'run_manifest.json')
    cfg=json.loads((historical_run/'config.json').read_text())
    if json.loads((historical_run/'status.json').read_text())['state']!='completed':raise ValueError('Historical run is not completed')
    rows=read_square_predictions(historical_run)
    subset=json.loads((bundle/'subset.json').read_text())
    reader=ShardedExamples(bundle,subset,cfg['checkpoint_sha256'],research)
    if reader.attack['name']!='square':raise ValueError('Comparison requires Square bundle')
    expected={k:v for k,v in reader.cfg['attack'].items() if k not in ('checkpoint_sha256','producer_provenance')}
    if cfg['attack']!=expected:raise ValueError('Historical attack protocol mismatch')
    history_subset=json.loads((historical_run/'subset.json').read_text())
    if (history_subset['objects']!=subset['objects'] or history_subset['subset_sha256']!=subset['subset_sha256']
            or history_subset['index_sha256']!=subset['index_sha256'] or cfg['data_config']!=reader.cfg['data_config'] or cfg['batch_size']!=reader.cfg['batch_size']
            or any(cfg.get(k)!=reader.cfg['source'].get(k) for k in ('model','model_id','variant','checkpoint_sha256'))):
        raise ValueError('Historical identity/checkpoint/cohort mismatch')
    mapping={'clean_prediction':'clean_prediction','final_prediction':'adversarial_prediction',
        'success':'success','queries':'queries','first_success_query':'first_success_query',
        'accepted_updates':'accepted_updates','stop_reason':'stop_reason','linf':'linf','final_margin':'final_margin'}
    counts={k:0 for k in mapping};records=[]
    for old,new in zip(rows,reader.square_queries):
        if (old['sample_id']!=new['sample_id'] or old['true_class']!=new['true_class'] or old['attack_seed']!=new['attack_seed']):
            raise ValueError('Historical sample identities/labels/seeds mismatch')
        for field,old_key in mapping.items():
            a,b=old[old_key],new[field]
            if a!=b:
                counts[field]+=1
                records.append({'sample_id':new['sample_id'],'category':'numerical' if field in ('linf','final_margin') else 'trajectory','field':field,'historical':json.dumps(a),
                                'reproduction':json.dumps(b),'absolute_difference':abs(a-b) if field in ('linf','final_margin') else None})
    if len(rows)!=len(reader.square_queries):raise ValueError('Historical query coverage mismatch')
    if before!={str(p.relative_to(historical_run)):file_digest(p) for p in files} or file_digest(bundle/'run_manifest.json')!=manifest_sha:
        raise ValueError('Comparison inputs changed')
    run=create(output,'square-comparisons',{'synthetic':reader.cfg['synthetic'],'historical_run':str(historical_run.resolve()),
        'historical_files_sha256':before,'reproduction_bundle':str(bundle.resolve()),'example_manifest_sha256':manifest_sha})
    write_csv(run/'comparison.csv',records,['sample_id','category','field','historical','reproduction','absolute_difference'])
    write_json(run/'agreement.json',{'samples':len(rows),'mismatches_by_field':counts,
        'agreement_by_field':{k:(len(rows)-n)/len(rows) for k,n in counts.items()},
        'integrity_status':'verified','samples_with_mismatches':len({r['sample_id'] for r in records}),'exact_agreement':not records,'classification':'separate reproduction; not original tensors',
        'note':'Identity/protocol verified. Numerical/trajectory differences are reported, not suppressed; no historical RGB exists for bitwise comparison.'})
    complete(run)
    return run
