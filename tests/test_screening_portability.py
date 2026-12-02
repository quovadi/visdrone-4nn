"""Per-object invariants, explicit relocation, and unpublished finalization."""
import csv
import json
from pathlib import Path
import shutil
from unittest.mock import patch
import pytest
from attacks.core import AttackConfig
from defenses.generation_smoke import setup
from defenses.generation import generate_examples, ShardedExamples
from defenses.screening import screen, read_screening, paired_signature, resolve_artifact
from defenses.artifacts import complete, verify
from defenses.results import read_results
from defenses.metrics import summarize, per_class
from training.checkpoint import write_json
from training.consistency import file_digest


def make_screening(tmp_path):
    model,data,subset,info,_=setup(tmp_path/'inputs',tmp_path/'output')
    examples=generate_examples(model,data,subset,info,AttackConfig('fgsm',1/255),tmp_path/'output',2,0)
    inventory=screen(model,data,subset,info,examples,tmp_path/'output',2)
    return model,data,subset,info,examples,inventory


def alter_evaluation(run, field):
    cfg,_,_=read_results(run,False)
    chunks=sorted((run/'predictions').glob('*.csv'))
    all_rows=[]
    for number,path in enumerate(chunks):
        with path.open() as stream:rows=list(csv.DictReader(stream))
        if number==0:
            rows[0][field]=str((int(rows[0][field])+1)%10)
        with path.open('w',newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
        all_rows.extend(rows)
    with (run/'predictions.csv').open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=all_rows[0]);out.writeheader();out.writerows(all_rows)
    typed=[{k:(int(v) if k in ('true_class','baseline_clean','baseline_fixed','defended_clean','defended_fixed') else v) for k,v in row.items()} for row in all_rows]
    metrics=summarize(typed,cfg['mode'],cfg['attack'],version=cfg['metrics_version'])
    write_json(run/'metrics.json',metrics)
    with (run/'per_class_metrics.csv').open('w',newline='') as stream:
        records=per_class(metrics);out=csv.DictWriter(stream,fieldnames=records[0]);out.writeheader();out.writerows(records)
    (run/'run_manifest.json').unlink();complete(run)
    assert read_results(run,False)[2]==metrics
    return metrics


@pytest.mark.parametrize('field',['baseline_clean','baseline_fixed'])
def test_individually_valid_inconsistency_rejected_in_read_and_reuse(tmp_path,field):
    model,data,subset,info,examples,inventory=make_screening(tmp_path)
    saved=json.loads((inventory/'inventory.json').read_text())
    summary=json.loads((inventory/'summary.json').read_text())
    bad=Path(saved['evaluations'][1]['run'])
    metrics=alter_evaluation(bad,field)
    saved['evaluations'][1]['manifest_sha256']=file_digest(bad/'run_manifest.json')
    summary[1]['metrics']=metrics
    write_json(inventory/'inventory.json',saved);write_json(inventory/'summary.json',summary)
    (inventory/'run_manifest.json').unlink();complete(inventory)
    with pytest.raises(ValueError,match='Cross-configuration'):read_screening(inventory,False)
    # Both individually valid artifacts are explicitly supplied for reuse.
    with patch('defenses.screening.evaluate',side_effect=AssertionError('Must reject before new evaluation')):
        with pytest.raises(ValueError,match='Cross-configuration'):
            screen(model,data,subset,info,examples,tmp_path/'output',2,[saved['evaluations'][0]['run'],str(bad)])


@pytest.mark.parametrize('field',['defended_clean','defended_fixed'])
def test_identity_per_example_mismatch_is_rejected(tmp_path,field):
    model,data,subset,info,examples,inventory=make_screening(tmp_path)
    saved=json.loads((inventory/'inventory.json').read_text())
    bad=Path(saved['evaluations'][0]['run'])
    alter_evaluation(bad,field)
    with pytest.raises(ValueError,match='Identity'):
        screen(model,data,subset,info,examples,tmp_path/'output',2,[bad])


def test_same_aggregate_scores_are_insufficient():
    rows=[dict(sample_id='a',true_class=0,baseline_clean=2,baseline_fixed=3,defended_clean=2,defended_fixed=3),
          dict(sample_id='b',true_class=1,baseline_clean=2,baseline_fixed=3,defended_clean=2,defended_fixed=3)]
    other=[{**r,'baseline_clean':4} for r in rows]
    for name in ('baseline_clean','baseline_fixed'):
        assert summarize(rows,'fixed-example')[name]['accuracy']==summarize(other,'fixed-example')[name]['accuracy']
        assert summarize(rows,'fixed-example')[name]['macro_f1']==summarize(other,'fixed-example')[name]['macro_f1']
    signature=paired_signature(rows,{'name':'median'})
    with pytest.raises(ValueError,match='Cross-configuration'):paired_signature(other,{'name':'median'},signature)


def test_relocation_round_trip_and_exact_mapping(tmp_path):
    *_,inventory=make_screening(tmp_path)
    original=json.loads((inventory/'inventory.json').read_text())
    original_manifest=(inventory/'run_manifest.json').read_bytes()
    root=tmp_path/'relocated'
    shutil.copytree(tmp_path/'output'/'stage6',root/'stage6')
    relocated=root/'stage6'/'screenings'/inventory.name
    mapping={entry['run']:str(root/'stage6'/'evaluations'/Path(entry['run']).name) for entry in original['evaluations']}
    mapping[original['example_run']]=str(root/'stage6'/'generated-examples'/Path(original['example_run']).name)
    shutil.rmtree(tmp_path/'output')
    assert read_screening(relocated,False,relocated_root=root)[0]==original
    assert read_screening(relocated,False,path_map=mapping)[0]==original
    assert (relocated/'run_manifest.json').read_bytes()==original_manifest
    with pytest.raises(FileNotFoundError):read_screening(relocated,False)
    with pytest.raises(ValueError,match='Ambiguous'):read_screening(relocated,False,relocated_root=root,path_map=mapping)
    first=original['evaluations'][0]
    Path(mapping[first['run']],'run_manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='manifest SHA'):read_screening(relocated,False,relocated_root=root)


@pytest.mark.parametrize('mode',['traversal','relative','missing','ambiguous','escape'])
def test_unsafe_relocation_rejected(tmp_path,mode):
    source='/old/stage6/evaluations/'+'a'*32
    if mode=='traversal':
        call=lambda:resolve_artifact('/old/../other','sha',relocated_root=tmp_path)
    elif mode=='relative':
        call=lambda:resolve_artifact(source,'sha',path_map={source:'relative/path'})
    elif mode=='missing':
        call=lambda:resolve_artifact(source,'sha',path_map={})
    elif mode=='ambiguous':
        call=lambda:resolve_artifact(source,'sha',path_map={source:str(tmp_path/'same'),'/other':str(tmp_path/'same')})
    else:
        path=tmp_path/'stage6'/'evaluations';path.mkdir(parents=True)
        (path/('a'*32)).symlink_to(tmp_path.parent,target_is_directory=True)
        call=lambda:resolve_artifact(source,'sha',relocated_root=tmp_path)
    with pytest.raises(ValueError):call()


@pytest.mark.parametrize('damage',['coverage','norms','metadata','semantic_failure','after_verification'])
def test_no_completed_publication_on_finalization_failure(tmp_path,damage):
    model,data,subset,info,_=setup(tmp_path/'inputs',tmp_path/'output')
    from defenses import generation
    actual=generation.validate_staged_bundle
    def corrupt(run,subset,sha):
        assert json.loads((run/'status.json').read_text())['state']=='running'
        assert not (run/'run_manifest.json').exists()
        if damage=='coverage':
            value=json.loads((run/'shards.json').read_text());value['shards'].pop();write_json(run/'shards.json',value)
        elif damage=='norms':
            value=json.loads((run/'attack.json').read_text());value['verification']['linf_per_example'].pop();write_json(run/'attack.json',value)
        elif damage=='metadata':
            value=json.loads((run/'config.json').read_text());value['index_sha256']='foreign';write_json(run/'config.json',value)
        elif damage=='semantic_failure':raise ValueError('Injected final semantic failure')
        result=actual(run,subset,sha)
        if damage=='after_verification':(run/'diagnostics.jsonl').write_text('changed')
        return result
    with patch('defenses.generation.validate_staged_bundle',side_effect=corrupt):
        with pytest.raises(ValueError):generate_examples(model,data,subset,info,AttackConfig('fgsm',1/255),tmp_path/'output',2,0)
    run=next((tmp_path/'output'/'stage6'/'generated-examples').iterdir())
    assert json.loads((run/'status.json').read_text())['state']=='failed'
    assert not (run/'run_manifest.json').exists()
    assert (run/'tensors'/'batch-0000000.pt').exists()
    with pytest.raises(FileNotFoundError):ShardedExamples(run,subset,info['checkpoint_sha256'],False)


def test_short_loader_final_count_is_rejected(tmp_path):
    model,data,subset,info,_=setup(tmp_path/'inputs',tmp_path/'output')
    from torch.utils.data import DataLoader
    batches=list(DataLoader(data,batch_size=2))[:-1]
    with patch('defenses.generation.DataLoader',return_value=batches):
        with pytest.raises(ValueError,match='Final recorded'):generate_examples(model,data,subset,info,AttackConfig('fgsm',1/255),tmp_path/'output',2,0)
    run=next((tmp_path/'output'/'stage6'/'generated-examples').iterdir())
    assert not (run/'run_manifest.json').exists()
    assert json.loads((run/'status.json').read_text())['recorded_samples']==4


def test_duplicate_json_mapping_keys_are_rejected(tmp_path):
    from defenses.screening import read_path_mapping
    path=tmp_path/'mapping.json'
    path.write_text('{"/original":"/first", "/original":"/second"}')
    with pytest.raises(ValueError,match='duplicate JSON'):read_path_mapping(path)


@pytest.mark.parametrize('field',['sample_id','true_class','baseline_clean','baseline_fixed'])
def test_all_ordered_signature_fields_are_checked(field):
    row=dict(sample_id='one',true_class=0,baseline_clean=0,baseline_fixed=1,defended_clean=0,defended_fixed=1)
    changed={**row,field:'other' if field=='sample_id' else 9}
    signature=paired_signature([row],{'name':'median'})
    with pytest.raises(ValueError,match='Cross-configuration'):paired_signature([changed],{'name':'median'},signature)


def test_newly_evaluated_inconsistency_is_rejected(tmp_path):
    model,data,subset,info,_=setup(tmp_path/'inputs',tmp_path/'output')
    examples=generate_examples(model,data,subset,info,AttackConfig('fgsm',1/255),tmp_path/'output',2,0)
    from defenses import screening
    actual=screening.evaluate
    def corrupt(*args,**kwargs):
        run=actual(*args,**kwargs)
        if args[4].name!='identity':alter_evaluation(run,'baseline_fixed')
        return run
    with patch('defenses.screening.evaluate',side_effect=corrupt):
        with pytest.raises(ValueError,match='Cross-configuration'):screen(model,data,subset,info,examples,tmp_path/'output',2)
    assert not (tmp_path/'output'/'stage6'/'screenings').exists()
