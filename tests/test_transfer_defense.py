"""Synthetic protected-matrix contracts, mathematics and end-to-end reuse/resume."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pytest
import torch
from attacks.data import canonical_hash, dataset
from attacks.preprocessing import rgb_transform
from attacks.patch_training import load_patch
from attacks.patch_io import write_csv
from defenses.patch_metrics import cluster_weights, interval
from defenses.transfer_inputs import plan, provenance_kind, preflight, validate_grid
from defenses.transfer_artifacts import tree_inventory, tree_digest, verify_tree, verify_unpacked, backup_bundle, seal
from defenses.transfer_protocol import make_protocol, validate_matrix, cell_record
from defenses.transfer_evaluation import evaluate_fixed, publish_cache, read_cache, read_cell, import_cell
from defenses.transfer_metrics import summarize, per_class, bootstrap_values
from defenses.transfer_report import statistics
from defenses.transfer_matrix import evaluate_matrix, verify_session, generate_report
from defenses.transfer_smoke import fixtures, live_smoke
from defenses.transfer_parity import validate_clean_caches
from defenses.transfer_identity import validate_identity, read_identity_parity
from defenses.transfer_cli import main
from defenses.preprocessing import GRID
from training.checkpoint import write_json
from training.consistency import file_digest
from training.run import seed_everything


def rows():
    return [dict(sample_id=str(i), image=image, true_class=y, baseline_clean=a, baseline_fixed=c,
                 defended_clean=b, defended_fixed=d)
            for i,(image,y,a,c,b,d) in enumerate([
                ('A',0,0,1,0,0),('A',0,0,1,1,1),('A',1,1,1,1,0),('B',1,0,0,1,1)])]


def test_complete_plan_reuse_counts_and_direction():
    matrix=plan()
    assert len(matrix)==240 and len(set(matrix))==240
    counts={kind:sum(provenance_kind(k)==kind for k in matrix) for kind in
            ('historical_identity','historical_diagonal_defense','new_off_diagonal_defense')}
    assert counts=={'historical_identity':48,'historical_diagonal_defense':48,'new_off_diagonal_defense':144}
    assert {k[3] for k in matrix}=={0,3,4,6,14}


def test_primary_common_recovery_new_failures_and_per_class():
    metric=summarize(rows())
    assert metric['baseline_asr']==2/3 and metric['shared_defended_asr']==2/3
    assert metric['common_correct_count']==2
    assert metric['common_baseline_asr']==.5 and metric['common_defended_asr']==.5
    assert metric['common_asr_delta']==0 and metric['conditional_defended_asr']==1/3
    assert metric['recovery_numerator']==1 and metric['recovery_denominator']==2 and metric['attack_recovery']==.5
    assert metric['new_induced_failures']==1 and metric['new_failure_denominator']==1 and metric['new_failure_rate']==1
    assert metric['fixed_transitions']=={'right_to_wrong':1,'wrong_to_right':2}
    classes=per_class(rows())
    assert len(classes)==10 and classes[9]['support']==0 and classes[9]['common_baseline_asr'] is None
    assert classes[9]['recovery_denominator']==0 and classes[0]['baseline_asr_denominator']==2
    empty=[dict(sample_id='0',image='A',true_class=1,baseline_clean=0,baseline_fixed=0,defended_clean=0,defended_fixed=1)]
    result=summarize(empty)
    for key in ('baseline_asr','shared_defended_asr','conditional_defended_asr','common_baseline_asr',
                'common_defended_asr','common_asr_delta','attack_recovery','new_failure_rate'):
        assert result[key] is None


def test_paired_image_bootstrap_common_nonlinear_metrics():
    clusters,weights=cluster_weights([r['image'] for r in rows()],2000,42)
    draws=bootstrap_values(rows(),clusters,weights)
    valid=weights[:,0]>0
    assert np.allclose(draws['common_baseline_asr'][valid],.5)
    assert np.allclose(draws['common_defended_asr'][valid],.5)
    assert np.isnan(draws['common_defended_asr'][~valid]).all()
    assert interval(draws['common_defended_asr'])['valid_replicates']==int(valid.sum())
    assert np.allclose(draws['shared_defended_asr'][valid],2/3)
    assert np.array_equal(draws['common_asr_delta'],bootstrap_values(rows(),clusters,weights)['common_asr_delta'],equal_nan=True)
    # F1 recomputed from weighted confusions, not a resampled mean of row-level F1.
    assert len(set(draws['defended_fixed_macro_f1']))>1


def test_conditional_source_target_and_interaction_effects():
    cells=[]
    names=['convnext_nano','tinyvit','convnext_base','vit_base']
    for key in plan():
        s,t,a,d=key
        failures=4 if d==0 else (3 if names.index(s)<2 and names.index(t)<2 else 1)
        values=[dict(sample_id=str(i),image='A' if i<3 else 'B',true_class=0,
            baseline_clean=0,baseline_fixed=1,defended_clean=0,defended_fixed=1 if i<failures else 0) for i in range(4)]
        cells.append({'key':key,'rows':values,'metrics':summarize(values)})
    stats,contrasts,effects,ranking=statistics(cells,16)
    chosen=next(r for r in effects if r['area']=='all' and r['defense_index']==3 and r['effect']=='interaction_DID'
                and r['source']=='convnext_nano-convnext_base' and r['target']=='convnext_nano-convnext_base')
    assert chosen['estimate']==pytest.approx(.5)
    marginal=next(r for r in effects if r['area']=='all' and r['defense_index']==3 and r['effect']=='source_pair'
                and r['source']=='convnext_nano-convnext_base')
    assert marginal['estimate']==pytest.approx(.25)
    overall=next(r for r in stats['estimates'] if r['group']=='overall' and r['defense_index']==3)
    assert overall['point']['shared_defended_asr']==pytest.approx(.375)
    assert overall['weight_per_scenario']==1/48 and len(ranking)==15
    assert any(r['defense_a']==0 and r['defense_b']==3 for r in contrasts)


def test_original_canonical_file_tree_unicode_and_corruption(tmp_path):
    (tmp_path/'кадр.txt').write_text('known')
    records={'кадр.txt':hashlib.sha256(b'known').hexdigest()}
    expected=hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode('utf-8')).hexdigest()
    assert tree_inventory(tmp_path)==records and tree_digest(records)==expected
    verify_tree(tmp_path,expected,1)
    (tmp_path/'extra').write_text('foreign')
    with pytest.raises(ValueError,match='inventory/tree'):verify_tree(tmp_path,expected,1)
    (tmp_path/'extra').unlink();(tmp_path/'кадр.txt').write_text('changed')
    with pytest.raises(ValueError):verify_tree(tmp_path,expected,1)
    (tmp_path/'alias').symlink_to(tmp_path/'кадр.txt')
    with pytest.raises(ValueError,match='Symlink'):tree_inventory(tmp_path)


@pytest.mark.parametrize('bad',('indices','sigma','codec'))
def test_historical_indices_are_not_remapped(bad):
    grid=[d.record() for d in GRID];indices=[0,3,4,6,14]
    if bad=='indices':indices=[0,2,4,6,14]
    elif bad=='sigma':grid[3]['sigma']=.8
    else:grid[14]['pillow']='foreign'
    with pytest.raises(ValueError):validate_grid(grid,indices)


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    root=tmp_path_factory.mktemp('protected-transfer')
    return root,fixtures(root/'inputs',count=2)


def context_for(root,args,name):
    settings,registry,options,loader=args
    return preflight(settings,registry,options,root/name,root/(name+'-backup'),loader)


@pytest.mark.parametrize('field,value', [('matrix_tree_sha256','0'*64),('screening_manifest_sha256','0'*64),
    ('screening_protocol_sha256','0'*64),('report_manifest_sha256','0'*64),('images',99)])
def test_incompatible_historical_pins_fail_closed(prepared,field,value):
    root,args=prepared;s,r,o,loader=args
    changed={**o,field:value}
    with pytest.raises(ValueError):preflight(s,r,changed,root/'negative',root/'negative-backup',loader)
    assert not (root/'negative'/'sessions').exists()


def test_archive_and_unpacked_preflight_same_frozen_data(prepared):
    root,args=prepared;s,r,o,loader=args
    unpacked=context_for(root,args,'unpacked')
    options={**o,'matrix_root':None,'matrix_archive':str(root/'inputs'/'fixtures'/'synthetic-results.zip')}
    archived=preflight(s,r,options,root/'archive',root/'archive-backup',loader)
    assert archived['inputs']['original_files']==unpacked['inputs']['original_files']
    assert archived['baseline']['selection']==unpacked['baseline']['selection']
    assert len(unpacked['defenses'])==48 and len(unpacked['cache_rows'])==16


def test_actual_kaggle_screening_publication_layout(prepared,tmp_path):
    root,args=prepared;s,r,o,loader=args
    mounted=tmp_path/'visdrone-stage5-patch-preprocessing-defense-v2'
    artifacts=mounted/'results'
    shutil.copytree(o['screening_root'],artifacts)
    # Outer publication/session metadata must never be treated as artifact paths.
    for name in ('final_manifest.json','SHA256SUMS.json','config.json'):
        write_json(mounted/name,{'outer_publication':True})
    write_json(artifacts/'manifest.json',{'publication_inventory':'synthetic layout fixture'})
    changed={**o,'screening_root':str(artifacts)}
    context=preflight(s,r,changed,root/'kaggle-layout',root/'kaggle-layout-backup',loader)
    assert context['screening_root']==str(artifacts.resolve())
    with pytest.raises(ValueError,match='Checksum mismatch'):
        preflight(s,r,{**o,'screening_root':str(mounted)},root/'wrong-layout',root/'wrong-layout-backup',loader)
    defaults=json.loads((Path(__file__).parents[1]/'configs'/'patch_transfer_defense.json').read_text())
    assert defaults['screening_root'].endswith('/visdrone-stage5-patch-preprocessing-defense-v2/results')


def test_live_smoke_and_cache_contracts(prepared):
    root,args=prepared;context=context_for(root,args,'cache');protocol=make_protocol(context)
    key=('convnext_nano','tinyvit',.05,6)
    cache=publish_cache(root/'cache',protocol,key[1],key[3],context['cache_rows'][(key[1],key[3])])
    _,cached=read_cache(cache,protocol)
    assert len(cached)==2
    values=json.loads((cache/'predictions.json').read_text());values[0]['defended_clean']=1
    write_json(cache/'predictions.json',values)
    (cache/'run_manifest.json').unlink();seal(cache)
    with pytest.raises(ValueError,match='contract/hash'):read_cache(cache,protocol)
    result=live_smoke(context,root/'live-smoke',args[3],max_samples=2)
    assert result['diagnostic_only'] and result['samples']==2


def test_individually_valid_history_cannot_supply_inconsistent_clean_cache(prepared,tmp_path):
    from defenses.patch_evaluation import read_evaluation as old_read, FIELDS
    from defenses.patch_metrics import summarize as old_metrics, per_class as old_classes
    from defenses.patch_artifacts import seal as old_seal
    from defenses.patch_screening import read_screening
    from defenses.patch_report import build_report as old_report
    root,args=prepared;s,r,o,loader=args
    copied=tmp_path/'history';shutil.copytree(o['screening_root'],copied)
    screening=copied/'screenings'/o['screening_id']
    old_protocol,old_cells=read_screening(screening,artifact_root=copied)
    changed=next(c for c in old_cells if c['scenario']=='convnext_nano|0.10' and c['defense_index']==3)
    run=Path(changed['run']);cfg,values,_,timing=old_read(run)
    values[0]['defended_clean']=1
    write_csv(run/'predictions.csv',[{**v,'box':json.dumps(v['box'])} for v in values],FIELDS)
    write_json(run/'metrics.json',old_metrics(values));write_json(run/'per_class.json',old_classes(values))
    (run/'run_manifest.json').unlink();old_seal(run)
    old_read(run) # Internally valid metrics and checksums, different defended-clean label.
    inventory=json.loads((screening/'inventory.json').read_text())
    for entry in inventory:
        if entry['path']==f'evaluations/{run.name}':entry['manifest_sha256']=file_digest(run/'run_manifest.json')
    write_json(screening/'inventory.json',inventory);(screening/'run_manifest.json').unlink();old_seal(screening)
    _,old_cells=read_screening(screening,artifact_root=copied)
    report=old_report(old_cells,copied,old_protocol,repeats=8)
    options={**o,'screening_root':str(copied),'screening_manifest_sha256':file_digest(screening/'run_manifest.json'),
             'report_id':report.name,'report_manifest_sha256':file_digest(report/'run_manifest.json')}
    with pytest.raises(ValueError,match='cache differs across patch areas'):
        preflight(s,r,options,root/'foreign-cache',root/'foreign-cache-backup',loader)


def test_no_fabricated_timing_or_partial_finalization(prepared,monkeypatch):
    import defenses.transfer_evaluation as module
    root,args=prepared;context=context_for(root,args,'finalization');protocol=make_protocol(context)
    run=import_cell(('convnext_nano','tinyvit',.05,0),context,protocol,root/'finalization')
    timing=json.loads((run/'timing.json').read_text());timing['new_measurement']={'total_seconds':99}
    write_json(run/'timing.json',timing);(run/'run_manifest.json').unlink();seal(run)
    with pytest.raises(ValueError,match='Fabricated new timing'):read_cell(run,protocol)
    key=('convnext_nano','tinyvit',.05,6);seed_everything(42)
    cache=publish_cache(root/'finalization',protocol,key[1],key[3],context['cache_rows'][(key[1],key[3])])
    info=context['baseline']['targets'][key[1]]
    model,cfg,_=args[3](info['model_run'],info['checkpoint'],'cpu')
    data=dataset(context['settings']['root'],context['baseline']['records'],rgb_transform(cfg))
    patch,_=load_patch(context['baseline']['patches'][(key[0],key[2])]['path'])
    monkeypatch.setattr(module,'validate_contents',lambda *args:(_ for _ in ()).throw(ValueError('incomplete semantic result')))
    with pytest.raises(ValueError,match='incomplete semantic'):
        evaluate_fixed(key,model,data,context,protocol,cache,patch,root/'partial-cell')
    partial=next((root/'partial-cell'/'cells').iterdir())
    assert not (partial/'run_manifest.json').exists()
    assert json.loads((partial/'status.json').read_text())['state']=='failed'


def test_complete_protected_matrix_resume_backup_and_portable_verification(prepared,tmp_path):
    root,args=prepared;s,r,o,loader=args
    output,backup=root/'matrix',root/'matrix-backup'
    before={str(p):file_digest(p) for p in (root/'inputs').rglob('*') if p.is_file()}
    parity_context=preflight(s,r,o,output,backup,loader)
    parity=validate_clean_caches(parity_context,output,loader)
    parity_path=parity['cache_parity']
    identity=validate_identity(parity_context,output,loader)
    identity_path=identity['identity_parity']
    calls=[];queries={};seen=set()
    def evaluator(key,model,data,context,protocol,cache,patch,where):
        calls.append(key)
        assert key[0]!=key[1] and key[3]!=0
        wanted,_=load_patch(context['baseline']['patches'][(key[0],key[2])]['path'])
        assert torch.equal(patch,wanted)
        if len(calls)==2:raise RuntimeError('controlled interrupt')
        if not hasattr(model,'_query_counter'):
            model._query_counter=True
            model.register_forward_hook(lambda m,a,b:queries.__setitem__(key[1],queries.get(key[1],0)+len(a[0])))
        return evaluate_fixed(key,model,data,context,protocol,cache,patch,where)
    with pytest.raises(RuntimeError,match='controlled interrupt'):
        evaluate_matrix(s,r,o,output,backup,loader=loader,evaluator=evaluator,cache_parity=parity_path,identity_parity=identity_path)
    session=next((output/'sessions').iterdir())
    progress=json.loads((session/'progress.json').read_text())
    assert len(progress['cells'])==97 and len(progress['caches'])==16
    completed=calls[0]
    # Entire missing committed cell is restored from backup; no inference is repeated.
    entry=progress['cells']['|'.join((completed[0],completed[1],f'{completed[2]:.2f}',str(completed[3])))]
    shutil.rmtree(output/entry['path'])
    calls.clear()
    def rest(key,*arguments):
        assert key!=completed
        if not hasattr(arguments[0],'_query_counter'):
            arguments[0]._query_counter=True
            arguments[0].register_forward_hook(lambda m,a,b:queries.__setitem__(key[1],queries.get(key[1],0)+len(a[0])))
        seen.add(key)
        return evaluate_fixed(key,*arguments)
    result=evaluate_matrix(s,r,o,output,backup,loader=loader,evaluator=rest,cache_parity=parity_path,identity_parity=identity_path)
    assert result['cells']==240 and result['reused']==96 and result['new']==144
    assert len(seen)==143 and sum(queries.values())==144*2 # Only patched queries; clean predictions cached.
    assert verify_session(session)==result
    assert verify_session(backup/'sessions'/session.name,backup,recompute=False)==result
    protocol,cells,caches=validate_matrix(output/result['matrix'])
    assert len(cells)==240 and len(caches)==16
    assert result['cache_parity_manifest_sha256']==parity['manifest_sha256']
    assert result['identity_parity_manifest_sha256']==identity['manifest_sha256']
    for cell in cells:
        if provenance_kind(cell['key'])!='new_off_diagonal_defense':
            assert cell['timing']['new_measurement'] is None and cell['timing']['clean_measurement'] is None
        else:assert cell['timing']['historical_measurement'] is None
    for name,count in [('summary.csv',240),('predictions.csv',480),('per_class.csv',2400)]:
        with (output/result['report']/name).open() as stream:assert len(list(csv.DictReader(stream)))==count
    assert before=={str(p):file_digest(p) for p in (root/'inputs').rglob('*') if p.is_file()}
    assert evaluate_matrix(s,r,o,output,backup,loader=loader,evaluator=lambda *a:pytest.fail('must reuse'),cache_parity=parity_path,identity_parity=identity_path)==result
    restored=tmp_path/'restored'
    with zipfile.ZipFile(session/'results.zip') as archive:
        assert not any(name.endswith('.pt') or '/images/' in name for name in archive.namelist())
        archive.extractall(restored)
    main(['verify','--unpacked-root',str(restored),'--manifest-sha256',result['unpacked_manifest_sha256']])
    extra=restored/'foreign.txt';extra.write_text('unrelated')
    with pytest.raises(ValueError,match='inventory/hash'):verify_unpacked(restored,result['unpacked_manifest_sha256'])
    extra.unlink()
    new_report=generate_report(output/result['matrix'],root/'report-only')
    assert new_report.exists() # No models/inputs loaded, independent report publication.
    # Owned missing backup files repaired; modified existing research data rejected.
    sample=Path(cells[0]['run']);saved=backup/'cells'/sample.name
    (saved/'metrics.json').unlink();backup_bundle(sample,backup)
    (saved/'metrics.json').write_text('{}')
    with pytest.raises(ValueError):backup_bundle(sample,backup)
    # Every old nested manifest is protected by the NEW cell manifest.
    copied=restored/'cells'/sample.name
    (copied/'history'/'run_manifest.json').write_text('{}')
    with pytest.raises(ValueError):validate_matrix(restored/result['matrix'],restored)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual CUDA required; CPU cannot confirm GPU inference')
def test_cuda_single_off_diagonal_median_cell(prepared):
    root,args=prepared;context=context_for(root,args,'cuda');protocol=make_protocol(context)
    key=('convnext_nano','tinyvit',.05,6);seed_everything(42)
    cache=publish_cache(root/'cuda',protocol,key[1],key[3],context['cache_rows'][(key[1],key[3])])
    info=context['baseline']['targets'][key[1]]
    model,cfg,_=args[3](info['model_run'],info['checkpoint'],'cuda')
    data=dataset(context['settings']['root'],context['baseline']['records'],rgb_transform(cfg))
    patch,_=load_patch(context['baseline']['patches'][(key[0],key[2])]['path'])
    run=evaluate_fixed(key,model,data,context,protocol,cache,patch,root/'cuda')
    assert read_cell(run,protocol)[3]['new_measurement']['device'].startswith('cuda')


def test_original_identity_parity_complete_portable_and_mismatch(prepared,tmp_path):
    root,args=prepared;context=context_for(root,args,'identity-check');protocol=make_protocol(context)
    result=validate_identity(context,root/'identity-proof',args[3])
    run=Path(result['identity_parity'])
    cfg,summary=read_identity_parity(run,protocol)
    assert summary['passed'] and summary['clean_predictions']==8 and summary['patched_predictions']==72
    assert summary['diagonal_conditions_verified']==12 and summary['off_diagonal_conditions']==36
    relocated=tmp_path/'relocated-proof';shutil.copytree(run,relocated)
    assert read_identity_parity(relocated,protocol)==(cfg,summary)
    # Any tampering, including a single comparison, invalidates a sealed proof.
    csv_path=relocated/'predictions.csv';csv_path.write_text(csv_path.read_text().replace(',0,0,True',',0,1,False',1))
    with pytest.raises(ValueError):read_identity_parity(relocated,protocol)
    def wrong(*a):
        model,cfg,info=args[3](*a)
        with torch.no_grad():model.classifier.bias[1]=3
        return model,cfg,info
    with pytest.raises(ValueError,match='sealed diagnostics'):
        validate_identity(context,root/'identity-mismatch',wrong)
    failed=next((root/'identity-mismatch/identity-parities').iterdir())
    assert (failed/'run_manifest.json').exists()
    assert read_identity_parity(failed,protocol,require_pass=False)[1]['mismatches']>0
    used=[False]
    def single(*a):
        model,cfg,info=args[3](*a)
        def hook(m,args,logits):
            if not used[0]:
                used[0]=True;logits=logits.clone();logits[0,1]=100
            return logits
        model.classifier.register_forward_hook(hook)
        return model,cfg,info
    with pytest.raises(ValueError,match='sealed diagnostics'):
        validate_identity(context,root/'identity-single-mismatch',single)
    single_run=next((root/'identity-single-mismatch/identity-parities').iterdir())
    assert read_identity_parity(single_run,protocol,require_pass=False)[1]['mismatches']==1
    with pytest.raises(ValueError,match='100%'):read_identity_parity(failed,protocol)


def test_identity_proof_required_and_resume_binding(prepared,tmp_path):
    from defenses.transfer_matrix import open_session
    root,args=prepared
    context=preflight(*args[:3],root/'identity-gate-matrix',root/'identity-gate-backup',args[3]);protocol=make_protocol(context)
    proof=validate_identity(context,root/'identity-gate-proof',args[3])
    run=Path(proof['identity_parity'])
    foreign=copy.deepcopy(protocol);foreign['sha256']='0'*64
    with pytest.raises(ValueError):read_identity_parity(run,foreign)
    with pytest.raises(FileNotFoundError):read_identity_parity(tmp_path/'missing',protocol)
    session=open_session(tmp_path/'sessions-root',protocol,cache_parity_sha256='a'*64,identity_parity_sha256=proof['manifest_sha256'])
    with pytest.raises(ValueError,match='Resume'):
        open_session(tmp_path/'sessions-root',protocol,session,'a'*64,'b'*64)
    parity=validate_clean_caches(context,root/'identity-gate-proof',args[3])
    with pytest.raises(ValueError,match='Identity parity is required'):
        evaluate_matrix(*args[:3],root/'identity-gate-matrix',root/'identity-gate-backup',loader=args[3],cache_parity=parity['cache_parity'])
    assert not (root/'identity-gate-matrix/sessions').exists()
