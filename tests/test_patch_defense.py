"""CPU mathematical regression and full synthetic 180-cell lifecycle."""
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
from torch import nn
from attacks.adversarial_patch import apply_patch, patch_side
from attacks.data import canonical_hash
from attacks.patch_io import write_csv
from attacks.matrix_storage import verify_zip
from defenses.preprocessing import GRID, Defense, transform
from defenses.patch_metrics import summarize, per_class, cluster_weights, bootstrap_values, pareto, interval
from defenses.patch_evaluation import evaluate, read_evaluation, model_fingerprint, validate_contents
from defenses.patch_artifacts import seal, verify_bundle, backup_bundle, extract_archive, safe_path
from defenses.patch_inputs import preflight, ARCHIVE_SHA256
from defenses.patch_inputs import scenarios, scenario_key, verify_current_inputs
from defenses.patch_report import statistics
from defenses.patch_screening import screen, verify_finished, read_screening, make_protocol, expected_cell, check_cell
from defenses.patch_smoke import fixtures, Toy
from defenses.patch_cli import main
from training.checkpoint import write_json
from training.consistency import file_digest
from training.validation import ClassificationMetrics


def test_research_archive_sha256_matches_verified_publication():
    assert ARCHIVE_SHA256 == "a70dce3a54d8367c4173b6a18ebad0a92d53be999daede30652a2d4604d12570"


def metric_rows():
    # Baseline successes: 0,1. Defense recovers 0 but introduces error on 2.
    return [dict(sample_id=str(i), image=image, true_class=y, baseline_clean=a, baseline_fixed=c,
                 defended_clean=b, defended_fixed=d)
            for i, (image, y, a, c, b, d) in enumerate([
                ('A', 0, 0, 1, 0, 0), ('A', 0, 0, 1, 1, 1),
                ('A', 1, 1, 1, 1, 0), ('B', 1, 0, 0, 1, 1)])]


def test_shared_asr_recovery_transitions_and_ten_class_f1():
    rows = metric_rows()
    m = summarize(rows)
    assert m['baseline_asr'] == 2/3 and m['shared_defended_asr'] == 2/3
    assert m['shared_asr_delta'] == 0 and m['conditional_defended_asr'] == 1/3
    assert m['attack_recovery'] == .5 and m['attack_recovery_count'] == 1
    assert m['clean_transitions'] == {'right_to_wrong': 1, 'wrong_to_right': 1}
    assert m['fixed_transitions'] == {'right_to_wrong': 1, 'wrong_to_right': 2}
    assert m['defended_fixed']['accuracy'] == .5
    expected = ClassificationMetrics()
    expected.update(torch.nn.functional.one_hot(torch.tensor([0, 1, 0, 1]), 10).float(), torch.tensor([0, 0, 1, 1]), 0)
    assert m['defended_fixed']['macro_f1'] == expected.compute()['macro_f1']
    classes = per_class(rows)
    assert len(classes) == 10 and classes[0]['baseline_asr'] == 1.
    assert classes[0]['attack_recovery'] == .5 and classes[1]['shared_defended_asr'] == 1.
    assert classes[9]['support'] == 0 and classes[9]['baseline_clean_f1'] == 0
    assert classes[9]['shared_defended_asr'] is None


def test_null_denominators_are_not_zero():
    row = dict(sample_id='a', image='A', true_class=1, baseline_clean=0, baseline_fixed=0,
               defended_clean=0, defended_fixed=1)
    m = summarize([row])
    for key in ('baseline_asr', 'shared_defended_asr', 'shared_asr_delta', 'conditional_defended_asr', 'attack_recovery'):
        assert m[key] is None
    clusters, weights = cluster_weights(['A'], 16, 42)
    draws = bootstrap_values([row], clusters, weights)
    assert interval(draws['baseline_asr']) == {'low': None, 'high': None, 'valid_replicates': 0, 'repeats': 16}
    row.update(baseline_clean=1, baseline_fixed=1)
    assert summarize([row])['attack_recovery'] is None


def test_cluster_bootstrap_weights_images_not_crops_and_pairing():
    rows = metric_rows()
    for r in rows:
        r.update(true_class=0, baseline_clean=0, defended_clean=0,
                 baseline_fixed=1 if r['image']=='A' else 0, defended_fixed=0)
    clusters, weights = cluster_weights([r['image'] for r in rows], 2000, 42)
    assert clusters == ['A', 'B'] and np.all(weights.sum(1) == 2)
    assert np.array_equal(weights, cluster_weights(['B', 'A', 'A', 'A'], 2000, 42)[1])
    draws = bootstrap_values(rows, clusters, weights)
    assert set(draws['baseline_asr']) == {0., .75, 1.}
    assert np.array_equal(draws['shared_asr_delta'], -draws['baseline_asr'])
    assert np.array_equal(draws['baseline_asr'], bootstrap_values(rows, clusters, weights)['baseline_asr'])
    assert np.all(draws['defended_clean_macro_f1'] == .1)
    assert interval(draws['baseline_asr'])['low'] == 0 and interval(draws['baseline_asr'])['high'] == 1


def test_architecture_and_overall_means_are_equal_scenario_not_pooled():
    cells=[]
    for model,area in scenarios():
        eligible={.05:1,.10:2,.15:4}[area]
        for index in range(15):
            rows=[dict(sample_id=str(i), image='A' if i<3 else 'B', true_class=0,
                baseline_clean=0 if i<eligible else 1, baseline_fixed=1 if i==0 else 0,
                defended_clean=0, defended_fixed=0) for i in range(4)]
            cells.append({'scenario':scenario_key(model,area),'defense_index':index,'rows':rows,
                'metrics':summarize(rows),'timing':dict(preprocess_seconds_per_object=.01,
                    inference_seconds_per_object=.02,total_seconds_per_object=.03)})
    bootstrap,contrasts,ranking=statistics(cells,64,42)
    for group in ('convnext_nano','tinyvit','convnext_base','vit_base','all-12-equal-weight'):
        estimate=next(r for r in bootstrap['estimates'] if r['group']==group and r['defense_index']==0)
        assert estimate['point']['baseline_asr']==pytest.approx((1+.5+.25)/3)
        assert estimate['point']['baseline_asr']!=pytest.approx(3/7)
    assert len(contrasts)==1785 and len(ranking)==15
    assert all(r['difference_a_minus_b']==0 for r in contrasts)


def test_pareto_uses_both_clean_quality_dimensions():
    rows = [dict(shared_asr_delta=a, clean_accuracy_change=b, clean_macro_f1_change=c)
            for a,b,c in [(-.3,-.2,0),(-.2,0,0),(-.1,-.1,-.1),(-.2,0,.01),(None,0,0)]]
    assert pareto(rows) == [True, False, False, True, False]


@pytest.mark.parametrize('defense', GRID)
def test_all_15_reference_transforms(defense):
    x = torch.linspace(0, 1, 3*9*9).reshape(1,3,9,9)
    before = x.clone()
    y = transform(x, defense)
    assert y.dtype == torch.float32 and y.shape == x.shape
    assert float(y.min()) >= 0 and float(y.max()) <= 1
    assert torch.equal(x, before)
    if defense.name == 'identity':
        assert torch.equal(x, y) and x.data_ptr() != y.data_ptr()
    elif defense.name == 'bitdepth':
        levels = 2**defense.bits-1
        assert torch.equal(y, torch.round(x*levels)/levels)
    elif defense.name == 'median':
        assert torch.allclose(y[:,:,4,4], x[:,:,4,4])
    elif defense.name == 'gaussian':
        assert torch.allclose(y[:,:,4,4], x[:,:,4,4], atol=1e-6)
    else:
        assert torch.equal(y, transform(x, defense))


def test_reference_module_is_byte_exact():
    import defenses.preprocessing as module
    # Pinned Stage 5 v2 module: original reference plus deterministic median sort.
    assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == '5d36fa9058dcfbe5abda1d4817ad55d7fc9656399ebb84d3c030e59c42d37582'


@pytest.mark.parametrize('bad', [torch.full((1,3,5,5), -1.), torch.ones(1,3,5,5).double(), torch.full((1,3,5,5), float('nan'))])
def test_transform_rejects_bad_rgb(bad):
    with pytest.raises(ValueError):
        transform(bad, GRID[0])


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp('patch-defense')
    return root, fixtures(root / 'fixtures', count=4)


def context_for(root, args, suffix):
    settings, registry, archive, loader = args
    return preflight(settings, registry, archive, root/suffix, root/(suffix+'-backup'), loader,
                     archive_sha256=file_digest(archive))


def test_patch_preprocessing_order_state_and_identity_diagnostics(prepared):
    root, args = prepared
    context = context_for(root, args, 'order')
    selection = context['matrix']['selection']
    original = context['diagonals'][('convnext_nano', .05)]['rows']
    image = torch.zeros(3,224,224)
    patch = torch.ones(3,patch_side(.05),patch_side(.05))
    data = [(image, obj['label']) for obj in selection['objects']]
    class Capture(Toy):
        def __init__(self):
            super().__init__()
            self.seen = []
        def forward(self, rgb):
            self.seen.append(rgb.detach().clone())
            return super().forward(rgb)
    model = Capture()
    model.train()
    model.bias.grad = torch.ones_like(model.bias)
    before = model_fingerprint(model)
    defense = GRID[1]
    protocol = make_protocol(context, 16)
    run = evaluate(model, data, selection, original, patch, .05, defense, root/'order',
                   expected_cell(protocol, ('convnext_nano',.05),1), batch_size=4)
    attacked = apply_patch(torch.stack([image]*4), patch, [(r['top'],r['left']) for r in original], .05)
    assert torch.equal(model.seen[1], transform(attacked, defense))
    assert not torch.equal(model.seen[1], apply_patch(torch.stack([image]*4), transform(patch[None], defense)[0],
        [(r['top'],r['left']) for r in original], .05))
    assert model_fingerprint(model) == before and model.training and model.bias.requires_grad
    read_evaluation(run)
    wrong = copy.deepcopy(original)
    wrong[0]['adversarial_prediction'] = 1
    with pytest.raises(ValueError, match='Identity differs'):
        evaluate(model, data, selection, wrong, patch, .05, GRID[0], root/'bad-identity',
                 expected_cell(protocol, ('convnext_nano',.05),0))
    failed = next((root/'bad-identity'/'evaluations').iterdir())
    assert (failed/'identity_mismatch.json').exists() and not (failed/'run_manifest.json').exists()
    assert json.loads((failed/'status.json').read_text())['state'] == 'failed'


def test_model_mutation_and_final_semantic_failure_never_seal(prepared, monkeypatch):
    import defenses.patch_evaluation as module
    root,args=prepared
    context=context_for(root,args,'finalization')
    selection=context['matrix']['selection']
    original=context['diagonals'][('convnext_nano',.05)]['rows']
    protocol=make_protocol(context,16)
    data=[(torch.zeros(3,224,224),o['label']) for o in selection['objects']]
    patch=torch.ones(3,patch_side(.05),patch_side(.05))
    class Mutating(Toy):
        def forward(self,rgb):
            self.bias.add_(1)
            return super().forward(rgb)
    with pytest.raises(ValueError,match='weights/buffers'):
        evaluate(Mutating(),data,selection,original,patch,.05,GRID[1],root/'mutating',
                 expected_cell(protocol,('convnext_nano',.05),1))
    assert not list((root/'mutating').glob('evaluations/*/run_manifest.json'))
    monkeypatch.setattr(module,'validate_contents',lambda _: (_ for _ in ()).throw(ValueError('final semantic failure')))
    with pytest.raises(ValueError,match='final semantic failure'):
        evaluate(Toy(),data,selection,original,patch,.05,GRID[1],root/'semantic-failure',
                 expected_cell(protocol,('convnext_nano',.05),1))
    failed=next((root/'semantic-failure'/'evaluations').iterdir())
    assert not (failed/'run_manifest.json').exists()
    assert json.loads((failed/'status.json').read_text())['state']=='failed'


def test_frozen_hash_archive_traversal_and_protected_paths(prepared, tmp_path):
    root, args = prepared
    s,r,a,loader = args
    with pytest.raises(ValueError, match='Checksum'):
        preflight(s,r,a,root/'wrong-sha',root/'wrong-sha-backup',loader,archive_sha256='0'*64)
    real = {**s, 'synthetic':False}
    with pytest.raises(ValueError, match='fixed'):
        preflight(real,r,a,root/'real',root/'real-backup',loader,archive_sha256=file_digest(a))
    with pytest.raises(ValueError, match='separate'):
        preflight(s,r,a,Path(r['patches'][0])/'oops',root/'oops-backup',loader,archive_sha256=file_digest(a))
    assert not (Path(r['patches'][0])/'oops').exists()
    bad = tmp_path/'unsafe.zip'
    with zipfile.ZipFile(bad,'w') as archive:
        archive.writestr('../escape.txt','bad')
    with pytest.raises(ValueError, match='Unsafe'):
        extract_archive(bad,file_digest(bad),tmp_path/'cache')
    assert not (tmp_path/'escape.txt').exists()
    context=context_for(root,args,'image-hash')
    image=next(iter(context['descriptor']['source_image_sha256']))
    context['descriptor']['source_image_sha256'][image]='0'*64
    with pytest.raises(ValueError,match='Checksum'):
        verify_current_inputs(context,images=True)


def test_full_180_resume_relocation_corruption_and_zip(prepared, capsys, tmp_path):
    root, args = prepared
    s,r,a,loader = args
    output, backup = root/'complete', root/'complete-backup'
    before = {str(p):file_digest(p) for p in (root/'fixtures').rglob('*') if p.is_file()}
    calls = []
    def interrupt(*args, **kwargs):
        defense = args[6]
        calls.append((args[8]['scenario'],args[8]['defense_index']))
        if len(calls) <= 12:
            assert defense.name == 'identity'
        if len(calls) == 14:
            raise RuntimeError('controlled interruption')
        return evaluate(*args, **kwargs)
    options = dict(loader=loader, archive_sha256=file_digest(a), repeats=16)
    with pytest.raises(RuntimeError, match='controlled'):
        screen(s,r,a,output,backup,evaluator=interrupt,**options)
    session = next((output/'sessions').iterdir())
    assert len(json.loads((session/'progress.json').read_text())['cells']) == 13
    finished = set(calls[:-1])
    def remaining(*args,**kwargs):
        assert json.loads((session/'status.json').read_text())['state']=='running'
        assert (args[8]['scenario'],args[8]['defense_index']) not in finished
        return evaluate(*args,**kwargs)
    result = screen(s,r,a,output,backup,evaluator=remaining,**options)
    assert result['cells'] == 180
    assert verify_finished(session) == result
    forged=tmp_path/'forged-session'/session.name
    shutil.copytree(session,forged)
    cfg=json.loads((forged/'config.json').read_text())
    cfg['protocol_sha256']='0'*64
    write_json(forged/'config.json',cfg)
    seal_data=json.loads((forged/'final_manifest.json').read_text())
    seal_data['sha256']['config.json']=file_digest(forged/'config.json')
    write_json(forged/'final_manifest.json',seal_data)
    with pytest.raises(ValueError,match='protocol'):
        verify_finished(forged,artifact_root=output)
    assert verify_finished(backup/'sessions'/session.name,artifact_root=backup) == result
    screening = output/result['screening']
    protocol, cells = read_screening(screening)
    assert len(cells)==180 and all(c['metrics']['shared_asr_delta']==0 for c in cells)
    for name, count in [('summary.csv',180),('predictions.csv',720),('per_class.csv',1800)]:
        with (output/result['report']/name).open() as stream:
            assert len(list(csv.DictReader(stream))) == count
    with (output/result['report']/'paired_contrasts.csv').open() as stream:
        contrasts=list(csv.DictReader(stream))
    assert len(contrasts)==1785 and all(float(row['difference_a_minus_b'])==0 for row in contrasts)
    verify_zip(session/'results.zip',result['archive_entries'])
    corrupt_zip=tmp_path/'extra-member.zip'
    shutil.copyfile(session/'results.zip',corrupt_zip)
    with zipfile.ZipFile(corrupt_zip,'a') as archive:
        archive.writestr('foreign.txt','not part of this publication')
    with pytest.raises(ValueError,match='coverage'):
        verify_zip(corrupt_zip,result['archive_entries'])
    assert not any(name.endswith('.pt') or 'images/' in name for name in result['archive_entries'])
    assert 'manifest.json' in result['archive_entries']
    assert before == {str(p):file_digest(p) for p in (root/'fixtures').rglob('*') if p.is_file()}
    assert screen(s,r,a,output,backup,evaluator=lambda *a,**k:pytest.fail('Must reuse'),**options)==result
    # Portable final ZIP: no original directory, model or dataset is needed.
    moved = tmp_path/'relocated'
    with zipfile.ZipFile(session/'results.zip') as archive:
        archive.extractall(moved)
    main(['verify','--screening',str(moved/result['screening']),'--artifact-root',str(moved),
          '--report',str(moved/result['report']),'--result-archive',str(session/'results.zip'),
          '--archive-sha256',result['archive_sha256']])
    target=Path(cells[1]['run'])
    mirrored=backup/'evaluations'/target.name
    (mirrored/'metrics.json').unlink()
    backup_bundle(target,backup) # Repair only a missing owned file.
    assert read_evaluation(mirrored)[2] == cells[1]['metrics']
    # A single-byte corruption is rejected, never silently replaced.
    (mirrored/'metrics.json').write_text('{}')
    with pytest.raises(ValueError):
        backup_bundle(target,backup)
    copied=moved/'evaluations'/target.name
    (copied/'predictions.csv').write_text((copied/'predictions.csv').read_text().replace('toy-0.png','foreign.png',1))
    with pytest.raises(ValueError):
        read_screening(moved/result['screening'],artifact_root=moved)
    # Semantic consistency must reject a resealed foreign label, not just checksums.
    foreign=tmp_path/'foreign'
    shutil.copytree(target,foreign)
    with (foreign/'predictions.csv').open() as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
    rows[0]['true_class']='9'
    write_csv(foreign/'predictions.csv',rows,fields)
    (foreign/'run_manifest.json').unlink();seal(foreign)
    with pytest.raises(ValueError,match='identity'):
        read_evaluation(foreign)
    (foreign/'run_manifest.json').unlink()
    write_csv(foreign/'predictions.csv',rows[:-1],fields)
    with pytest.raises(ValueError,match='Incomplete'):
        validate_contents(foreign)
    # Individually valid artifact with another baseline must not join this screening.
    substituted=tmp_path/'substituted'
    shutil.copytree(target,substituted)
    base=json.loads((substituted/'baseline.json').read_text())
    base[0]['clean_prediction']=1
    write_json(substituted/'baseline.json',base)
    cfg=json.loads((substituted/'config.json').read_text())
    cfg['baseline_rows_sha256']=canonical_hash(base)
    write_json(substituted/'config.json',cfg)
    with (substituted/'predictions.csv').open() as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;changed=list(reader)
    changed[0]['baseline_clean']='1'
    write_csv(substituted/'predictions.csv',changed,fields)
    typed=[{**row, **{k:int(row[k]) for k in ('true_class','baseline_clean','baseline_fixed','defended_clean','defended_fixed')}} for row in changed]
    write_json(substituted/'metrics.json',summarize(typed))
    write_json(substituted/'per_class.json',per_class(typed))
    (substituted/'run_manifest.json').unlink();seal(substituted)
    read_evaluation(substituted) # Checksums and its own metrics are internally valid.
    with pytest.raises(ValueError,match='Incompatible'):
        check_cell(substituted,protocol)


def test_identity_only_stops_before_active_and_resumes(prepared):
    root, args = prepared
    settings, registry, archive, loader = args
    output, backup = root/'identity-stage', root/'identity-stage-backup'
    options = dict(loader=loader, archive_sha256=file_digest(archive), repeats=16)
    identity_calls = []

    def identity_evaluator(*call_args, **kwargs):
        defense = call_args[6]
        identity_calls.append((call_args[8]['scenario'], call_args[8]['defense_index']))
        assert defense.name == 'identity'
        return evaluate(*call_args, **kwargs)

    checkpoint = screen(settings, registry, archive, output, backup,
                        evaluator=identity_evaluator, identity_only=True, **options)
    assert checkpoint['state'] == 'identity_complete'
    assert checkpoint['cells'] == 12
    assert checkpoint['active_defenses_started'] is False
    assert len(identity_calls) == 12
    assert all(index == 0 for _, index in identity_calls)
    session = output / checkpoint['session']
    assert json.loads((session/'status.json').read_text())['state'] == 'identity_complete'
    assert len(json.loads((session/'progress.json').read_text())['cells']) == 12
    assert len(list((output/'evaluations').glob('*/run_manifest.json'))) == 12

    active_calls = []
    def active_evaluator(*call_args, **kwargs):
        defense = call_args[6]
        active_calls.append((call_args[8]['scenario'], call_args[8]['defense_index']))
        assert defense.name != 'identity'
        return evaluate(*call_args, **kwargs)

    result = screen(settings, registry, archive, output, backup, session=session,
                    evaluator=active_evaluator, **options)
    assert result['state'] == 'completed' and result['cells'] == 180
    assert len(active_calls) == 168
    assert all(index != 0 for _, index in active_calls)
    assert verify_finished(session) == result


def test_identity_failure_globally_blocks_all_active_defenses(prepared):
    root,args=prepared
    s,r,a,loader=args
    calls=[]
    def fail_identity(*args,**kwargs):
        calls.append(args[6].name)
        assert args[6].name=='identity'
        if len(calls)==12:
            raise ValueError('historical mismatch')
        return evaluate(*args,**kwargs)
    with pytest.raises(ValueError,match='historical mismatch'):
        screen(s,r,a,root/'gate',root/'gate-backup',loader=loader,evaluator=fail_identity,
               archive_sha256=file_digest(a),repeats=16)
    assert len(calls)==12 and set(calls)=={'identity'}
