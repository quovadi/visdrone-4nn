"""All-Identity gate, sequential targets, immutable cells and resumable ledger."""
import gc
import importlib.metadata
import json
from pathlib import Path
import shutil
import traceback
import torch
from attacks.data import canonical_hash, dataset
from attacks.preprocessing import rgb_transform
from attacks.patch_training import load_patch
from attacks.patch_cli import classifier
from attacks.patch_io import now
from attacks.matrix_storage import exclusive_lock, same_file, verify_zip
from defenses.preprocessing import GRID
from defenses.patch_artifacts import create, seal, verify_bundle, safe_path, backup_bundle, package
from defenses.patch_evaluation import evaluate, read_evaluation, model_fingerprint, recorded_grid_is_valid
from defenses.patch_inputs import preflight, scenarios, scenario_key, verify_current_inputs, protect_paths
from defenses.patch_report import build_report, validate_report
from training.checkpoint import write_json, atomic_save
from training.consistency import file_digest
from training.run import seed_everything
from training.storage import check_separate


def make_protocol(context, repeats):
    if not context['matrix']['descriptor']['synthetic'] and repeats != 2000:
        raise ValueError('Research protocol requires 2000 bootstrap repeats')
    descriptor = {'inputs': context['descriptor'], 'grid': [d.record() for d in GRID],
                  'bootstrap_repeats': repeats, 'bootstrap_seed': 42,
                  'metric_definition': 'baseline-clean denominator; shared delta=defended-minus-baseline',
                  'identity_gate': 'all 12 complete before any active defense',
                  'runtime_versions': {name: importlib.metadata.version(name) for name in
                                       ('torch', 'torchvision', 'timm', 'numpy', 'Pillow', 'matplotlib')},
                  'evaluation_version': 2,
                  'implementation_sha256': {name: file_digest(Path(__file__).parent / name) for name in
                      ('preprocessing.py', 'patch_evaluation.py', 'patch_metrics.py', 'patch_report.py',
                       'patch_screening.py', 'patch_inputs.py', 'patch_artifacts.py')}}
    return {'descriptor': descriptor, 'sha256': canonical_hash(descriptor)}


def expected_cell(protocol, scenario, defense_index):
    descriptor = protocol['descriptor']
    name, area = scenario
    key = scenario_key(name, area)
    inputs = descriptor['inputs']
    matrix = inputs['matrix']
    return {'protocol_sha256': protocol['sha256'], 'scenario': key,
            'defense_index': defense_index, 'historical_manifest_sha256': inputs['diagonals'][key]['manifest_sha256'],
            'baseline_rows_sha256': inputs['diagonals'][key]['baseline_rows_sha256'],
            'patch_sha256': matrix['patches'][key]['metadata']['patch_sha256'],
            'checkpoint_sha256': matrix['targets'][name]['info']['checkpoint_sha256'],
            'target_model': name, 'area_fraction': area,
            'data_config': matrix['targets'][name]['data_config'],
            'subset_sha256': matrix['settings']['subset_sha256'],
            'precision': 'fp32', 'batch_size': matrix['settings']['batch_size'],
            'device': matrix['settings']['device'],
            'order': 'crop-patch-preprocess-PixelModel', 'defense': descriptor['grid'][defense_index]}


def check_cell(run, protocol):
    cfg, rows, metrics, timing = read_evaluation(run)
    index = cfg['defense_index']
    if type(index) is not int or not 0 <= index < 15:
        raise ValueError('Unknown defense index')
    key = (cfg['target_model'], cfg['area_fraction'])
    if key not in scenarios() or any(cfg.get(k) != v for k, v in expected_cell(protocol, key, index).items()):
        raise ValueError('Incompatible completed patch-defense evaluation')
    return {'run': str(Path(run).resolve()), 'scenario': scenario_key(*key), 'defense_index': index,
            'rows': rows, 'metrics': metrics, 'timing': timing,
            'manifest_sha256': file_digest(Path(run) / 'run_manifest.json')}


def validate_screening_contents(run, *, artifact_root=None):
    """Semantic gate used before sealing and on every subsequent read."""
    run = Path(run)
    cfg = json.loads((run / 'config.json').read_text())
    protocol = cfg['protocol']
    if canonical_hash(protocol['descriptor']) != protocol['sha256']:
        raise ValueError('Screening protocol digest mismatch')
    if not recorded_grid_is_valid(protocol['descriptor']['grid']):
        raise ValueError('Screening defense grid/codec metadata is invalid')
    root = Path(artifact_root) if artifact_root is not None else run.parent.parent
    inventory = json.loads((run / 'inventory.json').read_text())
    expected = [(scenario_key(*s), i) for s in scenarios() for i in range(15)]
    if [(e['scenario'], e['defense_index']) for e in inventory] != expected:
        raise ValueError('Screening requires complete ordered 180-cell coverage')
    cells, reference = [], {}
    for entry in inventory:
        path = safe_path(root, entry['path'])
        if Path(entry['path']).parts != ('evaluations', path.name):
            raise ValueError('Unexpected evaluation inventory layout')
        same_file(path / 'run_manifest.json', entry['manifest_sha256'])
        cell = check_cell(path, protocol)
        if (cell['scenario'], cell['defense_index']) != (entry['scenario'], entry['defense_index']):
            raise ValueError('Inventory points to another cell')
        signature = [(r['sample_id'], r['true_class'], r['baseline_clean'], r['baseline_fixed']) for r in cell['rows']]
        if cell['scenario'] in reference and signature != reference[cell['scenario']]:
            raise ValueError('Cross-defense paired baseline predictions differ')
        reference[cell['scenario']] = signature
        cells.append(cell)
    return protocol, cells


def read_screening(run, *, artifact_root=None):
    """Portable: inventory paths are relative to one explicitly selected root."""
    verify_bundle(run, 'screenings')
    return validate_screening_contents(run, artifact_root=artifact_root)


def collect(output, protocol):
    cells = {}
    for run in sorted((Path(output) / 'evaluations').glob('*')):
        if not (run / 'config.json').is_file():
            continue
        cfg = json.loads((run / 'config.json').read_text())
        if cfg.get('protocol_sha256') != protocol['sha256']:
            continue
        status = json.loads((run / 'status.json').read_text())['state']
        if status != 'completed' and not (run / 'run_manifest.json').exists():
            continue  # Retain diagnostic partials; never turn them into research rows.
        cell = check_cell(run, protocol)
        key = (cell['scenario'], cell['defense_index'])
        if key in cells:
            raise ValueError('Duplicate completed patch-defense cell')
        cells[key] = cell
    return cells


def verify_finished(session, *, artifact_root=None, archive=None, recompute=True):
    session = Path(session)
    root = Path(artifact_root) if artifact_root is not None else session.parent.parent
    manifest = json.loads((session / 'final_manifest.json').read_text())
    if manifest.get('schema') != 'patch-defense-final-v1' or manifest.get('state') != 'completed':
        raise ValueError('Screening session is not completed')
    required = {'config.json', 'progress.json', 'publications.json', 'result.json', 'status.json'}
    if set(manifest['sha256']) != required or json.loads((session / 'status.json').read_text())['state'] != 'completed':
        raise ValueError('Final session inventory/status is incomplete')
    for name, digest in manifest['sha256'].items():
        same_file(safe_path(session, name), digest)
    result = json.loads((session / 'result.json').read_text())
    screening = safe_path(root, result['screening'])
    same_file(screening / 'run_manifest.json', result['screening_manifest_sha256'])
    protocol, cells = read_screening(screening, artifact_root=root)
    config = json.loads((session / 'config.json').read_text())
    if (config['protocol'] != protocol or config['protocol_sha256'] != protocol['sha256']
            or result.get('state') != 'completed' or result.get('cells') != 180
            or result.get('session') != f'sessions/{config["run_id"]}'
            or result.get('archive') != f'sessions/{config["run_id"]}/results.zip'):
        raise ValueError('Final session protocol/result differs from screening')
    publications = json.loads((session / 'publications.json').read_text())
    if any(result.get(k) != v for k, v in publications.items()):
        raise ValueError('Session publication pointers differ')
    expected_progress = {f'{c["scenario"]}|{c["defense_index"]}': {
        'path': f'evaluations/{Path(c["run"]).name}', 'manifest_sha256': c['manifest_sha256']} for c in cells}
    if json.loads((session / 'progress.json').read_text()) != {'protocol_sha256': protocol['sha256'], 'cells': expected_progress}:
        raise ValueError('Final progress differs from completed 180-cell inventory')
    report = safe_path(root, result['report'])
    same_file(report / 'run_manifest.json', result['report_manifest_sha256'])
    cfg = verify_bundle(report, 'reports')
    if cfg['protocol_sha256'] != protocol['sha256'] or cfg['repeats'] != protocol['descriptor']['bootstrap_repeats']:
        raise ValueError('Report belongs to another screening protocol')
    validate_report(report, cells, recompute=recompute)
    archive_path = Path(archive) if archive is not None else session / 'results.zip'
    same_file(archive_path, result['archive_sha256'])
    expected_entries = package(archive_path, [Path(c['run']) for c in cells] + [screening, report])
    if expected_entries != result['archive_entries']:
        raise ValueError('Archive manifest differs from verified publication files')
    return result


def mirror_session(session, backup):
    """Repair missing owned final mirror files; never replace mismatched bytes."""
    session, backup = Path(session), Path(backup)
    result = verify_finished(session)
    root = session.parent.parent
    _, cells = read_screening(safe_path(root, result['screening']))
    for cell in cells:
        backup_bundle(cell['run'], backup)
    for name in ('screening', 'report'):
        backup_bundle(safe_path(root, result[name]), backup)
    target = backup / 'sessions' / session.name
    target.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((session / 'final_manifest.json').read_text())
    for name, digest in {**manifest['sha256'], 'final_manifest.json': file_digest(session / 'final_manifest.json'),
                         'results.zip': result['archive_sha256']}.items():
        path = safe_path(target, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == 'status.json' and path.exists() and not (target / 'final_manifest.json').exists():
            previous = json.loads(path.read_text())
            if previous.get('state') == 'identity_complete':
                # Only mutable bookkeeping in an OWNED, unsealed staged backup.
                # Completed cells/manifests and sealed session mirrors are immutable.
                same_file(target / 'config.json', file_digest(session / 'config.json'))
                expected_identity = [{'scenario': c['scenario'], 'manifest_sha256': c['manifest_sha256']}
                                     for c in cells if c['defense_index'] == 0]
                if (previous.get('session') != f'sessions/{session.name}' or previous.get('cells') != 12
                        or previous.get('active_defenses_started') is not False
                        or previous.get('identity_cells') != expected_identity):
                    raise ValueError('Conflicting Identity checkpoint in partial backup')
                atomic_save(path, lambda p: shutil.copyfile(session / name, p))
        if path.exists():
            same_file(path, digest)
        else:
            atomic_save(path, lambda p: shutil.copyfile(session / name, p))
            same_file(path, digest)
    verify_finished(target, artifact_root=backup, recompute=False)
    return target


def screen(settings, registry, archive, output, backup, *, session=None, repeats=2000,
           loader=classifier, archive_sha256=None, evaluator=evaluate, identity_only=False):
    output, backup = Path(output).resolve(), Path(backup).resolve()
    protect_paths(settings, registry, archive, output, backup)
    with exclusive_lock(output / '.screen.lock'):
        context = preflight(settings, registry, archive, output, backup, loader, archive_sha256)
        protocol = make_protocol(context, repeats)
        base = output / 'sessions'
        if session is None:
            candidates = [p for p in base.glob('*') if (p / 'config.json').exists()
                and json.loads((p / 'config.json').read_text()).get('protocol_sha256') == protocol['sha256']]
            if len(candidates) > 1:
                raise ValueError('Ambiguous sessions; pass --session explicitly')
            session = candidates[0] if candidates else None
        if session is not None:
            session = Path(session).resolve()
            if session.parent != base or json.loads((session / 'config.json').read_text())['protocol'] != protocol:
                raise ValueError('Resume session protocol/path differs')
        else:
            session = create(output, 'sessions', {'protocol': protocol, 'protocol_sha256': protocol['sha256']})
        if (session / 'final_manifest.json').exists():
            result = verify_finished(session)
            mirror_session(session, backup)
            return result
        try:
            write_json(session / 'status.json', {'state': 'running', 'updated_utc': now()})
            cells = collect(output, protocol)
            progress = {'protocol_sha256': protocol['sha256'], 'cells': {}}
            # Recover a committed cell only if its entire local directory is missing.
            if (session / 'progress.json').exists():
                old = json.loads((session / 'progress.json').read_text())
                for entry in old['cells'].values():
                    local = safe_path(output, entry['path'])
                    if not local.exists():
                        saved = safe_path(backup, entry['path'])
                        same_file(saved / 'run_manifest.json', entry['manifest_sha256'])
                        backup_bundle(saved, output)
                    same_file(local / 'run_manifest.json', entry['manifest_sha256'])
                cells = collect(output, protocol)
            if identity_only and any(cell['defense_index'] != 0 for cell in cells.values()):
                raise ValueError('Identity-only mode refuses a session that already contains active-defense cells')

            def persist(cell):
                backup_bundle(cell['run'], backup)
                key = f'{cell["scenario"]}|{cell["defense_index"]}'
                progress['cells'][key] = {'path': f'evaluations/{Path(cell["run"]).name}',
                                          'manifest_sha256': cell['manifest_sha256']}
                write_json(session / 'progress.json', progress)
                mirror = backup / 'sessions' / session.name
                mirror.mkdir(parents=True, exist_ok=True)
                if (mirror / 'config.json').exists():
                    same_file(mirror / 'config.json', file_digest(session / 'config.json'))
                else:
                    if any(mirror.iterdir()):
                        raise ValueError('Unowned partial session backup')
                    atomic_save(mirror / 'config.json', lambda p: shutil.copyfile(session / 'config.json', p))
                write_json(mirror / 'progress.json', progress)

            for cell in cells.values():
                persist(cell)
            seed_everything(42)
            device = context['matrix']['descriptor']['settings']['device']
            if device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA required for research execution; CPU preflight is available')
            # Two passes intentionally enforce a GLOBAL all-12 Identity gate.
            for phase in ('identity', 'active'):
                for name in ('convnext_nano', 'tinyvit', 'convnext_base', 'vit_base'):
                    indices = [0] if phase == 'identity' else list(range(1, 15))
                    pending = [(area, i) for area in (.05, .10, .15) for i in indices
                               if (scenario_key(name, area), i) not in cells]
                    if not pending:
                        continue
                    target = context['matrix']['targets'][name]
                    model = None
                    try:
                        verify_current_inputs(context, images=True)
                        model, cfg, info = loader(target['model_run'], target['checkpoint'], device)
                        if info != target['info'] or cfg != target['data_config']:
                            raise ValueError('Target identity changed after preflight')
                        data = dataset(settings['root'], context['matrix']['records'], rgb_transform(cfg))
                        for area, index in pending:
                            verify_current_inputs(context)
                            historical = context['diagonals'][(name, area)]
                            patch, meta = load_patch(context['matrix']['patches'][(name, area)]['path'])
                            if meta['patch_sha256'] != expected_cell(protocol, (name, area), index)['patch_sha256']:
                                raise ValueError('Patch changed after preflight')
                            before = model_fingerprint(model)
                            run = evaluator(model, data, context['matrix']['selection'], historical['rows'],
                                patch, area, GRID[index], output, expected_cell(protocol, (name, area), index),
                                batch_size=settings['batch_size'])
                            if model_fingerprint(model) != before:
                                raise ValueError('Classifier mutated during screening')
                            verify_current_inputs(context)
                            cell = check_cell(run, protocol)
                            if (cell['scenario'], cell['defense_index']) != (scenario_key(name, area), index):
                                raise ValueError('Evaluator returned another scenario/defense')
                            cells[(cell['scenario'], cell['defense_index'])] = cell
                            persist(cell)
                            print(f'COMPLETED {cell["scenario"]} defense={index} {len(cells)}/180', flush=True)
                    finally:
                        del model
                        gc.collect()
                        if device == 'cuda':
                            torch.cuda.empty_cache()
                if phase == 'identity':
                    if any((scenario_key(*s), 0) not in cells for s in scenarios()):
                        raise ValueError('All 12 Identity evaluations must pass before active screening')
                    if identity_only:
                        # Commit a deliberate checkpoint after the global Identity gate; no active cell is started.
                        verify_current_inputs(context, images=True)
                        identity_cells = [cells[(scenario_key(*s), 0)] for s in scenarios()]
                        checkpoint = {'state': 'identity_complete', 'cells': 12,
                            'identity_cells': [{'scenario': cell['scenario'],
                                'manifest_sha256': cell['manifest_sha256']} for cell in identity_cells],
                            'session': f'sessions/{session.name}', 'active_defenses_started': False}
                        write_json(session / 'status.json', {**checkpoint, 'finished_utc': now()})
                        mirror = backup / 'sessions' / session.name
                        write_json(mirror / 'status.json', {**checkpoint, 'finished_utc': now()})
                        return checkpoint
            ordered = [cells[(scenario_key(*s), i)] for s in scenarios() for i in range(15)]
            verify_current_inputs(context, images=True)
            # Reuse a sealed screening/report if packaging was interrupted.
            if (session / 'publications.json').exists():
                publications = json.loads((session / 'publications.json').read_text())
                screening = safe_path(output, publications['screening'])
                report = safe_path(output, publications['report'])
                same_file(screening / 'run_manifest.json', publications['screening_manifest_sha256'])
                same_file(report / 'run_manifest.json', publications['report_manifest_sha256'])
                read_screening(screening)
                verify_bundle(report, 'reports')
                validate_report(report, ordered)
            else:
                screening = create(output, 'screenings', {'protocol': protocol})
                inventory = [{'scenario': c['scenario'], 'defense_index': c['defense_index'],
                              'path': f'evaluations/{Path(c["run"]).name}', 'manifest_sha256': c['manifest_sha256']}
                             for c in ordered]
                write_json(screening / 'inventory.json', inventory)
                # All individual semantics and coverage verified before commit.
                if len(inventory) != 180 or len({(e['scenario'], e['defense_index']) for e in inventory}) != 180:
                    raise ValueError('Incomplete 180-cell coverage')
                validate_screening_contents(screening)
                seal(screening)
                read_screening(screening)
                report = build_report(ordered, output, protocol, repeats)
                publications = {'screening': f'screenings/{screening.name}', 'report': f'reports/{report.name}',
                    'screening_manifest_sha256': file_digest(screening / 'run_manifest.json'),
                    'report_manifest_sha256': file_digest(report / 'run_manifest.json')}
                write_json(session / 'publications.json', publications)
            backup_bundle(screening, backup)
            backup_bundle(report, backup)
            entries = package(session / 'results.zip', [Path(c['run']) for c in ordered] + [screening, report])
            result = {**publications, 'state': 'completed', 'cells': 180,
                      'session': f'sessions/{session.name}', 'archive': f'sessions/{session.name}/results.zip',
                      'archive_sha256': file_digest(session / 'results.zip'), 'archive_entries': entries}
            write_json(session / 'result.json', result)
            write_json(session / 'status.json', {'state': 'completed', 'finished_utc': now()})
            write_json(session / 'final_manifest.json', {'schema': 'patch-defense-final-v1', 'state': 'completed',
                'sha256': {name: file_digest(session / name) for name in
                           ('config.json', 'progress.json', 'publications.json', 'result.json', 'status.json')}})
            verify_finished(session, recompute=False)
            mirror_session(session, backup)
            return result
        except BaseException as error:
            if not (session / 'final_manifest.json').exists():
                write_json(session / 'status.json', {'state': 'failed', 'finished_utc': now(), 'error': str(error)})
                write_json(session / 'failure.json', {'traceback': traceback.format_exc()})
            raise
