"""Component compatibility against two pinned histories, never whole-hash equality."""
import copy
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import shutil
import torch
from attacks.data import canonical_hash
from attacks.adversarial_patch import MODELS, AREAS
from attacks.patch_matrix import preflight as baseline_preflight, validate_cell, required_existing, verify_inputs
from attacks.patch_cli import classifier
from attacks.matrix_storage import same_file, verify_export
from defenses.patch_inputs import ARCHIVE_SHA256
from defenses.patch_artifacts import safe_path, extract_archive, verify_bundle
from defenses.patch_screening import read_screening
from defenses.patch_report import validate_report
from defenses.preprocessing import GRID, Defense
from defenses.transfer_artifacts import verify_tree, tree_inventory, tree_digest
from training.consistency import file_digest
from training.storage import check_separate
from defenses.transfer_runtime import original_runtime

INDICES = (0, 3, 4, 6, 14)
EXPECTED = (Defense(), Defense('gaussian', 5, 1.), Defense('gaussian', 5, 1.5),
            Defense('median', 5), Defense('jpeg', quality=50))
DEFAULT_CONFIG = Path(__file__).resolve().parents[1]/'configs'/'patch_transfer_defense.json'


def plan():
    return [(s, t, a, d) for t in MODELS for s in MODELS for a in AREAS for d in INDICES]


def key_string(key):
    return f'{key[0]}|{key[1]}|{key[2]:.2f}|{key[3]}'


def scenario(key):
    return key_string((*key[:3], 0)).rsplit('|', 1)[0]


def provenance_kind(key):
    return 'historical_identity' if key[3] == 0 else ('historical_diagonal_defense'
        if key[0] == key[1] else 'new_off_diagonal_defense')


def protect(settings, registry, options, output, backup):
    output, backup = Path(output).resolve(), Path(backup).resolve()
    check_separate(output, backup)
    paths = [settings['root'], Path(settings['validation_index']).parent, options['screening_root'], options['train_index']]
    paths += [p for p in (options.get('matrix_root'), options.get('matrix_archive')) if p]
    paths += registry['patches'] + [v[k] for v in registry['models'].values() for k in ('model_run', 'checkpoint')]
    for root in (output, backup):
        for value in paths:
            check_separate(root, value)
        if any((p/'run_manifest.json').exists() or (p/'commit.json').exists() for p in (root, *root.parents)):
            raise ValueError('Output cannot be inside a publication')


def validate_grid(recorded, selected):
    if tuple(selected) != INDICES or len(recorded) != 15:
        raise ValueError('Historical defense indices must be exactly 0,3,4,6,14')
    for index, expected in zip(INDICES, EXPECTED):
        params = {name: recorded[index].get(name) for name in asdict(expected)}
        if params != asdict(expected) or asdict(GRID[index]) != asdict(expected):
            raise ValueError(f'Historical defense index {index} was remapped')
        if recorded[index] != GRID[index].record():
            raise ValueError('Serialized preprocessing/codec differs from current evaluation runtime')


def historical_baseline(rows):
    return [(r['sample_id'], r['true_class'], r['clean_prediction'], r['adversarial_prediction']) for r in rows]


def paired_baseline(rows):
    return [(r['sample_id'], r['true_class'], r['baseline_clean'], r['baseline_fixed']) for r in rows]


def preflight(settings, registry, options, output, backup, loader=classifier):
    output, backup = Path(output).resolve(), Path(backup).resolve()
    protect(settings, registry, options, output, backup)
    synthetic = settings['synthetic']
    if not synthetic:
        reference = json.loads(DEFAULT_CONFIG.read_text())
        for name in reference:
            if name not in ('matrix_root', 'matrix_archive', 'screening_root', 'train_index') and options[name] != reference[name]:
                raise ValueError(f'Research protocol pin changed: {name}')
    if bool(options.get('matrix_root')) == bool(options.get('matrix_archive')):
        raise ValueError('Provide exactly one explicit matrix root OR archive')
    if options.get('matrix_archive'):
        original = extract_archive(options['matrix_archive'], options['matrix_archive_sha256'], safe_path(output, 'inputs'))
    else:
        original = Path(options['matrix_root']).resolve()
    original_files = verify_tree(original, options['matrix_tree_sha256'], options['matrix_files'])
    same_file(Path(options['train_index']), settings['train_index_sha256'])
    settings = copy.deepcopy(settings)
    subset_id = Path(settings['subset']).parent.name
    settings['subset'] = str(original/'subsets'/subset_id/'subset.json')
    settings['required_existing']['path'] = str(original/'evaluations'/Path(settings['required_existing']['path']).name)
    context = baseline_preflight(settings, registry, output/'.preflight', backup/'.preflight', loader)
    required_existing(context)
    original_cells, clean = {}, {}
    for path in sorted((original/'evaluations').iterdir()):
        key, cfg, rows, metrics = validate_cell(path, context)
        if key in original_cells:
            raise ValueError('Duplicate historical transfer cell')
        signature = [(r['sample_id'], r['true_class'], r['clean_prediction']) for r in rows]
        if key[1] in clean and clean[key[1]] != signature:
            raise ValueError('Original target clean predictions differ across source patches')
        clean[key[1]] = signature
        original_cells[key] = {'run': str(path), 'rows': rows, 'config': cfg, 'metrics': metrics,
                               'manifest_sha256': file_digest(path/'run_manifest.json')}
    if set(original_cells) != {(s,t,a) for s in MODELS for t in MODELS for a in AREAS}:
        raise ValueError('Original transfer matrix is not complete 48/48')
    if not synthetic:
        verify_export(original/'matrix_export')
    root = Path(options['screening_root']).resolve()
    screening = safe_path(root, f'screenings/{options["screening_id"]}')
    same_file(screening/'run_manifest.json', options['screening_manifest_sha256'])
    old, screened = read_screening(screening, artifact_root=root)
    descriptor = old['descriptor']
    if old['sha256'] != options['screening_protocol_sha256'] or descriptor['evaluation_version'] != 2:
        raise ValueError('Historical screening protocol/version mismatch')
    validate_grid(descriptor['grid'], options['defense_indices'])
    # Compare relevant numerical/algorithm components, NOT all protocol fields/paths.
    for name in ('preprocessing.py', 'patch_evaluation.py', 'patch_metrics.py'):
        same_file(Path(__file__).parent/name, descriptor['implementation_sha256'][name])
    for name in ('torch', 'torchvision', 'timm', 'Pillow', 'numpy'):
        if descriptor['runtime_versions'][name] != importlib.metadata.version(name):
            raise ValueError(f'Incompatible historical numerical runtime: {name}')
    old_inputs = descriptor['inputs']
    old_settings = old_inputs['matrix']['settings']
    for name in ('train_index_sha256','validation_index_sha256','subset_sha256','subset_file_sha256',
                 'samples','batch_size','placement_seed','train_subset_sha256','train_samples'):
        if old_settings[name] != settings[name]:
            raise ValueError(f'Historical frozen/placement protocol differs: {name}')
    if bool(old_inputs['matrix']['synthetic']) != synthetic:
        raise ValueError('Synthetic/research histories cannot be combined')
    images = {image: file_digest(Path(settings['root'])/image) for image in sorted({r.image for r in context['records']})}
    if len(images) != options['images'] or images != old_inputs['source_image_sha256']:
        raise ValueError('Historical/current source-image count or pixels differ')
    for name in MODELS:
        current = context['targets'][name]
        previous = old_inputs['matrix']['targets'][name]
        if (previous['info']['checkpoint_sha256'] != current['info']['checkpoint_sha256']
                or previous['info']['model_id'] != current['info']['model_id']
                or previous['data_config'] != current['data_config']):
            raise ValueError('Historical target checkpoint/preprocessing differs')
        for area in AREAS:
            key = f'{name}|{area:.2f}'
            if old_inputs['matrix']['patches'][key]['metadata'] != context['patches'][(name,area)]['metadata']:
                raise ValueError('Historical source patch metadata differs')
    report = safe_path(root, f'reports/{options["report_id"]}')
    same_file(report/'run_manifest.json', options['report_manifest_sha256'])
    cfg = verify_bundle(report, 'reports')
    if cfg['protocol_sha256'] != old['sha256']:
        raise ValueError('Historical report belongs to another screening')
    validate_report(report, screened, recompute=False)  # Point tables verified; old bootstrap stays immutable.
    reused, cache_rows, cache_origins, hardware = {}, {}, {}, {}
    for cell in screened:
        name, area = cell['scenario'].split('|')
        area = float(area)
        rows = cell['rows']
        if paired_baseline(rows) != historical_baseline(original_cells[(name,name,area)]['rows']):
            raise ValueError('Historical diagonal clean/patched predictions disagree with v2 screening')
        if cell['defense_index'] not in INDICES:
            continue
        # All cells checked against serialized historical baseline by read_screening.
        cell_cfg = json.loads((Path(cell['run'])/'config.json').read_text())
        if (cell_cfg['defense'] != descriptor['grid'][cell['defense_index']]
                or cell_cfg['data_config'] != context['targets'][name]['data_config']
                or cell_cfg['precision'] != 'fp32' or cell_cfg['batch_size'] != 4):
            raise ValueError('Historical evaluation component mismatch')
        timing = cell['timing']
        if (not timing['deterministic_algorithms'] or timing['cuda_matmul_allow_tf32']
                or timing['cudnn_allow_tf32'] or timing['cudnn_benchmark']
                or not synthetic and (torch.device(timing['device']).type != 'cuda' or cell_cfg['provenance']['cuda_runtime'] != torch.version.cuda)):
            raise ValueError('Incompatible historical deterministic/FP32 settings')
        if name in hardware and hardware[name] != timing['device_name']:
            raise ValueError('Historical target hardware changed across conditions')
        hardware[name] = timing['device_name']
        if not synthetic and torch.cuda.is_available() and torch.cuda.get_device_name() != hardware[name]:
            raise ValueError('Current GPU differs from the clean-cache hardware')
        index = cell['defense_index']
        if index == 0:
            if any(r['baseline_clean'] != r['defended_clean'] or r['baseline_fixed'] != r['defended_fixed'] for r in rows):
                raise ValueError('Historical Identity does not reproduce original predictions')
        else:
            reused[(name,name,area,index)] = cell
            cache_key = (name,index)
            selected = [{k: r[k] for k in ('sample_id','true_class','baseline_clean','defended_clean')} for r in rows]
            if cache_key in cache_rows and cache_rows[cache_key] != selected:
                raise ValueError('Defended-clean cache differs across patch areas')
            cache_rows[cache_key] = selected
            cache_origins.setdefault(cache_key, []).append({'cell': [name,name,area,index],
                'manifest_sha256': cell['manifest_sha256'], 'run_id': Path(cell['run']).name})
    if len(reused) != 48 or len(cache_rows) != 16:
        raise ValueError('Expected exactly 48 diagonal defenses and 16 validated clean caches')
    runtime_bridges = {}
    for key, cell in original_cells.items():
        # Original algorithm provenance anchors FP32 rendering/inference, no invented timing flags.
        if not synthetic:
            recorded = cell['config']['provenance']
            for name in ('adversarial_patch.py', 'patch_evaluation.py', 'preprocessing.py'):
                same_file(Path(__file__).resolve().parents[1]/'attacks'/name, recorded['attack_source_sha256']['attacks/'+name])
            if recorded['cuda_runtime'] != torch.version.cuda:
                raise ValueError('Original CUDA runtime differs')
            runtime_bridges[key_string((*key,0))] = original_runtime(
                {p:recorded['versions'][p] for p in ('torch','torchvision','timm')},
                {p:importlib.metadata.version(p) for p in ('torch','torchvision','timm')})
    estimate = settings['samples'] * 240 * 2400 * 4 + 128*1024**2
    free = []
    for location in (output, backup):
        while not location.exists(): location = location.parent
        free.append(shutil.disk_usage(location).free)
    if min(free) < estimate:
        raise OSError('Insufficient disk space for protected results, backup and ZIP')
    identity_diagonals = {c['scenario']: c['rows'] for c in screened if c['defense_index']==0}
    inputs = {'identity_diagonal_sha256':{k:canonical_hash(v) for k,v in identity_diagonals.items()}, 'original_runtime_bridges':runtime_bridges, 'original_tree_sha256': tree_digest(original_files), 'original_files': original_files,
              'screening_protocol_sha256': old['sha256'], 'screening_manifest_sha256': options['screening_manifest_sha256'],
              'report_manifest_sha256': options['report_manifest_sha256'], 'source_image_sha256': images,
              'baseline': context['descriptor'], 'historical_grid': descriptor['grid'], 'cache_hardware': hardware,
              'historical_evaluations': {key_string((k[0],k[1],k[2],0)): c['manifest_sha256'] for k,c in original_cells.items()},
              'historical_defenses': {key_string(k): c['manifest_sha256'] for k,c in reused.items()}}
    return {'identity_diagonals':identity_diagonals, 'baseline': context, 'original': original_cells, 'defenses': reused, 'cache_rows': cache_rows,
            'cache_origins': cache_origins, 'historical_root': str(original), 'screening_root': str(root),
            'inputs': inputs, 'settings': settings, 'options': options,
            'disk': {'required_bytes': estimate, 'free_bytes': min(free)}}


def verify_current(context, images=False):
    verify_inputs(context['baseline'])
    verify_tree(context['historical_root'], context['options']['matrix_tree_sha256'], context['options']['matrix_files'])
    root = Path(context['screening_root'])
    for kind, identifier, digest in [('screenings', context['options']['screening_id'], context['options']['screening_manifest_sha256']),
                                    ('reports', context['options']['report_id'], context['options']['report_manifest_sha256'])]:
        same_file(root/kind/identifier/'run_manifest.json', digest)
    same_file(Path(context['options']['train_index']), context['settings']['train_index_sha256'])
    if images:
        for image, digest in context['inputs']['source_image_sha256'].items():
            same_file(Path(context['settings']['root'])/image, digest)
