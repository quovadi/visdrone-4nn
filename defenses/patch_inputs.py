"""Pinned historical 48-cell matrix and existing model/patch publications only."""
import copy
import json
from pathlib import Path
import shutil
from attacks.adversarial_patch import MODELS, AREAS
from attacks.data import canonical_hash
from attacks.matrix_storage import same_file, verify_export
from attacks.patch_matrix import preflight as matrix_preflight, validate_cell, required_existing, verify_inputs
from attacks.patch_cli import classifier
from defenses.patch_artifacts import extract_archive, safe_path
from training.consistency import file_digest
from training.storage import check_separate

ARCHIVE_SHA256 = 'a70dce3a54d8367c4173b6a18ebad0a92d53be999daede30652a2d4604d12570'


def scenarios():
    return [(name, area) for name in MODELS for area in AREAS]


def scenario_key(name, area):
    return f'{name}|{area:.2f}'


def protect_paths(settings, registry, archive, output, backup):
    output, backup = Path(output).resolve(), Path(backup).resolve()
    check_separate(output, backup)
    protected = [Path(archive), Path(settings['root']), Path(settings['validation_index']).parent,
                 Path(settings['subset']).parent, Path(settings['required_existing']['path'])]
    protected += [Path(p) for p in registry['patches']]
    protected += [Path(item[k]) for item in registry['models'].values() for k in ('model_run', 'checkpoint')]
    for directory in (output, backup):
        for path in protected:
            check_separate(directory, path)
        for parent in (directory, *directory.parents):
            if (parent / 'run_manifest.json').exists() or (parent / 'commit.json').exists():
                raise ValueError('Output cannot be inside a published input bundle')


def disk_preflight(output, backup, samples):
    # 180 paired CSV+baseline records, report CSV, backup and ZIP; conservative.
    estimate = samples * 180 * 1600 * 4 + 128 * 1024**2
    roots = []
    for location in (Path(output), Path(backup)):
        while not location.exists():
            location = location.parent
        roots.append(location)
    available = min(shutil.disk_usage(p).free for p in roots)
    if available < estimate:
        raise OSError(f'Insufficient free space: need estimated {estimate} bytes, free {available}')
    return {'conservative_required_bytes': estimate, 'minimum_free_bytes': available,
            'note': 'Both /kaggle/working locations are temporary; preserve final ZIP externally.'}


def preflight(settings, registry, archive, output, backup, loader=classifier, archive_sha256=None):
    output, backup, archive = Path(output).resolve(), Path(backup).resolve(), Path(archive).resolve()
    protect_paths(settings, registry, archive, output, backup)
    if not settings['synthetic'] and archive_sha256 not in (None, ARCHIVE_SHA256):
        raise ValueError('Research archive SHA is fixed by the experiment specification')
    expected_sha = archive_sha256 if settings['synthetic'] else ARCHIVE_SHA256
    if expected_sha is None:
        raise ValueError('Synthetic archives also require an explicit SHA-256')
    disk = disk_preflight(output, backup, settings['samples'])
    historical = extract_archive(archive, expected_sha, safe_path(output, 'inputs'))
    settings = copy.deepcopy(settings)
    subset_id = Path(settings['subset']).parent.name
    settings['subset'] = str(historical / 'subsets' / subset_id / 'subset.json')
    settings['required_existing']['path'] = str(historical / 'evaluations' / Path(settings['required_existing']['path']).name)
    context = matrix_preflight(settings, registry, output / '.transfer-preflight', backup / '.transfer-preflight', loader)
    required_existing(context)
    paths = sorted((historical / 'evaluations').iterdir())
    if len(paths) != 48 or not all(p.is_dir() for p in paths):
        raise ValueError('Historical matrix must contain exactly 48 evaluations')
    cells, clean, diagonals = {}, {}, {}
    for path in paths:
        key, cfg, rows, _ = validate_cell(path, context)
        if key in cells:
            raise ValueError('Duplicate historical matrix cell')
        signature = [(r['sample_id'], r['true_class'], r['clean_prediction']) for r in rows]
        if key[1] in clean and clean[key[1]] != signature:
            raise ValueError('Historical clean target predictions changed across patches')
        clean[key[1]] = signature
        cells[key] = file_digest(path / 'run_manifest.json')
        if key[0] == key[1]:
            diagonals[(key[0], key[2])] = {'path': str(path), 'rows': rows,
                'manifest_sha256': cells[key], 'baseline_rows_sha256': canonical_hash(rows)}
    expected = {(source, target, area) for source in MODELS for target in MODELS for area in AREAS}
    if set(cells) != expected or set(diagonals) != set(scenarios()):
        raise ValueError('Historical 48/48 coverage mismatch')
    if not settings['synthetic']:
        verify_export(historical / 'matrix_export')
    descriptor = {'schema': 'patch-screening-inputs-v1', 'matrix': context['descriptor'],
                  'archive_sha256': expected_sha, 'archive': str(archive),
                  'historical_manifests': {'|'.join(map(str, k)): v for k, v in cells.items()},
                  'diagonals': {scenario_key(*k): {n: v for n, v in item.items() if n != 'rows'}
                                for k, item in diagonals.items()},
                  'source_image_sha256': {image: file_digest(Path(settings['root']) / image)
                                          for image in sorted({r.image for r in context['records']})}}
    return {'matrix': context, 'diagonals': diagonals, 'descriptor': descriptor, 'disk': disk}


def verify_current_inputs(context, *, images=False):
    descriptor = context['descriptor']
    same_file(Path(descriptor['archive']), descriptor['archive_sha256'])
    verify_inputs(context['matrix'])
    if images:
        root = Path(context['matrix']['descriptor']['settings']['root'])
        for image, digest in descriptor['source_image_sha256'].items():
            same_file(root / image, digest)
    for item in context['diagonals'].values():
        same_file(Path(item['path']) / 'run_manifest.json', item['manifest_sha256'])
        validate_cell(item['path'], context['matrix'])
