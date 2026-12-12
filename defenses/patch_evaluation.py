"""Reconstruct historical patch RGB, then preprocess BEFORE PixelModel normalization."""
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import traceback
import torch
from attacks.adversarial_patch import apply_patch, frozen_classifier
from attacks.data import canonical_hash
from attacks.patch_io import write_csv, now
from defenses.patch_artifacts import create, seal, verify_bundle
from defenses.patch_metrics import summarize, per_class, arrays
from defenses.preprocessing import GRID, Defense, transform
from training.checkpoint import write_json

FIELDS = ('sample_id', 'index_row', 'image', 'box', 'line', 'true_class',
          'baseline_clean', 'baseline_fixed', 'defended_clean', 'defended_fixed',
          'top', 'left', 'patch_side')


def recorded_grid_is_valid(records):
    """Verify historical codec metadata without requiring the reader's codec version.

    Execution/resume still binds the COMPLETE current Defense.record() in protocol.
    Verification alone never re-encodes JPEG and may run on another machine.
    """
    if not isinstance(records, list) or len(records) != 15:
        return False
    keys = ('name', 'kernel_size', 'sigma', 'bits', 'quality')
    for record, defense in zip(records, GRID):
        if ({k: record.get(k) for k in keys} != asdict(defense)
                or not isinstance(record.get('pillow'), str)
                or not isinstance(record.get('jpeg_codec'), (str, type(None)))
                or record.get('jpeg_settings') != defense.record()['jpeg_settings']):
            return False
    return True


def recorded_defense_is_valid(record):
    keys = ('name', 'kernel_size', 'sigma', 'bits', 'quality')
    return any({k: record.get(k) for k in keys} == asdict(d) for d in GRID) and (
        isinstance(record.get('pillow'), str) and isinstance(record.get('jpeg_codec'), (str, type(None)))
        and record.get('jpeg_settings') == GRID[0].record()['jpeg_settings'])


def model_fingerprint(model):
    state = hashlib.sha256()
    for name, value in model.state_dict().items():
        state.update(name.encode())
        state.update(str((value.dtype, tuple(value.shape))).encode())
        state.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    for name, parameter in model.named_parameters():
        state.update(str((name, parameter.requires_grad)).encode())
        if parameter.grad is not None:
            state.update(parameter.grad.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        else:
            state.update(b'no-gradient')
    return state.hexdigest()


def validate_contents(run):
    """Semantic verification also runs BEFORE completion/sealing."""
    run = Path(run)
    cfg = json.loads((run / 'config.json').read_text())
    subset = json.loads((run / 'subset.json').read_text())
    baseline = json.loads((run / 'baseline.json').read_text())
    if (canonical_hash(subset['objects']) != subset['subset_sha256']
            or subset['subset_sha256'] != cfg['subset_sha256']
            or canonical_hash(baseline) != cfg['baseline_rows_sha256']
            or len(baseline) != subset['size'] or len(subset['objects']) != subset['size']
            or len({o['sample_id'] for o in subset['objects']}) != subset['size']
            or not recorded_defense_is_valid(cfg['defense'])):
        raise ValueError('Frozen subset/baseline/grid mismatch')
    with (run / 'predictions.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError('Patch-defense prediction schema mismatch')
        rows = list(reader)
    if len(rows) != subset['size']:
        raise ValueError('Incomplete ordered prediction coverage')
    for row, obj, old in zip(rows, subset['objects'], baseline):
        for key in ('index_row', 'line', 'true_class', 'top', 'left', 'patch_side',
                    'baseline_clean', 'baseline_fixed', 'defended_clean', 'defended_fixed'):
            row[key] = int(row[key])
        row['box'] = json.loads(row['box'])
        if (row['sample_id'] != obj['sample_id'] or row['image'] != obj['image']
                or row['box'] != obj['box'] or row['index_row'] != obj['index_row']
                or row['line'] != obj['line'] or row['true_class'] != obj['label']
                or any(row[k] != old[k] for k in ('sample_id', 'image', 'index_row', 'line', 'true_class', 'top', 'left', 'patch_side'))
                or row['box'] != json.loads(old['box'])
                or row['baseline_clean'] != old['clean_prediction']
                or row['baseline_fixed'] != old['adversarial_prediction']):
            raise ValueError('Historical prediction/ordered sample identity mismatch')
    arrays(rows)
    if cfg['defense']['name'] == 'identity' and any(r['baseline_clean'] != r['defended_clean']
            or r['baseline_fixed'] != r['defended_fixed'] for r in rows):
        raise ValueError('Identity differs from historical per-example predictions')
    metrics = summarize(rows)
    if metrics != json.loads((run / 'metrics.json').read_text()):
        raise ValueError('Saved metrics disagree with predictions')
    if per_class(rows) != json.loads((run / 'per_class.json').read_text()):
        raise ValueError('Saved per-class metrics disagree')
    timing = json.loads((run / 'timing.json').read_text())
    if (timing['samples'] != len(rows) or timing['model_before'] != timing['model_after']
            or any(not isinstance(v, (int, float)) or not 0 <= v < float('inf')
                   for k, v in timing.items() if '_seconds' in k)
            or timing['total_seconds_per_object'] != timing['total_seconds'] / len(rows)
            or any(timing[k + '_seconds_per_object'] != (timing[k + '_clean_seconds'] + timing[k + '_fixed_seconds']) / len(rows)
                   for k in ('preprocess', 'inference'))):
        raise ValueError('Invalid timing/model-state diagnostics')
    return cfg, rows, metrics, timing


def read_evaluation(run):
    verify_bundle(run, 'evaluations')
    return validate_contents(run)


def evaluate(model, data, selection, historical, patch, area, defense, output, config, batch_size=4):
    run = create(output, 'evaluations', {**config, 'defense': defense.record(),
        'subset_sha256': selection['subset_sha256'], 'baseline_rows_sha256': canonical_hash(historical),
        'precision': 'fp32', 'batch_size': batch_size, 'order': 'crop-patch-preprocess-PixelModel'})
    write_json(run / 'subset.json', selection)
    write_json(run / 'baseline.json', historical)
    device = next(model.parameters()).device
    before = model_fingerprint(model)
    modes = [module.training for module in model.modules()]
    timing = {k + '_seconds': 0. for k in ('preprocess_clean', 'preprocess_fixed', 'inference_clean', 'inference_fixed')}
    rows = []

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def measured(key, function):
        sync()
        start = time.perf_counter()
        value = function()
        sync()
        timing[key + '_seconds'] += time.perf_counter() - start
        return value

    sync()
    started = time.perf_counter()
    try:
        if len(data) != selection['size'] or len(historical) != len(data) or batch_size < 1:
            raise ValueError('Dataset/selection/batch mismatch')
        with frozen_classifier(model), torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            patch = patch.to(device=device, dtype=torch.float32)
            for offset in range(0, len(data), batch_size):
                old = historical[offset:offset + batch_size]
                batch = [data[i] for i in range(offset, min(offset + batch_size, len(data)))]
                images = torch.stack([x for x, _ in batch]).to(device=device, dtype=torch.float32)
                if images.shape[1:] != (3, 224, 224):
                    raise ValueError('Expected existing 224x224 RGB geometry')
                # Coordinates are READ from historical predictions, never regenerated.
                attacked = apply_patch(images, patch, [(r['top'], r['left']) for r in old], area)
                clean_rgb = measured('preprocess_clean', lambda: transform(images, defense))
                clean_logits = measured('inference_clean', lambda: model(clean_rgb))
                del clean_rgb
                fixed_rgb = measured('preprocess_fixed', lambda: transform(attacked, defense))
                fixed_logits = measured('inference_fixed', lambda: model(fixed_rgb))
                if (clean_logits.shape != (len(batch), 10) or fixed_logits.shape != clean_logits.shape
                        or not torch.isfinite(clean_logits).all() or not torch.isfinite(fixed_logits).all()):
                    raise ValueError('Nonfinite/invalid FP32 logits')
                clean, fixed = clean_logits.argmax(1).tolist(), fixed_logits.argmax(1).tolist()
                for i, original in enumerate(old):
                    obj = selection['objects'][offset + i]
                    if batch[i][1] != obj['label'] or original['sample_id'] != obj['sample_id']:
                        raise ValueError('Frozen sample/label mismatch')
                    row = {k: original[k] for k in ('sample_id', 'index_row', 'image', 'box', 'line',
                                                    'true_class', 'top', 'left', 'patch_side')}
                    row.update(baseline_clean=original['clean_prediction'], baseline_fixed=original['adversarial_prediction'],
                               defended_clean=clean[i], defended_fixed=fixed[i])
                    rows.append(row)
                write_csv(run / 'predictions.csv', rows, FIELDS)  # Atomic diagnostic prefix.
                if defense.name == 'identity':
                    mismatch = [r for r in rows[-len(batch):] if r['baseline_clean'] != r['defended_clean']
                                or r['baseline_fixed'] != r['defended_fixed']]
                    if mismatch:
                        write_json(run / 'identity_mismatch.json', mismatch)
                        raise ValueError('Identity differs from historical per-example predictions')
        sync()
        timing.update(total_seconds=time.perf_counter() - started, samples=len(rows),
                      model_before=before, model_after=model_fingerprint(model),
                      device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      cudnn_benchmark=torch.backends.cudnn.benchmark,
                      cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
        timing['total_seconds_per_object'] = timing['total_seconds'] / len(rows)
        if timing['model_before'] != timing['model_after'] or modes != [m.training for m in model.modules()]:
            raise ValueError('Classifier weights/buffers/gradients/modes changed')
        for k in ('preprocess', 'inference'):
            timing[k + '_seconds_per_object'] = (timing[k + '_clean_seconds'] + timing[k + '_fixed_seconds']) / len(rows)
        write_json(run / 'timing.json', timing)
        # Convert box JSON strings to lists for the semantic reader's returned layout.
        write_json(run / 'metrics.json', summarize(rows))
        write_json(run / 'per_class.json', per_class(rows))
        validate_contents(run)
        seal(run)
        read_evaluation(run)
        return run
    except BaseException as error:
        if not (run / 'run_manifest.json').exists():
            write_json(run / 'status.json', {'state': 'failed', 'finished_utc': now(), 'error': str(error)})
            write_json(run / 'failure.json', {'traceback': traceback.format_exc(), 'recorded_samples': len(rows)})
        raise
