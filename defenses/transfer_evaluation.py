"""Fixed historical placements, validated clean cache, patched-only FP32 queries."""
import csv
import json
from pathlib import Path
import time
import torch
from attacks.data import canonical_hash
from attacks.adversarial_patch import apply_patch, frozen_classifier
from attacks.patch_io import write_csv, now
from attacks.patch_evaluation import read_evaluation as read_original
from defenses.patch_evaluation import FIELDS, model_fingerprint, read_evaluation as read_diagonal
from defenses.preprocessing import GRID, transform
from defenses.transfer_artifacts import create, seal, verify, copy_publication
from defenses.transfer_inputs import provenance_kind, key_string
from defenses.transfer_metrics import summarize, per_class
from defenses.transfer_predictions import DiagnosticPrefix, read_prefix, LAYOUT
from training.checkpoint import write_json
from training.consistency import file_digest


def baseline_predictions(old):
    return [{**{k: r[k] for k in ('sample_id','index_row','image','box','line','true_class','top','left','patch_side')},
             'baseline_clean': r['clean_prediction'], 'baseline_fixed': r['adversarial_prediction']}
            for r in old]


def cache_contract(protocol, target, defense):
    return protocol['descriptor']['clean_contracts'][f'{target}|{defense}']


def read_cache(run, protocol):
    cfg = verify(run, 'clean-caches')
    contract = cache_contract(protocol, cfg['target_model'], cfg['defense_index'])
    rows = json.loads((Path(run)/'predictions.json').read_text())
    if (cfg['protocol_sha256'] != protocol['sha256'] or cfg['contract'] != contract
            or cfg['cache_key'] != canonical_hash(contract)
            or canonical_hash(rows) != contract['prediction_sha256']):
        raise ValueError('Clean-prediction cache contract/hash mismatch')
    return cfg, rows


def publish_cache(output, protocol, target, index, rows):
    contract = cache_contract(protocol, target, index)
    if canonical_hash(rows) != contract['prediction_sha256']:
        raise ValueError('Cannot publish another clean prediction set')
    run = create(output, 'clean-caches', {'protocol_sha256': protocol['sha256'], 'target_model': target,
        'defense_index': index, 'contract': contract, 'cache_key': canonical_hash(contract)})
    write_json(run/'predictions.json', rows)
    seal(run)
    read_cache(run, protocol)
    return run


def expected_config(key, protocol):
    source, target, area, index = key
    d = protocol['descriptor']
    base = d['inputs']['baseline']
    original_key = key_string((source,target,area,0))
    result = {'protocol_sha256': protocol['sha256'], 'key': list(key), 'provenance_kind': provenance_kind(key),
        'source_model': source, 'target_model': target, 'area_fraction': area, 'defense_index': index,
        'source_checkpoint_sha256': base['targets'][source]['info']['checkpoint_sha256'],
        'target_checkpoint_sha256': base['targets'][target]['info']['checkpoint_sha256'],
        'patch_sha256': base['patches'][f'{source}|{area:.2f}']['metadata']['patch_sha256'],
        'original_manifest_sha256': d['inputs']['historical_evaluations'][original_key],
        'baseline_rows_sha256': d['original_rows_sha256'][original_key],
        'subset_sha256': base['settings']['subset_sha256'],
        'data_config': base['targets'][target]['data_config'], 'placement_seed': 42,
        'batch_size': base['settings']['batch_size'], 'defense': d['inputs']['historical_grid'][index],
        'precision': 'fp32', 'order': 'crop-patch-preprocess-PixelModel'}
    if provenance_kind(key) == 'new_off_diagonal_defense' and 'prediction_diagnostics' in d:
        result['diagnostic_layout'] = d['prediction_diagnostics']
    return result


def validate_contents(run, protocol):
    run = Path(run)
    cfg = json.loads((run/'config.json').read_text())
    key = tuple(cfg['key'])
    from defenses.transfer_inputs import plan
    if key not in plan() or any(cfg.get(k) != v for k,v in expected_config(key, protocol).items()):
        raise ValueError('Cell source/target/patch/protocol mismatch')
    baseline = json.loads((run/'baseline.json').read_text())
    subset = json.loads((run/'subset.json').read_text())
    if (canonical_hash(baseline) != cfg['baseline_rows_sha256']
            or canonical_hash(subset['objects']) != subset['subset_sha256'] or subset['subset_sha256'] != cfg['subset_sha256']
            or len(baseline) != subset['size'] or len(subset['objects']) != subset['size']
            or len({o['sample_id'] for o in subset['objects']}) != subset['size']):
        raise ValueError('Cell baseline/frozen cohort mismatch')
    with (run/'predictions.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError('Protected prediction schema mismatch')
        raw_rows = list(reader)
        rows = [dict(r) for r in raw_rows]
    if 'diagnostic_layout' in cfg:
        if cfg['diagnostic_layout'] != LAYOUT or read_prefix(run, FIELDS, require_eof=True) != raw_rows:
            raise ValueError('Final predictions differ from committed diagnostic prefix')
    if len(rows) != subset['size']:
        raise ValueError('Incomplete protected prediction coverage')
    for row, old, obj in zip(rows, baseline, subset['objects']):
        for field in ('index_row','line','true_class','top','left','patch_side','baseline_clean','baseline_fixed','defended_clean','defended_fixed'):
            row[field] = int(row[field])
        row['box'] = json.loads(row['box'])
        for field in ('sample_id','index_row','line','image','true_class','top','left','patch_side'):
            if row[field] != old[field]: raise ValueError('Historical sample identity/placement changed')
        if (row['sample_id'] != obj['sample_id'] or row['index_row'] != obj['index_row'] or row['line'] != obj['line']
                or row['image'] != obj['image'] or row['box'] != obj['box'] or row['true_class'] != obj['label']
                or row['box'] != json.loads(old['box']) or row['baseline_clean'] != old['clean_prediction']
                or row['baseline_fixed'] != old['adversarial_prediction']):
            raise ValueError('Protected row differs from canonical frozen object/baseline')
    metrics = summarize(rows)
    if metrics != json.loads((run/'metrics.json').read_text()) or per_class(rows) != json.loads((run/'per_class.json').read_text()):
        raise ValueError('Protected metrics disagree with predictions')
    timing = json.loads((run/'timing.json').read_text())
    kind = provenance_kind(key)
    if timing['kind'] != kind:
        raise ValueError('Timing provenance mismatch')
    if kind == 'new_off_diagonal_defense':
        contract = cache_contract(protocol, key[1], key[3])
        clean = [{k: r[k] for k in ('sample_id','true_class','baseline_clean','defended_clean')} for r in rows]
        if canonical_hash(clean) != contract['prediction_sha256'] or cfg['cache_key'] != canonical_hash(contract):
            raise ValueError('Defended clean predictions do not match cache')
        if timing['historical_measurement'] is not None or timing['clean_measurement'] is not None:
            raise ValueError('Fabricated timing for cached clean predictions')
        measurement = timing['new_measurement']
        if (measurement['samples'] != len(rows) or measurement['model_before'] != measurement['model_after']
                or measurement['deterministic_algorithms'] is not True or measurement['tf32'] is not False
                or measurement['warn_only'] is not False or measurement['cudnn_benchmark'] is not False
                or any(type(v) not in (int,float) or not 0 <= v < float('inf')
                       for k,v in measurement.items() if 'seconds' in k)
                or measurement['total_seconds_per_object'] != measurement['total_seconds']/len(rows)
                or measurement['preprocess_fixed_seconds']+measurement['inference_fixed_seconds']>measurement['total_seconds']+1e-6):
            raise ValueError('Invalid new patched-only timing/state diagnostics')
        if not protocol['descriptor']['synthetic'] and (not measurement['device'].startswith('cuda')
                or measurement['device_name']!=contract['numerics']['device_name']):
            raise ValueError('Recorded new inference hardware differs from clean cache')
    else:
        if timing['new_measurement'] is not None or timing['clean_measurement'] is not None:
            raise ValueError('Fabricated new timing on reused cell')
        history = run/'history'
        digest = file_digest(history/'run_manifest.json')
        if kind == 'historical_identity':
            old_cfg, old_rows, old_metrics = read_original(history)
            if digest != cfg['original_manifest_sha256'] or old_rows != baseline:
                raise ValueError('Identity historical publication/baseline mismatch')
            if (old_cfg['source']['source_model']!=key[0] or old_cfg['target']['model']!=key[1]
                    or old_cfg['source']['area_fraction']!=key[2] or old_cfg['patch_sha256']!=cfg['patch_sha256']
                    or old_cfg['data_config']!=cfg['data_config'] or old_cfg['placement_seed']!=42
                    or old_cfg['source']['source_checkpoint_sha256']!=cfg['source_checkpoint_sha256']
                    or old_cfg['target']['checkpoint_sha256']!=cfg['target_checkpoint_sha256']):
                raise ValueError('Imported Identity source/target/evaluation components differ')
            expected_rows = [{**r, 'box': json.loads(r['box']), 'defended_clean': r['baseline_clean'],
                              'defended_fixed': r['baseline_fixed']} for r in baseline_predictions(old_rows)]
            expected_timing = {'original_runtime_seconds': old_metrics.get('runtime_seconds'),
                               'scope': 'original clean+patched wall time, no per-operation measurement'}
        else:
            expected_digest = protocol['descriptor']['inputs']['historical_defenses'][key_string(key)]
            old_cfg, expected_rows, _, old_timing = read_diagonal(history)
            if digest != expected_digest:
                raise ValueError('Diagonal historical defense publication mismatch')
            if (old_cfg['target_model']!=key[1] or old_cfg['area_fraction']!=key[2]
                    or old_cfg['defense_index']!=key[3] or old_cfg['defense']!=cfg['defense']
                    or old_cfg['patch_sha256']!=cfg['patch_sha256'] or old_cfg['data_config']!=cfg['data_config']
                    or old_cfg['checkpoint_sha256']!=cfg['target_checkpoint_sha256']
                    or old_cfg['baseline_rows_sha256']!=canonical_hash(baseline)):
                raise ValueError('Imported diagonal evaluation components differ')
            expected_timing = old_timing
        if rows != expected_rows or timing['historical_measurement'] != expected_timing:
            raise ValueError('Reused predictions/timing were changed')
    return cfg, rows, metrics, timing


def read_cell(run, protocol):
    verify(run, 'cells')
    return validate_contents(run, protocol)


def finish_cell(run, rows, timing, protocol):
    write_csv(Path(run)/'predictions.csv', [{**r, 'box': json.dumps(r['box']) if isinstance(r['box'],list) else r['box']} for r in rows], FIELDS)
    write_json(Path(run)/'metrics.json', summarize(rows))
    write_json(Path(run)/'per_class.json', per_class(rows))
    write_json(Path(run)/'timing.json', timing)
    validate_contents(run, protocol)  # Semantic finalization BEFORE manifest/complete.
    seal(run)
    read_cell(run, protocol)
    return Path(run)


def import_cell(key, context, protocol, output):
    kind = provenance_kind(key)
    original = context['original'][key[:3]]
    run = create(output, 'cells', expected_config(key, protocol))
    write_json(run/'baseline.json', original['rows'])
    write_json(run/'subset.json', context['baseline']['selection'])
    if kind == 'historical_identity':
        source = original['run']
        rows = [{**r, 'defended_clean': r['baseline_clean'], 'defended_fixed': r['baseline_fixed']}
                for r in baseline_predictions(original['rows'])]
        measurement = {'original_runtime_seconds': original['metrics'].get('runtime_seconds'),
                       'scope': 'original clean+patched wall time, no per-operation measurement'}
    elif kind == 'historical_diagonal_defense':
        previous = context['defenses'][key]
        source, rows, measurement = previous['run'], previous['rows'], previous['timing']
    else:
        raise ValueError('Only historical Identity/diagonal conditions may be imported')
    copy_publication(source, run/'history')
    return finish_cell(run, rows, {'kind': kind, 'new_measurement': None,
        'clean_measurement': None, 'historical_measurement': measurement}, protocol)


def evaluate_fixed(key, model, data, context, protocol, cache_run, patch, output):
    if provenance_kind(key) != 'new_off_diagonal_defense':
        raise ValueError('Never silently recompute a historical condition')
    _, cached = read_cache(cache_run, protocol)
    old = context['original'][key[:3]]['rows']
    cfg = expected_config(key, protocol)
    contract = cache_contract(protocol, key[1], key[3])
    cfg.update(cache_key=canonical_hash(contract), cache_manifest_sha256=file_digest(Path(cache_run)/'run_manifest.json'))
    run = create(output, 'cells', cfg)
    write_json(run/'baseline.json', old)
    write_json(run/'subset.json', context['baseline']['selection'])
    device = next(model.parameters()).device
    before = model_fingerprint(model)
    modes = [m.training for m in model.modules()]
    rows, elapsed = [], {'preprocess_fixed_seconds': 0., 'inference_fixed_seconds': 0.}
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize(device)
    sync()
    started = time.perf_counter()
    try:
        if len(data)!=len(old) or len(cached)!=len(old):raise ValueError('Frozen dataset/cache size differs')
        if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
            raise ValueError('Strict deterministic mode is required')
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise ValueError('TF32 must be disabled')
        if (not protocol['descriptor']['synthetic'] and (device.type!='cuda'
                or torch.cuda.get_device_name(device)!=contract['numerics']['device_name'])):
            raise ValueError('Clean cache and new inference hardware differ')
        with DiagnosticPrefix(run, FIELDS) as prefix, frozen_classifier(model), torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            patch = patch.to(device=device, dtype=torch.float32)
            for offset in range(0, len(old), cfg['batch_size']):
                records = old[offset:offset+cfg['batch_size']]
                batch = [data[i] for i in range(offset, offset+len(records))]
                if any(y != r['true_class'] for (_,y),r in zip(batch,records)):
                    raise ValueError('Frozen dataset label differs')
                rgb = torch.stack([x for x,_ in batch]).to(device=device, dtype=torch.float32)
                if rgb.shape[1:] != (3,224,224): raise ValueError('Expected existing 224x224 RGB geometry')
                rgb = apply_patch(rgb, patch, [(r['top'],r['left']) for r in records], key[2])
                sync(); tick = time.perf_counter()
                defended = transform(rgb, GRID[key[3]])
                sync(); elapsed['preprocess_fixed_seconds'] += time.perf_counter()-tick
                tick = time.perf_counter()
                logits = model(defended)
                sync(); elapsed['inference_fixed_seconds'] += time.perf_counter()-tick
                if logits.shape != (len(records),10) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                    raise ValueError('Invalid/nonfinite FP32 target logits')
                batch_rows = []
                for i,(base,pred) in enumerate(zip(baseline_predictions(records),logits.argmax(1).tolist())):
                    clean = cached[offset+i]
                    if (clean['sample_id'],clean['true_class'],clean['baseline_clean']) != (base['sample_id'],base['true_class'],base['baseline_clean']):
                        raise ValueError('Clean cache ordered identity/label mismatch')
                    batch_rows.append({**base,'defended_clean':clean['defended_clean'],'defended_fixed':pred})
                prefix.append(batch_rows)
                rows.extend(batch_rows)
        sync()
        elapsed.update(total_seconds=time.perf_counter()-started, samples=len(rows), model_before=before,
            model_after=model_fingerprint(model), deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(), cudnn_benchmark=torch.backends.cudnn.benchmark,
            device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')
        elapsed['total_seconds_per_object'] = elapsed['total_seconds']/len(rows)
        if modes != [m.training for m in model.modules()]: raise ValueError('Model training flags changed')
        return finish_cell(run, rows, {'kind': 'new_off_diagonal_defense', 'new_measurement': elapsed,
            'clean_measurement': None, 'historical_measurement': None}, protocol)
    except BaseException as error:
        if not (run/'run_manifest.json').exists():
            write_json(run/'status.json', {'state':'failed','error':str(error),'finished_utc':now(),'samples':len(rows)})
        raise
