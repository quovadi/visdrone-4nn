"""Paired image-cluster uncertainty, equal-scenario summaries and Pareto plots."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from attacks.adversarial_patch import MODELS, AREAS
from attacks.patch_io import write_csv
from defenses.patch_artifacts import create, seal, verify_bundle
from defenses.patch_metrics import cluster_weights, bootstrap_values, interval, pareto, per_class
from defenses.patch_evaluation import read_evaluation, FIELDS
from defenses.patch_inputs import scenario_key, scenarios
from training.checkpoint import write_json, atomic_save


def point_metrics(metric):
    result = {k: v for k, v in metric.items() if isinstance(v, (int, float)) or v is None}
    for key in ('baseline_clean', 'baseline_fixed', 'defended_clean', 'defended_fixed'):
        for field in ('accuracy', 'macro_f1'):
            result[key + '_' + field] = metric[key][field]
    return result


def strict_mean(values):
    return float(np.mean(values)) if all(v is not None for v in values) else None


def statistics(cells, repeats=2000, seed=42):
    """cells ordered scenario-major, defense-minor; common source-image resampling."""
    clusters, weights = cluster_weights([r['image'] for r in cells[0]['rows']], repeats, seed)
    draws, points, timings = {}, {}, {}
    for cell in cells:
        key = (cell['scenario'], cell['defense_index'])
        draws[key] = bootstrap_values(cell['rows'], clusters, weights)
        point = point_metrics(cell['metrics'])
        points[key] = {k: point[k] for k in draws[key]}
        timings[key] = cell['timing']
    groups = {scenario_key(*s): [scenario_key(*s)] for s in scenarios()}
    groups.update({name: [scenario_key(name, a) for a in AREAS] for name in MODELS})
    groups['all-12-equal-weight'] = [scenario_key(*s) for s in scenarios()]
    estimates, contrasts, ranking = [], [], []
    for group, members in groups.items():
        grouped = {}
        grouped_points = {}
        for defense in range(15):
            current = {key: np.mean([draws[(m, defense)][key] for m in members], axis=0)
                       for key in next(iter(draws.values()))}
            point = {key: strict_mean([points[(m, defense)][key] for m in members]) for key in current}
            grouped[defense], grouped_points[defense] = current, point
            estimates.append({'group': group, 'defense_index': defense, 'scenario_count': len(members),
                              'point': point, 'ci': {k: interval(v) for k, v in current.items()}})
            if group == 'all-12-equal-weight':
                row = {'defense_index': defense, **point,
                       'worst_shared_asr_delta': (max(points[(m, defense)]['shared_asr_delta'] for m in members)
                           if all(points[(m, defense)]['shared_asr_delta'] is not None for m in members) else None),
                       'shared_asr_delta_low': interval(current['shared_asr_delta'])['low'],
                       'shared_asr_delta_high': interval(current['shared_asr_delta'])['high']}
                for field in ('preprocess_seconds_per_object', 'inference_seconds_per_object', 'total_seconds_per_object'):
                    row[field] = float(np.mean([timings[(m, defense)][field] for m in members]))
                for field, values in current.items():
                    ci = interval(values)
                    row[field + '_low'], row[field + '_high'] = ci['low'], ci['high']
                ranking.append(row)
        for a, b in itertools.combinations(range(15), 2):
            left, right = grouped_points[a]['shared_defended_asr'], grouped_points[b]['shared_defended_asr']
            contrasts.append({'group': group, 'defense_a': a, 'defense_b': b,
                'difference_a_minus_b': left - right if left is not None and right is not None else None,
                **interval(grouped[a]['shared_defended_asr'] - grouped[b]['shared_defended_asr'])})
    for row, frontier in zip(ranking, pareto(ranking)):
        row['pareto_frontier'] = frontier
    ranking.sort(key=lambda r: (r['shared_asr_delta'] is None, r['shared_asr_delta'] or 0,
                                -r['clean_accuracy_change'], -r['clean_macro_f1_change'], r['defense_index']))
    for i, row in enumerate(ranking, 1):
        row['display_rank'] = i
    return {'method': 'paired source-image multinomial cluster percentile bootstrap',
            'seed': seed, 'repeats': repeats, 'confidence': .95, 'clusters': clusters,
            'numpy_version': np.__version__, 'generator': 'numpy.default_rng/PCG64',
            'weights_sha256': hashlib.sha256(weights.astype('<i8').tobytes()).hexdigest(),
            'undefined': 'Undefined replicates omitted from percentile CI; valid counts recorded. '
                         'Equal-scenario means require all constituent denominators to be defined.',
            'estimates': estimates}, contrasts, ranking


def tables(cells):
    summary, predictions, classes = [], [], []
    for cell in cells:
        key = {'scenario': cell['scenario'], 'defense_index': cell['defense_index']}
        summary.append({**key, **point_metrics(cell['metrics']),
                        **{k: v for k, v in cell['timing'].items() if isinstance(v, (int, float))}})
        for row in cell['rows']:
            predictions.append({**key, **row, 'box': json.dumps(row['box'])})
        classes.extend({**key, **r} for r in per_class(cell['rows']))
    return summary, predictions, classes


def csv_write(path, rows):
    write_csv(path, rows, list(rows[0]))


def plots(run, ranking, grid, synthetic):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib
    prefix = 'SYNTHETIC · ' if synthetic else ''
    def label(i):
        d = grid[i]
        args = ', '.join(f'{k}={d[k]}' for k in ('kernel_size', 'sigma', 'bits', 'quality') if d[k] is not None)
        return f'{i}: {d["name"]}' + (f' ({args})' if args else '')
    labels = [label(i) for i in range(15)]
    with matplotlib.rc_context({'font.size': 9, 'pdf.fonttype': 42}):
        for stem in ('effectiveness', 'pareto'):
            fig = Figure(figsize=(10, 7), layout='constrained')
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            ordered = sorted(ranking, key=lambda r: r['defense_index'])
            if stem == 'effectiveness':
                for row in ordered:
                    if row['shared_asr_delta'] is None:
                        continue
                    i, mean = row['defense_index'], row['shared_asr_delta']
                    ax.scatter(mean, i, color='C0')
                    if row['shared_asr_delta_low'] is not None:
                        ax.plot([row['shared_asr_delta_low'], row['shared_asr_delta_high']], [i, i], color='C0')
                ax.set_yticks(range(15), labels)
                ax.axvline(0, color='grey', linewidth=.8)
                ax.set(xlabel='Shared ASR delta (negative improves robustness)',
                       title=prefix + 'Equal-weight mean of 12 scenarios; paired image-cluster 95% CI')
            else:
                for row in ordered:
                    if row['shared_asr_delta'] is None:
                        continue
                    x, y = row['clean_accuracy_change'], -row['shared_asr_delta']
                    ax.scatter(x, y, marker='*' if row['pareto_frontier'] else 'o', s=70)
                    ax.annotate(str(row['defense_index']), (x, y), xytext=(4, 4), textcoords='offset points')
                ax.axvline(0, color='grey', linewidth=.8)
                ax.axhline(0, color='grey', linewidth=.8)
                ax.set(xlabel='Clean accuracy change', ylabel='Shared ASR reduction',
                       title=prefix + 'Pareto candidates (*); frontier also includes clean macro-F1')
            for ext in ('png', 'pdf'):
                atomic_save(Path(run) / f'{stem}.{ext}', lambda p: fig.savefig(p, format=ext, dpi=300))
            fig.clear()


def build_report(cells, output, protocol, repeats=2000):
    run = create(output, 'reports', {'protocol_sha256': protocol['sha256'], 'repeats': repeats,
        'seed': 42, 'synthetic': protocol['descriptor']['inputs']['matrix']['synthetic'],
        'evaluations': [{'path': f'evaluations/{Path(c["run"]).name}', 'manifest_sha256': c['manifest_sha256']}
                        for c in cells]})
    summary, predictions, classes = tables(cells)
    for name, rows in (('summary', summary), ('predictions', predictions), ('per_class', classes)):
        csv_write(run / f'{name}.csv', rows)
    bootstrap, contrasts, ranking = statistics(cells, repeats, 42)
    write_json(run / 'bootstrap.json', bootstrap)
    csv_write(run / 'paired_contrasts.csv', contrasts)
    csv_write(run / 'ranking.csv', ranking)
    grid = protocol['descriptor']['grid']
    plots(run, ranking, grid, protocol['descriptor']['inputs']['matrix']['synthetic'])
    (run / 'README.md').write_text(
        'Non-adaptive patch preprocessing screening\n\n'
        '180 cells = 12 diagonal scenarios x 15 defenses. Historical RGB is reconstructed at saved coordinates.\n'
        'Shared ASR denominator: baseline-clean-correct samples; delta = defense minus baseline.\n'
        'Conditional defended ASR uses defended-clean-correct samples and is separate.\n'
        'Recovery denominator: baseline successful attacks, null when empty. F1 uses ten classes.\n'
        'Bootstrap: 2000 paired source-image cluster draws, seed42, percentile95%; synthetic fixtures may use fewer.\n'
        'Identical weights are used for every scenario and defense. Scenario/architecture means have equal weights.\n'
        'Paired contrast = defense_a shared ASR minus defense_b shared ASR. Undefined CIs retain valid counts.\n'
        'Ranking display sorts mean delta, then clean quality; no automatic winner is selected.\n'
        'Pareto uses delta, clean accuracy change and clean macro-F1 change. No multiplicity adjustment.\n'
        'Time includes both clean and fixed processing; total also includes crop/patch/CSV I/O.\n'
        'No VisDrone source pixels, classifier weights or patch optimizer states are included.\n', encoding='utf-8')
    validate_report(run, cells)
    seal(run)
    verify_bundle(run, 'reports')
    return run


def validate_report(run, cells, recompute=True):
    run = Path(run)
    cfg = json.loads((run / 'config.json').read_text())
    if cfg['evaluations'] != [{'path': f'evaluations/{Path(c["run"]).name}', 'manifest_sha256': c['manifest_sha256']}
                             for c in cells]:
        raise ValueError('Report evaluation inventory differs')
    summary, predictions, classes = tables(cells)
    def compare(name, expected):
        with (run / name).open(newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(expected[0]):
                raise ValueError('Report CSV schema mismatch')
            saved = list(reader)
        strings = [{k: '' if v is None else str(v) for k, v in r.items()} for r in expected]
        if saved != strings:
            raise ValueError('Report CSV differs from verified evaluation rows')
    for name, rows in (('summary.csv', summary), ('predictions.csv', predictions), ('per_class.csv', classes)):
        compare(name, rows)
    if recompute:
        bootstrap, contrasts, ranking = statistics(cells, cfg['repeats'], cfg['seed'])
        if bootstrap != json.loads((run / 'bootstrap.json').read_text()):
            raise ValueError('Bootstrap report differs from paired recomputation')
        compare('paired_contrasts.csv', contrasts)
        compare('ranking.csv', ranking)
    for name in ('effectiveness', 'pareto'):
        if not (run / f'{name}.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n') or not (run / f'{name}.pdf').read_bytes().startswith(b'%PDF'):
            raise ValueError('Missing/invalid publication plot')
