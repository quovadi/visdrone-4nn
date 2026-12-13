"""Patch screening metrics: baseline-clean denominator, never an intersection.

Classification follows ClassificationMetrics: ten labels, absent-class F1=0.
Bootstrap resamples source images with replacement, jointly across all cells.
"""
import numpy as np

PREDICTIONS = ('baseline_clean', 'baseline_fixed', 'defended_clean', 'defended_fixed')


def arrays(rows):
    if not rows:
        raise ValueError('Empty predictions')
    values = np.asarray([[r['true_class'], *(r[k] for k in PREDICTIONS)] for r in rows])
    if values.dtype.kind not in 'iu' or np.any((values < 0) | (values > 9)):
        raise ValueError('Labels and predictions must be integers in 0..9')
    return values


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def classification(y, p):
    matrix = np.bincount(y * 10 + p, minlength=100).reshape(10, 10)
    tp = matrix.diagonal()
    support = matrix.sum(1)
    denominator = support + matrix.sum(0)
    f1 = np.divide(2 * tp, denominator, out=np.zeros(10), where=denominator > 0)
    return {'accuracy': float(tp.sum() / len(y)), 'macro_f1': float(f1.mean()),
            'per_class_f1': f1.tolist(), 'support': support.tolist(),
            'confusion_matrix': matrix.tolist()}


def summarize(rows):
    values = arrays(rows)
    y = values[:, 0]
    a, c, b, d = (values[:, i] == y for i in range(1, 5))
    success = a & ~c
    result = {k: classification(y, values[:, i + 1]) for i, k in enumerate(PREDICTIONS)}
    result.update(samples=len(rows), baseline_clean_correct=int(a.sum()),
                  baseline_successes=int(success.sum()),
                  baseline_asr=ratio(int(success.sum()), int(a.sum())),
                  shared_defended_asr=ratio(int((a & ~d).sum()), int(a.sum())),
                  conditional_defended_asr=ratio(int((b & ~d).sum()), int(b.sum())),
                  attack_recovery=ratio(int((success & d).sum()), int(success.sum())),
                  attack_recovery_count=int((success & d).sum()))
    result['shared_asr_delta'] = (result['shared_defended_asr'] - result['baseline_asr']
                                  if a.any() else None)
    for metric in ('accuracy', 'macro_f1'):
        result['clean_' + metric + '_change'] = result['defended_clean'][metric] - result['baseline_clean'][metric]
    for name, before, after in (('clean', a, b), ('fixed', c, d)):
        result[name + '_transitions'] = {'right_to_wrong': int((before & ~after).sum()),
                                        'wrong_to_right': int((~before & after).sum())}
    return result


def per_class(rows):
    values = arrays(rows)
    output = []
    all_metrics = summarize(rows)
    for label in range(10):
        group = [r for r in rows if r['true_class'] == label]
        metrics = summarize(group) if group else None
        record = {'label': label, 'support': len(group)}
        for key in ('baseline_asr', 'shared_defended_asr', 'shared_asr_delta',
                    'conditional_defended_asr', 'attack_recovery'):
            record[key] = metrics[key] if metrics else None
        for key in PREDICTIONS:
            record[key + '_accuracy'] = metrics[key]['accuracy'] if metrics else None
            record[key + '_f1'] = all_metrics[key]['per_class_f1'][label]
        output.append(record)
    return output


def cluster_weights(images, repeats=2000, seed=42):
    if type(repeats) is not int or repeats < 1:
        raise ValueError('Positive bootstrap repeat count required')
    clusters = sorted(set(images))
    if not clusters:
        raise ValueError('No source images')
    rng = np.random.default_rng(seed)
    return clusters, rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=repeats)


def bootstrap_values(rows, clusters, weights):
    """One shared multinomial image-weight matrix, applied to all 15 defenses.

    NaN denotes an undefined replicate (zero ASR/recovery denominator). Confidence
    intervals record valid replicate counts; undefined replicates are not zero.
    """
    values = arrays(rows)
    mapping = {image: i for i, image in enumerate(clusters)}
    group = np.array([mapping[r['image']] for r in rows])
    y = values[:, 0]
    a, c, b, d = (values[:, i] == y for i in range(1, 5))

    def totals(mask):
        return weights @ np.bincount(group, weights=np.asarray(mask, float), minlength=len(clusters))

    def divide(n, den):
        return np.divide(n, den, out=np.full_like(n, np.nan, dtype=float), where=den != 0)

    total = totals(np.ones(len(y)))
    baseline = divide(totals(a & ~c), totals(a))
    shared = divide(totals(a & ~d), totals(a))
    result = {'baseline_asr': baseline, 'shared_defended_asr': shared,
              'shared_asr_delta': shared - baseline,
              'conditional_defended_asr': divide(totals(b & ~d), totals(b)),
              'attack_recovery': divide(totals(a & ~c & d), totals(a & ~c))}
    for i, key in enumerate(PREDICTIONS):
        p = values[:, i + 1]
        confusion = np.bincount(group * 100 + y * 10 + p,
                                minlength=len(clusters) * 100).reshape(len(clusters), 100)
        matrix = (weights @ confusion).reshape(len(weights), 10, 10)
        tp = matrix.diagonal(axis1=1, axis2=2)
        den = matrix.sum(1) + matrix.sum(2)
        f1 = np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den != 0)
        result[key + '_accuracy'] = tp.sum(1) / total
        result[key + '_macro_f1'] = f1.mean(1)
    for metric in ('accuracy', 'macro_f1'):
        result['clean_' + metric + '_change'] = result['defended_clean_' + metric] - result['baseline_clean_' + metric]
    return result


def interval(values):
    values = np.asarray(values, float)
    valid = values[np.isfinite(values)]
    low, high = np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else (None, None)
    return {'low': low, 'high': high, 'valid_replicates': len(valid), 'repeats': len(values)}


def pareto(records):
    """Minimize ASR delta, maximize both clean quality changes; ties all survive."""
    keys = ('shared_asr_delta', 'clean_accuracy_change', 'clean_macro_f1_change')
    result = []
    for row in records:
        if any(row[k] is None for k in keys):
            result.append(False)
            continue
        point = np.array([-row[keys[0]], row[keys[1]], row[keys[2]]])
        dominated = False
        for other in records:
            if any(other[k] is None for k in keys):
                continue
            candidate = np.array([-other[keys[0]], other[keys[1]], other[keys[2]]])
            dominated |= bool(np.all(candidate >= point) and np.any(candidate > point))
        result.append(not dominated)
    return result
