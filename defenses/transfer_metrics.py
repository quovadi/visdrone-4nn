"""Extend v2 point/bootstrap definitions with common-correct and explicit counts."""
import numpy as np
from defenses import patch_metrics as v2


def summarize(rows):
    result = v2.summarize(rows)
    values = v2.arrays(rows)
    y = values[:, 0]
    a, c, b, d = (values[:, i] == y for i in range(1, 5))
    common = a & b
    counts = {'baseline_asr_denominator': int(a.sum()), 'baseline_asr_numerator': int((a & ~c).sum()),
              'shared_defended_asr_numerator': int((a & ~d).sum()),
              'conditional_asr_denominator': int(b.sum()), 'conditional_asr_numerator': int((b & ~d).sum()),
              'common_correct_count': int(common.sum()),
              'common_baseline_failures': int((common & ~c).sum()),
              'common_defended_failures': int((common & ~d).sum()),
              'recovery_numerator': int((a & ~c & d).sum()), 'recovery_denominator': int((a & ~c).sum()),
              'new_induced_failures': int((a & c & ~d).sum()), 'new_failure_denominator': int((a & c).sum())}
    result.update(counts)
    result['common_baseline_asr'] = v2.ratio(counts['common_baseline_failures'], counts['common_correct_count'])
    result['common_defended_asr'] = v2.ratio(counts['common_defended_failures'], counts['common_correct_count'])
    result['common_asr_delta'] = ((result['common_defended_asr'] - result['common_baseline_asr'])
                                if common.any() else None)
    result['new_failure_rate'] = v2.ratio(counts['new_induced_failures'], counts['new_failure_denominator'])
    return result


def per_class(rows):
    output = v2.per_class(rows)
    for row in output:
        subset = [r for r in rows if r['true_class'] == row['label']]
        metric = summarize(subset) if subset else None
        for key in ('baseline_asr_denominator', 'baseline_asr_numerator', 'shared_defended_asr_numerator',
                    'conditional_asr_denominator', 'conditional_asr_numerator', 'common_correct_count',
                    'common_baseline_failures', 'common_defended_failures', 'common_baseline_asr',
                    'common_defended_asr', 'common_asr_delta', 'recovery_numerator', 'recovery_denominator',
                    'new_induced_failures', 'new_failure_denominator', 'new_failure_rate'):
            row[key] = metric[key] if metric else (None if key.endswith(('asr', 'delta', 'rate')) else 0)
    return output


def bootstrap_values(rows, clusters, weights):
    result = v2.bootstrap_values(rows, clusters, weights)
    values = v2.arrays(rows)
    y = values[:, 0]
    a, c, b, d = (values[:, i] == y for i in range(1, 5))
    mapping = {name: i for i, name in enumerate(clusters)}
    groups = np.array([mapping[r['image']] for r in rows])
    def count(mask):
        return weights @ np.bincount(groups, weights=mask.astype(float), minlength=len(clusters))
    def rate(n, den):
        return np.divide(count(n), count(den), out=np.full(len(weights), np.nan), where=count(den) != 0)
    common = a & b
    result['common_baseline_asr'] = rate(common & ~c, common)
    result['common_defended_asr'] = rate(common & ~d, common)
    result['common_asr_delta'] = result['common_defended_asr'] - result['common_baseline_asr']
    result['new_failure_rate'] = rate(a & c & ~d, a & c)
    # Raw counts are variable under image-cluster resampling, not independent crops.
    for key, mask in (('recovery_numerator', a & ~c & d), ('recovery_denominator', a & ~c),
                      ('new_induced_failures', a & c & ~d)):
        result[key] = count(mask)
    return result
