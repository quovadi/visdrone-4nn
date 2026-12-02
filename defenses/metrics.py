"""Ten-class classification and paired transitions with explicit denominators."""
import torch
import torch.nn.functional as F
from training.validation import ClassificationMetrics


def classification(labels, predictions):
    if not labels or len(labels) != len(predictions) or any(type(v) is not int or not 0<=v<10 for v in labels+predictions):
        raise ValueError('Expected nonempty labels/predictions in 0..9')
    metric = ClassificationMetrics()
    metric.update(F.one_hot(torch.tensor(predictions),10).float(),torch.tensor(labels),0.)
    out = metric.compute()
    matrix = metric.confusion.double()
    out['precision'] = (matrix.diag()/matrix.sum(0).clamp_min(1)).tolist()
    out['recall'] = (matrix.diag()/matrix.sum(1).clamp_min(1)).tolist()
    out['confusion_matrix'] = metric.confusion.tolist()
    return out


def ratio(n,d):
    return n/d if d else None


def summarize(rows, mode, attack=None, *, version=2):
    labels = [r['true_class'] for r in rows]
    names = ['baseline_clean','defended_clean'] + (['baseline_fixed','defended_fixed'] if mode=='fixed-example' else [])
    result = {name:classification(labels,[r[name] for r in rows]) for name in names}
    for metric in ('accuracy','macro_f1'):
        result['clean_'+metric+'_change'] = result['defended_clean'][metric]-result['baseline_clean'][metric]
    a = [r['baseline_clean']==r['true_class'] for r in rows]
    b = [r['defended_clean']==r['true_class'] for r in rows]
    transitions = lambda before,after: {'wrong_to_right':sum(not x and y for x,y in zip(before,after)),
        'right_to_wrong':sum(x and not y for x,y in zip(before,after)),
        'recovery_rate':ratio(sum(not x and y for x,y in zip(before,after)),sum(not x for x in before)),
        'preservation_rate':ratio(sum(x and y for x,y in zip(before,after)),sum(before))}
    result['clean_transitions'] = transitions(a,b)
    if mode=='fixed-example':
        c = [r['baseline_fixed']==r['true_class'] for r in rows]
        d = [r['defended_fixed']==r['true_class'] for r in rows]
        result['fixed_transitions'] = transitions(c,d)
        eligible = attack is not None and attack.get('targeted') is False
        if version >= 2:
            eligible = eligible and attack.get('verification',{}).get('status')=='verified_linf_constraints'
            denominator = sum(x and not y for x,y in zip(a,c))
            numerator = sum(x and not y and z for x,y,z in zip(a,c,d))
            result['attack_recovery'] = {'numerator':numerator,'denominator':denominator,'rate':ratio(numerator,denominator)}
            result['perturbation_verification'] = attack.get('verification',{'status':'arbitrary_fixed_transformation'}) if attack else {'status':'arbitrary_fixed_transformation'}
        result['asr_available'] = eligible
        result['baseline_asr'] = ratio(sum(x and not y for x,y in zip(a,c)),sum(a)) if eligible else None
        result['defended_asr'] = ratio(sum(x and not y for x,y in zip(b,d)),sum(b)) if eligible else None
        shared = [x and y for x,y in zip(a,b)]
        result['shared_clean_correct_count'] = sum(shared)
        for name, after in [('baseline',c),('defended',d)]:
            result[name+'_shared_asr'] = ratio(sum(x and not y for x,y in zip(shared,after)),sum(shared)) if eligible else None
    return result


def per_class(metrics):
    return [{'scenario':name,'class':i,'precision':value['precision'][i],'recall':value['recall'][i],
             'f1':value['per_class_f1'][i],'support':value['support'][i]}
            for name,value in metrics.items() if isinstance(value,dict) and 'per_class_f1' in value for i in range(10)]
