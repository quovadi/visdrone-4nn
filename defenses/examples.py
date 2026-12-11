"""Explicit tensor import; never reconstruct attacks from prediction CSVs."""
import math
import json
from pathlib import Path
import torch
from defenses.artifacts import create, complete, verify
from defenses.preprocessing import validate_rgb
from attacks.core import check_bounds
from attacks.evaluation import PROTOCOL_EPSILONS
from training.checkpoint import write_json, atomic_save
from training.consistency import file_digest
from training.storage import check_separate


def validate_attack(tensors, attack, checkpoint_sha=None):
    """Derive verification from tensors, never trust producer verification flags."""
    if attack is None:
        return None
    if not isinstance(attack,dict) or not isinstance(attack.get('targeted'),bool):
        raise ValueError('Attack metadata requires boolean targeted')
    if not isinstance(attack.get('checkpoint_sha256'),str) or (checkpoint_sha is not None and attack['checkpoint_sha256'] != checkpoint_sha):
        raise ValueError('Attack metadata checkpoint mismatch')
    claims_linf = any(k in attack for k in ('norm','epsilon','protocol')) or attack.get('name') in ('fgsm','pgd','square')
    diagnostic = {'status':'unverified_fixed_transformation','algorithm_authenticated':False}
    if claims_linf:
        if (not isinstance(attack.get('name'),str) or not attack['name'].strip()
                or attack.get('norm') != 'linf' or attack['targeted'] is not False
                or not isinstance(attack.get('producer_provenance'),dict) or not attack['producer_provenance']
                or attack.get('protocol','linf-v1') != 'linf-v1'):
            raise ValueError('Linf claim requires attack name, norm, untargeted flag and producer provenance')
        epsilon = attack.get('epsilon')
        if (type(epsilon) not in (int,float) or not math.isfinite(epsilon)
                or epsilon not in PROTOCOL_EPSILONS):
            raise ValueError('Invalid epsilon for existing Linf research protocol')
        distances = check_bounds(tensors['clean'],tensors['fixed'],epsilon)
        diagnostic = {'status':'verified_linf_constraints','algorithm_authenticated':False,
                      'tolerance':1e-6,'linf_per_example':distances.tolist()}
    if 'verification' in attack and attack['verification'] != diagnostic:
        raise ValueError('Stored perturbation verification differs from tensors')
    return {**attack,'verification':diagnostic}


def import_examples(tensor_file, cohort, output, attack=None):
    cfg = verify(cohort,'cohorts')
    for p in (tensor_file,cohort):
        check_separate(Path(output)/'stage6'/'examples',p)
    before = file_digest(Path(tensor_file))
    tensors = torch.load(tensor_file,map_location='cpu',weights_only=True)
    subset = json.loads((Path(cohort)/'subset.json').read_text())
    for key in ('clean','fixed'):
        if key not in tensors:
            raise ValueError('Missing clean/fixed RGB tensors; Stage 3/4 CSV is insufficient')
        validate_rgb(tensors[key])
        if tensors[key].shape != (subset['size'],3,224,224):
            raise ValueError('Tensor/cohort geometry mismatch')
    if tensors.get('sample_ids') != [o['sample_id'] for o in subset['objects']]:
        raise ValueError('Tensor sample order differs from cohort')
    if file_digest(Path(tensor_file)) != before:
        raise ValueError('Tensor input changed')
    attack = validate_attack(tensors,attack)
    run = create(output,'examples',{'synthetic':cfg['synthetic'],'input_sha256':before})
    atomic_save(run/'examples.pt',lambda p:torch.save(tensors,p))
    write_json(run/'subset.json',subset)
    write_json(run/'attack.json',attack)
    complete(run)
    return run


def read_examples(run, subset, checkpoint_sha, research=True):
    cfg = verify(run,research=research)
    if cfg['kind']=='generated-examples':
        from defenses.generation import ShardedExamples
        reader=ShardedExamples(run,subset,checkpoint_sha,research)
        return reader,reader.attack
    if cfg['kind']!='examples':raise ValueError('Unsupported fixed-example layout')
    if json.loads((Path(run)/'subset.json').read_text()) != subset:
        raise ValueError('Fixed examples belong to another cohort')
    attack = json.loads((Path(run)/'attack.json').read_text())
    if attack is not None and (attack.get('checkpoint_sha256') != checkpoint_sha or not isinstance(attack.get('targeted'),bool)):
        raise ValueError('Attack metadata checkpoint/targeted flag mismatch')
    tensors = torch.load(Path(run)/'examples.pt',map_location='cpu',weights_only=True)
    if tensors['sample_ids'] != [o['sample_id'] for o in subset['objects']]:
        raise ValueError('Fixed tensor identities differ')
    for key in ('clean','fixed'):
        validate_rgb(tensors[key])
        if tensors[key].shape != (subset['size'],3,224,224):
            raise ValueError('Fixed tensor shape mismatch')
    return tensors, validate_attack(tensors,attack,checkpoint_sha)
