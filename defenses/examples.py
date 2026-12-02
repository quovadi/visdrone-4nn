"""Explicit tensor import; never reconstruct attacks from prediction CSVs."""
import json
from pathlib import Path
import torch
from defenses.artifacts import create, complete, verify
from defenses.preprocessing import validate_rgb
from training.checkpoint import write_json, atomic_save
from training.consistency import file_digest
from training.storage import check_separate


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
    run = create(output,'examples',{'synthetic':cfg['synthetic'],'input_sha256':before})
    atomic_save(run/'examples.pt',lambda p:torch.save(tensors,p))
    write_json(run/'subset.json',subset)
    write_json(run/'attack.json',attack)
    complete(run)
    return run


def read_examples(run, subset, checkpoint_sha, research=True):
    verify(run,'examples',research)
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
    return tensors, attack
