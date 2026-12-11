"""Image-level train-derived development selection; sealed holdout is never read."""
import json
from pathlib import Path
import random
from attacks.patch_data import read_train, validation_population
from attacks.data import canonical_hash
from defenses.artifacts import create, complete, verify
from training.checkpoint import write_json
from training.consistency import file_digest
from training.storage import check_separate


def select(train, validation, target=2048, seed=42, exclusion=None):
    if type(target) is not int or target < 1 or type(seed) is not int:
        raise ValueError('Positive target and integer seed required')
    records, parent = read_train(train)
    _, val = validation_population(validation,seed)
    images = sorted({o['image'] for o in parent['objects']})
    val_stems = {Path(o['image']).stem for o in val['objects']}
    if {Path(p).stem for p in images} & val_stems:
        raise ValueError('Train/validation source-image overlap')
    excluded, exclusion_sha = set(), None
    if exclusion:
        exclusion_sha = file_digest(Path(exclusion))
        raw = json.loads(Path(exclusion).read_text())
        ids = set(raw.get('sample_ids',[]))
        excluded = set(raw.get('images',[]))
        if 'objects' in raw:
            if (raw.get('index_sha256') != parent['index_sha256']
                    or canonical_hash(raw['objects']) != raw.get('subset_sha256')):
                raise ValueError('Exclusion patch subset hash/index mismatch')
            known = {o['sample_id']:o for o in parent['objects']}
            if any(canonical_hash(o) != canonical_hash(known.get(o['sample_id'])) for o in raw['objects']):
                raise ValueError('Foreign exclusion objects')
            ids.update(o['sample_id'] for o in raw['objects'])
        known_ids = {o['sample_id'] for o in parent['objects']}
        if ids-known_ids or excluded-set(images):
            raise ValueError('Unknown exclusion identities')
        excluded.update(o['image'] for o in parent['objects'] if o['sample_id'] in ids)
        if file_digest(Path(exclusion)) != exclusion_sha:
            raise ValueError('Exclusion changed')
    eligible = [p for p in images if p not in excluded]
    random.Random(seed).shuffle(eligible)
    counts = {p:0 for p in images}
    for o in parent['objects']:
        counts[o['image']] += 1
    chosen, count = [], 0
    for p in eligible:
        if count >= target:
            break
        chosen.append(p)
        count += counts[p]
    remainder = sorted(set(eligible)-set(chosen))
    if count < target or not remainder:
        raise ValueError('Insufficient eligible images for dev target and nonempty defense-train; exclusions retained')
    chosen_set = set(chosen)
    positions = [i for i,o in enumerate(parent['objects']) if o['image'] in chosen_set]
    objects = [parent['objects'][i] for i in positions]
    manifest = {'index_sha256':parent['index_sha256'], 'validation_index_sha256':val['index_sha256'],
        'objects':objects,'subset_sha256':canonical_hash(objects),'size':len(objects),'target':target,'seed':seed,
        'dev_images':sorted(chosen),'defense_train_images':remainder,'excluded_images':sorted(excluded),
        'class_distribution':[sum(o['label']==i for o in objects) for i in range(10)],
        'exclusion_sha256':exclusion_sha, 'selection':'sorted image paths; random.Random(seed).shuffle; whole images until >=target; original row order',
        'warning':'train-derived dev was seen during historical baseline training; defense-train is a complement, not a new frozen baseline split'}
    if file_digest(Path(train)) != parent['index_sha256'] or file_digest(Path(validation)) != val['index_sha256']:
        raise ValueError('Frozen indices changed')
    return [records[i] for i in positions], manifest


def prepare(train, validation, output, target=2048, seed=42, exclusion=None, synthetic=False):
    for p in (Path(train).parent, Path(validation).parent, *([exclusion] if exclusion else [])):
        check_separate(output,p)
    _, selection = select(train,validation,target,seed,exclusion)
    run = create(output,'cohorts',{'synthetic':synthetic})
    write_json(run/'subset.json',selection)
    complete(run)
    return run


def read_cohort(run, train, validation, exclusion=None, research=True):
    verify(run,'cohorts',research)
    saved = json.loads((Path(run)/'subset.json').read_text())
    records, expected = select(train,validation,saved['target'],saved['seed'],exclusion)
    if canonical_hash(saved) != canonical_hash(expected):
        raise ValueError('Frozen cohort, exclusions or parent indices differ')
    return records, saved
