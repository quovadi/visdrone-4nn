"""Frozen train uniform rows and development whole-source-image sampling."""
import json
import random
from dataclasses import asdict
from pathlib import Path
from collections import Counter
from attacks.data import canonical_hash,selected_validation
from attacks.patch_data import read_subset,read_train
from training.data import load_records
from training.consistency import file_digest
from training.checkpoint import write_json
from adversarial_training import storage

TRAIN_SHA='e56798c3a256aa9dad2c10137f30af119293aa3ebcb4446942c788d21e7942fc'
VAL_SHA='bc5072937c1ae9c06a83b94e49785a8958ab1ec0db6fbcd9d9b87d149bdc9aa3'
EVAL_SHA='98d39ca77d9d17fe168f6fcda8b07090566077e2b9e3de212ae67c4d7c34103e'
EVAL_FILE='7298352a70fe9f624c780abe00536a71702fb230ad0ea8f9034c9a2d5cf2db01'
SQUARE_SHA='50d1ab09642c72b562bdda1d7f458f4fc00a569491f1673db7a8ff5d2c333091'

def validate_objects(objects,population):
    seen=set()
    for o in objects:
        i=o['index_row']
        if type(i)is not int or not 0<=i<len(population) or o['sample_id'] in seen or canonical_hash(o)!=canonical_hash(population[i]):
            raise ValueError('Frozen object mismatch/duplicate')
        seen.add(o['sample_id'])

def statistics(objects):
    sizes=Counter();classes=Counter()
    for o in objects:
        x,y,r,b=o['box'];s=((r-x)*(b-y))**.5
        sizes['lt16' if s<16 else '16-32' if s<32 else '32-96' if s<96 else 'ge96']+=1
        classes[str(o['label'])]+=1
    return {'classes':dict(classes),'sizes':dict(sizes),'images':len({o['image'] for o in objects})}

def prepare(train,validation,evaluation,square,output,size=8192,dev_size=512,*,synthetic=False):
    train,validation=Path(train),Path(validation)
    if train.name!='train.json' or validation.name!='validation.json':raise ValueError('Only train/validation indices allowed; holdout forbidden')
    if not synthetic and (file_digest(train)!=TRAIN_SHA or file_digest(validation)!=VAL_SHA or file_digest(Path(evaluation))!=EVAL_FILE):raise ValueError('Frozen file SHA mismatch')
    train_records,training=read_train(train,size,42)
    _,ev=read_subset(validation,evaluation)
    if not synthetic and (ev['subset_sha256']!=EVAL_SHA or ev['size']!=1024 or len({o['image'] for o in ev['objects']})!=349 or Path(evaluation).parent.name!='1ce38cc55dee4b8695d10779988f8b35'):raise ValueError('Stage5 evaluation identity mismatch')
    sq=json.loads(Path(square).read_text())
    _,population=selected_validation(validation,42)
    if canonical_hash(sq['objects'])!=sq['subset_sha256'] or sq['index_sha256']!=population['index_sha256']:raise ValueError('Square subset checksum differs')
    validate_objects(sq['objects'],population['objects'])
    if not synthetic and (sq['subset_sha256']!=SQUARE_SHA or len(sq['objects'])!=256):raise ValueError('Square cohort mismatch')
    # Stage5 identities have no attack_seed. Verify its saved rows via its original reader.
    excluded={o['image'] for o in ev['objects']}|{o['image'] for o in sq['objects']}
    groups={}
    for o in population['objects']:
        if o['image'] not in excluded:groups.setdefault(o['image'],[]).append(o)
    names=sorted(groups);random.Random(42).shuffle(names);chosen=[];count=0
    for name in names:
        chosen.append(name);count+=len(groups[name])
        if count>=dev_size:break
    if count<dev_size:raise ValueError('Insufficient eligible development images; no relaxation')
    development=sorted([o for name in chosen for o in groups[name]],key=lambda o:o['index_row'])
    sets=[{o['image'] for o in objects} for objects in (training['objects'],development,ev['objects'])]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i)):raise ValueError('Source-image leakage')
    p=storage.create(output,'cohorts',{'synthetic':synthetic,'train_size':size,'development_target':dev_size,
        'train_index':str(train.resolve()),'validation_index':str(validation.resolve()),
        'index_sha':{'train':file_digest(train),'validation':file_digest(validation)},'evaluation_source_sha':file_digest(Path(evaluation)),'square_source_sha':file_digest(Path(square))})
    for name,objects in [('train',training['objects']),('development',development),('evaluation',ev['objects']),('square',sq['objects'])]:
        write_json(p/f'{name}.json',{'objects':objects,'size':len(objects),'sha256':canonical_hash(objects),'statistics':statistics(objects),
            'selection':'uniform train rows sorted; development whole images seed42 excluding eval+Square; historical eval/Square unchanged'})
    storage.seal(p);verify(p);return p

def verify(path,research=False):
    path=Path(path);cfg=storage.verify(path)
    if research and cfg['synthetic']:raise ValueError('Synthetic cohorts cannot be research data')
    if not cfg['synthetic'] and (cfg['index_sha']!={'train':TRAIN_SHA,'validation':VAL_SHA} or cfg['evaluation_source_sha']!=EVAL_FILE):raise ValueError('Research frozen index/subset pins differ')
    for name,sha in cfg['index_sha'].items():
        p=Path(cfg['train_index'] if name=='train' else cfg['validation_index'])
        if p.name!=f'{name}.json' or file_digest(p)!=sha:raise ValueError('Frozen index changed')
    result={}
    for name in ('train','development','evaluation','square'):
        data=json.loads((path/f'{name}.json').read_text());objects=data['objects']
        if data['size']!=len(objects) or data['sha256']!=canonical_hash(objects) or len({o['sample_id'] for o in objects})!=len(objects) or data['statistics']!=statistics(objects):raise ValueError('Cohort completeness mismatch')
        result[name]=objects
    _,expected_train=read_train(cfg['train_index'],cfg['train_size'],42)
    if canonical_hash(result['train'])!=canonical_hash(expected_train['objects']):raise ValueError('Uniform training selection changed')
    _,population=selected_validation(cfg['validation_index'],42)
    for name in ('development','evaluation','square'):validate_objects(result[name],population['objects'])
    excluded={o['image'] for o in result['evaluation']}|{o['image'] for o in result['square']}
    groups={}
    for o in population['objects']:
        if o['image'] not in excluded:groups.setdefault(o['image'],[]).append(o)
    names=sorted(groups);random.Random(42).shuffle(names);chosen=[]
    for name in names:
        chosen.extend(groups[name])
        if len(chosen)>=cfg['development_target']:break
    expected_dev=sorted(chosen,key=lambda o:o['index_row'])
    if len(chosen)<cfg['development_target'] or canonical_hash(result['development'])!=canonical_hash(expected_dev):raise ValueError('Development image selection changed')
    if not cfg['synthetic'] and (canonical_hash(result['evaluation'])!=EVAL_SHA or canonical_hash(result['square'])!=SQUARE_SHA or len(result['evaluation'])!=1024 or len(result['square'])!=256):raise ValueError('Research evaluation identities changed')
    # Manifests bind selection; recheck source splits/disjointness on every read.
    if any(not o['image'].startswith('VisDrone2019-DET-train/') for o in result['train']):raise ValueError('Training split mismatch')
    if any(not o['image'].startswith('VisDrone2019-DET-val/') for k in ('development','evaluation','square') for o in result[k]):raise ValueError('Validation split mismatch')
    images={k:{o['image'] for o in v} for k,v in result.items()}
    if images['train']&(images['development']|images['evaluation']) or images['development']&(images['evaluation']|images['square']):raise ValueError('Source leakage')
    return cfg,result
