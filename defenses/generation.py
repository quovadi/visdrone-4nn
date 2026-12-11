"""Non-adaptive FGSM/PGD producer and bounded-memory paired-RGB reader."""
from contextlib import nullcontext
from dataclasses import asdict
import math
import json
from pathlib import Path
import shutil
import time
import torch
from torch.utils.data import DataLoader
from attacks.core import AttackConfig, generate, check_bounds, evaluation_mode
from attacks.data import canonical_hash
from attacks.square import SquareConfig, generate_square
from defenses.square_support import COHORT, square_precision, square_records, validate_square_records
from attacks.preprocessing import PixelModel
from defenses.artifacts import create, complete, verify, now, REQUIRED, SCHEMA
from defenses.preprocessing import validate_rgb
from defenses.examples import validate_attack
from defenses.evaluation import snapshot_state
from training.checkpoint import write_json, atomic_save
from training.consistency import file_digest, tensor_digest
from training.storage import check_separate

LAYOUT = 'rgb-paired-shards-v1'
SEEDS = 'stage3-canonical-hash-seed-sample-id-first15hex-v1'


def sample_seed(seed, sample_id):
    return int(canonical_hash([seed,sample_id])[:15],16)


def disk_requirement(samples, batch_size, headroom_bytes=1024**3):
    if type(headroom_bytes) is not int or headroom_bytes<0:
        raise ValueError('Nonnegative disk headroom required')
    # Stored pairs + one additional atomic tensor shard + 10% serialization reserve.
    return math.ceil(1.1*(samples+min(samples,batch_size))*2*3*224*224*4)+headroom_bytes


def generate_examples(model, data, subset, info, attack, output, batch_size=8, headroom_bytes=1024**3):
    if not isinstance(model,PixelModel):
        raise ValueError('Producer requires original undefended PixelModel')
    if not isinstance(attack,(AttackConfig,SquareConfig)) or type(batch_size) is not int or batch_size<1:
        raise ValueError('AttackConfig and positive batch size required')
    if info.get('variant')!='baseline-v1' and not info.get('synthetic',False):
        raise ValueError('Only baseline-v1 production supported')
    square=isinstance(attack,SquareConfig)
    if square:
        if subset.get('cohort_type')!=COHORT or any(not o['image'].startswith('VisDrone2019-DET-val/images/') for o in subset['objects']):raise ValueError('Square requires an explicit validation-reproduction cohort')
        if not info.get('synthetic',False) and (attack!=SquareConfig(4/255,1500,.05,42) or batch_size!=8 or subset['size']!=256):
            raise ValueError('Stage 6.4 requires historical Square protocol and 256 objects')
    # Reuse existing protocol validation before creating any run.
    metadata = {**attack.parameters(),'checkpoint_sha256':info['checkpoint_sha256'],
                'producer_provenance':{'implementation':'attacks.square.generate_square' if square else 'attacks.core.generate','seed_derivation':SEEDS}}
    validate_attack({'clean':torch.zeros(1,3,1,1),'fixed':torch.zeros(1,3,1,1)},metadata)
    objects=subset['objects']
    if (canonical_hash(objects)!=subset['subset_sha256'] or len(data)!=subset['size'] or len(objects)!=len(data)
            or not objects or len({o['sample_id'] for o in objects})!=len(objects)):
        raise ValueError('Invalid frozen cohort')
    if not hasattr(data,'records') or [asdict(r) for r in data.records] != [
            {k:o[k] for k in ('image','box','label','line')} | {'box':tuple(o['box'])} for o in objects]:
        raise ValueError('Dataset identities differ from cohort')
    protected=[info['checkpoint'],data.root,*info.get('protected_paths',[])]
    for path in protected: check_separate(Path(output)/'stage6'/'generated-examples',path)
    inputs={str(info['checkpoint']):info['checkpoint_sha256'],**info.get('input_files',{})}
    for path,sha in inputs.items():
        if file_digest(Path(path))!=sha: raise ValueError('Immutable input checksum mismatch')
    Path(output).mkdir(parents=True,exist_ok=True)
    required=disk_requirement(len(data),batch_size,headroom_bytes)
    if shutil.disk_usage(output).free<required: raise OSError(f'Insufficient disk space: require {required} bytes')
    device=next(model.parameters()).device
    if any(v.is_floating_point() and v.dtype!=torch.float32 for v in model.state_dict().values()):
        raise ValueError('FP32 classifier required')
    state=snapshot_state(model)
    grads={name:None if p.grad is None else p.grad.detach().cpu().clone() for name,p in model.named_parameters()}
    def gradient_unchanged():
        return all((p.grad is None if grads[name] is None else p.grad is not None and torch.equal(p.grad.detach().cpu(),grads[name])) for name,p in model.named_parameters())
    before=tensor_digest(state)
    run=create(output,'generated-examples',{'synthetic':info.get('synthetic',False),'source':info,
        'layout':LAYOUT,'attack':metadata,'seed_derivation':SEEDS,'batch_size':batch_size,'device':str(device),
        'precision':'fp32','subset_sha256':subset['subset_sha256'],'index_sha256':subset['index_sha256'],
        'validation_index_sha256':subset['validation_index_sha256'],'exclusion_sha256':subset['exclusion_sha256'],
        'samples':len(objects),'sample_order_sha256':canonical_hash([o['sample_id'] for o in objects]),
        'reproduction':square,**({'tf32':False,'cohort_type':COHORT,'data_config':info.get('rgb_data_config',info.get('training_metadata',{}).get('preprocessing',{}).get('data_config'))} if square else {}),
        'disk_preflight_bytes':required,'headroom_bytes':headroom_bytes})
    write_json(run/'subset.json',subset)
    (run/'tensors').mkdir()
    shards=[];distances=[];offset=0
    start=time.perf_counter()
    try:
        with (square_precision() if square else nullcontext()), (run/'diagnostics.jsonl').open('x') as log, evaluation_mode(model), torch.autocast(device_type=device.type,enabled=False):
            for rgb,labels in DataLoader(data,batch_size=batch_size,shuffle=False):
                identities=objects[offset:offset+len(rgb)]
                if labels.tolist()!=[o['label'] for o in identities]: raise ValueError('Dataset labels changed')
                validate_rgb(rgb)
                if rgb.shape[1:]!=(3,224,224): raise ValueError('Expected existing RGB geometry')
                seeds=[sample_seed(attack.seed,o['sample_id']) for o in identities]
                def diagnostic(event):
                    log.write(json.dumps({'offset':offset,'sample_ids':[o['sample_id'] for o in identities],**event})+'\n');log.flush()
                result=None
                if square:
                    if seeds!=[o['attack_seed'] for o in identities]:raise ValueError('Historical Square seeds differ')
                    def scores(batch):
                        logits=model(batch)
                        if logits.shape!=(len(batch),10):raise ValueError('Expected ten-class score oracle')
                        return logits
                    result=generate_square(scores,rgb.to(device),labels.to(device),attack,sample_seeds=seeds,diagnostic=diagnostic)
                    fixed=result['images'].cpu()
                else:
                    fixed=generate(model,rgb.to(device),labels.to(device),attack,sample_seeds=seeds,diagnostic=diagnostic).cpu()
                norms=check_bounds(rgb,fixed,attack.epsilon)
                name=f'tensors/batch-{len(shards):07d}.pt'
                payload={'offset':offset,'sample_ids':[o['sample_id'] for o in identities],
                         'sample_seeds':seeds,'clean':rgb,'fixed':fixed}
                if square:
                    payload['square_queries']=square_records(result,identities,labels,seeds)
                atomic_save(run/name,lambda p:torch.save(payload,p))
                shards.append({'path':name,'offset':offset,'count':len(rgb),'sample_ids':payload['sample_ids']})
                distances.extend(norms.tolist());offset+=len(rgb)
                write_json(run/'shards.json',{'layout':LAYOUT,'samples':offset,'shards':shards})
        if tensor_digest(model.state_dict())!=before or not gradient_unchanged():
            raise ValueError('Classifier state/gradients mutated')
        for path,sha in inputs.items():
            if file_digest(Path(path))!=sha: raise ValueError('Immutable input changed during generation')
        verified={**metadata,'verification':{'status':'verified_linf_constraints','algorithm_authenticated':False,
                  'tolerance':1e-6,'linf_per_example':distances}}
        write_json(run/'attack.json',verified)
        write_json(run/'performance.json',{'runtime_seconds':time.perf_counter()-start,
            'classifier_state_before':before,'classifier_state_after':tensor_digest(model.state_dict()),'gradients_unchanged':True})
        if offset!=subset['size'] or len(distances)!=subset['size']:
            raise ValueError('Final recorded sample/norm count differs from frozen cohort')
        validated_files=validate_staged_bundle(run,subset,info['checkpoint_sha256'])
        complete(run,validated_files=validated_files)
    except BaseException as error:
        model.load_state_dict(state)
        for name,p in model.named_parameters():
            if grads[name] is None:p.grad=None
            else:p.grad=grads[name].to(p.device)
        write_json(run/'status.json',{'state':'failed','finished_utc':now(),'error':str(error),'recorded_samples':offset})
        raise
    return run


class ShardedExamples:
    """One cached shard, plus requested batch; validate all shards without retaining them."""
    def __init__(self,run,subset,checkpoint_sha,research=True):
        cfg=verify(run,'generated-examples',research)
        manifest=json.loads((Path(run)/'run_manifest.json').read_text())['sha256']
        self._validate(run,subset,checkpoint_sha,cfg,manifest)

    def _validate(self,run,subset,checkpoint_sha,cfg,manifest):
        self.run=Path(run);self.cfg=cfg;self.manifest=manifest
        saved=json.loads((self.run/'subset.json').read_text())
        if (self.cfg['samples']!=subset['size'] or self.cfg['sample_order_sha256']!=canonical_hash([o['sample_id'] for o in subset['objects']])):
            raise ValueError('Generated sample count/order mismatch')
        if saved!=subset or self.cfg['subset_sha256']!=subset['subset_sha256'] or canonical_hash(subset['objects'])!=subset['subset_sha256']:
            raise ValueError('Generated bundle belongs to another cohort')
        for key in ('index_sha256','validation_index_sha256','exclusion_sha256'):
            if self.cfg[key]!=subset[key]:raise ValueError('Generated index/exclusion identity mismatch')
        if self.cfg['source']['checkpoint_sha256']!=checkpoint_sha or self.cfg['precision']!='fp32' or self.cfg['layout']!=LAYOUT or self.cfg['seed_derivation']!=SEEDS:
            raise ValueError('Generated checkpoint/layout mismatch')
        if (type(self.cfg['batch_size']) is not int or self.cfg['batch_size']<1
                or (not self.cfg['synthetic'] and self.cfg['source'].get('variant')!='baseline-v1')):
            raise ValueError('Invalid generated source/batch size')
        self.attack=json.loads((self.run/'attack.json').read_text())
        params=self.cfg['attack']
        square=params['name']=='square'
        if square:
            if self.cfg.get('cohort_type')!=COHORT or subset.get('cohort_type')!=COHORT or self.cfg.get('tf32') is not False or self.cfg.get('reproduction') is not True:
                raise ValueError('Square reproduction metadata mismatch')
            if not isinstance(self.cfg.get('data_config'),dict) or tuple(self.cfg['data_config'].get('input_size',[]))!=(3,224,224):
                raise ValueError('Square RGB geometry metadata missing')
            expected=SquareConfig(params['epsilon'],params['max_queries'],params['p_init'],params['seed']).parameters()
            if not self.cfg['synthetic'] and (expected!=SquareConfig(4/255,1500,.05,42).parameters() or self.cfg['batch_size']!=8 or subset['size']!=256):
                raise ValueError('Square research protocol mismatch')
        else:
            expected=AttackConfig(params['name'],params['epsilon'],params['steps'],params['seed']).parameters()
        if any(params.get(k)!=v for k,v in expected.items()) or params['checkpoint_sha256']!=checkpoint_sha:
            raise ValueError('Invalid generated attack configuration')
        if {k:v for k,v in self.attack.items() if k!='verification'}!=params:raise ValueError('Attack metadata mismatch')
        index=json.loads((self.run/'shards.json').read_text())
        self.shards=index['shards'];self.cache=None;self.cache_index=None
        if (index['layout']!=LAYOUT or index['samples']!=subset['size']
                or len(self.shards)!=(subset['size']+self.cfg['batch_size']-1)//self.cfg['batch_size']):
            raise ValueError('Incomplete shard coverage')
        names=[f'tensors/batch-{i:07d}.pt' for i in range(len(self.shards))]
        if [s['path'] for s in self.shards]!=names or sorted(k for k in self.manifest if k.startswith('tensors/'))!=names or sorted(p.relative_to(self.run).as_posix() for p in (self.run/'tensors').iterdir())!=names:
            raise ValueError('Missing, duplicate or extra tensor shards')
        offset=0;norms=[];self.square_queries=[]
        for i,s in enumerate(self.shards):
            if s['offset']!=offset or s['count']!=min(self.cfg['batch_size'],subset['size']-offset) or s['count']<=0:
                raise ValueError('Overlapping or reordered shards')
            ids=[o['sample_id'] for o in subset['objects'][offset:offset+s['count']]]
            if s['sample_ids']!=ids:raise ValueError('Shard sample identities mismatch')
            pair=self._load(i)
            if not isinstance(pair,dict) or not {'offset','sample_ids','sample_seeds','clean','fixed'}<=pair.keys():
                raise ValueError('Missing shard tensor/identity fields')
            if pair['offset']!=offset or pair['sample_ids']!=ids or pair['sample_seeds']!=[sample_seed(params['seed'],v) for v in ids]:
                raise ValueError('Tensor identities/seeds differ')
            for key in ('clean','fixed'):
                validate_rgb(pair[key])
                if pair[key].shape!=(s['count'],3,224,224):raise ValueError('Invalid shard tensor shape')
            derived=validate_attack(pair,params,checkpoint_sha)
            if square:
                validate_square_records(pair.get('square_queries',[]),subset['objects'][offset:offset+s['count']],params,derived['verification']['linf_per_example'],pair['clean'],pair['fixed'])
                self.square_queries.extend(pair['square_queries'])
            norms.extend(derived['verification']['linf_per_example']);offset+=s['count']
        if offset!=subset['size'] or self.attack['verification']!={'status':'verified_linf_constraints','algorithm_authenticated':False,'tolerance':1e-6,'linf_per_example':norms}:
            raise ValueError('Perturbation verification/coverage mismatch')
        perf=json.loads((self.run/'performance.json').read_text())
        if perf['classifier_state_before']!=perf['classifier_state_after'] or perf['gradients_unchanged'] is not True:raise ValueError('Classifier integrity mismatch')
        self.size=offset

    def _load(self,i):
        path=self.run/self.shards[i]['path']
        if file_digest(path)!=self.manifest[self.shards[i]['path']]:raise ValueError('Tensor shard checksum mismatch')
        return torch.load(path,map_location='cpu',weights_only=True)

    def batch(self,start,count):
        if start<0 or count<1 or start+count>self.size:raise ValueError('Invalid tensor batch slice')
        result={'clean':[],'fixed':[]}
        end=start+count
        for i,s in enumerate(self.shards):
            lo=max(start,s['offset']);hi=min(end,s['offset']+s['count'])
            if lo>=hi:continue
            if self.cache_index!=i:self.cache=self._load(i);self.cache_index=i
            else:
                if file_digest(self.run/s['path'])!=self.manifest[s['path']]:raise ValueError('Cached tensor shard changed')
            for key in result:result[key].append(self.cache[key][lo-s['offset']:hi-s['offset']])
        return {key:torch.cat(values) for key,values in result.items()}


def validate_staged_bundle(run,subset,checkpoint_sha):
    """Use the reader's SAME semantic checks while status is still running."""
    run=Path(run)
    if (run/'run_manifest.json').exists() or json.loads((run/'status.json').read_text())['state']!='running':
        raise ValueError('Finalization requires an unpublished running bundle')
    cfg=json.loads((run/'config.json').read_text())
    if cfg['schema']!=SCHEMA or cfg['kind']!='generated-examples':raise ValueError('Invalid staged bundle metadata')
    files={p.relative_to(run).as_posix():file_digest(p) for p in sorted(run.rglob('*')) if p.is_file()}
    if not (REQUIRED['generated-examples'] | {'config.json','status.json'}) <= files.keys():
        raise ValueError('Missing staged bundle metadata')
    validator=ShardedExamples.__new__(ShardedExamples)
    validator._validate(run,subset,checkpoint_sha,cfg,files)
    return files
