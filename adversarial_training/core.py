"""Per-object RNG and strict PGD/outer optimizer separation."""
import random
import time
import torch
import torch.nn.functional as F
from attacks.core import generate,AttackConfig,check_bounds
from attacks.data import canonical_hash
from attacks.core import evaluation_mode
from training.run import seed_everything


def sample_seed(seed,epoch,sample_id,kind='training-pgd'):
    return int(canonical_hash([kind,seed,epoch,sample_id])[:15],16)

def augment(rgb,ids,epoch,seed=42):
    return torch.stack([x.flip(-1) if random.Random(sample_seed(seed,epoch,s,'flip')).random()<.5 else x for x,s in zip(rgb,ids)])

def epoch_order(size,epoch,seed=42):
    order=list(range(size));random.Random(seed+epoch).shuffle(order);return order

def adversaries(model,rgb,y,steps,epsilon,seeds):
    parameters=list(model.parameters());versions=[p._version for p in parameters]
    gradients=[None if p.grad is None else p.grad.detach().clone() for p in parameters]
    buffers={name:b.detach().clone() for name,b in model.named_buffers()}
    flags=[m.training for m in model.modules()]
    adv=generate(model,rgb.float(),y,AttackConfig('pgd',epsilon,steps),sample_seeds=seeds).detach()
    if flags!=[m.training for m in model.modules()] or [id(p) for p in parameters]!=[id(p) for p in model.parameters()] or versions!=[p._version for p in parameters]:raise ValueError('Inner PGD modified model/flags')
    current_buffers=dict(model.named_buffers())
    if current_buffers.keys()!=buffers.keys() or any(not torch.equal(current_buffers[k],v) for k,v in buffers.items()):raise ValueError('Inner PGD modified buffers')
    for p,g in zip(parameters,gradients):
        if (p.grad is None)!=(g is None) or g is not None and not torch.equal(p.grad,g):raise ValueError('Inner PGD accumulated parameter gradients')
    check_bounds(rgb,adv,epsilon)
    return adv

def mixed_loss(logits,y,group):
    if group=='clean-ft-v1':return F.cross_entropy(logits,y)
    if group!='adversarial-ft-v1' or len(logits)!=2*len(y):raise ValueError('Mixed forward shape/group differs')
    clean,adv=logits.split(len(y));return .5*F.cross_entropy(clean,y)+.5*F.cross_entropy(adv,y)

def train_batch(model,rgb,y,ids,optimizer,scaler,config,epoch):
    model.train();optimizer.zero_grad(set_to_none=True)
    rgb=augment(rgb,ids,epoch,config.seed)
    if rgb.is_cuda:torch.cuda.synchronize(rgb.device)
    tick=time.perf_counter()
    if config.group=='adversarial-ft-v1':
        adv=adversaries(model,rgb,y,4,4/255,[sample_seed(config.seed,epoch,s) for s in ids]);inputs=torch.cat([rgb,adv])
    else:inputs=rgb
    if rgb.is_cuda:torch.cuda.synchronize(rgb.device)
    attack_seconds=time.perf_counter()-tick;tick=time.perf_counter()
    with torch.autocast(device_type=rgb.device.type,enabled=config.amp):
        logits=model(inputs);loss=mixed_loss(logits,y,config.group)
    if not torch.isfinite(loss):raise ValueError('Nonfinite outer loss')
    scaler.scale(loss).backward();before=scaler.get_scale();scaler.step(optimizer);scaler.update()
    if rgb.is_cuda:torch.cuda.synchronize(rgb.device)
    skipped=scaler.get_scale()<before
    n=len(y);clean_loss=float(F.cross_entropy(logits[:n].detach().float(),y))
    adv_loss=float(F.cross_entropy(logits[n:].detach().float(),y)) if config.group=='adversarial-ft-v1' else None
    return {'loss':float(loss.detach()),'clean_loss':clean_loss,'adversarial_loss':adv_loss,'samples':n,'optimizer_steps':int(not skipped),'amp_skipped_steps':int(skipped),
            'pgd_seconds':attack_seconds if config.group=='adversarial-ft-v1' else 0.,'outer_seconds':time.perf_counter()-tick}

def selection(metric,epoch):return (metric['robust_accuracy'],metric['clean_macro_f1'],-epoch)
