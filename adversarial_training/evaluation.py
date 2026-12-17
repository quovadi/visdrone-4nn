"""Fresh checkpoint-specific FP32 attacks, never a fixed adversarial cache."""
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from attacks.core import generate,AttackConfig,evaluation_mode,check_bounds
from attacks.data import canonical_hash,dataset
from attacks.preprocessing import rgb_transform
from data.visdrone import CropRecord
from training.checkpoint import write_json
from attacks.patch_io import write_csv
from adversarial_training import storage


def records(objects):return [CropRecord(image=o['image'],box=tuple(o['box']),label=o['label'],line=o['line']) for o in objects]

def metrics(rows,baseline=None):
    y=np.array([r['label'] for r in rows]);clean=np.array([r['clean_prediction'] for r in rows]);adv=np.array([r['prediction'] for r in rows])
    def classify(pred):
        matrix=np.bincount(y*10+pred,minlength=100).reshape(10,10);tp=matrix.diagonal();support=matrix.sum(1);predicted=matrix.sum(0)
        f1=np.divide(2*tp,support+predicted,out=np.zeros(10),where=support+predicted!=0)
        return {'accuracy':float((pred==y).mean()),'macro_f1':float(f1.mean()),'confusion':matrix.tolist(),
            'per_class':[{'label':i,'precision':float(tp[i]/predicted[i]) if predicted[i] else None,'recall':float(tp[i]/support[i]) if support[i] else None,'f1':float(f1[i]),'support':int(support[i])} for i in range(10)]}
    correct=clean==y;fail=adv!=y;n=int(correct.sum());success=int((correct&fail).sum())
    result={'samples':len(rows),'clean':classify(clean),'adversarial':classify(adv),'robust_accuracy':float((correct&~fail).mean()),
        'asr_numerator':success,'asr_denominator':n,'asr':success/n if n else None,
        'clean_loss':float(np.mean([r['clean_loss'] for r in rows])) if all(r['clean_loss'] is not None for r in rows) else None,'adversarial_loss':float(np.mean([r['loss'] for r in rows])) if all(r['loss'] is not None for r in rows) else None}
    if baseline is not None:
        if [r['sample_id'] for r in baseline]!=[r['sample_id'] for r in rows] or [r['label'] for r in baseline]!=y.tolist():raise ValueError('Unpaired baseline')
        bc=np.array([r['clean_prediction'] for r in baseline])==y;common=bc&correct
        den=int(bc.sum());common_den=int(common.sum());num=int((bc&fail).sum())
        result.update(fixed_error_numerator=num,fixed_error_denominator=den,fixed_error_rate=num/den if den else None,
            common_asr_numerator=int((common&fail).sum()),common_asr_denominator=common_den,
            common_asr=float((common&fail).sum()/common_den) if common_den else None)
    return result

def conditions(development=False):
    if development:return [('pgd',4/255,10,42)]
    return [('clean',0.,1,42),('fgsm',4/255,1,42),*[('pgd',e/255,20,42) for e in (1,2,4,8)],('pgd',4/255,20,43),('pgd',4/255,20,44)]

def evaluate(model,objects,root,cfg,device,*,development=False,batch_size=4):
    from defenses.patch_evaluation import model_fingerprint
    before=model_fingerprint(model)
    data=dataset(root,records(objects),rgb_transform(cfg));results={};started=time.perf_counter()
    with evaluation_mode(model),torch.autocast(device_type=torch.device(device).type,enabled=False):
        for name,epsilon,steps,seed in conditions(development):
            key=f'{name}:{epsilon:.12g}:{steps}:{seed}';rows=[]
            for offset in range(0,len(data),batch_size):
                if offset%(batch_size*64)==0:print(f'EVALUATE {key} {offset}/{len(data)} elapsed={time.perf_counter()-started:.1f}s',flush=True)
                batch=[data[i] for i in range(offset,min(offset+batch_size,len(data)))];ids=objects[offset:offset+len(batch)]
                rgb=torch.stack([x for x,_ in batch]).to(device,dtype=torch.float32);y=torch.tensor([v for _,v in batch],device=device)
                with torch.no_grad():clean=model(rgb);closs=F.cross_entropy(clean,y,reduction='none')
                attack=AttackConfig('fgsm' if name=='clean' else name,epsilon,steps,seed)
                seeds=[int(canonical_hash([seed,o['sample_id']])[:15],16) for o in ids]
                adv=generate(model,rgb,y,attack,sample_seeds=seeds)
                norms=check_bounds(rgb,adv,epsilon)
                with torch.no_grad():logits=model(adv);loss=F.cross_entropy(logits,y,reduction='none')
                if logits.dtype!=torch.float32 or not torch.isfinite(logits).all():raise ValueError('Invalid FP32 evaluation')
                for i,o in enumerate(ids):rows.append({**o,'label':int(y[i]),'clean_prediction':int(clean[i].argmax()),'prediction':int(logits[i].argmax()),
                    'clean_loss':float(closs[i]),'loss':float(loss[i]),'linf':float(norms[i]),'cohort_attack_seed':o.get('attack_seed'),'attack_seed':seeds[i],'seed':seed,'attack':name,'epsilon':epsilon,'steps':steps,'alpha':epsilon/4 if name=='pgd' else epsilon})
            results[key]={'parameters':attack.parameters(),'rows':rows,'metrics':metrics(rows)}
    if before!=model_fingerprint(model):raise ValueError('Evaluation modified model state')
    clean_rows=[[r['clean_prediction'] for r in v['rows']] for v in results.values()]
    if any(v!=clean_rows[0] for v in clean_rows):raise ValueError('Clean predictions changed across conditions')
    if development:
        m=next(iter(results.values()))['metrics'];return {'robust_accuracy':m['robust_accuracy'],'clean_macro_f1':m['clean']['macro_f1'],'metrics':m}
    starts=[v['rows'] for v in results.values() if v['rows'][0]['attack']=='pgd' and v['rows'][0]['epsilon']==4/255]
    joint=np.array([r['clean_prediction']==r['label'] for r in starts[0]])
    for rows in starts:joint &= np.array([r['prediction']==r['label'] for r in rows])
    return {'conditions':results,'joint_epsilon':4/255,'joint_starts':[42,43,44],'joint_robust_accuracy':float(joint.mean()),'joint_robust_correct':joint.tolist(),'seconds':time.perf_counter()-started}

def save_evaluation(output,result,identity,cohort_sha,*,square=False,objects=None):
    p=storage.create(output,'evaluations',{'identity':identity,'cohort_sha256':cohort_sha,'square':square})
    if objects is not None:
        if canonical_hash(objects)!=cohort_sha:raise ValueError('Evaluation cohort hash differs')
        write_json(p/'cohort.json',objects)
    write_json(p/'result.json',result)
    rows=[{**r,'condition':key,'model':identity['model'],'group':identity['group'],'checkpoint_sha256':identity['checkpoint_sha256'],
        'box':json.dumps(r['box'])} for key,value in result['conditions'].items() for r in value['rows']]
    write_csv(p/'predictions.csv',rows,list(rows[0]));storage.seal(p);return p
