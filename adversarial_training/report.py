"""Paired source-image bootstrap across groups; fixed-cohort errors are not ASR."""
import json
from pathlib import Path
import numpy as np
from attacks.patch_io import write_csv
from attacks.adversarial_patch import MODELS
from defenses.patch_metrics import cluster_weights,interval
from adversarial_training.evaluation import metrics
from adversarial_training import storage
from training.checkpoint import write_json,atomic_save

GROUPS=('baseline-v1','clean-ft-v1','adversarial-ft-v1')
CONTRASTS=(('adversarial-ft-v1','baseline-v1'),('clean-ft-v1','baseline-v1'),('adversarial-ft-v1','clean-ft-v1'))

def weighted(rows,weights,clusters,baseline,joint):
    y=np.array([r['label'] for r in rows]);clean=np.array([r['clean_prediction'] for r in rows]);adv=np.array([r['prediction'] for r in rows]);bc=np.array([r['clean_prediction']==r['label'] for r in baseline]);cc=clean==y
    mapping={name:i for i,name in enumerate(clusters)};group=np.array([mapping[r['image']] for r in rows]);total=weights@np.bincount(group,minlength=len(clusters))
    def count(mask):return weights@np.bincount(group,weights=np.asarray(mask,dtype=float),minlength=len(clusters))
    def ratio(a,b):return np.divide(a,b,out=np.full(len(weights),np.nan),where=b!=0)
    def f1(pred):
        c=np.bincount(group*100+y*10+pred,minlength=len(clusters)*100).reshape(len(clusters),100)
        cm=(weights@c).reshape(-1,10,10);tp=cm.diagonal(axis1=1,axis2=2);den=cm.sum(1)+cm.sum(2)
        return np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den!=0).mean(1)
    return {'clean_accuracy':count(cc)/total,'adversarial_accuracy':count(adv==y)/total,'robust_accuracy':count(cc&(adv==y))/total,
        'joint_robust_accuracy':count(joint)/total,'clean_macro_f1':f1(clean),'adversarial_macro_f1':f1(adv),
        'asr':ratio(count(cc&(adv!=y)),count(cc)),'fixed_error_rate':ratio(count(bc&(adv!=y)),count(bc)),
        'common_asr':ratio(count(bc&cc&(adv!=y)),count(bc&cc))}

def statistics(evaluations,repeats=2000):
    first=next(iter(evaluations.values()))['result'];conditions=list(first['conditions']);ids=[r['sample_id'] for r in first['conditions'][conditions[0]]['rows']]
    images=[r['image'] for r in first['conditions'][conditions[0]]['rows']];clusters,weights=cluster_weights(images,repeats,42)
    points=[];contrasts=[];classrows=[];draws={};pointmap={}
    for model in MODELS:
        baseline=evaluations[(model,'baseline-v1')]['result']
        for group in GROUPS:
            record=evaluations[(model,group)];result=record['result']
            if list(result['conditions'])!=conditions:raise ValueError('Different evaluation attack grid')
            for key in conditions:
                rows=result['conditions'][key]['rows'];base=baseline['conditions'][key]['rows']
                if [r['sample_id'] for r in rows]!=ids or [r['image'] for r in rows]!=images:raise ValueError('Unpaired evaluation identities')
                m=metrics(rows,base);draw=weighted(rows,weights,clusters,base,np.array(result['joint_robust_correct']))
                # Point estimates evaluated with one copy of each original cluster.
                point=weighted(rows,np.ones((1,len(clusters))),clusters,base,np.array(result['joint_robust_correct']))
                pp={name:None if not np.isfinite(value[0]) else float(value[0]) for name,value in point.items()}
                draws[(model,group,key)]=draw;pointmap[(model,group,key)]=pp
                points.append({'model':model,'group':group,'condition':key,'checkpoint_sha256':record['identity']['checkpoint_sha256'],
                    'metrics':m,'point':pp,'ci':{name:interval(v) for name,v in draw.items()},'evaluation_seconds':result['seconds']})
                for kind in ('clean','adversarial'):
                    classrows.extend({'model':model,'group':group,'condition':key,'kind':kind,**r} for r in m[kind]['per_class'])
        for a,b in CONTRASTS:
            for key in conditions:
                # Recompute BOTH own ASRs on their pair's SAME common-clean cohort.
                ra=evaluations[(model,a)]['result']['conditions'][key]['rows'];rb=evaluations[(model,b)]['result']['conditions'][key]['rows']
                da=weighted(ra,weights,clusters,rb,np.array(evaluations[(model,a)]['result']['joint_robust_correct']))
                db=weighted(rb,weights,clusters,ra,np.array(evaluations[(model,b)]['result']['joint_robust_correct']))
                pa=weighted(ra,np.ones((1,len(clusters))),clusters,rb,np.ones(len(ra),dtype=bool))
                pb=weighted(rb,np.ones((1,len(clusters))),clusters,ra,np.ones(len(rb),dtype=bool))
                common=np.array([x['clean_prediction']==x['label'] and y['clean_prediction']==y['label'] for x,y in zip(ra,rb)])
                common_n=int(common.sum());common_a=int(sum(bool(c) and r['prediction']!=r['label'] for c,r in zip(common,ra)));common_b=int(sum(bool(c) and r['prediction']!=r['label'] for c,r in zip(common,rb)))
                for metric in draws[(model,a,key)]:
                    delta=(da['common_asr']-db['common_asr']) if metric=='common_asr' else draws[(model,a,key)][metric]-draws[(model,b,key)][metric]
                    point=(pa['common_asr'][0]-pb['common_asr'][0]) if metric=='common_asr' else (pointmap[(model,a,key)][metric]-pointmap[(model,b,key)][metric] if pointmap[(model,a,key)][metric] is not None and pointmap[(model,b,key)][metric] is not None else np.nan)
                    contrasts.append({'model':model,'contrast':a+' - '+b,'condition':key,'metric':metric,'difference':float(point) if np.isfinite(point) else None,'common_denominator':common_n if metric=='common_asr' else None,'common_a_failures':common_a if metric=='common_asr' else None,'common_b_failures':common_b if metric=='common_asr' else None,**interval(delta)})
    return {'points':points,'contrasts':contrasts,'per_class':classrows,'bootstrap':{'repeats':repeats,'seed':42,'unit':'source image','paired':True}}

def build(paths,output,repeats=2000,*,synthetic=False):
    evaluations={}
    for path in paths:
        cfg=storage.verify(path);identity=cfg['identity']
        if cfg.get('square'):raise ValueError('Optional Square results are separate from main report')
        if not synthetic and (identity.get('synthetic') or identity.get('mode') not in ('research','baseline')):raise ValueError('Nonresearch evaluation refused')
        from attacks.data import canonical_hash
        from adversarial_training.cohorts import EVAL_SHA
        objects=json.loads((Path(path)/'cohort.json').read_text())
        if canonical_hash(objects)!=cfg['cohort_sha256'] or not synthetic and (cfg['cohort_sha256']!=EVAL_SHA or len(objects)!=1024):raise ValueError('Report cohort identity differs')
        key=(identity['model'],identity['group'])
        if key in evaluations:raise ValueError('Duplicate group/architecture evaluation')
        value=json.loads((Path(path)/'result.json').read_text())
        from adversarial_training.evaluation import conditions
        expected=[f'{n}:{e:.12g}:{steps}:{seed}' for n,e,steps,seed in conditions()]
        if list(value['conditions'])!=expected:raise ValueError('Incomplete evaluation attack grid')
        for entry in value['conditions'].values():
            rows=entry['rows']
            if [r['sample_id'] for r in rows]!=[o['sample_id'] for o in objects] or any(any(r[k]!=o[k] for k in o if k!='attack_seed') or ('attack_seed' in o and r.get('cohort_attack_seed')!=o['attack_seed']) for r,o in zip(rows,objects)) or entry['metrics']!=metrics(rows):raise ValueError('Evaluation identities/metrics differ')
        starts=[value['conditions'][k]['rows'] for k in expected if k.startswith('pgd:') and abs(float(k.split(':')[1])-4/255)<1e-10]
        joint=[r['clean_prediction']==r['label'] and all(s[i]['prediction']==r['label'] for s in starts) for i,r in enumerate(starts[0])]
        if joint!=value['joint_robust_correct'] or sum(joint)/len(joint)!=value['joint_robust_accuracy']:raise ValueError('Joint robust result differs')
        evaluations[key]={'identity':identity,'result':value}
    if set(evaluations)!={(m,g) for m in MODELS for g in GROUPS}:raise ValueError('Need exactly twelve model evaluations')
    if len({storage.verify(p)['cohort_sha256'] for p in paths})!=1:raise ValueError('Different frozen cohorts')
    plans=[v['identity'].get('research_plan_sha256') for (m,g),v in evaluations.items() if g!='baseline-v1']
    if not synthetic or any(v is not None for v in plans):
        if None in plans or len(set(plans))!=1:raise ValueError('Fine-tuning runs follow different research plans')
    for model in MODELS:
        origin=evaluations[(model,'baseline-v1')]['identity']['checkpoint_sha256']
        for group in GROUPS[1:]:
            if evaluations[(model,group)]['identity']['baseline_sha256']!=origin:raise ValueError('Fine-tuning groups started from another baseline')
    result=statistics(evaluations,repeats);p=storage.create(output,'reports',{'repeats':repeats,'synthetic':synthetic})
    write_json(p/'statistics.json',result)
    write_csv(p/'contrasts.csv',result['contrasts'],list(result['contrasts'][0]));write_csv(p/'per_class.csv',result['per_class'],list(result['per_class'][0]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for model in MODELS:
        pts=[r for r in result['points'] if r['model']==model]
        for kind in ('accuracy','epsilon','tradeoff','per_class','timing'):
            fig,ax=plt.subplots(figsize=(7,4))
            for group in GROUPS:
                values=[r for r in pts if r['group']==group]
                if kind=='accuracy':ax.plot(range(len(values)),[r['point']['robust_accuracy'] for r in values],label=group+' robust');ax.plot(range(len(values)),[r['point']['clean_accuracy'] for r in values],linestyle='--',label=group+' clean')
                elif kind=='epsilon':
                    values=[r for r in values if r['condition'].startswith('pgd:') and r['condition'].endswith(':42')]
                    x=[float(r['condition'].split(':')[1]) for r in values];ax.plot(x,[r['point']['asr'] for r in values],label=group+' ASR');ax.plot(x,[r['point']['adversarial_accuracy'] for r in values],linestyle='--',label=group+' adv accuracy')
                elif kind=='tradeoff':ax.scatter([r['point']['clean_accuracy'] for r in values],[r['point']['robust_accuracy'] for r in values],label=group)
                elif kind=='per_class':
                    r=next(r for r in values if r['condition'].startswith('pgd:') and r['condition'].endswith(':42') and abs(float(r['condition'].split(':')[1])-4/255)<1e-10)
                    baseline=next(b for b in pts if b['group']=='baseline-v1' and b['condition']==r['condition'])
                    ax.plot(range(10),[a['f1']-b['f1'] for a,b in zip(r['metrics']['adversarial']['per_class'],baseline['metrics']['adversarial']['per_class'])],label=group)
                else:
                    ax.bar(group+'/evaluation',values[0]['evaluation_seconds'])
                    seconds=evaluations[(model,group)]['identity'].get('training_seconds')
                    if seconds is not None:ax.bar(group+'/fine-tuning',seconds)
            ax.set(title=model+' '+kind,ylabel='seconds' if kind=='timing' else 'proportion / change',xlabel='epsilon' if kind=='epsilon' else 'condition / class / group');
            if kind!='timing':ax.legend(fontsize=6)
            for ext in ('png','pdf'):atomic_save(p/f'{model}_{kind}.{ext}',lambda q:fig.savefig(q,format=ext,dpi=300,bbox_inches='tight'))
            plt.close(fig)
    (p/'README.md').write_text('Empirical robustness only. All rates are proportions; macro-F1 includes10 classes. Own ASR uses each model clean-correct denominator; fixed baseline error includes preexisting clean errors and is not ASR. Pair common-ASR contrasts use the same common-clean intersection. Paired source-image bootstrap2000/seed42; unadjusted exploratory intervals. Conditional on these trained instances and training seed42, not causal architecture effects or unexamined threat models.\n')
    storage.seal(p);return p

def learning_report(run,output):
    generation=storage.current(run);history=json.loads((generation/'history.json').read_text());p=storage.create(output,'learning-reports',{'run':str(run),'generation_sha256':__import__('training.consistency',fromlist=['file_digest']).file_digest(generation/'manifest.json')})
    write_json(p/'history.json',history)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name in ('learning','time'):
        fig,ax=plt.subplots()
        for metric in (('robust_accuracy','clean_macro_f1') if name=='learning' else ('pgd_seconds','outer_seconds','epoch_seconds')):
            rows=history if name=='learning' else history[1:]
            ax.plot([r['epoch'] for r in rows],[r['development'][metric] if name=='learning' else r['training'][metric] for r in rows],label=metric)
        ax.legend();ax.set(xlabel='epoch',ylabel='proportion' if name=='learning' else 'seconds')
        for ext in ('png','pdf'):atomic_save(p/f'{name}.{ext}',lambda q:fig.savefig(q,format=ext,dpi=300,bbox_inches='tight'))
        plt.close(fig)
    storage.seal(p);return p
