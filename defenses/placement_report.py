"""Paired image-cluster placement comparisons; seeds are fixed repetitions."""
import itertools
import json
from pathlib import Path
import numpy as np
from attacks.patch_io import write_csv
from attacks.adversarial_patch import MODELS, AREAS
from defenses.patch_metrics import cluster_weights, interval
from defenses.patch_report import point_metrics
from defenses.transfer_metrics import summarize, per_class, bootstrap_values
from defenses.placement_inputs import DEFENSES, SEEDS
from training.checkpoint import write_json, atomic_save

METRICS=('baseline_asr','shared_defended_asr','shared_asr_delta','common_defended_asr','common_asr_delta','attack_recovery','new_failure_rate','conditional_defended_asr','recovery_numerator','new_induced_failures',
    *[f'{p}_{m}' for p in ('baseline_clean','baseline_fixed','defended_clean','defended_fixed') for m in ('accuracy','macro_f1')])

def flat(rows):
    m=point_metrics(summarize(rows))
    return {k:m[k] for k in METRICS}

def analysis(cells,repeats=2000):
    by={tuple(c['key']):c['rows'] for c in cells}
    clusters,weights=cluster_weights([r['image'] for r in cells[0]['rows']],repeats,42)
    points={k:flat(v) for k,v in by.items()};draws={k:bootstrap_values(v,clusters,weights) for k,v in by.items()}
    scenarios=list(itertools.product(MODELS,MODELS,AREAS));groups={'overall':scenarios,
        'diagonal':[k for k in scenarios if k[0]==k[1]],'off_diagonal':[k for k in scenarios if k[0]!=k[1]]}
    groups.update({f'area:{a}':[k for k in scenarios if k[2]==a] for a in AREAS})
    aggregates=[];contrasts=[];ranges=[];signs=[]
    for group,members in groups.items():
        for d in DEFENSES:
            vals={};boots={}
            for seed in SEEDS:
                vals[seed]={m:(sum(points[(*k,d,seed)][m] for k in members)/len(members)
                    if all(points[(*k,d,seed)][m] is not None for k in members) else None) for m in METRICS}
                boots[seed]={m:np.mean([draws[(*k,d,seed)][m] for k in members],axis=0) for m in METRICS}
                for m in METRICS:
                    aggregates.append(dict(group=group,defense=d,seed=seed,metric=m,value=vals[seed][m],
                        scenario_count=len(members),weight=1/len(members),**interval(boots[seed][m])))
            for m in METRICS:
                vv=[vals[s][m] for s in SEEDS];valid=all(v is not None for v in vv)
                ranges.append(dict(group=group,defense=d,metric=m,mean=sum(vv)/3 if valid else None,
                    minimum=min(vv) if valid else None,maximum=max(vv) if valid else None,range=max(vv)-min(vv) if valid else None))
            for seed in (43,44):
                for m in ('shared_defended_asr','shared_asr_delta'):
                    a,b=vals[seed][m],vals[42][m]
                    contrasts.append(dict(group=group,defense=d,contrast=f'{seed}-42',metric=m,
                        value=a-b if a is not None and b is not None else None,**interval(boots[seed][m]-boots[42][m])))
    for d in DEFENSES:
        vv=[[points[(*k,d,s)]['shared_asr_delta'] for s in SEEDS] for k in scenarios]
        signs.append(dict(defense=d,total=48,defined=sum(all(v is not None for v in r) for r in vv),
            negative=sum(all(v is not None and v<0 for v in r) for r in vv),
            positive=sum(all(v is not None and v>0 for v in r) for r in vv),zero=sum(all(v==0 for v in r) for r in vv)))
    scenario_ranges=[]
    for k in scenarios:
        for d in DEFENSES:
            for m in METRICS:
                vv=[points[(*k,d,s)][m] for s in SEEDS];valid=all(v is not None for v in vv)
                scenario_ranges.append(dict(source=k[0],target=k[1],area=k[2],defense=d,metric=m,
                    mean=sum(vv)/3 if valid else None,minimum=min(vv) if valid else None,
                    maximum=max(vv) if valid else None,range=max(vv)-min(vv) if valid else None))
    return dict(aggregates=aggregates,seed_contrasts=contrasts,seed_ranges=ranges,sign_stability=signs,scenario_ranges=scenario_ranges,
        bootstrap={'unit':'source image','repeats':repeats,'seed':42,'paired_across_all_conditions':True,
                   'interpretation':'three FIXED placements; no random-placement population inference'})

def tables(cells):
    summaries=[];classes=[];predictions=[]
    for c in cells:
        s,t,a,d,seed=c['key'];info=dict(source=s,target=t,area=a,defense=d,seed=seed,origin='historical_seed42' if seed==42 else 'new_placement')
        summaries.append({**info,**point_metrics(summarize(c['rows']))})
        classes.extend({**info,**r} for r in per_class(c['rows']))
        predictions.extend({**info,**r,'box':json.dumps(r['box'])} for r in c['rows'])
    return {'summary.csv':summaries,'per_class.csv':classes,'predictions.csv':predictions}

def csv_table(path,rows):write_csv(path,rows,list(rows[0]))

def build_report(root,cells,repeats=2000):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    for name,rows in tables(cells).items():csv_table(root/name,rows)
    result=analysis(cells,repeats);write_json(root/'analysis.json',result)
    for name,rows in result.items():
        if isinstance(rows,list):csv_table(root/f'{name}.csv',rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=[]
    def save(fig,name):
        for ext in ('png','pdf'):
            filename=f'{name}.{ext}';atomic_save(root/filename,lambda p:fig.savefig(p,format=ext,dpi=300,bbox_inches='tight'));plots.append(filename)
        plt.close(fig)
    for metric,name in (('shared_asr_delta','delta_by_transfer'),('shared_defended_asr','asr_by_area')):
        fig,ax=plt.subplots(figsize=(8,4))
        groups=('diagonal','off_diagonal','overall') if metric=='shared_asr_delta' else tuple(f'area:{a}' for a in AREAS)
        for group in groups:
            for d in DEFENSES:
                rows=[r for r in result['aggregates'] if r['group']==group and r['defense']==d and r['metric']==metric]
                ax.plot(SEEDS,[r['value'] if r['value'] is not None else np.nan for r in rows],marker='o',label=f'{group}, d{d}')
        ax.set(xlabel='Fixed placement seed',ylabel=metric+' (proportion)',xticks=SEEDS);ax.legend(fontsize=6);save(fig,name)
    fig,ax=plt.subplots(figsize=(7,4))
    for seed in SEEDS:
        for d in DEFENSES:
            a=next(r['value'] for r in result['aggregates'] if r['group']=='overall' and r['seed']==seed and r['defense']==d and r['metric']=='attack_recovery')
            b=next(r['value'] for r in result['aggregates'] if r['group']=='overall' and r['seed']==seed and r['defense']==d and r['metric']=='new_failure_rate')
            if a is not None and b is not None:ax.scatter(b,a,label=f'seed{seed},d{d}')
    ax.set(xlabel='New failure rate (eligible patched-correct cohort)',ylabel='Recovery (baseline-success cohort)');
    if ax.collections:ax.legend(fontsize=6)
    save(fig,'recovery_induced')
    for area in AREAS:
        for d in DEFENSES:
            fig,axes=plt.subplots(1,2,figsize=(9,4))
            rows=[r for r in result['scenario_ranges'] if r['area']==area and r['defense']==d and r['metric']=='shared_asr_delta']
            for ax,field in zip(axes,('mean','range')):
                values=np.array([[next(r[field] for r in rows if r['source']==s and r['target']==t) for t in MODELS] for s in MODELS],dtype=float)
                im=ax.imshow(values,cmap='coolwarm');fig.colorbar(im,ax=ax);ax.set(xticks=range(4),yticks=range(4),xticklabels=MODELS,yticklabels=MODELS,title=f'{field} delta ASR (proportion)');ax.tick_params(axis='x',rotation=90)
            save(fig,f'heatmap_{area}_{d}')
    write_json(root/'plots.json',plots)
    (root/'README.md').write_text('Fixed seeds42/43/44; not independent samples. Equal scenario weights; paired source-image bootstrap2000/seed42 in research. Null rates remain undefined. Raw proportions. Negative delta means attack reduction. Common-correct cohorts may vary across defenses. Historical timings are not fabricated or pooled with new timings.\n')
    verify_report(root,cells,repeats)

def verify_report(root,cells,repeats):
    root=Path(root)
    computed=analysis(cells,repeats)
    if json.loads((root/'analysis.json').read_text())!=computed:raise ValueError('Placement statistics differ')
    import csv
    all_tables=tables(cells)
    all_tables.update({f'{name}.csv':rows for name,rows in computed.items() if isinstance(rows,list)})
    for name,rows in all_tables.items():
        with (root/name).open(newline='') as f:actual=list(csv.DictReader(f))
        if actual!=[{k:'' if v is None else str(v) for k,v in r.items()} for r in rows]:raise ValueError('Placement report table differs')

    plots=json.loads((root/'plots.json').read_text())
    expected=[f'{name}.{ext}' for name in ('delta_by_transfer','asr_by_area','recovery_induced',*[f'heatmap_{a}_{d}' for a in AREAS for d in DEFENSES]) for ext in ('png','pdf')]
    if plots!=expected:raise ValueError('Plot inventory differs')
    for name in plots:
        if not (root/name).read_bytes().startswith(b'%PDF' if name.endswith('.pdf') else b'\x89PNG\r\n\x1a\n'):raise ValueError('Invalid figure')


def publish_report(session,cells,repeats):
    """Keep failed attempts; only atomically publish a fully verified report."""
    import os
    import uuid
    session=Path(session);report=session/'report';attempts=session/'report-attempts'
    if report.exists():
        try:
            verify_report(report,cells,repeats)
            return report
        except (ValueError,OSError,KeyError,TypeError):
            attempts.mkdir(exist_ok=True)
            os.replace(report,attempts/('legacy-'+uuid.uuid4().hex))
    attempts.mkdir(exist_ok=True)
    attempt=attempts/uuid.uuid4().hex
    build_report(attempt,cells,repeats)
    verify_report(attempt,cells,repeats)
    os.replace(attempt,report)
    return report
