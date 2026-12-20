"""Read-only summaries; repetitions remain distinct; no batch pseudoreplication."""
import json
from pathlib import Path
import numpy as np
from attacks.patch_io import write_csv
from training.checkpoint import write_json
from computational_efficiency import storage


def method_series(model, rows, metric):
    from computational_efficiency.protocol import methods
    from defenses.preprocessing import GRID

    labels, values = [], []
    for method in methods(model):
        if method['diagnostic']:
            continue
        index = method['defense']
        if index is None:
            label = method['group']
        else:
            d = GRID[index]
            label = {'gaussian': f'Gaussian k={d.kernel_size} σ={d.sigma}',
                     'median': f'Median k={d.kernel_size}', 'jpeg': f'JPEG Q{d.quality}',
                     'bitdepth': f'Bit depth {d.bits}'}[d.name]
        labels.append(label)
        values.append([r[metric] for r in sorted(rows,key=lambda r:r['repetition'])
                       if r['group']==method['group'] and r['defense']==index])
    return labels, values


def relative(method,baseline):
    m=method['summary']['combined']['mean_ms'];b=baseline['summary']['combined']['mean_ms']
    return {'latency_overhead':m/b-1,'throughput_change':method['throughput']/baseline['throughput']-1,
            'fps_relative':60*b/m}

def pareto(points):
    """Maximize clean accuracy and robustness; minimize measured FP32 latency."""
    return [not any(q['clean_accuracy']>=p['clean_accuracy'] and q['robustness']>=p['robustness'] and q['latency_ms']<=p['latency_ms']
            and (q['clean_accuracy']>p['clean_accuracy'] or q['robustness']>p['robustness'] or q['latency_ms']<p['latency_ms']) for q in points) for p in points]

def build(run,output):
    run=Path(run);protocol=storage.verify_run(run)
    status=json.loads((run/'completed.json').read_text())
    if status['mode']!='benchmark':raise ValueError('Research reports require completed benchmark, not smoke/pilot')
    rows=[json.loads((p/'block.json').read_text()) for p in (run/'blocks').iterdir()]
    main=[r for r in rows if r['position']=='main'];flat=[];raw=[]
    baseline={(r['model'],r['precision'],r['batch_size'],r['repetition']):r for r in main if r['group']=='baseline-v1' and r['defense'] is None}
    for r in main:
        f={k:r[k] for k in ('model','group','defense','precision','batch_size','repetition','diagnostic','checkpoint_sha256','parameters','checkpoint_bytes','clean_accuracy','fp32_agreement','historical_parity','throughput')}
        f['timing_clean_accuracy']=f.pop('clean_accuracy')
        f.update(r['summary']['combined']);f.update(relative(r,baseline[(r['model'],r['precision'],r['batch_size'],r['repetition'])]))
        for k in ('allocated','reserved'):f['peak_'+k]=r['memory_peak'][k];f['increment_'+k]=r['memory_increment'][k]
        for k in ('defense','classifier','combined'):f[k+'_mean_ms']=r['summary'][k]['mean_ms']
        flat.append(f)
        for phase,values in r['raw_ms'].items():
            raw.extend({**{k:f[k] for k in ('model','group','defense','precision','batch_size','repetition')},'phase':phase,'batch_index':i,'ms':v} for i,v in enumerate(values))
    p=storage.new(output,'reports')
    descriptor=protocol['descriptor']
    write_json(p/'config.json', {
        'source':str(run), 'protocol_sha256':protocol['sha256'],
        'timing_samples':descriptor['samples'],
        'timing_cohort_sha256':descriptor.get('timing_cohort',{}).get('sha256',descriptor.get('cohort_sha256')),
        'quality_cohort_sha256':descriptor.get('cohort_sha256'),
        'quality_samples':len(descriptor.get('objects',[])),
    })
    write_csv(p/'summary.csv',flat,list(flat[0]));write_csv(p/'batches.csv',raw,list(raw[0]));write_json(p/'summary.json',flat)
    write_json(p/'controls.json',[r for r in rows if r['position']!='main'])
    # Native verified Stage7 metrics are embedded in protocol by the read-only
    # preflight importer; missing filter/Stage6 threats stay absent, never inferred.
    points=[]
    for f in flat:
        if f['precision']!='fp32' or f['defense'] is not None:continue
        history=protocol['descriptor']['catalogue'][f['model']][f['group']].get('historical_metrics',{})
        for threat,m in history.items():
            points.append({**f,'threat':threat,'clean_accuracy':m['clean']['accuracy'],'robustness':m['adversarial']['accuracy'],'latency_ms':f['mean_ms'],'robustness_source':'Stage7 verified FP32 checkpoint-specific metrics'})
    for f in flat:
        if f['precision']!='fp32' or f['group']!='baseline-v1':continue
        index=0 if f['defense'] is None else f['defense']
        patch=protocol['descriptor']['catalogue'][f['model']]['baseline-v1'].get('patch_metrics',{}).get(str(index))
        if patch:
            cfg=patch['config'];m=patch['metrics']
            threat='fixed_patch|area='+str(cfg['area_fraction'])+'|source='+cfg['target_model']+'|patch='+cfg['patch_sha256']+'|placement_seed=historical|ASR=fixed_baseline_clean_correct'
            points.append({**f,'threat':threat,'clean_accuracy':m['defended_clean']['accuracy'],'robustness':m['defended_fixed']['accuracy'],'latency_ms':f['mean_ms'],'robustness_source':patch['manifest_sha256']})
    write_json(p/'pareto_points.json',points)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'savefig.dpi':300})
    for batch in (1,4):
        for metric in ('mean_ms','throughput','latency_overhead','fps_relative','peak_allocated','increment_allocated','defense_mean_ms','classifier_mean_ms'):
            fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
            for ax,a in zip(axes.flat,protocol['descriptor']['catalogue']):
                for precision,shift in [('fp32',-.12),('fp16',.12)]:
                    series=[r for r in flat if r['model']==a and r['batch_size']==batch and r['precision']==precision and not r['diagnostic']]
                    labels, values = method_series(a, series, metric)
                    means = [np.mean(v) if v else np.nan for v in values]
                    spread = [np.std(v,ddof=1) if len(v)>1 else np.nan for v in values]
                    ax.errorbar(np.arange(len(labels))+shift,means,yerr=spread,fmt='o',label=precision,capsize=2)
                    ax.set_xticks(np.arange(len(labels)),labels,rotation=90)
                ax.set_title(a);ax.set_ylabel(metric+' (repetition mean ± SD, n=3)');ax.legend()
            fig.suptitle(f'batch {batch}; FPS_relative is normalized model-only, not UAV stream FPS')
            for suffix in ('png','pdf'):fig.savefig(p/f'{metric}-batch{batch}.{suffix}')
            plt.close(fig)
        for threat in sorted({v['threat'] for v in points}):
            q=[v for v in points if v['batch_size']==batch and v['threat']==threat]
            # Aggregate repetitions before Pareto; same threat only.
            groups={}
            for v in q:groups.setdefault((v['model'],v['group'],v['defense']),[]).append(v)
            aggregated=[{'model':k[0],'group':k[1],'defense':k[2],**{field:float(np.mean([v[field] for v in vs])) for field in ('latency_ms','clean_accuracy','robustness')}} for k,vs in groups.items()]
            front=pareto(aggregated);fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
            for v,on in zip(aggregated,front):
                ax.scatter(v['latency_ms'],v['robustness'],c=[v['clean_accuracy']],vmin=0,vmax=1,cmap='viridis',marker='*' if on else 'o')
                ax.annotate(v['model']+'/'+v['group']+'/GRID'+str(v['defense']),(v['latency_ms'],v['robustness']),fontsize=6)
            ax.set(xlabel='FP32 ms/batch',ylabel='Adversarial accuracy (proportion)',title=threat+'; color=clean accuracy; *=3-objective Pareto')
            name=__import__('hashlib').sha256(threat.encode()).hexdigest()[:10]
            for suffix in ('png','pdf'):fig.savefig(p/f'pareto-{name}-batch{batch}.{suffix}')
            plt.close(fig)
    write_json(p/'limitations.json',{'timing':'Do not infer equivalence or use adjacent batches as independent replicates. Three repetitions are retained.',
        'historical':'FP32 only. No FP16 robustness claim. Native Stage7 threats kept separate; unavailable Stage5/6 metrics remain missing.',
        'fps':'60*baseline_latency/method_latency: normalized model-only estimate, not UAV stream FPS',
        'breakdown':'Separate measured passes, never their sum as combined latency.'})
    storage.seal(p);return p
