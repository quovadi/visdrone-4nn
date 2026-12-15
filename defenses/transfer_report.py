"""Conditional, paired image-cluster analysis of the protected transfer matrix."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from attacks.adversarial_patch import MODELS, AREAS
from attacks.patch_io import write_csv
from defenses.patch_metrics import cluster_weights, interval, pareto
from defenses.patch_report import point_metrics, strict_mean
from defenses.transfer_metrics import per_class, bootstrap_values
from defenses.transfer_inputs import INDICES, scenario, plan, provenance_kind
from defenses.transfer_artifacts import create, seal, verify
from training.checkpoint import write_json, atomic_save


def groups():
    keys=[(s,t,a) for s in MODELS for t in MODELS for a in AREAS]
    result={f'scenario:{scenario((*k,0))}':[k] for k in keys}
    result.update({f'area:{a:.2f}':[k for k in keys if k[2]==a] for a in AREAS})
    result.update({f'source:{s}':[k for k in keys if k[0]==s] for s in MODELS})
    result.update({f'target:{t}':[k for k in keys if k[1]==t] for t in MODELS})
    result.update({f'pair:{s}|{t}':[k for k in keys if k[:2]==(s,t)] for s in MODELS for t in MODELS})
    result.update(diagonal=[k for k in keys if k[0]==k[1]],off_diagonal=[k for k in keys if k[0]!=k[1]],overall=keys)
    return result


CONTRAST_METRICS = ('shared_defended_asr','common_defended_asr','defended_fixed_accuracy','common_asr_delta')


def statistics(cells, repeats=2000, contrast_metrics=CONTRAST_METRICS):
    clusters,weights=cluster_weights([r['image'] for r in cells[0]['rows']],repeats,42)
    draws={};points={}
    for cell in cells:
        key=cell['key'];draws[key]=bootstrap_values(cell['rows'],clusters,weights)
        flat=point_metrics(cell['metrics']);points[key]={m:flat[m] for m in draws[key]}
    metrics=list(next(iter(draws.values())))
    estimates=[];contrasts=[];ranking=[];effects=[]
    def average(keys,index):
        return ({m:strict_mean([points[(*k,index)][m] for k in keys]) for m in metrics},
                {m:np.mean([draws[(*k,index)][m] for k in keys],axis=0) for m in metrics})
    for name,members in groups().items():
        aggregated={}
        for index in INDICES:
            point,samples=average(members,index);aggregated[index]=(point,samples)
            estimates.append({'group':name,'defense_index':index,'scenario_count':len(members),
                'weight_per_scenario':1/len(members),'point':point,'ci':{m:interval(v) for m,v in samples.items()}})
            if name in ('diagonal','off_diagonal','overall'):
                row={'group':name,'defense_index':index,**point,
                     'worst_shared_asr_delta':max(points[(*k,index)]['shared_asr_delta'] for k in members)
                         if all(points[(*k,index)]['shared_asr_delta'] is not None for k in members) else None}
                for m in ('shared_asr_delta','clean_accuracy_change','clean_macro_f1_change'):
                    ci=interval(samples[m]);row[m+'_low'],row[m+'_high']=ci['low'],ci['high']
                ranking.append(row)
        for a,b in itertools.combinations(INDICES,2):
            for metric in contrast_metrics:
                pa,pb=aggregated[a][0][metric],aggregated[b][0][metric]
                contrasts.append({'group':name,'defense_a':a,'defense_b':b,'metric':metric,
                    'difference_a_minus_b':pa-pb if pa is not None and pb is not None else None,
                    **interval(aggregated[a][1][metric]-aggregated[b][1][metric])})
    # Image-paired source/target marginals and interactions, conditional on trained instances.
    def effect(keys_coefficients,index):
        pp=[];vv=[]
        for members,coefficient in keys_coefficients:
            p,v=average(members,index)
            pp.append(None if p['shared_asr_delta'] is None else coefficient*p['shared_asr_delta'])
            vv.append(coefficient*v['shared_asr_delta'])
        return sum(pp) if all(p is not None for p in pp) else None,np.sum(vv,axis=0)
    for area in (*AREAS,'all'):
        keys=[k for k in groups()['overall'] if area=='all' or k[2]==area]
        src=lambda s:[k for k in keys if k[0]==s]
        tgt=lambda t:[k for k in keys if k[1]==t]
        pair=lambda s,t:[k for k in keys if k[:2]==(s,t)]
        terms=[]
        for s in MODELS:terms.append(('source_centered',s,'',[(src(s),1),(keys,-1)]))
        for t in MODELS:terms.append(('target_centered','',t,[(tgt(t),1),(keys,-1)]))
        for a,b in itertools.combinations(MODELS,2):
            terms.append(('source_pair',a+'-'+b,'',[(src(a),1),(src(b),-1)]))
            terms.append(('target_pair','',a+'-'+b,[(tgt(a),1),(tgt(b),-1)]))
        for s in MODELS:
            for t in MODELS:terms.append(('interaction_residual',s,t,[(pair(s,t),1),(src(s),-1),(tgt(t),-1),(keys,1)]))
        for s1,s2 in itertools.combinations(MODELS,2):
            for t1,t2 in itertools.combinations(MODELS,2):
                terms.append(('interaction_DID',s1+'-'+s2,t1+'-'+t2,
                    [(pair(s1,t1),1),(pair(s1,t2),-1),(pair(s2,t1),-1),(pair(s2,t2),1)]))
        for index in INDICES:
            for kind,s,t,terms_for_effect in terms:
                point,replicates=effect(terms_for_effect,index)
                effects.append({'area':area,'defense_index':index,'effect':kind,'source':s,'target':t,
                    'outcome':'shared_asr_delta','estimate':point,**interval(replicates)})
    for name in ('diagonal','off_diagonal','overall'):
        records=[r for r in ranking if r['group']==name]
        for row,frontier in zip(records,pareto(records)):row['pareto_frontier']=frontier
    ranking.sort(key=lambda r:(r['group'],r['shared_asr_delta'] is None,r['shared_asr_delta'] or 0,
                               -r['clean_accuracy_change'],-r['clean_macro_f1_change'],r['defense_index']))
    return ({'method':'paired source-image multinomial percentile cluster bootstrap','repeats':repeats,'seed':42,
        'confidence':.95,'clusters':clusters,'numpy_version':np.__version__,
        'weights_sha256':hashlib.sha256(weights.astype('<i8').tobytes()).hexdigest(),
        'aggregation':'equal constituent scenario weights; undefined constituents propagate, never nanmean',
        'estimates':estimates},contrasts,effects,ranking)


def tables(cells):
    summary=[];predictions=[];classes=[];reuse=[];costs=[]
    for cell in cells:
        s,t,a,d=cell['key'];ids={'source_model':s,'target_model':t,'area_fraction':a,'defense_index':d}
        kind=provenance_kind(cell['key'])
        summary.append({**ids,'provenance_kind':kind,**point_metrics(cell['metrics'])})
        predictions.extend({**ids,'provenance_kind':kind,**r,'box':json.dumps(r['box'])} for r in cell['rows'])
        classes.extend({**ids,**r} for r in per_class(cell['rows']))
        reuse.append({**ids,'provenance_kind':kind,'run_id':Path(cell['run']).name,
                      'manifest_sha256':cell['manifest_sha256'],
                      'original_manifest_sha256':cell['config']['original_manifest_sha256'],
                      'patch_sha256':cell['config']['patch_sha256'],
                      'source_checkpoint_sha256':cell['config']['source_checkpoint_sha256'],
                      'target_checkpoint_sha256':cell['config']['target_checkpoint_sha256']})
        timing=cell['timing'];new=timing['new_measurement'];historical=timing['historical_measurement']
        costs.append({**ids,'provenance_kind':kind,'new_patched_preprocess_seconds':new['preprocess_fixed_seconds'] if new else None,
            'new_patched_inference_seconds':new['inference_fixed_seconds'] if new else None,
            'new_patched_total_seconds_per_object':new['total_seconds_per_object'] if new else None,
            'historical_clean_plus_fixed_seconds_per_object':historical.get('total_seconds_per_object') if historical else None,
            'historical_original_wall_seconds':historical.get('original_runtime_seconds') if historical else None,
            'new_clean_seconds':None})
    return {'summary.csv':summary,'predictions.csv':predictions,'per_class.csv':classes,'reuse.csv':reuse,'costs.csv':costs}


def matrix_values(cells):
    output={}
    for area in AREAS:
        for index in INDICES:
            for metric in ('shared_defended_asr','shared_asr_delta','attack_recovery'):
                output[f'{area:.2f}|{index}|{metric}']=[[next(c['metrics'][metric] for c in cells if c['key']==(s,t,area,index))
                    for t in MODELS] for s in MODELS]
    return {'rows':'patch source','columns':'target classifier','models':list(MODELS),'units':'proportions','values':output}


def plots(run,cells,stats,ranking,costs,synthetic):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib
    inventory=[];prefix='SYNTHETIC · ' if synthetic else ''
    def save(fig,name):
        FigureCanvasAgg(fig)
        for extension in ('png','pdf'):
            path=Path(run)/f'{name}.{extension}'
            atomic_save(path,lambda p:fig.savefig(p,format=extension,dpi=300))
            inventory.append(path.name)
        fig.clear()
    matrices=matrix_values(cells)
    with matplotlib.rc_context({'font.size':8,'pdf.fonttype':42}):
        for area in AREAS:
            for index in INDICES:
                fig=Figure(figsize=(13,4.4),layout='constrained');axes=fig.subplots(1,3)
                fig.suptitle(prefix+f'Preprocessing index {index}, patch area {area:.0%}; raw proportions')
                for ax,metric in zip(axes,('shared_defended_asr','shared_asr_delta','attack_recovery')):
                    matrix=np.array([[np.nan if v is None else v for v in row] for row in matrices['values'][f'{area:.2f}|{index}|{metric}']])
                    im=ax.imshow(np.ma.masked_invalid(matrix),cmap='coolwarm' if metric=='shared_asr_delta' else 'viridis',
                                 vmin=-1 if metric=='shared_asr_delta' else 0,vmax=1)
                    ax.set_xticks(range(4),MODELS,rotation=35,ha='right');ax.set_yticks(range(4),MODELS)
                    ax.set(xlabel='Target classifier',ylabel='Patch source',title=metric)
                    for i in range(4):
                        for j in range(4):ax.text(j,i,'—' if np.isnan(matrix[i,j]) else f'{matrix[i,j]:.3f}',ha='center',va='center',color='red')
                    fig.colorbar(im,ax=ax,shrink=.7)
                save(fig,f'transfer_{area:.2f}_d{index}')
        for dimension in ('source','target'):
            fig=Figure(figsize=(8,4.5),layout='constrained');ax=fig.subplots()
            for index in INDICES:
                values=[next(e['point']['shared_asr_delta'] for e in stats['estimates'] if e['group']==f'{dimension}:{name}' and e['defense_index']==index) for name in MODELS]
                ax.plot(range(4),[np.nan if v is None else v for v in values],marker='o',label=f'd{index}')
            ax.set_xticks(range(4),MODELS,rotation=20);ax.set(ylabel='Shared ASR delta (proportion)',title=prefix+dimension+' marginals, equal scenario weights');ax.legend()
            save(fig,dimension+'_aggregates')
        fig=Figure(figsize=(8,4.5),layout='constrained');ax=fig.subplots()
        all_rank=[r for r in ranking if r['group']=='overall']
        for metric in ('clean_accuracy_change','clean_macro_f1_change'):
            ax.plot([r['defense_index'] for r in all_rank],[r[metric] for r in all_rank],marker='o',label=metric)
        ax.set(xlabel='Historical defense index',ylabel='Change (proportion)',title=prefix+'Clean quality');ax.legend();save(fig,'clean_quality')
        fig=Figure(figsize=(8,4.5),layout='constrained');ax=fig.subplots()
        for r in all_rank:
            if r['shared_asr_delta'] is not None:
                ax.scatter(r['clean_accuracy_change'],-r['shared_asr_delta'],marker='*' if r['pareto_frontier'] else 'o')
                ax.annotate(f'd{r["defense_index"]}',(r['clean_accuracy_change'],-r['shared_asr_delta']))
        ax.set(xlabel='Clean accuracy change (proportion)',ylabel='Shared ASR reduction (proportion)',
               title=prefix+'Pareto (*): reduction, clean accuracy AND clean macro-F1');save(fig,'pareto')
        fig=Figure(figsize=(10,4.5),layout='constrained');axes=fig.subplots(1,2)
        for ax,field,title in zip(axes,('new_patched_total_seconds_per_object','historical_clean_plus_fixed_seconds_per_object'),
                ('New patched-only + clean-cache reuse','Historical clean+patched screening')):
            values=[]
            for index in INDICES:
                samples=[r[field] for r in costs if r['defense_index']==index and r[field] is not None]
                values.append(float(np.mean(samples)) if samples else np.nan)
            ax.bar([str(i) for i in INDICES],values);ax.set(title=title,xlabel='Historical defense index',ylabel='seconds/object (different scopes)')
        fig.suptitle(prefix+'Recorded cost scopes are NOT directly comparable');save(fig,'costs')
    return inventory


def csv_write(path,rows):write_csv(path,rows,list(rows[0]))


def build_report(cells,output,protocol):
    run=create(output,'reports',{'protocol_sha256':protocol['sha256'],
        'cell_manifests':[c['manifest_sha256'] for c in cells], 'repeats':protocol['descriptor']['bootstrap']['repeats'],
        'contrast_metrics':list(CONTRAST_METRICS)})
    tab=tables(cells)
    for name,rows in tab.items():csv_write(run/name,rows)
    stats,contrasts,effects,ranking=statistics(cells,protocol['descriptor']['bootstrap']['repeats'])
    write_json(run/'bootstrap.json',stats)
    csv_write(run/'contrasts.csv',contrasts);csv_write(run/'architecture_effects.csv',effects);csv_write(run/'ranking.csv',ranking)
    aggregates=[{'group':r['group'],'defense_index':r['defense_index'],'scenario_count':r['scenario_count'],
                 'weight_per_scenario':r['weight_per_scenario'],**r['point']} for r in stats['estimates']]
    csv_write(run/'aggregates.csv',aggregates);write_json(run/'matrices.json',matrix_values(cells))
    inventory=plots(run,cells,stats,ranking,tab['costs.csv'],protocol['descriptor']['synthetic'])
    write_json(run/'plot_inventory.json',inventory)
    (run/'README.md').write_text(
        'Protected universal patch transfer: non-adaptive classification of fixed VisDrone object crops.\n\n'
        '240 cells:48 historical Identity,48 historical diagonal defenses,144 new off-diagonal defenses.\n'
        'Raw metrics are proportions; no implicit percent or percentage-point conversion.\n'
        'Primary shared ASR denominator=baseline clean-correct; delta=defended-minus-baseline.\n'
        'Common-correct cohort=baseline AND defended clean-correct, reported separately.\n'
        'Common-correct cohorts can vary between defenses. Direct common-defended-ASR differences do NOT establish fixed-population superiority.\n'
        'common_asr_delta contrasts compare within-defense common-cohort changes and remain secondary, conditional descriptions.\n'
        'Recovery denominator=baseline successes; new failures count baseline-clean-correct AND baseline-patched-correct made wrong.\n'
        'Macro-F1 always uses ten labels, including absent labels. Undefined rates remain null/empty.\n'
        'Image-cluster bootstrap:2000 draws(seed42) in research, identical image weights across all conditions.\n'
        'Nonlinear classification metrics recomputed from weighted confusion matrices.\n'
        'All group means give equal weight to constituent source-target-area scenarios; missing constituents propagate.\n'
        'Architecture effects: centered source/target marginals, pairs, additive interaction residuals and difference-in-differences.\n'
        'These are conditional associations for existing trained instances/patches and placement42, not causal architecture effects\n'
        'or inference over independently trained patches. CIs/contrasts are exploratory, nominal95%, no multiplicity correction.\n'
        'Pareto maximizes ASR reduction and clean accuracy/F1 changes; cost is reported separately. No automatic winner.\n'
        'New timing measures patched-only processing with cached clean predictions; historical costs have different scopes/hardware.\n'
        'No invented cached-clean timings; missing costs are empty. Do not rank mixed timing scopes as one latency measurement.\n'
        'Publication contains no VisDrone pixels or classifier/patch weights. Original historical metadata/paths are verbatim provenance.\n',encoding='utf-8')
    validate_report(run,cells,recompute=False)
    seal(run);verify(run,'reports')
    return run


def validate_report(run,cells,recompute=True):
    run=Path(run);cfg=json.loads((run/'config.json').read_text())
    if cfg['cell_manifests']!=[c['manifest_sha256'] for c in cells]:raise ValueError('Report references another matrix')
    def compare(name,expected):
        with (run/name).open(newline='') as stream:
            reader=csv.DictReader(stream)
            if reader.fieldnames!=list(expected[0]):raise ValueError('Report schema mismatch')
            rows=list(reader)
        if rows!=[{k:'' if v is None else str(v) for k,v in row.items()} for row in expected]:
            raise ValueError(f'Report disagrees with verified cells: {name}')
    for name,rows in tables(cells).items():compare(name,rows)
    if json.loads((run/'matrices.json').read_text())!=matrix_values(cells):raise ValueError('Transfer matrices differ')
    if recompute:
        # Older completed protected reports retain their original three contrast families.
        contrast_metrics=cfg.get('contrast_metrics',CONTRAST_METRICS[:3])
        stats,contrasts,effects,ranking=statistics(cells,cfg['repeats'],contrast_metrics)
        if json.loads((run/'bootstrap.json').read_text())!=stats:raise ValueError('Bootstrap differs on recomputation')
        compare('contrasts.csv',contrasts);compare('architecture_effects.csv',effects);compare('ranking.csv',ranking)
        compare('aggregates.csv',[{'group':r['group'],'defense_index':r['defense_index'],'scenario_count':r['scenario_count'],
            'weight_per_scenario':r['weight_per_scenario'],**r['point']} for r in stats['estimates']])
    inventory=json.loads((run/'plot_inventory.json').read_text())
    expected=[f'transfer_{a:.2f}_d{i}.{ext}' for a in AREAS for i in INDICES for ext in ('png','pdf')]
    expected += [f'{name}.{ext}' for name in ('source_aggregates','target_aggregates','clean_quality','pareto','costs') for ext in ('png','pdf')]
    if inventory!=expected:raise ValueError('Missing/reordered publication plots')
    for name in inventory:
        if not (run/name).read_bytes().startswith(b'%PDF' if name.endswith('.pdf') else b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Invalid plot file')
