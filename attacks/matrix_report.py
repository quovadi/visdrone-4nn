"""Full Stage 5 report plus analysis-ready consolidated predictions and classes."""
import csv
import json
from pathlib import Path
import uuid
from attacks.adversarial_patch import MODELS,AREAS
from attacks.patch_evaluation import read_evaluation,metrics_for,FIELDS,CLASS_FIELDS
from attacks.patch_report import report
from attacks.patch_io import verify,write_csv
from attacks.matrix_storage import export_manifest,verify_export
from training.checkpoint import write_json
from training.consistency import file_digest


def build_report(runs,patches,output,ledger,descriptor):
    report_run=report(runs,output,patch_runs=patches,allow_partial=False)
    verify(report_run,'reports')
    status=json.loads((report_run/'plot_status.json').read_text())
    if not status['requested'] or status['error'] is not None:raise ValueError(f'Report plotting failed: {status}')
    for stem in ('transfer_0.05','transfer_0.10','transfer_0.15','asr','adversarial_accuracy','adversarial_macro_f1','patch_grid'):
        for ext,signature in [('png',b'\x89PNG'),('pdf',b'%PDF')]:
            if not (report_run/f'{stem}.{ext}').read_bytes().startswith(signature):raise ValueError('Report image missing/invalid')
    export=Path(ledger)/'exports'/uuid.uuid4().hex;export.mkdir(parents=True,exist_ok=False)
    comparisons=[];classes=[];coverage={str(a):[[False]*4 for _ in MODELS] for a in AREAS}
    clean_by_target={};count=0
    with (export/'predictions.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader()
        for run in runs:
            cfg,rows,metrics=read_evaluation(run)
            source,target,area=cfg['source']['source_model'],cfg['target']['model'],cfg['source']['area_fraction']
            if coverage[str(area)][MODELS.index(source)][MODELS.index(target)]:raise ValueError('Duplicate export cell')
            coverage[str(area)][MODELS.index(source)][MODELS.index(target)]=True
            signature=[(r['sample_id'],r['true_class'],r['clean_prediction']) for r in rows]
            if target in clean_by_target and clean_by_target[target]!=signature:raise ValueError('Target clean predictions changed')
            clean_by_target[target]=signature
            writer.writerows(rows);count+=len(rows)
            comparisons.append({'source_model':source,'target_model':target,'area_fraction':area,'run_id':cfg['run_id'],
                **{k:metrics[k] for k in ('clean_accuracy','adversarial_accuracy','asr','clean_macro_f1','adversarial_macro_f1','macro_f1_drop','attack_success_count','clean_correct_count')}})
            _,per=metrics_for(rows)
            classes.extend({'source_model':source,'target_model':target,'area_fraction':area,'run_id':cfg['run_id'],**r} for r in per)
    if count!=49152 or len(comparisons)!=48 or len(classes)!=480 or not all(v for m in coverage.values() for row in m for v in row):
        raise ValueError('Incomplete full matrix export')
    write_csv(export/'comparison.csv',comparisons,list(comparisons[0]))
    write_csv(export/'per_class.csv',classes,list(classes[0]))
    write_json(export/'matrix.json',{'schema':'stage5-patch-transfer-matrix-v1','state':'completed',
        'synthetic':descriptor['synthetic'],'rows_are':'source_model','columns_are':'target_model','models':list(MODELS),
        'coverage':coverage,'cells':48,'predictions':count,'class_rows':480,'protocol':descriptor,
        'report':str(report_run.resolve()),'report_manifest_sha256':file_digest(report_run/'run_manifest.json'),
        'evaluation_manifests':{str(Path(p).resolve()):file_digest(Path(p)/'run_manifest.json') for p in runs}})
    export_manifest(export);verify_export(export)
    return report_run,export
