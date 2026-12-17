"""Stage7 explicit preflight/cohorts/smoke/pilot/train/resume/evaluate/report/storage."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import torch
from attacks.patch_cli import classifier
from attacks.data import canonical_hash
from adversarial_training.config import Config
from adversarial_training import cohorts,storage
from adversarial_training.preflight import prepare
from adversarial_training.training import train,freeze_plan,load_finetuned
from adversarial_training.evaluation import evaluate,save_evaluation
from training.checkpoint import write_json
from training.consistency import file_digest

CUDA_SMOKE_SAMPLES=128

def check_smoke_updates(run):
    gen=storage.current(run);history=json.loads((gen/'history.json').read_text())
    counts={k:history[-1]['training'][k] for k in ('planned_updates','optimizer_steps','amp_skipped_steps')}
    print(json.dumps({'cuda_smoke_updates':counts,'run':str(run)}),flush=True)
    if counts['optimizer_steps']<1:raise ValueError(f'No successful CUDA update; smoke not confirmed: {counts}')
    return counts

DEFAULT=Path('/kaggle/working/stage7-adversarial-training')

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);jobs=parser.add_subparsers(dest='job',required=True)
    p=jobs.add_parser('prepare-subsets');p.add_argument('--train-index',type=Path,required=True);p.add_argument('--validation-index',type=Path,required=True);p.add_argument('--evaluation-subset',type=Path,required=True);p.add_argument('--square-subset',type=Path,required=True);p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--train-size',type=int,default=8192)
    for name in ('preflight','smoke','pilot','train','resume'):
        p=jobs.add_parser(name);p.add_argument('--config',type=Path,default=Path('configs/adversarial_training.json'));p.add_argument('--model',default='convnext_nano');p.add_argument('--group',choices=('clean-ft-v1','adversarial-ft-v1'),default='clean-ft-v1');p.add_argument('--cohorts',type=Path);p.add_argument('--root',type=Path);p.add_argument('--registry',type=Path);p.add_argument('--device',default='cuda');p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--backup-root',type=Path);p.add_argument('--prune-resume',action='store_true');p.add_argument('--amp-proof',type=Path)
        if name in ('train','resume'):p.add_argument('--until-epoch',type=int)
        if name=='smoke':p.add_argument('--synthetic',action='store_true');p.add_argument('--amp',action='store_true')
        if name=='resume':p.add_argument('--run',type=Path,required=True);p.add_argument('--trusted-resume',action='store_true',required=True)
    for name in ('evaluate','evaluate-square'):
        p=jobs.add_parser(name);p.add_argument('--cohorts',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--device',default='cuda')
        choice=p.add_mutually_exclusive_group(required=True);choice.add_argument('--run',type=Path);choice.add_argument('--baseline',type=Path,help='JSON model_run/checkpoint mapping for one verified baseline')
    p=jobs.add_parser('report');p.add_argument('--evaluations',type=Path,nargs='+');p.add_argument('--run',type=Path);p.add_argument('--output',type=Path,default=DEFAULT)
    for name in ('verify','backup','restore'):
        p=jobs.add_parser(name);p.add_argument('--run',type=Path,required=True)
        if name!='verify':p.add_argument('--output',type=Path,required=True)
        if name=='backup':p.add_argument('--prune-resume',action='store_true');p.add_argument('--publication',action='store_true');p.add_argument('--cohorts',type=Path)
    p=jobs.add_parser('verify-unpacked');p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest-sha256',required=True)
    args=parser.parse_args(argv)
    if args.job=='prepare-subsets':result={'cohorts':str(cohorts.prepare(args.train_index,args.validation_index,args.evaluation_subset,args.square_subset,args.output,args.train_size))}
    elif args.job in ('preflight','smoke','pilot','train','resume'):
        if args.job=='smoke' and args.synthetic:
            from adversarial_training.smoke import run
            result=run(args.output)
        else:
            if not all((args.cohorts,args.root,args.registry)):parser.error('Explicit --cohorts --root --registry required')
            values=json.loads(args.config.read_text());mode='research'
            if args.job=='pilot':values.update(epochs=1,train_samples=512);mode='pilot'
            if args.job=='smoke':values.update(epochs=1,train_samples=CUDA_SMOKE_SAMPLES,amp=args.amp);mode='cuda-smoke'
            if args.job=='resume':
                previous=json.loads((args.run/'config.json').read_text());mode=previous['mode']
                if mode in ('pilot','cuda-smoke'):values.update(epochs=previous['contract']['configuration']['epochs'],train_samples=previous['contract']['configuration']['train_samples'],amp=previous['contract']['configuration']['amp'])
            if args.job=='resume' and values['amp'] and args.amp_proof is None:args.amp_proof=args.run/'amp-proof'
            config=Config(model=args.model,group=args.group,mode=mode,**values)
            registry=json.loads(args.registry.read_text());contract,objects=prepare(config,args.cohorts,args.root,registry,args.output,args.device,amp_proof=args.amp_proof)
            if args.job=='preflight':result={'preflight':'passed','model':config.model,'group':config.group,'samples':{k:len(v) for k,v in objects.items()},'amp':config.amp,'runtime':contract['runtime'],'parameters':contract['catalog'][config.model]['parameters'],'input_files':len(contract['inputs']),'contract_sha256':canonical_hash(contract)}
            else:
                if mode=='research':contract['research_plan_sha256']=freeze_plan(args.output,config,contract)
                if mode=='cuda-smoke':
                    objects={**objects,'development':objects['development'][:4]};contract['diagnostic_development_sha']=canonical_hash(objects['development'])
                run=train(config,contract,objects,args.root,registry[config.model],args.output,args.device,run=args.run if args.job=='resume' else None,backup_root=args.backup_root,prune=args.prune_resume,amp_proof_path=args.amp_proof,until_epoch=getattr(args,'until_epoch',None))
                result={'run':str(run),'mode':mode,'status':json.loads((run/'status.json').read_text())['status']}
                if mode=='cuda-smoke':
                    result['cuda_smoke_updates']=check_smoke_updates(run)
                    proof=storage.create(args.output,'gpu-smokes',{'mode':mode,'run':str(run)})
                    write_json(proof/'gpu_smoke.json',{'model':config.model,'group':config.group,'amp':config.amp,'batch_size':4,'runtime':contract['runtime'],'baseline_sha256':contract['baseline']['checkpoint_sha256'],'implementation':contract['implementation'],'passed':True})
                    if args.prune_resume:
                        import shutil
                        generation=storage.current(run)
                        for source,target in ((generation/'last_weights.pt','smoke_weights.pt'),(generation/'history.json','history.json'),(run/'config.json','source_run.json'),(run/'resources.json','resources.json')):
                            shutil.copyfile(source,proof/target)
                    storage.seal(proof);storage.verify(proof);result['gpu_smoke_proof']=str(proof)
                    if args.prune_resume:
                        # Completed diagnostic only: preserve its verified compact model
                        # and metadata before retiring redundant optimizer generations.
                        if run.parent.resolve()!=args.output.resolve()/'runs':raise ValueError('Unsafe smoke retirement')
                        shutil.rmtree(run)
                        result['retired_run']=result.pop('run');result['retired_smoke_optimizer_state']=True
    elif args.job in ('evaluate','evaluate-square'):
        cc,objects=cohorts.verify(args.cohorts,research=True)
        if args.run:
            model,cfg,info=load_finetuned(args.run,args.device)
            if json.loads((args.run/'config.json').read_text())['contract']['cohorts_sha256']!=file_digest(args.cohorts/'manifest.json'):raise ValueError('Evaluation cohort differs from training contract')
        else:
            entry=json.loads(args.baseline.read_text());model,cfg,old=classifier(entry['model_run'],entry['checkpoint'],args.device);info={**old,'group':'baseline-v1','mode':'baseline','synthetic':False}
            if any(old['training_metadata']['data']['index_sha256'][s]!=cc['index_sha'][s] for s in ('train','validation')):raise ValueError('Baseline index mismatch')
        from training.run import seed_everything
        seed_everything(42)
        if args.job=='evaluate-square':
            from adversarial_training.square import evaluate_square
            value=evaluate_square(model,objects['square'],args.root,cfg,args.device)
        else:value=evaluate(model,objects['evaluation'],args.root,cfg,args.device)
        result={'evaluation':str(save_evaluation(args.output,value,info,canonical_hash(objects['square' if args.job=='evaluate-square' else 'evaluation']),square=args.job=='evaluate-square',objects=objects['square' if args.job=='evaluate-square' else 'evaluation']))}
    elif args.job=='report':
        from adversarial_training.report import build,learning_report
        if bool(args.run)==bool(args.evaluations):parser.error('Choose --run learning curves OR --evaluations twelve-model comparison')
        result={'report':str(learning_report(args.run,args.output) if args.run else build(args.evaluations,args.output))}
    elif args.job=='verify':result={'verified_generation':str(storage.current(args.run))}
    elif args.job=='backup':
        result={'backup':str(storage.backup(args.run,args.output,prune=args.prune_resume))}
        if args.cohorts:
            cohorts.verify(args.cohorts)
            contract=json.loads((args.run/'config.json').read_text())['contract']
            if file_digest(args.cohorts/'manifest.json')!=contract['cohorts_sha256']:raise ValueError('Backup cohort mismatch')
            storage.copy_verified(args.cohorts,args.output/'cohorts'/args.cohorts.name)
        if args.publication:result['publication_manifest_sha256']=storage.manifest_publication(args.output)
    elif args.job=='restore':result={'restored':str(storage.restore(args.run,args.output))}
    else:storage.verify_publication(args.root,args.manifest_sha256);result={'verified':True}
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
