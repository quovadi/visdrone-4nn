"""Explicit Stage 6 cohort, tensor import, paired evaluation and verification."""
import argparse
import json
from pathlib import Path
from attacks.models import load_classifier
from attacks.preprocessing import PixelModel, rgb_transform
from attacks.data import dataset
from defenses.data import prepare, read_cohort
from defenses.preprocessing import Defense
from defenses.evaluation import evaluate
from defenses.results import read_results
from defenses.examples import import_examples
from defenses.artifacts import backup
from training.storage import check_separate
from training.consistency import file_digest


def validate_indices(selection, info):
    try:
        expected = info['training_metadata']['data']['index_sha256']
        for split, key in [('train','index_sha256'),('validation','validation_index_sha256')]:
            value = expected[split]
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value) or selection[key]!=value:
                raise ValueError(f'Cohort {split} index differs from baseline metadata')
    except (KeyError, TypeError) as error:
        raise ValueError('Missing baseline frozen index metadata') from error


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='job',required=True)
    cohort=sub.add_parser('select-dev')
    evaluate_cli=sub.add_parser('evaluate')
    for job in (cohort,evaluate_cli):
        job.add_argument('--train-index',type=Path,required=True)
        job.add_argument('--validation-index',type=Path,required=True)
        job.add_argument('--exclusion',type=Path)
        job.add_argument('--output',type=Path,required=True)
    cohort.add_argument('--target',type=int,default=2048)
    cohort.add_argument('--seed',type=int,default=42)
    for key in ('model-run','checkpoint','root','cohort'):
        evaluate_cli.add_argument('--'+key,type=Path,required=True)
    evaluate_cli.add_argument('--defense',type=Path,required=True,help='JSON Defense constructor fields')
    evaluate_cli.add_argument('--mode',choices=('clean','fixed-example'),default='clean')
    evaluate_cli.add_argument('--examples',type=Path)
    evaluate_cli.add_argument('--batch-size',type=int,default=8)
    evaluate_cli.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    evaluate_cli.add_argument('--checkpoint-format',choices=('compact','full'),default='compact')
    evaluate_cli.add_argument('--trusted-full-checkpoint',action='store_true')
    evaluate_cli.add_argument('--backup-root',type=Path)
    for name in ('generate-examples','screen-fixed'):
        job=sub.add_parser(name)
        for key in ('train-index','validation-index','exclusion','cohort','model-run','checkpoint','root','output'):
            job.add_argument('--'+key,type=Path,required=True)
        job.add_argument('--batch-size',type=int,default=8)
        job.add_argument('--device',choices=('cpu','cuda'),default='cpu')
        job.add_argument('--checkpoint-format',choices=('compact','full'),default='compact')
        job.add_argument('--trusted-full-checkpoint',action='store_true')
        if name=='generate-examples':
            job.add_argument('--attack',choices=('fgsm','pgd'),required=True)
            job.add_argument('--epsilon-numerator',type=int,choices=(0,1,2,4,8),required=True)
            job.add_argument('--steps',type=int,default=20)
            job.add_argument('--seed',type=int,default=42)
            job.add_argument('--disk-headroom-mib',type=int,default=1024)
        else:
            job.add_argument('--examples',type=Path,required=True)
            job.add_argument('--defenses-json',type=Path,help='JSON list of unique existing grid configurations; Identity first')
            job.add_argument('--reuse-runs',type=Path,nargs='*',default=[])
    screening_reader=sub.add_parser('verify-screening')
    screening_reader.add_argument('run',type=Path)
    relocation=screening_reader.add_mutually_exclusive_group()
    relocation.add_argument('--relocated-root',type=Path)
    relocation.add_argument('--path-map',type=Path,help='JSON exact original artifact path -> relocated absolute artifact path')
    generated_reader=sub.add_parser('verify-examples')
    generated_reader.add_argument('run',type=Path)
    generated_reader.add_argument('--cohort',type=Path,required=True)
    generated_reader.add_argument('--checkpoint-sha256',required=True)
    imp=sub.add_parser('import-examples')
    for key in ('tensor-file','cohort','output'):
        imp.add_argument('--'+key,type=Path,required=True)
    imp.add_argument('--attack-json',type=Path)
    reader=sub.add_parser('verify')
    reader.add_argument('run',type=Path)
    args=p.parse_args()
    if args.job=='select-dev':
        print(prepare(args.train_index,args.validation_index,args.output,args.target,args.seed,args.exclusion))
    elif args.job=='import-examples':
        print(import_examples(args.tensor_file,args.cohort,args.output,json.loads(args.attack_json.read_text()) if args.attack_json else None))
    elif args.job=='verify':
        print(read_results(args.run)[2])
    elif args.job=='verify-screening':
        from defenses.screening import read_screening, read_path_mapping
        print(read_screening(args.run,relocated_root=args.relocated_root,path_map=read_path_mapping(args.path_map) if args.path_map else None)[0])
    elif args.job=='verify-examples':
        from defenses.artifacts import verify
        from defenses.examples import read_examples
        cohort_cfg=verify(args.cohort,research=True)
        if cohort_cfg['kind'] not in ('cohorts','validation-cohorts'):raise ValueError('Unsupported cohort type')
        _,attack=read_examples(args.run,json.loads((args.cohort/'subset.json').read_text()),args.checkpoint_sha256)
        print(attack)
    else:
        protected=[args.root,args.model_run,args.checkpoint,args.cohort,args.train_index.parent,args.validation_index.parent]
        if getattr(args,'defense',None):protected.append(args.defense)
        if getattr(args,'examples',None): protected.append(args.examples)
        if args.exclusion: protected.append(args.exclusion)
        for item in protected: check_separate(args.output/'stage6'/'evaluations',item)
        if getattr(args,'backup_root',None):
            check_separate(args.output,args.backup_root)
            for item in protected: check_separate(args.backup_root,item)
        records,selection=read_cohort(args.cohort,args.train_index,args.validation_index,args.exclusion)
        model,cfg,info=load_classifier(args.model_run,args.checkpoint,'baseline-v1',args.checkpoint_format,args.trusted_full_checkpoint)
        validate_indices(selection,info)
        info['protected_paths']=[str(v) for v in protected]
        info['index_files']={str(args.train_index):selection['index_sha256'],str(args.validation_index):selection['validation_index_sha256']}
        info['input_files']={**info['index_files'],str(args.cohort/'run_manifest.json'):file_digest(args.cohort/'run_manifest.json'),str(args.cohort/'subset.json'):file_digest(args.cohort/'subset.json')}
        if args.exclusion:info['input_files'][str(args.exclusion)]=selection['exclusion_sha256']
        pixels=PixelModel(model,cfg).to(args.device)
        crops=dataset(args.root,records,rgb_transform(cfg))
        if args.job=='generate-examples':
            from attacks.core import AttackConfig
            from defenses.generation import generate_examples, ShardedExamples
            run=generate_examples(pixels,crops,selection,info,AttackConfig(args.attack,args.epsilon_numerator/255,args.steps,args.seed),args.output,args.batch_size,args.disk_headroom_mib*1024**2)
            ShardedExamples(run,selection,info['checkpoint_sha256'])
            print(run)
            return
        if args.job=='screen-fixed':
            from defenses.screening import screen
            print(screen(pixels,crops,selection,info,args.examples,args.output,args.batch_size,args.reuse_runs,defenses=[Defense(**d) for d in json.loads(args.defenses_json.read_text())] if args.defenses_json else None))
            return
        run=evaluate(pixels,crops,selection,
            info,Defense(**json.loads(args.defense.read_text())),args.output,args.batch_size,args.mode,args.examples)
        read_results(run)
        if getattr(args,'backup_root',None): print('BACKUP',backup(run,args.backup_root))
        print(run)


if __name__=='__main__': main()
