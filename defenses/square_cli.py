"""Explicit Stage 6.4 non-adaptive Square reproduction commands."""
import argparse
import json
from pathlib import Path
from attacks.square import SquareConfig
from attacks.models import load_classifier
from attacks.data import dataset
from attacks.preprocessing import PixelModel, rgb_transform
from defenses.square_support import import_validation_subset, read_validation_cohort
from defenses.generation import generate_examples, ShardedExamples
from defenses.screening import screen, read_screening, read_path_mapping
from defenses.preprocessing import Defense
from defenses.artifacts import verify, backup
from defenses.square_comparison import compare_history
from training.consistency import file_digest
from training.storage import check_separate

SQUARE_GRID = [Defense(),Defense('gaussian',5,1.5),Defense('median',5),Defense('jpeg',quality=50),Defense('jpeg',quality=75)]


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='job',required=True)
    imp=sub.add_parser('import-cohort')
    for key in ('validation-index','historical-subset','output'):imp.add_argument('--'+key,type=Path,required=True)
    imp.add_argument('--expected-index-sha256',required=True);imp.add_argument('--expected-subset-sha256',required=True)
    check=sub.add_parser('verify-cohort');check.add_argument('run',type=Path);check.add_argument('--validation-index',type=Path,required=True)
    for name in ('generate','screen'):
        job=sub.add_parser(name)
        for key in ('validation-index','cohort','model-run','checkpoint','root','output'):job.add_argument('--'+key,type=Path,required=True)
        job.add_argument('--device',choices=('cpu','cuda'),default='cpu')
        job.add_argument('--batch-size',type=int,default=8)
        job.add_argument('--checkpoint-format',choices=('compact','full'),default='compact')
        job.add_argument('--trusted-full-checkpoint',action='store_true')
        if name=='generate':
            job.add_argument('--epsilon-numerator',type=int,default=4,choices=(4,))
            job.add_argument('--max-queries',type=int,default=1500,choices=(1500,))
            job.add_argument('--p-init',type=float,default=.05,choices=(.05,))
            job.add_argument('--seed',type=int,default=42,choices=(42,))
            job.add_argument('--disk-headroom-mib',type=int,default=1024)
        else:
            job.add_argument('--examples',type=Path,required=True)
            job.add_argument('--reuse-runs',type=Path,nargs='*',default=[])
    check=sub.add_parser('verify-examples');check.add_argument('run',type=Path)
    check.add_argument('--cohort',type=Path,required=True);check.add_argument('--checkpoint-sha256',required=True)
    compare=sub.add_parser('compare')
    for key in ('examples','historical-run','output'):compare.add_argument('--'+key,type=Path,required=True)
    copy=sub.add_parser('backup');copy.add_argument('run',type=Path);copy.add_argument('--output',type=Path,required=True)
    check=sub.add_parser('verify-screening');check.add_argument('run',type=Path)
    group=check.add_mutually_exclusive_group();group.add_argument('--relocated-root',type=Path);group.add_argument('--path-map',type=Path)
    args=p.parse_args()
    if args.job=='import-cohort':
        print(import_validation_subset(args.validation_index,args.historical_subset,args.output,args.expected_index_sha256,args.expected_subset_sha256))
    elif args.job=='verify-cohort':
        print(read_validation_cohort(args.run,args.validation_index)[1]['subset_sha256'])
    elif args.job=='verify-examples':
        verify(args.cohort,'validation-cohorts',research=True)
        r=ShardedExamples(args.run,json.loads((args.cohort/'subset.json').read_text()),args.checkpoint_sha256)
        if r.attack['name']!='square':raise ValueError('Not a Square bundle')
        print(r.attack)
    elif args.job=='compare':print(compare_history(args.examples,args.historical_run,args.output))
    elif args.job=='backup':print(backup(args.run,args.output))
    elif args.job=='verify-screening':print(read_screening(args.run,relocated_root=args.relocated_root,path_map=read_path_mapping(args.path_map) if args.path_map else None)[0])
    else:
        if args.batch_size!=8:raise ValueError('Stage 6.4 requires batch size 8')
        inputs=[args.validation_index,args.cohort/'run_manifest.json',args.cohort/'subset.json',args.model_run/'commit.json']
        protected=[args.validation_index.parent,args.cohort,args.model_run,args.checkpoint,args.root]+([args.examples] if args.job=='screen' else [])
        for path in protected:check_separate(args.output/'stage6'/('generated-examples' if args.job=='generate' else 'evaluations'),path)
        records,subset=read_validation_cohort(args.cohort,args.validation_index)
        model,cfg,info=load_classifier(args.model_run,args.checkpoint,'baseline-v1',args.checkpoint_format,args.trusted_full_checkpoint)
        try:expected=info['training_metadata']['data']['index_sha256']['validation']
        except (KeyError,TypeError) as error:raise ValueError('Missing baseline validation index metadata') from error
        if expected!=subset['index_sha256']:raise ValueError('Baseline validation index mismatch')
        info['protected_paths']=[str(v) for v in protected]
        info['input_files']={str(path):file_digest(path) for path in inputs}
        info['index_files']={str(args.validation_index):subset['index_sha256']}
        pixels=PixelModel(model,cfg).to(args.device);crops=dataset(args.root,records,rgb_transform(cfg))
        if args.job=='generate':
            run=generate_examples(pixels,crops,subset,info,SquareConfig(args.epsilon_numerator/255,args.max_queries,args.p_init,args.seed),args.output,args.batch_size,args.disk_headroom_mib*1024**2)
            ShardedExamples(run,subset,info['checkpoint_sha256']);print(run)
        else:
            reader=ShardedExamples(args.examples,subset,info['checkpoint_sha256'])
            if reader.attack['name']!='square':raise ValueError('Screen requires Square reproduction examples')
            print(screen(pixels,crops,subset,info,args.examples,args.output,args.batch_size,args.reuse_runs,defenses=SQUARE_GRID))


if __name__=='__main__':main()
