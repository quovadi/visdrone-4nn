"""Protected patch-transfer preflight/smoke/matrix/resume/verify/backup/report."""
import argparse
import json
from pathlib import Path
from attacks.patch_matrix import DEFAULT_CONFIG as DATA_CONFIG, discover_registry
from attacks.patch_cli import classifier
from attacks.matrix_storage import exclusive_lock, same_file
from defenses.transfer_inputs import DEFAULT_CONFIG, preflight, protect
from defenses.transfer_protocol import make_protocol, validate_matrix
from defenses.transfer_matrix import evaluate_matrix, verify_session, mirror_session, generate_report
from defenses.transfer_report import validate_report
from defenses.transfer_artifacts import verify, verify_unpacked, package
from defenses.transfer_smoke import live_smoke
from defenses.transfer_parity import validate_clean_caches
from defenses.transfer_identity import validate_identity


def load_inputs(args):
    settings=json.loads(args.data_config.read_text());options=json.loads(args.config.read_text())
    if settings['synthetic']:raise ValueError('Research CLI refuses synthetic configs; use smoke --synthetic explicitly')
    if args.matrix_root:options.update(matrix_root=str(args.matrix_root),matrix_archive=None)
    if args.matrix_archive:options.update(matrix_archive=str(args.matrix_archive),matrix_root=None)
    if args.screening_root:options['screening_root']=str(args.screening_root)
    registry=json.loads(args.registry.read_text()) if args.registry else discover_registry(settings)
    return settings,registry,options


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);jobs=parser.add_subparsers(dest='job',required=True)
    for name in ('preflight','smoke','identity-parity','cache-parity','matrix','resume'):
        p=jobs.add_parser(name);p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
        p.add_argument('--data-config',type=Path,default=DATA_CONFIG);p.add_argument('--registry',type=Path)
        original=p.add_mutually_exclusive_group();original.add_argument('--matrix-root',type=Path);original.add_argument('--matrix-archive',type=Path)
        p.add_argument('--screening-root',type=Path)
        p.add_argument('--output',type=Path,default=Path('/kaggle/working/stage5-protected-transfer'))
        p.add_argument('--backup-root',type=Path,default=Path('/kaggle/working/stage5-protected-transfer-backup'))
        if name in ('matrix','resume'):
            p.add_argument('--session',type=Path,required=name=='resume')
            p.add_argument('--identity-parity',type=Path,required=True,help='Sealed successful full original Identity parity')
            p.add_argument('--cache-parity',type=Path,required=True,help='Sealed successful full-cohort cache-parities/<UUID> result')
        if name=='smoke':p.add_argument('--max-samples',type=int,default=4)
        if name in ('smoke','identity-parity','cache-parity'):p.add_argument('--synthetic',action='store_true')
    p=jobs.add_parser('verify');source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--session',type=Path);source.add_argument('--unpacked-root',type=Path)
    p.add_argument('--root',type=Path);p.add_argument('--manifest-sha256')
    p=jobs.add_parser('backup');p.add_argument('--session',type=Path,required=True);p.add_argument('--backup-root',type=Path,required=True)
    p=jobs.add_parser('report');p.add_argument('--matrix',type=Path,required=True);p.add_argument('--root',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.job in ('preflight','smoke','identity-parity','cache-parity','matrix','resume'):
        if args.job in ('smoke','identity-parity','cache-parity') and args.synthetic:
            from defenses.transfer_smoke import fixtures
            settings,registry,options,loader=fixtures(args.output.parent/(args.output.name+'-synthetic-inputs'))
        else:settings,registry,options=load_inputs(args);loader=classifier
        if args.job in ('matrix','resume'):
            result=evaluate_matrix(settings,registry,options,args.output,args.backup_root,session=args.session,loader=loader,
                                   cache_parity=args.cache_parity,identity_parity=args.identity_parity)
        else:
            protect(settings,registry,options,args.output,args.backup_root)
            with exclusive_lock(args.output/'.protected.lock'):
                context=preflight(settings,registry,options,args.output,args.backup_root,loader)
                if args.job=='preflight':
                    result={'preflight':'structural_passed','runtime_bridge':'pending_identity_parity','research_authorized':False,'cells':240,'reused':96,'new':144,'samples':settings['samples'],
                        'protocol_sha256':make_protocol(context)['sha256'],'disk':context['disk'],
                        'GPU_evaluations':'not executed'}
                elif args.job=='identity-parity':result=validate_identity(context,args.output,loader)
                elif args.job=='cache-parity':result=validate_clean_caches(context,args.output,loader)
                else:result=live_smoke(context,args.output,loader,max_samples=args.max_samples)
    elif args.job=='backup':result={'verified_backup':str(mirror_session(args.session,args.backup_root))}
    elif args.job=='report':result={'new_report':str(generate_report(args.matrix,args.output,args.root))}
    elif args.session:result=verify_session(args.session,args.root)
    else:
        if not args.manifest_sha256:parser.error('Unpacked verification requires --manifest-sha256 from the trusted completed run')
        manifest=verify_unpacked(args.unpacked_root,args.manifest_sha256)
        matrices={Path(name).parts[1] for name in manifest['sha256'] if name.startswith('matrices/')}
        reports={Path(name).parts[1] for name in manifest['sha256'] if name.startswith('reports/')}
        if len(matrices)!=1 or len(reports)!=1:raise ValueError('Ambiguous unpacked publications')
        matrix=args.unpacked_root/'matrices'/next(iter(matrices));report=args.unpacked_root/'reports'/next(iter(reports))
        protocol,cells,_=validate_matrix(matrix,args.unpacked_root)
        cfg=verify(report,'reports')
        if cfg['protocol_sha256']!=protocol['sha256']:raise ValueError('Unpacked report protocol differs')
        validate_report(report,cells)
        result={'verified':True,'cells':len(cells),'reused':96,'new':144,'manifest_sha256':args.manifest_sha256}
    print(json.dumps({k:v for k,v in result.items() if k!='archive_entries'},indent=2))


if __name__=='__main__':main()
