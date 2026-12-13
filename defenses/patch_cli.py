"""Non-adaptive historical patch preprocessing: preflight, screen, verify, backup."""
import argparse
import json
from pathlib import Path
from attacks.patch_matrix import DEFAULT_CONFIG, discover_registry
from attacks.matrix_storage import exclusive_lock, same_file
from defenses.patch_inputs import preflight, protect_paths
from defenses.patch_screening import screen, read_screening, verify_finished, mirror_session, make_protocol
from defenses.patch_artifacts import verify_bundle, package
from defenses.patch_report import validate_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'screen'):
        job = jobs.add_parser(name)
        job.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
        job.add_argument('--registry', type=Path)
        job.add_argument('--archive', type=Path, required=True, help='Original pinned Stage 5 results.zip')
        job.add_argument('--output', type=Path, default=Path('/kaggle/working/stage5-patch-defense'))
        job.add_argument('--backup-root', type=Path, default=Path('/kaggle/working/stage5-patch-defense-backup'))
        if name == 'screen':
            job.add_argument('--session', type=Path, help='Explicit existing owned session to resume')
            job.add_argument('--identity-only', action='store_true',
                help='Run and verify the 12 Identity controls, then stop before any active defense')
    verification = jobs.add_parser('verify')
    source = verification.add_mutually_exclusive_group(required=True)
    source.add_argument('--session', type=Path)
    source.add_argument('--screening', type=Path, help='Portable screening bundle in an extracted final ZIP')
    verification.add_argument('--artifact-root', type=Path)
    verification.add_argument('--report', type=Path)
    verification.add_argument('--result-archive', type=Path)
    verification.add_argument('--archive-sha256')
    backup = jobs.add_parser('backup')
    backup.add_argument('--session', type=Path, required=True)
    backup.add_argument('--backup-root', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in ('preflight', 'screen'):
        settings = json.loads(args.config.read_text())
        if settings['synthetic']:
            raise ValueError('Research CLI refuses synthetic input configs; use defenses.patch_smoke explicitly')
        registry = json.loads(args.registry.read_text()) if args.registry else discover_registry(settings)
        if args.command == 'preflight':
            protect_paths(settings, registry, args.archive, args.output, args.backup_root)
            with exclusive_lock(args.output / '.screen.lock'):
                context = preflight(settings, registry, args.archive, args.output, args.backup_root)
            protocol = make_protocol(context, 2000)
            result = {'preflight': 'passed', 'historical_cells': 48, 'diagonal_scenarios': 12,
                      'screening_cells': 180, 'disk': context['disk'],
                      'protocol_sha256': protocol['sha256'],
                      'evaluation_version': protocol['descriptor']['evaluation_version'],
                      'identity': 'Pending GPU inference: all 12 must match before active defenses'}
        else:
            result = screen(settings, registry, args.archive, args.output, args.backup_root,
                            session=args.session, identity_only=args.identity_only)
    elif args.command == 'backup':
        result = {'verified_backup_session': str(mirror_session(args.session, args.backup_root))}
    else:
        if args.archive_sha256:
            if not args.result_archive:
                parser.error('--archive-sha256 requires --result-archive')
            same_file(args.result_archive, args.archive_sha256)
        if args.session:
            result = verify_finished(args.session, artifact_root=args.artifact_root, archive=args.result_archive)
        else:
            if not args.report or not args.artifact_root or not args.result_archive:
                parser.error('Portable verification requires --artifact-root, --report and --result-archive')
            protocol, cells = read_screening(args.screening, artifact_root=args.artifact_root)
            cfg = verify_bundle(args.report, 'reports')
            if cfg['protocol_sha256'] != protocol['sha256'] or cfg['repeats'] != protocol['descriptor']['bootstrap_repeats']:
                raise ValueError('Foreign report')
            validate_report(args.report, cells)
            if not args.result_archive.is_file():
                raise FileNotFoundError(args.result_archive)
            package(args.result_archive, [c['run'] for c in cells] + [args.screening, args.report])
            result = {'verified': True, 'cells': len(cells)}
    # Full entry hashes remain in immutable result.json; keep notebook output small.
    print(json.dumps({k: v for k, v in result.items() if k != 'archive_entries'}, indent=2))


if __name__ == '__main__':
    main()
