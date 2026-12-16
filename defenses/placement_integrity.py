"""Conservative read-only mount detection and phase-based input checks."""
import os
from pathlib import Path
from attacks.matrix_storage import same_file


def immutable_kaggle(path):
    p=Path(path).resolve()
    try:
        p.relative_to('/kaggle/input')
        return bool(os.statvfs(p).f_flag & os.ST_RDONLY)
    except (ValueError,OSError):
        return False


def verify_inputs(ctx,*,writable_only=False):
    d=ctx['protocol']['descriptor'];old=d['historical_protocol']['descriptor']['inputs']
    files=[(Path(info['checkpoint']),old['baseline']['targets'][name]['info']['checkpoint_sha256'])
           for name,info in ctx['targets'].items()]
    files.extend((Path(d['settings']['root'])/name,sha) for name,sha in old['source_image_sha256'].items())
    for key in ('train_index','validation_index'):
        if key in d['settings']:
            files.append((Path(d['settings'][key]),old['baseline']['settings'][key+'_sha256']))
    for (source,area),path in ctx['patches'].items():
        reference=old['baseline']['patches'][f'{source}|{area:.2f}']
        files.append((Path(path)/'run_manifest.json',reference['manifest_sha256']))
    for path,sha in files:
        if not writable_only or not immutable_kaggle(path):same_file(path,sha)

LEGACY_IMPLEMENTATION = {'placement_cli.py': 'b56d86adff3fca8faeccab664be4b44d5437515c7e48bf9613cbcacfd6b66859', 'placement_diagnostics.py': '7402d2a2c2ab75a5b1f0e8175521ac69c6b5424efd61a00c14320781ccc6fea3', 'placement_evaluation.py': '83bc361ebbd435e10fe137422cc0f52b9e1f9ffb63ff8d742baf207e84591b9b', 'placement_inputs.py': 'd23866c9778406dee87a6a42c7423fbbe70e6d53de3e7e6466a197751886b890', 'placement_report.py': 'c263298dd97d5be433ea5aa98d327afc9abcc0c1519c1474d8951e88f6ca7b57', 'placement_storage.py': 'a87b23201ff17cbd0767e4d0f0c83c5f521ddc963e0ebb82d0b4e156a33cf657'}

def resume_protocol(stored,current):
    """Bridge only the reviewed initial implementation; never rewrite its protocol."""
    from attacks.data import canonical_hash
    import copy
    if stored==current:return stored
    a=copy.deepcopy(stored['descriptor']);b=copy.deepcopy(current['descriptor'])
    if canonical_hash(stored['descriptor'])!=stored['sha256'] or a.pop('implementation')!=LEGACY_IMPLEMENTATION:
        raise ValueError('Resume implementation is not the reviewed base')
    b.pop('implementation')
    if a!=b:raise ValueError('Resume scientific inputs/proofs/settings differ')
    return stored
