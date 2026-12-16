import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from defenses import placement_integrity as integrity,placement_report as report
from test_placement import context


def test_readonly_detection_requires_mount_flag(monkeypatch):
    monkeypatch.setattr(integrity.os,'statvfs',lambda p:SimpleNamespace(f_flag=0))
    assert not integrity.immutable_kaggle('/kaggle/input/data/a')
    monkeypatch.setattr(integrity.os,'statvfs',lambda p:SimpleNamespace(f_flag=integrity.os.ST_RDONLY))
    assert integrity.immutable_kaggle('/kaggle/input/data/a')
    assert not integrity.immutable_kaggle('/tmp/a')
    monkeypatch.setattr(integrity.os,'statvfs',lambda p:(_ for _ in ()).throw(OSError()))
    assert not integrity.immutable_kaggle('/kaggle/input/data/a')


def test_phase_hashing_and_writable_tampering(context,monkeypatch):
    ctx,_,_=context;calls=[]
    actual=integrity.same_file
    monkeypatch.setattr(integrity,'same_file',lambda p,s:calls.append(str(p)))
    monkeypatch.setattr(integrity,'immutable_kaggle',lambda p:True)
    integrity.verify_inputs(ctx,writable_only=True);assert calls==[]
    integrity.verify_inputs(ctx);assert len(calls)==17 # 4 checkpoints, image,12 manifests
    calls.clear();monkeypatch.setattr(integrity,'immutable_kaggle',lambda p:False)
    integrity.verify_inputs(ctx,writable_only=True);assert len(calls)==17
    monkeypatch.setattr(integrity,'same_file',actual)
    Path(next(iter(ctx['targets'].values()))['checkpoint']).write_bytes(b'changed')
    with pytest.raises(ValueError):integrity.verify_inputs(ctx,writable_only=True)


def test_report_resume_retains_failed_attempt_and_reuses_complete(tmp_path,monkeypatch):
    calls=[]
    def build(path,cells,reps):
        path.mkdir();(path/'part').write_text('diagnostic');calls.append(path)
        if len(calls)==1:raise RuntimeError('interrupted')
        (path/'done').write_text('valid')
    def verify(path,*args):
        if not (path/'done').exists():raise ValueError('incomplete')
    monkeypatch.setattr(report,'build_report',build);monkeypatch.setattr(report,'verify_report',verify)
    with pytest.raises(RuntimeError):report.publish_report(tmp_path,[],8)
    assert not (tmp_path/'report').exists() and (calls[0]/'part').exists()
    report.publish_report(tmp_path,[],8)
    assert (tmp_path/'report/done').exists() and (calls[0]/'part').exists()
    report.publish_report(tmp_path,[],8);assert len(calls)==2
    (tmp_path/'report/done').unlink()
    report.publish_report(tmp_path,[],8);assert len(calls)==3
    assert list((tmp_path/'report-attempts').glob('legacy-*/part'))


def test_legacy_resume_preserves_protocol_and_rejects_scientific_changes():
    import copy
    from attacks.data import canonical_hash
    from defenses.placement_integrity import resume_protocol,LEGACY_IMPLEMENTATION
    d={'implementation':LEGACY_IMPLEMENTATION,'seed':[42,43,44],'proof_sha':'pinned'}
    old={'descriptor':d,'sha256':canonical_hash(d)}
    new=copy.deepcopy(old);new['descriptor']['implementation']={'new':'implementation'}
    new['sha256']=canonical_hash(new['descriptor'])
    assert resume_protocol(old,new) is old
    new['descriptor']['proof_sha']='foreign'
    with pytest.raises(ValueError):resume_protocol(old,new)
