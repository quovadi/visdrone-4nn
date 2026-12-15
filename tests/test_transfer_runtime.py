"""Only the observed cross-history timm transition is bridgeable."""
import pytest
from defenses.transfer_runtime import original_runtime

OLD={'torch':'2.11.0+cu130','torchvision':'0.26.0+cu130','timm':'1.0.30'}
NEW={**OLD,'timm':'1.0.22'}

def test_observed_runtime_is_pending_not_authorized():
    result=original_runtime(OLD,NEW)
    assert result['identity_parity_required'] is True
    assert result['bridge']=='timm-1.0.30-to-1.0.22'
    assert result['unrecorded_historical']==['numpy','Pillow']

@pytest.mark.parametrize('library,value',[('torch','2.10'),('torchvision','0.25'),('timm','1.0.23')])
def test_unexpected_changes_rejected(library,value):
    with pytest.raises(ValueError,match='unsupported bridge'):original_runtime(OLD,{**NEW,library:value})

def test_reverse_transition_rejected():
    with pytest.raises(ValueError):original_runtime(NEW,OLD)


def test_exact_runtime_still_requires_empirical_proof():
    assert original_runtime(NEW,NEW)['identity_parity_required'] is True


def test_structural_cli_cannot_authorize_research(tmp_path,monkeypatch,capsys):
    import json
    import defenses.transfer_cli as cli
    settings={'samples':1024}
    monkeypatch.setattr(cli,'load_inputs',lambda args:(settings,{},{}))
    monkeypatch.setattr(cli,'protect',lambda *args:None)
    monkeypatch.setattr(cli,'preflight',lambda *args:{'disk':{}})
    monkeypatch.setattr(cli,'make_protocol',lambda context:{'sha256':'f'*64})
    cli.main(['preflight','--output',str(tmp_path/'output'),'--backup-root',str(tmp_path/'backup')])
    result=json.loads(capsys.readouterr().out)
    assert result['preflight']=='structural_passed'
    assert result['runtime_bridge']=='pending_identity_parity' and result['research_authorized'] is False


def test_research_cli_requires_both_proofs(capsys):
    from defenses.transfer_cli import main
    with pytest.raises(SystemExit) as error:main(['matrix','--cache-parity','cache'])
    assert error.value.code==2
    assert '--identity-parity' in capsys.readouterr().err
