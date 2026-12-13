"""Strict deterministic median regression; CUDA tests skip honestly without a GPU."""
import copy
import json
import numpy as np
import pytest
import torch
from attacks.data import canonical_hash
from defenses.preprocessing import Defense, transform
from defenses.median_smoke import reference_median, run_evaluation
from defenses.patch_screening import make_protocol, collect, screen
from training.checkpoint import write_json
from training.consistency import file_digest


@pytest.fixture(autouse=True)
def strict_determinism():
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before)


def example(pattern):
    if pattern == 'constant':
        return torch.full((2, 3, 11, 13), .5)
    rng = torch.Generator().manual_seed(42)
    if pattern == 'tied':
        return torch.randint(0, 5, (2, 3, 11, 26), generator=rng).float()[:, :, :, ::2] / 4
    return torch.rand(2, 3, 11, 26, generator=rng)[:, :, :, ::2]


@pytest.mark.parametrize('kernel', (3, 5))
@pytest.mark.parametrize('pattern', ('constant', 'tied', 'random'))
def test_cpu_exact_reflection_order_statistic(kernel, pattern):
    x = example(pattern)
    before = x.clone()
    actual = transform(x, Defense('median', kernel))
    assert torch.equal(actual, reference_median(x, kernel))
    assert actual.shape == x.shape and actual.dtype == torch.float32
    assert float(actual.min()) >= 0 and float(actual.max()) <= 1
    assert torch.equal(x, before) and actual.data_ptr() != x.data_ptr()
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA device required')
@pytest.mark.parametrize('kernel', (3, 5))
@pytest.mark.parametrize('pattern', ('constant', 'tied', 'random'))
def test_cuda_parity_and_repeated_values_strict_determinism(kernel, pattern):
    cpu = example(pattern)
    x = cpu.to('cuda')
    before = x.clone()
    expected = transform(cpu, Defense('median', kernel))
    assert torch.equal(expected, reference_median(cpu, kernel))
    for _ in range(5):
        result = transform(x, Defense('median', kernel))
        torch.cuda.synchronize()
        assert result.device == x.device and result.dtype == x.dtype and result.shape == x.shape
        assert torch.equal(result.cpu(), expected) and torch.equal(x, before)
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()


@pytest.mark.parametrize('kernel', (3, 5))
@pytest.mark.parametrize('device', ('cpu', 'cuda'))
def test_single_median_evaluation_and_sealing(tmp_path, kernel, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA device required for evaluation/sealing on GPU')
    result = run_evaluation(tmp_path, device, kernel)
    assert result['evaluations'] == 1 and result['verified_samples'] == 2
    assert len(result['manifest_sha256']) == 64
    assert result['deterministic_algorithms'] and not result['warn_only']


def test_v2_protocol_is_new_and_v1_cells_are_not_reused(tmp_path):
    context = {'matrix': {'descriptor': {'synthetic': True}}, 'descriptor': {'synthetic': True}}
    protocol = make_protocol(context, 2000)
    assert protocol['descriptor']['evaluation_version'] == 2
    assert protocol['sha256'] == canonical_hash(protocol['descriptor'])
    old = copy.deepcopy(protocol['descriptor'])
    old['evaluation_version'] = 1
    old['implementation_sha256']['preprocessing.py'] = 'b2af96fa65af9fa4fc0a771e4e56cebcda8959f50bc383f3fbb66368c055e0e5'
    old_hash = canonical_hash(old)
    assert old_hash != protocol['sha256']
    legacy = tmp_path / 'evaluations' / 'old'
    legacy.mkdir(parents=True)
    write_json(legacy / 'config.json', {'protocol_sha256': old_hash})
    original = (legacy / 'config.json').read_bytes()
    assert collect(tmp_path, protocol) == {}
    assert (legacy / 'config.json').read_bytes() == original


def test_explicit_v1_session_resume_rejected_without_writing(tmp_path, monkeypatch):
    import defenses.patch_screening as module
    context = {'matrix': {'descriptor': {'synthetic': True}}, 'descriptor': {'synthetic': True}}
    protocol = make_protocol(context, 2000)
    old = copy.deepcopy(protocol)
    old['descriptor']['evaluation_version'] = 1
    old['sha256'] = canonical_hash(old['descriptor'])
    output = tmp_path / 'output'
    legacy = output / 'sessions' / '04865886ab924eeca6cffca812b4301d'
    legacy.mkdir(parents=True)
    write_json(legacy / 'config.json', {'protocol': old, 'protocol_sha256': old['sha256']})
    write_json(legacy / 'status.json', {'state': 'identity_completed'})
    before = {p.name: p.read_bytes() for p in legacy.iterdir()}
    monkeypatch.setattr(module, 'protect_paths', lambda *args: None)
    monkeypatch.setattr(module, 'preflight', lambda *args: context)
    with pytest.raises(ValueError, match='Resume session protocol/path differs'):
        screen({}, {}, tmp_path / 'unused.zip', output, tmp_path / 'backup', session=legacy)
    assert before == {p.name: p.read_bytes() for p in legacy.iterdir()}


def test_preflight_prints_actual_v2_protocol_hash(tmp_path, monkeypatch, capsys):
    import defenses.patch_cli as cli
    context = {'matrix': {'descriptor': {'synthetic': True}}, 'descriptor': {'test': 'protocol printing'}, 'disk': {}}
    monkeypatch.setattr(cli, 'protect_paths', lambda *args: None)
    monkeypatch.setattr(cli, 'preflight', lambda *args: context)
    config, registry = tmp_path / 'settings.json', tmp_path / 'registry.json'
    write_json(config, {'synthetic': False})
    write_json(registry, {})
    cli.main(['preflight', '--config', str(config), '--registry', str(registry),
              '--archive', str(tmp_path / 'unused.zip'), '--output', str(tmp_path / 'out'),
              '--backup-root', str(tmp_path / 'backup')])
    result = json.loads(capsys.readouterr().out)
    assert result['evaluation_version'] == 2
    assert result['protocol_sha256'] == make_protocol(context, 2000)['sha256']


@pytest.mark.parametrize('case', ('owned', 'foreign_config', 'foreign_identity', 'wrong_session', 'sealed'))
def test_staged_backup_status_only_finalizes_owned_unsealed_checkpoint(tmp_path, monkeypatch, case):
    import defenses.patch_screening as module
    session = tmp_path / 'out' / 'sessions' / ('a' * 32)
    session.mkdir(parents=True)
    backup = tmp_path / 'backup'
    target = backup / 'sessions' / session.name
    target.mkdir(parents=True)
    write_json(session / 'config.json', {'owned': 'protocol/UUID'})
    write_json(target / 'config.json', {'owned': 'foreign' if case == 'foreign_config' else 'protocol/UUID'})
    write_json(session / 'status.json', {'state': 'completed', 'finished_utc': 'synthetic'})
    (session / 'results.zip').write_bytes(b'synthetic archive stub; packaging separately tested')
    write_json(session / 'final_manifest.json', {'sha256': {
        name: file_digest(session / name) for name in ('config.json', 'status.json')}})
    cells = [{'run': str(tmp_path / f'eval-{i}'), 'scenario': f'synthetic-{i}',
              'defense_index': 0, 'manifest_sha256': f'{i:064x}'} for i in range(12)]
    checkpoint = {'state': 'identity_complete', 'cells': 12, 'active_defenses_started': False,
        'session': 'sessions/foreign' if case == 'wrong_session' else f'sessions/{session.name}',
        'identity_cells': [{k: c[k] for k in ('scenario', 'manifest_sha256')} for c in cells]}
    if case == 'foreign_identity':
        checkpoint['identity_cells'][0]['manifest_sha256'] = 'f' * 64
    write_json(target / 'status.json', checkpoint)
    if case == 'sealed':
        write_json(target / 'final_manifest.json', {'sealed': True})
    before = (target / 'status.json').read_bytes()
    result = {'screening': 'screenings/synthetic', 'report': 'reports/synthetic',
              'archive_sha256': file_digest(session / 'results.zip')}
    monkeypatch.setattr(module, 'verify_finished', lambda *args, **kwargs: result)
    monkeypatch.setattr(module, 'read_screening', lambda *args: ({}, cells))
    monkeypatch.setattr(module, 'backup_bundle', lambda *args: None)
    if case == 'owned':
        module.mirror_session(session, backup)
        assert (target / 'status.json').read_bytes() == (session / 'status.json').read_bytes()
    else:
        with pytest.raises(ValueError):
            module.mirror_session(session, backup)
        assert (target / 'status.json').read_bytes() == before
