"""Exercise the actual historical numerical-policy guard without loading artifacts."""
import ast
from pathlib import Path
import pytest
import torch
from defenses import transfer_inputs


@pytest.mark.parametrize('device,accepted', [('cuda', True), ('cuda:0', True), ('cpu', False)])
@pytest.mark.parametrize('bad', [None, 'deterministic_algorithms', 'cuda_matmul_allow_tf32',
                              'cudnn_allow_tf32', 'cudnn_benchmark', 'runtime'])
def test_historical_device_policy(device, accepted, bad, monkeypatch):
    # Execute the production guard, preserving its other numerical checks.
    tree = ast.parse(Path(transfer_inputs.__file__).read_text())
    guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                 and any(isinstance(n, ast.Constant)
                         and n.value == 'Incompatible historical deterministic/FP32 settings'
                         for n in ast.walk(node)))
    code = compile(ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[])),
                   transfer_inputs.__file__, 'exec')
    timing = dict(device=device, deterministic_algorithms=True, cuda_matmul_allow_tf32=False,
                  cudnn_allow_tf32=False, cudnn_benchmark=False)
    if bad and bad != 'runtime': timing[bad] = not timing[bad]
    monkeypatch.setattr(torch.version, 'cuda', '13.0')
    namespace = dict(torch=torch, timing=timing, synthetic=False,
                     cell_cfg={'provenance': {'cuda_runtime': '12.0' if bad == 'runtime' else '13.0'}})
    if accepted and bad is None:
        exec(code, namespace)
    else:
        with pytest.raises(ValueError, match='Incompatible historical deterministic/FP32 settings'):
            exec(code, namespace)
