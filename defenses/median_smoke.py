"""One synthetic median evaluation, never a screening run or pretrained download."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from attacks.adversarial_patch import apply_patch, patch_side
from attacks.data import canonical_hash
from attacks.preprocessing import PixelModel
from defenses.preprocessing import Defense, transform
from defenses.patch_artifacts import verify_bundle
from defenses.patch_evaluation import evaluate, read_evaluation, model_fingerprint
from training.consistency import file_digest


def reference_median(rgb, kernel):
    """Independent CPU oracle using NumPy reflection and the central order statistic."""
    radius = kernel // 2
    padded = np.pad(rgb.detach().cpu().numpy(), ((0, 0), (0, 0), (radius, radius), (radius, radius)), mode='reflect')
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel, kernel), axis=(2, 3))
    return torch.from_numpy(np.median(windows, axis=(-2, -1)).copy())


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1., dtype=torch.float32))
        self.seen = []

    def forward(self, normalized):
        if torch.is_grad_enabled() or normalized.dtype != torch.float32:
            raise AssertionError('Expected strict FP32 inference without autograd')
        self.seen.append(normalized.detach().cpu().clone())
        mean = normalized.mean((1, 2, 3)) * self.scale
        return torch.cat(((mean + 2)[:, None], -mean[:, None], mean.new_zeros(len(mean), 8)), dim=1)


def run_evaluation(output, device, kernel=5):
    """Small synthetic crop pair through the REAL evaluate/read/seal path."""
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this check; GPU verification cannot be replaced by CPU')
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(42)
    images = torch.randint(0, 5, (2, 3, 224, 224), generator=generator).float() / 4
    patch = torch.full((3, patch_side(.05), patch_side(.05)), .75)
    objects, historical = [], []
    for i in range(len(images)):
        obj = {'sample_id': f'SYNTHETIC-median:{i}', 'image': f'VisDrone2019-DET-val/images/synthetic-{i}.png',
               'box': [0, 0, 224, 224], 'index_row': i, 'line': i + 1, 'label': 0}
        objects.append(obj)
        historical.append({**{k: obj[k] for k in ('sample_id', 'image', 'index_row', 'line')},
            'box': json.dumps(obj['box']), 'true_class': 0, 'clean_prediction': 0, 'adversarial_prediction': 0,
            'top': 17 + i, 'left': 23 + i, 'patch_side': patch_side(.05)})
    selection = {'size': len(images), 'objects': objects, 'subset_sha256': canonical_hash(objects)}
    model = PixelModel(Probe(), {'mean': [.5] * 3, 'std': [.5] * 3}).to(device)
    model.classifier.scale.grad = torch.ones_like(model.classifier.scale)
    before = model_fingerprint(model)
    data = [(x, 0) for x in images]
    run = evaluate(model, data, selection, historical, patch, .05, Defense('median', kernel), output,
                   {'synthetic': True, 'purpose': 'one median deterministic smoke', 'evaluation_version': 2}, batch_size=2)
    cfg, rows, metrics, timing = read_evaluation(run)
    verify_bundle(run, 'evaluations')
    attacked = apply_patch(images, patch, [(r['top'], r['left']) for r in historical], .05)
    # Probe sees input AFTER PixelModel normalization; compare every pixel, not only labels.
    expected = [(reference_median(x, kernel) - .5) / .5 for x in (images, attacked)]
    assert len(model.classifier.seen) == 2
    assert all(torch.equal(actual, wanted) for actual, wanted in zip(model.classifier.seen, expected))
    assert model_fingerprint(model) == before
    assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
    assert timing['deterministic_algorithms'] is True and metrics['samples'] == 2
    assert all(r['defended_clean'] == 0 and r['defended_fixed'] == 0 for r in rows)
    return {'synthetic': True, 'evaluations': 1, 'kernel_size': kernel, 'device': str(device),
            'device_name': timing['device_name'], 'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'deterministic_algorithms': True, 'warn_only': False, 'verified_samples': len(rows),
            'run': str(Path(run).resolve()), 'manifest_sha256': file_digest(Path(run) / 'run_manifest.json')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--kernel-size', type=int, choices=(3, 5), default=5)
    args = parser.parse_args(argv)
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable: this command cannot confirm GPU correctness on a CPU machine')
    torch.use_deterministic_algorithms(True)
    # Both window sizes, tied values, exact CPU/CUDA parity, repeatability.
    rgb = torch.randint(0, 5, (2, 3, 11, 13), generator=torch.Generator().manual_seed(42)).float() / 4
    for kernel in (3, 5):
        x = rgb.to(args.device)
        before = x.clone()
        expected = reference_median(rgb, kernel)
        for _ in range(3):
            result = transform(x, Defense('median', kernel))
            assert torch.equal(result.cpu(), expected) and torch.equal(x, before)
    print(json.dumps(run_evaluation(args.output, args.device, args.kernel_size), indent=2))


if __name__ == '__main__':
    main()
