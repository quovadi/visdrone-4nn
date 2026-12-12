"""CPU-only SYNTHETIC CLI smoke. Builds fixtures; no model/patch optimization."""
import argparse
import json
from pathlib import Path
import zipfile
import torch
from torch import nn
from PIL import Image
from attacks.adversarial_patch import MODELS, AREAS, PatchConfig, patch_side
from attacks.patch_data import prepare_subset, read_subset, read_train
from attacks.patch_training import save_patch_image
from attacks.patch_evaluation import evaluate_patch, read_evaluation
from attacks.patch_io import new_run, finish
from attacks.preprocessing import rgb_transform, PixelModel
from attacks.data import dataset
from defenses.patch_screening import screen, verify_finished
from training.checkpoint import write_json
from training.consistency import file_digest


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([1.] + [0.] * 9))

    def forward(self, rgb):
        if torch.is_grad_enabled() or rgb.dtype != torch.float32:
            raise AssertionError('Smoke requires FP32 inference without autograd')
        return self.bias[None].expand(len(rgb), -1) + rgb.mean((1, 2, 3))[:, None] * 0


def fixtures(root, count=2):
    """Explicit fake research metadata exercises integrity, not training claims."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    images, indices = root / 'images', root / 'indices'
    indices.mkdir()
    for split, official in (('train', 'VisDrone2019-DET-train'), ('validation', 'VisDrone2019-DET-val')):
        rows = []
        for i in range(count):
            path = images / official / 'images' / f'toy-{i // 2}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                Image.new('RGB', (32, 32), (100 + i * 5, 130, 170)).save(path)
            rows.append({'image': str(path.relative_to(images)), 'box': [0, 0, 32, 32], 'label': i % 2, 'line': i + 1})
        write_json(indices / f'{split}.json', rows)
    historical = root / 'historical'
    subset = prepare_subset(indices / 'validation.json', historical, count, 42)
    records, selection = read_subset(indices / 'validation.json', subset)
    _, train = read_train(indices / 'train.json', count, 42)
    cfg = {'input_size': [3, 224, 224], 'mean': [.5] * 3, 'std': [.5] * 3,
           'crop_pct': 1., 'crop_mode': 'center', 'interpolation': 'bicubic'}
    targets, registry = {}, {'models': {}, 'patches': []}
    patch_paths = {}
    for name in MODELS:
        folder = root / 'models' / name
        folder.mkdir(parents=True)
        weights = folder / 'best_weights.pt'
        torch.save(Toy().state_dict(), weights)
        info = {'model': name, 'model_id': 'SYNTHETIC-toy', 'variant': 'baseline-v1', 'synthetic': True,
                'checkpoint': str(weights.resolve()), 'checkpoint_sha256': file_digest(weights),
                'training_metadata': {'data': {'index_sha256': {'train': file_digest(indices / 'train.json'),
                                                             'validation': file_digest(indices / 'validation.json')}}}}
        targets[name] = info
        registry['models'][name] = {'model_run': str(folder), 'checkpoint': str(weights)}
        for area in AREAS:
            optimization = PatchConfig(area).to_dict()
            run = new_run(root / 'patch-inputs', 'patches', {'source': info, 'optimization': optimization,
                'data_config': cfg, 'train_selection_sha256': train['subset_sha256']})
            write_json(run / 'train_subset.json', train)
            side = patch_side(area)
            tensor = torch.full((3, side, side), .25)
            torch.save(tensor, run / 'patch.pt')
            save_patch_image(run / 'patch.png', tensor)
            torch.save({'synthetic': True}, run / 'last_patch.pt')
            (run / 'training_loss.csv').write_text('step,loss\n')
            write_json(run / 'metadata.json', {'source_model': name, 'source_variant': 'baseline-v1', 'synthetic': True,
                'source_checkpoint_sha256': info['checkpoint_sha256'], 'area_fraction': area,
                'native_resolution': [224, 224], 'patch_side': side, 'realized_area_fraction': side**2 / 224**2,
                'train_index_sha256': train['index_sha256'], 'train_subset_sha256': train['subset_sha256'],
                'seed': 42, 'optimizer_updates': 500, 'patch_sha256': file_digest(run / 'patch.pt'), 'optimization': optimization})
            finish(run)
            patch_paths[(name, area)] = run
            registry['patches'].append(str(run))

    def loader(model_run, checkpoint, device):
        model = Toy()
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        return PixelModel(model, cfg).to(device), cfg, targets[Path(model_run).name].copy()

    evaluations = []
    data = dataset(images, records, rgb_transform(cfg))
    for target in MODELS:
        model, _, info = loader(**registry['models'][target], device='cpu')
        for source in MODELS:
            for area in AREAS:
                evaluations.append(evaluate_patch(model, data, selection, info, cfg, patch_paths[(source, area)],
                    historical, batch_size=4, placement_seed=42, subset_file_sha256=file_digest(subset)))
        del model
    original = evaluations[0]
    original_cfg, _, metrics = read_evaluation(original)
    archive = root / 'synthetic-results.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as out:
        for run in [subset.parent, *evaluations]:
            for path in sorted(run.iterdir()):
                out.write(path, str(path.relative_to(historical)))
    settings = {'synthetic': True, 'root': str(images), 'validation_index': str(indices / 'validation.json'),
        'validation_index_sha256': file_digest(indices / 'validation.json'), 'subset': str(subset),
        'subset_sha256': selection['subset_sha256'], 'subset_file_sha256': file_digest(subset), 'samples': count,
        'train_index_sha256': train['index_sha256'], 'train_subset_sha256': train['subset_sha256'], 'train_samples': count,
        'placement_seed': 42, 'batch_size': 4, 'device': 'cpu', 'kaggle_dataset': 'SYNTHETIC/no-upload',
        'required_existing': {'path': str(original), 'key': ['convnext_nano', 'convnext_nano', .05],
            'patch_sha256': original_cfg['patch_sha256'], 'metrics': {k: metrics[k] for k in
                ('clean_accuracy', 'adversarial_accuracy', 'asr', 'attack_success_count', 'clean_correct_count')}}}
    return settings, registry, archive, loader


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New empty smoke directory')
    args = parser.parse_args(argv)
    settings, registry, archive, loader = fixtures(args.output / 'fixtures')
    output, backup = args.output / 'results', args.output / 'backup'
    result = screen(settings, registry, archive, output, backup, loader=loader,
                    archive_sha256=file_digest(archive), repeats=16)
    session = next((output / 'sessions').iterdir())
    verify_finished(session)
    from defenses.patch_cli import main as verify_cli
    verify_cli(['verify', '--session', str(session)])
    assert result['cells'] == 180
    print(json.dumps({'SYNTHETIC': True, 'verified_cells': 180, 'session': str(session),
                      'archive_sha256': result['archive_sha256']}, indent=2))


if __name__ == '__main__':
    main()
