"""Explicit, pending empirical bridge; never a general version-check bypass."""
def original_runtime(recorded, current):
    if recorded == current:
        return {'historical': recorded, 'current': current, 'identity_parity_required': True}
    expected = {'torch':'2.11.0+cu130','torchvision':'0.26.0+cu130','timm':'1.0.30'}
    destination = {**expected, 'timm':'1.0.22'}
    if recorded != expected or current != destination:
        raise ValueError('Original classifier numerical runtime differs: unsupported bridge')
    return {'historical': recorded, 'current': current, 'identity_parity_required': True,
            'bridge':'timm-1.0.30-to-1.0.22', 'unrecorded_historical':['numpy','Pillow']}
