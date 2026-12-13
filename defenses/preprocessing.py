"""FP32 RGB transforms; see docs/defense_preprocessing.md for exact definitions."""
from dataclasses import dataclass, asdict
import io
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image, features, __version__ as pillow_version


@dataclass(frozen=True)
class Defense:
    name: str = 'identity'
    kernel_size: int | None = None
    sigma: float | None = None
    bits: int | None = None
    quality: int | None = None

    def __post_init__(self):
        fields = {'identity': (), 'gaussian': ('kernel_size','sigma'), 'median': ('kernel_size',),
                  'bitdepth': ('bits',), 'jpeg': ('quality',)}
        if self.name not in fields:
            raise ValueError('Unknown defense')
        for key in ('kernel_size','sigma','bits','quality'):
            if (getattr(self,key) is not None) != (key in fields[self.name]):
                raise ValueError('Missing or extraneous defense parameters')
        if self.kernel_size is not None and (type(self.kernel_size) is not int or self.kernel_size not in (3,5)):
            raise ValueError('kernel_size must be 3 or 5')
        if self.sigma is not None and (isinstance(self.sigma,bool) or not math.isfinite(self.sigma)
                or self.sigma <= 0 or not math.isfinite(2*self.sigma*self.sigma) or 2*self.sigma*self.sigma == 0):
            raise ValueError('sigma must be positive finite')
        if self.bits is not None and (type(self.bits) is not int or not 1 <= self.bits <= 8):
            raise ValueError('bits must be in 1..8')
        if self.quality is not None and (type(self.quality) is not int or not 1 <= self.quality <= 100):
            raise ValueError('quality must be in 1..100')

    def record(self):
        return {**asdict(self), 'pillow': pillow_version, 'jpeg_codec': features.version_codec('jpg'),
                'jpeg_settings': {'mode':'RGB', 'subsampling':0, 'optimize':False, 'progressive':False}}


GRID = [Defense()] + [Defense('gaussian', k,s) for k,s in ((3,.5),(3,.8),(5,1.),(5,1.5))] + [
    Defense('median',k) for k in (3,5)] + [Defense('bitdepth',bits=b) for b in (7,6,5,4)] + [
    Defense('jpeg',quality=q) for q in (95,85,75,50)]


def validate_rgb(x):
    if (x.ndim != 4 or x.shape[0] < 1 or x.shape[1] != 3 or min(x.shape[2:]) < 1
            or x.dtype != torch.float32 or not torch.isfinite(x).all() or x.min()<0 or x.max()>1):
        raise ValueError('Expected nonempty finite FP32 NCHW RGB [0,1]')


def transform(x, config):
    validate_rgb(x)
    if config.name == 'identity':
        return x.clone()
    if config.name == 'bitdepth':
        levels = 2**config.bits-1
        return torch.round(x*levels)/levels
    if config.name == 'jpeg':
        out = []
        for sample in x.detach().cpu():
            pixels = np.rint(sample.permute(1,2,0).numpy()*255).astype(np.uint8)
            stream = io.BytesIO()
            Image.fromarray(pixels).save(stream, format='JPEG', quality=config.quality,
                                        subsampling=0, optimize=False, progressive=False)
            stream.seek(0)
            with Image.open(stream) as image:
                out.append(torch.from_numpy(np.array(image.convert('RGB'),copy=True)).permute(2,0,1).float()/255)
        return torch.stack(out).to(x.device)
    k = config.kernel_size
    if min(x.shape[-2:]) <= k//2:
        raise ValueError('Reflection padding requires spatial dimension > kernel radius')
    padded = F.pad(x,(k//2,)*4,mode='reflect')
    if config.name == 'median':
        windows = padded.unfold(2,k,1).unfold(3,k,1).flatten(-2)
        # CUDA median(dim) also computes indices and rejects strict deterministic
        # mode. Stable sorting preserves the same odd-window order statistic,
        # including ties, without invoking that nondeterministic median kernel.
        return torch.sort(windows, dim=-1, stable=True).values[..., k*k//2]
    t = torch.arange(k,device=x.device,dtype=torch.float64)-k//2
    kernel = torch.exp(-t.square()/(2*config.sigma*config.sigma))
    kernel = kernel/kernel.sum()
    weights = (kernel[:,None]*kernel[None,:]).to(x.dtype).expand(3,1,k,k)
    return F.conv2d(padded,weights,groups=3).clamp(0,1)


class DefendedModel(nn.Module):
    def __init__(self, pixel_model, defense):
        super().__init__()
        self.pixel_model, self.defense = pixel_model, defense

    def forward(self, rgb):
        return self.pixel_model(transform(rgb,self.defense))
