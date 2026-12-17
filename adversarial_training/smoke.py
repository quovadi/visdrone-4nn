"""Tiny CPU-only fixtures; never a source of research weights."""
import json
from pathlib import Path
import torch
from torch import nn
from PIL import Image
from attacks.patch_data import prepare_subset
from attacks.data import selected_validation,canonical_hash
from attacks.preprocessing import PixelModel
from training.checkpoint import write_json
from training.consistency import file_digest
from adversarial_training import cohorts,storage
from adversarial_training.config import Config
from adversarial_training.training import train

class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(3,4,1);self.bn=nn.BatchNorm2d(4);self.fc=nn.Linear(4,10)
    def forward(self,x):return self.fc(self.bn(self.conv(x)).mean((2,3)))

def fixtures(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);indices=root/'indices';indices.mkdir();images=root/'images'
    for split,count in [('train',8),('validation',16)]:
        rows=[];official='VisDrone2019-DET-train' if split=='train' else 'VisDrone2019-DET-val'
        for i in range(count):
            image=f'{official}/images/{i//2}.png';path=images/image;path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():Image.new('RGB',(16,16),(70+i,120,160)).save(path)
            rows.append(dict(image=image,box=[0,0,16,16],label=i%2,line=i+1))
        write_json(indices/f'{split}.json',rows)
    subset=prepare_subset(indices/'validation.json',root/'historical',2,42)
    ev=json.loads(subset.read_text());_,population=selected_validation(indices/'validation.json',42)
    excluded={o['image'] for o in ev['objects']};selected=[o for o in population['objects'] if o['image'] not in excluded][:2]
    square=root/'square.json';write_json(square,{'objects':selected,'index_sha256':population['index_sha256'],'subset_sha256':canonical_hash(selected)})
    bundle=cohorts.prepare(indices/'train.json',indices/'validation.json',subset,square,root/'prepared',size=4,dev_size=2,synthetic=True)
    cfg={'input_size':[3,224,224],'mean':[.5]*3,'std':[.5]*3,'crop_pct':1.,'crop_mode':'center','interpolation':'bicubic'}
    weights=root/'baseline.pt';torch.manual_seed(7);torch.save(Toy().state_dict(),weights)
    info={'model':'convnext_nano','model_id':'SYNTHETIC_Toy','variant':'baseline-v1','checkpoint_sha256':file_digest(weights),
          'training_metadata':{'data':{'index_sha256':{'train':file_digest(indices/'train.json'),'validation':file_digest(indices/'validation.json')}}}}
    def loader(model_run,checkpoint,device):
        model=Toy();model.load_state_dict(torch.load(checkpoint,weights_only=True));return PixelModel(model,cfg).to(device),cfg,info.copy()
    entry={'model_run':str(root),'checkpoint':str(weights)}
    return bundle,images,cfg,info,entry,loader

def run(output):
    output=Path(output);bundle,root,cfg,info,entry,loader=fixtures(output.parent/(output.name+'-synthetic-inputs'))
    _,objects=cohorts.verify(bundle)
    results=[]
    for group in ('clean-ft-v1','adversarial-ft-v1'):
        config=Config(group=group,mode='synthetic',epochs=1,train_samples=4)
        contract={'configuration':config.record(),'synthetic':True,'baseline':info,'preprocessing':cfg,'inputs':{},
            'cohorts_sha256':file_digest(bundle/'manifest.json'),'catalog':{},'runtime':{},'implementation':{}}
        result=train(config,contract,objects,root,entry,output,device='cpu',loader=loader)
        results.append(str(result))
    if file_digest(Path(entry['checkpoint']))!=info['checkpoint_sha256']:raise ValueError('Synthetic baseline changed')
    return {'synthetic':True,'runs':results,'research_authorized':False}
