"""Synthetic generated-image/toy-classifier integration, never research results."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from torch import nn
from PIL import Image
from attacks.data import dataset
from attacks.preprocessing import PixelModel, rgb_transform
from defenses.data import prepare, read_cohort
from defenses.evaluation import evaluate
from defenses.results import read_results
from defenses.preprocessing import Defense
from defenses.examples import import_examples
from training.consistency import file_digest


def fixture(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    for split,official in [('train','VisDrone2019-DET-train'),('validation','VisDrone2019-DET-val')]:
        rows=[]
        for i in range(8):
            name=f'{official}/images/{split}-{i}.png'
            path=root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(16,16),(40+i*20,80,100)).save(path)
            for label in (0,1):
                rows.append({'image':name,'box':[1,1,15,15],'label':label,'line':label+1})
        (root/f'{split}.json').write_text(json.dumps(rows))
    return root/'train.json',root/'validation.json'


def run_smoke(output):
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        train,val=fixture(tmp)
        cohort=prepare(train,val,output,target=5,synthetic=True)
        records,selection=read_cohort(cohort,train,val,research=False)
        cfg={'input_size':[3,224,224],'mean':[.5]*3,'std':[.5]*3,'crop_pct':1.,'crop_mode':'center','interpolation':'bicubic'}
        with torch.random.fork_rng():
            torch.manual_seed(42)
            model=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,10))
        checkpoint=Path(tmp)/'toy.pt'
        torch.save(model.state_dict(),checkpoint)
        info={'model':'toy','synthetic':True,'checkpoint':str(checkpoint),'checkpoint_sha256':file_digest(checkpoint)}
        ds=dataset(tmp,records,rgb_transform(cfg))
        pixel=PixelModel(model,cfg)
        clean=evaluate(pixel,ds,selection,info,Defense(),output,batch_size=2)
        rgb=torch.stack([ds[i][0] for i in range(len(ds))])
        tensor=Path(tmp)/'rgb.pt'
        torch.save({'clean':rgb,'fixed':(rgb+.05).clamp(0,1),'sample_ids':[o['sample_id'] for o in selection['objects']]},tensor)
        examples=import_examples(tensor,cohort,output,{'name':'synthetic offset, not attack','targeted':False,'checkpoint_sha256':info['checkpoint_sha256']})
        fixed=evaluate(pixel,ds,selection,info,Defense('bitdepth',bits=5),output,2,'fixed-example',examples)
        for run in (clean,fixed): read_results(run,research=False)
        print(json.dumps({'synthetic_only':True,'cohort':str(cohort),'clean':str(clean),'fixed':str(fixed),'real_experiments':0},indent=2))
        return clean,fixed


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run_smoke(parser.parse_args().output)
