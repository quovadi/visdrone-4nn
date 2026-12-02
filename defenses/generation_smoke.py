"""Synthetic generated FGSM/PGD -> streamed verification -> two-defense evaluation."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from torch import nn
from attacks.core import AttackConfig
from attacks.data import dataset
from attacks.preprocessing import PixelModel
from data.visdrone import ClassificationTransform
from defenses.smoke import fixture
from defenses.data import prepare, read_cohort
from defenses.generation import generate_examples, ShardedExamples
from defenses.evaluation import evaluate
from defenses.preprocessing import Defense
from defenses.results import read_results
from training.consistency import file_digest


def setup(root,output):
    root=Path(root)
    train,val=fixture(root)
    cohort=prepare(train,val,output,target=5,synthetic=True)
    records,subset=read_cohort(cohort,train,val,research=False)
    with torch.random.fork_rng():
        torch.manual_seed(42)
        classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,10))
    checkpoint=root/'toy.pt';torch.save(classifier.state_dict(),checkpoint)
    exclusion=root/'exclusion.json';exclusion.write_text('{}')
    info={'model':'toy','variant':'synthetic','synthetic':True,'checkpoint':str(checkpoint),
          'checkpoint_sha256':file_digest(checkpoint),'protected_paths':[str(root)],
          'input_files':{str(train):file_digest(train),str(val):file_digest(val),str(exclusion):file_digest(exclusion)}}
    pixel=PixelModel(classifier,{'mean':[.5]*3,'std':[.5]*3})
    return pixel,dataset(root,records,ClassificationTransform()),subset,info,cohort


def run_smoke(output):
    torch.set_num_threads(1)
    with TemporaryDirectory() as root:
        model,data,subset,info,_=setup(root,output)
        bundles=[];runs=[]
        for name in ('fgsm','pgd'):
            bundle=generate_examples(model,data,subset,info,AttackConfig(name,1/255,2,42),output,2,0)
            ShardedExamples(bundle,subset,info['checkpoint_sha256'],research=False)
            bundles.append(str(bundle))
            for defense in (Defense(),Defense('bitdepth',bits=5)):
                run=evaluate(model,data,subset,info,defense,output,3,'fixed-example',bundle)
                _,_,metrics=read_results(run,research=False)
                if defense.name=='identity':
                    assert metrics['baseline_clean']==metrics['defended_clean']
                    assert metrics['baseline_fixed']==metrics['defended_fixed']
                runs.append(str(run))
        print(json.dumps({'synthetic_only':True,'bundles':bundles,'evaluations':runs,'real_experiments':0},indent=2))
        return bundles,runs


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run_smoke(p.parse_args().output)
