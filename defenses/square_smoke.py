"""Synthetic CPU Square reproduction, historical comparison and five defenses."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from torch import nn
from attacks.data import selected_validation, dataset
from attacks.preprocessing import PixelModel
from attacks.square import SquareConfig
from attacks.square_evaluation import evaluate_square
from data.visdrone import ClassificationTransform
from defenses.smoke import fixture
from defenses.square_support import import_validation_subset, read_validation_cohort
from defenses.generation import generate_examples, ShardedExamples
from defenses.square_comparison import compare_history
from defenses.square_cli import SQUARE_GRID
from defenses.screening import screen, read_screening
from training.consistency import file_digest
from training.checkpoint import write_json


def setup(root,output):
    root=Path(root);_,index=fixture(root)
    records,old=selected_validation(index,42,6)
    historical=root/'historical-subset.json';write_json(historical,old)
    cohort=import_validation_subset(index,historical,output,old['index_sha256'],old['subset_sha256'],size=6,synthetic=True)
    records,subset=read_validation_cohort(cohort,index,research=False)
    classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,10))
    with torch.no_grad():
        classifier[-1].weight.zero_();classifier[-1].bias.fill_(-10);classifier[-1].bias[0]=10
    cfg={'input_size':[3,224,224],'mean':[.5]*3,'std':[.5]*3,'crop_pct':1.,'crop_mode':'center','interpolation':'bicubic'}
    checkpoint=root/'toy.pt';torch.save(classifier.state_dict(),checkpoint)
    info={'model':'toy','model_id':'toy','variant':'synthetic','synthetic':True,'checkpoint':str(checkpoint),
          'checkpoint_sha256':file_digest(checkpoint),'rgb_data_config':cfg,'validation_index':str(index),
          'input_files':{str(index):file_digest(index)},'index_files':{str(index):file_digest(index)},'protected_paths':[str(root)]}
    return PixelModel(classifier,cfg),dataset(root,records,ClassificationTransform()),subset,info,cfg,old,cohort


def run_smoke(output):
    torch.set_num_threads(1)
    with TemporaryDirectory() as root:
        model,data,subset,info,cfg,old,_=setup(root,output)
        attack=SquareConfig(4/255,4,.05,42)
        historical=evaluate_square(model,data,old,info,cfg,attack,Path(root)/'history',batch_size=2)
        bundle=generate_examples(model,data,subset,info,attack,output,2,0)
        reader=ShardedExamples(bundle,subset,info['checkpoint_sha256'],False)
        comparison=compare_history(bundle,historical,output,False)
        assert json.loads((comparison/'agreement.json').read_text())['exact_agreement']
        inventory=screen(model,data,subset,info,bundle,output,2,defenses=SQUARE_GRID)
        _,summary=read_screening(inventory,False)
        assert len(summary)==5 and [r['queries'] for r in reader.square_queries]==[4 if o['label']==0 else 1 for o in subset['objects']]
        print(json.dumps({'synthetic_only':True,'bundle':str(bundle),'comparison':str(comparison),'screening':str(inventory),'real_experiments':0},indent=2))
        return bundle,comparison,inventory


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run_smoke(p.parse_args().output)
