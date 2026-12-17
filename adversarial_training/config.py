from dataclasses import dataclass,asdict
from attacks.adversarial_patch import MODELS

@dataclass(frozen=True)
class Config:
    model:str='convnext_nano'
    group:str='clean-ft-v1'
    mode:str='research'
    epochs:int=3
    train_samples:int=8192
    batch_size:int=4
    lr:float=1e-5
    weight_decay:float=.05
    seed:int=42
    amp:bool=False
    def __post_init__(self):
        if self.model not in MODELS or self.group not in ('clean-ft-v1','adversarial-ft-v1'):raise ValueError('Unknown model/group')
        if self.mode not in ('research','pilot','cuda-smoke','synthetic'):raise ValueError('Unknown mode')
        if type(self.epochs)is not int or self.epochs<1 or type(self.train_samples)is not int or self.train_samples<1:raise ValueError('Invalid sizes')
        if (self.batch_size,self.lr,self.weight_decay,self.seed)!=(4,1e-5,.05,42):raise ValueError('Unsupported protocol settings')
        if self.mode=='pilot' and (self.model!='convnext_nano' or self.epochs!=1 or self.train_samples!=512):raise ValueError('Pilot is nano/512/one epoch')
    def record(self):
        return {**asdict(self),'schedule':'constant','all_parameters':True,'flip_probability':.5,
            'attack':{'name':'pgd','steps':4,'epsilon':4/255,'alpha':1/255,'random_start':True,'restarts':1,'precision':'fp32','norm':'linf','targeted':False},
            'numerics':{'deterministic':True,'warn_only':False,'tf32':False,'cudnn_benchmark':False},
            'loss_weight':.5,'outer_forward':'single concatenated clean/adversarial; BatchNorm train; no automatic change'}
    def common(self):return {k:v for k,v in self.record().items() if k not in ('model','group')}
