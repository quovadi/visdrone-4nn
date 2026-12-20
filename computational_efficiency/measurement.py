"""Wall-clock boundaries include original filter validation and CPU JPEG transfers."""
import contextlib
import subprocess
import time
import numpy as np
import torch
from defenses.preprocessing import GRID,transform,validate_rgb
from defenses.patch_evaluation import model_fingerprint


def telemetry():
    try:
        cmd=['nvidia-smi','--query-gpu=index,uuid,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used','--format=csv,noheader,nounits']
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=5,check=True)
        return {'raw':p.stdout.strip(),'query':cmd[1]}
    except (OSError,subprocess.SubprocessError) as e:return {'unavailable':str(e)}

def sync(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)

def stats(values):
    a=np.asarray(values,dtype=float)
    return {'mean_ms':float(a.mean()),'p50_ms':float(np.percentile(a,50)),
            'p95_ms':float(np.percentile(a,95)),'p99_ms':float(np.percentile(a,99)),
            'std_ms':float(a.std(ddof=1)) if len(a)>1 else 0.}

def measured(call,device):
    sync(device);start=time.perf_counter();out=call();sync(device)
    return out,(time.perf_counter()-start)*1000

def validate_logits(logits,n):
    if logits.shape!=(n,10) or not torch.isfinite(logits).all():raise ValueError('Invalid logits')

def run_block(model,cache,cell,device,*,warmup=100):
    """Four independent passes, same object order; no sum substituted for combined."""
    if model.training:raise ValueError('Expected model.eval()')
    if any(p.dtype!=torch.float32 for p in model.parameters() if p.is_floating_point()):raise ValueError('Model weights must remain FP32')
    before=model_fingerprint(model);original=cache.clone();b=cell['batch_size']
    if cache.dtype!=torch.float32 or len(cache)%b:raise ValueError('Invalid cache/batch size')
    validate_rgb(cache)
    defense=None if cell['defense'] is None else GRID[cell['defense']]
    def apply(x):return x if defense is None else transform(x,defense)
    def classify(x):
        with torch.autocast(device_type=torch.device(device).type,dtype=torch.float16,enabled=cell['precision']=='fp16'):
            return model(x)
    def combined(x):return classify(apply(x))
    def batch(i):return cache[i:i+b].to(device,dtype=torch.float32)
    timings={k:[] for k in ('defense','classifier','combined')};pred=[];dtypes=set()
    started=time.perf_counter();tele_before=telemetry()
    with torch.inference_mode(),torch.autocast(device_type=torch.device(device).type,enabled=False):
        x=batch(0)
        for _ in range(warmup):combined(x)
        sync(device)
        del x
        if torch.device(device).type=='cuda':
            base={'allocated':torch.cuda.memory_allocated(device),'reserved':torch.cuda.memory_reserved(device)}
            torch.cuda.reset_peak_memory_stats(device)
        else:base={'allocated':0,'reserved':0}
        # Host->GPU batch transfer is outside timers. Input already resident at call.
        for i in range(0,len(cache),b):
            x=batch(i);snapshot=x.detach().cpu().clone()
            out,ms=measured(lambda:combined(x),device);timings['combined'].append(ms)
            validate_logits(out,len(x));dtypes.add(str(out.dtype));pred.extend(out.argmax(1).cpu().tolist())
            if not torch.equal(x.detach().cpu(),snapshot):raise ValueError('Input mutated')
            del out,x,snapshot
        if torch.device(device).type=='cuda':
            peak={'allocated':torch.cuda.max_memory_allocated(device),'reserved':torch.cuda.max_memory_reserved(device)}
        else:peak=dict(base)
        for i in range(0,len(cache),b):
            x=batch(i);transformed,ms=measured(lambda:apply(x),device);timings['defense'].append(ms)
            validate_rgb(transformed)
            if transformed.shape!=x.shape:raise ValueError('Defense shape changed')
            out,ms=measured(lambda:classify(transformed),device);timings['classifier'].append(ms)
            validate_logits(out,len(x));del out,transformed,x
        # All raw batches resident for continuous pass; no disk/H2D or intermediate sync.
        # 1024 FP32 224x224 crops require ~588 MiB on GPU.
        gpu=cache.to(device);sync(device);start=time.perf_counter()
        for i in range(0,len(gpu),b):out=combined(gpu[i:i+b])
        sync(device);seconds=time.perf_counter()-start;del gpu,out
    if before!=model_fingerprint(model) or not torch.equal(original,cache):raise ValueError('Model/cache mutated')
    return {'raw_ms':timings,'summary':{k:stats(v) for k,v in timings.items()},
        'continuous_seconds':seconds,'throughput':len(cache)/seconds,'predictions':pred,
        'output_dtypes':sorted(dtypes),'input_dtype':'torch.float32','defense_dtype':'torch.float32',
        'autocast':cell['precision']=='fp16','memory_base':base,'memory_peak':peak,
        'memory_increment':{k:peak[k]-base[k] for k in base},'telemetry_before':tele_before,
        'telemetry_after':telemetry(),'elapsed_seconds':time.perf_counter()-started,'model_unchanged':True}

def validate_block(row,n):
    b=row['batch_size']
    if len(row['predictions'])!=n or any(type(p)!=int or not 0<=p<10 for p in row['predictions']):raise ValueError('Prediction coverage')
    for key in ('defense','classifier','combined'):
        values=row['raw_ms'][key]
        if len(values)!=n//b or any(not np.isfinite(v) or v<0 for v in values) or row['summary'][key]!=stats(values):raise ValueError('Timing statistics mismatch')
    if not np.isfinite(row['continuous_seconds']) or row['continuous_seconds']<=0 or row['throughput']!=n/row['continuous_seconds']:raise ValueError('Throughput mismatch')
    if row['precision'] not in ('fp32','fp16') or row['autocast']!=(row['precision']=='fp16'):raise ValueError('Autocast policy mismatch')
    for k in ('allocated','reserved'):
        if row['memory_peak'][k]<row['memory_base'][k] or row['memory_increment'][k]!=row['memory_peak'][k]-row['memory_base'][k]:raise ValueError('Invalid memory accounting')
    if row['input_dtype']!='torch.float32' or row['defense_dtype']!='torch.float32' or not row['model_unchanged']:raise ValueError('Numerical policy mismatch')
