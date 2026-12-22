"""CPU-only timing boundaries, protocol, provenance, immutable resume units."""
import copy
import json
from pathlib import Path
import pytest
import torch
from attacks.data import canonical_hash
from computational_efficiency import protocol,storage
from computational_efficiency.measurement import run_block,stats,validate_block
from computational_efficiency.runner import check_parity,ParityError,resolve,estimate
from computational_efficiency.report import relative,pareto


def toy():
    from attacks.preprocessing import PixelModel
    return PixelModel(torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,10)),{'mean':[.5]*3,'std':[.2]*3}).eval()


def test_grid_order():
    cells=protocol.combinations()
    assert len(cells)==288 and sum(not c['diagnostic'] for c in cells)==272
    assert len({canonical_hash(c) for c in cells})==288
    assert protocol.schedule()==protocol.schedule()
    main=[r for r in protocol.schedule() if r['position']=='main']
    assert len(main)==864 and sum(not c['diagnostic'] for c in main)==816
    assert len(protocol.pilot_schedule())==128
    for a in protocol.MODELS:
        for rep in range(3):
            seq=[r for r in main if r['model']==a and r['repetition']==rep]
            assert len(seq)==72
    assert protocol.SPEC['samples']==256 and protocol.SPEC['warmup']==50

@pytest.mark.parametrize('defense',[None,0,1,6,14])
def test_cpu_measurement_state(defense):
    torch.manual_seed(42);model=toy();before=copy.deepcopy(model.state_dict());x=torch.rand(8,3,12,12);original=x.clone()
    cell={'defense':defense,'batch_size':4,'precision':'fp32'}
    result=run_block(model,x,cell,'cpu',warmup=2);validate_block({**cell,**result},8)
    assert len(result['raw_ms']['combined'])==2 and result['throughput']>0
    assert torch.equal(original,x) and all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    assert result['output_dtypes']==['torch.float32']
    assert result['memory_peak']=={'allocated':0,'reserved':0}


def test_jpeg_in_wall_clock(monkeypatch):
    import computational_efficiency.measurement as m
    calls=[];clock=[0.]
    def sync(device):calls.append('sync')
    def call():calls.append('cpu-jpeg-transfers');clock[0]+=0.025;return 'output'
    monkeypatch.setattr(m,'sync',sync);monkeypatch.setattr(m.time,'perf_counter',lambda:clock[0])
    out,ms=m.measured(call,'cuda')
    assert out=='output' and ms==25 and calls==['sync','cpu-jpeg-transfers','sync']


def test_stats_and_relative():
    v=stats([1,2,3,4]);assert v['mean_ms']==2.5 and v['p50_ms']==2.5
    b={'summary':{'combined':{'mean_ms':2}},'throughput':100}
    m={'summary':{'combined':{'mean_ms':4}},'throughput':50}
    assert relative(m,b)=={'latency_overhead':1,'throughput_change':-.5,'fps_relative':30}
    assert pareto([{'clean_accuracy':.8,'robustness':.5,'latency_ms':2},{'clean_accuracy':.7,'robustness':.4,'latency_ms':3}])==[True,False]


def test_parity_and_fp16():
    objects=[{'sample_id':'a','label':0},{'sample_id':'b','label':1}]
    catalogue={'historical_predictions':{'outside':9,'b':1,'a':0},'defense_parity':{}}
    c={'precision':'fp32','group':'baseline-v1','defense':None,'batch_size':4}
    value={'predictions':[0,2]}
    with pytest.raises(ParityError) as error:check_parity(c,value,[0,1],catalogue,objects)
    assert error.value.mismatches==[{'sample_id':'b','expected':1,'actual':2}]
    check_parity({**c,'precision':'fp16'},value,[0,1],catalogue,objects)
    assert value['fp32_agreement']==.5
    check_parity({**c,'defense':6},value,[0,1],catalogue,objects)
    assert value['historical_parity']=='unavailable'


def test_mapping(tmp_path):
    assert resolve('/old/x',{'/old':str(tmp_path)})==tmp_path/'x'
    with pytest.raises(ValueError):resolve('/old/a/x',{'/old':str(tmp_path),'/old/a':str(tmp_path)})
    with pytest.raises(ValueError):resolve('/old/../escape',{'/old':str(tmp_path)})


def fixture_run(tmp_path):
    run=tmp_path/'run';run.mkdir();d={'samples':8};p={'descriptor':d,'sha256':canonical_hash(d)}
    (run/'protocol.json').write_text(json.dumps(p));(run/'mode.json').write_text(json.dumps({'mode':'smoke'}))
    c={'defense':None,'batch_size':4,'precision':'fp32'}
    value=run_block(toy(),torch.rand(8,3,12,12),c,'cpu',warmup=1)
    row={**c,**value,'key':'a'*64,'protocol_sha256':p['sha256'],'mode':'smoke'}
    storage.publish_block(run,row['key'],row);return run,row


def test_atomic_backup_relocation_and_integrity(tmp_path):
    run,row=fixture_run(tmp_path);storage.verify_run(run)
    with pytest.raises(FileExistsError):storage.publish_block(run,row['key'],row)
    sha=storage.backup(run,tmp_path/'backup');storage.verify(tmp_path/'backup',sha);storage.verify_run(tmp_path/'backup')
    assert storage.archive(tmp_path/'backup',tmp_path/'portable.tar.gz')
    (tmp_path/'backup/blocks'/row['key']/'block.json').write_text('{}')
    with pytest.raises(ValueError):storage.verify(tmp_path/'backup',sha)


def test_atomic_failure_and_incomplete(tmp_path,monkeypatch):
    run,row=fixture_run(tmp_path)
    (run/'completed.json').write_text(json.dumps({'mode':'smoke','required_keys':['b'*64]}))
    with pytest.raises(ValueError,match='Missing completed'):storage.verify_run(run)
    def fail(p):raise OSError('disk full')
    monkeypatch.setattr(storage,'seal',fail)
    with pytest.raises(OSError):storage.publish_block(run,'c'*64,row)
    assert not (run/'blocks'/('c'*64)).exists()


def test_pilot_budget():
    pilot=[{**c,'pilot_timing':{'steady':40 if c['defense']==6 else 2,'setup':1,'switch':.1}} for c in protocol.pilot_schedule()]
    e=estimate(pilot,20)
    expensive=sum(r['defense'] in (5,6) for r in protocol.schedule())
    assert e['blocks']==976 and e['weighted_block_seconds']==expensive*40+(976-expensive)*2
    assert e['setup_and_verification_seconds']==148 and e['within_budget']
    for row in pilot:row['pilot_timing']['steady']=40
    assert not estimate(pilot,20)['within_budget']
    with pytest.raises(ValueError,match='Incomplete'):estimate(pilot[:-1],20)


def test_different_precision_order():
    from computational_efficiency.report import method_series
    rows=[{**m,'value':i,'repetition':0} for i,m in enumerate(protocol.methods('tinyvit'))]
    fp32=method_series('tinyvit',[dict(r,precision='fp32') for r in rows],'value')
    fp16=method_series('tinyvit',[dict(r,precision='fp16') for r in reversed(rows)],'value')
    assert fp32==fp16 and fp32[0][:3]==list(protocol.GROUPS)
    assert fp32[0][-1]=='JPEG Q50' and fp32[1][-1]==[len(rows)-1]


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Requires actual CUDA')
def test_cuda_fp16_fp32_filters():
    model=toy().cuda();x=torch.rand(8,3,224,224)
    for precision in ('fp32','fp16'):
        for defense in (None,0,6,14):
            c={'precision':precision,'defense':defense,'batch_size':4}
            r=run_block(model,x,c,'cuda',warmup=1);validate_block({**c,**r},8)


def test_historical_reader_identity_rejection(tmp_path):
    from adversarial_training import storage as s7
    from computational_efficiency.inputs import historical_stage7
    p=s7.create(tmp_path,'evaluations',{'identity':{'checkpoint_sha256':'old','model':'convnext_nano','group':'baseline-v1'},'square':False,'cohort_sha256':canonical_hash([])})
    s7.seal(p)
    with pytest.raises(ValueError,match='identity mismatch'):
        historical_stage7(p,[],{'checkpoint_sha256':'other','model':'convnext_nano','group':'baseline-v1'})


def test_approval_and_protocol_rejection(tmp_path,monkeypatch):
    from computational_efficiency import runner
    with pytest.raises(ValueError,match='Protocol hash'):
        runner.execute({'descriptor':{},'sha256':'bad'},{},tmp_path,tmp_path,'benchmark')
    monkeypatch.setattr(runner,'verify_runtime',lambda p:None)
    d={'inputs':{}}
    with pytest.raises(ValueError,match='approve-pilot'):
        runner.execute({'descriptor':d,'sha256':canonical_hash(d)},{},tmp_path/'inputs',tmp_path/'outputs','benchmark')


def test_relocation_cohort_roundtrip(tmp_path):
    from adversarial_training.smoke import fixtures
    from computational_efficiency.inputs import relocated_cohorts
    from adversarial_training import cohorts
    # Original semantic verifier is invoked with explicit SHA-verified new index paths;
    # fixtures are synthetic and therefore rejected by its research gate.
    bundle,_,_,_,_,_=fixtures(tmp_path/'inputs')
    cfg=__import__('adversarial_training.storage',fromlist=['verify']).verify(bundle)
    import shutil
    relocated=tmp_path/'indices';relocated.mkdir()
    paths={}
    for name in ('train','validation'):
        p=relocated/(name+'.json');shutil.copyfile(cfg[name+'_index'],p);paths[name]=str(p)
    with pytest.raises(ValueError,match='Synthetic cohorts'):
        relocated_cohorts(bundle,paths)
    Path(paths['validation']).write_text('changed')
    with pytest.raises(ValueError,match='Relocated frozen'):
        relocated_cohorts(bundle,paths)


def test_interruption_resume_skips_committed_blocks(tmp_path,monkeypatch):
    from computational_efficiency import runner,inputs
    from computational_efficiency.measurement import run_block as real_measure
    cells=[{'model':'convnext_nano','group':'baseline-v1','defense':d,'batch_size':4,'precision':'fp32','diagnostic':False} for d in (6,14)]
    monkeypatch.setattr(runner,'combinations',lambda:cells)
    monkeypatch.setattr(protocol,'combinations',lambda:cells)
    monkeypatch.setattr(runner,'runtime_record',lambda d:{'synthetic_cpu_test':True})
    model=toy();cfg={'test':True};info={'checkpoint_sha256':'test'}
    monkeypatch.setattr(inputs,'load',lambda *a,**k:(model,cfg,info))
    monkeypatch.setattr(inputs,'cache_rgb',lambda *a:torch.ones(8,3,224,224)*.5)
    monkeypatch.setattr(runner,'check_parity',lambda *a:None)
    d={'samples':8,'timing_cohort':{'positions':list(range(8))},'objects':[{'sample_id':str(i),'label':0} for i in range(8)],'inputs':{},'catalogue':{'convnext_nano':{'baseline-v1':{'identity':info,'preprocessing':cfg,'parameters':1,'checkpoint_bytes':1}}}}
    p={'descriptor':d,'sha256':canonical_hash(d)};seen=[];fail=[True]
    def measure(m,x,c,device,**kwargs):
        seen.append(c['defense'])
        if c['defense']==14 and fail[0]:raise OSError('synthetic interruption')
        return real_measure(m,x[:,:,:12,:12],c,'cpu',warmup=1)
    monkeypatch.setattr(runner,'run_block',measure)
    with pytest.raises(OSError):runner._execute(p,{},tmp_path,tmp_path/'out','smoke',_device='cpu')
    run=next((tmp_path/'out/runs').iterdir());storage.verify_run(run)
    sha=storage.backup(run,tmp_path/'snapshot');storage.verify(tmp_path/'snapshot',sha)
    assert seen.count(6)==1
    abandoned=storage.new(run,'sessions');(abandoned/'prefix.json').write_text('{}')
    fail[0]=False
    runner._execute(p,{},tmp_path,tmp_path/'out','smoke',run=run,_device='cpu')
    assert seen.count(6)==1 and seen.count(14)==2
    storage.verify(abandoned)
    assert json.loads((abandoned/'interrupted_recovery.json').read_text())['status']=='interrupted'
    assert (run/'completed.json').exists()
    storage.verify_run(run)


def test_readonly_report_figures(tmp_path,monkeypatch):
    from computational_efficiency.report import build
    run,row=fixture_run(tmp_path)
    import shutil
    shutil.rmtree(run/'blocks')
    catalog={'identity':{'checkpoint_sha256':'test'},'parameters':1,'checkpoint_bytes':1,'historical_metrics':{'synthetic_known_threat':{'clean':{'accuracy':.875},'adversarial':{'accuracy':.25}}},'patch_metrics':{}}
    d={'samples':8,'catalogue':{'convnext_nano':{g:catalog for g in protocol.GROUPS}}}
    p={'descriptor':d,'sha256':canonical_hash(d)};(run/'protocol.json').write_text(json.dumps(p))
    cells=[]
    for rep in range(3):
        for g in protocol.GROUPS:
            c={**row,'model':'convnext_nano','group':g,'position':'main','diagnostic':False,'repetition':rep,'checkpoint_sha256':'test','parameters':1,'checkpoint_bytes':1,'clean_accuracy':.5,'fp32_agreement':1.,'historical_parity':'passed','mode':'benchmark','protocol_sha256':p['sha256']}
            c['key']=canonical_hash([rep,g]);storage.publish_block(run,c['key'],c);cells.append(c)
    monkeypatch.setattr(protocol,'schedule',lambda:cells)
    (run/'completed.json').write_text(json.dumps({'mode':'benchmark','required_keys':[c['key'] for c in cells]}))
    result=build(run,tmp_path/'out');storage.verify(result)
    assert (result/'summary.csv').exists() and len(list(result.glob('*.png')))==18 and len(list(result.glob('*.pdf')))==18
    points=json.loads((result/'pareto_points.json').read_text())
    assert len(points)==9 and all(p['clean_accuracy']==.875 and p['timing_clean_accuracy']==.5 for p in points)

def test_timing_cohort_is_ordered_reproducible_and_bound():
    import random
    objects=[{'sample_id':str(i),'label':i%10,'image':str(i%349)} for i in range(1024)]
    original=copy.deepcopy(objects)
    cohort=protocol.timing_cohort(objects)
    assert original==objects and cohort==protocol.timing_cohort(objects)
    expected=sorted(random.Random(42).sample(range(1024),256))
    assert cohort['positions']==expected and len(set(cohort['sample_ids']))==256
    assert cohort['sha256']==canonical_hash([objects[i] for i in expected])
    assert cohort['source_images']==len({objects[i]['image'] for i in expected})
    assert sum(cohort['class_counts'].values())==256
    with pytest.raises(ValueError):protocol.verify_timing({'spec':{'version':1}})


def test_verify_rejects_replaced_timing_selection(monkeypatch):
    from adversarial_training import cohorts
    objects=[{'sample_id':str(i),'label':i%10,'image':str(i%349)} for i in range(1024)]
    digest=canonical_hash(objects)
    monkeypatch.setattr(cohorts,'EVAL_SHA',digest)
    descriptor={'spec':protocol.SPEC,'samples':256,'objects':objects,
                'cohort_sha256':digest,'timing_cohort':protocol.timing_cohort(objects)}
    protocol.verify_timing(descriptor)
    descriptor['timing_cohort']['sample_ids'].reverse()
    with pytest.raises(ValueError,match='timing cohort'):
        protocol.verify_timing(descriptor)


def test_chunked_benchmark_snapshot_resume(tmp_path,monkeypatch):
    from computational_efficiency import runner,inputs
    import shutil
    model=toy(); cfg={'toy':True}; info={'checkpoint_sha256':'test'}
    objects=[{'sample_id':str(i),'label':0} for i in range(4)]
    d={'objects':objects,'samples':4,'inputs':{},'timing_cohort':{'positions':list(range(4))},
       'catalogue':{'tinyvit':{'baseline-v1':{'identity':info,'preprocessing':cfg,
                                              'parameters':1,'checkpoint_bytes':1}}}}
    contract={'descriptor':d,'sha256':canonical_hash(d)}
    cells=[dict(model='tinyvit',group='baseline-v1',defense=None,batch_size=4,precision='fp32',
                diagnostic=False,position='main',repetition=i,key=canonical_hash(i)) for i in range(3)]
    for module in (runner,protocol):
        monkeypatch.setattr(module,'schedule',lambda:cells)
        monkeypatch.setattr(module,'pilot_schedule',lambda:cells[:1])
    monkeypatch.setattr(runner,'estimate',lambda rows,seconds:{'within_budget':True,'count':len(rows)})
    monkeypatch.setattr(runner,'runtime_record',lambda device:{'toy':True})
    monkeypatch.setattr(inputs,'load',lambda *args:(model,cfg,info))
    monkeypatch.setattr(inputs,'cache_rgb',lambda *args:torch.ones(4,3,224,224))
    monkeypatch.setattr(runner,'check_parity',lambda *args:None)
    seen=[]
    def measure(m,x,c,device,**kwargs):
        if c['position']=='main':seen.append(c['key'])
        return run_block(m,x[:,:,:8,:8],c,'cpu',warmup=1)
    monkeypatch.setattr(runner,'run_block',measure)
    def execute(mode,**kwargs):
        return runner._execute(contract,{},tmp_path,tmp_path/'out',mode,_device='cpu',**kwargs)
    pilot=execute('pilot')
    seen.clear()
    run=execute('benchmark',max_new_blocks=1,pilot=pilot)
    assert json.loads((run/'paused.json').read_text())['remaining_blocks']==2
    assert not (run/'completed.json').exists()
    snapshot=tmp_path/'snapshot'
    sha=storage.backup(run,snapshot)
    shutil.rmtree(pilot);shutil.rmtree(run)
    storage.verify(snapshot,sha);storage.verify_run(snapshot)
    shutil.copytree(snapshot,run);(run/'manifest.json').unlink()
    runner.verify_pilot(run/'pilot',contract)
    execute('benchmark',run=run,max_session_minutes=0.00001)
    assert json.loads((run/'paused.json').read_text())['remaining_blocks']==1
    execute('benchmark',run=run,max_new_blocks=1)
    execute('benchmark',run=run,max_new_blocks=1)
    assert seen==[c['key'] for c in cells]
    assert (run/'completed.json').exists() and not (run/'paused.json').exists()
    storage.verify_run(run)


def test_pilot_source_compatibility_is_exact():
    from computational_efficiency.session_compat import SOURCE_PAIRS,compatible_source
    from training.consistency import file_digest
    for name,(old,new) in SOURCE_PAIRS.items():
        assert file_digest(Path(name))==new and compatible_source(name,old,new)
        assert not compatible_source(name,old,'modified')
