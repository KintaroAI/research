"""F245. Measure ordinary loss, distant names and speed with one deployed reader."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
import torch
import triton

import audit240
import audit242
import audit245
from crossed_graph import digest, write
import path_adapt as adapt
import path_prefill as prefill
import path_transfer as transfer

frozen, scatter, shift = prefill.frozen, prefill.scatter, prefill.shift
key, src = prefill.key, prefill.src
T, SEEDS, ARMS = prefill.T, scatter.SEEDS, prefill.ARMS
SPEC = frozen.HERE.parent/'tasks/00233-path-combined.json'
F240 = '028560ac657645c87aff3fb4cdc17ff45de203e7ec7f3c451bcccb76c4238bcc'
F241 = '7b04959282054987a834d24286cd4e11cb730c6545716ef5e207d7059eca15a4'
F242 = '65ec3558b893e54ac8cb988458c8493b9434fce3c6a8a36059e89833db4de132'
REFERENCES = (adapt.recent.F231,adapt.F238,F240,F241,F242)
SPECS = (adapt.tune.SPEC,adapt.recent.SPEC,prefill.SPEC,adapt.SPEC,transfer.SPEC)


def windows(report,start):
    x = report[start*T:(start+32)*T+1]
    assert x.shape==(32*T+1,) and x.dtype==np.uint8
    return x


def bind(cache,archive,dense,recent,fast,search,hard):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    assert digest(archive/'verified.json')==scatter.F157
    data,code = [],{}
    for path,sha,spec in zip((dense,recent,fast,search,hard),REFERENCES,SPECS,strict=True):
        setup,result = adapt.tune.source(path,sha)
        assert setup['spec_sha256']==digest(spec)
        assert shift.admitted(frozen.load(spec),setup['observations'])
        assert setup['code']==frozen.sources(*setup['code'])
        assert setup['torch']==str(torch.__version__)
        code.update(setup['code'])
        data.append((setup,result))
    code.update(frozen.sources('path_combined','audit245','test_path_combined'))
    (a,d),(b,r),(k,_),(p,_),(h,names) = data
    assert a['weights']==b['weights']==k['weights']==p['initial']==h['weights']
    assert a['gpu']==b['gpu']==p['gpu']==h['gpu']=='NVIDIA GeForce RTX 4090'
    assert a['orders']==b['orders'] and b['continuation']==REFERENCES[0]
    assert k['tuning']['warps']==1 and k['triton']==triton.__version__
    assert h['cases']==digest(hard/'cases.json') and h['dense']==digest(hard/'dense.json')
    cases = transfer.deep._read(hard,h)
    pilot = transfer.deep._read(hard,h,True)
    assert len(cases[0])==256 and len(pilot[0])==8
    assert [q['report_row'] for q in cases[0]+pilot[0]]==list(range(256))+list(range(288,296))
    report = frozen.inputs(cache,archive,'report')
    assert h['report']==k['report']==frozen.STREAM['report']
    old,new = (windows(report,i) for i in (256,456))
    fits,terminal = {},{}
    controls = {}
    for s in SEEDS:
        controls[s] = {}
        for arm,path,source in (('Dense',dense,d),('Recent',recent,r)):
            name = s+'-'+arm
            fit = path/(name+'.json')
            fits[name] = digest(fit)
            assert fits[name]==source['fits'][name]
            terminal[name] = digest(path/(name+'-5000.pt'))
            assert terminal[name]==frozen.load(fit)['states']['5000']
            if arm=='Recent':
                assert terminal[name]==p['terminal'][s]
            controls[s][arm] = source['results'][s]['5000'][arm]['text']['windows']
    meta = dict(spec_sha256=digest(SPEC),gpu=h['gpu'],torch=h['torch'],triton=k['triton'],
                cuda=torch.version.cuda,code=code,f157=scatter.F157,references=list(REFERENCES),
                fits=fits,weights=terminal,orders=a['orders'],report=h['report'],
                text=sha256(new).hexdigest(),stream=h['stream'],pilot_stream=h['pilot_stream'])
    return meta,report,old,new,cases,pilot,h['widths'],controls,names['results']


def input_checks(report,new,cases,pilot,widths):
    checks = defaultdict(list)
    rows = cases[0]+pilot[0]
    for row,expected in zip(rows,widths,strict=True):
        actual = audit242.coverage(row,prefill.previous.path.ranges)
        checks['hidden'].append(int(actual!=expected))
    for group,ids in (cases,pilot):
        for r,x in zip(group,ids.numpy(),strict=True):
            a,b = r['first'],r['target']
            for i,name in enumerate(r['pair']):
                for j,ans in enumerate(r['pair']):
                    raw = x[i,j].tobytes()
                    checks['inputs'].append(int(raw[a:a+len(name)]!=name.encode() or
                        raw[b:b+len(ans)]!=ans.encode() or any(raw[b+len(ans):])))
    for r in cases[0]:
        good,bad,fixed = transfer.deep.names.probe.controls([r])
        checks['oracle'].append(int((good['both'],bad['reversed'],fixed['both'])!=(1,1,0)))
    used = {r['report_row'] for r in rows}|set(range(256,288))
    for j,(x,y) in enumerate(zip(new[:-1].reshape(32,T),new[1:].reshape(32,T),strict=True),456):
        checks['targets'].append(int(j in used or not np.array_equal(report[j*T:(j+1)*T],x)
                                      or not np.array_equal(report[j*T+1:(j+1)*T+1],y)))
    checks['layout'] = list(audit240.layout())
    checks['decision'] = [int(not ok) for ok in synthetic()]
    return checks


def thresholds(count,ref,influence,delta,lower,bpb):
    return dict(recall=5*count>=4*ref and influence>0,
                gain=delta>=.05 and lower>0,text=bpb<=.005)


def synthetic():
    def meets(**changes):
        sample = dict(count=160,ref=200,influence=.01,delta=.05,lower=.01,bpb=.005)
        return all(thresholds(**{**sample,**changes}).values())
    pair = np.array([[[1,0],[0,1]],[[1,1],[0,1]],[[0,1],[1,0]]])
    return [src.pairs(pair).tolist()==[1,0,0],meets(),not meets(count=159),
            not meets(influence=0),not meets(delta=12/256),not meets(lower=0),
            not meets(bpb=.00501)]


def checkpoints(s,dense,recent):
    return {a:torch.load(path/f'{s}-{a}-5000.pt',map_location='cpu',weights_only=True)
            for a,path in zip(('Dense','Recent'),(dense,recent),strict=True)}


def install(model,weights,arm):
    """Only one checkpoint is resident on the GPU. Select before each warmup."""
    assert arm in ARMS and not model.training and not any(p.requires_grad for p in model.parameters())
    model.load_state_dict(weights['Recent' if arm=='Key4' else arm],strict=True)
    return key.install(model,arm,1)


def preflight(archive,dense,recent,report,old,new,cases,pilot,widths,controls):
    checks = input_checks(report,new,cases,pilot,widths)
    old = torch.tensor(old,dtype=torch.long,device='cuda')
    exact = {}
    for s in SEEDS:
        m = frozen.frozen(archive,int(s))
        weights = checkpoints(s,dense,recent)
        for a in ('Dense','Recent'):
            install(m,weights,a)
            text = src.text_score(m,old,False)
            checks['text'].extend(abs(np.subtract(text['windows'],controls[s][a])))
            if a=='Dense':
                y = scatter.score(m,*cases)
                rec = scatter.group(cases[0],y)
                checks['dense'].append(rec['both']/len(y))
                checks['median'].append(rec['median'])
                exact[s] = y.tolist()
                print(s,'continued Dense',rec['both'],rec['median'],flush=True)
        rows,ids = pilot
        ref = np.concatenate([prefill.pilot_scores(m,rows[i:i+4],ids[i:i+4]) for i in (0,4)])
        install(m,weights,'Key4')
        checks['pilot'].extend(abs(scatter.score(m,*pilot)-ref).ravel())
        pilot_check = scatter.check_pilot(m,*pilot)
        for field,value in pilot_check.items():
            checks[field].append(value)
        audit240.rows(m,ids[:2,0,0].long().cuda(),checks)
        print(s,'pilot',max(checks['pilot']),max(checks['row']),flush=True)
        del m
    return shift.observations(frozen.load(SPEC),checks),exact


def benchmark(model,weights,report):
    trials = []
    blocks = report[:-1].view(32,T).split(2)
    for order in prefill.ORDERS:
        trial = []
        for arm in order:
            prefill.window.study.clear()
            key.geometry.cache_clear()
            install(model,weights,arm)
            warm = model(blocks[0])
            assert torch.isfinite(warm).all()
            del warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for x in blocks:
                model(x)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            trial.append(dict(arm=arm,seconds=seconds,resident=resident,
                              peak=torch.cuda.max_memory_allocated()))
        print('timing',[(r['arm'],round(r['seconds'],4)) for r in trial],flush=True)
        trials.append(trial)
    prefill.window.study.clear()
    key.geometry.cache_clear()
    return dict(trials=trials,summary=prefill.summarize_time(trials))


def analyze(records,prior):
    draws = np.random.default_rng(245).integers(0,256,(5000,256))
    windows = np.random.default_rng(245).integers(0,32,(5000,32))
    key4 = records['Key4']
    comparisons = {}
    for other in ('Dense','Recent'):
        pair = shift.paired(np.asarray(key4['scores']),np.asarray(records[other]['scores']),draws)
        delta = np.subtract(key4['text']['windows'],records[other]['text']['windows'])
        comparisons[other] = dict(pair=pair,bpb=float(delta.mean()),
                                  ci=np.percentile(delta[windows].mean(1),[2.5,97.5]).tolist())
    vs = comparisons['Recent']['pair']
    conditions = thresholds(key4['both'],records['Dense']['both'],key4['median'],
                            vs['gain'],vs['ci'][0],comparisons['Dense']['bpb'])
    earlier = {arm:prior['Base' if arm=='Recent' else arm]['both'] for arm in ARMS}
    return dict(conditions=conditions,passed=all(conditions.values()),vs=comparisons,f242=earlier)


def evaluate(model,weights,cases,report,prior,control,saved):
    rows,ids = cases
    short = np.array([r['gap']<1024 for r in rows])
    replay = saved is not None
    records = {}
    for arm in ARMS:
        install(model,weights,arm)
        values = scatter.score(model,rows,ids,independent=replay)
        if arm=='Dense':
            np.testing.assert_allclose(values,control,rtol=0,atol=1e-6)
        loss = src.text_score(model,report,replay)
        if replay:
            old = saved['records'][arm]
            np.testing.assert_allclose(values,old['scores'],rtol=0,atol=1e-6)
            for field in ('windows','bpb','edge'):
                np.testing.assert_allclose(loss[field],old['text'][field],rtol=0,atol=1e-8)
            values,loss = np.asarray(old['scores']),old['text']
        row = records[arm] = dict(scatter.group(rows,values),scores=values.tolist(),text=loss)
        for field,mask in [('short',short),('long',~short)]:
            row[field] = scatter.group([r for r,c in zip(rows,mask,strict=True) if c],values[mask])
        print(arm,row['both'],loss['bpb'],flush=True)
    # Trace the actual search separately so scoring and timing always use the same binary.
    trace = []
    key.install(model,'Key4',1,trace)
    for batch in report[:-1].view(32,T).split(2):
        assert torch.isfinite(model(batch)).all()
    model.layers[-1].trace = None
    work = prefill.work(trace)
    del trace
    timing = saved['timing'] if replay else benchmark(model,weights,report)
    assert timing['summary']==prefill.summarize_time(timing['trials'])
    return dict(records=records,work=work,timing=timing,**analyze(records,prior))


@torch.inference_mode()
def main(mode,out,cache,archive,dense,recent,fast,search,hard):
    assert __debug__ and mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args = bind(cache,archive,dense,recent,fast,search,hard)
    info,report,old,new,cases,pilot,widths,controls,prior = args
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==info['gpu']
    assert torch.get_float32_matmul_precision()=='highest'
    info.update(uuid=str(torch.cuda.get_device_properties(0).uuid))
    setup,check = out/'setup.json',out/'dense.json'
    spec = frozen.load(SPEC)
    if mode=='preflight':
        observations,exact = preflight(archive,dense,recent,report,old,new,cases,pilot,widths,controls)
        write(check,exact)
        write(setup,dict(**info,observations=observations,dense=digest(check)))
        print('Admission',observations,flush=True)
        assert shift.admitted(spec,observations)
        return
    saved = frozen.load(setup)
    assert all(saved[k]==v for k,v in info.items()) and saved['dense']==digest(check)
    assert shift.admitted(spec,saved['observations'])
    control = frozen.load(check)
    replay = mode=='verify'
    earlier = frozen.load(out/'scores.json') if replay else None
    passages = torch.tensor(new,dtype=torch.long,device='cuda')
    results = {}
    for s in SEEDS:
        model = frozen.frozen(archive,int(s))
        weights = checkpoints(s,dense,recent)
        previous = earlier['results'][s] if replay else None
        result = evaluate(model,weights,cases,passages,prior[s],control[s],previous)
        results[s] = result
        print(s,result['conditions'],flush=True)
        del model
    decision = 'success' if all(v['passed'] for v in results.values()) else 'negative'
    final = dict(setup=digest(setup),decision=decision,results=results)
    if replay:
        assert final==earlier
    write(out/('verified.json' if replay else 'scores.json'),final)
    print(mode,decision,flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
