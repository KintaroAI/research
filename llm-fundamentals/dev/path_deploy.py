"""F248. Score and time the same captured trained BF16 readers at 8K."""
import gc
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import audit248
from crossed_graph import digest, write
import path_combined as combined
import path_precision as bf

frozen, shift, kernel = bf.frozen, bf.shift, bf.kernel
T, SEEDS, ARMS = bf.T, combined.SEEDS, bf.ARMS
SPEC = frozen.HERE.parent/'tasks/00236-path-deploy.json'
F244 = '0c5197171c4d0b84218be027a1c8afc4e33e4d5153f90ec3bdfbc04e7a336957'
F245 = '675bf4843f0f22b8586191feacb276273740faaf4cf04ad85dcf27f6bb846e70'


def bind(cache,archive,dense,recent,fast,adapted,hard,precision,source):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    base,report,_,text,cases,pilot,widths,_,_ = combined.bind(
        cache,archive,dense,recent,fast,adapted,hard)
    prior,_ = combined.adapt.tune.source(precision,F244)
    old,ref = combined.adapt.tune.source(source,F245)
    for setup,spec in ((prior,bf.SPEC),(old,combined.SPEC)):
        assert setup['spec_sha256']==digest(spec) and shift.admitted(frozen.load(spec),setup['observations'])
        assert setup['code']==frozen.sources(*setup['code'])
        assert all(setup[k]==base[k] for k in ('torch','triton','cuda','report','f157'))
    assert all(old[k]==v for k,v in base.items())
    assert prior['f240']==combined.F240 and prior['gpu']=='NVIDIA GeForce RTX 3090'
    assert ref['decision']=='success'
    code = dict(old['code'])
    code.update(prior['code'])
    code.update(frozen.sources('path_deploy','test_path_deploy','audit248'))
    info = dict(base,code=code,uuid=prior['uuid'],gpu=prior['gpu'],f244=F244,f245=F245,
                spec_sha256=digest(SPEC))
    return info,report,text,cases,pilot,widths,ref['results'],frozen.load(fast/'verified.json')['results']


def conditions(quality,precision_delta,paths,speed,memory,peak):
    k = memory['Key4']
    return dict(**quality,precision=precision_delta<=.005,paths=paths['matched']/paths['total']>=.999,
                speed=speed>=1.25,eager=2*k['peak']<=peak,graph=2*k['footprint']<=peak,
                relative=k['footprint']<=2*memory['Dense']['footprint'])


def boundaries():
    def good(speed=1.25,matched=999,loss=.005,eager=500,graph=500,dense=250):
        memory = dict(Dense=dict(footprint=dense),Key4=dict(peak=eager,footprint=graph))
        return all(conditions({},loss,dict(matched=matched,total=1000),speed,memory,1000).values())
    return [good(), not good(speed=1.249), not good(matched=998), not good(loss=.0051),
            not good(eager=501), not good(graph=501,dense=251), not good(dense=249)]


def model_for(archive,s,weights,arm):
    model = frozen.frozen(archive,int(s))
    name = 'Dense' if arm=='Dense' else 'Recent'
    model.load_state_dict(weights[name],strict=True)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    return kernel.install(model,arm)


def reset():
    kernel.geometry.cache_clear()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def offsets(r):
    width = len(r['pair'][0])
    assert width==len(r['pair'][1]) and r['target']>7*128
    pos = tuple(range(r['target']-1,r['target']-1+width))
    return [0]*width+[1]*width,list(pos+pos)


def names(model,graph,arm,cases,replay,diagnostic):
    """Graph input is always a pair of full prompts. Extract only after the full forward."""
    rows,ids = cases
    raw,checked = [],[]
    matched = total = 0
    record = {}
    opening = diagnostic and arm=='Key4'
    def hook(_,args,z):
        record['z'] = z.unflatten(-1,(4,3,64))
    if opening:
        kernel.install(model,arm,record=record)
        handle = model.layers[-1].qkv.register_forward_hook(hook)
    try:
        for r,tokens in zip(rows,ids,strict=True):
            b,p = offsets(r)
            batch = b+[i+2 for i in b]
            actual,labels,reference = [],[],[]
            for x in tokens.long().cuda().unbind():
                # Indexing copies scored logits before the next graph replay overwrites its output.
                actual.append(graph(x)[b,p])
                labels.append(x[b,np.asarray(p)+1])
                if diagnostic:
                    with kernel.precision():
                        z = model(x)
                    reference.append(z[b,p])
                    if opening:
                        hits,n = bf.audit.routes(record['z'],record['paths'],b,p)
                        matched += hits
                        total += n
                        record.clear()
            target = torch.cat(labels)
            reduce = bf.prev.previous.reduce_scores
            raw.append(reduce(torch.cat(actual),target,batch,1,replay))
            if diagnostic:
                checked.append(reduce(torch.cat(reference),target,batch,1,not replay))
    finally:
        if opening:
            handle.remove()
            kernel.install(model,arm)
    values = np.concatenate(raw)
    assert values.shape==(len(rows),2,2) and np.isfinite(values).all()
    if opening:
        assert total==sum(len(r['pair'][0])*4*4*4 for r in rows)
    error = float(np.max(abs(values-np.concatenate(checked)))) if diagnostic else None
    return values,dict(matched=matched,total=total),error


def preflight(archive,dense,recent,report,text,cases,pilot,widths,ref):
    obs = combined.input_checks(report,text,cases,pilot,widths)
    with patch.object(bf.audit,'LENGTHS',(T,)):
        obs['layout'] = list(bf.audit.layouts())
    obs['decision'].extend(int(not ok) for ok in boundaries())
    controls = {}
    visible = torch.tensor(text,device='cuda',dtype=torch.long)
    sample = pilot[1][0,0].long().cuda()
    x = pilot[1].flatten(0,2).long().cuda()
    bi,pi,_,_ = bf.prev.previous.requests(pilot[0])
    for s in SEEDS:
        weights = combined.checkpoints(s,dense,recent)
        for arm in ARMS:
            m = model_for(archive,s,weights,arm)
            bf.audit.watch(m,arm,x,obs,bi,pi)
            bf.graph_checks(m,arm,sample,obs)
            graph = bf.Graph(m,arm,sample)
            _,_,error = names(m,graph,arm,pilot,False,True)
            obs['score'].append(error)
            if arm=='Dense':
                values,_,_ = names(m,graph,arm,cases,False,False)
                rec = bf.scatter.group(cases[0],values)
                loss = bf.src.text_score(graph,visible,False)
                obs['dense'].append(rec['both']/len(values))
                obs['median'].append(rec['median'])
                orig = ref[s]['records']['Dense']['text']['bpb']
                obs['text'].append(abs(loss['bpb']-orig))
                controls[s] = dict(scores=values.tolist(),text=loss)
                print(s,'BF16 Dense',rec['both'],rec['median'],loss['bpb'],flush=True)
            del graph,m
            reset()
        print('checked',s,max(obs['score']),max(obs['rms']),min(obs['paths']),flush=True)
    return shift.observations(frozen.load(SPEC),obs),controls


def footprint(base,buf,pool):
    return base+buf+pool


def memory(archive,s,weights,arm,text):
    """Measure before creating any other graph or model. Include resident bytes once."""
    reset()
    empty = torch.cuda.memory_allocated()
    model = model_for(archive,s,weights,arm)
    params = torch.cuda.memory_allocated()-empty
    inputs = torch.tensor(text,device='cuda',dtype=torch.long)
    batch = inputs[:2*T].view(2,T)
    with kernel.precision():
        for _ in range(3):
            model(batch)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        model(batch)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    graph = bf.Graph(model,arm,batch)
    buf,pool = graph.buf.nbytes,graph.pool
    estimate = footprint(base,buf,pool)
    assert 0<base<=peak and buf==2*T*8 and pool>=graph.output.nbytes
    return dict(before=empty,model=params,inputs=inputs.nbytes,resident=base,
                peak=peak,buffer=buf,pool=pool,footprint=estimate)


def summarize(trials):
    seconds,summary = [],{}
    assert len(trials)==3
    for rounds in trials:
        assert [tuple(item['arm'] for item in turn) for turn in rounds]==list(bf.audit.ORDERS)
        seconds.append([{item['arm']:item['seconds'] for item in turn} for turn in rounds])
    for a in ARMS:
        times = np.asarray([[x[a] for x in rounds] for rounds in seconds])
        assert np.isfinite(times).all() and (times>0).all()
        speed = np.asarray([[x['Dense'] for x in rounds] for rounds in seconds])/times
        recent = np.asarray([[x['Recent'] for x in rounds] for rounds in seconds])/times
        summary[a] = dict(seconds=float(np.median(times)),speedup=float(np.median(speed)),
                          low=float(speed.min()),high=float(speed.max()),vs_recent=float(np.median(recent)),
                          rounds=np.median(speed,axis=1).tolist())
    return summary


def benchmark(graphs,inputs):
    trials = []
    batches = inputs[:-1].view(-1,2,T).unbind()
    assert len(batches)==16
    for _ in range(3):
        trial = []
        for order in bf.audit.ORDERS:
            row = []
            for a in order:
                graph = graphs[a]
                graph(batches[0])
                torch.cuda.synchronize()
                start = time.perf_counter()
                for x in batches:
                    last = graph(x)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                assert torch.isfinite(last).all()
                row.append(dict(arm=a,seconds=elapsed))
            trial.append(row)
        trials.append(trial)
    return dict(trials=trials,summary=summarize(trials))


def analyze(records,paths,timing,usage,prior):
    wins = np.random.default_rng(248).integers(0,256,(5000,256))
    texts = np.random.default_rng(248).integers(0,32,(5000,32))
    key = records['Key4']
    compare = {}
    for a in ('Dense','Recent'):
        pair = shift.paired(np.asarray(key['scores']),np.asarray(records[a]['scores']),wins)
        delta = np.subtract(key['text']['windows'],records[a]['text']['windows'])
        compare[a] = dict(pair=pair,bpb=float(delta.mean()),
                          ci=np.percentile(delta[texts].mean(1),[2.5,97.5]).tolist())
    vs = compare['Recent']['pair']
    quality = combined.thresholds(key['both'],records['Dense']['both'],key['median'],
                                  vs['gain'],vs['ci'][0],compare['Dense']['bpb'])
    decision = conditions(quality,key['fp32']['extra_bpb'],paths,timing['summary']['Key4']['speedup'],
                          usage,prior['timing']['summary']['Key4']['peak'])
    return dict(vs=compare,conditions=decision,passed=all(decision.values()))


def evaluate(archive,s,weights,cases,text,control,original,prior,saved):
    replay = saved is not None
    usage = saved['memory'] if replay else {a:memory(archive,s,weights,a,text) for a in ARMS}
    reset()
    inputs = torch.tensor(text,device='cuda',dtype=torch.long)
    models = {a:model_for(archive,s,weights,a) for a in ARMS}
    # Hold three independent sets of parameters alive throughout the graph lifetime.
    assert len({m.embed.weight.data_ptr() for m in models.values()})==3
    readers = {a:bf.Graph(m,a,inputs[:2*T].view(2,T)) for a,m in models.items()}
    rows = cases[0]
    short = np.array([r['gap']<1024 for r in rows])
    records = {}
    for arm in ARMS:
        model,g = models[arm],readers[arm]
        values,trace,error = names(model,g,arm,cases,replay,True)
        assert error<=1e-6
        if arm=='Key4':
            paths = trace
        loss = bf.src.text_score(g,inputs,replay)
        if arm=='Dense':
            np.testing.assert_allclose(values,control['scores'],rtol=0,atol=1e-6)
            np.testing.assert_allclose(loss['windows'],control['text']['windows'],rtol=0,atol=1e-8)
        if replay:
            old = saved['records'][arm]
            np.testing.assert_allclose(values,old['scores'],rtol=0,atol=1e-6)
            for field in ('windows','bpb','edge'):
                np.testing.assert_allclose(loss[field],old['text'][field],rtol=0,atol=1e-8)
            values,loss = np.asarray(old['scores']),old['text']
            error = old['eager_error']
        prior_record = original['records'][arm]
        fp = bf.prev.compare(values,prior_record)
        fp.update(extra_bpb=loss['bpb']-prior_record['text']['bpb'],wins=prior_record['both'])
        record = records[arm] = dict(bf.scatter.group(rows,values),scores=values.tolist(),
                                    text=loss,fp32=fp,eager_error=error)
        for k,mask in (('short',short),('long',~short)):
            record[k] = bf.scatter.group([r for r,w in zip(rows,mask,strict=True) if w],values[mask])
        print(s,arm,record['both'],loss['bpb'],fp['pair_flips'],trace,flush=True)
    timing = saved['timing'] if replay else benchmark(readers,inputs)
    assert summarize(timing['trials'])==timing['summary']
    print(s,'time',timing['summary']['Key4'],flush=True)
    return dict(records=records,paths=paths,memory=usage,timing=timing,
                **analyze(records,paths,timing,usage,prior))


@torch.inference_mode()
def main(mode,out,cache,archive,dense,recent,*sources):
    assert __debug__ and mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,report,text,cases,pilot,widths,ref,fp = bind(cache,archive,dense,recent,*sources)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==info['gpu']
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    assert str(torch.cuda.get_device_properties(0).uuid)==info['uuid']
    assert torch.get_float32_matmul_precision()=='highest'
    spec = frozen.load(SPEC)
    setup,control = out/'setup.json',out/'dense.json'
    if mode=='preflight':
        obs,measure = preflight(archive,dense,recent,report,text,cases,pilot,widths,ref)
        write(control,measure)
        write(setup,dict(**info,observations=obs,dense=digest(control)))
        print('Admission',obs,flush=True)
        assert shift.admitted(spec,obs)
        return
    matching = frozen.load(setup)
    assert all(matching[k]==v for k,v in info.items()) and digest(control)==matching['dense']
    assert shift.admitted(spec,matching['observations'])
    dense_scores = frozen.load(control)
    replay = mode=='verify'
    earlier = frozen.load(out/'scores.json') if replay else None
    results = {}
    for s in SEEDS:
        weights = combined.checkpoints(s,dense,recent)
        result = evaluate(archive,s,weights,cases,text,dense_scores[s],ref[s],fp[s],
                          earlier['results'][s] if replay else None)
        print(s,result['conditions'],flush=True)
        results[s] = result
    decision = 'success' if all(r['passed'] for r in results.values()) else 'negative'
    data = dict(setup=digest(setup),results=results,decision=decision)
    if replay:
        assert earlier==data
    write(out/('verified.json' if replay else 'scores.json'),data)
    print(mode,decision,flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
