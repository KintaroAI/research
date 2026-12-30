"""F254. Fixed native 16K training from matched F231 and F238 checkpoints."""
from collections import defaultdict
from contextlib import contextmanager
import gc
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from crossed_graph import digest,write
import path_length as study
import recent_tune as recent

train,frozen,shift = recent.train,study.frozen,study.shift
SPEC = frozen.HERE.parent/'tasks/00242-path-learn.json'
F249 = 'f7d978d5bb8087597440f416a630b934b6887aba282df73f7e44c94f3c337acd'
SEEDS,ARMS,T = study.SEEDS,study.ARMS,study.T
L,STEPS = 16384,1000
ORDER = (('1461','Dense'),('1461','Recent'),('1462','Recent'),('1462','Dense'))


def schedule(orders):
    """A 16K target window is legal only if both 8K halves were unused in both continuations."""
    free = np.ones(100000,dtype=bool)
    for s in SEEDS:
        ids = train.schedule(s)
        assert len(ids)==10000 and sha256(ids).hexdigest()==orders[s]['order']
        free[ids//2] = False
    candidates = np.random.default_rng(254).permutation(len(free))
    return candidates[free[candidates]][:STEPS]


def rows(raw,ids):
    assert raw.dtype==np.uint8
    assert raw.shape==(100000*L+1,) and len(ids)==STEPS and len(set(ids))==STEPS
    x = np.lib.stride_tricks.sliding_window_view(raw,L+1)[::L][ids]
    assert x.shape==(STEPS,L+1) and np.array_equal(x[:,0],raw[ids*L])
    assert np.array_equal(x[:,-1],raw[(ids+1)*L])
    return torch.from_numpy(x[:,None])


def bind(cache,archive,dense,tree,*inputs):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    info,data,report = study.bind(cache,archive,dense,tree,*inputs[:-1])
    old,reference = study.base.adapt.tune.source(inputs[-1],F249)
    assert all(old[k]==v for k,v in info.items()) and reference['decision']=='inconclusive'
    assert shift.admitted(frozen.load(study.SPEC),old['observations'])
    assert reference['results'][str(T)]['eligible'] and not reference['results'][str(L)]['eligible']
    corpus = frozen.load(dense/'setup.json')['corpus']
    original = frozen.load(archive/'setup.json')['corpus']
    assert all(v==original[k] for k,v in corpus.items())
    assert original['overlaps']==original['shift_errors']==0
    stream = cache/'train.bin'
    assert digest(stream)==corpus['train']['sha']
    ix = schedule(info['orders'])
    batches = rows(np.memmap(stream,mode='r',dtype=np.uint8),ix)
    info['code'].update(frozen.sources('path_learn','audit254','test_path_learn','fold_train',
                                       'recent_tune','forest_attention','crossed_graph'))
    info.update(spec_sha256=digest(SPEC),f249=F249,training=digest_bytes(batches),
                source=corpus['train']['sha'],indices=ix.tolist(),order=sha256(ix).hexdigest())
    return info,data,report,batches,reference['results']


def digest_bytes(x):
    return sha256(x.numpy()).hexdigest()


def stream_checks(cache,info,batches,report):
    old = set()
    for s in SEEDS:
        old.update(np.random.default_rng(231000+int(s)).permutation(200000)[:10000])
    independent = [i for i in np.random.default_rng(254).permutation(100000)
                   if i*2 not in old and i*2+1 not in old][:STEPS]
    assert independent==info['indices']
    raw = np.memmap(cache/'train.bin',mode='r',dtype=np.uint8)
    reserved = {sha256(y).digest() for y in report[1:].reshape(-1,T)}
    for j,x in zip(independent,batches[:,0].numpy(),strict=True):
        matches = np.array_equal(raw[j*L:(j+1)*L+1],x)
        held = any(sha256(y).digest() in reserved for y in x[1:].reshape(2,T))
        yield int(not matches or held)


@contextmanager
def training(archive,dense,tree,s,arm):
    """Preserve the F231 graph reset, optimizer and rate schedule and F238 reductions."""
    assert arm in ('Dense','Recent')
    m = frozen.frozen(archive,int(s))
    weights = study.base.checkpoints(s,dense,tree)[arm]
    m.load_state_dict(weights,strict=True)
    assert all(torch.equal(weights[k],v.cpu()) for k,v in m.state_dict().items())
    m = train.install(m,'Dense') if arm=='Dense' else recent.install(m,'Recent').train().requires_grad_(True)
    recent.tree.geometry.cache_clear()
    with patch.object(recent.tree,'levels',recent.training_levels), \
            patch.object(train,'STEPS',STEPS),patch.object(train,'SAVE',(STEPS,)):
        assert torch.equal(train.rates(),torch.tensor([.00003*min(1.,i/100) for i in range(1,STEPS+1)]))
        yield m
    recent.tree.geometry.cache_clear()


def fit(out,archive,dense,tree,batches,info):
    for s,a in ORDER:
        key = s+'-'+a
        assert digest_bytes(batches)==info['training']
        with training(archive,dense,tree,s,a) as m:
            stats = train.fit(out,m,key,batches)
        del m
        gc.collect()
        write(out/(key+'.json'),dict(order=info['order'],training=info['training'],
                                     initial=info['weights'][key],**stats))


@torch.inference_mode()
def anchors(s,archive,dense,tree,data,ref,checks):
    """Replay the actual BF16 archived losses and compare independent spelling reductions."""
    m = frozen.frozen(archive,int(s))
    weights = study.base.checkpoints(s,dense,tree)
    rows,x,_ = data[L]
    for a in ARMS:
        study.install(m,weights,a)
        with study.kernel.precision():
            for t in ((T,L) if a=='Dense' else (T,)):
                loss = study.loss(m,data[t][2],False)
                target = ref[str(t)]['readers'][s][a]['windows']
                checks['baseline'].extend(abs(loss-target))
            u,v = [study.name_scores(m,rows[128:],x[128:],b) for b in (False,True)]
            checks['audit'].extend(np.abs(u-v).ravel())


def preflight(out,cache,archive,dense,tree,info,data,report,batches,ref,prior):
    checks = defaultdict(list)
    align = study.input_checks(data,report)
    for k in ('inputs','targets'):
        checks[k] = align[k]
    checks['training'] = list(stream_checks(cache,info,batches,report))
    for prior_blocks in (1,4):
        val,grad = recent.derivative(prior_blocks,length=L)
        checks['output'].append(val)
        checks['gradient'].extend(grad)
    pilots = {}
    for s,a in ORDER:
        with training(archive,dense,tree,s,a) as m:
            stats = train.pilot(m,batches[:12].cuda())
        del m
        gc.collect()
        for k in ('future','visible','optimizer'):
            checks[k].append(stats[k])
        pilots[s+'-'+a] = stats
        print('Disposable',s,a,stats,flush=True)
    for s in SEEDS:
        anchors(s,archive,dense,tree,data,ref,checks)
        print('Replay',s,max(checks['baseline']),max(checks['audit']),flush=True)
    write(out/'native.json',frozen.load(prior/'verified.json'))
    assert digest(out/'native.json')==F249
    spec = frozen.load(SPEC)
    obs = shift.observations(spec,checks)
    write(out/'setup.json',dict(**info,observations=obs,pilots=pilots))
    print('Checks',obs,flush=True)
    assert shift.admitted(spec,obs)


def checkpoint(out,s,arm,info):
    key = s+'-'+arm
    record = frozen.load(out/(key+'.json'))
    assert record['initial']==info['weights'][key] and record['order']==info['order']
    assert record['training']==info['training']
    path = out/f'{key}-{STEPS}.pt'
    assert record['states']=={str(STEPS):digest(path)}
    return torch.load(path,weights_only=True,map_location='cpu')


def qualified(native,baseline):
    return study.eligible(native) and all(native[s]['bpb']<=baseline[s]['Dense']['bpb']+.05 for s in SEEDS)


def text(model,weights,arm,data,control,prior):
    study.install(model,weights,arm)
    with study.kernel.precision():
        bpb = study.loss(model,data[T][2],prior is not None)
    if prior is not None:
        np.testing.assert_allclose(bpb,prior['windows'],rtol=0,atol=1e-8)
        bpb = np.asarray(prior['windows'])
    delta = bpb-np.asarray(control['windows'])
    draws = np.random.default_rng(249).integers(0,32,(5000,32))
    return dict(windows=bpb.tolist(),bpb=float(bpb.mean()),delta=float(delta.mean()),
                ci=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist(),passed=bool(delta.mean()<=.01))


@torch.inference_mode()
def evaluate(out,archive,info,data,ref,previous):
    initial = ref[str(T)]['readers']
    weights = {s:{a:checkpoint(out,s,a,info) for a in ('Dense','Recent')} for s in SEEDS}
    readers,changes,short,tests = {},{},{},{}
    def probe(s,a):
        m = frozen.frozen(archive,int(s))
        saved = previous['readers'][s][a] if previous else None
        r = study.score(m,weights[s],a,data[L],info['pooled'],saved)
        print('16K',s,a,r['both'],r['median'],r['bpb'],flush=True)
        return r
    native = {s:probe(s,'Dense') for s in SEEDS}
    ready = qualified(native,initial)
    success = ready
    for s in SEEDS:
        r = readers[s] = dict(Dense=native[s])
        changes[s] = study.compare(native[s],ref[str(L)]['readers'][s]['Dense'])
        if ready:
            for a in ('Recent','Key4'):
                r[a] = probe(s,a)
            tests[s] = study.analyze(r,info['pooled'])
            success &= tests[s]['passed']
        short[s] = {}
        model = frozen.frozen(archive,int(s))
        for a in ARMS:
            old = previous['short'][s][a] if previous else None
            v = short[s][a] = text(model,weights[s],a,data,initial[s][a],old)
            success &= v['passed']
            print('8K',s,a,v['bpb'],v['delta'],flush=True)
        del model
    fits = {s+'-'+a:digest(out/f'{s}-{a}.json') for s,a in ORDER}
    return dict(setup=digest(out/'setup.json'),fits=fits,eligible=ready,readers=readers,
                vs_native=changes,short=short,tests=tests,decision='success' if success else 'negative')


def main(mode,out,cache,archive,dense,tree,*inputs):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,data,report,batches,ref = bind(cache,archive,dense,tree,*inputs)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==info['gpu']
    assert torch.get_float32_matmul_precision()=='highest'
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    info.update(uuid=str(torch.cuda.get_device_properties(0).uuid))
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,cache,archive,dense,tree,info,data,report,batches,ref,inputs[-1])
    saved = frozen.load(out/'setup.json')
    assert all(saved[k]==v for k,v in info.items()) and digest(out/'native.json')==F249
    assert shift.admitted(frozen.load(SPEC),saved['observations'])
    if mode=='run':
        fit(out,archive,dense,tree,batches,info)
    earlier = frozen.load(out/'scores.json') if mode=='verify' else None
    result = evaluate(out,archive,info,data,ref,earlier)
    if earlier is not None:
        assert earlier==result
    write(out/('verified.json' if earlier else 'scores.json'),result)
    print(mode,result['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
