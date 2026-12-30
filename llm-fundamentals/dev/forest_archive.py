"""F237. What does it cost to keep a streaming Recent tree reversible?"""
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

import audit237
from crossed_graph import digest, write
from forest_cache import B
from forest_store import Archive, full_read
import forest_stream as prev
from forest_stream import SEED, T, frozen, gates

SPEC = frozen.HERE.parent/'tasks/00225-forest-archive.json'
F232 = '113c1f5172b192a3e3bcbcba37fbd7db5efe8c8fb70415f52c7890e01dc4ff15'
ARMS = ('Active','Archive')


def bind(cache,archive,prior):
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta, data = prev.bind(cache,archive)
    assert digest(prior/'verified.json')==F232
    old = frozen.load(prior/'verified.json')
    assert old['decision']=='success' and digest(prior/'setup.json')==old['setup']
    setup = frozen.load(prior/'setup.json')
    assert all(setup[k]==v for k,v in meta.items())
    assert digest(prior/'Recent.npy')==old['records']['Recent']['sha']
    meta['code'].update(frozen.sources('forest_archive','forest_store','audit237','test_forest_archive'))
    meta.update(spec_sha256=digest(SPEC),f232=F232)
    return meta,data


def compare(meta,cache,archive,prior,x,main):
    obs = defaultdict(list)
    obs['identity'] = [int(digest(cache/'report.bin')!=meta['report']),
                       int(digest(archive/f'Dense-{SEED}-final.pt')!=meta['weights']),
                       int(digest(prior/'verified.json')!=meta['f232'])]
    model = frozen.frozen(archive,SEED)
    stream = prev.build(model,'Recent')
    active = prev.collect(stream,x)
    previous = 0.
    if main:
        old = torch.from_numpy(np.load(prior/'Recent.npy',allow_pickle=False)).cuda()
        assert old.shape==active.shape
        previous = (old-active).abs().max().item()
        assert previous<=.001
    reference = prev.parallel(frozen.frozen(archive,SEED),'Recent',x)
    obs['parallel'] = (active-reference).abs().amax(1).tolist()
    print('Active checked',max(obs['parallel']),'prior',previous,flush=True)

    recorded, raw, query = audit237.observe(model,x)
    obs['witness'] = (active-recorded).abs().amax(1).tolist()
    assert torch.equal(active.view(torch.int32),recorded.view(torch.int32))
    print('Witness checked',max(obs['witness']),flush=True)
    bank = Archive(stream)
    stream.reset(x)
    bank.begin()
    archived = stream.stream(save=True)
    bank.seal()
    obs['stream'] = (active-archived).abs().amax(1).tolist()
    assert torch.equal(active.view(torch.int32),archived.view(torch.int32))
    measured = audit237.inspect(bank,raw,query,obs)
    counters = stream.counters()
    prev.audit232.counters('Recent',counters)
    assert measured['live']==35 and measured['stored']==442
    assert counters['kv']==9175040 and measured['host']==115867648
    assert measured['page']==262144 and measured['stored_leaves']==236
    measured.update(logits=audit237.digest_tensor(active),f232_error=previous,
                    active=counters['kv'],mask=counters['bias'])
    checks = gates.observations(frozen.load(SPEC),obs)
    print('Retrieval checked',checks,flush=True)
    return dict(observations=checks,metrics=measured), (stream,bank,query,active[-1].clone())


def elapsed_us(fn):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    result = fn()
    torch.cuda.synchronize()
    return (perf_counter_ns()-start)/1000, result


def retrieval(bank,query):
    # One reserved buffer per benchmark, re-used for small and large reads.
    work = query.new_empty((bank.blocks,*bank.shape))
    history = work.flatten(0,1)
    leaves = sorted(k for k in bank.stored if k[2]==k[1]+1)
    np.random.default_rng(237).shuffle(leaves)
    final = [k for k in leaves if k[0]==3]

    def gather():
        return bank.interval(3,0,T,history)

    def read():
        return full_read(query,gather())

    for _ in range(4):
        bank.fetch(leaves[0],work[0])
        bank.open_path(3,final[0][1],work)
        read()
    us = defaultdict(list)
    pages = []
    for address in leaves:
        dt,_ = elapsed_us(lambda:bank.fetch(address,work[0]))
        us['leaf'].append(dt)
    for _,block,_ in final:
        dt,descended = elapsed_us(lambda:bank.open_path(3,block,work))
        pages.append(len(descended))
        us['path'].append(dt)
    for _ in range(64):
        us['gather'].append(elapsed_us(gather)[0])
        us['read'].append(elapsed_us(read)[0])
    return dict(us=dict(us),leaf_keys=[list(k) for k in leaves],path_keys=[list(k) for k in final],
                path_pages=pages)


def summary(clock):
    s = {}
    for arm in ARMS:
        s[arm] = float(np.median([r['seconds'] for r in clock['trials'] if r['arm']==arm]))
    s['ratio'] = s['Archive']/s['Active']
    s['cheap'] = s['ratio']<=1.01
    for kind,us in clock['us'].items():
        s[kind] = dict(median=float(np.median(us)),p95=float(np.quantile(us,.95)))
    s['pair_ms'] = sum(clock['us']['pair'])/1000
    return s


def benchmark(stream,bank,query,last,x):
    def once(arm,events=None):
        stream.reset(x)
        torch.cuda.synchronize()
        start = perf_counter_ns()
        if arm=='Archive':
            bank.begin(events)
        z = stream.stream()
        if arm=='Archive':
            bank.seal()  # includes the synchronization and final live directory
        else:
            torch.cuda.synchronize()
        elapsed = (perf_counter_ns()-start)*1.e-9
        assert torch.equal(z,last) and int(stream.t.item())==T
        return elapsed

    for arm in ARMS:
        once(arm)
    trials = []
    for order in (ARMS,ARMS[::-1])*3:
        for arm in order:
            seconds = once(arm)
            trials.append(dict(arm=arm,seconds=seconds))
            print('timed',arm,seconds,flush=True)
    # Optional event instrumentation is outside the wall comparison.
    clocks = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
              for _ in range(len(bank.host)//2)]
    for a,b in clocks:
        a.record()
        b.record()
    once('Archive',clocks)
    clock = retrieval(bank,query)
    clock['us']['pair'] = [a.elapsed_time(b)*1000 for a,b in clocks]
    clock['trials'] = trials
    clock['summary'] = summary(clock)
    return clock


@torch.inference_mode()
def main(mode,out,cache,archive,prior):
    if not __debug__:
        raise RuntimeError('Keep checks enabled')
    meta,data = bind(cache,archive,prior)
    out.mkdir(parents=True,exist_ok=True)
    setup = out/'setup.json'
    spec = frozen.load(SPEC)
    if mode=='preflight':
        checks,_ = compare(meta,cache,archive,prior,data[:T],False)
        write(setup,dict(**meta,**checks))
        return
    assert mode in ('run','verify')
    old = frozen.load(setup)
    assert all(old[k]==v for k,v in meta.items())
    assert gates.admitted(spec,old['observations'])
    replay = mode=='verify'
    if not replay:
        assert not (out/'scores.json').exists()
    x = data[T:2*T]
    checks,reader = compare(meta,cache,archive,prior,x,True)
    if not gates.admitted(spec,checks['observations']):
        write(out/'stopped.json',checks)
        raise RuntimeError('main passage failed checks')
    if replay:
        saved = frozen.load(out/'scores.json')
        assert saved['checks']==checks and saved['setup']==digest(setup)
        clock = saved['clock']
    else:
        clock = benchmark(*reader,x)
    audit237.verify_timings(clock)
    assert clock['summary']==summary(clock)
    result = dict(setup=digest(setup),checks=checks,clock=clock,decision='success',
                  cheap=clock['summary']['cheap'])
    if replay:
        assert saved==result
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(mode,result['decision'],clock['summary'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
