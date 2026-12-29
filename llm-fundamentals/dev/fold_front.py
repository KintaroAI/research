"""F223. Move Fold64 votes toward or away from the exact window at equal cost."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import audit223
from crossed_graph import digest, write
import fold_votes as old

names,src,frozen = old.names,old.src,old.frozen
SPEC = frozen.HERE.parent/'tasks/00211-fold-front.json'
F220 = '9c456fcb69cb9c33d3c1f3871ba474fdca8879de3a5fdd28ff9006bde79ab85c'
BASE = ('Dense','Fold64')
NEW = ('Front64','Back64','Fold96','Fold128')
VOTES = ('Fold64',*NEW)
TIMED = (*BASE,*NEW)
ROTATED = TIMED[3:]+TIMED[:3]
ORDERS = (TIMED,TIMED[::-1],ROTATED,ROTATED[::-1])
B = old.B
assert B==128


def allocation(bands,arm):
    """Number of means per age band, newest first. Reverse the complete list for Back."""
    if type(bands) is not int or bands<0 or arm not in VOTES:
        raise ValueError((bands,arm))
    if arm.startswith('Fold'):
        return [int(arm[4:])]*bands
    if bands<2:
        return [64]*bands
    if bands==2:
        counts = [96,32]
    else:
        each,remainder = divmod(64*(bands-2),bands-1)
        counts = [128]+[each+(j<remainder) for j in range(bands-1)]
    assert sum(counts)==64*bands and 0<min(counts)<=max(counts)<=B
    return counts if arm=='Front64' else counts[::-1]


def boundaries(blocks,arm):
    """Partition the entire older prefix into nonempty chronological intervals."""
    if type(blocks) is not int or blocks<0:
        raise ValueError(blocks)
    counts = allocation(blocks.bit_length(),arm)
    end = blocks*B
    parts = []
    for age,k in enumerate(counts):
        start = max(0,end-(B<<age))
        parts.append((start,end,k))
        end = start
    assert end==0
    return [0]+[a+(b-a)*j//k for a,b,k in reversed(parts) for j in range(1,k+1)]


def direct_row(z,prior,arm,i):
    """Independent FP64 result from original unpooled inputs and per-token identities."""
    t,h,_,d = z.shape
    assert 0<=i<t
    c = max(0,(i//128-prior)*128)
    kv = z[:i+1,:,1:].astype(np.float64)
    if c:
        labels = audit223.labels(c,arm)
        groups = np.bincount(labels)
        means = np.zeros((len(groups),h,2,d),dtype=np.float64)
        np.add.at(means,labels,kv[:c])
        means /= groups[:,None,None,None]
        # Count mass by restoring one copy per token instead of adding a log bias.
        kv[:c] = means[labels]
    scores = np.einsum('hd,thd->th',z[i,:,0].astype(float),kv[:,:,0])/np.sqrt(d)
    p = np.exp(scores-scores.max(axis=0))
    return np.einsum('th,thd->hd',p/p.sum(axis=0),kv[:,:,1]).reshape(h*d)


@contextmanager
def readers():
    """Reuse the pinned F220 kernels, cost counter, hooks and timer verbatim.

    Install only the partition policy, independent row oracle, arm names and orders.
    Process-local single-threaded driver. Never let a cached layout cross the boundary.
    """
    old.geometry.cache_clear()
    with patch.multiple(old,ARMS=VOTES,WIDTHS=(64,96,128),boundaries=boundaries,
                        ORDERS=ORDERS,direct_row=direct_row):
        try:
            yield old
        finally:
            old.geometry.cache_clear()


def check_layout(t,w,arm):
    first,n = old.shape(t,w)
    if not n:
        return
    ids,inv,bias = old.geometry(n,first,arm,torch.float32,torch.device('cpu'))
    ends = ids.view(n,-1).numpy()[:,1:]+1
    for j,observed in enumerate(ends,1):
        sizes = np.bincount(audit223.labels(128*j,arm))
        cols = len(sizes)
        if arm.endswith('64'):
            assert cols==64*j.bit_length() and len(observed)==64*n.bit_length()
        assert sizes.min()>=1 and sizes.sum()==128*j
        np.testing.assert_array_equal(observed[:cols],sizes.cumsum())
        assert (observed[cols:]==128*j).all() and not torch.count_nonzero(inv[j-1,cols:])
        np.testing.assert_allclose(inv[j-1,:cols],1./sizes,atol=1e-7,rtol=0)
        logs = bias[j-1,0,0,:len(observed)].numpy()
        np.testing.assert_allclose(logs[:cols],np.log(sizes),atol=1e-6,rtol=0)
        assert np.isneginf(logs[cols:]).all()
        if arm=='Front64' and j>=4:
            assert np.all(sizes[-128:]==1)


def bind(cache,archive,prior,recall,probe,votes,transfer,retry,fold):
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta,_,_,cases,pilot,report = old.bind(cache,archive,prior,recall,probe,votes,transfer,retry)
    setup,saved = old.historical(fold,F220)
    assert all(setup[k]==v for k,v in meta.items())
    old.require(setup['observations'])
    assert saved['summary']['decision']=='success'
    records = {s:{a:row[a] for a in BASE} for s,row in saved['records'].items()}
    assert set(records)=={str(s) for s in names.SEEDS}
    meta.update(spec_sha256=digest(SPEC),fold=F220)
    meta['code'].update(frozen.sources('fold_front','audit223'))
    costs = {t:arms['Fold64'] for t,arms in saved['costs'].items()}
    return meta,records,costs,cases,pilot,report


def gates():
    spec = frozen.load(SPEC)
    return spec['input']+spec['control']+spec['measurement']


def require(obs):
    for g,row in zip(gates(),obs,strict=True):
        assert (g['metric'],g['group'])==(row['metric'],row['group'])
        x,y = row['value'],g['limit']
        assert row['count']>=g['min_count'] and np.isfinite(x)
        assert {'==':x==y,'<=':x<=y,'>=':x>=y}[g['op']],(g,row)


def admission(archive,records,costs,cases,pilot,report):
    checked = 0
    for t in (2048,8192):
        for arm in VOTES:
            for w in (1,4):
                check_layout(t,w,arm)
                checked += 1
            if arm in ('Fold64','Front64','Back64'):
                assert old.work(t,arm)==costs[str(t)]
    old.geometry.cache_clear()
    observed,tests,attention = [],[],[]
    tokens = pilot[1].flatten(0,2).long().cuda()
    altered = tokens.clone()
    altered[:,1041:] = (tokens[:,1041:]+167)%256
    for seed in names.SEEDS:
        m = frozen.frozen(archive,seed)
        initial = m(tokens)[:,:256].clone()
        for arm in BASE:
            old.install(m,arm)
            ref = records[str(seed)][arm]
            raw = names.probe.score(m,*cases)
            text = src.text_score(m,report,False)
            prior = np.asarray(ref['scores'])
            observed.append((np.count_nonzero(src.pairs(raw)!=src.pairs(prior)),
                abs(raw-prior).max(),abs(np.asarray(text['windows'])-ref['text']['windows']).max()))
        for arm in NEW:
            old.install(m,arm)
            normal = m(tokens)
            diff = abs(normal-m(altered))
            first = float(abs(normal[:,:256]-initial).max())
            future,visible = float(diff[:,:1041].max()),float(diff[:,1041:].max())
            scores = names.probe.score(m,*pilot)
            independent = names.audit.log_scores(m,pilot[0],pilot[1].numpy(),False,'cuda')
            tests.append((first,future,visible,abs(scores-independent).max()))
            attention.extend(old.late_checks(m,arm,report))
    wrong,score,text = np.asarray(observed).T
    first,future,visible,pilot_gap = np.asarray(tests).T
    values = [(wrong.sum(),1024),(score.max(),4096),(text.max(),128),
              (0,checked),(first.max(),len(tests)),(future.max(),len(tests)),
              (visible.min(),len(tests)),(np.max(attention),len(attention)),(pilot_gap.max(),len(tests))]
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
            for g,(v,n) in zip(gates(),values,strict=True)]


def summary(records,timings):
    draws = np.random.default_rng(223).integers(0,32,(5000,32))
    by_start,primary = {},[]
    for s,data in records.items():
        assert set(data)==set(TIMED)
        contrasts = {'Front64-'+a:old.paired(data,a,'Front64',draws) for a in ('Fold64','Back64')}
        primary.extend(contrasts.values())
        dense = data['Dense']
        ordinary,medium,fast,extra,far_delta = {},{},{},{},{}
        for a,row in data.items():
            extra[a] = row['text']['bpb']-dense['text']['bpb']
            ordinary[a] = row['text']['bpb']<=dense['text']['bpb']+.05
            medium[a] = 5*row['medium']['both']>=4*dense['medium']['both']
            fast[a] = timings[s]['summary'][a]['speedup']>=1.25
            far_delta[a] = row['far']['both']-dense['far']['both']
        by_start[s] = dict(contrasts=contrasts,ordinary=ordinary,medium=medium,fast=fast,
                           over_dense=extra,far_minus_dense=far_delta)
    joint = {a:all(row['ordinary'][a] and row['medium'][a] and row['fast'][a]
                    for row in by_start.values()) for a in VOTES}
    threshold = all(c['gain']>=.005 for c in primary)
    status = 'success' if all(c['passed'] for c in primary) else (
        'inconclusive' if threshold else 'negative')
    return dict(starts=by_start,joint=joint,decision=status)


@torch.inference_mode()
def main(mode,out,cache,archive,*sources):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    meta,records,costs,cases,pilot,report = bind(cache,archive,*sources)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    with readers() as f:
        if mode=='preflight':
            obs = admission(archive,records,costs,cases,pilot,report)
            print(obs,flush=True)
            require(obs)
            write(path,dict(**meta,observations=obs))
            return
        assert mode in ('run','verify')
        setup = frozen.load(path)
        assert all(setup[k]==v for k,v in meta.items())
        require(setup['observations'])
        replay = mode=='verify'
        saved = frozen.load(out/'scores.json') if replay else None
        timings = {}
        for seed in names.SEEDS:
            s = str(seed)
            m = frozen.frozen(archive,seed)
            data = records[s]
            for arm in NEW:
                prior_score = saved['records'][s][arm] if replay else None
                data[arm] = v = f.evaluate(m,arm,report,cases,prior_score)
                print(s,arm,round(v['text']['bpb'],6),v['medium']['both'],v['far']['both'],flush=True)
            if replay:
                clock = saved['timings'][s]
                assert f.speed(clock['trials'])==clock['summary']
            else:
                clock = f.benchmark(m,report)
            timings[s] = clock
            print(s,'measured speed', {a:round(r['speedup'],4) for a,r in clock['summary'].items()},flush=True)
            del m
        cost = {str(t):{a:f.work(t,a) for a in VOTES} for t in (2048,8192)}
        for t in costs:
            assert costs[t]==cost[t]['Fold64']==cost[t]['Front64']==cost[t]['Back64']
    result = dict(setup=digest(path),records=records,costs=cost,timings=timings,
                  summary=summary(records,timings))
    if replay:
        assert saved==result
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(mode,result['summary']['decision'],result['summary']['joint'],flush=True)


if __name__=='__main__':
    with names.normalized(capacity=2048):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
