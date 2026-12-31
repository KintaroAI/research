"""F583. Time the real selection and both forecast contributions, synchronized."""
from time import perf_counter
import numpy as np
import torch

from recsa_blendlist_index import alternate
from recsa_stream_bench import gpu
from recsa_stream_read import encode
from recsa_liverank_select import select
from recsa_sharedprice_read import run
from recsa_paircost_data import compare
from subword_common import fingerprint

ARMS = ('Recent','Mix','Sample','Half','Original','Wide')
STAGES = ('key','tree','post','merge','rank','read','total')


def execute(models,ranker,store,q,y,method,timed=False):
    writer = models[1]
    z = {}
    if timed:
        torch.cuda.synchronize()
    a = perf_counter()
    if method=='Recent':
        b = c = d = e = f = a
        record = cosine = None
    else:
        v = z['v'] = encode(writer,q)
        if timed:
            torch.cuda.synchronize()
        b = perf_counter()
        z['top'],z['visited'],z['beam'] = store.beam(v,method)
        c = perf_counter()
        z.update(store.posts(q,method))
        d = perf_counter()
        ids = z['ids'] = alternate(z['top'],z['literal'])
        e = perf_counter()
        selected = select('Recomputed',store.text,q,store.key,v,ids,writer,ranker)
        for k in ('features','scores','choice'):
            z[k] = selected[k]
        record,cosine = selected['records'],selected['cos']
        if timed:
            torch.cuda.synchronize()
        f = perf_counter()
    mode = 'Recent' if method=='Recent' else 'Shared'
    z['cost'] = run(models,mode,q,y,record,cosine,count=not timed)['cost']
    if timed:
        torch.cuda.synchronize()
    g = perf_counter()
    return z,[b-a,c-b,d-c,e-d,f-e,g-f,g-a]


def measure(models,ranker,panel,stores,refs):
    log = dict(rounds=[],uuid=gpu())
    for r in range(-1,12):
        assert gpu()==log['uuid']
        i = max(r,0)%6
        order = ARMS[i:]+ARMS[:i]
        values = {}
        for k in order:
            trials = values[k] = []
            for store,ref in zip(stores,refs,strict=True):
                idx = ref['sample']
                q,y = panel['query'][idx],panel['target'][idx]
                z,delay = execute(models,ranker,store,q,y,k,True)
                error = compare(z,ref,k,idx)
                trials.append(dict(seconds=delay,error=error,choices=fingerprint(z.get('choice',idx)),
                                   cost=z['cost'].tolist()))
        assert gpu()==log['uuid']
        if r>=0:
            log['rounds'].append(dict(order=order,methods=values))
        print('Timed round',r,flush=True)
    return log


def classify(q):
    ok = q['Sample']<=1.10 and q['Mix']<=1.10 and q['Wide']<=.95
    return dict(decision='success' if ok else 'negative',
                speed='success' if q['Original']<=.98 else 'negative')


def summary(log):
    scores = {k:np.array([[r['seconds'] for r in g['methods'][k]] for g in log['rounds']]).sum(1)
              for k in ARMS}
    seen = {}
    for k,t in scores.items():
        assert t.shape==(12,7) and (t>=0).all()
        np.testing.assert_allclose(t[:,:-1].sum(1),t[:,-1],rtol=0,atol=1.e-10)
        periods = {s:np.percentile(v,[0,50,100]).tolist() for s,v in zip(STAGES,t.T,strict=True)}
        ratios = {s:float(np.median(t[:,-1]/v[:,-1])) for s,v in scores.items()}
        seen[k] = dict(periods=periods,ratios=ratios)
    return dict(times=seen,**classify(seen['Half']['ratios']))
