"""F248 independent CPU checks of BF16 graph scores, timing and memory."""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

import audit228
import audit242

ARMS = ('Dense','Recent','Key4')


def verify_clock(clock):
    orders = list(permutations(ARMS))
    assert len(clock['trials'])==3
    times = []
    for runs in clock['trials']:
        assert [tuple(t['arm'] for t in row) for row in runs]==orders
        times.extend({t['arm']:t['seconds'] for t in row} for row in runs)
    for name in ARMS:
        v = clock['summary'][name]
        assert all(np.isfinite(r[name]) and r[name]>0 for r in times)
        speed = [r['Dense']/r[name] for r in times]
        assert v['seconds']==median(r[name] for r in times)
        assert (min(speed),median(speed),max(speed))==(v['low'],v['speedup'],v['high'])
        assert v['rounds']==[median(speed[i:i+6]) for i in (0,6,12)]
        assert v['vs_recent']==median(r['Recent']/r[name] for r in times)


def graph_bytes(memory):
    for row in memory.values():
        assert row['resident']>=row['before']+row['model']+row['inputs']
        assert row['inputs']==(32*8192+1)*8 and row['pool']>=2*8192*256*2
        assert row['buffer']==2*8192*8 and row['peak']>=row['resident']
        assert row['footprint']-row['pool']==row['resident']+row['buffer']


def differences(x,y,stats):
    def answer(a):
        return np.sign(a[:,:,0]-a[:,:,1])
    def counts(a):
        p = answer(a)
        return (p[:,0]>0)&(p[:,1]<0)
    assert np.sum(answer(x)!=answer(y))==stats['preference_flips']
    assert np.sum(counts(x)!=counts(y))==stats['pair_flips']
    assert np.sum(counts(y))==stats['wins']
    diff = np.abs(x-y)
    assert np.sum(diff>.001)==stats['over']
    assert diff.max()==stats['max'] and abs(diff.mean()-stats['mean'])<1e-10


def verify(data,rows,fp,old,control):
    assert len(rows)==256
    verify_clock(data['timing'])
    graph_bytes(data['memory'])
    mask = np.asarray([r['gap']<1024 for r in rows])
    scores,loss = {},{}
    entries = data['records']
    assert set(entries)==set(ARMS)
    for a in ARMS:
        r = entries[a]
        original = fp['records'][a]
        x = scores[a] = np.asarray(r['scores'])
        assert x.shape==(256,2,2) and r['eager_error']<=1e-6
        audit228.recount(x,r)
        audit228.recount(x[mask],r['short'])
        audit228.recount(x[~mask],r['long'])
        differences(x,np.asarray(original['scores']),r['fp32'])
        costs = loss[a] = np.asarray(r['text']['windows'])
        assert len(costs)==32 and np.isfinite(costs).all()
        assert abs(costs.mean()-r['text']['bpb'])<1e-10 and np.isfinite(r['text']['edge'])
        assert abs(costs.mean()-original['text']['bpb']-r['fp32']['extra_bpb'])<1e-10
    np.testing.assert_allclose(scores['Dense'],control['scores'],atol=1e-6,rtol=0)
    np.testing.assert_allclose(loss['Dense'],control['text']['windows'],atol=1e-8,rtol=0)
    assert entries['Dense']['both']>=128 and entries['Dense']['median']>0
    assert abs(entries['Dense']['fp32']['extra_bpb'])<=.005
    draws = np.random.default_rng(248).choice(256,(5000,256))
    windows = np.random.default_rng(248).choice(32,(5000,32))
    for a in ('Dense','Recent'):
        v = data['vs'][a]
        gain = audit242.compare(scores['Key4'],scores[a],draws,v['pair'])
        x = loss['Key4']-loss[a]
        assert abs(x.mean()-v['bpb'])<1e-10
        np.testing.assert_allclose(np.quantile(x[windows].mean(1),(.025,.975)),v['ci'],rtol=0,atol=1e-10)
    route = data['paths']
    n = sum(4*4*4*len(r['pair'][0]) for r in rows)
    assert n==route['total'] and 0<=route['matched']<=n
    peak = old['timing']['summary']['Key4']['peak']
    m = data['memory']['Key4']
    e = entries['Key4']
    tests = dict(paths=1000*route['matched']>=999*n,
                 text=e['text']['bpb']-entries['Dense']['text']['bpb']<=.005,
                 precision=e['text']['bpb']-fp['records']['Key4']['text']['bpb']<=.005,
                 gain=gain,recall=e['both']/entries['Dense']['both']>=.8 and e['median']>0,
                 speed=data['timing']['summary']['Key4']['speedup']>=1.25,
                 graph=m['footprint']<=peak/2,eager=m['peak']<=peak/2,
                 relative=m['footprint']/data['memory']['Dense']['footprint']<=2)
    assert tests==data['conditions'] and data['passed']==all(tests.values())
    return all(tests.values())


def check(out,fast,hard,prior):
    def read(path):
        return json.loads(path.read_bytes())
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    meta = read(out/'setup.json')
    saved = read(out/'verified.json')
    assert digest(out/'verified.json')==digest(out/'scores.json')
    assert saved['setup']==digest(out/'setup.json') and meta['dense']==digest(out/'dense.json')
    assert digest(fast/'verified.json')==meta['references'][2]
    assert digest(hard/'verified.json')==meta['references'][4]
    assert digest(prior/'verified.json')==meta['f245']
    assert digest(hard/'setup.json')==read(hard/'verified.json')['setup']
    rows = read(hard/'setup.json')['rows']
    fp = read(prior/'verified.json')['results']
    old = read(fast/'verified.json')['results']
    control = read(out/'dense.json')
    verdicts = [verify(saved['results'][s],rows,fp[s],old[s],control[s]) for s in ('1461','1462')]
    assert saved['decision']==('success' if all(verdicts) else 'negative')
    print('F248 independent recount passed',saved['decision'])


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
