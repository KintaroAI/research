"""F245. CPU audit of complete choices, window changes, speed and work counts."""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

import audit228
import audit230
import audit242

ARMS = ('Dense','Recent','Key4')


def work(r):
    # Rebuild the Recent cover by binary carries, without using the Triton layout.
    starts = {int(k):v for k,v in r['starts'].items()}
    assert all(k in (2,4,8,16,32) and n>0 for k,n in starts.items())
    b,t,scale = 128,8192,32*4
    split = sum(n*(k.bit_length()-1) for k,n in starts.items())
    assert sum(starts.values())==(t-7*b)*scale*4 and r['splits']==split
    live = rect = 0
    rank = []
    for back in (1,1,1,4):
        for page in range(t//b):
            old = max(0,page-back)
            cover = audit230.ranges(old,'Recent')
            live += b*b*(len(cover)+min(page,back)) + b*(b+1)//2
            rect += b*b*(back+1+(6 if old else 0))
            if back==4:
                rank.append(b*sum(size>1 for size in cover))
    assert r['base']==live*scale and r['base_padded']==rect*scale
    cols = 1<<(max(rank)-1).bit_length()
    n = sum(bool(x) for x in rank)*b
    assert r['rank']==sum(rank)*b*scale and r['rank_padded']==n*cols*scale
    assert r['live']==r['base']+split and r['dots']==r['base']+r['rank']+2*split
    assert r['padded']==r['base_padded']+r['rank_padded']+n*scale*4*2*5
    assert r['archive_bytes']==2*t*4*64*2*4 and r['rank_bytes_pair']==n*cols*2*4*4
    assert r['dense']==4*(t*(t+1)//2)*scale


def timing(data):
    trials = data['trials']
    assert [tuple(r['arm'] for r in trial) for trial in trials]==list(permutations(ARMS))
    times = [{r['arm']:r['seconds'] for r in trial} for trial in trials]
    assert all(np.isfinite(t) and t>0 for clock in times for t in clock.values())
    for name in ARMS:
        summary = data['summary'][name]
        assert summary['seconds']==median(clock[name] for clock in times)
        ratios = [clock['Dense']/clock[name] for clock in times]
        assert summary['speedup']==median(ratios)
        assert summary['low']==min(ratios) and summary['high']==max(ratios)
        peaks = [r['peak'] for trial in trials for r in trial if r['arm']==name]
        assert summary['peak']==max(peaks)
    relative = [clock['Recent']/clock['Key4'] for clock in times]
    assert data['summary']['Key4']['vs_recent']==median(relative)


def recount(data,rows,prior):
    work(data['work'])
    timing(data['timing'])
    before = {arm:prior['Base' if arm=='Recent' else arm]['both'] for arm in ARMS}
    assert before==data['f242']
    scores,windows = {},{}
    lo = np.asarray([q['gap']<1024 for q in rows])
    assert len(rows)==256 and lo.any() and not lo.all()
    for a in ARMS:
        entry = data['records'][a]
        y = scores[a] = np.asarray(entry['scores'])
        assert y.shape==(256,2,2)
        audit228.recount(y,entry)
        audit228.recount(y[lo],entry['short'])
        audit228.recount(y[~lo],entry['long'])
        text = entry['text']
        w = windows[a] = np.asarray(text['windows'])
        assert w.shape==(32,) and np.isfinite(w).all()
        assert abs(text['bpb']-w.mean())<1e-10 and np.isfinite(text['edge'])
    sd = np.random.default_rng(245).choice(256,(5000,256))
    wd = np.random.default_rng(245).choice(32,(5000,32))
    for a in ('Dense','Recent'):
        rec = data['vs'][a]
        gain = audit242.compare(scores['Key4'],scores[a],sd,rec['pair'])
        x = windows['Key4']-windows[a]
        assert abs(x.mean()-rec['bpb'])<1e-10
        np.testing.assert_allclose(np.quantile(x[wd].mean(1),(.025,.975)),rec['ci'],rtol=0,atol=1e-10)
    key = data['records']['Key4']
    dense = data['records']['Dense']
    assert dense['both']>=128 and dense['median']>0
    assert data['conditions']==dict(recall=key['both']/dense['both']>=.8 and key['median']>0,
                                    gain=gain,text=(windows['Key4']-windows['Dense']).mean()<=.005)
    assert data['passed']==all(data['conditions'].values())
    return data['passed']


def check(out,hard):
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    def read(path):
        return json.loads(path.read_bytes())
    meta = read(out/'setup.json')
    saved = read(out/'verified.json')
    assert digest(out/'verified.json')==digest(out/'scores.json')
    assert saved['setup']==digest(out/'setup.json') and meta['dense']==digest(out/'dense.json')
    assert digest(hard/'verified.json')==meta['references'][-1]
    old = read(hard/'verified.json')
    assert digest(hard/'setup.json')==old['setup']
    rows = read(hard/'setup.json')['rows']
    control = read(out/'dense.json')
    tests = []
    for s in ('1461','1462'):
        data = saved['results'][s]
        np.testing.assert_allclose(control[s],data['records']['Dense']['scores'],atol=1e-6,rtol=0)
        tests.append(recount(data,rows,old['results'][s]))
    assert saved['decision']==('success' if all(tests) else 'negative')
    print('F245 CPU audit passed',saved['decision'])


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
