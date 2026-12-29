"""F223 independent CPU recount of age placement, cost, measurements and decisions."""
from pathlib import Path
import sys

import numpy as np

from audit220 import check_names, read, sha

FOLD = '9c456fcb69cb9c33d3c1f3871ba474fdca8879de3a5fdd28ff9006bde79ab85c'
ORDER = ('Dense','Fold64','Front64','Back64','Fold96','Fold128')


def labels(c,arm):
    """Start with each original token's age, then find its rank in its interval."""
    assert c>0 and c%128==0 and arm in ORDER[1:]
    n = (c//128).bit_length()
    if arm in ('Front64','Back64'):
        if n<=2:
            counts = [64] if n==1 else [96,32]
        else:
            # Distribute 64*(n-2) votes, one per older band in turn.
            counts = [128]+[(64*(n-2)+n-2-i)//(n-1) for i in range(n-1)]
        if arm=='Back64':
            counts.reverse()
        assert sum(counts)==64*n
    else:
        counts = [int(arm[4:])]*n
    pos = np.arange(c)
    age = np.floor(np.log2(1+(c-1-pos)//128)).astype(int)
    end = c-128*((1<<age)-1)
    begin = np.maximum(0,end-128*(1<<age))
    earlier = np.r_[0,np.cumsum(counts[::-1])][n-1-age]
    # Invert floor-spaced right boundaries. Group widths need not divide the band.
    member = ((pos-begin+1)*np.asarray(counts)[age]-1)//(end-begin)
    return earlier+member


def recount(t,w,arm):
    exact = sum(i+1-128*max(0,i//128-w) for i in range(t))
    n = max(0,t//128-1-w)
    per_block = []
    for old in range(1,n+1):
        m = labels(128*old,arm)
        sizes = np.bincount(m)
        assert sizes.min()>=1 and sizes.sum()==128*old and not np.any(np.diff(m)<0)
        if arm=='Front64' and old>=4:
            assert np.all(sizes[-128:]==1)
        per_block.append(len(sizes))
    real = sum(per_block)
    width = max(per_block,default=0)
    pad = sum(width-x for x in per_block)
    packed = n*((w+1)*128+width)
    adds = 128*(127*n+max(0,n-2)+128*max(0,n-1))
    return dict(local=exact,groups=real,padded=pad,slots=exact+128*real,
                rectangles=min(t,128*(1+w))**2+128*packed,slot_macs=128*(exact+128*real),
                prefix_rows=128*n,scan_adds=adds,endpoints=n*(width+1),
                subtractions=128*n*width,scalings=128*n*width,
                packed_bytes=packed*512,scan_bytes=128*n*512,
                bias_bytes=packed*512,index_bytes=n*(2*width+1)*4)


def check_work(t,arm,saved):
    one,last = (recount(t,w,arm) for w in (1,4))
    assert one==saved['one'] and last==saved['four']
    shared = ('index_bytes','bias_bytes')
    assert saved['total']=={k:3*v+last[k] for k,v in one.items() if k not in shared}
    assert saved['static_bytes']==sum(one[k]+last[k] for k in shared)
    assert saved['dense']==4*sum(range(1,t+1))


def check_clock(data):
    rotate = ORDER[3:]+ORDER[:3]
    trials = data['trials']
    assert set(data['summary'])==set(ORDER)
    for order,trial in zip((ORDER,ORDER[::-1],rotate,rotate[::-1]),trials,strict=True):
        assert tuple(e['arm'] for e in trial)==order
        for r in trial:
            assert r['peak']>=r['resident']>0 and 0<r['seconds']<300
    indexed = [{r['arm']:r for r in run} for run in trials]
    for arm in ORDER:
        times = sorted(row[arm]['seconds'] for row in indexed)
        ratios = sorted(row['Dense']['seconds']/row[arm]['seconds'] for row in indexed)
        expected = dict(seconds=sum(times[1:3])/2,speedup=sum(ratios[1:3])/2,
                        low=ratios[0],high=ratios[-1],peak=max(row[arm]['peak'] for row in indexed))
        assert data['summary'][arm]==expected


def check_summary(records,timings,result):
    assert set(records)==set(timings)==set(result['starts'])=={'1461','1462'}
    draws = np.random.default_rng(223).choice(32,(5000,32),replace=True)
    weights = np.stack([np.bincount(row,minlength=32) for row in draws])
    tests = []
    practical = dict.fromkeys(ORDER[1:],True)
    for s,items in records.items():
        assert set(items)==set(ORDER)
        observed = result['starts'][s]
        base = items['Dense']
        check_clock(timings[s])
        for arm,record in items.items():
            loss = record['text']['bpb']
            assert abs(loss-base['text']['bpb']-observed['over_dense'][arm])<1e-12
            close = loss<=base['text']['bpb']+.05
            names = 5*record['medium']['both']>=4*base['medium']['both']
            speed = timings[s]['summary'][arm]['speedup']>=1.25
            assert observed['ordinary'][arm]==close and observed['medium'][arm]==names
            assert observed['fast'][arm]==speed
            assert observed['far_minus_dense'][arm]==record['far']['both']-base['far']['both']
            if arm!='Dense':
                practical[arm] &= close and names and speed
        assert set(observed['contrasts'])=={'Front64-Fold64','Front64-Back64'}
        for name,pair in observed['contrasts'].items():
            a,b = name.split('-')
            x = np.array(items[b]['text']['windows'])-items[a]['text']['windows']
            bounds = np.quantile((weights@x)/32,[.025,.975])
            np.testing.assert_allclose([x.mean(),*bounds],[pair['gain'],*pair['ci']],atol=1e-12,rtol=0)
            assert pair['passed']==(x.mean()>=.005 and bounds[0]>0)
            tests.append((x.mean(),bounds[0]))
    status = 'negative' if min(t[0] for t in tests)<.005 else (
        'inconclusive' if min(t[1] for t in tests)<=0 else 'success')
    assert result['decision']==status and result['joint']==practical


def inspect(out,fixture,prior):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    rec = read(out/'verified.json')
    setup = read(out/'setup.json')
    assert rec==read(out/'scores.json') and rec['setup']==sha(out/'setup.json')
    assert setup['code']['audit223']==sha(Path(__file__))
    assert setup['code']['fold_front']==sha(Path(__file__).with_name('fold_front.py'))
    assert setup['inputs']==read(fixture/'setup.json')['inputs']
    assert sha(prior/'verified.json')==setup['fold']==FOLD
    earlier = read(prior/'verified.json')
    assert earlier['setup']==sha(prior/'setup.json')
    old = read(prior/'setup.json')
    for k,v in old['code'].items():
        assert sha(Path(__file__).with_name(k+'.py'))==v==setup['code'][k]
    assert all(setup[k]==old[k] for k in ('weights','report','inputs','gpu','torch'))
    rows = read(fixture/'setup.json')['rows'][256:512]
    assert [r['group'] for r in rows]==[2]*128+[3]*128
    for t in (2048,8192):
        costs = rec['costs'][str(t)]
        assert set(costs)==set(ORDER[1:])
        assert earlier['costs'][str(t)]['Fold64']==costs['Fold64']==costs['Front64']==costs['Back64']
        for arm in ORDER[1:]:
            check_work(t,arm,costs[arm])
    check_summary(rec['records'],rec['timings'],rec['summary'])
    for seed,results in rec['records'].items():
        for label in ORDER:
            row = results[label]
            if label in ('Dense','Fold64'):
                assert row==earlier['records'][seed][label]
            text = row['text']
            assert len(text['windows'])==32 and abs(np.mean(text['windows'])-text['bpb'])<1e-10
            check_names(row,rows)
            if label!='Dense':
                assert row['slots']==rec['costs']['8192'][label]['total']['slots']
            print(seed,label,round(text['bpb'],6),row['medium']['both'],row['far']['both'],
                  round(rec['timings'][seed]['summary'][label]['speedup'],4))
        print(seed,rec['summary']['starts'][seed]['contrasts'])
    print('audit passed',rec['summary']['decision'],rec['summary']['joint'])


if __name__=='__main__':
    inspect(*map(Path,sys.argv[1:]))
