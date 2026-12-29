"""F220 independent CPU recount of placement, quality and timing claims."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

VOTES = '016f9e3f7a672a0ac1ed4867891297bd0cfc7fe62d8ec355981546b1353c7cd8'
SEARCH = '70a7062065066c8265d8b915353923160c4c72019e5ad810409ee3e7542221ab'
NAMES = '6ccf7e592defb252f45d6b10750ed822eac521bafe3ee74842e9d5fbc16fef86'
LIVE = ('Fold8','Fold32','Fold64','Uniform8','Uniform32','Uniform64','Unit32')
ORDER = ('Dense','Fold32','Uniform32','Unit32','Fold8','Uniform8','Fold64','Uniform64','MeanMass')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels(c,arm):
    """Map individual original positions to group IDs independently of endpoint tables."""
    assert c>0 and c%128==0 and arm in LIVE
    groups = int(''.join(v for v in arm if v.isdigit()))
    bands = (c//128).bit_length()
    pos = np.arange(c)
    if arm.startswith('Uniform'):
        return ((pos+1)*(groups*bands)-1)//c
    # Ages 1, 2..3, 4..7, ... and a possibly clipped oldest interval.
    level = np.floor(np.log2((c-1-pos)//128+1)).astype(int)
    stop = c-128*((1<<level)-1)
    first = np.maximum(stop-128*(1<<level),0)
    return (bands-1-level)*groups+(pos-first)*groups//(stop-first)


def recount(t,w,arm):
    exact = sum(i+1-128*max(0,i//128-w) for i in range(t))
    n = max(0,t//128-1-w)
    per_block = []
    for old in range(1,n+1):
        membership = labels(128*old,arm)
        counts = np.bincount(membership)
        assert counts.min()>=1 and counts.sum()==128*old
        assert not np.any(np.diff(membership)<0)
        per_block.append(len(counts))
    real = sum(per_block)
    width = max(per_block,default=0)
    padded = sum(width-k for k in per_block)
    packed = n*((1+w)*128+width)
    dense = min(t,(w+1)*128)
    adds = (127*n+max(0,n-2)+128*max(0,n-1))*128
    return dict(local=exact,groups=real,padded=padded,slots=exact+128*real,
                rectangles=dense*dense+packed*128,slot_macs=128*(exact+128*real),
                prefix_rows=128*n,scan_adds=adds,endpoints=n*(width+1),
                subtractions=128*n*width,scalings=128*n*width,
                packed_bytes=packed*512,scan_bytes=128*n*512,
                bias_bytes=packed*128*4,index_bytes=n*(2*width+1)*4)


def check_work(t,arm,record):
    one,last = (recount(t,w,arm) for w in (1,4))
    assert one==record['one'] and last==record['four']
    common = ('bias_bytes','index_bytes')
    assert record['total']=={k:3*v+last[k] for k,v in one.items() if k not in common}
    assert record['static_bytes']==sum(one[k]+last[k] for k in common)
    assert record['dense']==4*sum(range(1,t+1))


def check_clock(data):
    rotated = ORDER[4:]+ORDER[:4]
    passes = data['trials']
    assert set(data['summary'])==set(ORDER)
    for order,trial in zip((ORDER,ORDER[::-1],rotated,rotated[::-1]),passes,strict=True):
        assert tuple(e['arm'] for e in trial)==order
        for r in trial:
            assert r['peak']>=r['resident']>0 and 0<r['seconds']<480
    indexed = [{r['arm']:r for r in trial} for trial in passes]
    for label in ORDER:
        ratios = [run['Dense']['seconds']/run[label]['seconds'] for run in indexed]
        durations = sorted(run[label]['seconds'] for run in indexed)
        expected = dict(seconds=(durations[1]+durations[2])/2,speedup=sum(sorted(ratios)[1:3])/2,
                        low=min(ratios),high=max(ratios),peak=max(r[label]['peak'] for r in indexed))
        assert data['summary'][label]==expected


def check_names(data,rows):
    scores = np.asarray(data['scores'])
    assert scores.shape==(256,2,2) and np.isfinite(scores).all()
    for label,part in [('medium',slice(128)),('far',slice(128,None))]:
        a,b = np.moveaxis(scores[part],1,0)
        x,y = a[:,0]-a[:,1],b[:,1]-b[:,0]
        win = np.minimum(x,y)>0
        values = data[label]
        assert values['n']==len(win)==128
        assert values['both']==win.sum() and values['reversed']==(np.maximum(x,y)<0).sum()
        average = (x+y)/2
        assert values['positive']==(average>0).sum()
        orig = [x[i] if row['original']==0 else y[i] for i,row in enumerate(rows[part])]
        def accuracy(z):
            v = np.asarray(z)
            return ((v>0).sum()+.5*(v==0).sum())/v.size
        np.testing.assert_allclose([values[k] for k in ('mean','median','accuracy','original')],
            [average.mean(),np.median(average),accuracy([x,y]),accuracy(orig)],rtol=0,atol=1e-10)


def check_summary(records,summary):
    assert set(records)==set(summary['starts'])=={'1461','1462'}
    draws = np.random.default_rng(220).choice(32,(5000,32),replace=True)
    weights = np.stack([np.bincount(row,minlength=32) for row in draws])
    tests = []
    joint = dict.fromkeys(records['1461'],True)
    for s,items in records.items():
        observed = summary['starts'][s]
        base = items['Dense']
        for arm,item in items.items():
            delta = item['text']['bpb']-base['text']['bpb']
            assert abs(delta-observed['over_dense'][arm])<1e-12
            close = item['text']['bpb']<=base['text']['bpb']+.05
            recalled = item['medium']['both']>=.8*base['medium']['both']
            assert observed['ordinary'][arm]==close and observed['medium'][arm]==recalled
            joint[arm] &= close and recalled
        expected = {f'Fold{k}-Uniform{k}' for k in (8,32,64)}
        expected |= {'Fold32-'+name for name in ('MeanMass','Search','Dense','Unit32')}
        assert set(observed['contrasts'])==expected
        for name,pair in observed['contrasts'].items():
            a,b = name.split('-')
            x = np.array(items[b]['text']['windows'])-items[a]['text']['windows']
            bounds = np.quantile((weights@x)/32,[.025,.975])
            np.testing.assert_allclose([x.mean(),*bounds],[pair['gain'],*pair['ci']],atol=1e-12,rtol=0)
            assert pair['passed']==(x.mean()>=.005 and bounds[0]>0)
            if name=='Fold32-Uniform32':
                tests.append((x.mean(),bounds[0]))
    assert joint==summary['joint']
    status = 'negative' if min(t[0] for t in tests)<.005 else (
        'inconclusive' if min(t[1] for t in tests)<=0 else 'success')
    assert summary['decision']==status


def inspect(out,fixture,votes,transfer,retry):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    rec = read(out/'verified.json')
    setup = read(out/'setup.json')
    assert rec==read(out/'scores.json') and rec['setup']==sha(out/'setup.json')
    assert setup['code']['audit220']==sha(Path(__file__))
    assert setup['inputs']==read(fixture/'setup.json')['inputs']
    for directory,expected,field in ((votes,VOTES,'votes'),(transfer,SEARCH,'transfer'),(retry,NAMES,'retry')):
        assert sha(directory/'verified.json')==setup[field]==expected
        assert read(directory/'verified.json')['setup']==sha(directory/'setup.json')
    archived = read(votes/'verified.json')['records']
    key = read(transfer/'verified.json')['seeds']
    prior = read(retry/'verified.json')['results']
    rows = read(fixture/'setup.json')['rows'][256:512]
    assert [r['group'] for r in rows]==[2]*128+[3]*128
    for t in (2048,8192):
        for arm in LIVE:
            check_work(t,arm,rec['costs'][str(t)][arm])
    check_summary(rec['records'],rec['summary'])
    for seed,results in rec['records'].items():
        assert set(results)==set(LIVE)|{'Dense','Wide4','MeanMass','Search'}
        for arm in ('Dense','Wide4','MeanMass'):
            assert results[arm]==archived[seed][arm]
        for field in ('scores','medium','far'):
            assert results['Search'][field]==prior[seed]['SearchBase'][field]
        old = key[seed]['arms']['Key']
        assert sha(transfer/f'{seed}-Key.npy')==old['sha']
        assert results['Search']['text']['windows']==[v[0] for v in old['rows']]
        check_clock(rec['timings'][seed])
        for label,v in results.items():
            assert len(v['text']['windows'])==32
            assert abs(np.mean(v['text']['windows'])-v['text']['bpb'])<1e-10
            check_names(v,rows)
            if label in LIVE:
                assert rec['costs']['8192'][label]['total']['slots']==v['slots']
            timed = rec['timings'][seed]['summary'].get(label)
            print(seed,label,round(v['text']['bpb'],6),v['medium']['both'],v['far']['both'],
                  round(timed['speedup'],4) if timed else '-')
        print(seed,'paired',rec['summary']['starts'][seed]['contrasts']['Fold32-Uniform32'])
    print('audit passed',rec['summary']['decision'],rec['summary']['joint'])


if __name__=='__main__':
    inspect(*map(Path,sys.argv[1:]))
