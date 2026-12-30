"""F298. Recount rows and child errors independently of the PyTorch model."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
from audit270 import interval
from audit280 import check_steps, digits, quality

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00286-subword-edges.json'
LABELS = ('Root','FrozenUp','FrozenBoth','Up','Both')


def bound(f263,f280,meta,starts):
    for arm,src in [('f263',f263),('f280',f280)]:
        assert digest(src/'verified.json')==meta[arm]
        s = load(src/'verified.json')
        assert s==load(src/'scores.json') and digest(src/'setup.json')==s['setup']
    assert load(f280/'setup.json')['f263']==meta['f263']
    check_steps(f280,'Hybrid',s['updates']['Hybrid'],starts)
    assert digest(f263/'Mean.pt')==load(f263/'verified.json')['updates']['Mean']['weights']


def inventory(p):
    assert p.shape==(len(p),96) and p.dtype==np.uint8
    f = digits(p,'Hybrid')
    _,count = np.unique(p,axis=0,return_counts=True)
    probs = np.stack([(f==j).mean(0) for j in range(4)])
    values = probs[probs>0]
    return dict(unique=len(count),top=float(count.max()/len(p)),
                constant=int((probs==1.).sum()),entropy=float(-(values*np.log2(values)).sum()))


def statistics(r,ids):
    a = quality(ids,r['choice3'],r['cost'],r['donor'],r['write3'])
    a.update(replaced=[float((r[k]==ids).mean()) for k in ('left','right')])
    a['depths'] = {}
    for d in range(4):
        p = r['write'+str(d)]
        assert p.shape==(len(ids)*(8>>d),96)
        hit = (r['choice'+str(d)]==ids).reshape(len(p),8<<d)
        info = dict(acc=float(hit.mean()),exact=float(hit.all(1).mean()),written=inventory(p))
        if d<3:
            q = r['expand'+str(d)]
            assert p.shape==q.shape
            info.update(generated=inventory(q),bit_error=float(np.unpackbits(p^q).mean()),
                        exact_packet=float((p==q).all(axis=1).mean()))
        a['depths'][str(d)] = info
    return a


def verdict(scores,diff):
    a = scores['Both']
    ok = dict(recovery=a['acc']>=.80,donor=a['acc']-a['shuffle']>=.30,
              retained=diff['Both-Root']['ci95'][0]>-.05,
              spread=max(x['written']['top'] for x in a['depths'].values())<=.05)
    return ok,'success' if all(ok.values()) else 'negative'


def recount(out,f257,f263,f280):
    meta = load(out/'setup.json')
    result = load(out/'scores.json')
    assert result==load(out/'verified.json') and result['setup']==digest(out/'setup.json')
    assert digest(SPEC)==meta['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for name,h in meta['code'].items():
        assert digest(HERE/(name+'.py'))==h
    spec = load(SPEC)
    for g,obs in zip(spec['input']+spec['control']+spec['measurement'],meta['observations'],strict=True):
        assert g['group']==obs['group'] and g['metric']==obs['metric'] and g['min_count']<=obs['count']
        assert g['op']=='==' and g['limit']==obs['value']==0
    assert digest(f257/'verified.json')==meta['f257']
    s = load(f257/'verified.json')['splits']
    for split in ('train','validation','report'):
        assert digest(f257/(split+'.bin'))==s[split]['sha']
    starts = np.random.default_rng(2701).integers(s['train']['tokens']-63,size=(40000,32))
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    bound(f263,f280,meta,starts)
    for name in ('Up','Both'):
        check_steps(out,name,result['updates'][name],starts)
    original = np.load(f280/'Hybrid.npz')
    replay = load(out/'agreement.json')
    assert set(replay)==set(result['raw'])==set(result['scores'])==set(LABELS)
    assert max(replay.values())<=1e-5
    rows = {}
    for label in LABELS:
        path = out/(label+'.npz')
        assert digest(path)==result['raw'][label]
        r = dict(np.load(path))
        a = result['scores'][label]
        assert a==statistics(r,ids)
        np.testing.assert_array_equal(np.roll(r['choice3'],1024,axis=0),r['donor'])
        rows[label] = (r['choice3']==ids).mean(1)
        if label=='Root':
            for k,ref in [('choice3','pred'),('choice0','leaf'),('write3','wire')]:
                np.testing.assert_array_equal(r[k],original[ref])
        if label=='FrozenUp':
            up = [r['write'+str(j)] for j in range(4)]
        if label=='FrozenBoth':
            for d in range(4):
                np.testing.assert_array_equal(r['write'+str(d)],up[d])
        for d in range(4):
            u = a['depths'][str(d)]
            n = 8*2**d
            correct = (ids==r['choice'+str(d)])
            assert u['acc']==correct.sum()/ids.size
            assert u['exact']==np.mean(correct.reshape(-1,n).sum(1)==n)
            b = r['write'+str(d)]
            assert b.shape==(ids.size//n,96)
            count = np.unique(b.view('V96'),return_counts=True)[1]
            assert u['written']['top']==max(count)/len(b)
            if d<3:
                xor = np.bitwise_xor(b,r['expand'+str(d)])
                assert u['exact_packet']==1.-np.mean(xor.any(1))
                assert u['bit_error']==np.bitwise_count(xor).sum()/(len(b)*768)
    for a,b in [('Both','Root'),('Up','Root'),('Both','Up'),('Both','FrozenBoth'),('Up','FrozenUp')]:
        assert result['effects'][a+'-'+b]==interval(rows[a]-rows[b])
    p = result['scores']['Both']
    ok = (p['acc']>=.8 and p['acc']-p['shuffle']>=.3 and
          result['effects']['Both-Root']['ci95'][0]>-.05 and
          all(v['written']['top']<=.05 for v in p['depths'].values()))
    assert ok==all(result['checks'].values())==(result['decision']=='success')
    print('F298 CPU replay verified',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    recount(*map(Path,sys.argv[1:]))
