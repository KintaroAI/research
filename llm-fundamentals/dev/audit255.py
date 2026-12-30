"""F255. Check all final reads on repeated raw vectors and recount gains independently."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import audit228
import audit236
import audit242

ARMS = ('Base','Key4','KeysOnly','ValuesOnly','Swap')


def cover(split):
    def array(z):
        return z.cpu().numpy()
    a,l,parents,depths,leaves = map(array,(split.a,split.l,split.left,split.depth,split.leaf))
    for i in range(len(a)):
        for j in range(4):
            starts = a[i,split.n+j::4]
            levels = l[i,split.n+j::4]
            pieces = [(int(x),int(x)+(1<<int(d))) for x,d in zip(starts,levels) if d>=0]
            begin = int(parents[i,j])
            assert len(pieces)==int(depths[i,j])+1
            assert pieces[-1][0]==leaves[i,j]
            assert pieces[-2][0]==(pieces[-1][0]^1)
            assert all(r==q+1 for q,r in pieces[-2:])
            for x,y in sorted(pieces):
                assert x==begin and y>x
                begin = y
            yield int(begin!=parents[i,j]+(1<<int(depths[i,j])))


def direct(z,q,split,index):
    """Replace raw keys, values or siblings first. Group and sum with one vote per byte."""
    answers = {a:[] for a in ARMS}
    ids = slice(4*index,4*index+4)
    data = [split.bank.a,split.bank.l,split.a,split.l,split.left,split.depth,split.leaf]
    base,levels,exact,refined,left,depth,leaves = (x[ids].cpu().numpy() for x in data)
    for h in range(4):
        widths = audit236.check_cover(exact[h],refined[h],q)
        original = audit236.check_cover(base[h],levels[h],q)
        raw = z[:q+1,h,1:].astype(float)
        for arm in ARMS:
            x = raw.copy()
            for a,d,leaf in zip(left[h],depth[h],leaves[h],strict=True):
                span = slice(a,a+(1<<int(d)))
                if arm=='KeysOnly':
                    x[span,1] = raw[span,1].mean(0)
                elif arm=='ValuesOnly':
                    x[span,0] = raw[span,0].mean(0)
                elif arm=='Swap':
                    x[[leaf,leaf^1],1] = raw[[leaf^1,leaf],1]
            sizes = original if arm=='Base' else widths
            for w in np.unique(sizes):
                if w>1:
                    first = np.flatnonzero((sizes==w)&(np.arange(q+1)%w==0))
                    ix = first[:,None]+np.arange(w)
                    x[ix] = x[ix].mean(1,keepdims=True)
            scores = x[:,0]@z[q,h,0].astype(float)/8
            probs = np.exp(scores-scores.max())
            answers[arm].append((probs/probs.sum())@x[:,1])
    return {k:np.concatenate(v) for k,v in answers.items()}


def audit(data,ref,old,rows):
    def success(x):
        return (x[:,0,0]>x[:,0,1]) & (x[:,1,1]>x[:,1,0])
    results = data['records']
    assert set(results)==set(ARMS)
    raw = {a:np.asarray(record['scores']) for a,record in results.items()}
    rescued = success(raw['Key4']) & ~success(raw['Base'])
    assert int(rescued.sum())==old['mechanism']['n']==data['rescued']
    assert sorted(np.flatnonzero(rescued))==old['mechanism']['indices']
    assert data['work']=={k:v for k,v in ref['Key4']['cost'].items() if k!='stories'}
    short = np.asarray([q['gap']<1024 for q in rows])
    draws = np.random.default_rng(255).choice(256,(5000,256))
    for a,record in results.items():
        x = raw[a]
        assert x.shape==(256,2,2)
        audit228.recount(x,record)
        audit228.recount(x[short],record['short'])
        audit228.recount(x[~short],record['long'])
        assert int(sum(rescued&success(x)))==record['retained']
        for b in ('Base','Key4'):
            v = record['vs'][b]
            audit242.compare(x,raw[b],draws,v)
            delta = (raw[b]-x).trace(axis1=1,axis2=2)/2
            assert abs(v['cost']-delta.mean())<1e-10
            np.testing.assert_allclose(v['cost_ci'],np.quantile(delta[draws].mean(1),(.025,.975)),
                                       rtol=0,atol=1e-10)
    for k,x,y in [('Base',raw['Base'],np.asarray(ref['Base']['scores'])),
                  ('Key4',raw['Key4'],np.asarray(ref['Key4']['scores'])),
                  ('identity',raw['ValuesOnly'],raw['Base'])]:
        assert np.max(abs(x-y))==data['errors'][k]<=.001
        np.testing.assert_array_equal(success(x),success(y))
    k = results['KeysOnly']
    full = results['Key4']['vs']['Base']
    candidate = k['vs']['Base']
    assert full['gain']>0 and full['cost']<0
    tests = dict(net=candidate['gain']/full['gain']>=.8,retained=k['retained']/sum(rescued)>=.8,
                 positive=candidate['ci'][0]>0,cost=candidate['cost']/full['cost']>=.8)
    assert tests==data['conditions'] and all(tests.values())==data['passed']
    return all(tests.values())


def check(out,source,probe):
    def read(path):
        return json.loads(path.read_bytes())
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    meta = read(out/'setup.json')
    final = read(out/'verified.json')
    assert final['setup']==digest(out/'setup.json') and digest(out/'verified.json')==digest(out/'scores.json')
    assert meta['f242']==digest(source/'verified.json') and meta['f251']==digest(probe/'verified.json')
    ref = read(source/'verified.json')
    assert ref['setup']==digest(source/'setup.json')
    rows = read(source/'setup.json')['rows']
    prior = read(probe/'verified.json')['results']
    tests = [audit(final['results'][s],ref['results'][s],prior[s],rows) for s in ('1461','1462')]
    assert final['decision']==('success' if all(tests) else 'negative')
    print('F255 independent recount passed',final['decision'])


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
