"""F256. Rebuild selected subtrees from raw V and independently count decisions."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import audit228
import audit236
import audit242

ARMS = ('Base','Key4','KeysOnly','Detail32','Detail8')


def direct(z,q,split,index,values,compressed):
    """Traverse by child intervals. Recompute means directly on their original slices."""
    answers,errors = [],[]
    ids = slice(4*index,4*index+4)
    data = [split.a,split.l,split.left,split.depth,split.leaf,values]
    exact,refined,left,depth,leaves,decoded = (x[ids].cpu().numpy() for x in data)
    for h in range(4):
        widths = audit236.check_cover(exact[h],refined[h],q)
        raw = z[:q+1,h,1:].astype(float)
        for w in np.unique(widths):
            if w>1:
                first = np.flatnonzero((widths==w)&(np.arange(q+1)%w==0))
                ix = first[:,None]+np.arange(w)
                raw[ix] = raw[ix].mean(1,keepdims=True)
        for j in range(4):
            start,leaf = int(left[h,j]),int(leaves[h,j])
            width = 1<<int(depth[h,j])
            layers = [z[start:start+width,h,2]]
            while len(layers[-1])>1:
                v = layers[-1]
                layers.append((v[0::2]+v[1::2])/np.float32(2))
            cur = layers.pop()[0]
            worst = 0.
            node = 0
            step = 0
            while layers:
                children = layers.pop()
                delta = (children[2*node]-children[2*node+1])/np.float32(2)
                if compressed:
                    scale = np.max(abs(delta))/np.float32(127) or np.float32(1)
                    delta = np.rint(delta/scale).clip(-127,127).astype(np.int8)*scale
                width //= 2
                right = int(leaf>=start+width)
                sibling = start+(1-right)*width
                if right:
                    delta = -delta
                value = cur-delta
                pos = split.n+4*step+j
                assert exact[h,pos]==sibling and 1<<int(refined[h,pos])==width
                worst = max(worst,float(abs(value-decoded[h,pos]).max()))
                raw[sibling:sibling+width,1] = value
                cur = cur+delta
                start += right*width
                node = node*2+right
                step += 1
            assert start==leaf
            errors.append(max(worst,float(abs(cur-decoded[h,-4+j]).max())))
            raw[leaf,1] = cur
        scores = raw[:,0]@z[q,h,0].astype(float)/8
        probs = np.exp(scores-scores.max())
        answers.append((probs/probs.sum())@raw[:,1])
    return np.concatenate(answers),errors


def audit(data,ref,old,previous,rows):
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
    draws = np.random.default_rng(256).choice(256,(5000,256))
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
    assert data['work']==previous['work'] and previous['rescued']==data['rescued']
    for k in ('Base','Key4','KeysOnly','identity'):
        x,y = ((raw['Detail32'],raw['Key4']) if k=='identity' else
               (raw[k],np.asarray(previous['records'][k]['scores'])))
        assert np.max(abs(x-y))==data['errors'][k]<=.001
        np.testing.assert_array_equal(success(x),success(y))
    pairs = sum(8192>>i for i in range(1,7))*4
    assert data['storage']==dict(children=pairs*512,details=pairs*256,codes=pairs*64,scales=pairs*4)
    changed = sum(success(raw['Detail8'])!=success(raw['Key4']))
    delta = (raw['Key4']-raw['Detail8']).trace(axis1=1,axis2=2).mean()/2
    tests = dict(churn=changed<=5,cost=delta<=.05,bytes=68/512<=.15)
    assert tests==data['conditions'] and all(tests.values())==data['passed']
    return all(tests.values())


def check(out,source,probe,values):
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
    assert meta['f255']==digest(values/'verified.json')
    prev = read(values/'verified.json')['results']
    prior = read(probe/'verified.json')['results']
    tests = [audit(final['results'][s],ref['results'][s],prior[s],prev[s],rows) for s in ('1461','1462')]
    assert final['decision']==('success' if all(tests) else 'negative')
    print('F256 independent recount passed',final['decision'])


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
