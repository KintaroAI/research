"""Independent CPU replay of F137 from the audited F135 loss arrays."""
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

SUMMARY = '808e2eaf39185682822e864de251bfd0be9c48eb609c9b04dc6c0f525aee8ebd'
MATERIAL = '8fb243f1e6090cab69cca01cb44f7fcba9c0acc1a181c2cec7f91aecd85a52bf'
PROBES = '9c4c70cfe9702aa8fe3ac9522ca193ddbf8f4a72d788fb87ac4d4d2b61c533c4'
# F135's repeat added tests and corrected its audit windows only. Pin both
# revisions and require identical input, assignment, forecast and summary hashes.
SOURCES = {'af3386be2b608c54906a0c7a697d44ad34e59fec',
           'c2856b844f5d13e2e2361cdcd8b372b71b9fdd6d'}
LOG = math.log(2)
METHODS = ('Always','Never','Blind','Rouse')


def sequential(suffix):
    """Update the posterior only after paying each next-character loss."""
    n = len(suffix)
    total = np.zeros(n)
    weights = np.full((n,2),-LOG)
    for values in suffix.transpose(1,0,2):
        joint = weights-values
        prediction = np.logaddexp(joint[:,0],joint[:,1])
        total -= prediction
        weights = joint-prediction[:,None]
    return total/(suffix.shape[1]*LOG)


def check(x,y,label):
    if isinstance(y,dict):
        assert type(x) is dict and x.keys()==y.keys(),label
        for key,value in y.items():
            check(x[key],value,label+'/'+key)
    elif isinstance(y,float):
        assert type(x) is float and abs(x-y)<1e-11,(label,x,y)
    else:
        assert type(x) is type(y) and x==y,(label,x,y)


def read_trial(root, i, old, material, versions):
    path = root/f'{i:02}'
    with np.load(path/'data.npz') as z:
        train, probes = z['Fresh'],z['tests']
    assert train.shape==(16384,129) and train.dtype==np.uint8
    assert probes.shape==(1012,129) and probes.dtype==np.uint8
    assert sha256(probes.tobytes()).hexdigest()==PROBES
    case = old['cases'][f'{i:02}']
    assert case['seed']==2702+i%2
    ref = case['arms']['Twice']
    folder = path/f'0{case["seed"]-2700}'/'Fresh'/'Twice'
    state = json.loads((folder/'state.json').read_bytes())
    assert state['source'] in SOURCES
    versions.add(state['source'])
    with np.load(folder/'trace.npz') as z:
        raw, decisions = z['online'],z['updates']
    test = np.load(folder/'test_16384.npy')
    for array in (train, probes, raw, decisions, test):
        material.update(array.tobytes())
    assert raw.shape==(16384,128,2) and decisions.shape==(16384,)
    assert test.shape==(1012,128,2) and test.dtype==raw.dtype==np.float32
    assert np.isfinite(raw).all() and np.isfinite(test).all() and test.min()>=0
    t = state['trigger']
    assert t==ref['trigger'] and 0<t<=15360
    assert np.all(raw[:t,:,1]==-1) and raw[:,:,0].min()>=0 and raw[t:].min()>=0
    assert decisions.dtype==np.uint8 and not decisions[:t].any()
    sums = raw[t:].astype(float).sum(axis=1)
    np.testing.assert_array_equal(decisions[t:],sums[:,1]<sums[:,0])
    assert ref['cost']['second']==decisions.sum()
    return raw[-1024:], decisions[-1024:], test, ref['probes']['16384']


def replay(raw, decisions, test, ref):
    wins = np.bincount(decisions,minlength=2)
    busy = int(np.argmax(wins))
    def prefix(rows):
        return [math.fsum(line)/(32*LOG) for line in rows[:,:32,busy]]
    history = prefix(raw)
    mean, sd = statistics.fmean(history), statistics.stdev(history)
    cutoff = mean+sd
    rule = dict(busy=busy,wins=int(wins[busy]),mean=mean,sd=sd,cutoff=cutoff)
    x = np.asarray(prefix(test))
    mask = x>cutoff
    n = len(mask)
    k = int(mask.sum())
    both = sequential(test[:,32:])
    alone = test[:,32:,busy].astype(float).sum(axis=1)/(96*LOG)
    served = alone.copy()
    served[mask] = both[mask]
    blind = (k*both+(n-k)*alone)/n
    scores = dict(Never=alone,Always=both,Rouse=served,Blind=blind)

    def aggregate(idx):
        diff = served[idx]-both[idx]
        hits = int(mask[idx].sum())
        nrows = len(diff)
        return dict(n=nrows,called=hits,fraction=hits/nrows,
                    bpc={m:math.fsum(v[idx])/nrows for m,v in scores.items()},
                    excess=math.fsum(diff)/nrows,missed=int((diff>0).sum()),
                    lost=math.fsum(z for z in diff if z>0)/nrows,
                    avoided=-math.fsum(z for z in diff if z<0)/nrows)
    styles = dict(story=aggregate(np.arange(506)), play=aggregate(np.arange(506,1012)))
    checks = {}
    for name,row in styles.items():
        check(row['bpc']['Always'],ref[name]['pair'],name+' F135 pair')
        check(row['bpc']['Never'],ref[name][('first','second')[busy]],name+' F135 busy')
        checks[name] = row['excess']<=.03
    cost = sum(32+96+(128 if flag else 0) for flag in mask)
    targets = dict(Always=n*256,Never=n*128,Rouse=cost,Blind=k*256+(n-k)*128)
    saved = (targets['Always']-cost)/targets['Always']
    checks['cost'] = saved>=.15
    checks['passed'] = all(checks.values())
    result = dict(rule=rule, styles=styles, all=aggregate(np.arange(n)),
                  targets=targets,saving=saved,gates=checks)
    return result,dict(scores,prefix=x,called=mask)


def verify(prior,out):
    assert sha256((prior/'summary.json').read_bytes()).hexdigest()==SUMMARY
    old = json.loads((prior/'summary.json').read_bytes())
    with np.load(out/'passages.npz') as z:
        data = {k:z[k] for k in z}
    assert set(data)=={'prefix','called',*METHODS}
    for key,x in data.items():
        assert x.shape==(12,1012) and x.dtype==(np.bool_ if key=='called' else np.float64)
    material = sha256()
    cases, versions = {}, set()
    for i in range(12):
        name = f'{i:02}'
        cases[name],series = replay(*read_trial(prior,i,old,material,versions))
        for k,v in series.items():
            if k=='called':
                np.testing.assert_array_equal(data[k][i],v)
            else:
                np.testing.assert_allclose(data[k][i],v,rtol=0,atol=1e-11)
        print(name,'verified 1024 historical wins, threshold, 1012 invitations, scores and costs')
    assert len(versions)==1 and material.hexdigest()==MATERIAL
    print('Pinned F135 source and arrays',next(iter(versions)),MATERIAL)
    totals = {k:sum(c['gates'][k] for c in cases.values()) for k in ('story','play','cost','passed')}
    actual = json.loads((out/'summary.json').read_bytes())
    check(actual,dict(cases=cases,counts=totals,passed=totals['passed']==12),'summary')
    payload = dict(summary=actual,prefix=data['prefix'].tolist(),benefit=(data['Never']-data['Always']).tolist())
    assert (out/'comparison.html').read_text().count('const src='+json.dumps(payload,allow_nan=False))==1
    print('All material, trajectories, comparisons, gates and viewer verified.',totals)


def compare(left,right):
    assert left.resolve()!=right.resolve()
    with np.load(left/'passages.npz') as a, np.load(right/'passages.npz') as b:
        assert set(a)==set(b)=={'called','prefix',*METHODS}
        for key in a:
            np.testing.assert_array_equal(a[key],b[key],strict=True)
    for name in ('summary.json','comparison.html'):
        assert (left/name).read_bytes()==(right/name).read_bytes(),name
    print('Exact repeat of every invitation, loss, cost, gate and viewer.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if sys.argv[1]=='--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        verify(*map(Path,sys.argv[1:]))
