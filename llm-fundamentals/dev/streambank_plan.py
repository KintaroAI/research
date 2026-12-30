"""F389. Causal FIFO schedules for fixed queries at three unannounced offsets."""
from pathlib import Path

import numpy as np

from audit257 import digest,load
from audit329 import arrays
import confirm_panel as panel

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00377-subword-streambank.json'
F386 = '879bf2f82a379ea64bd62047551407f6908c31fbf7bf0cbc51a38d29ec3b8593'
GAPS = (0,32,96)
eq = np.testing.assert_array_equal


def archive(folder):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    assert digest(folder/'verified.json')==F386
    results = load(folder/'verified.json')
    assert results==load(folder/'scores.json') and results['setup']==digest(folder/'setup.json')
    cfg = load(folder/'setup.json')
    assert cfg['f383']==panel.F383 and digest(folder/'source.json')==cfg['source']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for k,h in results['raw'].items():
        assert digest(folder/(k+'.npz'))==h
    return cfg


def sources(p,pilot):
    newer = arrays(p[386]/'panel.npz')
    prior = arrays(p[376]/'panel.npz')
    section = slice(None,256) if pilot else slice(256,None)
    active = newer['active'][section]
    pool = np.vstack([source['fill'][section] for source in (prior,newer)])
    reserve = {bytes(row[96-g:160-g]) for row in newer['active'] for g in GAPS}
    assert len(reserve)==4096*3
    rng = np.random.default_rng(3892 if pilot else 3891)
    keep = []
    size = 480 if pilot else 43008
    for i in rng.permutation(len(pool)):
        key = bytes(pool[i])
        if key not in reserve:
            reserve.add(key)
            keep.append(i)
            if len(keep)==size:
                break
    assert len(keep)==size
    selected = np.asarray(keep,dtype='i4')
    return active,pool[selected],selected


def schedule(pilot):
    """No trial order or later write is needed for a current decision."""
    n,size,added = (256,384,16) if pilot else (3840,24576,3072)
    rng = np.random.default_rng(3892 if pilot else 3891)
    order = rng.permutation(n).reshape(4,2,2,-1)
    wave,bank,delay,group = np.indices(order.shape)
    meta = np.empty((n,4),dtype='i4')
    meta[order] = np.stack([wave,bank,2*delay,group%3],axis=-1)
    questions = [[] for _ in range(6)]
    for story,(w,_,d,_) in enumerate(meta):
        questions[w+d].append(story)
    live = np.tile(np.arange(n,n+size),(2,1))
    frames = []
    for w in range(6):
        common = n+size+added*w+np.arange(added)
        arrivals = []
        for b in range(2):
            group = np.r_[order[w,b].ravel(),common] if w<4 else common
            arrivals.append(rng.permutation(group))
        live = np.column_stack((live,np.stack(arrivals)))[:,-size:]
        query = np.stack([rng.permutation(questions[w]) for _ in range(2)])
        ids,lookup = np.unique(live.ravel(),return_inverse=True)
        frames.append(dict(live=ids.astype('i4'),bank=lookup.reshape(2,size).astype('i4'),
                           query=query.astype('i4')))
    return meta,frames


def gaps(meta,rotation):
    assert rotation in (0,1,2)
    return np.asarray(GAPS)[(meta[:,3]+rotation)%3]


def materialize(active,distractors,meta,frame,rotation):
    """The reader sees only current records and queries. Return targets separately later."""
    n = len(active)
    live = frame['live']
    ix = live[live<n]
    g = gaps(meta,rotation)[ix]
    records = active[ix[:,None],96-g[:,None]+np.arange(64)]
    bank = np.vstack((records,distractors[live[live>=n]-n]))
    q = active[frame['query'].ravel(),160:256].copy()
    assert len(bank)==len(live) and np.diff(live).min()>0
    return bank,q


def references(active,meta,query,rotation):
    offset = gaps(meta,rotation)[query]
    truth = active[query[:,None],96-offset[:,None]+np.arange(64)]
    return active[query],truth


def visibility(frame,n):
    """Only use this after the wave's choices are immutable."""
    bank = frame['live'][frame['bank']]
    query = frame['query']
    positions = np.full((2,n),-1,dtype='i4')
    for j in range(2):
        subset = bank[j]<n
        positions[j,bank[j,subset]] = np.flatnonzero(subset)
    labels = positions[np.arange(2)[:,None],query].ravel()
    yes,no = (np.flatnonzero(mask) for mask in (labels>=0,labels<0))
    ids = query.ravel()
    a,b = yes[np.argsort(ids[yes])],no[np.argsort(ids[no])]
    eq(ids[a],ids[b])
    assert len(a)==len(query[0]) and len(set(ids[a]))==len(a)
    return labels,a,b
