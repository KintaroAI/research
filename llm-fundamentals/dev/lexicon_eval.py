"""F326. Write a set of 9-bit IDs. Only equality between integers is used at read time."""
from itertools import combinations

import numpy as np

import breadth_probe as probe

WIDTHS = (8,16,32)
SHAPE = (48,2,8)
SYMBOLS = 512
FOLDS = tuple(combinations(range(4),2))
VIEWS = ('intact','neutral','fixed','rotated','separate')


def separate(ids):
    """This auxiliary control can see the opposing gallery's subwords."""
    assert ids.shape == (*SHAPE,16)
    keep = np.ones_like(ids,dtype=bool)
    for g in range(48):
        for d in (0,1):
            keep[g,d] = ~np.isin(ids[g,d],ids[g,1-d])
    return keep


def pack(ids):
    """Canonical ordering removes even the within-address strength information."""
    assert np.issubdtype(ids.dtype,np.integer) and ids.shape[-1] in WIDTHS
    assert ids.min()>=0 and ids.max()<SYMBOLS
    order = np.sort(ids,axis=-1)
    assert (order[...,1:]>order[...,:-1]).all()
    bits = (order.astype('u2')[...,None]>>np.arange(9))&1
    return np.packbits(bits.reshape(*ids.shape[:-1],-1),axis=-1,bitorder='little')


def write_scores(z,n=16):
    assert z.shape[-1]==SYMBOLS and np.isfinite(z).all()
    return pack(np.argsort(-z,axis=-1,kind='stable')[...,:n])


def read(packet):
    assert packet.dtype==np.uint8 and packet.shape[-1] in (9,18,36)
    b = np.unpackbits(packet,axis=-1,bitorder='little')
    groups = b.reshape(*packet.shape[:-1],-1,9)
    ids = groups @ (1<<np.arange(9,dtype='u2'))
    assert (ids[...,1:]>ids[...,:-1]).all()
    return ids


def binary(ids):
    out = np.zeros((*ids.shape[:-1],SYMBOLS),dtype='u1')
    np.put_along_axis(out,ids,1,axis=-1)
    return out


def cross(features):
    """Queries stay fixed when the opposite marker is moved to a different story."""
    assert features.shape[:4] == (10,*SHAPE)
    q = features[[0,1,0,0,0,0,0,0,0,9]]
    return q @ features[:,:,::-1].swapaxes(-2,-1)


def subwords(ids,keep):
    """Raw token overlap with repeated IDs counted once per side."""
    bag = np.zeros((*SHAPE,10000),dtype='u1')
    scores = []
    for j in (*range(9),0):
        bag.fill(0)
        x = ids[j]
        if len(scores)==9:
            at = np.nonzero(keep)
            bag[(*at[:-1], x[at])] = 1
        else:
            np.put_along_axis(bag,x,1,axis=-1)
        if not scores:
            original = bag.copy()
        q = bag if len(scores) in (0,1,9) else original
        scores.append(q @ bag[:,::-1].swapaxes(-2,-1))
    sim = np.array(scores)
    assert not sim[-1].any()
    return sim


def cosine(z):
    return cross(probe.center(z,0.))


def score(sim,ids,decoded,pos):
    assert sim.shape==(10,*SHAPE,8)
    r = probe.performance(sim[:9],source=ids,decoded=decoded,pos=pos)
    r['separate'] = probe.interval(probe.votes(sim[-1]).diagonal(axis1=-2,axis2=-1))
    r['separate_ties'] = int((probe.votes(sim[-1]).max(-1)<1).sum())
    return r


def describe(packet,x,sim):
    """Only the intact panel. Keep occupancy apart from accuracy."""
    counts = x.reshape(-1,SYMBOLS).sum(0)
    u = counts[counts>0] / counts.sum()
    unique,multiplicity = np.unique(packet.reshape(768,-1),axis=0,return_counts=True)
    true = sim.diagonal(axis1=-2,axis2=-1)
    false = sim[:,:,~np.eye(8,dtype=bool)]
    return dict(used=int(len(u)),unique=len(unique),peak=float(multiplicity.max()/768),
                common=float(counts.max()/768),entropy=float(-(u*np.log2(u)).sum()),
                shared_true=int((true>0).sum()),shared_other=int((false>0).sum()),
                true_mean=float(true.mean()),other_mean=float(false.mean()),
                no_overlap=int((sim.max(-1)==0).sum()),bytes=packet.nbytes//768)


def transfer(raw,words):
    """Choose one group symbol using labeled support only. Evaluate two unseen marker roles."""
    assert raw.shape==(2,*SHAPE,SYMBOLS) and words.shape==SHAPE
    selectors = []
    hits = np.zeros(raw.shape[:-1])
    count = np.zeros(SHAPE,dtype='i4')
    for training in FOLDS:
        use = np.isin(words,training)
        assert (use.sum((0,1))==48).all()
        yes = (raw[0]*use[...,None]).sum((0,1),dtype='i4')
        # 7 * same-group count - all other groups, with 48 support examples each.
        chosen = (8*yes-yes.sum(0)).argmax(1)
        selectors.append(chosen)
        vote = probe.votes(raw[...,chosen])
        correct = vote.diagonal(axis1=-2,axis2=-1)
        hits += correct*(~use)
        count += ~use
    assert (count==3).all()
    hits /= 3
    result = dict(intact=float(hits[0].mean()),neutral=float(hits[1].mean()),
                  families=hits[0].mean((0,1)).tolist(),selectors=np.stack(selectors).tolist())
    return result,hits


def from_scores(z,ids,decoded,pos,words):
    """Search through a physically packed message. Full scores are a separate diagnostic."""
    arrays = dict(scores=z)
    models = {}
    for n in WIDTHS:
        key = str(n)
        wire = write_scores(z,n)
        x = binary(read(wire))
        sim = cross(x)
        r = score(sim,ids,decoded,pos)
        r['usage'] = describe(wire[0],x[0],sim[0])
        r['transfer'],hits = transfer(x[:2],words)
        arrays.update({k+key:v for k,v in [('wire',wire),('intersection',sim),('transfer',hits)]})
        models[key] = r
    arrays['cosine'] = cosine(z)
    models['cosine'] = score(arrays['cosine'],ids,decoded,pos)
    return models,arrays


def comparisons(models,prior):
    primary = models['Adjacent']['16']
    intact = primary['intact']
    comparisons = {k:v['intact'] for k,v in prior.items()}
    comparisons.update({name:v['16']['intact'] for name,v in models.items() if name!='Adjacent'})
    comparisons.update({k:v['intact'] for k,v in models['Adjacent'].items() if k!='16'})
    comparisons.update(neutral=primary['neutral'])
    gaps = {k:probe.delta(intact,r) for k,r in comparisons.items()}
    gaps['joint'] = probe.delta(primary['joint'],primary['uniform'])
    for name in ('Initial','Rotated'):
        gaps[name+'_separate'] = probe.delta(primary['separate'],models[name]['16']['separate'])
    usage = primary['usage']
    evidence = dict(chance=bool(intact['ci95'][0]>.125),
                    separated=bool(primary['separate']['ci95'][0]>.125),
                    sides=min(primary['directions'])>.125,
                    families=sum(x>.125 for x in primary['families'])>=6,
                    active=usage['used']>=128,spread=usage['peak']<=.05)
    for k in ('neutral','Initial','Rotated','Trigram'):
        evidence[k] = gaps[k]['ci95'][0]>0
    signal = all(evidence.values())
    gates = dict(signal=signal,rate=intact['estimate']>=.25,
                 literal=gaps['Count48']['ci95'][0]>0,
                 margin=gaps['Counts']['ci95'][0]>-.05,
                 recovered=primary['joint']['estimate']>.2,
                 uniform=gaps['joint']['ci95'][0]>0)
    return dict(evidence=evidence,gates=gates,gaps=gaps,decision='success' if all(gates.values()) else 'negative')
