"""F283. Shared schedules and retrieval metrics. No model or GPU dependencies."""
from hashlib import sha256
import numpy as np
from audit259 import _rank
import synopsis_gallery as gallery

SEED = 2831
FIELDS = ('Passage','Next','Synopsis')
FITS = ('Next','Synopsis','Shift')
CHECKS = (0,256,1024,2048,4096,8192)
RESERVED,BATCH,TRAIN = 16,256,1024
SPLITS = ('hard','random')


def schedule():
    """F281 batch indices, including the offset past all reserved records."""
    rng = np.random.default_rng(SEED)
    return np.concatenate([rng.permutation(TRAIN)+RESERVED for _ in range(8)])


def fields(f281):
    """The only raw inputs to a fit. No original row or name labels are returned."""
    with np.load(f281/'pairs.npz') as data:
        ids = {k:data[k] for k in FIELDS}
    for k,x in ids.items():
        assert x.shape==(RESERVED+TRAIN,BATCH,64 if k=='Passage' else 16)
        assert x.dtype==np.uint16 and x.max()<10000
    assert np.all((ids['Next']!=ids['Synopsis']).any(axis=2))
    return ids


def signature(packet):
    return sha256(np.ascontiguousarray(packet)).hexdigest()


def vectors(wire):
    """[n,1024] actual FP16 bytes to [n,512] signed coordinates."""
    assert wire.dtype==np.uint8 and wire.ndim==2 and wire.shape[1]==1024
    x = np.ascontiguousarray(wire).view('<f2').astype('f8')
    assert np.isfinite(x).all()
    assert np.max(np.abs(np.linalg.norm(x.reshape(-1,256),axis=1)-1))<.001
    return x


def similarities(q,p,calibration=None):
    """Cosine between complete rows. Input can have arbitrary feature width."""
    def normalize(a,k):
        x = np.asarray(a,dtype='f8').reshape(len(a),-1)
        if calibration is not None:
            ref = calibration[k]
            x = x-np.asarray(ref,dtype='f8').reshape(len(ref),-1).mean(0)
        assert np.isfinite(x).all()
        return (x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-30)).reshape(-1,4,x.shape[1])
    a,b = normalize(q,'q'),normalize(p,'p')
    assert a.shape==b.shape
    return a@b.transpose(0,2,1)


def spread(features):
    x = np.asarray(features).reshape(len(features),-1)
    _,counts = np.unique(np.ascontiguousarray(x).view(f'V{x.itemsize*x.shape[1]}'),return_counts=True)
    top = float(counts.max()/len(x))
    variance = float(x.var(axis=0,dtype='f8').sum())
    return dict(n=len(x),unique=len(counts),top=top,variance=variance,
                rank=_rank(x),collapsed=variance<.001 or top>.05)


def directional(t):
    return np.stack((t,np.argsort(t,axis=1)),axis=1)


def choices(sim,labels):
    """Return fractional addresses in physical candidate order, for either direction."""
    x = np.stack((sim,sim.transpose(0,2,1)),axis=1)
    assert np.isfinite(x).all()
    allowed = dict(four=np.ones(x.shape,dtype=bool))
    if (labels['rival']>=0).all():
        a,b = [directional(labels[k]) for k in ('truth','rival')]
        ok = np.arange(4)==a[...,None]
        allowed['two'] = ok|(np.arange(4)==b[...,None])
    for key,mask in allowed.items():
        z = np.where(mask,x,-np.inf)
        tied = z>=z.max(axis=3,keepdims=True)-1e-9
        yield key,tied/tied.sum(axis=3,keepdims=True)


def readout(sim,labels,ids,decoded):
    """Rank before scoring detail. Reference text is the true destination in each direction."""
    truth = directional(labels['truth'])
    result,arrays = {},{}
    for view,w in choices(sim,labels):
        width = 4 if view=='four' else 2
        arrays[view+'_votes'] = w
        records = []
        for d,key in enumerate(('passage','query')):
            bank = decoded[key].reshape(len(sim),4,-1)
            target = ids[key].reshape(bank.shape)[np.arange(len(sim))[:,None],truth[:,d]]
            same = target[:,:,None,:] == bank[:,None,:,:]
            right = np.arange(4)==truth[:,d,:,None]
            exact = same.all(3)
            available = (exact&right).sum(2)
            joint = (w[:,d]*right*exact).sum(2)
            records.append(dict(available=available,uniform=available/width,joint=joint,
                                gain=joint-available/width,exact=(w[:,d]*exact).sum(2),
                                token=(w[:,d]*same.mean(3)).sum(2)))
            # Retain a deterministic first address as well as the actual fractional votes.
            first = w[:,d].argmax(2)
            arrays[view+'_'+key] = bank[np.arange(len(sim))[:,None],first]
        masks = {view:np.ones(truth.shape,dtype=bool)}
        if view=='two' and labels['exact'].any():
            keep = labels['exact']
            masks['exact_two'] = np.stack((keep,np.take_along_axis(keep,truth[:,1],axis=1)),axis=1)
        for name,mask in masks.items():
            counts = mask.sum((1,2))
            metrics = {}
            for k in records[0]:
                data = np.stack([r[k] for r in records],axis=1)
                means = (data*mask).sum((1,2))/np.maximum(1,counts)
                metrics[k] = dict(**gallery.interval(means,counts),
                                  forward=float(data[:,0][mask[:,0]].mean()),
                                  backward=float(data[:,1][mask[:,1]].mean()))
            result[name] = metrics
    return result,arrays


def search(q,p,calibration,labels,ids,decoded):
    """Use the same measurements for a different encoder by replacing only the features."""
    sim = similarities(q,p,calibration)
    plain = similarities(q,p)
    rotated = np.roll(sim,1,axis=-1)
    detail,arrays = readout(sim,labels,ids,decoded)
    arrays.update(sim=sim,plain=plain,rotated=rotated)
    views = {name:gallery.evaluate(matrix,labels) for name,matrix in
             [('key',sim),('plain',plain),('rotated',rotated)]}
    return dict(**views,detail=detail,spread=dict(query=spread(q),passage=spread(p))),arrays


def held_scores(sim):
    """F281 rows form independent four-way galleries inside each reserved batch."""
    assert sim.shape==(1024,4,4)
    x = np.stack((sim,sim.transpose(0,2,1)),axis=1)
    tied = x>=x.max(axis=3,keepdims=True)-1e-9
    hits = np.diagonal(tied/tied.sum(3,keepdims=True),axis1=2,axis2=3)
    batch = hits.reshape(RESERVED,-1).mean(1)
    return dict(estimate=float(hits.mean()),forward=float(hits[:,0].mean()),
                backward=float(hits[:,1].mean()),ties=int((tied.sum(3)>1).sum()),
                batches=batch.tolist())


def held_difference(a,b):
    v = np.array(a['batches'])-b['batches']
    draw = np.random.default_rng(SEED).integers(RESERVED,size=(5000,RESERVED))
    return dict(estimate=float(v.mean()),ci95=np.quantile(v[draw].mean(1),[.025,.975]).tolist())


def paired(arms,references,lexical):
    effects = {}
    for k in FITS:
        test = arms[k]['key']
        def diff(others):
            return {name:gallery.paired(test,ref) for name,ref in others.items()}
        effects[k] = dict(maps=diff({m:arms[m]['key'] for m in FITS if m!=k}),
                          frozen={name:diff(views) for name,views in references.items()},
                          lexical=diff(lexical),plain=gallery.paired(test,arms[k]['plain']),
                          rotated=gallery.paired(test,arms[k]['rotated']))
    return effects


def decision(primary,effects):
    z = primary['two']
    def positive(entry):
        return entry['two']['ci95'][0]>0
    gates = dict(rate=z['estimate']>.60,directions=min(z['forward'],z['backward'])>.50,
                 root=positive(effects['frozen']['Mean']['Root']),
                 trigram=positive(effects['lexical']['trigram']))
    claims = dict(shift=positive(effects['maps']['Shift']),next=positive(effects['maps']['Next']),
                  lexical=all(positive(r) for r in effects['lexical'].values()),
                  frozen=all(positive(r) for views in effects['frozen'].values() for r in views.values()))
    return dict(checks=gates,advantages=claims,decision='success' if all(gates.values()) else 'negative')
