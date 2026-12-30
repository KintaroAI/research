"""F306. Separate same-field ID matches from the geometry of different IDs."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00294-subword-symbols.json'
ARMS = [(name,width) for name in ('Synopsis','Next') for width in (3,12,48)]
PANELS = ('intact','neutral')
POLICIES = ('Cosine','Same','Different','Count','Scrambled')
K = 4096
REPEATS = 64
TOL = 1e-9


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path,data):
    with path.open('x') as out:
        json.dump(data,out,allow_nan=False,sort_keys=True)
        out.write('\n')


def unpack(wire):
    """Two adjacent fields share a byte. They still have separate dictionaries."""
    assert wire.dtype==np.uint8 and wire.ndim==2 and wire.shape[1] in (3,12,48)
    triples = wire.reshape(len(wire),-1,3).astype('<u2')
    low = triples[:,:,0] | ((triples[:,:,1]&15)<<8)
    high = (triples[:,:,1]>>4) | (triples[:,:,2]<<4)
    return np.stack((low,high),axis=-1).reshape(len(wire),-1)


def matched(ids):
    # Panel, gallery, side, query family, candidate family, *same field*.
    return ids[:,:,:,:,None,:]==ids[:,:,::-1,None,:,:]


def vectors(ids,table):
    assert ids.shape[-1]==len(table) and ids.dtype.kind in 'iu'
    assert ids.min()>=0 and ids.max()<table.shape[1]
    x = table[np.arange(len(table)),ids].astype('f8')
    norms = np.sqrt((x*x).sum(axis=(-2,-1)))
    assert np.isfinite(norms).all() and norms.min()>0
    return x/norms[...,None,None],norms


def split(ids,table):
    assert ids.ndim==5 and ids.shape[2:4]==(2,4)
    equal = matched(ids)
    x,norms = vectors(ids,table)
    # Normalize the complete key once. Neither partial sum is renormalized.
    terms = np.einsum('pgsifd,pgsjfd->pgsijf',x,x[:,:,::-1])
    same = np.where(equal,terms,0.).sum(-1)
    other = np.where(equal,0.,terms).sum(-1)
    cosine = terms.sum(-1)
    np.testing.assert_allclose(cosine,same+other,atol=1e-12,rtol=0)
    return dict(ids=ids,equal=equal,terms=terms,norms=norms,Count=equal.sum(-1,dtype='u1'),
                Same=same,Different=other,Cosine=cosine)


def vote(scores):
    assert np.isfinite(scores).all() and scores.shape[-1]==4
    mask = scores>=scores.max(axis=-1,keepdims=True)-TOL
    return mask/mask.sum(axis=-1,keepdims=True)


def relabel(raw,table):
    """Independently rename each field, moving the rows along with their labels."""
    m,k = table.shape[:2]
    pos = np.arange(m)
    rename = ((2*pos[:,None]+1)*np.arange(k)+17*pos[:,None]+23)%k
    inv = np.argsort(rename,axis=1)
    assert (np.take_along_axis(rename,inv,axis=1)==np.arange(k)).all()
    alt = split(rename[pos,raw['ids']],table[pos[:,None],inv])
    for key in ('equal','terms','Count','Same','Different','Cosine'):
        np.testing.assert_array_equal(alt[key],raw[key])
        if key in POLICIES:
            np.testing.assert_array_equal(vote(alt[key]),vote(raw[key]))


def scramble(ids,table,repeats=REPEATS):
    """Same random reassignment for all stories, sides and panels in a draw."""
    rng = np.random.default_rng(3061)
    m,k = table.shape[:2]
    keep = matched(ids)
    scores = []
    for _ in range(repeats):
        order = np.stack([rng.permutation(k) for _ in range(m)])
        assigned = order[np.arange(m),ids]
        assert np.array_equal(keep,matched(assigned))
        x,_ = vectors(assigned,table)
        z = x.reshape(*ids.shape[:-1],-1)
        scores.append(z@z[:,:,::-1].swapaxes(-1,-2))
    return np.stack(scores)


@lru_cache(maxsize=1)
def draws():
    rng = np.random.default_rng(2901)
    return np.column_stack([k+2*rng.integers(21,size=(5000,21)) for k in (0,1)])


def interval(v):
    assert len(v)==42 and np.isfinite(v).all()
    episodes = v.reshape(42,-1).mean(1)
    return dict(estimate=float(episodes.mean()),episodes=episodes.tolist(),
                ci95=np.quantile(episodes[draws()].mean(1),[.025,.975]).tolist())


def delta(a,b):
    return interval(np.asarray(a['episodes'])-np.asarray(b['episodes']))


def ranking(weights):
    """Average fractional votes over permutations before resampling galleries."""
    w = weights.reshape(-1,42,2,4,4)
    hit = w.diagonal(axis1=-2,axis2=-1)
    y = hit.mean(0)
    record = dict(**interval(y),directions=y.mean((0,2)).tolist(),families=y.mean((0,1)).tolist(),
                  orientations=[float(y[k::2].mean()) for k in (0,1)],
                  ties=float(((w>0).sum(-1)>1).sum()/len(w)),strict=float((hit==1).sum()/len(w)))
    if len(w)>1:
        rates = hit.mean((1,2,3))
        record.update(draws=rates.tolist(),range=[float(rates.min()),float(rates.max())])
    return record


def overlap(raw,q):
    """Panel-level duplicate packets and directed pairs inside each gallery."""
    count,equal = raw['Count'][q],raw['equal'][q]
    m = equal.shape[-1]
    whole = raw['ids'][q].reshape(336,m)
    _,sizes = np.unique(whole,axis=0,return_counts=True)
    result = dict(unique=len(sizes),largest=int(sizes.max()),
                  duplicate_pairs=int((sizes*(sizes-1)//2).sum()),
                  queries_any=int(count.max(-1).astype(bool).sum()),
                  queries_perfect=int((count.max(-1)==m).sum()))
    for name,mask in [('related',np.eye(4,dtype=bool)),('unrelated',~np.eye(4,dtype=bool))]:
        x = count[:,:,mask]
        result[name] = dict(pairs=x.size,total=int(x.sum()),any=int((x>0).sum()),perfect=int((x==m).sum()),
                            histogram=np.bincount(x.ravel(),minlength=m+1).tolist(),
                            by_field=equal[:,:,mask].sum((0,1,2)).tolist(),mean=interval(x))
    result['difference'] = delta(result['related']['mean'],result['unrelated']['mean'])
    return result


def screen(hit,over_neutral,versus_cosine):
    return dict(rate=hit['estimate']>=.4,lower=hit['ci95'][0]>.25,
                directions=min(hit['directions'])>.25,neutral=over_neutral['ci95'][0]>0,
                retained=versus_cosine['ci95'][0]>-.05)


def summarize(raw):
    report,paired = {},{}
    for q,panel in enumerate(PANELS):
        stats = report[panel] = {name:ranking(raw['vote'+name][:,q] if name=='Scrambled'
                                             else raw['vote'+name][q]) for name in POLICIES}
        paired[panel] = {k:delta(stats[k],stats['Cosine']) for k in POLICIES[1:]}
        stats['equal'] = overlap(raw,q)
    paired['over_neutral'] = {k:delta(report['intact'][k],report['neutral'][k]) for k in POLICIES}
    drop = paired['drop'] = delta(report['intact']['Cosine'],report['intact']['Scrambled'])
    checks = {k:screen(report['intact'][k],paired['over_neutral'][k],paired['intact'][k])
              for k in ('Count','Different')}
    return dict(**report,paired=paired,checks=checks,passed={k:all(v.values()) for k,v in checks.items()},
                scramble_drop=drop['ci95'][0]>0,fields=raw['ids'].shape[-1])


def sources(f286,f290):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg = dict(numpy=np.__version__,spec_sha256=digest(SPEC),
               code={k:digest(HERE/(k+'.py')) for k in ('subword_symbols','test_subword_symbols','audit306')})
    records = []
    for n,path in ((286,f286),(290,f290)):
        record = load(path/'verified.json')
        assert record==load(path/'scores.json') and record['setup']==digest(path/'setup.json')
        assert record['decision']=='success'
        cfg['f'+str(n)] = digest(path/'verified.json')
        records.append(record)
    a,b = load(f286/'setup.json'),load(f290/'setup.json')
    assert b['f286']==cfg['f286'] and all(a[k]==b[k] for k in ('f257','f263','f278','f281','f284'))
    assert digest(f290/'panel.npz')==records[1]['raw']['panel']
    with np.load(f290/'panel.npz') as f:
        ids,pos,markers = f['ids'][:2],f['pos'],f['markers']
        i = np.arange(336)
        assert ids.shape==(2,336,16) and len(set(markers))==8
        assert np.array_equal(ids[0,i,pos],markers[i%8]) and len(set(ids[1,i,pos]))==1
        assert np.array_equal(ids[0]!=ids[1],pos[:,None]==np.arange(16))
        assert np.array_equal(pos//8,(i//4%2+i//8)%2)
    for name,width in ARMS:
        key = name+str(width)
        table = f'{name}-Fit{8*width}-dict.f16'
        assert digest(f286/table)==records[0]['raw'][table]
        assert digest(f290/(key+'.npz'))==records[1]['raw'][key]
    return cfg,records[1]


def load_arm(f286,f290,name,width):
    m = 2*width//3
    book = np.fromfile(f286/f'{name}-Fit{8*width}-dict.f16',dtype='<f2').reshape(m,K,512//m)
    assert np.isfinite(book).all()
    with np.load(f290/(name+str(width)+'.npz')) as f:
        assert f['wire'].shape==(11*336,width)
        packet = f['wire'][:672]
        scores = np.stack([f[x] for x in PANELS])
    return packet,book,scores


def qualify(packet,book,reference,prior):
    ids = unpack(packet)
    bits = np.unpackbits(packet,axis=1,bitorder='little').reshape(672,-1,12)
    np.testing.assert_array_equal(ids,bits@(1<<np.arange(12)))
    raw = split(ids.reshape(2,42,2,4,-1),book)
    np.testing.assert_allclose(raw['Cosine'],reference,atol=1e-11,rtol=0)
    original = vote(raw['Cosine'])
    np.testing.assert_array_equal(original,vote(reference))
    for k,weights in zip(PANELS,original,strict=True):
        rec = ranking(weights)
        for metric in ('estimate','episodes','ci95','directions','families','orientations','ties','strict'):
            np.testing.assert_allclose(rec[metric],prior['full'][k][metric],rtol=0,atol=1e-12)
    relabel(raw,book)
    check = dict(max_error=float(abs(raw['Cosine']-reference).max()),
                 norm_min=float(raw['norms'].min()),norm_max=float(raw['norms'].max()),
                 sum_error=float(abs(raw['Cosine']-raw['Same']-raw['Different']).max()))
    return raw,check


def run(raw,table,repeats=REPEATS):
    raw['Scrambled'] = scramble(raw['ids'],table,repeats)
    for name in POLICIES:
        raw['vote'+name] = vote(raw[name])
    return summarize(raw)


def store(out,key,arrays,verify):
    path = out/(key+'.npz')
    if verify:
        with np.load(path) as original:
            assert set(original)==set(arrays)
            for k,v in arrays.items():
                assert original[k].dtype==v.dtype
                np.testing.assert_array_equal(original[k],v)
    else:
        with path.open('xb') as f:
            np.savez(f,**arrays)
    return digest(path)


def observations():
    from test_subword_symbols import controls
    controls()
    count = dict(prior=2,packets=6,known=4,invariance=6,decomposition=12,bits=6)
    spec = load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    assert set(count)=={g['group'] for g in gates}
    for g in gates:
        assert g['op']=='==' and g['limit']==0 and count[g['group']]>=g['min_count']
    return [dict(group=g['group'],metric=g['metric'],value=0,count=count[g['group']]) for g in gates]


def main(mode,out,f286,f290):
    assert mode in ('preflight','run','verify')
    cfg,prior = sources(f286,f290)
    cfg['calibration'] = {}
    inputs = {}
    for name,width in ARMS:
        key = name+str(width)
        packet,table,target = load_arm(f286,f290,name,width)
        raw,check = qualify(packet,table,target,prior['views'][key])
        cfg['calibration'][key] = check
        inputs[key] = raw,table
    if mode=='preflight':
        cfg['observations'] = observations()
        out.mkdir(parents=True,exist_ok=True)
        return write(out/'setup.json',cfg)
    setup = load(out/'setup.json')
    assert setup.pop('observations') and cfg==setup
    result = dict(setup=digest(out/'setup.json'),raw={},arms={})
    verify = mode=='verify'
    for key,(raw,table) in inputs.items():
        rec = result['arms'][key] = run(raw,table)
        result['raw'][key] = store(out,key,raw,verify)
        print(key,{k:round(rec['intact'][k]['estimate'],5) for k in POLICIES},rec['passed'])
    result.update(primary='Synopsis48',decision='success' if result['arms']['Synopsis48']['passed']['Count'] else 'negative')
    print(result['decision'])
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
