"""F315. Can exact token co-occurrences match a learned adjacency key? CPU only."""
from hashlib import sha256
from pathlib import Path
import resource
import sys

import numpy as np

from audit257 import digest, load
from subword_holdout import write
import breadth_probe as probe

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00303-subword-countwords.json'
MODULES = ('subword_countwords','test_subword_countwords','audit315','audit257',
           'story_corpus','subword_holdout','breadth_probe')
V = 10000
FITS = ('Counts','CountsRotate')
REFS = ('Adjacent','Rotate','Trigram')
SHAPE = (48,2,8)
TAGS = ('intact','neutral')


def guard():
    soft,hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = 4_900_000_000
    if soft == resource.RLIM_INFINITY or soft > cap:
        resource.setrlimit(resource.RLIMIT_AS,(cap,hard))


def stamp(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)


def draw(train):
    """F299 draw before the eight optimizer passes. Each accepted pair contributes once."""
    ix = np.random.default_rng(2991).choice(len(train)-79,1280*256,replace=False)
    starts = ix.reshape(1280,256)
    x = np.lib.stride_tricks.sliding_window_view(train,80)[starts]
    good = np.ones(1280,dtype=bool)
    for part in (x[:,:,:64],x[:,:,64:]):
        key = np.ascontiguousarray(part).view(f'V{part.shape[-1]*2}').squeeze(-1)
        ordered = np.sort(key,axis=1)
        good &= (ordered[:,1:] != ordered[:,:-1]).all(1)
    use = np.flatnonzero(good)[:1024]
    assert len(use) == 1024
    return starts[use],x[use]


def parts(rows,rotate):
    assert rows.ndim == 3 and rows.shape[2] == 80
    x,y = rows[:,:,:64],rows[:,:,64:]
    if rotate:
        y = np.roll(y,1,axis=1)
    return x.reshape(-1,64),y.reshape(-1,16)


def idf(rows,v=V):
    """Presence counts per field, invariant to the pairing."""
    left,right = parts(rows,False)
    df = np.zeros(v,dtype='<u4')
    for arr in (left,right):
        for start in range(0,len(arr),16384):
            x = np.sort(arr[start:start+16384],axis=1)
            keep = np.ones(x.shape,dtype=bool)
            keep[:,1:] = x[:,1:] != x[:,:-1]
            df += np.bincount(x[keep],minlength=v).astype('<u4')
    n = len(left)+len(right)
    assert df.max() <= n
    return df,1+np.log((n+1.)/(df+1.))


def count(left,right,v=V,chunk=2048):
    """One exact integer addition per oriented pair of positions, including multiplicities."""
    assert len(left) == len(right) and min(left.min(),right.min()) >= 0
    assert max(left.max(),right.max()) < v
    total = 2*len(left)*left.shape[1]*right.shape[1]
    assert 0 < total < 2**32 and v*v < 2**32
    table = np.zeros((v,v),dtype='<u4')
    flat = table.reshape(-1)
    for i in range(0,len(left),chunk):
        a = left[i:i+chunk].astype('u4')
        b = right[i:i+chunk].astype('u4')
        key = a[:,:,None]*v + b[:,None,:]
        np.add.at(flat,key.ravel(),np.uint32(1))
    table += table.T
    expected = (np.bincount(left.ravel(),minlength=v)*right.shape[1] +
                np.bincount(right.ravel(),minlength=v)*left.shape[1])
    assert int(table.sum()) == total
    np.testing.assert_array_equal(table.sum(0),expected)
    np.testing.assert_array_equal(table.sum(1),expected)
    return table


def positive(counts,block=160):
    """Unit positive-PMI rows. A missing count or a row without signal maps to zero."""
    mass = counts.sum(1,dtype='<u8')
    total = float(mass.sum())
    assert total > 0
    base = np.maximum(mass,1).astype('f8')
    table = np.empty(counts.shape,dtype='<f8')
    for i in range(0,len(table),block):
        sl = slice(i,i+block)
        x = table[sl]
        np.multiply(counts[sl],total,out=x)
        x /= base[sl,None]*base
        np.maximum(x,1,out=x)
        np.log(x,out=x)
        norm = np.linalg.norm(x,axis=1,keepdims=True)
        np.divide(x,norm,out=x,where=norm>0)
        assert np.isfinite(x).all() and x.min() >= 0
    return table,mass


def pool(ids,table,weights,block=32):
    """Only ordinary token IDs and training-derived data reach this encoder."""
    x = ids.reshape(-1,ids.shape[-1])
    y = np.empty((len(x),table.shape[1]),dtype='<f8')
    for i in range(0,len(x),block):
        rows = x[i:i+block]
        w = weights[rows]
        y[i:i+block] = np.einsum('ij,ijk->ik',w,table[rows])/w.sum(1,keepdims=True)
    return y.reshape(*ids.shape[:-1],-1)


def score(features,center=None):
    """Both sides use the same edit. No per-gallery calibration or assignment."""
    if center is not None:
        features = probe.center(features,center)
    return features @ features[:,:,::-1].swapaxes(-1,-2)


def marker_score(ids,pos,table):
    # An explicit oracle, isolated from full-excerpt encoding and calibration.
    at = np.take_along_axis(ids,pos[None,...,None],axis=-1)[...,0]
    return score(table[at])


def summarize(sim):
    assert sim.shape == (2,*SHAPE,8)
    votes = probe.votes(sim)
    hit = votes.diagonal(axis1=-2,axis2=-1)
    report = {tag:probe.interval(hit[i]) for i,tag in enumerate(TAGS)}
    report.update(drop=probe.delta(report['intact'],report['neutral']),
                  directions=hit[0].mean((0,2)).tolist(),families=hit[0].mean((0,1)).tolist(),
                  confusion=votes[0].mean((0,1)).tolist(),ties=int((votes[0].max(-1)<1).sum()),
                  neutral_families=hit[1].mean((0,1)).tolist(),
                  neutral_ties=int((votes[1].max(-1)<1).sum()))
    return report,votes


def decide(views):
    a = views['Counts']
    contrasts = {k:probe.delta(a['intact'],v['intact']) for k,v in views.items() if k!='Counts'}
    contrasts['neutral'] = a['drop']
    contrasts['drop_difference'] = probe.delta(a['drop'],views['Adjacent']['drop'])
    checks = dict(chance=a['intact']['ci95'][0]>.125,
                  neutral=contrasts['neutral']['ci95'][0]>0,
                  rotate=contrasts['CountsRotate']['ci95'][0]>0,
                  margin=contrasts['Adjacent']['ci95'][0]>-.05)
    signal = checks['chance'] and checks['neutral'] and checks['rotate']
    return dict(paired=contrasts,checks=checks,signal=signal,
                decision='success' if all(checks.values()) else 'negative')


def trigrams(ids,pieces):
    scores = np.empty((2,*SHAPE,8))
    for edit,x in enumerate(ids):
        for g,group in enumerate(x):
            a,b = [[set() for _ in range(8)] for _ in range(2)]
            for bank,rows in zip((a,b),group,strict=True):
                for k,row in enumerate(rows):
                    t = b''.join(pieces[i] for i in row).decode().casefold()
                    bank[k] = {t[j:j+3] for j in range(len(t)-2)}
            cross = np.array([[len(i&j)/max(1,len(i|j)) for j in b] for i in a])
            scores[edit,g] = cross,cross.T
    return scores


def references(f310,ids,pieces,record):
    refs = {}
    for k in REFS:
        with np.load(f310/(k+'.npz'),allow_pickle=False) as data:
            if k == 'Trigram':
                sim = trigrams(ids,pieces)
            else:
                wire = data['wire']
                assert wire.dtype == np.uint8 and wire.shape == (9*768,1024)
                keys = wire[:1536].view('<f2').reshape(2,*SHAPE,512)
                sim = score(keys,data['center'])
            close(sim,data['sim'][:2])
            view,weights = summarize(sim)
            close(weights,probe.votes(data['sim'][:2]))
        actual = record['views'][k]
        for tag in TAGS:
            for field in ('estimate','episodes','ci95'):
                close(view[tag][field],actual[tag][field])
        for field in ('directions','families','confusion','ties'):
            close(view[field],actual[field])
        refs[k] = (view,sim,weights)
    return refs


def inputs(f257,f299,f310,f313):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    code = {k:digest(HERE/(k+'.py')) for k in MODULES}
    setup = dict(spec_sha256=digest(SPEC),code=code,numpy=np.__version__)
    prior,meta = {},{}
    for n,path in ((257,f257),(299,f299),(310,f310),(313,f313)):
        s = prior[n] = load(path/'verified.json')
        assert s == load(path/'scores.json') and s['setup'] == digest(path/'setup.json')
        setup[f'f{n}'] = digest(path/'verified.json')
        meta[n] = load(path/'setup.json')
        if n != 257:
            assert meta[n]['f257'] == setup['f257']
    assert prior[257]['decision'] == prior[313]['decision'] == 'success'
    assert all(not x['hits'] for x in prior[313]['training'].values())
    assert meta[310]['code']['breadth_probe'] == code['breadth_probe']
    assert meta[310]['f299'] == setup['f299'] and meta[310]['f313'] == setup['f313']
    assert digest(f313/'panel.npz') == prior[313]['raw']
    assert digest(f257/'pieces.json') == meta[257]['artifacts']['pieces.json']
    for split in ('train','validation'):
        assert digest(f257/(split+'.bin')) == prior[257]['splits'][split]['sha']
    assert digest(f299/'offsets.npz') == prior[299]['raw']['offsets']
    for k in ('edits',*REFS):
        assert digest(f310/(k+'.npz')) == prior[310]['raw'][k]
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    starts,rows = draw(train)
    with np.load(f299/'offsets.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(starts,saved['starts'],strict=True)
    assert rows.shape == (1024,256,80) and rows.max()<V
    assert stamp(starts) == meta[299]['offsets'] and stamp(rows) == meta[299]['stream']
    assert (rows[:,:,64:] != np.roll(rows[:,:,64:],1,axis=1)).any(2).all()
    del train
    val = np.fromfile(f257/'validation.bin',dtype='<u2')
    val = val[np.arange(256)[:,None]*384+np.arange(64)].reshape(1024,16)
    with np.load(f313/'panel.npz',allow_pickle=False) as panel:
        edits = probe.edit(panel)
        pos = panel['pos']
    assert stamp(edits) == meta[310]['edits']
    with np.load(f310/'edits.npz',allow_pickle=False) as actual:
        np.testing.assert_array_equal(actual['ids'],edits,strict=True)
        np.testing.assert_array_equal(actual['pos'],pos,strict=True)
    ids = edits[:2]
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    refs = references(f310,ids,pieces,prior[310])
    setup.update(offsets=stamp(starts),stream=stamp(rows),validation=stamp(val),edits=stamp(ids))
    return setup,rows,val,ids,pos,refs


def controls():
    left = np.array([[0,0,1],[2,1,0]],dtype='<u2')
    right = np.array([[1,1],[2,0]],dtype='<u2')
    m = count(left,right,3,1)
    assert m.tolist() == [[2,5,2],[5,4,1],[2,1,2]]
    other = count(left,right[::-1],3,2)
    assert not np.array_equal(m,other)
    np.testing.assert_array_equal(m.sum(1),other.sum(1))
    rows = np.zeros((1,2,80),dtype='<u2')
    rows[0,1,:64] = 1
    rows[0,1,64:] = 2
    p,q = parts(rows,True)
    assert np.all(p[1]==1) and np.all(q[0]==2) and np.all(q[1]==0)
    df,w = idf(rows,4)
    assert df.tolist() == [2,1,1,0]
    close(w,1+np.log(5/np.array([3,2,2,1])))
    table,mass = positive(np.diag([2,2,0]).astype('<u4'),1)
    close(table,np.diag([1.,1.,0.]))
    close(positive(np.ones((3,3),dtype='<u4'))[0],0.)
    close(pool(np.array([[0,0,1]]),table,np.array([1.,2.,3.])),[[.5,.5,0.]])
    x = np.tile(np.eye(8),(2,48,2,1,1))
    assert summarize(score(x))[0]['intact']['estimate'] == 1.
    assert summarize(np.roll(score(x),1,axis=-1))[0]['intact']['estimate'] == 0.
    assert summarize(score(x*0))[0]['intact']['estimate'] == .125
    ids = np.zeros((2,*SHAPE,16),dtype='<u2')
    ids[0,...,4] = np.arange(8)
    ranked = marker_score(ids,np.full(SHAPE,4),np.eye(8))
    assert summarize(ranked)[0]['neutral']['estimate'] == .125
    assert summarize(ranked)[0]['intact']['estimate'] == 1.
    return dict(multiplicity=4,features=4,known=4)


def observations(rows,ids,refs):
    checks = []
    cfg = load(SPEC)
    values = dict(prior=4,offsets=rows.size//80,edits=int((ids[0]!=ids[1]).sum()),
                  references=len(refs),**controls())
    for item in cfg['input']+cfg['control']+cfg['measurement']:
        k = item['group']
        assert item['metric'] == 'errors' and item['op'] == '==' and item['limit'] == 0
        assert values[k] >= item['min_count']
        checks.append(dict(group=k,metric='errors',value=0,count=values[k]))
    return checks


def fit(rows,val,ids,pos,df,weights,rotate):
    v = len(df)
    a,b = parts(rows,rotate)
    counts = count(a,b,v)
    data = dict(counts=stamp(counts),total=int(counts.sum()),occupied=int(np.count_nonzero(counts)),
                count_bytes=counts.nbytes)
    table,mass = positive(counts)
    del a,b,counts
    supported = np.any(table>0,axis=1)
    assert np.array_equal(mass==0,df==0)
    data.update(feature_bytes=table.nbytes,positive=int(np.count_nonzero(table)),
                absent=int(np.sum(mass==0)),zero_rows=int(np.sum(~supported)),
                no_signal=[int(np.sum(~supported[x])) for x in ids],
                absent_positions=[int(np.sum(df[x]==0)) for x in ids])
    center = pool(val,table,weights).mean(0)
    encoded = pool(ids,table,weights)
    sim = score(encoded,center)
    report,votes = summarize(sim)
    # Only this diagnostic receives positions. Its scores never enter the primary gates.
    marker = marker_score(ids,pos,table)
    hint,marker_votes = summarize(marker)
    assert hint['neutral']['estimate'] == .125 and hint['neutral_ties'] == 768
    data.update(idf_bytes=weights.nbytes,center_bytes=center.nbytes,
                excerpt_bytes=encoded[0,0,0,0].nbytes,source_pair_count=len(rows)*rows.shape[1])
    fields = dict(mass=mass,df=df,idf=weights,center=center,supported=supported,features=encoded,
                  sim=sim,votes=votes,marker=marker,marker_votes=marker_votes)
    return data,fields,report,hint


def store(out,name,fields,verify):
    path = out/(name+'.npz')
    if verify:
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files) == set(fields)
            for k,value in fields.items():
                np.testing.assert_array_equal(z[k],value,strict=True)
    else:
        with path.open('xb') as f:
            np.savez(f,**fields)
    return digest(path),path.stat().st_size


def compare(out,rows,val,ids,pos,refs,verify,v=V):
    df,w = idf(rows,v)
    raw,sizes,views,statistics = {},{},{},{}
    for k,(view,sim,votes) in refs.items():
        raw[k],sizes[k] = store(out,k,dict(sim=sim,votes=votes),verify)
        views[k] = view
    for name in FITS:
        rotate = name=='CountsRotate'
        stats,arrays,primary,oracle = fit(rows,val,ids,pos,df,w,rotate)
        raw[name],sizes[name] = store(out,name,arrays,verify)
        statistics[name] = stats
        views[name] = primary
        views['MarkerRotate' if rotate else 'Marker'] = oracle
        print(name,stats,flush=True)
        if rotate:
            np.testing.assert_array_equal(arrays['mass'],reference)
        else:
            reference = arrays['mass']
        del arrays
    for name,view in views.items():
        print(name,*(view[k]['estimate'] for k in TAGS),flush=True)
    result = dict(raw=raw,archive_bytes=sizes,statistics=statistics,views=views,
                  setup=digest(out/'setup.json'),**decide(views))
    print(result['decision'],result['checks'],flush=True)
    return result


def main(mode,out,f257,f299,f310,f313):
    assert mode in ('preflight','run','verify')
    guard()
    cfg,rows,val,ids,pos,refs = inputs(f257,f299,f310,f313)
    cfg['observations'] = observations(rows,ids,refs)
    out.mkdir(exist_ok=True,parents=True)
    if mode == 'preflight':
        return write(out/'setup.json',cfg)
    assert cfg == load(out/'setup.json')
    result = compare(out,rows,val,ids,pos,refs,mode=='verify')
    if mode == 'run':
        write(out/'scores.json',result)
    else:
        assert load(out/'scores.json') == result
        write(out/'verified.json',result)
    print('Peak RSS in KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
