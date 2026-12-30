"""F315. Independent CPU recount via inverted token lists and explicit weighted averages."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import resource
import sys

import numpy as np

from audit257 import digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00303-subword-countwords.json'
N = 10000
SHAPE = (48,2,8)
ARCHIVE = ('Adjacent','Rotate','Trigram')
FITS = ('Counts','CountsRotate')
RNG = np.random.default_rng(3101)
DRAW = np.column_stack([RNG.choice(np.arange(i,48,2),size=(5000,24)) for i in (0,1)])


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11,equal_nan=False)


def bind(out,paths):
    meta,s = load(out/'setup.json'),load(out/'verified.json')
    assert s == load(out/'scores.json') and s['setup'] == digest(out/'setup.json')
    assert meta['numpy'] == np.__version__ and meta['spec_sha256'] == digest(SPEC)
    spec = load(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for k,r in zip(spec['input']+spec['control']+spec['measurement'],meta['observations'],strict=True):
        assert k['metric'] == r['metric'] == 'errors' and k['group'] == r['group']
        assert k['limit'] == r['value'] == 0 and r['count'] >= k['min_count']
    modules = {'audit257','subword_holdout','story_corpus','breadth_probe','test_subword_countwords',
               'subword_countwords','audit315'}
    assert set(meta['code']) == modules
    for k,h in meta['code'].items():
        assert digest(HERE/(k+'.py')) == h
    prior,setup = {},{}
    for n,d in paths.items():
        assert digest(d/'verified.json') == meta[f'f{n}']
        z = prior[n] = load(d/'verified.json')
        assert z == load(d/'scores.json') and z['setup'] == digest(d/'setup.json')
        cfg = setup[n] = load(d/'setup.json')
        if n != 257:
            assert cfg['f257'] == meta['f257']
    assert prior[257]['decision'] == prior[313]['decision'] == 'success'
    assert not any(z['hits'] for z in prior[313]['training'].values())
    assert setup[310]['f299'] == meta['f299'] and setup[310]['f313'] == meta['f313']
    assert setup[310]['code']['breadth_probe'] == meta['code']['breadth_probe']
    for k in ('train','validation'):
        assert digest(paths[257]/(k+'.bin')) == prior[257]['splits'][k]['sha']
    assert digest(paths[257]/'pieces.json') == setup[257]['artifacts']['pieces.json']
    assert digest(paths[299]/'offsets.npz') == prior[299]['raw']['offsets']
    assert digest(paths[313]/'panel.npz') == prior[313]['raw']
    for k in (*ARCHIVE,'edits'):
        assert digest(paths[310]/(k+'.npz')) == prior[310]['raw'][k]
    assert set(s['raw']) == set(s['archive_bytes']) == set(ARCHIVE+FITS)
    for k,h in s['raw'].items():
        path = out/(k+'.npz')
        assert digest(path) == h and s['archive_bytes'][k] == path.stat().st_size
    return meta,s,prior,setup


def stream(f257,f299,meta,cfg):
    train = np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    starts = np.random.default_rng(2991).choice(len(train)-79,1280*256,replace=False)
    use = []
    for group in starts.reshape(-1,256):
        v = train[group[:,None]+np.arange(80)]
        if len(set(map(bytes,v[:,:64]))) == len(set(map(bytes,v[:,64:]))) == 256:
            use.append(group)
    expected = np.asarray(use[:1024])
    with np.load(f299/'offsets.npz',allow_pickle=False) as f:
        start = f['starts']
    np.testing.assert_array_equal(expected,start,strict=True)
    assert start.shape == (1024,256) and len(np.unique(start)) == 262144
    rows = np.stack([train[x[:,None]+np.arange(80)] for x in start])
    assert sha256(start).hexdigest() == cfg['offsets'] == meta['offsets']
    assert sha256(rows).hexdigest() == cfg['stream'] == meta['stream']
    val = np.fromfile(f257/'validation.bin',dtype='<u2')
    val = np.stack([val[384*i:384*i+64] for i in range(256)]).reshape(-1,16)
    assert sha256(val).hexdigest() == meta['validation']
    return rows,val


def panel(f310,f313,meta,cfg):
    with np.load(f313/'panel.npz',allow_pickle=False) as p:
        ids,pos,neutral,markers = p['ids'],p['pos'],p['neutral'],p['markers']
    assert ids.shape == (*SHAPE,16) and pos.shape == SHAPE and markers.shape == (8,4)
    assert len(np.unique(markers)) == 32 and neutral.item() not in markers
    assert np.all(pos == np.where(np.indices(SHAPE)[:2].sum(0)%2,11,4))
    target = ids[*np.indices(SHAPE),pos]
    for c in range(8):
        for i in (0,1):
            assert Counter(map(tuple,target[i::2,:,c])) == Counter(
                {(a,b):2 for a in markers[c] for b in markers[c] if a!=b})
    other = ids.copy()
    other[*np.indices(SHAPE),pos] = neutral
    pair = np.stack([ids,other])
    assert sha256(pair).hexdigest() == meta['edits']
    with np.load(f310/'edits.npz',allow_pickle=False) as f:
        assert sha256(f['ids']).hexdigest() == cfg['edits']
        np.testing.assert_array_equal(pair,f['ids'][:2],strict=True)
        np.testing.assert_array_equal(pos,f['pos'],strict=True)
    return pair,pos


def incidence(rows,v):
    """Represent each (field, ID) pair by a unique integer, ignoring token multiplicity."""
    freq = np.zeros(v,dtype=np.int64)
    for field in (rows[:,:,:64],rows[:,:,64:]):
        for i in range(0,len(rows),8):
            x = field[i:i+8].reshape(-1,field.shape[-1])
            labels = x+v*np.arange(len(x))[:,None]
            freq += np.bincount(np.unique(labels)%v,minlength=v)
    return freq,1+np.log1p(2*rows.shape[0]*rows.shape[1])-np.log1p(freq.astype('f8'))


def inverted(rows,rotate,v):
    """Group continuation positions by ID and histogram their entire aligned prefixes."""
    g,b,t = rows.shape
    assert t == 80
    order = (np.arange(b)-int(rotate))%b
    before = rows[:,:,:64].reshape(-1,64)
    after = rows[:,order,64:].ravel()
    where = np.argsort(after,kind='stable')
    cuts = np.r_[0,np.cumsum(np.bincount(after,minlength=v))]
    grouped = np.zeros((v,v),dtype='<u4')
    for token in np.flatnonzero(np.diff(cuts)):
        end = cuts[token+1]
        for off in range(cuts[token],end,16384):
            ix = where[off:min(off+16384,end)]//16
            grouped[token] += np.bincount(before[ix].ravel(),minlength=v).astype('<u4')
    # Diagonal occurrences must also be counted twice.
    result = np.ascontiguousarray(grouped+grouped.T)
    assert int(result.sum()) == g*b*2048
    return result


def pmi(counts):
    """Compute only potentially positive entries using log differences."""
    sums = counts.sum(0)
    total = sums.sum()
    logged = np.log(np.maximum(sums.astype('f8'),1.))
    rows = np.zeros(counts.shape,dtype='<f8')
    for i in np.flatnonzero(sums):
        col = np.flatnonzero(counts[i])
        keep = counts[i,col].astype('u8')*total > sums[i]*sums[col]
        col = col[keep]
        if len(col):
            z = np.log(counts[i,col].astype('f8'))+np.log(float(total))-logged[i]-logged[col]
            assert np.isfinite(z).all() and np.min(z) > 0
            rows[i,col] = z/np.sqrt(z@z)
    return rows,sums


def pool(ids,table,w):
    flat = ids.reshape(-1,16)
    y = np.empty((len(flat),len(w)),dtype='f8')
    for j,t in enumerate(flat):
        weights = w[t]
        y[j] = (weights/weights.sum()) @ table[t]
    return y.reshape(*ids.shape[:-1],len(w))


def cross(rows,center=None):
    x = rows.astype('f8',copy=False)
    if center is not None:
        x = x-center
        n = np.sqrt(np.einsum('...k,...k->...',x,x))
        assert n.min() > 0
        x /= n[...,None]
    assert np.isfinite(x).all()
    return np.einsum('bgscv,bgstv->bgsct',x,x[:,:,::-1])


def references(f310,ids,pieces):
    for name in ARCHIVE:
        with np.load(f310/(name+'.npz'),allow_pickle=False) as f:
            if name == 'Trigram':
                def grams(row):
                    t = b''.join(map(pieces.__getitem__,row)).decode().casefold()
                    return set(zip(t,t[1:],t[2:]))
                bags = [grams(z) for z in ids.reshape(-1,16)]
                sim = np.empty((2,*SHAPE,8))
                for case,g,side,q,t in np.ndindex(sim.shape):
                    a = bags[case*768+16*g+8*side+q]
                    b = bags[case*768+16*g+8*(1-side)+t]
                    sim[case,g,side,q,t] = len(a&b)/max(1,len(a|b))
            else:
                key = f['wire'][:2*768].view('<f2').reshape(2,*SHAPE,512)
                sim = cross(key,f['center'])
            same(sim,f['sim'][:2])
        yield name,sim


def interval(x,saved):
    episodes = x.reshape(48,-1).mean(1)
    same(episodes,saved['episodes'])
    same(episodes.mean(),saved['estimate'])
    same(np.percentile(episodes[DRAW].mean(1),[2.5,97.5]),saved['ci95'])
    return episodes


def verify_scores(sim,votes,view):
    winners = np.abs(sim-sim.max(axis=-1,keepdims=True))<=1e-9
    mass = winners/winners.sum(-1,keepdims=True)
    same(mass,votes)
    hit = mass[...,np.arange(8),np.arange(8)]
    a = interval(hit[0],view['intact'])
    b = interval(hit[1],view['neutral'])
    drop = interval(a-b,view['drop'])
    same(hit[0].mean((0,1)),view['families'])
    same(hit[0].mean((0,2)),view['directions'])
    same(hit[1].mean((0,1)),view['neutral_families'])
    same(mass[0].mean((0,1)),view['confusion'])
    for i,k in enumerate(('ties','neutral_ties')):
        assert int((winners[i].sum(-1)>1).sum()) == view[k]
    return a,drop


def fitted(name,f,record,rows,val,ids,pos,df,w):
    v = len(w)
    c = inverted(rows,name=='CountsRotate',v)
    assert sha256(c).hexdigest() == record['counts']
    assert int(c.sum()) == record['total'] and c.nbytes == record['count_bytes']
    assert np.count_nonzero(c) == record['occupied']
    table,sums = pmi(c)
    del c
    np.testing.assert_array_equal(f['df'],df)
    np.testing.assert_array_equal(f['mass'],sums)
    same(f['idf'],w)
    active = table.max(1)>0
    np.testing.assert_array_equal(active,f['supported'])
    assert record['zero_rows'] == int((~active).sum()) and record['absent'] == int((df==0).sum())
    assert record['positive'] == np.count_nonzero(table)
    assert record['no_signal'] == [(~active[x]).sum() for x in ids]
    assert record['absent_positions'] == [(df[x]==0).sum() for x in ids]
    assert record['feature_bytes'] == table.nbytes and record['idf_bytes'] == w.nbytes
    assert record['source_pair_count'] == rows.shape[0]*rows.shape[1]
    center = pool(val,table,w).mean(0)
    same(center,f['center'])
    assert record['center_bytes'] == center.nbytes
    x = pool(ids,table,w)
    assert record['excerpt_bytes'] == x[0,0,0,0].nbytes
    saved = f['features']
    assert saved.dtype == x.dtype and saved.shape == x.shape
    for k in range(len(x)):
        for g in range(0,48,8):
            same(x[k,g:g+8],saved[k,g:g+8])
    del saved
    sim = cross(x,center)
    same(sim,f['sim'])
    del x
    target = ids[:,*np.indices(SHAPE),pos]
    marker = cross(table[target])
    same(marker,f['marker'])
    assert np.ptp(marker[1],axis=-1).max() == 0
    return sim,marker,sums


def check_decision(s,measured):
    values = {k:y[0] for k,y in measured.items()}
    delta = {k:values['Counts']-v for k,v in values.items() if k!='Counts'}
    delta['neutral'] = measured['Counts'][1]
    delta['drop_difference'] = measured['Counts'][1]-measured['Adjacent'][1]
    assert set(delta) == set(s['paired'])
    for k,x in delta.items():
        interval(x,s['paired'][k])
    def lower(y):
        return np.percentile(y[DRAW].mean(axis=1),2.5)
    tests = dict(chance=lower(values['Counts'])>.125,neutral=lower(delta['neutral'])>0,
                 rotate=lower(delta['CountsRotate'])>0,margin=lower(delta['Adjacent'])>-.05)
    assert tests == s['checks']
    assert s['signal'] == all(tests[k] for k in ('chance','neutral','rotate'))
    assert s['decision'] == ('success' if all(tests.values()) else 'negative')


def recount(out,s,rows,val,ids,pos,refs,upstream,v=N):
    views = s['views']
    assert set(views) == {*ARCHIVE,*FITS,'Marker','MarkerRotate'}
    results = {}
    for name,sim in refs:
        with np.load(out/(name+'.npz'),allow_pickle=False) as f:
            same(sim,f['sim'])
            results[name] = verify_scores(sim,f['votes'],views[name])
        for tag in ('intact','neutral'):
            interval(np.asarray(views[name][tag]['episodes']),upstream[name][tag])
    df,w = incidence(rows,v)
    for name in FITS:
        with np.load(out/(name+'.npz'),allow_pickle=False) as f:
            sim,hint,sums = fitted(name,f,s['statistics'][name],rows,val,ids,pos,df,w)
            results[name] = verify_scores(sim,f['votes'],views[name])
            key = 'MarkerRotate' if name=='CountsRotate' else 'Marker'
            results[key] = verify_scores(hint,f['marker_votes'],views[key])
        if name == 'Counts':
            original = sums
        else:
            np.testing.assert_array_equal(original,sums)
    check_decision(s,results)


def main(out,f257,f299,f310,f313):
    soft,hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY or soft > 4_900_000_000:
        resource.setrlimit(resource.RLIMIT_AS,(4_900_000_000,hard))
    meta,s,prior,cfg = bind(out,{257:f257,299:f299,310:f310,313:f313})
    rows,val = stream(f257,f299,meta,cfg[299])
    ids,pos = panel(f310,f313,meta,cfg[310])
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    recount(out,s,rows,val,ids,pos,references(f310,ids,pieces),prior[310]['views'])
    print('F315 independent counts, scores and intervals passed',s['decision'],s['checks'])
    print('Peak RSS in KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(*map(Path,sys.argv[1:]))
