"""F306. Independent CPU audit in flat physical row order."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00294-subword-symbols.json'
ROW = np.arange(672)
OPPOSITE = (ROW//8*8+4*(1-(ROW//4)%2))[:,None]+np.arange(4)
PANELS = ('intact','neutral')
POLICIES = ('Cosine','Same','Different','Count','Scrambled')


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as f:
        h = sha256()
        while buf:=f.read(1<<20):
            h.update(buf)
    return h.hexdigest()


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-11,rtol=0)


def draws():
    rng = np.random.default_rng(2901)
    return np.hstack([rng.choice(np.arange(x,42,2),size=(5000,21)) for x in (0,1)])


BOOT = draws()


def estimate(x,rec):
    per = x.reshape(42,-1).mean(1)
    close(per,rec['episodes'])
    close(per.mean(),rec['estimate'])
    close(np.percentile(per[BOOT].mean(1),[2.5,97.5]),rec['ci95'])


def arithmetic(packet):
    bits = np.unpackbits(packet,axis=-1,bitorder='little').reshape(len(packet),-1,12)
    return bits@(2**np.arange(12))


def physical(codes,book,order=None):
    # Build each field in physical order from its own rows. A shuffled row
    # retains its original ID, so do not permute the equality indicator.
    groups = []
    for j,symbols in enumerate(codes.T):
        field = book[j]
        if order is not None:
            field = field[order[j]]
        groups.append(field[symbols])
    pieces = np.stack(groups,axis=1).astype(float)
    raw = pieces.reshape(len(codes),-1)
    length = np.linalg.norm(raw,axis=1)
    assert np.isfinite(length).all() and length.min()>0
    normalized = raw/length[:,None]
    assert np.max(abs(np.linalg.norm(normalized,axis=1)-1))<1e-12
    cosine = np.einsum('ij,ikj->ik',normalized,normalized[OPPOSITE])
    return pieces,length,cosine


def choices(sim,stored,weights):
    exact = stored.reshape(-1,672,4)
    assert np.isfinite(exact).all()
    close(sim.reshape(exact.shape),exact)
    best = exact.max(-1)
    mask = best[...,None]-exact<=1e-9
    width = mask.sum(-1)
    v = mask/width[...,None]
    np.testing.assert_array_equal(v,weights.reshape(v.shape))
    return v[:,ROW,ROW%4],width


def ranking(y,width,rec):
    # The last dimension of the flat row number is the correct family.
    x = y.reshape(-1,42,2,4)
    estimate(x.mean(0),rec)
    close(x.mean((0,1,3)),rec['directions'])
    close(x.mean((0,1,2)),rec['families'])
    close([x[:,::2].mean(),x[:,1::2].mean()],rec['orientations'])
    close((y==1).sum(1).mean(),rec['strict'])
    close((width>1).sum(1).mean(),rec['ties'])
    if len(x)>1:
        acc = x.mean((1,2,3))
        close(acc,rec['draws'])
        close([acc.min(),acc.max()],rec['range'])
    return x.mean((0,2,3))


def collisions(wire,equality,info):
    n,_,m = equality.shape
    counts = Counter(map(bytes,wire))
    assert n==336 and len(counts)==info['unique'] and max(counts.values())==info['largest']
    assert sum(k*(k-1)//2 for k in counts.values())==info['duplicate_pairs']
    scores = equality.sum(-1)
    assert info['queries_any']==np.any(scores>0,axis=1).sum()
    assert info['queries_perfect']==np.any(scores==m,axis=1).sum()
    true = np.arange(336)[:,None]%4==np.arange(4)
    means = []
    for name,mask in (('related',true),('unrelated',~true)):
        item = info[name]
        x = scores[mask]
        assert x.size==item['pairs'] and x.sum()==item['total']
        assert (x>0).sum()==item['any'] and (x==m).sum()==item['perfect']
        np.testing.assert_array_equal(np.bincount(x,minlength=m+1),item['histogram'])
        np.testing.assert_array_equal(equality[mask].sum(0),item['by_field'])
        estimate(x,item['mean'])
        means.append(x.reshape(42,-1).mean(1))
    estimate(means[0]-means[1],info['difference'])


def check_arm(wire,table,baseline,raw,info,calibration,reference,repeats=64):
    """Recompute both directions, all five rankings and all paired decisions."""
    ids = arithmetic(wire)
    m = ids.shape[1]
    assert m==len(table)==info['fields']
    assert raw['ids'].shape==(2,42,2,4,m)
    np.testing.assert_array_equal(ids,raw['ids'].reshape(672,m))
    same = ids[:,None,:]==ids[OPPOSITE]
    np.testing.assert_array_equal(same,raw['equal'].reshape(672,4,m))
    count = same.sum(2)
    np.testing.assert_array_equal(count,raw['Count'].reshape(672,4))
    # Check actual packet bytes, independently of any unpacking.
    exact = (wire[:,None,:]==wire[OPPOSITE]).all(-1)
    np.testing.assert_array_equal(count==m,exact)
    parts,norms,cos = physical(ids,table)
    close(norms,raw['norms'].reshape(672))
    close([norms.min(),norms.max()],[calibration['norm_min'],calibration['norm_max']])
    close(cos,baseline.reshape(672,4))
    denom = norms[:,None]*norms[OPPOSITE]
    numerator = np.einsum('igk,ijgk->ijg',parts,parts[OPPOSITE])
    close(numerator/denom[...,None],raw['terms'].reshape(672,4,m))
    # For matching IDs the dot product must equal that row's squared norm.
    contribution = (same*np.square(parts).sum(2)[:,None,:]).sum(2)/denom
    rest = np.where(same,0.,numerator).sum(2)/denom
    close(contribution+rest,cos)
    assert calibration['max_error']<=1e-11 and calibration['sum_error']<=1e-11
    rng = np.random.default_rng(3061)
    all_scores = []
    for _ in range(repeats):
        order = []
        for field in table:
            indexes = np.arange(len(field))
            rng.shuffle(indexes)
            order.append(indexes)
        all_scores.append(physical(ids,table,order)[2])
    results = {'Cosine':cos,'Count':count,'Same':contribution,'Different':rest,
               'Scrambled':np.asarray(all_scores)}
    episodes = {x:{} for x in PANELS}
    for method,score in results.items():
        shape = (2,42,2,4,4)
        assert raw[method].shape==((repeats,*shape) if method=='Scrambled' else shape)
        assert raw['vote'+method].shape==raw[method].shape
        y,width = choices(score,raw[method],raw['vote'+method])
        if method=='Cosine':
            # Replay F290's original top set, including every split tie.
            top = baseline>=baseline.max(axis=-1,keepdims=True)-1e-9
            np.testing.assert_array_equal(top/top.sum(-1,keepdims=True),raw['voteCosine'])
        for i,panel in enumerate(PANELS):
            sl = slice(336*i,336*(i+1))
            a,b = y[:,sl],width[:,sl]
            episodes[panel][method] = ranking(a,b,info[panel][method])
            if method=='Cosine':
                ranking(a,b,reference['full'][panel])
    for i,panel in enumerate(PANELS):
        sl = slice(336*i,336*(i+1))
        collisions(wire[sl],same[sl],info[panel]['equal'])
        for key in POLICIES[1:]:
            estimate(episodes[panel][key]-episodes[panel]['Cosine'],info['paired'][panel][key])
    for key in POLICIES:
        estimate(episodes['intact'][key]-episodes['neutral'][key],info['paired']['over_neutral'][key])
    estimate(episodes['intact']['Cosine']-episodes['intact']['Scrambled'],info['paired']['drop'])
    assert info['scramble_drop']==(info['paired']['drop']['ci95'][0]>0)
    for k in ('Count','Different'):
        leg = info['intact'][k]
        checks = dict(rate=leg['estimate']>=.40,lower=leg['ci95'][0]>.25,
                      directions=all(p>.25 for p in leg['directions']),
                      neutral=info['paired']['over_neutral'][k]['ci95'][0]>0,
                      retained=info['paired']['intact'][k]['ci95'][0]>-.05)
        assert checks==info['checks'][k] and info['passed'][k]==all(checks.values())


def audit(out,f286,f290):
    cfg = load(out/'setup.json')
    info = load(out/'verified.json')
    spec = load(SPEC)
    assert info==load(out/'scores.json') and info['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for g,x in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert x['group']==g['group'] and x['metric']==g['metric'] and g['min_count']<=x['count']
        assert g['op']=='==' and x['value']==g['limit']==0
    for n,path in ((286,f286),(290,f290)):
        assert cfg['f'+str(n)]==digest(path/'verified.json')
        assert load(path/'verified.json')['setup']==digest(path/'setup.json')
        assert load(path/'verified.json')==load(path/'scores.json')
    assert load(f290/'setup.json')['f286']==cfg['f286']
    keys = load(f286/'verified.json')
    prior = load(f290/'verified.json')
    assert digest(f290/'panel.npz')==prior['raw']['panel']
    assert set(info['arms'])==set(info['raw'])=={m+str(w) for m in ('Next','Synopsis') for w in (3,12,48)}
    for model in ('Next','Synopsis'):
        for size in (3,12,48):
            key = model+str(size)
            name = f'{model}-Fit{8*size}-dict.f16'
            assert digest(f286/name)==keys['raw'][name]
            table = np.fromfile(f286/name,dtype='<f2').reshape(2*size//3,4096,-1)
            assert table.size==4096*512 and np.isfinite(table).all()
            assert digest(f290/(key+'.npz'))==prior['raw'][key]
            with np.load(f290/(key+'.npz')) as f:
                wire = f['wire'][:672]
                before = np.stack((f['intact'],f['neutral']))
            assert digest(out/(key+'.npz'))==info['raw'][key]
            with np.load(out/(key+'.npz')) as f:
                check_arm(wire,table,before,dict(f),info['arms'][key],cfg['calibration'][key],prior['views'][key])
    passed = info['arms']['Synopsis48']['passed']['Count']
    assert info['primary']=='Synopsis48' and info['decision']==('success' if passed else 'negative')
    print('F306 independent CPU audit passed',info['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    audit(*map(Path,sys.argv[1:]))
