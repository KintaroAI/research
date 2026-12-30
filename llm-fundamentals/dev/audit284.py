"""F284. Independent CPU recount of search, selected details and all four reader pairs."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from audit276 import credit,standardized
from audit283 import close,check_text,trigrams

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00272-subword-adapt.json'
ARMS = ('Next','Synopsis','Shift')


def setup(out,paths):
    data = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert data==load(out/'scores.json') and data['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for g,x in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert g['metric']==x['metric'] and g['group']==x['group'] and x['count']>=g['min_count']
        assert g['op']=='==' and g['limit']==x['value']==0
    prior = {}
    for i,path in zip((257,263,276,278,281,283),paths,strict=True):
        assert cfg[f'f{i}']==digest(path/'verified.json')
        prior[i] = load(path/'verified.json')
        assert prior[i]==load(path/'scores.json') and prior[i]['setup']==digest(path/'setup.json')
    for tag,h in data['raw'].items():
        assert digest(out/(tag+'.npz'))==h
    assert set(data['training'])==set(data['recall'])==set(ARMS)
    for name in ARMS:
        for split in ('val','hard','random','report','updates'):
            assert name+'-'+split in data['raw']
        assert digest(out/(name+'.pt'))==data['training'][name]['weights']
    return data,cfg,prior


def training(out,f257,f283,cfg,data,prior):
    rng = np.random.default_rng(2831)
    order = np.concatenate([rng.permutation(1024)+16 for _ in range(8)])
    assert sha256(order).hexdigest()==cfg['order']
    step = np.arange(1,8193)
    lr = .00005*np.where(step<=256,step/256,.55+.45*np.cos(np.pi*(step-256)/7936))
    assert digest(f283/'updates.npz')==prior[283]['training']['raw']
    with np.load(f283/'updates.npz') as f:
        np.testing.assert_array_equal(f['order'],order)
    assert digest(f257/'validation.bin')==prior[257]['splits']['validation']['sha']
    ids = np.fromfile(f257/'validation.bin',dtype='<u2')[np.arange(256)[:,None]*384+np.arange(64)]
    for name in ARMS:
        info = data['training'][name]
        assert info['steps']==8192 and set(map(int,info['history']))=={0,256,1024,2048,4096,8192}
        with np.load(out/(name+'-updates.npz')) as f:
            np.testing.assert_array_equal(f['order'],order)
            np.testing.assert_allclose(f['rates'],lr,rtol=1e-6,atol=0)
            assert sha256(f['rates']).hexdigest()==cfg['rates']
            a = f['stats']
            assert a.shape==(8192,3) and np.isfinite(a).all() and (a[[0,-1],1:]>0).all()
        with np.load(out/(name+'-val.npz')) as val:
            assert info['history']['8192']['accuracy']==fidelity(val['pp'],ids)


def packet(w,n,spread=None):
    assert w.shape==(n,1024) and w.dtype==np.uint8
    x = w.view('<f2').astype('f8')
    assert np.isfinite(x).all() and abs(np.linalg.norm(x.reshape(-1,256),axis=1)-1).max()<.001
    if spread is not None:
        _,counts = np.unique(w.view('V1024'),return_counts=True)
        variance = (x*x).sum()/n-np.square(x.mean(0)).sum()
        close(variance,spread['variance'])
        top = counts.max()/n
        assert spread['n']==n and spread['unique']==len(counts) and spread['top']==top
        assert spread['collapsed']==(variance<.001 or top>.05)
        return variance>=.001 and top<=.05


def fidelity(y,ids):
    assert y.shape==ids.shape and np.issubdtype(y.dtype,np.integer) and y.min()>=0 and y.max()<10000
    bad = y!=ids
    return dict(token=1-np.count_nonzero(bad)/bad.size,
                leaf=1-np.any(bad.reshape(-1,8),axis=1).mean(),exact=1-np.any(bad,axis=1).mean())


def retention(out,f257,f263,data,prior):
    assert digest(f257/'report.bin')==prior[257]['splits']['report']['sha']
    assert digest(f263/'Mean.npz')==prior[263]['updates']['Mean']['raw']
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    with np.load(f263/'Mean.npz') as base:
        np.testing.assert_array_equal(ids,base['ids'])
        old,oo = base['wire3'],base['pred'][3,0]
    for name in ARMS:
        with np.load(out/(name+'-report.npz')) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(old,f['old'])
            np.testing.assert_array_equal(oo,f['oo'])
            for k in ('old','new'):
                packet(f[k],len(ids))
            for k in ('on','nn'):
                np.testing.assert_array_equal(np.roll(f[k],1024,axis=0),f['donor_'+k])
            pairs = ('oo','on','no','nn','donor_on','donor_nn')
            rates = {k:fidelity(f[k],ids) for k in pairs}
            assert data['recall'][name]==rates
            for k in pairs:
                close((f[k]==ids).mean(0),data['positions'][name][k])
            if name=='Synopsis':
                keep = all(rates[k]['token']>=.95 and rates[k]['token']-rates['donor_'+k]['token']>=.30
                           for k in ('on','nn'))
    return keep


def key_matrix(folder,name,split,rec):
    n = {'hard':512,'random':2048}[split]
    with np.load(folder/(name+'-val.npz')) as val,np.load(folder/(name+'-'+split+'.npz')) as test:
        ok = []
        for field,side,size in [('qwire','query',1024),('pwire','passage',256)]:
            packet(val[field],size)
            ok.append(packet(test[field],n,rec['spread'][side]))
        q,p = [standardized(test,val,k).reshape(-1,4,512) for k in ('qwire','pwire')]
        sim = q @ p.transpose(0,2,1)
        close(test['sim'],sim)
    return sim,all(ok)


def four(matrix,t,rec):
    a = np.stack([matrix,matrix.transpose(0,2,1)],axis=1)
    ties = a>=a.max(axis=3,keepdims=True)-1e-9
    truth = np.stack([t,t.argsort(1)],axis=1)
    hit = np.take_along_axis(ties,truth[...,None],axis=3)[...,0]/ties.sum(axis=3)
    close(hit.mean((1,2)),rec['episodes'])
    close(hit.mean((0,2)),[rec['forward'],rec['backward']])
    close(hit.mean(),rec['estimate'])


def unprojected(out,name,split):
    n = 512 if split=='hard' else 2048
    with np.load(out/(name+'-val.npz')) as val,np.load(out/(name+'-'+split+'.npz')) as test:
        for k,size in [('qroot',1024),('proot',256)]:
            packet(val[k],size)
            packet(test[k],n)
        q,p = [standardized(test,val,k).reshape(-1,4,512) for k in ('qroot','proot')]
        sim = q @ p.transpose(0,2,1)
        close(test['root'],sim)
    return sim


def hard(out,f257,f276,f278,f283,data,prior):
    for k in ('inputs.npz','labels.npz'):
        assert digest(f278/k)==prior[278]['raw'][k]
    assert digest(f257/'pieces.json')==load(f257/'setup.json')['artifacts']['pieces.json']
    with np.load(f278/'labels.npz') as a,np.load(f278/'inputs.npz') as b:
        t,r = a['hard_truth'],a['hard_rival']
        random = a['random_truth']
        q,p = b['hard_queries'],b['hard_passages']
    assert t.shape==r.shape==(128,4) and (r!=t).all()
    assert all((np.sort(z,axis=1)==np.arange(4)).all() for z in (t,r))
    draws = np.random.default_rng(2751).integers(128,size=(5000,128))

    def interval(values):
        return np.quantile(values[draws].mean(1),[.025,.975])

    def score(matrix,record):
        hits = credit(matrix,t,r)
        per = hits.mean((1,2))
        close(per,record['episodes'])
        close([record['forward'],record['backward']],hits.mean((0,2)))
        close(record['estimate'],per.mean())
        close(record['ci95'],interval(per))
        assert record['strict']==(hits==1).sum() and record['ties']==(hits==.5).sum()
        assert record['groups']==128 and record['queries']==1024 and record['counts']==[8]*128
        return hits,per

    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    _,tri = score(trigrams(q,p,pieces),prior[278]['lexical']['hard']['trigram']['two'])
    frozen_views = {}
    for label,arm,key in [('original','Mean','Root'),('hidden','Dense','Hidden')]:
        path = f276/(arm+'-hard.npz')
        assert digest(path)==prior[276]['raw'][path.stem]
        with np.load(path) as saved:
            _,frozen_views[label] = score(saved[key],prior[276]['views']['hard'][arm][key]['two'])
    baseline,rates,roots,valid = {},{},{},{}
    for name in ARMS:
        for s in ('val','hard'):
            tag = name+'-'+s
            assert digest(f283/(tag+'.npz'))==prior[283]['raw'][tag]
        frozen = prior[283]['views']['hard'][name]
        before,_ = key_matrix(f283,name,'hard',frozen)
        _,baseline[name] = score(before,frozen['key']['two'])
        rec = data['views']['hard'][name]
        sim,valid[name] = key_matrix(out,name,'hard',rec)
        hits,rates[name] = score(sim,rec['key']['two'])
        four(sim,t,rec['key']['four'])
        raw = unprojected(out,name,'hard')
        _,roots[name] = score(raw,data['roots']['hard'][name]['two'])
        other = data['views']['random'][name]
        rnd,_ = key_matrix(out,name,'random',other)
        four(rnd,random,other['key']['four'])
        four(unprojected(out,name,'random'),random,data['roots']['random'][name]['four'])
        with np.load(out/(name+'-hard.npz')) as test:
            for side,k in [('q',16),('p',64)]:
                y = test[side+'p']
                assert y.shape==(512,k) and y.dtype==np.uint16 and y.max()<10000
            check_text(test,test,(p,q),t,r,hits,rec['detail']['two'])
    for name in ARMS:
        comparisons = dict(fixed=baseline[name],root=roots[name],trigram=tri,**frozen_views)
        comparisons.update({k:v for k,v in rates.items() if name!=k})
        for k,v in comparisons.items():
            rec = data['paired']['hard'][name][k]['two']
            close(rec['estimate'],(rates[name]-v).mean())
            close(rec['ci95'],interval(rates[name]-v))
    x = rates['Synopsis']
    positive = all(interval(x-other)[0]>0 for other in (baseline['Synopsis'],rates['Shift'],tri))
    z = data['views']['hard']['Synopsis']['key']['two']
    return bool(valid['Synopsis'] and x.mean()>.60 and min(z['forward'],z['backward'])>.50 and positive)


def audit(out,f257,f263,f276,f278,f281,f283):
    data,cfg,prior = setup(out,(f257,f263,f276,f278,f281,f283))
    assert digest(f281/'pairs.npz')==prior[281]['raw']
    training(out,f257,f283,cfg,data,prior)
    search = hard(out,f257,f276,f278,f283,data,prior)
    keep = retention(out,f257,f263,data,prior)
    assert data['search']==search and data['retention']==keep
    assert data['decision']==('success' if search and keep else 'negative')
    print('F284 CPU recount passed. Search',search,'retention',keep)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    audit(*map(Path,sys.argv[1:]))
