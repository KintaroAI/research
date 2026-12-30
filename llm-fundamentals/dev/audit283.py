"""F283. CPU recount from the saved message bytes and physical label permutations."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import load,digest
from audit276 import credit,standardized

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00271-subword-bridge.json'
FITS = ('Next','Synopsis','Shift')
TIMES = (0,256,1024,2048,4096,8192)


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-12,rtol=0)


def setup_checks(out,paths):
    data = load(out/'verified.json')
    assert data==load(out/'scores.json') and digest(out/'setup.json')==data['setup']
    cfg = load(out/'setup.json')
    spec = load(SPEC)
    assert cfg['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for g,x in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert g['group']==x['group'] and g['metric']==x['metric']
        assert x['count']>=g['min_count'] and x['value']==g['limit']==0
    for n,path in zip((257,263,276,278,281),paths,strict=True):
        assert digest(path/'verified.json')==cfg[f'f{n}']
    for k,h in data['raw'].items():
        assert digest(out/(k+'.npz'))==h
    info = data['training']
    assert digest(out/'updates.npz')==info['raw'] and info['steps']==8192
    for t in TIMES:
        assert digest(out/f'maps-{t}.pt')==info['weights'][str(t)]
    assert set(data['cache'])=={'Next','Passage','Synopsis'}
    assert len(set(data['cache'].values()))==3 and all(len(bytes.fromhex(v))==32 for v in data['cache'].values())
    return data,cfg


def held(packets,record):
    """Rebuild both four-way diagonals from raw bytes."""
    x = {}
    for k,w in packets.items():
        assert w.shape==(4096,1024) and w.dtype==np.uint8
        z = w.view('<f2').astype(float)
        assert np.isfinite(z).all()
        norms = np.linalg.norm(z,axis=1,keepdims=True)
        assert abs(norms-np.sqrt(2)).max()<.002
        x[k] = (z/norms).reshape(-1,4,512)
        info = record['spread'][k]
        _,counts = np.unique(w.view('V1024'),return_counts=True)
        close(info['variance'],(z*z).sum()/len(z)-np.square(z.mean(0)).sum())
        assert info['unique']==len(counts) and info['top']==counts.max()/len(z)
        assert info['collapsed']==(info['variance']<.001 or info['top']>.05)
    for k in ('Next','Synopsis'):
        m = x[k] @ x['Passage'].swapaxes(1,2)
        parts = []
        for a in (m,m.swapaxes(1,2)):
            winners = a>=a.max(2,keepdims=True)-1e-9
            parts.append(winners.diagonal(axis1=1,axis2=2)/winners.sum(2))
        rec = record[k]
        close([np.mean(v) for v in parts],[rec['forward'],rec['backward']])
        close(np.mean(parts),rec['estimate'])
        close(np.mean(np.asarray(parts).reshape(2,16,-1),axis=(0,2)),rec['batches'])


def history(out,data,cfg):
    with np.load(out/'Raw-held.npz') as raw:
        held(dict(raw),data['held']['Raw'])
    with np.load(out/'updates.npz') as trial:
        order = trial['order']
        assert order.shape==(8192,) and order.min()==16 and order.max()==1039
        assert sha256(order).hexdigest()==cfg['order']
        rng = np.random.default_rng(2831)
        for epoch in order.reshape(8,-1):
            np.testing.assert_array_equal(epoch,rng.permutation(1024)+16)
        log = trial['log']
        assert log.shape==(8192,3,2) and np.isfinite(log).all() and (log[...,1]>0).all()
        for t in TIMES:
            for n in FITS:
                packets = {k:trial[f'{n}_{t}_{k}'] for k in data['cache']}
                scores = data['training']['history'][str(t)][n]
                held(packets,scores)
                if t==8192:
                    assert scores==data['held'][n]
                if t==0:
                    for k,v in packets.items():
                        np.testing.assert_array_equal(v,trial['Next_0_'+k])


def trigrams(q,p,pieces):
    def grams(row):
        s = b''.join(pieces[i] for i in row).decode('utf-8').casefold()
        return set(zip(s,s[1:],s[2:]))
    def scores(u,v):
        a,b = list(map(grams,u)),list(map(grams,v))
        return [[len(x&y)/len(x|y) for y in b] for x in a]
    return np.asarray([scores(u,v) for u,v in zip(q,p,strict=True)])


def check_text(data,raw,refs,t,r,hits,metrics):
    """Explicitly choose true/rival on each row. Check detail and first-address ties."""
    rows = np.arange(len(t))[:,None]
    rec = {}
    for d,view in enumerate(('passage','query')):
        a,b = (t,r) if not d else (t.argsort(1),r.argsort(1))
        dec = raw['pp' if d==0 else 'qp'].reshape(len(t),4,-1)
        target = refs[d][rows,a]
        correct = dec[rows,a]==target
        other = dec[rows,b]==target
        w = hits[:,d]
        available = correct.all(2)
        joint = w*available
        values = dict(available=available,uniform=available*.5,joint=joint,gain=joint-available*.5,
                      exact=joint+(1-w)*other.all(2),token=w*correct.mean(2)+(1-w)*other.mean(2))
        for k,v in values.items():
            rec.setdefault(k,[]).append(v)
            close(v.mean(),metrics[k]['backward' if d else 'forward'])
        chosen = np.where(w>.5,a,np.where(w<.5,b,np.minimum(a,b)))
        np.testing.assert_array_equal(dec[rows,chosen],data['two_'+view])
        votes = (np.arange(4)==a[...,None])*w[...,None]+(np.arange(4)==b[...,None])*(1-w[...,None])
        np.testing.assert_array_equal(votes,data['two_votes'][:,d])
    for k,scores in rec.items():
        close(np.mean(scores),metrics[k]['estimate'])


def audit(out,f257,f263,f276,f278,f281):
    data,cfg = setup_checks(out,[f257,f263,f276,f278,f281])
    history(out,data,cfg)
    base = load(f278/'verified.json')
    assert data['references']==load(f276/'verified.json')['views']
    assert data['held_lexical']==load(f281/'verified.json')['lexical']
    assert digest(f281/'pairs.npz')==load(f281/'verified.json')['raw']
    for file in ('inputs.npz','labels.npz'):
        assert digest(f278/file)==base['raw'][file]
    with np.load(f278/'labels.npz') as labels,np.load(f278/'inputs.npz') as inputs:
        t,r = labels['hard_truth'],labels['hard_rival']
        q,p = inputs['hard_queries'],inputs['hard_passages']
    assert t.shape==r.shape==(128,4)
    samples = np.random.default_rng(2751).integers(len(t),size=(5000,len(t)))

    def check(values,record):
        close(values.mean(),record['estimate'])
        close(np.quantile(values[samples].mean(1),[.025,.975]),record['ci95'])
        return record['ci95'][0]>0

    def score(matrix,record):
        hits = credit(matrix,t,r)
        episodes = hits.mean((1,2))
        close(episodes,record['episodes'])
        close(hits.mean((0,2)),[record['forward'],record['backward']])
        check(episodes,record)
        return hits,episodes

    assert data['lexical']['hard']==base['lexical']['hard']
    pieces = [bytes.fromhex(h) for h in load(f257/'pieces.json')]
    _,tri = score(trigrams(q,p,pieces),data['lexical']['hard']['trigram']['two'])
    with np.load(out/'Raw-hard.npz') as raw,np.load(f276/'Mean-hard.npz') as prior:
        detail = {k:raw[k] for k in ('qp','pp')}
        for k in ('qp','pp','qwire','pwire'):
            np.testing.assert_array_equal(raw[k],prior[k])
    rates = {}
    for name in ('Raw',*FITS):
        rec = data['views']['hard'][name]
        with np.load(out/f'{name}-hard.npz') as test,np.load(out/f'{name}-val.npz') as val:
            assert val['qwire'].shape==(1024,1024) and val['pwire'].shape==(256,1024)
            a,b = [standardized(test,val,k).reshape(-1,4,512) for k in ('qwire','pwire')]
            matrix = a @ b.swapaxes(1,2)
            close(matrix,test['sim'])
            hits,rates[name] = score(matrix,rec['key']['two'])
            check_text(test,detail,(p,q),t,r,hits,rec['detail']['two'])
    close(rates['Raw'],data['references']['hard']['Mean']['Root']['two']['episodes'])
    x = rates['Synopsis']
    effects = data['paired']['hard']['Synopsis']
    root = check(x-rates['Raw'],effects['frozen']['Mean']['Root']['two'])
    trigram = check(x-tri,effects['lexical']['trigram']['two'])
    for k in ('Shift','Next'):
        assert check(x-rates[k],effects['maps'][k]['two'])==data['advantages'][k.lower()]
    rec = data['views']['hard']['Synopsis']['key']['two']
    checks = dict(root=root,trigram=trigram,rate=x.mean()>.6,
                  directions=min(rec['forward'],rec['backward'])>.5)
    assert data['checks']==checks
    success = all(checks.values())
    assert data['decision']==('success' if success else 'negative')
    print('F283 CPU audit passed',data['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
