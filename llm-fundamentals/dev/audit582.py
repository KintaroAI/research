"""F582. Recover all issued forecasts, overlaps, scores and paired intervals."""
from pathlib import Path
import sys

import numpy as np
from audit257 import digest,load
from audit574 import joint,posterior,TRIPLE
from audit575 import calls
from audit581 import policies
from audit582_model import signals,NAMES,inspect_training
from recsa_changeprice_data import bind

eq = np.testing.assert_array_equal
BASE = ('Original','Never','Four','Suffix','Lower','HalfBit')


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-9)


def archive(out,r,stem):
    p = out/(stem+'.npz')
    assert digest(p)==r['files'][stem]
    with np.load(p) as f:
        return dict(f)


def replay(out,paths,doc,tag,model):
    raw = archive(out,doc,tag)
    f = dict(np.load(paths[579]/(tag+'.npz')))
    old,four = calls(f)[:2]
    decision = dict(Original=old,Four=four,Never=np.zeros_like(old),**policies(f))
    score = signals(f,model)
    for i,k in enumerate(NAMES):
        close(raw[k+'Score'],score[k])
        decision[k] = (old & (score[k]>model['cuts'][i]))|four
    phase = f['phase']
    eq(np.bincount(phase),np.full(384,4))
    def cut(x):
        return np.stack([row[p:p+128] for row,p in zip(x,phase,strict=True)])
    anchor = cut(f['Anchor'])
    rows = dict(Anchor=anchor.mean(1))
    close(rows['Anchor'],raw['meanAnchor'])
    local = f['Local']
    view = joint(f['Local96'],f['Tree'],.5,32)[0]
    left = np.clip(f['address']//8*8-60,0,15616)
    delta = 32*np.arange(16)-phase[:,None]
    origin = (11649+phase)[:,None]
    valid = (delta>=0)&(delta<128)&(left<origin+128)&(left+128>origin)
    prior = load(paths[581]/'verified.json')
    for k in (*BASE,*NAMES):
        yes = decision[k]
        eq(raw[k+'Calls'],yes)
        if k in BASE:
            assert doc['table'][tag][k]==prior['table'][tag][k]
        proposal = np.where(yes.reshape(-1,4).repeat(32,1),view,local)
        history = joint(local,proposal,.125,128)[0].reshape(-1,512)
        challenger = posterior(history,f['FullVotes'])
        cost = joint(f['Anchor'],challenger,.05,512)[0]
        if k in NAMES:
            close(raw[k],cost)
        if k in ('Never','Original','Four'):
            close(f[k],cost)
        crop = cut(cost)
        rows[k],rows[k+'Calls'] = raw['mean'+k],yes.sum(1)
        close(crop.mean(1),rows[k])
        eq(raw['mean'+k+'Calls'],yes.sum(1))
        report = doc['table'][tag][k]
        assert report['calls']==yes.sum() and report['total']==yes.size
        assert report['harm']==((rows[k]-rows['Anchor'])>1.e-10/128).sum()
        if tag=='Interrupted':
            assert report['contact']==np.any(yes&valid,axis=1).sum()
        else:
            assert report['contact'] is None
        close(report['cost'],crop.mean())
        close(report['coverage'],cut(yes.repeat(32,1)).mean())
        close(report['by32'],[v.mean() for v in np.split(cut(f['Never'])-crop,4,axis=1)])
    print('Confirmed all forecast paths, decisions, quarters and contacts',tag,flush=True)
    return rows


def checks(rows,doc):
    a,b,c = rows
    idx = np.random.default_rng(5792).integers(1536,size=(5000,24),dtype='i4')
    def specific(k):
        return a['Never']-a[k]+b[k]-b['Never']
    def ci(x):
        block = np.vstack([np.roll(x,-i) for i in range(64)]).mean(0)
        return [x.mean(),*np.quantile(block[idx].mean(1),[.025,.975])]
    for k in (*BASE,*NAMES):
        case = doc['cases'][k]
        groups = dict(gain=a['Never']-a[k],specific=specific(k),extra=specific(k)-specific('Four'),
                reference=specific('Original'),margin=specific(k)-.8*specific('Original'),
                budget=c['OriginalCalls']*.25-c[k+'Calls'],intact=c['Anchor']-c[k])
        ranges = {t:ci(x) for t,x in groups.items()}
        for t,x in ranges.items():
            close(x,case['ci'][t])
        if k in ('Original','Never','Four'):
            assert case['decision']=='reference'
            continue
        for i in (0,1):
            positive = min(ranges['gain'][i],ranges['specific'][i])
            policy = min(ranges['budget'][i],ranges['margin'][i],ranges['intact'][i]+.002)
            base = min(ranges['extra'][i],ranges['reference'][i])
            ok = policy>=0 and base>0 and (positive>=.005 if i==0 else positive>0)
            if not ok:
                assert case['decision']==('negative' if i==0 else 'inconclusive')
                break
        else:
            assert case['decision']=='success'
    for k in NAMES[1:]:
        close(doc['over'][k],ci(specific('Detect')-specific(k)))
    assert doc['decision']==doc['cases']['Detect']['decision']


def main(out,root):
    paths,reference = bind(root)
    doc,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert doc==load(out/'scores.json') and doc['setup']==digest(out/'setup.json')
    assert all(cfg[k]==v for k,v in reference.items()) and all(v['value']==0 for v in cfg['observations'])
    model = archive(out,doc,'fit')
    inspect_training(paths,doc,model)
    checks([replay(out,paths,doc,t,model) for t in TRIPLE],doc)
    print('Confirmed F581 bootstrap, equal-budget comparisons and decisions.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:3]))
