"""Independent CPU recovery of F346 training data, packed groups, scores and contrasted reads."""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from audit266 import pack_reference
from audit343 import recount

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00334-subword-fourbits.json'


def draws(src,steps=24000):
    indices = np.random.default_rng(3461).integers(len(src)-255,size=steps*8)
    tokens = np.random.default_rng(3463).integers(10000,size=(len(indices),32),dtype='<u2')
    order = np.random.default_rng(3462)
    p,q,where = sha256(),sha256(),sha256()
    changes = 0
    for i in range(0,len(indices),1024):
        starts = indices[i:i+1024]
        X = src[starts[:,None]+np.arange(256)]
        p.update(X)
        x = X.reshape(-1,64)
        columns = np.sort(order.random(x.shape).argsort(axis=1)[:,:8],axis=1).astype('u1')
        where.update(columns)
        v = tokens[i:i+len(starts)].reshape(-1,8)
        changes += (np.take_along_axis(x,columns,axis=1)!=v).sum()
        np.put_along_axis(x,columns,v,axis=1)
        q.update(X)
    rates = np.array([.00015*j/1000 if j<=1000 else
                      .000015+.0000675*(1+math.cos(math.pi*(j-1000)/(steps-1000)))
                      for j in range(1,steps+1)],dtype='f4')
    record = dict(starts=sha256(indices).hexdigest(),positions=where.hexdigest(),
                  values=sha256(tokens).hexdigest(),changed=int(changes),rates=sha256(rates).hexdigest(),
                  Plain=p.hexdigest(),Random=q.hexdigest())
    return record,rates


def inputs(out,f257,f266,f324,f343):
    s,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert s['spec_sha256']==digest(SPEC) and '4090' in s['device']
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for row,fact in zip(spec['input']+spec['control']+spec['measurement'],s['observations'],strict=True):
        assert row['group']==fact['group'] and row['metric']==fact['metric']
        assert row['op']=='==' and row['limit']==fact['value']==0 and fact['count']>=row['min_count']
    for key,v in s['code'].items():
        assert digest(HERE/(key+'.py'))==v
    for name,folder in (('f257',f257),('f266',f266),('f324',f324),('f343',f343)):
        stats = load(folder/'verified.json')
        assert s[name]==digest(folder/'verified.json') and stats==load(folder/'scores.json')
        assert digest(folder/'setup.json')==stats['setup']
    f = load(f257/'verified.json')
    for k,v in f['splits'].items():
        assert digest(f257/(k+'.bin'))==v['sha']
    prev = load(f324/'verified.json')
    for name in ('Plain','Random'):
        assert digest(f324/name/'Mean.pt')==prev['training'][name]['weights']
        assert digest(f324/(name+'.npz'))==prev['raw'][name]
        path = f343/(name+'_256_64_4.npz')
        assert digest(path)==stats['raw'][path.name]
        q = stats['arms'][name]['256_64_4']
        assert s['baseline'][name]==[q['acc'],prev['arms'][name]['levels'][3]['clean']['acc'],q['shuffle']]
    spec = f343/'Plain_256_128_8.npz'
    assert digest(spec)==stats['raw'][spec.name]
    assert set(r['raw'])==set(r['arms'])==set(r['training'])
    trace = load(out/'agreement.json')
    assert set(trace)==set(r['raw']) and all(0<=v<=1e-5 for v in trace.values())
    return s,r,np.argsort(-np.asarray(f['splits']['train']['frequencies']),kind='stable')[:100]


def check_fit(out,key,fit,rates,truth):
    assert digest(out/(key+'.pt'))==fit['weights']
    file = out/(key+'-steps.npz')
    assert digest(file)==fit['log']
    n = fit['steps']
    assert 0<n<=24000 and n%1000==0
    with np.load(file) as trace:
        log,clock = trace['loss'],trace['seconds']
        assert log.shape==(n,7) and np.isfinite(log).all() and log[:,1].min()>0
        np.testing.assert_allclose(log[:,0],log[:,2:6].mean(1)+.5*log[:,6],atol=1e-6,rtol=1e-6)
        np.testing.assert_array_equal(rates[:n],trace['rates'])
        assert clock.shape==(n//1000,) and np.all(np.diff(clock)>0)
        assert 0<clock[0]<=clock[-1]<=fit['seconds'] and np.all(clock[:-1]<1200)
        h = fit['history']
        assert set(h)=={str(k) for k in (0,500,2000,5000,10000,16000,24000,n) if k<=n}
        for i,v in h.items():
            y = trace[i]
            assert y.shape==truth.shape and y.max()<10000
            assert (truth==y).mean()==v['acc']
            assert (truth==np.concatenate(np.split(y,2)[::-1])).mean()==v['donor']
        if n>=10000 and fit['reason']!='budget':
            weak = all(h[k]['acc']<.60 for k in ('5000','10000')) or all(
                h[k]['acc']-h[k]['donor']<.30 for k in ('5000','10000'))
            assert weak==(fit['reason']=='weak')
        assert (n==24000)==(fit['reason']=='complete')
        return trace['0']


def decision(p,trained,control,eight,donor):
    draw = np.random.default_rng(3461).choice(len(trained),size=(5000,len(trained)))
    positive = True
    for key,alt in (('eight',eight),('control',control)):
        delta = (alt-trained)/256
        ref = np.percentile(delta[draw].mean(1),[2.5,97.5])
        record = p['paired'][key]
        np.testing.assert_allclose(record['ci95'],ref,rtol=0,atol=1e-12)
        assert delta.mean()==record['estimate']
        positive &= bool(ref[0]>0)
    m = len(trained)*256
    checks = dict(eight=trained.sum()<eight.sum(),control=(control-trained).sum()*50>=m,
                  positive=positive,donor=10*(m-trained.sum()-donor)>=3*m)
    assert p['checks']==checks
    assert p['decision']==('success' if all(checks.values()) else 'negative')


def audit(out,f257,f266,f324,f343):
    s,r,top = inputs(out,f257,f266,f324,f343)
    cfg,rates = draws(np.fromfile(f257/'train.bin',dtype='<u2'))
    assert cfg==s['draws']
    def panel(name,n,stride):
        ids = np.fromfile(f257/(name+'.bin'),dtype='<u2')
        return np.stack([ids[i:i+256] for i in range(0,n*stride,stride)])
    val = panel('validation',64,1536)
    report = panel('report',512,3072)
    assert len(np.unique(report,axis=0))==512 and len(np.unique(report))==3930
    with np.load(f343/'Plain_256_128_8.npz') as ref:
        eight = (ref['pred']!=report).sum(1)
    for name in ('Plain','Random'):
        initial,counts = [],{}
        for arm in ('Four','Control'):
            label = name+arm
            if label not in r['training']:
                continue
            initial.append(check_fit(out,label,r['training'][label],rates,val))
            path = out/(label+'.npz')
            assert digest(path)==r['raw'][label]
            with np.load(path) as z:
                rows = dict(z)
            item = dict(r['arms'][label])
            for alt in ('full','archived'):
                y = rows[alt]
                assert y.shape==report.shape and y.dtype==np.uint16 and y.max()<10000
                miss = y!=report
                assert item.pop(alt)==dict(acc=1-miss.sum()/report.size,whole=np.count_nonzero(miss.sum(1)==0),
                                           exact=np.count_nonzero(miss.reshape(-1,64).sum(1)==0))
            wire = pack_reference(rows['fp'].view('<f2').reshape(-1,2,256),4).reshape(512,1024)
            rows['loss'] = rows.pop('bits')
            counts[arm] = recount(rows,item,report,top,wire,256,64,4,1024)
        if len(initial)==2:
            np.testing.assert_array_equal(*initial)
        p = r['pairs'][name]
        if len(initial)<2 or any(r['training'][name+x]['reason']!='complete' for x in ('Four','Control')):
            assert p==dict(decision='inconclusive')
        else:
            donor = int(r['arms'][name+'Four']['shuffle']*report.size)
            decision(p,counts['Four'],counts['Control'],eight,donor)
    assert r['decision']==r['pairs']['Plain']['decision']
    print('F346 independent recount passed',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    audit(*map(Path,sys.argv[1:]))
