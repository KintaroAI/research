"""F277. CPU-only independent recount using saved FP16 keys and the F273 archives."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import load, digest
import audit261
import audit267
import audit269
import audit273
from audit273 import unpack

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00265-subword-contrast.json'
FITS = ('Contrast','Shift')


def inputs(out,f257,f259,f260,f267,f269,f273):
    prev,old = audit273.inputs(f273,f257,f259,f260,f267,f269)
    result,meta = load(out/'verified.json'),load(out/'setup.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert meta['f273']==digest(f273/'verified.json') and meta['temperature']==.10
    for k,v in old.items():
        if k not in ('code','spec_sha256','controls','observations'):
            assert meta[k]==v
    assert meta['spec_sha256']==digest(SPEC) and '3090' in meta['device']
    new = {'subword_contrast','audit277','contrast_probe','test_subword_contrast'}
    assert set(meta['code'])==new|set(old['code'])
    for k,v in meta['code'].items():
        assert digest(HERE/(k+'.py'))==v
    plan = load(SPEC)
    assert plan['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for gate,obs in zip(plan['input']+plan['control']+plan['measurement'],meta['observations'],strict=True):
        assert (obs['group'],obs['metric'])==(gate['group'],gate['metric'])
        assert obs['count']>=gate['min_count'] and gate['op']=='==' and gate['limit']==obs['value']==0
    assert digest(f273/'Future.npz')==prev['raw']['Future']
    assert digest(f273/'updates.npz')==prev['training']['raw']
    assert set(result['arms'])=={'Raw','MSE',*FITS}
    for k,ref in [('Raw','Raw'),('MSE','Future')]:
        assert result['arms'][k]==prev['arms'][ref]
        assert result['temporal']['arms'][k]==prev['temporal']['arms'][ref]
    return result,meta


def votes(x,y):
    """Align each true candidate in column zero by rotating the four successors."""
    n = len(x)
    a,b = x.reshape(n,-1),y.reshape(n,-1)
    scores = []
    for j in range(4):
        p = np.roll(b.reshape(-1,4,512),j,axis=1).reshape(n,512)
        scores.append((p*a).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(p,axis=1)))
    sim = np.column_stack(scores)
    winners = abs(sim-sim.max(axis=1,keepdims=True))<=1e-9
    return winners[:,0]/winners.sum(1),winners.sum(1)>1


def training(out,f273,record):
    assert record['raw']==digest(out/'updates.npz') and record['parameters']==525312
    assert record['steps']==16384 and 0<record['seconds']<1800
    with np.load(out/'updates.npz') as z,np.load(f273/'updates.npz') as old:
        for k in ('sums','hashes','unchanged'):
            np.testing.assert_array_equal(z[k],old[k])
        assert record['unchanged']==z['unchanged'].sum()
        loss = z['log']
        assert loss.shape==(16384,2,2) and np.isfinite(loss).all() and loss.min()>=0 and loss[0].min()>0
        np.testing.assert_array_equal(z['Contrast_target_0'],z['Shift_target_0'])
        for name in FITS:
            assert digest(out/(name+'.pt'))==record['weights'][name]
            np.testing.assert_array_equal(z[name+'_source_0'],old['Future_0'])
            history = record['history'][name]
            assert set(history)=={'0','512','2048','8192','16384'}
            for i,item in history.items():
                x,y = z[f'{name}_source_{i}'],z[f'{name}_target_{i}']
                h,tie = votes(unpack(x,1024),unpack(y,1024))
                assert item['source']==sha256(x).hexdigest() and item['target']==sha256(y).hexdigest()
                assert abs(h.mean()-item['accuracy'])<1e-12 and item['ties']==tie.sum()


def temporal(record,pairs,ids):
    separate = np.array([set(row[:8]).isdisjoint(row[8:]) for row in ids])
    assert len(ids)==record['n'] and separate.sum()==record['disjoint']
    top = {}
    for name,(a,b) in pairs.items():
        item = record['arms'][name]
        if name in FITS:
            hit,tie = votes(a,b)
        else:
            hit,err,tie = audit273.votes(a,b)
            assert abs(err.mean()-item['mse'])<1e-12
        assert abs(hit.mean()-item['accuracy'])<1e-12 and abs(hit[separate].mean()-item['disjoint'])<1e-12
        assert item['strict']==(hit==1).sum() and item['ties']==tie.sum()
        top[name] = hit
    count = len(ids)//4
    draws = np.random.default_rng(2731).choice(count,size=(5000,count))
    def check(k,v):
        summary = record['intervals'][k]
        ci = np.percentile(v.reshape(-1,4).mean(1)[draws].mean(1),[2.5,97.5])
        np.testing.assert_allclose(ci,summary['ci95'],rtol=0,atol=1e-12)
        assert abs(v.mean()-summary['estimate'])<1e-12
        return float(ci[0])
    h = top['Contrast']
    check('vs_raw',h-top['Raw'])
    check('vs_mse',h-top['MSE'])
    return dict(above_chance=check('accuracy',h)>.25,above_shift=check('vs_shift',h-top['Shift'])>0)


def spread(wire,stats):
    x = unpack(wire,len(wire))
    _,counts = np.unique(wire,axis=0,return_counts=True)
    v = float(np.mean(np.square(x-x.mean(0)).sum((1,2))))
    top = float(max(counts)/len(wire))
    assert stats['distinct']==len(counts) and stats['top']==top and abs(stats['variance']-v)<1e-12
    return dict(variance=v>=.001,top=top<=.05)


def secondary(x,items,tags):
    for j,k in enumerate(('animal','action')):
        audit267.recount(x,j,items[k],tags)
    # Animal/action joint search uses the two designated frames. Themes use every cross pair.
    a = x.reshape(1792,-1)
    a = a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-30)
    for name,block,pairs in [('joint',a[:1536].reshape(16,6,16,-1),[(1,4)]),
                             ('theme',a[1536:].reshape(16,4,4,-1),[(0,2),(0,3),(1,2),(1,3)])]:
        rows = []
        for i,j in pairs:
            score = block[:,i]@block[:,j].transpose(0,2,1)
            for view in (score,score.transpose(0,2,1)):
                chosen = abs(view-view.max(-1,keepdims=True))<=1e-9
                rows.append(chosen.diagonal(axis1=1,axis2=2)/chosen.sum(-1))
        h = np.concatenate(rows,axis=1).mean(1)
        np.testing.assert_allclose(h,items[name]['pairs'],atol=1e-11,rtol=0)
        audit267.interval(h,items[name]['primary'])


def audit(out,f257,f259,f260,f267,f269,f273):
    data,meta = inputs(out,f257,f259,f260,f267,f269,f273)
    pieces = [bytes.fromhex(w) for w in load(f257/'pieces.json')]
    ids = audit273.sampling(f273,f257,pieces,meta['schedule'])
    training(out,f273,data['training'])
    with np.load(f273/'held.npz') as f:
        raw = dict(report=f['source'],target=f['target'])
    with np.load(f269/'Vector.npz') as f:
        raw.update(natural=f['wire'],text=f['val_wire'])
        tags = audit269.decoded(f['decoded'],pieces)
    with np.load(f267/'Vector.npz') as f:
        raw['synthetic'] = f['wire']
        labels = audit267.decode(f['decoded'],pieces)
    with np.load(f260/'Vector.npz') as f:
        raw['roles'] = f['wire']
    episodes,pairs = {},{}
    for name,arm in data['arms'].items():
        if name=='Raw':
            bank = raw
        else:
            path = f273/'Future.npz' if name=='MSE' else out/(name+'.npz')
            if name in FITS:
                assert digest(path)==data['raw'][name]
            with np.load(path) as f:
                bank = dict(f)
        pairs[name] = (unpack(bank['report'],8192),unpack(bank.get('target',raw['target']),8192))
        center = unpack(bank['text'],2048).mean(0)
        episodes[name],result = audit269.recount(unpack(bank['natural'],2560)-center,arm['natural'],tags)
        secondary(unpack(bank['synthetic'],1792)-center,arm['synthetic'],labels)
        roles = unpack(bank['roles'],4216).reshape(-1,4,2,2,256)
        balance = audit261.balances(roles,center).mean(axis=0)
        for j,k in enumerate(('all','same_order','opposite_order')):
            assert abs(balance[j]-arm['roles']['centered'][k]['half_credit'])<1e-12
        checked = spread(bank['report'],arm['spread']['report'])
        if name=='Contrast':
            natural = dict(geometry=result['full']['geometry'],joint=result['full']['positive_joint_gain'])
            intact = checked
    for k in ('Raw','Shift','MSE'):
        for label,indices in audit269.SUBSETS.items():
            change = data['paired'][k]['natural'][label]
            _,lower = audit269.interval(episodes['Contrast']-episodes[k],indices,change)
            if label=='full':
                natural[k.lower()] = lower>0
    checks = dict(temporal=temporal(data['temporal'],pairs,ids),spread=intact,natural=natural)
    assert checks==data['checks']
    assert data['decision']==('success' if all(all(v.values()) for v in checks.values()) else 'negative')
    print('F277 independent CPU recount passed',data['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    audit(*map(Path,sys.argv[1:]))
