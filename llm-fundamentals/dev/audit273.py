"""F273 independent CPU recount. Read transmitted bytes, never model weights."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

from audit257 import digest, load
import audit261
import audit267
import audit269

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00261-subword-future.json'
FITS = ('Future','Shift')
SIZES = dict(train=4194304,validation=1024,report=8192)


def inputs(out,f257,f259,f260,f267,f269):
    result = load(out/'verified.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(out/'setup.json')
    setup = load(out/'setup.json')
    assert '3090' in setup['device'] and setup['spec_sha256'] == digest(SPEC)
    task = load(SPEC)
    assert task['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for rule,obs in zip(task['input']+task['control']+task['measurement'],setup['observations'],strict=True):
        assert obs['group']==rule['group'] and obs['metric']==rule['metric']
        assert obs['count']>=rule['min_count'] and obs['value']==rule['limit']==0
    assert {'audit273','subword_future','future_probe','subword_consequence'} <= set(setup['code'])
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py')) == h,k
    assert setup['starts'] == digest(out/'starts.npz')
    assert result['held'] == digest(out/'held.npz')
    for n,path in [(257,f257),(259,f259),(260,f260),(267,f267),(269,f269)]:
        assert setup[f'f{n}'] == digest(path/'verified.json')
        scores = load(path/'verified.json')
        assert scores == load(path/'scores.json') and scores['setup'] == digest(path/'setup.json')
        if n>257:
            assert load(path/'setup.json')['f257'] == setup['f257']
        if n>259:
            meta = load(path/'setup.json')
            assert meta['weights']['Vector'] == setup['weights'] and meta['f259'] == setup['f259']
            assert digest(path/'Vector.npz') == scores['raw']['Vector']
    assert digest(f259/'Vector.pt') == setup['weights'] == load(f259/'verified.json')['updates']['Vector']['weights']
    assert digest(f257/'pieces.json') == load(f257/'setup.json')['artifacts']['pieces.json']
    return result,setup


def sampling(out,f257,pieces,meta):
    """Read actual positions. Check non-overlap and compare exact held rows to all training rows."""
    bad = np.array([10 in s or 13 in s for s in pieces])
    held = set()
    with np.load(out/'starts.npz') as starts:
        for split in ('report','validation','train'):
            n = SIZES[split]
            pos = starts[split]
            data = f257/(split+'.bin')
            assert digest(data) == load(f257/'verified.json')['splits'][split]['sha']
            src = np.memmap(data,dtype='<u2',mode='r')
            assert pos.shape == (n,) and pos.min()>=0 and pos.max()+16<=len(src)
            assert np.max(pos%32)<=16 and np.unique(pos//32).size==n
            chunks = np.lib.stride_tricks.sliding_window_view(src,16)
            h = sha256()
            for i in range(0,n,65536):
                rows = chunks[pos[i:i+65536]]
                assert not bad[rows].any()
                h.update(rows)
                if split == 'train':
                    assert held.isdisjoint(bytes(r) for r in rows)
                else:
                    before = len(held)
                    held.update(bytes(r) for r in rows)
                    assert len(held) == before+len(rows)
                    if split == 'report':
                        report = rows
            assert meta[split] == dict(n=n,starts=sha256(pos).hexdigest(),ids=h.hexdigest())
    return report


def unpack(x,n):
    assert x.dtype == np.uint8 and x.shape == (n,1024)
    h = np.frombuffer(x.tobytes(),dtype='<f2').reshape(n,2,256).astype('f8')
    assert np.isfinite(h).all() and np.max(np.abs(np.linalg.norm(h,axis=2)-1)) < .001
    return h


def votes(pred, target):
    """Shift the four targets so the correct one always occupies column zero."""
    errors = []
    for i in range(4):
        alternate = np.roll(target.reshape(-1,4,512),i,axis=1).reshape(target.shape)
        errors.append(np.square(pred-alternate).mean(axis=(1,2)))
    loss = np.column_stack(errors)
    choose = loss <= loss.min(axis=1,keepdims=True)+1e-9
    return choose[:,0]/choose.sum(axis=1),loss[:,0],choose.sum(axis=1)>1


def training(out, record, validation_target, mean):
    assert record['raw'] == digest(out/'updates.npz')
    assert record['steps']==16384 and record['parameters']==525312 and 0<record['seconds']<1500
    with np.load(out/'updates.npz') as h:
        assert h['sums'].shape == (512,2,256)
        np.testing.assert_array_equal(h['sums'].mean(axis=0)/8192,mean)
        assert h['hashes'].shape == (512,2) and len(np.unique(h['hashes'])) == 1024
        assert h['unchanged'].shape == (512,) and h['unchanged'].min()>=0
        assert int(h['unchanged'].sum()) == record['unchanged']
        log = h['log']
        assert log.shape == (16384,2,2) and np.isfinite(log).all() and log.min()>=0
        assert (log[0]>0).all()
        np.testing.assert_array_equal(h['Future_0'],h['Shift_0'])
        for name in FITS:
            assert digest(out/(name+'.pt')) == record['weights'][name]
            entries = record['history'][name]
            assert set(entries)=={'0','512','2048','8192','16384'}
            for i,row in entries.items():
                wire = h[f'{name}_{i}']
                assert sha256(wire).hexdigest() == row['keys']
                p,e,_ = votes(unpack(wire,1024),validation_target)
                assert abs(p.mean()-row['accuracy'])<1e-12 and abs(e.mean()-row['mse'])<1e-12


def temporal(keys, truth, mean, ids, record):
    isolated = np.array([set(r[:8]).isdisjoint(r[8:]) for r in ids])
    assert record['n'] == len(ids) and record['disjoint'] == isolated.sum()
    unit = mean/np.sqrt((mean**2).sum(axis=-1,keepdims=True))
    predictions = dict(keys,Mean=mean,Unit=unit)
    top,err = {},{}
    for k,x in predictions.items():
        p,e,tie = votes(x,truth)
        r = record['arms'][k]
        assert r['strict'] == int((p==1).sum()) and r['ties'] == int(tie.sum())
        assert abs(p.mean()-r['accuracy'])<1e-12 and abs(e.mean()-r['mse'])<1e-12
        assert abs(p[isolated].mean()-r['disjoint'])<1e-12
        top[k],err[k] = p,e
    draws = np.random.default_rng(2731).choice(len(ids)//4,size=(5000,len(ids)//4))
    def check(k, x):
        r = record['intervals'][k]
        assert abs(x.mean()-r['estimate']) < 1e-12
        views = x.reshape(-1,4).mean(axis=1)
        ci = np.percentile(views[draws].mean(axis=1),[2.5,97.5])
        np.testing.assert_allclose(ci,r['ci95'],atol=1e-12,rtol=0)
        return float(ci[0])
    check('vs_copy',top['Future']-top['Raw'])
    check('mse_vs_shift',err['Shift']-err['Future'])
    check('mse_vs_mean',err['Mean']-err['Future'])
    return dict(above_chance=check('accuracy',top['Future'])>.25,
                above_shift=check('vs_shift',top['Future']-top['Shift'])>0,
                above_unit=check('mse_vs_unit',err['Unit']-err['Future'])>0)


def audit(out,f257,f259,f260,f267,f269):
    result,meta = inputs(out,f257,f259,f260,f267,f269)
    pieces = [bytes.fromhex(s) for s in load(f257/'pieces.json')]
    ids = sampling(out,f257,pieces,meta['schedule'])
    with np.load(out/'held.npz') as data:
        report = data['source']
        target = unpack(data['target'],8192)
        mean = data['mean']
        training(out,result['training'],unpack(data['validation_target'],1024),mean)
    with np.load(f269/'Vector.npz') as source:
        raw = dict(natural=source['wire'],text=source['val_wire'],report=report)
        tags = audit269.decoded(source['decoded'],pieces)
    with np.load(f267/'Vector.npz') as source:
        raw['synthetic'] = source['wire']
        labels = audit267.decode(source['decoded'],pieces)
    with np.load(f260/'Vector.npz') as source:
        raw['roles'] = source['wire']
    forecast,episodes = {},{}
    assert set(result['arms']) == {'Raw',*FITS}
    for name,arm in result['arms'].items():
        if name=='Raw':
            wire = raw
        else:
            path = out/(name+'.npz')
            assert result['raw'][name] == digest(path)
            with np.load(path) as f:
                wire = dict(f)
        forecast[name] = unpack(wire['report'],8192)
        center = unpack(wire['text'],2048).mean(axis=0)
        x = unpack(wire['natural'],2560)-center
        episodes[name],scores = audit269.recount(x,arm['natural'],tags)
        if name=='Future':
            natural = dict(geometry=scores['full']['geometry'],joint=scores['full']['positive_joint_gain'])
        y = unpack(wire['synthetic'],1792)-center
        for j,kind in enumerate(('animal','action')):
            audit267.recount(y,j,arm['synthetic'][kind],labels)
        r = unpack(wire['roles'],4216).reshape(-1,4,2,2,256)
        balance = audit261.balances(r,center).mean(axis=0)
        for j,k in enumerate(('all','same_order','opposite_order')):
            assert abs(balance[j]-arm['roles']['centered'][k]['half_credit']) < 1e-12
    for k in ('Raw','Shift'):
        for subset,idx in audit269.SUBSETS.items():
            _,low = audit269.interval(episodes['Future']-episodes[k],idx,
                                      result['paired'][k]['natural'][subset])
            if subset == 'full':
                natural[k.lower()] = low > 0
    time = temporal(forecast,target,mean,ids,result['temporal'])
    assert result['checks'] == dict(temporal=time,natural=natural)
    assert result['decision'] == ('success' if all(time.values()) and all(natural.values()) else 'negative')
    print('F273 CPU recount passed',result['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
