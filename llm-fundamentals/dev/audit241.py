"""F241 CPU recount from predictions, previous verified controls and setup hashes."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import audit228


def score(y):
    return (y[:,0,0]>y[:,0,1]) & (y[:,1,1]>y[:,1,0])


def bounds(x,draws,avg,ci):
    assert abs(avg-x.mean())<1e-10
    np.testing.assert_allclose(ci,np.quantile(x[draws].mean(1),(.025,.975)),rtol=0,atol=1e-10)


def paired(x,y,draws,r):
    a,b = (set(np.flatnonzero(score(arr))) for arr in (x,y))
    assert r['won']==len(a-b) and r['lost']==len(b-a) and r['shared']==len(a&b)
    delta = np.array([int(i in a)-int(i in b) for i in range(len(x))])
    bounds(delta,draws,r['gain'],r['ci'])
    bounds((y-x).trace(axis1=1,axis2=2)/2,draws,r['cost'],r['cost_ci'])


def costs(data):
    assert set(data)=={'Base','Key4','Key16','Shift4','Full'}
    for name,k in (('Base',0),('Key4',4),('Shift4',4),('Key16',16),('Full',0)):
        row,base = data[name],data['Base']
        assert row['queries']==base['queries'] and row['heads']==4*row['queries']
        assert 256*4*3<=base['queries']<=256*4*4
        assert row['live']<=row['dots']<=row['padded']
        if name=='Full':
            assert row['dots']==row['live'] and row['splits']==0
        else:
            assert row['live']==base['live']+row['splits']
            assert row['dots']==base['live']+2*row['splits']
            assert row['padded']==base['padded']+row['heads']*12*k
    for field in ('live','padded','dots','splits'):
        assert data['Key4'][field]==data['Shift4'][field]


def recount(records,summary,controls,prior,pages):
    tests = {}
    for p in ('shift','scatter'):
        for step in ('0','5000'):
            costs({a:r[p]['cost'] for a,r in records[step].items()})
        for g,sl in [('medium',slice(128)),('far',slice(128,256))]:
            key = p+'-'+g
            reference = summary['cells'][key]
            rng = np.random.default_rng(241)
            if p=='scatter':
                source = pages[sl]
                assert sorted(source)==sorted(list(range(16,48))*4)
                order=np.array(sorted(range(128),key=source.__getitem__))
                draws = order[rng.integers(4,size=(5000,128))+np.arange(128)//4*4]
            else:
                draws = rng.choice(128,(5000,128),replace=True)
            dense = [int(score(np.asarray(controls[k]['Dense'][p]['scores'])[sl]).sum())
                     for k in ('0','5000')]
            assert min(dense)>=80 and reference['dense']==dense
            shifts = []
            for k in ('0','5000'):
                rows = records[k]
                point = reference['points'][k]
                raw = {a:np.asarray(row[p]['scores'])[sl] for a,row in rows.items()}
                for a,y in raw.items():
                    assert y.shape==(128,2,2)
                    audit228.recount(y,rows[a][p][g])
                for name,baseline in [('Base','Recent'),('Full','FullLast')]:
                    other = np.asarray(prior[k][baseline][p]['scores'])[sl]
                    assert np.max(abs(raw[name]-other))<=.001
                    np.testing.assert_array_equal(score(raw[name]),score(other))
                vs = point['vs']
                for test in ('Key4-Base','Shift4-Base','Key16-Base','Full-Base',
                             'Key4-Shift4','Key4-Key16','Key4-Full'):
                    x,y = test.split('-')
                    paired(raw[x],raw[y],draws,vs[test])
                shifts.append(score(raw['Key4']).astype(int)-score(raw['Base']))
                exact = rows['Key4'][p][g]
                qualified = exact['both']/max(dense)>=.8 and exact['median']>0
                assert qualified==point['dense_ok']
            tests[key] = qualified
            if g=='medium':
                tests[key+'-safe'] = bool(shifts[1].sum()>=-6)
            if key=='scatter-far':
                for a in ('Base','Shift4'):
                    v = vs['Key4-'+a]
                    tests['gain-'+a] = (v['won']-v['lost']>=7 and v['ci'][0]>0 and
                        rows['Key4'][p][g]['correct_bits']<rows[a][p][g]['correct_bits'])
            bounds(shifts[1]-shifts[0],draws,reference['change'],reference['ci'])
    assert tests==summary['tests'] and all(tests.values())==summary['passed']
    return all(tests.values())


def check(out,dense,adaptive):
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    def read(path):
        return json.loads(path.read_bytes())
    saved = read(out/'verified.json')
    meta = read(out/'setup.json')
    assert digest(out/'verified.json')==digest(out/'scores.json')
    assert saved['setup']==digest(out/'setup.json')
    assert digest(dense/'verified.json')==meta['references'][4]
    assert digest(adaptive/'verified.json')==meta['references'][6]
    controls = read(dense/'verified.json')['results']
    prior = read(adaptive/'verified.json')['results']
    passed = [recount(saved['results'][s],saved['starts'][s],controls[s],prior[s],meta['pages'])
              for s in ('1461','1462')]
    assert saved['decision']==('success' if all(passed) else 'negative')
    print('F241 independent recount passed',saved['decision'])


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
