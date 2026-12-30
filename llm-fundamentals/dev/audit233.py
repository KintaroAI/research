"""F233. Check the coverage map, restored layers, paired arithmetic and decision on CPU."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import audit223
import audit228


def check_groups(rows):
    """Locate each source byte via the F223 token membership map."""
    assert len(rows)==256
    expected = []
    for i,r in enumerate(rows):
        start = r['first']
        stop = r['target']-r['gap']
        assert r['last']==stop-1 and stop-start in (3,4) and r['page']==start//128
        remote = ((r['target']-1)//128-4)*128
        if i<128:
            assert 256<=r['gap']<=511 and start>=remote and r['band']=='medium'
            location,covered = 'local',True
        else:
            assert r['gap']>=640 and stop<=remote
            assert int(r['band'])==max(g for g in (640,768,1024) if g<=r['gap'])
            labels = audit223.labels(remote,'Fold128')
            members = labels[start:stop]
            sizes = np.bincount(labels)
            singleton = members>=len(sizes)-128
            assert np.all(sizes[members[singleton]]==1)
            location = 'singleton' if singleton[-1] else 'older'
            covered = bool(singleton.all())
        assert (r['where'],r['whole'])==(location,covered)
        expected.append(covered)
    assert sum(expected[:128])==128 and sum(expected[128:])==28


def hit(x):
    x = np.asarray(x)
    return (x[:,0,0]>x[:,0,1]) & (x[:,1,1]>x[:,1,0])


def check_pairs(rows,new,ref,dense,info):
    a,b = (set(np.flatnonzero(hit(x))) for x in (new,ref))
    restored = a & (set(np.flatnonzero(hit(dense)))-b)
    assert info['shared']==len(a & b) and info['lost']==len(b-a) and info['won']==len(a-b)
    assert info['recovered']==len(restored) and info['delta']==len(a)-len(b)
    order = sorted(range(128),key=lambda i:rows[i]['first']//128)
    assert [rows[i]['page'] for i in order]==sorted(list(range(16,48))*4)
    sample = np.random.default_rng(228).integers(0,4,(5000,128))
    sample = np.array(order)[sample+np.arange(128)//4*4]
    changes = hit(new).astype(int)-hit(ref)
    costs = (ref-new).trace(axis1=1,axis2=2)/2
    for values,field,ci in ((changes,'gain','ci'),(costs,'bit_change','bit_ci')):
        assert abs(values.mean()-info[field])<1e-10
        np.testing.assert_allclose(np.quantile(values[sample].mean(1),(.025,.975)),
                                   info[ci],atol=1e-10,rtol=0)


def check_start(rows,records,analysis):
    assert set(records)==set(analysis['arms'])=={'DDDD','FFFF','FFFD','DDDF','DFFF','FDFF','FFDF'}
    dense,ref = [np.asarray(records[a]['scores']) for a in ('DDDD','FFFF')]
    loss = hit(dense)&~hit(ref)
    deficit = int(hit(dense)[128:].sum()-hit(ref)[128:].sum())
    assert analysis['lost']==loss[128:].sum() and analysis['deficit']==deficit>0
    ordinary = [audit223.recount(8192,w,'Fold128')['slots'] for w in (1,4)]
    costs = [ordinary[0]]*3+[ordinary[1]]
    baseline = np.asarray(records['FFFF']['text']['windows'])
    ideal = np.asarray(records['DDDD']['text']['windows'])
    sample = np.random.default_rng(233).choice(32,size=(5000,32),replace=True)
    weights = np.array([np.bincount(row,minlength=32) for row in sample])/32
    for arm,result in records.items():
        assert result['slots']==sum((8192*8193//2 if d=='D' else f) for d,f in zip(arm,costs))
        info = analysis['arms'][arm]
        raw = np.asarray(result['scores'])
        assert raw.shape==(256,2,2)
        for name,part in (('medium',slice(128)),('far',slice(128,None))):
            audit228.recount(raw[part],result[name])
            check_pairs(rows[part],raw[part],ref[part],dense[part],info[name])
        wins = hit(raw)
        assert abs(info['net']-(int(wins[128:].sum())-int(hit(ref)[128:].sum()))/deficit)<1e-10
        assert set(info['groups'])=={'singleton','older','640','768','1024'}
        for group,cell in info['groups'].items():
            m = [i for i,row in enumerate(rows) if group in (row['where'],row['band'])]
            assert cell==dict(n=len(m),wins=wins[m].sum(),recovered=(wins & loss)[m].sum())
        current = np.array(result['text']['windows'])
        assert current.shape==(32,) and np.isfinite(current).all()
        assert abs(current.mean()-result['text']['bpb'])<1e-10
        assert abs(info['text_change']-current.mean()+baseline.mean())<1e-10
        assert abs(info['over_dense']-current.mean()+ideal.mean())<1e-10
        np.testing.assert_allclose(info['text_ci'],np.quantile(weights@(current-baseline),(.025,.975)),
                                   atol=1e-10,rtol=0)
    late,early = [hit(records[a]['scores']) for a in ('FFFD','DDDF')]
    threshold = hit(ref)[128:].sum()+.8*deficit
    ok = (late[128:].sum()>=threshold>early[128:].sum() and
          late[:128].mean()>hit(ref)[:128].mean()-.05)
    assert bool(ok)==analysis['passed']
    return ok


def check(path):
    def read(k):
        return json.loads((path/(k+'.json')).read_bytes())
    def sha(k):
        return sha256((path/(k+'.json')).read_bytes()).hexdigest()
    setup,final = read('setup'),read('verified')
    assert sha('scores')==sha('verified') and sha('setup')==final['setup']
    rows = setup['groups']
    check_groups(rows)
    starts = []
    for s in ('1461','1462'):
        data = final['results'][s]
        for a in ('DDDD','FFFF'):
            assert data[a]==setup['controls'][s][a]
        starts.append(check_start(rows,data,final['analysis'][s]))
    assert final['decision']==('success' if all(starts) else 'negative')
    print('F233 independent recount passed',final['decision'])


if __name__=='__main__':
    check(Path(sys.argv[1]))
