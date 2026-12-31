"""Recount F456 storage, target alignment and forecast metrics without a GPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest


def audit(out,corpus):
    report = load(out/'verified.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    assert report['raw']==digest(out/'outputs.npz')
    text = np.memmap(corpus/'report.bin',mode='r',dtype='<u2')[:8*65537].reshape(8,-1)
    archive = dict(np.load(out/'outputs.npz'))
    for kind in ['Dense','Learned']:
        passed = []
        for n in [1024,4096,16384,65536]:
            key = f'{kind}_{n}_'
            row = report[kind][str(n)]
            raw = {k[len(key):]:v for k,v in archive.items() if k.startswith(key)}
            assert all(np.isfinite(v).all() for v in raw.values())
            np.testing.assert_array_equal(raw['target'][:,0],text[:,n-255:n+1])
            top = raw['top']
            np.testing.assert_array_equal(raw['yes'],top[:,0]==top[:,1])
            diff = raw['loss'][:,1]-raw['loss'][:,0]
            assert diff.shape==(8,1,256)
            assert raw['kl'].min()>-1.e-9
            for i,(p,q) in enumerate(raw['worst']):
                j = int(raw['kl'][i].argmax())
                assert len(p)==len(q)==10000
                np.testing.assert_allclose([np.exp2(p).sum(),np.exp2(q).sum()],[1.,1.])
                np.testing.assert_allclose(np.dot(np.exp2(p),p-q),raw['kl'][i,0,j],atol=1.e-12)
                np.testing.assert_array_equal(top[i,:,0,j],[p.argmax(),q.argmax()])
                actual = raw['target'][i,0,j]
                np.testing.assert_allclose(raw['loss'][i,:,0,j],[-p[actual],-q[actual]])
            vals = dict(kl=raw['kl'].mean(),agreement=raw['yes'].mean(),mean=diff.mean(),
                        tail=np.percentile(abs(diff),99),peak=abs(diff).max(),highest_kl=raw['kl'].max(),
                        full=raw['loss'][:,0].mean(),stream=raw['loss'][:,1].mean())
            for k,v in vals.items():
                np.testing.assert_allclose(row[k],v,atol=1.e-12,rtol=0)
            levels = 1
            while kind=='Learned' and 64*8**(levels-1)<n:
                levels += 1
            writes = [[x//8**i for i in range(levels)] for x in (n,n-256)]
            capacity = [-(-n//8**i) for i in range(levels)]
            size = 256*4*sum(capacity)*(6 if kind=='Learned' else 4)
            assert row['cache']==dict(bytes=size,levels=levels,capacity=capacity,
                                      writes=writes[0],initial=writes[1])
            pass_row = (vals['kl']<=.01 and vals['agreement']>=.97 and
                        abs(vals['mean'])<=.01 and vals['tail']<=.5)
            assert pass_row==row['passed']
            passed.append(pass_row)
        assert report[kind]['decision']==('success' if all(passed) else 'negative')
    print('CPU verified storage, carries, all metrics and worst full distributions.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:3]))
