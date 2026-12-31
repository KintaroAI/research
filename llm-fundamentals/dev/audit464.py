"""Reconstruct all differences and decisions in F464 without a GPU."""
import sys
from pathlib import Path
import numpy as np
from audit257 import load,digest


def audit(out,base):
    report = load(out/'verified.json')
    assert report==load(out/'scores.json') and digest(out/'setup.json')==report['setup']
    assert load(out/'setup.json')['f456']==digest(base/'verified.json')
    old = np.load(base/'outputs.npz')
    assert report['raw']==digest(out/'outputs.npz')
    saved = np.load(out/'outputs.npz')
    for n in (1024,4096,16384,65536):
        a = report['table'][str(n)]
        d = {k.split('_',1)[1]:saved[k] for k in saved if k.startswith(str(n)+'_')}
        for k in ('top','loss'):
            np.testing.assert_array_equal(d[k][:,0],old[f'Learned_{n}_{k}'][:,1])
        np.testing.assert_array_equal(d['target'],old[f'Learned_{n}_target'])
        votes = d['top'][:,0]==d['top'][:,1]
        np.testing.assert_array_equal(votes,d['yes'])
        delta = (d['loss'][:,1]-d['loss'][:,0]).reshape(8,256)
        kl = d['kl'].reshape(8,256)
        for j,(p,q) in enumerate(d['worst']):
            i = int(kl[j].argmax())
            np.testing.assert_allclose([np.exp2(p).sum(),np.exp2(q).sum()],[1.,1.])
            np.testing.assert_allclose(kl[j,i],np.dot(2**p,p-q),atol=1.e-12)
            token = d['target'][j,0,i]
            np.testing.assert_allclose(d['loss'][j,:,0,i],[-p[token],-q[token]])
        match = np.all(d['paths'][:,0]==d['paths'][:,1],axis=-1)
        same = match.reshape(8,256,-1).all(2)
        assert a['path']==int((~match.all(-1)).sum())
        assert a['levels']==[int((~m).sum()) for m in np.moveaxis(match,-1,0)]
        for key,subset in [('changed',~same),('same',same)]:
            assert a[key]['count']==subset.sum()
            assert a[key]['wrong']==(~votes.reshape(8,256)[subset]).sum()
            if subset.any():
                np.testing.assert_allclose(a[key]['kl'],kl[subset].mean(),atol=1.e-12)
        counts = [n]
        while counts[-1]>64:
            counts.append((counts[-1]+7)//8)
        assert a['cache']==dict(bytes=4096*sum(counts),writes=counts,capacity=counts,levels=len(counts))
        vals = dict(kl=kl.mean(),agreement=votes.mean(),ratio=sum(counts)/n,tail=np.percentile(abs(delta),99),
                    mean=delta.mean(),worst=kl.max(),peak=abs(delta).max(),high=(abs(delta)>1.).sum())
        for key,v in vals.items():
            np.testing.assert_allclose(v,a[key],atol=1.e-12)
        assert a['routing']==(same.mean()>=.9)
        assert a['passed']==(vals['kl']<=.01 and vals['agreement']>=.97 and abs(vals['mean'])<=.01
                             and vals['tail']<=.5 and vals['ratio']<=1.15)
    for name,key in [('decision','passed'),('routing','routing')]:
        assert (report[name]=='success')==all(row[key] for row in report['table'].values())
    print('CPU recovered F456 anchors, routing differences, losses, bytes and decision.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
