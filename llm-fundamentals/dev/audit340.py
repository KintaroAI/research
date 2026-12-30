"""F340. Independent CPU replay of both local galleries, pooled retrieval and retention."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load
from audit327 import interval,win,gallery
from audit328 import recount


def main(out,root):
    r=load(out/'scores.json')
    assert r==load(out/'verified.json') and digest(out/'setup.json')==r['setup']
    c=load(out/'setup.json')
    assert all(digest(Path(__file__).with_name(k+'.py'))==v for k,v in c['code'].items())
    panels=dict(f313=dict(np.load(root/'exp_00313/001_filtered/panel.npz')),
                f328=dict(np.load(root/'exp_00328/001_fresh/panel.npz')))
    test=np.memmap(root/'exp_00257/001_corpus/report.bin',dtype='<u2',mode='r')[np.arange(2048)[:,None]*768+np.arange(64)]
    held,rows,hits={},{},{}
    for k in ('Copy','Sibling','Unpaired','Paired','Mixed','Fork','Detach'):
        assert digest(out/(k+'.npz'))==r['raw'][k]
        a=dict(np.load(out/(k+'.npz')))
        view=r['views'][k]
        if k in r['training']:
            log=r['training'][k]
            assert digest(out/(k+'.pt'))==log['weights'] and digest(out/(k+'-updates.npy'))==log['log']
            x=np.load(out/(k+'-updates.npy'))
            assert x.shape==(log['steps'],10) and np.isfinite(x).all()
            np.testing.assert_allclose(x[:,2],x[:,5:9].mean(1)+.5*x[:,9],atol=1e-5)
            np.testing.assert_allclose(x[:,0],x[:,2]+.1*x[:,3]+x[:,4],atol=1e-5)
        else:
            with np.load(root/'exp_00332/001_align'/(k+'.npz')) as z:
                for name in z.files:np.testing.assert_array_equal(a[name],z[name],strict=True)
        np.testing.assert_array_equal(a['ids'],test)
        held[k]=(a['new']==test).all(1).astype('f8')
        for name in ('old','new','donor'):
            interval(a[name]==test,view[name]['token'],'text')
            interval((a[name]==test).all(1),view[name]['exact'],'text')
        pred,other=(a[key].astype('f8').reshape(256,8,4,512) for key in ('pred','other'))
        hits[k]=win(np.einsum('ngpd,nhpd->npgh',pred,other[:,:,[1,0,3,2]]))
        interval(hits[k],view['forecast'],'text')
        rows[k]={}
        for j,d in panels.items():
            z=dict(key=a['key' if j=='f313' else 'key328'],keyvalid=a['keyvalid'],
                   open16=a['open16' if j=='f313' else 'open328'])
            rows[k][j]=gallery(z,'key',view[j],d['ids'],d['pos'])
        vectors=a['key328'][:1536].reshape(2,768,-1).astype(float)-a['keyvalid'].mean(0,dtype=float)
        vectors/=np.linalg.norm(vectors,axis=2,keepdims=True)
        res=recount(vectors@vectors.swapaxes(1,2),panels['f328'])
        np.testing.assert_allclose(res,a['neighborhood'])
        np.testing.assert_allclose(res[0,1].mean(),view['pool']['intact']['precision'])
    for k in ('Fork','Detach'):
        arm=r['arms'][k]
        interval(held[k]-held['Paired'],arm['exact'],'text')
        lower=[interval(hits[k]-hits['Sibling'],arm['sibling'],'text')]
        interval(hits[k]-hits['Mixed'],arm['forecast'],'text')
        point=[held[k].mean()>=.85,(held[k]-held['Paired']).mean()>=-.02,
               hits[k].mean()>hits['Sibling'].mean(),(hits[k]-hits['Mixed']).mean()>=-.02]
        for j in panels:
            a=rows[k][j]
            comp=arm['tests'][j]
            pr=comp['absolute']['paired']
            interval(a['intact']-a['neutral'],pr['neutral'])
            for ctrl in ('Copy','Unpaired'):
                for f in ('intact','joint'):interval(a[f]-rows[ctrl][j][f],pr[ctrl+f])
            diff=a['intact']-rows['Mixed'][j]['intact']
            lower.append(interval(diff,comp['mixed']))
            point.extend((diff.mean()>0,r['views'][k][j]['largest']<=.05))
            for f in ('intact','joint'):
                d=a[f]-rows['Paired'][j][f]
                interval(d,comp[f])
                point.append(d.mean()>=-.02)
        assert arm['decision']==('negative' if not all(point) else 'success' if min(lower)>0 else 'inconclusive')
    assert r['decision']==('negative' if r.get('stopped') else r['arms']['Fork']['decision'])
    print('F340 CPU recount passed.',r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
