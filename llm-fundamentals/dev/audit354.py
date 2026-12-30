"""F354. Count both directions, all four safeguards and the optimizer log on CPU."""
from pathlib import Path
import sys
import hashlib
import numpy as np
from audit257 import digest,load
from audit327 import interval,gallery,win as recover


def main(out,root):
    c=load(out/'setup.json')
    r=load(out/'scores.json')
    assert r==load(out/'verified.json') and digest(out/'setup.json')==r['setup']
    assert all(digest(Path(__file__).with_name(k+'.py'))==v for k,v in c['code'].items())
    bits=np.random.default_rng(3451).integers(2,size=(8192,32),dtype='i8')
    assert hashlib.sha256(bits.tobytes()).hexdigest()==c['coins']
    corp=root/'exp_00257/001_corpus'
    ids=np.fromfile(corp/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    pieces=[bytes.fromhex(v) for v in load(corp/'pieces.json')]
    keep=np.array([b'\n\n' not in b''.join(pieces[j] for j in row) for row in ids])
    assert keep.sum()==1348
    panels=dict(f313=dict(np.load(root/'exp_00313/001_filtered/panel.npz')),
                f328=dict(np.load(root/'exp_00328/001_fresh/panel.npz')))
    draws=np.random.default_rng(3441).integers(256,size=(5000,256),dtype='i4')
    count=keep.reshape(-1,8).sum(1)[draws].sum(1)
    def verify(x,ref):
        means=x.mean(1)*keep
        boots=means.reshape(-1,8).sum(1)[draws].sum(1)/count
        np.testing.assert_allclose(ref['ci95'],np.percentile(boots,[2.5,97.5]),rtol=0,atol=1e-12)
        assert abs(means.sum()/keep.sum()-ref['estimate'])<1e-12
        return min(ref['ci95'])
    all_scores,rel,held,rows,hits={},{},{},{},{}
    prior=root/'exp_00345/001_twoside'
    assert digest(prior/'verified.json')==c['f345'] and c['extra']==328704
    for k,sha in r['raw'].items():
        assert digest(out/(k+'.npz'))==sha
        current=original=np.load(out/(k+'.npz'))
        np.testing.assert_array_equal(keep,current['keep'])
        np.testing.assert_array_equal(ids,original['ids'])
        p,f,y=(v.astype('f8').reshape(2048,4,512) for v in
               (original['pred'],current['reverse'],original['other']))
        same=np.arange(2048)
        nextrow=(same//8)*8+(same+1)%8
        def win(vec,i,j,l,rows=same):
            def sim(row,col):return np.einsum('ij,ij->i',vec[:,i],y[row,col])
            diff=sim(same,j)-sim(rows,l)
            return np.where(abs(diff)<=1e-9,.5,(diff>0).astype(float))
        def pair(x,z):return np.stack((x,z),1)
        a=pair(win(p,1,0,2),win(p,2,3,1))
        b=pair(win(f,1,2,0),win(f,2,1,3))
        scores=dict(original=a,reversed=b,balanced=(a+b)*.5,both=a*b,
                    left=pair(a[:,0],b[:,1]),right=pair(a[:,1],b[:,0]),
                    fixed=pair(win(y,1,0,2),win(y,2,3,1)),flips=np.abs(a+b-1)==1,
                    ties=np.stack((a==.5,b==.5)).mean(0),
                    other=pair(win(p,1,0,0,nextrow),win(p,2,3,3,nextrow)),
                    near=pair(win(p,0,1,3),win(p,3,2,0)))
        x=p-f
        eligible=np.flatnonzero(keep)
        other=np.arange(len(keep))
        other[eligible]=np.roll(eligible,-1)
        mean=(x[eligible].sum(axis=0)-x)/(len(eligible)-1)
        for tag,vec in [('relative',x),('mean',mean),('displaced',x[other])]:
            scores[tag]=pair(win(vec,1,0,2),win(vec,2,3,1))
        ref=r['assignment'][k]
        for name,values in scores.items():verify(values,ref['scores'][name])
        u=rel[k]=scores['relative']
        for j in range(2):verify(u[:,j:j+1],ref['position'][j])
        same=(a+b==1)&(a!=.5)&keep[:,None]
        assert ref['held']==dict(n=int(same.sum()),correct=u[same].sum())
        all_scores[k]=scores
        a=original
        view=r['views'][k]
        if k in r['training']:
            log=r['training'][k]
            assert digest(out/(k+'.pt'))==log['weights'] and digest(out/(k+'-updates.npy'))==log['log']
            x=np.load(out/(k+'-updates.npy'))
            assert x.shape==(log['steps'],11) and np.isfinite(x).all()
            np.testing.assert_allclose(x[:,2],x[:,5:9].mean(1)+.5*x[:,9],atol=1e-5)
            np.testing.assert_allclose(x[:,0],x[:,2]+.1*x[:,3]+x[:,4]+x[:,10],atol=1e-5)
        else:
            assert view==load(prior/'verified.json')['views'][k]
        held[k]=(a['new']==ids).all(1).astype('f8')
        for name in ('old','new','donor'):
            interval(a[name]==ids,view[name]['token'],'text')
            interval((a[name]==ids).all(1),view[name]['exact'],'text')
        pred,other=(a[key].astype('f8').reshape(256,8,4,512) for key in ('pred','other'))
        hits[k]=recover(np.einsum('ngpd,nhpd->npgh',pred,other[:,:,[1,0,3,2]]))
        interval(hits[k],view['forecast'],'text')
        rows[k]={}
        for j,d in panels.items():
            z=dict(key=a['key' if j=='f313' else 'key328'],keyvalid=a['keyvalid'],
                   open16=a['open16' if j=='f313' else 'open328'])
            rows[k][j]=gallery(z,'key',view[j],d['ids'],d['pos'])
    for k,control in [('Split','Noise'),('Ordered','Coin')]:
        info=r['tests'][k]
        values={j:all_scores[k][j] for j in ('balanced','mean','displaced')}
        values[control]=rel[control]
        gaps=info['gaps']
        low=min(verify(rel[k]-v,gaps[j]) for j,v in values.items())
        ok=rel[k][keep].mean()>=.6 and rel[k][keep].mean(0).min()>=.55
        ok=ok and all(g['estimate']>0 for g in gaps.values()) and not (k=='Split' and r.get('stopped'))
        assert info['decision']==('negative' if not ok else 'success' if low>0 else 'inconclusive')
    assert r['decision']==r['tests']['Ordered']['decision']
    stopped=r.get('stopped')
    direction=r['assignment']['Split']['scores']
    report=r
    r=r['independent']
    assert set(r['gaps'])=={'Ordered','Noise','Sibling','Mixed'}
    for k,g in r['gaps'].items():verify(all_scores['Split']['balanced']-all_scores[k]['balanced'],g)
    for j in panels:interval(rows['Split'][j]['intact']-rows['Ordered'][j]['intact'],r['change'][j])
    interval(held['Split']-held['Ordered'],r['change']['exact'],'text')
    interval(hits['Split']-hits['Ordered'],r['change']['forecast'],'text')
    v=direction
    point=v['balanced']['estimate']>=.60 and v['both']['estimate']>.2 and all(
        v[key]['estimate']>.5 for key in ('left','right','original','reversed'))
    assert r['direction']==(point and all(g['estimate']>0 for g in r['gaps'].values()))
    assert r['retention']==(held['Split'].mean()>=.85 and all(
              g['estimate']>=-.05-1e-12 for g in r['change'].values()))
    assert r['bounds']==all(g['ci95'][0]>0 for g in r['gaps'].values())
    ok=r['direction'] and r['retention'] and not stopped
    assert r['decision']==('negative' if not ok else 'success' if r['bounds'] else 'inconclusive')
    print('F354 CPU checks passed',report['decision'],r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
