"""F366. Independently recount forecast, recovery and sequence behavior."""
from audit359 import solve,verify_interval
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit327 import interval,gallery,win as recover


def main(out,root):
    c=load(out/'setup.json')
    r=load(out/'scores.json')
    assert r==load(out/'verified.json') and digest(out/'setup.json')==r['setup']
    assert all(digest(Path(__file__).with_name(k+'.py'))==v for k,v in c['code'].items())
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
    prior=root/'exp_00354/001_relative'
    assert digest(root/'exp_00359/001_ordering/verified.json')==c['f359']
    for name,sha in r['raw'].items():assert digest(out/(name+'.npz'))==sha
    for k,view in r['reads'].items():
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
        for name,v in scores.items():verify(v,r['directions'][k][name])
        a=original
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
    a=np.load(root/'exp_00348/001_gap/panel.npz')
    windows=a['windows'][a['arrival'][128:].ravel()]
    correct={}
    for arm in r['reads']:
        with np.load(out/(arm+'-order.npz')) as table:
            for key in table.files:
                panel,target,method=key.split('-')
                q=np.load(out/(panel+'.npz'))
                ranks=q['perm']
                if panel in ('Contiguous','Gap','Sentence'):
                    src=np.load(root/'exp_00359/001_ordering'/(panel+'.npz'))
                    np.testing.assert_array_equal(q['ids'],src['ids'])
                    np.testing.assert_array_equal(ranks,src['perm'])
                else:
                    gap=int(panel[3:])
                    positions=32+(16+gap)*ranks.astype('i8')
                    x=windows[np.arange(8192)[:,None,None],positions[:,:,None]+np.arange(16)]
                    np.testing.assert_array_equal(x,q['ids'])
                rates,passed=solve(table[key],ranks)
                expected=r['views'][panel][target][method]
                assert passed.sum()==expected['count']
                for j,n in rates.items():assert abs(n-expected['rates'][j])<1e-12
                if key=='Gap-Student-'+arm:correct[arm]=passed.astype('f8')
    for k,rule in r['rules'].items():
        for j in ('Near','Split'):verify_interval(correct[k]-correct[j],rule['gaps'][j])
        x=r['views']['Gap']['Student'][k]['rates']
        passed=x['exact']>=.10 and x['edges']>=.30 and rule['gaps']['Near']['mean']>=.03-1e-12
        passed=passed and rule['gaps']['Split']['mean']>0
        kept=r['views']['Contiguous']['Student'][k]['rates']['exact']>=.45 and held[k].mean()>=.85
        assert rule['separated']==passed and rule['retained']==kept
        bounds=all(d['ci95'][0]>0 for d in rule['gaps'].values())
        assert rule['decision']==('negative' if not passed or not kept else 'success' if bounds else 'inconclusive')
    assert r['stopped']==any(t['steps']<8192 for t in r['training'].values())
    assert r['decision']==('negative' if r['stopped'] else r['rules']['Blend']['decision'])
    print('F366 reversed requests, searches, checkpoints and five order panels checked',r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
