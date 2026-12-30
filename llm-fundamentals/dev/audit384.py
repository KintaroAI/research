"""F384. Rebuild inputs, reader path scores, calibration and paired decision."""
from itertools import permutations
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit359 import verify_interval

PATHS=np.array(list(permutations(range(4))))
PAIR=['Contiguous','Gap']


def check_data(t,w,name):
    perm=t['perm']
    np.testing.assert_array_equal(np.sort(perm,axis=1),np.tile(np.arange(4),(len(perm),1)))
    rows=t.get('rows',np.arange(len(w)))
    if name=='Sentence':
        use=t['pos']
        assert (np.diff(use,axis=1)>=16).all()
    else:
        gap={'Contiguous':0,'Gap':16,'Gap8':8,'Gap32':32}[name]
        use=32+(16+gap)*np.tile(np.arange(4),(len(rows),1))
    pos=np.take_along_axis(use,perm,axis=1)
    ids=w[rows[:,None,None],pos[:,:,None]+np.arange(16)]
    np.testing.assert_array_equal(ids,t['ids'])
    a,b=t['local'],t['link']
    out=t['project'].astype('f8')
    for j,path in enumerate(PATHS):
        edges=np.array([t['raw'][:,i,h] for i,h in zip(path,path[1:])])
        np.testing.assert_array_equal(np.sort(edges,axis=0).sum(0),a[:,j])
        y=sum(out[:,i,h] for h,i in enumerate(path))
        for i,h in zip(path,path[1:]):
            y+=(out[:,i,4:68]*out[:,h,68:]).sum(1)/8
        np.testing.assert_allclose(y,b[:,j],rtol=1.e-12,atol=1.e-11)


def center(x):
    return x-x.mean(1)[:,None]


def calibration(rows,p):
    x,y,order=[np.vstack([rows['pilot'+j][k] for j in PAIR]) for k in ('local','link','perm')]
    maximum=x.max(1)
    best=(len(x)//2,np.nextafter(maximum.max(),np.inf))
    for h in sorted(set(maximum)):
        n=int((maximum[:512]>=h).sum()+(maximum[512:]<h).sum())
        if n>best[0] or (n==best[0] and h<best[1]):best=n,h
    assert best==(p['accuracy']*1024,p['threshold'])
    for k,z in zip(('local','link'),(x,y)):
        np.testing.assert_allclose(np.sqrt(z.var(axis=1).mean()),p[k],atol=1.e-13)
    correct=[]
    for j in range(21):
        table=center(x)*(j/20)/p['local']+center(y)*((20-j)/20)/p['link']
        pos=np.take_along_axis(order,PATHS[table.argmax(1)],axis=1)
        correct.append((pos==np.arange(4)).all(1).mean())
    np.testing.assert_array_equal(correct,p['exact'])
    assert abs(np.argmax(correct)/20-p['weight'])<1.e-14


def main(out,root):
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    cfg=load(out/'setup.json')
    with np.load(root/'exp_00348/001_gap/panel.npz') as z:pilot=z['windows'][z['arrival'].ravel()[:512]]
    with np.load(root/'exp_00376/001_width/panel.npz') as z:report=z['active'][256:,:224]
    assert len(np.unique(np.vstack([pilot,report]),axis=0))==4352
    rows={}
    for name,h in r['raw'].items():
        f=out/(name+'.npz')
        assert digest(f)==h
        with np.load(f) as z:rows[name]=dict(z)
        check_data(rows[name],pilot if name.startswith('pilot') else report,name.removeprefix('pilot'))
    p=r['calibration']
    assert p==cfg['calibration']
    calibration(rows,p)
    threshold=p['threshold']
    masks={k:rows[k]['local'].max(1)>=threshold for k in r['rates']}
    both=np.concatenate([masks[k] for k in PAIR])
    index=np.random.default_rng(3841).permutation(len(both))
    switch=both.copy()
    switch[index[1:]]=both[index[:-1]]
    switch[index[0]]=both[index[-1]]
    random=dict(zip(PAIR,np.split(switch,2),strict=True))
    acc=(masks['Contiguous'].sum()+(~masks['Gap']).sum())/len(both)
    assert acc==r['accuracy']
    hit={}
    for name,s in r['rates'].items():
        d=rows[name]
        assert masks[name].mean()==r['usage'][name]
        a,b=d['local'],d['link']
        x,y=a.argmax(1),b.argmax(1)
        def combined(t):
            return (center(a)*(t/p['local'])+center(b)*((1-t)/p['link'])).argmax(1)
        orders=dict(Split=x,Link=y,Half=combined(.5),Blend=combined(p['weight']))
        for k,v in [('Reversed',~masks[name]),('Switch',masks[name]),('Rotated',np.roll(masks[name],1))]:
            orders[k]=np.where(v,x,y)
        if name in PAIR:
            orders.update(Flag=x if name=='Contiguous' else y,Shuffled=np.where(random[name],x,y))
        assert set(s)==set(orders)
        h=hit[name]={}
        for key,ix in orders.items():
            z=np.take_along_axis(d['perm'].astype('i8'),PATHS[ix],axis=1)
            correct=h[key]=(z==np.arange(4)).all(1)
            above=np.array([z[:,i]<z[:,j] for i in range(4) for j in range(i+1,4)])
            score=dict(exact=correct.mean(),edges=(np.diff(z,axis=1)==1).mean(),
                       precedence=above.mean(),first=(z[:,0]==0).mean(),last=(z[:,3]==3).mean())
            for k,v in score.items():assert abs(s[key][k]-v)<1.e-12
        h['Either']=h['Split']|h['Link']
        assert h['Either'].mean()==r['either'][name]
    avg={j:(hit['Gap'][j].astype(float)+hit['Contiguous'][j])*.5 for j in hit['Gap']}
    for j,u in avg.items():
        assert u.mean()==r['averages'][j]
        if j!='Switch':verify_interval(avg['Switch']-u,r['effects'][j])
    ok=acc>=.80
    for k,floor,loss in zip(PAIR,[.50,.15],[.03,.02]):
        delta=hit[k]['Switch'].astype(float)-hit[k]['Flag']
        verify_interval(delta,r['gaps'][k])
        ok=ok and hit[k]['Switch'].mean()>=floor and delta.mean()>=-loss
    rivals=['Split','Link','Shuffled']
    ok=ok and all((avg['Switch']-avg[j]).mean()>=.02 for j in rivals)
    low=all(r['effects'][j]['ci95'][0]>0 for j in rivals)
    assert r['decision']==('negative' if not ok else 'success' if low else 'inconclusive')
    print('F384 CPU calibration, layouts, paths, effects and decision reproduced',r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
