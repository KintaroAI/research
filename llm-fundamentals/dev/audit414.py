"""F414. Recount packed keys, paths to finalists, exact reader choice and probability gains."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit408 import check

eq=np.testing.assert_array_equal


def inspect(packet,src,b):
    assert packet.dtype==np.uint8 and packet.shape==(40958,b*16)
    if b==16:
        eq(packet.view('<f2'),src)
        return
    unit=src.astype('f8')
    unit/=np.sqrt((unit**2).sum(1))[:,None]
    codes=np.floor((unit*np.sqrt(128)/6+.5)*(1<<b)).clip(0,(1<<b)-1)
    # Independent byte reader, most significant code first.
    for shift in range(8//b):
        eq((packet>>(8-b-shift*b))&((1<<b)-1),codes[:,shift::8//b])


def main(out,root):
    r=load(out/'verified.json')
    c=load(out/'setup.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    for k,v in c['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==v
    for k,v in r['raw'].items():assert digest(out/(k+'.npz'))==v
    p=root/'exp_00386/001_confirm'
    s=root/'exp_00408/001_payload'
    for path,name in [(p,'f386'),(s,'f408')]:
        assert digest(path/'verified.json')==c[name]
        for k,v in load(path/'verified.json')['raw'].items():assert digest(path/(k+'.npz'))==v
    a=dict(np.load(out/'reads.npz'))
    w=dict(np.load(out/'index.npz'))
    with np.load(p/'bank.npz') as z:eq(z['bank'],w['banks'])
    with np.load(p/'trace.npz') as z:
        eq(w['layout'],z['layout'])
        eq(a['query'],z['q'])
        for k,u in [('Path','W64-path'),('Leaf','W64-leaf'),('Top','tree')]:
            eq(a['Full'+k],np.vstack(z[u]))
        keys,parents=z['keys'],z['summary']
    with np.load(s/'payload.npz') as z:
        lengths=np.diff(np.r_[z['offset'].astype('i8'),len(z['stream'])])+4
        sizes=[int(lengths[x].sum())+10000 for x in w['banks']]
    with np.load(s/'reads.npz') as z:
        for k in ('reference','present','missing','order','suffix'):eq(a[k],z[k])
        for x,y in [('IDs','candidates'),('Price','Exact'),('Accept','ExactAccept'),('Observed','ExactObserved')]:
            eq(a['Full'+x],z[y])
    policy=load(p/'setup.json')['rules']['Two']
    ix=np.arange(7680)
    good=a['present']
    for tag,b in [('Full',16),('Four',4),('Two',2)]:
        idx=40958*16*b+24576*4
        for j,bank in enumerate(w['banks']):
            inspect(w[tag][j],np.vstack((keys[bank],parents[j])),b)
            assert w[tag][j].nbytes+w['layout'][j].nbytes==idx
            rows=slice(j*3840,(j+1)*3840)
            entries=a[tag+'Top'][rows]
            assert (entries>=0).all() and (entries<24576).all()
            assert (np.diff(np.sort(entries,axis=1),axis=1)>0).all()
            assert (entries[:,:,None]==a[tag+'Leaf'][rows,None,:]).any(2).all()
            eq(bank[entries[:,:2]],a[tag+'IDs'][rows])
        assert r['storage'][tag]==dict(index=idx,payload=sizes,total=[idx+x for x in sizes])
        obs=a[tag+'Observed']
        score=obs.sum(2)
        win=score.argmin(1)
        eq(win,a[tag+'Rank'])
        picked=a[tag+'IDs'][ix,win]
        eq(picked,a[tag+'Winner'])
        gap=a['reference'].sum(1)-obs[ix,win,32:].sum(1)
        feat=np.column_stack([gap,np.ptp(score,axis=1)])
        accept=policy['beta'][0]+((feat-policy['mean'])/policy['sd'])@policy['beta'][1:]>policy['threshold']
        eq(accept,a[tag+'Accept'])
        s=r['methods'][tag]
        correct=picked==a['order']
        hit=(a[tag+'IDs']==a['order'][:,None]).any(1)
        assert not hit[a['missing']].any()
        assert hit.sum()==s['covered'] and correct.sum()==s['correct']
        assert (picked!=a['FullWinner']).sum()==s['changes']
        assert accept.sum()==s['admitted'] and (accept!=a['FullAccept']).sum()==s['gates']
        weight=np.where(accept,.75,.0625)
        delta=(a['suffix']-a[tag+'Price']).sum(1)
        bits=np.logaddexp2(np.log2(1-weight),delta+np.log2(weight))/32
        np.testing.assert_allclose(bits,(a['suffix']-a[tag+'Mix']).mean(1),rtol=0,atol=1e-11)
        for k in ('present','missing'):check(bits[a[k]],s[k])
        if tag=='Full':
            full,best,base=bits[good],hit[good],idx
            continue
        test=r['tests'][tag]
        assert test['reduction']==1-idx/base
        diff=hit[good].astype(int)-best
        keep=bits[good]-.8*full
        check(diff,test['coverage'])
        check(keep,test['margin'])
        ok=10*idx<=3*base and diff.mean()>=-.05 and keep.mean()>=0 and bits[a['missing']].mean()>-.001
        bounded=test['coverage']['ci'][0]>-.05 and test['margin']['ci'][0]>0 and s['missing']['ci'][0]>-.001
        assert test['decision']==('negative' if not ok else 'success' if bounded else 'inconclusive')
    assert r['decision']==r['tests']['Four']['decision']
    print('Recounted index bytes, choices, mixtures and paired decisions',r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
