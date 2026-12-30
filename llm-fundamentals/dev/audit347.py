"""F347. Recalculate every admission, reference vote and paired ratio independently."""
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np
from audit257 import digest,load
from audit339 import unpack,votes
from audit341 import split,SIZES

OFF=[0,43,85,128,171,213]
METHODS=['Plain','Three','First','One','Gap','Grouped']
EQ=np.testing.assert_array_equal
CLOSE=np.testing.assert_allclose


def descend(z,layers,method,q):
    stops=np.cumsum(SIZES)
    levels=np.array([14,13,12,11,10,9,8,7,7])
    starts=stops-SIZES
    beam=np.empty((768,0),int)
    occupancy=np.zeros((768,6,11),int)
    spent=0
    extra=[]
    for h in range(14,0,-1):
        stride=3<<(h-1)
        entering=np.tile(starts[levels==h],(768,1))
        positions=np.column_stack((beam,entering))
        pos=np.stack((positions,positions+stride),axis=-1).reshape(768,-1)
        ids=pos//stride
        count=ids.shape[1]
        EQ(z[method+'_visits'][:,spent:spent+count],ids+(32768>>(h-1)))
        spent+=count
        raw=np.zeros_like(ids,dtype=float)
        for i in range(0,768,32):
            sl=slice(i,i+32)
            raw[sl]=np.einsum('ij,ikj->ik',q[sl],layers[h-1][ids[sl]])
        age=np.digitize(pos,stops)
        active=(age>=3)&(levels[age]-h<3)
        bonus=np.zeros_like(raw)
        if method=='Gap':
            sibling=raw.reshape(768,-1,2)[:,:,::-1].reshape(raw.shape)
            bonus=np.where(active&(raw>sibling),raw-sibling,0)
            adjusted=raw+bonus
            extra.append(int(np.count_nonzero(bonus)))
        else:
            if method=='One':
                active&=levels[age]==h
            if method!='Plain' and active.any():
                for j in np.unique(age[active]):
                    mask=age==j
                    assert mask.any(1).all()
                    target=(mask if method=='First' else np.where(mask,raw,-5.)).argmax(1)
                    bonus[np.arange(768),target]=5.
            naive=(-raw).argsort(axis=1,kind='stable')[:,16:]
            extra.append(int(np.count_nonzero(np.take_along_axis(bonus,naive,axis=1))))
            adjusted=raw
        # Hoist the protected nodes, then restore ordinary score and tie order.
        selected=(-(raw+bonus)).argsort(axis=1,kind='stable')[:,:16]
        chosen=np.zeros_like(raw,bool)
        np.put_along_axis(chosen,selected,True,axis=1)
        order=np.where(chosen,-adjusted,np.inf).argsort(axis=1,kind='stable')[:,:16]
        beam=np.take_along_axis(pos,order,axis=1)
        survived=np.digitize(beam,stops)
        for j in range(3,9):
            if h<=levels[j]:
                occupancy[:,j-3,levels[j]-h]=(survived==j).sum(1)
    found=z['slots'][beam//3].reshape(768,48)
    EQ(z[method+'_leaves'],found)
    EQ(z[method+'_counts'],occupancy)
    EQ(z[method+'_changes'],extra)
    assert spent==382 and (np.diff(np.sort(found,axis=1),axis=1)>0).all()
    return found,occupancy>0,sum(extra)


def reference(q,bank,roles):
    exact=np.empty((768,98304))
    for start in range(0,768,32):
        sl=slice(start,start+32)
        exact[sl]=votes(q[sl]@bank.T)
    CLOSE(exact.sum(1),10)
    support=np.zeros((6,768,6))
    for i,array in enumerate(roles):
        for j in range(6):
            support[i,:,j]=exact[:,array==j+3].sum(1)
        assert (roles[(i+3)%6][array>=3]==0).all()
    assert np.max((roles>=3).sum(0))==1 and support.sum(1).min()>0
    return exact,support


def recount(found,scores,q,bank,exact,roles,i):
    raw=np.sum(q[:,None,:]*bank[found],axis=-1)
    CLOSE(raw,scores,atol=1e-11,rtol=0)
    weight=np.minimum(votes(raw),np.take_along_axis(exact,found,axis=1))
    per=np.zeros((768,13))
    per[:,0]=weight.sum(1)
    for c,j in enumerate([i,(i+3)%6]):
        entry=roles[j][found]
        for a in range(6):
            per[:,c*6+1+a]=(weight*(entry==a+3)).sum(1)
    return per


def fraction(x,den,ref):
    num=x.sum(0).reshape(48,16).sum(1)
    mass=den.sum(0).reshape(48,16).sum(1)
    random=np.random.default_rng(3101)
    draws=np.concatenate([random.integers(24,size=(5000,24))*2+side for side in [0,1]],axis=1)
    vals=num[draws].sum(1)/mass[draws].sum(1)
    low,high=np.percentile(vals,[2.5,97.5])
    point=num.sum()/mass.sum()
    CLOSE([low,high],ref['ci95'],atol=1e-12,rtol=0)
    CLOSE(point,ref['estimate'],atol=1e-12,rtol=0)
    return point,low


def check(x,den,v,difference=False):
    young=x[:,:,1:7]
    old=np.roll(x[:,:,7:],3,axis=0)
    a,b=young.sum(2),old.sum(2)
    late=den.sum(2)
    out=fraction(a,late,v['late'])
    fraction(b,late,v['old'])
    fraction(a-b,late,v['difference'])
    total=fraction(x[:,:,0],np.full_like(a,10),v['total'])
    if not difference:
        CLOSE(young.sum(1),v['recovered'])
        CLOSE(old.sum(1),v['older'])
        CLOSE(young.sum((0,1))/den.sum((0,1)),v['by_age'])
        CLOSE(old.sum((0,1))/den.sum((0,1)),v['old_age'])
        CLOSE(a.sum(1)/late.sum(1),v['rotation'])
        CLOSE(x[:,:,0].sum(1)/7680,v['all_per_rotation'])
    return out,total


def main(out,root):
    cfg=load(out/'setup.json')
    report=load(out/'verified.json')
    assert report==load(out/'scores.json') and digest(out/'setup.json')==report['setup']
    for key,val in cfg['code'].items():
        assert digest(Path(__file__).with_name(key+'.py'))==val
    for k,h in report['raw'].items():
        assert digest(out/(k+'.npz'))==h
    src=root/'exp_00339/001_indexscale'
    assert cfg['f339']==digest(src/'verified.json')
    assert cfg['f341']==digest(root/'exp_00341/001_forest/verified.json')
    table=np.fromfile(root/'exp_00286/001_keyrate/Synopsis-Fit384-dict.f16','<f2').reshape(32,4096,16)
    query=np.load(root/'exp_00331/001_neighborhood/messages.npz')['Fit'][:768]
    packets=np.load(src/'messages.npz')['codes']
    for k,array in [('queries',query),('packets',packets),('book',table)]:
        assert sha256(np.ascontiguousarray(array)).hexdigest()==cfg[k]
    assert digest(src/'Grouped98304.npz')==load(src/'verified.json')['raw']['Grouped98304']
    dense=np.load(src/'Grouped98304.npz')
    q=unpack(query,table)
    bank=unpack(packets,table)
    roles=np.stack([np.roll(np.repeat(np.arange(9),SIZES),384*o) for o in OFF])
    exact,support=reference(q,bank,roles)
    CLOSE(report['support'],support.sum(1))
    rows={k:np.empty((6,768,13)) for k in METHODS}
    extra={k:0 for k in METHODS}
    alive={k:np.zeros((6,11)) for k in METHODS}
    for i,o in enumerate(OFF):
        z=dict(np.load(out/('offset'+str(o)+'.npz')))
        local=(z['slots']-o*384)%98304
        layers=split(dict(sizes=np.array(SIZES),slots=local,packed=z['packed']),SIZES,
                     np.roll(bank,-384*o,axis=0))
        for method in METHODS:
            if method=='Grouped':
                found,scores=dense['leaves16'],dense['scores16']
            else:
                found,occ,n=descend(z,layers,method,q)
                scores=z[method+'_scores']
                alive[method]+=occ.sum(0)
                extra[method]+=n
            rows[method][i]=recount(found,scores,q,bank,exact,roles,i)
        print('Checked admissions and scores at offset',o,flush=True)
    for method,x in rows.items():
        v=report['views'][method]
        check(x,support,v)
        if method!='Grouped':
            rates=alive[method]/4608
            CLOSE(rates,v['alive'])
            CLOSE(rates[np.arange(6),[10,9,8,7,6,6]],v['last'])
            assert extra[method]==v['changes']
    changes={k:check(rows['Three']-x,support,report['delta'][k],True)
             for k,x in rows.items() if k!='Three'}
    (gain,bound),(total,low)=changes['Plain']
    first,limit=changes['First'][0]
    target='success'
    if bound<=0 or low<-.01-1e-12 or limit<=0:
        target='inconclusive'
    if gain<.05-1e-12 or total<-.01-1e-12 or first<=0:
        target='negative'
    assert report['decision']==target
    print('Independent recall, budgets and paired intervals passed',target)


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
