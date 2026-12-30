"""F372 sources. Match suffix-independent artificial symbols, then test on F368."""
import numpy as np
from attachment_panel import PAIRS,token

FRESH=(('Jack','Bob'),('Jim','Dan'),('Bill','Joe'),('Alex','John'),
       ('Henry','Adam'),('Matt','Harry'),('Paul','Ray'),('Fred','Leo'))
PANELS=('Original','Fresh','Shift')
eq=np.testing.assert_array_equal


def texts(tok,old):
    heads=np.asarray([[token(tok,' '+n) for n in pp] for pp in PAIRS+FRESH],'<u2')
    assert np.unique(heads).size==20
    assert not np.isin(old['tails'],heads).any()
    eq(heads[:2],old['actors'])
    fresh=[]
    for word,g,n,side,order,a in np.ndindex(8,2,8,2,2,2):
        row=[[heads[2+n,role^a],*old['tails'][word,g,side,role]] for role in (order,1-order)]
        x=np.asarray(row,'<u2')
        sentence=tok.decode(x.ravel().tolist())
        assert sentence.count('.')==2 and sentence.startswith(' '+FRESH[n][order^a]+' ')
        eq(tok.encode(sentence).ids,x.ravel())
        fresh.append(x)
    p=np.stack(fresh)
    out=dict(Original=old['ids'].reshape(-1,2,8),Fresh=p,Shift=np.roll(p,1,axis=2))
    rng=np.random.default_rng(3721)
    out['shuffle']=rng.integers(2,size=2304,dtype='i1')
    return out


def choices(n):
    # Each passage is a query against both legal candidate orders on the opposite side.
    ix=np.arange(2*n)
    query=ix//8*4+ix//4%2*2+ix%2
    option=(ix//8^1)*4+ix//2%2*2
    return query,option[:,None]+np.arange(2)


def inspect(x,offset):
    n=len(x)
    assert len(set(map(bytes,x)))==n
    q,r=choices(n)
    eq(np.bincount(q),np.full(n,2))
    eq(np.bincount(r.ravel()),np.full(n,4))
    eq(np.sort(x[r[:,0]].reshape(-1,16)),np.sort(x[r[:,1]].reshape(-1,16)))
    delta=x[r[:,0]]!=x[r[:,1]]
    assert delta[:,:,offset].all() and delta.sum()==4*n
    ids=x[:,:,offset]
    assert (ids[:,0]!=ids[:,1]).all()
    for k in range(2):
        eq(np.sort(ids[q]),np.sort(ids[r[:,k]]))
        eq(ids[q,0]==ids[r[np.arange(len(q)),q%2],0],q//2%2==r[:,k]//2%2)
    eq(x[::2,:,offset],x[1::2,::-1,offset])
    eq(x.reshape(-1,2,2,2,8)[:,0],x.reshape(-1,2,2,2,8)[:,1,:,::-1])


def batches(rng,roles,others,n,m):
    ids=np.empty((n,2,m,8),'<u2')
    match=np.empty((n,m),np.int64)
    for row,index in zip(ids,match):
        first=rng.choice(roles,m,replace=False)
        rest=np.setdiff1d(others,first,assume_unique=True)
        index[:]=rng.permutation(m)
        row[0,:,0]=first
        row[1,index,0]=first
        row[:,:,1:]=rng.choice(rest,(2,m,7))
    return ids,match


def samples(panels):
    rng=np.random.default_rng(3722)
    blocked=np.unique(np.vstack([panels[k] for k in PANELS]))
    allowed=np.setdiff1d(np.arange(4,10000),blocked,assume_unique=True)
    p=rng.permutation(allowed)
    unseen,active=p[:256],p[256:]
    train,pairs=batches(rng,active,active,256,120)
    pilot,probe=batches(rng,unseen,active,32,64)
    return dict(train=train,pairs=pairs,pilot=pilot,probe=probe,unseen=unseen,blocked=blocked)


def qualify(panels,data):
    for k in PANELS:
        inspect(panels[k],int(k=='Shift'))
    eq(np.roll(panels['Shift'],-1,axis=2),panels['Fresh'])
    blocked=np.unique(np.vstack([panels[k] for k in PANELS]))
    eq(blocked,data['blocked'])
    unseen=data['unseen']
    assert np.unique(unseen).size==256 and not np.isin(unseen,blocked).any()
    all_rows=np.vstack([data[k].reshape(-1,8) for k in ('train','pilot')])
    assert all_rows.min()>=4 and all_rows.max()<10000
    assert not np.isin(all_rows,blocked).any()
    assert not np.isin(data['train'],unseen).any()
    assert np.isin(data['pilot'][:,:,:,0],unseen).all()
    assert not np.isin(data['pilot'][:,:,:,1:],unseen).any()
    assert len(set(map(bytes,all_rows)))==65536
    for key,label in (('train','pairs'),('pilot','probe')):
        for (q,c),ix in zip(data[key],data[label],strict=True):
            eq(np.sort(ix),np.arange(len(q)))
            eq(q[:,0],c[ix,0])
            assert np.unique(q[:,0]).size==len(q)
            assert not np.isin(np.r_[q[:,1:],c[:,1:]],q[:,0]).any()
    return dict(blocked=len(blocked),targets=len(np.unique(data['train'][:,:,:,0])),
                pilot=len(np.unique(data['pilot'][:,:,:,0])))
