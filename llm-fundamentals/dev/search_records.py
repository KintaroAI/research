"""F184. Counterbalanced, two-key distant byte retrieval with counterfactual swaps."""
import hashlib
from itertools import permutations
import re
import numpy as np

T, B, UPDATES = 2048, 8, 2400
ORDER = list(permutations(range(3),2))


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def labels(rng):
    x,y=rng.choice(8,size=2,replace=False)
    return int(x)+48,int(y)+48


def insert(row,pos,values,key,copies):
    for k in (0,1):
        row[pos[k]:pos[k]+3*copies].reshape(-1,3)[:]=[64,65+k,values[k]]
    row[-3:]=[64,65+key,values[key]]


def training():
    rng=np.random.default_rng(184001)
    x=rng.integers(97,123,(UPDATES*B,T+1),dtype=np.uint8)
    bands=np.array(ORDER)[rng.integers(6,size=len(x))]
    leaves=2+8*bands+rng.integers(8,size=bands.shape)
    for i,row in enumerate(x):
        n=(8,2,1,1,1)[i//(480*B)]
        p=32*leaves[i]+rng.integers(33-3*n,size=2)
        insert(row,p,labels(rng),int(rng.integers(2)),n)
    return x


def probe(seed):
    rng=np.random.default_rng(seed)
    x=rng.integers(97,123,(96,T+1),dtype=np.uint8).repeat(4,axis=0)
    for g in range(96):
        bands=np.array(ORDER[g//16])
        leaves=2+8*bands+np.array([g%8,(3*g+g//8)%8])
        p=32*leaves+rng.integers(30,size=2)
        values=labels(rng)
        for i in range(4):
            insert(x[4*g+i],p,values[::-1] if i>=2 else values,i%2,1)
    return x


def parse(x, train=False):
    """Literal byte parser, independent of the generator's addresses and targets."""
    result=[]
    for i,row in enumerate(x):
        text=bytes(row)
        assert len(text)==T+1 and text[-3:-1] in (b'@A',b'@B')
        key=text[-2]-65
        refs=[]
        for k in [b'A',b'B']:
            hits=list(re.finditer(b'@'+k+b'([0-7])',text[:-3]))
            n=(8,2,1,1,1)[i//(480*B)] if train else 1
            assert len(hits)==n and len({h.group(1) for h in hits})==1
            pos=hits[0].start()
            assert hits[-1].end()==pos+3*n and (pos+3*n-1)//32==pos//32
            refs.append((pos//32,hits[0].group(1)[0]))
        assert re.fullmatch(b'[a-z]*',re.sub(b'@[AB][0-7]',b'',text[:-3]))
        (win,y),(other,decoy)=refs[::1 if key==0 else -1]
        assert 2<=min(win,other) and max(win,other)<26 and (win-2)//8!=(other-2)//8
        assert y==text[-1] and decoy!=y
        result.append((win,other,y,decoy))
    return np.array(result)


def erase(x):
    y=x.copy()
    y[:,:T-2]=np.where(y[:,:T-2]<97,ord('x'),y[:,:T-2])
    return y


def check_groups(x):
    labels=parse(x)
    np.testing.assert_array_equal(np.bincount(labels[:,0])[2:],np.full(24,16))
    assert sum(labels[:,0]<labels[:,1])==192
    grouped=x.reshape(-1,4,T+1)
    e=erase(x).reshape(grouped.shape)
    assert np.array_equal(e[:,0,:-1],e[:,2,:-1]) and np.array_equal(e[:,1,:-1],e[:,3,:-1])
    assert np.array_equal(grouped[:,0,:-2],grouped[:,1,:-2])
    assert np.array_equal(grouped[:,2,:-2],grouped[:,3,:-2])
    assert np.all(grouped[:,:,T-1]==np.array([65,66,65,66]))
    assert np.all(grouped[:,:2,T]==grouped[:,[3,2],T])
    assert np.all(grouped[:,0,T]!=grouped[:,2,T])
    return labels


def dataset():
    data=training(),probe(184002),probe(184003)
    parse(data[0],True)
    for x in data[1:]:
        check_groups(x)
    suffixes=[bytes(row[1024:T-2]) for x in data for row in (x if x is data[0] else x[::4])]
    assert len(set(suffixes))==len(suffixes)
    return data


def measure(pred,labels):
    match=pred==labels[:,2]
    decoy=pred==labels[:,3]
    assert len(match)==384 and not (match & decoy).any()
    hits=[int(match[(labels[:,0]-2)//8==i].sum()) for i in range(3)]
    whole=int(match.reshape(-1,4).all(-1).sum())
    return dict(correct=int(match.sum()),decoy=int(decoy.sum()),bands=hits,whole=whole,
                passed=min(hits)>=116 and whole>=72)
