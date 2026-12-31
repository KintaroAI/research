"""F570. Update finite-window counts after predicting. Categories are evaluation-only."""
import numpy as np
from recsa_echo_index import estimate

H=16384


def counts(x,start,n,h=H):
    assert start>=h+1 and start+n<=len(x) and h<65536
    symbols=[0]*10000
    context=[{} for _ in symbols]
    words=x.tolist()
    out=np.empty((n,4),np.uint16)
    for t in range(start-h,start+n):
        key,y=words[t-1],words[t]
        d=context[key]
        if t>=start:
            total=symbols[key]+(words[t-h-1]==key)-(words[t-1]==key)
            out[t-start]=symbols[y],total,d.get(y,0),len(d)
            old=context[words[t-h-1]]
            prev=words[t-h]
            symbols[prev]-=1
            old[prev]-=1
            if old[prev]==0:
                del old[prev]
        symbols[y]+=1
        d[y]=d.get(y,0)+1
    return out


def categories(x,start,n,pieces,speakers):
    lengths=np.array(list(map(len,pieces)))[x]
    ends=np.cumsum(lengths)
    raw=b''.join(pieces[k] for k in x)
    letters=np.array([bytes([i]).isalpha() for i in range(256)])
    alpha=letters[np.frombuffer(raw,dtype='u1')]
    prefix=np.r_[0,alpha.cumsum()]
    right=ends[start:start+n]
    left=right-lengths[start:start+n]
    count=prefix[right]-prefix[left]
    label=np.zeros(len(raw),bool)
    if speakers:
        pos=0
        for line in raw.split(b'\n'):
            if line.rstrip().endswith(b':'):
                label[pos:pos+len(line)]=True
            pos+=len(line)+1
    leading=np.frombuffer(raw,dtype='u1')[left]==32
    whole=((count>=3)&(count==right-left-leading)&(~alpha[left+leading-1])&
           (~np.r_[alpha,False][right]))
    return np.select((label[right-1],count==0,whole),(1,2,3),default=4).astype('u1')


def select(lib,base,frequency,hits):
    rows=np.zeros((len(base),8),dtype='u2')
    rows[:,0]=np.where(frequency>0,2,0)
    rows[:,1]=frequency
    rows[:,2]=hits
    return estimate(lib,base,rows)[0]


def build(lib,x,start,base,events,pieces,line):
    n=len(base)
    c=counts(x,start,n)
    unigram,total,bigram,distinct=c.astype('f8').T
    assert (total>=bigram).all() and (total>=distinct).all()
    freq=select(lib,base,H,unigram)
    prev=select(lib,freq,total,bigram)
    phrases=estimate(lib,prev,events)[0]
    broken=estimate(lib,prev,events,True)[0]
    p=(unigram+.01)/(H+100)
    pseudo=np.maximum(1,distinct)
    model=-np.log2((bigram+pseudo*p)/(total+pseudo))
    modelplus=estimate(lib,model,events)[0]
    path=1-np.logaddexp2(-phrases.cumsum(),-modelplus.cumsum())
    blend=np.diff(path,prepend=0.)
    return dict(counts=c,labels=categories(x,start,n,pieces,line),Frequency=freq,Previous=prev,
                Phrases=phrases,Broken=broken,Counts=model,CountsPlus=modelplus,Blend=blend,
                Long=estimate(lib,base,events)[0],Base=base)
