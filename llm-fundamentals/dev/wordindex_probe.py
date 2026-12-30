"""F333. Bounded inverted lookup, exhaustive scan and observed-history baselines."""
from collections import defaultdict
import time

import numpy as np
from recall_panel import BLANK
from recall_probe import distribution
from wordindex_panel import positions

SIZES=(1,2,4,8,16,32)
POLICIES=('Recent','Index','Margin','Boundary','Guard','Peak','Unique','Mass','Capital','Swap')
eq=np.testing.assert_array_equal


def excerpts(ids):
    """One row per exposure in chronological order within each independent bundle."""
    n=len(ids)
    hist=np.lib.stride_tricks.sliding_window_view(ids,2145,axis=1)[:,::64]
    assert hist.shape==(n,8,2145)
    return hist[:,:,:-1].reshape(n*8,2144).copy(),ids[:,positions()].reshape(-1).copy()


def exchange(groups,per):
    assert groups%2==0
    pairs=np.random.default_rng(3332).permutation(groups).reshape(-1,2)
    lookup=np.empty(groups,dtype='i8')
    lookup[pairs]=pairs[:,::-1]
    partner=(lookup[:,None]*per+np.arange(per)).ravel()
    eq(partner[partner],np.arange(groups*per))
    assert (partner!=np.arange(groups*per)).all()
    return pairs,partner


def budget(n):
    assert n>=1
    return 1+(n-1).bit_length()


def recent_blank(history,pieces):
    """Start of the visible segment after the latest blank line, in ID positions."""
    result=np.full(len(history),-1,dtype='i2')
    for i,row in enumerate(history):
        chunks=[pieces[k] for k in row]
        last=list(BLANK.finditer(b''.join(chunks)))
        if last:
            ends=np.cumsum([len(x) for x in chunks])
            result[i]=np.searchsorted(ends,last[-1].end(),side='right')
    return result


def index(h,lex):
    n=len(h)
    assert (h.shape[1]-96)%64==0
    old=h[:,:-96]
    valid=lex.valid(h)[:,:-96].copy()
    valid[:,::64]&=lex.spaced[old[:,::64]]
    rows=np.arange(n)[:,None]
    pos=np.arange(old.shape[1],dtype='i2')[None,:]
    lasts=np.full((n,len(lex.kind)),-1,dtype='i2')
    penult=lasts.copy()
    at=np.where(valid,pos,-1)
    np.maximum.at(lasts,(rows,old),at)
    prior=np.where(at<lasts[rows,old],at,-1)
    np.maximum.at(penult,(rows,old),prior)
    return lasts,penult,valid,recent_blank(h,lex.surface)


def eligible(lex,suffix):
    valid=np.broadcast_to(lex.kind>0,(len(suffix),len(lex.kind))).copy()
    valid[np.arange(len(suffix))[:,None],suffix]=False
    return valid


def order(prob,valid):
    assert prob.shape==valid.shape
    return np.argsort(-np.where(valid,prob,0.),axis=1,kind='stable')


def probes(sorted_ids,prob,valid,last,k):
    """Bounded loads only. The next eligible probability sets an unprobed upper bound."""
    n=len(last)
    row=np.arange(n)[:,None]
    top=sorted_ids[:,:k+1]
    scores=np.where(valid[row,top],prob[row,top],0.)
    words=top[:,:k]
    loc=np.where(valid[row,words],last[row,words],-1)
    return words,loc,scores


def lookup(traces,n,end,blank):
    """end counts all older IDs before the protected suffix. Record zero is most recent."""
    ids,pos,p=traces
    k=budget(n)
    loc=pos[:,:k]
    scores=p[:,:k]
    present=loc>=end-64*n
    slot=present.argmax(1)
    hit=present.any(1)
    rows=np.arange(len(ids))
    found=np.where(hit,loc[rows,slot],-1)
    word=np.where(hit,ids[rows,slot],-1)
    best=np.where(hit,scores[rows,slot],0.)
    other=np.where(present&(np.arange(k)>slot[:,None]),scores,0.).max(1)
    runner=np.maximum(other,p[:,k])
    strong=hit&(best>=.05)&(best>=2*runner)
    within=hit&(found>=blank)
    age=np.where(hit,(end-1-found)//64,0)
    return dict(hit=hit,word=word,where=found,age=age,strong=strong,within=within,
                best=best,runner=runner,first=np.where(hit,slot+1,k))


def nearest(total):
    return total[:,::-1].argmax(1)


def fullscan(h,lex,posting,valid,prob,perm,sizes):
    """Linear controls use an explicit scan of the valid positions and full forecast."""
    old=h[:,:-96]
    n,end=old.shape
    last,previous,whole,_=posting
    row=np.arange(n)[:,None]
    owner=whole & (last[row,old]==np.arange(end)) & valid[row,old]
    freq=np.where(owner,prob[row,old],0.)
    weight=freq.reshape(n,-1,64).sum(-1)
    capital=(owner&(lex.kind[old]==2)).reshape(n,-1,64).sum(-1)
    rank=np.empty_like(perm,dtype='i2')
    np.put_along_axis(rank,perm,np.broadcast_to(np.arange(perm.shape[1],dtype='i2'),perm.shape),axis=1)
    excluded=perm.shape[1]
    score=np.where(owner,rank[row,old],excluded)
    prior=previous[row,old]
    def best(table):
        i=table.argmin(1)
        ok=table[np.arange(n),i]!=excluded
        age=(table.shape[1]-1-i)//64
        return np.where(ok,age,0),np.where(ok,i+end-table.shape[1],-1)
    result=[]
    for size in sizes:
        left=end-64*size
        v=score[:,left:]
        peak,where=best(v)
        unique=best(np.where(prior[:,left:]<left,v,excluded))[0]
        result.append(dict(Peak=peak,Unique=unique,Mass=nearest(weight[:,-size:]),
                           Capital=nearest(capital[:,-size:]),scan=where))
    return result


def timed(table,name,fn,*args):
    start=time.perf_counter()
    result=fn(*args)
    table[name]=table.get(name,0.)+time.perf_counter()-start
    return result


def stack(rows):
    return {key:np.stack([r[key] for r in rows],axis=1) for key in rows[0]}


def block(h,prob,mismatch,lex,sizes,clock):
    """Only past IDs, lexical rules and suffix-only probabilities enter decisions."""
    end=h.shape[1]-96
    assert end==64*max(sizes)
    table=timed(clock,'build',index,h,lex)
    last,_,_,blank=table
    permitted=eligible(lex,h[:,end:])
    perm=timed(clock,'sort',order,prob,permitted)
    k=budget(max(sizes))
    trace=timed(clock,'load',probes,perm,prob,permitted,last,k)
    other=probes(order(mismatch,permitted),mismatch,permitted,last,k)
    scan=timed(clock,'scan',fullscan,h,lex,table,permitted,prob,perm,sizes)
    controls=[]
    logs=[]
    for n,ref in zip(sizes,scan,strict=True):
        q=timed(clock,'decide',lookup,trace,n,end,blank)
        swapped=lookup(other,n,end,blank)
        a=q['age']
        where=ref.pop('scan')
        assert ((q['where']==where)|~q['hit']).all()
        controls.append(dict(Recent=np.zeros_like(a),Index=a,Margin=np.where(q['strong'],a,0),
                             Boundary=np.where(q['within'],a,0),Guard=np.where(q['within']&q['strong'],a,0),
                             Swap=swapped['age'],**ref))
        q.update(scan=where,swap_hit=swapped['hit'])
        logs.append(q)
    age={k:x.astype('u1') for k,x in stack(controls).items()}
    assert set(age)==set(POLICIES) and all((x<np.array(sizes)).all() for x in age.values())
    return age,dict(**stack(logs),blank=blank,ids=trace[0].astype('<u2'),loc=trace[1],score=trace[2])


def route(history,raw,lex,sizes,per):
    n=len(history)
    pairs,other=exchange(n//per,per)
    assert len(other)==n
    clock={}
    response=defaultdict(list)
    logs=defaultdict(list)
    for i in range(0,n,256):
        ix=slice(i,i+256)
        prob=timed(clock,'normalize',distribution,raw[ix])
        swapped=distribution(raw[other[ix]])
        a,d=block(history[ix],prob,swapped,lex,sizes,clock)
        for k,v in a.items():
            response[k].append(v)
        for k,v in d.items():
            logs[k].append(v)
    def cat(s):
        return {k:np.concatenate(v) for k,v in s.items()}
    return cat(response),dict(**cat(logs),pairs=pairs),clock


def located(h,targets,lex,origin):
    """Labels and actual story starts for evaluation only."""
    taken=[]
    for i in range(0,len(h),256):
        ix=slice(i,i+256)
        x=h[ix]
        end=x.shape[1]-96
        old=x[:,:end]
        target=targets[ix,None]
        valid=lex.valid(x)[:,:end].copy()
        valid[:,::64]&=lex.spaced[old[:,::64]]
        ok=valid&(old==target)&(np.arange(end)>=origin[ix,None])
        pos=np.where(ok,np.arange(end),-1).max(1)
        pos[(x[:,end:]==target).any(1)]=-1
        taken.append(pos)
    pos=np.concatenate(taken)
    return pos,np.where(pos<0,0,(h.shape[1]-97-pos)//64)


def cuts(ids,origins):
    h,y=excerpts(ids)
    return h,y,(origins-(positions()-2144)).ravel()


def controls():
    """Deterministic examples including no eligible words and an exhausted budget."""
    for n in SIZES:
        k=budget(n)
        end=64*n
        order=np.tile(np.arange(10),(5,1))
        table=np.full((5,10),-1,dtype='i2')
        table[0,0]=50
        table[1,k-1]=end-1
        table[2,k]=0
        table[3,:2]=[50,55]
        prob=np.tile(np.array([.05,.025]+[.01]*8),(5,1))
        valid=np.ones_like(prob,dtype=bool)
        valid[4]=False
        trace=probes(order,prob,valid,table,k)
        blank=np.array([-1,0,0,51,-1])
        got=lookup(trace,n,end,blank)
        eq(got['hit'],[True,True,False,True,False])
        eq(got['first'],[1,k,k,1,k])
        eq(got['where'],[50,end-1,-1,50,-1])
        assert got['strong'][0] and got['strong'][3] and not got['within'][3]
        prob[0,0]=.049999
        changed=lookup(probes(order,prob,valid,table,k),n,end,blank)
        assert not changed['strong'][0]
    return len(SIZES)
