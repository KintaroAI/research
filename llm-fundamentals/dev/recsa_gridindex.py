"""F552. Test regular placement, removing the mask, and removing the variable count."""
import numpy as np
import torch
import recsa_partition as tree
import recsa_contindex as before
import recsa_locator as locator
from recsa_wordbank import mask,OFFSET,QUERY
from recsa_contstory import BANK,Q,EQ
from subword_common import fingerprint

ARMS = ('Grid','Visible','Fixed')
SAMPLE = 256


def positions(count):
    assert 8<count<=BANK-48
    center = 24+((np.arange(count)*2+1)*(BANK-48))//(2*count)
    assert center[0]>=24 and center[-1]+24<BANK and np.all(np.diff(center)>0)
    return center


def regular(x,count):
    pos = positions(count)
    key = x[:BANK][pos[:,None]+OFFSET]
    query = x[Q[:,None]+1+QUERY]
    return pos,key,query


def fixed(x):
    """No vocabulary check, source label or earlier occurrence count."""
    return regular(x,1024)


def views(x,arm,n=None,lex=None):
    if arm=='Fixed':
        assert n is None and lex is None
        return fixed(x)
    pos,key,q = regular(x,int(n))
    if arm=='Grid':
        return pos,mask(key,lex),mask(q,lex)
    assert arm=='Visible' and lex is None
    return pos,key,q


def inputs(x,arm,prior_count,lex):
    if arm=='Fixed':
        return [fixed(d) for d in x]
    return [views(d,arm,n,lex if arm=='Grid' else None) for d,n in zip(x,prior_count,strict=True)]


def retrieve(pos,key,q,check):
    k = key.astype('f8')
    question = q.astype('f8')
    binary = tree.levels(k,'Group',0)
    leaf,work = before.tree_search(binary,question)
    if check:
        for i,v in enumerate(question):
            ordered,price = tree.search(binary,v)
            EQ(ordered,leaf[i])
            assert price==work[i]
    selected = leaf[:,0]
    score = np.einsum('ij,ij->i',k[selected],question)
    assert np.isfinite(score).all() and work.max()<=16*len(binary[0])<256
    return dict(at=pos[selected].astype('<u2'),work=work.astype('u1'),cos=score,
                nodes=sum(len(rep) for _,rep in binary[0]),count=len(k),
                key_hash=fingerprint(key),query_hash=fingerprint(q))


@torch.no_grad()
def lookup(model,prepared,check=False):
    locations,keys,queries = zip(*prepared)
    offsets = np.cumsum([0,*map(len,keys)])
    k = locator.embed(model,np.concatenate(keys),0)[0].cpu().numpy()
    q = locator.embed(model,np.concatenate(queries),1)[0].cpu().numpy().reshape(len(keys),len(Q),-1)
    records = []
    for i,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
        records.append(retrieve(locations[i],k[lo:hi],q[i],check and i==0))
    sample = dict(key=k[:offsets[1]].copy(),query=q[0].copy())
    return {name:np.stack([r[name] for r in records]) for name in records[0]},sample


def coverage(panel,lex,counts,name,selected=None):
    """Evaluator-only accounting on the reporting Interrupted placement."""
    out = {'density':[],'unique':[]}
    report = slice(128,None)
    x = panel['Interrupted'][report]
    y = panel['target'][report]
    cue = panel['cue'][report]
    possible,hits = np.zeros_like(cue,bool),np.zeros_like(cue,bool)
    for i,(lo,hi) in enumerate(panel['source'][report]):
        if name=='Word':
            pos = before.views(x[i],lex)[0]
            assert len(pos)==counts[i]
        else:
            pos = positions(1024 if name=='Fixed' else int(counts[i]))
        groups = pos//8*8
        overlap = (groups+7>=lo)&(groups<hi)
        assert overlap.any() or name=='Word'
        out['density'].append(float(overlap.mean()))
        out['unique'].append(len(np.unique(groups)))
        for j in np.flatnonzero(cue[i]>=0):
            candidates = np.arange(lo,hi-24)
            good = candidates[(x[i,candidates]==y[i,j])&lex['complete'][x[i,candidates+1]]]
            assert len(good) and good[-1]==cue[i,j]
            possible[i,j] = np.isin(good//8,pos//8).any()
            if selected is not None:
                hits[i,j] = (good//8==selected[i,j]//8).any()
    info = dict(expected=float(np.mean(out['density'])),unique=int(sum(out['unique'])),
                eligible=int(possible.sum()))
    if selected is not None:
        assert not np.any(hits&~possible)
        start = selected.astype(int)//8*8
        left,right = panel['source'][report].T
        crosses = (start+7>=left[:,None])&(start<right[:,None])
        info.update(prefix=int(crosses.sum()),hits=int(hits.sum()))
    return info
