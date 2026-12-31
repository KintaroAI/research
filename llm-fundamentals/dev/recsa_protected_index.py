"""F558. Fixed bank with a query every 32 positions. Save all eight choices."""
import numpy as np
import torch
import recsa_partition as binary
from recsa_contindex import tree_search
from recsa_gridindex import fixed,positions
from recsa_wordbank import QUERY,OFFSET
from recsa_reconnect_data import START,eq
from recsa_locator import embed
from subword_common import fingerprint

CENTERS=positions(1024)


def windows(x):
    return x[:,CENTERS[:,None]+OFFSET],x[:,START[:,None]+QUERY]


def check_windows(x):
    k,q=windows(x)
    for j,r in enumerate(x):
        ix,keys,questions=fixed(r)
        eq(CENTERS,ix)
        eq(k[j],keys)
        eq(q[j],questions[::32])
    for i,s in enumerate(START):
        t=x.copy()
        t[:,s:]=0
        a,b=windows(t)
        eq(a,k)
        eq(b[:,:i+1],q[:,:i+1])


def search(keys,queries,check):
    tree=binary.levels(keys,'Group',0)
    leaf,work=tree_search(tree,queries.astype('f8'))
    assert np.all(work==126)
    if check:
        for i,q in enumerate(queries.astype('f8')):
            order,cost=binary.search(tree,q)
            eq(leaf[i],order)
            assert cost==work[i]
    return CENTERS[leaf],work


@torch.no_grad()
def lookup(model,x,check=False):
    rows=[]
    sample=[]
    for i in range(0,len(x),32):
        k,q=windows(x[i:i+32])
        key=embed(model,k.reshape(-1,48),0)[0].cpu().numpy().reshape(len(k),1024,-1)
        queries=embed(model,q.reshape(-1,32),1)[0].cpu().numpy().reshape(len(k),4,-1)
        for j,(bank,question) in enumerate(zip(key,queries,strict=True)):
            hit,work=search(bank,question,check and j==0)
            rows.append((hit,work,fingerprint(bank),fingerprint(question)))
        if i%256==0:
            sample.append((key[0],queries[0]))
        if (i+len(k))%512==0:
            print('Indexed',i+len(k),flush=True)
    hit,work,keys,questions=map(np.stack,zip(*rows))
    key,query=map(np.stack,zip(*sample))
    return dict(hits=hit.astype('i4'),work=work,key_hash=keys,query_hash=questions,
                key=key,query=query,address=hit[:,:,0].astype('i4'))
