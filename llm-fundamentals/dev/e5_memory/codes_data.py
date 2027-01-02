"""Frozen F619 candidate pools and a common ranker for F634 key encodings."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .audit import load, require
from .model import digest
from .route_learn import SIZE, dataset, partition


MANIFEST = "df9478b01097f0df9d178f2a52b753dd4d5f679e30461aeb8258c5b8b4d13f16"
TRANSFER = "7e5d39c68f6c1848386d258f28667eee6680c77e452fd8edb81d60b8c28078de"


def panel(work,ref):
    require(digest(work/"manifest.json")==MANIFEST and digest(ref/"transfer.npz")==TRANSFER,
            "wrong F619 data")
    x,q,pos = dataset(work,"test")
    with np.load(work/"test.npz") as data:
        articles = data["article"]
    with np.load(ref/"transfer.npz") as data:
        flat = data["flat"]
    require((len(x),len(q),len(np.unique(articles)))==(2654,8439,44) and
            flat.shape==(8439,4) and (flat==pos[:,None]).any(1).sum()==8154, "F619 coverage")
    return x,q,pos,articles,flat


def pools(x,pos,confirm=False):
    # F619 grouped the records for tree search but resolved ties with original
    # order. Restoring that order first gives a stable sort for every codec.
    order = np.random.default_rng(621).permutation(len(x))
    where = np.argsort(order)
    result = []
    audits = partition(x,pos,np.random.default_rng(621)) if confirm else None
    for j,start in enumerate(range(0,len(x),SIZE)):
        ids = np.take(order,np.arange(start,start+SIZE),mode="wrap")
        rows = np.flatnonzero(where[pos]//SIZE==j)
        if confirm:
            require(np.array_equal(np.sort(ids),np.sort(audits[j].ids)) and
                    np.array_equal(rows,audits[j].rows) and
                    np.array_equal(audits[j].ids[audits[j].pos],pos[rows]),"F619 pools")
        result.append((ids,rows))
    require(len(result)==3 and np.array_equal(np.sort(np.concatenate([r for _,r in result])),
                                               np.arange(len(pos))),"question sets")
    return result


def rank(keys,q,archives):
    """Rank at 16, 8 and 4, counting a tie if positions four and five have equal scores."""
    result = np.full((len(q),16),-1,dtype=np.int64)
    tied = np.empty(len(q),dtype=bool)
    def batch(args):
        ids,vec,rows = args
        score = np.einsum("ik,jk->ij",q[rows],vec,dtype=np.float64,optimize=False)
        top = np.argsort(-score,axis=1,kind="stable")[:,:16]
        boundary = np.take_along_axis(score,top[:,3:5],axis=1)
        return rows,ids[top],boundary[:,0]==boundary[:,1]
    tasks = [(ids,keys[ids],rows) for ids,rows in archives]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for rows,top,tie in pool.map(batch,(
                (ids,vec,rows[i:i+128]) for ids,vec,rows in tasks for i in range(0,len(rows),128))):
            result[rows],tied[rows] = top,tie
    require((result>=0).all(),"incomplete ranking")
    return result,tied


def damaged(q,labels):
    order = np.argsort(labels,kind="stable")
    shifted = np.roll(order,len(q)//2)
    mapping = np.empty_like(order)
    mapping[order] = shifted
    require(np.all(labels[mapping]!=labels) and len(np.unique(mapping))==len(q),
            "article-disjoint cues")
    return q[mapping]


def rerank(x,q,candidates,archives):
    result = np.full((len(q),4),-1,dtype=np.int64)
    for ids,rows in archives:
        priority = np.full(len(x),-1)
        priority[ids] = np.arange(len(ids))
        for j in range(0,len(rows),256):
            batch = rows[j:j+256]
            best = candidates[batch]
            tie = priority[best]
            require((tie>=0).all(),"unavailable original")
            score = np.einsum("ik,ijk->ij",q[batch],x[best],dtype=np.float64,optimize=False)
            result[batch] = np.take_along_axis(best,np.lexsort((tie,-score))[:,:4],axis=1)
    require((result>=0).all(),"missing rerank")
    return result
