"""F543. Reuse a completed bank for every next-ID prediction in a query block."""
import numpy as np
import torch
import recsa_partition as binary
import recsa_locator as locator
from recsa_wordbank import OFFSET,QUERY,mask,EQ
from recsa_contstory import COUNT,Q,BANK

METHODS = ('Scan','Tree')


def views(x,lex):
    # x may contain future labels. The completed bank and each individual
    # 32-ID question are the only inputs returned to downstream search.
    oldest = x[:BANK]
    candidate = np.arange(24,BANK-24)
    pos = candidate[lex['target'][oldest[candidate]]&lex['complete'][oldest[candidate+1]]]
    assert len(pos)>=16
    question = x[Q[:,None]+1+QUERY]
    return pos,mask(oldest[pos[:,None]+OFFSET],lex),mask(question,lex)


def tree_search(tree,q):
    levels,order = tree
    keep = np.zeros((len(q),1),int)
    count = np.zeros(len(q),np.int32)
    for children,reps in levels:
        candidates = children[keep].reshape(len(q),-1)
        valid = candidates>=0
        row,col = np.nonzero(valid)
        scores = np.full(valid.shape,-np.inf)
        scores[row,col] = np.einsum('ij,ij->i',reps[candidates[row,col]],q[row])
        count += valid.sum(1).astype(np.int32)
        choose = np.lexsort((candidates,-scores),axis=1)[:,:8]
        keep = np.take_along_axis(candidates,choose,axis=1)
        assert (keep>=0).all()
    return order[keep],count


def retrieve(k,q,check=False):
    assert len(k)>8 and len(q)==COUNT
    keys = k.astype('f8')
    queries = q.astype('f8')
    tree = binary.levels(keys,'Group',0)
    # Beam scores only the children of retained parents. It cannot inspect
    # the later exhaustive result, even to break ties.
    leaf,work = tree_search(tree,queries)
    assert np.all(work<=16*len(tree[0]))
    levels = [len(z) for _,z in tree[0]]
    # Use the same sum order on every key, including duplicated keys in
    # the tail of a matrix where BLAS may choose a different routine.
    scan = np.einsum('qi,ki->qk',queries,keys)
    exact = scan.argmax(1)
    if check:
        for i,v in enumerate(queries):
            chosen,cost = binary.search(tree,v)
            EQ(leaf[i],chosen)
            assert cost==work[i]
            first = (keys@v).argmax()
            assert scan[i,exact[i]]==scan[i,first]
            wide,total = binary.search(tree,v,len(k))
            assert total==sum(levels)
            assert np.isclose(scan[i,wide[0]],scan[i,first],atol=1.e-12,rtol=0)
            if np.sum(scan[i]==scan[i,first])==1:
                assert wide[0]==first
    choices = np.array([exact,leaf[:,0]])
    cosine = np.stack([scan[np.arange(len(q)),exact],
                       np.einsum('ij,ij->i',queries,keys[leaf[:,0]])])
    assert (cosine[1]<=cosine[0]+1.e-12).all() and np.isfinite(cosine).all()
    return dict(chosen=choices.astype('i4'),cos=cosine,work=work,levels=len(levels),
                nodes=sum(levels),count=len(k))


@torch.no_grad()
def lookup(model,lex,x,check=False):
    rows = [views(line,lex) for line in x]
    pos,keys,q = zip(*rows)
    query = locator.embed(model,np.concatenate(q),1)[0].cpu().numpy().reshape(len(x),COUNT,-1)
    bank = locator.embed(model,np.concatenate(keys),0)[0].cpu().numpy()
    ends = np.cumsum([0,*map(len,pos)])
    out = []
    for i,(lo,hi) in enumerate(zip(ends,ends[1:])):
        found = retrieve(bank[lo:hi],query[i],check and i==0)
        found['at'] = pos[i][found['chosen']].astype('i4')
        out.append(found)
    return dict(pos=np.concatenate(pos).astype('i4'),borders=ends,key=bank,query=query,
                **{k:np.stack([r[k] for r in out]) for k in out[0]})


def correct(x,source,target,cue,centers,lex):
    # For repeated targets accept any matching earlier group, including
    # earlier occurrences other than the one picked by the pilot oracle.
    answer = np.zeros(centers.shape,dtype=bool)
    for i,(l,r) in enumerate(source):
        pos = np.arange(l,r-24)
        positions = pos[lex['target'][x[i,pos]]&lex['complete'][x[i,pos+1]]]
        for p in positions:
            match = (target[i]==x[i,p])&(cue[i]>=0)
            answer[i] |= (centers[i]//8==p//8)&match
    return answer
