"""F532. Use content to reach an event, then follow local time or word links."""
from collections import defaultdict
from itertools import zip_longest
import numpy as np
from recsa_partition import levels
from recsa_diversity_search import walk,seed,scores,storage

CAP=140
ARMS=('Half','Wide','Parallel','Time','Shift','Event','Query','Broken','Random')
CONTROLS=dict(Event=('Wide','Parallel','Query','Broken'),Time=('Wide','Parallel','Shift'))
MASK=10000


def index(views):
    posting=defaultdict(list)
    for j,row in enumerate(views):
        for word in set(row.tolist()):
            if word!=MASK:
                posting[word].append(j)
    return {w:v for w,v in posting.items() if 2<=len(v)<=32}


def words(seeds,weight,links,n):
    def rare(row):
        return sorted((i for i in set(row.tolist()) if i in links),key=lambda w:(-weight[w],w))[:n]
    return [i for group in zip_longest(*map(rare,seeds)) for i in group if i is not None]


def expand(arm,centers,views,question,weights,links,permutation,known,cap=CAP):
    """Return distinct sites, actual entries examined, fallbacks and number of lists."""
    n=len(views)
    shifted=(centers+n//2)%n
    def adjacent(chosen):
        for delta in range(1,n):
            for sign in (-1,1):
                for j in chosen+sign*delta:
                    if 0<=j<n:
                        yield j
    def matched(tokens):
        for group in zip_longest(*(links[w] for w in tokens)):
            for j in group:
                if j is not None:
                    yield j
    fetched=[]
    if arm in ('Time','Shift'):
        proposals=adjacent(centers if arm=='Time' else shifted)
    elif arm in ('Event','Query','Broken'):
        if arm=='Query':
            fetched=words(question[None],weights,links,32)
        else:
            fetched=words(views[centers if arm=='Event' else shifted],weights,links,4)
        proposals=matched(fetched)
    else:
        assert arm=='Random'
        proposals=[]
    paid=set(known)
    found=[]
    reads=0
    for j in proposals:
        reads+=1
        if j not in paid:
            paid.add(j)
            found.append(j)
            if len(found)==cap:
                break
    missing=cap-len(found)
    consumed=0
    if missing:
        for j in permutation:
            consumed+=1
            if j not in paid:
                found.append(j)
                if len(found)==cap:
                    break
    assert len(set(found))==cap and not set(known).intersection(found)
    return np.array(found),np.array([reads,missing,consumed,len(fetched)])


def finalists(row,prices,prior):
    """Tie break by physical position. Do not reward duplicate payments."""
    candidates,first=np.unique(row,return_index=True)
    z=prices[first]
    pick=np.stack([candidates[np.lexsort((candidates,-v))[:8]] for v in (z,z/.07+prior[candidates])])
    assert pick.shape==(2,8)
    return pick


def path(keys,q,i,arm):
    layout='Shuffle' if arm=='S' else 'Group'
    tree=levels(keys,layout,seed(arm,i))
    nodes,values,cost,beam,_=walk(tree,q,16 if arm=='W' else 8,280 if arm=='W' else CAP)
    return dict(nodes=nodes,prices=values,beam=beam,cost=cost,size=storage(tree))


def run(k,q,prior,views,question,weights,i):
    """All inputs are visible before the next subword, independent of the correct answer."""
    first=path(k,q,i,'G')
    sibling=path(k,q,i,'S')
    wide=path(k,q,i,'W')
    result={prefix+'_'+key:v for prefix,x in [('G',first),('W',wide),('S',sibling)] for key,v in x.items()}
    def paid(tree):
        rows=tree['nodes'][:,2]
        ids=np.flatnonzero(rows>=0)
        return rows[ids],tree['prices'][ids]
    base,b=paid(first)
    others,s=paid(sibling)
    bank=index(views)
    result['links']=np.array([len(bank),sum(map(len,bank.values()))])
    permutation=np.random.default_rng(5322+i).permutation(len(k))
    for arm in ARMS:
        if arm=='Half':
            rows,z=base,b
        elif arm=='Wide':
            rows,z=paid(wide)
        elif arm=='Parallel':
            rows,z=np.r_[base,others],np.r_[b,s]
        else:
            extra,result[arm+'_cost']=expand(arm,seeds,views,question,weights,bank,permutation,base)
            extra_z=scores(q,k[extra])
            result[arm+'_new']=extra
            result[arm+'_prices']=extra_z
            rows,z=np.r_[base,extra],np.r_[b,extra_z]
        result[arm+'_top']=finalists(rows,z,prior)
        result[arm+'_leaves']=np.pad(np.unique(rows),(0,280-len(np.unique(rows))),constant_values=-1)
        if arm=='Half':
            seeds=result[arm+'_top'][1]
    return result


def decision(v):
    if any(a[0]<12 for a in v):
        return 'negative'
    return 'success' if all(a[1]>0 for a in v) else 'inconclusive'


def report(cue,pos,borders,r):
    draw=np.random.default_rng(5321).integers(192,size=(5000,192))
    def compare(a,b):
        x=(a.astype(int)-b).reshape(-1,2).sum(1)
        lo,hi=np.percentile(x[draw].sum(1),(2.5,97.5))
        return [int(x.sum()),float(lo),float(hi),int((a&~b).sum()),int((~a&b).sum())]
    def counts(x):
        return [int(x.sum()),int(x[::2].sum()),int(x[1::2].sum())]
    def hits(ix):
        return (ix>=0)&(pos[ix+borders[:-1,None]]//8==cue[:,None]//8)
    result={}
    picks={}
    for arm in ARMS:
        raw,chosen=[hits(x) for x in r[arm+'_top'].transpose(1,0,2)]
        reach=hits(r[arm+'_leaves']).any(1)
        picks[arm]=chosen[:,0]
        if arm=='Half':
            initial=reach
        row=dict(first=counts(picks[arm]),eight=counts(chosen.any(1)),raw=counts(raw[:,0]),
                 reached=counts(reach),fetched=int((reach&~initial).sum()),
                 unique=int((r[arm+'_leaves']>=0).sum()),scores=384*(CAP if arm=='Half' else 280),
                 net=compare(picks[arm],picks['Half']))
        if arm+'_cost' in r:
            cost=r[arm+'_cost']
            row.update(aux=cost.sum(0).tolist(),maxima=cost.max(0).tolist())
        result[arm]=row
    for arm,against in CONTROLS.items():
        delta={base:compare(picks[arm],picks[base]) for base in against}
        result[arm].update(delta=delta,decision=decision(delta.values()))
    return dict(arms=result,postings=r['links'].sum(0).tolist(),index=r['G_size'].sum(0).tolist(),
                decision=result['Event']['decision'])
