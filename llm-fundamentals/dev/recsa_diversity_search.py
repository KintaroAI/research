"""F519. Score an exact budget of actual nodes, merging only already-priced proposals."""
from heapq import heappush, heappop
import hashlib
import numpy as np

import recsa_partition as tree

POLICIES = {'One':('G16',),'Two':('G8','S8'),'Four':('G4','S4','T4','R4')}
COMPONENTS = tuple(k for arms in POLICIES.values() for k in arms)
MODES = {'G':'Group','S':'Shuffle','T':'Time','R':'Shuffle'}
BUDGET = 280


def seed(layout,row):
    # The original Gap shuffle uses F444's third zero-based case offset.
    # Both placements now use the same shuffle.
    return (104825 if layout=='R' else 4825)+row


def scores(query,keys):
    # Independent of batch and component order. Reuse each score for final selection.
    return np.einsum('ij,j->i',keys,query,dtype=np.float64)


def walk(index,query,width,cap):
    """Beam first. Reopen deepest rejected parents, highest score first within depth."""
    path,rows = index
    trace,values,queue = [],[],[]
    keep = np.array([0])

    def visit(depth,active):
        leaf = depth==len(path)
        vals = scores(query,path[depth-1][1][active])
        assert np.isfinite(vals).all()
        values.extend(vals)
        trace.extend((depth,node,rows[node] if leaf else -1) for node in active)
        return vals

    for depth,(children,_) in enumerate(path,1):
        active = children[keep].ravel()
        active = active[active>=0]
        vals = visit(depth,active)
        order = np.lexsort((active,-vals))
        keep = active[order[:width]]
        if depth<len(path):
            for j in order[width:]:
                heappush(queue,(-depth,-vals[j],active[j]))

    initial = len(trace)
    assert initial<=cap
    raw = rows[keep]
    while len(trace)<cap:
        assert queue
        neg_depth,_,idx = heappop(queue)
        depth = -neg_depth+1
        children = path[depth-1][0][idx]
        active = children[children>=0][:cap-len(trace)]
        vals = visit(depth,active)
        if depth<len(path):
            for node,v in zip(active,vals,strict=True):
                heappush(queue,(-depth,-v,node))

    assert len(trace)==cap and len({(d,j) for d,j,_ in trace})==cap
    nodes = np.asarray(trace,dtype='i2')
    prices = np.asarray(values,dtype='f8')
    leaves = np.flatnonzero(nodes[:,2]>=0)
    choice = leaves[np.lexsort((nodes[leaves,2],-prices[leaves]))[0]]
    assert 0<=nodes[choice,2]<len(rows)
    return nodes,prices,initial,raw,choice


def select(trees):
    """Select by the already scored exact leaf, then chronological index, then layout order."""
    return min(range(len(trees)),key=lambda j:(-trees[j][1],trees[j][0],j))


def storage(index):
    path,rows = index
    nc = sum(c.nbytes for c,_ in path)
    nk = sum(v.nbytes for _,v in path)
    return np.array([nc,nk,rows.nbytes,sum(len(v) for _,v in path)],dtype='i8')


def route(keys,queries,positions,borders):
    """Route without cue labels, prompt variants, placement identifiers or answers."""
    pieces = []
    for i,(start,stop) in enumerate(zip(borders[:-1],borders[1:],strict=True)):
        assert 535<=stop-start<=773 and np.all(np.diff(positions[start:stop])>0)
        x,query = keys[start:stop],queries[i]
        trees = {code:tree.levels(x,mode,seed(code,i)) for code,mode in MODES.items()}
        result = {}
        for policy,arms in POLICIES.items():
            proposed = []
            for arm in arms:
                index = trees[arm[0]]
                assert len(index[0])==10
                nodes,prices,cost,raw,j = walk(index,query,int(arm[1:]),BUDGET//len(arms))
                candidate = nodes[j,2].item()
                proposed.append((candidate,prices[j]))
                result.update({arm+'_nodes':nodes,arm+'_prices':prices,arm+'_initial':cost,
                               arm+'_beam':raw,arm+'_selection':j,arm+'_storage':storage(index),
                               arm+'_proposal':positions[start+candidate]})
            chosen = select(proposed)
            result[policy+'_selection'] = chosen
            result[policy+'_proposal'] = result[arms[chosen]+'_proposal']
        pieces.append(result)
    return {k:np.stack([row[k] for row in pieces]) for k in pieces[0]}


def anchor(keys,queries,positions,borders,saved,original,case):
    """Recover F444's own tie order on its own seeds. Check one full scan on all leaves."""
    prefix = case+'16384_'
    seed0 = 4441+128*(2 if case=='Lead' else 3)
    maxerr = 0.
    for i,(a,b) in enumerate(zip(borders[:-1],borders[1:],strict=True)):
        q,x = queries[i],keys[a:b]
        s = scores(q,x)
        old = original[prefix+'Learned_rank'][a:b]
        maxerr = max(maxerr,float(np.max(np.abs(s-old))))
        assert maxerr<.00001
        winner = original[prefix+'Learned_index'][i,0]
        assert positions[a+s.argmax()]//8==positions[winner]//8
        for kind in tree.ARMS:
            idx = tree.levels(x,kind,seed0+i)
            _,_,n,leaves,_ = walk(idx,q,8,140)
            k = prefix+kind+'_'
            np.testing.assert_array_equal(saved[k+'index'][i],leaves+a)
            assert saved[k+'cost'][i]==n
    return maxerr


def route_digest(record):
    h = hashlib.sha256()
    for key in sorted(record):
        h.update(key.encode())
        h.update(record[key].tobytes())
    return h.hexdigest()
