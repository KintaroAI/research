"""CPU reconstruction of F412 indexes, visited addresses, choices and accounting."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
import audit405
from audit410 import recount

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00400-subword-packetbeam.json'
eq = np.testing.assert_array_equal


def normalized(x):
    norms = np.linalg.norm(x,axis=1)
    out = np.zeros_like(x)
    np.divide(x,norms[:,None],out=out,where=norms[:,None]!=0)
    return out


def construct(keys,kind):
    data = np.asarray(keys,dtype='f8')
    order = np.arange(len(keys),dtype='i8').reshape(1,-1)
    while order.shape[1]>4:
        if kind=='Grouped':
            for node in order:
                base = np.sort(node)
                x = data[base]
                left = x[np.argmin(x@x.mean(axis=0))]
                right = x[np.argmin(x@left)]
                for step in range(5):
                    rank = np.lexsort((base,-(x@(left-right))))
                    if step<4:
                        halves = x[rank].reshape(2,len(node)//2,-1)
                        left,right = normalized(halves.mean(1))
                node[:] = base[rank]
        order = order.reshape(2*len(order),-1)
    eq(np.sort(order.ravel()),np.arange(len(keys)))
    # Heap order, 1-based. Sum original descendants before normalizing each level.
    tree = np.empty((2*len(order),keys.shape[1]),dtype='f8')
    tree[len(order):] = data[order].sum(1)
    for parent in range(len(order)-1,0,-1):
        tree[parent] = tree[2*parent]+tree[2*parent+1]
    return order.astype('<u2'),normalized(tree[2:]).astype('<f2')


def cost(n,width):
    active = 1
    visited = 0
    while n>4:
        visited += 2*active
        active = min(2*active,width)
        n //= 2
    return visited,active*4


def visit(keys,q,index,b):
    """Rebuild the restricted sets. Hash every node and every packet actually visited."""
    layout,rows = index
    bank = np.asarray(keys,dtype='f8')
    summaries = np.asarray(rows,dtype='f8')
    trace = sha256()
    choices = []
    expected = cost(len(bank),b)
    for start in range(0,len(q),128):
        query = q[start:start+128].astype('f8')
        loc = np.ones((len(query),1),dtype='i4')
        route = []
        while loc[0,0]<len(layout):
            nodes = np.repeat(2*loc,2,axis=1)
            nodes[:,1::2] += 1
            scores = np.einsum('ik,ijk->ij',query,summaries[nodes-2])
            route.append(nodes)
            order = np.argsort(-scores,axis=1,kind='stable')[:,:b]
            loc = np.take_along_axis(nodes,order,axis=1)
        entered = np.column_stack(route)
        assigned = layout[loc-len(layout)].reshape(len(query),-1)
        assigned.sort(1)
        assert (entered.shape[1],assigned.shape[1])==expected
        trace.update(np.column_stack([entered,assigned]).astype('<u2').tobytes())
        scores = np.einsum('ik,ijk->ij',query,bank[assigned])
        select = np.argsort(-scores,axis=1,kind='stable')[:,:16]
        choices.append(np.take_along_axis(assigned,select,axis=1))
    return np.vstack(choices),trace.hexdigest()


def choose(short,q,key,q2,children):
    result = np.empty((len(short),2),dtype='i8')
    for start in range(0,len(short),256):
        sl = slice(start,start+256)
        pos = short[sl]
        score = np.einsum('ik,ijk->ij',q[sl].astype('f8'),key[pos].astype('f8'))
        child = np.einsum('ik,ijlk->ijl',q2[sl].astype('f8'),children[pos].astype('f8')).max(2)
        for j,values in enumerate((score+child,child)):
            result[sl,j] = pos[np.arange(len(pos)),values.argmax(1)]
    return result


def comparison(result,observations,dense):
    primary = observations['Grouped16']
    panels = [(primary,observations['Arrival16']),(primary,dense),(observations['GroupedChild'],primary)]
    delta = np.column_stack([x.astype(int)-y for x,y in panels])
    stories = delta.reshape(-1,8,6).sum(1)
    n = len(stories)
    rng = np.random.default_rng(4121)
    draws = [stories[rng.choice(n,n,replace=True)].sum(0) for _ in range(5000)]
    bands = np.vstack([stories.sum(0),np.percentile(draws,[2.5,97.5],axis=0)])/(8*n)
    for i,title in enumerate(('Arrival','Dense','ChildMinusSum')):
        eq(result['paired'][title+'Place'],bands[:,2*i])
        eq(result['paired'][title+'Joint'],bands[:,2*i+1])
    checks = dict(cost=result['search']['Grouped16']['total']<=512,retained=2*primary[:,1].sum()>=dense[:,1].sum(),
                  place=bands[1,0]>0,joint=bands[1,1]>0)
    assert result['checks']==checks
    assert result['decision']==('success' if all(checks.values()) else 'negative')


def audit(out,f257,f348,f357,f367,f381,f398,f405,f410):
    cfg = load(out/'setup.json')
    assert cfg['f410']==digest(f410/'verified.json') and cfg['f405']==digest(f405/'verified.json')
    assert cfg['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    q,truth,old = audit405.evidence(f405,f257,f348,f357,f367,f381,f398)
    assert old['decision']=='success'
    reference = load(f410/'verified.json')
    assert reference==load(f410/'scores.json') and reference['setup']==digest(f410/'setup.json')
    assert reference['decision']=='success' and reference['raw']==digest(f410/'results.npz')
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    n = len(q)
    at = np.arange(n)
    unique = audit405.exact_keys(q)[1]==1
    assert n==r['queries']==65536 and unique.sum()==r['unique']
    with np.load(f405/'Hybrid.npz') as z:
        key,ask = z['key'],z['query']
    with np.load(f398/'Hybrid-audit.npz') as z:
        decoded = z['pred'].reshape(n,16)[:,8:]
    with np.load(f410/'results.npz') as z:
        query,children = z['query'],z['children']
        exact = z['shortlist'][:,:16]
        row,dense = recount(z['Sum16Address'],z['Sum16Words'],truth,q,unique)
        assert r['dense']==row==reference['rows']['Sum16']
    hits = {}
    for kind in ('Grouped','Arrival'):
        filename = kind+'.npz'
        assert digest(out/filename)==r['raw'][filename]
        layout,parents = construct(key,kind)
        assert r['memory'][kind]==dict(layout=layout.nbytes,parents=parents.nbytes,keys=key.nbytes,
                                       wire=(f398/'Hybrid.bin').stat().st_size)
        with np.load(out/filename) as z:
            eq(z['layout'],layout)
            eq(z['parents'],parents)
            for width in (4,16,64):
                tag = kind+str(width)
                shortlist,trace = visit(key,ask,(layout,parents),width)
                eq(shortlist,z[tag+'Short'])
                parents_used,packets = cost(len(key),width)
                offered = (shortlist==at[:,None]//4).any(1).sum()
                overlap = sum((shortlist==exact[:,j,None]).sum() for j in range(16))
                assert r['search'][tag]==dict(internal=parents_used,packet=packets,child=32,
                                             total=parents_used+packets+32,trace=trace,overlap=overlap,included=offered)
                selected = choose(shortlist,ask,key,query,children)
                for j,name in enumerate([tag,kind+'Child'] if width==16 else [tag]):
                    first = selected[:,j]
                    scores = z[name+'Scores']
                    assert scores.shape==(n,2,2) and np.isfinite(scores).all()
                    values = 20*np.einsum('ijk,ik->ij',children[first].astype('f8'),query.astype('f8'))
                    np.testing.assert_allclose(scores[:,0],values,atol=1e-5,rtol=0)
                    turns = (scores[:,:,1]>scores[:,:,0]).astype('i8')
                    loc = first*4+turns[:,0]*2+turns[:,1]
                    eq(loc,z[name+'Address'])
                    eq(decoded[loc],z[name+'Words'])
                    row,hit = recount(loc,decoded[loc],truth,q,unique)
                    data = np.bincount(2*dense[:,1].astype(int)+hit[:,1],minlength=4)
                    row.update(common=data[3],gained=data[1],lost=data[2])
                    assert row==r['rows'][name]
                    hits[name] = hit
                print(tag,'all paths checked',flush=True)
    comparison(r,hits,dense)
    print('F412 CPU audit passed',len(hits),'reads',n,'queries',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10
    audit(*map(Path,sys.argv[1:]))
