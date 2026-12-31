"""CPU audit of F532 prices, word/time traversal, decisions and paired uncertainty."""
import sys
from pathlib import Path
import numpy as np
from recsa_partition import levels
from subword_common import HERE,digest,load
eq=np.testing.assert_array_equal


def replay_tree(keys,q,trace,values,width,kind,seed):
    path,idx=levels(keys,kind,seed)
    assert len(trace)==len(values) and len(np.unique(trace,axis=0))==len(trace)
    previous=np.array([0])
    seen=0
    refused=[]
    for depth,(links,vec) in enumerate(path,1):
        active=links[previous].ravel()
        active=active[active>=0]
        subset=slice(seen,seen+len(active))
        eq(trace[subset,1],active)
        assert np.all(trace[subset,0]==depth)
        vals=values[subset]
        order=np.lexsort((active,-vals))
        previous=active[order[:width]]
        if depth!=len(path):
            refused.extend((-depth,-vals[j],active[j]) for j in order[width:])
        seen+=len(active)
    initial=seen
    while seen<len(trace):
        link=min(refused)
        refused.remove(link)
        h=-link[0]
        for j in path[h][0][link[2]]:
            if j<0 or seen==len(trace):
                break
            assert tuple(trace[seen,:2])==(h+1,j)
            if h+1<len(path):
                refused.append((-h-1,-values[seen],j))
            seen+=1
    for h,(_,v) in enumerate(path,1):
        where=trace[:,0]==h
        nodes=trace[where,1]
        np.testing.assert_allclose(v[nodes]@q,values[where],rtol=0,atol=1e-12)
        if h==len(path):
            eq(idx[nodes],trace[where,2])
        else:
            assert np.all(trace[where,2]==-1)
    return idx[previous],initial,np.array([sum(c.nbytes for c,_ in path),sum(v.nbytes for _,v in path),
                                         idx.nbytes,sum(len(v) for _,v in path)])


def routes(terms,question,center,known,idf,i):
    n=len(terms)
    links={}
    for j,row in enumerate(terms):
        for word in set(row.tolist())-{10000}:
            links.setdefault(word,[]).append(j)
    useful={k:l for k,l in links.items() if 1<len(l)<=32}
    offset=(center+n//2)%n
    def priority(tokens,k):
        return sorted(set(tokens.tolist()).intersection(useful),key=lambda w:(-idf[w],w))[:k]
    def weave(groups):
        return [x[j] for j in range(max(map(len,groups),default=0)) for x in groups if len(x)>j]
    random=np.random.default_rng(i+5322).permutation(n).tolist()
    for name in ('Time','Shift','Event','Broken','Query','Random'):
        anchors=offset if name in ('Broken','Shift') else center
        lists=[]
        if name in ('Time','Shift'):
            visit=(a+k for spacing in range(1,n) for k in (-spacing,spacing) for a in anchors if 0<=a+k<n)
        elif name=='Random':
            visit=[]
        else:
            terms0=priority(question,32) if name=='Query' else weave([priority(terms[j],4) for j in anchors])
            lists=[useful[w] for w in terms0]
            visit=weave(lists)
        chosen=dict.fromkeys(known)
        reads=0
        for j in visit:
            reads+=1
            chosen[j]=None
            if len(chosen)==len(known)+140:
                break
        left=140+len(known)-len(chosen)
        fallback=[j for j in random if j not in chosen][:left]
        consumed=random.index(fallback[-1])+1 if left else 0
        yield name,np.array(list(chosen)[len(known):]+fallback),[reads,left,consumed,len(lists)],(
            len(useful),sum(map(len,useful.values())))


def main(out,data):
    setup=load(out/'setup.json')
    report=load(out/'verified.json')
    assert report==load(out/'scores.json')
    assert report['setup']==digest(out/'setup.json') and report['raw']==digest(out/'outputs.npz')
    spec=HERE.parent/'tasks/00520-recsa-follow.json'
    assert setup['spec_sha256']==digest(spec) and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    for m,h in setup['code'].items():
        assert digest(HERE/(m+'.py'))==h
    base=data/'exp_00528/001_openings'
    names=data/'exp_00441/001_locate'
    assert digest(base/'verified.json')==setup['f528']
    assert digest(base/'outputs.npz')==load(base/'verified.json')['raw']
    x=np.load(base/'panel.npz')['cue'][32:]//8
    weight=np.load(names/'pairs.npz')['weights']
    r=dict(np.load(out/'outputs.npz'))
    p=dict(np.load(base/'outputs.npz'))
    for i,(a,b) in enumerate(zip(p['borders'][:-1],p['borders'][1:])):
        q=p['Hard_queries'][i]
        keys=p['Hard_keys'][a:b]
        prior=p['value'][a:b]
        dot=np.einsum('i,ki->k',q,keys,dtype='f8')
        views={}
        for k,m,h in [('G',8,140),('S',8,140),('W',16,280)]:
            trace=r[k+'_nodes'][i]
            prices=r[k+'_prices'][i]
            assert len(trace)==h
            beam,steps,size=replay_tree(keys,q,trace,prices,m,'Shuffle' if k=='S' else 'Group',4825+i)
            eq(beam,r[k+'_beam'][i])
            eq(size,r[k+'_size'][i])
            assert steps==r[k+'_cost'][i]
            views[k]=trace[trace[:,2]>=0,2].astype(int)
        eq(r['G_beam'][i]+a,p['HardGroupRaw'][i])
        sites={'Half':views['G'],'Wide':views['W'],'Parallel':np.r_[views['G'],views['S']]}
        center=r['Half_top'][i,1]
        for arm,idx,cost,counts in routes(p['key'][a:b],p['query'][i],center,views['G'],weight,i):
            eq(counts,r['links'][i])
            eq(idx,r[arm+'_new'][i])
            eq(cost,r[arm+'_cost'][i])
            assert len(idx)==140
            np.testing.assert_allclose(keys[idx].astype('d')@q,r[arm+'_prices'][i],rtol=0,atol=1.e-12)
            sites[arm]=np.r_[views['G'],idx]
        for arm,idx in sites.items():
            valid=sorted(set(idx))
            eq(valid+[-1]*(280-len(valid)),r[arm+'_leaves'][i])
            for k,z in enumerate([dot,dot/.07+prior]):
                order=sorted(valid,key=lambda j:-z[j])[:8]
                eq(order,r[arm+'_top'][i,k])
    print('All 384 search paths, posting lists, budgets and leaf decisions agree.',flush=True)
    choices={}
    samples=np.random.default_rng(5321).choice(192,(5000,192))
    def interval(a,b):
        delta=a.astype(int)-b
        net=(delta[::2]+delta[1::2])[samples].sum(1)
        return [delta.sum(),*np.quantile(net,[.025,.975]),(delta>0).sum(),(delta<0).sum()]
    for arm in sites:
        row=report['arms'][arm]
        def match(suffix,k=None):
            s=r[arm+suffix]
            if k is not None:
                s=s[:,k]
            return (s>=0)&(p['positions'][p['borders'][:-1,None]+s]//8==x[:,None])
        selected=match('_top',1)
        found=match('_leaves').any(1)
        if arm=='Half':
            first=found
        choices[arm]=selected[:,0]
        for k,mask in [('first',choices[arm]),('raw',match('_top',0)[:,0]),
                       ('eight',selected.any(1)),('reached',found)]:
            eq(row[k],[mask.sum(),mask[0::2].sum(),mask[1::2].sum()])
        assert row['scores']==384*(140 if arm=='Half' else 280)
        assert row['fetched']==np.sum(found&~first) and row['unique']==(r[arm+'_leaves']>=0).sum()
        eq(row['net'],interval(choices[arm],choices['Half']))
        if arm+'_cost' in r:
            eq(row['aux'],r[arm+'_cost'].sum(0))
            eq(row['maxima'],r[arm+'_cost'].max(0))
    for arm,against in [('Event',['Wide','Parallel','Query','Broken']),('Time',['Wide','Parallel','Shift'])]:
        row=report['arms'][arm]
        changes={v:interval(choices[arm],choices[v]) for v in against}
        assert changes==row['delta']
        d='success' if min(x[1] for x in changes.values())>0 else 'inconclusive'
        if min(x[0] for x in changes.values())<12:
            d='negative'
        assert d==row['decision']
    assert report['decision']==report['arms']['Event']['decision']
    eq(report['postings'],r['links'].sum(0))
    eq(report['index'],r['G_size'].sum(0))
    print('Paired estimates and verdicts verified.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
