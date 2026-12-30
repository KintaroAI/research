"""F400. Temporal predecessor reads with the address fixed across name edits."""
import numpy as np

SIZE=24576
COUNT=384
SEARCH=('Tree','Rare')
MODES=('Anchor','Walk','Unrelated','Reverse')
READERS=('Force','Hard','Soft')


def schedule():
    rng=np.random.default_rng(4001)
    coins=rng.integers(2,size=COUNT)
    begin=rng.permutation(COUNT)*64+rng.integers(2,62,size=COUNT)
    home=begin[:,None]+np.arange(3)
    empty=np.ones(SIZE,bool)
    empty[home.ravel()]=False
    filler=rng.permutation(np.flatnonzero(empty))
    address=rng.permutation(SIZE)
    arbitrary=rng.permuted(np.tile(np.arange(3),(COUNT,1)),axis=1)
    sample=np.take_along_axis(filler[:COUNT*3].reshape(-1,3),arbitrary,axis=1)
    return dict(coins=coins,home=home,filler=filler,address=address,sample=sample)


def placement(config,pairs,bgs,swap):
    record=np.empty((SIZE+2,64),dtype='<u2')
    spell=config['coins']^swap
    record[config['home']]=pairs[np.arange(COUNT),spell,:192].reshape(COUNT,3,64)
    record[config['filler']]=bgs[:-2]
    record[-2:]=bgs[-2:]
    return record


def paths(anchor,sample):
    # -2 and -1 deliberately map to the two padding examples.
    walk=anchor[:,None]+np.array([-2,-1,0])
    alt=np.take_along_axis(sample,np.argsort(sample==anchor[:,None],axis=1,kind='stable')[:,:2],axis=1)
    return dict(Anchor=walk[:,2:],Walk=walk,Reverse=walk[:,[1,0,2]],
                Unrelated=np.column_stack((alt,anchor)))


def intervention(addresses,bank,pairs,home):
    # Both versions share the routing decision, all other stories and the query.
    n=len(bank)
    assert n==SIZE+2
    out=np.repeat(bank[addresses][:,None],2,axis=1)
    for k in range(3):
        row,slot=np.where(addresses==home[:,k,None])
        out[row,:,slot]=pairs[row,:,64*k:64*(k+1)]
    return np.concatenate((out.reshape(COUNT,2,-1),pairs[:,:,192:]),axis=2)


def win(logits):
    return (logits[:,0,0]>logits[:,0,1])&(logits[:,1,1]>logits[:,1,0])


def rule(own,diffs,low):
    if own<.20 or min(diffs)<.05:return 'negative'
    return 'success' if min(low)>0 else 'inconclusive'


def interval(x,strata):
    rng=np.random.default_rng(4002)
    ix=np.column_stack([rng.choice(np.flatnonzero(strata==k),size=(5000,128)) for k in range(3)])
    return dict(mean=float(x.mean()),ci=np.quantile(x[ix].mean(1),[.025,.975]).tolist())


def selected(a,name,form,rule,live):
    data=a[name+form]
    use=a[name+'Accept']
    if live:
        j=a['coins'][:,None]^np.arange(2)
        scores=data[j,np.arange(COUNT)[:,None],np.arange(2)]
        gate=use[j,np.arange(COUNT)[:,None]]
    else:
        scores=data[0]
        gate=use[0,:,None]
    if rule=='Force':return scores
    if rule=='Hard':return np.where(gate[:,:,None],scores,a['Suffix'])
    p=np.where(gate,.75,.0625)[:,:,None]
    return np.logaddexp2(scores+np.log2(p),a['Suffix']+np.log2(1-p))


def describe(a):
    place=a['cue']//64
    t=a['home'][np.arange(COUNT),place]
    counts=lambda x:[int(x[place==j].sum()) for j in (2,1,0)]
    result={k:counts(win(a[k])) for k in ('Located','Full','Suffix','Recent')}
    tests,hits={},{}
    for name in SEARCH:
        loc=a[name+'AnchorTime']
        paths0=paths(loc[0],a['sample'])
        hit=hits[name]={}
        row=result[name]=dict(changed=int((loc[0]!=loc[1]).sum()),accepted=counts(a[name+'Accept'][0]),
                padded=int((loc[0]<2).sum()),slots=[counts(loc[0]==a['home'][:,j]) for j in (2,1,0)],
                available=counts((a[name+'Top'][0]==t[:,None]).any(1)))
        for z,addr in paths0.items():
            reached=(addr==t[:,None]).any(1)
            out=row[z]=dict(found=counts(reached))
            for rule_name in READERS:
                for live in [False,True]:
                    w=win(selected(a,name,z,rule_name,live))
                    if not live:assert not (w&~reached).any()
                    out[rule_name+('Live' if live else '')]=counts(w)
                    if rule_name=='Soft' and not live:hit[z]=w
        d={k:interval(hit['Walk'].astype(float)-hit[k],place) for k in ('Anchor','Unrelated','Reverse')}
        effects=[d[j] for j in ('Anchor','Unrelated')]
        status=rule(hit['Walk'].mean(),[v['mean'] for v in effects],[v['ci'][0] for v in effects])
        tests[name]=dict(decision=status,changes=d)
    diff=interval(hits['Tree']['Walk'].astype(float)-hits['Rare']['Walk'],place)
    return dict(result=result,tests=tests,tree_vs_rare=diff,decision=tests['Tree']['decision'])


def controls():
    x=schedule()
    rows=np.arange(COUNT)
    permutation=np.sort(np.r_[x['home'].ravel(),x['filler']])
    np.testing.assert_array_equal(permutation,np.arange(SIZE))
    anchor=x['home'][:,2]
    b=paths(anchor,x['sample'])
    np.testing.assert_array_equal(b['Walk'],x['home'])
    words=np.ones((COUNT,2,288),dtype='u2')
    words[:,1,19]=2
    table=placement(x,words,np.zeros((len(x['filler'])+2,64),dtype='u2'),0)
    np.testing.assert_array_equal(intervention(b['Walk'],table,words,x['home']),words)
    for tag in ['Anchor','Unrelated']:
        values=intervention(b[tag],table,words,x['home'])
        np.testing.assert_array_equal(values[:,0],values[:,1])
    assert rule(.20,[.05],[.01])=='success'
    assert rule(.19,[.05],[.01])==rule(.20,[.04],[.01])=='negative'
    assert rule(.20,[.05],[0])=='inconclusive'
