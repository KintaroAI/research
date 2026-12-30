"""F334. Rank IDs on balanced familiar words and test their selective use on F330."""
import numpy as np

from breadth_probe import delta,interval,TOL,votes
from referent_probe import LABELS,FRESH,FAMILIAR,brief,search

SIZES=(1,2,4,8)
PREFIXES=('P','C')
GROUP=np.arange(8)
EXAMPLE=np.arange(768)
NEW_LABELS=np.arange(32)//4


def select(support,words):
    """Prevalence P and consistency C use exact integer numerators."""
    assert support.shape==(768,512) and words.shape==(768,)
    key=4*LABELS+words
    assert np.array_equal(np.bincount(key),np.full(32,24))
    hits=np.zeros((32,512),dtype='i4')
    np.add.at(hits,key,support)
    hits=hits.reshape(8,4,512)
    inside=hits.sum(1)
    outside=inside.sum(0)-inside
    # P uses denominator 672. C uses 1344, with half its positive weight on the minimum.
    criteria={'P':7*inside-outside,'C':7*inside+28*hits.min(1)-2*outside}
    return {k:np.argsort(-v,axis=1,kind='stable')[:,:8] for k,v in criteria.items()}


def prototype(support,x):
    """One vector per group, with no target examples used to shift the center."""
    def normalize(a):
        norm=np.linalg.norm(a,axis=-1,keepdims=True)
        assert np.isfinite(a).all() and (norm>0).all()
        return a/norm
    mean=support.reshape(96,8,512).mean(0,dtype='f8')
    reference=normalize(mean)
    return np.stack([normalize(layer.astype('f8'))@reference.T for layer in x])


def signals(raw,selected):
    return raw[...,selected].sum(-1,dtype='i4')


def preference(x):
    """One value per context and detector, averaging four by 28 paired words."""
    assert x.shape==(32,768,8)
    out=np.empty((768,8))
    for g in range(8):
        pos=NEW_LABELS==g
        channel=x[:,:,g]
        diff=channel[pos,None,:]-channel[None,~pos,:]
        assert diff.shape==(4,28,768)
        out[:,g]=((diff>TOL)+.5*(np.abs(diff)<=TOL)).mean((0,1))
    return out


def assess(scores,scale=1):
    assert scores.shape==(66,768,8)
    weights=votes(scores)
    natural,neutral=weights[:2,EXAMPLE,LABELS]
    classification=dict(natural=brief(natural),neutral=brief(neutral))
    activation={}
    for key,sl in (('fresh',FRESH),('familiar',FAMILIAR)):
        true=weights[sl][np.arange(32),:,NEW_LABELS]
        classification[key]=interval(true.mean(0))
        classification[key]['by_word']=true.mean(1).tolist()
        activation[key]=(scores[sl].mean(1).T/scale).tolist()
    pairs=preference(scores[FRESH])
    classification['pair']=interval(pairs)
    classification['pair']['families']=pairs.mean(0).tolist()

    groups=[]
    for g in range(8):
        belongs=LABELS==g
        words=NEW_LABELS==g
        hits=scores[0,:,g]
        related=hits[belongs].mean()/scale
        unrelated=hits[~belongs].mean()/scale
        control=scores[1,:,g].mean()/scale
        fresh=np.array(activation['fresh'][g])
        foreign=np.where(words,-np.inf,fresh).argmax()
        high=fresh[foreign]
        baseline=fresh[~words].mean()
        n=int((fresh[words]>max(control,baseline)+TOL).sum())
        strict=int((fresh[words]>high+TOL).sum())
        groups.append(dict(natural=float(related),other=float(unrelated),neutral=float(control),
                           insertion=float(baseline),strongest=int(foreign),peak=float(high),words=n,
                           strict=strict,transfer=bool(n>=3 and related>unrelated+TOL)))
    return dict(classification=classification,activation=activation,groups=groups,
                families=sum(item['transfer'] for item in groups),
                strict=sum(item['strict'] for item in groups))


def matched(counts,ids):
    """Controls are distinct within each group, excluding all of this readout's selected IDs."""
    unavailable=set(ids.ravel())
    subset=set(range(len(counts)))-unavailable
    control=np.empty_like(ids)
    for g,group in enumerate(ids):
        remaining=subset.copy()
        for j in sorted(range(len(group)),key=lambda j:(-int(counts[group[j]]),group[j])):
            target=int(counts[group[j]])
            chosen=min(remaining,key=lambda k:(abs(target-int(counts[k])),k))
            control[g,j]=chosen
            remaining.remove(chosen)
    return control


def effects(intact,erased):
    loss=intact[None,:]-erased
    own=loss[LABELS,EXAMPLE]
    other=(loss.sum(0)-own)/7
    return dict(own=interval(own),other=interval(other),specific=interval(own-other),
                by_group=loss.reshape(8,96,8).mean(1).tolist())


def deletion(x,selected):
    counts=x.sum(0,dtype='i4')
    controls=matched(counts,selected)
    intact=search(x)
    direct=effects(intact,np.stack([search(x,group) for group in selected]))
    baseline=effects(intact,np.stack([search(x,group) for group in controls]))
    mismatch=np.abs(counts[selected]-counts[controls]).mean()/768
    return dict(intact=brief(intact),selected=selected.tolist(),controls=controls.tolist(),
                counts=counts[selected].tolist(),control_counts=counts[controls].tolist(),
                mismatch=float(mismatch),erased=direct,matched=baseline,
                excess=delta(direct['specific'],baseline['specific']))


def condition(raw,selected):
    result=assess(signals(raw,selected),selected.shape[1])
    result['deletion']=deletion(raw[0],selected)
    return result


def verdict(views):
    adj=views['Adjacent']
    ref=adj['C4']
    c=ref['classification']
    gaps={}
    for name,left,right in (('combined','C4','P1'),('size','P4','P1'),('rule','C4','P4')):
        a,b=(adj[k]['classification'] for k in (left,right))
        gaps[name]={k:delta(a[k],b[k]) for k in ('natural','fresh','pair')}
    controls={k:delta(c['natural'],views[k]['C4']['classification']['natural'])
              for k in ('Initial','Rotated')}
    controls['neutral']=delta(c['natural'],c['neutral'])
    transfer=dict(breadth=ref['families']>=4,
                  **{k:v['ci95'][0]>0 for k,v in {**gaps['combined'],**controls}.items()})
    extra=all(q['ci95'][0]>0 for q in gaps['rule'].values())
    erase=ref['deletion']
    capacity=dict(own=erase['erased']['own']['ci95'][0]>0,
                  specific=erase['erased']['specific']['ci95'][0]>0,excess=erase['excess']['ci95'][0]>0)
    balance=erase['mismatch']<=.02
    decision='negative'
    if all(transfer.values()):
        if not balance:
            decision='inconclusive'
        elif all(capacity.values()):
            decision='success'
    return dict(gaps=gaps,controls=controls,transfer=transfer,incremental=extra,
                use=capacity,balanced=balance,decision=decision)
