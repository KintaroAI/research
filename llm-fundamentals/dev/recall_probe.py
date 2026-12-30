"""F329. Route from observed records and one suffix forecast. Score only after choices bind."""
import numpy as np
import suffix_probe as prev
from recall_panel import BLANK

FIXED = ('First','Middle','Recent')
CONTROLS = (*FIXED,'Random','Count','Capital','FirstCap','Frequency','Rarity','Intro','Trigram','Swap')
eq=np.testing.assert_array_equal


def panel(x,rows,pilot):
    ix=np.array([r['pilot']==pilot for r in rows])
    address=np.array([r['cue']//64 for r in rows])[ix]
    kind=np.array([r['kind'] for r in rows])[ix]
    n=32 if pilot else 256
    eq(address,np.repeat([2,1,0],n))
    assert all(np.array_equal(part,kind[:n]) for part in np.split(kind,3))
    return x['history'][ix],x['target'][ix],address,kind


def priority(n,pairs=0):
    """Identical random tie priorities on both spellings of a name."""
    rng=np.random.default_rng(3291)
    x=rng.permuted(np.tile(np.arange(3),(n+pairs,1)),axis=1)
    return np.concatenate((x[:n],x[n:].repeat(2,axis=0)))


def exchange(suffix,pieces):
    def visible_class(ids):
        end=b''.join(pieces[i] for i in ids).rstrip()[-1:]
        if end in (b'.',b'!',b'?'):
            return 0
        return 1 if end in (b',',b':',b';') else 2
    n=len(suffix)
    assert n%2==0 and suffix.shape[1]==96
    kinds=np.array([visible_class(x) for x in suffix])
    tie=np.random.default_rng(3292).permutation(n)
    pairs=np.lexsort((tie,kinds)).reshape(-1,2)
    switch=np.empty(n,dtype='i8')
    switch[pairs]=pairs[:,::-1]
    eq(switch[switch],np.arange(n))
    assert (switch!=np.arange(n)).all()
    return switch,pairs,kinds


def starts(history,pieces):
    locations=np.full((len(history),2),2,dtype='i8')
    for i,x in enumerate(history):
        chunks=[pieces[k] for k in x]
        blank=list(BLANK.finditer(b''.join(chunks)))
        if blank:
            pos=np.searchsorted(np.cumsum(list(map(len,chunks))),blank[-1].end(),side='right')
            locations[i]=np.minimum(2,(pos+np.array([0,2]))//64)
    return locations


def distribution(raw):
    """Unpack BF16 next-token logits, normalize in FP64."""
    assert raw.dtype==np.dtype('<u2') and raw.ndim==2 and raw.shape[1]==10000
    z=(raw.astype('<u4')<<16).view('<f4').astype('f8')
    assert np.isfinite(z).all()
    z-=z.max(1,keepdims=True)
    np.exp(z,out=z)
    z/=z.sum(1,keepdims=True)
    assert z.min()>0
    return z


def values(prob,blocks,mask):
    """Sum only observed candidate probabilities. Each token ID occurs at most once."""
    n=len(blocks)
    assert blocks.shape==mask.shape==(n,3,64) and len(prob)==n
    rows=prob[np.arange(n)[:,None,None],blocks]*mask
    return rows.sum(-1),rows.max(-1)


def lexical(history,lex,mask):
    blocks,suffix=prev.split(history)
    cap=(lex.kind[blocks]==2)&mask
    pos=cap.reshape(len(history),192)
    earliest=np.where(pos.any(1),pos.argmax(1)//64,2)
    prior=lex.freq[blocks]
    rarity=np.log2((lex.freq.sum()+len(lex.freq))/(prior+1))
    ranks=dict(Count=mask.sum(-1),Capital=cap.sum(-1),Frequency=(prior*mask).sum(-1),
               Rarity=(rarity*mask).sum(-1),Trigram=prev.char3(blocks,suffix,lex.surface))
    assigned=dict(FirstCap=earliest,Intro=prev.intro(history,lex.surface))
    return ranks,assigned


def rank(history,raw,lex,tie,swap):
    """Only observations, frozen tables, deterministic ties and a swap flag enter."""
    blocks,suffix=prev.split(history)
    n=len(history)
    mask=lex.mask(history)
    assert np.isfinite(tie).all() and tie.shape==(n,3)
    signals,chosen=lexical(history,lex,mask)
    prob=distribution(raw)
    mass,peak=values(prob,blocks,mask)
    signals.update(Mass=mass,Peak=peak)
    details=dict(mask=mask,tie=tie)
    if swap:
        switch,pairs,classes=exchange(suffix,lex.surface)
        signals['Swap']=values(prob[switch],blocks,mask)[0]
        details.update(switch=switch,pairs=pairs,classes=classes)
    else:
        loc=starts(history,lex.surface)
        chosen.update(Start=loc[:,0],Start2=loc[:,1])
    for method,scores in signals.items():
        chosen[method]=prev.ranking(scores,tie)
    for i,name in enumerate(FIXED):
        chosen[name]=np.full(n,i,dtype='i8')
    assert all(x.shape==(n,) and x.min()>=0 and x.max()<3 for x in chosen.values())
    return dict(**details,**signals),chosen


def decision(results):
    decision='success'
    assert set(results)==set(CONTROLS)
    for entry in results.values():
        assert set(entry)=={'address','bits'}
        for value in entry.values():
            if value['estimate']<=0:
                return 'negative'
            if value['ci95'][0]<=0:
                decision='inconclusive'
    return decision


def threshold_checks():
    def check(a,b,outcome):
        fixed=dict(estimate=.1,ci95=[.01,.2])
        table={k:dict(address=fixed,bits=fixed) for k in CONTROLS}
        for key in CONTROLS:
            for metric in ('address','bits'):
                table[key][metric]=dict(estimate=a,ci95=[b,.2])
                assert decision(table)==outcome
                table[key][metric]=fixed
    check(.1,.01,'success')
    check(.1,0,'inconclusive')
    check(.1,-.1,'inconclusive')
    check(0,0,'negative')
    check(-.01,-.1,'negative')
    return 5


def comparison(measures,pairs):
    """Resample whole paired exchanges, preserving both directions of dependence."""
    draw=np.random.default_rng(3293).integers(len(pairs),size=(5000,len(pairs)))
    effects={}
    for control in CONTROLS:
        effects[control]={}
        for name,orient in (('address',1),('bits',-1)):
            delta=orient*(measures['Mass'][name]-measures[control][name])
            diffs=delta[pairs].mean(1)
            samples=diffs[draw].mean(1)
            effects[control][name]=dict(estimate=float(delta.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())
    return effects


def primary(signals,choices,readout,address,kind):
    n=len(address)
    def fields(cost,location=None):
        metrics={'bits':cost}
        if location is not None:
            metrics['address']=location
        return metrics
    row=np.arange(n)
    cost=readout['fixed']
    outcomes={k:fields(cost[row,selected],(address==selected).astype('f8')) for k,selected in choices.items()}
    outcomes.update(Random=fields(cost.mean(1),np.full(n,1/3)),
                    Located=fields(cost[row,address],np.ones(n)),
                    Full=fields(readout['full']),Suffix=fields(readout['suffix']))
    groups={'all':row,'near':row[address==2],'middle':row[address==1],'far':row[address==0],
            'lower':row[kind==1],'capital':row[kind==2]}
    results={group:{name:{k:float(y[ix].mean()) for k,y in rec.items()}
                    for name,rec in outcomes.items()} for group,ix in groups.items() if len(ix)}
    stats=comparison(outcomes,signals['pairs'])
    exchange=(signals['classes']!=signals['classes'][signals['switch']])
    return dict(arms=results,vs_controls=stats,decision=decision(stats),cross_class=int(exchange.sum()//2),
                counts={g:len(ix) for g,ix in groups.items()})


def gather(fixed,address,n):
    """Read cached F325 outputs after inference, using the actual per-edit choices."""
    t=len(address)-n
    arrays={}
    for field in ('cost','pred'):
        bank=np.stack([fixed[k][field] for k in FIXED],axis=1)
        arrays[field]=bank[np.arange(n),address[:n]]
    scores=np.stack([fixed[k]['names'].reshape(-1,2) for k in FIXED],axis=1)
    arrays['names']=scores[np.arange(t),address[n:]].reshape(-1,2,2)
    return arrays


def transfer(signals,choices,fixed,targets,cues,history,labels):
    arms={}
    dest={}
    n=len(targets)
    for k,arr in choices.items():
        value=gather(fixed,arr,n)
        arms[k],dest[k]=prev.report([value],targets,cues,[arr])
    arms['Random'],_=prev.report([fixed[k] for k in FIXED],targets,cues,[choices[k] for k in FIXED])
    delta={k:prev.interval(x-dest['Recent'][k],3 if k in ('wins','stable') else 1)
           for k,x in dest['Mass'].items()}
    old=history[n:,:192]
    g=cues.repeat(2)
    live=signals['mask'][n:].reshape(len(old),192)[np.arange(len(old)),g]
    same=old[np.arange(len(old)),g]==labels.ravel()
    def both(x):
        return int(x.reshape(-1,2).all(-1).sum())
    coverage=dict(eligible=both(live),same_id=both(same),exact=both(live&same))
    return dict(arms=arms,vs_recent=delta,coverage=coverage)
