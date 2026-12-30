"""F325. Selection from observed text only. Keep labels and addresses with the scorer."""
import re

import numpy as np


DECISIONS = ('Guard','Sign','Float','Trigram','Intro','Likelihood')
FIXED = ('First','Middle','Recent')
METRICS = ('wins','natural','unrelated')
TITLE = re.compile(rb'\b(?:named|called)\s+([A-Za-z]+)\b', re.I)


def fold(rows,packet,pilot):
    """Independent pilot and evaluation examples. Locations index chronological 64s."""
    m=len(rows['names'])
    assert m in (3*136,3*104,3*72) and len(rows['text'])==2112
    ix=(np.arange(m)%(m//3)<8)==pilot
    it=(np.arange(2112)%1056<32)==pilot
    text=packet['text'][it]
    context,labels=[packet[k][ix] for k in ('context','answers')]
    cues=np.array([287-r['gap'] for r in rows['names']])[ix]
    assert np.array_equal(np.bincount(cues//64),np.full(3,len(cues)//3))
    assert np.array_equal((context[:,0]!=context[:,1]).sum(1),np.ones(len(cues)))
    assert np.array_equal((context[:,0]!=context[:,1]).argmax(1),cues)
    assert text.shape==(64 if pilot else 2048,320)
    return (np.concatenate((text[:,:288],context.reshape(-1,288))),
            text[:,288:].copy(),labels,cues)


def split(history):
    assert history.ndim==2 and history.shape[1]==288
    return history[:,:192].reshape(-1,3,64).copy(),history[:,192:].copy()


def priorities(n,m):
    # Pair grouping provides only identical tie priorities. No position signal.
    rng=np.random.default_rng(3253)
    x=rng.permuted(np.tile(np.arange(3),(n+m,1)),axis=1)
    return np.concatenate((x[:n],np.repeat(x[n:],2,axis=0)))


def char3(blocks,suffix,pieces):
    def bag(x):
        text=b''.join(pieces[i] for i in x).decode('utf8','replace').casefold()
        return {text[j:j+3] for j in range(len(text)-2)}
    scores=np.empty((len(suffix),3))
    for i,query in enumerate(suffix):
        q=bag(query)
        for j,p in enumerate(map(bag,blocks[i])):
            scores[i,j]=len(p&q)/len(p|q)
    return scores


def intro(history,pieces):
    """An informed lexical rule that never receives the candidate spellings."""
    result=np.full(len(history),2,dtype='i8')
    for i,x in enumerate(history):
        chunk=[pieces[j] for j in x]
        found=list(TITLE.finditer(b''.join(chunk)))
        if found:
            token=np.searchsorted(np.cumsum(list(map(len,chunk))),found[-1].start(1),side='right')
            result[i]=min(2,token//64)
    return result


def projection():
    return np.random.default_rng(3252).standard_normal((512,384),dtype='f4')


def key(bits,reference,group):
    """The six query chunks share a validation center. Average before normalization."""
    def vectors(a):
        assert a.dtype==np.uint8 and a.shape[1]==1024
        x=np.ascontiguousarray(a).view('<f2').astype('f8')
        assert np.isfinite(x).all() and np.max(abs(np.linalg.norm(x.reshape(-1,256),axis=1)-1))<.001
        return x
    x=(vectors(bits)-vectors(reference).mean(0)).reshape(-1,group,512).mean(1)
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(norm).all() and norm.min()>0
    return x/norm


def signs(v):
    # Float64 arithmetic for stability. The shared random matrix stores FP32.
    return np.packbits(v@projection().astype('f8')>=0,axis=1)


def signed_scores(p,q):
    assert p.shape==(len(q)*3,48) and q.shape[1]==48
    changed=np.bitwise_xor(p.reshape(-1,3,48),q[:,None])
    return 384-np.unpackbits(changed,axis=2).sum(-1,dtype='i8')


def ranking(scores,priority,margin=0):
    assert np.isfinite(scores).all() and scores.shape==priority.shape
    top=np.lexsort((priority,-scores),axis=1)[:,0]
    if margin:
        wins=scores[np.arange(len(top)),top]-scores[:,2]>=margin
        top=np.where(wins,top,2)
    return top


def pick(bank):
    t=bank['priority']
    choices={
        'Sign':ranking(bank['bits'],t),
        'Guard':ranking(bank['bits'],t,20),
        'Float':ranking(bank['cosine'],t),
        'Trigram':ranking(bank['surface'],t),
        'Intro':bank['intro'],
        'Likelihood':ranking(-bank['price'].sum(-1),t,3),
    }
    for j,name in enumerate(FIXED):
        choices[name]=np.full(len(t),j,dtype='i8')
    assert all(x.shape==(len(t),) and 0<=x.min() and x.max()<3 for x in choices.values())
    return choices


def select(blocks,suffix,addr):
    n=len(suffix)
    assert len(blocks)==n and addr.shape==(n,) and 0<=addr.min() and addr.max()<3
    return np.concatenate((blocks[np.arange(n),addr],suffix),axis=1)


def report(arrays,desired,cues,chosen):
    """Scores group whole edited pairs. For random, average over all three addresses."""
    scores=np.stack([x['names'] for x in arrays])
    views,m,_,_=scores.shape
    assert scores.shape==(views,len(cues),2,2) and np.isfinite(scores).all()
    wins=(scores[:,:,0,0]>scores[:,:,0,1])&(scores[:,:,1,1]>scores[:,:,1,0])
    result=dict(wins=float(wins.sum()/views),by_gap=wins.reshape(views,3,-1).mean((0,2)).tolist())
    metrics={'wins':wins.mean(0)}
    if chosen is not None:
        addr=np.stack([a[-2*m:] for a in chosen]).reshape(views,m,2)
        both=(addr==cues[None,:,None]//64).all(-1)
        stable=addr[:,:,0]==addr[:,:,1]
        assert np.all(~wins|~stable|both)
        result.update(located=float(both.sum()/views),changed=float((~stable).sum()/views),
                      stable_wins=float((wins&stable).sum()/views),
                      by_gap_location=both.reshape(views,3,-1).mean((0,2)).tolist(),
                      older_fraction=float((addr<2).mean()))
        metrics['stable']=(wins&stable).mean(0)
    if 'cost' in arrays[0]:
        for group,ix in zip(('natural','unrelated'),np.split(np.arange(len(desired)),2),strict=True):
            costs=np.stack([x['cost'][ix] for x in arrays])
            assert np.isfinite(costs).all() and costs.min()>=0
            pred=np.stack([x['pred'][ix] for x in arrays])
            measures=dict(bits=float(costs.mean()),first=float(costs[:,:,0].mean()),
                          accuracy=float((pred==desired[ix]).mean()))
            if chosen is not None:
                measures['older_fraction']=float((np.stack([x[ix] for x in chosen])<2).mean())
            result[group]=measures
            metrics[group]=-costs.mean((0,2))
    return result,metrics


def interval(rows,groups):
    """Paired bootstrap by story, stratified by gap for the name panel."""
    assert len(rows)%groups==0
    n=len(rows)//groups
    rng=np.random.default_rng(3254)
    estimates=np.empty(5000)
    for i in range(0,5000,100):
        chosen=rng.integers(n,size=(100,groups,n))+np.arange(groups)[None,:,None]*n
        estimates[i:i+100]=rows[chosen].mean((1,2))
    return dict(estimate=float(rows.mean()),ci95=np.quantile(estimates,[.025,.975]).tolist())


def decision(table):
    floors={'wins':0,'natural':-.01,'unrelated':-.01}
    if all(table[k]['ci95'][0]>v for k,v in floors.items()):
        return 'success'
    if any(table[k]['estimate']<=v for k,v in floors.items()):
        return 'negative'
    return 'inconclusive'


def evaluate(answers,addresses,targets,cues):
    stats,values={},{}
    for name in [*answers,'Random']:
        sources=FIXED if name=='Random' else [name]
        chosen=[addresses[k] for k in sources] if sources[0] in addresses else None
        stats[name],values[name]=report([answers[k] for k in sources],targets,cues,chosen)
    comparisons={}
    for k,entry in values.items():
        if k=='Recent':
            continue
        effects={name:interval(x-values['Recent'][name],3 if name in ('wins','stable') else 1)
                 for name,x in entry.items()}
        if 'natural' in effects:
            effects['decision']=decision(effects)
        comparisons[k]=effects
    assert stats['Suffix']['wins']==0
    return dict(arms=stats,vs_recent=comparisons,decision=comparisons['Guard']['decision'])


def boundary_checks():
    def check(expected,name=(.03,.01),natural=(0.,-.009),unrelated=(.001,-.002)):
        table={k:{'estimate':point,'ci95':[low,.1]} for k,(point,low)
               in zip(METRICS,[name,natural,unrelated],strict=True)}
        assert decision(table)==expected
    check('success')
    check('negative',name=(0,0))
    check('negative',natural=(-.01,-.011))
    check('negative',unrelated=(-.01001,-.02))
    check('inconclusive',natural=(0,-.01))
    check('inconclusive',name=(.01,0))
    return 6
