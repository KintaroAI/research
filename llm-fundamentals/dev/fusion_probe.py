"""F385. Test fixed combinations against the best individual address score."""
import numpy as np

import alias_lookup as base
import fusion_tree as branch

BASE=('Paired','TFIDF')
MIX=('Fusion','Switch')
NAMES=(*BASE,*MIX,'Shuffled','Nearest','Tree')
eq=np.testing.assert_array_equal


def standard(s):
    center=s-s.mean(-1,keepdims=True)
    sd=s.std(-1,keepdims=True)
    return np.divide(center,sd,out=np.zeros_like(center),where=sd>0)


def combine(paired,lexical):
    low=base.difficulty(lexical)
    fusion=(standard(paired)+standard(lexical))/2
    return fusion,np.where(low[...,None],paired,lexical),low


def compare(x,y):
    return dict(rescues=int((x&~y).sum()),damage=int((y&~x).sum()))


def events(data,t,perms,n):
    out={k:[] for k in ('Paired','TFIDF','Nearest','Shuffled','tree','leaves','dot')}
    for e in range(12):
        c=np.tile(np.arange(24),(64,1)) if n==24 else t['ctx'][0,e%6,:,:n]
        ix=(c,np.arange(64)[:,None])
        demos,q,tag,wrong=[t[k][e,0] for k in ('support','query','addresses','noise')]
        key=data['key'][ix].mean(1,dtype=float)
        counts=base.text_counts(data['hidden'][ix],demos)
        p,nearest=base.address(key,demos,q,tag)
        out['Paired'].append(p)
        out['TFIDF'].append(base.address(counts,demos,q,tag)[0])
        out['Nearest'].append(nearest)
        out['Shuffled'].append(base.address(key,demos,q,wrong)[0])
        # Build the tree before any access to its tags.
        y=key-key[demos].mean(0)
        u=base.unit(y[demos])
        tree=branch.hierarchy(u)
        dot=base.unit(y[q])@u.T
        out['tree'].append(tree)
        out['dot'].append(dot)
        out['leaves'].append(branch.route(dot,tree,perms[e]))
    z={k:np.stack(rows) for k,rows in out.items()}
    z['Fusion'],z['Switch'],z['low']=combine(z['Paired'],z['TFIDF'])
    for k in NAMES[:-1]:
        z[k+'-pred']=base.decide(z[k])[0]
    selected=t['addresses'][np.arange(12)[:,None,None],0,z['leaves']]
    z['Tree-pred'],z['random']=selected[:,:,0],selected[:,:,1:]
    return z


def summarize(z,t):
    truth=t['expected'][:,0]
    q=t['query'][:,0]
    low=z['low']
    hits={k:z[k+'-pred']==truth for k in NAMES}
    random=z['random']==truth[:,:,None]
    random_rates=random.mean((0,1))
    hits['Random']=random.mean(2)
    views={}
    for k,h in hits.items():
        by=lambda mask:float(h[mask].mean())
        views[k]=dict(rate=float(h.mean()),low=by(low),other=by(~low),
                      group=[by(q%32//4==i) for i in range(8)],
                      bank=[by(q//32==j) for j in range(2)])
    changes={k:{b:compare(hits[k],hits[b]) for b in BASE} for k in MIX}
    agree=z['Paired-pred']==z['TFIDF-pred']
    agreement=dict(n=int(agree.sum()),correct=int((agree&hits['Paired']).sum()))
    return dict(views=views,changes=changes,agreement=agreement),hits,random_rates


def resample(hits,t,selected):
    # All comparisons use the same sampled words. Repeated trials are kept together.
    arrays={}
    for k,good in hits.items():
        strata=[]
        for bank in range(2):
            total=np.zeros(32)
            for e,q in enumerate(t['query'][:,0]):
                if q[0]//32==bank:
                    total[q%32]+=good[e]
            strata.append(total[selected[:,0,bank]].sum(1))
        arrays[k]=(strata[0]+strata[1])/384
    best=np.maximum(arrays['Paired'],arrays['TFIDF'])
    for k in MIX:
        arrays[k+'-lead']=arrays[k]-best
    for k in ('Random','Nearest'):
        arrays['Tree-'+k]=arrays['Tree']-arrays[k]
    return arrays


def decide(method,gap,bounds):
    checks=dict(overall=method['rate']>=.25,directions=min(method['bank'])>=.2,
                lead=gap>=.03-1e-12)
    return dict(checks=checks,lead=gap,bounds=bounds,
                decision='negative' if not all(checks.values()) else
                         'success' if bounds[0]>0 else 'inconclusive')


def measure(data,t,perms,selected,n):
    z=events(data,t,perms,n)
    report,hits,random=summarize(z,t)
    means=report['views']
    rates={k:v['rate'] for k,v in means.items()}
    samples=resample(hits,t,selected)
    bounds={k:np.quantile(x,[.025,.975]).tolist() for k,x in samples.items()}
    report['bounds']=bounds
    for k in MIX:
        gap=rates[k]-max(rates[b] for b in BASE)
        report[k]=decide(means[k],gap,bounds[k+'-lead'])
    mean=float(random.mean())
    q95=float(np.quantile(random,.95))
    gap=rates['Tree']-mean
    report['connection']=dict(mean=mean,q95=q95,lead=gap,
                              placement=gap>=.03 and rates['Tree']>q95,
                              versus_nearest=rates['Tree']-rates['Nearest'])
    return report,z,dict(samples,control_rates=random)


def controls():
    branch.controls()
    x=np.ones((32,8))
    eq(standard(x),np.zeros_like(x))
    z=np.eye(8)[np.arange(32)%8]
    y=np.roll(z,1,axis=1)*10+7
    fusion,sw,low=combine(z,7*z+1)
    eq(base.decide(fusion)[0],np.arange(32)%8)
    eq(np.flatnonzero(low),np.arange(11))
    _,sw,low=combine(z,y)
    eq(sw[:11],z[:11])
    eq(sw[11:],y[11:])
    h=dict(rate=.25,bank=[.2,.30])
    assert decide(h,.03,[.01,.1])['decision']=='success'
    for k,v in dict(rate=.249,bank=[.199,.3]).items():
        assert decide(dict(h,**{k:v}),.03,[.01,.1])['decision']=='negative'
    assert decide(h,.029,[.01,.1])['decision']=='negative'
    assert decide(h,.03,[0.,.1])['decision']=='inconclusive'
