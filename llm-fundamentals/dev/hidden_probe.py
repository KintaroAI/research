"""F355. Pilot choice and diagnostics on the same held-out quartets as F349."""
import numpy as np
import hidden_lookup as lookup
from vote_probe import Bootstrap,GRID,cost


def name(rule):
    n,beta=lookup.RULES[rule]
    return f'k{n}b{beta}'


def choose(costs):
    assert costs.shape==(len(lookup.RULES),len(GRID))
    def pick(x):
        weight,rule=np.unravel_index(x.T.argmin(),x.T.shape)
        return dict(weight=GRID[weight],rule=int(rule),policy=name(rule))
    return dict(grid=list(GRID),rules=[name(j) for j in range(len(lookup.RULES))],
                costs=costs.tolist(),Tuned=pick(costs),Hidden10=pick(costs[:1]))


def pilot(reader,mass):
    return choose(np.array([[cost(reader,x,w).mean() for w in GRID] for x in mass[:,:,0].T]))


def verdict(tuned):
    gain,over=tuned['gain'],tuned['over_permuted']
    if tuned['weight']==0 or gain['estimate']<.005 or over['estimate']<=0:
        return 'negative'
    return 'success' if min(gain['ci95'][0],over['ci95'][0])>0 else 'inconclusive'


def groups(length):
    return dict(short=length<=1,middle=(length>=2)&(length<=3),long=length>=4,exact=length==16)


def summarize(bootstrap,reader,bins,share,w,control):
    a,b=[cost(reader,x,w) for x in share.T]
    sub={k:[float(a[mask].mean()),float(b[mask].mean())] if mask.any() else []
         for k,mask in bins.items()}
    return dict(weight=w,bits=[float(a.mean()),float(b.mean())],any=(share>0).mean(0).tolist(),
                mean=share.mean(0).tolist(),gain=bootstrap(reader-a),over_permuted=bootstrap(b-a),
                groups=sub,compare={k:bootstrap(x-a) for k,x in control.items()})


def test(reader,mass,choices,original,ids):
    bootstrap=Bootstrap(original['quartets'])
    bins=groups(original['Literal'][:,0])
    controls={k:cost(reader,original['votes_'+k][:,0],.01) for k in ('Float','Literal')}
    selected={}
    for method in ('Hidden10','Tuned'):
        item=choices[method]
        selected[method]=dict(policy=item['policy'],**summarize(
            bootstrap,reader,bins,mass[:,item['rule']],item['weight'],{}))
    fixed={}
    for j in range(len(lookup.RULES)):
        fixed[name(j)]=summarize(bootstrap,reader,bins,mass[:,j],.01,controls)
    overlap=(original['Float'][:,:,None]==ids[:,None,:10]).sum((1,2))/10
    return dict(decision=verdict(selected['Tuned']),selected=selected,fixed=fixed,
                reader=float(reader.mean()),overlap=bootstrap(overlap),
                counts={k:int(mask.sum()) for k,mask in bins.items()})
