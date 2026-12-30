"""F384. Choose a reader using forecast strength on the same four messages."""
import numpy as np
import arrange_head as task
import ordering_probe as order

BOTH=('Contiguous','Gap')
MIX=np.linspace(0.,1.,21)


def path(edges):
    return np.sort(edges[:,task.PATHS[:,:-1],task.PATHS[:,1:]],axis=2).sum(2)


def center(a):
    return a-a.mean(1,keepdims=True)


def mix(x,y,t,a,b):
    return (t/a)*center(x)+((1-t)/b)*center(y)


def fit(pilot):
    def join(k):return np.concatenate([pilot[j][k] for j in BOTH])
    x,y,q=map(join,('local','link','perm'))
    assert len(x)==len(y)==len(q) and len(x)%2==0
    h=x.max(1)
    candidates=np.r_[np.unique(h),np.nextafter(h.max(),np.inf)]
    correct=np.arange(len(h))<len(h)//2
    accuracy=((h[:,None]>=candidates)==correct[:,None]).mean(0)
    threshold=float(candidates[accuracy.argmax()])
    a,b=[float(np.sqrt((center(z)**2).mean())) for z in (x,y)]
    assert min(a,b)>0
    hits=np.array([task.mark(mix(x,y,t,a,b),q)[1].mean() for t in MIX])
    return dict(threshold=threshold,accuracy=float(accuracy.max()),local=a,link=b,
                weight=float(MIX[hits.argmax()]),exact=hits.tolist())


def use(local,link,policy):
    mask=local.max(1)>=policy['threshold']
    def merged(t):return mix(local,link,t,policy['local'],policy['link'])
    return dict(Split=local,Link=link,Switch=np.where(mask[:,None],local,link),
                Reversed=np.where(mask[:,None],link,local),
                Rotated=np.where(np.roll(mask,1)[:,None],local,link),
                Blend=merged(policy['weight']),Half=merged(.5)),mask


def shuffled(mask):
    index=np.random.default_rng(3841).permutation(mask.size)
    result=mask.copy().ravel()
    result[index]=mask.ravel()[np.roll(index,1)]
    return result.reshape(mask.shape)


def decision(accuracy,near,far,near_diff,far_diff,delta,lower):
    if (accuracy<.80 or near<.50 or far<.15 or near_diff<-.03 or
            far_diff<-.02 or delta<.02):return 'negative'
    return 'success' if lower>0 else 'inconclusive'


def assess(rows,policy):
    outputs,masks={},{}
    for k,d in rows.items():
        outputs[k],masks[k]=use(d['local'],d['link'],policy)
    m=np.stack([masks[k] for k in BOTH])
    for j,(name,chosen) in enumerate(zip(BOTH,shuffled(m),strict=True)):
        t=outputs[name]
        t['Shuffled']=np.where(chosen[:,None],t['Split'],t['Link'])
        t['Flag']=t['Split' if j==0 else 'Link']
    rates,hit={},{}
    for k,table in outputs.items():
        rates[k],hit[k]={},{}
        for j,z in table.items():rates[k][j],hit[k][j]=task.mark(z,rows[k]['perm'])
        hit[k]['Either']=hit[k]['Split']|hit[k]['Link']
    agg={j:np.mean([hit[k][j] for k in BOTH],axis=0) for j in hit['Gap']}
    effects={j:order.interval(agg['Switch']-v) for j,v in agg.items() if j!='Switch'}
    gaps={k:order.interval(hit[k]['Switch'].astype(float)-hit[k]['Flag']) for k in BOTH}
    accuracy=float(np.mean(m==np.array([[True],[False]])))
    checks=[effects[j] for j in ('Split','Link','Shuffled')]
    verdict=decision(accuracy,*[float(hit[k]['Switch'].mean()) for k in BOTH],
                  *[gaps[k]['mean'] for k in BOTH],min(v['mean'] for v in checks),
                  min(v['ci95'][0] for v in checks))
    return dict(rates=rates,usage={k:float(v.mean()) for k,v in masks.items()},
                decision=verdict,accuracy=accuracy,averages={k:float(v.mean()) for k,v in agg.items()},
                effects=effects,gaps=gaps,either={k:float(v['Either'].mean()) for k,v in hit.items()})


def controls():
    args=[.80,.50,.15,-.03,-.02,.02,.001]
    assert decision(*args)=='success'
    for j in range(len(args)):
        bad=args.copy()
        bad[j]-=.002
        assert decision(*bad)==('negative' if j<6 else 'inconclusive')
    samples=np.arange(24*24,dtype='f8').reshape(24,24)
    y=np.roll(samples,-1,1)
    rows={k:dict(local=samples-i*1000,link=y,perm=task.PATHS) for i,k in enumerate(BOTH)}
    p=fit(rows)
    assert p['threshold']==23 and p['accuracy']==1
    t,active=use(samples,y,p)
    assert active.all()
    np.testing.assert_array_equal(t['Switch'],samples)
    np.testing.assert_allclose(mix(samples,y,0,1,1),center(y))
    np.testing.assert_allclose(mix(samples,y,1,1,1),center(samples))
    assert not use(samples-1000,y,p)[1].any()
    same=fit(dict.fromkeys(BOTH,rows['Gap']))
    assert same['threshold']==-977 and same['accuracy']==.5
    out=shuffled(samples)
    assert (out!=samples).all()
    np.testing.assert_array_equal(np.sort(out.ravel()),samples.ravel())
