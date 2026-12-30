"""F378. Separate identity, direction, lexical matching and the synthetic pilot."""
import numpy as np

from handoff377_probe import score,vote
from handoff377_panel import VERBS

REL={'Two':('gave','sold','lent'),'Charge':('charged',)}
FORMS=(*VERBS,('charged','paid'))


def pilot(packet,matching):
    z=packet.astype(float).reshape(8,2,256,-1)
    z/=np.linalg.norm(z,axis=-1,keepdims=True)
    mat=z[:,0]@z[:,1].transpose(0,2,1)
    # Compare the known event's two possible assignments in partner presentation order.
    options=np.sort(matching.reshape(8,128,2),axis=2).repeat(2,1)
    hit=vote(np.take_along_axis(mat,options,axis=-1).reshape(-1,2),
             (matching==options[:,:,1]).ravel().astype(int))
    return dict(rate=float(hit.mean()),ties=int((hit==.5).sum()),
                paired=float((hit.reshape(-1,2)==1).all(1).mean()))


def rules(d,read):
    # These diagnostics explicitly parse decoded tokens. None enters a model path.
    observed={k:[] for k in ('Mention','Preposition','Script')}
    for x in read:
        people=x[np.isin(x,d['names'])]
        if not len(people):
            for values in observed.values():
                values.append(-1)
            continue
        reverse=d['prep'][1] in x and len(people)>1
        pay='paid' in d and d['paid'].item() in x and len(people)>1
        observed['Mention'].append(people[0])
        observed['Preposition'].append(people[int(reverse)])
        observed['Script'].append(people[int(reverse or pay)])
    def sim(values):
        v=np.array(values)
        x=v[d['q'],None]
        return ((x>=0)&(x==v[d['r']])).astype(float)
    return {k:sim(v) for k,v in observed.items()}


def meanings(d,x):
    h=vote(score(x,d),d['y'])
    per={v:[float(h[(d['kind']==i)&(d['alt']==j)].mean()) if j!=i else None
            for j in range(3)] for i,(v,_) in enumerate(VERBS)}
    return dict(rate=float(h.mean()),ties=int((h==.5).sum()),by_distractor=per),h


def rates(k,d,hit,keep):
    mask=keep[d['block']]
    h=hit[mask]
    assert len(h)>0 and np.array_equal(mask[::2],mask[1::2])
    strict=lambda y:float((y.reshape(-1,2)==1).all(1).mean())
    v=dict(rate=float(h.mean()),n=len(h),strict=strict(h),ties=int((h==.5).sum()))
    def rate(m):
        x=hit[m&mask]
        assert len(x)
        return float(x.mean())
    v.update(movement=[rate(d['moved']==b) for b in (False,True)])
    if k in REL:
        same,rev=~d['inverse'],d['inverse']
        v.update(direction=[rate(m) for m in (same,rev)],
                 paired=[strict(hit[mask&m]) for m in (same,rev)],
                 cross=[[rate(m&(d['moved']==b)) for b in (False,True)] for m in (same,rev)])
        v['forms']={}
        v['verbs']={}
        for j,verb in enumerate(REL[k]):
            block=d['block']//32==j
            v['verbs'][verb]=rate(block&rev)
            terms=FORMS[j if k=='Two' else 3]
            for cond,a in enumerate(terms):
                v['forms'][a]=[rate(block&m&(d['q']//4%2==cond)) for m in (same,rev)]
    return v


def test(directed,displaced):
    diff=directed['direction'][1]-displaced['direction'][1]
    gates=dict(directions=min(directed['direction'])>=.7,cross=min(sum(directed['cross'],[]))>=.6,
               verbs=min(directed['verbs'].values())>=.55,lead=diff>=.1-1e-12)
    return dict(gates=gates,lead=diff,passed=all(gates.values()))


def decide(single,pilot,panels):
    checks={k:test(*pair) for k,pair in panels.items()}
    ok=single>=.8 and all(x['passed'] for x in checks.values())
    return dict(pilot=pilot>=.85,single=single>=.8,panels=checks,
                decision='inconclusive' if pilot<.85 else 'success' if ok else 'negative')


def controls(panels,arrays,b):
    for k,d in panels.items():
        keep=b[k][d['block']]
        scores=rules(d,arrays[k]['read'])
        for target,x in ((1.,scores['Script']),(0.,-scores['Script']),(.5,scores['Script']*0)):
            assert (vote(x,d['y'])[keep]==target).all()
        for method in ('Mention','Preposition'):
            goal=(~d['inverse'] if method=='Mention' or k=='Charge' else np.ones_like(keep))
            np.testing.assert_array_equal(vote(scores[method],d['y'])[keep],goal[keep])
    h=dict(direction=[.75,.7],cross=[[.7,.8],[.6,.8]],verbs={'x':.55})
    other=dict(direction=[1.,.60])
    both={k:(h,other) for k in REL}
    assert decide(.8,.85,both)['decision']=='success'
    assert decide(.799,.86,both)['decision']=='negative'
    assert decide(.94,.849,both)['decision']=='inconclusive'
    for k in REL:
        for field,value in dict(direction=[.69,.7],cross=[[.7,.8],[.8,.59]],verbs={'x':.54}).items():
            wrong=dict(h,**{field:value})
            assert decide(.8,.85,dict(both,**{k:(wrong,other)}))['decision']=='negative'
        near=dict(direction=[0.,.601])
        assert decide(.8,.85,dict(both,**{k:(h,near)}))['decision']=='negative'
