"""F394. Marginalize each ordering over distances, also try a uniform mixture."""
import numpy as np
import arrange_head as old

ARMS=('Near','Blend','Far')
GROUPS=('New','','Old')
PAIR=('Contiguous','Gap')


def probabilities(x):
    p=np.exp(x-x.max((1,2),keepdims=True))
    return p/p.sum((1,2),keepdims=True)


def rule(gap,near,lo,bound):
    if gap<.03-1.e-12 or near<-.05-1.e-12:return 'negative'
    if lo<=0 or bound<=-.05:return 'inconclusive'
    return 'success'


def test():
    assert rule(.03,-.05,.001,-.049)=='success'
    assert rule(.029,0,.01,0)=='negative' and rule(.04,-.051,.01,0)=='negative'
    assert rule(.03,.03,0,.02)=='inconclusive' and rule(.03,.03,.01,-.05)=='inconclusive'
    rng=np.random.default_rng(394)
    a,b=rng.normal(size=(2,16,2,24))
    order=rng.permutation(24)
    joint=(probabilities(a)+probabilities(b))*.5
    np.testing.assert_allclose(joint.sum((1,2)),1)
    np.testing.assert_allclose(joint[:,:,order],.5*(probabilities(a[:,:,order])+probabilities(b[:,:,order])))
    old.controls()


def analyze(near,far):
    values,views={},{}
    for label,data in zip(PAIR,(near,far),strict=True):
        a={k:probabilities(v) for k,v in data.items() if k!='perm'}
        a['Mix']=.5*(a['Near']+a['Far'])
        hit=values[label]={}
        stats=views[label]={}
        for name,probs in a.items():
            row,yes=old.mark(probs.sum(1),data['perm'])
            row['distance']=float((probs.sum(2).argmax(1)==PAIR.index(label)).mean())
            stats[name]=row
            hit[name]=yes.astype(float)
    v,h=values.values()
    aggregate={}
    for name in v:
        s,t=[z[name] for z in views.values()]
        distance=.5*(s['distance']+t['distance'])
        ok=distance>=.8 and s['exact']>=.50 and t['exact']>=.15
        aggregate[name]=dict(average=float((v[name]+h[name]).mean()/2),distance=distance,deployed=bool(ok))
    effects={}
    for name,ref in [('Blend','Near'),('Far','Near'),('Mix','Blend')]:
        a,b=[old.order.interval(x[name]-x[ref]) for x in (v,h)]
        effects[name]=dict(near=a,gap=b,decision=rule(b['mean'],a['mean'],b['ci95'][0],a['ci95'][0]))
    known=float((v['Near']+h['Far']).mean()/2)
    ceiling=float((np.maximum(v['Near'],v['Far'])+np.maximum(h['Near'],h['Far'])).mean()/2)
    return dict(views=views,combined=aggregate,changes=effects,known=known,either=ceiling)
