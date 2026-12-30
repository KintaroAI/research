"""F401. Compare fixed and evidence-updated probabilities at common starting weights."""
import numpy as np

PRIORS = {'Calibrated':(.75,.0625),'Equal':(.5,.5),'Accepted':(.5,0.)}
ROUTES = ('Tree','Rare')
ROLES = ('present','missing')
POLICIES = ('Fixed','Update')
GAPS = (0,32,96)
eq = np.testing.assert_array_equal
near = lambda a,b:np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0)


def initial(accept,rule):
    assert accept.dtype==bool
    return np.where(accept,*PRIORS[rule])


def positions(accept,rule):
    w = initial(accept,rule)
    assert (w<1.).all()
    return int((920+127)*w.size+191*np.count_nonzero(w))


def mixture(a,b,accept,rule,policy):
    assert policy in POLICIES
    assert a.shape==b.shape and a.shape[:-1]==accept.shape
    p = initial(accept,rule)
    with np.errstate(divide='ignore'):
        recent,past = np.log2(1.-p),np.log2(p)
    scores = np.empty(a.shape,dtype='f8')
    weights = np.empty_like(scores)
    for j in range(a.shape[-1]):
        weights[...,j] = np.exp2(past)
        x,y = recent-a[...,j],past-b[...,j]
        total = np.logaddexp2(x,y)
        scores[...,j] = -total
        if policy=='Update':
            recent,past = x-total,y-total
    assert np.isfinite(scores).all() and np.isfinite(weights).all()
    if policy=='Update':
        with np.errstate(divide='ignore'):
            direct = -np.logaddexp2(np.log2(1.-p)-a.sum(-1),np.log2(p)-b.sum(-1))
        near(scores.sum(-1),direct)
        assert ((scores-a).sum(-1)<=-np.log2(1.-p)+1.e-10).all()
    return scores,weights


def pair(fields,tag,rule):
    a,b = fields['suffix'],fields[tag+'-forced']
    accept = fields[tag+'-accept']
    f,fw = mixture(a,b,accept,rule,'Fixed')
    u,uw = mixture(a,b,accept,rule,'Update')
    eq(f[...,0],u[...,0])
    eq(fw[...,0],uw[...,0])
    eq(fw[...,0],initial(accept,rule))
    if rule=='Accepted':
        eq(f[~accept],a[~accept])
        eq(u[~accept],a[~accept])
    return {'Fixed':f,'wFixed':fw,'Update':u,'wUpdate':uw}


def criteria(present,missing):
    if min(present['mean'],missing['mean'])<=0:
        return 'negative'
    if min(present['ci'][0],missing['ci'][0])<=0:
        return 'inconclusive'
    return 'success'


def controls():
    a = -np.log2(np.array([[.125,.375,.50],[.10,.8,.10],[.35,.15,.5],[.3,.4,.3]]))
    b = -np.log2(np.array([[.6,.3,.1],[.4,.1,.5],[.25,.5,.25],[.2,.2,.6]]))
    use = np.array([True,False,False,True])
    for rule in PRIORS:
        for policy in POLICIES:
            c,w = mixture(a,b,use,rule,policy)
            for step in range(3):
                probs = np.exp2(-a)*(1.-w[:,step,None])+np.exp2(-b)*w[:,step,None]
                near(probs.sum(1),1.)
                near(probs[:,step],np.exp2(-c[:,step]))
                changed = b.copy()
                changed[:,step:] += 25.
                test,future = mixture(a,changed,use,rule,policy)
                eq(w[:,:step+1],future[:,:step+1])
                eq(c[:,:step],test[:,:step])
            near(mixture(a,a,use,rule,policy)[0],a)
            new,weights = mixture(a[::-1],b[::-1],use[::-1],rule,policy)
            eq(c,new[::-1])
            eq(w,weights[::-1])
    good = dict(mean=.01,ci=[.001,.02])
    assert criteria(good,good)=='success'
    for j in [0,1]:
        trial = [good,good]
        trial[j] = dict(good,mean=0.)
        assert criteria(*trial)=='negative'
        trial[j] = dict(good,ci=[0.,.02])
        assert criteria(*trial)=='inconclusive'
    return 5


def describe(gain,mask):
    assert gain.shape==(3840,32) and mask.shape==(3840,)
    delta = gain.mean(1)
    return dict(average=float(delta.mean()),accept=float((delta*mask).mean()),
                decline=float((delta*~mask).mean()),first=float(gain[:,:16].mean()),
                last=float(gain[:,16:].mean()),worst=float(-32*delta.min()),
                accepted=int(mask.sum()))


def differences(saved):
    results = {k:saved[k+'Update']-saved[k+'Fixed'] for k in PRIORS}
    for policy in POLICIES:
        results['Start'+policy] = saved['Calibrated'+policy]-saved['Equal'+policy]
        results['Declines'+policy] = saved['Equal'+policy]-saved['Accepted'+policy]
    results['Cheaper'] = saved['AcceptedUpdate']-saved['CalibratedUpdate']
    return results


def draw_counts():
    rng = np.random.default_rng(4011)
    return np.stack([np.bincount(rng.integers(3840,size=3840),minlength=3840)
                     for _ in range(5000)]).astype('f8')


def summarize(fields,predictions):
    weights = draw_counts()
    gaps,states = {},[]
    for j,g in enumerate(GAPS):
        groups = {}
        for tag in ROUTES:
            methods,effects,saved = {},{},{}
            accept = fields[tag+'-accept'][j]
            for rule in PRIORS:
                for policy in POLICIES:
                    name = rule+policy
                    delta = fields['suffix'][j]-predictions[tag+name][j]
                    saved[name] = delta
                    methods[name] = dict(positions=positions(accept,rule),**{
                        label:describe(delta[i],accept[i]) for i,label in enumerate(ROLES)})
            for label,d in differences(saved).items():
                means = weights@d.mean(2).T/3840
                effects[label] = {}
                for i,key in enumerate(ROLES):
                    row = describe(d[i],accept[i])
                    effects[label][key] = dict(mean=row['average'],ci=np.quantile(means[:,i],[.025,.975]).tolist(),
                        accept=row['accept'],decline=row['decline'],first=row['first'],last=row['last'])
            groups[tag] = dict(methods=methods,effects=effects)
        states.append(criteria(**groups['Tree']['effects']['Calibrated']))
        gaps[str(g)] = dict(status=states[-1],**groups)
    status = min(states,key=['negative','inconclusive','success'].index)
    return dict(decision=status,gaps=gaps)
