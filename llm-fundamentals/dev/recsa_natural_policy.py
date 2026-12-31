"""F535. Ordinary causal permissions and an offline read-count control."""
import itertools
import numpy as np

CUT = -2.21875
LIMITS = {'overall':.002, 'names':.05, 'absent':.010}
ARMS = ('Local','Always','Learned','Guard','Uniform')


def thinning(learned,guard):
    """Unconditional expectation over uniform subsets of a *given* size."""
    assert learned.shape==guard.shape and not (guard&~learned).any()
    ratio = guard.sum(1,keepdims=True)/np.maximum(1,learned.sum(1,keepdims=True))
    return learned*ratio


def policies(raw):
    # Only visible scores are inputs to the deployed decisions.
    learned = raw['logit']>CUT
    guard = learned&raw['allow']
    return dict(Local=np.zeros_like(learned),Always=np.ones_like(learned),Learned=learned,
                Guard=guard,Uniform=thinning(learned,guard))


def masks(raw):
    name = raw['name']
    return dict(overall=np.ones_like(name),names=name,other=~name,absent=raw['absent'],
                distant=raw['distant'])


def verdict(gain,loss,rate):
    if rate>.15 or any(loss[k][0]>v for k,v in LIMITS.items()) or gain[0]<=0:
        return 'negative'
    if gain[1]<=0 or any(loss[k][2]>v for k,v in LIMITS.items()):
        return 'inconclusive'
    return 'success'


def interval(delta,mask,draw):
    count = mask.sum(1)
    sums = (delta*mask).sum(1)
    totals = count[draw].sum(1)
    assert count.sum()>0 and totals.min()>0
    spread = sums[draw].sum(1)/totals
    return [float(sums.sum()/count.sum()),*np.quantile(spread,[.025,.975]).tolist()]


def spending(raw,policy,name):
    """Search before declining. Charge one reprice and all near candidates for Guard."""
    opened = policy[name]
    called = policy['Learned'] if name in ('Guard','Uniform') else opened
    check = name=='Guard'
    return dict(caller=called.size if name in ('Learned','Guard','Uniform') else 0,
                search=int(called.sum()),visits=int(raw['work'][called].sum()),
                eligible=int(raw['remote'][called].sum()),
                recent=int(raw['near'][called].sum()) if check else 0,
                reprice=int(called.sum()) if check else 0,
                accepted=round(float(opened.sum())),applied=float((opened*raw['active']).sum()))


def score(raw):
    policy = policies(raw)
    groups = masks(raw)
    rng = np.random.default_rng(5351)
    draw = rng.integers(128,size=(5000,4,128))+np.arange(4)[None,:,None]*128
    draw = draw.reshape(5000,512)
    # Extra loss in bits. No mixtures of next-token probabilities.
    delta = raw['log'][:,:,0]-raw['log'][:,:,1]
    local = raw['first'][:,:,0]==raw['target']
    always = raw['first'][:,:,1]==raw['target']
    costs,tab = {},{}
    for k,p in policy.items():
        costs[k] = spending(raw,policy,k)
        tab[k] = {}
        for g,mask in groups.items():
            def count(change):
                return float((p*mask*change).sum())
            tab[k][g] = dict(n=int(mask.sum()),reads=float(p[mask].sum()),
                              extra=interval(p*delta,mask,draw),
                              bits=float((-raw['log'][:,:,0]+p*delta)[mask].mean()),
                              gained=count(always&~local),lost=count(local&~always),
                              correct=float(local[mask].sum()+count(always&~local)-count(local&~always)),
                              harm=count(delta>2),help=count(delta< -2))
    savings = {a:{g:interval(delta*(policy[a].astype(float)-policy['Guard']),mask,draw)
                  for g,mask in groups.items()} for a in ('Learned','Uniform')}
    loss = {k:tab['Guard'][k]['extra'] for k in LIMITS}
    decision = verdict(savings['Learned']['overall'],loss,policy['Learned'].mean())
    gain,lo,_ = savings['Uniform']['overall']
    assignment = 'negative' if gain<=0 else 'success' if lo>0 else 'inconclusive'
    blocked = policy['Learned']&~policy['Guard']
    refusal = dict(worse=int((blocked&(delta>0)).sum()),helpful=int((blocked&(delta<0)).sum()),
                   same=int((blocked&(delta==0)).sum()),tie=int((blocked&raw['tie']).sum()))
    return dict(decision=decision,assignment=assignment,savings=savings,policies=tab,
                costs=costs,refusal=refusal)


def examples():
    learned = np.array([[0,0,0],[1,0,0],[1,1,1],[1,1,0]],bool)
    guard = np.array([[0,0,0],[1,0,0],[0,1,1],[0,0,0]],bool)
    expected = thinning(learned,guard)
    for i,yes in enumerate(learned):
        options = list(itertools.combinations(np.flatnonzero(yes),guard[i].sum()))
        actual = np.array([np.isin(np.arange(3),pick) for pick in options])
        np.testing.assert_allclose(actual.mean(0),expected[i])
    # Expected charge for a random draw differs from the cost of a probability mixture.
    assert (expected[2]*np.array([6.,1.,-1.])).sum()==4
    edge = {k:[v,0,v] for k,v in LIMITS.items()}
    assert verdict([.01,.001,.02],edge,.15)=='success'
    assert verdict([0,-.1,.1],edge,.15)=='negative'
    assert verdict([.01,0,.02],edge,.15)=='inconclusive'
    assert verdict([.01,.001,.02],edge,.15001)=='negative'
    for k,v in LIMITS.items():
        assert verdict([1,1,1],dict(edge,**{k:[v*2,0,v*2]}),0)=='negative'
        assert verdict([1,1,1],dict(edge,**{k:[0,0,v*2]}),0)=='inconclusive'
    return 4
