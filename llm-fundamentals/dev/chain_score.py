"""F449. Tests of history beyond the most recent message. Labels enter only here."""
import numpy as np

from listener_score import bootstrap

READERS = ('MeanA','MeanB','Recent','Joint','Predict')
LEARNED = ('Joint','Predict')
RAW = dict(broad=.02,old=.2,displaced=.2)
PRIMARY = dict(one=.02,damaged=.02,raw8=.02,mean=.02,recent=.02,excess=0.,
               early2=.2,early_damage=.2)
MIX = dict(mix16=.02,mix22=.02,mix_damage=.02)


def masks(rows,letters,freq):
    source = rows[:,:64]
    targets = rows[:,64:72]
    other = np.roll(source[:,:48],len(rows)//2,axis=0)
    def contains(x):
        return (targets[:,:,None]==x[:,None,:]).any(2)
    exposed = np.tril(targets[:,:,None]==targets[:,None,:],-1).any(2)
    eligible = ~contains(other)&~exposed
    first,second = contains(source[:,:32]),contains(source[:,32:])
    early = (first&~second&eligible&~contains(source[:,15::16])
             &letters[targets]&(freq[targets]<=400000))
    return dict(early=early,new=~first&~second&eligible)


def paired(delta,mask=None):
    """Reduce each fixed donor pair to a cost difference and eligible count."""
    if mask is None:
        mask = np.ones(delta.shape,dtype=bool)
    assert delta.shape==mask.shape and len(delta)%2==0
    def combine(v):
        return v.reshape(2,len(v)//2,-1).sum((0,2))
    return combine(delta*mask),combine(mask)


def decision(effects,gate):
    if any(effects[k]['mean']<v for k,v in gate.items()):
        return 'negative'
    return 'success' if min(effects[k]['ci95'][0] for k in gate)>0 else 'inconclusive'


def qualify(prices,early):
    e = {k:v[:,:8] for k,v in prices.items()}
    effects = bootstrap(dict(
        broad=paired(e['Raw16']-e['Raw64']),
        old=paired(e['Raw32']-e['Raw64'],early),
        displaced=paired(e['RawSwap2']-e['Raw64'],early)),4491)
    if decision(effects,RAW)!='success':
        raise RuntimeError('Earlier text lacks the required positive signal '+str(effects))
    return effects


def assess(prices,marks):
    report = {}
    e = {k:v[:,:8] for k,v in prices.items()}
    for k,cost in e.items():
        report[k] = dict(bits=float(cost.mean()),first=float(cost[:,0].mean()),
                         delayed=float(prices[k][:,8:].mean()),
                         early=float(cost[marks['early']].mean()),new=float(cost[marks['new']].mean()))
    raw = e['Raw16']-e['Raw64']
    assert raw.mean()>=.02
    contrasts = {}
    for k in READERS:
        four,one,mixed = e[k+'4'],e[k+'1'],e[k+'Mixed']
        gain = one-four
        report[k+'4']['retained'] = float(gain.mean()/raw.mean())
        for tag,other in [('one',k+'1'),('damaged',k+'Swap3'),('raw8','Raw8'),
                          ('mean','MeanB4'),('recent','Recent4')]:
            contrasts[k,tag] = paired(e[other]-four)
        contrasts[k,'excess'] = paired(gain-.25*raw)
        contrasts[k,'early2'] = paired(e[k+'2']-four,marks['early'])
        contrasts[k,'early_damage'] = paired(e[k+'Swap2']-four,marks['early'])
        contrasts[k,'new'] = paired(gain,marks['new'])
        contrasts[k,'delayed'] = paired((prices[k+'1']-prices[k+'4'])[:,8:])
        for tag,other in [('mix16','Raw16'),('mix22','Raw22'),('mix_damage',k+'MixedSwap')]:
            contrasts[k,tag] = paired(e[other]-mixed)
    comparisons = {k:{} for k in READERS}
    for (arm,label),effect in bootstrap(contrasts,4491).items():
        comparisons[arm][label] = effect
    return dict(summary=report,effects=comparisons,
                primary={k:decision(comparisons[k],PRIMARY) for k in LEARNED},
                mixed={k:decision(comparisons[k],MIX) for k in READERS})


def checks():
    gate = {k:dict(mean=v+.01,ci95=[.005,.32]) for k,v in PRIMARY.items()}
    assert decision(gate,PRIMARY)=='success'
    gate['early2']['ci95'][0] = -.001
    assert decision(gate,PRIMARY)=='inconclusive'
    gate['one']['mean'] = .01
    assert decision(gate,PRIMARY)=='negative'
    x = np.arange(32).reshape(4,8)
    delta,n = paired(x,x%2==1)
    np.testing.assert_array_equal(delta,[96,160])
    np.testing.assert_array_equal(n,[8,8])
