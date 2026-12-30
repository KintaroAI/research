"""F395. Evaluate two fixed winning passages via causal two-view predictions."""
import numpy as np

import hedge_probe as old
import donor_probe as donor

ROUTES = {'Tree':'Two','Rare':'Rare2'}
POLICIES = ('Hard','Half','Soft')
CONDITIONS = ('present','missing')
GAPS = (0,32,96)
eq = np.testing.assert_array_equal


def decision(x,y):
    if min(x['mean'],y['mean'])<=0:
        return 'negative'
    return 'success' if min(x['ci'][0],y['ci'][0])>0 else 'inconclusive'


def overall(states):
    for tag in ('negative','inconclusive'):
        if tag in states:
            return tag
    assert all(k=='success' for k in states)
    return 'success'


def tests():
    def effect(x,lo):
        return dict(mean=x,ci=[lo,x+.01])
    a,b,c,d = effect(.01,.001),effect(.01,0),effect(0.,-.001),effect(-.001,-.001)
    assert donor.rare(a,a)==decision(a,a)=='success'
    assert donor.rare(b,a)==decision(b,a)=='inconclusive'
    assert donor.rare(a,d)=='inconclusive' and decision(a,d)=='negative'
    assert donor.rare(c,a)==decision(c,a)=='negative'
    assert donor.rare(a,effect(-.0011,-.002))=='negative'
    assert overall(['inconclusive','negative'])=='negative'
    assert overall(['success','inconclusive'])=='inconclusive'
    return 7


def replay(a,hard_only):
    """No query positions, distance labels or source flags enter these predictions."""
    out = {}
    suffix = a['suffix']
    assert suffix.shape==(len(suffix),32) and np.isfinite(suffix).all()
    for tag in ROUTES:
        passage = a[tag+'-forced']
        use = a[tag+'-accept']
        assert use.dtype==bool and use.shape==(len(suffix),)
        for k in (('Hard',) if hard_only else POLICIES):
            scores,weights = old.mix(suffix,passage,use,k)
            if k=='Hard':
                eq(scores,a[tag+'-direct'])
            if k=='Soft':
                eq(weights[:,0],np.where(use,.75,.0625))
            if k=='Soft':
                # Final posterior for reporting only, after all 32 targets have been scored.
                terminal = np.exp2(np.log2(weights[:,0])+(scores-passage).sum(1))
                assert np.isfinite(terminal).all() and terminal.min()>=0. and terminal.max()<=1.+1.e-10
            else:
                terminal = weights[:,-1]
            out['post'+tag+k] = terminal
            out[tag+k] = scores
            out['w'+tag+k] = weights
    return out


def order(waves):
    assert len(waves)==18
    keys = sorted(waves[0])
    cols = {k:np.concatenate([wave[k] for wave in waves]) for k in keys}
    pos = np.lexsort((cols['query'],cols['missing'],cols['gap']))
    result = {k:x[pos].reshape((3,2,3840)+x.shape[1:]) for k,x in cols.items()}
    eq(result['query'],np.tile(np.arange(3840),(3,2,1)))
    eq(result['gap'].ravel(),np.repeat(GAPS,7680))
    eq(result['missing'],np.tile(np.array([[False],[True]]),(3,1,3840)))
    for key in ('suffix','delay'):
        eq(result[key],np.broadcast_to(result[key][0,0],result[key].shape))
    return result


def contrast(s):
    a = s['TreeSoft']-s['RareSoft']
    b = s['TreeHard']-s['RareHard']
    return {'Tree-Rare':a,'Soft-Hard':s['TreeSoft']-s['TreeHard'],
            'Half-Hard':s['TreeHalf']-s['TreeHard'],'Soft-Half':s['TreeSoft']-s['TreeHalf'],
            'Hard-Rare':b,'Change':a-b}


def row(s,w,terminal,use,delay):
    assert s.shape==use.shape==delay.shape==(3840,) and w.shape==(3840,32)
    return dict(saved=float(s.mean()),open=int(use.sum()),accept=float((s*use).mean()),
                decline=float((s*~use).mean()),weight=float(w[:,-1].mean()),posterior=float(terminal.mean()),
                now=float(s[delay==0].mean()),later=float(s[delay==2].mean()),
                worst_open=float((-32*s[use]).max()),worst_shut=float((-32*s[~use]).max()))


def bootstrap():
    rng = np.random.default_rng(3951)
    return np.stack([np.bincount(rng.integers(3840,size=3840),minlength=3840)
                     for _ in range(5000)]).astype('f8')


def summary(values):
    counts = bootstrap()
    results = {}
    for j,g in enumerate(GAPS):
        x = {k:v[j] for k,v in values.items()}
        gains,methods = {},{}
        for tag in ROUTES:
            use = x[tag+'-accept']
            for policy in POLICIES:
                name = tag+policy
                saving = gains[name] = (x['suffix']-x[name]).mean(2)
                fields = {role:row(saving[b],x['w'+name][b],x['post'+name][b],use[b],x['delay'][b])
                          for b,role in enumerate(CONDITIONS)}
                fields['positions'] = old.positions(use.ravel(),policy)
                methods[name] = fields
        effects = {}
        for label,data in contrast(gains).items():
            z = counts@data.T/3840
            effects[label] = {role:dict(mean=float(data[b].mean()),ci=np.quantile(z[:,b],[.025,.975]).tolist())
                              for b,role in enumerate(CONDITIONS)}
        literal,soft = effects['Tree-Rare'],effects['Soft-Hard']
        outcomes = dict(primary=donor.rare(literal['present'],literal['missing']),
                        secondary=decision(soft['present'],soft['missing']))
        results[str(g)] = dict(methods=methods,effects=effects,**outcomes)
    return dict(gaps=results,decision=overall([v['primary'] for v in results.values()]),
                secondary=overall([v['secondary'] for v in results.values()]))
