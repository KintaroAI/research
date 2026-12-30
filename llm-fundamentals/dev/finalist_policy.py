"""F383. Calibrate the same reader-only decision on one, two or four passages."""
import numpy as np

import accept_policy as old

READ = {'One':1,'Two':2,'Four':4}
BUDGET = dict(**READ,Gain1=1,Gain2=2,Gain4=4,Initial4=4,Joint4=4)
ROUTE = {v:k for k,v in READ.items()}
SEEDS = (3801,*range(38301,38325))
eq = np.testing.assert_array_equal


def signals(cost,ref):
    n,k,w = cost.shape
    assert k in ROUTE and w==96 and ref.shape==(n,64)
    assert np.isfinite(cost).all() and np.isfinite(ref).all()
    total = cost.sum(2)
    rank = total.argmin(1)
    tail = cost[np.arange(n),rank,32:]
    g = ref.sum(1)-tail.sum(1)
    if k==1:
        margin = ref[:,32:].sum(1)-tail[:,32:].sum(1)
    else:
        order = np.sort(total,axis=1)
        margin = order[:,1]-order[:,0]
        assert margin.min()>=0
    return rank,np.column_stack((g,margin))


def matrix(tag,features,extra):
    x = features[ROUTE[BUDGET[tag]]]
    if tag in READ:
        return np.asfortranarray(x)
    if tag.startswith('Gain'):
        return x[:,:1]
    return np.asfortranarray(np.column_stack((x,extra[:,4:6] if tag=='Initial4' else extra[:,6:8])))


def split(plan,seed):
    _,yes,no = old.shared.visibility(plan)
    assert len(yes)==len(no)==1536
    order = np.random.default_rng(seed).permutation(len(yes))
    a,b = order[:1024],order[1024:]
    train = np.r_[yes[a],no[a]]
    cal = no[b]
    assert set(plan['query'].ravel()[train]).isdisjoint(plan['query'].ravel()[cal])
    return train,cal


def fit_rule(tag,x,y,train,cal):
    assert y.dtype==bool and y[train].sum()>=100
    if tag.startswith('Gain'):
        rule = {}
        v = x[cal,0]
    else:
        rule = old.fit(x[train],y[train])
        v = old.apply(x[cal],rule)
    cut = old.cutoff(v)
    rule.update(threshold=cut,open=int((v>cut).sum()))
    return {k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in rule.items()}


def apply(tag,x,rule):
    score = x[:,0] if tag.startswith('Gain') else old.apply(x,rule)
    return score,score>rule['threshold']


def logical(k,n,opens):
    assert k in ROUTE and 0<=opens<=n
    fixed = n*(381*k+158)
    return dict(accepted=int(opens),logical=int(fixed+127*n+64*opens),
                physical=int(fixed+32*(191*((opens+31)//32)+127*((n-opens+31)//32))))


def permitted(saved,floor,extra,cost,full):
    return bool(saved>=.010 and floor>0. and extra<.005 and 5*cost<=3*full)


def status(savings,headroom,harm,cost,full):
    if not permitted(savings['estimate'],headroom['estimate'],harm['estimate'],cost,full):
        return 'negative'
    if min(savings['ci95'][0],headroom['ci95'][0])<=0 or harm['ci95'][1]>=.005:
        return 'inconclusive'
    return 'success'


def boundaries():
    good = [.01,.0001,.0049,60,100]
    assert permitted(*good)
    for i,failure in enumerate((.009999,0.,.005,61)):
        test = good.copy()
        test[i] = failure
        assert not permitted(*test)
    a,b,c = [dict(estimate=v,ci95=[v,v]) for v in good[:3]]
    assert status(a,b,c,60,100)=='success'
    for field in (a,b,c):
        field['ci95'] = [0.,.005]
        assert status(a,b,c,60,100)=='inconclusive'
        field['ci95'] = [field['estimate']]*2
    return 9


def interval(v):
    assert v.shape==(3840,) and np.isfinite(v).all()
    rng = np.random.default_rng(3830)
    means = np.empty(5000)
    for i in range(0,5000,100):
        ix = rng.integers(len(v),size=(100,len(v)))
        means[i:i+100] = v[ix].mean(1)
    return dict(estimate=float(v.mean()),ci95=np.quantile(means,[.025,.975]).tolist())


def scores(plan,final,rank,decisions,forced,suffix):
    """Partition matched trials only after all the reads and refusals are fixed."""
    labels,yes,no = old.shared.visibility(plan)
    ids = final.reshape(-1,4)
    short = suffix[plan['query'].ravel()].mean(1)
    address,correct,gain = {},{},{}
    for k,v in READ.items():
        right,present,missing = old.correct(plan,final,rank[k])
        eq(present,yes)
        eq(missing,no)
        assert rank[k].max()<v and rank[k].min()>=0
        address[k] = (ids[:,:v]==labels[:,None]).any(1)
        correct[k] = right
        gain[k] = short-forced[k].mean(1)
    summary,raw,main = {},{},{}
    for tag,k in BUDGET.items():
        arm = ROUTE[k]
        opened = decisions['accept-'+tag]
        assert opened.shape==(len(SEEDS),len(labels))
        same = correct[arm]
        deployed = gain[arm][None,:]*opened
        raw[tag] = deployed
        costs = [logical(k,len(labels),int(use.sum())) for use in opened]
        row = dict(coverage=int(address[arm][yes].sum()),winners=int(same[yes].sum()),
                   cost=costs[0],forced=float(forced[arm][yes].mean()))
        for part,idx in [('present',yes),('missing',no)]:
            use = opened[0,idx]
            v = deployed[0,idx]
            row[part] = dict(opened=int(use.sum()),right=int((use&same[idx]).sum()),
                cost=float((short[idx]-v).mean()),saved=float(v[same[idx]].sum()/len(idx)),
                wrong=float(v[~same[idx]].sum()/len(idx)))
        summary[tag] = row
        main[tag] = dict(saved=interval(deployed[0,yes]),harm=interval(-deployed[0,no]))
    full = raw['Four']
    for k in ('One','Two'):
        e = main[k]
        e['floor'] = interval(raw[k][0,yes]-.85*full[0,yes])
        e['diff'] = interval(raw[k][0,yes]-full[0,yes])
        e['extra'] = interval(full[0,no]-raw[k][0,no])
        e['status'] = status(e['saved'],e['floor'],e['harm'],summary[k]['cost']['logical'],
                             summary['Four']['cost']['logical'])
    for tag,k in READ.items():
        main[tag]['margin'] = interval(raw[tag][0,yes]-raw['Gain'+str(k)][0,yes])
    rows = []
    for j,seed in enumerate(SEEDS):
        row = dict(seed=seed)
        for tag,k in BUDGET.items():
            value = raw[tag][j]
            use = decisions['accept-'+tag][j]
            row[tag] = dict(saved=float(value[yes].mean()),harm=float(-value[no].mean()),
                   right=int((correct[ROUTE[k]]&use).sum()),wrong=int(use[no].sum()),
                   logical=logical(k,len(labels),int(use.sum()))['logical'])
        for tag in ('One','Two'):
            a,b = row[tag],row['Four']
            a['point'] = permitted(a['saved'],a['saved']-.85*b['saved'],a['harm'],a['logical'],b['logical'])
        rows.append(row)
    accepted = {k:correct[k][yes]&decisions['accept-'+k][0,yes] for k in ('Two','Four')}
    moves = {}
    for k,mask in [('added',accepted['Two']&~accepted['Four']),
                  ('lost',~accepted['Two']&accepted['Four']),
                  ('kept',accepted['Two']&accepted['Four']),
                  ('neither',~accepted['Two']&~accepted['Four'])]:
        changed = raw['Two'][0,yes]-raw['Four'][0,yes]
        moves[k] = dict(n=int(mask.sum()),saved=float(changed[mask].sum()/len(yes)))
    return dict(decision=main['Two']['status'],effects=main,methods=summary,splits=rows,changes=moves,
                suffix=float(suffix.mean()))
