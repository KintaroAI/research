"""F408. Account for exact and decoded bytes and their utility in the same reader."""
import numpy as np
from hedge_probe import mix

ARMS=('Exact','Root','Tail')
TESTED=ARMS[1:]
GROUPS=('present','missing')


def rule(gain,margin,absent,lower):
    if gain<=0 or margin<0 or absent<=-.001:return 'negative'
    return 'success' if min(lower[0],lower[1],lower[2]+.001)>0 else 'inconclusive'


def controls():
    v=[.01,0,0,[.001,.001,-.0009]]
    assert rule(*v)=='success'
    for k,u in enumerate([0,-.0001,-.001,[0,.001,0]]):
        t=v.copy()
        t[k]=u
        assert rule(*t)==('inconclusive' if k==3 else 'negative')
    for k in range(3):
        w=v[3].copy()
        w[k]=[0,0,-.001][k]
        assert rule(*v[:3],w)=='inconclusive'


def interval(x):
    rng=np.random.default_rng(4081)
    means=np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(50)])
    return dict(mean=float(x.mean()),ci=np.quantile(means,[.025,.975]).tolist())


def compare(a):
    ix=a['present']
    costs={}
    methods={}
    estimates={}
    for arm in (*ARMS,'RootFixed','TailFixed'):
        winner=arm if arm in ARMS else 'Exact'
        rank=a[winner+'Rank']
        accept=a[winner+'Accept']
        cost,_=mix(a['suffix'],a[arm],accept,'Soft')
        source=a['candidates'][np.arange(len(rank)),rank]
        gains=(a['suffix']-cost).mean(1)
        costs[arm]={k:gains[a[k]] for k in GROUPS}
        methods[arm]=dict(changed=int((rank!=a['ExactRank']).sum()),
                          gate_changes=int((accept!=a['ExactAccept']).sum()),
                          correct=int((source[ix]==a['order'][ix]).sum()),
                          accepted=int(accept.sum()),
                          saved={k:interval(z) for k,z in costs[arm].items()})
    for arm in TESTED:
        u=costs[arm]
        keep=interval(u['present']-.8*costs['Exact']['present'])
        tests=[methods[arm]['saved']['present'],keep,methods[arm]['saved']['missing']]
        estimates[arm]=dict(margin=keep,decision=rule(*[x['mean'] for x in tests],[x['ci'][0] for x in tests]),
                            selection={k:interval(u[k]-costs[arm+'Fixed'][k]) for k in GROUPS})
    cross={k:interval(costs['Root'][k]-costs['Tail'][k]) for k in GROUPS}
    return dict(methods=methods,tests=estimates,cross=cross,decision=estimates['Root']['decision'])


def storage(data,banks):
    h=np.diff(np.r_[data['offset'].astype('i8'),len(data['stream'])])
    assert h.min()>2
    report=[]
    for bank in banks:
        n=len(bank)
        report.append(dict(records=n,directory=4*n,book=10000,
                           average=float(h[bank].mean()+4+10000/n),
                           largest=int(h[bank].max()+4),
                           fit=int(((h[bank]+4)<=96).sum())))
    mask=data['Exact']==data['Root']
    return dict(banks=report,ids=float(mask.mean()),intact=int(mask.all(1).sum()),records=len(mask))
