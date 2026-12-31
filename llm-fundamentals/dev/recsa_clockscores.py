"""F505. Score a fixed-width locality control and four summary rules."""
import numpy as np
from recsa_clock import ARMS
from recsa_scales import strict


def ci(x):
    draw = np.random.default_rng(5051).integers(len(x),size=(5000,len(x)))
    return [float(x.mean()),*np.quantile(x[draw].mean(1),[.025,.975]).tolist()]


def judge(point,bound):
    return 'negative' if not point else 'success' if bound else 'inconclusive'


def verdict(row,total):
    cost,err = row['16384']['extra'],row['16384']['error']
    lead,gap,local = row['Lead']['gain'],row['Gap']['gain'],row['16384']['local']
    return dict(preserve=judge(row['Lead']['same']*10>=9*total and cost[0]<.03 and err[0]<.005,
                               cost[2]<.03 and err[2]<.005),
                utility=judge(lead[0]>=5 and local[0]<.01,lead[1]>0 and local[2]<.01),
                distance=judge(row['Gap']['pairs']>=5,gap[1]>0))


def summary(a):
    results,decisions = {},{}
    full = strict(a['reference'])
    for arm in ARMS:
        row = {}
        for size in ('16384','65536'):
            k = arm+size
            b = a[k+'bits']
            ok = a[k+'choice']==a[size+'target']
            errors = (a[size+'base']==a[size+'target'])*1.-ok
            row[size] = dict(bits=float(b.mean()),correct=int(ok.sum()),
                             extra=ci((b-a[size+'reset']).mean(1)),error=ci(errors.mean(1)),
                             local=ci((b-a['Local'+size+'bits']).mean(1)),
                             change=int((a[k+'choice']!=a['Local'+size+'choice']).sum()))
        for case in ('Lead','Gap'):
            z = a[arm+case+'scores']
            win = strict(z)
            first = a[arm+case+'first']
            row[case] = dict(pairs=int(win.sum()),first=int((first==a['tgt']).sum()),
                             gain=ci((win-strict(a['Local'+case+'scores']))*128),
                             change=int((first!=a['Local'+case+'first']).sum()))
            if case=='Lead':
                row[case]['same'] = int((win*full).sum())
        results[arm] = row
        decisions[arm] = verdict(row,int(full.sum()))
    return dict(results=results,decision=decisions)
