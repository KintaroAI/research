"""F493. Commit one small initial stake using only visible losses and the original lead."""
import numpy as np

from silence_rule import read
from visible_sources import CUTS, PRIMARY, SCOPES

SEED = 4931
CONTROLS = ('Soft','Selective','Recalibrated')
MATCHED = ('Visible','Order','Rotate')
ARMS = CONTROLS+MATCHED
eq = np.testing.assert_array_equal


def cutoff(score, lead, budget=46):
    assert np.isfinite(score).all() and len(lead) == len(score)
    low = lead <= CUTS['cut']
    assert low.sum() > budget
    return max(float(np.sort(score[low])[-budget-1]), 0.)


def commit(score, lead, threshold, bank_size=768):
    old, high = lead > CUTS['old'], lead > CUTS['cut']
    choose = ~high & (score > threshold)
    order, rotate = np.zeros_like(choose), np.zeros_like(choose)
    for bank in np.arange(len(lead)).reshape(-1,bank_size):
        ids = bank[~high[bank]]
        n = int(choose[ids].sum())
        order[ids[np.argsort(-lead[ids],kind='stable')[:n]]] = True
        rotate[ids] = np.roll(choose[ids],len(ids)//2)
        assert rotate[ids].sum() == n == order[ids].sum()
    grants = dict(Soft=np.where(old, .75, .0625), Selective=.75*high,
                  Recalibrated=np.where(high, .75, .0625))
    for name, small in zip(MATCHED, (choose,order,rotate),strict=True):
        assert not (high & small).any()
        grants[name] = .75*high+.0625*small
    return grants


def summarize(r, right):
    gain, prior = r['Gain'], r['Prior']
    low, high = prior == .0625, prior == .75
    excess = np.maximum(0.,-32*gain)
    assert excess.max() <= 2+1e-10 and (excess[low] <= -np.log2(.9375)+1e-10).all()
    return dict(n=len(gain), high=int(high.sum()), wrong_high=int((high & ~right).sum()),
                small=int(low.sum()), true_small=int((low & right).sum()),
                small_right=float(gain[low & right].sum()/len(gain)),
                small_wrong=float(gain[low & ~right].sum()/len(gain)),
                gain=float(gain.mean()), gross=float(excess.mean()/32),
                harmed=int((excess > 1e-10).sum()), tenth=int((excess > .1).sum()),
                one=int((excess > 1.).sum()), worst=float(excess.max()),
                small_worst=float(excess[low].max(initial=0)), positions=int(r['Positions'].sum()))


def assess(priors, recent, candidate, right, reverse=False, bank_size=768):
    raw, table = {}, {}
    idx = slice(None,None,-1 if reverse else 1)
    for p in ARMS:
        z = read(recent[idx], candidate[idx], priors[p][idx])
        row = raw[p] = {k:v[idx] for k,v in z.items()}
        if p in MATCHED:
            row['Positions'] = row['Positions']+126*(row['Prior'] < .75)
        table[p] = summarize(row,right)
        if p in MATCHED:
            eq(row['Positions'].reshape(-1,bank_size).sum(1),
               raw['Visible']['Positions'].reshape(-1,bank_size).sum(1))
            eq(row['Gain'] < -.1/32,raw['Selective']['Gain'] < -.1/32)
            eq(row['Gain'] < -1/32,raw['Selective']['Gain'] < -1/32)
    return raw,table


def bootstrap(raw, bank_size=768, repeats=5000):
    yes,no = [raw[k] for k in SCOPES]
    a,b = yes['Visible']['Gain'],no['Visible']['Gain']
    soft = yes['Soft']['Gain']
    diff = dict(soft=soft, present=a, margin=a-.9*soft, missing=b,
                guard=b-no['Selective']['Gain'], harmed=(-32*b > 1.e-10).astype('f8'),
                high=no['Visible']['High'].astype('f8'))
    for k in ('Selective','Rotate','Order'):
        diff[k] = a-yes[k]['Gain']
    x = np.column_stack(list(diff.values()))
    assert len(x)%bank_size == 0 and repeats%50 == 0
    banks, draws = len(x)//bank_size, []
    rng = np.random.default_rng(SEED)
    for _ in range(repeats//50):
        i = rng.integers(bank_size, size=(50,banks,bank_size))
        i += np.arange(banks)[None,:,None]*bank_size
        draws.append(x[i].mean((1,2)))
    ci = np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
    return dict(zip(diff, np.vstack([x.mean(0),ci]).T.tolist(),strict=True))


def judge(ci, worst):
    def status(point, clear):
        return 'negative' if not point else ('success' if clear else 'inconclusive')
    def useful(k):
        return ci['guard'][k] >= -.001 and min(ci[t][k] for t in ('Selective','Rotate','Order')) > 0.
    transfer = 'inconclusive'
    if ci['soft'][0] >= .010 and ci['soft'][1] > 0:
        mean = (ci['margin'][0] >= 0 and max(ci['high'][0],ci['harmed'][0]) <= .03
                and ci['missing'][0] >= -.002 and worst <= 2+1e-10)
        certain = (ci['margin'][1] > 0 and max(ci['high'][2],ci['harmed'][2]) <= .03
                   and ci['missing'][1] >= -.002)
        transfer = status(mean,certain)
    return dict(useful=status(useful(0),useful(1)),transfer=transfer)


def report(case, locked, reverse=False, bank_size=768, repeats=5000):
    raw, rows, arrays = {}, {}, {}
    for k in SCOPES:
        source = case[k]
        raw[k], rows[k] = assess(locked[k],source['recent'],source['candidate'],source['right'],
                                 reverse,bank_size)
        arrays.update({k+p+key:value for p,r in raw[k].items() for key,value in r.items()})
    ci = bootstrap(raw, bank_size, repeats)
    worst = max(x['Visible']['worst'] for x in rows.values())
    return arrays,dict(rows=rows, ci=ci, decision=judge(ci,worst))


def aggregate(rows):
    rank = ('negative','inconclusive','success')
    return {k:min((rows[name]['decision'][k] for name in PRIMARY),key=rank.index)
            for k in ('useful','transfer')}
