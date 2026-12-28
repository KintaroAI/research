"""F137. Price one-prefix invitations from archived F135 forecasts. No fitting."""
import json
from pathlib import Path
import sys

import numpy as np

TRIALS = 12
LOG = np.log(2.)
STYLES = ('story','play')
METHODS = ('Always','Rouse','Never','Blind')


def calibrate(recent_writes, prefixes):
    """Only trailing training wins and observed 32-target costs enter the calibration."""
    assert recent_writes.shape == (1024,) and prefixes.shape == (1024,32,2)
    busy = int(recent_writes.sum() > 512)
    cost = prefixes[:,:,busy].mean(axis=1, dtype=float)/LOG
    mean, sd = float(cost.mean()), float(cost.std(ddof=1))
    return dict(busy=busy, wins=int((recent_writes==busy).sum()), mean=mean, sd=sd, cutoff=mean+sd)


def invite(prefix, cutoff):
    """No access to the other path, any suffix, the row ID or other probe decisions."""
    assert prefix.ndim == 2 and prefix.shape[1] == 32
    observed = prefix.mean(axis=1, dtype=float)/LOG
    return observed, observed > cutoff


def outcomes(suffix, busy, calls):
    """On a called row the suffix likelihood is an equal mixture of two products."""
    nats = suffix.sum(axis=1, dtype=float)
    never = nats[:,busy]/(96*LOG)
    always = (LOG-np.logaddexp(-nats[:,0], -nats[:,1]))/(96*LOG)
    served = np.where(calls, always, never)
    # Diagnostic only. Every passage has the same marginal probability of selection.
    q = calls.mean()
    blind = q*always+(1-q)*never
    return dict(Always=always, Rouse=served, Never=never, Blind=blind)


def measure(costs, calls):
    gains = costs['Rouse']-costs['Always']
    return dict(n=len(calls), called=int(calls.sum()), fraction=float(calls.mean()),
                bpc={k:float(x.mean()) for k,x in costs.items()},
                excess=float(gains.mean()), missed=int((gains>0).sum()),
                lost=float(np.maximum(gains,0).mean()), avoided=float(np.maximum(-gains,0).mean()))


def decide(styles, count, n):
    charged = 128*(n+count)
    targets = dict(Always=256*n,Rouse=charged,Never=128*n,Blind=charged)
    gates = {k:v['bpc']['Rouse'] <= v['bpc']['Always']+.03 for k,v in styles.items()}
    gates['cost'] = 100*charged <= 85*targets['Always']
    gates['passed'] = all(gates.values())
    return dict(targets=targets, saving=1-charged/targets['Always'], gates=gates)


def evaluate(writes, history, test):
    assert test.shape == (1012,128,2)
    rule = calibrate(writes[-1024:],history[-1024:,:32])
    busy = rule['busy']
    prefix, calls = invite(test[:,:32,busy],rule['cutoff'])
    scores = outcomes(test[:,32:],busy,calls)
    styles = {}
    for key, where in zip(STYLES,(slice(506),slice(506,None)), strict=True):
        styles[key] = measure({k:v[where] for k,v in scores.items()},calls[where])
    result = dict(rule=rule, styles=styles, all=measure(scores,calls),
                  **decide(styles,int(calls.sum()),len(calls)))
    return result, dict(prefix=prefix, called=calls, **scores)


def main(prior, out):
    cases, rows = {}, []
    for i in range(TRIALS):
        key = f'{i:02}'
        folder = prior/key/f'0{2+i%2}'/'Fresh'/'Twice'
        with np.load(folder/'trace.npz') as z:
            writes, history = z['updates'], z['online']
        test = np.load(folder/'test_16384.npy')
        assert np.isfinite(test).all() and test.min() >= 0
        assert np.isfinite(history[-1024:]).all() and history[-1024:].min() >= 0
        item, raw = evaluate(writes,history,test)
        cases[key] = item
        rows.append(raw)
        print(key,item['gates'],'saved',item['saving'],'extra',
              *(round(item['styles'][k]['excess'],6) for k in STYLES))
    counts = {k:sum(x['gates'][k] for x in cases.values()) for k in ('cost','story','play','passed')}
    summary = dict(cases=cases, counts=counts, passed=counts['passed']==TRIALS)
    print('Criteria',counts)
    out.mkdir(parents=True,exist_ok=False)
    arrays = {k:np.stack([x[k] for x in rows]) for k in rows[0]}
    np.savez(out/'passages.npz',**arrays)
    (out/'summary.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    template = Path(__file__).with_suffix('.html.in').read_text()
    payload = dict(summary=summary,prefix=arrays['prefix'].tolist(),
                   benefit=(arrays['Never']-arrays['Always']).tolist())
    (out/'comparison.html').write_text(template.replace('@DATA@',json.dumps(payload,allow_nan=False)))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    main(*map(Path,sys.argv[1:]))
