"""F493. Rebuild grant controls, exact sequence costs and paired decisions on CPU."""
from pathlib import Path
import sys

import numpy as np

from audit257 import load, digest
from visible_sources import EXTRA

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00481-subword-visible.json'
eq = np.testing.assert_array_equal
METHODS = ('Soft','Selective','Recalibrated','Order','Rotate','Visible')


def near(a,b):
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)


def validate(out, root):
    cfg = load(out/'setup.json')
    end = load(out/'verified.json')
    assert end == load(out/'scores.json') and end['setup'] == digest(out/'setup.json')
    assert digest(SPEC) == cfg['spec_sha256'] and digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    assert cfg['device'] == 'cpu' and cfg['seed'] == 4931
    assert all(x['value'] == 0 for x in cfg['observations'])
    assert len(cfg['checks']['numeric']) == 28 and min(cfg['checks']['useful']) > 0
    for x in cfg['checks']['numeric']:
        for k in ('seen','recent'):
            assert x[k]['mean_abs'] < .10 and x[k]['median_total_abs'] < 1.
    for module,mark in cfg['code'].items():
        assert digest(HERE/(module+'.py')) == mark
    for key,mark in end['raw'].items():
        assert digest(out/(key+'.npz')) == mark
    prior = root/'exp_00490/001_lateaccess'
    assert digest(prior/'verified.json') == EXTRA[490][1] == cfg['sources']['490']
    assert digest(root/'exp_00258/001_dense/terminal.pt') == cfg['weights']
    assert load(prior/'setup.json')['cuts'] == cfg['cuts']
    frozen = load(prior/'verified.json')['raw']
    for key in ('F476',*end['cases']):
        assert digest(prior/(key+'.npz')) == frozen[key]
    assert set(end['cases']) == {'P0G96','P1G96','Pair65536','Pair524288'}
    return cfg, end, prior


def evidence(z,k):
    arr = z[k+'Observed']
    baseline = z['Alone']
    assert arr.shape == baseline.shape == (len(arr),24)
    assert np.isfinite(arr).all() and np.isfinite(baseline).all()
    exact = z[k+'Evidence']
    near(exact,baseline.sum(1)-arr.sum(1))
    return exact


def calibrate(out, prior, cuts, summary):
    with np.load(out/'calibrate.npz') as cal, np.load(prior/'F476.npz') as control:
        scores = evidence(cal,'Missing')
        lead = cal['Lead']
        eq(lead,control['Missinglead'])
        declined = lead <= cuts['cut']
        threshold = max(0.,float(sorted(scores[declined], reverse=True)[46]))
        n = sum(int(v > threshold) for v in scores[declined])
        assert n <= 46 and len(scores) == 3072
        assert summary == dict(eligible=int(declined.sum()), n=3072, count=n, threshold=threshold,
                               positions=760*3072+126*int(declined.sum()))
    return threshold


def assignments(signals, key, cuts, cutoff, lead):
    k = key
    eq(signals[k+'Lead'],lead)
    choose = evidence(signals,k) > cutoff
    ok = lead > cuts['cut']
    small = choose & ~ok
    grants = dict(Selective=ok*.75, Recalibrated=np.where(ok,.75,.0625),
                  Soft=np.where(lead>cuts['old'],.75,.0625),
                  Visible=ok*.75+small/16., Order=ok*.75, Rotate=ok*.75)
    for start in range(0,len(lead),768):
        rows = [i for i in range(start,start+768) if not ok[i]]
        count = sum(small[rows])
        for i in sorted(rows,key=lambda j:(-lead[j],j))[:int(count)]:
            grants['Order'][i] = .0625
        for i,j in enumerate(rows):
            grants['Rotate'][j] = small[rows[i-len(rows)//2]]/16.
    for p,w in grants.items():
        eq(signals[k+p+'Prior'],w)
    return grants


def policy(rows,prior,scope,p,w,stats):
    a,b = prior[scope+'recent'],prior[scope+'candidate']
    right = prior[scope+'right']
    n = len(w)
    assert a.shape == b.shape == (n,32)
    key = scope+p
    eq(rows[key+'Prior'],w)
    high,small = w == .75,w == .0625
    eq(rows[key+'High'],high)
    work = 823+127*(w>0)
    if p in ('Visible','Order','Rotate'):
        work += 126*(~high)
    eq(rows[key+'Positions'],work)
    assert stats['positions'] == work.sum()
    with np.errstate(divide='ignore'):
        x = np.log2(1.-w)[:,None]-a.cumsum(1)
        y = np.log2(w)[:,None]-b.cumsum(1)
    logp = np.logaddexp2(x,y)
    posterior = np.column_stack([w,np.exp2((y-logp)[:,:-1])])
    near(rows[key+'Weight'],posterior)
    near(rows[key+'Cost'],-np.diff(logp,axis=1,prepend=0))
    gain = (logp[:,-1]+a.sum(1))/32
    gain[w == 0.] = 0.
    near(gain,rows[key+'Gain'])
    if p in ('Soft','Selective','Recalibrated'):
        near(gain,prior[key+'Gain'])
    loss = np.maximum(0.,-gain*32)
    assert loss.max() <= 2+1.e-10
    assert loss[small].max(initial=0.) <= np.log2(16/15)+1.e-10
    assert stats['small'] == small.sum() and stats['true_small'] == (small & right).sum()
    assert stats['n'] == n and stats['high'] == high.sum()
    assert stats['wrong_high'] == (high & ~right).sum()
    near(stats['small_right'],(gain*small*right).mean())
    near(stats['small_wrong'],(gain*small*(~right)).mean())
    near(stats['gross'],loss.sum()/(32*n))
    near(stats['gain'],gain.mean())
    near(stats['worst'],loss.max())
    near(stats['small_worst'],loss[small].max(initial=0.))
    for k,t in [('harmed',1e-10),('tenth',.1),('one',1.)]:
        assert stats[k] == (loss > t).sum()
    return gain


def counts(n):
    idx = np.random.default_rng(4931).integers(768,size=(5000*n//768,768))
    return np.array([np.bincount(row,minlength=768) for row in idx],'f8').reshape(5000,n)


def verdict(report, samples, gains, high):
    a,b = gains['Present'],gains['Missing']
    yes,no = a['Visible'],b['Visible']
    m = dict(soft=a['Soft'], present=yes, margin=yes-.9*a['Soft'], missing=no,
             guard=no-b['Selective'], high=high, harmed=-32*no>1.e-10)
    for p in ('Order','Selective','Rotate'):
        m[p] = yes-a[p]
    matrix = np.column_stack(list(m.values()))
    ci = np.percentile(samples@matrix/len(matrix),[2.5,97.5],axis=0)
    tests = dict(zip(m,np.vstack([matrix.mean(0),ci]).T,strict=True))
    for k,v in tests.items():
        near(v,report['ci'][k])
    def help_at(j):
        return (tests['guard'][j] >= -.001 and tests['Selective'][j] > 0
                and tests['Rotate'][j] > 0 and tests['Order'][j] > 0)
    def ok(lo,hi):
        return tests['missing'][lo] >= -.002 and tests['high'][hi] <= .03 and tests['harmed'][hi] <= .03
    def decision(point,clear):
        if point:
            return 'success' if clear else 'inconclusive'
        return 'negative'
    status = 'inconclusive'
    if tests['soft'][0] >= .010 and tests['soft'][1] > 0:
        status = decision(ok(0,0) and tests['margin'][0] >= 0,ok(1,2) and tests['margin'][1] > 0)
    assert report['decision'] == dict(transfer=status,useful=decision(help_at(0),help_at(1)))


def main(out,root):
    cfg,end,prior = validate(out,root)
    threshold = calibrate(out,prior,cfg['cuts'],end['calibrate'])
    tables = {}
    for name,report in end['cases'].items():
        gains = {}
        with np.load(out/(name+'-access.npz')) as sig, np.load(out/(name+'-cost.npz')) as costs:
            with np.load(prior/(name+'.npz')) as source:
                for k in ('Present','Missing'):
                    lead = source[k+'lead']
                    rights = assignments(sig,k,cfg['cuts'],threshold,lead)
                    gains[k] = {p:policy(costs,source,k,p,rights[p],report['rows'][k][p]) for p in METHODS}
                    for p in ('Rotate','Order'):
                        eq(costs[k+p+'Positions'].reshape(-1,768).sum(1),
                           costs[k+'VisiblePositions'].reshape(-1,768).sum(1))
                n = len(lead)
                if n not in tables:
                    tables[n] = counts(n)
                verdict(report,tables[n],gains,rights['Visible'] == .75)
        print('Confirmed',name)
    for k,v in end['decision'].items():
        tests = [end['cases'][x]['decision'][k] for x in ('P0G96','P1G96','Pair524288')]
        assert v == next(state for state in ('negative','inconclusive','success') if state in tests)
    print('Confirmed cutoff, costs, grants, paired intervals and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
