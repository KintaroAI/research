"""F116. Require agreement between the separate prefix decision and the suffix posterior."""
from pathlib import Path
import json
import sys

import numpy as np

from agreement_text import F112,F114,check,mt
import commitment_score as c

SETS = dict(development=c.SETS['development'],prior=c.SETS['prior'],early=c.SETS['new'],new=c.SETS['new'])
RULES = (*c.BASES,'Adaptive','Odds','Agree','Clock','Hold')


def agreement(prefix_copy,lead):
    """First eight-bit lead for the winner of the prefix. A later reversal can still qualify."""
    assert lead.shape==(len(prefix_copy),96) and prefix_copy.dtype==bool and np.isfinite(lead).all()
    agrees = np.where(prefix_copy[:,None],lead,-lead)>=8.
    return np.where(agrees.any(1),1+agrees.argmax(1),96)


def controls(before,after,order,arm,n):
    """Estimate scheduled duration and independent hold probability from development only."""
    assert before.shape==after.shape==(3072,) and np.all(before<=after)
    extra = int((after-before).sum())
    available = int((96-before).sum())
    p = extra/available if available else 0.
    clock = int(np.floor(after.mean()+.5))
    rng = np.random.default_rng([2950,int(order=='GS'),int(arm=='Least')])
    return clock,p,rng.random(n)<p


def explain(first,d,who,wrong,excess):
    """Partition evidence-based releases. Contributions use all rows in the probe as denominator."""
    assert np.all(d>=first) and np.array_equal(d==96,who==2)
    masks = dict(no_release=d==96)
    for when,test in [('first',d==first),('later',d>first)]:
        for i,label in enumerate(('original','copy')):
            for failed,status in ((True,'lost'),(False,'kept')):
                masks[f'{when}_{label}_{status}'] = test & (who==i) & (wrong==failed)
    assert np.all(np.sum(list(masks.values()),axis=0)==1)
    return {k:dict(n=int(hit.sum()),contribution=float(excess[hit].sum()/len(hit))) for k,hit in masks.items()}


def summarize(rule,result,pre,odds,base,sizes,draws):
    d,loss,choice,wrong = result
    assert np.isfinite(loss).all() and loss.min()>=0
    extra = loss-base['Adaptive']
    changed = loss-odds[1]
    groups = {}
    pos = 0
    cost_rule = rule if rule in c.BASES else 'Adaptive'
    for k,n in sizes.items():
        s = slice(pos,pos+n)
        pos += n
        row = groups[k] = dict(n=n,mean=float(d[s].mean()),bpc=float(loss[s].mean()),
                     delta=float((loss[s]-base['Original'][s]).mean()),
                     vs_current=float((loss[s]-base['Current'][s]).mean()),
                     vs_adaptive=float(extra[s].mean()),vs_odds=float(changed[s].mean()),
                     cost=c.cost(cost_rule,pre[s],d[s]))
        if rule not in c.BASES:
            row.update(released=int((d[s]<96).sum()),copy=int((choice[s]==1).sum()),
                       wrong=int(wrong[s].sum()))
        if rule=='Agree':
            row['release'] = explain(odds[0][s],d[s],choice[s],wrong[s],extra[s])
            row['ci'] = dict(vs_odds=c.first.interval(changed[s],draws),
                             vs_adaptive=c.first.interval(extra[s],draws))
    assert pos==len(loss)
    old = max((g for g in groups if g!='H'),key=lambda g:groups[g]['delta'])
    worst = max(groups,key=lambda g:groups[g]['vs_adaptive'])
    checks = dict(retain=groups[old]['delta']<=.03,acquire=groups['H']['delta']<=-.03,
                  near_current=groups['H']['vs_current']<=.03,
                  near_adaptive=groups[worst]['vs_adaptive']<=.01,work=float(d.mean())<=48.)
    return dict(groups=groups,mean=float(d.mean()),cost=c.cost(cost_rule,pre,d),old=old,worst=worst,
                checks=checks,passed=all(checks.values()))


def combine(prior,early,out,order):
    for root,stamp in ((prior,F112),(early,F114)):
        check(root,stamp,[order+'.npz','answers.npz','summary.json'])
    data = []
    for folder in (prior,early,out):
        with np.load(folder/(order+'.npz')) as archive:
            data.append((archive['nats'],archive['eligible']))
    info = json.loads((out/(order+'.json')).read_bytes())
    for k,v in zip(('raw','mask'),data[-1],strict=True):
        assert mt.digest(v.tobytes())==info[k]
    return tuple(np.concatenate(z) for z in zip(*data,strict=True))


def score(order,arm,raw,mask,early,archive,draws):
    child = 8 if arm=='Most' else 9
    _,hard,bpc = c.first.policies(raw,mask,child)
    a,b = raw[np.arange(len(raw)),32:,hard['Original']],raw[:,32:,child]
    odds,lead,mix = c.stopping(a,b)
    winner = hard['Plain']==child
    agree = agreement(winner,lead)
    assert np.all(agree>=odds)
    clock,p,hold = controls(odds[:3072],agree[:3072],order,arm,len(raw)-3072)
    result = dict(clock=clock,p=p,sets={})
    pos = 0
    for name,sizes in SETS.items():
        n = sum(sizes.values())
        s = slice(pos,pos+n)
        prefix = mask[s].sum(1)
        base = {k:v[s] for k,v in bpc.items()}
        records = {k:(np.zeros(n,int),base[k],hard[k][s],np.zeros(n,bool)) for k in c.BASES}
        plan = dict(Adaptive=np.full(n,96),Odds=odds[s],Agree=agree[s])
        if name!='development':
            planned = hold[pos-3072:pos+n-3072]
            plan.update(Clock=np.full(n,clock),Hold=np.where(planned,96,odds[s]))
        for k,d in plan.items():
            records[k] = (d,*c.commit(a[s],b[s],mix[s],lead[s],d))
        release = agree[s]<96
        np.testing.assert_array_equal(records['Agree'][2][release],winner[s][release])
        np.testing.assert_allclose(records['Adaptive'][1],base['Adaptive'],rtol=0,atol=1e-12)
        rows = result['sets'][name] = {k:summarize(k,v,prefix,records['Odds'],base,sizes,draws)
                                       for k,v in records.items()}
        key = f'{order}_{arm}_{name}_'
        for j,k in enumerate(('d','loss','who')):
            values = np.stack([v[j] for v in records.values()])
            archive[key+k] = values if k=='loss' else values.astype(np.uint8)
        if name!='new':
            tag = key.replace('_early_','_new_')
            with np.load(early/'answers.npz') as prev:
                for k in ('d','who'):
                    np.testing.assert_array_equal(archive[key+k][:6],prev[tag+k][:6],strict=True)
                np.testing.assert_allclose(archive[key+'loss'][:6],prev[tag+'loss'][:6],rtol=0,atol=1e-12)
        r = rows['Agree']
        print(order,arm,name,'Agree',round(r['mean'],3),'dual, largest excess',r['worst'],
              round(r['groups'][r['worst']]['vs_adaptive'],6),r['checks'])
        pos += n
    assert pos==len(mask)
    return result


def decision(cases):
    passed = {arm:{k:all(rows[k]['passed'] for o in cases.values()
                          for rows in o[arm]['sets'].values() if k in rows)
                   for k in RULES} for arm in ('Most','Least')}
    def matched(rows):
        def peak(k):
            return rows[k]['groups'][rows[k]['worst']]['vs_adaptive']
        return all(abs(rows['Agree']['mean']-rows[k]['mean'])<=2 and peak('Agree')<peak(k)
                   for k in ('Clock','Hold'))
    return dict(passed=passed,primary=passed['Most']['Agree'],
                timing=all(matched(o['Most']['sets']['new']) for o in cases.values()))


def main(prior,early,out):
    rng = np.random.default_rng(2951)
    draws = {n:rng.integers(n,size=(4000,n)) for n in (256,512,1024)}
    archive,cases = {},{}
    for order in ('SG','GS'):
        raw,mask = combine(prior,early,out,order)
        assert raw.shape==(18432,128,10) and raw.dtype==np.float64
        cases[order] = {a:score(order,a,raw,mask,early,archive,draws) for a in ('Most','Least')}
    verdict = decision(cases)
    np.savez(out/'answers.npz',**archive)
    report = dict(rules=RULES,cases=cases,decision=verdict)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(verdict)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(*map(Path,sys.argv[1:]))
