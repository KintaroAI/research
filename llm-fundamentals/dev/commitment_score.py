"""F114. Stop a two-expert posterior mixture at a fixed or evidence-dependent time."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

import guarded_score as first
from commitment_text import F112,check

SETS = dict(development=first.SETS['development'],prior=first.SETS['fresh'],new=first.SETS['fresh'])
BASES = ('Original','Current','Plain','Guard')
DUAL = ('Adaptive','Odds','Reverse','Fixed','Clock','Random')
T,P,BIT = 96,32,np.log(2.)
THRESHOLD = 8.


def schedule(odds,order,arm,length):
    """Use development times alone for both controls, with no information from later sets."""
    assert len(odds)==3072 and np.all((odds>=1)&(odds<=T))
    clock = int(np.floor(odds.mean()+.5))
    rng = np.random.default_rng([2947,int(order=='GS'),int(arm=='Least')])
    blocks = (length+len(odds)-1)//len(odds)
    random = np.concatenate([rng.permutation(odds) for _ in range(blocks)])[:length]
    return clock,random


def stopping(old,copy):
    """An observation affects the decision only after both forecasts for it were charged."""
    assert old.shape==copy.shape==(len(old),T)
    assert np.isfinite(old).all() and np.isfinite(copy).all() and min(old.min(),copy.min())>=0
    gain = np.cumsum(old-copy,axis=1,dtype=np.float64)/BIT
    hit = np.abs(gain)>=THRESHOLD
    d = np.where(hit.any(1),hit.argmax(1)+1,T)
    mixture = first.mix(old,copy)[1]
    return d,gain,mixture


def commit(old,copy,mix,gain,d,reverse=False):
    """Decide on characters 1..d. Use the leader only for characters d+1..96."""
    assert d.shape==(len(old),) and np.all((d>=1)&(d<=T))
    choose = (gain[np.arange(len(old)),d-1]>0) ^ reverse
    tail = np.arange(T)[None,:]>=d[:,None]
    winner = np.where(choose[:,None],copy,old)
    loss = np.where(tail,winner,mix).mean(1)/BIT
    later = ((old-copy)*tail).sum(1)
    wrong = np.where(choose,later<0,later>0)
    # 0 and 1 indicate the best original or the copy. 2 means a complete mixture.
    return loss,np.where(d<T,choose.astype(int),2),wrong


def cost(name,k,d):
    """Neural positions per episode with retained prefix, repeated prefix or no cache."""
    assert k.shape==d.shape and np.all((d>=0)&(d<=T))
    candidates = k.astype(int) + int(name not in ('Original','Current'))
    prefixes = P*candidates
    dual = name in DUAL
    assert (d.min()>=1) if dual else (d.max()==0)
    cached = prefixes+T+d
    reread = cached+P*(2 if dual else 1)
    def total(n):
        return P*n+n*(n+1)//2
    uncached = prefixes+total(T)+total(d.astype(int))
    return dict(prefixes=int(candidates.sum()),cached=int(cached.sum()),reread=int(reread.sum()),
                uncached=int(uncached.sum()))


def record(name,k,d,winner,wrong,loss,base,sizes,draws):
    assert np.isfinite(loss).all() and loss.min()>=0
    extra = loss-base['Adaptive']
    over = loss>np.minimum(base['Alone'],base['Original'])+1/T+1e-12
    if name=='Adaptive':
        assert not over.any()
    groups = {}
    start = 0
    for key,n in sizes.items():
        g = slice(start,start+n)
        start += n
        group = groups[key] = dict(n=n,bpc=float(loss[g].mean()),
                            delta=float((loss[g]-base['Original'][g]).mean()),
                            vs_current=float((loss[g]-base['Current'][g]).mean()),
                            vs_adaptive=float(extra[g].mean()))
        if name in DUAL:
            group.update(mean=float(d[g].mean()),early=int((d[g]<T).sum()),
                         copy=int((winner[g]==1).sum()),wrong=int(wrong[g].sum()),over=int(over[g].sum()))
        if name=='Odds':
            group['ci'] = first.interval(extra[g],draws)
    assert start==len(loss)
    old = max((g for g in groups if g!='H'),key=lambda g:groups[g]['delta'])
    worst = max(groups,key=lambda g:groups[g]['vs_adaptive'])
    checks = dict(retain=groups[old]['delta']<=.03,acquire=groups['H']['delta']<=-.03,
                  near_current=groups['H']['vs_current']<=.03,
                  near_adaptive=groups[worst]['vs_adaptive']<=.01,work=float(d.mean())<=48.)
    return dict(groups=groups,mean=float(d.mean()),cost=cost(name,k,d),old=old,worst=worst,
                checks=checks,passed=all(checks.values()))


def reference(prior,out,order):
    check(prior,F112,[order+'.npz','answers.npz','summary.json'])
    arrays = []
    for folder in (prior,out):
        with np.load(folder/(order+'.npz')) as z:
            arrays.append((z['nats'],z['eligible']))
    info = json.loads((out/(order+'.json')).read_text())
    assert all(sha256(x.tobytes()).hexdigest()==info[key]
               for x,key in zip(arrays[1],('raw','mask'),strict=True))
    return tuple(np.concatenate(items) for items in zip(*arrays,strict=True))


def score(raw,mask,order,arm,prior,draws,archive):
    child = 8 if arm=='Most' else 9
    _,who,bpc = first.policies(raw,mask,child)
    key = order+'_'+arm+'_'
    with np.load(prior/'answers.npz') as f:
        np.testing.assert_array_equal(np.stack(list(who.values()))[:,:8192],f[key+'who'])
        np.testing.assert_allclose(np.stack(list(bpc.values()))[:,:8192],f[key+'loss'],atol=1e-12,rtol=0)
    idx = np.arange(len(mask))
    a,b = raw[idx,P:,who['Original']],raw[:,P:,child]
    duration,gain,mix = stopping(a,b)
    clock,times = schedule(duration[:3072],order,arm,len(idx)-3072)
    result = dict(clock=clock,sets={})
    start = 0
    for part,sizes in SETS.items():
        n = sum(sizes.values())
        s = slice(start,start+n)
        policies = dict(Adaptive=np.full(n,T),Odds=duration[s],Reverse=duration[s],Fixed=np.full(n,24))
        if part!='development':
            policies.update(Clock=np.full(n,clock),Random=times[start-3072:start+n-3072])
        base = {k:v[s] for k,v in bpc.items()}
        records = result['sets'][part] = {}
        winners,rows,lengths = [],[],[]
        k = mask[s].sum(1)
        for method in (*BASES,*policies):
            if method in BASES:
                loss = base[method]
                choice = who[method][s]
                d = np.zeros(n,int)
                wrong = np.zeros(n,bool)
            else:
                d = policies[method]
                loss,choice,wrong = commit(a[s],b[s],mix[s],gain[s],d,method=='Reverse')
                if method=='Adaptive':
                    np.testing.assert_allclose(loss,base['Adaptive'],rtol=0,atol=1e-12)
            records[method] = record(method,k,d,choice,wrong,loss,base,sizes,draws)
            rows.append(loss)
            winners.append(choice)
            lengths.append(d)
        archive[key+part+'_loss'] = np.stack(rows)
        archive[key+part+'_d'] = np.stack(lengths).astype(np.uint8)
        archive[key+part+'_who'] = np.stack(winners).astype(np.uint8)
        odds = records['Odds']
        print(order,arm,part,'Odds mean',round(odds['mean'],3),'worst excess',
              odds['worst'],round(odds['groups'][odds['worst']]['vs_adaptive'],6),odds['checks'])
        start += n
    assert start==len(mask)
    return result


def decision(cases):
    passed = {}
    for arm in ('Most','Least'):
        passed[arm] = {m:all(rows[m]['passed'] for case in cases.values()
                              for rows in case[arm]['sets'].values() if m in rows)
                       for m in (*BASES,*DUAL)}
    def compare(rows):
        odds = rows['Odds']
        def excess(rule):
            return rule['groups'][rule['worst']]['vs_adaptive']
        return all(abs(odds['mean']-rows[m]['mean'])<=2 and excess(odds)<excess(rows[m])
                   for m in ('Clock','Random'))
    timing = all(compare(case['Most']['sets']['new']) for case in cases.values())
    return dict(passed=passed,primary=passed['Most']['Odds'],timing=timing)


def main(prior,out):
    rng = np.random.default_rng(2948)
    draws = {n:rng.integers(n,size=(4000,n)) for n in (256,512,1024)}
    archive,cases = {},{}
    for order in ('SG','GS'):
        raw,mask = reference(prior,out,order)
        assert raw.shape==(13312,128,10) and raw.dtype==np.float64
        cases[order] = {arm:score(raw,mask,order,arm,prior,draws,archive) for arm in ('Most','Least')}
    verdict = decision(cases)
    np.savez(out/'answers.npz',**archive)
    report = dict(rules=[*BASES,*DUAL],cases=cases,decision=verdict)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(verdict)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(*map(Path,sys.argv[1:]))
