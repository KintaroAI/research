"""F112. Compare fixed prefix margins and two causal mixtures on the same frozen losses."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

BITS = np.log(2.)
P, T, N = 32, 96, 8192
BIASES = {'Plain':0.,'Guard':2.,'Loose':-2.}
RULES = ('Original','Current','Alone',*BIASES,'Half','Adaptive')
SOURCES = ('Most','Least','Retro')
MARGIN = .03
SETS = {
    'development': dict(zip(('S','Sio','G','Gio','end-S','end-G','H'),
                            (512,512,512,512,256,256,512),strict=True)),
    'fresh': dict.fromkeys(('S','Sio','G','Gio','H'),1024)
}


def mix(old, extra):
    """Predict each observed character in nats using only previous targets as evidence."""
    half = BITS - np.logaddexp(-old,-extra)
    # Posterior masses are proportional to the likelihoods through character i-1.
    a,b = np.zeros(len(old)),np.zeros(len(old))
    adaptive = np.empty_like(old,dtype=np.float64)
    for i in range(old.shape[1]):
        before = np.logaddexp(a,b)
        a -= old[:,i]
        b -= extra[:,i]
        adaptive[:,i] = before - np.logaddexp(a,b)
    return half,adaptive


def policies(nats, mask, j):
    """Route by the prefix. A slot number is a versioned model ID. Mixtures have no winner."""
    assert nats.shape == (len(mask),P+T,10) and mask.shape == (len(mask),4)
    assert j in range(4,10) and mask.dtype == bool and mask.any(1).all()
    assert np.isfinite(nats).all() and nats.min() >= 0
    ix = np.arange(len(mask))
    prefix = nats[:,:P].sum(1,dtype=np.float64)
    original = np.where(mask,prefix[:,:4],np.inf).argmin(1)
    current = 4 + np.where(mask,prefix[:,4:8],np.inf).argmin(1)
    advantage = (prefix[ix,original]-prefix[:,j])/BITS
    winner = dict(Original=original,Current=current,Alone=np.full(len(mask),j))
    for name,threshold in BIASES.items():
        winner[name] = np.where(advantage > threshold,j,original)
    suffix = nats[:,P:].astype(np.float64)
    bpc = {k:suffix[ix,:,v].mean(1)/BITS for k,v in winner.items()}
    half,adaptive = mix(suffix[ix,:,original],suffix[:,:,j])
    bpc.update(Half=half.mean(1)/BITS,Adaptive=adaptive.mean(1)/BITS)
    best = np.minimum(bpc['Original'],bpc['Alone'])
    assert np.all(bpc['Adaptive'] <= best+1/T+1e-12)
    assert all(np.isfinite(v).all() and v.min() >= -1e-12 for v in bpc.values())
    return advantage,winner,bpc


def budget(method, eligible):
    """Count a full pass for every suffix model, including its re-read prefix."""
    models = 1 if method == 'Alone' else (4 if method in ('Original','Current') else 5)
    passes = 2 if method in ('Half','Adaptive') else 1
    prefixes = 0 if models == 1 else int(eligible.sum()) + (models==5)*len(eligible)
    return dict(weight_bytes=4*562176*models, table_bytes=0 if models==1 else (27**2+27**3)*16,
                prefixes=prefixes,passes=passes*len(eligible),
                targets=P*prefixes+(P+T)*passes*len(eligible))


def criteria(groups):
    worst = max((k for k in groups if k!='H'),key=lambda k:groups[k]['delta'])
    checks = dict(retain=groups[worst]['delta']<=MARGIN,
                  acquire=groups['H']['delta']<=-MARGIN,
                  near_current=groups['H']['vs_current']<=MARGIN)
    return dict(worst=worst,checks=checks,passed=all(checks.values()))


def bootstrap():
    rng = np.random.default_rng(2945)
    return {n:rng.integers(0,n,(4000,n)) for n in (256,512,1024)}


def interval(change,draws):
    return np.percentile(change[draws[len(change)]].mean(1),[2.5,97.5]).tolist()


def summarize(mask, winner, bpc, j, start, sizes, draws):
    rows = slice(start,start+sum(sizes.values()))
    details = {}
    for name,values in bpc.items():
        group = {}
        cursor = start
        for k,n in sizes.items():
            g = slice(cursor,cursor+n)
            cursor += n
            d = values[g]-bpc['Original'][g]
            w = values[g]-bpc['Plain'][g]
            r = values[g]-bpc['Current'][g]
            info = group[k] = dict(n=n,bpc=float(values[g].mean()),delta=float(d.mean()),
                                   vs_plain=float(w.mean()),vs_current=float(r.mean()),
                                   helped=int((d<0).sum()),hurt=int((d>0).sum()),
                                   better=int((w<0).sum()),worse=int((w>0).sum()))
            if name in BIASES:
                info.update(wins=int((winner[name][g]==j).sum()),
                            switches=int((winner[name][g]!=winner['Plain'][g]).sum()))
            if name=='Guard':
                info['ci'] = dict(delta=interval(d,draws),vs_plain=interval(w,draws))
                if k=='H':
                    info['ci']['vs_current'] = interval(r,draws)
        details[name] = dict(groups=group,cost=budget(name,mask[rows]),**criteria(group))
    return details


def decision(cases):
    """Require a method to pass both sets in both orders. Only Most/Guard is primary."""
    passed = {source:{rule:all(by_order[source][part][rule]['passed']
                               for by_order in cases.values() for part in SETS)
                      for rule in RULES} for source in SOURCES}
    primary = passed['Most']['Guard']
    rescue = primary and not passed['Most']['Plain']
    def advantage(fresh):
        def worst(k):
            return fresh[k]['groups'][fresh[k]['worst']]['delta']
        return (worst('Guard') < min(worst('Plain'),worst('Loose'))
                and fresh['Guard']['groups']['H']['vs_plain'] <= MARGIN)
    consistent = all(advantage(c['Most']['fresh']) for c in cases.values())
    return dict(passed=passed,primary=primary,rescue=rescue,consistent=consistent)


def main(out):
    draws = bootstrap()
    cases,answers = {},{}
    for order in ('SG','GS'):
        info = json.loads((out/(order+'.json')).read_text())
        with np.load(out/(order+'.npz')) as data:
            nats,mask = data['nats'],data['eligible']
        assert nats.shape == (N,P+T,10) and sha256(nats.tobytes()).hexdigest()==info['raw']
        assert sha256(mask.tobytes()).hexdigest()==info['mask']
        cases[order] = {}
        for source,j in zip(SOURCES,(8,9,4+info['chosen']['Most']),strict=True):
            advantage,winner,bpc = policies(nats,mask,j)
            key = order+'_'+source+'_'
            answers[key+'advantage'] = advantage
            answers[key+'who'] = np.stack(list(winner.values())).astype(np.uint8)
            answers[key+'loss'] = np.stack(list(bpc.values()))
            arm = cases[order][source] = {}
            start = 0
            for part,sizes in SETS.items():
                result = arm[part] = summarize(mask,winner,bpc,j,start,sizes,draws)
                g = result['Guard']
                print(order,source,part,'Guard',g['worst'],round(g['groups'][g['worst']]['delta'],6),
                      'H',round(g['groups']['H']['delta'],6),g['checks'])
                start += sum(sizes.values())
            assert start == N
    verdict = decision(cases)
    report = dict(rules=RULES,cases=cases,decision=verdict)
    np.savez(out/'answers.npz',**answers)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(verdict)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(Path(sys.argv[1]))
