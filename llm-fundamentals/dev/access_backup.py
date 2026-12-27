"""F100 A. Replay activation on F98 trajectories. Checks can affect only later votes."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

MANIFEST = '00e71e04eb71ef6a4245a6ffa1b0455d6b51466ee2af1125470025bd5706dcac'
H = 1/256
OFFSET = 16*128
CUTS = (8,32,64,128)
PHASES = (0,8,16,24)
SKILLS = ('G','S','H')
LIMIT = .03


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class State:
    # Probability order is moving 0, moving 1, backup. No mass in slot 2 while asleep.
    prob: tuple
    enabled: bool = False
    blocks: int = 0


def schedule(rule, phase, state, never, parent):
    """Blocks are eight targets. A check at b sets the state for b+1 through b+4."""
    assert phase in PHASES and len(never) == len(parent) and len(parent)%8 == 0
    t = np.arange(len(parent)//8) + state.blocks - phase//8
    checked = np.zeros(len(t),bool)
    future = False
    if rule == 'check':
        checked = (t>=0) & (t%4 == 0)
        # Read only paid scores. A completed probe can never change its own vote.
        gain = (never.reshape(-1,8)[checked] - parent.reshape(-1,8)[checked]).mean(1)
        decisions = np.r_[state.enabled, gain > LIMIT]
        enabled = decisions[np.cumsum(checked)-checked]
        future = bool(decisions[-1])
    elif rule == 'clock':
        enabled = (t>=0) & (t%4 < 2)
    elif rule in ('always','never'):
        enabled = np.full(len(t),rule=='always')
    else:
        raise ValueError(rule)
    return enabled, checked, future


def route(prob, raw, active, parent):
    """Use past outcomes only. Split or merge before the first score of a new interval."""
    assert raw.shape == (len(active)*8,3)
    assert abs(sum(prob)-1) < 1e-12
    a,b,c = prob
    mask = np.repeat(active,8)
    result = np.empty(len(mask))
    pair_scale, triple_scale = 1-2*H, 1-1.5*H
    bits = raw.copy()
    bits[~mask,2] = 0
    for i,((x,y,z),vote) in enumerate(zip(np.exp2(-bits).tolist(),mask.tolist(),strict=True)):
        if vote:
            if c == 0:
                if parent == 0:
                    a = c = a*.5
                else:
                    b = c = b*.5
            a,b,c = a*x,b*y,c*z
            total = a+b+c
            scale = triple_scale/total
            a,b,c = a*scale+H/2,b*scale+H/2,c*scale+H/2
        else:
            if c:
                if parent == 0:
                    a += c
                else:
                    b += c
                c = 0.
            a,b = a*x,b*y
            total = a+b
            a = H+pair_scale*a/total
            b = 1-a
        result[i] = -math.log2(total)
    assert np.isfinite(result).all() and result.min() > -1e-12
    return result, (a,b,c)


def play(rule,phase,state,raw,never,parent):
    active,probes,future = schedule(rule,phase,state,never,raw[:,2])
    costs,prob = route(state.prob,raw,active,parent)
    return costs,State(prob,future,state.blocks+len(active)),active,probes


def ordered(bits,parent):
    cols = [2 if i==parent else i for i in range(2)]+[parent]
    return bits[...,cols].copy()


def assess(rule,phase,initial,stream,never,prefix,returns,parent):
    loss,state,vote,probe = play(rule,phase,initial,stream,never,parent)
    begin = (prefix-16)*128
    part = slice(begin//8,None)
    # Count only entire decision windows inside the uninterrupted H suffix.
    starts = np.flatnonzero(probe)+1
    starts = starts[(starts>=begin//8) & (starts+4<=len(vote))]
    starts = starts[vote[starts]]
    extra = loss-never
    harms = sum(float(extra[b*8:b*8+32].mean()) > LIMIT for b in starts)
    result = dict(online=float(loss[begin:].mean()), paid=int((vote|probe)[part].sum()*8),
                  votes=int(vote[part].sum()*8),enabled=len(starts),harmful=harms,
                  prior=state.prob, pending=state.enabled)
    recorded = dict(cost=loss, active=vote, check=probe)
    for skill,(rows,baseline) in returns.items():
        examples = [play(rule,phase,state,row,base,parent)
                    for row,base in zip(rows,baseline,strict=True)]
        scores = np.stack([e[0] for e in examples])
        masks = np.stack([e[2] for e in examples])
        probes = np.stack([e[3] for e in examples])
        result[skill] = [float(scores[:,:k].mean()) for k in CUTS]
        result[skill+'_each'] = scores.mean(1).tolist()
        result[skill+'_paid'] = int((masks|probes).sum()*8)
        result[skill+'_votes'] = int(masks.sum()*8)
        result[skill+'_first'] = [int(r.argmax()*8) if r.any() else None for r in masks]
        recorded[skill+'_cost'] = scores
        recorded[skill+'_active'] = masks
    return result,recorded


def check(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-11)


def aggregate(arms,rule):
    group = [arms[rule+str(p)] for p in PHASES]
    full = arms['always']
    gaps = {k:float(np.mean([a[k][-1] for a in group]))-full[k][-1] for k in SKILLS}
    gaps['online'] = float(np.mean([a['online'] for a in group]))-full['online']
    paid = float(np.mean([a['paid'] for a in group]))/full['paid']
    worst = {k:max(a[k][-1]-full[k][-1] for a in group) for k in SKILLS}
    worst['online'] = max(a['online']-full['online'] for a in group)
    worst['paid'] = max(a['paid']/full['paid'] for a in group)
    return dict(gaps=gaps,paid_fraction=paid,worst=worst,
                passed=max(gaps.values()) <= LIMIT and paid <= .5)


def case(source,item,out):
    # Parent selection and all training happened in F98. Never and Always must replay exactly.
    ref = item['arms']['reference']
    parent = ref['parent']
    raw = source['reference_bits'].reshape(-1,3)
    verify_pair = source['share_bits'].reshape(-1,3)[:,:2]
    np.testing.assert_array_equal(raw[:OFFSET,:2],verify_pair[:OFFSET])
    stream = ordered(raw[OFFSET:],parent)
    np.testing.assert_array_equal(stream[:,:2],verify_pair[OFFSET:])
    assert len(stream)==(item['prefix']+512-16)*128
    _,prob = route((*source['prior'],0.),raw[:OFFSET],np.zeros(OFFSET//8,bool),parent)
    initial = State(prob)
    never,final = route(prob,stream,np.zeros(len(stream)//8,bool),parent)
    check(never,source['share_online'].ravel()[OFFSET:])
    check(final[:2],source['share_next'])
    returns = {}
    for k in SKILLS:
        rows = source['reference_test_H'][:4096] if k=='H' else source['reference_ret_'+k]
        rows = ordered(rows.reshape(32,128,3),parent)
        baseline = np.stack([route(final,row,np.zeros(16,bool),parent)[0] for row in rows])
        returns[k] = rows,baseline
    arms,records = {},{}
    for rule in ('never','always','clock','check'):
        for phase in ((0,) if rule in ('never','always') else PHASES):
            name = rule if rule in ('never','always') else rule+str(phase)
            arms[name],trace = assess(rule,phase,initial,stream,never,item['prefix'],returns,parent)
            records.update({name+'_'+k:v for k,v in trace.items()})
    check(records['always_cost'],source['reference_online'].ravel()[OFFSET:])
    check(arms['always']['prior'],ordered(source['reference_next'],parent))
    for k in 'GS':
        check(arms['always'][k][-1],ref['returns'][k])
        check(arms['never'][k][-1],item['arms']['share']['returns'][k])
    np.savez_compressed(out,**records)
    stats = {r:aggregate(arms,r) for r in ('check','clock')}
    return dict(arms=arms,passed={k:v['passed'] for k,v in stats.items()},stats=stats,
                parent=parent, prefix=item['prefix'], change=item['change'])


def run(source,out):
    manifest = source/'SHA256SUMS'
    assert digest(manifest)==MANIFEST
    hashes = {name:h for h,name in (s.split() for s in manifest.read_text().splitlines())}
    assert digest(source/'summary.json') == hashes['summary.json']
    original = json.loads((source/'summary.json').read_text())
    assert len(original['cases'])==12 and original['seed']==2701
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    cases = {}
    for key,item in original['cases'].items():
        file = key+'.npz'
        assert digest(source/file)==hashes[file]
        with np.load(source/file) as z:
            c = case(z,item,out/file)
        cases[key] = c
        print(key,c['passed'],c['stats']['check']['gaps'],c['stats']['check']['paid_fraction'])
    conflicts = [x['arms'] for x in cases.values() if x['change']=='io']
    eligible = len(conflicts)==4 and all(a['never']['G'][-1]-a['always']['G'][-1]>LIMIT
                                         for a in conflicts)
    assert eligible
    totals = {}
    for r in ('clock','check'):
        totals[r] = dict(passed=sum(c['passed'][r] for c in cases.values()),
                         paid=sum(c['arms'][r+str(p)]['paid'] for c in cases.values() for p in PHASES),
                         swap_G=float(np.mean([a[r+str(p)]['G'][-1] for a in conflicts for p in PHASES])))
    prefer = (totals['check']['passed']==12 and totals['check']['paid']<=totals['clock']['paid']
              and totals['check']['swap_G']<totals['clock']['swap_G'])
    summary = dict(cases=cases,totals=totals,prefer_check=prefer,eligible=eligible,source=MANIFEST,
                   script=digest(Path(__file__)),cuts=CUTS)
    print(totals,'prefer check',prefer)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.source,args.out)
