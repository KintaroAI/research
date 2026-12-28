"""F140. Compare a second opportunity with the original calls and a blind assignment."""
from pathlib import Path
import json
import sys

import numpy as np

from return_score import score as original, LOG, N, STREAMS, PARTS, SEEDS


def late_outcome(raw, busy):
    """Counterfactual on a skipped call. No retrospective mixing of targets 33–64."""
    observed = raw[:,32:64].sum(1,dtype=float)
    winner = observed.argmin(1)
    totals = np.cumsum(raw[:,64:],axis=1,dtype=float)
    i = np.arange(len(raw))
    lead = totals[i,:,1-winner] - totals[i,:,winner]
    hit = lead >= 8*LOG
    duration = np.where(hit.any(1),1+hit.argmax(1),64)
    seen = totals[i,duration-1]
    together = LOG-np.logaddexp(-seen[:,0],-seen[:,1])
    rest = totals[i,-1,winner]-seen[i,winner]
    loss = (observed[:,busy]+together+rest)/(96*LOG)
    return winner, duration, loss


def on_stream(raw, busy, cutoff, late_cutoff):
    scores, prefixes, early_steps, winner = original(raw, busy, cutoff)
    late_winner, late_steps, conditional = late_outcome(raw, busy)
    early = prefixes == 2
    late = ~early & (raw[:,32:64,busy].mean(1,dtype=float)/LOG > late_cutoff)
    calls = np.where(early,32,np.where(late,64,0))
    duration = np.where(late,late_steps,early_steps)
    bpc = np.empty((len(raw),7))
    bpc[:,[0,1,2,5,6]] = scores
    bpc[:,3] = np.where(late,conditional,scores[:,2])
    # Reserve column 4 for the result IF all first skips get a late call.
    # The blind control is applied after computing the call rate for the pair.
    bpc[:,4] = np.where(early,scores[:,2],conditional)
    bills = np.full(bpc.shape,128.)
    bills[:,0] = 256
    bills[:,1] = 160
    bills[:,2] = np.where(early,160+early_steps.astype(int),128)
    bills[:,3] = np.where(late,192+late_steps,bills[:,2])
    bills[:,4] = np.where(early,bills[:,2],192+late_steps)
    return bpc, bills, calls, duration, winner, late_winner


def blind(calls, bpc, forecasts):
    """Exact expectation when matching late counts among the same pair's initial skips."""
    eligible = calls[:,:,64:] != 32
    p = float((calls[:,:,64:]==64).sum()/eligible.sum()) if eligible.any() else 0.
    for values in (bpc,forecasts):
        values[...,4] = values[...,2]+p*(values[...,4]-values[...,2])
    return p


def measure(t):
    assert t.ndim==4 and t.shape[-2:]==(4,4) and t.min()>0
    rounds = t.mean((0,1))/1e6
    ms = rounds.mean(0)
    return dict(ms=ms.tolist(), saved=(1-ms/ms[0]).tolist(), rounds=rounds.tolist())


def judge(groups, timing):
    checks = {}
    for j, method in enumerate(('Prefix','Invite','Second'),1):
        seeds = [groups[k] for k in SEEDS]
        row = dict(quality=all(g[k][j]-g[k][0] <= .03 for g in seeds for k in PARTS),
                   work=all(g['saved'][k][j] >= .35 for g in seeds for k in STREAMS),
                   time=all(timing[k]['saved'][j] >= .10 for k in STREAMS),
                   challenge=all(g['First'][5]-g['First'][0] > .03 for g in seeds))
        row['pass'] = all(row.values())
        checks[method] = row
    g = groups['all']
    first = g['First']
    pooled = np.mean(g['curve'],axis=0).tolist()
    rescue = dict(tested=g['calls']['First'][1] < g['n'],
                  first=first[3]<min(first[2],first[4]),
                  all=pooled[3]<min(pooled[2],pooled[4]))
    rescue['pass'] = all(rescue.values())
    return checks, rescue


def summarize(changed, sparse, bpc, forecasts, call, wins, elapsed):
    e = np.arange(N)
    plain = 1-sparse
    returns = np.nonzero(changed)[1].reshape(N,8)
    post = np.arange(320)[None,:] >= 64
    where = dict(First=changed & (changed.cumsum(1)==1),
                 Later=changed & (changed.cumsum(1)>1), Story=post & ~changed,
                 Plain=np.broadcast_to(post,changed.shape))
    plays = bpc[e[:,None],sparse[:,None],returns]
    quiet = wins[e[:,None],sparse[:,None],returns]
    groups = {}
    for key, include in [('all',e>=0), *[(k,e//8%2==j) for j,k in enumerate(SEEDS)],
                         *[(f'trial{i:02}',e//8==i) for i in range(12)]]:
        g = dict(n=int(include.sum()), curve=plays[include].mean(0).tolist(),
                 wins=quiet[include].sum(0).tolist(), calls={}, saved={}, worst={})
        for part, mask in where.items():
            lane = plain if part == 'Plain' else sparse
            selected = mask & include[:,None]
            values = bpc[e,lane][selected]
            g[part] = values.mean(0).tolist()
            routed = call[e,lane][selected]
            g['calls'][part] = [int((routed==target).sum()) for target in (0,32,64)]
            g['worst'][part] = (values-values[:,[0]]).max(0).tolist()
        for k,lane in zip(STREAMS,(plain,sparse)):
            g['saved'][k] = (1-forecasts[e,lane][include,64:].mean((0,1))/256).tolist()
        groups[key] = g
    timing = dict(Plain=measure(elapsed[e,plain,:8]),Sparse=measure(elapsed[e,sparse,:8]),
                  First=measure(elapsed[e,sparse,8:]),Matched=measure(elapsed[e,plain,8:]))
    decision,rescue = judge(groups,timing)
    return dict(groups=groups,timing=timing,decision=decision,rescue=rescue)


def main(out):
    bpc,forecasts = np.empty((2,N,2,320,7),float)
    call,shared,winner,late_winner = np.empty((4,N,2,320),np.int16)
    wins = np.empty((N,2,320),bool)
    elapsed = np.empty((N,2,9,4,4),np.int64)
    training = 0
    for e in range(N):
        for lane,label in enumerate('AB'):
            i = e,lane
            with np.load(out/f'{e:02}{label}.npz') as t:
                busy = int(t['busy'])
                bpc[i],forecasts[i],call[i],shared[i],winner[i],late_winner[i] = on_stream(
                    t['raw'],busy,float(t['cutoff']),float(t['late_cutoff']))
                wins[i] = t['updates']!=busy
                elapsed[i] = t['elapsed']
                training += int(t['train_ns'])
    probs = []
    for first in range(0,N,8):
        block = slice(first,first+8)
        probs.append(blind(call[block],bpc[block],forecasts[block]))
    assert np.isfinite(bpc).all() and forecasts.min()>=128 and forecasts.max()<=256
    np.savez(out/'scores.npz',bpc=bpc,forecasts=forecasts,call=call,shared=shared,
             winner=winner,late_winner=late_winner,blind_p=probs)
    with np.load(out/'schedule.npz') as z:
        result = summarize(z['changed'], (~z['play_A']).astype(int), bpc,forecasts,call,wins,elapsed)
    result.update(train_ms=training/(N*2*320*1e6),blind_p=probs)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Always, Prefix, Invite, Second, Blind, Busy, Quiet. Calls never, early, late.')
    for name in (*SEEDS,'all'):
        g = result['groups'][name]
        print(name)
        for part in PARTS:
            x = np.array(g[part])
            print(part,g['calls'][part],x.round(6),'excess',(x-x[0]).round(6))
        for part in STREAMS:
            print(part,'saved',np.round(g['saved'][part],6))
        print('quiet wins',g['wins'])
    print('ms per train step',result['train_ms'])
    for k,t in result['timing'].items():
        print(k,'ms',np.round(t['ms'],4),'saved',np.round(t['saved'],5))
    print(result['decision'],result['rescue'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
