"""F139. Decisions on pre-update costs, evaluation on separately held stream identities."""
import json
from pathlib import Path
import sys

import numpy as np

from invite_release import combine, LOG

N = 96
SEEDS = ('2702','2703')
STREAMS = ('Plain','Sparse')
PARTS = ('First','Later','Story','Plain')


def score(raw, busy, cutoff):
    winner = raw[:, :32].sum(1, dtype=float).argmin(1)
    call = raw[:, :32, busy].mean(1, dtype=float)/LOG > cutoff
    # Reuse exactly the three registered F138 policies. Both individual scores
    # are diagnostics for the ability still present at this point in time.
    result = combine(raw, busy, call)
    alone = raw[:, 32:].sum(1, dtype=float)/(96*LOG)
    bits = np.column_stack([*result['bpc'][[0,3,4]], alone[:,busy], alone[:,1-busy]])
    return bits, 1+call, result['dual'][4], winner


def measure(times):
    # episodes, selected passages, rounds, methods
    assert times.ndim == 4 and times.shape[-2:] == (3, 3) and times.min() > 0
    rounds = times.mean(axis=(0,1))/1e6
    ms = rounds.mean(0)
    return dict(ms=ms.tolist(), saved=(1-ms/ms[0]).tolist(), rounds=rounds.tolist())


def gates(groups, timing):
    checks = {}
    for j, name in enumerate(('Prefix','Invite'), start=1):
        seeds = [groups[k] for k in SEEDS]
        row = dict(quality=all(g[k][j]-g[k][0] <= .03 for g in seeds for k in PARTS),
                   work=all(g['saved'][k][j] >= .35 for g in seeds for k in STREAMS),
                   time=all(timing[k]['saved'][j] >= .10 for k in STREAMS),
                   challenge=all(g['First'][3]-g['First'][0] > .03 for g in seeds))
        row['pass'] = all(row.values())
        checks[name] = row
    return checks


def report(changed, sparse, bpc, calls, shared, win, elapsed):
    # Convert to (episode, condition, post-introduction row). The evaluator
    # alone distinguishes changes from stories. Keep duplicate timing draws.
    e = np.arange(N)
    plain = 1-sparse
    returned = np.nonzero(changed)[1].reshape(N,8)
    post = np.arange(320)[None,:] >= 64
    where = dict(First=changed & (changed.cumsum(1)==1),
                 Later=changed & (changed.cumsum(1)>1), Story=post & ~changed,
                 Plain=np.broadcast_to(post,changed.shape))
    prices = np.stack((np.full_like(shared,256), np.full_like(shared,160),
                       np.where(calls==1,128,160+shared)), axis=-1)
    plays = bpc[e[:,None], sparse[:,None], returned]
    quiet = win[e[:,None], sparse[:,None], returned]
    groups = {}
    for key, include in [('all', e>=0), *[(k,e//8%2==j) for j,k in enumerate(SEEDS)],
                         *[(f'trial{i:02}',e//8==i) for i in range(12)]]:
        g = dict(n=int(include.sum()), curve=plays[include].mean(0).tolist(),
                 wins=quiet[include].sum(0).tolist(), calls={}, saved={}, worst={})
        for part, mask in where.items():
            lane = plain if part == 'Plain' else sparse
            selected = mask & include[:,None]
            values = bpc[e,lane][selected]
            g[part] = values.mean(0).tolist()
            g['calls'][part] = int((calls[e,lane][selected]==2).sum())
            g['worst'][part] = (values-values[:,[0]]).max(0).tolist()
        for k,lane in zip(STREAMS,(plain,sparse)):
            g['saved'][k] = (1-prices[e,lane][include,64:].mean((0,1))/256).tolist()
        groups[key] = g
    timing = dict(Plain=measure(elapsed[e,plain,:8]), Sparse=measure(elapsed[e,sparse,:8]),
                  First=measure(elapsed[e,sparse,8:]), Matched=measure(elapsed[e,plain,8:]))
    return dict(groups=groups, timing=timing, decision=gates(groups,timing))


def main(out):
    bpc = np.empty((N,2,320,5),dtype=float)
    calls,shared,winner = np.empty((3,N,2,320),dtype=np.int16)
    win = np.empty_like(calls, dtype=bool)
    elapsed = np.empty((N,2,9,3,3),np.int64)
    training = 0
    for e in range(N):
        for l,variant in enumerate('AB'):
            with np.load(out/f'{e:02}{variant}.npz') as t:
                busy = int(t['busy'])
                target = (e,l)
                bpc[target],calls[target],shared[target],winner[target] = score(
                    t['raw'], busy, float(t['cutoff']))
                win[target] = t['updates'] != busy
                elapsed[target] = t['elapsed']
                training += int(t['train_ns'])
    np.savez(out/'scores.npz',bpc=bpc,calls=calls,shared=shared,winner=winner)
    with np.load(out/'schedule.npz') as schedule:
        result = report(schedule['changed'], (~schedule['play_A']).astype(int),
                        bpc,calls,shared,win,elapsed)
    result['train_ms'] = training/(N*2*320*1e6)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name in (*SEEDS,'all'):
        print(name)
        for part in PARTS:
            print(part,np.round(result['groups'][name][part],6))
    print('ms per training update',result['train_ms'])
    for k,t in result['timing'].items():
        print(k, 'ms', np.round(t['ms'],4), 'saved', np.round(t['saved'],4))
    print(result['decision'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
