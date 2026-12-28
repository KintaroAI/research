"""F141. Replay continuous calls on full pre-update traces and matched changes."""
from pathlib import Path
import json
import sys

import numpy as np

from chance_score import LOG, N, PARTS, SEEDS, STREAMS, measure, on_stream

METHODS = ('Always', 'Second', 'Error', 'Confidence')


def signals(raw, entropy):
    """Target j is still hidden. Its predictive entropy is already available."""
    assert raw.shape == entropy.shape == (len(raw), 128, 2)
    observed = np.cumsum(raw, axis=1, dtype=float)
    predictive = np.cumsum(entropy, axis=1, dtype=float)
    observed = np.pad(observed, ((0,0),(1,0),(0,0)))
    loss = (observed[:,32:-1] - observed[:,:-33]) / 32
    uncertainty = (predictive[:,32:] - predictive[:,16:-16]) / 16
    return loss, uncertainty


def calibrated(loss, uncertainty):
    """Return per-reader thresholds. Only the first 64 rows supply calibration."""
    def standard(x):
        history = x[:64]
        mean = history.mean((0,1))
        sd = history.std((0,1), ddof=1)
        assert (sd > 0).all()
        return (x - mean) / sd

    def cutoff(x):
        peaks = np.sort(x[:64].max(axis=1), axis=0)
        limit = peaks[-19:-17].mean(axis=0)
        assert ((peaks > limit).sum(axis=0) == 18).all()
        return limit

    z, h = standard(loss), standard(uncertainty)
    return z, h, cutoff(z), cutoff(np.maximum(z,h))


def continuous(raw, busy, eligible, entropy_only):
    """Follow each passage in order. A dormant reader cannot initiate an alert."""
    n = len(raw)
    assert eligible.shape == entropy_only.shape == (n,96,2)
    ix = np.arange(n)
    lags = np.pad(raw.cumsum(axis=1,dtype=float), ((0,0),(1,0),(0,0)))
    winners = (lags[:,32:-1] - lags[:,:-33]).argmin(axis=2)
    solo = np.full(n, busy, dtype=np.int8)
    mixing = np.zeros(n, bool)
    allowed = np.zeros(n, int)
    prefix = np.zeros(n, int)
    lead = np.zeros(n, float)
    routes = np.empty((n,96), np.int8)
    solely = np.empty((n,96), bool)
    for j in range(96):
        start = ~mixing & (j >= allowed) & eligible[ix, j, solo]
        solely[:,j] = start & entropy_only[ix, j, solo]
        prefix[start] = winners[start,j]
        lead[start] = 0.
        mixing |= start
        routes[:,j] = np.where(mixing,2,solo)
        lead += raw[:,32+j,1].astype(float) - raw[:,32+j,0]
        stop = mixing & (np.where(prefix==0,lead,-lead) >= 8*LOG)
        mixing[stop] = False
        solo[stop] = prefix[stop]
        allowed[stop] = j+17
    return routes, solely


def charges(routes):
    """The cache retained through the last joint target must be paid for once."""
    return 128 + np.where(routes == 2, np.arange(33,129), 0).max(axis=-1)


def emitted(raw, routes):
    """Per-target loss in bits. Start a fresh equal mixture on each activation."""
    n = len(raw)
    assert routes.shape == (n,4,96)
    observed = raw[:,32:].astype(float)
    paid = np.pad(observed.cumsum(axis=1), ((0,0),(1,0),(0,0)))
    shared = routes == 2
    solos = np.maximum.accumulate(np.where(shared,0,np.arange(1,97)),axis=-1)
    initial = paid[np.arange(n)[:,None,None],solos]
    total = paid[:,None,1:] - initial
    joint = LOG - np.logaddexp(-total[...,0], -total[...,1])
    mixture = np.diff(joint, axis=2, prepend=0.)
    alone = np.where(routes==0, observed[:,None,:,0], observed[:,None,:,1])
    return np.where(shared,mixture,alone) / LOG


def replay(raw, entropy, busy, cutoff, late_cutoff):
    """Append evaluation-only splices after the natural stream before calling."""
    z,h,low,high = calibrated(*signals(raw,entropy))
    z,h,raw = z[64:], h[64:], raw[64:]
    n = len(raw)
    route = np.full((n,4,96),2,dtype=np.int8)
    bpc, bills, call, steps, early, late = on_stream(raw,busy,cutoff,late_cutoff)
    where = np.arange(32,128)[None,:] - call[:,None]
    chosen = np.where(call==32,early,late)
    route[:,1] = np.where((call[:,None]==0) | (where<0), busy,
                          np.where(where<steps[:,None], 2, chosen[:,None]))
    route[:,2],_ = continuous(raw,busy,z>low,np.zeros_like(z,dtype=bool))
    route[:,3],solely = continuous(raw,busy,np.maximum(z,h)>high,(h>high)&(z<=high))
    loss = np.empty((n,6,96))
    loss[:,:4] = emitted(raw,route)
    loss[:,4:] = raw[:,32:].transpose(0,2,1)[:,[busy,1-busy]].astype(float)/LOG
    work = charges(route)
    np.testing.assert_allclose(loss[:,[0,1,4,5]].mean(axis=2), bpc[:,[0,3,5,6]],
                               rtol=0, atol=1e-10)
    np.testing.assert_array_equal(work[:,:2], bills[:,[0,3]])
    return loss, work, route, solely



def events(routes, busy):
    """Mark each start, actual handoff and all further starts after a release."""
    shared = routes == 2
    calls = shared & ~np.pad(shared[:,:,:-1], ((0,0),(0,0),(1,0)))
    reopened = calls & (calls.cumsum(axis=2)>1)
    switch = np.zeros_like(calls)
    last = np.broadcast_to(busy[:,None], routes.shape[:2])
    for t in range(96):
        current = routes[:,:,t]
        switch[:,:,t] = (current != 2) & (current != last)
        last = np.where(current == 2, last, current)
    return calls, reopened, switch


def activity(routes, busy, solely):
    """Count repeated alerts separately from the number of passages affected."""
    calls, reopened, switch = events(routes,busy)
    assert not np.any(solely & ~calls[:,3])
    has = calls.any(axis=2)
    first = np.where(has,calls.argmax(axis=2),96)
    earlier = first[:,3] < first[:,2]
    entropy_first = (solely & calls[:,3] & ~reopened[:,3]).any(1)
    return dict(n=len(routes), forecasts=charges(routes).mean(0).tolist(),
                calls=calls.sum((0,2)).tolist(), invited=has.sum(0).tolist(),
                reentries=reopened.sum((0,2)).tolist(),
                reopened=reopened.any(2).sum(0).tolist(),
                switches=switch.sum((0,2)).tolist(),
                switched=switch.any(2).sum(0).tolist(),
                shared=(routes==2).sum((0,2)).tolist(),
                wait=first.mean(0).tolist(), entropy_only=int(solely.sum()),
                entropy_first=int(entropy_first.sum()), earlier=int(earlier.sum()),
                entropy_earlier=int((earlier & entropy_first).sum()),
                later=int((first[:,3] > first[:,2]).sum()))


def delay(hit):
    """Unsuccessful attempts wait the entire 64 targets. Immediate use waits zero."""
    assert hit.shape[1:] == (4,64)
    missed = ~hit.any(axis=2)
    wait = np.where(missed,64,hit.argmax(axis=2))
    return dict(missed=missed.sum(0).tolist(), wait=wait.mean(0).tolist(),
                immediate=(wait==0).sum(0).tolist())


def recovery(loss, routes, busy, solely, to_play):
    """Passages spliced after target 64. Incoming reader is quiet on StoryToPlay."""
    index = 5 if to_play else 4
    incoming = 1-busy if to_play else busy
    latter = routes[:,:,32:]
    solo = latter == incoming[:,None,None]
    shared = latter == 2
    calls,reopened,switch = events(routes,busy)
    post = np.s_[:,:,32:]
    score = loss[post].mean(axis=2)
    wins = score[:,index] < score[:,9-index]
    after = calls[post]
    again = reopened[post]
    # Joint processing that began before the cut differs from an invitation at 65.
    ongoing = shared[:,:,0] & (routes[:,:,31]==2)
    return dict(n=len(routes), bpc=score.mean(0).tolist(), wins=int(wins.sum()),
                active=delay(shared | solo), solo=delay(solo),
                ongoing=ongoing.sum(0).tolist(),
                continuous=shared.all(2).sum(0).tolist(),
                first_calls=(after & ~again).sum((0,2)).tolist(),
                reentries=again.sum((0,2)).tolist(),
                reopened=again.any(2).sum(0).tolist(),
                switches=switch[post].sum((0,2)).tolist(),
                incoming_switches=(switch[post] & solo).sum((0,2)).tolist(),
                entropy_only=int(solely[:,32:].sum()),
                forecasts=charges(routes).mean(0).tolist())


def judge(groups, timing):
    seeds = [groups[k] for k in SEEDS]
    checks = {}
    for j,method in enumerate(METHODS[1:],1):
        row = dict(quality=all(g[k][j]-g[k][0] <= .03 for g in seeds for k in PARTS),
                   work=all(g['saved'][k][j] >= .35 for g in seeds for k in STREAMS),
                   time=all(timing[k]['saved'][j] >= .10 for k in STREAMS),
                   challenge=all(g['First'][4]-g['First'][0] > .03 for g in seeds))
        row['pass'] = all(row.values())
        checks[method] = row
    g = groups['all']

    def improves(a,b):
        changes = [g[key][a] - g[key][b] for key in ('First','Mixed')]
        return min(changes) < 0 and max(changes) <= .003

    prefer = {METHODS[j]: checks[METHODS[j]]['pass'] and improves(j,1) for j in (2,3)}
    matched = all(seed['saved'][k][3] >= seed['saved'][k][2]-.02
                  for seed in seeds for k in STREAMS)
    prefer['entropy'] = prefer['Confidence'] and improves(3,2) and matched
    return checks,prefer


def summarize(changed, sparse, scores, busy, elapsed):
    bpc = scores['bpc']
    routes = scores['routes']
    alerts = scores['entropy_only']
    assert changed.shape == (N,256)
    assert np.all(changed.sum(1)==8)
    e = np.arange(N)
    plain = 1-sparse
    all_rows = np.ones_like(changed)
    where = dict(First=changed & (changed.cumsum(1)==1),
                 Later=changed & (changed.cumsum(1)>1),
                 Story=~changed, Plain=all_rows, Mixed=all_rows)
    groups = {}
    for key, include in [('all',e>=0), *[(k,e//8%2==j) for j,k in enumerate(SEEDS)]]:
        g = dict(n=int(include.sum()),activity={},saved={})
        for part,mask in where.items():
            i,t = np.nonzero(mask & include[:,None])
            lane = plain if part == 'Plain' else sparse
            ix = i,lane[i],t
            g[part] = bpc[ix].mean(0).tolist()
            g['activity'][part] = activity(routes[ix],busy[i],alerts[ix])
        for k,part in [('Plain','Plain'),('Sparse','Mixed')]:
            g['saved'][k] = (1-np.array(g['activity'][part]['forecasts'])/256).tolist()
        groups[key] = g
    timing = dict(Plain=measure(elapsed[e,plain,:8]),Sparse=measure(elapsed[e,sparse,:8]),
                  First=measure(elapsed[e,sparse,8:]),Matched=measure(elapsed[e,plain,8:]))
    decision,preference = judge(groups,timing)
    recovery_by_direction = {}
    for name,lane in [('StoryToPlay',plain),('PlayToStory',sparse)]:
        recovery_by_direction[name] = recovery(
            scores['splice_loss'][e,lane],scores['splice_routes'][e,lane],busy,
            scores['splice_entropy_only'][e,lane],name=='StoryToPlay')
    return dict(groups=groups,timing=timing,decision=decision,preference=preference,
                recovery=recovery_by_direction)



def score_lane(z):
    def combine(k):
        return np.concatenate([z[k],z['splice_'+k][None]])
    loss, work, routes, solely = replay(combine('raw'),combine('entropy'),
                                        int(z['busy']),float(z['cutoff']),float(z['late_cutoff']))
    assert np.isfinite(loss).all() and work.min() >= 128 and work.max() <= 256
    index = z['timed'] - 64
    assert ((0 <= index) & (index < 256)).all()
    np.testing.assert_array_equal(z['routes'],routes[index])
    np.testing.assert_allclose(z['emitted'],loss[index,:4]*LOG,rtol=0,atol=3e-4)
    return dict(bpc=loss[:-1].mean(axis=2),forecasts=work[:-1],routes=routes[:-1],
                entropy_only=solely[:-1],splice_loss=loss[-1],splice_routes=routes[-1],
                splice_entropy_only=solely[-1])


def main(out):
    scores = {}
    elapsed = np.empty((N,2,9,4,4),np.int64)
    busy = np.empty(N,int)
    training = 0
    for e in range(N):
        for lane,label in enumerate('AB'):
            with np.load(out/f'{e:02}{label}.npz') as z:
                if lane == 0:
                    busy[e] = int(z['busy'])
                else:
                    assert int(z['busy']) == busy[e]
                for name,v in score_lane(z).items():
                    if name not in scores:
                        scores[name] = np.empty((N,2,*v.shape),dtype=v.dtype)
                    scores[name][e,lane] = v
                elapsed[e,lane] = z['elapsed']
                training += int(z['train_ns'])
    with np.load(out/'schedule.npz') as s:
        result = summarize(s['changed'][:,64:], (~s['play_A']).astype(int),
                           scores,busy,elapsed)
    result['train_ms'] = training / (N*2*320*1e6)
    np.savez(out/'scores.npz', **scores)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Always, Second, Error, Confidence, Busy, Quiet. Work and time for first four only.')
    for key in (*SEEDS,'all'):
        g = result['groups'][key]
        print(key)
        for part in (*PARTS,'Mixed'):
            x = np.array(g[part])
            print(part, x.round(7), 'excess', (x-x[0]).round(7))
            if key == 'all':
                print(g['activity'][part])
        for k in STREAMS:
            print(k,'saved',np.round(g['saved'][k],7))
    print('ms per training step',result['train_ms'])
    for k,v in result['timing'].items():
        print(k,'ms',np.round(v['ms'],4),'saved',np.round(v['saved'],6))
    print('Recovery wait includes 64 for every miss, zero for immediate use.')
    for k,v in result['recovery'].items():
        print(k,v)
    print(result['decision'],result['preference'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
