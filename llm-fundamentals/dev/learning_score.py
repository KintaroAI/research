"""F107. Replay both access rules on every frozen checkpoint."""
from pathlib import Path
import json
import sys

import numpy as np

from tree_text import CASES

BITS = 1 / np.log(2)
P, NEW = 32, 2048
ARMS = ('Free', 'Table', 'Lag')
SPLITS = dict(new=slice(NEW), **dict(zip(
    CASES, [slice(i, i+512) for i in range(0, NEW, 512)] + [slice(2048, 2304), slice(2304, 2560)]
)))


def summarize(x):
    return {k:float(x[group].mean()) for k, group in SPLITS.items()}


def allowed(cost, limit, arm):
    close = np.abs(cost[:, 0]-cost[:, 1]) <= limit
    if arm == 'Lag':
        close = np.r_[False, close[:-1]]
    if arm == 'Free':
        close[:] = True
    return close[:, None] | (np.arange(4)//2 == cost.argmin(1)[:, None])


def route(loss, mask):
    prefix = loss[:, :P].sum(axis=1, dtype=np.float64)
    who = np.where(mask, prefix, np.inf).argmin(1)
    return who, loss[np.arange(len(loss)), P:, who].mean(1, dtype=np.float64)*BITS


def online(trace, labels, mask, seconds, points):
    winner, cost, loss = trace['winner'], trace['prefix'], trace['loss']
    assert cost.shape == (len(labels), 4, P) and loss.shape == (len(labels), 128)
    np.testing.assert_array_equal(np.isfinite(cost), np.broadcast_to(mask[:, :, None], cost.shape))
    np.testing.assert_array_equal(winner, cost.sum(-1, dtype=np.float64).argmin(1))
    assert np.isfinite(loss).all()
    prefix_error = (cost[np.arange(len(winner)), winner].mean(1, dtype=np.float64)
                    - loss[:, :P].mean(1, dtype=np.float64))*BITS
    assert np.max(np.abs(prefix_error)) < .000005
    bits = loss[:, P:].mean(1, dtype=np.float64)*BITS
    eligible = mask.sum(1)
    return dict(bpc=bits.mean(), conditions={name:bits[labels == i].mean()
                                           for i, name in enumerate(CASES[:4])},
                by_step={str(i):bits[:i].mean() for i in points[1:]},
                opened=int(np.count_nonzero(eligible == 4)), candidates=eligible.mean(),
                forecasts=int(eligible.sum()), forward_targets=int(eligible.sum()*P+loss.size),
                updates=np.bincount(winner, minlength=4).tolist(),
                updates_by_case={name:np.bincount(winner[labels == i], minlength=4).tolist()
                                 for i, name in enumerate(CASES[:4])},
                seconds=sum(seconds[1:]), max_prefix_error=float(np.max(np.abs(prefix_error))))


def changed(who, alt, cost, ref):
    """Compare a candidate rule against the reference on the same weights or stream."""
    return dict(changed=int(np.sum(who != alt)), better=int(np.sum(cost < ref)),
                worse=int(np.sum(cost > ref)))


def intervals(effects):
    # S and G independent draws. Pair the two spellings and all measurements.
    z = np.stack([v[:NEW].reshape(2, 2, 512).mean(1) for v in effects.values()], -1)
    rng = np.random.default_rng(2938)
    index = rng.integers(512, size=(4000, 2, 512))
    estimate = (z[0, index[:, 0]].mean(1) + z[1, index[:, 1]].mean(1)) / 2
    return dict(zip(effects, np.quantile(estimate, [.025, .975], axis=0).T.tolist()))


def cross(test, mask, frozen, final):
    data, predictions = {}, {}
    for arm, raw in test.items():
        free, f = route(raw, True)
        table, t = route(raw, mask)
        predictions[arm] = (f, t)
        access = {k:changed(table[g], free[g], t[g], f[g]) for k, g in SPLITS.items()}
        data[arm] = dict(Free=summarize(f), Table=summarize(t), access=access)
    ff, ft = predictions['Free']
    tf, tt = predictions['Table']
    effects = dict(total=tt-ff, training=tf-ff, access=tt-tf, free_access=ft-ff,
                   training_table=tt-ft)
    result = dict(matrix=data, effects={k:summarize(v) for k, v in effects.items()})
    result['retention'] = {arm:{rule:{k:data[arm][rule][k]-p for k, p in frozen.items()}
                               for rule in ('Free','Table')} for arm in ARMS}
    if final:
        result['intervals'] = intervals(effects)
    return result


def verdict(stream, changes, candidates, result):
    effects = result['effects']
    old = list(result['retention']['Table'].values())
    return dict(stream=bool(stream['Table']['bpc']-stream['Free']['bpc'] <= .03),
                targeting=bool(stream['Table']['bpc'] < stream['Lag']['bpc']),
                assignments=all(changes[arm] > 0 for arm in ('Free', 'Lag')),
                new=all(effects[k]['new'] <= .03 for k in ('total', 'training')),
                old_vs_free=all(effects[k][group] <= .03 for k in ('total', 'training')
                                for group in CASES[-2:]),
                old_vs_frozen=all(max(loss.values()) <= .03 for loss in old),
                cost=bool(max(candidates['new'], stream['Table']['candidates']) <= 3.2))


def score(folder, labels):
    info = json.loads((folder/'summary.json').read_text())
    points = info['checkpoints']
    with np.load(folder/'reference.npz') as a:
        mask = allowed(a['test'], info['cutoff'], 'Table')
        train = a['train']
        _, prior = route(a['frozen'], True)
    frozen = {k:x.mean() for k, x in zip(CASES[-2:], np.split(prior, 2))}
    stream, winners, traces = {}, {}, {}
    for arm in ARMS:
        policy = allowed(train, info['cutoff'], arm)
        with np.load(folder/(arm+'.npz')) as a:
            stream[arm] = online(a, labels, policy, info['arms'][arm]['block_seconds'], points)
            winners[arm], traces[arm] = a['winner'], a['test']
    assert abs(stream['Table']['opened']-stream['Lag']['opened']) <= 1
    changes = {k:int(np.sum(winners[k] != winners['Table'])) for k in ('Free','Lag')}
    candidates = summarize(mask.sum(1))
    tests = {str(step):cross({arm:v[i] for arm, v in traces.items()}, mask, frozen, i == len(points)-1)
             for i, step in enumerate(points)}
    checks = verdict(stream, changes, candidates, tests['4096'])
    return dict(cutoff=info['cutoff'], online=stream, changed_updates=changes, frozen=frozen,
                candidates=candidates, checks=checks, tests=tests)


def main(out):
    with np.load(out/'data.npz') as a:
        labels = a['labels']
    report = {order:score(out/order, labels) for order in ('SG','GS')}
    for order, result in report.items():
        print(order, result['checks'], result['changed_updates'])
        for arm, x in result['online'].items():
            print(arm, 'stream', x['bpc'], 'candidates', x['candidates'], 'seconds', x['seconds'])
        print(result['tests']['4096']['effects'])
        print(result['tests']['4096']['retention'])
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
