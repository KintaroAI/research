"""C56. Cross two frozen sets of winning prototypes and label-count tables."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn.functional import normalize
from cell_curiosity import BATCH, STEPS, WIDTH, dataset, joint, metrics
from prototype_page import page

C55 = {
    'evidence': '510195e87b273a60210ec1fe09dddcaef68ab6d43c65386e337c576fa08a4c0b',
    'summary': 'c65b3692dbd9c990473f7835c6e2aa985319f1e67a75bc756b029416f5896203',
    'coverage': '553391c29de8b1e690bf608ff5340c73388daad1a7c301124dd5f856965a5ad3',
}
TIMES = ('16', '64')


def archived(folder, name):
    raw = (folder/(name+'.json')).read_bytes()
    if sha256(raw).hexdigest() != C55[name]:
        raise ValueError('C55 input mismatch in '+name)
    return json.loads(raw)


def assignments(field, cells):
    x = normalize(field, dim=1)
    return torch.stack([torch.softmax(x @ torch.tensor(c['prototypes']).T / .3, dim=1).argmax(1)
                        for c in cells])


def read(winners, cells):
    votes = torch.tensor([c['counts'] for c in cells], dtype=torch.float64)
    rows = votes[torch.arange(len(cells))[:, None], winners]
    return (rows / rows.sum(2, keepdim=True)).mean(0)


def measure(forecasts, target, unchanged):
    """Each case belongs to one intact transition. Partition losses by both swaps."""
    hits = {k: p.argmax(1) == target for k, p in forecasts.items()}
    early, late = hits['16-16'], hits['64-64']
    lost, gained = early & ~late, ~early & late
    v, w = hits['16-64'], hits['64-16']
    assert torch.equal(early[unchanged], w[unchanged])
    assert torch.equal(late[unchanged], v[unchanged])
    scores = {}
    for key, p in forecasts.items():
        brier, acc = metrics(p, target)
        ties = (p == p.amax(1, keepdim=True)).sum(1) > 1
        scores[key] = dict(correct=int(hits[key].sum()), brier=brier, ties=int(ties.sum()),
                           lost=int((early & ~hits[key]).sum()), gained=int((~early & hits[key]).sum()))
        assert abs(scores[key]['correct']/len(target)-acc) < 1e-12
    parts = dict(votes=int((lost & ~v & w).sum()), locations=int((lost & v & ~w).sum()),
                 either=int((lost & ~v & ~w).sum()), together=int((lost & v & w).sum()))
    assert sum(parts.values()) == int(lost.sum())
    return dict(total=len(target), scores=scores, breakdown=parts, same_ids=int((unchanged & lost).sum()),
                retained=dict(votes=int((gained & v).sum()), locations=int((gained & w).sum())))


def crossed(states, x, y, scores, coverage):
    result, predictions, same = {}, [], []
    for s, side in enumerate(('left', 'right')):
        ids = {t: assignments(x[:, s*WIDTH:(s+1)*WIDTH], states[t][s]) for t in TIMES}
        unchanged = (ids['16'] == ids['64']).all(0)
        p = {a+'-'+b: read(ids[a], states[b][s]) for a in TIMES for b in TIMES}
        predictions.append(p)
        same.append(unchanged)
        rows = result[side] = []
        for c in range(4):
            mask = y[:, s] == c
            rows.append(measure({k: value[mask] for k, value in p.items()}, y[mask, s], unchanged[mask]))
        for t in TIMES:
            key = t+'-'+t
            assert metrics(p[key], y[:, s]) == (scores[t]['local_brier'][s], scores[t]['local_accuracy'][s])
            for c, row in enumerate(rows):
                check = coverage[t][s][c]
                assert (row['total'], row['scores'][key]['correct']) == (check['total'], check['correct'])
    pair = {k: joint(p, predictions[1][k]) for k, p in predictions[0].items()}
    result['joint'] = measure(pair, 4*y[:, 0]+y[:, 1], same[0] & same[1])
    for t in TIMES:
        intact = result['joint']['scores'][t+'-'+t]
        assert (intact['brier'], intact['correct']/len(y)) == (scores[t]['brier'], scores[t]['accuracy'])
    return result


def verdict(rows):
    votes, locations, losses = 0, 0, 0
    for row in rows:
        b = row['breakdown']
        votes += b['votes'] + b['either']
        locations += b['locations'] + b['either']
        losses += sum(b.values())
    decision = 'inconclusive'
    if votes > locations and 2*votes > losses:
        decision = 'votes'
    elif locations > votes and 2*locations > losses:
        decision = 'locations'
    return dict(votes=votes, locations=locations, losses=losses, decision=decision)


@torch.no_grad()
def run(control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = [archived(control, name) for name in C55]
    summary = []
    for seed, evidence, scores, coverage in zip((42, 43), *data, strict=True):
        assert seed == evidence['seed'] == scores['seed'] == coverage['seed']
        x, y = dataset(seed)
        rows, other = {}, []
        for policy, trace in evidence['runs'].items():
            info = crossed(trace['states'], x[STEPS*BATCH:], y[STEPS*BATCH:],
                           scores['runs'][policy], coverage['runs'][policy])
            rows[policy] = info
            for side in ('left', 'right'):
                for c, row in enumerate(info[side]):
                    if (seed, policy, side, c) == (42, 'Warmup', 'left', 1):
                        assert row['scores']['64-64']['lost'] == 607 and row['same_ids'] == 161
                        print('Primary', verdict([row]), row)
                    else:
                        other.append(row)
            print(seed, policy, 'joint', info['joint'])
        print(seed, 'all other local records', verdict(other))
        summary.append(dict(seed=seed, runs=rows))
    out.mkdir(parents=True, exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    (out/'comparison.html').write_text(page(summary))
    with (out/'SHA256SUMS').open('w') as f:
        for name in ('summary.json', 'comparison.html'):
            print(sha256((out/name).read_bytes()).hexdigest(), ' '+name, file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(**vars(parser.parse_args()))
