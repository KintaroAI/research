"""C55 descriptive checks on the archived test predictions. No fitting or new data."""
import argparse
import json
from pathlib import Path

import torch

from verify_cell_curiosity import scenes


def read_group(field, cells):
    votes, ids = [], []
    for cell in cells:
        w = torch.tensor(cell['prototypes'])
        nearest = torch.softmax((field @ w.T)/.3, dim=1).argmax(dim=1)
        ids.append(nearest)
        counts = torch.tensor(cell['counts'], dtype=torch.float64)[nearest]
        votes.append(counts/counts.sum(dim=1, keepdim=True))
    return torch.stack(votes).mean(dim=0), torch.stack(ids, dim=1)


def inspect(row, scores, coverage):
    seed = row['seed']
    assert seed == scores['seed'] == coverage['seed']
    x, y = scenes(seed)
    x, y = x[512:], y[512:]
    target = 4*y[:, 0] + y[:, 1]
    at_end = {}
    for policy, trace in row['runs'].items():
        states = trace['states']
        start = [read_group(x[:, s], group) for s, group in enumerate(states['16'])]
        end = [read_group(x[:, s], group) for s, group in enumerate(states['64'])]
        p = (end[0][0][:, :, None]*end[1][0][:, None, :]).flatten(1)
        correct = p.argmax(1) == target
        loss = 1 + p.square().sum(1) - 2*p[range(len(y)), target]
        expected = scores['runs'][policy]['64']
        assert abs(loss.mean().item()-expected['brier']) < 1e-12
        assert correct.double().mean().item() == expected['accuracy']
        at_end[policy] = (p, correct, loss)
        print(seed, policy, 'correct', int(correct.sum()), 'mean top probability',
              round(p.max(1).values.mean().item(), 6))
        for side, (a, b) in enumerate(zip(start, end, strict=True)):
            labels = y[:, side]
            changed = (a[1] != b[1]).any(dim=1)
            for c in range(4):
                keep = labels == c
                early = keep & (a[0].argmax(1) == c)
                late = keep & (b[0].argmax(1) == c)
                for t, hits in [('16', early), ('64', late)]:
                    assert int(hits.sum()) == coverage['runs'][policy][t][side][c]['correct']
                lost = early & ~late
                print(' ', 'LR'[side]+str(c), 'early', int(early.sum()), 'late', int(late.sum()),
                      'lost', int(lost.sum()), 'recovered', int((late & ~early).sum()),
                      'lost with unchanged nearest IDs', int((lost & ~changed).sum()),
                      'mean probability on true class',
                      round(a[0][keep, c].mean().item(), 6), round(b[0][keep, c].mean().item(), 6))
    common = at_end['Random'][1] & at_end['Periodic'][1]
    for name in ('Random', 'Periodic'):
        p, _, loss = at_end[name]
        print(seed, name, 'both correct', int(common.sum()), 'mean probability of correct pair',
              round(p[common].max(1).values.mean().item(), 6),
              'Brier on those scenes', round(loss[common].mean().item(), 6))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    torch.set_num_threads(1)
    files = [json.loads((out/(name+'.json')).read_bytes())
             for name in ('evidence', 'summary', 'coverage')]
    for parts in zip(*files, strict=True):
        inspect(*parts)
