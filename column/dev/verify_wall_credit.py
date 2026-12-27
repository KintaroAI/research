"""Independent reconstruction of input gates, rewards, commitments and interventions."""

from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random
import sys

from verify_wall_symbols import PAIRS, TEST, TRAIN, nearest


def examples(seed):
    rng = Random(seed)
    blocks = []
    for _ in range(16):
        block = list(product(TRAIN, PAIRS, range(2)))
        rng.shuffle(block)
        blocks.append(block)
    return blocks


def axes_in_order(k, seed):
    choices = list(combinations(range(3), k//2))
    Random(21 + seed).shuffle(choices)
    return choices


def encode(pair, top, axes, groups, k, train=False):
    sample = (*pair, top)
    if axes is not None:
        sample = tuple(sample[i] for i in axes)
        # Each possible projected input fits exactly. Its symbol is its discovery rank.
        ids = {g[0]: t for t, g in groups.items()}
        token = ids.get(sample, len(groups))
    elif train and len(groups) < k and all(g[0] != sample for g in groups.values()):
        token = len(groups)
    else:
        token = nearest(groups, sample)
    if train:
        groups.setdefault(token, []).append(sample)
    assert token in range(k) and token in groups
    return token


def predict(votes, token):
    v = votes[token] if token is not None else [sum(row[j] for row in votes) for j in range(4)]
    return [int(x > 0) for x in v[:2]], [int(x >= 0) for x in v[2:]]


def repeat(block, trace, k, axes, groups, votes):
    assert len(block) == len(trace) == 64
    reward = 0
    for (decor, walls, side), saved in zip(block, trace):
        t = encode(walls, decor[1], axes, groups, k, train=True)
        pair, moves = predict(votes, t)
        correct = int(moves[side] != walls[side])
        assert saved == ''.join(map(str, (t, int(tuple(pair) == walls), correct)))
        reward += correct
        deltas = [1 if x else -1 for x in walls] + [0, 0]
        deltas[2+side] = -deltas[side]
        votes[t] = [a+b for a, b in zip(votes[t], deltas)]
    return reward


def frozen(check, k, axes, groups, votes):
    state = dict(capacity=k, visits=list(map(len, groups.values())),
                 sums=[list(map(sum, zip(*g))) for g in groups.values()])
    if axes is not None:
        state['axes'] = list(axes)
    assert check['sender'] == state
    assert check['receiver'] == dict(votes=votes, pooled=[0, 0, 0, 0])
    rows = []
    scores = {key: Counter() for key in ('clean','hidden','silence','shuffle','requested','other','top')}
    for decor in TEST:
        ids = [encode(w, decor[1], axes, groups, k) for w in PAIRS]
        for w, message in enumerate(ids):
            a, b = predict(votes, message)
            rows.append(dict(symbol=message, hidden=ids[0], restored=a, moves=b))
            opposite = encode(PAIRS[w], 1-decor[1], axes, groups, k)
            for side in (0, 1):
                tests = dict(clean=[message], hidden=[ids[0]], silence=[None], shuffle=ids,
                             requested=[ids[w ^ (2-side)]], other=[ids[w ^ (1+side)]], top=[opposite])
                for key, tokens in tests.items():
                    for code in tokens:
                        pair, moves = predict(votes, code)
                        correct = int(moves[side] != PAIRS[w][side])
                        changes = [p != q for p, q in zip(a, pair)]
                        scores[key].update(dict(
                            n=1, pair=int(tuple(pair) == PAIRS[w]), moves=correct, left=(1-side)*correct,
                            right=side*correct, flips=int(moves[side] != b[side]),
                            changed_requested_only=int(changes[side] and not changes[1-side]),
                            changed_other_only=int(changes[1-side] and not changes[side])))
    assert rows == check['rows'] and scores == check['scores']
    assert scores['clean']['moves'] <= (48 if k == 2 else 64)
    assert scores['clean']['pair'] <= (32 if k == 2 else 64)
    for name in ('shuffle','silence','hidden'):
        item = scores[name]
        assert item['n'] == 2*item['moves'] == 4*item['pair']
    return sum(record['n'] for record in scores.values())


def branch(arm, k, axes, blocks, groups, votes):
    start = 0 if axes is None else 3
    assert len(arm['traces']) == 16 - start
    assert [check['sweep'] for check in arm['checks']] == [4, 8, 16]
    count = 0
    for sweep, trace in enumerate(arm['traces'], start+1):
        repeat(blocks[sweep-1], trace, k, axes, groups, votes)
        if sweep in (4, 8, 16):
            check = arm['checks'][(4, 8, 16).index(sweep)]
            count += frozen(check, k, axes, groups, votes)
    return 64*(16-start), count


def empty(k):
    return [[0]*4 for _ in range(k)]


def verify(directory):
    data = json.loads((directory / 'summary.json').read_text())
    page = (directory / 'comparison.html').read_text()
    assert json.loads(page.split('const data=', 1)[1].split(';', 1)[0]) == data
    assert list(map(tuple, data['walls'])) == PAIRS and list(map(tuple, data['held'])) == TEST
    assert len(data['runs']) == 8 and len(data['baseline']) == len(data['decisions']) == 4
    total = checks = 0
    for item, (k, seed) in zip(data['baseline'], product((2, 4), (0, 1))):
        assert (item['capacity'], item['seed']) == (k, seed)
        live, scored = branch(item, k, None, examples(seed), {}, empty(k))
        total += live
        checks += scored
    expected = []
    runs = iter(data['runs'])
    for reset, k in product((True, False), (2, 4)):
        true_total = permuted_total = 0
        passes = []
        for seed in (0, 1):
            run = next(runs)
            assert (run['reset'], run['capacity'], run['seed']) == (reset, k, seed)
            blocks = examples(seed)
            axes = axes_in_order(k, seed)
            assert list(map(lambda t: tuple(t['axes']), run['trials'])) == axes
            groups, reward = [{}, {}, {}], []
            votes = empty(k)
            for i, trial in enumerate(run['trials']):
                if reset:
                    votes = empty(k)
                reward.append(repeat(blocks[i], trial['trace'], k, axes[i], groups[i], votes))
                assert trial['correct'] == reward[-1]
                total += 64
            assert len(run['arms']) == 3
            for i, arm in enumerate(run['arms']):
                live, scored = branch(arm, k, axes[i], blocks, groups[i],
                                      empty(k) if reset else deepcopy(votes))
                total += live
                checks += scored
            assert len(run['credits']) == 6
            for j, order in enumerate(permutations(range(3))):
                pick = next(i for i in range(3) if reward[order[i]] == max(reward))
                assert run['credits'][j] == dict(order=list(order), winner=pick)
                s = run['arms'][pick]['checks'][-1]['scores']
                moves = s['clean']['moves']
                permuted_total += moves
                if j == 0:
                    true_total += moves
                    passes.append(
                        moves == 32 + 8*k and s['clean']['pair'] == k*16
                        and s['requested']['flips'] == 16*k
                        and not s['other']['flips'] and not s['top']['flips'])
        expected.append(dict(reset=reset, capacity=k, true_total=true_total, permuted_total=permuted_total,
                             passes=passes, passed=all(passes) and true_total*6 > permuted_total))
    assert expected == data['decisions']
    print(f'Verified {total:,} training episodes, {checks:,} frozen queries and all 48 credit assignments.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    verify(Path(sys.argv[1]))
