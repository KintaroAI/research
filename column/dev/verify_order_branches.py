"""Recount the saved forecasts, inversions and choices without importing the learner."""

from itertools import combinations
import json
from pathlib import Path
import sys


def winner(mode, k, n, i, j, want_second):
    """Compare prototype costs analytically. k is the number of new lessons."""
    if k == 0 or mode in ('shared', 'counts'):
        return 0
    if mode == 'adjacent':
        return int(want_second and j == i + 1)
    # Twice the mean number of neutrals before a cue, adjusted for length.
    z = i + j - 1 - (n - 8)
    old = (z - 6) ** 2 + 2 * want_second
    new = (z - (k + 1)) ** 2 + 2 * (not want_second)
    return int(new < old)


def audit(path):
    data = json.loads((path / 'summary.json').read_text())
    embedded = (path / 'comparison.html').read_text().split('const data=', 1)[1].split(';', 1)[0]
    assert json.loads(embedded) == data
    cases = [[n, i, j] for n in (8, 16) for i, j in combinations(range(1, n-1), 2)]
    assert data['cases'] == cases and data['rows'] == 256
    assert data['rules'] == ['XOR', 'XNOR']
    assert data['modes'] == ['shared', 'counts', 'adjacent', 'trace']
    keys = ('0110', '1001')
    for k, table in enumerate(keys):
        examples = data['examples'][table]
        assert len(examples) == 256
        for index, (forecast, *restorations) in enumerate(examples):
            row = format(index, '08b')
            assert forecast == ''.join(str(int(a) ^ int(b) ^ k) for a, b in zip(row, row[1:]))
            assert len(restorations) == 2
            for r, actual in enumerate(restorations):
                expected = ''.join(str(int(b) ^ ((k ^ r) * (i % 2))) for i, b in enumerate(row))
                assert actual == expected

    choices = 0
    for first, name in enumerate(data['rules']):
        for mode in data['modes']:
            run = data['runs'][name][mode]
            assert len(run['training']) == 10 and len(run['checks']) == 6
            for t, lesson in enumerate(run['training']):
                i = t % 5 + 1
                chosen = winner(mode, max(0, t-5), 8, i, i+1, t >= 5) if t else None
                taught = int(mode != 'shared' and t >= 5)
                correct = None if not t else (t != 5 and chosen == taught)
                assert lesson == dict(chosen=chosen, taught=taught, correct=correct)
            for k, checkpoint in enumerate(run['checks']):
                lost = k > 0 and mode == 'shared'
                identity = [first ^ int(lost)]
                if k and not lost:
                    identity.append(first ^ 1)
                assert checkpoint['unchanged'] == (not lost)
                assert checkpoint['tables'] == [keys[r] for r in identity]
                assert checkpoint['old_forced'] == 256 * int(not lost)
                assert len(checkpoint['routes']) == len(cases)
                groups = {}
                for (n, i, j), actual in zip(cases, checkpoint['routes']):
                    g = 'long' if n > 8 else 'seen' if j == i + 1 else 'gap'
                    score = groups.setdefault(g, dict(pairs=0, old=0, new=0, joint=0,
                                                      joint_inverse=0, swapped_correct=0))
                    predicted = [winner(mode, k, n, i, j, r != first) for r in (0, 1)]
                    assert actual == predicted
                    choices += 2
                    old = int(identity[actual[first]] == first)
                    new = int(identity[actual[1-first]] != first)
                    score['pairs'] += 256
                    score['old'] += 256 * old
                    score['new'] += 256 * new
                    score['joint'] += 256 * old * new
                    score['joint_inverse'] += 256 * old * new
                    score['swapped_correct'] += 256 * (2 - old - new)
                assert checkpoint['groups'] == groups
            assert data['passed'][mode] == (mode == 'trace')
    print(f'Verified {choices:,} branch choices, every checkpoint and all 256 rows under both rules.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    audit(Path(sys.argv[1]))
