"""Standalone recount for c/00032. No learner imports."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random
import sys

PAIRS = list(combinations(range(24), 2))
RULES = [tuple(map(int, f'{i:04b}')) for i in range(16) if i not in (0, 3, 5, 10, 12, 15)]
ARMS = ('Adjusted', 'Raw', 'Fixed', 'Shuffled', 'Open', 'Wide')


def audit_rows(seed, order, source, hidden, test=None):
    group = "test" if test else "learn"
    rng = random.Random(f"{group}-{seed}")
    assert len(source) == (256 if test else 640)
    rows = []
    for t, string in enumerate(source):
        aligned = test.startswith("aligned") if test else t < 384
        phase = (t//16) % 2
        thresholds = ([16]*32 if test and test.endswith("fair") else
                      [8 + 16*phase]*16 + [1 + 30*phase]*8 + [8 + 16*phase]*8)
        z = [int(rng.randrange(32) < p) for p in thresholds]
        if aligned:
            z[8:16] = z[:8]
        ring = z[24:] if hidden else z[:8]
        expected = [z[order.index(i)] for i in range(24)] + [ring[i]*ring[(i+1)%8] for i in range(8)]
        assert expected == list(map(int, string))
        rows.append(expected)
    return rows


def covariance(pairs):
    if not pairs:
        return 0
    return abs(sum(x*y for x, y in pairs)*len(pairs) -
               sum(x for x, y in pairs)*sum(y for x, y in pairs))/len(pairs)


def rank(rows, j, noise):
    raw, adjusted = [], []
    for sender in range(24):
        groups = [[], []]
        for t, row in enumerate(rows[:128]):
            others = row[:sender]+row[sender+1:24]
            groups[sum(others) >= 12].append((row[sender], row[24+j] ^ int(t in noise)))
        raw.append(covariance(groups[0]+groups[1]))
        adjusted.append(sum(map(covariance, groups)))
    return dict(Adjusted=adjusted, Raw=raw)


def score(state, row, j):
    leader, table, demoted, majority = state
    p, q = PAIRS[leader]
    obs = table[row[p]*2+row[q]]
    tied = obs == '.'
    flag = bool(demoted or tied)
    miss = (obs == '1') != row[24+j]
    bad = majority != row[24+j]
    return miss, tied, flag, bad, flag and miss and not bad, flag and bad and not miss


def check_totals(block, samples):
    keys = ('errors', 'ties', 'refusals', 'constant_errors', 'saved', 'lost')
    assert block == dict(n=len(samples), **{k: sum(row[i] for row in samples) for i, k in enumerate(keys)})


def audit_receiver(rec, stats, rows, j, noise, order, width, hidden, *, challenger=None):
    # Rebuild via signed margins and explicit loss per Boolean function.
    active = list(range(276))
    seen = [0]*276
    ballots = [[0]*4 for i in active]
    losses = [[0]*10 for i in active]
    reserves = [0]*276
    rank = [(True, True, 0, 0)]*276
    total, checks = 0, 0
    a, b = j, (j+1)%8
    key = tuple(sorted([order[a], order[b]]))
    substitutes = {tuple(sorted((order[a+i], order[b+k]))) for i, k in product([0, 8], repeat=2)}-{key}
    alias = stability = None
    outcomes = []
    for t in range(641):
        if t == 128:
            active = [i for i, (p, q) in enumerate(PAIRS)
                      if p in rec['links'][j] and q in rec['links'][j]]
        leader = max(active, key=rank.__getitem__)
        table = ''.join('1' if count > 0 else '0' if count < 0 else '.' for count in ballots[leader])
        state = [leader, table, int(not rank[leader][0]), int(total > 0)]
        if t in (384, 640):
            assert state == rec['snapshots'][str(t)][j]
        if t == 384 and not hidden:
            alias = PAIRS[leader] in substitutes and table == '0001'
        if t >= 384 and not hidden:
            if PAIRS[leader] != key or table != '0001':
                stability = None
            elif stability is None:
                stability = t-384
        if t == 640:
            break
        row = rows[t]
        candidates, *details = rec['trace'][j][t]
        n = width if t < 128 else 2
        if challenger is not None and t >= 128:
            assert candidates == [leader, challenger(j, t, active, leader, seen)]
        else:
            others = [i for i in active if i != leader]
            assert candidates == [leader] + sorted(others, key=seen.__getitem__)[:n-1]
        assert details == state[1:]
        outcomes.append(score(state, row, j))
        checks += n
        report = row[24+j] ^ int(t in noise)
        total += 2*report - 1
        for i in candidates:
            p, q = PAIRS[i]
            obs = row[p]*2+row[q]
            seen[i] += 1
            ballots[i][obs] += 2*report-1
            prior = min(losses[i])
            for k, rule in enumerate(RULES):
                losses[i][k] += (rule[obs] != report)
            m = min(losses[i])
            reserves[i] = min(16, max(-16, reserves[i]+(1 if m == prior else -16)))
            rank[i] = (m < 3+seen[i]//32, reserves[i] >= 0, 4-ballots[i].count(0), seen[i])
    assert stats['receivers'][j] == dict(alias=alias, recovery=stability,
        retained=None if hidden else set(key) <= set(rec['links'][j]),
        errors=sum(r[0] for r in outcomes[384:]))
    return outcomes, checks


def check(root):
    if not __debug__:
        raise SystemExit('Use standard Python with assertions enabled')
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest, path = line.split()
        assert sha256((root/path).read_bytes()).hexdigest() == digest
    data = json.loads((root/'evidence.json').read_text())
    summary = json.loads((root/'summary.json').read_text())
    assert list(map(tuple, data['pairs'])) == PAIRS
    assert set(data['cases']) == {f"{seed}-{visibility}-{noise}" for seed, visibility, noise in
                                  product((3201, 3202), ('visible','hidden'), ('clean','flips'))}
    counter, totals = Counter(), Counter()
    gate = dict.fromkeys(ARMS[1:], True)
    for case, e in data['cases'].items():
        report = summary['cases'][case]
        seed, mode, dose = case.split('-')
        hidden = mode == 'hidden'
        cfg = e['config']
        layout = cfg['layout']
        rows = audit_rows(seed, layout, e['training'], hidden)
        tests = {name: audit_rows(seed, layout, seq, hidden, name) for name, seq in e['tests'].items()}
        assert set(tests) == {'broken_fair','broken_rhythm','aligned_rhythm','aligned_fair'}
        assert all(len(set(f)) == 6 for f in cfg['flips'])
        noise = cfg['flips'] if dose == 'flips' else [[] for _ in range(8)]
        assert sorted(cfg['permutation']) == list(range(8))
        scores = [rank(rows, j, noise[j]) for j in range(8)]
        assert all(j != i for j, i in enumerate(cfg['permutation']))
        outputs = {}
        for arm in ARMS:
            rec, stats = e['records'][arm], report['stats'][arm]
            assert rec['scores'] == ([] if arm == 'Wide' else scores)
            results, messages = [], 0
            for j in range(8):
                if arm in ('Wide','Open'):
                    chosen = list(range(24))
                elif arm == 'Fixed':
                    chosen = cfg['fixed'][j]
                else:
                    i = cfg['permutation'][j] if arm == 'Shuffled' else j
                    s = scores[i]['Raw' if arm == 'Raw' else 'Adjusted']
                    chosen = sorted(sorted(range(24), key=lambda x: (-s[x], x))[:6])
                assert chosen == rec['links'][j]
                result, calls = audit_receiver(rec, stats, rows, j, noise[j], layout,
                                               28 if arm == 'Wide' else 2, hidden)
                results.append(result)
                messages += calls
            assert stats['messages'] == messages
            counter['messages'] += messages
            for name, lo, hi in [('calibration',0,128),('acquire',128,384),('broken',384,640)]:
                check_totals(stats[name], [v for history in results for v in history[lo:hi]])
                counter['live'] += 8*(hi-lo)
            outputs[arm] = [v for history in results for v in history[384:]]
            if not hidden:
                totals[arm] += sum(v[0] for v in outputs[arm])
            for when, t in (('before','384'), ('after','640')):
                for key, test in tests.items():
                    block = [score(state, r, j) for j, state in enumerate(rec['snapshots'][t]) for r in test]
                    check_totals(stats['probes'][when][key], block)
                    counter['probe'] += len(block)
        if not hidden:
            for control in ARMS[1:]:
                c = report['checks'][control]
                strict = [(a[0], b[0]) for a,b in zip(outputs['Adjusted'], outputs[control])
                          if not a[1] and not b[1]]
                left, right = map(sum, zip(*strict))
                def fair(arm):
                    return report['stats'][arm]['probes']['after']['broken_fair']['errors']
                def errors(arm):
                    return sum(v[0] for v in outputs[arm])
                assert c == dict(strict_n=len(strict), adjusted=left, control=right,
                                 stream=errors('Adjusted') < errors(control), strict=left < right,
                                 fair=fair('Adjusted') < fair(control))
                gate[control] &= c['stream'] and c['fair'] and c['strict']
    assert gate == summary['gates']
    print('Verified', dict(counter), 'post-break visible errors', dict(totals), 'gates', gate)


if __name__ == '__main__':
    check(Path(sys.argv[1]))
