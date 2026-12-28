"""C72 read-only recount using the separate XOR audit code. No learner imports."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import check_rule_reset as prev

PINS = {'summary': '481d81b78fcd7ad3678f6a32aa2d85b523fe35ddb11869f904ffd1f0c5a478c2',
        'evidence': '269f99a080a6bdc3eae592d0697743b8d2616352df9c49d7c27f49618100e5fa'}
SEEDS = dict(earlier=(6501, 6502, 6601, 6602, 6801, 6802, 6901, 6902),
             fresh=(7201, 7202, 7203, 7204, 7205, 7206, 7207, 7208))
FULL = ('Support', 'Senders')
ARMS = ('Support', 'Senders', 'Fixed', 'Six', 'SixReset')
TASKS = ('Static', 'Hidden', 'Changed')
PAIRS = prev.audit.PAIRS


def bank_ids(inputs):
    return [i for i, pair in enumerate(PAIRS) if all(s in inputs for s in pair)]


def replay(rec, rows, j, arm, initial, rankings):
    ids = range(276) if arm in FULL else bank_ids(initial)
    bank = {i: prev.Ballot() for i in ids}
    created = len(bank)
    sign = scans = since = 0
    alarm = None
    events = []
    for t, (row, entry) in enumerate(zip(rows, rec['trace'][j], strict=True), 1):
        leader = max(bank, key=lambda k: bank[k].priority)
        challenger = min((i for i in bank if i != leader), key=lambda i: bank[i].age)
        cell = bank[leader]
        vote = [leader, cell.votes(), not cell.priority[0], int(sign > 0)]
        assert entry == [[leader, challenger], *vote[1:]]
        answer = prev.audit.score(vote, row, j)
        events.append(answer)
        if answer[0] and alarm is None:
            scans += 1
            if cell.age >= 32 and min(cell.costs) == 0 and all(cell.margin):
                alarm = dict(scene=t, seen=cell.age, leader=leader)
                if arm in ('SixReset', 'Senders') and t <= 896:
                    since = t-1
        actual = row[j+24]
        sign += 2*actual-1
        for i in (leader, challenger):
            left, right = PAIRS[i]
            bank[i].update(2*row[left]+row[right], actual)
        if t not in prev.DATES:
            continue
        stage = rec['stages'][str(t)]
        prev.check_state(bank, j, sign, stage['before'])
        key = j, since, t
        if key not in rankings:
            rankings[key] = prev.ranking(rows[since:t], j)
        scores = rankings[key]
        assert stage['scores'][j] == scores
        d = rec['decisions'][str(t)][j] if t > 128 else None
        keep = prev.relist(bank, scores['Adjusted'], 'Support', d)
        if arm == 'Fixed':
            keep = initial
        assert stage['links'][j] == keep
        assert stage['sender_bins'] == (192 if t < 896 else 0)
        new = bank_ids(keep)
        created += len(set(new)-bank.keys())
        bank = {i: bank[i] if i in bank else prev.Ballot() for i in new}
        assert len(bank) == stage['pairs'] == 6
        prev.check_state(bank, j, sign, stage['after'])
    prev.check_state(bank, j, sign, rec['end'])
    assert rec['alarms'][j] == alarm
    return events, created, scans, 192*int(since != 0)


def verify_case(spec):
    name, item, summary, resources = spec
    seed, task = name.split('-')
    layout, rows, tests = prev.regenerate(seed, task, item)
    fixed = prev.old.config(seed)['fixed']
    assert fixed == item['fixed'] and len(tests) == 256
    shifted = [r[:24]+[r[layout[(j+1) % 8]] ^ r[layout[(j+2) % 8]] for j in range(8)]
               for r in tests]
    assert set(item['records']) == set(summary['stats']) == set(resources) == set(ARMS)
    outcomes, rankings, amounts = {}, {}, Counter()
    for arm in ARMS:
        rec = item['records'][arm]
        stats = summary['stats'][arm]
        assert len(rec['trace']) == len(rec['alarms']) == len(stats['receivers']) == 8
        assert set(rec['stages']) == set(map(str, prev.DATES))
        assert set(rec['decisions']) == set(map(str, prev.DATES[1:]))
        live, created, scans, clears = zip(*(replay(rec, rows, j, arm, fixed[j], rankings)
                                            for j in range(8)), strict=True)
        n = 276 if arm in FULL else 6
        assert rec['budget'] == dict(peak=n, calls=16384, counts=172032, sorts=56,
                                     scans=sum(scans), cleared_bins=sum(clears), cleared_pairs=0)
        cost = resources[arm]
        assert 0 < cost['seconds'] < float('inf') and cost['support'] == 48
        assert cost['created'] == sum(created) and cost['peak'] == 8*n
        assert cost['history_time'] == 8*(128*n+896*6)
        keys = {'start'}
        for t in range(128, 1025, 128):
            keys.update((f'pending-{t-127}', f'pending-{t}', f'before-{t}'))
            if t < 1024:
                keys.add(f'after-{t}')
        samples = cost['samples']
        assert samples.keys() == keys and all(type(v) is int and v > 0 for v in samples.values())
        assert samples['start'] < samples['pending-1']
        assert samples['after-896'] < samples['before-896']
        assert len(stats['blocks']) == 8
        post = prev.check_live(rec, stats, live, task, layout, rows)
        answer, count = prev.freeze(rec, stats, tests, 'old')
        amounts['frozen'] += count
        if task == 'Changed':
            answer, count = prev.freeze(rec, stats, shifted, 'new')
            amounts['frozen'] += count
        else:
            assert not stats['new']
        amounts.update(dict(live=8192, calls=16384, decisions=48, created=sum(created)))
        outcomes[arm] = dict(late=post, final=answer)
    pairs = [('Six', 'Support'), ('SixReset', 'Senders'), ('SixReset', 'Six'),
             ('Senders', 'Support'), *((a, 'Fixed') for a in ARMS if a != 'Fixed')]
    assert len(summary['comparisons']) == len(pairs)
    for a, b in pairs:
        if b == 'Fixed' and a in ('Six', 'SixReset'):
            assert [h[:128] for h in item['records'][a]['trace']] == [
                h[:128] for h in item['records'][b]['trace']]
        if a in ('Six', 'SixReset') and b in FULL:
            for field in ('scores', 'links'):
                assert item['records'][a]['stages']['128'][field] == item['records'][b]['stages']['128'][field]
        for interval in ('late', 'strict', 'final'):
            period = 'late' if interval == 'strict' else interval
            c = Counter((u[0], v[0]) for u, v in zip(outcomes[a][period], outcomes[b][period], strict=True)
                        if interval != 'strict' or not (u[1] or v[1]))
            assert summary['comparisons'][a+'-'+b][interval] == dict(
                n=c.total(), saved=c[0, 1], lost=c[1, 0],
                current=c[1, 0]+c[1, 1], other=c[0, 1]+c[1, 1])
    return amounts


def verify_decisions(summary, cases, usage):
    groups = summary['decision']['groups']
    all_six, all_reset = [], []
    for key, seeds in SEEDS.items():
        criteria = groups[key]
        ids = [f'{s}-{t}' for s, t in product(seeds, TASKS)]
        false = {a: sum(1 for name in ids for d in cases[name]['records'][a]['alarms']
                        if d and (not name.endswith('-Changed') or d['scene'] <= 384)) for a in ARMS}
        assert false == criteria['false_alarms']

        def miss(task, arm, name):
            stats = [summary['cases'][f'{s}-{task}']['stats'][arm] for s in seeds]
            if name in ('640-before', '1024'):
                return sum((r['new'] or r['old'])[name]['errors'] for r in stats)
            return sum(r[name]['errors'] for r in stats)

        def solved(task, arm, i, k='end'):
            idx = [summary['cases'][f'{s}-{task}']['stats'][arm]['receivers'] for s in seeds]
            return sum(r['access'][i][k] for block in idx for r in block)

        def hidden(arm):
            return all(.48 <= miss('Hidden', arm, k)/(len(seeds)*8*width) <= .52
                       for k, width in [('post', 640), ('1024', 256)])

        def strict(task, a, b):
            scores = [summary['cases'][f'{s}-{task}']['comparisons'][a+'-'+b]['strict'] for s in seeds]
            return sum(v['lost']-v['saved'] for v in scores), sum(v['n'] for v in scores)

        def better(task, a, b):
            return (strict(task, a, b)[0] < 0 and
                    all(miss(task, a, k) < miss(task, b, k) for k in ('post', '1024')))

        for a, b in [('Senders', 'Support'), ('SixReset', 'Six')]:
            prefer = better('Changed', a, b) and not (false[a] or false[b])
            prefer &= solved('Changed', a, 4) >= max(4*len(seeds), solved('Changed', b, 4))
            access = any(solved('Changed', a, i, 'available') > solved('Changed', b, i, 'available')
                         for i in (2, 4))
            assert criteria['reset'][a] == dict(prefer=prefer, access=access)
            if a == 'SixReset':
                all_reset.append(prefer)
        for task, small, full in [('Static', 'Six', 'Support'), ('Changed', 'SixReset', 'Senders')]:
            allowed = {}
            for name, length in [('lifetime', 1024), ('first', 256), ('post', 640),
                                 ('640-before', 256), ('1024', 256)]:
                diff = miss(task, small, name)-miss(task, full, name)
                allowed[name] = diff <= (len(seeds)*8*length)//100
            diff, total = strict(task, small, full)
            allowed['strict'] = diff <= total//100
            exact = all(solved(task, full, i)-solved(task, small, i) <= 1 for i in (1, 4))
            wins = all(better(task, m, 'Fixed') and miss(task, m, 'lifetime') < miss(task, 'Fixed', 'lifetime')
                       for m in (small, full))
            controls = all(false[m] == 0 and hidden(m) for m in (small, full))
            storage = all(max(usage[n][small]['samples'].values()) <= max(usage[n][full]['samples'].values())//5
                          for n in ids)  # Exact history counts were already checked.
            ok = controls and wins and exact and storage and all(allowed.values())
            assert criteria['contrasts'][task] == {
                'storage': storage, 'accuracies': allowed, 'exact': exact, 'controls': controls,
                'fixed': wins, 'pass': ok}
            all_six.append(ok)
    assert summary['decision']['six'] == all(all_six)
    assert summary['decision']['reset'] == all(all_reset)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    records = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        pin, file = line.split()
        payload = (args.out/file).read_bytes()
        assert sha256(payload).hexdigest() == pin and file not in records
        records[file] = json.loads(payload) if file.endswith('.json') else None
    assert records.keys() == {'summary.json', 'resources.json', 'evidence.json', 'comparison.html'}
    report, cases, resource = (records[name+'.json'] for name in ('summary', 'evidence', 'resources'))
    assert 0 < resource['shared_pairs'] < resource['shared_with_index']
    usage = resource['cases']
    assert cases.keys() == report['cases'].keys() == usage.keys() == {
        f'{s}-{t}' for s, t in product(SEEDS['earlier']+SEEDS['fresh'], TASKS)}
    for key, pin in PINS.items():
        payload = (args.base/(key+'.json')).read_bytes()
        assert sha256(payload).hexdigest() == pin
        prior = json.loads(payload)
        for name, control in (prior if key == 'evidence' else prior['cases']).items():
            if key == 'evidence':
                for slot in ('layout', 'training', 'test'):
                    assert cases[name][slot] == control[slot]
                for arm in FULL:
                    assert cases[name]['records'][arm] == control['records'][arm]
            else:
                for arm in FULL:
                    assert report['cases'][name]['stats'][arm] == control['stats'][arm]
    tally = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(verify_case, [(k, v, report['cases'][k], usage[k]) for k, v in cases.items()]):
            tally.update(result)
    verify_decisions(report, cases, usage)
    print('Verified C70, all ballots, alarms, rankings, histories, live and frozen errors, gates', dict(tally))
    print(report['decision'])


if __name__ == '__main__':
    main()
