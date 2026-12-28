"""C78 self-review. Recount signed votes and independently simulate decisions."""
import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

from check_reopen_links import Ballot, check_state

IDS = list(combinations(range(24), 2))
PIN = '0816404784f5b651299618aad2602cb2209048d44b30b5070c758196e8bb43fd'
CELLS = range(8)
TASKS = ('Quiet', 'FalseFamiliar', 'FalseFirst', 'Clean')
METHODS = ('Count', 'Rank', 'Confirm', 'Switch', 'Hold')


def value(key, x):
    a, b = IDS[key]
    return 2*x[a]+x[b]


def decode(text, original):
    x = list(map(int, text))
    ring = [x[i] for i in original['layout'][:8]]
    msg = [int(z != ring[(i+1) % 8]) for i, z in enumerate(ring)]
    for j, (key, table, *_) in enumerate(original['bottom']['end']['leaders']):
        assert IDS[key] == tuple(sorted((original['layout'][j], original['layout'][(j+1) % 8])))
        assert table == '0110' and int(table[value(key, x)]) == msg[j]
    row = [(msg+x[-16:])[original['mapping'].index(i)] for i in range(24)]
    return row, [sum((ring+ring)[i:i+4]) % 2 for i in CELLS]


def serialize(banks):
    return json.loads(json.dumps([[c.record(i) for i, c in b.items()] for b in banks]))


def restore(original, saved):
    item = original['tasks']['Ambiguous']
    old = item['records']['Learned']
    rows = [decode(s[:24]+s[-16:], original) for s in item['sources']['practice']]
    restored = []
    for j in CELLS:
        bank = {IDS.index(k): Ballot() for k in combinations(original['upper'][j], 2)}
        count = 0
        for t, (x, y) in enumerate(rows, 1):
            best = max(bank, key=lambda i: bank[i].priority)
            other = min((i for i in bank if i != best), key=lambda i: bank[i].age)
            assert old['trace'][j][t-1] == [[best, other], bank[best].votes(),
                                             not bank[best].priority[0], int(count > 0)]
            for key in (best, other):
                bank[key].update(value(key, x), y[j])
            count += 2*y[j]-1
            if t % 128 == 0 and t != 1024:
                stage = old['stages'][str(t)]
                check_state(bank, j, count, stage['before'])
                ids = [IDS.index(k) for k in combinations(stage['links'][j], 2)]
                bank = {k: bank.get(k, Ballot()) for k in ids}
                check_state(bank, j, count, stage['after'])
        assert count == 0
        check_state(bank, j, count, old['end'])
        leaders = sorted(bank, key=lambda i: bank[i].priority, reverse=True)[:2]
        assert saved['selected'][j] == [[i, bank[i].votes()] for i in leaders]
        competent = [i for i, c in bank.items() if c.age >= 32 and all(c.margin) and min(c.costs) == 0]
        assert sorted(leaders) == competent
        target = []
        for p in [j, (j+4) % 8]:
            target.append(IDS.index(tuple(sorted(original['mapping'][k] for k in (p, (p+2) % 8)))))
        assert sorted(target) == competent and saved['targets'][j] == target[0]
        assert all(bank[i].votes() == '0110' for i in leaders)
        restored.append(bank)
    assert saved['initial'] == serialize(restored)
    return restored


def reconstruct(seed, original, samples):
    used = {z[:24] for z in original['lower']}
    for op in original['tasks'].values():
        for group in op['sources'].values():
            used.update(z[k:k+24] for z in group for k in (0, 24))
    assert len(used) == 11264
    rng = Random('distinguish-'+seed)
    codes = [format(i, '08b') for i in range(256) if i.bit_count() % 2 == 0]
    seen = [z for z in codes if z[::2].count('1') % 2 == 0]
    odd = [z for z in codes if z not in seen]
    events = rng.sample(odd, 8)
    reserved = [z for z in odd if z not in events]
    first = rng.randrange(33, 97)
    dates = [first, first+129, *range(first+258, first+264)]
    assert dates == samples['dates'] and len(reserved) == 56 and len(seen) == 64

    def build(msg, on):
        prefix = [on ^ (msg[:i].count('1') % 2) for i in CELLS]
        while True:
            bits = prefix+[rng.randrange(2) for _ in range(16)]
            raw = ''.join(str(bits[original['layout'].index(k)]) for k in range(24))
            if raw not in used:
                used.add(raw)
                break
        return raw+''.join(str(rng.randrange(2)) for _ in range(16))

    quiet = [build(rng.choice(seen), rng.randrange(2)) for _ in range(512)]
    changed = [build(z, rng.randrange(2)) for z in events]
    probes = {k: [build(z, i) for z in group for _ in range(4) for i in (0, 1)]
              for k, group in [('seen', seen), ('held', reserved)]}
    assert samples == dict(dates=dates, plain=quiet, changes=changed, probes=probes)
    assert len(used) == 11264+512+8+448+512
    plain = [decode(z, original) for z in quiet]
    exposures = plain.copy()
    for t, z in zip(dates, changed, strict=True):
        exposures[t-1] = decode(z, original)
    return plain, exposures, {k: [decode(z, original) for z in rows] for k, rows in probes.items()}


def readout(banks, method, j, frozen, selected):
    if method in ('Count', 'Rank'):
        b = banks[j]
        order = sorted(b, key=lambda i: b[i].priority, reverse=True)
        rival = order[1] if method == 'Rank' else min(order[1:], key=lambda i: (b[i].age, i))
        return order[0], rival
    return selected[j], next(i for i in frozen[j] if i != selected[j])


def checkpoint(banks, choices, pending, test, change):
    states = []
    rules = []
    for j, (a, b) in enumerate(choices):
        first = banks[j][a]
        states.append([a, int(pending[j] is not None), first.reserve if change else None,
                       first.age if change else None])
        rules.append([(IDS[i], banks[j][i].votes()) for i in (a, b)])
    out = {'state': states}
    for stage, rows in test.items():
        digest = bytearray()
        counts = [[0, 0] for _ in CELLS]
        for x, y in rows:
            for j, (((a, b), s), ((c, d), t)) in enumerate(rules):
                left = s[(x[a] << 1) + x[b]] == '1'
                right = t[(x[c] << 1) + x[d]] == '1'
                counts[j][0] += left != y[j]
                counts[j][1] += right != y[j]
                digest.append((left << 1) | right)
        out[stage] = dict(errors=sum(v[0] for v in counts), by_cell=counts, sha256=sha256(digest).hexdigest())
    return out


def verify_trial(context, method, trial, summary, rows, probes, original, dates, intended):
    banks = deepcopy(original)
    fixed = [sorted(bank, key=lambda k: bank[k].priority, reverse=True)[:2] for bank in banks]
    selected = [entry[0] for entry in fixed]
    proposed = [None]*8
    initial = dates[0]
    schedule = {0: 'start', initial-1: 'before', dates[1]-1: 'gap1', dates[2]-1: 'gap2', 512: 'end'}
    schedule.update({t: 'event'+str(i+1) for i, t in enumerate(dates)})
    def order():
        return [readout(banks, method, k, fixed, selected) for k in CELLS]
    active = order()
    updating = method in ('Count', 'Rank')
    snapshots = {'start': checkpoint(banks, active, proposed, probes, updating)}
    status = [[u == v] for u, v in zip(selected, intended, strict=True)]
    losses = [[] for _ in CELLS]
    switches = [0]*8
    assert len(trial['logs']) == 8 and all(len(q) == 512 for q in trial['logs'])
    for t, (x, y) in enumerate(rows, 1):
        flip = t == initial and context in ('FalseFamiliar', 'FalseFirst')
        actual = []
        for j, (a, b) in enumerate(active):
            bank = banks[j]
            u, v = (int(bank[key].margin[value(key, x)] > 0) for key in (a, b))
            label = y[j] ^ flip
            if updating:
                for key in (a, b):
                    bank[key].update(value(key, x), label)
            elif method != 'Hold' and u != v:
                winner = a if label == u else b
                if method == 'Switch' or winner == proposed[j]:
                    selected[j] = winner
                proposed[j] = winner if winner != selected[j] else None
            actual.append([a, b, u, v, int(u != y[j]), int(label == u)])
            losses[j].append(int(u != y[j]))
        active = order()
        for j, (a, b) in enumerate(active):
            z = banks[j][a]
            expected = actual[j]+[a, int(proposed[j] is not None), z.reserve if updating else None,
                                  z.age if updating else None]
            assert trial['logs'][j][t-1] == expected
            status[j].append(a == intended[j])
            switches[j] += actual[j][0] != a
        if t in schedule:
            snapshots[schedule[t]] = checkpoint(banks, active, proposed, probes, updating)
    assert snapshots == trial['frozen']
    if not updating:
        assert serialize(banks) == serialize(original)
    assert trial['final_banks'] == (serialize(banks) if updating else None)
    cells = []
    for j, flags in enumerate(status):
        stable = next((i for i in range(513) if flags[i] and all(flags[i:])), None)
        cells.append(dict(initial=flags[0], first=next((i for i, z in enumerate(flags) if z), None),
                          stable=stable, live=sum(losses[j]), switches=switches[j],
                          harm=sum(a and not b for a, b in zip(flags, flags[1:])),
                          event_errors=[losses[j][t-1] for t in dates]))
    total = {k: sum(v[k] for v in cells) for k in ('live', 'switches', 'harm')}
    total.update(cells=cells, events=[sum(x[t-1] for x in losses) for t in dates],
                 **{k: {name: z[k]['errors'] for name, z in snapshots.items()} for k in ('seen', 'held')})
    assert total == summary


def judge(report):
    s = report['streams']
    early = s['Clean']['Switch']
    def maintained(arm):
        for key, v in s.items():
            q = v[arm]
            if any(q['seen'].values()):
                return False
            if q['live'] != (sum(q['events']) if key in ('Clean', 'FalseFirst') else 0):
                return False
        return True
    clean = s['Clean']
    good = all(v == 0 for k, v in early['held'].items() if k not in ('start', 'before'))
    keep = maintained('Switch') and sum(s[k]['Switch']['switches'] for k in ('Quiet', 'FalseFamiliar')) == 0
    comparisons = [s['Clean'][k] for k in ('Rank', 'Count')]
    better = all(q['live'] > early['live'] and q['held']['end'] >= early['held']['end']
                 and min(q['held'][k]-early['held'][k] for k in ('event1', 'gap1')) >= 896 for q in comparisons)
    last = min(q['held']['end'] for q in comparisons) > early['held']['end']
    noisy = s['FalseFirst']
    a, b = noisy['Switch'], noisy['Confirm']
    robust = (maintained('Confirm') and a['harm'] > b['harm'] and a['live'] >= b['live']
              and a['held']['end']+b['held']['end'] == 0)
    assert report['decision'] == dict(repaired=good, familiar=keep, gain=better, final_gain=last,
                                      trust=a['harm'] == 0, confirm=robust,
                                      confirm_cost=clean['Confirm']['live']-early['live'])


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    raw = (args.base/'evidence.json').read_bytes()
    assert sha256(raw).hexdigest() == PIN
    source = json.loads(raw)
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        pin, name = line.split()
        blob = (args.out/name).read_bytes()
        assert name not in files and sha256(blob).hexdigest() == pin
        files[name] = json.loads(blob) if name.endswith('.json') else blob.decode()
    assert files.keys() == {'summary.json', 'evidence.json', 'comparison.html'}
    pages = json.JSONDecoder().raw_decode(files['comparison.html'].split('const DATA=', 1)[1])[0]
    summaries, data = files['summary.json'], files['evidence.json']
    assert pages.keys() == summaries.keys() == data.keys() == {'7401', '7402', '7601', '7602'}
    for seed, case in data.items():
        scores = summaries[seed]
        initial = restore(source[seed], case)
        plain, changed, probes = reconstruct(seed, source[seed], case['samples'])
        dates = case['samples']['dates']
        assert set(case['trials']) == set(scores['streams']) == set(TASKS)
        for task in TASKS:
            live = plain if task in ('Quiet', 'FalseFamiliar') else changed
            assert set(case['trials'][task]) == set(scores['streams'][task]) == set(METHODS)
            for method in METHODS:
                item = case['trials'][task][method]
                verify_trial(task, method, item, scores['streams'][task][method], live, probes,
                             initial, dates, case['targets'])
                assert pages[seed]['trials'][task][method] == {k: item[k] for k in ('logs', 'frozen')}
        judge(scores)
        assert pages[seed]['summary'] == scores and pages[seed]['dates'] == dates
        assert all(pages[seed][k] == case[k] for k in ('initial', 'selected', 'targets'))
        print('Verified C76 digests, both supported readers, every call, score, gate and viewer for', seed, flush=True)
    size = len(data)*len(TASKS)*len(METHODS)*8
    print('Checked', size*512*2, 'live calls and', size*13*960*2, 'frozen probe calls.')


if __name__ == '__main__':
    main()
