"""C74 self-review. Independent generator, signed-ballot replay and swap scoring."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import check_six_start as check
from check_six_start import prev

SEEDS = ('7401', '7402')
SIGNAL = ('Oracle', 'Learned')
NEGATIVE = ('Resampled', 'Raw')
TOP = SIGNAL + NEGATIVE
ALL = ('Bottom', *TOP)
CELLS = range(8)
WIDTH = range(24)


def forecasts(leaders, row):
    out = []
    for key, lookup, _, _ in leaders:
        a, b = check.PAIRS[key]
        out.append(int(lookup[2*row[a]+row[b]] == '1'))
    return out


def reconstruct(seed, data):
    cfg = prev.old.config(seed)
    order = cfg['layout']
    mapping = Random('message-slots-'+seed).sample(WIDTH, 24)
    assert order == data['layout'] and cfg['fixed'] == data['initial']
    assert mapping == data['mapping'] and prev.old.config('top-'+seed)['fixed'] == data['upper']

    def truth(x, width):
        return [sum(x[order[(j+k) % 8]] for k in range(width)) % 2 for j in CELLS]

    bottom = data['records']['Bottom']['end']['leaders']
    rng = Random('learn-'+seed)
    known, lower = set(), []
    for _ in range(1024):
        bits = [int(rng.randrange(32) < 16) for _ in range(32)]
        x = [bits[order.index(i)] for i in WIDTH]
        lower.append(x+truth(x, 2))
        known.add(tuple(x))
    assert lower == [list(map(int, r)) for r in data['lower']]
    assert set(data['sources']) == {'practice', 'recipient', 'donor'}
    batches = {}
    for stage in ('practice', 'recipient', 'donor'):
        rng = Random('upper-'+seed+'-'+stage)
        group = {arm: [] for arm in ALL}
        rows = data['sources'][stage]
        assert len(rows) == (1024 if stage == 'practice' else 512)
        for string in rows:
            both = []
            while len(both) < 2:
                vec = tuple(rng.randrange(2) for _ in WIDTH)
                if vec not in known:
                    both.append(list(vec))
                    known.add(vec)
            x, other = both
            filler = [rng.randrange(2) for _ in range(16)]
            assert list(map(int, string)) == x+other+filler
            answer = truth(x, 4)
            group['Bottom'].append(x+truth(x, 2))
            group['Raw'].append(x+answer)
            for arm, msg in [('Oracle', truth(x, 2)), ('Learned', forecasts(bottom, x)),
                             ('Resampled', forecasts(bottom, other))]:
                group[arm].append([(msg+filler)[mapping.index(i)] for i in WIDTH]+answer)
        batches[stage] = group
    before = [list(map(int, row)) for row in data['before']]
    assert before == [forecasts(bottom, r) for r in batches['recipient']['Bottom']]
    batches['practice']['Bottom'] = lower
    return batches


def recount(rec, arm, samples, initial, stats, resource, slots):
    assert set(rec['stages']) == set(map(str, prev.DATES))
    assert set(rec['decisions']) == set(map(str, prev.DATES[1:]))
    assert len(rec['trace']) == len(rec['alarms']) == len(stats['receivers']) == 8
    rows, test = samples['practice'][arm], samples['recipient'][arm]
    total, late, final = [], [], []
    scans = allocated = 0
    for j, item in enumerate(stats['receivers']):
        live, made, seen, cleared = check.replay(rec, rows, j, 'Six', initial[j], {})
        assert not cleared
        allocated += made
        scans += seen
        pred = [prev.audit.score(rec['end']['leaders'][j], r, j) for r in test]
        assert item['test'] == sum(e[0] for e in pred)
        assert item['blocks'] == [sum(e[0] for e in live[t:t+128]) for t in range(0, 1024, 128)]
        if slots is not None:
            ids = sorted((slots[j], slots[(j+(1 if arm == 'Bottom' else 2)) % 8]))
            assert item['pair'] == ids
            stages = [rec['stages'][str(t)] for t in prev.DATES]
            assert item['access'] == [set(ids) <= set(s['links'][j]) for s in stages]
            ends = [s['before'] for s in stages]+[rec['end']]
            expected = [check.PAIRS.index(tuple(ids)), '0110']
            assert item['exact'] == [s['leaders'][j][:2] == expected for s in ends]
        total.extend(live)
        late.extend(live[512:])
        final.extend(pred)
    assert rec['budget'] == dict(peak=6, calls=16384, counts=172032, sorts=56,
                                 scans=scans, cleared_bins=0, cleared_pairs=0)
    assert resource['created'] == allocated and resource['peak'] == 48
    assert resource['history_time'] == 49152 and resource['support'] == 48
    assert len(resource['samples']) == 32 and min(resource['samples'].values()) > 0
    assert 0 < resource['seconds'] < float('inf')
    prev.audit.check_totals(stats['lifetime'], total)
    prev.audit.check_totals(stats['late'], late)
    prev.audit.check_totals(stats['final'], final)
    return late, final


def swaps(arm, data, samples, stats):
    states = data['records'][arm]['end']['leaders']
    slots = data['layout'] if arm == 'Raw' else data['mapping']
    out = data['swaps'][arm]
    assert set(out) == {'normal', 'swap', 'noise'} and all(len(h) == 512 for h in out.values())
    events = [[] for _ in CELLS]
    for i in range(512):
        x, y = samples['recipient'][arm][i], samples['donor'][arm][i]
        a, b = x[:24], y[:24]
        for p in slots[:8]:
            a[p], b[p] = b[p], a[p]
        predictions = []
        for k, row in (('normal', x), ('swap', a), ('noise', b)):
            guesses = forecasts(states, row)
            assert guesses == list(map(int, out[k][i]))
            predictions.append(guesses)
        for j, (orig, changed, sham) in enumerate(zip(*predictions, strict=True)):
            events[j].append((orig, changed, sham, x[24+j], y[24+j]))
    agg = Counter()
    for j, trials in enumerate(events):
        diff = [r for r in trials if r[3] != r[4]]
        block = dict(conflicts=len(diff), original=sum(a == t for a, b, c, t, u in diff),
                     donor=sum(b == u for a, b, c, t, u in diff),
                     joint=sum((a, b) == (t, u) for a, b, c, t, u in diff),
                     flips=sum(a != b for a, b, *_ in diff),
                     same_flips=sum(a != b and t == u for a, b, c, t, u in trials),
                     all_donor=sum(b == u for a, b, c, t, u in trials),
                     noise_flips=sum(a != c for a, b, c, t, u in trials))
        assert block == stats['receivers'][j]['swaps']
        assert stats['receivers'][j]['test'] == sum(a != t for a, b, c, t, u in trials)
        agg.update(block)
    assert dict(agg) == stats['swaps']


def judge(case):
    s, diffs = case['stats'], case['comparisons']
    details = {}
    n = s['Learned']['swaps']['conflicts']
    assert all(s[a]['swaps']['conflicts'] == n for a in TOP)
    for k in NEGATIVE:
        details[k] = dict(chance=all(abs(s[k][t]['errors']-2048) <= 204 for t in ('late', 'final')))
    for k in SIGNAL:
        r = s[k]
        obs = r['swaps']
        d = dict(final=r['final']['errors'] <= 614, late=r['late']['errors'] <= 819,
                 switch=obs['joint'] >= n-n//5, noise=obs['noise_flips'] <= 409)
        for other in NEGATIVE:
            matched = diffs[k+'-'+other]
            m = matched['strict']['n']
            checks = [m >= 2048, obs['joint']-s[other]['swaps']['joint'] >= (n+4)//5]
            for gap in matched.values():
                checks.append(gap['reference']-gap['errors'] >= (gap['n']+4)//5)
            d[other] = all(checks)
        details[k] = d
    bottom = [q['exact'][7] for q in s['Bottom']['receivers']]
    paths = [v['exact'][7] and bottom[j] and bottom[(j+2) % 8]
             for j, v in enumerate(s['Learned']['receivers'])]
    assert paths == s['Learned']['paths']
    ok = all(s['Learned'][t]['errors'] <= s['Oracle'][t]['errors']+409 for t in ('late', 'final'))
    details['Learned'].update(bottom=bottom.count(False) <= 1, paths=paths.count(False) <= 2, oracle=ok)
    controls = n >= 1800 and details['Raw']['chance'] and details['Resampled']['chance']
    goal = controls and all(all(details[k].values()) for k in SIGNAL)
    assert case['decision'] == dict(criteria=details, conflicts=n >= 1800, valid=controls, passed=goal)


def audit(seed, case, data, usage):
    samples = reconstruct(seed, data)
    assert set(data['records']) == set(usage) == set(case['stats']) == set(ALL)
    assert set(data['swaps']) == set(TOP)
    predictions = {}
    for name in ALL:
        initial = data['initial' if name == 'Bottom' else 'upper']
        slots = data['layout'] if name == 'Bottom' else data['mapping'] if name in SIGNAL else None
        predictions[name] = recount(data['records'][name], name, samples, initial,
                                    case['stats'][name], usage[name], slots)
        if name != 'Bottom':
            swaps(name, data, samples, case['stats'][name])
    pairs = [('Learned', 'Oracle'), *product(SIGNAL, NEGATIVE)]
    assert len(case['comparisons']) == len(pairs)
    for a, b in pairs:
        item = case['comparisons'][a+'-'+b]
        for period in ('late', 'strict', 'final'):
            i = int(period == 'final')
            counts = Counter((x[0], y[0]) for x, y in zip(predictions[a][i], predictions[b][i], strict=True)
                             if period != 'strict' or x[1]+y[1] == 0)
            assert item[period] == dict(n=counts.total(), saved=counts[0, 1], lost=counts[1, 0],
                                        errors=counts[1, 1]+counts[1, 0], reference=counts[1, 1]+counts[0, 1])
    judge(case)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    root = parser.parse_args().out
    files = {}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        blob = (root/name).read_bytes()
        assert digest == sha256(blob).hexdigest() and name not in files
        files[name] = json.loads(blob) if name.endswith('.json') else blob.decode()
    assert set(files) == {'summary.json', 'resources.json', 'evidence.json', 'comparison.html'}
    report, data, resources = [files[stem+'.json'] for stem in ('summary', 'evidence', 'resources')]
    assert report.keys() == data.keys() == resources.keys() == set(SEEDS)
    viewer = json.JSONDecoder().raw_decode(files['comparison.html'].split('const DATA=', 1)[1])[0]
    assert viewer.keys() == report.keys()
    for seed in SEEDS:
        audit(seed, report[seed], data[seed], resources[seed])
        e = data[seed]
        assert viewer[seed] == dict(summary=report[seed], layout=e['layout'], mapping=e['mapping'],
                                   swaps=e['swaps'], recipient=e['sources']['recipient'], donor=e['sources']['donor'],
                                   frozen={k: v['end']['leaders'] for k, v in e['records'].items()})
        print('Rebuilt', seed, 'training, all forecasts, swaps, comparisons, gates, viewer.', report[seed]['decision'])
    print('Verified', len(SEEDS)*len(ALL)*16384, 'calls,', len(SEEDS)*len(ALL)*8192, 'live outputs,',
          len(SEEDS)*len(TOP)*4096*3, 'frozen upper outputs including both interventions.')


if __name__ == '__main__':
    main()
