"""C91 self-review by counting labels in the classes of each frozen message pair."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import check_transfer_pairs as prior
from check_transfer_pairs import ALL, SIZE, count, mask, solve


C88 = '9e751c89ca9fa15387f067ce7c5f336a8c8d0efc5f67ddba910f18496ccff4a3'


def circuit(start, partitions):
    """Recover the missing pair from addresses, then reconstruct signs by parity."""
    if partitions[0] == partitions[1]:
        return None
    d, s = start['paths']
    assert all(p['table'] in ('0110', '1001') for p in (d, s))
    a = start['support'][0]
    b, c = d['pairs'][0][1], s['pairs'][0][1]
    last, = set(start['support'])-{a, b, c}
    missing = [[a, last], sorted([b, c])]
    z = int(d['tables'][0][0])
    signs = [z ^ int(s['tables'][1][0]) ^ int(d['table'][0]),
             z ^ int(s['tables'][0][0]) ^ int(s['table'][0])]
    keys = []
    for x in range(16):
        values = dict(zip(start['support'], map(int, f'{x:04b}'), strict=True))
        hi, lo = [(values[i]+values[j]+sign) % 2 for (i, j), sign in zip(missing, signs, strict=True)]
        keys.append(2*hi+lo)
    return dict(links=[[0, 3], [0, 2]], pairs=missing, signs=signs, cross=keys,
                original=[int(v)*3 for v in start['old']])


def fixed_keys(memory):
    return tuple(mask(q == j for q in memory) for j in range(4))


def flip(prediction, buckets, bit):
    altered = np.zeros_like(prediction)
    for j, cls in enumerate(buckets):
        assert cls.bit_count() == 4
        altered[(prediction & buckets[j ^ bit]) != 0] |= cls
    return altered


def recount(tr, active, k, shown, truth):
    candidate, chosen, control = tr[12:15]
    first, second, new, redundant, forced, baseline = tr[18:24]
    held = 65535-shown
    minority = truth if truth.bit_count() == 4 else 65535-truth
    n = len(shown)
    offered = np.minimum(first, second)
    clean = offered == 0
    use = tr[16] == 2
    f, u = SIZE[(chosen ^ truth) & held], SIZE[(candidate ^ truth) & held]
    totals = dict(tasks=1, subsets=n, shown=n*k, held=n*(16-k), rare=n*(16-k)//4,
                  eligible=n*active, old_clean=count(clean), old_tie=count(first == second),
                  cross_clean=count(new == 0)*active, cross_tied=count(new == offered)*active,
                  more_conflicts=count(new > offered)*active, extra=count(use),
                  control_extra=count(tr[17] == 2), live_extra=count(SIZE[tr[10]]),
                  control_loss=count(redundant), cross_loss=count(new), demand_loss=count(first),
                  shuffled_loss=count(second), chosen=count(f[use]), removed=count(u[use]),
                  helped=count(u > f), hurt=count(u < f), changed=count(SIZE[(chosen ^ candidate) & held]),
                  forced=count(SIZE[(forced ^ truth) & held])*active,
                  forced_exact=count(forced == truth)*active, forced_control=count(SIZE[(baseline ^ truth) & held])*active,
                  clean_errors=count(f[clean]), clean_exact=count(clean & (chosen == truth)),
                  chosen_exact=count((chosen == truth) & use))
    for i, arm in enumerate(('Select', 'Cross', 'Original')):
        out = tr[i+12]
        totals[arm+'_live'] = k*n-count(SIZE[tr[i+3]])
        totals[arm+'_held'] = count(SIZE[(out ^ truth) & held])
        totals[arm+'_rare'] = count(SIZE[(out ^ truth) & held & minority])
        totals[arm+'_exact'] = count(out == truth)
    for label, alt in zip(('first', 'second'), tr[24:26], strict=True):
        totals[label+'_changes'] = count(SIZE[((alt ^ chosen) & held)[use]])
        totals[label+'_errors'] = count(SIZE[((alt ^ truth) & held)[use]])
    examples = {}
    for label, subset in ({'new': use, 'tie': (new == offered), 'old': (new > offered)}
                          if active else {'same': np.ones(n, dtype=bool)}).items():
        if subset.any():
            j = np.flatnonzero(subset)[0]
            examples[label] = dict(seen=int(shown[j]), trace=tr[:, j].tolist())
    return dict(counts=totals, examples=examples, sha256=sha256(tr.tobytes(order='C')).hexdigest())


@lru_cache
def verify_task(d, s, extra, parity, truth):
    old, loss = solve(d, truth)
    alt, score = solve(s, truth)
    pick = (loss > score).astype(np.uint16)
    default = np.where(pick == 0, old, alt)
    best = np.minimum(loss, score)
    if extra:
        predicted, xl = solve(extra, truth)
        compressed, ol = solve(parity, truth)
        forecasts = np.stack([default, np.where(xl < best, predicted, default),
                              np.where(ol < best, compressed, default)])
        routes = np.stack([pick, np.where(xl < best, 2, pick), np.where(ol < best, 2, pick)])
        forced = [xl, ol, predicted, compressed, flip(predicted, extra, 2), flip(predicted, extra, 1)]
    else:
        forecasts = np.stack([default]*3)
        routes = np.stack([pick]*3)
        forced = [np.zeros_like(ALL)]*6
    snapshots = np.vstack((forecasts, routes, loss, score, *forced))
    scores = {}
    for budget in prior.BUDGETS:
        k = int(budget)
        patterns = prior.inputs(k)
        n = patterns.shape[1]
        previous = np.zeros(n, dtype='<u2')
        result = np.zeros((26, n), dtype='<u2')
        for t, flag in enumerate(patterns):
            predictions = forecasts[:, previous] & flag
            choices = routes[:, previous]
            result[0:3] += (predictions != 0)*np.uint16(2**t)
            result[3:6] += (predictions == (truth & flag))*np.uint16(2**t)
            result[6:9] += (choices == 1)*np.uint16(2**t)
            result[9:12] += (choices == 2)*np.uint16(2**t)
            previous |= flag
        result[12:] = snapshots[:, previous]
        scores[budget] = recount(result, bool(extra), k, previous, truth)
    return scores


def review(reader, source, previous):
    assert reader['reader'] == previous['reader']
    assert reader['start'] == previous['start']
    (d, s, parity), parts = prior.verify_start(source, reader['reader'], reader['start'])
    wires = circuit(reader['start'], parts)
    assert reader['circuit'] == wires
    extra = fixed_keys(wires['cross']) if wires else None
    assert len(reader['tasks']) == len(previous['tasks']) == 24
    for item, ref in zip(reader['tasks'], previous['tasks'], strict=True):
        for field in ('group', 'split', 'rule', 'target'):
            assert item[field] == ref[field]
        truth = mask(prior.target_masks(item['split'], item['rule']))
        if extra:
            actual = all(truth & z in (0, z) for z in extra)
            assert actual == (item['group'] == 'NeitherDifferent')
        assert set(item['scores']) == set(prior.BUDGETS)
        for budget, expected in verify_task(d, s, extra, parity, truth).items():
            here = item['scores'][budget]
            older = ref['scores'][budget]['counts']
            for field in ('Select_held', 'Select_live', 'Select_rare', 'Select_exact'):
                assert here['counts'][field] == older[field]
            counts = dict(expected['counts'])
            counts.update({name: value for name, value in older.items() if name.startswith('Direct_')})
            assert here == dict(expected, counts=counts)


def verify_summary(summary, evidence):
    assert set(summary['scores']) == set(prior.BUDGETS)
    for k, result in summary['scores'].items():
        all_names = ('All', 'Eligible', 'Coincident', 'Demand', 'Shuffled', 'Both',
                     'NeitherDifferent', 'NeitherSame')
        assert set(result['layouts']) == set(prior.SEEDS) and set(result['groups']) == set(all_names)
        for name, stored in {**result['layouts'], **result['groups']}.items():
            z = Counter()
            for seed, readers in evidence.items():
                for reader in readers:
                    for task in reader['tasks']:
                        group = task['group']
                        availability = 'Coincident' if group in ('Both', 'NeitherSame') else 'Eligible'
                        if name in ('All', seed, availability, group):
                            z.update(task['scores'][k]['counts'])
            assert dict(z) == stored
            assert z['subsets'] == z['tasks']*{'4': 1820, '8': 12870, '12': 1820}[k]
            assert z['shown']+z['held'] == 16*z['subsets']
            assert z['Cross_held']-z['Select_held'] == z['chosen']-z['removed']
    primary = summary['scores']['8']
    g = primary['groups']
    q, a = g['NeitherDifferent'], g['All']
    rivals = ('Select', 'Original')
    missing = all(q['Cross_held'] < q[m+'_held'] and q['Cross_exact'] > q[m+'_exact'] for m in rivals)
    layouts = all(row['Cross_held'] < row[m+'_held'] for row in primary['layouts'].values() for m in rivals)
    intact = all(g[n]['Cross_held'] <= g[n][m+'_held'] for n in ('Demand', 'Shuffled', 'Both') for m in rivals)
    responsive = all(a[n+'_errors'] > a['chosen'] and a[n+'_changes'] for n in ('first', 'second'))
    assert summary['decision'] == dict(missing=missing, layouts=layouts, preserve=intact,
        direct=a['Direct_held'] > a['Cross_held'], use=a['removed'] > a['chosen'], flips=responsive)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'prior', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    source = (args.base/'summary.json').read_bytes()
    earlier = (args.prior/'evidence.json').read_bytes()
    assert sha256(source).hexdigest() == prior.SOURCE and sha256(earlier).hexdigest() == C88
    frozen, previous = json.loads(source)['layouts'], json.loads(earlier)
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        checksum, name = line.split('  ')
        assert name in ('summary.json', 'evidence.json', 'resources.json', 'comparison.html')
        data = (args.out/name).read_bytes()
        assert name not in files and sha256(data).hexdigest() == checksum
        files[name] = data.decode()
    viewer = Path(__file__).with_name('crossed_pairs.html.in').read_text()
    for field in ('summary', 'evidence'):
        viewer = viewer.replace('@'+field.upper()+'@', files[field+'.json'].strip())
    assert files['comparison.html'] == viewer+'\n'
    summary, evidence, cpu = [json.loads(files[k+'.json']) for k in ('summary', 'evidence', 'resources')]
    assert set(evidence) == set(cpu) == set(prior.SEEDS)
    for seed in prior.SEEDS:
        assert [r['reader'] for r in evidence[seed]] == list(range(8))
        assert set(cpu[seed]) == {'learning_and_freeze', 'scoring'}
        assert all(v > 0 for v in cpu[seed].values())
        for reader, saved in zip(evidence[seed], previous[seed], strict=True):
            review(reader, frozen[seed], saved)
        print(seed, 'reconstructed old tables, signs, choices, live feedback, frozen and edited forecasts', flush=True)
    verify_summary(summary, evidence)
    print('Verified C86, C88, all counts, decisions, histories and viewer')


if __name__ == '__main__':
    main()
